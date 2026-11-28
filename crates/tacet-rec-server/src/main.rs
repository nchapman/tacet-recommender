use axum::{
    Json, Router,
    body::Body,
    extract::{Query, Request, State},
    http::{HeaderValue, StatusCode, Uri, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use clap::Parser;
use rust_embed::Embed;
use serde::{Deserialize, Serialize};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use subtle::ConstantTimeEq;
use tacet_rec::{
    ArtistRecommendOptions, AudioFilters, ColdRecordingSeed, LoadOptions, RecError,
    RecommenderEngine, RecordingRecommendOptions, ReleaseGroupRecommendOptions, ResolveQuery,
    SeedSpec, SeedType, WeightedSeed,
};
use tower_http::{compression::CompressionLayer, cors::CorsLayer, trace::TraceLayer};

#[derive(Parser, Debug)]
#[command(name = "tacet-rec-server", about = "Stateless Tacet v8.2 recommendation server")]
struct Args {
    /// Path to compact v8.2 bundle root or model/ directory
    #[arg(long, env = "TACET_REC_BUNDLE")]
    bundle: PathBuf,

    /// Address to bind HTTP server
    #[arg(long, env = "TACET_REC_BIND", default_value = "0.0.0.0:8080")]
    bind: SocketAddr,

    /// Optional API key (checked via X-API-Key or Authorization: Bearer <key>)
    #[arg(long, env = "TACET_REC_API_KEY")]
    api_key: Option<String>,

    /// Minimize RAM usage (ephemeral ONNX+tokenizer, smaller caches, no SQLite mmap)
    #[arg(long, env = "TACET_LOW_MEMORY", default_value_t = false)]
    low_memory: bool,

    /// Serve the embedded web demo & API playground UI at /
    #[arg(long, env = "TACET_UI", default_value_t = false)]
    ui: bool,
}

#[derive(Embed)]
#[folder = "$TACET_WEB_DIST"]
struct WebAssets;

async fn serve_ui(uri: Uri) -> Response {
    let raw_path = uri.path().trim_start_matches('/');
    let req_path = if raw_path.is_empty() {
        "index.html"
    } else {
        raw_path
    };

    let (asset, served_path) = match WebAssets::get(req_path) {
        Some(f) => (Some(f), req_path),
        None => {
            // SPA fallback for client routes (never swallow /v1/* 404s)
            if raw_path.starts_with("v1/") {
                return StatusCode::NOT_FOUND.into_response();
            }
            (WebAssets::get("index.html"), "index.html")
        }
    };

    let Some(file) = asset else {
        return StatusCode::NOT_FOUND.into_response();
    };

    let mime = mime_guess::from_path(served_path).first_or_octet_stream();
    let cache_ctrl = if served_path.starts_with("assets/") {
        "public, max-age=31536000, immutable"
    } else {
        "no-cache"
    };

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, mime.as_ref())
        .header(header::CACHE_CONTROL, cache_ctrl)
        .body(Body::from(file.data.into_owned()))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

#[derive(Clone)]
struct AppState {
    engine: Arc<RecommenderEngine>,
    api_key: Option<Arc<String>>,
}

#[derive(Serialize)]
struct ErrorBody {
    error: ErrorDetail,
}

#[derive(Serialize)]
struct ErrorDetail {
    code: &'static str,
    message: String,
}

struct ApiError(StatusCode, &'static str, String);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (
            self.0,
            Json(ErrorBody {
                error: ErrorDetail {
                    code: self.1,
                    message: self.2,
                },
            }),
        )
            .into_response()
    }
}

impl From<RecError> for ApiError {
    fn from(err: RecError) -> Self {
        match err {
            RecError::InvalidRequest(m) => ApiError(StatusCode::BAD_REQUEST, "invalid_request", m),
            RecError::NotFound(m) => ApiError(StatusCode::NOT_FOUND, "not_found", m),
            other => ApiError(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal_error",
                other.to_string(),
            ),
        }
    }
}

async fn timing_and_auth_mw(
    State(state): State<AppState>,
    req: Request,
    next: Next,
) -> Result<Response, ApiError> {
    let path = req.uri().path();
    let is_api = path.starts_with("/v1/");
    if is_api
        && let Some(ref expected) = state.api_key
    {
        let provided = req
            .headers()
            .get("x-api-key")
            .and_then(|v| v.to_str().ok())
            .or_else(|| {
                req.headers()
                    .get(header::AUTHORIZATION)
                    .and_then(|v| v.to_str().ok())
                    .and_then(|s| s.strip_prefix("Bearer "))
            });
        let ok = provided
            .map(|p| bool::from(p.as_bytes().ct_eq(expected.as_bytes())))
            .unwrap_or(false);
        if !ok {
            return Err(ApiError(
                StatusCode::UNAUTHORIZED,
                "unauthorized",
                "Invalid or missing API key".to_string(),
            ));
        }
    }

    let t0 = Instant::now();
    let mut resp = next.run(req).await;
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    if let Ok(val) = HeaderValue::from_str(&format!("total;dur={ms:.2}")) {
        resp.headers_mut().insert("server-timing", val);
    }
    Ok(resp)
}

#[derive(Deserialize)]
struct SimilarRecordingsQuery {
    id: String,
    #[serde(default = "default_limit_20")]
    limit: usize,
    #[serde(default = "default_two")]
    max_per_artist: usize,
    #[serde(default = "default_two")]
    artist_spacing: usize,
    #[serde(default = "default_two")]
    max_per_release_group: usize,
    #[serde(default)]
    novelty: f32,
    #[serde(default)]
    diversity: f32,
}

#[derive(Deserialize)]
struct SimilarReleaseGroupsQuery {
    id: String,
    #[serde(default = "default_limit_20")]
    limit: usize,
    #[serde(default = "default_true")]
    peer_scale: bool,
    #[serde(default)]
    include_seed_artist: bool,
    #[serde(default = "default_div_35")]
    diversity: f32,
}

#[derive(Deserialize)]
struct SimilarArtistsQuery {
    id: String,
    #[serde(default = "default_limit_20")]
    limit: usize,
    #[serde(default = "default_true")]
    peer_scale: bool,
    #[serde(default = "default_div_35")]
    diversity: f32,
}

#[derive(Deserialize)]
struct RecommendRecordingsBody {
    #[serde(default)]
    recordings: Vec<WeightedSeed>,
    #[serde(default)]
    artists: Vec<WeightedSeed>,
    #[serde(default)]
    release_groups: Vec<WeightedSeed>,
    #[serde(default)]
    genres: Vec<WeightedSeed>,
    #[serde(default)]
    moods: Vec<WeightedSeed>,
    #[serde(default)]
    cold_recordings: Vec<ColdRecordingSeed>,
    #[serde(default = "default_limit_20")]
    limit: usize,
    #[serde(default = "default_two")]
    max_per_artist: usize,
    #[serde(default = "default_two")]
    artist_spacing: usize,
    #[serde(default = "default_two")]
    max_per_release_group: usize,
    #[serde(default)]
    novelty: f32,
    #[serde(default)]
    diversity: f32,
    #[serde(default)]
    exclude_recording_mbids: Vec<String>,
    audio_filters: Option<AudioFilters>,
}

#[derive(Deserialize)]
struct RecommendReleaseGroupsBody {
    #[serde(default)]
    recordings: Vec<WeightedSeed>,
    #[serde(default)]
    artists: Vec<WeightedSeed>,
    #[serde(default)]
    release_groups: Vec<WeightedSeed>,
    #[serde(default)]
    genres: Vec<WeightedSeed>,
    #[serde(default)]
    moods: Vec<WeightedSeed>,
    #[serde(default)]
    cold_recordings: Vec<ColdRecordingSeed>,
    #[serde(default = "default_limit_20")]
    limit: usize,
    #[serde(default = "default_primary_types")]
    primary_types: Option<Vec<String>>,
    #[serde(default = "default_six")]
    min_tracks: i64,
    release_year_min: Option<i32>,
    release_year_max: Option<i32>,
    #[serde(default = "default_one")]
    max_per_artist: usize,
    #[serde(default)]
    exclude_release_group_mbids: Vec<String>,
    #[serde(default = "default_true")]
    deduplicate_editions: bool,
    #[serde(default = "default_true")]
    peer_scale: bool,
    #[serde(default)]
    exclude_seed_artists: bool,
    #[serde(default = "default_div_35")]
    diversity: f32,
}

#[derive(Deserialize)]
struct RecommendArtistsBody {
    #[serde(default)]
    recordings: Vec<WeightedSeed>,
    #[serde(default)]
    artists: Vec<WeightedSeed>,
    #[serde(default)]
    release_groups: Vec<WeightedSeed>,
    #[serde(default)]
    genres: Vec<WeightedSeed>,
    #[serde(default)]
    moods: Vec<WeightedSeed>,
    #[serde(default)]
    cold_recordings: Vec<ColdRecordingSeed>,
    #[serde(default = "default_limit_20")]
    limit: usize,
    #[serde(default)]
    exclude_artist_mbids: Vec<String>,
    #[serde(default)]
    min_followers: i64,
    #[serde(default = "default_true")]
    peer_scale: bool,
    #[serde(default = "default_div_35")]
    diversity: f32,
}

#[derive(Deserialize)]
struct RecommendNextBody {
    #[serde(default)]
    recent_recordings: Vec<String>,
    #[serde(default)]
    skipped_recordings: Vec<String>,
    #[serde(default)]
    exclude_recording_mbids: Vec<String>,
    #[serde(default = "default_limit_10")]
    limit: usize,
    #[serde(default = "default_two")]
    max_per_artist: usize,
    #[serde(default = "default_two")]
    artist_spacing: usize,
    #[serde(default)]
    novelty: f32,
    #[serde(default)]
    diversity: f32,
}

#[derive(Deserialize)]
struct ResolveBody {
    queries: Vec<ResolveQuery>,
}

fn default_limit_20() -> usize {
    20
}
fn default_limit_10() -> usize {
    10
}
fn default_one() -> usize {
    1
}
fn default_two() -> usize {
    2
}
fn default_six() -> i64 {
    6
}
fn default_true() -> bool {
    true
}
fn default_div_35() -> f32 {
    0.35
}
fn default_primary_types() -> Option<Vec<String>> {
    Some(vec!["album".to_string()])
}

fn collect_seeds(
    recordings: Vec<WeightedSeed>,
    artists: Vec<WeightedSeed>,
    release_groups: Vec<WeightedSeed>,
    genres: Vec<WeightedSeed>,
    moods: Vec<WeightedSeed>,
    cold_recordings: &[ColdRecordingSeed],
) -> Result<Vec<SeedSpec>, ApiError> {
    let mut seeds = Vec::with_capacity(
        recordings.len() + artists.len() + release_groups.len() + genres.len() + moods.len(),
    );
    let mut push_group = |ty: SeedType, items: Vec<WeightedSeed>| -> Result<(), ApiError> {
        for s in items {
            if !s.weight.is_finite() || !(-10.0..=10.0).contains(&s.weight) {
                return Err(ApiError(
                    StatusCode::BAD_REQUEST,
                    "invalid_weight",
                    "seed weight must be finite and in [-10, 10]".into(),
                ));
            }
            seeds.push(SeedSpec {
                entity_type: ty,
                value: s.value,
                weight: s.weight,
            });
        }
        Ok(())
    };
    push_group(SeedType::Recording, recordings)?;
    push_group(SeedType::Artist, artists)?;
    push_group(SeedType::ReleaseGroup, release_groups)?;
    push_group(SeedType::Genre, genres)?;
    push_group(SeedType::Mood, moods)?;

    if seeds.is_empty() && cold_recordings.is_empty() {
        return Err(ApiError(
            StatusCode::BAD_REQUEST,
            "missing_seeds",
            "At least one seed is required".into(),
        ));
    }
    let has_pos =
        seeds.iter().any(|s| s.weight > 0.0) || cold_recordings.iter().any(|c| c.weight > 0.0);
    if !has_pos {
        return Err(ApiError(
            StatusCode::BAD_REQUEST,
            "missing_positive_seed",
            "At least one positive-weight seed is required".into(),
        ));
    }
    Ok(seeds)
}

async fn health(State(state): State<AppState>) -> Json<serde_json::Value> {
    let stats = state.engine.stats();
    Json(serde_json::json!({
        "status": "ok",
        "bundle": stats,
        "auth_enabled": state.api_key.is_some(),
    }))
}

async fn ready() -> Json<serde_json::Value> {
    Json(serde_json::json!({ "status": "ready" }))
}

async fn list_genres(State(state): State<AppState>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "model_version": state.engine.model_version,
        "genres": state.engine.list_genres(),
    }))
}

async fn resolve(
    State(state): State<AppState>,
    Json(body): Json<ResolveBody>,
) -> Result<Json<serde_json::Value>, ApiError> {
    if body.queries.len() > 200 {
        return Err(ApiError(
            StatusCode::BAD_REQUEST,
            "too_many_queries",
            "Maximum 200 resolve queries per request".into(),
        ));
    }
    let resp = state.engine.resolve_batch(&body.queries);
    Ok(Json(serde_json::to_value(resp).unwrap()))
}

async fn similar_recordings(
    State(state): State<AppState>,
    Query(q): Query<SimilarRecordingsQuery>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let opts = RecordingRecommendOptions {
        limit: q.limit.clamp(1, 200),
        max_per_artist: q.max_per_artist.min(50),
        artist_spacing: q.artist_spacing.min(20),
        max_per_release_group: q.max_per_release_group.min(50),
        novelty: q.novelty.clamp(-1.0, 2.0),
        diversity: q.diversity.clamp(0.0, 1.0),
        ..Default::default()
    };
    let eng = state.engine.clone();
    let resp = tokio::task::spawn_blocking(move || eng.similar_recordings(&q.id, &opts))
        .await
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, "join_error", e.to_string()))??;
    Ok(Json(serde_json::to_value(resp).unwrap()))
}

async fn similar_release_groups(
    State(state): State<AppState>,
    Query(q): Query<SimilarReleaseGroupsQuery>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let opts = ReleaseGroupRecommendOptions {
        limit: q.limit.clamp(1, 100),
        peer_scale: q.peer_scale,
        exclude_seed_artists: !q.include_seed_artist,
        diversity: q.diversity.clamp(0.0, 1.0),
        ..Default::default()
    };
    let eng = state.engine.clone();
    let resp = tokio::task::spawn_blocking(move || eng.similar_release_groups(&q.id, &opts))
        .await
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, "join_error", e.to_string()))??;
    Ok(Json(serde_json::to_value(resp).unwrap()))
}

async fn similar_artists(
    State(state): State<AppState>,
    Query(q): Query<SimilarArtistsQuery>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let opts = ArtistRecommendOptions {
        limit: q.limit.clamp(1, 100),
        peer_scale: q.peer_scale,
        diversity: q.diversity.clamp(0.0, 1.0),
        ..Default::default()
    };
    let eng = state.engine.clone();
    let resp = tokio::task::spawn_blocking(move || eng.similar_artists(&q.id, &opts))
        .await
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, "join_error", e.to_string()))??;
    Ok(Json(serde_json::to_value(resp).unwrap()))
}

async fn recommend_recordings(
    State(state): State<AppState>,
    Json(body): Json<RecommendRecordingsBody>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let seeds = collect_seeds(
        body.recordings,
        body.artists,
        body.release_groups,
        body.genres,
        body.moods,
        &body.cold_recordings,
    )?;
    let opts = RecordingRecommendOptions {
        limit: body.limit.clamp(1, 200),
        max_per_artist: body.max_per_artist.min(50),
        artist_spacing: body.artist_spacing.min(20),
        max_per_release_group: body.max_per_release_group.min(50),
        novelty: body.novelty.clamp(-1.0, 2.0),
        diversity: body.diversity.clamp(0.0, 1.0),
        exclude_recording_mbids: body.exclude_recording_mbids,
        audio_filters: body.audio_filters,
        ..Default::default()
    };
    let eng = state.engine.clone();
    let cold = body.cold_recordings;
    let resp = tokio::task::spawn_blocking(move || eng.recommend_recordings(&seeds, &cold, &opts))
        .await
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, "join_error", e.to_string()))??;
    Ok(Json(serde_json::to_value(resp).unwrap()))
}

async fn recommend_release_groups(
    State(state): State<AppState>,
    Json(body): Json<RecommendReleaseGroupsBody>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let seeds = collect_seeds(
        body.recordings,
        body.artists,
        body.release_groups,
        body.genres,
        body.moods,
        &body.cold_recordings,
    )?;
    let opts = ReleaseGroupRecommendOptions {
        limit: body.limit.clamp(1, 200),
        primary_types: body.primary_types,
        min_tracks: body.min_tracks.clamp(0, 200),
        release_year_min: body.release_year_min,
        release_year_max: body.release_year_max,
        max_per_artist: body.max_per_artist.min(50),
        exclude_release_group_mbids: body.exclude_release_group_mbids,
        deduplicate_editions: body.deduplicate_editions,
        peer_scale: body.peer_scale,
        exclude_seed_artists: body.exclude_seed_artists,
        diversity: body.diversity.clamp(0.0, 1.0),
        ..Default::default()
    };
    let eng = state.engine.clone();
    let cold = body.cold_recordings;
    let resp =
        tokio::task::spawn_blocking(move || eng.recommend_release_groups(&seeds, &cold, &opts))
            .await
            .map_err(|e| {
                ApiError(StatusCode::INTERNAL_SERVER_ERROR, "join_error", e.to_string())
            })??;
    Ok(Json(serde_json::to_value(resp).unwrap()))
}

async fn recommend_artists(
    State(state): State<AppState>,
    Json(body): Json<RecommendArtistsBody>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let seeds = collect_seeds(
        body.recordings,
        body.artists,
        body.release_groups,
        body.genres,
        body.moods,
        &body.cold_recordings,
    )?;
    let opts = ArtistRecommendOptions {
        limit: body.limit.clamp(1, 200),
        exclude_artist_mbids: body.exclude_artist_mbids,
        min_followers: body.min_followers.max(0),
        peer_scale: body.peer_scale,
        diversity: body.diversity.clamp(0.0, 1.0),
        ..Default::default()
    };
    let eng = state.engine.clone();
    let cold = body.cold_recordings;
    let resp = tokio::task::spawn_blocking(move || eng.recommend_artists(&seeds, &cold, &opts))
        .await
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, "join_error", e.to_string()))??;
    Ok(Json(serde_json::to_value(resp).unwrap()))
}

async fn recommend_next(
    State(state): State<AppState>,
    Json(body): Json<RecommendNextBody>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let opts = RecordingRecommendOptions {
        limit: body.limit.clamp(1, 100),
        max_per_artist: body.max_per_artist.min(50),
        artist_spacing: body.artist_spacing.min(20),
        novelty: body.novelty.clamp(-1.0, 2.0),
        diversity: body.diversity.clamp(0.0, 1.0),
        exclude_recording_mbids: body.exclude_recording_mbids,
        ..Default::default()
    };
    let eng = state.engine.clone();
    let resp = tokio::task::spawn_blocking(move || {
        eng.recommend_next(&body.recent_recordings, &body.skipped_recordings, &opts)
    })
    .await
    .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, "join_error", e.to_string()))??;
    Ok(Json(serde_json::to_value(resp).unwrap()))
}

fn build_router(state: AppState, enable_ui: bool) -> Router {
    let router = Router::new()
        .route("/health", get(health))
        .route("/ready", get(ready))
        .route("/v1/genres", get(list_genres))
        .route("/v1/resolve", post(resolve))
        .route("/v1/similar/recordings", get(similar_recordings))
        .route("/v1/similar/release-groups", get(similar_release_groups))
        .route("/v1/similar/artists", get(similar_artists))
        .route("/v1/recommend/recordings", post(recommend_recordings))
        .route(
            "/v1/recommend/release-groups",
            post(recommend_release_groups),
        )
        .route("/v1/recommend/artists", post(recommend_artists))
        .route("/v1/recommend/next", post(recommend_next));

    let router = if enable_ui {
        router.fallback(serve_ui)
    } else {
        router
    };

    router
        .layer(middleware::from_fn_with_state(
            state.clone(),
            timing_and_auth_mw,
        ))
        .layer(CompressionLayer::new())
        .layer(CorsLayer::permissive())
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info,tower_http=info".into()),
        )
        .init();

    let args = Args::parse();
    let t0 = Instant::now();
    tracing::info!(
        "Loading Tacet bundle from {} (low_memory={}) ...",
        args.bundle.display(),
        args.low_memory
    );
    let engine = Arc::new(RecommenderEngine::load_with_options(
        &args.bundle,
        &LoadOptions {
            low_memory: args.low_memory,
        },
    )?);
    let stats = engine.stats();
    tracing::info!(
        "Loaded {} ({}) in {:.2}s: recordings={} release_groups={} studio_release_groups={} artists={} vibe={} acarec={}",
        stats.model_version,
        stats.storage_format,
        t0.elapsed().as_secs_f64(),
        stats.recordings,
        stats.release_groups,
        stats.studio_release_groups,
        stats.artists,
        stats.vibe_loaded,
        stats.acarec_loaded,
    );

    let state = AppState {
        engine,
        api_key: args.api_key.map(Arc::new),
    };
    let app = build_router(state, args.ui);
    let listener = tokio::net::TcpListener::bind(args.bind).await?;
    if args.ui {
        tracing::info!("Listening on http://{} (embedded UI enabled at /)", args.bind);
    } else {
        tracing::info!("Listening on http://{}", args.bind);
    }

    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
            tracing::info!("Shutting down...");
        })
        .await?;
    Ok(())
}
