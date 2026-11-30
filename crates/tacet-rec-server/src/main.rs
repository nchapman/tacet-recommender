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
#[command(
    name = "tacet-rec-server",
    about = "Stateless Tacet v8.2 recommendation server"
)]
struct Args {
    /// Path to compact v8.2 bundle root or model/ directory
    #[arg(long, env = "TACET_REC_BUNDLE")]
    bundle: PathBuf,

    /// Address to bind HTTP server
    #[arg(long, env = "TACET_REC_BIND", default_value = "0.0.0.0:8080")]
    bind: SocketAddr,

    /// Optional API key (checked via `X-API-Key` or `Authorization: Bearer <key>`)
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

const OPENAPI_YAML: &str = include_str!("../../../openapi.yaml");

async fn openapi_yaml() -> Response {
    (
        [(header::CONTENT_TYPE, "application/yaml; charset=utf-8")],
        OPENAPI_YAML,
    )
        .into_response()
}

async fn timing_and_auth_mw(
    State(state): State<AppState>,
    req: Request,
    next: Next,
) -> Result<Response, ApiError> {
    let path = req.uri().path();
    let is_api = path.starts_with("/v1/") && path != "/v1/openapi.yaml";
    if is_api && let Some(ref expected) = state.api_key {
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
    #[serde(default)]
    profile: Option<tacet_rec::TasteProfile>,
    #[serde(default = "default_personalization")]
    personalization: f32,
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
    #[serde(default)]
    profile: Option<tacet_rec::TasteProfile>,
    #[serde(default = "default_personalization")]
    personalization: f32,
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
    #[serde(default)]
    profile: Option<tacet_rec::TasteProfile>,
    #[serde(default = "default_personalization")]
    personalization: f32,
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
    #[serde(default)]
    audio_filters: Option<AudioFilters>,
    #[serde(default)]
    profile: Option<tacet_rec::TasteProfile>,
    #[serde(default = "default_personalization")]
    personalization: f32,
}

#[derive(Deserialize)]
struct ResolveBody {
    queries: Vec<ResolveQuery>,
}

#[derive(Deserialize)]
struct SearchQuery {
    #[serde(default)]
    q: String,
    #[serde(rename = "type", default = "default_search_type")]
    entity_type: String,
    #[serde(default = "default_search_limit")]
    limit: usize,
}

#[derive(Deserialize)]
struct RerankBody {
    candidates: Vec<String>,
    #[serde(default)]
    recordings: Vec<WeightedSeed>,
    #[serde(default)]
    release_groups: Vec<WeightedSeed>,
    #[serde(default)]
    artists: Vec<WeightedSeed>,
    #[serde(default)]
    genres: Vec<WeightedSeed>,
    #[serde(default)]
    moods: Vec<WeightedSeed>,
    #[serde(default)]
    cold_recordings: Vec<ColdRecordingSeed>,
    #[serde(default)]
    limit: Option<usize>,
    #[serde(default)]
    diversity: f32,
    #[serde(default)]
    novelty: f32,
    #[serde(default)]
    max_per_artist: usize,
    #[serde(default)]
    audio_filters: Option<AudioFilters>,
    #[serde(default)]
    profile: Option<tacet_rec::TasteProfile>,
    #[serde(default = "default_personalization")]
    personalization: f32,
}

#[derive(Deserialize)]
struct BuildProfileBody {
    #[serde(default)]
    release_groups: Vec<WeightedSeed>,
    #[serde(default)]
    recordings: Vec<WeightedSeed>,
    #[serde(default)]
    artists: Vec<WeightedSeed>,
    #[serde(default)]
    k: Option<usize>,
    #[serde(default = "default_max_clusters")]
    max_clusters: usize,
}

fn default_personalization() -> f32 {
    0.25
}

fn default_max_clusters() -> usize {
    8
}

fn default_search_type() -> String {
    "artist".to_string()
}

fn default_search_limit() -> usize {
    8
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
    has_profile: bool,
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

    if !has_profile {
        if seeds.is_empty() && cold_recordings.is_empty() {
            return Err(ApiError(
                StatusCode::BAD_REQUEST,
                "missing_seeds",
                "At least one seed or profile is required".into(),
            ));
        }
        let has_pos =
            seeds.iter().any(|s| s.weight > 0.0) || cold_recordings.iter().any(|c| c.weight > 0.0);
        if !has_pos {
            return Err(ApiError(
                StatusCode::BAD_REQUEST,
                "missing_positive_seed",
                "At least one positive-weight seed or profile is required".into(),
            ));
        }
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

async fn search_catalog(
    State(state): State<AppState>,
    Query(q): Query<SearchQuery>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let entity_type = match q.entity_type.as_str() {
        "artist" => tacet_rec::SearchEntityType::Artist,
        "release_group" => tacet_rec::SearchEntityType::ReleaseGroup,
        "recording" => tacet_rec::SearchEntityType::Recording,
        other => {
            return Err(ApiError(
                StatusCode::BAD_REQUEST,
                "invalid_search_type",
                format!(
                    "Unsupported search type '{other}'; expected artist, release_group, or recording"
                ),
            ));
        }
    };
    let eng = state.engine.clone();
    let query = q.q;
    let limit = q.limit.clamp(1, 20);
    let resp = tokio::task::spawn_blocking(move || eng.search(entity_type, &query, limit))
        .await
        .map_err(|e| {
            ApiError(
                StatusCode::INTERNAL_SERVER_ERROR,
                "join_error",
                e.to_string(),
            )
        })?;
    Ok(Json(serde_json::to_value(resp).unwrap()))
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
        .map_err(|e| {
            ApiError(
                StatusCode::INTERNAL_SERVER_ERROR,
                "join_error",
                e.to_string(),
            )
        })??;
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
        .map_err(|e| {
            ApiError(
                StatusCode::INTERNAL_SERVER_ERROR,
                "join_error",
                e.to_string(),
            )
        })??;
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
        .map_err(|e| {
            ApiError(
                StatusCode::INTERNAL_SERVER_ERROR,
                "join_error",
                e.to_string(),
            )
        })??;
    Ok(Json(serde_json::to_value(resp).unwrap()))
}

async fn recommend_recordings(
    State(state): State<AppState>,
    Json(body): Json<RecommendRecordingsBody>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let has_profile = body.profile.as_ref().is_some_and(|p| !p.centers.is_empty());
    let seeds = collect_seeds(
        body.recordings,
        body.artists,
        body.release_groups,
        body.genres,
        body.moods,
        &body.cold_recordings,
        has_profile,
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
        profile: body.profile,
        personalization: body.personalization.clamp(0.0, 0.6),
        ..Default::default()
    };
    let eng = state.engine.clone();
    let cold = body.cold_recordings;
    let resp = tokio::task::spawn_blocking(move || eng.recommend_recordings(&seeds, &cold, &opts))
        .await
        .map_err(|e| {
            ApiError(
                StatusCode::INTERNAL_SERVER_ERROR,
                "join_error",
                e.to_string(),
            )
        })??;
    Ok(Json(serde_json::to_value(resp).unwrap()))
}

async fn recommend_release_groups(
    State(state): State<AppState>,
    Json(body): Json<RecommendReleaseGroupsBody>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let has_profile = body.profile.as_ref().is_some_and(|p| !p.centers.is_empty());
    let seeds = collect_seeds(
        body.recordings,
        body.artists,
        body.release_groups,
        body.genres,
        body.moods,
        &body.cold_recordings,
        has_profile,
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
        profile: body.profile,
        personalization: body.personalization.clamp(0.0, 0.6),
        ..Default::default()
    };
    let eng = state.engine.clone();
    let cold = body.cold_recordings;
    let resp =
        tokio::task::spawn_blocking(move || eng.recommend_release_groups(&seeds, &cold, &opts))
            .await
            .map_err(|e| {
                ApiError(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "join_error",
                    e.to_string(),
                )
            })??;
    Ok(Json(serde_json::to_value(resp).unwrap()))
}

async fn recommend_artists(
    State(state): State<AppState>,
    Json(body): Json<RecommendArtistsBody>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let has_profile = body.profile.as_ref().is_some_and(|p| !p.centers.is_empty());
    let seeds = collect_seeds(
        body.recordings,
        body.artists,
        body.release_groups,
        body.genres,
        body.moods,
        &body.cold_recordings,
        has_profile,
    )?;
    let opts = ArtistRecommendOptions {
        limit: body.limit.clamp(1, 200),
        exclude_artist_mbids: body.exclude_artist_mbids,
        min_followers: body.min_followers.max(0),
        peer_scale: body.peer_scale,
        diversity: body.diversity.clamp(0.0, 1.0),
        profile: body.profile,
        personalization: body.personalization.clamp(0.0, 0.6),
        ..Default::default()
    };
    let eng = state.engine.clone();
    let cold = body.cold_recordings;
    let resp = tokio::task::spawn_blocking(move || eng.recommend_artists(&seeds, &cold, &opts))
        .await
        .map_err(|e| {
            ApiError(
                StatusCode::INTERNAL_SERVER_ERROR,
                "join_error",
                e.to_string(),
            )
        })??;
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
        audio_filters: body.audio_filters,
        profile: body.profile,
        personalization: body.personalization.clamp(0.0, 0.6),
        ..Default::default()
    };
    let eng = state.engine.clone();
    let resp = tokio::task::spawn_blocking(move || {
        eng.recommend_next(&body.recent_recordings, &body.skipped_recordings, &opts)
    })
    .await
    .map_err(|e| {
        ApiError(
            StatusCode::INTERNAL_SERVER_ERROR,
            "join_error",
            e.to_string(),
        )
    })??;
    Ok(Json(serde_json::to_value(resp).unwrap()))
}

const MAX_RERANK_CANDIDATES: usize = 2000;
const MAX_PROFILE_ITEMS: usize = 5000;

async fn build_profile_handler(
    State(state): State<AppState>,
    Json(body): Json<BuildProfileBody>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let total = body.release_groups.len() + body.recordings.len() + body.artists.len();
    if total == 0 {
        return Err(ApiError(
            StatusCode::BAD_REQUEST,
            "missing_items",
            "At least one release_group, recording, or artist is required to build a profile"
                .into(),
        ));
    }
    if total > MAX_PROFILE_ITEMS {
        return Err(ApiError(
            StatusCode::BAD_REQUEST,
            "too_many_items",
            format!("Maximum {MAX_PROFILE_ITEMS} items per profile build request"),
        ));
    }
    let mut items = Vec::with_capacity(total);
    let mut push_items = |ty: SeedType, group: Vec<WeightedSeed>| -> Result<(), ApiError> {
        for s in group {
            if !s.weight.is_finite() || !(0.0..=10.0).contains(&s.weight) {
                return Err(ApiError(
                    StatusCode::BAD_REQUEST,
                    "invalid_weight",
                    "profile item weight must be finite and in [0, 10]".into(),
                ));
            }
            items.push(SeedSpec {
                entity_type: ty,
                value: s.value,
                weight: s.weight,
            });
        }
        Ok(())
    };
    push_items(SeedType::ReleaseGroup, body.release_groups)?;
    push_items(SeedType::Recording, body.recordings)?;
    push_items(SeedType::Artist, body.artists)?;
    let opts = tacet_rec::BuildProfileOptions {
        k: body.k.map(|k| k.clamp(1, 16)),
        max_clusters: body.max_clusters.clamp(1, 16),
    };
    let eng = state.engine.clone();
    let resp = tokio::task::spawn_blocking(move || eng.build_profile(&items, &opts))
        .await
        .map_err(|e| {
            ApiError(
                StatusCode::INTERNAL_SERVER_ERROR,
                "join_error",
                e.to_string(),
            )
        })??;
    Ok(Json(serde_json::to_value(resp).unwrap()))
}

fn build_rerank_opts(body: &RerankBody) -> Result<tacet_rec::RerankOptions, ApiError> {
    if body.candidates.len() > MAX_RERANK_CANDIDATES {
        return Err(ApiError(
            StatusCode::BAD_REQUEST,
            "too_many_candidates",
            format!("Maximum {MAX_RERANK_CANDIDATES} candidates per rerank request"),
        ));
    }
    Ok(tacet_rec::RerankOptions {
        limit: body.limit.map(|l| l.clamp(1, MAX_RERANK_CANDIDATES)),
        diversity: body.diversity.clamp(0.0, 1.0),
        novelty: body.novelty.clamp(-1.0, 2.0),
        max_per_artist: body.max_per_artist.min(100),
        audio_filters: body.audio_filters.clone(),
        profile: body.profile.clone(),
        personalization: body.personalization.clamp(0.0, 0.6),
        ..Default::default()
    })
}

async fn rerank_recordings(
    State(state): State<AppState>,
    Json(body): Json<RerankBody>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let opts = build_rerank_opts(&body)?;
    let has_profile = opts.profile.as_ref().is_some_and(|p| !p.centers.is_empty());
    let seeds = collect_seeds(
        body.recordings,
        body.artists,
        body.release_groups,
        body.genres,
        body.moods,
        &body.cold_recordings,
        has_profile,
    )?;
    let eng = state.engine.clone();
    let resp = tokio::task::spawn_blocking(move || {
        eng.rerank_recordings(&body.candidates, &seeds, &body.cold_recordings, &opts)
    })
    .await
    .map_err(|e| {
        ApiError(
            StatusCode::INTERNAL_SERVER_ERROR,
            "join_error",
            e.to_string(),
        )
    })??;
    Ok(Json(serde_json::to_value(resp).unwrap()))
}

async fn rerank_release_groups(
    State(state): State<AppState>,
    Json(body): Json<RerankBody>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let opts = build_rerank_opts(&body)?;
    let has_profile = opts.profile.as_ref().is_some_and(|p| !p.centers.is_empty());
    let seeds = collect_seeds(
        body.recordings,
        body.artists,
        body.release_groups,
        body.genres,
        body.moods,
        &body.cold_recordings,
        has_profile,
    )?;
    let eng = state.engine.clone();
    let resp = tokio::task::spawn_blocking(move || {
        eng.rerank_release_groups(&body.candidates, &seeds, &body.cold_recordings, &opts)
    })
    .await
    .map_err(|e| {
        ApiError(
            StatusCode::INTERNAL_SERVER_ERROR,
            "join_error",
            e.to_string(),
        )
    })??;
    Ok(Json(serde_json::to_value(resp).unwrap()))
}

async fn rerank_artists(
    State(state): State<AppState>,
    Json(body): Json<RerankBody>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let opts = build_rerank_opts(&body)?;
    let has_profile = opts.profile.as_ref().is_some_and(|p| !p.centers.is_empty());
    let seeds = collect_seeds(
        body.recordings,
        body.artists,
        body.release_groups,
        body.genres,
        body.moods,
        &body.cold_recordings,
        has_profile,
    )?;
    let eng = state.engine.clone();
    let resp = tokio::task::spawn_blocking(move || {
        eng.rerank_artists(&body.candidates, &seeds, &body.cold_recordings, &opts)
    })
    .await
    .map_err(|e| {
        ApiError(
            StatusCode::INTERNAL_SERVER_ERROR,
            "join_error",
            e.to_string(),
        )
    })??;
    Ok(Json(serde_json::to_value(resp).unwrap()))
}

fn build_router(state: AppState, enable_ui: bool) -> Router {
    let router = Router::new()
        .route("/health", get(health))
        .route("/ready", get(ready))
        .route("/v1/openapi.yaml", get(openapi_yaml))
        .route("/v1/genres", get(list_genres))
        .route("/v1/search", get(search_catalog))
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
        .route("/v1/recommend/next", post(recommend_next))
        .route("/v1/rerank/recordings", post(rerank_recordings))
        .route("/v1/rerank/release-groups", post(rerank_release_groups))
        .route("/v1/rerank/artists", post(rerank_artists))
        .route("/v1/profile/build", post(build_profile_handler));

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
            ..Default::default()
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
        tracing::info!(
            "Listening on http://{} (embedded UI enabled at /)",
            args.bind
        );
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

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::Method;
    use http_body_util::BodyExt;
    use rusqlite::Connection;
    use std::path::Path;
    use tacet_rec::math::{l2_normalize_inplace, packbits_ge_zero, rht_forward};
    use tower::ServiceExt;
    use usearch::{Index, IndexOptions, MetricKind, ScalarKind, b1x8};

    const REC_1: &str = "11111111-1111-1111-1111-111111111111";
    const REC_2: &str = "22222222-2222-2222-2222-222222222222";
    const REC_3: &str = "33333333-3333-3333-3333-333333333333";
    const REC_4: &str = "44444444-4444-4444-4444-444444444444";
    const RG_1: &str = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaa1";
    const RG_2: &str = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaa2";
    const RG_3: &str = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaa3";
    const ART_1: &str = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbb1";
    const ART_2: &str = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbb2";
    const ART_3: &str = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbb3";

    fn write_npy(path: &Path, descr: &str, shape: &[usize], raw: &[u8]) {
        let shape_str = match shape.len() {
            1 => format!("({},)", shape[0]),
            2 => format!("({}, {})", shape[0], shape[1]),
            _ => panic!("unsupported shape"),
        };
        let mut header =
            format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_str}, }}");
        while (10 + header.len() + 1) % 64 != 0 {
            header.push(' ');
        }
        header.push('\n');
        let mut out = Vec::with_capacity(10 + header.len() + raw.len());
        out.extend_from_slice(b"\x93NUMPY");
        out.push(1);
        out.push(0);
        out.extend_from_slice(&(header.len() as u16).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(raw);
        std::fs::write(path, out).unwrap();
    }

    fn write_i8_table(model_dir: &Path, prefix: &str, rows: &[Vec<f32>]) {
        let dim = rows[0].len();
        let mut i8_bytes = Vec::with_capacity(rows.len() * dim);
        let mut scales_bytes = Vec::with_capacity(rows.len() * 4);
        for row in rows {
            let max_abs = row.iter().map(|x| x.abs()).fold(0.0f32, f32::max).max(1e-8);
            scales_bytes.extend_from_slice(&max_abs.to_le_bytes());
            for &x in row {
                let q = (x * 127.0 / max_abs).round().clamp(-127.0, 127.0) as i8;
                i8_bytes.push(q as u8);
            }
        }
        write_npy(
            &model_dir.join(format!("{prefix}_embeddings_i8.npy")),
            "|i1",
            &[rows.len(), dim],
            &i8_bytes,
        );
        write_npy(
            &model_dir.join(format!("{prefix}_scales.npy")),
            "<f4",
            &[rows.len()],
            &scales_bytes,
        );
    }

    fn write_b1_index(path: &Path, rows: &[Vec<f32>], signs: &[f32]) {
        let dim = rows[0].len();
        let idx = Index::new(&IndexOptions {
            dimensions: dim,
            metric: MetricKind::Hamming,
            quantization: ScalarKind::B1,
            connectivity: 16,
            expansion_add: 64,
            expansion_search: 64,
            multi: false,
        })
        .unwrap();
        idx.reserve(rows.len()).unwrap();
        for (i, row) in rows.iter().enumerate() {
            let rot = rht_forward(row, signs);
            let packed = packbits_ge_zero(&rot);
            let b1_slice: &[b1x8] =
                unsafe { std::slice::from_raw_parts(packed.as_ptr() as *const b1x8, packed.len()) };
            idx.add(i as u64, b1_slice).unwrap();
        }
        idx.save(path.to_str().unwrap()).unwrap();
    }

    fn unit_vec(dim: usize, seed: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; dim];
        for (j, slot) in v.iter_mut().enumerate() {
            let x = ((seed * 31 + j * 17 + 5) % 97) as f32 - 48.0;
            *slot = x / 48.0;
        }
        // Make seed 0 and 1 share a strong cluster; seed 2 & 3 distinct
        v[seed % 4] += 3.5;
        l2_normalize_inplace(&mut v);
        v
    }

    fn build_synthetic_bundle(tag: &str) -> PathBuf {
        let root =
            std::env::temp_dir().join(format!("tacet_server_test_{}_{}", tag, std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let model = root.join("model");
        std::fs::create_dir_all(&model).unwrap();

        let dim = 64usize;
        let signs: Vec<f32> = (0..dim)
            .map(|j| if j % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let mut signs_bytes = Vec::with_capacity(dim * 4);
        for &s in &signs {
            signs_bytes.extend_from_slice(&s.to_le_bytes());
        }
        write_npy(&model.join("rht_signs.npy"), "<f4", &[dim], &signs_bytes);

        let track_vecs = vec![
            unit_vec(dim, 0),
            unit_vec(dim, 0), // near REC_1
            unit_vec(dim, 2),
            unit_vec(dim, 3),
        ];
        let album_vecs = vec![unit_vec(dim, 0), unit_vec(dim, 2), unit_vec(dim, 3)];
        let artist_vecs = vec![unit_vec(dim, 0), unit_vec(dim, 2), unit_vec(dim, 3)];
        let genre_vecs = vec![unit_vec(dim, 0), unit_vec(dim, 2)];

        write_i8_table(&model, "track", &track_vecs);
        write_i8_table(&model, "album", &album_vecs);
        write_i8_table(&model, "artist", &artist_vecs);
        let mut genre_bytes = Vec::with_capacity(genre_vecs.len() * dim * 4);
        for g in &genre_vecs {
            for &x in g {
                genre_bytes.extend_from_slice(&x.to_le_bytes());
            }
        }
        write_npy(
            &model.join("genre_embeddings.npy"),
            "<f4",
            &[genre_vecs.len(), dim],
            &genre_bytes,
        );

        write_b1_index(&model.join("tracks_b1.usearch"), &track_vecs, &signs);
        write_b1_index(&model.join("albums_lp_b1.usearch"), &album_vecs, &signs);
        write_b1_index(&model.join("artists_b1.usearch"), &artist_vecs, &signs);

        std::fs::write(
            model.join("track_ids.json"),
            serde_json::to_string(&[REC_1, REC_2, REC_3, REC_4]).unwrap(),
        )
        .unwrap();
        std::fs::write(
            model.join("album_ids.json"),
            serde_json::to_string(&[RG_1, RG_2, RG_3]).unwrap(),
        )
        .unwrap();
        std::fs::write(
            model.join("album_lp_ids.json"),
            serde_json::to_string(&[RG_1, RG_2, RG_3]).unwrap(),
        )
        .unwrap();
        std::fs::write(
            model.join("artist_ids.json"),
            serde_json::to_string(&[ART_1, ART_2, ART_3]).unwrap(),
        )
        .unwrap();
        std::fs::write(
            model.join("genre_ids.json"),
            serde_json::to_string(&["shoegaze", "jazz"]).unwrap(),
        )
        .unwrap();
        std::fs::write(
            model.join("artist_graph.json"),
            r#"{"self_aliases":{},"related_projects":{}}"#,
        )
        .unwrap();
        std::fs::write(
            model.join("model_meta.json"),
            r#"{"model_version":"v8.2-test","storage_format":"sqlite+b1_rht+i8"}"#,
        )
        .unwrap();

        let conn = Connection::open(model.join("metadata.sqlite")).unwrap();
        conn.execute_batch(
            "CREATE TABLE tracks (
                track_id TEXT PRIMARY KEY,
                title TEXT,
                artist_ids TEXT,
                artist_names TEXT,
                album_id TEXT,
                album_title TEXT,
                isrc TEXT,
                genres TEXT,
                popularity INTEGER,
                audio_features TEXT,
                work_id TEXT,
                acclaim REAL
            );
            CREATE TABLE albums (album_id TEXT PRIMARY KEY, meta_json TEXT);
            CREATE TABLE artists (artist_id TEXT PRIMARY KEY, meta_json TEXT);
            CREATE TABLE aliases (ns TEXT, external_id TEXT, canonical_id TEXT, PRIMARY KEY (ns, external_id));
            CREATE TABLE artist_names (name_key TEXT PRIMARY KEY, artist_id TEXT);
            CREATE TABLE artist_top_tracks (artist_id TEXT PRIMARY KEY, tracks_json TEXT);
            CREATE TABLE kv (k TEXT PRIMARY KEY, v TEXT);",
        )
        .unwrap();

        let track_rows = [
            (
                REC_1,
                "When You Sleep",
                format!(r#"["{ART_1}"]"#),
                r#"["My Bloody Valentine"]"#,
                RG_1,
                "Loveless",
                "GB01A9100001",
                r#"["shoegaze"]"#,
                75,
                r#"{"tempo":118.0,"energy":0.82,"valence":0.55}"#,
                0.8,
            ),
            (
                REC_2,
                "Alison",
                format!(r#"["{ART_2}"]"#),
                r#"["Slowdive"]"#,
                RG_2,
                "Souvlaki",
                "GB01A9300002",
                r#"["shoegaze"]"#,
                72,
                r#"{"tempo":102.0,"energy":0.64,"valence":0.42}"#,
                0.9,
            ),
            (
                REC_3,
                "Scenery",
                format!(r#"["{ART_3}"]"#),
                r#"["Ryo Fukui"]"#,
                RG_3,
                "Scenery",
                "JP01A7600003",
                r#"["jazz"]"#,
                65,
                r#"{"tempo":68.0,"energy":0.18,"valence":0.22}"#,
                0.7,
            ),
            (
                REC_4,
                "Early Summer",
                format!(r#"["{ART_3}"]"#),
                r#"["Ryo Fukui"]"#,
                RG_3,
                "Scenery",
                "JP01A7600004",
                r#"["jazz"]"#,
                60,
                r#"{"tempo":132.0,"energy":0.52,"valence":0.65}"#,
                0.6,
            ),
        ];
        for r in &track_rows {
            conn.execute(
                "INSERT INTO tracks VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,NULL,?11)",
                rusqlite::params![r.0, r.1, r.2, r.3, r.4, r.5, r.6, r.7, r.8, r.9, r.10],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO aliases VALUES ('track', ?1, ?2)",
                rusqlite::params![r.6, r.0],
            )
            .unwrap();
        }

        let albums = [
            (
                RG_1,
                serde_json::json!({
                    "title": "Loveless",
                    "artist": "My Bloody Valentine",
                    "artist_ids": [ART_1],
                    "album_type": "album",
                    "total_tracks": 11,
                    "release_year": 1991,
                    "popularity": 78,
                    "upc": "887830015998",
                    "tags": ["shoegaze"]
                }),
                "887830015998",
            ),
            (
                RG_2,
                serde_json::json!({
                    "title": "Souvlaki",
                    "artist": "Slowdive",
                    "artist_ids": [ART_2],
                    "album_type": "album",
                    "total_tracks": 10,
                    "release_year": 1993,
                    "popularity": 76,
                    "upc": "888880730831",
                    "tags": ["shoegaze"]
                }),
                "888880730831",
            ),
            (
                RG_3,
                serde_json::json!({
                    "title": "Praise Hymns",
                    "artist": "Ryo Fukui",
                    "artist_ids": [ART_3],
                    "album_type": "album",
                    "total_tracks": 6,
                    "release_year": 1976,
                    "popularity": 68,
                    "upc": "000000000003",
                    "tags": ["contemporary worship"]
                }),
                "000000000003",
            ),
        ];
        for (id, meta, upc) in &albums {
            conn.execute(
                "INSERT INTO albums VALUES (?1, ?2)",
                rusqlite::params![id, meta.to_string()],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO aliases VALUES ('album', ?1, ?2)",
                rusqlite::params![upc, id],
            )
            .unwrap();
        }

        let artists = [
            (
                ART_1,
                "My Bloody Valentine",
                "my bloody valentine",
                &["shoegaze"][..],
                500_000i64,
            ),
            (ART_2, "Slowdive", "slowdive", &["shoegaze"][..], 450_000i64),
            (ART_3, "Ryo Fukui", "ryo fukui", &["jazz"][..], 200_000i64),
        ];
        for (id, name, key, genres, followers) in &artists {
            let meta = serde_json::json!({
                "name": name,
                "genres": genres,
                "followers_total": followers,
                "popularity": 70,
                "primary_track_count": 20
            });
            conn.execute(
                "INSERT INTO artists VALUES (?1, ?2)",
                rusqlite::params![id, meta.to_string()],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO artist_names VALUES (?1, ?2)",
                rusqlite::params![key, id],
            )
            .unwrap();
        }
        conn.execute(
            "INSERT INTO kv VALUES ('genre_counts', '{\"shoegaze\": 2, \"jazz\": 2}')",
            [],
        )
        .unwrap();

        root
    }

    async fn send_json(
        app: &Router,
        method: Method,
        uri: &str,
        body: Option<serde_json::Value>,
        api_key: Option<&str>,
    ) -> (StatusCode, axum::http::HeaderMap, serde_json::Value) {
        let mut req_builder = Request::builder().method(method).uri(uri);
        if let Some(k) = api_key {
            req_builder = req_builder.header("x-api-key", k);
        }
        let req = match body {
            Some(v) => req_builder
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(v.to_string()))
                .unwrap(),
            None => req_builder.body(Body::empty()).unwrap(),
        };
        let resp = app.clone().oneshot(req).await.unwrap();
        let status = resp.status();
        let headers = resp.headers().clone();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let json = serde_json::from_slice(&bytes)
            .unwrap_or_else(|_| serde_json::Value::String(String::from_utf8_lossy(&bytes).into()));
        (status, headers, json)
    }

    #[tokio::test]
    async fn http_endpoints_auth_ui_and_validation() {
        let bundle_dir = build_synthetic_bundle("http_all");
        let engine = Arc::new(RecommenderEngine::load(&bundle_dir).unwrap());
        engine.wait_search_index();

        // 1) Auth-enabled router WITH --ui
        let app = build_router(
            AppState {
                engine: engine.clone(),
                api_key: Some(Arc::new("secret-key".into())),
            },
            true,
        );

        // /health and /ready bypass API key and attach Server-Timing
        let (st, hdrs, health_json) = send_json(&app, Method::GET, "/health", None, None).await;
        assert_eq!(st, StatusCode::OK);
        assert!(hdrs.contains_key("server-timing"));
        assert_eq!(health_json["auth_enabled"], true);
        assert_eq!(health_json["bundle"]["recordings"], 4);

        let (st, _, _) = send_json(&app, Method::GET, "/ready", None, None).await;
        assert_eq!(st, StatusCode::OK);

        // UI route / bypasses API key and serves HTML; unknown /v1/* still returns 404 (not SPA index.html)
        let (st, hdrs, _) = send_json(&app, Method::GET, "/", None, None).await;
        assert_eq!(st, StatusCode::OK);
        assert!(
            hdrs.get(header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("")
                .contains("text/html")
        );
        let (st, _, _) = send_json(
            &app,
            Method::GET,
            "/v1/does-not-exist",
            None,
            Some("secret-key"),
        )
        .await;
        assert_eq!(st, StatusCode::NOT_FOUND);

        // /v1/* enforces API key (missing or wrong -> 401; X-API-Key or Bearer -> 200)
        // GET /v1/openapi.yaml is public (unauthenticated even when api_key is set)
        let req = Request::builder()
            .method(Method::GET)
            .uri("/v1/openapi.yaml")
            .body(Body::empty())
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(resp
            .headers()
            .get(header::CONTENT_TYPE)
            .unwrap()
            .to_str()
            .unwrap()
            .contains("application/yaml"));
        let yaml_bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let yaml_str = std::str::from_utf8(&yaml_bytes).unwrap();
        assert!(yaml_str.contains("openapi: 3.1.0"));
        assert!(yaml_str.contains("/v1/profile/build"));

        let (st, _, _) = send_json(&app, Method::GET, "/v1/genres", None, None).await;
        assert_eq!(st, StatusCode::UNAUTHORIZED);
        let (st, _, _) = send_json(&app, Method::GET, "/v1/genres", None, Some("wrong")).await;
        assert_eq!(st, StatusCode::UNAUTHORIZED);
        let (st, _, genres_json) =
            send_json(&app, Method::GET, "/v1/genres", None, Some("secret-key")).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(genres_json["genres"].as_array().unwrap().len(), 2);

        // Authorization: Bearer also works
        let bearer_req = Request::builder()
            .method(Method::GET)
            .uri("/v1/genres")
            .header(header::AUTHORIZATION, "Bearer secret-key")
            .body(Body::empty())
            .unwrap();
        let bearer_resp = app.clone().oneshot(bearer_req).await.unwrap();
        assert_eq!(bearer_resp.status(), StatusCode::OK);

        // GET /v1/search (artist, release_group, recording, invalid type -> 400)
        let (st, _, s_art) = send_json(
            &app,
            Method::GET,
            "/v1/search?type=artist&q=slow&limit=5",
            None,
            Some("secret-key"),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(s_art["items"][0]["artist_mbid"], ART_2);

        let (st, _, s_rg) = send_json(
            &app,
            Method::GET,
            "/v1/search?type=release_group&q=loveless&limit=5",
            None,
            Some("secret-key"),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(s_rg["items"][0]["release_group_mbid"], RG_1);

        let (st, _, s_rec) = send_json(
            &app,
            Method::GET,
            "/v1/search?type=recording&q=when%20you%20sleep&limit=5",
            None,
            Some("secret-key"),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(s_rec["items"][0]["recording_mbid"], REC_1);

        let (st, _, _) = send_json(
            &app,
            Method::GET,
            "/v1/search?type=bogus&q=slow",
            None,
            Some("secret-key"),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);

        // POST /v1/resolve (ISRC, UPC, artist name, genre, missing)
        let (st, _, res_json) = send_json(
            &app,
            Method::POST,
            "/v1/resolve",
            Some(serde_json::json!({
                "queries": [
                    {"type": "recording", "value": "GB01A9100001"},
                    {"type": "release_group", "value": "888880730831"},
                    {"type": "artist", "value": "Slowdive"},
                    {"type": "genre", "value": "shoegaze"},
                    {"type": "artist", "value": "Nonexistent Band"}
                ]
            })),
            Some("secret-key"),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let results = res_json["results"].as_array().unwrap();
        assert_eq!(results[0]["canonical_mbid"], REC_1);
        assert_eq!(results[1]["canonical_mbid"], RG_2);
        assert_eq!(results[2]["canonical_mbid"], ART_2);
        assert_eq!(results[3]["resolved"], true);
        assert_eq!(results[4]["resolved"], false);

        // GET /v1/similar/recordings + 404 on unknown
        let (st, _, sim_json) = send_json(
            &app,
            Method::GET,
            &format!("/v1/similar/recordings?id={REC_1}&limit=3"),
            None,
            Some("secret-key"),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(sim_json["recordings"][0]["recording_mbid"], REC_2);

        let (st, _, unk_json) = send_json(
            &app,
            Method::GET,
            "/v1/similar/recordings?id=not-a-real-id",
            None,
            Some("secret-key"),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(unk_json["recordings"].as_array().unwrap().is_empty());
        assert_eq!(unk_json["unresolved_seeds"].as_array().unwrap().len(), 1);

        // POST /v1/recommend/recordings with audio_filters + negative steering
        let (st, _, rec_json) = send_json(
            &app,
            Method::POST,
            "/v1/recommend/recordings",
            Some(serde_json::json!({
                "artists": [{"value": "My Bloody Valentine", "weight": 1.0}],
                "genres": [{"value": "jazz", "weight": -1.0}],
                "audio_filters": {"min_tempo": 95.0, "max_tempo": 125.0},
                "limit": 5
            })),
            Some("secret-key"),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let recs = rec_json["recordings"].as_array().unwrap();
        assert!(!recs.is_empty());
        for r in recs {
            let tempo = r["audio_features"]["tempo"].as_f64().unwrap();
            assert!((95.0..=125.0).contains(&tempo));
        }

        // POST /v1/recommend/release-groups: era filtering (excludes 1976 RG_3) + 400 on inverted range
        let (st, _, rg_json) = send_json(
            &app,
            Method::POST,
            "/v1/recommend/release-groups",
            Some(serde_json::json!({
                "genres": [{"value": "shoegaze", "weight": 1.0}],
                "release_year_min": 1990,
                "release_year_max": 1995,
                "limit": 10
            })),
            Some("secret-key"),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let rgs = rg_json["release_groups"].as_array().unwrap();
        assert!(!rgs.is_empty());
        assert!(
            rgs.iter().all(|rg| rg["release_group_mbid"] != RG_3),
            "1976 release group RG_3 should be excluded by 1990..1995 filter"
        );

        let (st, _, _) = send_json(
            &app,
            Method::POST,
            "/v1/recommend/release-groups",
            Some(serde_json::json!({
                "genres": [{"value": "shoegaze", "weight": 1.0}],
                "release_year_min": 2005,
                "release_year_max": 1995
            })),
            Some("secret-key"),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);

        // POST /v1/recommend/artists & /v1/recommend/next
        let (st, _, art_json) = send_json(
            &app,
            Method::POST,
            "/v1/recommend/artists",
            Some(serde_json::json!({
                "artists": [{"value": "My Bloody Valentine", "weight": 1.0}],
                "limit": 5
            })),
            Some("secret-key"),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(!art_json["artists"].as_array().unwrap().is_empty());

        let (st, _, next_json) = send_json(
            &app,
            Method::POST,
            "/v1/recommend/next",
            Some(serde_json::json!({
                "recent_recordings": [REC_1],
                "skipped_recordings": [REC_3],
                "limit": 5
            })),
            Some("secret-key"),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(!next_json["recordings"].as_array().unwrap().is_empty());

        // POST /v1/rerank/{recordings,release-groups,artists}
        // Pass REC_3 (jazz) before REC_2 (shoegaze, via ISRC) + duplicate + unknown;
        // seeded with shoegaze -> REC_2 must rank #1, unknown goes to unresolved_candidates.
        let (st, _, rr_rec) = send_json(
            &app,
            Method::POST,
            "/v1/rerank/recordings",
            Some(serde_json::json!({
                "candidates": [REC_3, "GB01A9300002", REC_2, "not-a-real-recording"],
                "genres": [{"value": "shoegaze", "weight": 1.0}]
            })),
            Some("secret-key"),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let rr_recs = rr_rec["recordings"].as_array().unwrap();
        assert_eq!(rr_recs.len(), 2);
        assert_eq!(rr_recs[0]["recording_mbid"], REC_2);
        assert_eq!(rr_recs[1]["recording_mbid"], REC_3);
        assert_eq!(
            rr_rec["unresolved_candidates"].as_array().unwrap(),
            &[serde_json::json!("not-a-real-recording")]
        );

        let (st, _, rr_rg) = send_json(
            &app,
            Method::POST,
            "/v1/rerank/release-groups",
            Some(serde_json::json!({
                "candidates": [RG_3, "887830015998", "unknown-upc"],
                "artists": [{"value": "Slowdive", "weight": 1.0}]
            })),
            Some("secret-key"),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(rr_rg["release_groups"][0]["release_group_mbid"], RG_1);
        assert_eq!(rr_rg["unresolved_candidates"].as_array().unwrap().len(), 1);

        let (st, _, rr_art) = send_json(
            &app,
            Method::POST,
            "/v1/rerank/artists",
            Some(serde_json::json!({
                "candidates": ["Ryo Fukui", "My Bloody Valentine"],
                "genres": [{"value": "shoegaze", "weight": 1.0}]
            })),
            Some("secret-key"),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(rr_art["artists"][0]["artist_mbid"], ART_1);

        // Guardrail: >2000 candidates -> 400 BAD_REQUEST
        let too_many: Vec<&str> = vec![REC_1; 2001];
        let (st, _, _) = send_json(
            &app,
            Method::POST,
            "/v1/rerank/recordings",
            Some(serde_json::json!({
                "candidates": too_many,
                "genres": [{"value": "shoegaze", "weight": 1.0}]
            })),
            Some("secret-key"),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);

        // POST /v1/profile/build + seedless "For You" + personalized rerank + dim-mismatch 400
        let (st, _, prof_json) = send_json(
            &app,
            Method::POST,
            "/v1/profile/build",
            Some(serde_json::json!({
                "release_groups": [{"value": RG_1, "weight": 2.0}, {"value": RG_3, "weight": 1.0}],
                "recordings": [{"value": REC_1, "weight": 1.0}],
                "artists": [{"value": "NotARealArtist", "weight": 1.0}],
                "k": 2
            })),
            Some("secret-key"),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(prof_json["resolved_count"], 3);
        assert_eq!(prof_json["unresolved_count"], 1);
        let profile = prof_json["profile"].clone();
        assert!(!profile["centers"].as_array().unwrap().is_empty());

        // Seedless "For You" recommendations using only the TasteProfile
        let (st, _, fy_json) = send_json(
            &app,
            Method::POST,
            "/v1/recommend/release-groups",
            Some(serde_json::json!({
                "profile": profile,
                "limit": 5
            })),
            Some("secret-key"),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(!fy_json["release_groups"].as_array().unwrap().is_empty());

        // Seedless rerank using only the TasteProfile
        let (st, _, fy_rr) = send_json(
            &app,
            Method::POST,
            "/v1/rerank/artists",
            Some(serde_json::json!({
                "candidates": ["Ryo Fukui", "My Bloody Valentine"],
                "profile": profile
            })),
            Some("secret-key"),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(fy_rr["artists"].as_array().unwrap().len(), 2);

        // Personalized /v1/recommend/next with profile + audio_filters
        let (st, _, next_prof) = send_json(
            &app,
            Method::POST,
            "/v1/recommend/next",
            Some(serde_json::json!({
                "recent_recordings": [REC_1],
                "profile": profile,
                "personalization": 0.3,
                "audio_filters": {"tempo_min": 60.0, "tempo_max": 200.0},
                "limit": 5
            })),
            Some("secret-key"),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(next_prof["recordings"].is_array());

        // Mismatched profile dim -> 400 BAD_REQUEST
        let (st, _, _) = send_json(
            &app,
            Method::POST,
            "/v1/recommend/recordings",
            Some(serde_json::json!({
                "profile": {"model_version": "synthetic-test", "dim": 999, "centers": [{"weight": 1.0, "vector": [0.0]}]}
            })),
            Some("secret-key"),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);

        // Mismatched profile model_version -> 400 BAD_REQUEST
        let (st, _, _) = send_json(
            &app,
            Method::POST,
            "/v1/recommend/recordings",
            Some(serde_json::json!({
                "profile": {"model_version": "stale-v0", "dim": 16, "centers": [{"weight": 1.0, "vector": vec![0.0; 16]}]}
            })),
            Some("secret-key"),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);

        // Unresolved seed + valid profile must NOT silently fall back to seedless "For You"
        let (st, _, unres_prof) = send_json(
            &app,
            Method::POST,
            "/v1/recommend/release-groups",
            Some(serde_json::json!({
                "release_groups": [{"value": "DefinitelyNotARealAlbumMBID", "weight": 1.0}],
                "profile": profile
            })),
            Some("secret-key"),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(unres_prof["release_groups"].as_array().unwrap().is_empty());
        assert_eq!(unres_prof["unresolved_seeds"].as_array().unwrap().len(), 1);

        // Out-of-range profile item weight -> 400 BAD_REQUEST
        let (st, _, _) = send_json(
            &app,
            Method::POST,
            "/v1/profile/build",
            Some(serde_json::json!({
                "release_groups": [{"value": RG_1, "weight": 100.0}]
            })),
            Some("secret-key"),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);

        // Embedded low-level row scoring & index helpers work identically with LoadOptions::embedded
        let emb_engine = RecommenderEngine::load_with_options(
            &bundle_dir,
            &LoadOptions::embedded(tacet_rec::OnnxLifecycle::IdleUnload(
                std::time::Duration::from_secs(60),
            )),
        )
        .unwrap();
        let (_, rec1_idx) = emb_engine.resolve_track_index(REC_1).unwrap();
        let (_, rec3_idx) = emb_engine.resolve_track_index(REC_3).unwrap();
        let (_, rg1_idx) = emb_engine.resolve_album_index("887830015998").unwrap();
        let (_, art1_idx) = emb_engine
            .resolve_artist_index("My Bloody Valentine")
            .unwrap();
        assert!(emb_engine.resolve_genre_index("shoegaze").is_some());
        assert_eq!(emb_engine.album_embedding(rg1_idx).len(), emb_engine.dim);
        assert_eq!(emb_engine.artist_embedding(art1_idx).len(), emb_engine.dim);

        let query = emb_engine
            .resolve_query(
                &[tacet_rec::SeedSpec {
                    entity_type: tacet_rec::SeedType::Genre,
                    value: "shoegaze".into(),
                    weight: 1.0,
                }],
                &[],
            )
            .unwrap();
        let row_scores = emb_engine.score_table_rows(
            tacet_rec::EntityTable::Recording,
            &[rec3_idx, rec1_idx],
            &query,
            &tacet_rec::RerankOptions::default(),
        );
        assert_eq!(row_scores.scores.len(), 2);
        assert!(row_scores.scores[1] > row_scores.scores[0]);
        assert!(row_scores.bg_std > 0.0);
        // Out-of-bounds indices never panic
        assert_eq!(emb_engine.album_embedding(999_999).len(), emb_engine.dim);
        let oob = emb_engine.score_table_rows(
            tacet_rec::EntityTable::Recording,
            &[rec1_idx, 999_999],
            &query,
            &tacet_rec::RerankOptions::default(),
        );
        assert_eq!(oob.scores.len(), 2);
        assert!(oob.scores[0].is_finite());
        assert_eq!(oob.scores[1], f32::NEG_INFINITY);
        emb_engine.evict_idle_onnx();

        // 2) Router with --ui disabled returns 404 on /
        let api_only = build_router(
            AppState {
                engine,
                api_key: None,
            },
            false,
        );
        let (st, _, _) = send_json(&api_only, Method::GET, "/", None, None).await;
        assert_eq!(st, StatusCode::NOT_FOUND);

        let _ = std::fs::remove_dir_all(&bundle_dir);
    }
}
