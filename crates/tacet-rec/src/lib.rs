//! Pure-Rust, stateless, MusicBrainz-native music recommendation engine.
//!
//! `tacet-rec` loads a self-contained, memory-mapped model bundle (embeddings,
//! binary HNSW indexes, SQLite metadata, artist relationship graph, and optional
//! ONNX encoders for natural-language vibe search and ACARec cold-start projection)
//! and serves sub-20 ms recommendations on CPU with zero Python runtime or user database.
//!
//! # Core Capabilities
//! - **Catalog similarity & multi-seed recommendations**: [`RecommenderEngine::similar_recordings`],
//!   [`RecommenderEngine::similar_release_groups`], [`RecommenderEngine::similar_artists`],
//!   [`RecommenderEngine::recommend_recordings`], [`RecommenderEngine::recommend_release_groups`],
//!   [`RecommenderEngine::recommend_artists`], and [`RecommenderEngine::recommend_next`].
//! - **Candidate reranking**: [`RecommenderEngine::rerank_recordings`],
//!   [`RecommenderEngine::rerank_release_groups`], and [`RecommenderEngine::rerank_artists`]
//!   score caller-supplied candidate lists (e.g., a user's library or search results).
//! - **Stateless multi-interest personalization**: [`RecommenderEngine::build_profile`] clusters
//!   a user's library items via weighted spherical k-means into a compact, client-held
//!   [`TasteProfile`] that powers seedless "For You" recommendations and adaptive seeded
//!   personalization with zero server-side user state.
//! - **Catalog search & ID resolution**: [`RecommenderEngine::search`] for fast autocomplete
//!   and [`RecommenderEngine::resolve_batch`] for batch MBID/ISRC/UPC/name lookup.
//! - **Embedded row scoring**: [`RecommenderEngine::resolve_query`] and
//!   [`RecommenderEngine::score_table_rows`] for zero-copy scoring inside host applications.
//!
//! # Quick Example
//! ```no_run
//! use std::path::Path;
//! use tacet_rec::{
//!     BuildProfileOptions, RecommenderEngine, ReleaseGroupRecommendOptions, SeedSpec, SeedType,
//! };
//!
//! let engine = RecommenderEngine::load(Path::new("./bundles/0.8.4-lite"))?;
//!
//! // Build a client-held multi-interest TasteProfile from a user's library albums
//! let library = vec![
//!     SeedSpec { entity_type: SeedType::Artist, value: "Fishmans".into(), weight: 1.0 },
//!     SeedSpec { entity_type: SeedType::Artist, value: "Ryo Fukui".into(), weight: 1.0 },
//! ];
//! let built = engine.build_profile(&library, &BuildProfileOptions::default())?;
//!
//! // Seedless "For You" album recommendations using only the profile
//! let opts = ReleaseGroupRecommendOptions {
//!     profile: Some(built.profile),
//!     limit: 10,
//!     ..Default::default()
//! };
//! let recs = engine.recommend_release_groups(&[], &[], &opts)?;
//! println!("Top recommendation: {:?}", recs.release_groups.first());
//! # Ok::<(), tacet_rec::RecError>(())
//! ```

pub mod acarec;
pub mod ann;
pub mod embeddings;
pub mod engine;
pub mod error;
pub mod hygiene;
pub mod ids;
pub mod math;
pub mod npy;
pub mod profile;
pub mod search;
pub mod sqlite;
pub mod types;
pub mod vibe;

pub use engine::{
    EntityTable, LoadOptions, OnnxLifecycle, RecommenderEngine, ResolvedQuery, TableRowScores,
};
pub use error::{RecError, Result};
pub use types::*;

use std::sync::OnceLock;

static ORT_ENV: OnceLock<ort::environment::Environment> = OnceLock::new();

/// Initialize or register a shared process-wide ONNX Runtime environment.
/// Returns `true` if `env` was installed, `false` if one was already initialized.
pub fn set_shared_ort_env(env: ort::environment::Environment) -> bool {
    ORT_ENV.set(env).is_ok()
}

/// Return the shared process-wide ONNX Runtime environment, initializing it on first call.
pub fn shared_ort_env() -> Result<&'static ort::environment::Environment> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }
    let env = ort::init()
        .with_name("tacet-rec")
        .with_execution_providers([ort::ep::CPU::default().build()])
        .build()
        .map_err(|e| RecError::Onnx(format!("ort::init failed: {e}")))?;
    let _ = ORT_ENV.set(env);
    Ok(ORT_ENV.get().expect("initialized"))
}

#[cfg(target_os = "macos")]
pub(crate) fn trim_os_allocator() {
    unsafe extern "C" {
        fn malloc_zone_pressure_relief(zone: *mut std::ffi::c_void, goal: usize) -> usize;
    }
    unsafe {
        malloc_zone_pressure_relief(std::ptr::null_mut(), 0);
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
pub(crate) fn trim_os_allocator() {
    unsafe extern "C" {
        fn malloc_trim(pad: usize) -> i32;
    }
    unsafe {
        malloc_trim(0);
    }
}

#[cfg(not(any(target_os = "macos", all(target_os = "linux", target_env = "gnu"))))]
pub(crate) fn trim_os_allocator() {}
