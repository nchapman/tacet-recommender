pub mod acarec;
pub mod ann;
pub mod embeddings;
pub mod engine;
pub mod error;
pub mod hygiene;
pub mod ids;
pub mod math;
pub mod npy;
pub mod search;
pub mod sqlite;
pub mod types;
pub mod vibe;

pub use engine::{LoadOptions, RecommenderEngine};
pub use error::{RecError, Result};
pub use types::*;

use std::sync::OnceLock;

static ORT_ENV: OnceLock<ort::environment::Environment> = OnceLock::new();

pub(crate) fn shared_ort_env() -> Result<&'static ort::environment::Environment> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }
    let env = ort::init()
        .with_execution_providers([ort::ep::CPU::default().build()])
        .build()
        .map_err(|e| RecError::Onnx(format!("ort::init failed: {e}")))?;
    let _ = ORT_ENV.set(env);
    Ok(ORT_ENV.get().expect("initialized"))
}
