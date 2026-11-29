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
