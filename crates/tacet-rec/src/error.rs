use thiserror::Error;

#[derive(Debug, Error)]
pub enum RecError {
    #[error("invalid request: {0}")]
    InvalidRequest(String),

    #[error("not found: {0}")]
    NotFound(String),

    #[error("bundle load error: {0}")]
    Bundle(String),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    #[error("onnx runtime error: {0}")]
    Onnx(String),
}

pub type Result<T> = std::result::Result<T, RecError>;
