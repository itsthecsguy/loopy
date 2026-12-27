use loopy_core::CoreError;
use loopy_gguf::GgufError;
#[cfg(any(target_os = "macos", target_os = "ios"))]
use loopy_metal::MetalError;
#[cfg(not(any(target_os = "macos", target_os = "ios")))]
use loopy_cuda::CudaError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("gguf error: {0}")]
    Gguf(#[from] GgufError),

    #[error("core error: {0}")]
    Core(#[from] CoreError),

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    #[error("metal error: {0}")]
    Metal(#[from] MetalError),

    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    #[error("cuda error: {0}")]
    Cuda(#[from] CudaError),

    #[error("invalid engine configuration: {0}")]
    InvalidConfig(String),

    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("missing or incompatible tensor '{name}': {reason}")]
    TensorError { name: String, reason: String },

    #[error("unsupported model variant or operation: {0}")]
    Unsupported(String),

    #[error("generation cancelled")]
    Cancelled,
}

impl EngineError {
    /// The GPU ran out of memory, so a setup that needs less may still work.
    pub fn is_out_of_memory(&self) -> bool {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        if let Self::Metal(e) = self {
            return e.is_out_of_memory();
        }
        false
    }
}

pub type Result<T> = std::result::Result<T, EngineError>;
