use thiserror::Error;

#[derive(Debug, Error)]
pub enum MetalError {
    #[error("no Metal GPU device available")]
    NoDevice,
    #[error("failed to create Metal command queue")]
    CommandQueueCreation,
    #[error("failed to create Metal command buffer")]
    CommandBufferCreation,
    #[error("failed to create Metal compute command encoder")]
    ComputeEncoderCreation,
    #[error("Metal buffer allocation failed (size={size} bytes)")]
    BufferAllocation { size: usize },
    #[error("pointer {addr:#x} is not aligned to {page_size}-byte page boundary")]
    Alignment { addr: usize, page_size: usize },
    #[error("tensor range [{offset}..{end}] exceeds backing size {total_len} or maxBufferLength {max_buffer_len}")]
    RangeOutOfBounds {
        offset: usize,
        end: usize,
        total_len: usize,
        max_buffer_len: usize,
    },
    #[error("Metal shader library compilation failed for {library}: {message}")]
    ShaderCompile { library: &'static str, message: String },
    #[error("Metal function '{name}' specialization failed: {message}")]
    FunctionLookup { name: String, message: String },
    #[error("Metal compute pipeline creation failed for '{name}': {message}")]
    PipelineCreation { name: String, message: String },
    #[error("Metal residency set creation failed: {message}")]
    ResidencySet { message: String },
    #[error("Metal command buffer execution failed (status={status}): {message}")]
    CommandExecution { status: usize, message: String },
    #[error("unsupported or invalid quant type id: {0}")]
    UnsupportedQuantType(u32),
    #[error("invalid kernel parameters: {0}")]
    InvalidParams(String),
}

impl MetalError {
    /// The GPU could not make the needed memory resident (or allocate it).
    pub fn is_out_of_memory(&self) -> bool {
        match self {
            Self::BufferAllocation { .. } => true,
            // `MTLCommandBufferErrorOutOfMemory`, e.g. "Insufficient Memory
            // (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)".
            Self::CommandExecution { message, .. } => {
                message.contains("ErrorOutOfMemory") || message.contains("Insufficient Memory")
            }
            _ => false,
        }
    }
}
