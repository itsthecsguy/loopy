#![cfg(any(target_os = "macos", target_os = "ios"))]

pub mod buffer;
pub mod command;
pub mod device;
pub mod error;
pub mod io;
/// Splits the wall time of a forward pass into GPU, driver, storage and CPU parts.
pub mod pass_trace;
pub mod kernels;
pub mod pipeline;
pub mod sysmem;
/// Qwen4 non-weight kernels (agent OPS). See docs/qwen4_metal_port.md.
pub mod qwen4_ops;
/// Qwen4 weight kernels (agent QUANT). See docs/qwen4_metal_port.md.
pub mod qwen4_quant;
/// Dense quantized matmuls on the GPU neural accelerators (Apple10 and later).
pub mod q4q_nax;
/// Inkling 2 non-weight kernels.
pub mod inkling2_ops;
/// Inkling 2 weight kernels.
pub mod inkling2_quant;
/// Inkling 2 DSpark speculative drafter kernels.
pub mod inkling2_dspark;
/// Muse Glimmer 1.5 target non-weight kernels.
pub mod glimmer_ops;
/// Muse Glimmer 1.5 DFlash-2 speculative drafter kernels.
pub mod glimmer_dflash2;
/// EXL3 procedural trellis (`mul1`, K1.5..K4) and HAD128_IQ2_XXS Metal 3.2 + Metal 4 NAX kernels.
pub mod exl3_trellis;

pub use buffer::{align_down, align_up, mmap_advise, BufferView, MetalBuffer, MmapAdvice, MmapWeightBacking};
pub use command::{CommandBatch, CommandTiming, PendingCommandBatch, PreparedCommandBatch, ProfileReport, StageStats};
pub use device::{MetalDevice, ResidencySet};
pub use error::MetalError;
pub use io::{EventChain, MetalIoBatch, MetalIoFileHandle, MetalIoQueue, MetalSharedEvent};
pub use kernels::{
    ArgmaxAppendParams, ArgmaxStage2Params, AssistantPreProjParams, AssistantQNormRopeParams,
    AssistantShortlistParams, AttnParams, BatchedAttnParams, BatchedQkNormRopeParams,
    CopySliceParams, EmbedIndirectParams,
    EmbedParams, IndirectDispatchArgs, LmHeadParams, LoopyKernels, MlpGateUpParams,
    MoeGroupedParams, MoePlan, MoePrefillPlan, MoePrefillRouterParams, MoePrefillTile,
    MoeReduceParams, MoeRoute, MoeRouterParams, PackedLinearParams, PackedMoeGroupedParams,
    PackedMoeQ4_0View, PackedQ4_0View, PackedQ6KView, PackedQkvParams, PrefillGemmParams,
    QkNormRopeParams, QkvProjParams, QuantGemvParams, RmsNormAddResScaleParams, RmsNormParams,
    ScaleAddResParams, LM_ARGMAX_ROWS_PER_TG, LM_PACKED_ROWS_PER_TG, MOE_MAX_EXPERTS,
    MOE_MAX_TOP_K, MOE_MAX_VERIFY_TOKENS, MOE_PLAN_MAX_TOKENS, MOE_PREFILL_MAX_PAIRS,
};
pub use pass_trace::{LayerSpan, PassSplit, PassTrace};
pub use exl3_trellis::{Exl3Backend, Exl3Kernels, Exl3Mat, Exl3Nax, Exl3Rate};
pub use pipeline::{PipelineCache, PipelineKey, QuantType, ShaderSuite};
