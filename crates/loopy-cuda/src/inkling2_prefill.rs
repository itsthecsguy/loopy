//! Rust side of the Inkling 2 fast prefill kernel ABI. Every struct mirrors
//! `kernels/inkling2_prefill_api.h` field for field. Pointers are device addresses as `u64`.
//! The kernels copy the argument structs by value at launch, so callers may drop them right
//! after a call returns.

use crate::device::CudaStream;
use crate::error::Result;
use crate::ffi::check_cuda;
use crate::inkling2::Ink2Mat;

pub const INK2PF_MAX_STATES: usize = 8;
pub const INK2PF_MAX_COLS: usize = 8;
pub const INK2PF_MAX_TOPK: usize = 16;
pub const INK2PF_MAX_EXPERTS: usize = 256;
pub const INK2PF_MAX_CONV: usize = 8;
pub const INK2PF_MAX_GQA: usize = 4;
pub const INK2PF_MAX_HIST_SEGS: usize = 4;
/// Weight matrices that share one activation in a dense GEMM launch.
pub const INK2PF_MAX_SEGS: usize = 8;
/// MoE tile classes of 16, 32, 64 and 128 pairs.
pub const INK2PF_N_CLASSES: usize = 4;
/// Weight rows per GEMM tile.
pub const INK2PF_BM: usize = 128;
/// Expert channels per gate/up tile of the fused SiTU epilogue.
pub const INK2PF_SITU_ROWS: usize = 64;

pub const INK2PF_FMT_F32: u32 = 0;
pub const INK2PF_FMT_Q8_0: u32 = 1;
pub const INK2PF_FMT_NVFP4: u32 = 2;
pub const INK2PF_FMT_BF16: u32 = 3;

pub const INK2PF_ACT_INT16: u32 = 0;
pub const INK2PF_ACT_FP4: u32 = 1;
pub const INK2PF_ACT_FP4X2: u32 = 2;
pub const INK2PF_ACT_INT8: u32 = 3;
pub const INK2PF_ACT_BF16: u32 = 4;
pub const INK2PF_ACT_BF16_SPLIT: u32 = 5;

pub const INK2PF_PREP_INT16: u32 = 1;
pub const INK2PF_PREP_FP4: u32 = 2;
pub const INK2PF_PREP_BF16: u32 = 4;
pub const INK2PF_PREP_F32: u32 = 8;
pub const INK2PF_PREP_INT8: u32 = 16;

pub const INK2PF_EPI_STORE: u32 = 0;
pub const INK2PF_EPI_SITU: u32 = 1;
pub const INK2PF_EPI_ARGMAX: u32 = 2;

pub const INK2PF_MM_SF_SWAP: u32 = 1;
pub const INK2PF_MM_PERSIST: u32 = 2;
pub const INK2PF_MM_CURSOR1: u32 = 4;
pub const INK2PF_MM_BN64: u32 = 8;
pub const INK2PF_MM_BN16: u32 = 16;
pub const INK2PF_MM_BN128: u32 = 32;

pub const INK2PF_BEPI_STORE: u32 = 0;
pub const INK2PF_BEPI_SPLIT: u32 = 1;
pub const INK2PF_BEPI_CTRL: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2PfEmbedArgs {
    pub embd: Ink2Mat,
    pub tokens: u64,
    pub gamma: u64,
    pub out: u64,
    pub n_tok: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2PfMixCol {
    pub states: [u64; INK2PF_MAX_STATES],
    pub cur: u64,
    pub query: u64,
    pub out: u64,
    pub push: u64,
    pub n_states: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2PfMixArgs {
    pub col: [Ink2PfMixCol; INK2PF_MAX_COLS],
    pub n_col: u32,
    pub n_tok: u32,
    pub d: u32,
    pub pad: u32,
}

/// Activation encoding of a quantized GEMM input. See `Ink2PfAct` in the header.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2PfAct {
    pub q: u64,
    pub q2: u64,
    pub scale: u64,
    pub scale2: u64,
    pub gscale: u64,
    pub kind: u32,
    pub gconst: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2PfPrepArgs {
    pub x: u64,
    pub x2: u64,
    pub gamma: u64,
    pub out_f32: u64,
    pub bf_hi: u64,
    pub bf_lo: u64,
    pub a_int: Ink2PfAct,
    pub a_fp4: Ink2PfAct,
    pub n_tok: u32,
    pub d: u32,
    pub norm: u32,
    pub flags: u32,
    pub eps: f32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2PfPrepMultiArgs {
    pub item: [Ink2PfPrepArgs; 3],
    pub n_items: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2PfSeg {
    pub w: Ink2Mat,
    pub out: u64,
    pub ldo: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2PfMmArgs {
    pub seg: [Ink2PfSeg; INK2PF_MAX_SEGS],
    pub act: Ink2PfAct,
    pub act_out: Ink2PfAct,
    pub plan: u64,
    pub gather: u64,
    pub part: u64,
    pub part_cap: u64,
    pub n_seg: u32,
    pub n_tok: u32,
    pub rows_per_expert: u32,
    pub epi: u32,
    pub sm_count: u32,
    pub fp4_flags: u32,
    pub situ_beta: f32,
    pub situ_lb: f32,
}

/// Header of the MoE plan buffer. Three `u32` arrays of `total` entries follow it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2PfPlan {
    pub n_tiles: [u32; INK2PF_N_CLASSES],
    pub cap: [u32; INK2PF_N_CLASSES],
    pub off: [u32; INK2PF_N_CLASSES],
    pub n_pairs: u32,
    pub total: u32,
    pub cursor: [u32; 2],
}

const _: () = assert!(
    size_of::<Ink2PfPlan>() == crate::inkling2_prefill_host::MOE_PLAN_HEADER_BYTES
);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2PfRouteArgs {
    pub logits: u64,
    pub sel_bias: u64,
    pub sel: u64,
    pub weight: u64,
    pub plan: u64,
    pub pair_tok: u64,
    pub slot_pos: u64,
    pub n_tok: u32,
    pub n_exp: u32,
    pub topk: u32,
    pub max_tiles: u32,
    pub w_scale: f32,
    pub bn_uniform: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2PfBgemmArgs {
    pub w: Ink2Mat,
    pub w2: Ink2Mat,
    pub x_hi: u64,
    pub x_lo: u64,
    pub out: u64,
    pub out_lo: u64,
    pub cur: u64,
    pub msg: u64,
    pub part: u64,
    pub part_cap: u64,
    pub trans: u32,
    pub m: u32,
    pub k: u32,
    pub n_tok: u32,
    pub ldo: u32,
    pub epi: u32,
    pub sm_count: u32,
    /// Row stride of `x_hi` and `x_lo` in elements, 0 = `k`. A multiple of 32 with zero columns
    /// past `k`.
    pub ldx: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2PfCombineArgs {
    pub y: u64,
    pub slot_pos: u64,
    pub weight: u64,
    pub out: u64,
    pub n_tok: u32,
    pub topk: u32,
    pub d: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2PfCtrlBatchArgs {
    pub down: [Ink2Mat; 3],
    pub gain_t: [Ink2Mat; 3],
    pub forget_t: [Ink2Mat; 3],
    pub cur: [u64; 3],
    pub msg: [u64; 3],
    pub out: [u64; 3],
    pub bf_ctrl_hi: u64,
    pub bf_ctrl_lo: u64,
    pub bf_g_hi: u64,
    pub bf_g_lo: u64,
    pub part: u64,
    pub part_cap: u64,
    pub n_ctrl: u32,
    pub m_rank: u32,
    pub d: u32,
    pub n_tok: u32,
    pub ldx: u32,
    pub sm_count: u32,
    pub eps: f32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2PfCombineConvArgs {
    pub y: u64,
    pub slot_pos: u64,
    pub weight: u64,
    pub conv_w: u64,
    pub hist: u64,
    pub resid: u64,
    pub out: u64,
    pub moe_out: u64,
    pub n_tok: u32,
    pub topk: u32,
    pub d: u32,
    pub conv_k: u32,
    pub hist_rows: u32,
    pub hist_stride: u32,
    pub hist_off: u32,
    pub pos0: u32,
    pub scale: f32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2PfConvArgs {
    pub y: u64,
    pub conv_w: u64,
    pub hist: u64,
    pub resid: u64,
    pub out: u64,
    pub n_tok: u32,
    pub n: u32,
    pub conv_k: u32,
    pub hist_rows: u32,
    pub hist_stride: u32,
    pub hist_off: u32,
    pub pos0: u32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2PfHistArgs {
    pub src: [u64; INK2PF_MAX_HIST_SEGS],
    pub n: [u32; INK2PF_MAX_HIST_SEGS],
    pub off: [u32; INK2PF_MAX_HIST_SEGS],
    pub hist: u64,
    pub n_seg: u32,
    pub n_tok: u32,
    pub hist_rows: u32,
    pub hist_stride: u32,
    pub pos0: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2PfAttnArgs {
    pub q_raw: u64,
    pub k_raw: u64,
    pub v_raw: u64,
    pub r_raw: u64,
    pub sink: u64,
    pub gate_raw: u64,
    pub k_taps: u64,
    pub v_taps: u64,
    pub q_clip: u64,
    pub rel_clip: u64,
    pub k_conv_w: u64,
    pub v_conv_w: u64,
    pub rel_bias: u64,
    pub kv_k: u64,
    pub kv_v: u64,
    pub hist: u64,
    pub kc: u64,
    pub vc: u64,
    pub out: u64,
    pub n_tok: u32,
    pub pos0: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub rel_dim: u32,
    pub extent: u32,
    pub window: u32,
    pub kv_cap: u32,
    pub hist_rows: u32,
    pub hist_stride: u32,
    pub k_off: u32,
    pub v_off: u32,
    pub conv_k: u32,
    pub is_full: u32,
    pub pad: u32,
    pub qk_clip: f32,
    pub rel_clip_t: f32,
    pub eps: f32,
    pub kq_scale: f32,
    pub conv_scale: f32,
    pub inv_log_floor: f32,
    pub log_alpha: f32,
    pub pad2: f32,
}

// Sizes the C side computes for the same structs. A mismatch here means the two sides drifted.
const _: () = {
    assert!(std::mem::size_of::<Ink2Mat>() == 40);
    assert!(std::mem::size_of::<Ink2PfEmbedArgs>() == 72);
    assert!(std::mem::size_of::<Ink2PfMixCol>() == 104);
    assert!(std::mem::size_of::<Ink2PfMixArgs>() == 848);
    assert!(std::mem::size_of::<Ink2PfAct>() == 48);
    assert!(std::mem::size_of::<Ink2PfPrepArgs>() == 168);
    assert!(std::mem::size_of::<Ink2PfPrepMultiArgs>() == 512);
    assert!(std::mem::size_of::<Ink2PfSeg>() == 56);
    assert!(std::mem::size_of::<Ink2PfMmArgs>() == 608);
    assert!(std::mem::size_of::<Ink2PfPlan>() == 64);
    assert!(std::mem::size_of::<Ink2PfBgemmArgs>() == 176);
    assert!(std::mem::size_of::<Ink2PfRouteArgs>() == 80);
    assert!(std::mem::size_of::<Ink2PfCombineArgs>() == 48);
    assert!(std::mem::size_of::<Ink2PfConvArgs>() == 72);
    assert!(std::mem::size_of::<Ink2PfHistArgs>() == 96);
    assert!(std::mem::size_of::<Ink2PfAttnArgs>() == 248);
    assert!(std::mem::size_of::<Ink2PfCtrlBatchArgs>() == 512);
    assert!(std::mem::size_of::<Ink2PfCombineConvArgs>() == 104);
};

extern "C" {
    fn loopy_cuda_ink2pf_embed(stream: u64, args: *const Ink2PfEmbedArgs) -> i32;
    fn loopy_cuda_ink2pf_mix(stream: u64, args: *const Ink2PfMixArgs) -> i32;
    fn loopy_cuda_ink2pf_prep(stream: u64, args: *const Ink2PfPrepArgs) -> i32;
    fn loopy_cuda_ink2pf_prep_multi(stream: u64, args: *const Ink2PfPrepMultiArgs) -> i32;
    fn loopy_cuda_ink2pf_quantize(stream: u64, x: u64, n: u32, k: u32, act: *const Ink2PfAct) -> i32;
    fn loopy_cuda_ink2pf_mm(stream: u64, args: *const Ink2PfMmArgs) -> i32;
    fn loopy_cuda_ink2pf_bgemm(stream: u64, args: *const Ink2PfBgemmArgs) -> i32;
    fn loopy_cuda_ink2pf_ctrl_batch(stream: u64, args: *const Ink2PfCtrlBatchArgs) -> i32;
    fn loopy_cuda_ink2pf_route(stream: u64, args: *const Ink2PfRouteArgs) -> i32;
    fn loopy_cuda_ink2pf_plan_slots(n_pairs: u32, n_exp: u32, cap4: *mut u32) -> u32;
    fn loopy_cuda_ink2pf_plan_slots_ex(n_pairs: u32, n_exp: u32, bn_uniform: u32, cap4: *mut u32) -> u32;
    fn loopy_cuda_ink2pf_moe_combine(stream: u64, args: *const Ink2PfCombineArgs) -> i32;
    fn loopy_cuda_ink2pf_moe_combine_conv(stream: u64, args: *const Ink2PfCombineConvArgs) -> i32;
    fn loopy_cuda_ink2pf_prepare_attrs() -> i32;
    fn loopy_cuda_ink2pf_conv_resid(stream: u64, args: *const Ink2PfConvArgs) -> i32;
    fn loopy_cuda_ink2pf_hist_commit(stream: u64, args: *const Ink2PfHistArgs) -> i32;
    fn loopy_cuda_ink2pf_kv_prep(stream: u64, args: *const Ink2PfAttnArgs) -> i32;
    fn loopy_cuda_ink2pf_attn(stream: u64, args: *const Ink2PfAttnArgs) -> i32;
    fn loopy_cuda_ink2pf_kv_commit(stream: u64, args: *const Ink2PfAttnArgs) -> i32;
    fn loopy_cuda_ink2pf_gemm_supported(fmt: u32, n_cols: u32, is_moe: u32) -> i32;
    fn loopy_cuda_ink2pf_fp4_available() -> i32;
    fn loopy_cuda_ink2pf_mem_info(free_bytes: *mut u64, total_bytes: *mut u64) -> i32;
}

/// Embedding rows of the chunk tokens with `token_embd_norm` applied.
pub fn embed(stream: &CudaStream, args: &Ink2PfEmbedArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2pf_embed(stream.raw(), args) })
}

/// Residual mix over depth for every chunk token, up to eight output columns per launch.
pub fn mix(stream: &CudaStream, args: &Ink2PfMixArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2pf_mix(stream.raw(), args) })
}

/// Norm of one or two inputs per token, written in every encoding the GEMMs of that input need.
pub fn prep(stream: &CudaStream, args: &Ink2PfPrepArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2pf_prep(stream.raw(), args) })
}

/// Up to three independent `Ink2PfPrepArgs` batches launched in a single 2D grid.
pub fn prep_multi(stream: &CudaStream, args: &Ink2PfPrepMultiArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2pf_prep_multi(stream.raw(), args) })
}

/// INT16 planes of the f32 matrix `x` with `n` rows of `k` values, no norm.
pub fn quantize(stream: &CudaStream, x: u64, n: u32, k: u32, act: &Ink2PfAct) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2pf_quantize(stream.raw(), x, n, k, act) })
}

/// Quantized GEMM: dense over the chunk tokens (up to eight matrices that share the input), or
/// per expert over the sorted pairs when `plan` is set.
pub fn mm(stream: &CudaStream, args: &Ink2PfMmArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2pf_mm(stream.raw(), args) })
}

/// BF16 tensor-core GEMM for the router and the loop controllers.
pub fn bgemm(stream: &CudaStream, args: &Ink2PfBgemmArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2pf_bgemm(stream.raw(), args) })
}

/// Up to three loop controllers batched into prep + down + apply.
pub fn ctrl_batch(stream: &CudaStream, args: &Ink2PfCtrlBatchArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2pf_ctrl_batch(stream.raw(), args) })
}

/// Top-k experts and router weights per token, then the expert-sorted plan.
pub fn route(stream: &CudaStream, args: &Ink2PfRouteArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2pf_route(stream.raw(), args) })
}

/// Tile slots (total, per class) a plan of `n_pairs` pairs over `n_exp` experts can need. Same
/// numbers as `inkling2_prefill_host::moe_plan_caps`.
pub fn plan_slots(n_pairs: u32, n_exp: u32) -> (u32, [u32; INK2PF_N_CLASSES]) {
    let mut cap = [0u32; INK2PF_N_CLASSES];
    let total = unsafe { loopy_cuda_ink2pf_plan_slots(n_pairs, n_exp, cap.as_mut_ptr()) };
    (total, cap)
}

/// Tile slots when `bn_uniform` is 0 (legacy 4-class) or 32/64 (flat uniform persistent tiles).
pub fn plan_slots_ex(n_pairs: u32, n_exp: u32, bn_uniform: u32) -> (u32, [u32; INK2PF_N_CLASSES]) {
    let mut cap = [0u32; INK2PF_N_CLASSES];
    let total = unsafe { loopy_cuda_ink2pf_plan_slots_ex(n_pairs, n_exp, bn_uniform, cap.as_mut_ptr()) };
    (total, cap)
}

/// Weighted sum of each token's expert outputs in selection order.
pub fn moe_combine(stream: &CudaStream, args: &Ink2PfCombineArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2pf_moe_combine(stream.raw(), args) })
}

/// Fused weighted MoE combine plus short conv over time and residual.
pub fn moe_combine_conv(stream: &CudaStream, args: &Ink2PfCombineConvArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2pf_moe_combine_conv(stream.raw(), args) })
}

/// Pre-sets dynamic shared memory attributes outside stream capture.
pub fn prepare_attrs() -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2pf_prepare_attrs() })
}

/// Static short conv over time plus the residual.
pub fn conv_resid(stream: &CudaStream, args: &Ink2PfConvArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2pf_conv_resid(stream.raw(), args) })
}

/// Writes the conv inputs of the last chunk positions into the history ring.
pub fn hist_commit(stream: &CudaStream, args: &Ink2PfHistArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2pf_hist_commit(stream.raw(), args) })
}

/// K and V short convs, the K clip and the V norm into the chunk buffers.
pub fn kv_prep(stream: &CudaStream, args: &Ink2PfAttnArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2pf_kv_prep(stream.raw(), args) })
}

/// Attention of every chunk token.
pub fn attn(stream: &CudaStream, args: &Ink2PfAttnArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2pf_attn(stream.raw(), args) })
}

/// Copies the chunk K and V rows into the cache.
pub fn kv_commit(stream: &CudaStream, args: &Ink2PfAttnArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2pf_kv_commit(stream.raw(), args) })
}

/// True when the GEMM kernels handle this weight format and row length.
pub fn gemm_supported(fmt: u32, n_cols: u32, is_moe: bool) -> bool {
    unsafe { loopy_cuda_ink2pf_gemm_supported(fmt, n_cols, u32::from(is_moe)) != 0 }
}

/// True when this build runs the native NVFP4 MMA on the current device (sm_120a SASS).
/// The first call launches a probe kernel and waits for it.
pub fn fp4_available() -> bool {
    unsafe { loopy_cuda_ink2pf_fp4_available() == 1 }
}

/// Free and total device memory in bytes.
pub fn mem_info() -> Result<(u64, u64)> {
    let mut free = 0u64;
    let mut total = 0u64;
    check_cuda(unsafe { loopy_cuda_ink2pf_mem_info(&mut free, &mut total) })?;
    Ok((free, total))
}
