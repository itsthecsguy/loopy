//! Rust FFI bindings for `inkling2_batch.cu`.

use crate::device::CudaStream;
use crate::error::Result;
use crate::ffi::check_cuda;
use crate::inkling2::Ink2Mat;

pub const INK2B_MAX_BATCH: usize = 128;
pub const INK2B_MAX_SPLITS: usize = 32;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[derive(zerocopy::FromBytes, zerocopy::IntoBytes, zerocopy::Immutable)]
pub struct Ink2BatchState {
    pub n_active: u32,
    pub pad: u32,
    pub slot: [u32; INK2B_MAX_BATCH],
    pub pos: [u32; INK2B_MAX_BATCH],
    pub tok: [u32; INK2B_MAX_BATCH],
    pub out_tok: [u32; INK2B_MAX_BATCH],
    pub out_val: [f32; INK2B_MAX_BATCH],
}

impl Default for Ink2BatchState {
    fn default() -> Self {
        Self {
            n_active: 0,
            pad: 0,
            slot: [0; INK2B_MAX_BATCH],
            pos: [0; INK2B_MAX_BATCH],
            tok: [0; INK2B_MAX_BATCH],
            out_tok: [0; INK2B_MAX_BATCH],
            out_val: [0.0; INK2B_MAX_BATCH],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2BatchEmbedArgs {
    pub embd: Ink2Mat,
    pub st: u64,
    pub gamma: u64,
    pub out: u64,
    pub n_active: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2BatchKvQuantArgs {
    pub k_f16: u64,
    pub v_f16: u64,
    pub k_fp8: u64,
    pub v_fp8: u64,
    pub k_scale: u64,
    pub v_scale: u64,
    pub slot: u32,
    pub pos0: u32,
    pub n_pos: u32,
    pub src_cap: u32,
    pub dst_cap: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2BatchAttnArgs {
    pub st: u64,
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
    pub kv_k_scale: u64,
    pub kv_v_scale: u64,
    pub hist: u64,
    pub part: u64,
    pub out: u64,
    pub n_active: u32,
    pub fp8_kv: u32,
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
    pub n_splits: u32,
    pub qk_clip: f32,
    pub rel_clip_t: f32,
    pub eps: f32,
    pub kq_scale: f32,
    pub conv_scale: f32,
    pub inv_log_floor: f32,
    pub log_alpha: f32,
    pub pad_f: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2BatchPostArgs {
    pub st: u64,
    pub y: u64,
    pub conv_w: u64,
    pub hist: u64,
    pub resid: u64,
    pub out: u64,
    pub n_active: u32,
    pub d: u32,
    pub conv_k: u32,
    pub hist_rows: u32,
    pub hist_stride: u32,
    pub hist_off: u32,
    pub conv_scale: f32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2BatchNormArgs {
    pub x: u64,
    pub gamma: u64,
    pub out: u64,
    pub n_rows: u32,
    pub d: u32,
    pub eps: f32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2BatchArgmaxArgs {
    pub st: u64,
    pub logits: u64,
    pub b0: u32,
    pub n_rows: u32,
    pub vocab: u32,
    pub softcap: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2BatchCombinePostArgs {
    pub st: u64,
    pub y: u64,
    pub slot_pos: u64,
    pub weight: u64,
    pub conv_w: u64,
    pub hist: u64,
    pub resid: u64,
    pub out: u64,
    pub n_active: u32,
    pub d: u32,
    pub topk: u32,
    pub conv_k: u32,
    pub hist_rows: u32,
    pub hist_stride: u32,
    pub hist_off: u32,
    pub conv_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2BatchArgmaxPartArgs {
    pub st: u64,
    pub part_val: u64,
    pub part_idx: u64,
    pub b0: u32,
    pub n_rows: u32,
    pub n_part: u32,
    pub pad: u32,
}

const _: () = assert!(std::mem::size_of::<Ink2BatchState>() == 2568);
const _: () = assert!(std::mem::size_of::<Ink2BatchEmbedArgs>() == 72);
const _: () = assert!(std::mem::size_of::<Ink2BatchKvQuantArgs>() == 80);
const _: () = assert!(std::mem::size_of::<Ink2BatchAttnArgs>() == 264);
const _: () = assert!(std::mem::size_of::<Ink2BatchPostArgs>() == 80);
const _: () = assert!(std::mem::size_of::<Ink2BatchNormArgs>() == 40);
const _: () = assert!(std::mem::size_of::<Ink2BatchArgmaxArgs>() == 32);
const _: () = assert!(std::mem::size_of::<Ink2BatchCombinePostArgs>() == 96);
const _: () = assert!(std::mem::size_of::<Ink2BatchArgmaxPartArgs>() == 40);

extern "C" {
    fn loopy_cuda_ink2b_embed(stream: u64, args: *const Ink2BatchEmbedArgs) -> i32;
    fn loopy_cuda_ink2b_kv_f16_to_fp8(stream: u64, args: *const Ink2BatchKvQuantArgs) -> i32;
    fn loopy_cuda_ink2b_attn(stream: u64, args: *const Ink2BatchAttnArgs) -> i32;
    fn loopy_cuda_ink2b_post_conv_resid(stream: u64, args: *const Ink2BatchPostArgs) -> i32;
    fn loopy_cuda_ink2b_moe_combine_post_conv(stream: u64, args: *const Ink2BatchCombinePostArgs) -> i32;
    fn loopy_cuda_ink2b_output_norm(stream: u64, args: *const Ink2BatchNormArgs) -> i32;
    fn loopy_cuda_ink2b_argmax(stream: u64, args: *const Ink2BatchArgmaxArgs) -> i32;
    fn loopy_cuda_ink2b_argmax_partials(stream: u64, args: *const Ink2BatchArgmaxPartArgs) -> i32;
}

pub fn embed(stream: &CudaStream, args: &Ink2BatchEmbedArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2b_embed(stream.raw(), args) })
}

pub fn kv_f16_to_fp8(stream: &CudaStream, args: &Ink2BatchKvQuantArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2b_kv_f16_to_fp8(stream.raw(), args) })
}

pub fn attn(stream: &CudaStream, args: &Ink2BatchAttnArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2b_attn(stream.raw(), args) })
}

pub fn post_conv_resid(stream: &CudaStream, args: &Ink2BatchPostArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2b_post_conv_resid(stream.raw(), args) })
}

pub fn moe_combine_post_conv(stream: &CudaStream, args: &Ink2BatchCombinePostArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2b_moe_combine_post_conv(stream.raw(), args) })
}

pub fn output_norm(stream: &CudaStream, args: &Ink2BatchNormArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2b_output_norm(stream.raw(), args) })
}

pub fn argmax(stream: &CudaStream, args: &Ink2BatchArgmaxArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2b_argmax(stream.raw(), args) })
}

pub fn argmax_partials(stream: &CudaStream, args: &Ink2BatchArgmaxPartArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2b_argmax_partials(stream.raw(), args) })
}
