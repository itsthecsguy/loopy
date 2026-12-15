//! Rust FFI bindings for `inkling2_mega.cu` (`ink2_mega_decode_kernel`).

use crate::device::CudaStream;
use crate::error::Result;
use crate::ffi::check_cuda;
use crate::inkling2::{Ink2Mat, INK2_MAX_CTRL, INK2_MAX_STATES};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[derive(zerocopy::FromBytes, zerocopy::IntoBytes, zerocopy::Immutable)]
pub struct Ink2MegaVisit {
    pub x_in: u64,
    pub x_out: u64,
    pub attn_states: [u64; INK2_MAX_STATES],
    pub push: u64,
    pub attn_res_query: u64,
    pub ffn_states: [u64; INK2_MAX_STATES],
    pub ffn_res_query: u64,
    pub bank: [u64; INK2_MAX_STATES],
    pub bank_out: u64,
    pub msg_query: u64,
    pub inp_norm: [u64; 3],
    pub q_clip: u64,
    pub rel_clip: u64,
    pub rel_bias: u64,
    pub k_conv_w: u64,
    pub v_conv_w: u64,
    pub attn_post_conv: u64,
    pub ffn_post_conv: u64,
    pub kv_k: u64,
    pub kv_v: u64,
    pub hist: u64,
    pub ffn_norm: u64,
    pub sel_bias: u64,
    pub ctrl_down: [Ink2Mat; INK2_MAX_CTRL],
    pub ctrl_gain: [Ink2Mat; INK2_MAX_CTRL],
    pub ctrl_forget: [Ink2Mat; INK2_MAX_CTRL],
    pub wq: Ink2Mat,
    pub wk: Ink2Mat,
    pub wv: Ink2Mat,
    pub wo: Ink2Mat,
    pub gate: Ink2Mat,
    pub sink: Ink2Mat,
    pub rel: Ink2Mat,
    pub k_conv_proj: Ink2Mat,
    pub v_conv_proj: Ink2Mat,
    pub router: Ink2Mat,
    pub gate_up: Ink2Mat,
    pub down: Ink2Mat,
    pub n_attn_states: u32,
    pub n_attn_queries: u32,
    pub n_ffn_states: u32,
    pub has_ctrl: u32,
    pub n_bank: u32,
    pub is_full: u32,
    pub window: u32,
    pub kv_cap: u32,
    pub rel_extent: u32,
    pub starts_block: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2MegaArgs {
    pub token_embd: Ink2Mat,
    pub output: Ink2Mat,
    pub st: u64,
    pub bar: u64,
    pub visits: u64,
    pub token_norm: u64,
    pub output_norm: u64,
    pub output_res_query: u64,
    pub final_x: u64,
    pub final_states: [u64; INK2_MAX_STATES],
    pub xs0: u64,
    pub mixed: [u64; 3],
    pub msg: [u64; INK2_MAX_CTRL],
    pub u_in: [u64; 3],
    pub ctrl_g: [u64; INK2_MAX_CTRL],
    pub x_mid: u64,
    pub ffn_mixed: u64,
    pub u_ffn: u64,
    pub q_raw: u64,
    pub k_raw: u64,
    pub v_raw: u64,
    pub r_raw: u64,
    pub sink: u64,
    pub gate_raw: u64,
    pub k_taps: u64,
    pub v_taps: u64,
    pub attn_out: u64,
    pub attn_part: u64,
    pub router_logits: u64,
    pub router_inv: u64,
    pub topk_ids: u64,
    pub topk_w: u64,
    pub moe_act: u64,
    pub h_final: u64,
    pub part_val: u64,
    pub part_idx: u64,
    pub n_final_states: u32,
    pub n_visits: u32,
    pub d: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub rel_dim: u32,
    pub conv_k: u32,
    pub hist_rows: u32,
    pub hist_stride: u32,
    pub rank: u32,
    pub n_exp: u32,
    pub topk: u32,
    pub ff: u32,
    pub n_final_out: u32,
    pub part_stride: u32,
    pub advance: u32,
    pub max_ctas: u32,
    pub eps: f32,
    pub qk_clip: f32,
    pub rel_clip_t: f32,
    pub kq_scale: f32,
    pub conv_scale_static: f32,
    pub conv_scale_dyn: f32,
    pub inv_log_floor: f32,
    pub log_alpha: f32,
    pub exp_w_scale: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub softcap: f32,
}

const _: () = assert!(std::mem::size_of::<Ink2MegaVisit>() == 1368);
const _: () = assert!(std::mem::size_of::<Ink2MegaArgs>() == 608);

extern "C" {
    fn loopy_cuda_ink2_mega_max_ctas(args: *const Ink2MegaArgs, out_ctas: *mut u32) -> i32;
    fn loopy_cuda_ink2_mega_decode(stream: u64, args: *const Ink2MegaArgs) -> i32;
}

pub fn max_ctas(args: &Ink2MegaArgs) -> Result<u32> {
    let mut out = 0u32;
    check_cuda(unsafe { loopy_cuda_ink2_mega_max_ctas(args, &mut out) })?;
    Ok(out)
}

pub fn decode(stream: &CudaStream, args: &Ink2MegaArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2_mega_decode(stream.raw(), args) })
}
