//! Rust side of the Inkling 2 kernel ABI. Every struct mirrors `kernels/inkling2_api.h` field
//! for field. Pointers are device addresses as `u64`. The kernels copy the argument structs by
//! value at launch, so callers may drop them right after a call returns.
//!
//! Weight formats: F32, Q8_0 (packed quants plus f16 block scales), NVFP4 layout v2 and BF16.
//! `crate::inkling2_layout` holds the host mirror of the NVFP4 v2 repack, the scale sanitizer,
//! the BF16 exactness check and the controller transpose.

use crate::device::CudaStream;
use crate::error::Result;
use crate::ffi::check_cuda;

pub const INK2_MAX_TOK: usize = 16;
pub const INK2_MAX_SEGS: usize = 8;
pub const INK2_MAX_STATES: usize = 8;
pub const INK2_MAX_COLS: usize = 8;
pub const INK2_MAX_CTRL: usize = 4;
pub const INK2_MAX_TOPK: usize = 16;
pub const INK2_MAX_EXPERTS: usize = 256;
pub const INK2_MAX_CONV: usize = 8;
pub const INK2_MAX_GQA: usize = 4;
/// Mix columns a dense GEMV can compute its input from (`Ink2GemvArgs::mix`).
pub const INK2_GEMV_MIX_COLS: usize = 3;
/// u32 completion counters per engine. Launches that hand off to a last CTA (router top-k,
/// fused LM head, MoE down) take a pointer into one zeroed buffer of this many words. Launches
/// run in stream order and every last CTA resets its counter, so they can share it.
pub const INK2_SYNC_WORDS: usize = 1024;

pub const INK2_FMT_F32: u32 = 0;
pub const INK2_FMT_Q8_0: u32 = 1;
pub const INK2_FMT_NVFP4: u32 = 2;
pub const INK2_FMT_BF16: u32 = 3;

pub const INK2_POST_NONE: u32 = 0;
pub const INK2_POST_CONV_RESID: u32 = 1;
pub const INK2_POST_ARGMAX: u32 = 2;
pub const INK2_POST_SOFTCAP: u32 = 3;
pub const INK2_POST_TOPK: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[derive(zerocopy::FromBytes, zerocopy::IntoBytes, zerocopy::Immutable)]
pub struct Ink2Step {
    pub pos0: u32,
    pub n_tok: u32,
    pub tok: [u32; INK2_MAX_TOK],
    pub out_tok: [u32; INK2_MAX_TOK],
    pub out_val: [f32; INK2_MAX_TOK],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[derive(zerocopy::FromBytes, zerocopy::IntoBytes, zerocopy::Immutable)]
pub struct Ink2Mat {
    pub qs: u64,
    pub scales: u64,
    pub row_scale: u64,
    pub fmt: u32,
    pub n_rows: u32,
    pub n_cols: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2EmbedArgs {
    pub st: u64,
    pub embd: Ink2Mat,
    pub gamma: u64,
    pub out: u64,
    pub n_tok: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2MixCol {
    pub states: [u64; INK2_MAX_STATES],
    pub cur: u64,
    pub query: u64,
    pub out: u64,
    pub push: u64,
    pub gamma: u64,
    pub n_states: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2MixArgs {
    pub col: [Ink2MixCol; INK2_MAX_COLS],
    pub n_col: u32,
    pub n_tok: u32,
    pub d: u32,
    pub eps_post: f32,
}

/// Expert selection outputs. `ids == 0` turns selection off where it is optional.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2TopK {
    pub sel_bias: u64,
    pub ids: u64,
    pub w: u64,
    pub counter: u64,
    pub n_exp: u32,
    pub topk: u32,
    pub w_scale: f32,
    pub pad: u32,
}

pub const INK2_TAIL_CTRL: u32 = 1;
pub const INK2_TAIL_ROUTER: u32 = 2;
pub const INK2_TAIL_RPC: u32 = 8;
pub const INK2_NO_COL: u32 = 0xFFFF_FFFF;

/// Row CTAs appended to a residual mix launch. See `Ink2MixTail` in `inkling2_api.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2MixTail {
    pub w: [Ink2Mat; INK2_MAX_CTRL],
    pub b_buf: [u64; INK2_MAX_CTRL],
    pub out: [u64; INK2_MAX_CTRL],
    pub gamma: u64,
    pub topk: Ink2TopK,
    pub a_col: [u32; INK2_MAX_CTRL],
    pub b_col: [u32; INK2_MAX_CTRL],
    pub mode: u32,
    pub n_job: u32,
    pub n_rows: u32,
    pub groups: u32,
    pub eps: f32,
    pub prefetch: u32,
}

/// Loop controller launch. `w_gain` and `w_forget` are the transposed `[rank][d]` matrices.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2CtrlArgs {
    pub w_down: [Ink2Mat; INK2_MAX_CTRL],
    pub w_gain: [Ink2Mat; INK2_MAX_CTRL],
    pub w_forget: [Ink2Mat; INK2_MAX_CTRL],
    pub cur: [u64; INK2_MAX_CTRL],
    pub msg: [u64; INK2_MAX_CTRL],
    pub g: [u64; INK2_MAX_CTRL],
    pub out: [u64; INK2_MAX_CTRL],
    pub n_ctrl: u32,
    pub n_tok: u32,
    pub d: u32,
    pub rank: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2Seg {
    pub w: Ink2Mat,
    pub x: u64,
    pub gamma: u64,
    pub out: u64,
    pub norm: u32,
    pub out_stride: u32,
    /// 0 = read `x`. `c + 1` = the input is mix column `c` of `Ink2GemvArgs::mix`, computed in
    /// the launch (the first CTA of the first segment that names it writes `out` and `push`).
    pub mix_col: u32,
    pub cta0: u32,
    pub n_cta: u32,
    pub planes: u32,
    pub n_units: u32,
    pub chunk_units: u32,
    pub lpr: u32,
    pub prefetch: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2GemvArgs {
    pub seg: [Ink2Seg; INK2_MAX_SEGS],
    pub mix: [Ink2MixCol; INK2_GEMV_MIX_COLS],
    pub topk: Ink2TopK,
    pub st: u64,
    pub conv_w: u64,
    pub hist: u64,
    pub resid: u64,
    pub part_val: u64,
    pub part_idx: u64,
    pub counter: u64,
    /// Optional f32 `[n_tok]`: CTA 0 writes segment 0's RMS norm scale.
    pub inv_out: u64,
    pub n_seg: u32,
    pub n_tok: u32,
    pub x_stride: u32,
    pub post: u32,
    pub conv_k: u32,
    pub hist_rows: u32,
    pub hist_stride: u32,
    pub hist_off: u32,
    pub part_stride: u32,
    pub rpw: u32,
    pub smem_x_f4: u32,
    pub advance: u32,
    pub tanh_guard: u32,
    pub eps: f32,
    pub conv_scale: f32,
    pub softcap: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2AttnArgs {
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
    pub hist: u64,
    pub scratch: u64,
    pub out: u64,
    pub n_tok: u32,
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
    pub scratch_keys: u32,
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

/// Expert-grouped MoE. `ids` and `wts` come from a router launch with selection (`Ink2TopK`).
/// `lpr`, `n_groups` and `chunk_units` are filled by the launcher.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2MoeArgs {
    pub st: u64,
    pub ids: u64,
    pub wts: u64,
    pub gate_up: Ink2Mat,
    pub down: Ink2Mat,
    pub x: u64,
    pub gamma: u64,
    pub act: u64,
    pub ybuf: u64,
    pub counter: u64,
    pub conv_w: u64,
    pub hist: u64,
    pub resid: u64,
    pub out: u64,
    /// Optional f32 `[n_tok]`: the RMS scale of `x`, already computed by the router launch.
    pub xinv: u64,
    pub n_tok: u32,
    pub n_exp: u32,
    pub topk: u32,
    pub d: u32,
    pub ff: u32,
    pub conv_k: u32,
    pub hist_rows: u32,
    pub hist_stride: u32,
    pub hist_off: u32,
    pub rpw: u32,
    pub lpr: u32,
    pub n_groups: u32,
    pub chunk_units: u32,
    pub pad: u32,
    pub eps: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub conv_scale: f32,
}

/// Standalone expert selection from router logits (the fallback when the router launch does
/// not select, `LOOPY_INKLING2_TOPK_ONCE=0`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2TopkArgs {
    pub logits: u64,
    pub topk: Ink2TopK,
    pub n_tok: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2ArgmaxArgs {
    pub st: u64,
    pub part_val: u64,
    pub part_idx: u64,
    pub n_tok: u32,
    pub n_part: u32,
    pub part_stride: u32,
    pub advance: u32,
}

// Layout guards. The numbers are the C sizes of the structs in inkling2_api.h, which asserts the
// same values in inkling2.cu.
const _: () = assert!(std::mem::size_of::<Ink2Step>() == 200);
const _: () = assert!(std::mem::size_of::<Ink2Mat>() == 40);
const _: () = assert!(std::mem::size_of::<Ink2EmbedArgs>() == 72);
const _: () = assert!(std::mem::size_of::<Ink2MixCol>() == 112);
const _: () = assert!(std::mem::size_of::<Ink2MixArgs>() == 912);
const _: () = assert!(std::mem::size_of::<Ink2TopK>() == 48);
const _: () = assert!(std::mem::size_of::<Ink2MixTail>() == 336);
const _: () = assert!(std::mem::size_of::<Ink2CtrlArgs>() == 624);
const _: () = assert!(std::mem::size_of::<Ink2Seg>() == 104);
const _: () = assert!(std::mem::size_of::<Ink2GemvArgs>() == 1344);
const _: () = assert!(std::mem::size_of::<Ink2AttnArgs>() == 248);
const _: () = assert!(std::mem::size_of::<Ink2MoeArgs>() == 256);
const _: () = assert!(std::mem::size_of::<Ink2TopkArgs>() == 64);
const _: () = assert!(std::mem::size_of::<Ink2ArgmaxArgs>() == 40);

extern "C" {
    fn loopy_cuda_ink2_init() -> i32;
    fn loopy_cuda_ink2_repack_q8_0(stream: u64, raw: u64, dst_qs: u64, dst_scales: u64, n_blocks: u64) -> i32;
    fn loopy_cuda_ink2_repack_nvfp4(
        stream: u64,
        raw: u64,
        dst_qs: u64,
        dst_scales: u64,
        n_blocks: u64,
        bad_count: u64,
    ) -> i32;
    fn loopy_cuda_ink2_q8_to_nvfp4(stream: u64, raw_q8: u64, dst_qs: u64, dst_scales: u64, n_q8_blocks: u64) -> i32;
    fn loopy_cuda_ink2_dequant_rows(stream: u64, m: *const Ink2Mat, row0: u32, n_rows: u32, out: u64) -> i32;
    fn loopy_cuda_ink2_embed(stream: u64, args: *const Ink2EmbedArgs) -> i32;
    fn loopy_cuda_ink2_mix(stream: u64, args: *const Ink2MixArgs) -> i32;
    fn loopy_cuda_ink2_mix_tail(stream: u64, args: *const Ink2MixArgs, tail: *const Ink2MixTail) -> i32;
    fn loopy_cuda_ink2_ctrl_down(stream: u64, args: *const Ink2CtrlArgs) -> i32;
    fn loopy_cuda_ink2_ctrl_apply(stream: u64, args: *const Ink2CtrlArgs) -> i32;
    fn loopy_cuda_ink2_gemv(stream: u64, args: *const Ink2GemvArgs, out_n_cta: *mut u32) -> i32;
    fn loopy_cuda_ink2_attn(stream: u64, args: *const Ink2AttnArgs) -> i32;
    fn loopy_cuda_ink2_topk(stream: u64, args: *const Ink2TopkArgs) -> i32;
    fn loopy_cuda_ink2_moe_gate_up(stream: u64, args: *const Ink2MoeArgs) -> i32;
    fn loopy_cuda_ink2_moe_down(stream: u64, args: *const Ink2MoeArgs) -> i32;
    fn loopy_cuda_ink2_argmax_stage2(stream: u64, args: *const Ink2ArgmaxArgs) -> i32;
}

/// Raises the dynamic shared memory limits of the decode kernels to the device opt-in limit
/// (`LOOPY_INKLING2_SMEM_KB` caps it). Call once per device before the first launch or capture.
pub fn init() -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2_init() })
}

/// Splits raw Q8_0 blocks (34 bytes each) into packed quants and f16 scales on the device.
pub fn repack_q8_0(stream: &CudaStream, raw: u64, dst_qs: u64, dst_scales: u64, n_blocks: u64) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2_repack_q8_0(stream.raw(), raw, dst_qs, dst_scales, n_blocks) })
}

/// Repacks raw NVFP4 blocks (36 bytes each) into layout v2: e2m1x2 nibble pairs and sanitized
/// UE4M3 scale bytes. `bad_count` (a device u32, or 0) gains the number of `0xFF` scale bytes,
/// which the format cannot carry; the loader must check it and fail the load.
pub fn repack_nvfp4(
    stream: &CudaStream,
    raw: u64,
    dst_qs: u64,
    dst_scales: u64,
    n_blocks: u64,
    bad_count: u64,
) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2_repack_nvfp4(stream.raw(), raw, dst_qs, dst_scales, n_blocks, bad_count) })
}

/// Quantizes even pairs of raw GGML Q8_0 blocks (34 bytes each, 64 elements per pair) on device
/// into NVFP4 layout v2 (32 quant bytes and 4 sanitized UE4M3 scale bytes per pair).
pub fn q8_to_nvfp4(stream: &CudaStream, raw_q8: u64, dst_qs: u64, dst_scales: u64, n_q8_blocks: u64) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2_q8_to_nvfp4(stream.raw(), raw_q8, dst_qs, dst_scales, n_q8_blocks) })
}

/// Decodes rows `row0 .. row0 + n_rows` of a device matrix to f32 `[n_rows][n_cols]` at `out`.
/// A test probe for the device layouts.
pub fn dequant_rows(stream: &CudaStream, m: &Ink2Mat, row0: u32, n_rows: u32, out: u64) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2_dequant_rows(stream.raw(), m, row0, n_rows, out) })
}

pub fn embed(stream: &CudaStream, args: &Ink2EmbedArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2_embed(stream.raw(), args) })
}

pub fn mix(stream: &CudaStream, args: &Ink2MixArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2_mix(stream.raw(), args) })
}

/// Residual mix plus row CTAs (controller projection or router) in one launch.
pub fn mix_tail(stream: &CudaStream, args: &Ink2MixArgs, tail: &Ink2MixTail) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2_mix_tail(stream.raw(), args, tail) })
}

pub fn ctrl_down(stream: &CudaStream, args: &Ink2CtrlArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2_ctrl_down(stream.raw(), args) })
}

pub fn ctrl_apply(stream: &CudaStream, args: &Ink2CtrlArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2_ctrl_apply(stream.raw(), args) })
}

/// Launches a dense GEMV and returns its grid size (the ARGMAX partial count per token).
pub fn gemv(stream: &CudaStream, args: &Ink2GemvArgs) -> Result<u32> {
    let mut n_cta = 0u32;
    check_cuda(unsafe { loopy_cuda_ink2_gemv(stream.raw(), args, &mut n_cta) })?;
    Ok(n_cta)
}

pub fn attn(stream: &CudaStream, args: &Ink2AttnArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2_attn(stream.raw(), args) })
}

pub fn topk(stream: &CudaStream, args: &Ink2TopkArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2_topk(stream.raw(), args) })
}

pub fn moe_gate_up(stream: &CudaStream, args: &Ink2MoeArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2_moe_gate_up(stream.raw(), args) })
}

pub fn moe_down(stream: &CudaStream, args: &Ink2MoeArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2_moe_down(stream.raw(), args) })
}

pub fn argmax_stage2(stream: &CudaStream, args: &Ink2ArgmaxArgs) -> Result<()> {
    check_cuda(unsafe { loopy_cuda_ink2_argmax_stage2(stream.raw(), args) })
}

/// Host to device uploads through two reusable pinned buffers, for weight loading. A copy waits
/// only when it needs a pinned buffer whose earlier copies are still in flight, so a load of many
/// tensors does not synchronize once per tensor. Copies go on `stream` in order, so a kernel
/// queued on the same stream after `put` sees the data. Call `finish` before reading results on
/// the host or dropping the source of a device-side copy.
pub struct Ink2Stager {
    pinned: [crate::buffer::PinnedHostBuffer; 2],
    events: [crate::device::CudaEvent; 2],
    pending: [bool; 2],
    stream: Option<u64>,
    cur: usize,
    off: usize,
}

impl Ink2Stager {
    /// Pinned buffers of `chunk_bytes` each.
    pub fn new(chunk_bytes: usize) -> Result<Self> {
        let chunk = chunk_bytes.max(1 << 20);
        Ok(Self {
            pinned: [
                crate::buffer::PinnedHostBuffer::alloc(chunk)?,
                crate::buffer::PinnedHostBuffer::alloc(chunk)?,
            ],
            events: [crate::device::CudaEvent::new()?, crate::device::CudaEvent::new()?],
            pending: [false; 2],
            stream: None,
            cur: 0,
            off: 0,
        })
    }

    fn flip(&mut self, stream: &CudaStream) -> Result<()> {
        self.events[self.cur].record(stream)?;
        self.pending[self.cur] = true;
        self.cur ^= 1;
        if self.pending[self.cur] {
            self.events[self.cur].synchronize()?;
            self.pending[self.cur] = false;
        }
        self.off = 0;
        Ok(())
    }

    /// Queue a bounded upload. The caller may drop the source on return.
    pub fn put(
        &mut self,
        stream: &CudaStream,
        dst: &crate::buffer::CudaBuffer,
        data: &[u8],
    ) -> Result<()> {
        if data.len() > dst.len() {
            return Err(crate::error::CudaError::OutOfBounds(
                "Inkling weight exceeds the destination buffer".into(),
            ));
        }
        if self.stream.is_some_and(|s| s != stream.raw()) {
            self.drain()?;
        }
        self.stream = Some(stream.raw());
        let mut src = data;
        let mut dst = dst.dev_ptr();
        while !src.is_empty() {
            let cap = self.pinned[self.cur].len();
            // Keep 256-byte alignment for each copy source.
            self.off = (self.off + 255) & !255;
            if self.off >= cap {
                self.flip(stream)?;
            }
            let take = (cap - self.off).min(src.len());
            let off = self.off;
            let pinned = &mut self.pinned[self.cur];
            // SAFETY: this range is unused until flip waits for its previous
            // event. Never create an exclusive slice over earlier, in-flight
            // ranges. Retain the stream even if a later upload fails.
            let host = unsafe { pinned.raw_mut_ptr().cast::<u8>().add(off) };
            pinned.enqueue(stream, || unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), host, take);
                check_cuda(crate::ffi::loopy_cuda_memcpy_h2d(
                    dst, host.cast(), take as u64, stream.raw(),
                ))
            })?;
            self.off += take;
            src = &src[take..];
            dst += take as u64;
        }
        Ok(())
    }

    /// Waits for every queued copy and for the work queued after them on `stream`.
    pub fn finish(&mut self, stream: &CudaStream) -> Result<()> {
        stream.synchronize()?;
        self.drain()
    }

    fn drain(&mut self) -> Result<()> {
        for pinned in &self.pinned {
            pinned.wait()?;
        }
        self.stream = None;
        self.pending = [false; 2];
        self.off = 0;
        Ok(())
    }
}
