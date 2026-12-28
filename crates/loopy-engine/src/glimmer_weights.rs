//! Muse Glimmer 1.5 target and DFlash-2 drafter weights on Metal: zero-copy multi-span mmap views.
//!
//! Splits the GGUF mmap into page-aligned chunks that fit below `device.max_buffer_length()`
//! (e.g. 8 GiB on virtualized Apple Silicon / M6) and falls back cleanly when `MTLResidencySet`
//! is unavailable. Supports all quant types handled by `Qwen4Quant`, `Inkling2Quant`, and
//! `LoopyKernels`.

use std::any::Any;
use std::cell::Cell;
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::Write;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use loopy_core::{DFlash2Config, GlimmerConfig, ParamStats};
use loopy_gguf::{
    dequantize_row, dequantize_tensor_to_f32, GgmlType, GgufFile, LoopyPack, PackedLayout,
    TensorInfo,
};
use loopy_metal::inkling2_quant::{Ink2Mat, Ink2ScaleView};
use loopy_metal::qwen4_quant::{Q4Mat, Q4Weight, Qwen4QuantKernels};
use loopy_metal::{
    align_down, align_up, BufferView, CommandBatch, EventChain, MetalBuffer, MetalDevice,
    MetalIoFileHandle, MetalIoQueue, MetalSharedEvent, PipelineCache, QuantType, ResidencySet,
};
use memmap2::Mmap;

use crate::glimmer_residency::{gpu_limit, pin_budget, LayerResidency, ResidencyMode};

use crate::error::{EngineError, Result};

const CHUNK_GAP_SPLIT: usize = 64 << 20;
// On iOS, cap weight buffer chunks at 512 MiB so `MTLResidencySet` can pin right up to the
// device working set budget (e.g. 8 GiB on iPhone 17 Pro) when a drafter is also loaded.
const MAX_CHUNK: usize = if cfg!(target_os = "ios") { 512 << 20 } else { 7 << 30 };

/// Returns `true` when host-side row reads should use `pread` (`FileExt::read_exact_at`)
/// instead of touching the GGUF `mmap`, avoiding clean page-cache growth on iOS Jetsam.
#[inline]
pub fn glimmer_use_pread() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("LOOPY_GLIMMER_PREAD").ok().as_deref().map(str::trim) {
        Some("1" | "true" | "TRUE" | "on") => true,
        Some("0" | "false" | "FALSE" | "off") => false,
        _ => cfg!(target_os = "ios"),
    })
}

/// One 2D quantized or float weight matrix `[cols, rows]` backed by a Metal buffer view.
#[derive(Clone, Debug)]
pub struct GlimmerMat {
    pub view: BufferView,
    pub ty: QuantType,
    pub ggml_type: GgmlType,
    pub rows: u32,
    pub cols: u32,
    pub byte_offset: usize,
    pub byte_size: usize,
    /// `true` when backed by 4-row interleaved `PackedLayout::Q4qIlv4` (`FC_ILV`) or zero-pad
    /// `PackedLayout::Q4qIlv4Pair` (`FC_ILV_PAIR`, auto-detected from exact `view.len`).
    pub ilv: bool,
}

impl GlimmerMat {
    #[inline]
    pub fn to_q4_mat(&self, out: BufferView, out_stride: u32) -> Q4Mat {
        Q4Mat {
            w: self.view.clone(),
            ty: self.ty,
            rows: self.rows,
            cols: self.cols,
            out,
            out_stride,
            ilv: self.ilv,
        }
    }

    #[inline]
    pub fn to_ink2_mat(&self, out: BufferView, out_stride: u32) -> Ink2Mat {
        Ink2Mat {
            w: self.view.clone(),
            ty: self.ty,
            rows: self.rows,
            cols: self.cols,
            out,
            out_stride,
            scale: Ink2ScaleView::none(),
        }
    }

    #[inline]
    pub fn to_q4_weight(&self) -> Q4Weight {
        Q4Weight {
            view: self.view.clone(),
            ty: self.ty,
            packed: false,
        }
    }

    /// Reads the raw quantized bytes of row `r` into `dst` (length `row_byte_size(cols)`).
    /// Uses `pread` when `glimmer_use_pread()` is active and a backing file exists, preventing
    /// mmap page-fault accumulation on iOS.
    pub fn read_row_bytes(&self, gguf: &GgufFile, r: usize, dst: &mut [u8]) -> Result<()> {
        let row_bytes = self.ggml_type.row_byte_size(self.cols as u64)?;
        if dst.len() < row_bytes {
            return Err(EngineError::InvalidArgument(format!(
                "read_row_bytes: dst len {} < row_bytes {row_bytes}",
                dst.len()
            )));
        }
        #[cfg(unix)]
        if glimmer_use_pread() {
            if let Some(file) = gguf.backing_file() {
                let file_off = (gguf.data_offset() + self.byte_offset + r * row_bytes) as u64;
                file.read_exact_at(&mut dst[..row_bytes], file_off)
                    .map_err(|e| EngineError::Unsupported(format!("pread row {r} failed: {e}")))?;
                return Ok(());
            }
        }
        let base = self.byte_offset + r * row_bytes;
        dst[..row_bytes].copy_from_slice(&gguf.gguf_data_slice()[base..base + row_bytes]);
        Ok(())
    }

    /// Dequantizes row `r` directly from the host GGUF (via `pread` on iOS, or mmap) into `dst`.
    pub fn dequant_row_host(&self, gguf: &GgufFile, r: usize, dst: &mut [f32]) -> Result<()> {
        let row_bytes = self.ggml_type.row_byte_size(self.cols as u64)?;
        #[cfg(unix)]
        if glimmer_use_pread() {
            if let Some(file) = gguf.backing_file() {
                let file_off = (gguf.data_offset() + self.byte_offset + r * row_bytes) as u64;
                if row_bytes <= 4096 {
                    let mut stack_buf = [0u8; 4096];
                    let raw = &mut stack_buf[..row_bytes];
                    file.read_exact_at(raw, file_off)
                        .map_err(|e| EngineError::Unsupported(format!("pread row {r} failed: {e}")))?;
                    dequantize_row(self.ggml_type, raw, dst)?;
                } else {
                    let mut raw = vec![0u8; row_bytes];
                    file.read_exact_at(&mut raw, file_off)
                        .map_err(|e| EngineError::Unsupported(format!("pread row {r} failed: {e}")))?;
                    dequantize_row(self.ggml_type, &raw, dst)?;
                }
                return Ok(());
            }
        }
        let base = self.byte_offset + r * row_bytes;
        let slice = &gguf.gguf_data_slice()[base..base + row_bytes];
        dequantize_row(self.ggml_type, slice, dst)?;
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct GlimmerLayerWeights {
    pub attn_norm: BufferView,
    pub wq: GlimmerMat,
    pub wk: GlimmerMat,
    pub wv: GlimmerMat,
    pub w_gate: Option<GlimmerMat>,
    pub q_norm: BufferView,
    pub k_norm: BufferView,
    pub wo: GlimmerMat,
    pub post_attn_norm: Option<BufferView>,
    pub ffn_norm: BufferView,
    pub ffn_gate: GlimmerMat,
    pub ffn_up: GlimmerMat,
    pub ffn_down: GlimmerMat,
    pub post_ffw_norm: Option<BufferView>,
}

impl GlimmerLayerWeights {
    /// The Metal buffer behind each tensor of the layer (with repeats).
    pub fn buffers(&self) -> Vec<&Arc<MetalBuffer>> {
        let mut out = Vec::with_capacity(14);
        out.push(&self.attn_norm.buffer);
        out.push(&self.wq.view.buffer);
        out.push(&self.wk.view.buffer);
        out.push(&self.wv.view.buffer);
        if let Some(ref wg) = self.w_gate {
            out.push(&wg.view.buffer);
        }
        out.push(&self.q_norm.buffer);
        out.push(&self.k_norm.buffer);
        out.push(&self.wo.view.buffer);
        if let Some(ref pn) = self.post_attn_norm {
            out.push(&pn.buffer);
        }
        out.push(&self.ffn_norm.buffer);
        out.push(&self.ffn_gate.view.buffer);
        out.push(&self.ffn_up.view.buffer);
        out.push(&self.ffn_down.view.buffer);
        if let Some(ref pn) = self.post_ffw_norm {
            out.push(&pn.buffer);
        }
        out
    }
}

#[derive(Debug)]
struct Chunk {
    start: usize,
    end: usize,
    buffer: Arc<MetalBuffer>,
}

/// Shared 1-bit sign coarse LM head buffers (`output.weight` sign bits + per-row L1 mean).
#[derive(Clone, Debug)]
pub struct Head1bWeights {
    pub w_bits: BufferView,
    pub rnorm: BufferView,
    pub n_tg: u32,
    pub k_tg: u32,
    pub bytes: usize,
}

/// Metadata for one matrix of a streamed transformer layer.
#[derive(Clone, Debug)]
pub struct StreamedMatSpec {
    /// Absolute byte offset in the backing file (`.lpack` when packed, else `.gguf`).
    pub file_offset: usize,
    /// Offset inside `pack.data_slice()` or `gguf.gguf_data_slice()` (for CPU/in-memory fallback).
    pub data_offset: usize,
    pub byte_size: usize,
    /// Offset inside the double-buffered layer staging `MetalBuffer` (64-byte aligned).
    pub staging_offset: usize,
    pub ty: QuantType,
    pub ggml_type: GgmlType,
    pub rows: u32,
    pub cols: u32,
    pub raw_byte_offset: usize,
    pub ilv: bool,
}

impl StreamedMatSpec {
    #[inline]
    fn to_mat(&self, staging: &Arc<MetalBuffer>) -> GlimmerMat {
        GlimmerMat {
            view: BufferView {
                buffer: staging.clone(),
                offset: self.staging_offset,
                len: self.byte_size,
            },
            ty: self.ty,
            ggml_type: self.ggml_type,
            rows: self.rows,
            cols: self.cols,
            byte_offset: self.raw_byte_offset,
            byte_size: self.byte_size,
            ilv: self.ilv,
        }
    }
}

/// Resident 1D norms + file offsets of the weight matrices for one streamed layer.
#[derive(Clone, Debug)]
pub struct StreamedLayerSpec {
    pub attn_norm: BufferView,
    pub q_norm: BufferView,
    pub k_norm: BufferView,
    pub post_attn_norm: Option<BufferView>,
    pub ffn_norm: BufferView,
    pub post_ffw_norm: Option<BufferView>,
    pub wq: StreamedMatSpec,
    pub wk: StreamedMatSpec,
    pub wv: StreamedMatSpec,
    pub w_gate: Option<StreamedMatSpec>,
    pub wo: StreamedMatSpec,
    pub ffn_gate: StreamedMatSpec,
    pub ffn_up: StreamedMatSpec,
    pub ffn_down: StreamedMatSpec,
    pub total_staging_bytes: usize,
}

impl StreamedLayerSpec {
    pub(crate) fn all_mats(&self) -> Vec<&StreamedMatSpec> {
        let mut out = Vec::with_capacity(8);
        out.push(&self.wq);
        out.push(&self.wk);
        out.push(&self.wv);
        if let Some(ref wg) = self.w_gate {
            out.push(wg);
        }
        out.push(&self.wo);
        out.push(&self.ffn_gate);
        out.push(&self.ffn_up);
        out.push(&self.ffn_down);
        out
    }

    /// The Metal buffer behind each resident norm of the layer (with repeats).
    fn norm_buffers(&self) -> Vec<&Arc<MetalBuffer>> {
        let mut out = Vec::with_capacity(6);
        out.push(&self.attn_norm.buffer);
        out.push(&self.q_norm.buffer);
        out.push(&self.k_norm.buffer);
        if let Some(ref pn) = self.post_attn_norm {
            out.push(&pn.buffer);
        }
        out.push(&self.ffn_norm.buffer);
        if let Some(ref pn) = self.post_ffw_norm {
            out.push(&pn.buffer);
        }
        out
    }

    pub fn to_layer_weights(&self, staging: &Arc<MetalBuffer>) -> GlimmerLayerWeights {
        GlimmerLayerWeights {
            attn_norm: self.attn_norm.clone(),
            wq: self.wq.to_mat(staging),
            wk: self.wk.to_mat(staging),
            wv: self.wv.to_mat(staging),
            w_gate: self.w_gate.as_ref().map(|m| m.to_mat(staging)),
            q_norm: self.q_norm.clone(),
            k_norm: self.k_norm.clone(),
            wo: self.wo.to_mat(staging),
            post_attn_norm: self.post_attn_norm.clone(),
            ffn_norm: self.ffn_norm.clone(),
            ffn_gate: self.ffn_gate.to_mat(staging),
            ffn_up: self.ffn_up.to_mat(staging),
            ffn_down: self.ffn_down.to_mat(staging),
            post_ffw_norm: self.post_ffw_norm.clone(),
        }
    }
}

const STREAM_WAIT_MS: u64 = 30_000;

/// Faults that tests can ask for. All zero in normal use.
#[doc(hidden)]
#[derive(Default)]
pub struct StreamTestFaults {
    /// Fail this many of the next loads and leave the old bytes in their staging buffers.
    pub fail_loads: Cell<u32>,
    /// Fail this many of the next streamed command buffers. They never signal `slot_free_event`.
    pub fail_gpu: Cell<u32>,
}

impl StreamTestFaults {
    fn take(count: &Cell<u32>) -> bool {
        let n = count.get();
        count.set(n.saturating_sub(1));
        n > 0
    }
}

/// Double-buffered async layer streamer (`MTLIOCommandQueue` + `MTLSharedEvent`, with automatic
/// CPU `pread` fallback when `MTLIOCommandQueue` is unavailable).
pub struct GlimmerLayerStreamer {
    pub n_resident_layers: usize,
    pub staging: [Arc<MetalBuffer>; 2],
    pub layers: Vec<StreamedLayerSpec>,
    io_queue: Option<Arc<MetalIoQueue>>,
    io_file: Option<MetalIoFileHandle>,
    io_done_ev: Option<MetalSharedEvent>,
    slot_free_ev: Option<MetalSharedEvent>,
    ev_counter: Cell<u64>,
    io_chain: EventChain,
    gpu_chain: EventChain,
    /// Event values of the last load in `io_chain` and the last command buffer in `gpu_chain`.
    last_io: Cell<u64>,
    last_free: Cell<u64>,
    #[doc(hidden)]
    pub test_faults: StreamTestFaults,
    use_pack_file: bool,
    pub staging_bytes: usize,
}

impl Drop for GlimmerLayerStreamer {
    /// A pass that failed on the GPU never frees its slots. The reads waiting for them would block the queue
    /// for the next engine until Metal gives up on them, so let them run. They keep their buffers alive.
    fn drop(&mut self) {
        if let Some(ev) = &self.slot_free_ev {
            ev.signal_at_least(self.ev_counter.get());
        }
    }
}

impl GlimmerLayerStreamer {
    #[inline]
    pub fn has_hw_io(&self) -> bool {
        self.io_queue.is_some()
            && self.io_file.is_some()
            && self.io_done_ev.is_some()
            && self.slot_free_ev.is_some()
    }

    #[inline]
    pub fn io_done_event(&self) -> Option<&MetalSharedEvent> {
        self.io_done_ev.as_ref()
    }

    #[inline]
    pub fn slot_free_event(&self) -> Option<&MetalSharedEvent> {
        self.slot_free_ev.as_ref()
    }

    #[inline]
    pub fn next_event_value(&self) -> u64 {
        let v = self.ev_counter.get() + 1;
        self.ev_counter.set(v);
        v
    }

    #[inline]
    pub fn layer_views(&self, streamed_idx: usize, slot: usize) -> GlimmerLayerWeights {
        self.layers[streamed_idx].to_layer_weights(&self.staging[slot & 1])
    }

    #[inline]
    pub fn attn_norm(&self, streamed_idx: usize) -> &BufferView {
        &self.layers[streamed_idx].attn_norm
    }

    /// Enqueues an async `MTLIOCommandBuffer` that loads all 8 matrices of `streamed_idx` into
    /// `staging[slot]`, optionally waiting on `slot_free_ev >= wait_free` first and signaling
    /// `io_done_ev = signal_done` upon completion.
    pub fn enqueue_hw_load(
        &self,
        streamed_idx: usize,
        slot: usize,
        wait_free: Option<u64>,
        signal_done: u64,
    ) {
        let (Some(q), Some(file), Some(io_ev), Some(free_ev)) = (
            self.io_queue.as_ref(),
            self.io_file.as_ref(),
            self.io_done_ev.as_ref(),
            self.slot_free_ev.as_ref(),
        ) else {
            return;
        };
        let batch = q.begin_batch();
        if let Some(wf) = wait_free {
            batch.wait_event(free_ev, wf);
        }
        let dst = &self.staging[slot & 1];
        let mut skew = 0;
        if StreamTestFaults::take(&self.test_faults.fail_loads) {
            // Reads nothing and reports it, like a device that went away.
            self.io_chain.fail(signal_done, "injected");
            skew = 1usize << 40;
        }
        for m in self.layers[streamed_idx].all_mats() {
            batch.load_buffer(dst, m.staging_offset, m.byte_size, file, m.file_offset + skew);
        }
        batch.signal_event(io_ev, signal_done);
        batch.commit_chained(io_ev, signal_done, &self.io_chain);
        self.last_io.set(signal_done);
    }

    /// Commits `cmd`, which used a staging buffer last, and signals `slot_free_event = free` when the
    /// GPU is done with it.
    pub fn flush_streamed(&self, cmd: &mut CommandBatch<'_>, free: u64) -> Result<()> {
        let free_ev = self.slot_free_ev.as_ref().expect("hardware streaming");
        if StreamTestFaults::take(&self.test_faults.fail_gpu) {
            self.gpu_chain.fail(free, "injected");
        } else {
            cmd.encode_signal_event(free_ev, free)?;
        }
        cmd.flush_async_chained("glm_stream_next", free_ev, free, &self.gpu_chain)?;
        self.last_free.set(free);
        Ok(())
    }

    /// Forgets errors of an earlier pass. Call it before the first load, while the GPU is idle.
    pub fn begin_pass(&self) {
        self.io_chain.clear_failures();
        self.gpu_chain.clear_failures();
    }

    /// Error of a finished pass, if one of its loads or streamed command buffers failed.
    pub fn check_pass(&self) -> Result<()> {
        if !self.io_chain.wait_completed(self.last_io.get(), STREAM_WAIT_MS)
            || !self.gpu_chain.wait_completed(self.last_free.get(), STREAM_WAIT_MS)
        {
            return Err(EngineError::Unsupported("streamed layer timed out".into()));
        }
        if self.io_file.as_ref().is_some_and(|f| f.is_truncated()) {
            return Err(EngineError::Unsupported("streamed layer read failed: the weight file got shorter".into()));
        }
        if let Some(e) = self.io_chain.any_failure() {
            return Err(EngineError::Unsupported(format!("streamed layer read failed: {e}")));
        }
        match self.gpu_chain.any_failure() {
            Some(e) => Err(EngineError::Unsupported(format!("streamed layer failed on the GPU: {e}"))),
            None => Ok(()),
        }
    }

    /// Brings the two queues back to a known state after a failed pass: lets every queued load run and
    /// waits for them. Returns whether a load had failed.
    pub fn recover(&self, device: &MetalDevice) -> bool {
        let Some(free_ev) = &self.slot_free_ev else {
            return false;
        };
        free_ev.signal_at_least(self.ev_counter.get());
        self.io_chain.wait_completed(self.last_io.get(), STREAM_WAIT_MS);
        // The queue is serial, so this returns after every command buffer of the failed pass. One of
        // them may have signalled a lower value in the meantime.
        let _ = CommandBatch::begin(device, None, Some("glm_stream_recover")).map(CommandBatch::commit_and_wait);
        free_ev.signal_at_least(self.ev_counter.get());
        self.io_chain.any_failure().is_some()
    }

    /// Synchronous fallback loader (uses `pread` when backed by a file, else slice copy) when
    /// `MTLIOCommandQueue` is unavailable (e.g., synthetic in-memory GGUFs or paravirtual GPUs).
    pub fn load_layer_cpu(
        &self,
        gguf: &GgufFile,
        pack: Option<&LoopyPack>,
        streamed_idx: usize,
        slot: usize,
    ) -> Result<()> {
        let dst_buf = &self.staging[slot & 1];
        let spec = &self.layers[streamed_idx];
        // Safety: caller ensures GPU is idle on `staging[slot]`.
        let dst_all = unsafe { std::slice::from_raw_parts_mut(dst_buf.contents_ptr(), dst_buf.len()) };

        let backing_file = if self.use_pack_file {
            pack.and_then(|p| p.backing_file())
        } else {
            gguf.backing_file()
        };
        let fallback_slice = if self.use_pack_file {
            pack.map(|p| p.data_slice()).unwrap_or(&[])
        } else {
            gguf.gguf_data_slice()
        };

        for m in spec.all_mats() {
            let dst = &mut dst_all[m.staging_offset..m.staging_offset + m.byte_size];
            #[cfg(unix)]
            if let Some(f) = backing_file {
                f.read_exact_at(dst, m.file_offset as u64)
                    .map_err(|e| EngineError::Unsupported(format!("stream pread failed: {e}")))?;
                continue;
            }
            dst.copy_from_slice(&fallback_slice[m.data_offset..m.data_offset + m.byte_size]);
        }
        Ok(())
    }
}

pub struct GlimmerWeights {
    gguf: Arc<GgufFile>,
    _pack: Option<Arc<LoopyPack>>,
    config: GlimmerConfig,
    param_stats: ParamStats,
    device: MetalDevice,
    pipelines: Arc<PipelineCache>,
    _residency: Option<ResidencySet>,
    layer_residency: Option<LayerResidency>,
    _chunks: Vec<Chunk>,
    _extra_buffers: Vec<Arc<MetalBuffer>>,
    gpu_bytes: usize,
    all_layers_bytes: usize,
    pub token_embd: GlimmerMat,
    pub output: GlimmerMat,
    pub output_1b: Option<Head1bWeights>,
    /// `true` when `output.weight` was skipped from GPU mapping and Stage-2 refine reads
    /// shortlisted rows from disk (`pread`) into a tiny staging buffer (~551 MiB RAM saved).
    pub output_disk_backed: bool,
    pub output_norm: BufferView,
    /// Resident layers `0 .. n_resident_layers()`.
    pub layers: Vec<GlimmerLayerWeights>,
    /// Double-buffered async layer streamer for layers `n_resident_layers() .. n_layers` (if any).
    pub streamer: Option<GlimmerLayerStreamer>,
}

#[derive(Clone, Debug)]
pub struct DFlash2LayerWeights {
    pub attn_norm: BufferView,
    pub ffn_norm: BufferView,
    pub q_norm: BufferView,
    pub k_norm: BufferView,
    pub wq: GlimmerMat,
    pub wk: GlimmerMat,
    pub wv: GlimmerMat,
    pub wo: GlimmerMat,
    pub gate: GlimmerMat,
    pub up: GlimmerMat,
    pub down: GlimmerMat,
    pub attn_conv_base: BufferView,
    pub attn_conv_proj: GlimmerMat,
    pub ffn_conv_base: BufferView,
    pub ffn_conv_proj: GlimmerMat,
}

/// Item that can occupy a DFlash-2 streaming staging slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DflStreamItem {
    /// Tap projection `fc.weight` (~119 MiB; cached across prefill chunks and prefetched during target verify).
    Fc,
    /// Draft-only heavy matrices of streamed drafter layer `s` (`0..n_streamed_layers`).
    Layer(usize),
}

/// Resident norms + `wk`/`wv` (~5.6 MiB/layer) + file offsets of the 7 heavy draft-only matrices
/// (~124 MiB/layer) for one streamed DFlash-2 drafter layer.
#[derive(Clone, Debug)]
pub struct StreamedDFlash2LayerSpec {
    pub attn_norm: BufferView,
    pub ffn_norm: BufferView,
    pub q_norm: BufferView,
    pub k_norm: BufferView,
    pub wk: GlimmerMat,
    pub wv: GlimmerMat,
    pub attn_conv_base: BufferView,
    pub ffn_conv_base: BufferView,
    pub wq: StreamedMatSpec,
    pub wo: StreamedMatSpec,
    pub gate: StreamedMatSpec,
    pub up: StreamedMatSpec,
    pub down: StreamedMatSpec,
    pub attn_conv_proj: StreamedMatSpec,
    pub ffn_conv_proj: StreamedMatSpec,
    pub total_staging_bytes: usize,
}

impl StreamedDFlash2LayerSpec {
    fn all_mats(&self) -> [&StreamedMatSpec; 7] {
        [
            &self.wq,
            &self.wo,
            &self.gate,
            &self.up,
            &self.down,
            &self.attn_conv_proj,
            &self.ffn_conv_proj,
        ]
    }

    pub fn to_layer_weights(&self, staging: &Arc<MetalBuffer>) -> DFlash2LayerWeights {
        DFlash2LayerWeights {
            attn_norm: self.attn_norm.clone(),
            ffn_norm: self.ffn_norm.clone(),
            q_norm: self.q_norm.clone(),
            k_norm: self.k_norm.clone(),
            wq: self.wq.to_mat(staging),
            wk: self.wk.clone(),
            wv: self.wv.clone(),
            wo: self.wo.to_mat(staging),
            gate: self.gate.to_mat(staging),
            up: self.up.to_mat(staging),
            down: self.down.to_mat(staging),
            attn_conv_base: self.attn_conv_base.clone(),
            attn_conv_proj: self.attn_conv_proj.to_mat(staging),
            ffn_conv_base: self.ffn_conv_base.clone(),
            ffn_conv_proj: self.ffn_conv_proj.to_mat(staging),
        }
    }
}

/// Async 1- or 2-slot streamer for DFlash-2 drafter weights (`fc.weight` + draft-only layer bodies),
/// letting all 52 target layers stay permanently resident in GPU RAM while saving ~490–614 MiB.
pub struct DFlash2LayerStreamer {
    pub n_resident_layers: usize,
    pub staging: Vec<Arc<MetalBuffer>>,
    pub fc: Option<StreamedMatSpec>,
    pub layers: Vec<StreamedDFlash2LayerSpec>,
    slot_item: Cell<[Option<DflStreamItem>; 2]>,
    slot_pending_io: Cell<[u64; 2]>,
    slot_last_free: Cell<[u64; 2]>,
    io_queue: Option<Arc<MetalIoQueue>>,
    io_file: Option<MetalIoFileHandle>,
    fc_io_file: Option<MetalIoFileHandle>,
    io_done_ev: Option<MetalSharedEvent>,
    slot_free_ev: Option<MetalSharedEvent>,
    ev_counter: Cell<u64>,
    use_pack_file: bool,
    fc_use_pack_file: bool,
    pub staging_bytes: usize,
}

impl DFlash2LayerStreamer {
    #[inline]
    pub fn has_hw_io(&self) -> bool {
        self.io_queue.is_some()
            && self.io_file.is_some()
            && self.io_done_ev.is_some()
            && self.slot_free_ev.is_some()
            && (self.fc.is_none() || self.fc_use_pack_file == self.use_pack_file || self.fc_io_file.is_some())
    }

    #[inline]
    pub fn n_slots(&self) -> usize {
        self.staging.len()
    }

    #[inline]
    pub fn io_done_event(&self) -> Option<&MetalSharedEvent> {
        self.io_done_ev.as_ref()
    }

    #[inline]
    pub fn slot_free_event(&self) -> Option<&MetalSharedEvent> {
        self.slot_free_ev.as_ref()
    }

    #[inline]
    pub fn next_event_value(&self) -> u64 {
        let v = self.ev_counter.get() + 1;
        self.ev_counter.set(v);
        v
    }

    #[inline]
    pub fn slot_item(&self, slot: usize) -> Option<DflStreamItem> {
        self.slot_item.get()[slot % self.staging.len()]
    }

    #[inline]
    pub fn take_pending_io(&self, slot: usize) -> Option<u64> {
        let s = slot % self.staging.len();
        let mut p = self.slot_pending_io.get();
        let v = p[s];
        if v > 0 {
            p[s] = 0;
            self.slot_pending_io.set(p);
            Some(v)
        } else {
            None
        }
    }

    #[inline]
    pub fn record_slot_free(&self, slot: usize, free_ev_val: u64) {
        let s = slot % self.staging.len();
        let mut f = self.slot_last_free.get();
        f[s] = free_ev_val;
        self.slot_last_free.set(f);
    }

    /// Clears recorded GPU slot-free barriers after a `commit_and_wait()` completes on the drafter.
    #[inline]
    pub fn mark_gpu_idle(&self) {
        self.slot_last_free.set([0, 0]);
    }

    #[inline]
    pub fn fc_view(&self, slot: usize) -> Option<GlimmerMat> {
        self.fc
            .as_ref()
            .map(|spec| spec.to_mat(&self.staging[slot % self.staging.len()]))
    }

    #[inline]
    pub fn layer_views(&self, streamed_idx: usize, slot: usize) -> DFlash2LayerWeights {
        self.layers[streamed_idx].to_layer_weights(&self.staging[slot % self.staging.len()])
    }

    /// Enqueues an async `MTLIOCommandBuffer` loading `item` into `staging[slot]` (waiting on any
    /// prior committed GPU signal for `slot`), recording it as pending so the next GPU consumer
    /// waits on `io_done_ev = returned_val`.
    pub fn enqueue_hw_load_bg(&self, item: DflStreamItem, slot: usize) -> Option<u64> {
        let (Some(q), Some(file), Some(io_ev), Some(free_ev)) = (
            self.io_queue.as_ref(),
            self.io_file.as_ref(),
            self.io_done_ev.as_ref(),
            self.slot_free_ev.as_ref(),
        ) else {
            return None;
        };
        let s = slot % self.staging.len();
        let mut frees = self.slot_last_free.get();
        let wait_free = frees[s];
        frees[s] = 0;
        self.slot_last_free.set(frees);

        let done_val = self.next_event_value();
        let batch = q.begin_batch();
        if wait_free > 0 {
            batch.wait_event(free_ev, wait_free);
        }
        let dst = &self.staging[s];
        match item {
            DflStreamItem::Fc => {
                if let Some(ref m) = self.fc {
                    let f = self.fc_io_file.as_ref().unwrap_or(file);
                    batch.load_buffer(dst, m.staging_offset, m.byte_size, f, m.file_offset);
                }
            }
            DflStreamItem::Layer(idx) => {
                for m in self.layers[idx].all_mats() {
                    batch.load_buffer(dst, m.staging_offset, m.byte_size, file, m.file_offset);
                }
            }
        }
        batch.signal_event(io_ev, done_val);
        batch.commit();

        let mut items = self.slot_item.get();
        items[s] = Some(item);
        self.slot_item.set(items);
        let mut pending = self.slot_pending_io.get();
        pending[s] = done_val;
        self.slot_pending_io.set(pending);
        Some(done_val)
    }

    /// Prefetches `fc.weight` (when streamed) and the first 1..2 streamed drafter layers in the
    /// background while the 52-layer resident target model executes on GPU.
    pub fn prefetch_for_next_step(&self) {
        if !self.has_hw_io() {
            return;
        }
        if self.fc.is_some() {
            if self.slot_item(0) != Some(DflStreamItem::Fc) {
                let _ = self.enqueue_hw_load_bg(DflStreamItem::Fc, 0);
            }
            if self.staging.len() >= 2
                && !self.layers.is_empty()
                && self.slot_item(1) != Some(DflStreamItem::Layer(0))
            {
                let _ = self.enqueue_hw_load_bg(DflStreamItem::Layer(0), 1);
            }
        } else if !self.layers.is_empty() {
            if self.slot_item(0) != Some(DflStreamItem::Layer(0)) {
                let _ = self.enqueue_hw_load_bg(DflStreamItem::Layer(0), 0);
            }
            if self.staging.len() >= 2
                && self.layers.len() > 1
                && self.slot_item(1) != Some(DflStreamItem::Layer(1))
            {
                let _ = self.enqueue_hw_load_bg(DflStreamItem::Layer(1), 1);
            }
        }
    }

    /// Drains any in-flight background DMA loads on the serial IO queue (safe before drop/reset).
    pub fn drain_pending_io(&self) {
        let p = self.slot_pending_io.get();
        if p[0] == 0 && p[1] == 0 {
            return;
        }
        if let Some(q) = self.io_queue.as_ref() {
            let _ = q.begin_batch().commit_and_wait();
        }
        self.slot_pending_io.set([0, 0]);
    }

    /// Synchronous CPU fallback loader (`pread` or mmap slice copy) when `MTLIOCommandQueue` is
    /// unavailable (e.g. synthetic in-memory GGUFs or paravirtual GPUs).
    pub fn load_item_cpu(
        &self,
        gguf: &GgufFile,
        pack: Option<&LoopyPack>,
        item: DflStreamItem,
        slot: usize,
    ) -> Result<()> {
        let s = slot % self.staging.len();
        if self.slot_item(s) == Some(item) {
            return Ok(());
        }
        let dst_buf = &self.staging[s];
        // Safety: caller ensures GPU is idle on `staging[s]`.
        let dst_all = unsafe { std::slice::from_raw_parts_mut(dst_buf.contents_ptr(), dst_buf.len()) };

        let use_pack = match item {
            DflStreamItem::Fc => self.fc_use_pack_file,
            DflStreamItem::Layer(_) => self.use_pack_file,
        };
        let backing_file = if use_pack {
            pack.and_then(|p| p.backing_file())
        } else {
            gguf.backing_file()
        };
        let fallback_slice = if use_pack {
            pack.map(|p| p.data_slice()).unwrap_or(&[])
        } else {
            gguf.gguf_data_slice()
        };

        let mut copy_mat = |m: &StreamedMatSpec| -> Result<()> {
            let dst = &mut dst_all[m.staging_offset..m.staging_offset + m.byte_size];
            #[cfg(unix)]
            if let Some(f) = backing_file {
                f.read_exact_at(dst, m.file_offset as u64)
                    .map_err(|e| EngineError::Unsupported(format!("dfl stream pread failed: {e}")))?;
                return Ok(());
            }
            dst.copy_from_slice(&fallback_slice[m.data_offset..m.data_offset + m.byte_size]);
            Ok(())
        };

        match item {
            DflStreamItem::Fc => {
                if let Some(ref m) = self.fc {
                    copy_mat(m)?;
                }
            }
            DflStreamItem::Layer(idx) => {
                for m in self.layers[idx].all_mats() {
                    copy_mat(m)?;
                }
            }
        }
        let mut items = self.slot_item.get();
        items[s] = Some(item);
        self.slot_item.set(items);
        Ok(())
    }
}

impl Drop for DFlash2LayerStreamer {
    fn drop(&mut self) {
        self.drain_pending_io();
    }
}

/// Options controlling how [`DFlash2Weights`] maps or streams drafter weights.
#[derive(Clone, Copy, Debug, Default)]
pub struct DFlash2WeightLoadOptions {
    /// Number of drafter layers kept resident (`None` = all layers resident).
    pub resident_layers: Option<usize>,
    /// Also stream `fc.weight` (~119 MiB) into the same staging buffer (cached across prefill).
    pub stream_fc: bool,
    /// Staging buffer count (`1` or `2`; `0` defaults to `2`).
    pub stream_slots: usize,
}

pub struct DFlash2Weights {
    gguf: Arc<GgufFile>,
    _pack: Option<Arc<LoopyPack>>,
    config: DFlash2Config,
    device: MetalDevice,
    _residency: Option<ResidencySet>,
    _chunks: Vec<Chunk>,
    _extra_buffers: Vec<Arc<MetalBuffer>>,
    gpu_bytes: usize,
    pub fc: GlimmerMat,
    pub enc_norm: BufferView,
    pub output_norm: BufferView,
    pub selector_hidden: GlimmerMat,
    pub selector_prev: GlimmerMat,
    pub selector_next: GlimmerMat,
    pub layers: Vec<DFlash2LayerWeights>,
    pub streamer: Option<DFlash2LayerStreamer>,
}

fn map_gguf_chunks(
    device: &MetalDevice,
    gguf: &Arc<GgufFile>,
    skip_names: &HashSet<String>,
    label_prefix: &str,
    max_chunk: usize,
) -> Result<(Vec<Chunk>, usize)> {
    let raw = gguf.gguf_data_slice();
    let page = device.page_size().max(16384);
    let max_len = align_down(
        device.max_buffer_length().min(device.max_weight_buffer(max_chunk)),
        page,
    )
    .saturating_sub(page);

    let mut spans: Vec<(usize, usize)> = gguf
        .tensors()
        .iter()
        .filter(|t| t.byte_size > 0 && !skip_names.contains(t.name.as_str()))
        .map(|t| (t.byte_offset as usize, t.byte_offset as usize + t.byte_size))
        .collect();
    spans.sort_by_key(|&(s, _)| s);

    let mut ranges: Vec<(usize, usize)> = Vec::new();
    let mut gpu_bytes = 0usize;
    for (s, e) in spans {
        gpu_bytes += e - s;
        match ranges.last_mut() {
            Some((cs, ce))
                if s <= *ce + CHUNK_GAP_SPLIT
                    && align_up(e, page) - align_down(*cs, page) <= max_len =>
            {
                *ce = (*ce).max(e);
            }
            _ => ranges.push((s, e)),
        }
    }

    let owner: Arc<dyn Any + Send + Sync> = gguf.clone();
    let base_aligned = (raw.as_ptr() as usize).is_multiple_of(page);
    let mut chunks = Vec::with_capacity(ranges.len());
    for (i, (s, e)) in ranges.into_iter().enumerate() {
        if base_aligned {
            let start = align_down(s, page);
            let end = align_up(e, page).min(align_up(raw.len(), page));
            // Safety: GGUF mmap is immutable and kept alive by `owner`.
            let buffer = unsafe {
                device.wrap_bytes_nocopy_raw(
                    raw.as_ptr().add(start),
                    end - start,
                    Some(owner.clone()),
                    Some(&format!("{label_prefix}_{i}")),
                )?
            };
            chunks.push(Chunk { start, end, buffer });
        } else {
            let start = s;
            let end = e.min(raw.len());
            let buffer = device.alloc_shared_init(&raw[start..end], Some(&format!("{label_prefix}_{i}")))?;
            chunks.push(Chunk { start, end, buffer });
        }
    }
    Ok((chunks, gpu_bytes))
}

fn resolve_glimmer_pack(gguf: &GgufFile) -> Option<Arc<LoopyPack>> {
    if std::env::var("LOOPY_NO_PACK")
        .is_ok_and(|v| matches!(v.trim(), "1" | "true" | "TRUE"))
    {
        return None;
    }
    let pack_path: PathBuf = match std::env::var_os("LOOPY_PACK_PATH").filter(|s| !s.is_empty()) {
        Some(path) => PathBuf::from(path),
        None => LoopyPack::default_cache_path(gguf).ok()?,
    };
    let expected_fp = LoopyPack::effective_fingerprint(gguf);
    if pack_path.exists() {
        if let Ok(pack) = LoopyPack::open(&pack_path) {
            if pack.source_fingerprint() == expected_fp {
                return Some(Arc::new(pack));
            }
        }
    }
    if std::env::var("LOOPY_PACK_AUTO_BUILD").is_ok_and(|v| v.trim() == "1")
        && LoopyPack::build_to_path(gguf, &pack_path).is_ok()
    {
        if let Ok(pack) = LoopyPack::open(&pack_path) {
            return Some(Arc::new(pack));
        }
    }
    None
}

fn map_pack_chunks(
    device: &MetalDevice,
    pack: &Arc<LoopyPack>,
    skip_names: &HashSet<String>,
    label_prefix: &str,
    max_chunk: usize,
) -> Result<(Vec<Chunk>, usize)> {
    let raw = pack.data_slice();
    let page = device.page_size().max(16384);
    let max_len = align_down(
        device.max_buffer_length().min(device.max_weight_buffer(max_chunk)),
        page,
    )
    .saturating_sub(page);

    let mut spans: Vec<(usize, usize)> = pack
        .entries()
        .iter()
        .filter(|e| !skip_names.contains(e.name.as_str()))
        .filter_map(|e| {
            let sz = e.layout.total_bytes();
            (sz > 0).then(|| {
                let s = e.layout.base_offset();
                (s, s + sz)
            })
        })
        .collect();
    spans.sort_by_key(|&(s, _)| s);

    let mut ranges: Vec<(usize, usize)> = Vec::new();
    let mut gpu_bytes = 0usize;
    for (s, e) in spans {
        gpu_bytes += e - s;
        match ranges.last_mut() {
            Some((cs, ce))
                if s <= *ce + CHUNK_GAP_SPLIT
                    && align_up(e, page) - align_down(*cs, page) <= max_len =>
            {
                *ce = (*ce).max(e);
            }
            _ => ranges.push((s, e)),
        }
    }

    let owner: Arc<dyn Any + Send + Sync> = pack.clone();
    let base_aligned = (raw.as_ptr() as usize).is_multiple_of(page);
    let mut chunks = Vec::with_capacity(ranges.len());
    for (i, (s, e)) in ranges.into_iter().enumerate() {
        if base_aligned {
            let start = align_down(s, page);
            let end = align_up(e, page).min(align_up(raw.len(), page));
            let buffer = unsafe {
                device.wrap_bytes_nocopy_raw(
                    raw.as_ptr().add(start),
                    end - start,
                    Some(owner.clone()),
                    Some(&format!("{label_prefix}_{i}")),
                )?
            };
            chunks.push(Chunk { start, end, buffer });
        } else {
            let start = s;
            let end = e.min(raw.len());
            let buffer = device.alloc_shared_init(&raw[start..end], Some(&format!("{label_prefix}_{i}")))?;
            chunks.push(Chunk { start, end, buffer });
        }
    }
    Ok((chunks, gpu_bytes))
}

fn make_residency(
    device: &MetalDevice,
    chunks: &[Chunk],
    extra_bufs: &[&MetalBuffer],
    label: &str,
    reserve_bytes: usize,
) -> Option<ResidencySet> {
    let env = std::env::var("LOOPY_GLIMMER_RESIDENCY").ok();
    let force_all = match env.as_deref().map(str::trim) {
        Some("0" | "false" | "off") => return None,
        Some("1" | "true" | "on") => true,
        _ => false,
    };
    let ws = gpu_limit(device);
    let budget = if force_all || ws == 0 {
        usize::MAX
    } else {
        ws.saturating_sub(reserve_bytes)
    };

    // Pin all buffers that fit within `ws` (hot extra buffers like `output_1b` first, then weight
    // chunks in order) instead of dropping residency completely when total slightly exceeds 96%
    // of `ws`. Deduplicate by MetalBuffer identity since mmap'd `output_1b` shares one buffer.
    let mut pinned: Vec<&MetalBuffer> = Vec::with_capacity(extra_bufs.len() + chunks.len());
    let mut pinned_bytes = 0usize;
    for buf in extra_bufs
        .iter()
        .copied()
        .chain(chunks.iter().map(|c| c.buffer.as_ref()))
    {
        if pinned.iter().any(|&b| std::ptr::eq(b, buf)) {
            continue;
        }
        let len = buf.len();
        if pinned_bytes.saturating_add(len) <= budget {
            pinned.push(buf);
            pinned_bytes = pinned_bytes.saturating_add(len);
        }
    }
    if pinned.is_empty() {
        return None;
    }
    match device.new_residency_set(pinned.len(), Some(label)) {
        Ok(rs) => {
            rs.add_buffers(pinned);
            rs.commit();
            rs.request_residency();
            Some(rs)
        }
        Err(_) => None,
    }
}

const HEAD1B_MAGIC: [u8; 4] = *b"H1B2";
const HEAD1B_HDR: usize = 64;

// The disk path only needs Metal for the sign-bit shortlist. CPU dequantization and
// dot_row_f32 both support Q8_0, even though the GPU-only refinement shader does not.
// A lean pack omits output.weight, so its rows must come from the slim GGUF.
fn supports_glimmer_head(ty: QuantType, disk_refine: bool) -> bool {
    Qwen4QuantKernels::supports(ty) || (disk_refine && ty == QuantType::Q8_0)
}

fn build_or_load_head_1b_forced(
    device: &MetalDevice,
    gguf: &GgufFile,
    output: &GlimmerMat,
    force_enable: bool,
    extra: &mut Vec<Arc<MetalBuffer>>,
) -> Result<Option<Head1bWeights>> {
    let env = std::env::var("LOOPY_GLIMMER_HEAD_2STAGE").ok();
    let force_on = force_enable || matches!(env.as_deref().map(str::trim), Some("1" | "true" | "on"));
    let force_off = !force_enable && matches!(env.as_deref().map(str::trim), Some("0" | "false" | "off"));
    let vocab = output.rows as usize;
    let cols = output.cols as usize;
    if force_off
        || !cols.is_multiple_of(256)
        || !supports_glimmer_head(output.ty, force_enable)
        || (!force_on && vocab < 4096)
    {
        return Ok(None);
    }

    let n_steps = cols / 64;
    let vocab_pad = align_up(vocab, 128);
    let rnorm_bytes = align_up(vocab * 4, 64);
    let bits_u32_len = n_steps * vocab_pad * 2;
    let bits_bytes = align_up(bits_u32_len * 4, 64);
    let total_file_bytes = HEAD1B_HDR + rnorm_bytes + bits_bytes;
    let n_tg = (vocab.div_ceil(256) as u32).clamp(1, 128);
    let k_tg = 8u32;

    // Try zero-copy mmap cache when backed by a real GGUF on disk.
    let cache_path: Option<PathBuf> = LoopyPack::default_cache_path(gguf)
        .ok()
        .map(|p| p.with_extension("head1b"));
    let fp = LoopyPack::effective_fingerprint(gguf);

    if let Some(ref path) = cache_path {
        if path.exists() {
            if let Ok(file) = File::open(path) {
                if let Ok(mmap) = unsafe { Mmap::map(&file) } {
                    let ok = mmap.len() == total_file_bytes
                        && mmap[0..4] == HEAD1B_MAGIC
                        && mmap[4..20] == fp
                        && u32::from_le_bytes(mmap[36..40].try_into().unwrap()) as usize == vocab
                        && u32::from_le_bytes(mmap[40..44].try_into().unwrap()) as usize == cols;
                    if ok {
                        let page = device.page_size().max(16384);
                        if (mmap.as_ptr() as usize).is_multiple_of(page) {
                            let arc_map = Arc::new(mmap);
                            let owner: Arc<dyn Any + Send + Sync> = arc_map.clone();
                            let len_aligned = align_up(arc_map.len(), page);
                            // Safety: read-only file mmap kept alive by `owner`.
                            let buf = unsafe {
                                device.wrap_bytes_nocopy_raw(
                                    arc_map.as_ptr(),
                                    len_aligned,
                                    Some(owner),
                                    Some("glm_head_1b_mmap"),
                                )?
                            };
                            extra.push(buf.clone());
                            return Ok(Some(Head1bWeights {
                                rnorm: BufferView {
                                    buffer: buf.clone(),
                                    offset: HEAD1B_HDR,
                                    len: vocab * 4,
                                },
                                w_bits: BufferView {
                                    buffer: buf,
                                    offset: HEAD1B_HDR + rnorm_bytes,
                                    len: bits_u32_len * 4,
                                },
                                n_tg,
                                k_tg,
                                bytes: rnorm_bytes + bits_bytes,
                            }));
                        }
                    }
                }
            }
        }
    }

    // Parallel CPU pack: dequantize output.weight rows into 1-bit sign words + L1 mean magnitude,
    // then transpose to coalesced block-major layout [g = 0..cols/64][row = 0..vocab_pad] (uint2).
    let mut rnorm = vec![0.0f32; vocab];
    let words_per_row = cols / 32;
    let mut row_bits = vec![0u32; vocab * words_per_row];
    let row_bytes = output.ggml_type.row_byte_size(cols as u64)?;
    let raw_slice = &gguf.gguf_data_slice()[output.byte_offset..output.byte_offset + vocab * row_bytes];
    let ggml_ty = output.ggml_type;
    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 16);
    let rows_per_t = vocab.div_ceil(n_threads);
    let inv_cols = 1.0f32 / (cols as f32);

    std::thread::scope(|s| -> Result<()> {
        let mut handles = Vec::with_capacity(n_threads);
        let mut rn_rest = rnorm.as_mut_slice();
        let mut wb_rest = row_bits.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < vocab {
            let cnt = (vocab - r0).min(rows_per_t);
            let (rn_chunk, rn_next) = rn_rest.split_at_mut(cnt);
            let (wb_chunk, wb_next) = wb_rest.split_at_mut(cnt * words_per_row);
            rn_rest = rn_next;
            wb_rest = wb_next;
            let src_chunk = &raw_slice[r0 * row_bytes..(r0 + cnt) * row_bytes];
            handles.push(s.spawn(move || -> Result<()> {
                let mut tmp = vec![0.0f32; cols];
                for r in 0..cnt {
                    dequantize_row(ggml_ty, &src_chunk[r * row_bytes..(r + 1) * row_bytes], &mut tmp)?;
                    let mut abs_sum = 0.0f32;
                    let dst_w = &mut wb_chunk[r * words_per_row..(r + 1) * words_per_row];
                    for (w, dst) in dst_w.iter_mut().enumerate() {
                        let base = w * 32;
                        let mut bits = 0u32;
                        for b in 0..32 {
                            let v = tmp[base + b];
                            abs_sum += v.abs();
                            if v >= 0.0 {
                                bits |= 1u32 << b;
                            }
                        }
                        *dst = bits;
                    }
                    rn_chunk[r] = abs_sum * inv_cols;
                }
                Ok(())
            }));
            r0 += cnt;
        }
        for h in handles {
            h.join().map_err(|_| EngineError::Unsupported("head1b thread panicked".into()))??;
        }
        Ok(())
    })?;

    // Transpose [row][g*2 + 0..2] -> [g][row * 2 + 0..2] with vocab_pad row stride.
    let mut w_bits = vec![0u32; bits_u32_len];
    let steps_per_t = n_steps.div_ceil(n_threads);
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        let mut dst_rest = w_bits.as_mut_slice();
        let rb_ref = row_bits.as_slice();
        let mut g0 = 0usize;
        while g0 < n_steps {
            let cnt = (n_steps - g0).min(steps_per_t);
            let (dst_chunk, dst_next) = dst_rest.split_at_mut(cnt * vocab_pad * 2);
            dst_rest = dst_next;
            handles.push(s.spawn(move || {
                for lg in 0..cnt {
                    let g = g0 + lg;
                    let dst_g = &mut dst_chunk[lg * vocab_pad * 2..(lg + 1) * vocab_pad * 2];
                    for r in 0..vocab {
                        let src_off = r * words_per_row + g * 2;
                        dst_g[r * 2] = rb_ref[src_off];
                        dst_g[r * 2 + 1] = rb_ref[src_off + 1];
                    }
                }
            }));
            g0 += cnt;
        }
        for h in handles {
            let _ = h.join();
        }
    });
    drop(row_bits);

    // Persist sidecar cache for instant zero-copy mmap on subsequent runs.
    if let Some(ref path) = cache_path {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let tmp_path = path.with_extension("head1b.tmp");
        if let Ok(mut f) = File::create(&tmp_path) {
            let mut hdr = [0u8; HEAD1B_HDR];
            hdr[0..4].copy_from_slice(&HEAD1B_MAGIC);
            hdr[4..20].copy_from_slice(&fp);
            hdr[36..40].copy_from_slice(&(vocab as u32).to_le_bytes());
            hdr[40..44].copy_from_slice(&(cols as u32).to_le_bytes());
            let rn_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(rnorm.as_ptr() as *const u8, rnorm.len() * 4)
            };
            let wb_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(w_bits.as_ptr() as *const u8, w_bits.len() * 4)
            };
            let pad_rn = vec![0u8; rnorm_bytes - rn_bytes.len()];
            let pad_wb = vec![0u8; bits_bytes - wb_bytes.len()];
            if f.write_all(&hdr).is_ok()
                && f.write_all(rn_bytes).is_ok()
                && f.write_all(&pad_rn).is_ok()
                && f.write_all(wb_bytes).is_ok()
                && f.write_all(&pad_wb).is_ok()
                && f.sync_all().is_ok()
            {
                let _ = fs::rename(&tmp_path, path);
            } else {
                let _ = fs::remove_file(&tmp_path);
            }
        }
    }

    let rn_buf = device.alloc_shared_init(&rnorm, Some("glm_head_1b_rnorm"))?;
    let wb_buf = device.alloc_shared_init(&w_bits, Some("glm_head_1b_bits"))?;
    let bytes = rn_buf.len() + wb_buf.len();
    extra.push(rn_buf.clone());
    extra.push(wb_buf.clone());
    Ok(Some(Head1bWeights {
        rnorm: BufferView { buffer: rn_buf, offset: 0, len: vocab * 4 },
        w_bits: BufferView { buffer: wb_buf, offset: 0, len: bits_u32_len * 4 },
        n_tg,
        k_tg,
        bytes,
    }))
}

/// Pre-builds `<out_dir>/<hex(fp)>.head1b` on CPU without initializing Metal, so first model load
/// on iOS is instant and zero-copy mmapped. Falls back to `token_embd.weight` for tied-embedding
/// models where `output.weight` is absent. No-op if neither exists or a valid `.head1b` matching
/// `fp` already exists.
pub fn prebuild_glimmer_head_1b(gguf: &GgufFile, out_dir: &Path, fp: [u8; 16]) -> Result<()> {
    let Some(info) = gguf.tensor("output.weight").or_else(|| gguf.tensor("token_embd.weight")) else {
        return Ok(());
    };
    let cols = info.dims[0] as usize;
    let vocab = info.dims[1] as usize;
    if !cols.is_multiple_of(256)
        || QuantType::try_from(info.ggml_type)
            .ok()
            .is_none_or(|ty| !supports_glimmer_head(ty, true))
    {
        return Ok(());
    }
    let n_steps = cols / 64;
    let vocab_pad = align_up(vocab, 128);
    let rnorm_bytes = align_up(vocab * 4, 64);
    let bits_u32_len = n_steps * vocab_pad * 2;
    let bits_bytes = align_up(bits_u32_len * 4, 64);
    let total_file_bytes = HEAD1B_HDR + rnorm_bytes + bits_bytes;
    let path = out_dir.join(format!("{}.head1b", LoopyPack::fingerprint_hex(&fp)));
    if path.exists() {
        if let Ok(file) = File::open(&path) {
            if let Ok(mmap) = unsafe { Mmap::map(&file) } {
                let ok = mmap.len() == total_file_bytes
                    && mmap[0..4] == HEAD1B_MAGIC
                    && mmap[4..20] == fp
                    && u32::from_le_bytes(mmap[36..40].try_into().unwrap()) as usize == vocab
                    && u32::from_le_bytes(mmap[40..44].try_into().unwrap()) as usize == cols;
                if ok {
                    return Ok(());
                }
            }
        }
    }

    let mut rnorm = vec![0.0f32; vocab];
    let words_per_row = cols / 32;
    let mut row_bits = vec![0u32; vocab * words_per_row];
    let row_bytes = info.ggml_type.row_byte_size(cols as u64)?;
    let raw_slice = gguf.tensor_data(info);
    let ggml_ty = info.ggml_type;
    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 8);
    let rows_per_t = vocab.div_ceil(n_threads);
    let inv_cols = 1.0f32 / (cols as f32);

    std::thread::scope(|s| -> Result<()> {
        let mut handles = Vec::with_capacity(n_threads);
        let mut rn_rest = rnorm.as_mut_slice();
        let mut wb_rest = row_bits.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < vocab {
            let cnt = (vocab - r0).min(rows_per_t);
            let (rn_chunk, rn_next) = rn_rest.split_at_mut(cnt);
            let (wb_chunk, wb_next) = wb_rest.split_at_mut(cnt * words_per_row);
            rn_rest = rn_next;
            wb_rest = wb_next;
            let src_chunk = &raw_slice[r0 * row_bytes..(r0 + cnt) * row_bytes];
            handles.push(s.spawn(move || -> Result<()> {
                let mut tmp = vec![0.0f32; cols];
                for r in 0..cnt {
                    dequantize_row(ggml_ty, &src_chunk[r * row_bytes..(r + 1) * row_bytes], &mut tmp)?;
                    let mut abs_sum = 0.0f32;
                    let dst_w = &mut wb_chunk[r * words_per_row..(r + 1) * words_per_row];
                    for (w, dst) in dst_w.iter_mut().enumerate() {
                        let base = w * 32;
                        let mut bits = 0u32;
                        for b in 0..32 {
                            let v = tmp[base + b];
                            abs_sum += v.abs();
                            if v >= 0.0 {
                                bits |= 1u32 << b;
                            }
                        }
                        *dst = bits;
                    }
                    rn_chunk[r] = abs_sum * inv_cols;
                }
                Ok(())
            }));
            r0 += cnt;
        }
        for h in handles {
            h.join().map_err(|_| EngineError::Unsupported("head1b thread panicked".into()))??;
        }
        Ok(())
    })?;

    let mut w_bits = vec![0u32; bits_u32_len];
    let steps_per_t = n_steps.div_ceil(n_threads);
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        let mut dst_rest = w_bits.as_mut_slice();
        let rb_ref = row_bits.as_slice();
        let mut g0 = 0usize;
        while g0 < n_steps {
            let cnt = (n_steps - g0).min(steps_per_t);
            let (dst_chunk, dst_next) = dst_rest.split_at_mut(cnt * vocab_pad * 2);
            dst_rest = dst_next;
            handles.push(s.spawn(move || {
                for lg in 0..cnt {
                    let g = g0 + lg;
                    let dst_g = &mut dst_chunk[lg * vocab_pad * 2..(lg + 1) * vocab_pad * 2];
                    for r in 0..vocab {
                        let src_off = r * words_per_row + g * 2;
                        dst_g[r * 2] = rb_ref[src_off];
                        dst_g[r * 2 + 1] = rb_ref[src_off + 1];
                    }
                }
            }));
            g0 += cnt;
        }
        for h in handles {
            let _ = h.join();
        }
    });
    drop(row_bits);

    fs::create_dir_all(out_dir).map_err(|e| EngineError::Unsupported(format!("create_dir_all failed: {e}")))?;
    let tmp_path = path.with_extension(format!("head1b.tmp.{}", std::process::id()));
    let write_res = (|| -> std::io::Result<()> {
        let mut f = File::create(&tmp_path)?;
        let mut hdr = [0u8; HEAD1B_HDR];
        hdr[0..4].copy_from_slice(&HEAD1B_MAGIC);
        hdr[4..20].copy_from_slice(&fp);
        hdr[36..40].copy_from_slice(&(vocab as u32).to_le_bytes());
        hdr[40..44].copy_from_slice(&(cols as u32).to_le_bytes());
        let rn_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(rnorm.as_ptr() as *const u8, rnorm.len() * 4)
        };
        let wb_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(w_bits.as_ptr() as *const u8, w_bits.len() * 4)
        };
        let pad_rn = vec![0u8; rnorm_bytes - rn_bytes.len()];
        let pad_wb = vec![0u8; bits_bytes - wb_bytes.len()];
        f.write_all(&hdr)?;
        f.write_all(rn_bytes)?;
        f.write_all(&pad_rn)?;
        f.write_all(wb_bytes)?;
        f.write_all(&pad_wb)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(e) = write_res.and_then(|()| fs::rename(&tmp_path, &path)) {
        let _ = fs::remove_file(&tmp_path);
        return Err(EngineError::Unsupported(format!("write head1b failed: {e}")));
    }
    Ok(())
}

struct ChunkLookup<'a> {
    device: &'a MetalDevice,
    gguf: &'a Arc<GgufFile>,
    pack: Option<&'a LoopyPack>,
    chunks: &'a [Chunk],
    extra: Vec<Arc<MetalBuffer>>,
    extra_gpu_bytes: usize,
}

impl<'a> ChunkLookup<'a> {
    fn view_range(&self, name: &str, start: usize, byte_size: usize) -> Result<BufferView> {
        let end = start + byte_size;
        for c in self.chunks {
            if start >= c.start && end <= c.end {
                return Ok(BufferView {
                    buffer: c.buffer.clone(),
                    offset: start - c.start,
                    len: byte_size,
                });
            }
        }
        Err(EngineError::TensorError {
            name: name.to_string(),
            reason: format!("offset {start:#x}..{end:#x} outside mapped Metal chunks"),
        })
    }

    /// Maps a GGUF tensor zero-copy directly from `gguf.raw_bytes()` when it was excluded from
    /// `.lpack` (e.g. tied `token_embd.weight`, or `output.weight` with `head_disk_refine == false`).
    fn map_gguf_tensor_nocopy(&mut self, info: &TensorInfo) -> Result<BufferView> {
        let file_raw = self.gguf.raw_bytes();
        let page = self.device.page_size().max(16384);
        let s = info.byte_offset as usize;
        let e = s + info.byte_size;
        let abs_s = self.gguf.data_offset() + s;
        let abs_e = self.gguf.data_offset() + e;
        // Align against the page-aligned mmap start (`raw_bytes`), not `gguf_data_slice()`
        // (whose `data_offset` is only 32B-aligned), so excluded tensors stay zero-copy clean mmap.
        let (buf, rel_off) = if (file_raw.as_ptr() as usize).is_multiple_of(page) {
            let start = align_down(abs_s, page);
            let end = align_up(abs_e, page).min(align_up(file_raw.len(), page));
            let owner: Arc<dyn Any + Send + Sync> = self.gguf.clone();
            let b = unsafe {
                self.device.wrap_bytes_nocopy_raw(
                    file_raw.as_ptr().add(start),
                    end - start,
                    Some(owner),
                    Some(&info.name),
                )?
            };
            (b, abs_s - start)
        } else {
            let b = self.device.alloc_shared_init(&file_raw[abs_s..abs_e], Some(&info.name))?;
            (b, 0)
        };
        self.extra_gpu_bytes += info.byte_size;
        self.extra.push(buf.clone());
        Ok(BufferView {
            buffer: buf,
            offset: rel_off,
            len: info.byte_size,
        })
    }

    fn view_for(&mut self, info: &TensorInfo) -> Result<BufferView> {
        if let Some(pack) = self.pack {
            if let Some(entry) = pack.entry(&info.name) {
                if let PackedLayout::Raw { offset, byte_size, .. } = entry.layout {
                    return self.view_range(&info.name, offset, byte_size);
                }
            }
            return self.map_gguf_tensor_nocopy(info);
        }
        self.view_range(&info.name, info.byte_offset as usize, info.byte_size)
    }

    fn mat(&mut self, name: &str, cols: usize, rows: usize) -> Result<GlimmerMat> {
        // Check `.lpack` first so slim GGUFs (which omit packed layer weights to halve disk space)
        // resolve all layer matrices directly from the pack manifest.
        if let Some(pack) = self.pack {
            if let Some(entry) = pack.entry(name) {
                match entry.layout {
                    PackedLayout::Q4qIlv4 { ggml_type, n_rows, n_cols, offset, byte_size, .. }
                    | PackedLayout::Q4qIlv4Pair { ggml_type, n_rows, n_cols, offset, byte_size } => {
                        if n_cols != cols || n_rows != rows {
                            return Err(EngineError::TensorError {
                                name: name.to_string(),
                                reason: format!("expected [{cols}, {rows}], got [{n_cols}, {n_rows}] in pack"),
                            });
                        }
                        let ty = QuantType::try_from(ggml_type).map_err(|e| EngineError::TensorError {
                            name: name.to_string(),
                            reason: format!("unsupported Metal quant {ggml_type:?}: {e}"),
                        })?;
                        let view = self.view_range(name, offset, byte_size)?;
                        let raw_off = self.gguf.tensor(name).map_or(0, |t| t.byte_offset as usize);
                        return Ok(GlimmerMat {
                            view,
                            ty,
                            ggml_type,
                            rows: rows as u32,
                            cols: cols as u32,
                            byte_offset: raw_off,
                            byte_size,
                            ilv: true,
                        });
                    }
                    PackedLayout::Raw { ggml_type, dims, offset, byte_size, .. } => {
                        let n_elems = (dims[0] * dims[1] * dims[2] * dims[3]) as usize;
                        if dims[0] as usize != cols || n_elems != cols * rows {
                            return Err(EngineError::TensorError {
                                name: name.to_string(),
                                reason: format!("expected [{cols}, {rows}], got {dims:?} in pack"),
                            });
                        }
                        let ty = QuantType::try_from(ggml_type).map_err(|e| EngineError::TensorError {
                            name: name.to_string(),
                            reason: format!("unsupported Metal quant {ggml_type:?}: {e}"),
                        })?;
                        let view = self.view_range(name, offset, byte_size)?;
                        let raw_off = self.gguf.tensor(name).map_or(0, |t| t.byte_offset as usize);
                        return Ok(GlimmerMat {
                            view,
                            ty,
                            ggml_type,
                            rows: rows as u32,
                            cols: cols as u32,
                            byte_offset: raw_off,
                            byte_size,
                            ilv: false,
                        });
                    }
                    _ => {}
                }
            }
        }
        let info = self.gguf.require_tensor(name)?;
        if info.dims[0] as usize != cols || info.n_elements() != cols * rows {
            return Err(EngineError::TensorError {
                name: name.to_string(),
                reason: format!("expected [{cols}, {rows}], got {:?}", info.dims),
            });
        }
        let ty = QuantType::try_from(info.ggml_type).map_err(|e| EngineError::TensorError {
            name: name.to_string(),
            reason: format!("unsupported Metal quant {:?}: {e}", info.ggml_type),
        })?;
        let view = if self.pack.is_some() {
            self.map_gguf_tensor_nocopy(info)?
        } else {
            self.view_range(name, info.byte_offset as usize, info.byte_size)?
        };
        Ok(GlimmerMat {
            view,
            ty,
            ggml_type: info.ggml_type,
            rows: rows as u32,
            cols: cols as u32,
            byte_offset: info.byte_offset as usize,
            byte_size: info.byte_size,
            ilv: false,
        })
    }

    fn mat_cpu_only(&mut self, name: &str, cols: usize, rows: usize) -> Result<GlimmerMat> {
        let info = self.gguf.require_tensor(name)?;
        if info.dims[0] as usize != cols || info.n_elements() != cols * rows {
            return Err(EngineError::TensorError {
                name: name.to_string(),
                reason: format!("expected [{cols}, {rows}], got {:?}", info.dims),
            });
        }
        // CPU-only tables (embeddings, selector_prev/next, disk-backed output rows) are decoded
        // via `dequantize_row`/`dot_row_f32` using `ggml_type`, never dispatched on Metal kernels.
        let ty = QuantType::try_from(info.ggml_type).unwrap_or(QuantType::Q8_0);
        let dummy = self.device.alloc_shared_zeroed(16, Some("glm_cpu_only_dummy"))?;
        self.extra.push(dummy.clone());
        Ok(GlimmerMat {
            view: BufferView { buffer: dummy, offset: 0, len: 16 },
            ty,
            ggml_type: info.ggml_type,
            rows: rows as u32,
            cols: cols as u32,
            byte_offset: info.byte_offset as usize,
            byte_size: info.byte_size,
            ilv: false,
        })
    }

    fn f32_vec(&mut self, name: &str, len: usize) -> Result<BufferView> {
        if let Some(pack) = self.pack {
            if let Some(entry) = pack.entry(name) {
                if let PackedLayout::Raw { ggml_type, dims, offset, byte_size, .. } = entry.layout {
                    let n_elems = (dims[0] * dims[1] * dims[2] * dims[3]) as usize;
                    if n_elems != len {
                        return Err(EngineError::TensorError {
                            name: name.to_string(),
                            reason: format!("expected [{len}], got {dims:?} in pack"),
                        });
                    }
                    if ggml_type == GgmlType::F32 {
                        if let Ok(v) = self.view_range(name, offset, byte_size) {
                            return Ok(v);
                        }
                    }
                    let data = dequantize_tensor_to_f32(
                        ggml_type,
                        &pack.data_slice()[offset..offset + byte_size],
                        len,
                    )?;
                    let buf = self.device.alloc_shared_init(&data, Some(name))?;
                    let bytes = buf.len();
                    self.extra.push(buf.clone());
                    return Ok(BufferView { buffer: buf, offset: 0, len: bytes });
                }
            }
        }
        let info = self.gguf.require_tensor(name)?;
        if info.n_elements() != len {
            return Err(EngineError::TensorError {
                name: name.to_string(),
                reason: format!("expected [{len}], got {:?}", info.dims),
            });
        }
        if info.ggml_type == GgmlType::F32 {
            if let Ok(v) = self.view_for(info) {
                return Ok(v);
            }
        }
        let data = dequantize_tensor_to_f32(info.ggml_type, self.gguf.tensor_data(info), len)?;
        let buf = self.device.alloc_shared_init(&data, Some(name))?;
        let bytes = buf.len();
        self.extra.push(buf.clone());
        Ok(BufferView { buffer: buf, offset: 0, len: bytes })
    }

    fn streamed_mat_spec(
        &self,
        name: &str,
        cols: usize,
        rows: usize,
        staging_cursor: &mut usize,
    ) -> Result<StreamedMatSpec> {
        let staging_offset = align_up(*staging_cursor, 64);
        if let Some(pack) = self.pack {
            if let Some(entry) = pack.entry(name) {
                match entry.layout {
                    PackedLayout::Q4qIlv4 { ggml_type, n_rows, n_cols, offset, byte_size, .. }
                    | PackedLayout::Q4qIlv4Pair { ggml_type, n_rows, n_cols, offset, byte_size } => {
                        if n_cols != cols || n_rows != rows {
                            return Err(EngineError::TensorError {
                                name: name.to_string(),
                                reason: format!("expected [{cols}, {rows}], got [{n_cols}, {n_rows}] in pack"),
                            });
                        }
                        let ty = QuantType::try_from(ggml_type).map_err(|e| EngineError::TensorError {
                            name: name.to_string(),
                            reason: format!("unsupported Metal quant {ggml_type:?}: {e}"),
                        })?;
                        let raw_off = self.gguf.tensor(name).map_or(0, |t| t.byte_offset as usize);
                        *staging_cursor = staging_offset + byte_size;
                        return Ok(StreamedMatSpec {
                            file_offset: pack.data_offset() + offset,
                            data_offset: offset,
                            byte_size,
                            staging_offset,
                            ty,
                            ggml_type,
                            rows: rows as u32,
                            cols: cols as u32,
                            raw_byte_offset: raw_off,
                            ilv: true,
                        });
                    }
                    PackedLayout::Raw { ggml_type, dims, offset, byte_size, .. } => {
                        let n_elems = (dims[0] * dims[1] * dims[2] * dims[3]) as usize;
                        if dims[0] as usize != cols || n_elems != cols * rows {
                            return Err(EngineError::TensorError {
                                name: name.to_string(),
                                reason: format!("expected [{cols}, {rows}], got {dims:?} in pack"),
                            });
                        }
                        let ty = QuantType::try_from(ggml_type).map_err(|e| EngineError::TensorError {
                            name: name.to_string(),
                            reason: format!("unsupported Metal quant {ggml_type:?}: {e}"),
                        })?;
                        let raw_off = self.gguf.tensor(name).map_or(0, |t| t.byte_offset as usize);
                        *staging_cursor = staging_offset + byte_size;
                        return Ok(StreamedMatSpec {
                            file_offset: pack.data_offset() + offset,
                            data_offset: offset,
                            byte_size,
                            staging_offset,
                            ty,
                            ggml_type,
                            rows: rows as u32,
                            cols: cols as u32,
                            raw_byte_offset: raw_off,
                            ilv: false,
                        });
                    }
                    _ => {}
                }
            }
        }
        let info = self.gguf.require_tensor(name)?;
        if info.dims[0] as usize != cols || info.n_elements() != cols * rows {
            return Err(EngineError::TensorError {
                name: name.to_string(),
                reason: format!("expected [{cols}, {rows}], got {:?}", info.dims),
            });
        }
        let ty = QuantType::try_from(info.ggml_type).map_err(|e| EngineError::TensorError {
            name: name.to_string(),
            reason: format!("unsupported Metal quant {:?}: {e}", info.ggml_type),
        })?;
        let data_offset = info.byte_offset as usize;
        let byte_size = info.byte_size;
        *staging_cursor = staging_offset + byte_size;
        Ok(StreamedMatSpec {
            file_offset: self.gguf.data_offset() + data_offset,
            data_offset,
            byte_size,
            staging_offset,
            ty,
            ggml_type: info.ggml_type,
            rows: rows as u32,
            cols: cols as u32,
            raw_byte_offset: data_offset,
            ilv: false,
        })
    }
}

const STREAMED_LAYER_MAT_SUFFIXES: [&str; 8] = [
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_gate",
    "attn_output",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
];

const DFL_STREAMED_LAYER_MAT_SUFFIXES: [&str; 7] = [
    "attn_q",
    "attn_output",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
    "attn_conv_proj",
    "ffn_conv_proj",
];

fn dfl_tensor_bytes(gguf: &GgufFile, pack: Option<&LoopyPack>, name: &str) -> usize {
    if let Some(p) = pack {
        if let Some(e) = p.entry(name) {
            return e.layout.total_bytes();
        }
    }
    gguf.tensor(name).map_or(0, |t| t.byte_size)
}

fn layer_mat_bytes(gguf: &GgufFile, pack: Option<&LoopyPack>, il: usize) -> usize {
    let mut sum = 0usize;
    for sfx in STREAMED_LAYER_MAT_SUFFIXES {
        let name = format!("blk.{il}.{sfx}.weight");
        if let Some(p) = pack {
            if let Some(e) = p.entry(&name) {
                sum += align_up(e.layout.total_bytes(), 64);
                continue;
            }
        }
        if let Some(t) = gguf.tensor(&name) {
            sum += align_up(t.byte_size, 64);
        }
    }
    sum
}

/// Options controlling how [`GlimmerWeights`] maps weights into GPU memory.
#[derive(Clone, Copy, Debug, Default)]
pub struct GlimmerWeightLoadOptions {
    /// Keep only the 1-bit coarse `H1B2` head (~160 MiB) in GPU RAM and fetch Stage-2 exact
    /// shortlisted rows via `pread` (~2.8 MiB/step), freeing ~551 MiB of GPU RAM on iOS.
    pub head_disk_refine: bool,
    /// Optional explicit cap on GPU resident weight bytes. Any layers past this budget are
    /// automatically streamed via double-buffered `MTLIOCommandQueue` DMA.
    pub max_resident_bytes: Option<usize>,
    /// Optional explicit count of resident layers (`0..=n_layers`), e.g. from
    /// `LOOPY_GLIMMER_RESIDENT_LAYERS`.
    pub resident_layers_override: Option<usize>,
    /// Bytes to reserve out of the Metal residency set budget (e.g. for a DFlash-2 drafter +
    /// KV/scratch headroom so combined persistent residency stays under `recommendedMaxWorkingSetSize`).
    pub residency_reserve_bytes: usize,
    /// How to keep the weights resident; `LOOPY_GLIMMER_RESIDENCY` overrides it.
    pub residency: ResidencyMode,
}

/// Chooses the maximum number of resident target layers that fits in `budget`, sizing the
/// 2-slot streaming staging reserve from the actual streamed tail `per_layer[n_res..]`
/// rather than the global all-layer maximum (reclaims ~61 MiB on heterogeneous Ora-2.5bpw).
fn choose_resident_layers_for_budget(
    per_layer: &[usize],
    fixed_head_bytes: usize,
    budget: usize,
) -> usize {
    let n_layers = per_layer.len();
    let total_all: usize = fixed_head_bytes + per_layer.iter().sum::<usize>();
    if total_all <= budget {
        return n_layers;
    }
    let mut prefix_sum = vec![0usize; n_layers + 1];
    for il in 0..n_layers {
        prefix_sum[il + 1] = prefix_sum[il] + per_layer[il];
    }
    for n_res in (0..n_layers).rev() {
        let tail_max = per_layer[n_res..].iter().copied().max().unwrap_or(0);
        let staging_reserve = align_up(tail_max, 16384) * 2;
        if fixed_head_bytes + prefix_sum[n_res] + staging_reserve <= budget {
            return n_res;
        }
    }
    0
}

/// Computes fixed LM-head + norm GPU bytes (falling back to `token_embd.weight` for tied models
/// and accounting for `.head1b` whenever 2-stage or disk-refined head is eligible).
fn estimate_fixed_head_bytes(gguf: &GgufFile, config: &GlimmerConfig, disk_head_eligible: bool) -> usize {
    let head_info = gguf.tensor("output.weight").or_else(|| gguf.tensor("token_embd.weight"));
    let head_tensor_bytes = head_info.map_or(0, |t| t.byte_size);
    let head_1b_eligible = config.hidden_size.is_multiple_of(256)
        && head_info
            .and_then(|t| QuantType::try_from(t.ggml_type).ok())
            .is_some_and(|ty| supports_glimmer_head(ty, disk_head_eligible))
        && (disk_head_eligible || config.vocab_size >= 4096);
    let head_1b_bytes = if head_1b_eligible {
        (config.vocab_size.next_multiple_of(128) * (config.hidden_size / 8))
            + config.vocab_size * 4
    } else {
        0
    };
    if disk_head_eligible {
        head_1b_bytes + (16 << 20)
    } else {
        head_tensor_bytes + head_1b_bytes + (16 << 20)
    }
}

impl GlimmerWeights {
    pub fn load_from_gguf(device: MetalDevice, path: impl AsRef<Path>) -> Result<Self> {
        let gguf = Arc::new(GgufFile::open(path)?);
        Self::load_from_gguf_file(device, gguf)
    }

    pub fn load_from_gguf_file(device: MetalDevice, gguf: Arc<GgufFile>) -> Result<Self> {
        Self::load_from_gguf_file_with_options(device, gguf, GlimmerWeightLoadOptions::default())
    }

    pub fn load_from_gguf_file_with_options(
        device: MetalDevice,
        gguf: Arc<GgufFile>,
        wopts: GlimmerWeightLoadOptions,
    ) -> Result<Self> {
        let config = GlimmerConfig::from_gguf(&gguf)?;
        let param_stats = config.estimate_params(&gguf);
        let has_separate_output = gguf.tensor("output.weight").is_some();
        let head_info = gguf.tensor("output.weight").or_else(|| gguf.tensor("token_embd.weight"));
        let disk_head_eligible = wopts.head_disk_refine
            && config.hidden_size.is_multiple_of(256)
            && head_info
                .and_then(|t| QuantType::try_from(t.ggml_type).ok())
                .is_some_and(|ty| supports_glimmer_head(ty, true));
        let pack = resolve_glimmer_pack(&gguf);

        // Compute adaptive resident vs streamed layer split against available memory budget.
        let per_layer: Vec<usize> = (0..config.n_layers)
            .map(|il| layer_mat_bytes(&gguf, pack.as_deref(), il))
            .collect();
        let fixed_head_bytes = estimate_fixed_head_bytes(&gguf, &config, disk_head_eligible);

        let explicit_res = wopts.resident_layers_override.or_else(|| {
            std::env::var("LOOPY_GLIMMER_RESIDENT_LAYERS")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
        });
        let total_all: usize = fixed_head_bytes + per_layer.iter().sum::<usize>();
        // iOS closes an app for its dirty memory. The weights are clean pages of a mapped file, which do
        // not count, so what limits them is the GPU working set and not the free app memory.
        let fits_working_set = cfg!(target_os = "ios")
            && std::env::var("LOOPY_MEM_BUDGET_MB").is_err()
            && total_all <= device.recommended_max_working_set_size();
        let budget_opt = wopts.max_resident_bytes.or_else(|| {
            if fits_working_set {
                None
            } else if std::env::var("LOOPY_MEM_BUDGET_MB").is_ok() || cfg!(target_os = "ios") {
                // Leave headroom for Metal runtime, KV cache, scratch, and drafter (configurable via LOOPY_MEM_RESERVE_MB).
                let avail = device.available_memory_bytes();
                let reserve_mb = std::env::var("LOOPY_MEM_RESERVE_MB")
                    .ok()
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .unwrap_or(1400);
                let reserve = reserve_mb << 20;
                (avail > reserve).then_some(avail - reserve)
            } else {
                None
            }
        });

        let n_resident_layers = if let Some(n_res) = explicit_res {
            n_res.min(config.n_layers)
        } else if let Some(budget) = budget_opt {
            choose_resident_layers_for_budget(&per_layer, fixed_head_bytes, budget)
        } else {
            config.n_layers
        };

        let mut skip: HashSet<String> = HashSet::new();
        if has_separate_output {
            skip.insert("token_embd.weight".to_string());
            if disk_head_eligible {
                skip.insert("output.weight".to_string());
            }
        } else if disk_head_eligible {
            skip.insert("token_embd.weight".to_string());
        }
        for il in n_resident_layers..config.n_layers {
            for sfx in STREAMED_LAYER_MAT_SUFFIXES {
                skip.insert(format!("blk.{il}.{sfx}.weight"));
            }
        }

        let limit = gpu_limit(&device);
        let staging = if n_resident_layers < config.n_layers {
            2 * per_layer[n_resident_layers..].iter().copied().max().unwrap_or(0)
        } else {
            0
        };
        let target_bytes = fixed_head_bytes + staging + per_layer[..n_resident_layers].iter().sum::<usize>();
        let mode = ResidencyMode::from_env()
            .unwrap_or(wopts.residency)
            .resolve(target_bytes, wopts.residency_reserve_bytes, limit);
        // Small buffers, so that a set wires and unwires little more than the layers that need it.
        let max_chunk = if mode == ResidencyMode::Pinned { MAX_CHUNK.min(512 << 20) } else { MAX_CHUNK };
        let (chunks, mut gpu_bytes) = if let Some(ref p) = pack {
            map_pack_chunks(&device, p, &skip, "glimmer_pack", max_chunk)?
        } else {
            map_gguf_chunks(&device, &gguf, &skip, "glimmer_weights", max_chunk)?
        };
        let pipelines = Arc::new(PipelineCache::new(device.clone()));

        let d = config.hidden_size;
        let hd = config.head_dim;
        let q_dim = config.q_dim();
        let kv_dim = config.kv_dim();
        let ff = config.ff_dim;
        let vocab = config.vocab_size;

        let mut l = ChunkLookup {
            device: &device,
            gguf: &gguf,
            pack: pack.as_deref(),
            chunks: &chunks,
            extra: Vec::new(),
            extra_gpu_bytes: 0,
        };

        let token_embd = if has_separate_output || disk_head_eligible {
            l.mat_cpu_only("token_embd.weight", d, vocab)?
        } else {
            l.mat("token_embd.weight", d, vocab)?
        };
        let output = if has_separate_output {
            if disk_head_eligible {
                l.mat_cpu_only("output.weight", d, vocab)?
            } else {
                l.mat("output.weight", d, vocab)?
            }
        } else {
            token_embd.clone()
        };
        let output_1b = build_or_load_head_1b_forced(&device, &gguf, &output, disk_head_eligible, &mut l.extra)?;
        let output_disk_backed = disk_head_eligible && output_1b.is_some();
        if let Some(ref h1b) = output_1b {
            gpu_bytes += h1b.bytes;
        }
        let output_norm = l.f32_vec("output_norm.weight", d)?;

        let mut layers = Vec::with_capacity(n_resident_layers);
        for il in 0..n_resident_layers {
            let n = |s: &str| format!("blk.{il}.{s}.weight");
            layers.push(GlimmerLayerWeights {
                attn_norm: l.f32_vec(&n("attn_norm"), d)?,
                wq: l.mat(&n("attn_q"), d, q_dim)?,
                wk: l.mat(&n("attn_k"), d, kv_dim)?,
                wv: l.mat(&n("attn_v"), d, kv_dim)?,
                w_gate: if config.has_attn_gate {
                    Some(l.mat(&n("attn_gate"), d, q_dim)?)
                } else {
                    None
                },
                q_norm: l.f32_vec(&n("attn_q_norm"), hd)?,
                k_norm: l.f32_vec(&n("attn_k_norm"), hd)?,
                wo: l.mat(&n("attn_output"), q_dim, d)?,
                post_attn_norm: if config.has_post_norms {
                    Some(l.f32_vec(&n("post_attention_norm"), d)?)
                } else {
                    None
                },
                ffn_norm: l.f32_vec(&n("ffn_norm"), d)?,
                ffn_gate: l.mat(&n("ffn_gate"), d, ff)?,
                ffn_up: l.mat(&n("ffn_up"), d, ff)?,
                ffn_down: l.mat(&n("ffn_down"), ff, d)?,
                post_ffw_norm: if config.has_post_norms {
                    Some(l.f32_vec(&n("post_ffw_norm"), d)?)
                } else {
                    None
                },
            });
        }

        let streamer = if n_resident_layers < config.n_layers {
            let mut streamed = Vec::with_capacity(config.n_layers - n_resident_layers);
            let mut max_stage = 0usize;
            for il in n_resident_layers..config.n_layers {
                let n = |s: &str| format!("blk.{il}.{s}.weight");
                let mut cursor = 0usize;
                let wq = l.streamed_mat_spec(&n("attn_q"), d, q_dim, &mut cursor)?;
                let wk = l.streamed_mat_spec(&n("attn_k"), d, kv_dim, &mut cursor)?;
                let wv = l.streamed_mat_spec(&n("attn_v"), d, kv_dim, &mut cursor)?;
                let w_gate = if config.has_attn_gate {
                    Some(l.streamed_mat_spec(&n("attn_gate"), d, q_dim, &mut cursor)?)
                } else {
                    None
                };
                let wo = l.streamed_mat_spec(&n("attn_output"), q_dim, d, &mut cursor)?;
                let ffn_gate = l.streamed_mat_spec(&n("ffn_gate"), d, ff, &mut cursor)?;
                let ffn_up = l.streamed_mat_spec(&n("ffn_up"), d, ff, &mut cursor)?;
                let ffn_down = l.streamed_mat_spec(&n("ffn_down"), ff, d, &mut cursor)?;
                let total_staging_bytes = align_up(cursor, 16384);
                max_stage = max_stage.max(total_staging_bytes);
                streamed.push(StreamedLayerSpec {
                    attn_norm: l.f32_vec(&n("attn_norm"), d)?,
                    q_norm: l.f32_vec(&n("attn_q_norm"), hd)?,
                    k_norm: l.f32_vec(&n("attn_k_norm"), hd)?,
                    post_attn_norm: if config.has_post_norms {
                        Some(l.f32_vec(&n("post_attention_norm"), d)?)
                    } else {
                        None
                    },
                    ffn_norm: l.f32_vec(&n("ffn_norm"), d)?,
                    post_ffw_norm: if config.has_post_norms {
                        Some(l.f32_vec(&n("post_ffw_norm"), d)?)
                    } else {
                        None
                    },
                    wq,
                    wk,
                    wv,
                    w_gate,
                    wo,
                    ffn_gate,
                    ffn_up,
                    ffn_down,
                    total_staging_bytes,
                });
            }
            let s0 = device.alloc_shared(max_stage.max(16384), Some("glm_stream_slot0"))?;
            let s1 = device.alloc_shared(max_stage.max(16384), Some("glm_stream_slot1"))?;
            let staging_bytes = s0.len() + s1.len();
            gpu_bytes += staging_bytes;

            let use_pack_file = pack.is_some();
            let io_path = if use_pack_file {
                pack.as_deref().and_then(|p| p.path())
            } else {
                gguf.path()
            };
            // Simulator lacks MTLIOCommandQueueDescriptor. Trying to construct it aborts
            // before Metal can return an error, so use the existing CPU reader there.
            let force_cpu_io = cfg!(all(target_os = "ios", target_abi = "sim"))
                || std::env::var("LOOPY_GLIMMER_STREAM_CPU").as_deref() == Ok("1");
            let (io_queue, io_file, io_done_ev, slot_free_ev) = if !force_cpu_io {
                if let Some(p) = io_path {
                    match (
                        MetalIoQueue::shared(&device),
                        MetalIoFileHandle::open(&device, p),
                        MetalSharedEvent::new(&device, Some("glm_io_done")),
                        MetalSharedEvent::new(&device, Some("glm_slot_free")),
                    ) {
                        (Ok(q), Ok(f), Ok(ev1), Ok(ev2)) => (Some(q), Some(f), Some(ev1), Some(ev2)),
                        _ => (None, None, None, None),
                    }
                } else {
                    (None, None, None, None)
                }
            } else {
                (None, None, None, None)
            };

            Some(GlimmerLayerStreamer {
                n_resident_layers,
                staging: [s0, s1],
                layers: streamed,
                io_queue,
                io_file,
                io_done_ev,
                slot_free_ev,
                ev_counter: Cell::new(0),
                io_chain: EventChain::default(),
                gpu_chain: EventChain::default(),
                last_io: Cell::new(0),
                last_free: Cell::new(0),
                test_faults: StreamTestFaults::default(),
                use_pack_file,
                staging_bytes,
            })
        } else {
            None
        };

        gpu_bytes += l.extra_gpu_bytes;

        let mut res_extra: Vec<&MetalBuffer> = Vec::new();
        if let Some(ref h1b) = output_1b {
            res_extra.push(h1b.w_bits.buffer.as_ref());
            res_extra.push(h1b.rnorm.buffer.as_ref());
        }
        if !output_disk_backed {
            res_extra.push(output.view.buffer.as_ref());
        }
        if let Some(ref st) = streamer {
            res_extra.push(st.staging[0].as_ref());
            res_extra.push(st.staging[1].as_ref());
        }
        let layer_residency = if mode == ResidencyMode::Pinned {
            let mut head = vec![&output_norm.buffer];
            if !output_disk_backed {
                head.push(&output.view.buffer);
            }
            if let Some(ref h1b) = output_1b {
                head.extend([&h1b.w_bits.buffer, &h1b.rnorm.buffer]);
            }
            let mut per_layer: Vec<_> = layers.iter().map(|l| l.buffers()).collect();
            if let Some(ref st) = streamer {
                head.extend(&st.staging);
                per_layer.extend(st.layers.iter().map(|l| l.norm_buffers()));
            }
            let budget = pin_budget(limit, wopts.residency_reserve_bytes);
            LayerResidency::new(&device, &head, &per_layer, budget)
        } else {
            None
        };
        // Also the fallback when the device cannot create the small sets.
        let residency = if layer_residency.is_none() && mode != ResidencyMode::Off {
            make_residency(
                &device,
                &chunks,
                &res_extra,
                "glimmer_weights",
                wopts.residency_reserve_bytes,
            )
        } else {
            None
        };

        let extra_buffers = l.extra;

        Ok(Self {
            gguf,
            _pack: pack,
            config,
            param_stats,
            device,
            pipelines,
            _residency: residency,
            layer_residency,
            _chunks: chunks,
            _extra_buffers: extra_buffers,
            gpu_bytes,
            all_layers_bytes: total_all,
            token_embd,
            output,
            output_1b,
            output_disk_backed,
            output_norm,
            layers,
            streamer,
        })
    }

    pub fn pack(&self) -> Option<&LoopyPack> {
        self._pack.as_deref()
    }

    /// `(type, interleaved)` of the layer matrices, resident and streamed.
    pub(crate) fn layer_mat_types(&self) -> Vec<(QuantType, bool)> {
        let resident = self.layers.iter().flat_map(|l| {
            [
                Some(&l.wq),
                Some(&l.wk),
                Some(&l.wv),
                l.w_gate.as_ref(),
                Some(&l.wo),
                Some(&l.ffn_gate),
                Some(&l.ffn_up),
                Some(&l.ffn_down),
            ]
            .into_iter()
            .flatten()
            .map(|m| (m.ty, m.ilv))
        });
        let streamed = self
            .streamer
            .iter()
            .flat_map(|s| &s.layers)
            .flat_map(|l| l.all_mats().into_iter().map(|m| (m.ty, m.ilv)));
        distinct(resident.chain(streamed))
    }

    pub fn n_resident_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn n_streamed_layers(&self) -> usize {
        self.streamer.as_ref().map_or(0, |s| s.layers.len())
    }

    pub fn has_streamed_layers(&self) -> bool {
        self.streamer.is_some()
    }

    pub fn streamer(&self) -> Option<&GlimmerLayerStreamer> {
        self.streamer.as_ref()
    }

    pub fn layer_attn_norm(&self, il: usize) -> &BufferView {
        if il < self.layers.len() {
            &self.layers[il].attn_norm
        } else {
            let s = self.streamer.as_ref().expect("streamed layer");
            s.attn_norm(il - self.layers.len())
        }
    }

    pub fn config(&self) -> &GlimmerConfig {
        &self.config
    }

    pub fn gguf(&self) -> &Arc<GgufFile> {
        &self.gguf
    }

    pub fn param_stats(&self) -> &ParamStats {
        &self.param_stats
    }

    pub fn device(&self) -> &MetalDevice {
        &self.device
    }

    pub fn pipelines(&self) -> &Arc<PipelineCache> {
        &self.pipelines
    }

    pub fn gpu_bytes(&self) -> usize {
        self.gpu_bytes
    }

    /// What the GPU weights would take with every layer in RAM.
    pub fn all_layers_bytes(&self) -> usize {
        self.all_layers_bytes
    }

    pub fn residency(&self) -> Option<&ResidencySet> {
        self._residency.as_ref()
    }

    /// The sets of `ResidencyMode::Pinned`; `residency()` is `None` then.
    pub fn layer_residency(&self) -> Option<&LayerResidency> {
        self.layer_residency.as_ref()
    }

    /// Estimates total GPU weight bytes for all target layers resident (with optional disk head).
    pub fn estimate_all_resident_gpu_bytes(gguf: &GgufFile, head_disk_refine: bool) -> usize {
        let Ok(config) = GlimmerConfig::from_gguf(gguf) else {
            return 0;
        };
        let pack = resolve_glimmer_pack(gguf);
        let head_info = gguf.tensor("output.weight").or_else(|| gguf.tensor("token_embd.weight"));
        let disk_head_eligible = head_disk_refine
            && config.hidden_size.is_multiple_of(256)
            && head_info
                .and_then(|t| QuantType::try_from(t.ggml_type).ok())
                .is_some_and(|ty| supports_glimmer_head(ty, true));
        let fixed_head_bytes = estimate_fixed_head_bytes(gguf, &config, disk_head_eligible);
        let layers_sum: usize = (0..config.n_layers)
            .map(|il| layer_mat_bytes(gguf, pack.as_deref(), il))
            .sum();
        fixed_head_bytes + layers_sum
    }

    /// Unique Metal buffers backing the 1-bit coarse LM head (`output_1b`), so a drafter
    /// residency set can include them without binding the full target weight chunks.
    pub fn head_1b_buffers(&self) -> Vec<&MetalBuffer> {
        let mut out = Vec::new();
        if let Some(ref h1b) = self.output_1b {
            let w = h1b.w_bits.buffer.as_ref();
            out.push(w);
            let r = h1b.rnorm.buffer.as_ref();
            if !std::ptr::eq(w, r) {
                out.push(r);
            }
        }
        out
    }
}

/// Without repeats, in order of first use.
fn distinct(types: impl Iterator<Item = (QuantType, bool)>) -> Vec<(QuantType, bool)> {
    let mut out = vec![];
    for t in types {
        if !out.contains(&t) {
            out.push(t);
        }
    }
    out
}

/// What [`GlimmerWeights::layer_mat_types`] will most likely be for these files, before any weight
/// is loaded: a `.lpack` interleaves every type it can.
pub(crate) fn guess_mat_types(ggufs: &[&GgufFile]) -> Vec<(QuantType, bool)> {
    let packed = resolve_glimmer_pack(ggufs[0]).is_some();
    distinct(ggufs.iter().flat_map(|g| g.tensors()).filter(|t| t.name.starts_with("blk.") && t.dims[1] > 1).filter_map(|t| {
        let ty = QuantType::try_from(t.ggml_type).ok()?;
        Some((ty, packed && loopy_gguf::q4q_ilv4_words(t.ggml_type).is_some()))
    }))
}

impl DFlash2Weights {
    /// Estimates the GPU weight bytes required for `gguf` (excluding CPU-only selector tables).
    pub fn estimate_gpu_bytes(gguf: &GgufFile) -> usize {
        let skip = |name: &str| {
            matches!(name, "selector_predecessor.weight" | "selector_successor.weight")
        };
        if let Some(pack) = resolve_glimmer_pack(gguf) {
            let mut sum: usize = pack
                .entries()
                .iter()
                .filter(|e| !skip(e.name.as_str()))
                .map(|e| e.layout.total_bytes())
                .sum();
            if pack.entry("fc.weight").is_none() {
                if let Some(fc) = gguf.tensor("fc.weight") {
                    sum += fc.byte_size;
                }
            }
            sum
        } else {
            gguf.tensors()
                .iter()
                .filter(|t| !skip(t.name.as_str()))
                .map(|t| t.byte_size)
                .sum()
        }
    }

    /// Estimates the GPU weight bytes required when keeping `n_res` drafter layers resident
    /// (plus `fc` unless `stream_fc && n_res < n_layers`) and streaming the remaining layers
    /// through `n_slots` (`1` or `2`) staging buffers.
    pub fn estimate_partial_gpu_bytes(
        gguf: &GgufFile,
        n_res: usize,
        stream_fc: bool,
        n_slots: usize,
    ) -> usize {
        let Ok(config) = DFlash2Config::from_gguf(gguf) else {
            return Self::estimate_gpu_bytes(gguf);
        };
        let n_res = n_res.min(config.n_layers);
        if n_res == config.n_layers {
            return Self::estimate_gpu_bytes(gguf);
        }
        let pack = resolve_glimmer_pack(gguf);
        let p = pack.as_deref();
        let slots = n_slots.clamp(1, 2);
        let eff_stream_fc = stream_fc && n_res < config.n_layers;
        let mut max_stage = if eff_stream_fc {
            align_up(dfl_tensor_bytes(gguf, p, "fc.weight"), 64)
        } else {
            0
        };
        let mut resident = dfl_tensor_bytes(gguf, p, "selector_hidden.weight")
            + dfl_tensor_bytes(gguf, p, "enc.output_norm.weight")
            + dfl_tensor_bytes(gguf, p, "output_norm.weight");
        if !eff_stream_fc {
            resident += dfl_tensor_bytes(gguf, p, "fc.weight");
        }
        for il in 0..config.n_layers {
            resident += dfl_tensor_bytes(gguf, p, &format!("blk.{il}.attn_k.weight"))
                + dfl_tensor_bytes(gguf, p, &format!("blk.{il}.attn_v.weight"))
                + dfl_tensor_bytes(gguf, p, &format!("blk.{il}.attn_norm.weight"))
                + dfl_tensor_bytes(gguf, p, &format!("blk.{il}.ffn_norm.weight"))
                + dfl_tensor_bytes(gguf, p, &format!("blk.{il}.attn_q_norm.weight"))
                + dfl_tensor_bytes(gguf, p, &format!("blk.{il}.attn_k_norm.weight"))
                + dfl_tensor_bytes(gguf, p, &format!("blk.{il}.attn_conv_base"))
                + dfl_tensor_bytes(gguf, p, &format!("blk.{il}.ffn_conv_base"));
            if il < n_res {
                for sfx in DFL_STREAMED_LAYER_MAT_SUFFIXES {
                    resident += dfl_tensor_bytes(gguf, p, &format!("blk.{il}.{sfx}.weight"));
                }
            } else {
                let mut layer_stage = 0usize;
                for sfx in DFL_STREAMED_LAYER_MAT_SUFFIXES {
                    layer_stage = align_up(layer_stage, 64)
                        + dfl_tensor_bytes(gguf, p, &format!("blk.{il}.{sfx}.weight"));
                }
                max_stage = max_stage.max(align_up(layer_stage, 16384));
            }
        }
        resident + slots * align_up(max_stage, 16384)
    }

    /// Estimates the GPU weight bytes required when streaming `fc` (optional) and all drafter
    /// layer bodies through `n_slots` (`1` or `2`) staging buffers while keeping `wk`/`wv` and
    /// `selector_hidden` resident (~156 MiB for 1 slot, ~280 MiB for 2 slots on Q2_K_S-MIX).
    pub fn estimate_streamed_gpu_bytes(gguf: &GgufFile, stream_fc: bool, n_slots: usize) -> usize {
        Self::estimate_partial_gpu_bytes(gguf, 0, stream_fc, n_slots)
    }

    pub fn load_from_gguf(device: MetalDevice, path: impl AsRef<Path>, vocab: usize) -> Result<Self> {
        let gguf = Arc::new(GgufFile::open(path)?);
        Self::load_from_gguf_file(device, gguf, vocab)
    }

    pub fn load_from_gguf_file(
        device: MetalDevice,
        gguf: Arc<GgufFile>,
        vocab: usize,
    ) -> Result<Self> {
        Self::load_from_gguf_file_with_extra(device, gguf, vocab, &[])
    }

    pub fn load_from_gguf_file_with_extra(
        device: MetalDevice,
        gguf: Arc<GgufFile>,
        vocab: usize,
        extra_residency: &[&MetalBuffer],
    ) -> Result<Self> {
        Self::load_from_gguf_file_with_options(
            device,
            gguf,
            vocab,
            extra_residency,
            DFlash2WeightLoadOptions::default(),
        )
    }

    pub fn load_from_gguf_file_with_options(
        device: MetalDevice,
        gguf: Arc<GgufFile>,
        vocab: usize,
        extra_residency: &[&MetalBuffer],
        dopts: DFlash2WeightLoadOptions,
    ) -> Result<Self> {
        let config = DFlash2Config::from_gguf(&gguf)?;
        let n_res = dopts
            .resident_layers
            .unwrap_or(config.n_layers)
            .min(config.n_layers);
        let stream_fc = dopts.stream_fc && n_res < config.n_layers;
        let has_streaming = n_res < config.n_layers || stream_fc;

        let mut skip: HashSet<String> = [
            "selector_predecessor.weight".to_string(),
            "selector_successor.weight".to_string(),
        ]
        .into_iter()
        .collect();
        if stream_fc {
            skip.insert("fc.weight".to_string());
        }
        for il in n_res..config.n_layers {
            for sfx in DFL_STREAMED_LAYER_MAT_SUFFIXES {
                skip.insert(format!("blk.{il}.{sfx}.weight"));
            }
        }
        let pack = resolve_glimmer_pack(&gguf);
        let fc_in_pack = pack.as_ref().is_some_and(|p| p.entry("fc.weight").is_some());
        let (mut chunks, mut gpu_bytes) = if let Some(ref p) = pack {
            map_pack_chunks(&device, p, &skip, "glimmer_dflash2_pack", MAX_CHUNK)?
        } else {
            map_gguf_chunks(&device, &gguf, &skip, "glimmer_dflash2", MAX_CHUNK)?
        };
        // If `fc.weight` was omitted from `.lpack` (e.g. requantized Q3_K in `.slim.gguf`) and is
        // resident, map it zero-copy directly from `gguf` so both files stay deduplicated.
        let resident_fc_from_gguf: Option<GlimmerMat> = if pack.is_some() && !fc_in_pack && !stream_fc {
            let info = gguf.require_tensor("fc.weight")?;
            let fc_in = config.fc_in();
            let d_out = config.hidden_size;
            if info.dims[0] as usize != fc_in || info.n_elements() != fc_in * d_out {
                return Err(EngineError::TensorError {
                    name: "fc.weight".into(),
                    reason: format!("expected [{fc_in}, {d_out}], got {:?}", info.dims),
                });
            }
            let ty = QuantType::try_from(info.ggml_type).map_err(|e| EngineError::TensorError {
                name: "fc.weight".into(),
                reason: format!("unsupported Metal quant {:?}: {e}", info.ggml_type),
            })?;
            let file_raw = gguf.raw_bytes();
            let page = device.page_size().max(16384);
            let s = info.byte_offset as usize;
            let e = s + info.byte_size;
            let abs_s = gguf.data_offset() + s;
            let abs_e = gguf.data_offset() + e;
            // Align against the page-aligned mmap start (`raw_bytes`), not `gguf_data_slice()`
            // (whose `data_offset` is only 32B-aligned), so `fc.weight` stays zero-copy clean mmap on iOS.
            let (buf, rel_off) = if (file_raw.as_ptr() as usize).is_multiple_of(page) {
                let start = align_down(abs_s, page);
                let end = align_up(abs_e, page).min(align_up(file_raw.len(), page));
                let owner: Arc<dyn Any + Send + Sync> = gguf.clone();
                let b = unsafe {
                    device.wrap_bytes_nocopy_raw(
                        file_raw.as_ptr().add(start),
                        end - start,
                        Some(owner),
                        Some("glimmer_dflash2_fc"),
                    )?
                };
                (b, abs_s - start)
            } else {
                let b = device.alloc_shared_init(&file_raw[abs_s..abs_e], Some("glimmer_dflash2_fc"))?;
                (b, 0)
            };
            gpu_bytes += info.byte_size;
            let view = BufferView { buffer: buf.clone(), offset: rel_off, len: info.byte_size };
            chunks.push(Chunk { start: usize::MAX, end: usize::MAX, buffer: buf });
            Some(GlimmerMat {
                view,
                ty,
                ggml_type: info.ggml_type,
                rows: d_out as u32,
                cols: fc_in as u32,
                byte_offset: s,
                byte_size: info.byte_size,
                ilv: false,
            })
        } else {
            None
        };

        let d = config.hidden_size;
        let hd = config.head_dim;
        let q_dim = config.q_dim();
        let kv_dim = config.kv_dim();
        let ff = config.ff_dim;
        let rank = config.selector_rank;
        let conv_base_len = d * config.conv_kernel * 2;
        let conv_proj_dim = config.conv_proj_dim();

        let mut l = ChunkLookup {
            device: &device,
            gguf: &gguf,
            pack: pack.as_deref(),
            chunks: &chunks,
            extra: Vec::new(),
            extra_gpu_bytes: 0,
        };

        let enc_norm = l.f32_vec("enc.output_norm.weight", d)?;
        let output_norm = l.f32_vec("output_norm.weight", d)?;
        let selector_hidden = l.mat("selector_hidden.weight", d, rank)?;
        let selector_prev = l.mat_cpu_only("selector_predecessor.weight", rank, vocab)?;
        let selector_next = l.mat_cpu_only("selector_successor.weight", rank, vocab)?;

        let mut layers = Vec::with_capacity(n_res);
        for il in 0..n_res {
            let n = |s: &str| format!("blk.{il}.{s}.weight");
            layers.push(DFlash2LayerWeights {
                attn_norm: l.f32_vec(&n("attn_norm"), d)?,
                ffn_norm: l.f32_vec(&n("ffn_norm"), d)?,
                q_norm: l.f32_vec(&n("attn_q_norm"), hd)?,
                k_norm: l.f32_vec(&n("attn_k_norm"), hd)?,
                wq: l.mat(&n("attn_q"), d, q_dim)?,
                wk: l.mat(&n("attn_k"), d, kv_dim)?,
                wv: l.mat(&n("attn_v"), d, kv_dim)?,
                wo: l.mat(&n("attn_output"), q_dim, d)?,
                gate: l.mat(&n("ffn_gate"), d, ff)?,
                up: l.mat(&n("ffn_up"), d, ff)?,
                down: l.mat(&n("ffn_down"), ff, d)?,
                attn_conv_base: l.f32_vec(&format!("blk.{il}.attn_conv_base"), conv_base_len)?,
                attn_conv_proj: l.mat(&n("attn_conv_proj"), d, conv_proj_dim)?,
                ffn_conv_base: l.f32_vec(&format!("blk.{il}.ffn_conv_base"), conv_base_len)?,
                ffn_conv_proj: l.mat(&n("ffn_conv_proj"), d, conv_proj_dim)?,
            });
        }

        let (fc, streamer) = if has_streaming {
            let mut max_stage = 0usize;
            let fc_spec = if stream_fc {
                let mut cur = 0usize;
                let spec = l.streamed_mat_spec("fc.weight", config.fc_in(), d, &mut cur)?;
                max_stage = max_stage.max(align_up(cur, 16384));
                Some(spec)
            } else {
                None
            };
            let mut streamed = Vec::with_capacity(config.n_layers - n_res);
            for il in n_res..config.n_layers {
                let n = |s: &str| format!("blk.{il}.{s}.weight");
                let mut cursor = 0usize;
                let wq = l.streamed_mat_spec(&n("attn_q"), d, q_dim, &mut cursor)?;
                let wo = l.streamed_mat_spec(&n("attn_output"), q_dim, d, &mut cursor)?;
                let gate = l.streamed_mat_spec(&n("ffn_gate"), d, ff, &mut cursor)?;
                let up = l.streamed_mat_spec(&n("ffn_up"), d, ff, &mut cursor)?;
                let down = l.streamed_mat_spec(&n("ffn_down"), ff, d, &mut cursor)?;
                let attn_conv_proj =
                    l.streamed_mat_spec(&n("attn_conv_proj"), d, conv_proj_dim, &mut cursor)?;
                let ffn_conv_proj =
                    l.streamed_mat_spec(&n("ffn_conv_proj"), d, conv_proj_dim, &mut cursor)?;
                let total_staging_bytes = align_up(cursor, 16384);
                max_stage = max_stage.max(total_staging_bytes);
                streamed.push(StreamedDFlash2LayerSpec {
                    attn_norm: l.f32_vec(&n("attn_norm"), d)?,
                    ffn_norm: l.f32_vec(&n("ffn_norm"), d)?,
                    q_norm: l.f32_vec(&n("attn_q_norm"), hd)?,
                    k_norm: l.f32_vec(&n("attn_k_norm"), hd)?,
                    wk: l.mat(&n("attn_k"), d, kv_dim)?,
                    wv: l.mat(&n("attn_v"), d, kv_dim)?,
                    attn_conv_base: l.f32_vec(&format!("blk.{il}.attn_conv_base"), conv_base_len)?,
                    ffn_conv_base: l.f32_vec(&format!("blk.{il}.ffn_conv_base"), conv_base_len)?,
                    wq,
                    wo,
                    gate,
                    up,
                    down,
                    attn_conv_proj,
                    ffn_conv_proj,
                    total_staging_bytes,
                });
            }
            let n_slots = if dopts.stream_slots == 0 {
                2
            } else {
                dopts.stream_slots.clamp(1, 2)
            };
            let mut staging = Vec::with_capacity(n_slots);
            let mut staging_bytes = 0usize;
            for s in 0..n_slots {
                let buf =
                    device.alloc_shared(max_stage.max(16384), Some(&format!("dfl_stream_slot{s}")))?;
                staging_bytes += buf.len();
                staging.push(buf);
            }
            gpu_bytes += staging_bytes;

            let use_pack_file = pack.is_some();
            let fc_use_pack_file = fc_in_pack;
            let io_path = if use_pack_file {
                pack.as_deref().and_then(|p| p.path())
            } else {
                gguf.path()
            };
            let force_cpu_io = cfg!(all(target_os = "ios", target_abi = "sim"))
                || std::env::var("LOOPY_GLIMMER_STREAM_CPU").as_deref() == Ok("1");
            let (io_queue, io_file, fc_io_file, io_done_ev, slot_free_ev) = if !force_cpu_io {
                if let Some(p) = io_path {
                    let fc_fh = if fc_spec.is_some() && fc_use_pack_file != use_pack_file {
                        gguf.path().and_then(|gp| MetalIoFileHandle::open(&device, gp).ok())
                    } else {
                        None
                    };
                    match (
                        MetalIoQueue::shared(&device),
                        MetalIoFileHandle::open(&device, p),
                        MetalSharedEvent::new(&device, Some("dfl_io_done")),
                        MetalSharedEvent::new(&device, Some("dfl_slot_free")),
                    ) {
                        (Ok(q), Ok(f), Ok(ev1), Ok(ev2)) => {
                            (Some(q), Some(f), fc_fh, Some(ev1), Some(ev2))
                        }
                        _ => (None, None, None, None, None),
                    }
                } else {
                    (None, None, None, None, None)
                }
            } else {
                (None, None, None, None, None)
            };

            let fc_mat = if let Some(ref spec) = fc_spec {
                spec.to_mat(&staging[0])
            } else if let Some(m) = resident_fc_from_gguf {
                m
            } else {
                l.mat("fc.weight", config.fc_in(), d)?
            };
            let st = DFlash2LayerStreamer {
                n_resident_layers: n_res,
                staging,
                fc: fc_spec,
                layers: streamed,
                slot_item: Cell::new([None, None]),
                slot_pending_io: Cell::new([0, 0]),
                slot_last_free: Cell::new([0, 0]),
                io_queue,
                io_file,
                fc_io_file,
                io_done_ev,
                slot_free_ev,
                ev_counter: Cell::new(0),
                use_pack_file,
                fc_use_pack_file,
                staging_bytes,
            };
            (fc_mat, Some(st))
        } else if let Some(m) = resident_fc_from_gguf {
            (m, None)
        } else {
            (l.mat("fc.weight", config.fc_in(), d)?, None)
        };

        let mut res_extra: Vec<&MetalBuffer> = extra_residency.to_vec();
        if let Some(ref st) = streamer {
            for sb in &st.staging {
                res_extra.push(sb.as_ref());
            }
        }
        gpu_bytes += l.extra_gpu_bytes;
        let residency = make_residency(&device, &chunks, &res_extra, "glimmer_dflash2", 0);
        let extra_buffers = l.extra;

        Ok(Self {
            gguf,
            _pack: pack,
            config,
            device,
            _residency: residency,
            _chunks: chunks,
            _extra_buffers: extra_buffers,
            gpu_bytes,
            fc,
            enc_norm,
            output_norm,
            selector_hidden,
            selector_prev,
            selector_next,
            layers,
            streamer,
        })
    }

    pub fn pack(&self) -> Option<&LoopyPack> {
        self._pack.as_deref()
    }

    pub fn n_resident_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn n_streamed_layers(&self) -> usize {
        self.streamer.as_ref().map_or(0, |s| s.layers.len())
    }

    pub fn has_streamed_weights(&self) -> bool {
        self.streamer.is_some()
    }

    pub fn streamer(&self) -> Option<&DFlash2LayerStreamer> {
        self.streamer.as_ref()
    }

    /// Returns resident `(wk, wv, k_norm)` for layer `il` (always resident even when draft layers stream).
    pub fn layer_kv(&self, il: usize) -> (&GlimmerMat, &GlimmerMat, &BufferView) {
        if il < self.layers.len() {
            let dl = &self.layers[il];
            (&dl.wk, &dl.wv, &dl.k_norm)
        } else {
            let st = self.streamer.as_ref().expect("streamed drafter layer");
            let sl = &st.layers[il - self.layers.len()];
            (&sl.wk, &sl.wv, &sl.k_norm)
        }
    }

    pub fn config(&self) -> &DFlash2Config {
        &self.config
    }

    pub fn gguf(&self) -> &Arc<GgufFile> {
        &self.gguf
    }

    pub fn device(&self) -> &MetalDevice {
        &self.device
    }

    pub fn gpu_bytes(&self) -> usize {
        self.gpu_bytes
    }

    pub fn residency(&self) -> Option<&ResidencySet> {
        self._residency.as_ref()
    }

    pub fn packed_weights(&self) -> bool {
        self._pack.is_some()
    }

    /// `(type, interleaved)` of the matrices the GPU multiplies.
    pub(crate) fn mat_types(&self) -> Vec<(QuantType, bool)> {
        let layers = self.layers.iter().flat_map(|l| {
            [&l.wq, &l.wk, &l.wv, &l.wo, &l.gate, &l.up, &l.down, &l.attn_conv_proj, &l.ffn_conv_proj]
        });
        distinct([&self.fc, &self.selector_hidden].into_iter().chain(layers).map(|m| (m.ty, m.ilv)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_staging_reserve_uses_actual_streamed_tail_max() {
        // Approximate Ora-2.5bpw heterogeneous layer profile:
        // middle layers ~185 MiB, late tail (46..52) ~133 MiB.
        let mut per_layer = Vec::with_capacity(52);
        for il in 0..52 {
            let mib = match il {
                0..=19 => 113,
                20..=25 => 173,
                26..=38 => 185,
                39..=45 => 155,
                _ => 133,
            };
            per_layer.push(mib << 20);
        }
        let fixed = 180 << 20;
        let prefix_46: usize = per_layer[..46].iter().sum();
        let tail_max_46 = 133 << 20;
        let global_max = 185 << 20;
        // Budget fits 46 resident layers + 2*133 MiB tail staging,
        // but would NOT fit 46 resident layers + 2*185 MiB global-max staging!
        let budget = fixed + prefix_46 + 2 * tail_max_46 + (8 << 20);
        assert!(fixed + prefix_46 + 2 * global_max > budget);

        let chosen = choose_resident_layers_for_budget(&per_layer, fixed, budget);
        assert_eq!(chosen, 46);
    }

    #[test]
    fn tied_embedding_fixed_head_bytes_and_prebuild_head1b() {
        use loopy_gguf::{quantize_row_q4_k, GgufBuilder};

        let d = 256usize;
        let vocab = 4096usize;
        let row_bytes = GgmlType::Q4_K.row_byte_size(d as u64).unwrap();
        let row_q4k = quantize_row_q4_k(&vec![0.1f32; d]).unwrap();
        let mut embd_bytes = Vec::with_capacity(vocab * row_bytes);
        for _ in 0..vocab {
            embd_bytes.extend_from_slice(&row_q4k);
        }

        let mut b = GgufBuilder::new()
            .kv_str("general.architecture", "qwen3")
            .kv_u32("qwen3.block_count", 1)
            .kv_u32("qwen3.context_length", 4096)
            .kv_u32("qwen3.embedding_length", d as u32)
            .kv_u32("qwen3.feed_forward_length", 512)
            .kv_u32("qwen3.attention.head_count", 4)
            .kv_u32("qwen3.attention.head_count_kv", 2)
            .kv_u32("qwen3.attention.key_length", 64)
            .kv_u32("qwen3.attention.value_length", 64)
            .kv_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6)
            .kv_f32("qwen3.rope.freq_base", 1_000_000.0);
        b.add_raw_tensor("token_embd.weight", &[d as u64, vocab as u64], GgmlType::Q4_K, embd_bytes);
        b.add_f32_tensor("output_norm.weight", &[d as u64], &vec![1.0; d]);
        let gguf = GgufFile::from_bytes(b.build()).unwrap();
        assert!(gguf.tensor("output.weight").is_none());

        let embd_size = gguf.tensor("token_embd.weight").unwrap().byte_size;
        let h1b_size = vocab.next_multiple_of(128) * (d / 8) + vocab * 4;
        let est_gpu = GlimmerWeights::estimate_all_resident_gpu_bytes(&gguf, false);
        let est_disk = GlimmerWeights::estimate_all_resident_gpu_bytes(&gguf, true);
        assert!(
            est_gpu >= embd_size + h1b_size,
            "tied GPU estimate ({est_gpu}) must include token_embd ({embd_size}) + head1b ({h1b_size})"
        );
        assert!(
            est_disk >= h1b_size && est_disk < est_gpu,
            "tied disk estimate ({est_disk}) must include head1b ({h1b_size}) and be < GPU ({est_gpu})"
        );

        let dir = std::env::temp_dir().join(format!("loopy_tied_h1b_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let fp = LoopyPack::effective_fingerprint(&gguf);
        prebuild_glimmer_head_1b(&gguf, &dir, fp).unwrap();
        let h1b_path = dir.join(format!("{}.head1b", LoopyPack::fingerprint_hex(&fp)));
        assert!(h1b_path.exists(), "prebuild_glimmer_head_1b must fall back to token_embd.weight");
        let _ = fs::remove_dir_all(&dir);
    }
}
