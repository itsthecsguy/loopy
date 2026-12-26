//! Muse Glimmer 1.5 target and DFlash-2 drafter weights on Metal: zero-copy multi-span mmap views.
//!
//! Splits the GGUF mmap into page-aligned chunks that fit below `device.max_buffer_length()`
//! (e.g. 8 GiB on virtualized Apple Silicon / M6) and falls back cleanly when `MTLResidencySet`
//! is unavailable. Supports all quant types handled by `Qwen4Quant`, `Inkling2Quant`, and
//! `LoopyKernels`.

use std::any::Any;
use std::cell::{Cell, RefCell};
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
    /// `true` when backed by 4-row interleaved `PackedLayout::Q4qIlv4` (`FC_ILV`).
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
    pub w_gate: GlimmerMat,
    pub q_norm: BufferView,
    pub k_norm: BufferView,
    pub wo: GlimmerMat,
    pub post_attn_norm: BufferView,
    pub ffn_norm: BufferView,
    pub ffn_gate: GlimmerMat,
    pub ffn_up: GlimmerMat,
    pub ffn_down: GlimmerMat,
    pub post_ffw_norm: BufferView,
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
    /// Offset inside the layer staging `MetalBuffer` (64-byte aligned).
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

/// Resident 1D norms + file offsets of the 8 weight matrices for one streamed layer.
#[derive(Clone, Debug)]
pub struct StreamedLayerSpec {
    pub attn_norm: BufferView,
    pub q_norm: BufferView,
    pub k_norm: BufferView,
    pub post_attn_norm: BufferView,
    pub ffn_norm: BufferView,
    pub post_ffw_norm: BufferView,
    pub wq: StreamedMatSpec,
    pub wk: StreamedMatSpec,
    pub wv: StreamedMatSpec,
    pub w_gate: StreamedMatSpec,
    pub wo: StreamedMatSpec,
    pub ffn_gate: StreamedMatSpec,
    pub ffn_up: StreamedMatSpec,
    pub ffn_down: StreamedMatSpec,
    pub total_staging_bytes: usize,
}

impl StreamedLayerSpec {
    fn all_mats(&self) -> [&StreamedMatSpec; 8] {
        [
            &self.wq,
            &self.wk,
            &self.wv,
            &self.w_gate,
            &self.wo,
            &self.ffn_gate,
            &self.ffn_up,
            &self.ffn_down,
        ]
    }

    pub fn to_layer_weights(&self, staging: &Arc<MetalBuffer>) -> GlimmerLayerWeights {
        GlimmerLayerWeights {
            attn_norm: self.attn_norm.clone(),
            wq: self.wq.to_mat(staging),
            wk: self.wk.to_mat(staging),
            wv: self.wv.to_mat(staging),
            w_gate: self.w_gate.to_mat(staging),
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

/// Staging buffers of the streaming ring. With `stream_overlap`, `LOOPY_GLIMMER_STREAM_SLOTS` can ask for
/// more. They hide slow reads better but each one costs a whole layer of RAM.
const STREAM_SLOTS: usize = 2;
const STREAM_WAIT_MS: u64 = 30_000;

/// Which layers stream when `n_streamed` do not fit in RAM. With `overlap` they are spread evenly,
/// so the resident layers in between cover each read. Without it they are the last ones.
pub fn streamed_layer_set(n_layers: usize, n_streamed: usize, overlap: bool) -> Vec<usize> {
    let ns = n_streamed.min(n_layers);
    if overlap {
        (0..ns).map(|s| (s + 1) * n_layers / ns - 1).collect()
    } else {
        (n_layers - ns..n_layers).collect()
    }
}

/// The most layers that fit into `budget` next to `fixed` bytes.
fn resident_layers_that_fit(per_layer: &[usize], fixed: usize, budget: usize, overlap: bool) -> usize {
    let n = per_layer.len();
    let total: usize = per_layer.iter().sum();
    let bytes = |n_res| {
        let set = streamed_layer_set(n, n - n_res, overlap);
        fixed + total - set.iter().map(|&il| per_layer[il]).sum::<usize>()
    };
    (0..n).rev().find(|&n_res| bytes(n_res) <= budget).unwrap_or(0)
}

/// Where the matrices of a layer live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerPlace {
    /// Index into `GlimmerWeights::layers`.
    Resident(usize),
    /// Index into `GlimmerLayerStreamer::layers`.
    Streamed(usize),
}

/// Faults that tests can ask for. All zero in normal use.
#[doc(hidden)]
#[derive(Default)]
pub struct StreamTestFaults {
    /// Fail this many of the next loads and leave the old bytes in their staging buffers.
    pub fail_loads: Cell<u32>,
    /// Fail this many of the next streamed command buffers. They never signal `slot_free_event`.
    pub fail_gpu: Cell<u32>,
    /// When set, collects `(streamed layer, staging buffer, waits for the GPU)` of every queued load.
    pub loads: RefCell<Option<Vec<(usize, usize, bool)>>>,
}

impl StreamTestFaults {
    fn take(count: &Cell<u32>) -> bool {
        let n = count.get();
        count.set(n.saturating_sub(1));
        n > 0
    }
}

/// Async layer streamer over a small ring of staging buffers (`MTLIOCommandQueue` +
/// `MTLSharedEvent`, with a CPU `pread` fallback when `MTLIOCommandQueue` is unavailable).
///
/// Streamed layer `s` always uses staging buffer `s % staging.len()`. `slots` remembers which layer
/// each buffer holds or is about to hold. That makes a load queued ahead of time safe: whatever
/// happens to the pass it was meant for, the next pass finds it there or replaces it.
pub struct GlimmerLayerStreamer {
    pub n_resident_layers: usize,
    pub staging: Vec<Arc<MetalBuffer>>,
    pub layers: Vec<StreamedLayerSpec>,
    /// Read the first streamed layer of the next pass as soon as this pass is done with its buffer,
    /// and reuse a layer that is still in its buffer.
    pub overlap: bool,
    slots: RefCell<Vec<Option<(usize, u64)>>>,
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
        self.layers[streamed_idx].to_layer_weights(&self.staging[slot % self.staging.len()])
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
        let slot = slot % self.staging.len();
        let dst = &self.staging[slot];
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
        if let Some(log) = self.test_faults.loads.borrow_mut().as_mut() {
            log.push((streamed_idx, slot, wait_free.is_some()));
        }
        self.slots.borrow_mut()[slot] = Some((streamed_idx, signal_done));
    }

    /// Commits `cmd`, which used a staging buffer last, and signals `slot_free_event = free` when the
    /// GPU is done with it.
    fn flush_streamed(&self, cmd: &mut CommandBatch<'_>, free: u64) -> Result<()> {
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

    /// Starts a pass: queues its first loads, or finds them already there, and returns their values.
    pub fn begin_pass(&self) -> Vec<u64> {
        // The GPU is idle here, so what is left belongs to a pass that was cancelled.
        self.gpu_chain.clear_failures();
        if !self.overlap {
            self.io_chain.clear_failures();
        }
        (0..self.staging.len().min(self.layers.len())).map(|s| self.ensure_loaded(s, None)).collect()
    }

    /// Makes sure streamed layer `s` is in its staging buffer, or on its way, and returns the
    /// `io_done_event` value to wait for. A new load first waits for `slot_free_event >= wait_free`.
    pub fn ensure_loaded(&self, s: usize, wait_free: Option<u64>) -> u64 {
        let slot = s % self.staging.len();
        if self.overlap {
            if let Some((held, v)) = self.slots.borrow()[slot] {
                if held == s && self.io_chain.failure(v).is_none() {
                    return v;
                }
            }
        }
        let v = self.next_event_value();
        self.enqueue_hw_load(s, slot, wait_free, v);
        v
    }

    /// Commits `cmd`, which used a staging buffer last, and returns the `slot_free_event` value that
    /// tells when the buffer is free. With `wait` it is free on return.
    pub fn release(&self, cmd: &mut CommandBatch<'_>, wait: bool) -> Result<u64> {
        let free = self.next_event_value();
        self.flush_streamed(cmd, free)?;
        if wait && !self.gpu_chain.wait_completed(free, STREAM_WAIT_MS) {
            return Err(EngineError::Unsupported("streamed layer timed out on the GPU".into()));
        }
        Ok(free)
    }

    /// Queues the next load for the staging buffer of layer `s`, which is free at `free`: a later layer
    /// of this pass, or with `overlap` the first one of the next pass. Returns the value of a load that
    /// this pass still has to wait for.
    pub fn refill(&self, s: usize, free: u64) -> Option<u64> {
        let (k, ns) = (self.staging.len(), self.layers.len());
        if s + k < ns {
            return Some(self.ensure_loaded(s + k, Some(free)));
        }
        // Only one layer ahead. A second read did not make passes faster in tests, and it slowed the
        // drafter that runs next to it.
        if self.overlap && s % k == 0 {
            self.ensure_loaded(0, Some(free));
        }
        None
    }

    /// Error of a finished pass that waited for the loads `io_vals`, if a load or a command buffer
    /// of it failed.
    pub fn check_pass(&self, io_vals: &[u64]) -> Result<()> {
        let Some(&last) = io_vals.iter().max() else {
            return Ok(());
        };
        if !self.io_chain.wait_completed(last, STREAM_WAIT_MS) {
            return Err(EngineError::Unsupported("streamed layer read timed out".into()));
        }
        if !self.gpu_chain.wait_completed(self.last_free.get(), STREAM_WAIT_MS) {
            return Err(EngineError::Unsupported("streamed layer timed out on the GPU".into()));
        }
        if self.io_file.as_ref().is_some_and(|f| f.is_truncated()) {
            return Err(EngineError::Unsupported("streamed layer read failed: the weight file got shorter".into()));
        }
        match io_vals.iter().find_map(|&v| self.io_chain.failure(v)) {
            Some(e) => Err(EngineError::Unsupported(format!("streamed layer read failed: {e}"))),
            None => self.gpu_chain.any_failure().map_or(Ok(()), |e| {
                Err(EngineError::Unsupported(format!("streamed layer failed on the GPU: {e}")))
            }),
        }
    }

    /// Brings the two queues back to a known state after a failed pass: lets every queued load run,
    /// waits for them and forgets what the staging buffers hold. Returns whether a load had failed.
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
        self.slots.borrow_mut().fill(None);
        let io_failed = self.io_chain.any_failure().is_some();
        self.io_chain.clear_failures();
        self.gpu_chain.clear_failures();
        io_failed
    }

    #[doc(hidden)]
    pub fn reads_pending(&self) -> bool {
        self.io_done_ev.as_ref().is_some_and(|ev| ev.signaled_value() < self.last_io.get())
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
        let dst_buf = &self.staging[slot % self.staging.len()];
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
    _chunks: Vec<Chunk>,
    _extra_buffers: Vec<Arc<MetalBuffer>>,
    gpu_bytes: usize,
    pub token_embd: GlimmerMat,
    pub output: GlimmerMat,
    pub output_1b: Option<Head1bWeights>,
    /// `true` when `output.weight` was skipped from GPU mapping and Stage-2 refine reads
    /// shortlisted rows from disk (`pread`) into a tiny staging buffer (~551 MiB RAM saved).
    pub output_disk_backed: bool,
    pub output_norm: BufferView,
    /// Resident layers, in model order. `places` maps model layers to them.
    pub layers: Vec<GlimmerLayerWeights>,
    /// Async layer streamer for the layers that are not resident (if any).
    pub streamer: Option<GlimmerLayerStreamer>,
    /// Where each model layer lives.
    pub places: Vec<LayerPlace>,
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
}

fn map_gguf_chunks(
    device: &MetalDevice,
    gguf: &Arc<GgufFile>,
    skip_names: &HashSet<String>,
    label_prefix: &str,
) -> Result<(Vec<Chunk>, usize)> {
    let raw = gguf.gguf_data_slice();
    let page = device.page_size().max(16384);
    let max_len = align_down(
        device.max_buffer_length().min(device.max_weight_buffer(MAX_CHUNK)),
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
) -> Result<(Vec<Chunk>, usize)> {
    let raw = pack.data_slice();
    let page = device.page_size().max(16384);
    let max_len = align_down(
        device.max_buffer_length().min(device.max_weight_buffer(MAX_CHUNK)),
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
    let ws = device.recommended_max_working_set_size();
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
        || !Qwen4QuantKernels::supports(output.ty)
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
/// on iOS is instant and zero-copy mmapped. No-op if the model lacks `output.weight` or if a valid
/// `.head1b` matching `fp` already exists.
pub fn prebuild_glimmer_head_1b(gguf: &GgufFile, out_dir: &Path, fp: [u8; 16]) -> Result<()> {
    let Some(info) = gguf.tensor("output.weight") else {
        return Ok(());
    };
    let cols = info.dims[0] as usize;
    let vocab = info.dims[1] as usize;
    if !cols.is_multiple_of(256)
        || QuantType::try_from(info.ggml_type)
            .ok()
            .is_none_or(|ty| !Qwen4QuantKernels::supports(ty))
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
    gguf: &'a GgufFile,
    pack: Option<&'a LoopyPack>,
    chunks: &'a [Chunk],
    extra: Vec<Arc<MetalBuffer>>,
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

    fn view_for(&self, info: &TensorInfo) -> Result<BufferView> {
        if let Some(pack) = self.pack {
            if let Some(entry) = pack.entry(&info.name) {
                if let PackedLayout::Raw { offset, byte_size, .. } = entry.layout {
                    return self.view_range(&info.name, offset, byte_size);
                }
            }
        }
        self.view_range(&info.name, info.byte_offset as usize, info.byte_size)
    }

    fn mat(&self, name: &str, cols: usize, rows: usize) -> Result<GlimmerMat> {
        // Check `.lpack` first so slim GGUFs (which omit packed layer weights to halve disk space)
        // resolve all layer matrices directly from the pack manifest.
        if let Some(pack) = self.pack {
            if let Some(entry) = pack.entry(name) {
                match entry.layout {
                    PackedLayout::Q4qIlv4 { ggml_type, n_rows, n_cols, offset, byte_size, .. } => {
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
        let view = self.view_range(name, info.byte_offset as usize, info.byte_size)?;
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
        let ty = QuantType::try_from(info.ggml_type).map_err(|e| EngineError::TensorError {
            name: name.to_string(),
            reason: format!("unsupported Metal quant {:?}: {e}", info.ggml_type),
        })?;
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
                    PackedLayout::Q4qIlv4 { ggml_type, n_rows, n_cols, offset, byte_size, .. } => {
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
    /// automatically streamed via `MTLIOCommandQueue` DMA.
    pub max_resident_bytes: Option<usize>,
    /// Optional explicit count of resident layers (`0..=n_layers`), e.g. from
    /// `LOOPY_GLIMMER_RESIDENT_LAYERS`.
    pub resident_layers_override: Option<usize>,
    /// Bytes to reserve out of the Metal residency set budget (e.g. for a DFlash-2 drafter +
    /// KV/scratch headroom so combined persistent residency stays under `recommendedMaxWorkingSetSize`).
    pub residency_reserve_bytes: usize,
    /// Spread streamed layers over the model and read ahead for the next pass
    /// (see [`GlimmerLayerStreamer`]).
    pub stream_overlap: bool,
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
        let disk_head_eligible = wopts.head_disk_refine
            && has_separate_output
            && config.hidden_size.is_multiple_of(256)
            && gguf
                .tensor("output.weight")
                .and_then(|t| QuantType::try_from(t.ggml_type).ok())
                .is_some_and(Qwen4QuantKernels::supports);
        let pack = resolve_glimmer_pack(&gguf);

        // Compute adaptive resident vs streamed layer split against available memory budget.
        let per_layer: Vec<usize> = (0..config.n_layers)
            .map(|il| layer_mat_bytes(&gguf, pack.as_deref(), il))
            .collect();
        let max_layer_bytes = per_layer.iter().copied().max().unwrap_or(0);
        let fixed_head_bytes = if disk_head_eligible {
            // H1B2 1-bit coarse head (~161 MiB for 202k vocab x 6656) + norms
            (config.vocab_size.next_multiple_of(128) * (config.hidden_size / 8))
                + config.vocab_size * 4
                + (16 << 20)
        } else {
            gguf.tensor("output.weight").map_or(0, |t| t.byte_size) + (16 << 20)
        };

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

        let n_slots = std::env::var("LOOPY_GLIMMER_STREAM_SLOTS")
            .ok()
            .filter(|_| wopts.stream_overlap)
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(STREAM_SLOTS)
            .clamp(2, 8);

        let n_resident_layers = if let Some(n_res) = explicit_res {
            n_res.min(config.n_layers)
        } else if let Some(budget) = budget_opt {
            if total_all <= budget {
                config.n_layers
            } else {
                let staging_reserve = align_up(max_layer_bytes, 16384) * n_slots;
                let fixed = fixed_head_bytes + staging_reserve;
                resident_layers_that_fit(&per_layer, fixed, budget, wopts.stream_overlap)
            }
        } else {
            config.n_layers
        };

        let streamed_ils =
            streamed_layer_set(config.n_layers, config.n_layers - n_resident_layers, wopts.stream_overlap);
        let mut places = Vec::with_capacity(config.n_layers);
        let mut n_str = 0usize;
        for il in 0..config.n_layers {
            if streamed_ils.binary_search(&il).is_ok() {
                places.push(LayerPlace::Streamed(n_str));
                n_str += 1;
            } else {
                places.push(LayerPlace::Resident(il - n_str));
            }
        }

        let mut skip: HashSet<String> = HashSet::new();
        if has_separate_output {
            skip.insert("token_embd.weight".to_string());
        }
        if disk_head_eligible {
            skip.insert("output.weight".to_string());
        }
        for &il in &streamed_ils {
            for sfx in STREAMED_LAYER_MAT_SUFFIXES {
                skip.insert(format!("blk.{il}.{sfx}.weight"));
            }
        }

        let (chunks, mut gpu_bytes) = if let Some(ref p) = pack {
            map_pack_chunks(&device, p, &skip, "glimmer_pack")?
        } else {
            map_gguf_chunks(&device, &gguf, &skip, "glimmer_weights")?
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
        };

        let token_embd = if has_separate_output {
            l.mat_cpu_only("token_embd.weight", d, vocab)?
        } else {
            l.mat("token_embd.weight", d, vocab)?
        };
        let output = if disk_head_eligible {
            l.mat_cpu_only("output.weight", d, vocab)?
        } else if has_separate_output {
            l.mat("output.weight", d, vocab)?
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
        for il in (0..config.n_layers).filter(|&il| matches!(places[il], LayerPlace::Resident(_))) {
            let n = |s: &str| format!("blk.{il}.{s}.weight");
            layers.push(GlimmerLayerWeights {
                attn_norm: l.f32_vec(&n("attn_norm"), d)?,
                wq: l.mat(&n("attn_q"), d, q_dim)?,
                wk: l.mat(&n("attn_k"), d, kv_dim)?,
                wv: l.mat(&n("attn_v"), d, kv_dim)?,
                w_gate: l.mat(&n("attn_gate"), d, q_dim)?,
                q_norm: l.f32_vec(&n("attn_q_norm"), hd)?,
                k_norm: l.f32_vec(&n("attn_k_norm"), hd)?,
                wo: l.mat(&n("attn_output"), q_dim, d)?,
                post_attn_norm: l.f32_vec(&n("post_attention_norm"), d)?,
                ffn_norm: l.f32_vec(&n("ffn_norm"), d)?,
                ffn_gate: l.mat(&n("ffn_gate"), d, ff)?,
                ffn_up: l.mat(&n("ffn_up"), d, ff)?,
                ffn_down: l.mat(&n("ffn_down"), ff, d)?,
                post_ffw_norm: l.f32_vec(&n("post_ffw_norm"), d)?,
            });
        }

        let streamer = if n_resident_layers < config.n_layers {
            let mut streamed = Vec::with_capacity(config.n_layers - n_resident_layers);
            let mut max_stage = 0usize;
            for &il in &streamed_ils {
                let n = |s: &str| format!("blk.{il}.{s}.weight");
                let mut cursor = 0usize;
                let wq = l.streamed_mat_spec(&n("attn_q"), d, q_dim, &mut cursor)?;
                let wk = l.streamed_mat_spec(&n("attn_k"), d, kv_dim, &mut cursor)?;
                let wv = l.streamed_mat_spec(&n("attn_v"), d, kv_dim, &mut cursor)?;
                let w_gate = l.streamed_mat_spec(&n("attn_gate"), d, q_dim, &mut cursor)?;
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
                    post_attn_norm: l.f32_vec(&n("post_attention_norm"), d)?,
                    ffn_norm: l.f32_vec(&n("ffn_norm"), d)?,
                    post_ffw_norm: l.f32_vec(&n("post_ffw_norm"), d)?,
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
            let staging = (0..n_slots)
                .map(|i| device.alloc_shared(max_stage.max(16384), Some(&format!("glm_stream_slot{i}"))))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let staging_bytes: usize = staging.iter().map(|b| b.len()).sum();
            gpu_bytes += staging_bytes;

            let use_pack_file = pack.is_some();
            let io_path = if use_pack_file {
                pack.as_deref().and_then(|p| p.path())
            } else {
                gguf.path()
            };
            let force_cpu_io = std::env::var("LOOPY_GLIMMER_STREAM_CPU").as_deref() == Ok("1");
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
                staging,
                layers: streamed,
                overlap: wopts.stream_overlap,
                slots: RefCell::new(vec![None; n_slots]),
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

        let mut res_extra: Vec<&MetalBuffer> = Vec::new();
        if let Some(ref h1b) = output_1b {
            res_extra.push(h1b.w_bits.buffer.as_ref());
            res_extra.push(h1b.rnorm.buffer.as_ref());
        }
        if let Some(ref st) = streamer {
            res_extra.extend(st.staging.iter().map(|b| b.as_ref()));
        }
        let residency = make_residency(
            &device,
            &chunks,
            &res_extra,
            "glimmer_weights",
            wopts.residency_reserve_bytes,
        );

        let extra_buffers = l.extra;

        Ok(Self {
            gguf,
            _pack: pack,
            config,
            param_stats,
            device,
            pipelines,
            _residency: residency,
            _chunks: chunks,
            _extra_buffers: extra_buffers,
            gpu_bytes,
            token_embd,
            output,
            output_1b,
            output_disk_backed,
            output_norm,
            layers,
            streamer,
            places,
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

    pub fn has_streamed_layers(&self) -> bool {
        self.streamer.is_some()
    }

    pub fn streamer(&self) -> Option<&GlimmerLayerStreamer> {
        self.streamer.as_ref()
    }

    pub fn layer_attn_norm(&self, il: usize) -> &BufferView {
        match self.places[il] {
            LayerPlace::Resident(i) => &self.layers[i].attn_norm,
            LayerPlace::Streamed(s) => self.streamer.as_ref().expect("streamed layer").attn_norm(s),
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

    pub fn residency(&self) -> Option<&ResidencySet> {
        self._residency.as_ref()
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

impl DFlash2Weights {
    /// Estimates the GPU weight bytes required for `gguf` (excluding CPU-only selector tables).
    pub fn estimate_gpu_bytes(gguf: &GgufFile) -> usize {
        let skip = |name: &str| {
            matches!(name, "selector_predecessor.weight" | "selector_successor.weight")
        };
        if let Some(pack) = resolve_glimmer_pack(gguf) {
            pack.entries()
                .iter()
                .filter(|e| !skip(e.name.as_str()))
                .map(|e| e.layout.total_bytes())
                .sum()
        } else {
            gguf.tensors()
                .iter()
                .filter(|t| !skip(t.name.as_str()))
                .map(|t| t.byte_size)
                .sum()
        }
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
        let config = DFlash2Config::from_gguf(&gguf)?;
        let skip: HashSet<String> = [
            "selector_predecessor.weight".to_string(),
            "selector_successor.weight".to_string(),
        ]
        .into_iter()
        .collect();
        let pack = resolve_glimmer_pack(&gguf);
        let (chunks, gpu_bytes) = if let Some(ref p) = pack {
            map_pack_chunks(&device, p, &skip, "glimmer_dflash2_pack")?
        } else {
            map_gguf_chunks(&device, &gguf, &skip, "glimmer_dflash2")?
        };
        let residency = make_residency(&device, &chunks, extra_residency, "glimmer_dflash2", 0);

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
        };

        let fc = l.mat("fc.weight", config.fc_in(), d)?;
        let enc_norm = l.f32_vec("enc.output_norm.weight", d)?;
        let output_norm = l.f32_vec("output_norm.weight", d)?;
        let selector_hidden = l.mat("selector_hidden.weight", d, rank)?;
        let selector_prev = l.mat_cpu_only("selector_predecessor.weight", rank, vocab)?;
        let selector_next = l.mat_cpu_only("selector_successor.weight", rank, vocab)?;

        let mut layers = Vec::with_capacity(config.n_layers);
        for il in 0..config.n_layers {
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
        })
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
}

#[cfg(test)]
mod tests {
    use super::{resident_layers_that_fit, streamed_layer_set};

    /// Without `overlap` the choice is the one from before: fill up from the first layer until one does not fit.
    #[test]
    fn default_keeps_the_first_layers_that_fit() {
        let per_layer: Vec<usize> = (0..52).map(|il| 140 + il * 37 % 23).collect();
        for fixed in [0, 300, 2000] {
            for budget in (0..9500).step_by(7) {
                let mut used = fixed;
                let greedy = per_layer.iter().take_while(|&&b| { used += b; used <= budget }).count().min(51);
                assert_eq!(resident_layers_that_fit(&per_layer, fixed, budget, false), greedy, "{fixed} {budget}");
            }
        }
    }

    #[test]
    fn streamed_layers_are_spread_evenly_and_end_the_model() {
        assert_eq!(streamed_layer_set(52, 8, true), [5, 12, 18, 25, 31, 38, 44, 51]);
        assert_eq!(streamed_layer_set(52, 8, false), (44..52).collect::<Vec<_>>());
        for n in 1..=60usize {
            for overlap in [true, false] {
                assert!(streamed_layer_set(n, 0, overlap).is_empty());
                assert_eq!(streamed_layer_set(n, n + 3, overlap), (0..n).collect::<Vec<_>>());
            }
            for ns in 1..=n {
                let set = streamed_layer_set(n, ns, true);
                assert_eq!(set.len(), ns);
                assert_eq!(*set.last().unwrap(), n - 1);
                // The gap before each streamed layer differs by at most one layer.
                let mut prev = -1i64;
                let gaps: Vec<i64> = set.iter().map(|&il| (il as i64 - std::mem::replace(&mut prev, il as i64)) - 1).collect();
                let (lo, hi) = (gaps.iter().min().unwrap(), gaps.iter().max().unwrap());
                assert!(*lo >= 0 && hi - lo <= 1, "n={n} ns={ns}: {set:?}");
            }
        }
    }
}
