//! Muse Glimmer 1.5 on Apple Silicon (Metal):
//! - Target engine (plain decode, chunked prefill, tree verification, multi-user batching)
//! - DFlash-2 speculative drafter + depth-32 adaptive trees + SAM copy-lookup
//! - 100% greedy parity across plain, speculative, and batched execution.
//!
//! Uses `Qwen4Quant` (GEMV / `simdgroup_matrix` MMA / half-staged prefill GEMM) and
//! `Inkling2Quant` (`IQ2_XXS`, `Q8_0`, `F16`, `NVFP4`) over zero-copy mmap GGUF spans,
//! combined with Glimmer-specific Metal 2.4 shaders (`GlimmerOps`, `GlimmerDFlash2`).

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering as AtomicOrdering};
use std::sync::Arc;
use std::time::Instant;

use loopy_core::{DFlash2Config, GlimmerActQuant, GlimmerConfig};
use loopy_gguf::{Exl3Checkpoint, GgufFile};
use loopy_metal::exl3_trellis::{Exl3Kernels, Exl3Mat, Exl3Nax};
use loopy_metal::glimmer_dflash2::{
    DflBlockAttnParams, DflConvParams, DflQkRopeParams, DflTopkParams, GlimmerDFlash2Ops,
    DFL_METAL_MAX_SPLITS, DFL_METAL_TOPK_TGS,
};
use loopy_metal::glimmer_ops::{
    GlimmerOps, GlmArgmaxParams, GlmAttnParams, GlmAttnQ4Params, GlmCopyTapParams,
    GlmPostNormResParams, GlmQkRopeKvParams, GlmQkRopeKvQ4Params, GlmRmsParams, GlmSwigluParams,
    GlmTreeCommitParams, GLM_KV_Q4_GROUP, GLM_KV_Q4_SINKS, GLM_METAL_ARGMAX_TGS,
    GLM_METAL_TREE_DEPTH,
};
use loopy_metal::inkling2_quant::Inkling2QuantKernels;
use loopy_metal::q4q_nax::NaxQuant;
use loopy_metal::qwen4_quant::{Q4Epilogue, Q4Mat, Qwen4QuantKernels};
use loopy_metal::{BufferView, CommandBatch, CommandTiming, MetalBuffer, MetalDevice, PipelineCache};

mod context;
pub use context::{remove_saved_context, remove_unfinished_context, SavedContext};
mod loop_v5;
pub use loop_v5::{LoopEffortMode, LoopTierOverride};
use loop_v5::{loop_avg_passes_from_counts, LoopScratch};

use crate::error::{EngineError, Result};
use crate::glimmer_head::{
    cpu_pool_max_threads, dequant_mul_row_fast, dequant_row_fast, dot_f32_fast, dot_row_f32_fast,
    parallel_for,
};
use crate::glimmer_memory_choice::{worth_trying, StepTime};
use crate::glimmer_residency::{gpu_limit, ResidencyMode};
use crate::glimmer_spec::*;
use crate::glimmer_weights::{
    glimmer_config_from_exl3, guess_mat_types, DFlash2LayerWeights, DFlash2WeightLoadOptions,
    DFlash2Weights, DflStreamItem, GlimmerEmbdBacking, GlimmerLayerWeights, GlimmerMat,
    GlimmerWeightLoadOptions, GlimmerWeights,
};

#[path = "glimmer_diag.rs"]
mod diag;

/// Use of the GPU neural accelerators (A19, M5 and later) for windows of 9 tokens and more.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GlimmerNax {
    /// `LOOPY_GLIMMER_NAX=0`.
    Off,
    /// Only the kernel that runs on iOS / macOS 26.0 and 26.1 (`LOOPY_GLIMMER_NAX=tile`).
    TileOnly,
    /// What the device, the OS and the numeric check at load allow.
    #[default]
    Auto,
}

/// Load and run options of [`MetalGlimmerEngine`].
#[derive(Clone, Debug)]
pub struct GlimmerMetalOptions {
    pub ctx_len: usize,
    /// Largest single forward pass (1..=`GLM_MAX_TOK`). Default is 512.
    pub max_tok: usize,
    /// Target activation quantization (`None` for K/IQ quants, `Int8`/`Int16` for Meta QAT Q4_K).
    pub act: GlimmerActQuant,
    /// Drafter activation quantization (default `None`).
    pub drafter_act: GlimmerActQuant,
    /// Max lookup continuation tokens appended after a draft block. 0 disables lookup.
    pub lookup: usize,
    pub lookup_min_match: usize,
    pub lookup_strong_match: usize,
    pub lookup_strong_level: usize,
    pub lookup_ramp: usize,
    /// Draft tree node budget (excluding root anchor). Default 15; 0 forces linear chain.
    pub tree_nodes: usize,
    /// Keep only the 1-bit coarse `H1B2` head (~160 MiB) in GPU RAM and `pread` Stage-2 exact
    /// shortlisted rows from disk (~2.8 MiB/step), saving ~551 MiB of GPU RAM on iOS.
    pub head_disk_refine: bool,
    /// Store target K/V cache in per-head symmetric INT8 (halves KV memory: ~104 MiB at 4K).
    pub kv_q8: bool,
    /// Store target K/V cache in per-head Asymmetric INT4 with exact FP16 sinks `0..3`
    /// (`153.0 MiB` @ 4K for 36L x 8 KV x hd=128; takes precedence over `kv_q8`).
    pub kv_q4: bool,
    /// When `kv_q8` is true, keep the global full-attention layers (`!layer_is_swa`, 13/52) in
    /// FP16 and quantize only the 39 local sliding-window layers to INT8 (+26 MiB at 4K for
    /// near-FP16 long-context fidelity). Default `true` when `kv_q8` is enabled.
    pub kv_q8_hybrid: bool,
    /// Extra positions the sliding-window rings may keep once a context outgrows the window, so that
    /// `reuse_prefix` can take back a long reply. 0 (default) keeps window + one pass.
    pub ring_rollback: usize,
    /// Lets the CPU read and write the KV, which `save_context` and `restore_context` need. Default `false`.
    pub shared_kv: bool,
    /// Optional cap on GPU resident weight bytes (`None` = auto from `os_proc_available_memory`
    /// on iOS or `LOOPY_MEM_BUDGET_MB` env). Layers beyond this cap stream via `MTLIOCommandQueue`.
    pub max_resident_bytes: Option<usize>,
    /// Optional explicit resident layer count (`0..=n_layers`), e.g. `LOOPY_GLIMMER_RESIDENT_LAYERS`.
    pub resident_layers_override: Option<usize>,
    /// How the target weights are kept resident on the GPU.
    pub residency: ResidencyMode,
    pub nax: GlimmerNax,
    /// The kernels of another engine on this device with the same files. Skips the check of the neural
    /// accelerators, and `autotune_small_batch_kernel` need not be called.
    pub kernels: Option<KernelChoice>,
    /// Stream DFlash-2 drafter weights (`fc` + layer bodies) via `MTLIOCommandQueue` so all 52
    /// target layers stay resident in GPU RAM (`None` = auto when 52/52 target + streamed drafter
    /// fits budget while full drafter exceeds it; `Some(true)` = force; `Some(false)` = disable).
    pub stream_drafter: Option<bool>,
    /// Optional explicit resident DFlash-2 layer count (`0..=dcfg.n_layers`).
    pub drafter_resident_layers: Option<usize>,
    /// Staging buffer count for streamed DFlash-2 (`0` = auto 1..=2, `1` saves ~614 MiB, `2` saves ~490 MiB).
    pub drafter_stream_slots: usize,
}

impl Default for GlimmerMetalOptions {
    fn default() -> Self {
        Self {
            ctx_len: 4096,
            max_tok: 512,
            act: GlimmerActQuant::None,
            drafter_act: GlimmerActQuant::None,
            lookup: 112,
            lookup_min_match: 3,
            lookup_strong_match: 12,
            lookup_strong_level: 3,
            lookup_ramp: 2,
            tree_nodes: 15,
            head_disk_refine: cfg!(target_os = "ios"),
            kv_q8: cfg!(target_os = "ios"),
            kv_q4: false,
            // On iOS, quantize all 52 layers' KV cache to INT8 (`-25.8 MiB` @4K, -0.0015 PPL vs hybrid).
            kv_q8_hybrid: !cfg!(target_os = "ios"),
            ring_rollback: 0,
            shared_kv: false,
            max_resident_bytes: None,
            resident_layers_override: None,
            residency: ResidencyMode::Auto,
            nax: GlimmerNax::Auto,
            kernels: None,
            stream_drafter: None,
            drafter_resident_layers: None,
            drafter_stream_slots: 0,
        }
    }
}

impl GlimmerMetalOptions {
    pub fn from_env(ctx_len: usize) -> Self {
        let d = Self::default();
        let act = |name: &str, default| {
            std::env::var(name)
                .ok()
                .and_then(|v| GlimmerActQuant::from_name(&v))
                .unwrap_or(default)
        };
        let num = |name: &str, default: usize| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(default)
        };
        let flag = |name: &str, default: bool| match std::env::var(name).ok().as_deref().map(str::trim) {
            Some("1" | "true" | "TRUE" | "on") => true,
            Some("0" | "false" | "FALSE" | "off") => false,
            _ => default,
        };
        let (kv_q8, kv_q8_hybrid) = match std::env::var("LOOPY_GLIMMER_KV_Q8")
            .ok()
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("all" | "full") => (true, false),
            Some("hybrid") => (true, true),
            Some("1" | "true" | "on") => (true, d.kv_q8_hybrid),
            Some("0" | "false" | "off") => (false, false),
            _ => (d.kv_q8, d.kv_q8_hybrid),
        };
        let kv_q4 = flag("LOOPY_GLIMMER_KV_Q4", d.kv_q4);
        let resident_layers_override = std::env::var("LOOPY_GLIMMER_RESIDENT_LAYERS")
            .ok()
            .and_then(|v| v.trim().parse().ok());
        let stream_drafter = match std::env::var("LOOPY_GLIMMER_STREAM_DRAFTER")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("1" | "true" | "TRUE" | "on") => Some(true),
            Some("0" | "false" | "FALSE" | "off") => Some(false),
            _ => None,
        };
        let drafter_resident_layers = std::env::var("LOOPY_GLIMMER_DFL_RESIDENT_LAYERS")
            .ok()
            .and_then(|v| v.trim().parse().ok());
        let drafter_stream_slots = std::env::var("LOOPY_GLIMMER_DFL_STREAM_SLOTS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(0, |v| v.clamp(1, 2));
        Self {
            ctx_len,
            max_tok: num("LOOPY_GLIMMER_MAX_TOK", d.max_tok).clamp(1, GLM_MAX_TOK),
            act: act("LOOPY_GLIMMER_ACT", d.act),
            drafter_act: act("LOOPY_GLIMMER_DRAFT_ACT", d.drafter_act),
            lookup: num("LOOPY_GLIMMER_LOOKUP", d.lookup),
            lookup_min_match: num("LOOPY_GLIMMER_LOOKUP_MIN", d.lookup_min_match).max(1),
            lookup_strong_match: num("LOOPY_GLIMMER_LOOKUP_STRONG", d.lookup_strong_match),
            lookup_strong_level: num("LOOPY_GLIMMER_LOOKUP_STRONG_LEVEL", d.lookup_strong_level)
                .min(LOOKUP_STEPS.len() - 1),
            lookup_ramp: num("LOOPY_GLIMMER_LOOKUP_RAMP", d.lookup_ramp).max(1),
            tree_nodes: num("LOOPY_GLIMMER_TREE", d.tree_nodes).min(GLM_MAX_TREE - 1),
            head_disk_refine: flag("LOOPY_GLIMMER_HEAD_DISK_REFINE", d.head_disk_refine),
            kv_q8: kv_q8 && !kv_q4,
            kv_q4,
            kv_q8_hybrid,
            ring_rollback: num("LOOPY_GLIMMER_RING_ROLLBACK", d.ring_rollback),
            shared_kv: flag("LOOPY_GLIMMER_SHARED_KV", d.shared_kv),
            max_resident_bytes: None,
            resident_layers_override,
            residency: d.residency,
            nax: match std::env::var("LOOPY_GLIMMER_NAX").ok().as_deref().map(str::trim) {
                Some("0" | "false" | "FALSE" | "off") => GlimmerNax::Off,
                Some("tile") => GlimmerNax::TileOnly,
                _ => d.nax,
            },
            kernels: None,
            stream_drafter,
            drafter_resident_layers,
            drafter_stream_slots,
        }
    }
}

fn act_code(act: GlimmerActQuant) -> u32 {
    match act {
        GlimmerActQuant::None => 0,
        GlimmerActQuant::Int8 => 1,
        GlimmerActQuant::Int16 => 2,
    }
}

/// The middle value, the upper one of an even number.
fn median(v: impl IntoIterator<Item = f64>) -> f64 {
    let mut v: Vec<f64> = v.into_iter().collect();
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Warm up both paths, then alternate which goes first. Return the decision and both times in ms.
/// A failed accelerator command is a fallback even if all the other samples were fast.
fn time_accelerator(
    short: bool,
    mut usual: impl FnMut() -> Result<f64>,
    mut accelerated: impl FnMut() -> Result<f64>,
) -> Result<(bool, f64, f64)> {
    let warm = usual()?;
    if accelerated().is_err() {
        return Ok((false, warm, f64::INFINITY));
    }
    let mut pairs = Vec::with_capacity(7);
    for i in 0..if short { 5 } else { 7 } {
        let (base, candidate) = if i % 2 == 0 {
            (usual()?, accelerated())
        } else {
            let fast = accelerated();
            (usual()?, fast)
        };
        let Ok(ms) = candidate else { return Ok((false, base, f64::INFINITY)) };
        pairs.push((base, ms));
        if !short && pairs.len() == 3 && NaxQuant::clearly_faster(&pairs, 3) {
            break;
        }
    }
    let on = NaxQuant::clearly_faster(&pairs, if short { 1 } else { pairs.len() });
    Ok((on, median(pairs.iter().map(|p| p.0)), median(pairs.iter().map(|p| p.1))))
}

fn full_view(buf: &Arc<MetalBuffer>) -> BufferView {
    BufferView { buffer: buf.clone(), offset: 0, len: buf.len() }
}

/// Number of draft or copy tokens that fit beside the anchor in a target pass.
fn verification_capacity(max_tok: usize, max_head_tok: usize) -> usize {
    max_tok.min(max_head_tok).saturating_sub(1)
}

fn validate_tree_len(n: usize, parents: usize, max_tok: usize) -> Result<()> {
    let limit = max_tok.min(GLM_MAX_TREE);
    if n == 0 || n > limit || parents != n {
        return Err(EngineError::InvalidArgument(format!(
            "forward_tree: n={n}, limit={limit}, parents={parents}"
        )));
    }
    Ok(())
}

/// 3-axis thermal governor policy driven lock-free by `ProcessInfo.thermalState`:
/// - `0 | 1` (`Nominal`/`Fair`): full loop depth (`R=3`), `B=3` vote, unlimited CB chunking.
/// - `2` (`Serious`): cap loop depth (`R_avg <= 1.15`, `max_loop_passes = 2`), `B=1`, `cb = 4`.
/// - `>= 3` (`Critical`): force `R=1` Express (`max_loop_passes = 1`, `B=1`, `cb = 2`, saving 40-62% power!).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThermalGovernorPolicy {
    pub level: u32,
    pub max_loop_passes: usize,
    pub max_vote_batch: usize,
    pub chunk_budget_layers: usize,
    pub force_express_r1: bool,
    pub tree_cap_scale: f32,
}

/// Computes the 3-axis thermal governor policy for `ProcessInfo.thermalState` level `0..=3`.
pub const fn thermal_governor_policy(level: u32) -> ThermalGovernorPolicy {
    match level {
        0 | 1 => ThermalGovernorPolicy {
            level,
            max_loop_passes: 3,
            max_vote_batch: 3,
            chunk_budget_layers: 0,
            force_express_r1: false,
            tree_cap_scale: 1.0,
        },
        2 => ThermalGovernorPolicy {
            level,
            max_loop_passes: 2,
            max_vote_batch: 1,
            chunk_budget_layers: 4,
            force_express_r1: false,
            tree_cap_scale: 0.5,
        },
        _ => ThermalGovernorPolicy {
            level,
            max_loop_passes: 1,
            max_vote_batch: 1,
            chunk_budget_layers: 2,
            force_express_r1: true,
            tree_cap_scale: 0.25,
        },
    }
}

fn thermal_tree_nodes(is_ios: bool, streamed: bool, nax_reg: bool, level: u32) -> usize {
    let base = if is_ios {
        if nax_reg {
            15
        } else {
            7
        }
    } else if streamed {
        31
    } else {
        15
    };
    match level {
        0 | 1 => base.min(GLM_MAX_TREE - 1),
        2 => if is_ios && nax_reg { 15.min(base) } else { 8.min(base) },
        _ => if is_ios && nax_reg { 7.min(base) } else { 4.min(base) },
    }
}

/// Estimates target + drafter scratch and KV-cache GPU bytes (for accurate 1-slot vs 2-slot
/// drafter streaming selection against `recommendedMaxWorkingSetSize`).
fn estimate_engine_scratch_kv_bytes(
    gguf: &GgufFile,
    drafter_gguf: Option<&GgufFile>,
    opts: &GlimmerMetalOptions,
) -> usize {
    let Ok(cfg) = GlimmerConfig::from_gguf(gguf) else {
        return 64 << 20;
    };
    estimate_engine_scratch_kv_bytes_cfg(&cfg, drafter_gguf, opts)
}

fn estimate_engine_scratch_kv_bytes_cfg(
    cfg: &GlimmerConfig,
    drafter_gguf: Option<&GgufFile>,
    opts: &GlimmerMetalOptions,
) -> usize {
    let mt = if std::env::var("LOOPY_GLIMMER_MAX_TOK").is_err()
        && opts.max_tok == 512
        && (cfg!(target_os = "ios") || opts.head_disk_refine || opts.kv_q8)
    {
        64
    } else {
        opts.max_tok.clamp(1, GLM_MAX_TOK)
    };
    let d = cfg.hidden_size;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let ff = cfg.ff_dim;
    let n_taps = drafter_gguf
        .and_then(|dg| DFlash2Config::from_gguf(dg).ok())
        .map_or(0, |dc| dc.target_layers.len());

    // Target working scratch buffers (matches allocations in `load_inner`).
    let q_bufs = if cfg.has_attn_gate { 3 } else { 2 };
    let target_scratch = mt * (3 * d + q_bufs * q_dim + 2 * kv_dim + 2 * ff + n_taps * d) * 4
        + mt * d.max(q_dim).max(ff) * 2
        + (2 << 20);

    // Target KV cache at full context (SWA layers capped to sliding_window + mt).
    let swa_cap = if cfg.sliding_window > 0 {
        (cfg.sliding_window + GLM_MAX_TREE.max(mt)).min(opts.ctx_len)
    } else {
        opts.ctx_len
    };
    let mut kv_bytes = 0usize;
    for il in 0..cfg.n_layers {
        let cap = if cfg.layer_is_swa[il] { swa_cap } else { opts.ctx_len };
        let q8 = opts.kv_q8 && (!opts.kv_q8_hybrid || cfg.layer_is_swa[il]);
        let row_bytes = if q8 { 2 * kv_dim + 4 * cfg.n_kv_heads } else { 4 * kv_dim };
        kv_bytes += cap * row_bytes + GLM_MAX_TREE * row_bytes;
    }

    // Drafter KV + small unaliased scratch.
    let dfl_kv = drafter_gguf
        .and_then(|dg| DFlash2Config::from_gguf(dg).ok())
        .map_or(0, |dc| {
            let d_kv_dim = dc.kv_dim();
            let d_row = if opts.kv_q8 { 2 * d_kv_dim + 4 * dc.n_kv_heads } else { 4 * d_kv_dim };
            let d_swa = if dc.sliding_window > 0 {
                (dc.sliding_window + GLM_MAX_TREE).min(opts.ctx_len)
            } else {
                opts.ctx_len
            };
            let mut sum = 0usize;
            for il in 0..dc.n_layers {
                let cap = if dc.layer_is_swa.get(il).copied().unwrap_or(false) {
                    d_swa
                } else {
                    opts.ctx_len
                };
                sum += cap * d_row;
            }
            sum + (8 << 20)
        });

    target_scratch + kv_bytes + dfl_kv
}

/// For small models (`256 MiB .. 4 GiB`, e.g. `Qwen3-1.7B`/`Qwen3-4B` or small untied models),
/// disables disk-backed head refinement when the full resident working set (target + drafter +
/// KV/scratch + 512 MiB headroom) comfortably fits inside `ws_limit`. Keeps tiny `< 256 MiB`
/// synthetic test models honoring explicit `head_disk_refine: true`.
fn should_auto_disable_head_disk_refine(
    full_model_bytes: usize,
    scratch_kv_bytes: usize,
    ws_limit: usize,
) -> bool {
    const MIN_REAL_MODEL_BYTES: usize = 256 << 20;
    const SMALL_MODEL_CAP_BYTES: usize = 4 << 30;
    const HEADROOM_BYTES: usize = 512 << 20;
    (MIN_REAL_MODEL_BYTES..SMALL_MODEL_CAP_BYTES).contains(&full_model_bytes)
        && ws_limit > 0
        && full_model_bytes
            .saturating_add(scratch_kv_bytes)
            .saturating_add(HEADROOM_BYTES)
            <= ws_limit
}

fn sub_view(buf: &Arc<MetalBuffer>, byte_offset: usize, byte_len: usize) -> BufferView {
    BufferView { buffer: buf.clone(), offset: byte_offset, len: byte_len }
}

fn make_rope_freqs(device: &MetalDevice, theta: f32, rope_dim: usize, label: &str) -> Result<Arc<MetalBuffer>> {
    let half = (rope_dim / 2).max(1);
    let mut freqs = vec![0.0f32; half];
    for (i, f) in freqs.iter_mut().enumerate() {
        *f = (theta as f64).powf(-2.0 * (i as f64) / (rope_dim.max(2) as f64)) as f32;
    }
    Ok(device.alloc_shared_init(&freqs, Some(label))?)
}

/// `output.weight` rows of one step that do not fit in `DiskHeadRowCache`.
#[derive(Default)]
struct StagedHeadRows {
    data: Vec<u8>,
    row_to_idx: HashMap<u32, usize>,
}

/// Flat-arena clock-second-chance (LRU approximation) cache of raw quantized rows for disk-backed
/// LM head, token embedding, and DFlash-2 selector lookups. Keeps hot vocabulary rows in CPU RAM
/// so >95% of lookups resolve with zero `pread()` syscalls.
struct DiskHeadRowCache {
    row_bytes: usize,
    cap: usize,
    data: Vec<u8>,
    slot_to_row: Vec<u32>,
    referenced: Vec<bool>,
    row_to_slot: HashMap<u32, usize>,
    next_evict: usize,
}

impl DiskHeadRowCache {
    fn new(row_bytes: usize, cap: usize) -> Self {
        Self {
            row_bytes,
            cap,
            data: Vec::new(),
            slot_to_row: Vec::new(),
            referenced: Vec::new(),
            row_to_slot: HashMap::new(),
            next_evict: 0,
        }
    }

    #[inline]
    fn get(&self, row: u32) -> Option<&[u8]> {
        let &slot = self.row_to_slot.get(&row)?;
        let off = slot * self.row_bytes;
        Some(&self.data[off..off + self.row_bytes])
    }

    /// Slot for `row`. Never evicts a row in `needed` (sorted), which must hold at most `cap` rows
    /// including `row`. Uses clock second-chance so recently hit rows stay resident.
    fn alloc_slot(&mut self, row: u32, needed: &[u32]) -> &mut [u8] {
        if let Some(&slot) = self.row_to_slot.get(&row) {
            self.referenced[slot] = true;
            let off = slot * self.row_bytes;
            return &mut self.data[off..off + self.row_bytes];
        }
        let slot = if self.slot_to_row.len() < self.cap {
            let s = self.slot_to_row.len();
            self.slot_to_row.push(row);
            self.referenced.push(true);
            self.data.resize((s + 1) * self.row_bytes, 0);
            s
        } else {
            let mut s = self.next_evict;
            loop {
                if needed.binary_search(&self.slot_to_row[s]).is_ok() {
                    self.referenced[s] = true;
                    s = (s + 1) % self.cap;
                } else if self.referenced[s] {
                    self.referenced[s] = false;
                    s = (s + 1) % self.cap;
                } else {
                    break;
                }
            }
            self.next_evict = (s + 1) % self.cap;
            let old = self.slot_to_row[s];
            self.row_to_slot.remove(&old);
            self.slot_to_row[s] = row;
            self.referenced[s] = true;
            s
        };
        self.row_to_slot.insert(row, slot);
        let off = slot * self.row_bytes;
        &mut self.data[off..off + self.row_bytes]
    }

    /// Reads the rows of `needed` (sorted, unique) that are not cached yet. All of them, hits too, stay
    /// readable through `row` until the next call. If they do not all fit in the cache, the missing ones
    /// go to the returned staging area and nothing is evicted.
    #[cfg(test)]
    fn load(&mut self, needed: &[u32], mut read: impl FnMut(u32, &mut [u8]) -> Result<()>) -> Result<StagedHeadRows> {
        let mut staged = StagedHeadRows::default();
        let mut misses = Vec::new();
        for &r in needed {
            if let Some(&slot) = self.row_to_slot.get(&r) {
                self.referenced[slot] = true;
            } else {
                misses.push(r);
            }
        }
        if needed.len() <= self.cap {
            for &r in &misses {
                if let Err(e) = read(r, self.alloc_slot(r, needed)) {
                    self.clear(); // the slot of `r` holds no valid row
                    return Err(e);
                }
            }
        } else {
            staged.data.resize(misses.len() * self.row_bytes, 0);
            for (i, &r) in misses.iter().enumerate() {
                read(r, &mut staged.data[i * self.row_bytes..(i + 1) * self.row_bytes])?;
                staged.row_to_idx.insert(r, i);
            }
        }
        Ok(staged)
    }

    /// Parallel variant of `load` for thread-safe `pread` readers: fetches cache misses across up
    /// to 6 worker threads when `misses.len() >= 8` to increase NVMe random-read queue depth, and
    /// returns `(staged, n_misses)`.
    fn load_parallel(
        &mut self,
        needed: &[u32],
        read: &(impl Fn(u32, &mut [u8]) -> Result<()> + Sync),
    ) -> Result<(StagedHeadRows, usize)> {
        let mut staged = StagedHeadRows::default();
        let mut misses = Vec::new();
        for &r in needed {
            if let Some(&slot) = self.row_to_slot.get(&r) {
                self.referenced[slot] = true;
            } else {
                misses.push(r);
            }
        }
        let n_misses = misses.len();
        if n_misses == 0 {
            return Ok((staged, 0));
        }
        if n_misses < 8 {
            if needed.len() <= self.cap {
                for &r in &misses {
                    if let Err(e) = read(r, self.alloc_slot(r, needed)) {
                        self.clear();
                        return Err(e);
                    }
                }
            } else {
                staged.data.resize(n_misses * self.row_bytes, 0);
                for (i, &r) in misses.iter().enumerate() {
                    read(r, &mut staged.data[i * self.row_bytes..(i + 1) * self.row_bytes])?;
                    staged.row_to_idx.insert(r, i);
                }
            }
            return Ok((staged, n_misses));
        }

        let row_bytes = self.row_bytes;
        let mut raw = vec![0u8; n_misses * row_bytes];
        let n_threads = cpu_pool_max_threads().min(n_misses);
        let chunk_rows = n_misses.div_ceil(n_threads);
        let n_chunks = n_misses.div_ceil(chunk_rows);
        let raw_ptr = raw.as_mut_ptr() as usize;
        let first_err: std::sync::Mutex<Option<EngineError>> = std::sync::Mutex::new(None);
        parallel_for(n_chunks, n_threads, |ci| {
            let idx0 = ci * chunk_rows;
            let cnt = (n_misses - idx0).min(chunk_rows);
            // Safety: each chunk index `ci` owns a strictly disjoint byte slice of `raw`.
            let dst_chunk = unsafe {
                std::slice::from_raw_parts_mut((raw_ptr as *mut u8).add(idx0 * row_bytes), cnt * row_bytes)
            };
            let row_chunk = &misses[idx0..idx0 + cnt];
            for (i, &r) in row_chunk.iter().enumerate() {
                if let Err(e) = read(r, &mut dst_chunk[i * row_bytes..(i + 1) * row_bytes]) {
                    let mut g = first_err.lock().unwrap_or_else(|x| x.into_inner());
                    if g.is_none() {
                        *g = Some(e);
                    }
                    break;
                }
            }
        })?;
        if let Some(e) = first_err.into_inner().unwrap_or_else(|x| x.into_inner()) {
            return Err(e);
        }

        if needed.len() <= self.cap {
            for (i, &r) in misses.iter().enumerate() {
                self.alloc_slot(r, needed)
                    .copy_from_slice(&raw[i * row_bytes..(i + 1) * row_bytes]);
            }
        } else {
            staged.data = raw;
            staged.row_to_idx.reserve(n_misses);
            for (i, &r) in misses.iter().enumerate() {
                staged.row_to_idx.insert(r, i);
            }
        }
        Ok((staged, n_misses))
    }

    /// Bytes of a row passed to the last `load`. A missing row is an error: skipping it would silently
    /// drop a candidate token.
    #[inline]
    fn row<'a>(&'a self, staged: &'a StagedHeadRows, row: u32) -> Result<&'a [u8]> {
        if let Some(s) = self.get(row) {
            return Ok(s);
        }
        match staged.row_to_idx.get(&row) {
            Some(&i) => Ok(&staged.data[i * self.row_bytes..(i + 1) * self.row_bytes]),
            None => Err(EngineError::Unsupported(format!("LM head row {row} was not loaded"))),
        }
    }

    fn clear(&mut self) {
        self.row_to_slot.clear();
        self.slot_to_row.clear();
        self.referenced.clear();
        self.data.clear();
        self.data.shrink_to_fit();
        self.next_evict = 0;
    }
}

/// Scratch and KV cache buffers for the target model.
struct TargetScratch {
    x: Arc<MetalBuffer>,            // [max_tok][d] f32 (shared for fast embedding writes)
    h: Arc<MetalBuffer>,            // [max_tok][d] f32 (shared when disk_head for zero-copy CPU dot)
    q: Arc<MetalBuffer>,            // [max_tok][q_dim] f32
    k: Arc<MetalBuffer>,            // [max_tok][kv_dim] f32
    v: Arc<MetalBuffer>,            // [max_tok][kv_dim] f32
    gate: Arc<MetalBuffer>,         // [max_tok][q_dim] f32
    attn_out: Arc<MetalBuffer>,     // [max_tok][q_dim] f32
    attn_part: Arc<MetalBuffer>,    // [max_tok][n_heads][MAX_SPLITS][hd+2] f32
    y_o: Arc<MetalBuffer>,          // [max_tok][d] f32
    ff_gate: BufferView,            // [max_tok][ff] f32 (aliased into attn_part when disjoint & large enough)
    ff_up: BufferView,              // [max_tok][ff] f32 (aliased into attn_part when disjoint & large enough)
    ff_mid: BufferView,             // [max_tok][ff] f32 (in-place alias of ff_gate; SwiGLU is elementwise)
    _ff_backing: Vec<Arc<MetalBuffer>>, // fallback owned buffers when attn_part < 2 * ff_bytes
    xh: Arc<MetalBuffer>,           // f16 staged activations for q4q_mmh
    exl3_x_rot: Arc<MetalBuffer>,   // Hadamard-128 rotated input scratch for EXL3 kernels
    exl3_head_argmax: Arc<MetalBuffer>, // Stage-1 argmax partials for fused EXL3 lm_head_argmax
    exl3_shortlist_scratch: Arc<MetalBuffer>, // Filtered cand_ids + unique_rbs + filt_logits for top_m EXL3 shortlist
    logits: Arc<MetalBuffer>,       // [1 or max_head_tok][vocab] f32 (full only when score_window is used)
    cand_ids: Arc<MetalBuffer>,     // [max_head_tok][1024] u32 (shared when disk-backed head refine)
    cand_logits: Arc<MetalBuffer>,  // [max_head_tok][1024] f32 (shared when disk-backed head refine: holds coarse vals)
    head_row_cache: RefCell<DiskHeadRowCache>, // hot output.weight row cache for disk-backed refine
    embd_row_cache: RefCell<DiskHeadRowCache>, // hot token_embd.weight row cache (2048 rows)
    part_tok: Arc<MetalBuffer>,     // [max_head_tok][ARGMAX_TGS] u32
    part_val: Arc<MetalBuffer>,     // [max_head_tok][ARGMAX_TGS] f32
    out_tok: Arc<MetalBuffer>,      // [max_head_tok] u32 (shared)
    out_val: Arc<MetalBuffer>,      // [max_head_tok] f32 (shared)
    meta: Arc<MetalBuffer>,         // [64 + 64 * 32] u32 (shared: batch slots/pos or tree depth/anc)
    keep: Arc<MetalBuffer>,         // [GLM_TREE_DEPTH] u32 (shared)
    taps: Arc<MetalBuffer>,         // [max_tok][n_taps][d] f32
    rope_freq: Arc<MetalBuffer>,    // [rope_dim / 2] f32
    kv_q8: bool,
    kv_q4: bool,
    kv_q8_layer: Vec<bool>,         // [n_layers] true = INT8 KV, false = FP16/Q4 KV
    kv_q4_layer: Vec<bool>,         // [n_layers] true = Asym INT4 KV (+ FP16 sinks 0..3)
    kv_k: Vec<Arc<MetalBuffer>>,    // [n_layers] of [max_batch * kv_cap * kv_dim] f16, i8, or packed u4
    kv_v: Vec<Arc<MetalBuffer>>,    // [n_layers] of [max_batch * kv_cap * kv_dim] f16, i8, or packed u4
    kv_ks: Vec<Option<Arc<MetalBuffer>>>,   // [n_layers] f16 (INT8) or half2 (Asym INT4)
    kv_vs: Vec<Option<Arc<MetalBuffer>>>,   // [n_layers] f16 (INT8) or half2 (Asym INT4)
    kv_sink_k: Vec<Option<Arc<MetalBuffer>>>, // [n_layers] of [max_batch * 4 * kv_dim] f16 (Asym INT4 sinks 0..3)
    kv_sink_v: Vec<Option<Arc<MetalBuffer>>>, // [n_layers] of [max_batch * 4 * kv_dim] f16 (Asym INT4 sinks 0..3)
    node_k: Vec<Arc<MetalBuffer>>,  // [n_layers] of [GLM_MAX_TREE * kv_dim] f16, i8, or packed u4
    node_v: Vec<Arc<MetalBuffer>>,  // [n_layers] of [GLM_MAX_TREE * kv_dim] f16, i8, or packed u4
    node_ks: Vec<Option<Arc<MetalBuffer>>>, // [n_layers] f16 (INT8) or half2 (Asym INT4)
    node_vs: Vec<Option<Arc<MetalBuffer>>>, // [n_layers] f16 (INT8) or half2 (Asym INT4)
    kv_cap_layer: Vec<usize>,               // [n_layers] currently allocated KV slots per batch slot
    kv_max_cap_layer: Vec<usize>,           // [n_layers] max KV slots per batch slot (ring-capped on SWA)
    kv_long_cap_layer: Vec<usize>,          // [n_layers] same, with `ring_rollback` more on SWA when memory allows
    kv_slot_stride: Vec<u32>,               // [n_layers] kv_cap_layer[il] * kv_dim
    max_head_tok: usize,
    total_bytes: usize,
}

struct MetalDFlash2State {
    weights: DFlash2Weights,
    dfl_ops: GlimmerDFlash2Ops,
    n_ctx: usize,
    ctx_cap: usize,
    ctx_cap_layer: Vec<usize>,
    ctx_max_cap_layer: Vec<usize>,
    ctx_long_cap_layer: Vec<usize>, // like `kv_long_cap_layer`
    /// Lowest position the SWA rings still hold, like `MetalGlimmerEngine::kv_low`.
    ctx_low: usize,
    ctx_kv_q8: bool,
    // Context KV cache [n_layers] of [ctx_cap_layer[il] * kv_dim] f16 (or i8 when ctx_kv_q8)
    ctx_k: Vec<Arc<MetalBuffer>>,
    ctx_v: Vec<Arc<MetalBuffer>>,
    ctx_ks: Vec<Option<Arc<MetalBuffer>>>, // [n_layers] of [ctx_cap_layer[il] * n_kv_heads] f16
    ctx_vs: Vec<Option<Arc<MetalBuffer>>>, // [n_layers] of [ctx_cap_layer[il] * n_kv_heads] f16
    // Working buffers (aliased into TargetScratch whenever lifetimes are disjoint & large enough)
    rope_freq: Arc<MetalBuffer>,
    tap_gather: BufferView,         // [GLM_TREE_DEPTH][fc_in] f32 (pre-allocated gather scratch)
    xh: BufferView,                 // f16 staged activations for drafter mmh (up to 64 tokens, fc_in stride)
    fused: BufferView,              // [max_tok][d] f32
    inj_k: BufferView,              // [max_tok][kv_dim] f32
    inj_v: BufferView,              // [max_tok][kv_dim] f32
    x: BufferView,                  // [max_block][d] f32 (shared)
    h: BufferView,                  // [max_block][d] f32 (shared when disk_head)
    dyn_w: BufferView,              // [max_block][conv_proj_dim] f32
    conv_in: BufferView,            // [max_block][d] f32
    q: BufferView,                  // [max_block][q_dim] f32
    k: BufferView,                  // [max_block][kv_dim] f32
    v: BufferView,                  // [max_block][kv_dim] f32
    attn_part: BufferView,          // [max_block][n_heads][splits][hd+2] f32
    attn_out: BufferView,           // [max_block][q_dim] f32
    y_o: BufferView,                // [max_block][d] f32
    ff_gate: BufferView,            // [max_block][ff] f32 (also reused in-place as ff_mid)
    ff_up: BufferView,              // [max_block][ff] f32
    hidden: BufferView,             // [max_block][d] f32 (shared when disk_head)
    logits: Arc<MetalBuffer>,       // [1 or (max_block - 1)][vocab] f32
    cand_ids: Arc<MetalBuffer>,     // [max_block - 1][1024] u32 (aliased to scratch.cand_ids when it fits)
    cand_logits: Arc<MetalBuffer>,  // [max_block - 1][1024] f32 (aliased to scratch.cand_logits when it fits)
    part_tok: BufferView,           // [max_block - 1][TOPK_TGS][top_k] u32
    part_val: BufferView,           // [max_block - 1][TOPK_TGS][top_k] f32
    out_cand: Arc<MetalBuffer>,     // [max_block - 1][top_k] u32 (shared)
    out_unary: Arc<MetalBuffer>,    // [max_block - 1][top_k] f32 (shared)
    sel_gate: Arc<MetalBuffer>,     // [max_block - 1][rank] f32 (shared)
    _scratch_backing: Vec<Arc<MetalBuffer>>, // fallback buffers only when TargetScratch is smaller
    mask_embd: Vec<f32>,            // cached dequantized mask token embedding [d]
    selector_prev_cache: RefCell<DiskHeadRowCache>, // 4096-row clock cache for selector_prev
    selector_next_cache: RefCell<DiskHeadRowCache>, // 4096-row clock cache for selector_next
    total_bytes: usize,
}

impl MetalDFlash2State {
    /// Bytes per context position of one layer: K, V and their INT8 scales.
    fn ctx_row_bytes(&self) -> usize {
        let cfg = self.weights.config();
        match self.ctx_kv_q8 {
            true => 2 * cfg.kv_dim() + 4 * cfg.n_kv_heads,
            false => 4 * cfg.kv_dim(),
        }
    }
}

/// Rows of the K and V buffers of one layer.
struct ContextLayer {
    /// Keeps a sliding window, so `rows` may be fewer than the positions.
    is_ring: bool,
    rows: usize,
    /// Most rows without and with `ring_rollback`.
    normal: usize,
    long: usize,
    row_bytes: usize,
}

/// Rows of a buffer of `rows` that has to hold `need`, at most `max`. It doubles up to one `window`
/// and then grows by a quarter of it, so that a long chat only takes the memory it needs.
fn grown_rows(rows: usize, need: usize, max: usize, window: usize) -> usize {
    if need <= rows || rows >= max {
        return rows;
    }
    let step = (window / 4).max(16);
    let next = if rows < window { rows * 2 } else { need.next_multiple_of(step) };
    next.max(need.min(max)).min(max)
}

/// Lets tests run out of memory while the context buffers are resized. The allocations and the copy of a
/// layer are counted right before it is resized, so a layer that fails here is left as it was.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct ResizeFaults {
    /// Bytes all context buffers together may take, old and new ones at the same time.
    pub budget: usize,
    /// The allocations and copies that fail, counted from 0 in `steps`.
    pub fail: std::ops::Range<usize>,
    pub steps: usize,
    /// Most bytes the context buffers took at the same time during a resize.
    pub peak: usize,
}

impl Default for ResizeFaults {
    fn default() -> Self {
        Self { budget: usize::MAX, fail: 0..0, steps: 0, peak: 0 }
    }
}

impl ResizeFaults {
    /// Counts one allocation or copy with `live` bytes in use after it.
    fn step(&mut self, live: usize) -> Result<()> {
        let n = self.steps;
        self.steps += 1;
        if self.fail.contains(&n) || live > self.budget {
            return Err(EngineError::InvalidArgument(format!("simulated failure of step {n} at {live} bytes")));
        }
        self.peak = self.peak.max(live);
        Ok(())
    }
}

/// Memory warnings of this process, see `signal_memory_warning`.
static MEMORY_WARNINGS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Makes every engine give back its longer rings before its next pass, also in the middle of a prompt or
/// reply. Any thread may call this at any time. `handle_memory_warning` frees the rest once an engine is idle.
pub fn signal_memory_warning() {
    MEMORY_WARNINGS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Memory that must stay free after the SWA rings are made longer.
const LONG_RING_RESERVE_BYTES: usize = 256 << 20;

/// Memory for KV entries, private to the GPU unless the CPU has to reach it.
fn alloc_kv(device: &MetalDevice, shared: bool, bytes: usize, label: &str) -> Result<Arc<MetalBuffer>> {
    Ok(if shared { device.alloc_shared(bytes, Some(label))? } else { device.alloc_private(bytes, Some(label))? })
}

/// Moves the positions `keep` of a ring of `old_cap` rows into new buffers of `new_cap` rows. `bufs`
/// are the buffers of one layer with their bytes per row; they only change when everything worked.
/// Returns the bytes before and after.
fn resize_ring(
    device: &MetalDevice,
    shared: bool,
    label: &str,
    bufs: Vec<(&mut Arc<MetalBuffer>, usize)>,
    old_cap: usize,
    new_cap: usize,
    keep: std::ops::Range<usize>,
) -> Result<(usize, usize)> {
    let mut fresh = Vec::with_capacity(bufs.len());
    for (_, row) in &bufs {
        fresh.push(alloc_kv(device, shared, (new_cap * row).next_multiple_of(16), label)?);
    }
    let mut copies = Vec::new();
    for ((old, row), new) in bufs.iter().zip(&fresh) {
        for (src, dst, n) in ring_runs(old_cap, new_cap, keep.clone()) {
            copies.push((old.as_ref(), src * row, new.as_ref(), dst * row, n * row));
        }
    }
    device.copy_regions(&copies)?;
    let bytes = (bufs.iter().map(|(b, _)| b.len()).sum(), fresh.iter().map(|b| b.len()).sum());
    for ((old, _), new) in bufs.into_iter().zip(fresh) {
        *old = new;
    }
    Ok(bytes)
}

/// `(old_row, new_row, rows)` runs that are contiguous in both rings.
fn ring_runs(old_cap: usize, new_cap: usize, keep: std::ops::Range<usize>) -> Vec<(usize, usize, usize)> {
    let mut runs = Vec::new();
    let mut p = keep.start;
    while p < keep.end {
        let n = (keep.end - p).min(old_cap - p % old_cap).min(new_cap - p % new_cap);
        runs.push((p % old_cap, p % new_cap, n));
        p += n;
    }
    runs
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HeadMode {
    None,
    Last,
    All,
}

pub struct MetalGlimmerEngine {
    weights: GlimmerWeights,
    q4q: Qwen4QuantKernels,
    /// The checked neural accelerator kernels, which [`MetalGlimmerEngine::set_nax`] puts in `q4q`.
    nax: Option<Arc<NaxQuant>>,
    /// Why there are none, else empty.
    nax_off: String,
    /// Ms their check took, and ms of that after the weights were loaded.
    nax_check_ms: (f64, f64),
    ink2q: Inkling2QuantKernels,
    exl3: Exl3Kernels,
    exl3_nax: Option<Arc<Exl3Nax>>,
    ops: GlimmerOps,
    scratch: TargetScratch,
    loop_scratch: Option<LoopScratch>,
    loop_tier_override: LoopTierOverride,
    loop_effort: LoopEffortMode,
    loop_tier_counts: [std::cell::Cell<u32>; 4],
    record_loop_gates: bool,
    last_loop_gate0_logits: RefCell<Vec<f32>>,
    last_loop_gate1_logits: RefCell<Vec<Vec<f32>>>,
    drafter: Option<MetalDFlash2State>,
    tap_layers: Vec<usize>,
    opts: GlimmerMetalOptions,
    max_batch: usize,
    slot_seq_len: Vec<usize>,
    history: Vec<u32>,
    tree_pending_n: usize,
    /// Lowest slot 0 position whose entry is still intact in every SWA ring. A pass overwrites the
    /// entry `cap` positions back even when its tokens are rejected, cancelled or rolled back later.
    kv_low: usize,
    /// Set by a memory warning or a failed allocation: no longer rings until a new chat.
    memory_low: bool,
    /// `MEMORY_WARNINGS` that were handled.
    warnings_seen: usize,
    /// Length of the prompt of the last `reuse_prefix`. The next one takes back what follows it.
    turn_start: usize,
    /// Why the rings are not longer, for `ring_report`.
    ring_limit: Option<String>,
    /// Turns of this chat that had to be read again from the start because of the rings.
    rereads: usize,
    #[doc(hidden)]
    pub resize_faults: ResizeFaults,
    tree_parents: Vec<u8>,
    tree_depth: Vec<u8>,
    mat_mode: String,
    mma_nsg: u32,
    thermal_tree_cap: usize,
    /// Lock-free thermal state (`0=Nominal, 1=Fair, 2=Serious, 3=Critical`) readable mid-reply
    /// at chunk & speculative boundaries without waiting behind `&mut self`!
    thermal_level: Arc<AtomicU32>,
    /// Shared-Prefix `B=3` prompt length (`>0` lets slots `1..max_batch` read prompt `0..len`
    /// zero-copy from slot 0 and store only their generated suffix!).
    shared_prefix_len: usize,
    /// See `set_active`.
    active: bool,
    /// See `take_verify_median_ms`.
    verify_ms: Vec<f64>,
    kernel_profile: String,
    /// Measured warm FFN probe times at T=16 and T=32 (ms) and drafter probe time (ms) for
    /// dynamic `TreeLatencyCurve` calibration (auto-unlocks T=32 trees when single-weight-read
    /// `M=32` NAX is active).
    t16_ffn_ms: Option<f64>,
    t32_ffn_ms: Option<f64>,
    dfl_probe_ms: Option<f64>,
    cancel_flag: Option<Arc<std::sync::atomic::AtomicBool>>,
    diag_draft_head_secs: std::cell::Cell<f64>,
    diag_target_head_secs: std::cell::Cell<f64>,
    diag_head_misses: std::cell::Cell<usize>,
    diag_sel_misses: std::cell::Cell<usize>,
    diag_target_split_steps: std::cell::Cell<usize>,
    diag_target_res_ms: std::cell::Cell<f64>,
    diag_target_io_ms: std::cell::Cell<f64>,
    diag: diag::Diag,
}

/// Result of `MetalGlimmerEngine::autotune_small_batch_kernel`.
#[derive(Clone, Debug)]
pub struct KernelChoice {
    mat_mode: String,
    mma_nsg: u32,
    profile: String,
    /// The neural accelerator kernels, with the decision for short windows.
    nax: Option<Arc<NaxQuant>>,
    exl3_nax: Option<Arc<Exl3Nax>>,
    nax_off: String,
    nax_check_ms: (f64, f64),
    load_ffn: Option<(CommandTiming, CommandTiming)>,
    t16_ffn_ms: Option<f64>,
    t32_ffn_ms: Option<f64>,
    dfl_probe_ms: Option<f64>,
}

/// Passes counted by `take_verify_median_ms`: the usual size on a phone, early in a chat.
const VERIFY_TOKENS: usize = 8;
const VERIFY_MAX_CONTEXT: usize = 1024;

/// A failed iOS load must not leave a worker arming the crash marker
/// during the next load, warm-up or memory trial.
struct NaxCheck<T>(Option<std::thread::JoinHandle<T>>);

impl<T> Drop for NaxCheck<T> {
    fn drop(&mut self) {
        #[cfg(any(target_os = "ios", test))]
        if let Some(worker) = self.0.take() {
            let _ = worker.join();
        }
    }
}

enum GlimmerTargetSource {
    Gguf(Arc<GgufFile>),
    Exl3(Arc<Exl3Checkpoint>),
}

impl MetalGlimmerEngine {
    pub fn load(
        device: MetalDevice,
        gguf: Arc<GgufFile>,
        opts: GlimmerMetalOptions,
        tap_layers: &[usize],
    ) -> Result<Self> {
        Self::load_inner(device, GlimmerTargetSource::Gguf(gguf), None, opts, tap_layers, 1)
    }

    pub fn load_with_drafter(
        device: MetalDevice,
        gguf: Arc<GgufFile>,
        drafter_gguf: Arc<GgufFile>,
        opts: GlimmerMetalOptions,
    ) -> Result<Self> {
        let dcfg = DFlash2Config::from_gguf(&drafter_gguf)?;
        let taps = dcfg.target_layers.clone();
        Self::load_inner(device, GlimmerTargetSource::Gguf(gguf), Some(drafter_gguf), opts, &taps, 1)
    }

    pub fn load_batch(
        device: MetalDevice,
        gguf: Arc<GgufFile>,
        opts: GlimmerMetalOptions,
        max_batch: usize,
    ) -> Result<Self> {
        if max_batch == 0 || max_batch > GLM_MAX_BATCH {
            return Err(EngineError::InvalidArgument(format!(
                "glimmer metal max_batch {max_batch} outside 1..={GLM_MAX_BATCH}"
            )));
        }
        Self::load_inner(device, GlimmerTargetSource::Gguf(gguf), None, opts, &[], max_batch)
    }

    pub fn load_exl3(
        device: MetalDevice,
        ckpt: Arc<Exl3Checkpoint>,
        opts: GlimmerMetalOptions,
        tap_layers: &[usize],
    ) -> Result<Self> {
        Self::load_inner(device, GlimmerTargetSource::Exl3(ckpt), None, opts, tap_layers, 1)
    }

    pub fn load_exl3_with_drafter(
        device: MetalDevice,
        ckpt: Arc<Exl3Checkpoint>,
        drafter_gguf: Arc<GgufFile>,
        opts: GlimmerMetalOptions,
    ) -> Result<Self> {
        let dcfg = DFlash2Config::from_gguf(&drafter_gguf)?;
        let taps = dcfg.target_layers.clone();
        Self::load_inner(device, GlimmerTargetSource::Exl3(ckpt), Some(drafter_gguf), opts, &taps, 1)
    }

    pub fn load_exl3_batch(
        device: MetalDevice,
        ckpt: Arc<Exl3Checkpoint>,
        opts: GlimmerMetalOptions,
        max_batch: usize,
    ) -> Result<Self> {
        if max_batch == 0 || max_batch > GLM_MAX_BATCH {
            return Err(EngineError::InvalidArgument(format!(
                "glimmer metal max_batch {max_batch} outside 1..={GLM_MAX_BATCH}"
            )));
        }
        Self::load_inner(device, GlimmerTargetSource::Exl3(ckpt), None, opts, &[], max_batch)
    }

    fn load_inner(
        device: MetalDevice,
        target: GlimmerTargetSource,
        drafter_gguf: Option<Arc<GgufFile>>,
        mut opts: GlimmerMetalOptions,
        tap_layers: &[usize],
        max_batch: usize,
    ) -> Result<Self> {
        // Load/compile Metal shader libraries and initialize quant lookup grids BEFORE mapping
        // multi-GB weight files, so any on-device Metal compiler fallback runs with full memory
        // headroom and errors return cleanly instead of panicking.
        let pipelines = Arc::new(PipelineCache::new(device.clone()));
        let mut q4q = Qwen4QuantKernels::try_new(pipelines.clone())?;
        let ink2q = Inkling2QuantKernels::new(pipelines.clone())?;
        let mut exl3 = Exl3Kernels::new(pipelines.clone());
        let ops = GlimmerOps::new(pipelines.clone());
        let is_exl3_target = matches!(target, GlimmerTargetSource::Exl3(_));
        // Checks the neural accelerator kernels while the weights load. The first launch after an
        // install or OS update also compiles their pipelines, which takes a few seconds.
        let mut nax_check = NaxCheck((opts.nax != GlimmerNax::Off && opts.kernels.is_none()).then(|| {
            let gguf_opt = match &target {
                GlimmerTargetSource::Gguf(g) => Some(g.clone()),
                GlimmerTargetSource::Exl3(_) => None,
            };
            let dgguf = drafter_gguf.clone();
            let (cache, tile_only) = (pipelines.clone(), opts.nax == GlimmerNax::TileOnly);
            std::thread::spawn(move || {
                let t0 = Instant::now();
                let files: Vec<&GgufFile> = gguf_opt.iter().chain(&dgguf).map(|g| &**g).collect();
                let q4_nax = if !files.is_empty() {
                    let mut nax = NaxQuant::new(cache.clone(), tile_only)?;
                    nax.check_weights(&guess_mat_types(&files));
                    Some(nax)
                } else {
                    None
                };
                let exl3_nax = if is_exl3_target {
                    Exl3Nax::detect(cache, tile_only).ok().map(Arc::new)
                } else {
                    None
                };
                Ok::<_, String>((q4_nax, exl3_nax, t0.elapsed().as_secs_f64() * 1e3))
            })
        }));

        let target_cfg_pre = match &target {
            GlimmerTargetSource::Gguf(g) => GlimmerConfig::from_gguf(g).ok(),
            GlimmerTargetSource::Exl3(c) => glimmer_config_from_exl3(c).ok(),
        };

        // For EXL3 checkpoints (`lm_head` is only ~320 MiB and GPU-resident), disk head refine is never needed.
        if is_exl3_target {
            opts.head_disk_refine = false;
        }

        // For small GGUF models (`< 4 GiB`, e.g. Qwen3-1.7B/4B or small untied models), auto-disable
        // `head_disk_refine` when the full resident working set has plenty of GPU headroom and
        // `LOOPY_GLIMMER_HEAD_DISK_REFINE` was not explicitly set.
        if let GlimmerTargetSource::Gguf(ref gguf) = target {
            if opts.head_disk_refine
                && opts.resident_layers_override.is_none()
                && std::env::var("LOOPY_GLIMMER_HEAD_DISK_REFINE").is_err()
            {
                let full_target = GlimmerWeights::estimate_all_resident_gpu_bytes(gguf, false);
                let full_dfl = drafter_gguf
                    .as_deref()
                    .map_or(0, DFlash2Weights::estimate_gpu_bytes);
                let scratch_kv_est =
                    estimate_engine_scratch_kv_bytes(gguf, drafter_gguf.as_deref(), &opts);
                if should_auto_disable_head_disk_refine(
                    full_target.saturating_add(full_dfl),
                    scratch_kv_est,
                    gpu_limit(&device),
                ) {
                    opts.head_disk_refine = false;
                }
            }
        }

        // Decide whether DFlash-2 should stream its heavy layer bodies + `fc` (~490-614 MiB saved)
        // so all 52 target layers stay permanently resident inside the GPU working set.
        let mut dfl_load_opts = DFlash2WeightLoadOptions::default();
        let mut target_res_override = opts.resident_layers_override;
        let mut target_max_res = opts.max_resident_bytes;
        let dfl_reserve = if let Some(ref dg) = drafter_gguf {
            let full_dfl = DFlash2Weights::estimate_gpu_bytes(dg);
            let target_all = match &target {
                GlimmerTargetSource::Gguf(gguf) => {
                    GlimmerWeights::estimate_all_resident_gpu_bytes(gguf, opts.head_disk_refine)
                }
                GlimmerTargetSource::Exl3(ckpt) => {
                    GlimmerWeights::estimate_all_resident_exl3_gpu_bytes(ckpt)
                }
            };
            let ws = gpu_limit(&device);
            let explicit_stream = opts.stream_drafter == Some(true) || opts.drafter_resident_layers.is_some();
            let wants_all_target = target_res_override.is_none()
                || target_cfg_pre
                    .as_ref()
                    .is_some_and(|c| target_res_override.unwrap() >= c.n_layers);
            let limit_active = cfg!(target_os = "ios")
                || std::env::var("LOOPY_GPU_LIMIT_MB").ok().and_then(|v| v.trim().parse::<usize>().ok()).is_some_and(|mb| mb > 0);
            let auto_budget = if opts.stream_drafter.is_none() && wants_all_target {
                target_max_res.or(if limit_active && ws > 0 { Some(ws) } else { None })
            } else {
                None
            };
            let dfl_2 = DFlash2Weights::estimate_streamed_gpu_bytes(dg, true, 2);
            let dfl_1 = DFlash2Weights::estimate_streamed_gpu_bytes(dg, true, 1);
            // Account for actual target+drafter scratch + full-context KV bytes (plus 64 MiB
            // runtime slack) so existing legacy `Q4qIlv4` packs (~8.03 GiB in 2-slot) auto-select
            // 1-slot (~7.91 GiB <= 8.00 GiB) while zero-pad `Q4qIlv4Pair` packs (~7.84 GiB) keep
            // 2-slot double-buffered streaming cleanly under the 8.00 GiB working set.
            let scratch_kv_est = target_cfg_pre
                .as_ref()
                .map_or(64 << 20, |c| estimate_engine_scratch_kv_bytes_cfg(c, Some(dg), &opts));
            let runtime_slack = if target_all > (1 << 30) { 64 << 20 } else { 0 };
            let overhead_2slot = scratch_kv_est.saturating_add(runtime_slack);
            if explicit_stream {
                let slots = if opts.drafter_stream_slots != 0 {
                    opts.drafter_stream_slots.clamp(1, 2)
                } else if ws > 0
                    && target_all + dfl_2 + overhead_2slot > ws
                    && target_all + dfl_1 <= ws
                {
                    1
                } else {
                    2
                };
                dfl_load_opts = DFlash2WeightLoadOptions {
                    resident_layers: Some(opts.drafter_resident_layers.unwrap_or(0)),
                    stream_fc: true,
                    stream_slots: slots,
                };
                let est = if slots == 1 { dfl_1 } else { dfl_2 };
                est.saturating_add(96 << 20)
            } else if let Some(budget) = auto_budget {
                // If all target layers + full drafter exceed budget, but all target layers +
                // streamed drafter fit, stream the minimum number of drafter layers needed
                // (maximizing resident drafter layers + resident `fc` inside `budget`) instead of
                // evicting 8 target layers or dropping straight from 5/5 to 0/5!
                if target_all > 0
                    && target_all + full_dfl + scratch_kv_est.max(96 << 20) > budget
                    && target_all + dfl_1 <= budget
                {
                    let n_dfl_layers = DFlash2Config::from_gguf(dg).map_or(0, |c| c.n_layers);
                    let mut chosen: Option<(usize, bool, usize, usize)> = None;
                    // Try keeping as many drafter layers (and `fc`) resident as fit cleanly under
                    // `budget` (preferring 2-slot double-buffered streaming when it fits).
                    'search: for n_res_dfl in (0..n_dfl_layers).rev() {
                        for stream_fc in [false, true] {
                            let slot_candidates: &[usize] = if opts.drafter_stream_slots != 0 {
                                &[opts.drafter_stream_slots.clamp(1, 2)]
                            } else {
                                &[2, 1]
                            };
                            for &slots in slot_candidates {
                                let est = DFlash2Weights::estimate_partial_gpu_bytes(
                                    dg, n_res_dfl, stream_fc, slots,
                                );
                                let need = target_all
                                    .saturating_add(est)
                                    .saturating_add(if slots >= 2 { overhead_2slot } else { scratch_kv_est });
                                if need <= budget {
                                    chosen = Some((n_res_dfl, stream_fc, slots, est));
                                    break 'search;
                                }
                            }
                        }
                    }
                    let (n_res_dfl, stream_fc, slots, est) = chosen.unwrap_or_else(|| {
                        let slots = if opts.drafter_stream_slots != 0 {
                            opts.drafter_stream_slots.clamp(1, 2)
                        } else if target_all + dfl_2 + overhead_2slot <= budget {
                            2
                        } else {
                            1
                        };
                        let est = if slots == 1 { dfl_1 } else { dfl_2 };
                        (0, true, slots, est)
                    });
                    dfl_load_opts = DFlash2WeightLoadOptions {
                        resident_layers: Some(n_res_dfl),
                        stream_fc,
                        stream_slots: slots,
                    };
                    // Keep all target layers resident (we just freed GPU RAM from the drafter).
                    if target_max_res.is_some() {
                        target_max_res = Some(target_all.max(budget));
                    } else if let Some(ref tcfg) = target_cfg_pre {
                        target_res_override = Some(tcfg.n_layers);
                    }
                    est.saturating_add(64 << 20)
                } else {
                    full_dfl.saturating_add(256 << 20)
                }
            } else {
                full_dfl.saturating_add(256 << 20)
            }
        } else {
            0
        };
        let weight_opts = GlimmerWeightLoadOptions {
            head_disk_refine: opts.head_disk_refine,
            max_resident_bytes: target_max_res,
            resident_layers_override: target_res_override,
            residency_reserve_bytes: dfl_reserve,
            residency: opts.residency,
        };
        let weights = match target {
            GlimmerTargetSource::Gguf(gguf) => {
                GlimmerWeights::load_from_gguf_file_with_options(device.clone(), gguf, weight_opts)?
            }
            GlimmerTargetSource::Exl3(ckpt) => {
                GlimmerWeights::load_from_exl3_with_options(device.clone(), ckpt, weight_opts)?
            }
        };
        // When layers are streamed from NVMe on desktop Macs, widen DFlash-2 verify trees (T up to
        // 32) by default so each NVMe streaming pass amortizes across maximum accepted tokens.
        // On iOS, default `tree_nodes` is settled after `nax_check` joins below (15 when `q4q_nax_reg`
        // is active, 7 otherwise).
        let tree_nodes_is_default = std::env::var("LOOPY_GLIMMER_TREE").is_err()
            && opts.tree_nodes == GlimmerMetalOptions::default().tree_nodes;
        if !cfg!(target_os = "ios") && weights.has_streamed_layers() && tree_nodes_is_default {
            opts.tree_nodes = (GLM_MAX_TREE - 1).min(31);
        }
        let cfg = weights.config().clone();
        // Memory-diet default: cap prefill chunk at 64 on iOS or when memory-saving modes are
        // active (unless LOOPY_GLIMMER_MAX_TOK was explicitly set). 64 tokens is one full `q4q_mmh`
        // tile (keeping full prefill speed) while cutting TargetScratch by ~35 MiB vs 128 (~385 MiB vs 512).
        if std::env::var("LOOPY_GLIMMER_MAX_TOK").is_err()
            && opts.max_tok == 512
            && (cfg!(target_os = "ios")
                || weights.output_disk_backed
                || weights.has_streamed_layers()
                || opts.kv_q8)
        {
            opts.max_tok = 64;
        }
        opts.max_tok = opts.max_tok.clamp(1, GLM_MAX_TOK);

        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let ff = cfg.ff_dim;
        let vocab = cfg.vocab_size;
        let mt = opts.max_tok;
        let n_taps = tap_layers.len();
        let max_head_tok = GLM_MAX_TREE.max(max_batch).max(GLM_MAX_BLOCK);

        let total_bytes = std::cell::Cell::new(0usize);
        let alloc_priv = |elems: usize, elem_bytes: usize, label: &str| -> Result<Arc<MetalBuffer>> {
            let bytes = (elems.max(1) * elem_bytes).next_multiple_of(16);
            total_bytes.set(total_bytes.get() + bytes);
            Ok(device.alloc_private(bytes, Some(label))?)
        };
        let kv_buf = |elems: usize, elem_bytes: usize, label: &str| -> Result<Arc<MetalBuffer>> {
            let bytes = (elems.max(1) * elem_bytes).next_multiple_of(16);
            total_bytes.set(total_bytes.get() + bytes);
            alloc_kv(&device, opts.shared_kv, bytes, label)
        };
        let alloc_shared = |elems: usize, elem_bytes: usize, label: &str| -> Result<Arc<MetalBuffer>> {
            let bytes = (elems.max(1) * elem_bytes).next_multiple_of(16);
            total_bytes.set(total_bytes.get() + bytes);
            Ok(device.alloc_shared_zeroed(bytes, Some(label))?)
        };

        let use_2stage = weights.output_1b.is_some();
        let disk_head = weights.output_disk_backed;

        let x = alloc_shared(mt * d, 4, "glm_x")?;
        let h = if disk_head {
            alloc_shared(mt * d, 4, "glm_h")?
        } else {
            alloc_priv(mt * d, 4, "glm_h")?
        };
        let q = alloc_priv(mt * q_dim, 4, "glm_q")?;
        let k = alloc_priv(mt * kv_dim, 4, "glm_k")?;
        let v = alloc_priv(mt * kv_dim, 4, "glm_v")?;
        let gate = if cfg.has_attn_gate {
            alloc_priv(mt * q_dim, 4, "glm_gate")?
        } else {
            alloc_priv(4, 4, "glm_gate_unused")?
        };
        let attn_out = alloc_priv(mt * q_dim, 4, "glm_attn_out")?;
        // Attention partials index by `p.n_splits` (not `MAX_SPLITS`), and `choose_splits_gqa`
        // shrinks `n_splits` as `n_tok` grows. Size the shared pool to the exact worst-case of
        // `attn_part` vs `2 * ff_bytes` (saving ~6.5 MiB on Glimmer 30B with mt=64).
        let max_tok_splits = (1..=mt as u32)
            .flat_map(|nt| {
                [0u32, 1u32, 2u32].into_iter().map(move |mode| {
                    nt * GlimmerOps::choose_splits_gqa(
                        opts.ctx_len.max(1) as u32,
                        nt,
                        cfg.n_heads as u32,
                        cfg.n_kv_heads as u32,
                        cfg.head_dim as u32,
                        mode,
                    )
                })
            })
            .max()
            .unwrap_or(1) as usize;
        let attn_part_bytes =
            (max_tok_splits * cfg.n_heads * (cfg.head_dim + 2) * 4).next_multiple_of(256);
        let ff_bytes = (mt * ff * 4).next_multiple_of(256);
        let shared_pool_bytes = attn_part_bytes.max(2 * ff_bytes);
        let attn_part = alloc_priv(shared_pool_bytes / 4, 4, "glm_attn_part")?;
        let y_o = alloc_priv(mt * d, 4, "glm_y_o")?;
        // Attention (`attn_part`) and FFN (`ff_gate`, `ff_up`, `ff_mid`) have strictly disjoint
        // lifetimes separated by a buffer barrier, and `glm_swiglu` writes elementwise so `ff_mid`
        // can safely alias `ff_gate` in-place.
        let _ff_backing = Vec::new();
        let ff_gate = sub_view(&attn_part, 0, ff_bytes);
        let ff_up = sub_view(&attn_part, ff_bytes, ff_bytes);
        let ff_mid = ff_gate.clone();
        let xh_stride = d.max(q_dim).max(ff) as u32;
        let xh = alloc_priv(Qwen4QuantKernels::mmh_halves(xh_stride, mt as u32), 2, "glm_xh")?;
        let exl3_x_rot_bytes = if weights.is_exl3() {
            Exl3Kernels::x_rot_scratch_bytes(xh_stride.next_multiple_of(256), mt.max(max_head_tok) as u32)
        } else {
            16
        };
        let exl3_x_rot = alloc_priv(exl3_x_rot_bytes, 1, "glm_exl3_xrot")?;
        let exl3_argmax_bytes = if let Some(ref meta) = weights.output.exl3 {
            Exl3Kernels::lm_head_argmax_scratch_bytes(meta.padded_rows, max_head_tok as u32)
        } else {
            16
        };
        let exl3_head_argmax = alloc_priv(exl3_argmax_bytes, 1, "glm_exl3_argmax")?;
        let exl3_shortlist_bytes = if weights.output.is_exl3() {
            Exl3Kernels::shortlist_filter_scratch_bytes(max_head_tok as u32, 256)
        } else {
            16
        };
        let exl3_shortlist_scratch = alloc_priv(exl3_shortlist_bytes, 1, "glm_exl3_shortlist")?;
        let logits_elems = if use_2stage && !weights.output.is_exl3() {
            4
        } else {
            max_head_tok * vocab
        };
        let logits = alloc_shared(logits_elems, 4, "glm_logits")?;
        let cand_ids = if disk_head {
            alloc_shared(max_head_tok * 1024, 4, "glm_cand_ids")?
        } else {
            alloc_priv(max_head_tok * 1024, 4, "glm_cand_ids")?
        };
        let cand_logits = if disk_head {
            alloc_shared(max_head_tok * 1024, 4, "glm_cand_logits")?
        } else {
            alloc_priv(max_head_tok * 1024, 4, "glm_cand_logits")?
        };
        let head_row_bytes = weights.output.ggml_type.row_byte_size(d as u64).unwrap_or(0);
        let head_cache_cap = if disk_head && head_row_bytes > 0 {
            std::env::var("LOOPY_GLIMMER_HEAD_CACHE_ROWS")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(if cfg!(target_os = "ios") { 8192 } else { 16384 })
        } else {
            0
        };
        let head_row_cache = RefCell::new(DiskHeadRowCache::new(head_row_bytes, head_cache_cap));
        let embd_row_bytes = weights.embd_backing().row_bytes();
        let embd_cache_cap = if embd_row_bytes > 0 {
            if cfg!(target_os = "ios") { 2048 } else { 4096 }
        } else {
            0
        };
        let embd_row_cache = RefCell::new(DiskHeadRowCache::new(embd_row_bytes, embd_cache_cap));
        let part_elems = if use_2stage && !weights.output.is_exl3() {
            4
        } else {
            max_head_tok * (GLM_METAL_ARGMAX_TGS as usize)
        };
        let part_tok = alloc_priv(part_elems, 4, "glm_ptok")?;
        let part_val = alloc_priv(part_elems, 4, "glm_pval")?;
        let out_tok = alloc_shared(max_head_tok, 4, "glm_otok")?;
        let out_val = alloc_shared(max_head_tok, 4, "glm_oval")?;
        let meta = alloc_shared(64 + 64 * GLM_METAL_TREE_DEPTH, 4, "glm_meta")?;
        let keep = alloc_shared(GLM_METAL_TREE_DEPTH, 4, "glm_keep")?;
        let taps = if n_taps > 0 {
            alloc_priv(mt * n_taps * d, 4, "glm_taps")?
        } else {
            alloc_priv(4, 4, "glm_taps_empty")?
        };
        let rope_freq = make_rope_freqs(&device, cfg.rope_theta, cfg.rope_dim, "glm_rope_freq")?;

        let kv_q4 = opts.kv_q4;
        let kv_q8 = opts.kv_q8 && !kv_q4;
        let kv_q4_layer: Vec<bool> = vec![kv_q4; cfg.n_layers];
        let kv_q8_layer: Vec<bool> = (0..cfg.n_layers)
            .map(|il| kv_q8 && (!opts.kv_q8_hybrid || cfg.layer_is_swa[il]))
            .collect();
        // SWA layers only attend to `sliding_window` recent tokens; cap their ring-buffer KV
        // capacity to `sliding_window + max(GLM_MAX_TREE, max_tok)` so a single prefill/verify
        // dispatch can never wrap onto itself and overwrite an in-flight slot.
        let swa_ring_cap = if cfg.sliding_window > 0 {
            (cfg.sliding_window + GLM_MAX_TREE.max(mt)).min(opts.ctx_len)
        } else {
            opts.ctx_len
        };
        let kv_max_cap_layer: Vec<usize> = (0..cfg.n_layers)
            .map(|il| if cfg.layer_is_swa[il] { swa_ring_cap } else { opts.ctx_len })
            .collect();
        let kv_long_cap_layer: Vec<usize> = (0..cfg.n_layers)
            .map(|il| match cfg.layer_is_swa[il] && cfg.sliding_window > 0 && max_batch == 1 {
                true => (swa_ring_cap + opts.ring_rollback).min(opts.ctx_len),
                false => kv_max_cap_layer[il],
            })
            .collect();
        // Single-stream lazy KV growth: start at 512 tokens (~26 MiB total target+drafter KV vs
        // ~134 MiB eager at ctx=4096) and double on demand via a single GPU blit copy before any
        // layer wraps. Opt out with `LOOPY_GLIMMER_KV_EAGER=1` or override initial cap via
        // `LOOPY_GLIMMER_KV_INIT`.
        let kv_eager = max_batch > 1
            || std::env::var("LOOPY_GLIMMER_KV_EAGER")
                .is_ok_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "on"));
        let kv_init_cap = std::env::var("LOOPY_GLIMMER_KV_INIT")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(512)
            .max(1);
        let kv_cap_layer: Vec<usize> = kv_max_cap_layer
            .iter()
            .map(|&max_c| if kv_eager { max_c } else { max_c.min(kv_init_cap) })
            .collect();
        let kv_slot_stride: Vec<u32> = kv_cap_layer.iter().map(|&c| (c * kv_dim) as u32).collect();
        let node_layer_elems = if max_batch == 1 { GLM_MAX_TREE * kv_dim } else { 1 };
        let node_scale_elems = if max_batch == 1 { GLM_MAX_TREE * cfg.n_kv_heads } else { 1 };
        let mut kv_k = Vec::with_capacity(cfg.n_layers);
        let mut kv_v = Vec::with_capacity(cfg.n_layers);
        let mut kv_ks = Vec::with_capacity(cfg.n_layers);
        let mut kv_vs = Vec::with_capacity(cfg.n_layers);
        let mut kv_sink_k = Vec::with_capacity(cfg.n_layers);
        let mut kv_sink_v = Vec::with_capacity(cfg.n_layers);
        let mut node_k = Vec::with_capacity(cfg.n_layers);
        let mut node_v = Vec::with_capacity(cfg.n_layers);
        let mut node_ks = Vec::with_capacity(cfg.n_layers);
        let mut node_vs = Vec::with_capacity(cfg.n_layers);
        #[allow(clippy::needless_range_loop)]
        for il in 0..cfg.n_layers {
            let cap = kv_cap_layer[il];
            let kv_scale_elems = max_batch * cap * cfg.n_kv_heads;
            if kv_q4_layer[il] {
                // Hybrid K-Q8 / V-Q4 (per-32-dim group) + exact FP16 sinks 0..3.
                let k_layer_bytes = max_batch * cap * kv_dim;
                let v_layer_bytes = max_batch * cap * (kv_dim / 2);
                let node_k_bytes = if max_batch == 1 { GLM_MAX_TREE * kv_dim } else { 1 };
                let node_v_bytes = if max_batch == 1 { GLM_MAX_TREE * (kv_dim / 2) } else { 1 };
                let n_kv_groups = kv_dim / GLM_KV_Q4_GROUP;
                let kv_q4_scale_elems = max_batch * cap * n_kv_groups;
                let node_q4_scale_elems = if max_batch == 1 { GLM_MAX_TREE * n_kv_groups } else { 1 };
                let sink_elems = max_batch * (GLM_KV_Q4_SINKS as usize) * kv_dim;
                kv_k.push(kv_buf(k_layer_bytes, 1, &format!("glm_kv_k_q4_{il}"))?);
                kv_v.push(kv_buf(v_layer_bytes, 1, &format!("glm_kv_v_q4_{il}"))?);
                node_k.push(alloc_priv(node_k_bytes, 1, &format!("glm_node_k_q4_{il}"))?);
                node_v.push(alloc_priv(node_v_bytes, 1, &format!("glm_node_v_q4_{il}"))?);
                kv_ks.push(Some(kv_buf(kv_q4_scale_elems, 2, &format!("glm_kv_ks_q4_{il}"))?));
                kv_vs.push(Some(kv_buf(kv_q4_scale_elems, 4, &format!("glm_kv_vs_q4_{il}"))?));
                kv_sink_k.push(Some(kv_buf(sink_elems, 2, &format!("glm_kv_sink_k_{il}"))?));
                kv_sink_v.push(Some(kv_buf(sink_elems, 2, &format!("glm_kv_sink_v_{il}"))?));
                node_ks.push(Some(alloc_priv(node_q4_scale_elems, 2, &format!("glm_node_ks_q4_{il}"))?));
                node_vs.push(Some(alloc_priv(node_q4_scale_elems, 4, &format!("glm_node_vs_q4_{il}"))?));
            } else {
                let eb = if kv_q8_layer[il] { 1 } else { 2 };
                let kv_layer_elems = max_batch * cap * kv_dim;
                kv_k.push(kv_buf(kv_layer_elems, eb, &format!("glm_kv_k_{il}"))?);
                kv_v.push(kv_buf(kv_layer_elems, eb, &format!("glm_kv_v_{il}"))?);
                node_k.push(alloc_priv(node_layer_elems, eb, &format!("glm_node_k_{il}"))?);
                node_v.push(alloc_priv(node_layer_elems, eb, &format!("glm_node_v_{il}"))?);
                kv_sink_k.push(None);
                kv_sink_v.push(None);
                if kv_q8_layer[il] {
                    kv_ks.push(Some(kv_buf(kv_scale_elems, 2, &format!("glm_kv_ks_{il}"))?));
                    kv_vs.push(Some(kv_buf(kv_scale_elems, 2, &format!("glm_kv_vs_{il}"))?));
                    node_ks.push(Some(alloc_priv(node_scale_elems, 2, &format!("glm_node_ks_{il}"))?));
                    node_vs.push(Some(alloc_priv(node_scale_elems, 2, &format!("glm_node_vs_{il}"))?));
                } else {
                    kv_ks.push(None);
                    kv_vs.push(None);
                    node_ks.push(None);
                    node_vs.push(None);
                }
            }
        }

        let scratch = TargetScratch {
            x,
            h,
            q,
            k,
            v,
            gate,
            attn_out,
            attn_part,
            y_o,
            ff_gate,
            ff_up,
            ff_mid,
            _ff_backing,
            xh,
            exl3_x_rot,
            exl3_head_argmax,
            exl3_shortlist_scratch,
            logits,
            cand_ids,
            cand_logits,
            head_row_cache,
            embd_row_cache,
            part_tok,
            part_val,
            out_tok,
            out_val,
            meta,
            keep,
            taps,
            rope_freq,
            kv_q8,
            kv_q4,
            kv_q8_layer,
            kv_q4_layer,
            kv_k,
            kv_v,
            kv_ks,
            kv_vs,
            kv_sink_k,
            kv_sink_v,
            node_k,
            node_v,
            node_ks,
            node_vs,
            kv_cap_layer,
            kv_max_cap_layer,
            kv_long_cap_layer,
            kv_slot_stride,
            max_head_tok,
            total_bytes: total_bytes.get(),
        };

        let drafter = match drafter_gguf {
            Some(dg) => {
                let head_extra = weights.head_1b_buffers();
                let dweights = DFlash2Weights::load_from_gguf_file_with_options(
                    device.clone(),
                    dg,
                    vocab,
                    &head_extra,
                    dfl_load_opts,
                )?;
                let dcfg = dweights.config().clone();
                if dcfg.hidden_size != cfg.hidden_size {
                    return Err(EngineError::InvalidArgument(format!(
                        "dflash hidden_size {} != target {}",
                        dcfg.hidden_size, cfg.hidden_size
                    )));
                }
                let d_bytes = std::cell::Cell::new(0usize);
                let da_priv = |elems: usize, eb: usize, label: &str| -> Result<Arc<MetalBuffer>> {
                    let bytes = (elems.max(1) * eb).next_multiple_of(16);
                    d_bytes.set(d_bytes.get() + bytes);
                    Ok(device.alloc_private(bytes, Some(label))?)
                };
                let da_kv = |elems: usize, eb: usize, label: &str| -> Result<Arc<MetalBuffer>> {
                    let bytes = (elems.max(1) * eb).next_multiple_of(16);
                    d_bytes.set(d_bytes.get() + bytes);
                    alloc_kv(&device, opts.shared_kv, bytes, label)
                };
                let da_shared = |elems: usize, eb: usize, label: &str| -> Result<Arc<MetalBuffer>> {
                    let bytes = (elems.max(1) * eb).next_multiple_of(16);
                    d_bytes.set(d_bytes.get() + bytes);
                    Ok(device.alloc_shared_zeroed(bytes, Some(label))?)
                };

                let nb = dcfg.block_size;
                let n_slots = nb - 1;
                let top_k = dcfg.selector_top_k;
                let dk_dim = dcfg.kv_dim();
                let dq_dim = dcfg.q_dim();
                let ctx_cap = opts.ctx_len + nb;
                let dfl_kv_q8 = match std::env::var("LOOPY_GLIMMER_DFL_KV_Q8")
                    .ok()
                    .as_deref()
                    .map(str::trim)
                {
                    Some("1" | "true" | "TRUE" | "on") => true,
                    Some("0" | "false" | "FALSE" | "off") => false,
                    _ => opts.kv_q8,
                };
                let dfl_kv_eb = if dfl_kv_q8 { 1usize } else { 2usize };
                let mut ctx_max_cap_layer = Vec::with_capacity(dcfg.n_layers);
                let mut ctx_long_cap_layer = Vec::with_capacity(dcfg.n_layers);
                let mut ctx_cap_layer = Vec::with_capacity(dcfg.n_layers);
                let mut ctx_k = Vec::with_capacity(dcfg.n_layers);
                let mut ctx_v = Vec::with_capacity(dcfg.n_layers);
                let mut ctx_ks = Vec::with_capacity(dcfg.n_layers);
                let mut ctx_vs = Vec::with_capacity(dcfg.n_layers);
                for il in 0..dcfg.n_layers {
                    let is_swa = dcfg.layer_is_swa.get(il).copied().unwrap_or(false);
                    let swa_ring = dcfg.sliding_window + nb.max(mt);
                    let max_l = if is_swa && dcfg.sliding_window > 0 && swa_ring < ctx_cap {
                        swa_ring
                    } else {
                        ctx_cap
                    };
                    let cap_l = if kv_eager { max_l } else { max_l.min(kv_init_cap) };
                    ctx_max_cap_layer.push(max_l);
                    ctx_long_cap_layer.push(if max_batch == 1 { (max_l + opts.ring_rollback).min(ctx_cap) } else { max_l });
                    ctx_cap_layer.push(cap_l);
                    ctx_k.push(da_kv(cap_l * dk_dim, dfl_kv_eb, &format!("dfl_ctx_k_{il}"))?);
                    ctx_v.push(da_kv(cap_l * dk_dim, dfl_kv_eb, &format!("dfl_ctx_v_{il}"))?);
                    if dfl_kv_q8 {
                        ctx_ks.push(Some(da_kv(cap_l * dcfg.n_kv_heads, 2, &format!("dfl_ctx_ks_{il}"))?));
                        ctx_vs.push(Some(da_kv(cap_l * dcfg.n_kv_heads, 2, &format!("dfl_ctx_vs_{il}"))?));
                    } else {
                        ctx_ks.push(None);
                        ctx_vs.push(None);
                    }
                }

                let mut mask_embd = vec![0.0f32; d];
                weights.embd_backing().dequant_row_host(dcfg.mask_token_id as usize, &mut mask_embd)?;

                // Target and drafter never execute simultaneously (even inside the fused
                // `commit_inject_and_draft` CB, `tree_commit` -> `dfl_inject` -> `draft_lattice`
                // are strictly barrier-separated). Alias drafter working scratch into disjoint
                // slices of `TargetScratch` buffers (saving ~19.86 MiB dirty GPU RAM on 30B!),
                // falling back to dedicated allocations only when a synthetic test has smaller
                // target buffers.
                let mut _scratch_backing: Vec<Arc<MetalBuffer>> = Vec::new();
                let mut alias_view = |parent: &Arc<MetalBuffer>,
                                      cursor: &mut usize,
                                      elems: usize,
                                      eb: usize,
                                      shared: bool,
                                      label: &str|
                 -> Result<BufferView> {
                    let bytes = (elems.max(1) * eb).next_multiple_of(256);
                    let start = cursor.next_multiple_of(256);
                    if start + bytes <= parent.len() {
                        *cursor = start + bytes;
                        Ok(sub_view(parent, start, bytes))
                    } else {
                        let buf = if shared {
                            da_shared(bytes / 16, 16, label)?
                        } else {
                            da_priv(bytes / 16, 16, label)?
                        };
                        let v = full_view(&buf);
                        _scratch_backing.push(buf);
                        Ok(v)
                    }
                };

                // 1. `scratch.x` (shared, 1.62 MiB): `dfl.x` (0.41 MiB) + `dfl.hidden` (0.41 MiB).
                //    `scratch.x` is untouched during `tree_commit` & `dfl_inject`, so CPU writes to
                //    `dfl.x` before the CB remain intact until `draft_lattice` runs.
                let mut cur_x = 0usize;
                let dfl_x = alias_view(&scratch.x, &mut cur_x, nb * d, 4, true, "dfl_x")?;
                let dfl_hidden = alias_view(&scratch.x, &mut cur_x, nb * d, 4, true, "dfl_hidden")?;

                // 2. `scratch.h` (shared when disk_head, 1.62 MiB): `dfl.h` (0.41 MiB).
                let mut cur_h = 0usize;
                let dfl_h = alias_view(&scratch.h, &mut cur_h, nb * d, 4, disk_head, "dfl_h")?;

                // 3. `scratch.attn_part` (priv, 9.75 MiB): `tap_gather` (4.06 MiB) + `xh` (4.06 MiB).
                //    Both are live simultaneously during `dfl_inject` and disjoint.
                let dfl_xh_stride = dcfg.fc_in().max(dcfg.ff_dim).max(dq_dim).max(d) as u32;
                let mut cur_ap = 0usize;
                let dfl_tap_gather = alias_view(
                    &scratch.attn_part,
                    &mut cur_ap,
                    GLM_TREE_DEPTH * dcfg.fc_in(),
                    4,
                    false,
                    "dfl_tap_gather",
                )?;
                let dfl_xh = alias_view(
                    &scratch.attn_part,
                    &mut cur_ap,
                    Qwen4QuantKernels::mmh_halves(dfl_xh_stride, 64),
                    2,
                    false,
                    "dfl_xh",
                )?;

                // 4. `scratch.y_o` (priv, 1.62 MiB):
                //    Phase 1 (`dfl_inject`): `fused` (1.62 MiB).
                //    Phase 2 (`draft_lattice`, after barrier): `conv_in` + `y_o` + `dyn_w` (0.92 MiB).
                let mut cur_yo_p1 = 0usize;
                let dfl_fused = alias_view(&scratch.y_o, &mut cur_yo_p1, mt * d, 4, false, "dfl_fused")?;
                let mut cur_yo_p2 = 0usize;
                let dfl_conv_in = alias_view(&scratch.y_o, &mut cur_yo_p2, nb * d, 4, false, "dfl_conv_in")?;
                let dfl_y_o = alias_view(&scratch.y_o, &mut cur_yo_p2, nb * d, 4, false, "dfl_yo")?;
                let dfl_dyn_w = alias_view(
                    &scratch.y_o,
                    &mut cur_yo_p2,
                    nb * dcfg.conv_proj_dim(),
                    4,
                    false,
                    "dfl_dyn",
                )?;

                // 5. `scratch.q` (priv, 1.00 MiB):
                //    Phase 1 (`dfl_inject`): `inj_k` (0.25 MiB) + `inj_v` (0.25 MiB).
                //    Phase 2 (`draft_lattice`, after barrier): `q` + `k` + `v` + `attn_out` (0.62 MiB).
                let mut cur_q_p1 = 0usize;
                let dfl_inj_k = alias_view(&scratch.q, &mut cur_q_p1, mt * dk_dim, 4, false, "dfl_inj_k")?;
                let dfl_inj_v = alias_view(&scratch.q, &mut cur_q_p1, mt * dk_dim, 4, false, "dfl_inj_v")?;
                let mut cur_q_p2 = 0usize;
                let dfl_q = alias_view(&scratch.q, &mut cur_q_p2, nb * dq_dim, 4, false, "dfl_q")?;
                let dfl_k = alias_view(&scratch.q, &mut cur_q_p2, nb * dk_dim, 4, false, "dfl_k")?;
                let dfl_v = alias_view(&scratch.q, &mut cur_q_p2, nb * dk_dim, 4, false, "dfl_v")?;
                let dfl_attn_out = alias_view(&scratch.q, &mut cur_q_p2, nb * dq_dim, 4, false, "dfl_attn_out")?;

                // 6. `scratch.taps` (priv, 8.12 MiB — dead once `dfl_inject` completes):
                //    Phase 2 (`draft_lattice`): `ff_gate` (1.22 MiB) + `ff_up` (1.22 MiB) +
                //    exact `attn_part` (0.25 MiB for 32-head drafter!) + `part_tok` + `part_val`.
                let max_dfl_tok_splits = (2..=nb.max(2) as u32)
                    .map(|nt| {
                        nt * GlimmerOps::choose_splits(ctx_cap.max(1) as u32, nt, dcfg.n_heads as u32)
                            .min(DFL_METAL_MAX_SPLITS)
                    })
                    .max()
                    .unwrap_or(1) as usize;
                let mut cur_taps_p2 = 0usize;
                let dfl_ff_gate = alias_view(&scratch.taps, &mut cur_taps_p2, nb * dcfg.ff_dim, 4, false, "dfl_ff_gate")?;
                let dfl_ff_up = alias_view(&scratch.taps, &mut cur_taps_p2, nb * dcfg.ff_dim, 4, false, "dfl_ff_up")?;
                let dfl_attn_part = alias_view(
                    &scratch.taps,
                    &mut cur_taps_p2,
                    max_dfl_tok_splits * dcfg.n_heads * (dcfg.head_dim + 2),
                    4,
                    false,
                    "dfl_attn_part",
                )?;
                let dfl_part_tok = alias_view(
                    &scratch.taps,
                    &mut cur_taps_p2,
                    n_slots * (DFL_METAL_TOPK_TGS as usize) * top_k,
                    4,
                    false,
                    "dfl_ptok",
                )?;
                let dfl_part_val = alias_view(
                    &scratch.taps,
                    &mut cur_taps_p2,
                    n_slots * (DFL_METAL_TOPK_TGS as usize) * top_k,
                    4,
                    false,
                    "dfl_pval",
                )?;

                // 7. `scratch.cand_ids` / `scratch.cand_logits` (0.25 MiB each, same storage mode).
                let dfl_cand_need = (n_slots * 1024 * 4).next_multiple_of(16);
                let dfl_cand_ids = if scratch.cand_ids.len() >= dfl_cand_need {
                    scratch.cand_ids.clone()
                } else if disk_head {
                    da_shared(n_slots * 1024, 4, "dfl_cand_ids")?
                } else {
                    da_priv(n_slots * 1024, 4, "dfl_cand_ids")?
                };
                let dfl_cand_logits = if scratch.cand_logits.len() >= dfl_cand_need {
                    scratch.cand_logits.clone()
                } else if disk_head {
                    da_shared(n_slots * 1024, 4, "dfl_cand_logits")?
                } else {
                    da_priv(n_slots * 1024, 4, "dfl_cand_logits")?
                };

                let dfl_logits_elems = if use_2stage && !weights.output.is_exl3() {
                    4
                } else {
                    n_slots * vocab
                };
                let sel_prev_row_bytes = dweights
                    .selector_prev
                    .ggml_type
                    .row_byte_size(dcfg.selector_rank as u64)
                    .unwrap_or(0);
                let sel_next_row_bytes = dweights
                    .selector_next
                    .ggml_type
                    .row_byte_size(dcfg.selector_rank as u64)
                    .unwrap_or(0);
                let sel_cache_cap = std::env::var("LOOPY_GLIMMER_SEL_CACHE_ROWS")
                    .ok()
                    .and_then(|v| v.trim().parse().ok())
                    .unwrap_or(if cfg!(target_os = "ios") { 16384 } else { 32768 });
                let selector_prev_cache = RefCell::new(DiskHeadRowCache::new(
                    sel_prev_row_bytes,
                    if sel_prev_row_bytes > 0 { sel_cache_cap } else { 0 },
                ));
                let selector_next_cache = RefCell::new(DiskHeadRowCache::new(
                    sel_next_row_bytes,
                    if sel_next_row_bytes > 0 { sel_cache_cap } else { 0 },
                ));
                let dfl_state = MetalDFlash2State {
                    rope_freq: make_rope_freqs(&device, dcfg.rope_theta, dcfg.rope_dim, "dfl_rope_freq")?,
                    tap_gather: dfl_tap_gather,
                    xh: dfl_xh,
                    fused: dfl_fused,
                    inj_k: dfl_inj_k,
                    inj_v: dfl_inj_v,
                    x: dfl_x,
                    h: dfl_h,
                    dyn_w: dfl_dyn_w,
                    conv_in: dfl_conv_in,
                    q: dfl_q,
                    k: dfl_k,
                    v: dfl_v,
                    attn_part: dfl_attn_part,
                    attn_out: dfl_attn_out,
                    y_o: dfl_y_o,
                    ff_gate: dfl_ff_gate,
                    ff_up: dfl_ff_up,
                    hidden: dfl_hidden,
                    logits: da_priv(dfl_logits_elems, 4, "dfl_logits")?,
                    cand_ids: dfl_cand_ids,
                    cand_logits: dfl_cand_logits,
                    part_tok: dfl_part_tok,
                    part_val: dfl_part_val,
                    out_cand: da_shared(n_slots * top_k, 4, "dfl_cand")?,
                    out_unary: da_shared(n_slots * top_k, 4, "dfl_unary")?,
                    sel_gate: da_shared(n_slots * dcfg.selector_rank, 4, "dfl_sel_gate")?,
                    _scratch_backing,
                    ctx_kv_q8: dfl_kv_q8,
                    ctx_k,
                    ctx_v,
                    ctx_ks,
                    ctx_vs,
                    mask_embd,
                    selector_prev_cache,
                    selector_next_cache,
                    weights: dweights,
                    dfl_ops: GlimmerDFlash2Ops::new(pipelines),
                    n_ctx: 0,
                    ctx_cap,
                    ctx_cap_layer,
                    ctx_max_cap_layer,
                    ctx_long_cap_layer,
                    ctx_low: 0,
                    total_bytes: d_bytes.get(),
                };
                Some(dfl_state)
            }
            None => None,
        };

        let mat_mode = std::env::var("LOOPY_GLIMMER_METAL_MODE")
            .unwrap_or_else(|_| "auto".to_string())
            .trim()
            .to_ascii_lowercase();
        let mma_nsg = std::env::var("LOOPY_GLIMMER_METAL_NSG")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(4u32)
            .clamp(1, 8);

        let mut nax_check_ms = (0.0, 0.0);
        let t_wait = Instant::now();
        let nax_off = match nax_check.0.take().map(|t| t.join()) {
            None => "LOOPY_GLIMMER_NAX=0".to_string(),
            Some(Err(_)) => "check panicked".to_string(),
            Some(Ok(checked)) => {
                let checked = checked.and_then(|(q4_opt, exl3_opt, ms)| {
                    nax_check_ms.0 = ms;
                    if let Some(en) = exl3_opt {
                        exl3.nax = Some(en);
                    }
                    if let Some(mut nax) = q4_opt {
                        // Nothing left to do here unless the guess above missed a type.
                        nax.check_weights(&weights.layer_mat_types());
                        if let Some(d) = &drafter {
                            nax.check_weights(&d.weights.mat_types());
                        }
                        if let Ok(k) = nax.ready() {
                            q4q.nax = Some(Arc::new(k));
                        }
                    }
                    if q4q.nax.is_some() || exl3.nax.is_some() {
                        Ok(())
                    } else {
                        Err("no NAX kernels passed".to_string())
                    }
                });
                match checked {
                    Ok(()) => String::new(),
                    Err(why) => why,
                }
            }
        };
        nax_check_ms.1 = t_wait.elapsed().as_secs_f64() * 1e3;

        let loop_scratch = if let Some(sc) = weights.loop_sidecar() {
            Some(LoopScratch::alloc(&device, &cfg, sc, &scratch, opts.shared_kv, max_batch, mt)?)
        } else {
            None
        };
        let loop_tier_override = LoopTierOverride::from_env();

        let kernels = opts.kernels.clone();
        let mut engine = Self {
            weights,
            nax: q4q.nax.clone(),
            q4q,
            nax_off,
            nax_check_ms,
            ink2q,
            exl3_nax: exl3.nax.clone(),
            exl3,
            ops,
            scratch,
            loop_scratch,
            loop_tier_override,
            loop_effort: LoopEffortMode::Auto,
            loop_tier_counts: [
                std::cell::Cell::new(0),
                std::cell::Cell::new(0),
                std::cell::Cell::new(0),
                std::cell::Cell::new(0),
            ],
            record_loop_gates: false,
            last_loop_gate0_logits: RefCell::new(Vec::new()),
            last_loop_gate1_logits: RefCell::new(Vec::new()),
            drafter,
            tap_layers: tap_layers.to_vec(),
            opts,
            max_batch,
            slot_seq_len: vec![0; max_batch],
            history: Vec::new(),
            tree_pending_n: 0,
            kv_low: 0,
            memory_low: false,
            warnings_seen: MEMORY_WARNINGS.load(std::sync::atomic::Ordering::Relaxed),
            turn_start: 0,
            ring_limit: None,
            rereads: 0,
            resize_faults: ResizeFaults::default(),
            tree_parents: Vec::new(),
            tree_depth: Vec::new(),
            mat_mode,
            mma_nsg,
            thermal_tree_cap: GLM_MAX_TREE - 1,
            thermal_level: Arc::new(AtomicU32::new(0)),
            shared_prefix_len: 0,
            active: true,
            verify_ms: Vec::new(),
            kernel_profile: String::new(),
            t16_ffn_ms: None,
            t32_ffn_ms: None,
            dfl_probe_ms: None,
            cancel_flag: None,
            diag_draft_head_secs: std::cell::Cell::new(0.0),
            diag_target_head_secs: std::cell::Cell::new(0.0),
            diag_head_misses: std::cell::Cell::new(0),
            diag_sel_misses: std::cell::Cell::new(0),
            diag_target_split_steps: std::cell::Cell::new(0),
            diag_target_res_ms: std::cell::Cell::new(0.0),
            diag_target_io_ms: std::cell::Cell::new(0.0),
            diag: diag::Diag::from_env(),
        };
        if let Some(k) = kernels {
            engine.set_kernel_choice(k);
        }
        // On iOS, keep T=16 (tree_nodes=15) when `q4q_nax_reg` is active (`NAX_M=16` runs all quant
        // types in the same tile as T=8), and fall back to T=8 (tree_nodes=7) without NAX reg.
        if cfg!(target_os = "ios") && tree_nodes_is_default {
            engine.opts.tree_nodes = if engine.nax_reg_active() { 15 } else { 7 };
        }
        Ok(engine)
    }

    /// True when the Metal 4 Neural Accelerator register kernel (`q4q_nax_reg` or `exl3_nax_reg`,
    /// `NAX_M = 16`) passed its numeric & speed checks and is active for decode verification.
    #[inline]
    pub fn nax_reg_active(&self) -> bool {
        if self.weights.is_exl3() {
            self.exl3.nax.as_ref().is_some_and(|n| n.n_rates().1 > 0)
        } else {
            self.q4q.nax.as_ref().is_some_and(|n| n.n_types().1 > 0)
        }
    }

    /// Recommended speculative draft length for the current device and active kernels.
    /// On iOS with active NAX `reg` (`NAX_M = 16`), returns up to 15 (full DFlash-2 block = T=16);
    /// without NAX `reg`, caps at 7 (`T=8`) to stay on the RT=1 `q4q_mma` roofline ridge.
    #[inline]
    pub fn recommended_draft_len(&self) -> usize {
        if cfg!(target_os = "ios") && !self.nax_reg_active() {
            self.max_draft().min(7)
        } else {
            self.max_draft()
        }
    }

    /// Active verification pass size (`16` when NAX `reg` + 15-node drafting are active, else `8`)
    /// used by `measure_step`, `take_verify_median_ms`, and diagnostic trace probes.
    #[inline]
    pub(super) fn verify_tokens(&self) -> usize {
        if self.nax_reg_active()
            && self.opts.max_tok >= 16
            && self.opts.tree_nodes >= 15
            && self.max_draft() >= 15
        {
            16
        } else {
            VERIFY_TOKENS
        }
    }

    pub fn hw_io_streaming(&self) -> bool {
        self.weights.streamer().is_some_and(|s| s.has_hw_io())
            || self
                .drafter
                .as_ref()
                .and_then(|d| d.weights.streamer())
                .is_some_and(|s| s.has_hw_io())
    }

    /// Weight types on the neural accelerators, for windows from 17 and from 9 tokens, or why the
    /// engine does not use them.
    pub fn nax_status(&self) -> std::result::Result<(usize, usize), &str> {
        if self.weights.is_exl3() {
            self.exl3_nax.as_ref().map(|n| n.n_rates()).ok_or(&self.nax_off)
        } else {
            self.nax.as_ref().map(|n| n.n_types()).ok_or(&self.nax_off)
        }
    }

    /// Switches the neural accelerators off, or on again if the engine has them.
    pub fn set_nax(&mut self, on: bool) {
        self.q4q.nax = self.nax.clone().filter(|_| on);
        self.exl3.nax = self.exl3_nax.clone().filter(|_| on);
    }

    pub fn kernel_profile(&self) -> &str {
        &self.kernel_profile
    }

    pub fn set_cancel_flag(&mut self, flag: Option<Arc<std::sync::atomic::AtomicBool>>) {
        self.cancel_flag = flag;
    }

    #[inline]
    fn is_cancelled(&self) -> bool {
        self.cancel_flag
            .as_ref()
            .is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed))
            || self.diag.past_deadline()
    }

    /// True when both target and drafter GPU weight footprints fit inside `recommendedMaxWorkingSetSize`
    /// together, so both residency sets can be co-attached to every command buffer without cross-eviction.
    fn residency_sets_fit_together(&self) -> bool {
        if self.weights.layer_residency().is_some() {
            return false;
        }
        let Some(dfl) = self.drafter.as_ref() else {
            return false;
        };
        let ws = gpu_limit(self.weights.device());
        ws == 0 || (self.weights.gpu_bytes() + dfl.weights.gpu_bytes() <= ws)
    }

    fn begin_target_cmd(&self, label: &str) -> Result<CommandBatch<'_>> {
        let mut cmd = CommandBatch::begin(self.weights.device(), self.weights.residency(), Some(label))?;
        if self.residency_sets_fit_together() {
            if let Some(dfl_rs) = self.drafter.as_ref().and_then(|d| d.weights.residency()) {
                cmd.add_residency_set(dfl_rs);
            }
        }
        if self.diag.trace.is_active() {
            cmd.set_trace(&self.diag.trace);
        }
        Ok(cmd)
    }

    /// Microbenchmarks Layer 0 FFN projections at `T=8` across `mma4`, `mma2`, `mmh_small`, and
    /// `gemv_small` (plus `T=1` and 1 streamed-layer HW IO read when streaming) and selects the
    /// Microbenchmarks a heavy mid-model layer's FFN projections at `T=8` across `(nr, nsg)` MMA
    /// variants, `mmh_small`, and `gemv_small` (plus `T=1`, 1 streamed-layer HW IO read, and warm
    /// `T=8` DFlash-2) and selects the fastest kernel for this GPU unless overridden by env vars.
    pub fn autotune_small_batch_kernel(&mut self) -> Result<String> {
        if self.weights.layers.is_empty() || self.opts.max_tok < 8 {
            return Ok(String::new());
        }
        let l_idx = self.weights.layers.len() / 2;
        let lm = &self.weights.layers[l_idx];
        if !lm.ffn_gate.cols.is_multiple_of(256)
            || !lm.ffn_up.cols.is_multiple_of(256)
            || !lm.ffn_down.cols.is_multiple_of(256)
        {
            return Ok(String::new());
        }

        if self.weights.is_exl3() {
            let run_exl3 = |n_tok: u32| -> Result<CommandTiming> {
                self.ffn_probe(&self.q4q, "auto", n_tok, self.mma_nsg)
            };
            let t1_first = run_exl3(1)?;
            let mut t1_runs = [run_exl3(1)?, run_exl3(1)?, run_exl3(1)?];
            t1_runs.sort_by(|a, b| a.wall_ms.total_cmp(&b.wall_ms));
            let t1 = t1_runs[1];
            self.diag.load_ffn.set(Some((t1_first, t1)));

            let _ = run_exl3(8)?;
            let t8 = run_exl3(8)?.wall_ms;

            let mut measured_t16: Option<f64> = None;
            let mut measured_t32: Option<f64> = None;
            let mut measured_t64: Option<f64> = None;
            let run_gpu = |n_tok: u32| -> Option<f64> {
                let ct = self.ffn_probe(&self.q4q, "auto", n_tok, self.mma_nsg).ok()?;
                Some(if ct.gpu_ms > 0.01 { ct.gpu_ms } else { ct.wall_ms })
            };
            if self.opts.max_tok >= 32 {
                // Warm both T=16 and T=32, then interleave so neither gets cold-GPU bias,
                // unlocking `fast_m32` for EXL3 NAX reg!
                if run_gpu(32).is_some() && run_gpu(16).is_some() {
                    if let (Some(a16), Some(a32), Some(b16), Some(b32)) =
                        (run_gpu(16), run_gpu(32), run_gpu(16), run_gpu(32))
                    {
                        measured_t16 = Some(a16.min(b16));
                        measured_t32 = Some(a32.min(b32));
                    }
                }
            } else if self.opts.max_tok >= 16 {
                let _ = run_gpu(16);
                measured_t16 = run_gpu(16);
            }
            if self.opts.max_tok >= 64 {
                let _ = run_gpu(64);
                measured_t64 = run_gpu(64);
            }
            self.t16_ffn_ms = measured_t16;
            self.t32_ffn_ms = measured_t32;
            let nax_desc = match self.exl3.nax.as_ref().map(|n| n.n_rates()) {
                Some((t, r)) => format!("exl3_nax {t}/{r}"),
                None => format!("exl3_nax off: {:.40}", self.nax_off),
            };
            self.kernel_profile = format!(
                "EXL3(L{l_idx} FFN): T1 {:.2} ms, T8 {t8:.2} ms{}{}{} | {nax_desc}",
                t1.wall_ms,
                measured_t16.map_or_else(String::new, |v| format!(", T16 {v:.2} ms")),
                measured_t32.map_or_else(String::new, |v| format!(", T32 {v:.2} ms")),
                measured_t64.map_or_else(String::new, |v| format!(", T64 {v:.2} ms")),
            );
            return Ok(self.kernel_profile.clone());
        }

        let mut usual = self.q4q.clone();
        usual.nax = None;
        // `(first run, median of three warm runs)`
        let bench_pair = |q4q: &Qwen4QuantKernels, mode: &str, n_tok: u32, nsg: u32| -> Result<(CommandTiming, CommandTiming)> {
            let run_once = || self.ffn_probe(q4q, mode, n_tok, nsg);
            let first = run_once()?; // warm up pipeline & caches
            let mut ts = [run_once()?, run_once()?, run_once()?];
            ts.sort_by(|a, b| a.wall_ms.total_cmp(&b.wall_ms));
            Ok((first, ts[1]))
        };
        let bench = |q4q: &Qwen4QuantKernels, mode: &str, n_tok, nsg| bench_pair(q4q, mode, n_tok, nsg).map(|t| t.1.wall_ms);
        let bench_mode = |mode: &str, n_tok: u32, nsg: u32| bench(&usual, mode, n_tok, nsg);

        let t1 = bench_pair(&usual, "auto", 1, self.mma_nsg)?;
        self.diag.load_ffn.set(Some(t1));
        let t1_ms = t1.1.wall_ms;
        let m4_4 = bench_mode("auto", 8, 4)?;
        let m2_4 = bench_mode("mma2", 8, 4)?;
        let m4_2 = bench_mode("auto", 8, 2)?;
        let m2_2 = bench_mode("mma2", 8, 2)?;
        let mmh8_ms = bench_mode("mmh_small", 8, 4)?;
        let gemv8_ms = bench_mode("gemv_small", 8, 4)?;

        // If hardware streaming is active, also time one single streamed layer DMA.
        let io1_ms = if self.weights.streamer().is_some_and(|st| st.has_hw_io() && !st.layers.is_empty()) {
            let _ = self.io_probe(0);
            self.io_probe(0).ok()
        } else {
            None
        };

        let candidates = [
            ("auto", 4u32, m4_4),
            ("mma2", 4u32, m2_4),
            ("auto", 2u32, m4_2),
            ("mma2", 2u32, m2_2),
            ("mmh_small", 4u32, mmh8_ms),
            ("gemv_small", 4u32, gemv8_ms),
        ];
        let (win_mode, win_nsg, _) = candidates
            .iter()
            .copied()
            .min_by(|a, b| a.2.total_cmp(&b.2))
            .unwrap_or(("auto", 4, m4_4));

        let mode = if std::env::var("LOOPY_GLIMMER_METAL_MODE").is_err() { win_mode.to_string() } else { self.mat_mode.clone() };
        let nsg = if std::env::var("LOOPY_GLIMMER_METAL_NSG").is_err() { win_nsg } else { self.mma_nsg };
        let mut q4q = self.q4q.clone();
        let mut base_nax = self.nax.clone();
        let mut nax_off = self.nax_off.clone();
        let run_once = |q: &Qwen4QuantKernels, mode: &str, n_tok, nsg| self.ffn_probe(q, mode, n_tok, nsg).map(|t| t.wall_ms);
        let long_window = |na: &Qwen4QuantKernels, n_tok: u32| -> Result<(bool, String)> {
            let (fast, base, ms) = time_accelerator(
                false,
                || run_once(&usual, "auto", n_tok, 4),
                || run_once(na, "auto", n_tok, 4),
            )?;
            Ok((fast, format!("{base:.1} na {ms:.1}")))
        };

        // Use the winning ordinary kernel for weights that cannot use the accelerators.
        // Pick a resident layer whose FFN matrices are actually eligible for `short_windows` at T=8
        // (e.g. L0 on Ora/RCO has 1/2-bit FFN weights, whereas mid-model L26 is mixed IQ2_S + IQ3_S
        // which would bypass NAX on 2/3 of the layer and split fused gate+up).
        let na8 = match base_nax.as_ref().filter(|n| q4q.nax.is_some() && n.n_types().1 > 0) {
            Some(nax) => {
                let short_nax = Arc::new(nax.with_short_windows());
                let dummy = full_view(&self.scratch.x);
                let na8_layer = self
                    .weights
                    .layers
                    .iter()
                    .enumerate()
                    .filter(|(_, l)| {
                        l.ffn_gate.cols.is_multiple_of(256)
                            && l.ffn_up.cols.is_multiple_of(256)
                            && l.ffn_down.cols.is_multiple_of(256)
                    })
                    .max_by_key(|(idx, l)| {
                        let hits = [&l.ffn_gate, &l.ffn_up, &l.ffn_down]
                            .into_iter()
                            .filter(|m| short_nax.takes(&m.to_q4_mat(dummy.clone(), m.rows), 8))
                            .count();
                        // Prefer full 3/3 NAX coverage; break ties toward `l_idx` (and earlier layers).
                        (hits, usize::from(*idx == l_idx), usize::MAX - *idx)
                    })
                    .map(|(idx, _)| idx)
                    .unwrap_or(l_idx);
                let mut q = q4q.clone();
                q.nax = Some(short_nax);
                let (on, _, ms) = time_accelerator(
                    true,
                    || self.ffn_probe_layer(na8_layer, &usual, &mode, 8, nsg).map(|t| t.wall_ms),
                    || self.ffn_probe_layer(na8_layer, &q, &mode, 8, nsg).map(|t| t.wall_ms),
                )?;
                q4q.nax = if on { q.nax } else { base_nax.clone() };
                Some((on, ms))
            }
            None => None,
        };
        // Longer windows on the usual kernels (m4, mmh) and on the neural accelerators (na). A kernel
        // that is right but slow on this GPU goes the way of one that failed its check.
        let mut long_str = String::new();
        let mut measured_t16: Option<f64> = None;
        let mut measured_t32: Option<f64> = None;
        if self.opts.max_tok >= 16 {
            long_str += " | T16 m4 ";
            match q4q.nax.clone().filter(|n| n.n_types().1 > 0) {
                Some(nax) => {
                    let (fast, base, ms) = time_accelerator(
                        false,
                        || run_once(&usual, "auto", 16, 4),
                        || run_once(&q4q, "auto", 16, 4),
                    )?;
                    long_str += &format!("{base:.1} na {ms:.1}");
                    if !fast {
                        long_str += " slow";
                        base_nax = Some(Arc::new(nax.without_reg()));
                        q4q.nax = base_nax.clone();
                        measured_t16 = Some(base);
                    } else {
                        measured_t16 = Some(ms);
                    }
                }
                None => {
                    let ms = bench_mode("auto", 16, 4)?;
                    measured_t16 = Some(ms);
                    long_str += &format!("{ms:.1}");
                }
            }
        }
        if self.opts.max_tok >= 32 && q4q.nax.is_some() {
            let run_gpu = |n_tok: u32| -> Option<f64> {
                let ct = self.ffn_probe(&q4q, "auto", n_tok, 4).ok()?;
                Some(if ct.gpu_ms > 0.01 { ct.gpu_ms } else { ct.wall_ms })
            };
            if run_gpu(32).is_some() && run_gpu(16).is_some() {
                if let (Some(a16), Some(a32), Some(b16), Some(b32)) =
                    (run_gpu(16), run_gpu(32), run_gpu(16), run_gpu(32))
                {
                    measured_t16 = Some(a16.min(b16));
                    let ms32 = a32.min(b32);
                    measured_t32 = Some(ms32);
                    long_str += &format!(", T32 na {ms32:.1}");
                }
            }
        }
        if self.opts.max_tok >= 64 {
            long_str += ", T64 mmh ";
            if q4q.nax.is_some() {
                let (fast, times) = long_window(&q4q, 64)?;
                long_str += &times;
                if !fast {
                    nax_off = "slow or failing in the speed check".into();
                    base_nax = None;
                    q4q.nax = None;
                }
            } else {
                long_str += &format!("{:.1}", bench_mode("auto", 64, 4)?);
            }
        }
        let nax = q4q.nax.as_ref().map(|n| n.n_types());
        if let Some((on, ms)) = na8 {
            // A slower T16 or T64 path can also remove the short-window kernel.
            let used = on && nax.is_some_and(|(_, reg)| reg > 0);
            long_str.insert_str(0, &format!(" | T8 na {ms:.1}{}", if used { " used" } else { "" }));
        }
        long_str += &match nax {
            Some((tile, reg)) => format!(", na types {tile}/{reg}"),
            None => format!(", na off: {:.40}", nax_off),
        };
        self.mat_mode = mode;
        self.mma_nsg = nsg;
        self.q4q = q4q;
        self.nax = base_nax;
        self.nax_off = nax_off;
        self.t16_ffn_ms = measured_t16;
        self.t32_ffn_ms = measured_t32;
        // If T=16 speed check disabled `q4q_nax_reg` on iOS, step default tree_nodes back down to 7.
        if cfg!(target_os = "ios")
            && std::env::var("LOOPY_GLIMMER_TREE").is_err()
            && !self.nax_reg_active()
            && self.opts.tree_nodes == 15
        {
            self.opts.tree_nodes = 7;
        }
        // Also measure one warm T=8 drafter pass with the winning kernel + pack status.
        let mut measured_dfl: Option<f64> = None;
        let dfl_str = if let Some(dfl) = self.drafter.as_ref() {
            let dpack = if dfl.weights.packed_weights() { "y" } else { "n" };
            let nb = dfl.weights.config().block_size.min(8);
            let run_dfl = || -> Result<f64> {
                let t0 = Instant::now();
                let cmd = self.begin_drafter_cmd("glm_dfl_probe")?;
                let cmd = self.encode_draft_lattice(cmd, nb, 0, 0, false)?;
                cmd.commit_and_wait()?;
                if let Some(st) = self.drafter.as_ref().and_then(|d| d.weights.streamer()) {
                    st.mark_gpu_idle();
                }
                Ok(t0.elapsed().as_secs_f64() * 1e3)
            };
            let _ = run_dfl();
            let dms = match (run_dfl(), run_dfl()) {
                (Ok(a), Ok(b)) => Some(a.min(b)),
                (Ok(a), Err(_)) | (Err(_), Ok(a)) => Some(a),
                _ => None,
            };
            measured_dfl = dms;
            let dstr = if dfl.weights.n_streamed_layers() > 0 {
                format!(", dstream {}L", dfl.weights.n_streamed_layers())
            } else {
                String::new()
            };
            match dms {
                Some(ms) => format!(", dfl8 {ms:.1} ms, dpack {dpack}{dstr}"),
                None => format!(", dpack {dpack}{dstr}"),
            }
        } else {
            String::new()
        };
        self.dfl_probe_ms = measured_dfl;
        let io_str = match io1_ms {
            Some(ms) => format!(", io1 {ms:.1} ms"),
            None => String::new(),
        };
        self.kernel_profile = format!(
            "T8(L{l_idx} FFN): m4/4 {m4_4:.1}, m2/4 {m2_4:.1}, m4/2 {m4_2:.1}, m2/2 {m2_2:.1}, mmh8 {mmh8_ms:.1}, g8 {gemv8_ms:.1} (T1 {t1_ms:.1} ms{io_str}{dfl_str}) -> {}/{}{long_str}",
            self.mat_mode, self.mma_nsg
        );
        Ok(self.kernel_profile.clone())
    }

    pub fn config(&self) -> &GlimmerConfig {
        self.weights.config()
    }

    pub fn drafter_config(&self) -> Option<&DFlash2Config> {
        self.drafter.as_ref().map(|d| d.weights.config())
    }

    pub fn options(&self) -> &GlimmerMetalOptions {
        &self.opts
    }

    pub fn max_batch(&self) -> usize {
        self.max_batch
    }

    pub fn set_mat_mode(&mut self, mode: &str) {
        self.mat_mode = mode.trim().to_ascii_lowercase();
    }

    pub fn max_draft(&self) -> usize {
        self.drafter
            .as_ref()
            .map_or(0, |d| d.weights.config().block_size.saturating_sub(1))
    }

    pub fn device_bytes(&self) -> Result<u64> {
        Ok((self.weights.gpu_bytes()
            + self.scratch.total_bytes
            + self.loop_scratch.as_ref().map_or(0, |l| l.total_bytes)
            + self.drafter
                .as_ref()
                .map_or(0, |d| d.weights.gpu_bytes() + d.total_bytes)) as u64)
    }

    /// Whether the target weights came from a matching `.lpack` (interleaved, faster kernels).
    pub fn packed_weights(&self) -> bool {
        self.weights.pack().is_some()
    }

    pub fn n_resident_layers(&self) -> usize {
        self.weights.n_resident_layers()
    }

    pub fn n_streamed_layers(&self) -> usize {
        self.weights.n_streamed_layers()
    }

    #[doc(hidden)]
    pub fn stream_test_faults(&self) -> Option<&crate::glimmer_weights::StreamTestFaults> {
        self.weights.streamer().map(|st| &st.test_faults)
    }

    pub fn drafter_resident_layers(&self) -> usize {
        self.drafter
            .as_ref()
            .map_or(0, |d| d.weights.n_resident_layers())
    }

    pub fn drafter_streamed_layers(&self) -> usize {
        self.drafter
            .as_ref()
            .map_or(0, |d| d.weights.n_streamed_layers())
    }

    pub fn kv_q8_enabled(&self) -> bool {
        self.scratch.kv_q8
    }

    pub fn kv_q4_enabled(&self) -> bool {
        self.scratch.kv_q4
    }

    pub fn head_disk_refine_enabled(&self) -> bool {
        self.weights.output_disk_backed
    }

    /// Responds to iOS `didReceiveMemoryWarning`: clears temporary CPU caches (e.g. disk-head,
    /// token embedding, and drafter selector row caches) back to minimal footprint while
    /// preserving active KV history. Longer rings go back to their normal size.
    pub fn handle_memory_warning(&mut self) {
        self.hold_rings_back("memory warning".into());
        self.scratch.head_row_cache.borrow_mut().clear();
        self.scratch.embd_row_cache.borrow_mut().clear();
        if let Some(dfl) = self.drafter.as_ref() {
            dfl.selector_prev_cache.borrow_mut().clear();
            dfl.selector_next_cache.borrow_mut().clear();
        }
        self.set_active(false);
    }

    /// `false` lets the system unwire the weights while the engine is idle (app in the background, memory
    /// warning), `true` asks for them again. The GPU works either way. The first pass after a pause takes a
    /// few hundred ms longer.
    pub fn set_active(&mut self, active: bool) {
        if active == self.active {
            return;
        }
        self.active = active;
        let sets = [self.weights.residency(), self.drafter.as_ref().and_then(|d| d.weights.residency())];
        for s in sets.into_iter().flatten() {
            if active { s.request_residency() } else { s.end_residency() }
        }
        if let Some(lr) = self.weights.layer_residency() {
            if active { lr.request() } else { lr.end() }
        }
    }

    /// Whether loading with all layers in RAM could work here at all.
    pub fn all_layers_worth_trying(&self) -> bool {
        let dfl = self.drafter.as_ref().map_or(0, |d| {
            let full = d.weights.gpu_bytes();
            let streamed = DFlash2Weights::estimate_streamed_gpu_bytes(d.weights.gguf(), true, 1);
            full.min(streamed)
        });
        worth_trying(self.weights.all_layers_bytes() + dfl, gpu_limit(self.weights.device()))
    }

    /// Times one draft and 8-token verify pass, and a single-token pass, on the current context, which stays as it is.
    /// Steps are given as mean and median, because a setup that does not fit shows up as single very slow passes.
    pub fn measure_step(&mut self) -> Result<StepTime> {
        // The test report is about replies.
        let diag_on = std::mem::replace(&mut self.diag.on, false);
        let res = self.measure_step_inner();
        self.diag.on = diag_on;
        res
    }

    fn measure_step_inner(&mut self) -> Result<StepTime> {
        const WARM_UP: usize = 2;
        const STEPS: usize = 8;
        let anchor = *self
            .history
            .last()
            .ok_or_else(|| EngineError::InvalidArgument("measure_step needs a context".into()))?;
        let vt = self.verify_tokens().min(self.opts.max_tok).min(self.scratch.max_head_tok);
        let parents: Vec<u8> = (0..vt).map(|i| i.saturating_sub(1) as u8).collect();
        let draft_k = vt.saturating_sub(1);
        let mut steps = Vec::with_capacity(STEPS);
        for i in 0..WARM_UP + STEPS {
            if i == WARM_UP {
                self.verify_ms.clear();
            }
            let start = Instant::now();
            let mut toks = vec![anchor];
            if self.max_draft() > 0 && draft_k > 0 {
                toks.extend(self.draft(anchor, self.max_draft().min(draft_k), 0.0)?);
            }
            toks.resize(vt, anchor);
            self.forward_tree(&toks, &parents)?;
            if i >= WARM_UP {
                steps.push(start.elapsed().as_secs_f64() * 1e3);
            }
        }
        let target = self.take_verify_median_ms();
        const SINGLE: usize = 8;
        self.forward_tree(&[anchor], &[0])?;
        let start = Instant::now();
        for _ in 0..SINGLE {
            self.forward_tree(&[anchor], &[0])?;
        }
        let plain = start.elapsed().as_secs_f64() * 1e3 / SINGLE as f64;
        self.tree_pending_n = 0;
        let mut time = StepTime::new(steps, 0.0, plain);
        time.target = target.unwrap_or(time.step);
        Ok(time)
    }

    /// Median ms of the 8-token target passes since the last call or the start of the last reply, `None`
    /// when there were too few. Passes on a long context take longer by themselves and are left out.
    pub fn take_verify_median_ms(&mut self) -> Option<f64> {
        let mut ms = std::mem::take(&mut self.verify_ms);
        ms.sort_by(f64::total_cmp);
        (ms.len() >= 8).then(|| ms[ms.len() / 2])
    }

    /// The kernels `autotune_small_batch_kernel` picked, for `GlimmerMetalOptions::kernels` of a second engine.
    pub fn kernel_choice(&self) -> KernelChoice {
        KernelChoice {
            mat_mode: self.mat_mode.clone(),
            mma_nsg: self.mma_nsg,
            profile: self.kernel_profile.clone(),
            nax: self.q4q.nax.clone(),
            exl3_nax: self.exl3.nax.clone(),
            nax_off: self.nax_off.clone(),
            nax_check_ms: self.nax_check_ms,
            load_ffn: self.diag.load_ffn.get(),
            t16_ffn_ms: self.t16_ffn_ms,
            t32_ffn_ms: self.t32_ffn_ms,
            dfl_probe_ms: self.dfl_probe_ms,
        }
    }

    fn set_kernel_choice(&mut self, k: KernelChoice) {
        self.mat_mode = k.mat_mode;
        self.mma_nsg = k.mma_nsg;
        self.kernel_profile = k.profile;
        self.nax = k.nax.clone();
        self.q4q.nax = k.nax;
        self.exl3_nax = k.exl3_nax.clone();
        self.exl3.nax = k.exl3_nax;
        self.nax_off = k.nax_off;
        self.nax_check_ms = k.nax_check_ms;
        self.diag.load_ffn.set(k.load_ffn);
        self.t16_ffn_ms = k.t16_ffn_ms;
        self.t32_ffn_ms = k.t32_ffn_ms;
        self.dfl_probe_ms = k.dfl_probe_ms;
    }

    /// Lightweight one-shot warm interleaved T=16 vs T=32 FFN probe (GPU ms only, after prefill
    /// so GPU clocks and weights are warm) when `autotune_small_batch_kernel` was not called.
    fn ensure_t32_calibrated(&mut self) {
        if self.t32_ffn_ms.is_some()
            || !self.nax_reg_active()
            || self.opts.max_tok < 32
            || self.weights.layers.len() < 16
        {
            return;
        }
        let l_idx = self.weights.layers.len() / 2;
        let lm = &self.weights.layers[l_idx];
        if !lm.ffn_gate.cols.is_multiple_of(256)
            || !lm.ffn_up.cols.is_multiple_of(256)
            || !lm.ffn_down.cols.is_multiple_of(256)
        {
            return;
        }
        let run_gpu = |n_tok: u32| -> Option<f64> {
            let ct = self.ffn_probe(&self.q4q, &self.mat_mode, n_tok, self.mma_nsg).ok()?;
            Some(if ct.gpu_ms > 0.01 { ct.gpu_ms } else { ct.wall_ms })
        };
        // Warm both sizes first, then interleave 16/32/16/32 so neither size gets a cold-GPU bias.
        if run_gpu(32).is_none() || run_gpu(16).is_none() {
            return;
        }
        let (Some(a16), Some(a32), Some(b16), Some(b32)) =
            (run_gpu(16), run_gpu(32), run_gpu(16), run_gpu(32))
        else {
            return;
        };
        if self.t16_ffn_ms.is_none() {
            self.t16_ffn_ms = Some(a16.min(b16));
        }
        self.t32_ffn_ms = Some(a32.min(b32));
    }

    /// Shrinks the longer rings and keeps them short until `allow_long_rings`. Unlike the rest of
    /// `handle_memory_warning` this may run between two passes of a reply.
    fn hold_rings_back(&mut self, why: String) {
        self.warnings_seen = MEMORY_WARNINGS.load(std::sync::atomic::Ordering::Relaxed);
        self.memory_low = true;
        self.ring_limit = Some(why);
        if let Err(e) = self.shrink_long_rings() {
            // The larger rings stay valid, so the context is still usable.
            eprintln!("[loopy] could not shrink the KV rings: {e}");
        }
    }

    fn allow_long_rings(&mut self) {
        self.memory_low = false;
        self.ring_limit = None;
        self.rereads = 0;
        // They stay valid when this fails.
        let _ = self.shrink_long_rings();
    }

    /// How much a long chat can take back without being read again, and why it is not more.
    pub fn ring_report(&self) -> String {
        let rings = self.context_layers().into_iter().filter(|l| l.is_ring);
        let long = rings.map(|l| l.long).min().unwrap_or(self.opts.ctx_len);
        let mut out = format!("last {} tokens, up to {long}", self.ring_capacity());
        if let Some(why) = &self.ring_limit {
            out += &format!(", held back ({why})");
        }
        if self.rereads > 0 {
            out += &format!(", turns read again: {}", self.rereads);
        }
        out
    }

    /// Returns a lock-free shared `Arc<AtomicU32>` thermal-level handle that UI / FFI threads
    /// can update mid-reply (`0=Nominal, 1=Fair, 2=Serious, 3=Critical`) without waiting behind
    /// `&mut self` or a serial inference queue!
    pub fn thermal_level_handle(&self) -> Arc<AtomicU32> {
        Arc::clone(&self.thermal_level)
    }

    /// Updates thermal state atomically (`&self`, lock-free) so active replies react at the next
    /// chunk / speculative step boundary (~20 ms).
    pub fn set_thermal_level_atomic(&self, level: u32) {
        self.thermal_level.store(level, AtomicOrdering::Release);
    }

    /// Current lock-free thermal level (`0..=3`).
    #[inline]
    pub fn thermal_level(&self) -> u32 {
        self.thermal_level.load(AtomicOrdering::Acquire)
    }

    /// Current 3-axis thermal governor policy derived lock-free from `thermal_level`.
    #[inline]
    pub fn thermal_governor_policy(&self) -> ThermalGovernorPolicy {
        thermal_governor_policy(self.thermal_level())
    }

    /// Decides whether the EXL3 LM head should run the 2-stage coarse 1-bit `top_m=64` shortlist.
    /// On Qwen3, auto-H1B is disabled by default (only enabled when `LOOPY_GLIMMER_HEAD_2STAGE=1`
    /// is explicitly set); on Muse-Glimmer (non-Qwen3), preserves auto-H1B for plain `hn < 8`.
    #[inline]
    pub(crate) fn exl3_use_h1b_shortlist(
        is_qwen3: bool,
        force_full_logits: bool,
        hn: usize,
        has_drafter: bool,
        env_val: Option<&str>,
    ) -> bool {
        if force_full_logits || hn >= 8 {
            return false;
        }
        let h1b_forced = matches!(env_val.map(str::trim), Some("1" | "true" | "on"));
        if is_qwen3 {
            h1b_forced
        } else {
            !has_drafter || h1b_forced
        }
    }

    /// Live speculative tree-node cap respecting BOTH `set_thermal_level` and lock-free
    /// mid-reply `set_thermal_level_atomic` escalations.
    #[inline]
    pub fn effective_thermal_tree_cap(&self) -> usize {
        let level = self.thermal_level();
        if level >= 2 {
            thermal_tree_nodes(
                cfg!(target_os = "ios"),
                self.weights.has_streamed_layers(),
                self.nax_reg_active(),
                level,
            )
            .min(self.thermal_tree_cap)
        } else {
            self.thermal_tree_cap
        }
    }

    /// Configures Shared-Prefix `B=3` prompt length (`>0` enables zero-copy slot-0 prompt reads
    /// for slots `1..max_batch` on Asymmetric INT4 KV layers).
    pub fn set_shared_prefix_len(&mut self, len: usize) {
        self.shared_prefix_len = len;
    }

    /// Active Shared-Prefix `B=3` prompt length (`0` = disabled).
    #[inline]
    pub fn shared_prefix_len(&self) -> usize {
        self.shared_prefix_len
    }

    /// Adjusts speculative draft width for iOS `ProcessInfo.thermalState`:
    /// - `0` (nominal) / `1` (fair): restore full tree width (15 on iOS with NAX `reg`, 7 otherwise)
    /// - `2` (serious): cap tree nodes at 15 (NAX `reg` on iOS), 8 (non-iOS), or 7 (iOS non-NAX)
    /// - `3` (critical): cap tree nodes at 7 (NAX `reg` on iOS) or 4
    pub fn set_thermal_level(&mut self, level: u32) {
        self.thermal_level.store(level, AtomicOrdering::Release);
        let nodes = thermal_tree_nodes(
            cfg!(target_os = "ios"),
            self.weights.has_streamed_layers(),
            self.nax_reg_active(),
            level,
        );
        self.opts.tree_nodes = nodes;
        self.thermal_tree_cap = if level >= 2 { nodes } else { GLM_MAX_TREE - 1 };
    }

    /// Runs a window of tokens on slot 0 and keeps the full logits buffer valid for `last_logits`.
    pub fn score_window(&mut self, tokens: &[u32]) -> Result<Vec<u32>> {
        let vocab = self.weights.config().vocab_size;
        let need_bytes = (tokens.len() * vocab * 4).next_multiple_of(16);
        if self.scratch.logits.len() < need_bytes {
            self.scratch.logits = self
                .weights
                .device()
                .alloc_shared_zeroed(need_bytes, Some("glm_logits_full"))?;
        }
        let need_part = (tokens.len() * (GLM_METAL_ARGMAX_TGS as usize) * 4).next_multiple_of(16);
        if self.scratch.part_tok.len() < need_part {
            self.scratch.part_tok = self
                .weights
                .device()
                .alloc_private(need_part, Some("glm_ptok_full"))?;
            self.scratch.part_val = self
                .weights
                .device()
                .alloc_private(need_part, Some("glm_pval_full"))?;
        }
        let max_k = (self.slot_seq_len[0] + tokens.len()) as u32;
        self.ensure_kv_capacity(self.slot_seq_len[0] + tokens.len())?;
        self.note_target_write(self.slot_seq_len[0] + tokens.len());
        let capture_taps = !self.tap_layers.is_empty();
        let (ot, _) =
            self.run_target_pass_inner(tokens, 0, 0, HeadMode::All, max_k, capture_taps, true, false)?;
        self.slot_seq_len[0] += tokens.len();
        self.history.extend_from_slice(tokens);
        self.tree_pending_n = 0;
        Ok(ot)
    }

    /// Returns the logits of token `idx` from the most recent `HeadMode::All` / `Last` pass,
    /// with `logit_scale` and `final_logit_softcap` applied.
    pub fn last_logits(&self, idx: usize) -> Result<Vec<f32>> {
        let vocab = self.weights.config().vocab_size;
        if idx >= self.scratch.max_head_tok {
            return Err(EngineError::InvalidArgument(format!(
                "last_logits idx {idx} >= max_head_tok {}",
                self.scratch.max_head_tok
            )));
        }
        // Safety: command buffer has completed via commit_and_wait.
        let all = unsafe { self.scratch.logits.as_slice::<f32>() };
        let mut out = all[idx * vocab..(idx + 1) * vocab].to_vec();
        let scale = self.weights.config().logit_scale;
        let cap = self.weights.config().final_logit_softcap;
        for v in &mut out {
            if scale != 0.0 {
                *v *= scale;
            }
            if cap > 0.0 {
                *v = cap * (*v / cap).tanh();
            }
        }
        Ok(out)
    }

    /// Reuses any matching committed prefix of `prompt` in slot 0, truncating the tail.
    pub fn reuse_prefix(&mut self, prompt: &[u32]) -> Result<usize> {
        let max_keep = prompt.len().saturating_sub(1).min(self.history.len());
        let mut common = 0usize;
        while common < max_keep && self.history[common] == prompt[common] {
            common += 1;
        }
        // If a ring no longer holds all that the next token attends to, rebuild cleanly.
        if common > 0 && !self.rings_hold(common) {
            common = 0;
            self.rereads += 1;
        }
        if common == 0 {
            self.reset_all_slots();
        } else {
            self.truncate(common)?;
        }
        self.turn_start = prompt.len();
        // Only a new chat is this short. The chat that got the warning must not grow again.
        if prompt.len() <= self.weights.config().sliding_window / 4 {
            self.allow_long_rings();
        }
        Ok(common)
    }

    pub fn seq_len(&self) -> usize {
        self.slot_seq_len[0]
    }

    pub fn seq_len_slot(&self, slot: usize) -> usize {
        self.slot_seq_len.get(slot).copied().unwrap_or(0)
    }

    pub fn token_history(&self) -> &[u32] {
        &self.history
    }

    /// Forgets the chat and its memory warning, and gives back the longer rings.
    pub fn reset(&mut self) -> Result<()> {
        if let Some(st) = self.drafter.as_ref().and_then(|d| d.weights.streamer()) {
            st.drain_pending_io();
            st.mark_gpu_idle();
        }
        self.reset_all_slots();
        self.allow_long_rings();
        Ok(())
    }

    pub fn reset_slot(&mut self, slot: usize) -> Result<()> {
        if slot >= self.max_batch {
            return Err(EngineError::InvalidArgument(format!(
                "slot {slot} >= max_batch {}",
                self.max_batch
            )));
        }
        self.slot_seq_len[slot] = 0;
        if slot == 0 {
            self.history.clear();
            self.tree_pending_n = 0;
            self.kv_low = 0;
            self.turn_start = 0;
            if let Some(d) = self.drafter.as_mut() {
                d.ctx_low = 0;
                d.n_ctx = 0;
            }
        }
        Ok(())
    }

    pub fn reset_all_slots(&mut self) {
        self.slot_seq_len.fill(0);
        self.verify_ms.clear();
        self.history.clear();
        self.tree_pending_n = 0;
        self.kv_low = 0;
        self.turn_start = 0;
        if let Some(d) = self.drafter.as_mut() {
            d.ctx_low = 0;
            d.n_ctx = 0;
        }
    }

    pub fn truncate(&mut self, len: usize) -> Result<()> {
        if len < self.slot_seq_len[0] {
            self.slot_seq_len[0] = len;
            self.turn_start = self.turn_start.min(len);
            self.history.truncate(len);
            self.tree_pending_n = 0;
            if let Some(d) = self.drafter.as_mut() {
                d.n_ctx = d.n_ctx.min(len);
            }
        }
        Ok(())
    }

    #[inline]
    fn nax_mode_allowed(mat_mode: &str) -> bool {
        !matches!(mat_mode, "gemv" | "gemm_pf" | "mma_f16" | "mmh64")
    }

    /// Unified matrix projection dispatcher over raw zero-copy GGUF blocks.
    ///
    /// Automatically groups compatible `Qwen4Quant` matrices (up to 4 matrices, <=2 distinct
    /// quant types) into a single fused kernel dispatch, using:
    /// - `q4q_gemv_multi` for `n_tok == 1` (or when `LOOPY_GLIMMER_METAL_MMA=0`)
    /// - `q4q_mma` (`simdgroup_matrix`, same bits for any `n_tok` at fixed `nsg`) for `n_tok = 2..=32`
    /// - `q4q_mmh` (half-staged `simdgroup_matrix` GEMM) for prefill `n_tok > 32` when supported
    ///
    /// Windows of 9 tokens and more run on the neural accelerators instead ([`NaxQuant`]) when the
    /// device has them and the weight type passed its check.
    ///
    /// Routes EXL3 matrices to `Exl3Kernels`, Q4/IQ matrices to `Qwen4Quant` (and `NaxQuant`),
    /// and falls back cleanly to `Inkling2Quant` (`IQ2_XXS`, `Q8_0`, `F16`, `NVFP4`).
    #[allow(clippy::too_many_arguments)]
    fn dispatch_mats(
        q4q: &Qwen4QuantKernels,
        ink2q: &Inkling2QuantKernels,
        exl3: &Exl3Kernels,
        exl3_x_rot: &BufferView,
        cmd: &CommandBatch<'_>,
        mats: &[(&GlimmerMat, BufferView, u32)],
        x: &BufferView,
        xh: Option<&BufferView>,
        x_stride: u32,
        n_tok: u32,
        mat_mode: &str,
        mma_nsg: u32,
    ) -> Result<()> {
        Self::dispatch_mats_ex(
            q4q, ink2q, exl3, exl3_x_rot, cmd, mats, x, xh, x_stride, n_tok, mat_mode, mma_nsg,
            false,
        )
    }

    /// Same as [`Self::dispatch_mats`], with `xh_staged = true` when a preceding fused norm/SwiGLU
    /// kernel already wrote the NAX-permuted f16 `xh` buffer and issued a buffer barrier.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_mats_ex(
        q4q: &Qwen4QuantKernels,
        ink2q: &Inkling2QuantKernels,
        exl3: &Exl3Kernels,
        exl3_x_rot: &BufferView,
        cmd: &CommandBatch<'_>,
        mats: &[(&GlimmerMat, BufferView, u32)],
        x: &BufferView,
        xh: Option<&BufferView>,
        x_stride: u32,
        n_tok: u32,
        mat_mode: &str,
        mma_nsg: u32,
        xh_staged: bool,
    ) -> Result<()> {
        let mut exl3_list: Vec<Exl3Mat> = Vec::new();
        let mut q4_list: Vec<Q4Mat> = Vec::with_capacity(mats.len());
        let mut ink_list: Vec<(&GlimmerMat, BufferView, u32)> = Vec::new();
        for &(m, ref out, stride) in mats {
            if let Some(em) = m.to_exl3_mat(out.clone(), stride) {
                exl3_list.push(em);
            } else if Qwen4QuantKernels::supports(m.ty) && m.cols.is_multiple_of(m.ty.block_elems() as u32) {
                q4_list.push(m.to_q4_mat(out.clone(), stride));
            } else {
                ink_list.push((m, out.clone(), stride));
            }
        }
        if !exl3_list.is_empty() {
            exl3.linear_multi(cmd, &exl3_list, x, exl3_x_rot, x_stride, n_tok)?;
        }

        // Long windows (and NAX-eligible matrices) go to the neural accelerators for types that
        // passed their check — including any non-Q4K types (`Q3_K`, `Q8_0`, etc.) that `NaxQuant`
        // supports directly.
        if let (Some(nax), Some(xhv)) = (&q4q.nax, xh) {
            if Self::nax_mode_allowed(mat_mode) && NaxQuant::can_stage(x, xhv, x_stride, n_tok) {
                let (mut on_nax, rest): (Vec<_>, Vec<_>) = q4_list.into_iter().partition(|m| nax.takes(m, n_tok));
                q4_list = rest;
                let mut rest_ink = Vec::with_capacity(ink_list.len());
                for (m, out, stride) in ink_list {
                    let qm = m.to_q4_mat(out.clone(), stride);
                    if nax.takes(&qm, n_tok) {
                        on_nax.push(qm);
                    } else {
                        rest_ink.push((m, out, stride));
                    }
                }
                ink_list = rest_ink;
                if !on_nax.is_empty() {
                    if !xh_staged {
                        nax.stage(cmd, x, xhv, x_stride, n_tok)?;
                        cmd.memory_barrier_buffers();
                    }
                    nax.mats(cmd, &on_nax, xhv, x_stride, n_tok)?;
                    // Only synchronize before the fallback path if `to_half` may overwrite `xhv`
                    // (i.e. `mmh` paths at `n_tok >= 17` or `mmh_small`); `mma_multi_tiled` and
                    // `gemv` read `x` directly and never touch `xhv`.
                    let rest_uses_xh = !q4_list.is_empty()
                        && (n_tok >= 17 || mat_mode == "mmh_small" || (mat_mode == "gemv_small" && n_tok >= 9));
                    if rest_uses_xh {
                        cmd.memory_barrier_buffers();
                    }
                }
            }
        }

        let mut xh_converted = false;
        while !q4_list.is_empty() {
            let t0 = q4_list[0].ty;
            let ilv0 = q4_list[0].ilv;
            let mut t1 = t0;
            let mut group: Vec<Q4Mat> = vec![q4_list[0].clone()];
            let mut taken = vec![false; q4_list.len()];
            taken[0] = true;
            for j in 1..q4_list.len() {
                if group.len() >= 4 {
                    break;
                }
                if q4_list[j].ilv != ilv0 {
                    continue;
                }
                let tj = q4_list[j].ty;
                if tj == t0 || tj == t1 || t1 == t0 {
                    if t1 == t0 {
                        t1 = tj;
                    }
                    group.push(q4_list[j].clone());
                    taken[j] = true;
                }
            }

            // Apple M6 optimal dispatch table (measured across IQ3_S/IQ2_S/IQ3_XXS/Q4_K/Q4_0):
            //   n_tok == 1:      gemv_wide(8) for ilv (128-129 GB/s), gemv_wide(4) for wide Q4_0, gemv_multi otherwise.
            //   n_tok == 2:      gemv_multi (beats MMA & MMH with zero staging).
            //   n_tok == 3..8:   mma_multi_tiled(nr=4, rt=1, nsg=4, half=false) — 2.15x faster than mmh141, zero to_half, FP32 exact!
            //   n_tok == 9..16:  mma_multi_tiled(nr=4, rt=2, nsg=4, half=true)  — 1.18x faster than mmh141, zero to_half!
            //   n_tok >= 17:     mmh_multi(1, 4, 1) — fastest up to T=2048 prefill.
            let cols_256 = group.iter().all(|m| m.cols.is_multiple_of(256));
            let mmh_min = if mat_mode == "mma_f16" {
                u32::MAX
            } else if mat_mode == "mmh64" {
                32u32
            } else if mat_mode == "mmh_small" {
                2u32
            } else if mat_mode == "gemv_small" {
                9u32
            } else {
                17u32
            };
            let can_mmh = n_tok >= mmh_min
                && mat_mode != "gemv"
                && mat_mode != "gemm_pf"
                && mat_mode != "mma_f16"
                && xh.is_some()
                && x_stride.is_multiple_of(8)
                && group
                    .iter()
                    .all(|m| Qwen4QuantKernels::mmh_supports(m.ty) && Qwen4QuantKernels::mmh_cols_ok(m.ty, m.cols, 4));

            if n_tok == 1 || mat_mode == "gemv" || (mat_mode == "gemv_small" && n_tok <= 8) {
                if n_tok == 1 && ilv0 {
                    let wide_r = if cfg!(target_os = "ios") { 4 } else { 8 };
                    q4q.gemv_wide(cmd, &group, x, x_stride, wide_r)?;
                } else if n_tok == 1 && group.len() == 1 && group[0].ty == loopy_metal::QuantType::Q4_0 && group[0].cols >= 16384 {
                    q4q.gemv_wide(cmd, &group, x, x_stride, 4)?;
                } else {
                    q4q.gemv_multi(cmd, &group, x, x_stride, n_tok, &Q4Epilogue::None)?;
                }
            } else if n_tok == 2 && mat_mode != "mmh_small" && mat_mode != "mma_f16" {
                q4q.gemv_multi(cmd, &group, x, x_stride, n_tok, &Q4Epilogue::None)?;
            } else if n_tok <= 16
                && cols_256
                && mat_mode != "mmh_small"
                && mat_mode != "gemv_small"
                && mat_mode != "gemm_pf"
            {
                let nr = if mat_mode == "mma2" { 2 } else { 4 };
                if n_tok <= 8 {
                    q4q.mma_multi_tiled(cmd, &group, x, x_stride, n_tok, nr, 1, mma_nsg, true)?;
                } else {
                    q4q.mma_multi_tiled(cmd, &group, x, x_stride, n_tok, nr, 2, mma_nsg, true)?;
                }
            } else if can_mmh {
                let xhv = xh.unwrap();
                if !xh_converted {
                    q4q.to_half(cmd, x, xhv, x_stride, n_tok)?;
                    cmd.memory_barrier_buffers();
                    xh_converted = true;
                }
                if n_tok <= 8 && mat_mode == "mmh_small" {
                    q4q.mmh_small_multi(cmd, &group, xhv, x_stride, n_tok, 8)?;
                } else if n_tok <= 16 && (mat_mode == "mmh_small" || mat_mode == "gemv_small") {
                    q4q.mmh_small_multi(cmd, &group, xhv, x_stride, n_tok, 16)?;
                } else {
                    q4q.mmh_multi(cmd, &group, xhv, x_stride, n_tok, 1, 4, 1, None)?;
                }
            } else if mat_mode == "gemm_pf" && n_tok >= 8 {
                for m in &group {
                    if n_tok <= 16 {
                        q4q.gemm_batch(cmd, m, x, x_stride, n_tok, &Q4Epilogue::None)?;
                    } else {
                        q4q.gemm_prefill(cmd, m, x, x_stride, n_tok, &Q4Epilogue::None)?;
                    }
                }
            } else if group.iter().all(|m| m.cols.is_multiple_of(256)) {
                let rt = if n_tok <= 8 {
                    1
                } else if n_tok <= 16 {
                    2
                } else if n_tok <= 32 {
                    4
                } else {
                    8
                };
                q4q.mma_multi_tiled(cmd, &group, x, x_stride, n_tok, 2, rt, mma_nsg, true)?;
            } else {
                q4q.gemv_multi(cmd, &group, x, x_stride, n_tok, &Q4Epilogue::None)?;
            }

            q4_list = q4_list
                .into_iter()
                .enumerate()
                .filter_map(|(idx, m)| if taken[idx] { None } else { Some(m) })
                .collect();
        }

        if !ink_list.is_empty() {
            let mut gen_list: Vec<(&GlimmerMat, BufferView, u32)> = Vec::new();
            let mut ink_only: Vec<(&GlimmerMat, BufferView, u32)> = Vec::new();
            for item in ink_list {
                if matches!(item.0.ty, loopy_metal::QuantType::Q2K | loopy_metal::QuantType::Q3K) {
                    gen_list.push(item);
                } else {
                    ink_only.push(item);
                }
            }
            if !gen_list.is_empty() {
                let mk = loopy_metal::LoopyKernels::new(q4q.cache.clone(), false);
                for (m, out, stride) in &gen_list {
                    if x_stride == m.cols && *stride == m.rows {
                        mk.linear_forward(cmd, m.ty, &m.view, x, out, m.rows, m.cols, n_tok)?;
                    } else {
                        for t in 0..n_tok {
                            let xt = x.slice(t as usize * x_stride as usize * 4, m.cols as usize * 4);
                            let ot = out.slice(t as usize * *stride as usize * 4, m.rows as usize * 4);
                            mk.linear_forward(cmd, m.ty, &m.view, &xt, &ot, m.rows, m.cols, 1)?;
                        }
                    }
                }
            }
            if !ink_only.is_empty() {
                if n_tok >= 16 {
                    for (m, out, stride) in &ink_only {
                        let im = m.to_ink2_mat(out.clone(), *stride);
                        ink2q.gemm_prefill(cmd, &im, x, x_stride, n_tok, 0.0)?;
                    }
                } else {
                    let ims: Vec<_> = ink_only
                        .iter()
                        .map(|(m, out, stride)| m.to_ink2_mat(out.clone(), *stride))
                        .collect();
                    ink2q.gemv_multi(cmd, &ims, x, x_stride, n_tok)?;
                }
            }
        }
        Ok(())
    }

    fn write_embeddings_to_buf(
        embd: &GlimmerEmbdBacking,
        embd_cache: &RefCell<DiskHeadRowCache>,
        tokens: &[u32],
        apply_embd_norm: bool,
        eps: f32,
        dst: &Arc<MetalBuffer>,
    ) -> Result<()> {
        let vocab = embd.vocab_size();
        for &tok in tokens {
            if tok as usize >= vocab {
                return Err(EngineError::InvalidArgument(format!(
                    "token {tok} out of vocab {vocab}"
                )));
            }
        }
        let mut needed: Vec<u32> = tokens.to_vec();
        needed.sort_unstable();
        needed.dedup();
        let mut cache = embd_cache.borrow_mut();
        let (staged, _misses) = cache.load_parallel(&needed, &|r, buf| embd.read_row_bytes(r as usize, buf))?;

        let d = embd.hidden_size();
        let cache_ref = &*cache;
        let staged_ref = &staged;
        let dst_ptr = dst.contents_ptr() as usize;
        let n_threads = cpu_pool_max_threads();
        if tokens.len() >= 4 && n_threads > 1 {
            let first_err: std::sync::Mutex<Option<EngineError>> = std::sync::Mutex::new(None);
            parallel_for(tokens.len(), n_threads.min(tokens.len()), |t| {
                let tok = tokens[t];
                let mut raw = vec![0.0f32; d];
                // Safety: each token index `t` writes its own disjoint `[t*d..(t+1)*d]` f32 slice in shared `dst`.
                let out_slice = unsafe {
                    std::slice::from_raw_parts_mut((dst_ptr as *mut f32).add(t * d), d)
                };
                let res = cache_ref
                    .row(staged_ref, tok)
                    .and_then(|row_bytes| embd.dequant_row_from_bytes(row_bytes, &mut raw));
                match res {
                    Ok(()) => {
                        if apply_embd_norm {
                            let ss: f32 = raw.iter().map(|&v| v * v).sum();
                            let inv = 1.0f32 / (ss / d as f32 + eps).sqrt();
                            for (o, &v) in out_slice.iter_mut().zip(&raw) {
                                *o = v * inv;
                            }
                        } else {
                            out_slice.copy_from_slice(&raw);
                        }
                    }
                    Err(e) => {
                        let mut g = first_err.lock().unwrap_or_else(|x| x.into_inner());
                        if g.is_none() {
                            *g = Some(e);
                        }
                    }
                }
            })?;
            if let Some(e) = first_err.into_inner().unwrap_or_else(|x| x.into_inner()) {
                return Err(e);
            }
        } else {
            let mut raw = vec![0.0f32; d];
            for (t, &tok) in tokens.iter().enumerate() {
                let row_bytes = cache_ref.row(staged_ref, tok)?;
                embd.dequant_row_from_bytes(row_bytes, &mut raw)?;
                let out_slice = unsafe {
                    std::slice::from_raw_parts_mut((dst_ptr as *mut f32).add(t * d), d)
                };
                if apply_embd_norm {
                    let ss: f32 = raw.iter().map(|&v| v * v).sum();
                    let inv = 1.0f32 / (ss / d as f32 + eps).sqrt();
                    for (o, &v) in out_slice.iter_mut().zip(&raw) {
                        *o = v * inv;
                    }
                } else {
                    out_slice.copy_from_slice(&raw);
                }
            }
        }
        Ok(())
    }

    /// Runs one forward pass (`n <= max_tok`) of the target model in a single Metal command buffer.
    /// - `mode == 0`: contiguous pass on `slot` starting at `slot_seq_len[slot]`
    /// - `mode == 1`: multi-user batch pass (`slots.len() == tokens.len()`)
    /// - `mode == 2`: tree pass on slot 0 (`meta` already filled with depths and ancestor matrix)
    fn run_target_pass(
        &mut self,
        tokens: &[u32],
        slot: usize,
        mode: u32,
        head: HeadMode,
        max_keys_hint: u32,
        capture_taps: bool,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        self.run_target_pass_ex(tokens, slot, mode, head, max_keys_hint, capture_taps, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_target_pass_ex(
        &mut self,
        tokens: &[u32],
        slot: usize,
        mode: u32,
        head: HeadMode,
        max_keys_hint: u32,
        capture_taps: bool,
        defer_disk_head: bool,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let before = self.diag.begin_pass();
        let head_secs = self.diag_target_head_secs.get();
        let t0 = Instant::now();
        let res = self.run_target_pass_inner(
            tokens,
            slot,
            mode,
            head,
            max_keys_hint,
            capture_taps,
            false,
            defer_disk_head,
        );
        // An eight- or sixteen-token prompt chunk or a batch of independent slots is not a draft verification.
        if tokens.len() == self.verify_tokens() && head == HeadMode::All && mode != 1
            && self.slot_seq_len[slot] <= VERIFY_MAX_CONTEXT && res.is_ok()
        {
            self.verify_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        if let Some(before) = before {
            let head_ms = (self.diag_target_head_secs.get() - head_secs) * 1e3;
            self.diag.end_pass(before, tokens.len(), head_ms, res.is_ok());
        }
        res
    }

    /// Encodes SwiGLU FFN (`down(silu(gate(x)) * up(x)) -> out`), automatically selecting the
    /// fastest fused NAX path when eligible:
    /// 1. `NaxQuant::gate_up_swiglu(..., out_is_nax_xh: true)` -> `NaxQuant::mats(down)` (eliminates
    ///    `ff_gate`/`ff_up`/`ff_mid`, `swiglu`, `q4q_nax_x`, and 2 GPU barriers/layer).
    /// 2. `NaxQuant::gate_up_swiglu(..., out_is_nax_xh: false)` -> `dispatch_mats(down)` (when
    ///    `down` falls back to non-NAX or `ff_xh_out` cannot hold NAX-staged output).
    /// 3. `dispatch_mats_ex(gate, up)` -> `GlimmerOps::swiglu_nax` -> `NaxQuant::mats(down)` (e.g.
    ///    prefill `n_tok > 32`, eliminating `ff_mid` + `q4q_nax_x` + 1 barrier/layer).
    /// 4. Exact standard fallback (`dispatch_mats_ex` + `swiglu` + `dispatch_mats`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_ffn(
        ops: &GlimmerOps,
        q4q: &Qwen4QuantKernels,
        ink2q: &Inkling2QuantKernels,
        exl3: &Exl3Kernels,
        exl3_x_rot: &BufferView,
        cmd: &CommandBatch<'_>,
        w_gate: &GlimmerMat,
        w_up: &GlimmerMat,
        w_down: &GlimmerMat,
        x_in: &BufferView,
        xh_v: &BufferView,
        x_xh_staged: bool,
        ff_gate_v: &BufferView,
        ff_up_v: &BufferView,
        ff_mid_v: &BufferView,
        ff_xh_out: &BufferView,
        out: &BufferView,
        d: u32,
        ff: u32,
        n_tok: u32,
        act_q: u32,
        mat_mode: &str,
        mma_nsg: u32,
    ) -> Result<()> {
        if act_q == 0 {
            if let (Some(gate_e), Some(up_e)) = (
                w_gate.to_exl3_mat(ff_gate_v.clone(), ff),
                w_up.to_exl3_mat(ff_up_v.clone(), ff),
            ) {
                exl3.gate_up_swiglu(cmd, &gate_e, &up_e, x_in, exl3_x_rot, d, ff_mid_v, ff, n_tok)?;
                cmd.memory_barrier_buffers();
                Self::dispatch_mats(
                    q4q,
                    ink2q,
                    exl3,
                    exl3_x_rot,
                    cmd,
                    &[(w_down, out.clone(), d)],
                    ff_mid_v,
                    Some(xh_v),
                    ff,
                    n_tok,
                    mat_mode,
                    mma_nsg,
                )?;
                cmd.memory_barrier_buffers();
                return Ok(());
            }
        }
        let nax_ok = q4q.nax.as_ref().filter(|_| Self::nax_mode_allowed(mat_mode));
        let gate_qm = w_gate.to_q4_mat(ff_gate_v.clone(), ff);
        let up_qm = w_up.to_q4_mat(ff_up_v.clone(), ff);
        let down_qm = w_down.to_q4_mat(out.clone(), d);
        let down_on_nax = !w_down.is_exl3() && nax_ok.is_some_and(|nax| nax.takes(&down_qm, n_tok));

        if act_q == 0
            && !w_gate.is_exl3()
            && !w_up.is_exl3()
            && nax_ok.is_some_and(|nax| {
                nax.can_gate_up_swiglu(&gate_qm, &up_qm, n_tok)
                    && NaxQuant::can_stage(x_in, xh_v, d, n_tok)
            })
        {
            let nax = nax_ok.unwrap();
            if !x_xh_staged {
                nax.stage(cmd, x_in, xh_v, d, n_tok)?;
                cmd.memory_barrier_buffers();
            }
            let xh_disjoint = !Arc::ptr_eq(&ff_xh_out.buffer, &xh_v.buffer)
                || ff_xh_out.offset + ff_xh_out.len <= xh_v.offset
                || xh_v.offset + xh_v.len <= ff_xh_out.offset;
            let direct_nax_out = down_on_nax
                && xh_disjoint
                && ff.is_multiple_of(64)
                && ff_xh_out.offset.is_multiple_of(16)
                && ff_xh_out.len >= 2 * NaxQuant::x_halves(ff, n_tok);
            if direct_nax_out {
                nax.gate_up_swiglu(cmd, &gate_qm, &up_qm, xh_v, d, ff_xh_out, ff, true, n_tok)?;
                cmd.memory_barrier_buffers();
                nax.mats(cmd, &[down_qm], ff_xh_out, ff, n_tok)?;
                cmd.memory_barrier_buffers();
                return Ok(());
            }
            nax.gate_up_swiglu(cmd, &gate_qm, &up_qm, xh_v, d, ff_mid_v, ff, false, n_tok)?;
            cmd.memory_barrier_buffers();
            Self::dispatch_mats(
                q4q,
                ink2q,
                exl3,
                exl3_x_rot,
                cmd,
                &[(w_down, out.clone(), d)],
                ff_mid_v,
                Some(xh_v),
                ff,
                n_tok,
                mat_mode,
                mma_nsg,
            )?;
            cmd.memory_barrier_buffers();
            return Ok(());
        }

        Self::dispatch_mats_ex(
            q4q,
            ink2q,
            exl3,
            exl3_x_rot,
            cmd,
            &[
                (w_gate, ff_gate_v.clone(), ff),
                (w_up, ff_up_v.clone(), ff),
            ],
            x_in,
            Some(xh_v),
            d,
            n_tok,
            mat_mode,
            mma_nsg,
            x_xh_staged,
        )?;
        cmd.memory_barrier_buffers();

        let swiglu_to_nax = act_q == 0
            && down_on_nax
            && ff.is_multiple_of(64)
            && NaxQuant::can_stage(ff_gate_v, xh_v, ff, n_tok)
            && !Arc::ptr_eq(&ff_gate_v.buffer, &xh_v.buffer)
            && !Arc::ptr_eq(&ff_up_v.buffer, &xh_v.buffer);
        if swiglu_to_nax {
            let nax = nax_ok.unwrap();
            ops.swiglu_nax(
                cmd,
                ff_gate_v,
                ff_up_v,
                xh_v,
                GlmSwigluParams {
                    n_tok,
                    ff,
                    gate_stride: ff,
                    up_stride: ff,
                    out_stride: ff,
                    act_quant: 0,
                    ..Default::default()
                },
            )?;
            cmd.memory_barrier_buffers();
            nax.mats(cmd, &[down_qm], xh_v, ff, n_tok)?;
            cmd.memory_barrier_buffers();
            return Ok(());
        }

        ops.swiglu(
            cmd,
            ff_gate_v,
            ff_up_v,
            ff_mid_v,
            GlmSwigluParams {
                n_tok,
                ff,
                gate_stride: ff,
                up_stride: ff,
                out_stride: ff,
                act_quant: act_q,
                ..Default::default()
            },
        )?;
        cmd.memory_barrier_buffers();

        Self::dispatch_mats(
            q4q,
            ink2q,
            exl3,
            exl3_x_rot,
            cmd,
            &[(w_down, out.clone(), d)],
            ff_mid_v,
            Some(xh_v),
            ff,
            n_tok,
            mat_mode,
            mma_nsg,
        )?;
        cmd.memory_barrier_buffers();
        Ok(())
    }

    /// Encodes a single transformer layer `il` (either resident or staged in `layer`) into `cmd`.
    #[allow(clippy::too_many_arguments)]
    fn encode_target_layer(
        &self,
        cmd: &CommandBatch<'_>,
        il: usize,
        layer: &GlimmerLayerWeights,
        next_attn_norm: Option<&BufferView>,
        cfg: &GlimmerConfig,
        n_u32: u32,
        pos0: u32,
        slot: usize,
        mode: u32,
        n_splits: u32,
        attn_scale: f32,
        act_q: u32,
        capture_taps: bool,
        n_taps: u32,
    ) -> Result<()> {
        if let Some(lr) = self.weights.layer_residency() {
            lr.use_layer(cmd, il);
        }
        let d = cfg.hidden_size as u32;
        let q_dim = cfg.q_dim() as u32;
        let kv_dim = cfg.kv_dim() as u32;
        let ff = cfg.ff_dim as u32;
        let x_v = full_view(&self.scratch.x);
        let h_v = full_view(&self.scratch.h);
        let q_v = full_view(&self.scratch.q);
        let k_v = full_view(&self.scratch.k);
        let v_v = full_view(&self.scratch.v);
        let gate_v = full_view(&self.scratch.gate);
        let attn_out_v = full_view(&self.scratch.attn_out);
        let attn_part_v = full_view(&self.scratch.attn_part);
        let y_o_v = full_view(&self.scratch.y_o);
        let ff_gate_v = self.scratch.ff_gate.clone();
        let ff_up_v = self.scratch.ff_up.clone();
        let ff_mid_v = self.scratch.ff_mid.clone();
        let xh_v = full_view(&self.scratch.xh);
        let exl3_x_rot_v = full_view(&self.scratch.exl3_x_rot);
        let meta_v = full_view(&self.scratch.meta);
        let rope_v = full_view(&self.scratch.rope_freq);
        let taps_v = full_view(&self.scratch.taps);

        if capture_taps {
            if let Some(ti) = self.tap_layers.iter().position(|&t| t == il) {
                self.ops.copy_tap(
                    cmd,
                    &x_v,
                    &taps_v,
                    GlmCopyTapParams {
                        n_tok: n_u32,
                        d,
                        src_stride: d,
                        tap_idx: ti as u32,
                        n_taps,
                        ..Default::default()
                    },
                )?;
            }
        }

        let is_swa = u32::from(cfg.layer_is_swa[il]);

        // 1. Attention pre-norm (+ optional Int8/Int16 fake-quant).
        // For il > 0 this was already fused into the previous layer's post_ffw_norm + residual!
        // Note: keep scalar-sum `glm_rms_norm` / `glm_post_norm_res_pre_norm` on the 52-layer
        // target residual stream to match T=1 plain decode bit-for-bit (avoiding float4 reduction
        // FP16 midpoint flips across 104 target norms; `q4q_nax_x` on L2-hot `d=6656` is ~0.1 ms
        // total while fused `gate_up_swiglu` + `swiglu_nax` deliver the full -6..8 ms/step win).
        if il == 0 {
            self.ops.rms_norm(
                cmd,
                &x_v,
                &layer.attn_norm,
                &h_v,
                GlmRmsParams {
                    n_tok: n_u32,
                    d,
                    x_stride: d,
                    out_stride: d,
                    act_quant: act_q,
                    eps: cfg.rms_norm_eps,
                    ..Default::default()
                },
            )?;
            cmd.memory_barrier_buffers();
        }

        // 2. Q, K, V (+ optional Gate) projections
        if let Some(ref w_gate) = layer.w_gate {
            Self::dispatch_mats(
                &self.q4q,
                &self.ink2q,
                &self.exl3,
                &exl3_x_rot_v,
                cmd,
                &[
                    (&layer.wq, q_v.clone(), q_dim),
                    (&layer.wk, k_v.clone(), kv_dim),
                    (&layer.wv, v_v.clone(), kv_dim),
                    (w_gate, gate_v.clone(), q_dim),
                ],
                &h_v,
                Some(&xh_v),
                d,
                n_u32,
                &self.mat_mode,
                self.mma_nsg,
            )?;
        } else {
            Self::dispatch_mats(
                &self.q4q,
                &self.ink2q,
                &self.exl3,
                &exl3_x_rot_v,
                cmd,
                &[
                    (&layer.wq, q_v.clone(), q_dim),
                    (&layer.wk, k_v.clone(), kv_dim),
                    (&layer.wv, v_v.clone(), kv_dim),
                ],
                &h_v,
                Some(&xh_v),
                d,
                n_u32,
                &self.mat_mode,
                self.mma_nsg,
            )?;
        }
        cmd.memory_barrier_buffers();

        // 3. Per-head Q/K norm + RoPE (interleaved SWA for glimmer, NeoX all-layer for qwen3) + KV cache write
        let kv_k_v = full_view(&self.scratch.kv_k[il]);
        let kv_v_v = full_view(&self.scratch.kv_v[il]);
        let node_k_v = full_view(&self.scratch.node_k[il]);
        let node_v_v = full_view(&self.scratch.node_v[il]);
        let rope_mode = if cfg.rope_neox {
            if cfg.layer_has_rope(il) { 2 } else { 3 }
        } else if cfg.rope_on_global {
            1
        } else {
            0
        };
        let qk_params = GlmQkRopeKvParams {
            n_tok: n_u32,
            n_heads: cfg.n_heads as u32,
            n_kv_heads: cfg.n_kv_heads as u32,
            hd: cfg.head_dim as u32,
            rope_dim: cfg.rope_dim as u32,
            q_stride: q_dim,
            k_stride: kv_dim,
            v_stride: kv_dim,
            kv_dim,
            kv_slot_stride: self.scratch.kv_slot_stride[il],
            pos0,
            slot0: slot as u32,
            mode,
            is_swa,
            eps: cfg.rms_norm_eps,
            _pad0: rope_mode,
        };
        let attn_gate_v = if cfg.has_attn_gate { &gate_v } else { &attn_out_v };
        let attn_params = GlmAttnParams {
            n_tok: n_u32,
            n_heads: cfg.n_heads as u32,
            n_kv_heads: cfg.n_kv_heads as u32,
            hd: cfg.head_dim as u32,
            q_stride: q_dim,
            gate_stride: if cfg.has_attn_gate { q_dim } else { 0 },
            out_stride: q_dim,
            kv_dim,
            kv_slot_stride: self.scratch.kv_slot_stride[il],
            pos0,
            slot0: slot as u32,
            sliding_window: cfg.sliding_window as u32,
            is_swa,
            mode,
            n_splits,
            scale: attn_scale,
        };
        if self.scratch.kv_q4_layer[il] {
            let kv_ks_v = full_view(self.scratch.kv_ks[il].as_ref().unwrap());
            let kv_vs_v = full_view(self.scratch.kv_vs[il].as_ref().unwrap());
            let kv_sink_k_v = full_view(self.scratch.kv_sink_k[il].as_ref().unwrap());
            let kv_sink_v_v = full_view(self.scratch.kv_sink_v[il].as_ref().unwrap());
            let node_ks_v = full_view(self.scratch.node_ks[il].as_ref().unwrap());
            let node_vs_v = full_view(self.scratch.node_vs[il].as_ref().unwrap());
            let qk_q4 = GlmQkRopeKvQ4Params {
                n_tok: qk_params.n_tok,
                n_heads: qk_params.n_heads,
                n_kv_heads: qk_params.n_kv_heads,
                hd: qk_params.hd,
                rope_dim: qk_params.rope_dim,
                q_stride: qk_params.q_stride,
                k_stride: qk_params.k_stride,
                v_stride: qk_params.v_stride,
                kv_dim: qk_params.kv_dim,
                kv_slot_stride: qk_params.kv_slot_stride,
                pos0: qk_params.pos0,
                slot0: qk_params.slot0,
                mode: qk_params.mode,
                is_swa: qk_params.is_swa,
                eps: qk_params.eps,
                rope_mode: qk_params._pad0,
                shared_prefix_len: self.shared_prefix_len as u32,
                n_sinks: GLM_KV_Q4_SINKS,
                _pad0: 0,
                _pad1: 0,
            };
            let attn_q4 = GlmAttnQ4Params {
                n_tok: attn_params.n_tok,
                n_heads: attn_params.n_heads,
                n_kv_heads: attn_params.n_kv_heads,
                hd: attn_params.hd,
                q_stride: attn_params.q_stride,
                gate_stride: attn_params.gate_stride,
                out_stride: attn_params.out_stride,
                kv_dim: attn_params.kv_dim,
                kv_slot_stride: attn_params.kv_slot_stride,
                pos0: attn_params.pos0,
                slot0: attn_params.slot0,
                sliding_window: attn_params.sliding_window,
                is_swa: attn_params.is_swa,
                mode: attn_params.mode,
                n_splits: attn_params.n_splits,
                scale: attn_params.scale,
                shared_prefix_len: self.shared_prefix_len as u32,
                n_sinks: GLM_KV_Q4_SINKS,
                _pad0: 0,
                _pad1: 0,
            };
            self.ops.qk_norm_rope_kv_q4(
                cmd,
                &q_v,
                &k_v,
                &v_v,
                &layer.q_norm,
                &layer.k_norm,
                &rope_v,
                &kv_k_v,
                &kv_v_v,
                &kv_ks_v,
                &kv_vs_v,
                &kv_sink_k_v,
                &kv_sink_v_v,
                &node_k_v,
                &node_v_v,
                &node_ks_v,
                &node_vs_v,
                &meta_v,
                qk_q4,
            )?;
            cmd.memory_barrier_buffers();

            // 4. Causal GQA attention (Asym INT4 KV + FP16 sinks 0..3 + Shared-Prefix B=3)
            self.ops.attn_gated_q4(
                cmd,
                &q_v,
                &kv_k_v,
                &kv_v_v,
                &kv_ks_v,
                &kv_vs_v,
                &kv_sink_k_v,
                &kv_sink_v_v,
                &node_k_v,
                &node_v_v,
                &node_ks_v,
                &node_vs_v,
                &meta_v,
                &attn_part_v,
                attn_gate_v,
                &attn_out_v,
                attn_q4,
            )?;
        } else if self.scratch.kv_q8_layer[il] {
            let kv_ks_v = full_view(self.scratch.kv_ks[il].as_ref().unwrap());
            let kv_vs_v = full_view(self.scratch.kv_vs[il].as_ref().unwrap());
            let node_ks_v = full_view(self.scratch.node_ks[il].as_ref().unwrap());
            let node_vs_v = full_view(self.scratch.node_vs[il].as_ref().unwrap());
            self.ops.qk_norm_rope_kv_q8(
                cmd,
                &q_v,
                &k_v,
                &v_v,
                &layer.q_norm,
                &layer.k_norm,
                &rope_v,
                &kv_k_v,
                &kv_v_v,
                &kv_ks_v,
                &kv_vs_v,
                &node_k_v,
                &node_v_v,
                &node_ks_v,
                &node_vs_v,
                &meta_v,
                qk_params,
            )?;
            cmd.memory_barrier_buffers();

            // 4. Causal GQA attention (INT8 KV) + optional sigmoid(gate) epilogue
            self.ops.attn_gated_q8(
                cmd,
                &q_v,
                &kv_k_v,
                &kv_v_v,
                &kv_ks_v,
                &kv_vs_v,
                &node_k_v,
                &node_v_v,
                &node_ks_v,
                &node_vs_v,
                &meta_v,
                &attn_part_v,
                attn_gate_v,
                &attn_out_v,
                attn_params,
            )?;
        } else {
            self.ops.qk_norm_rope_kv(
                cmd,
                &q_v,
                &k_v,
                &v_v,
                &layer.q_norm,
                &layer.k_norm,
                &rope_v,
                &kv_k_v,
                &kv_v_v,
                &node_k_v,
                &node_v_v,
                &meta_v,
                qk_params,
            )?;
            cmd.memory_barrier_buffers();

            // 4. Causal GQA attention + optional sigmoid(gate) epilogue
            self.ops.attn_gated(
                cmd,
                &q_v,
                &kv_k_v,
                &kv_v_v,
                &node_k_v,
                &node_v_v,
                &meta_v,
                &attn_part_v,
                attn_gate_v,
                &attn_out_v,
                attn_params,
            )?;
        }
        if act_q != 0 {
            cmd.memory_barrier_buffers();
            self.ops.fake_quant(
                cmd,
                &attn_out_v,
                GlmRmsParams {
                    n_tok: n_u32,
                    d: q_dim,
                    x_stride: q_dim,
                    out_stride: q_dim,
                    act_quant: act_q,
                    ..Default::default()
                },
            )?;
        }
        cmd.memory_barrier_buffers();

        // 5. Output projection + fused optional post-attention norm, residual add, and FFN pre-norm!
        Self::dispatch_mats(
            &self.q4q,
            &self.ink2q,
            &self.exl3,
            &exl3_x_rot_v,
            cmd,
            &[(&layer.wo, y_o_v.clone(), d)],
            &attn_out_v,
            Some(&xh_v),
            q_dim,
            n_u32,
            &self.mat_mode,
            self.mma_nsg,
        )?;
        cmd.memory_barrier_buffers();

        let (post_attn_w, post_attn_eps) = match layer.post_attn_norm.as_ref() {
            Some(w) => (w, cfg.post_norm_eps),
            None => (&layer.ffn_norm, -1.0f32),
        };
        self.ops.post_norm_res_pre_norm(
            cmd,
            &x_v,
            &y_o_v,
            post_attn_w,
            &layer.ffn_norm,
            &h_v,
            GlmPostNormResParams {
                n_tok: n_u32,
                d,
                x_stride: d,
                y_stride: d,
                eps: post_attn_eps,
                pre_eps: cfg.rms_norm_eps,
                out_stride: d,
                act_quant: act_q,
            },
        )?;
        cmd.memory_barrier_buffers();

        // 6-7. FFN: fused Gate+Up+SwiGLU (or SwiGLU+NAX stage) + Down projection.
        // `attn_part_v` is dead during FFN and strictly disjoint from `xh_v`, so fused
        // `gate_up_swiglu(..., out_is_nax_xh: true)` can write directly into `attn_part_v`.
        Self::encode_ffn(
            &self.ops,
            &self.q4q,
            &self.ink2q,
            &self.exl3,
            &exl3_x_rot_v,
            cmd,
            &layer.ffn_gate,
            &layer.ffn_up,
            &layer.ffn_down,
            &h_v,
            &xh_v,
            false,
            &ff_gate_v,
            &ff_up_v,
            &ff_mid_v,
            &attn_part_v,
            &y_o_v,
            d,
            ff,
            n_u32,
            act_q,
            &self.mat_mode,
            self.mma_nsg,
        )?;

        let (post_ffw_w, post_ffw_eps) = match layer.post_ffw_norm.as_ref() {
            Some(w) => (w, cfg.post_norm_eps),
            None => (&layer.ffn_norm, -1.0f32),
        };
        if let Some(next_norm) = next_attn_norm {
            self.ops.post_norm_res_pre_norm(
                cmd,
                &x_v,
                &y_o_v,
                post_ffw_w,
                next_norm,
                &h_v,
                GlmPostNormResParams {
                    n_tok: n_u32,
                    d,
                    x_stride: d,
                    y_stride: d,
                    eps: post_ffw_eps,
                    pre_eps: cfg.rms_norm_eps,
                    out_stride: d,
                    act_quant: act_q,
                },
            )?;
        } else {
            self.ops.post_norm_res(
                cmd,
                &x_v,
                &y_o_v,
                post_ffw_w,
                GlmPostNormResParams {
                    n_tok: n_u32,
                    d,
                    x_stride: d,
                    y_stride: d,
                    eps: post_ffw_eps,
                    ..Default::default()
                },
            )?;
        }
        cmd.memory_barrier_buffers();
        self.diag.trace.layer_encoded(il);
        Ok(())
    }

    /// Runs one target pass. When a streamed layer could not be read the pass runs once more, since
    /// nothing it wrote is committed yet; a second failure is returned.
    #[allow(clippy::too_many_arguments)]
    fn run_target_pass_inner(
        &mut self,
        tokens: &[u32],
        slot: usize,
        mode: u32,
        head: HeadMode,
        max_keys_hint: u32,
        capture_taps: bool,
        force_full_logits: bool,
        defer_disk_head: bool,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let mut retried = false;
        loop {
            let res = self.run_target_pass_once(
                tokens, slot, mode, head, max_keys_hint, capture_taps, force_full_logits, defer_disk_head,
            );
            match (&res, self.weights.streamer()) {
                (Ok(_), _) | (Err(EngineError::Cancelled), _) | (_, None) => return res,
                (Err(_), Some(st)) => {
                    let read_failed = st.recover(self.weights.device());
                    if !read_failed || retried {
                        return res;
                    }
                    retried = true;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_target_pass_once(
        &mut self,
        tokens: &[u32],
        slot: usize,
        mode: u32,
        head: HeadMode,
        max_keys_hint: u32,
        capture_taps: bool,
        force_full_logits: bool,
        defer_disk_head: bool,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let n = tokens.len();
        let cfg = self.weights.config().clone();
        let d = cfg.hidden_size as u32;
        let vocab = cfg.vocab_size as u32;
        let n_u32 = n as u32;
        let pos0 = self.slot_seq_len[slot] as u32;
        let act_q = act_code(self.opts.act);

        if self.is_cancelled() {
            return Err(EngineError::Cancelled);
        }

        Self::write_embeddings_to_buf(
            self.weights.embd_backing(),
            &self.scratch.embd_row_cache,
            tokens,
            cfg.has_embd_norm,
            cfg.rms_norm_eps,
            &self.scratch.x,
        )?;

        let mut cmd = self.begin_target_cmd("glm_fwd")?;
        let x_v = full_view(&self.scratch.x);
        let h_v = full_view(&self.scratch.h);
        let xh_v = full_view(&self.scratch.xh);
        let taps_v = full_view(&self.scratch.taps);

        let n_splits = GlimmerOps::choose_splits_gqa(
            max_keys_hint.max(1),
            n_u32,
            cfg.n_heads as u32,
            cfg.n_kv_heads as u32,
            cfg.head_dim as u32,
            mode,
        );
        let attn_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let n_taps = self.tap_layers.len() as u32;

        let n_res = self.weights.n_resident_layers();

        // When target layers are 100% resident and DFlash-2 streams its weights via HW IO,
        // prefetch `fc.weight` (+ `blk.0` in 2-slot mode) in parallel with the 52-layer target pass!
        if self.weights.streamer().is_none() && (mode == 2 || head != HeadMode::None || capture_taps) {
            if let Some(dfl_st) = self.drafter.as_ref().and_then(|d| d.weights.streamer()) {
                if dfl_st.has_hw_io() {
                    dfl_st.prefetch_for_next_step();
                }
            }
        }

        // If hardware MTLIOCommandQueue streaming is active, kick off the first 2 streamed layers
        // right now so NVMe DMA overlaps with all resident layers 0..n_res!
        let mut hw_io_vals: Vec<u64> = Vec::new();
        let mut hw_free_vals: Vec<u64> = Vec::new();
        if let Some(st) = self.weights.streamer() {
            if st.has_hw_io() {
                st.begin_pass();
                let ns = st.layers.len();
                hw_io_vals.reserve(ns);
                hw_free_vals.reserve(ns);
                for _ in 0..ns {
                    hw_io_vals.push(st.next_event_value());
                    hw_free_vals.push(st.next_event_value());
                }
                if ns > 0 {
                    st.enqueue_hw_load(0, 0, None, hw_io_vals[0]);
                }
                if ns > 1 {
                    st.enqueue_hw_load(1, 1, None, hw_io_vals[1]);
                }
            }
        }

        // 1. Resident layers 0 .. n_res
        // On iOS, split resident layers across async command buffers (8 layers for decode/verify
        // `n_tok <= 16`, 4 layers for prefill `n_tok > 16`) so CoreAnimation can preempt the GPU
        // smoothly while keeping command-buffer boundary overhead low.
        let cb_chunk: usize = {
            static CHUNK: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
            let override_val = *CHUNK.get_or_init(|| {
                std::env::var("LOOPY_GLIMMER_CB_LAYERS")
                    .ok()
                    .and_then(|v| v.trim().parse().ok())
            });
            let thermal_chunk = self.thermal_governor_policy().chunk_budget_layers;
            match self.diag.trace_chunk().or(override_val) {
                Some(v) => v,
                None if thermal_chunk > 0 => thermal_chunk,
                None if cfg!(target_os = "ios") => {
                    if n <= 32 { 8 } else { 4 }
                }
                None => 0,
            }
        };
        let measure_split = if self.weights.has_streamed_layers() && mode == 2 {
            let s_idx = self.diag_target_split_steps.get();
            self.diag_target_split_steps.set(s_idx + 1);
            s_idx == 1
        } else {
            false
        };
        let t_res_split = measure_split.then(Instant::now);
        let mut t_io_split: Option<Instant> = None;

        if self.weights.loop_sidecar().is_some() {
            self.encode_target_pass_looped(
                &mut cmd,
                n_u32,
                pos0,
                slot,
                mode,
                n_splits,
                attn_scale,
                act_q,
                capture_taps,
                n_taps,
                cb_chunk,
            )?;
        } else {
        let mut hw_in_flight = if let Some(st) = self.weights.streamer() {
            if st.has_hw_io() {
                st.layers.len().min(2)
            } else {
                0
            }
        } else {
            0
        };
        for il in 0..n_res {
            let next_norm = (il + 1 < cfg.n_layers).then(|| self.weights.layer_attn_norm(il + 1));
            self.encode_target_layer(
                &cmd,
                il,
                &self.weights.layers[il],
                next_norm,
                &cfg,
                n_u32,
                pos0,
                slot,
                mode,
                n_splits,
                attn_scale,
                act_q,
                capture_taps,
                n_taps,
            )?;
            if cb_chunk > 0 && (il + 1).is_multiple_of(cb_chunk) && il + 1 < n_res {
                if self.is_cancelled() {
                    if hw_in_flight > 0 {
                        if let Some(io_ev) = self.weights.streamer().and_then(|s| s.io_done_event()) {
                            for &v in &hw_io_vals[..hw_in_flight] {
                                cmd.encode_wait_event(io_ev, v)?;
                            }
                        }
                    }
                    cmd.commit_and_wait()?;
                    return Err(EngineError::Cancelled);
                }
                cmd.flush_async("glm_chunk")?;
            }
        }

        // 2. Streamed layers n_res .. n_layers (double-buffered NVMe -> GPU DMA or CPU fallback)
        if let Some(st) = self.weights.streamer() {
            let ns = st.layers.len();
            if st.has_hw_io() {
                // During large prefill chunks (n_tok >= 64), resident layers alone can run for
                // several seconds; commit them before queuing streamed CBs so no `glm_stream_next`
                // CB sits waiting past Apple's ~5s GPU watchdog timeout (layers 0..1 DMA still
                // overlaps with resident layers). Also sync once on the 2nd warm verify step to
                // measure exact resident vs streamed wall time with zero steady-state overhead.
                if n_u32 >= 64 || measure_split {
                    cmd.commit_and_wait()?;
                    if let Some(t0) = t_res_split {
                        self.diag_target_res_ms.set(t0.elapsed().as_secs_f64() * 1e3);
                        t_io_split = Some(Instant::now());
                    }
                    if self.is_cancelled() {
                        if hw_in_flight > 0 {
                            let mut drain = CommandBatch::begin(self.weights.device(), None, Some("glm_cancel_drain"))?;
                            let io_ev = st.io_done_event().unwrap();
                            for &v in &hw_io_vals[..hw_in_flight] {
                                drain.encode_wait_event(io_ev, v)?;
                            }
                            drain.commit_and_wait()?;
                        }
                        return Err(EngineError::Cancelled);
                    }
                    cmd = self.begin_target_cmd("glm_stream_pf")?;
                }
                let io_ev = st.io_done_event().unwrap();
                let free_ev = st.slot_free_event().unwrap();
                for s in 0..ns {
                    if self.is_cancelled() {
                        for &v in &hw_io_vals[s..hw_in_flight] {
                            cmd.encode_wait_event(io_ev, v)?;
                        }
                        cmd.commit_and_wait()?;
                        return Err(EngineError::Cancelled);
                    }
                    let il = n_res + s;
                    let buf_slot = s & 1;
                    cmd.encode_wait_event(io_ev, hw_io_vals[s])?;
                    let layer_views = st.layer_views(s, buf_slot);
                    let next_norm =
                        (il + 1 < cfg.n_layers).then(|| self.weights.layer_attn_norm(il + 1));
                    self.encode_target_layer(
                        &cmd,
                        il,
                        &layer_views,
                        next_norm,
                        &cfg,
                        n_u32,
                        pos0,
                        slot,
                        mode,
                        n_splits,
                        attn_scale,
                        act_q,
                        capture_taps,
                        n_taps,
                    )?;
                    if n_u32 >= 64 {
                        cmd.encode_signal_event(free_ev, hw_free_vals[s])?;
                        cmd.commit_and_wait()?;
                        if s + 2 < ns && !self.is_cancelled() {
                            st.enqueue_hw_load(s + 2, buf_slot, Some(hw_free_vals[s]), hw_io_vals[s + 2]);
                            hw_in_flight = (s + 3).min(ns);
                        }
                        cmd = self.begin_target_cmd("glm_stream_pf_next")?;
                    } else {
                        // Commit this streamed layer's CB asynchronously (zero CPU wait) so
                        // `free_ev` becomes visible to `MTLIOCommandQueue` before a later CB waits on
                        // `io_ev` (avoids intra-CB event cycles while keeping full DMA/GPU overlap).
                        st.flush_streamed(&mut cmd, hw_free_vals[s])?;
                        if s + 2 < ns && !self.is_cancelled() {
                            st.enqueue_hw_load(s + 2, buf_slot, Some(hw_free_vals[s]), hw_io_vals[s + 2]);
                            hw_in_flight = (s + 3).min(ns);
                        }
                    }
                }
            } else {
                // CPU pread / slice-copy fallback (e.g. synthetic in-memory GGUFs or paravirtual VM).
                cmd.commit_and_wait()?;
                for s in 0..ns {
                    if self.is_cancelled() {
                        return Err(EngineError::Cancelled);
                    }
                    let il = n_res + s;
                    let buf_slot = s & 1;
                    self.weights.load_streamed_layer_cpu(s, buf_slot)?;
                    let layer_views = st.layer_views(s, buf_slot);
                    let next_norm =
                        (il + 1 < cfg.n_layers).then(|| self.weights.layer_attn_norm(il + 1));
                    let lcmd = self.begin_target_cmd("glm_stream_layer")?;
                    self.encode_target_layer(
                        &lcmd,
                        il,
                        &layer_views,
                        next_norm,
                        &cfg,
                        n_u32,
                        pos0,
                        slot,
                        mode,
                        n_splits,
                        attn_scale,
                        act_q,
                        capture_taps,
                        n_taps,
                    )?;
                    lcmd.commit_and_wait()?;
                }
                cmd = self.begin_target_cmd("glm_fwd_tail")?;
            }
        }
        }

        // Optional post-last-layer tap (if target_layers includes n_layers).
        if capture_taps {
            if let Some(ti) = self.tap_layers.iter().position(|&t| t == cfg.n_layers) {
                self.ops.copy_tap(
                    &cmd,
                    &x_v,
                    &taps_v,
                    GlmCopyTapParams {
                        n_tok: n_u32,
                        d,
                        src_stride: d,
                        tap_idx: ti as u32,
                        n_taps,
                        ..Default::default()
                    },
                )?;
                cmd.memory_barrier_buffers();
            }
        }

        let hn = match head {
            HeadMode::None => 0usize,
            HeadMode::Last => 1usize,
            HeadMode::All => n,
        };
        if hn > self.scratch.max_head_tok {
            return Err(EngineError::InvalidArgument(format!(
                "head tokens {hn} > max_head_tok {}",
                self.scratch.max_head_tok
            )));
        }

        if hn > 0 {
            if let Some(lr) = self.weights.layer_residency() {
                lr.use_head(&cmd);
            }
            let x_head = if head == HeadMode::Last {
                sub_view(&self.scratch.x, (n - 1) * (d as usize) * 4, (d as usize) * 4)
            } else {
                x_v.clone()
            };
            let full_logits_path = force_full_logits || self.weights.output_1b.is_none();
            let stage_head_nax = full_logits_path
                && !self.weights.output.is_exl3()
                && act_q == 0
                && d.is_multiple_of(64)
                && self.q4q.nax.as_ref().is_some_and(|nax| {
                    Self::nax_mode_allowed(&self.mat_mode)
                        && NaxQuant::can_stage(&h_v, &xh_v, d, hn as u32)
                        && nax.takes(&self.weights.output.to_q4_mat(h_v.clone(), vocab), hn as u32)
                });
            let head_rms_p = GlmRmsParams {
                n_tok: hn as u32,
                d,
                x_stride: d,
                out_stride: d,
                act_quant: act_q,
                eps: cfg.rms_norm_eps,
                ..Default::default()
            };
            if stage_head_nax {
                self.ops.rms_norm_nax(&cmd, &x_head, &self.weights.output_norm, &h_v, &xh_v, head_rms_p)?;
            } else {
                self.ops.rms_norm(&cmd, &x_head, &self.weights.output_norm, &h_v, head_rms_p)?;
            }
            cmd.memory_barrier_buffers();

            let mut pending_disk_head = false;
            let exl3_x_rot_v = full_view(&self.scratch.exl3_x_rot);
            if let Some(head_exl3) = self.weights.output.to_exl3_mat(full_view(&self.scratch.logits), vocab) {
                let env_2s = std::env::var("LOOPY_GLIMMER_HEAD_2STAGE").ok();
                // On Qwen3, disable auto-H1B `top_m=64` shortlist by default (only enable when
                // `LOOPY_GLIMMER_HEAD_2STAGE=1` is explicitly set): full EXL3 `lm_head` gives
                // 100% bit-exact parity vs DFlash-2, avoids missing `</think>`, is faster, and
                // saves ~50 MiB GPU RAM. Keep Glimmer 30B default behavior untouched.
                let use_h1b = Self::exl3_use_h1b_shortlist(
                    cfg.is_qwen3(),
                    force_full_logits,
                    hn,
                    self.drafter.is_some(),
                    env_2s.as_deref(),
                );
                let h1b_exl3 = if use_h1b {
                    self.weights.output_1b.as_ref()
                } else {
                    None
                };
                if let Some(h1b) = h1b_exl3 {
                    let cand_ids_v = full_view(&self.scratch.cand_ids);
                    let cand_logits_v = full_view(&self.scratch.cand_logits);
                    let m_cand = h1b.n_tg * h1b.k_tg;
                    let top_m = std::env::var("LOOPY_GLIMMER_EXL3_HEAD_TOPM")
                        .ok()
                        .and_then(|v| v.trim().parse::<u32>().ok())
                        .unwrap_or(64)
                        .clamp(16, m_cand.min(256));
                    self.q4q.head_coarse_1b(
                        &cmd,
                        vocab,
                        d,
                        &h1b.w_bits,
                        &h1b.rnorm,
                        &h_v,
                        &cand_ids_v,
                        &cand_logits_v,
                        hn as u32,
                        d,
                        h1b.n_tg,
                        h1b.k_tg,
                    )?;
                    cmd.memory_barrier_buffers();
                    self.exl3.lm_head_shortlist_filtered_topk(
                        &cmd,
                        &head_exl3,
                        &h_v,
                        &exl3_x_rot_v,
                        &full_view(&self.scratch.exl3_shortlist_scratch),
                        d,
                        &cand_ids_v,
                        &cand_logits_v,
                        &full_view(&self.scratch.out_tok),
                        &full_view(&self.scratch.out_val),
                        m_cand,
                        top_m,
                        1,
                        hn as u32,
                        cfg.logit_scale,
                        cfg.final_logit_softcap,
                    )?;
                } else if !force_full_logits && hn <= 2 {
                    self.exl3.lm_head_argmax(
                        &cmd,
                        &head_exl3,
                        &h_v,
                        &exl3_x_rot_v,
                        &full_view(&self.scratch.exl3_head_argmax),
                        &full_view(&self.scratch.out_tok),
                        &full_view(&self.scratch.out_val),
                        d,
                        hn as u32,
                        cfg.logit_scale,
                        cfg.final_logit_softcap,
                    )?;
                } else {
                    let logits_v = full_view(&self.scratch.logits);
                    self.exl3.lm_head_full(&cmd, &head_exl3, &h_v, &exl3_x_rot_v, d, hn as u32)?;
                    cmd.memory_barrier_buffers();
                    self.ops.argmax(
                        &cmd,
                        &logits_v,
                        &full_view(&self.scratch.part_tok),
                        &full_view(&self.scratch.part_val),
                        &full_view(&self.scratch.out_tok),
                        &full_view(&self.scratch.out_val),
                        GlmArgmaxParams {
                            n_tok: hn as u32,
                            vocab,
                            stride: vocab,
                            n_tg: GLM_METAL_ARGMAX_TGS,
                            logit_scale: cfg.logit_scale,
                            softcap: cfg.final_logit_softcap,
                            ..Default::default()
                        },
                    )?;
                }
            } else if let (false, Some(h1b)) = (force_full_logits, &self.weights.output_1b) {
                if self.weights.output_disk_backed {
                    self.q4q.head_coarse_1b(
                        &cmd,
                        vocab,
                        d,
                        &h1b.w_bits,
                        &h1b.rnorm,
                        &h_v,
                        &full_view(&self.scratch.cand_ids),
                        &full_view(&self.scratch.cand_logits),
                        hn as u32,
                        d,
                        h1b.n_tg,
                        h1b.k_tg,
                    )?;
                    pending_disk_head = true;
                } else {
                    let w_exact = self.weights.output.to_q4_mat(full_view(&self.scratch.logits), vocab);
                    self.q4q.head_2stage_1b(
                        &cmd,
                        &w_exact,
                        &h1b.w_bits,
                        &h1b.rnorm,
                        &h_v,
                        &xh_v,
                        &full_view(&self.scratch.cand_ids),
                        &full_view(&self.scratch.cand_logits),
                        &full_view(&self.scratch.out_tok),
                        &full_view(&self.scratch.out_val),
                        hn as u32,
                        d,
                        h1b.n_tg,
                        h1b.k_tg,
                        1,
                        cfg.logit_scale,
                        cfg.final_logit_softcap,
                    )?;
                }
            } else {
                let logits_v = full_view(&self.scratch.logits);
                Self::dispatch_mats_ex(
                    &self.q4q,
                    &self.ink2q,
                    &self.exl3,
                    &exl3_x_rot_v,
                    &cmd,
                    &[(&self.weights.output, logits_v.clone(), vocab)],
                    &h_v,
                    Some(&xh_v),
                    d,
                    hn as u32,
                    &self.mat_mode,
                    self.mma_nsg,
                    stage_head_nax,
                )?;
                cmd.memory_barrier_buffers();

                self.ops.argmax(
                    &cmd,
                    &logits_v,
                    &full_view(&self.scratch.part_tok),
                    &full_view(&self.scratch.part_val),
                    &full_view(&self.scratch.out_tok),
                    &full_view(&self.scratch.out_val),
                    GlmArgmaxParams {
                        n_tok: hn as u32,
                        vocab,
                        stride: vocab,
                        n_tg: GLM_METAL_ARGMAX_TGS,
                        logit_scale: cfg.logit_scale,
                        softcap: cfg.final_logit_softcap,
                        ..Default::default()
                    },
                )?;
            }

            cmd.commit_and_wait()?;
            self.check_streamed_pass()?;
            if let Some(t0) = t_io_split {
                self.diag_target_io_ms.set(t0.elapsed().as_secs_f64() * 1e3);
            }
            if pending_disk_head {
                if defer_disk_head {
                    return Ok((Vec::new(), Vec::new()));
                }
                let _ = self.refine_head_from_disk(
                    &h_v,
                    &self.scratch.cand_ids,
                    &self.scratch.cand_logits,
                    &self.scratch.out_tok,
                    &self.scratch.out_val,
                    hn,
                    1,
                    cfg.logit_scale,
                    cfg.final_logit_softcap,
                )?;
            }
        } else {
            cmd.commit_and_wait()?;
            self.check_streamed_pass()?;
        }

        if hn == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let ot = self.scratch.out_tok.read_vec::<u32>(hn);
        let ov = self.scratch.out_val.read_vec::<f32>(hn);
        Ok((ot, ov))
    }

    fn check_streamed_pass(&self) -> Result<()> {
        self.weights.streamer().filter(|st| st.has_hw_io()).map_or(Ok(()), |st| st.check_pass())
    }

    /// Disk-backed Stage-2 + Stage-3 LM head refinement:
    /// 1. Shortlists ONLY the global top-M candidates per token by 1-bit coarse score (instead of
    ///    all 1,024 per-TG outputs — 8-16x fewer candidate rows with 100% exact argmax parity).
    /// 2. Serves hot vocabulary rows from an in-memory LRU cache (~10 MiB on iOS), `pread`ing only
    ///    cache misses in ascending file-offset order.
    /// 3. Computes exact quantized dot products directly on CPU against the unified shared `x_in`
    ///    buffer (parallelized across tokens when `n_tok >= 2`), eliminating the second Metal
    ///    command buffer and GPU-CPU round-trip completely!
    ///
    /// Returns `Some(lse_top_m)` (log-sum-exp over all `top_m` refined candidates per slot) when
    /// `top_k > 1` so the DFlash-2 tree builder can use true out-of-top-k tail probability mass.
    #[allow(clippy::too_many_arguments)]
    fn refine_head_from_disk(
        &self,
        x_in: &BufferView,
        cand_ids_buf: &Arc<MetalBuffer>,
        cand_vals_buf: &Arc<MetalBuffer>,
        out_tok_buf: &Arc<MetalBuffer>,
        out_val_buf: &Arc<MetalBuffer>,
        n_tok: usize,
        top_k: u32,
        logit_scale: f32,
        softcap: f32,
    ) -> Result<Option<Vec<f32>>> {
        let t_head = Instant::now();
        let h1b = self
            .weights
            .output_1b
            .as_ref()
            .ok_or_else(|| EngineError::Unsupported("refine_head_from_disk without output_1b".into()))?;
        let out_mat = &self.weights.output;
        let vocab = out_mat.rows;
        let d = out_mat.cols as usize;
        let m_cand = (h1b.n_tg * h1b.k_tg) as usize;
        let total = n_tok * m_cand;
        let k_want = (top_k as usize).clamp(1, 16);

        let (top_m_base, drafter_explicit) = if k_want == 1 {
            static TARGET_M: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let m = *TARGET_M.get_or_init(|| {
                std::env::var("LOOPY_GLIMMER_HEAD_TOPM")
                    .ok()
                    .and_then(|v| v.trim().parse().ok())
                    .unwrap_or(if cfg!(target_os = "ios") { 48 } else { 64 })
            });
            (m, true)
        } else {
            static DRAFTER_M: std::sync::OnceLock<(usize, bool)> = std::sync::OnceLock::new();
            *DRAFTER_M.get_or_init(|| match std::env::var("LOOPY_GLIMMER_DRAFTER_HEAD_TOPM")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
            {
                Some(v) => (v, true),
                None => (48, false),
            })
        };
        let top_m_floor = (k_want * 2).min(m_cand);
        let top_m_for_slot = |t: usize| -> usize {
            let m = if k_want > 1 && !drafter_explicit {
                // Shallow slots (0..4) dominate tree branching; deeper slots need fewer coarse
                // candidates, cutting `output.weight` `pread` misses & CPU dot-products ~30%.
                if t < 4 {
                    top_m_base
                } else if t < 8 {
                    top_m_base.min(36)
                } else {
                    top_m_base.min(28)
                }
            } else {
                top_m_base
            };
            m.max(top_m_floor).min(m_cand)
        };

        // Safety: the preceding command buffer has completed via commit_and_wait.
        let cand_ids = unsafe { &cand_ids_buf.as_slice::<u32>()[..total] };
        let cand_vals = unsafe { &cand_vals_buf.as_slice::<f32>()[..total] };
        let x_all = unsafe {
            let base_f32 = x_in.offset / 4;
            &x_in.buffer.as_slice::<f32>()[base_f32..base_f32 + n_tok * d]
        };

        // 1. Pick global top-M candidates per token by 1-bit coarse score.
        let mut per_tok_rows: Vec<Vec<u32>> = Vec::with_capacity(n_tok);
        let mut scratch_pairs: Vec<(u32, f32)> = Vec::with_capacity(m_cand);
        for t in 0..n_tok {
            let top_m = top_m_for_slot(t);
            scratch_pairs.clear();
            let base = t * m_cand;
            for i in 0..m_cand {
                let r = cand_ids[base + i];
                if r < vocab {
                    scratch_pairs.push((r, cand_vals[base + i]));
                }
            }
            if scratch_pairs.len() > top_m {
                scratch_pairs.select_nth_unstable_by(top_m, |a, b| {
                    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                });
                scratch_pairs.truncate(top_m);
            }
            let mut rows: Vec<u32> = scratch_pairs.iter().map(|&(r, _)| r).collect();
            rows.sort_unstable();
            rows.dedup();
            per_tok_rows.push(rows);
        }

        // 2. Fetch cache misses in parallel via `pread` (sorted by row index).
        let mut cache = self.scratch.head_row_cache.borrow_mut();
        let mut needed: Vec<u32> = per_tok_rows.iter().flat_map(|v| v.iter().copied()).collect();
        needed.sort_unstable();
        needed.dedup();
        let gguf = self
            .weights
            .gguf()
            .ok_or_else(|| EngineError::Unsupported("refine_head_from_disk requires GGUF".into()))?;
        let (staged, misses) = cache.load_parallel(&needed, &|r, dst| {
            out_mat.read_row_bytes(gguf, r as usize, dst)
        })?;
        self.diag_head_misses.set(self.diag_head_misses.get() + misses);

        // 3. Exact quantized dot products + top-k selection (+ exact top-M LSE) on CPU.
        let ggml_ty = out_mat.ggml_type;
        let cache_ref = &*cache;
        let staged_ref = &staged;
        let want_lse = k_want > 1;

        type TopKRes = ([(u32, f32); 16], usize, f32);
        let score_rows = |x_tok: &[f32], rows: &[u32]| -> Result<TopKRes> {
            let mut best = [(u32::MAX, f32::NEG_INFINITY); 16];
            let mut n_best = 0usize;
            // Track exact log-sum-exp over all refined rows in one streaming pass.
            let mut lse_max = f32::NEG_INFINITY;
            let mut lse_sum = 0.0f32;
            for &r in rows {
                let raw = cache_ref.row(staged_ref, r)?;
                let mut v = dot_row_f32_fast(ggml_ty, raw, x_tok)?;
                if logit_scale != 0.0 {
                    v *= logit_scale;
                }
                if softcap > 0.0 {
                    v = softcap * (v / softcap).tanh();
                }
                if want_lse && v.is_finite() {
                    if v > lse_max {
                        if lse_max.is_finite() {
                            lse_sum = lse_sum * (lse_max - v).exp() + 1.0;
                        } else {
                            lse_sum = 1.0;
                        }
                        lse_max = v;
                    } else {
                        lse_sum += (v - lse_max).exp();
                    }
                }
                if n_best < k_want
                    || v > best[n_best - 1].1
                    || (v == best[n_best - 1].1 && r < best[n_best - 1].0)
                {
                    let mut pos = n_best;
                    while pos > 0
                        && (v > best[pos - 1].1 || (v == best[pos - 1].1 && r < best[pos - 1].0))
                    {
                        pos -= 1;
                    }
                    let new_len = (n_best + 1).min(k_want);
                    if pos < new_len {
                        for j in (pos + 1..new_len).rev() {
                            best[j] = best[j - 1];
                        }
                        best[pos] = (r, v);
                    }
                    n_best = new_len;
                }
            }
            let lse = if want_lse && lse_sum > 0.0 && lse_max.is_finite() {
                lse_max + lse_sum.ln()
            } else {
                f32::NAN
            };
            Ok((best, n_best, lse))
        };

        let mut out_tok = vec![u32::MAX; n_tok * k_want];
        let mut out_val = vec![f32::NEG_INFINITY; n_tok * k_want];
        let mut lse_out = if want_lse { vec![f32::NAN; n_tok] } else { Vec::new() };
        let n_threads = cpu_pool_max_threads();

        if n_tok >= 2 {
            let nt_use = n_threads.min(n_tok);
            let out_tok_ptr = out_tok.as_mut_ptr() as usize;
            let out_val_ptr = out_val.as_mut_ptr() as usize;
            let lse_ptr = lse_out.as_mut_ptr() as usize;
            let first_err: std::sync::Mutex<Option<EngineError>> = std::sync::Mutex::new(None);
            parallel_for(n_tok, nt_use, |t| {
                match score_rows(&x_all[t * d..(t + 1) * d], &per_tok_rows[t]) {
                    Ok((best, _n_best, lse)) => {
                        // Safety: each token index `t` writes its own disjoint `[t*k_want .. (t+1)*k_want]`.
                        unsafe {
                            let tp = (out_tok_ptr as *mut u32).add(t * k_want);
                            let vp = (out_val_ptr as *mut f32).add(t * k_want);
                            for (j, &(tok_r, tok_v)) in best.iter().enumerate().take(k_want) {
                                *tp.add(j) = tok_r;
                                *vp.add(j) = tok_v;
                            }
                            if want_lse {
                                *(lse_ptr as *mut f32).add(t) = lse;
                            }
                        }
                    }
                    Err(e) => {
                        let mut g = first_err.lock().unwrap_or_else(|x| x.into_inner());
                        if g.is_none() {
                            *g = Some(e);
                        }
                    }
                }
            })?;
            if let Some(e) = first_err.into_inner().unwrap_or_else(|x| x.into_inner()) {
                return Err(e);
            }
        } else if n_tok == 1 {
            let rows0 = &per_tok_rows[0];
            if n_threads > 1 && rows0.len() >= 16 {
                let nt_use = n_threads.min(rows0.len() / 8).clamp(1, 8);
                let chunk = rows0.len().div_ceil(nt_use);
                let n_chunks = rows0.len().div_ceil(chunk);
                let mut partials = [([(u32::MAX, f32::NEG_INFINITY); 16], 0usize, f32::NAN); 8];
                let partials_ptr = partials.as_mut_ptr() as usize;
                let first_err: std::sync::Mutex<Option<EngineError>> = std::sync::Mutex::new(None);
                parallel_for(n_chunks, nt_use, |ci| {
                    let r0 = ci * chunk;
                    let r1 = (r0 + chunk).min(rows0.len());
                    match score_rows(&x_all[0..d], &rows0[r0..r1]) {
                        Ok(res) => unsafe {
                            *(partials_ptr as *mut ([(u32, f32); 16], usize, f32)).add(ci) = res;
                        },
                        Err(e) => {
                            let mut g = first_err.lock().unwrap_or_else(|x| x.into_inner());
                            if g.is_none() {
                                *g = Some(e);
                            }
                        }
                    }
                })?;
                if let Some(e) = first_err.into_inner().unwrap_or_else(|x| x.into_inner()) {
                    return Err(e);
                }
                let mut merged = [(u32::MAX, f32::NEG_INFINITY); 16];
                let mut n_merged = 0usize;
                let mut lse_max = f32::NEG_INFINITY;
                let mut lse_sum = 0.0f32;
                for &(best_c, nb_c, lse_c) in &partials[..n_chunks] {
                    if want_lse && lse_c.is_finite() {
                        if lse_c > lse_max {
                            if lse_max.is_finite() {
                                lse_sum = lse_sum * (lse_max - lse_c).exp() + 1.0;
                            } else {
                                lse_sum = 1.0;
                            }
                            lse_max = lse_c;
                        } else {
                            lse_sum += (lse_c - lse_max).exp();
                        }
                    }
                    for &(r, v) in &best_c[..nb_c] {
                        if n_merged < k_want
                            || v > merged[n_merged - 1].1
                            || (v == merged[n_merged - 1].1 && r < merged[n_merged - 1].0)
                        {
                            let mut pos = n_merged;
                            while pos > 0
                                && (v > merged[pos - 1].1 || (v == merged[pos - 1].1 && r < merged[pos - 1].0))
                            {
                                pos -= 1;
                            }
                            let new_len = (n_merged + 1).min(k_want);
                            if pos < new_len {
                                for j in (pos + 1..new_len).rev() {
                                    merged[j] = merged[j - 1];
                                }
                                merged[pos] = (r, v);
                            }
                            n_merged = new_len;
                        }
                    }
                }
                for j in 0..k_want {
                    out_tok[j] = merged[j].0;
                    out_val[j] = merged[j].1;
                }
                if want_lse && lse_sum > 0.0 && lse_max.is_finite() {
                    lse_out[0] = lse_max + lse_sum.ln();
                }
            } else {
                let (best, _nb, lse) = score_rows(&x_all[0..d], rows0)?;
                for j in 0..k_want {
                    out_tok[j] = best[j].0;
                    out_val[j] = best[j].1;
                }
                if want_lse {
                    lse_out[0] = lse;
                }
            }
        }

        out_tok_buf.write_slice(0, &out_tok);
        out_val_buf.write_slice(0, &out_val);
        let elapsed = t_head.elapsed().as_secs_f64();
        if k_want > 1 {
            self.diag_draft_head_secs.set(self.diag_draft_head_secs.get() + elapsed);
        } else {
            self.diag_target_head_secs.set(self.diag_target_head_secs.get() + elapsed);
        }
        Ok(if want_lse { Some(lse_out) } else { None })
    }

    #[inline]
    fn target_head_top_m(m_cand: usize) -> usize {
        static TARGET_M: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        (*TARGET_M.get_or_init(|| {
            std::env::var("LOOPY_GLIMMER_HEAD_TOPM")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(if cfg!(target_os = "ios") { 48 } else { 64 })
        }))
        .max(2)
        .min(m_cand)
    }

    /// Batch-prefetches `output.weight` rows for the likely-visited prefix nodes (`node_indices`)
    /// into `head_row_cache` in ONE parallel `load_parallel` pass so subsequent lazy
    /// `refine_target_node_from_disk` calls hit RAM with zero serial `pread` stalls.
    fn prefetch_target_nodes_from_disk(&self, node_indices: &[usize]) -> Result<()> {
        if node_indices.len() <= 1 {
            return Ok(());
        }
        let Some(h1b) = self.weights.output_1b.as_ref() else {
            return Ok(());
        };
        let t_head = Instant::now();
        let out_mat = &self.weights.output;
        let vocab = out_mat.rows;
        let m_cand = (h1b.n_tg * h1b.k_tg) as usize;
        let top_m = Self::target_head_top_m(m_cand);

        let mut needed: Vec<u32> = Vec::with_capacity(node_indices.len() * top_m);
        let mut scratch_pairs: Vec<(u32, f32)> = Vec::with_capacity(m_cand);
        let total_cands = unsafe { self.scratch.cand_ids.as_slice::<u32>() };
        let total_vals = unsafe { self.scratch.cand_logits.as_slice::<f32>() };
        for &node_idx in node_indices {
            let off = node_idx * m_cand;
            if off + m_cand > total_cands.len() {
                continue;
            }
            scratch_pairs.clear();
            for i in 0..m_cand {
                let r = total_cands[off + i];
                if r < vocab {
                    scratch_pairs.push((r, total_vals[off + i]));
                }
            }
            if scratch_pairs.len() > top_m {
                scratch_pairs.select_nth_unstable_by(top_m, |a, b| {
                    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                });
                scratch_pairs.truncate(top_m);
            }
            for &(r, _) in &scratch_pairs {
                needed.push(r);
            }
        }
        needed.sort_unstable();
        needed.dedup();
        let mut cache = self.scratch.head_row_cache.borrow_mut();
        if needed.len() <= cache.cap {
            if let Some(gguf) = self.weights.gguf() {
                let (_staged, misses) = cache.load_parallel(&needed, &|r, dst| {
                    out_mat.read_row_bytes(gguf, r as usize, dst)
                })?;
                self.diag_head_misses.set(self.diag_head_misses.get() + misses);
            }
        }
        self.diag_target_head_secs
            .set(self.diag_target_head_secs.get() + t_head.elapsed().as_secs_f64());
        Ok(())
    }

    /// Refines a single target verification node `node_idx` directly from the coarse shortlist
    /// left by a deferred-head GPU pass (`defer_disk_head = true`), avoiding `pread`s, cache
    /// evictions, and CPU dot products for unvisited tree/copy nodes (100% exact greedy parity).
    fn refine_target_node_from_disk(&self, node_idx: usize) -> Result<u32> {
        let t_head = Instant::now();
        let h1b = self.weights.output_1b.as_ref().ok_or_else(|| {
            EngineError::Unsupported("refine_target_node_from_disk without output_1b".into())
        })?;
        let cfg = self.weights.config();
        let out_mat = &self.weights.output;
        let vocab = out_mat.rows;
        let d = out_mat.cols as usize;
        let m_cand = (h1b.n_tg * h1b.k_tg) as usize;
        let top_m = Self::target_head_top_m(m_cand);

        let cand_off = node_idx * m_cand;
        // Safety: the preceding command buffer completed via commit_and_wait.
        let cand_ids = unsafe { &self.scratch.cand_ids.as_slice::<u32>()[cand_off..cand_off + m_cand] };
        let cand_vals =
            unsafe { &self.scratch.cand_logits.as_slice::<f32>()[cand_off..cand_off + m_cand] };
        let x_tok = unsafe { &self.scratch.h.as_slice::<f32>()[node_idx * d..(node_idx + 1) * d] };

        let mut scratch_pairs: Vec<(u32, f32)> = Vec::with_capacity(m_cand);
        for i in 0..m_cand {
            let r = cand_ids[i];
            if r < vocab {
                scratch_pairs.push((r, cand_vals[i]));
            }
        }
        if scratch_pairs.len() > top_m {
            scratch_pairs.select_nth_unstable_by(top_m, |a, b| {
                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            });
            scratch_pairs.truncate(top_m);
        }
        let mut rows: Vec<u32> = scratch_pairs.iter().map(|&(r, _)| r).collect();
        rows.sort_unstable();
        rows.dedup();

        let mut cache = self.scratch.head_row_cache.borrow_mut();
        let gguf = self
            .weights
            .gguf()
            .ok_or_else(|| EngineError::Unsupported("refine_target_node_from_disk requires GGUF".into()))?;
        let (staged, misses) = cache.load_parallel(&rows, &|r, dst| {
            out_mat.read_row_bytes(gguf, r as usize, dst)
        })?;
        self.diag_head_misses.set(self.diag_head_misses.get() + misses);

        let ggml_ty = out_mat.ggml_type;
        let logit_scale = cfg.logit_scale;
        let softcap = cfg.final_logit_softcap;
        let cache_ref = &*cache;
        let staged_ref = &staged;

        let score_slice = |slice: &[u32]| -> Result<(u32, f32)> {
            let mut best_r = u32::MAX;
            let mut best_v = f32::NEG_INFINITY;
            for &r in slice {
                let raw = cache_ref.row(staged_ref, r)?;
                let mut v = dot_row_f32_fast(ggml_ty, raw, x_tok)?;
                if logit_scale != 0.0 {
                    v *= logit_scale;
                }
                if softcap > 0.0 {
                    v = softcap * (v / softcap).tanh();
                }
                if v > best_v || (v == best_v && r < best_r) {
                    best_r = r;
                    best_v = v;
                }
            }
            Ok((best_r, best_v))
        };

        let n_threads = cpu_pool_max_threads();

        let (best_r, _) = if n_threads > 1 && rows.len() >= 16 {
            let nt_use = n_threads.min(rows.len() / 8).clamp(1, 8);
            let chunk = rows.len().div_ceil(nt_use);
            let n_chunks = rows.len().div_ceil(chunk);
            let mut partials = [(u32::MAX, f32::NEG_INFINITY); 8];
            let partials_ptr = partials.as_mut_ptr() as usize;
            let first_err: std::sync::Mutex<Option<EngineError>> = std::sync::Mutex::new(None);
            parallel_for(n_chunks, nt_use, |ci| {
                let r0 = ci * chunk;
                let r1 = (r0 + chunk).min(rows.len());
                match score_slice(&rows[r0..r1]) {
                    Ok(res) => unsafe {
                        *(partials_ptr as *mut (u32, f32)).add(ci) = res;
                    },
                    Err(e) => {
                        let mut g = first_err.lock().unwrap_or_else(|x| x.into_inner());
                        if g.is_none() {
                            *g = Some(e);
                        }
                    }
                }
            })?;
            if let Some(e) = first_err.into_inner().unwrap_or_else(|x| x.into_inner()) {
                return Err(e);
            }
            let mut best = (u32::MAX, f32::NEG_INFINITY);
            for &(r, v) in &partials[..n_chunks] {
                if v > best.1 || (v == best.1 && r < best.0) {
                    best = (r, v);
                }
            }
            best
        } else {
            score_slice(&rows)?
        };

        self.diag_target_head_secs
            .set(self.diag_target_head_secs.get() + t_head.elapsed().as_secs_f64());
        Ok(best_r)
    }

    /// Makes the single-stream target and drafter KV buffers large enough before slot 0 reaches `end`.
    /// Copies keep the context. SWA rings stop at window + one pass. They go on while `reuse_prefix`
    /// needs that to take back what follows its prompt, up to `ring_rollback` more, when there is
    /// memory for it. Rings that cannot be longer never fail a pass that would work without them.
    fn ensure_kv_capacity(&mut self, end: usize) -> Result<()> {
        if self.max_batch != 1 {
            return Ok(());
        }
        if self.warnings_seen != MEMORY_WARNINGS.load(std::sync::atomic::Ordering::Relaxed) {
            self.hold_rings_back("memory warning".into());
        } else if self.memory_low {
            // A ring that could not shrink gets another try.
            let _ = self.shrink_long_rings();
        }
        let mut plan = self.resize_plan(end, false);
        // Longer rings are useless once an entry that the rollback needs is gone, and an empty context has
        // nothing to take back: then `end` is the length of one that is about to be read from a file.
        if !self.memory_low && self.slot_seq_len[0] > 0 && self.rings_hold(self.turn_start) {
            let long = self.resize_plan(end, true);
            if long != plan {
                let need = self.resize_bytes(&long) + LONG_RING_RESERVE_BYTES;
                let free = self.weights.device().memory_headroom_bytes();
                if free >= need {
                    self.ring_limit = None;
                    plan = long;
                } else {
                    self.ring_limit = Some(format!("{} MiB free, {} needed", free >> 20, need.div_ceil(1 << 20)));
                }
            }
        }
        let Err(e) = self.resize_layers(&plan) else { return Ok(()) };
        // Give back all that can be spared and try again with what the next pass cannot do without.
        self.hold_rings_back(format!("out of memory: {e}"));
        self.resize_layers(&self.resize_plan(end, false))
    }

    /// Sizes of the target layers, followed by those of the drafter.
    fn context_layers(&self) -> Vec<ContextLayer> {
        let (sc, cfg) = (&self.scratch, self.weights.config());
        let mut out: Vec<_> = (0..sc.kv_cap_layer.len())
            .map(|il| ContextLayer {
                is_ring: cfg.layer_is_swa[il] && cfg.sliding_window > 0,
                rows: sc.kv_cap_layer[il],
                normal: sc.kv_max_cap_layer[il],
                long: sc.kv_long_cap_layer[il],
                row_bytes: self.kv_row_bytes(il),
            })
            .collect();
        if let Some(d) = self.drafter.as_ref() {
            out.extend((0..d.ctx_cap_layer.len()).map(|il| ContextLayer {
                is_ring: d.ctx_max_cap_layer[il] < d.ctx_cap,
                rows: d.ctx_cap_layer[il],
                normal: d.ctx_max_cap_layer[il],
                long: d.ctx_long_cap_layer[il],
                row_bytes: d.ctx_row_bytes(),
            }));
        }
        out
    }

    /// `(layer, rows)` to resize before slot 0 reaches `end`, with or without longer rings.
    fn resize_plan(&self, end: usize, long: bool) -> Vec<(usize, usize)> {
        let window = match self.weights.config().sliding_window {
            0 => self.opts.ctx_len,
            w => w,
        };
        let after_prompt = end.saturating_sub(self.turn_start);
        let plan = self.context_layers().into_iter().enumerate().filter_map(|(i, l)| {
            let (need, max) = match l.is_ring && long {
                true => (end.min(l.normal + after_prompt), l.long),
                false => (end, l.normal),
            };
            // A ring that is long already only grows further when it has to.
            let rows = grown_rows(l.rows, need, if need <= l.normal { l.normal } else { max }, window);
            (rows > l.rows).then_some((i, rows))
        });
        plan.collect()
    }

    /// Most bytes that carrying out `plan` adds at any time: a layer's old buffers go after its copy.
    fn resize_bytes(&self, plan: &[(usize, usize)]) -> usize {
        let layers = self.context_layers();
        let added: usize = plan.iter().map(|&(i, rows)| (rows - layers[i].rows) * layers[i].row_bytes).sum();
        added + plan.iter().map(|&(i, _)| layers[i].rows * layers[i].row_bytes).max().unwrap_or(0)
    }

    fn resize_layers(&mut self, plan: &[(usize, usize)]) -> Result<()> {
        plan.iter().try_for_each(|&(i, rows)| self.resize_layer(i, rows))
    }

    fn resize_layer(&mut self, i: usize, rows: usize) -> Result<()> {
        let (mut live, old) = (self.context_bytes(), self.context_layers()[i].rows);
        for bytes in self.layer_buffer_bytes(i) {
            live += bytes / old * rows;
            self.resize_faults.step(live)?;
        }
        self.resize_faults.step(live)?;
        match i.checked_sub(self.scratch.kv_cap_layer.len()) {
            None => self.resize_target_ring(i, rows),
            Some(il) => self.resize_drafter_ring(il, rows),
        }
    }

    /// Returns rings longer than their normal size to it, keeping the newest positions. A ring that
    /// cannot be copied stays as it is and does not stop the others, which free memory.
    fn shrink_long_rings(&mut self) -> Result<()> {
        let mut res = Ok(());
        for (i, l) in self.context_layers().into_iter().enumerate() {
            if l.rows > l.normal {
                res = res.and(self.resize_layer(i, l.normal));
            }
        }
        res
    }

    /// Whether every ring still holds what a pass at position `pos` attends to: the `sliding_window`
    /// positions up to its own.
    fn rings_hold(&self, pos: usize) -> bool {
        let first = |window: usize| if window > 0 { pos.saturating_sub(window) } else { 0 };
        first(self.weights.config().sliding_window) >= self.kv_low
            && self.drafter.as_ref().is_none_or(|d| first(d.weights.config().sliding_window) >= d.ctx_low)
    }

    /// Bytes per position of target layer `il`: K, V and their quantization scales
    /// (including extra per-pass Core KV buffers when a v5 loop sidecar is loaded).
    fn kv_row_bytes(&self, il: usize) -> usize {
        let cfg = self.weights.config();
        let base = if self.scratch.kv_q4_layer[il] {
            let n_groups = cfg.kv_dim() / GLM_KV_Q4_GROUP;
            cfg.kv_dim() + cfg.kv_dim() / 2 + n_groups * 6
        } else if self.scratch.kv_q8_layer[il] {
            2 * cfg.kv_dim() + 4 * cfg.n_kv_heads
        } else {
            4 * cfg.kv_dim()
        };
        let mult = match self.loop_scratch.as_ref() {
            Some(lsc) if lsc.core_offset(il).is_some() => 1 + lsc.extra_passes(),
            _ => 1,
        };
        base * mult
    }

    fn resize_target_ring(&mut self, il: usize, cap: usize) -> Result<()> {
        let cfg = self.weights.config();
        let (kv_dim, heads, is_swa) = (cfg.kv_dim(), cfg.n_kv_heads, cfg.layer_is_swa[il]);
        let end = self.slot_seq_len[0];
        let low = if is_swa { self.kv_low } else { 0 };
        let sc = &mut self.scratch;
        let (k_row, v_row, ks_row, vs_row) = if sc.kv_q4_layer[il] {
            let n_groups = kv_dim / GLM_KV_Q4_GROUP;
            (kv_dim, kv_dim / 2, n_groups * 2, n_groups * 4)
        } else if sc.kv_q8_layer[il] {
            (kv_dim, kv_dim, heads * 2, heads * 2)
        } else {
            (kv_dim * 2, kv_dim * 2, 0, 0)
        };
        let mut bufs: Vec<(&mut Arc<MetalBuffer>, usize)> = vec![(&mut sc.kv_k[il], k_row), (&mut sc.kv_v[il], v_row)];
        if ks_row > 0 {
            bufs.extend(sc.kv_ks[il].as_mut().map(|b| (b, ks_row)));
            bufs.extend(sc.kv_vs[il].as_mut().map(|b| (b, vs_row)));
        }
        let sc_old: usize = bufs.iter().map(|(b, _)| b.len()).sum();
        let mut lsc_old = 0usize;
        if let Some(lsc) = self.loop_scratch.as_mut() {
            if let Some(c) = lsc.core_offset(il) {
                for pass_kv in &mut lsc.per_pass_kv {
                    lsc_old += pass_kv.kv_k[c].len() + pass_kv.kv_v[c].len();
                    bufs.push((&mut pass_kv.kv_k[c], k_row));
                    bufs.push((&mut pass_kv.kv_v[c], v_row));
                    if ks_row > 0 {
                        if let Some(b) = pass_kv.kv_ks[c].as_mut() {
                            lsc_old += b.len();
                            bufs.push((b, ks_row));
                        }
                        if let Some(b) = pass_kv.kv_vs[c].as_mut() {
                            lsc_old += b.len();
                            bufs.push((b, vs_row));
                        }
                    }
                }
            }
        }
        let keep = low.max(end.saturating_sub(cap))..end;
        let _ = resize_ring(self.weights.device(), self.opts.shared_kv, &format!("glm_kv_{il}"), bufs, sc.kv_cap_layer[il], cap, keep)?;
        let sc_new = sc.kv_k[il].len()
            + sc.kv_v[il].len()
            + sc.kv_ks[il].as_ref().map_or(0, |b| b.len())
            + sc.kv_vs[il].as_ref().map_or(0, |b| b.len());
        sc.total_bytes = sc.total_bytes + sc_new - sc_old;
        if let Some(lsc) = self.loop_scratch.as_mut() {
            if let Some(c) = lsc.core_offset(il) {
                let lsc_new: usize = lsc
                    .per_pass_kv
                    .iter()
                    .map(|p| {
                        p.kv_k[c].len()
                            + p.kv_v[c].len()
                            + p.kv_ks[c].as_ref().map_or(0, |b| b.len())
                            + p.kv_vs[c].as_ref().map_or(0, |b| b.len())
                    })
                    .sum();
                lsc.total_bytes = lsc.total_bytes + lsc_new - lsc_old;
            }
        }
        sc.kv_cap_layer[il] = cap;
        sc.kv_slot_stride[il] = (cap * kv_dim) as u32;
        if is_swa {
            self.kv_low = self.kv_low.max(end.saturating_sub(cap));
        }
        Ok(())
    }

    fn resize_drafter_ring(&mut self, il: usize, cap: usize) -> Result<()> {
        let Some(d) = self.drafter.as_mut() else { return Ok(()) };
        let dcfg = d.weights.config();
        let (kv_dim, heads) = (dcfg.kv_dim(), dcfg.n_kv_heads);
        let eb = if d.ctx_kv_q8 { 1 } else { 2 };
        let mut bufs = vec![(&mut d.ctx_k[il], kv_dim * eb), (&mut d.ctx_v[il], kv_dim * eb)];
        bufs.extend(d.ctx_ks[il].as_mut().map(|b| (b, heads * 2)));
        bufs.extend(d.ctx_vs[il].as_mut().map(|b| (b, heads * 2)));
        let first = d.n_ctx.saturating_sub(cap);
        let keep = d.ctx_low.max(first).min(d.n_ctx)..d.n_ctx;
        let (old, new) = resize_ring(self.weights.device(), self.opts.shared_kv, &format!("dfl_ctx_{il}"), bufs, d.ctx_cap_layer[il], cap, keep)?;
        d.total_bytes = d.total_bytes + new - old;
        d.ctx_cap_layer[il] = cap;
        d.ctx_low = d.ctx_low.max(first);
        Ok(())
    }

    /// Sizes of the K and V buffers of layer `i` of `context_layers`, and of their scales.
    fn layer_buffer_bytes(&self, i: usize) -> Vec<usize> {
        let sc = &self.scratch;
        if let (Some(il), Some(d)) = (i.checked_sub(sc.kv_k.len()), &self.drafter) {
            return [Some(&d.ctx_k[il]), Some(&d.ctx_v[il]), d.ctx_ks[il].as_ref(), d.ctx_vs[il].as_ref()]
                .into_iter()
                .flatten()
                .map(|b| b.len())
                .collect();
        }
        let mut out: Vec<usize> = [Some(&sc.kv_k[i]), Some(&sc.kv_v[i]), sc.kv_ks[i].as_ref(), sc.kv_vs[i].as_ref()]
            .into_iter()
            .flatten()
            .map(|b| b.len())
            .collect();
        if let Some(lsc) = &self.loop_scratch {
            if let Some(c) = lsc.core_offset(i) {
                for pass_kv in &lsc.per_pass_kv {
                    out.extend(
                        [
                            Some(&pass_kv.kv_k[c]),
                            Some(&pass_kv.kv_v[c]),
                            pass_kv.kv_ks[c].as_ref(),
                            pass_kv.kv_vs[c].as_ref(),
                        ]
                        .into_iter()
                        .flatten()
                        .map(|b| b.len()),
                    );
                }
            }
        }
        out
    }

    /// Size of the K and V buffers of the target and the drafter.
    #[doc(hidden)]
    pub fn context_bytes(&self) -> usize {
        (0..self.context_layers().len()).flat_map(|i| self.layer_buffer_bytes(i)).sum()
    }

    /// Records that slot 0 entries below `end` are about to be written, whether or not they are kept.
    fn note_target_write(&mut self, end: usize) {
        let cfg = self.weights.config();
        if cfg.sliding_window == 0 {
            return;
        }
        let caps = self.scratch.kv_cap_layer.iter().zip(&cfg.layer_is_swa);
        if let Some(cap) = caps.filter(|(_, &swa)| swa).map(|(&c, _)| c).min() {
            self.kv_low = self.kv_low.max(end.saturating_sub(cap));
        }
    }

    /// `note_target_write` for the drafter context.
    fn note_drafter_write(&mut self, end: usize) {
        if let Some(d) = self.drafter.as_mut() {
            if let (Some(&cap), true) = (d.ctx_cap_layer.iter().min(), end <= d.ctx_cap) {
                d.ctx_low = d.ctx_low.max(end.saturating_sub(cap));
            }
        }
    }

    /// K and V of every target and drafter layer for the slot 0 positions `pos`, for tests. One entry per
    /// buffer: its name and `pos.len()` rows. The rings must still hold these positions.
    #[doc(hidden)]
    pub fn context_rows(&self, pos: std::ops::Range<usize>) -> Result<Vec<(String, Vec<Vec<f32>>)>> {
        let read = |name: String, buf: &MetalBuffer, scale: Option<&MetalBuffer>, cap: usize, heads: usize, dim: usize| {
            let dev = self.weights.device();
            let copy = |b: &MetalBuffer, row: usize| -> Result<Vec<u8>> {
                let out = dev.alloc_shared_zeroed(pos.len() * row, None)?;
                let runs = ring_runs(cap, pos.end, pos.clone());
                dev.copy_regions(&runs.iter().map(|&(src, dst, n)| (b, src * row, &*out, (dst - pos.start) * row, n * row)).collect::<Vec<_>>())?;
                Ok(out.read_vec::<u8>(pos.len() * row))
            };
            let halves = |b: Vec<u8>| -> Vec<f32> { b.as_chunks::<2>().0.iter().map(|c| half::f16::from_le_bytes(*c).to_f32()).collect() };
            let vals: Vec<f32> = match scale {
                None => halves(copy(buf, dim * 2)?),
                Some(sb) => {
                    let sc = halves(copy(sb, heads * 2)?);
                    copy(buf, dim)?.iter().enumerate().map(|(i, &b)| f32::from(b as i8) * sc[i / (dim / heads)]).collect()
                }
            };
            Ok((name, vals.chunks(dim).map(<[f32]>::to_vec).collect()))
        };
        let (sc, cfg) = (&self.scratch, self.weights.config());
        let mut out: Vec<Result<_>> = Vec::new();
        for il in 0..sc.kv_k.len() {
            let (cap, heads, dim) = (sc.kv_cap_layer[il], cfg.n_kv_heads, cfg.kv_dim());
            out.push(read(format!("target K{il}"), &sc.kv_k[il], sc.kv_ks[il].as_deref(), cap, heads, dim));
            out.push(read(format!("target V{il}"), &sc.kv_v[il], sc.kv_vs[il].as_deref(), cap, heads, dim));
        }
        if let Some(d) = self.drafter.as_ref() {
            let cfg = d.weights.config();
            for il in 0..d.ctx_k.len() {
                let (cap, heads, dim) = (d.ctx_cap_layer[il], cfg.n_kv_heads, cfg.kv_dim());
                out.push(read(format!("drafter K{il}"), &d.ctx_k[il], d.ctx_ks[il].as_deref(), cap, heads, dim));
                out.push(read(format!("drafter V{il}"), &d.ctx_v[il], d.ctx_vs[il].as_deref(), cap, heads, dim));
            }
        }
        out.into_iter().collect()
    }

    /// Positions the smallest SWA ring of slot 0 can hold (the context length without SWA layers).
    pub fn ring_capacity(&self) -> usize {
        let swa = &self.weights.config().layer_is_swa;
        let caps = self.scratch.kv_cap_layer.iter().zip(swa).filter(|(_, &s)| s).map(|(&c, _)| c);
        caps.min().unwrap_or(self.opts.ctx_len)
    }

    /// Forward `tokens` into slot `slot` (contiguous, advancing `slot_seq_len[slot]`).
    pub fn forward_slot(&mut self, slot: usize, tokens: &[u32], head: HeadMode) -> Result<(Vec<u32>, Vec<f32>)> {
        self.forward_slot_inner(slot, tokens, head, false)
    }

    fn forward_slot_coarse(&mut self, slot: usize, tokens: &[u32]) -> Result<()> {
        let _ = self.forward_slot_inner(slot, tokens, HeadMode::All, true)?;
        Ok(())
    }

    fn forward_slot_inner(
        &mut self,
        slot: usize,
        tokens: &[u32],
        head: HeadMode,
        defer_disk_head: bool,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        if slot >= self.max_batch || tokens.is_empty() || tokens.len() > self.opts.max_tok {
            return Err(EngineError::InvalidArgument(format!(
                "forward_slot: slot={slot}, len={}, max_tok={}",
                tokens.len(),
                self.opts.max_tok
            )));
        }
        if self.slot_seq_len[slot] + tokens.len() > self.opts.ctx_len {
            return Err(EngineError::InvalidArgument(format!(
                "context length exceeded: pos={} > ctx_len={}",
                self.slot_seq_len[slot] + tokens.len(),
                self.opts.ctx_len
            )));
        }
        if slot == 0 {
            self.ensure_kv_capacity(self.slot_seq_len[0] + tokens.len())?;
            self.note_target_write(self.slot_seq_len[0] + tokens.len());
        }
        let max_k = (self.slot_seq_len[slot] + tokens.len()) as u32;
        let capture_taps = slot == 0 && !self.tap_layers.is_empty();
        let res = self.run_target_pass_ex(
            tokens,
            slot,
            0,
            head,
            max_k,
            capture_taps,
            defer_disk_head,
        )?;
        self.slot_seq_len[slot] += tokens.len();
        if slot == 0 {
            self.history.extend_from_slice(tokens);
            self.tree_pending_n = 0;
        }
        Ok(res)
    }

    /// Forward a tree on slot 0 without committing KV. The whole tree, including the anchor,
    /// must fit in both target scratch and the tree metadata.
    pub fn forward_tree(&mut self, tokens: &[u32], parents: &[u8]) -> Result<(Vec<u32>, Vec<f32>)> {
        self.forward_tree_inner(tokens, parents, false)
    }

    fn forward_tree_coarse(&mut self, tokens: &[u32], parents: &[u8]) -> Result<()> {
        let _ = self.forward_tree_inner(tokens, parents, true)?;
        Ok(())
    }

    fn forward_tree_inner(
        &mut self,
        tokens: &[u32],
        parents: &[u8],
        defer_disk_head: bool,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let n = tokens.len();
        validate_tree_len(n, parents.len(), self.opts.max_tok)?;
        let mut depth = vec![0u8; n];
        let mut anc = vec![0u32; 64 * GLM_METAL_TREE_DEPTH];
        let mut max_d = 0usize;
        anc[0] = 0;
        for i in 1..n {
            let p = parents[i] as usize;
            if p >= i {
                return Err(EngineError::InvalidArgument(format!(
                    "forward_tree: invalid parent {p} for node {i}"
                )));
            }
            let d = depth[p] as usize + 1;
            if d >= GLM_METAL_TREE_DEPTH {
                return Err(EngineError::InvalidArgument(format!(
                    "forward_tree: depth {d} >= {GLM_METAL_TREE_DEPTH}"
                )));
            }
            depth[i] = d as u8;
            for j in 0..d {
                anc[i * GLM_METAL_TREE_DEPTH + j] = anc[p * GLM_METAL_TREE_DEPTH + j];
            }
            anc[i * GLM_METAL_TREE_DEPTH + d] = i as u32;
            max_d = max_d.max(d);
        }
        if self.slot_seq_len[0] + max_d + 1 > self.opts.ctx_len {
            return Err(EngineError::InvalidArgument(format!(
                "context length exceeded: pos={} > ctx_len={}",
                self.slot_seq_len[0] + max_d + 1,
                self.opts.ctx_len
            )));
        }

        let depth_u32: Vec<u32> = depth.iter().map(|&d| d as u32).collect();
        self.scratch.meta.write_slice(0, &depth_u32);
        self.scratch.meta.write_slice(64 * 4, &anc[..n * GLM_METAL_TREE_DEPTH]);

        let max_k = (self.slot_seq_len[0] + max_d + 1) as u32;
        let capture_taps = !self.tap_layers.is_empty();
        let res = self.run_target_pass_ex(
            tokens,
            0,
            2,
            HeadMode::All,
            max_k,
            capture_taps,
            defer_disk_head,
        )?;
        self.tree_pending_n = n;
        self.tree_parents = parents.to_vec();
        self.tree_depth = depth;
        Ok(res)
    }

    /// Encodes `tree_commit` KV copies into an active `CommandBatch` (`scratch.keep` already written).
    fn encode_tree_commit(&self, cmd: &CommandBatch<'_>, n_keep: usize, pos0: u32) -> Result<()> {
        let cfg = self.weights.config();
        let kv_dim = cfg.kv_dim() as u32;
        let keep_v = full_view(&self.scratch.keep);
        for il in 0..cfg.n_layers {
            let kv_cap = if cfg.layer_is_swa[il] {
                self.scratch.kv_cap_layer[il] as u32
            } else {
                0
            };
            let p = GlmTreeCommitParams {
                n_keep: n_keep as u32,
                kv_dim,
                pos0,
                _pad0: 0,
                kv_cap,
                ..Default::default()
            };
            if self.scratch.kv_q4_layer[il] {
                self.ops.tree_commit_q4(
                    cmd,
                    &full_view(&self.scratch.node_k[il]),
                    &full_view(&self.scratch.node_v[il]),
                    &full_view(self.scratch.node_ks[il].as_ref().unwrap()),
                    &full_view(self.scratch.node_vs[il].as_ref().unwrap()),
                    &full_view(&self.scratch.kv_k[il]),
                    &full_view(&self.scratch.kv_v[il]),
                    &full_view(self.scratch.kv_ks[il].as_ref().unwrap()),
                    &full_view(self.scratch.kv_vs[il].as_ref().unwrap()),
                    &full_view(self.scratch.kv_sink_k[il].as_ref().unwrap()),
                    &full_view(self.scratch.kv_sink_v[il].as_ref().unwrap()),
                    &keep_v,
                    cfg.n_kv_heads as u32,
                    GLM_KV_Q4_SINKS,
                    p,
                )?;
            } else if self.scratch.kv_q8_layer[il] {
                self.ops.tree_commit_q8(
                    cmd,
                    &full_view(&self.scratch.node_k[il]),
                    &full_view(&self.scratch.node_v[il]),
                    &full_view(self.scratch.node_ks[il].as_ref().unwrap()),
                    &full_view(self.scratch.node_vs[il].as_ref().unwrap()),
                    &full_view(&self.scratch.kv_k[il]),
                    &full_view(&self.scratch.kv_v[il]),
                    &full_view(self.scratch.kv_ks[il].as_ref().unwrap()),
                    &full_view(self.scratch.kv_vs[il].as_ref().unwrap()),
                    &keep_v,
                    cfg.n_kv_heads as u32,
                    p,
                )?;
            } else {
                self.ops.tree_commit(
                    cmd,
                    &full_view(&self.scratch.node_k[il]),
                    &full_view(&self.scratch.node_v[il]),
                    &full_view(&self.scratch.kv_k[il]),
                    &full_view(&self.scratch.kv_v[il]),
                    &keep_v,
                    p,
                )?;
            }
        }
        if let Some(lsc) = &self.loop_scratch {
            for pass_kv in &lsc.per_pass_kv {
                for il in lsc.core_start..lsc.core_end {
                    let c = il - lsc.core_start;
                    let kv_cap = if cfg.layer_is_swa[il] {
                        self.scratch.kv_cap_layer[il] as u32
                    } else {
                        0
                    };
                    let p = GlmTreeCommitParams {
                        n_keep: n_keep as u32,
                        kv_dim,
                        pos0,
                        _pad0: 0,
                        kv_cap,
                        ..Default::default()
                    };
                    if self.scratch.kv_q4_layer[il] {
                        self.ops.tree_commit_q4(
                            cmd,
                            &full_view(&pass_kv.node_k[c]),
                            &full_view(&pass_kv.node_v[c]),
                            &full_view(pass_kv.node_ks[c].as_ref().unwrap()),
                            &full_view(pass_kv.node_vs[c].as_ref().unwrap()),
                            &full_view(&pass_kv.kv_k[c]),
                            &full_view(&pass_kv.kv_v[c]),
                            &full_view(pass_kv.kv_ks[c].as_ref().unwrap()),
                            &full_view(pass_kv.kv_vs[c].as_ref().unwrap()),
                            &full_view(pass_kv.kv_sink_k[c].as_ref().unwrap()),
                            &full_view(pass_kv.kv_sink_v[c].as_ref().unwrap()),
                            &keep_v,
                            cfg.n_kv_heads as u32,
                            GLM_KV_Q4_SINKS,
                            p,
                        )?;
                    } else if self.scratch.kv_q8_layer[il] {
                        self.ops.tree_commit_q8(
                            cmd,
                            &full_view(&pass_kv.node_k[c]),
                            &full_view(&pass_kv.node_v[c]),
                            &full_view(pass_kv.node_ks[c].as_ref().unwrap()),
                            &full_view(pass_kv.node_vs[c].as_ref().unwrap()),
                            &full_view(&pass_kv.kv_k[c]),
                            &full_view(&pass_kv.kv_v[c]),
                            &full_view(pass_kv.kv_ks[c].as_ref().unwrap()),
                            &full_view(pass_kv.kv_vs[c].as_ref().unwrap()),
                            &keep_v,
                            cfg.n_kv_heads as u32,
                            p,
                        )?;
                    } else {
                        self.ops.tree_commit(
                            cmd,
                            &full_view(&pass_kv.node_k[c]),
                            &full_view(&pass_kv.node_v[c]),
                            &full_view(&pass_kv.kv_k[c]),
                            &full_view(&pass_kv.kv_v[c]),
                            &keep_v,
                            p,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Starts a command batch for drafter / tree-commit work.
    /// When both target and drafter fit inside the device working set (e.g. `44/52 + DFlash-2`
    /// = 7.72 GiB <= 8.00 GiB on iPhone 17 Pro), co-attach both residency sets so iOS Metal never
    /// cross-evicts target weights during drafting or drafter weights during target passes.
    /// When total exceeds the working set (e.g. `52/52 + DFlash-2` = 8.53 GiB on 8 GiB iPhone)
    /// and the head is disk-backed, only bind `dfl.weights.residency()` (which includes `output_1b`).
    fn begin_drafter_cmd(&self, label: &str) -> Result<CommandBatch<'_>> {
        let dfl_rs = self.drafter.as_ref().and_then(|d| d.weights.residency());
        if let Some(lr) = self.weights.layer_residency() {
            // Keeps the pinned target weights from being evicted to make room for the drafter.
            let cmd = CommandBatch::begin(self.weights.device(), dfl_rs, Some(label))?;
            lr.use_pinned(&cmd);
            return Ok(cmd);
        }
        if self.weights.output_disk_backed && !self.residency_sets_fit_together() {
            Ok(CommandBatch::begin(self.weights.device(), dfl_rs, Some(label))?)
        } else {
            let mut cmd = CommandBatch::begin(self.weights.device(), self.weights.residency(), Some(label))?;
            if let Some(rs) = dfl_rs {
                cmd.add_residency_set(rs);
            }
            Ok(cmd)
        }
    }

    /// Commits the accepted tree path (`keep` node indices, root first) into slot 0 KV cache.
    pub fn tree_commit(&mut self, keep: &[u32], accepted_tokens: &[u32]) -> Result<()> {
        if self.tree_pending_n == 0 || keep.is_empty() || keep.len() != accepted_tokens.len() {
            return Err(EngineError::InvalidArgument("tree_commit: invalid keep slice".into()));
        }
        let n_keep = keep.len();
        let pos0 = self.slot_seq_len[0];
        self.ensure_kv_capacity(pos0 + n_keep)?;
        self.note_target_write(pos0 + n_keep);
        self.note_drafter_write(pos0 + n_keep);
        self.scratch.keep.write_slice(0, keep);

        let mut cmd = self.begin_drafter_cmd("glm_tree_commit")?;
        self.encode_tree_commit(&cmd, n_keep, pos0 as u32)?;
        if self.drafter.is_some() {
            cmd.memory_barrier_buffers();
            self.encode_inject_drafter_selected(&mut cmd, keep, pos0, false)?;
        }
        cmd.commit_and_wait()?;

        self.slot_seq_len[0] += n_keep;
        self.history.extend_from_slice(accepted_tokens);
        self.tree_pending_n = 0;
        if let Some(dfl) = self.drafter.as_mut() {
            if pos0 + n_keep <= dfl.ctx_cap {
                dfl.n_ctx = pos0 + n_keep;
            }
            if let Some(st) = dfl.weights.streamer() {
                st.mark_gpu_idle();
            }
        }
        Ok(())
    }

    /// Multi-user batched decode step: advances each `(slot, token)` pair by 1 token in one pass.
    pub fn step_batch(&mut self, slot_tokens: &[(usize, u32)]) -> Result<Vec<(usize, u32)>> {
        let n = slot_tokens.len();
        if n == 0 || n > self.max_batch {
            return Err(EngineError::InvalidArgument(format!(
                "step_batch: n={n}, max_batch={}",
                self.max_batch
            )));
        }
        if n == 1 {
            let (sl, tok) = slot_tokens[0];
            let (ot, _) = self.forward_slot(sl, &[tok], HeadMode::All)?;
            return Ok(vec![(sl, ot[0])]);
        }
        let mut seen = 0u64;
        let mut max_k = 0usize;
        let mut slots_u32 = vec![0u32; n];
        let mut pos_u32 = vec![0u32; n];
        let mut toks = Vec::with_capacity(n);
        for (i, &(sl, tok)) in slot_tokens.iter().enumerate() {
            if sl >= self.max_batch || (seen & (1u64 << sl)) != 0 {
                return Err(EngineError::InvalidArgument(format!(
                    "step_batch: invalid or duplicate slot {sl}"
                )));
            }
            seen |= 1u64 << sl;
            let pos = self.slot_seq_len[sl];
            if pos + 1 > self.opts.ctx_len {
                return Err(EngineError::InvalidArgument(format!(
                    "context length exceeded: pos={} > ctx_len={}",
                    pos + 1,
                    self.opts.ctx_len
                )));
            }
            if sl == 0 {
                self.note_target_write(pos + 1);
            }
            slots_u32[i] = sl as u32;
            pos_u32[i] = pos as u32;
            toks.push(tok);
            max_k = max_k.max(pos + 1);
        }
        self.scratch.meta.write_slice(0, &slots_u32);
        self.scratch.meta.write_slice(64 * 4, &pos_u32);

        let (ot, _) = self.run_target_pass(&toks, 0, 1, HeadMode::All, max_k as u32, false)?;
        let mut out = Vec::with_capacity(n);
        for (i, &(sl, _)) in slot_tokens.iter().enumerate() {
            self.slot_seq_len[sl] += 1;
            out.push((sl, ot[i]));
        }
        Ok(out)
    }

    /// Runs up to `max_tok` prompt tokens on slot 0 without predicting, so that a caller can check for
    /// cancellation between the chunks of a long prompt.
    pub fn feed(&mut self, tokens: &[u32]) -> Result<()> {
        let pos = self.slot_seq_len[0];
        self.forward_slot(0, tokens, HeadMode::None)?;
        if self.drafter.is_some() {
            self.inject_drafter_contiguous(tokens.len(), pos)?;
        }
        Ok(())
    }

    /// Prefill a prompt into `slot`, returning the first predicted token.
    pub fn prefill_slot(&mut self, slot: usize, prompt: &[u32]) -> Result<u32> {
        if prompt.is_empty() {
            return Err(EngineError::InvalidArgument("prefill_slot: empty prompt".into()));
        }
        let chunk = self.opts.max_tok;
        let mut offset = 0usize;
        let mut last_tok = 0u32;
        while offset < prompt.len() {
            let end = (offset + chunk).min(prompt.len());
            let is_last = end == prompt.len();
            let head = if is_last { HeadMode::Last } else { HeadMode::None };
            let pos_before = self.slot_seq_len[slot];
            let (ot, _) = self.forward_slot(slot, &prompt[offset..end], head)?;
            if slot == 0 && self.drafter.is_some() {
                self.inject_drafter_contiguous(end - offset, pos_before)?;
            }
            if is_last {
                last_tok = ot[0];
            }
            offset = end;
        }
        Ok(last_tok)
    }

    pub fn prefill(&mut self, prompt: &[u32]) -> Result<u32> {
        self.prefill_slot(0, prompt)
    }

    /// Encodes DFlash-2 tap injection from `taps_src` (`[n][fc_in]`) into `ctx_k/v[pos0..pos0+n]`.
    /// When `release_fc_for_draft` is true and `fc.weight` is streamed via HW IO, immediately
    /// releases staging slot 0 after `fc` completes and starts prefetching the next drafter layer
    /// in parallel with `enc_norm` + 5x `wk`/`wv` + `qk_norm_rope`.
    fn encode_inject_drafter_from(
        &self,
        cmd: &mut CommandBatch<'_>,
        taps_src: &BufferView,
        n: usize,
        pos0: usize,
        release_fc_for_draft: bool,
    ) -> Result<()> {
        let Some(dfl) = self.drafter.as_ref() else {
            return Ok(());
        };
        if n == 0 || pos0 + n > dfl.ctx_cap {
            return Ok(());
        }
        let dcfg = dfl.weights.config();
        let d = dcfg.hidden_size as u32;
        let fc_in = dcfg.fc_in() as u32;
        let kv_dim = dcfg.kv_dim() as u32;
        let act_q = act_code(self.opts.drafter_act);

        let dfl_xh_v = dfl.xh.clone();
        let fused_v = dfl.fused.clone();
        let h_v = full_view(&self.scratch.h);
        let k_v = dfl.inj_k.clone();
        let v_v = dfl.inj_v.clone();
        let rope_v = full_view(&dfl.rope_freq);

        // Process in chunks of <= 64 tokens so `dfl.xh` (4.2 MiB) enables fast `mmh` for fc & wk/wv!
        let mut off = 0usize;
        let fc_mat_owned: Option<GlimmerMat> = if let Some(st) = dfl.weights.streamer() {
            if st.fc.is_some() {
                if st.has_hw_io() {
                    let io_ev = st.io_done_event().unwrap();
                    if st.slot_item(0) == Some(DflStreamItem::Fc) {
                        if let Some(ev) = st.take_pending_io(0) {
                            cmd.encode_wait_event(io_ev, ev)?;
                        }
                    } else {
                        let ev = st.enqueue_hw_load_bg(DflStreamItem::Fc, 0).unwrap();
                        cmd.encode_wait_event(io_ev, ev)?;
                        let _ = st.take_pending_io(0);
                    }
                } else {
                    st.load_item_cpu(dfl.weights.gguf(), dfl.weights.pack(), DflStreamItem::Fc, 0)?;
                }
                st.fc_view(0)
            } else {
                None
            }
        } else {
            None
        };
        let fc_mat = fc_mat_owned.as_ref().unwrap_or(&dfl.weights.fc);
        let exl3_x_rot_v = full_view(&self.scratch.exl3_x_rot);
        while off < n {
            let cnt = (n - off).min(64);
            let cnt_u32 = cnt as u32;
            let src_chunk = BufferView {
                buffer: taps_src.buffer.clone(),
                offset: taps_src.offset + off * (fc_in as usize) * 4,
                len: cnt * (fc_in as usize) * 4,
            };

            Self::dispatch_mats(
                &self.q4q,
                &self.ink2q,
                &self.exl3,
                &exl3_x_rot_v,
                cmd,
                &[(fc_mat, h_v.clone(), d)],
                &src_chunk,
                Some(&dfl_xh_v),
                fc_in,
                cnt_u32,
                &self.mat_mode,
                self.mma_nsg,
            )?;
            cmd.memory_barrier_buffers();

            // On the last chunk before an immediate draft pass, `staging[0]` (`fc.weight`) is no
            // longer needed: flush asynchronously, signal slot 0 free, and start loading Layer 0
            // (1-slot) or Layer 1 (2-slot) in parallel with `enc_norm` + 5x `wk`/`wv`!
            if release_fc_for_draft && off + cnt >= n {
                if let Some(st) = dfl.weights.streamer() {
                    if st.has_hw_io() && st.fc.is_some() && !st.layers.is_empty() {
                        let free_ev = st.slot_free_event().unwrap();
                        let free_v = st.next_event_value();
                        cmd.encode_signal_event(free_ev, free_v)?;
                        cmd.flush_async("dfl_fc_free")?;
                        st.record_slot_free(0, free_v);
                        if st.n_slots() >= 2 {
                            if st.slot_item(1) == Some(DflStreamItem::Layer(0)) {
                                if st.layers.len() > 1 {
                                    let _ = st.enqueue_hw_load_bg(DflStreamItem::Layer(1), 0);
                                }
                            } else {
                                let _ = st.enqueue_hw_load_bg(DflStreamItem::Layer(0), 0);
                                if st.layers.len() > 1 {
                                    let _ = st.enqueue_hw_load_bg(DflStreamItem::Layer(1), 1);
                                }
                            }
                        } else {
                            let _ = st.enqueue_hw_load_bg(DflStreamItem::Layer(0), 0);
                        }
                    }
                }
            }

            // Stage `fused_v` ONCE across all 5 drafter KV layers when NAX handles them,
            // fusing directly into `enc_norm` (`rms_norm_nax`) when eligible to eliminate
            // all 5 `q4q_nax_x` staging dispatches + barriers per step!
            let all_kv_nax = self.q4q.nax.as_ref().is_some_and(|nax| {
                Self::nax_mode_allowed(&self.mat_mode)
                    && NaxQuant::can_stage(&fused_v, &dfl_xh_v, d, cnt_u32)
                    && (0..dcfg.n_layers).all(|il| {
                        let (wk, wv, _) = dfl.weights.layer_kv(il);
                        nax.takes(&wk.to_q4_mat(k_v.clone(), kv_dim), cnt_u32)
                            && nax.takes(&wv.to_q4_mat(v_v.clone(), kv_dim), cnt_u32)
                    })
            });
            let enc_rms_p = GlmRmsParams {
                n_tok: cnt_u32,
                d,
                x_stride: d,
                out_stride: d,
                act_quant: act_q,
                eps: dcfg.rms_norm_eps,
                ..Default::default()
            };
            if all_kv_nax && act_q == 0 && d.is_multiple_of(64) {
                self.ops.rms_norm_nax(cmd, &h_v, &dfl.weights.enc_norm, &fused_v, &dfl_xh_v, enc_rms_p)?;
                cmd.memory_barrier_buffers();
            } else {
                self.ops.rms_norm(cmd, &h_v, &dfl.weights.enc_norm, &fused_v, enc_rms_p)?;
                cmd.memory_barrier_buffers();
                if all_kv_nax {
                    self.q4q.nax.as_ref().unwrap().stage(cmd, &fused_v, &dfl_xh_v, d, cnt_u32)?;
                    cmd.memory_barrier_buffers();
                }
            }

            for il in 0..dcfg.n_layers {
                let (wk, wv, k_norm) = dfl.weights.layer_kv(il);
                if all_kv_nax {
                    let nax = self.q4q.nax.as_ref().unwrap();
                    nax.mats(
                        cmd,
                        &[
                            wk.to_q4_mat(k_v.clone(), kv_dim),
                            wv.to_q4_mat(v_v.clone(), kv_dim),
                        ],
                        &dfl_xh_v,
                        d,
                        cnt_u32,
                    )?;
                } else {
                    Self::dispatch_mats(
                        &self.q4q,
                        &self.ink2q,
                        &self.exl3,
                        &exl3_x_rot_v,
                        cmd,
                        &[(wk, k_v.clone(), kv_dim), (wv, v_v.clone(), kv_dim)],
                        &fused_v,
                        Some(&dfl_xh_v),
                        d,
                        cnt_u32,
                        &self.mat_mode,
                        self.mma_nsg,
                    )?;
                }
                cmd.memory_barrier_buffers();

                let qk_p = DflQkRopeParams {
                    n_tok: cnt_u32,
                    n_heads: dcfg.n_heads as u32,
                    n_kv_heads: dcfg.n_kv_heads as u32,
                    hd: dcfg.head_dim as u32,
                    rope_dim: dcfg.rope_dim as u32,
                    pos0: (pos0 + off) as u32,
                    kv_dim,
                    inject_mode: 1,
                    eps: dcfg.rms_norm_eps,
                    ctx_cap: dfl.ctx_cap_layer[il] as u32,
                    ..Default::default()
                };
                if dfl.ctx_kv_q8 {
                    dfl.dfl_ops.qk_norm_rope_neox_q8(
                        cmd,
                        &k_v,
                        &k_v,
                        &v_v,
                        k_norm,
                        k_norm,
                        &rope_v,
                        &full_view(&dfl.ctx_k[il]),
                        &full_view(&dfl.ctx_v[il]),
                        &full_view(dfl.ctx_ks[il].as_ref().unwrap()),
                        &full_view(dfl.ctx_vs[il].as_ref().unwrap()),
                        qk_p,
                    )?;
                } else {
                    dfl.dfl_ops.qk_norm_rope_neox(
                        cmd,
                        &k_v,
                        &k_v,
                        &v_v,
                        k_norm,
                        k_norm,
                        &rope_v,
                        &full_view(&dfl.ctx_k[il]),
                        &full_view(&dfl.ctx_v[il]),
                        qk_p,
                    )?;
                }
                cmd.memory_barrier_buffers();
            }
            off += cnt;
        }
        Ok(())
    }

    /// Encodes tap gather (when `keep` is non-contiguous) + drafter KV injection into `cmd`.
    fn encode_inject_drafter_selected(
        &self,
        cmd: &mut CommandBatch<'_>,
        keep: &[u32],
        pos0: usize,
        release_fc_for_draft: bool,
    ) -> Result<()> {
        let Some(dfl) = self.drafter.as_ref() else {
            return Ok(());
        };
        let n_keep = keep.len();
        if n_keep == 0 || pos0 + n_keep > dfl.ctx_cap {
            return Ok(());
        }
        let contiguous = keep.iter().enumerate().all(|(i, &k)| k as usize == i);
        if contiguous {
            return self.encode_inject_drafter_from(
                cmd,
                &full_view(&self.scratch.taps),
                n_keep,
                pos0,
                release_fc_for_draft,
            );
        }
        let d = self.weights.config().hidden_size as u32;
        let n_taps = self.tap_layers.len() as u32;
        let fc_in_bytes = (n_taps as usize) * (d as usize) * 4;
        for (dst_i, &src_node) in keep.iter().enumerate() {
            for ti in 0..n_taps {
                let src_v = sub_view(
                    &self.scratch.taps,
                    (src_node as usize) * fc_in_bytes + (ti as usize) * (d as usize) * 4,
                    (d as usize) * 4,
                );
                let dst_v = BufferView {
                    buffer: dfl.tap_gather.buffer.clone(),
                    offset: dfl.tap_gather.offset + dst_i * fc_in_bytes,
                    len: fc_in_bytes,
                };
                self.ops.copy_tap(
                    cmd,
                    &src_v,
                    &dst_v,
                    GlmCopyTapParams {
                        n_tok: 1,
                        d,
                        src_stride: d,
                        tap_idx: ti,
                        n_taps,
                        ..Default::default()
                    },
                )?;
            }
        }
        cmd.memory_barrier_buffers();
        self.encode_inject_drafter_from(cmd, &dfl.tap_gather, n_keep, pos0, release_fc_for_draft)
    }

    /// Injects `n` contiguous tap vectors from `self.scratch.taps[0..n]` into the DFlash-2 KV cache at `pos0`.
    fn inject_drafter_contiguous(&mut self, n: usize, pos0: usize) -> Result<()> {
        let Some(ctx_cap) = self.drafter.as_ref().map(|d| d.ctx_cap) else {
            return Ok(());
        };
        if n == 0 || pos0 + n > ctx_cap {
            return Ok(());
        }
        self.ensure_kv_capacity(pos0 + n)?;
        self.note_drafter_write(pos0 + n);
        let mut cmd = self.begin_drafter_cmd("dfl_inject")?;
        self.encode_inject_drafter_from(&mut cmd, &full_view(&self.scratch.taps), n, pos0, false)?;
        cmd.commit_and_wait()?;
        if let Some(dfl) = self.drafter.as_mut() {
            dfl.n_ctx = pos0 + n;
            if let Some(st) = dfl.weights.streamer() {
                st.mark_gpu_idle();
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_draft_layer(
        &self,
        cmd: &CommandBatch<'_>,
        dfl: &MetalDFlash2State,
        il: usize,
        dl: &DFlash2LayerWeights,
        nb_u32: u32,
        n_ctx_eff: u32,
        rope_pos0: u32,
        n_splits: u32,
        attn_scale: f32,
        act_q: u32,
    ) -> Result<()> {
        let dcfg = dfl.weights.config();
        let d = dcfg.hidden_size as u32;
        let q_dim = dcfg.q_dim() as u32;
        let kv_dim = dcfg.kv_dim() as u32;
        let ff = dcfg.ff_dim as u32;
        let conv_groups = dcfg.conv_groups() as u32;
        let conv_proj_dim = dcfg.conv_proj_dim() as u32;

        let x_v = dfl.x.clone();
        let h_v = dfl.h.clone();
        let dyn_v = dfl.dyn_w.clone();
        let conv_in_v = dfl.conv_in.clone();
        let q_v = dfl.q.clone();
        let k_v = dfl.k.clone();
        let v_v = dfl.v.clone();
        let attn_part_v = dfl.attn_part.clone();
        let attn_out_v = dfl.attn_out.clone();
        let y_o_v = dfl.y_o.clone();
        let ff_gate_v = dfl.ff_gate.clone();
        let ff_up_v = dfl.ff_up.clone();
        let ff_mid_v = dfl.ff_gate.clone();
        let rope_v = full_view(&dfl.rope_freq);
        let xh_v = dfl.xh.clone();
        let is_swa = u32::from(dcfg.sliding_window > 0 && dcfg.layer_is_swa[il]);

        let can_fuse_d_nax = d.is_multiple_of(64)
            && self.q4q.nax.is_some()
            && Self::nax_mode_allowed(&self.mat_mode)
            && NaxQuant::can_stage(&h_v, &xh_v, d, nb_u32);

        // 1. Attn RMSNorm (+ fused NAX `xh` staging) + dyn conv proj + conv side 0
        let stage_attn_conv = can_fuse_d_nax
            && self.q4q.nax.as_ref().is_some_and(|nax| {
                nax.takes(&dl.attn_conv_proj.to_q4_mat(dyn_v.clone(), conv_proj_dim), nb_u32)
            });
        let attn_rms_p = GlmRmsParams {
            n_tok: nb_u32,
            d,
            x_stride: d,
            out_stride: d,
            act_quant: 0,
            eps: dcfg.rms_norm_eps,
            ..Default::default()
        };
        if stage_attn_conv {
            self.ops.rms_norm_nax(cmd, &x_v, &dl.attn_norm, &h_v, &xh_v, attn_rms_p)?;
        } else {
            self.ops.rms_norm(cmd, &x_v, &dl.attn_norm, &h_v, attn_rms_p)?;
        }
        cmd.memory_barrier_buffers();

        let exl3_x_rot_v = full_view(&self.scratch.exl3_x_rot);
        Self::dispatch_mats_ex(
            &self.q4q,
            &self.ink2q,
            &self.exl3,
            &exl3_x_rot_v,
            cmd,
            &[(&dl.attn_conv_proj, dyn_v.clone(), conv_proj_dim)],
            &h_v,
            Some(&xh_v),
            d,
            nb_u32,
            &self.mat_mode,
            self.mma_nsg,
            stage_attn_conv,
        )?;
        cmd.memory_barrier_buffers();

        dfl.dfl_ops.conv_side(
            cmd,
            &h_v,
            &dyn_v,
            &dl.attn_conv_base,
            &x_v,
            &conv_in_v,
            DflConvParams {
                n_block: nb_u32,
                d,
                kernel_sz: dcfg.conv_kernel as u32,
                groups: conv_groups,
                group_size: dcfg.conv_group_size as u32,
                side: 0,
                add_res: 0,
                _pad0: 0,
            },
        )?;
        if act_q != 0 {
            cmd.memory_barrier_buffers();
            self.ops.fake_quant(
                cmd,
                &conv_in_v,
                GlmRmsParams {
                    n_tok: nb_u32,
                    d,
                    x_stride: d,
                    out_stride: d,
                    act_quant: act_q,
                    ..Default::default()
                },
            )?;
        }
        cmd.memory_barrier_buffers();

        // 2. Q, K, V + QK norm + NeoX RoPE
        Self::dispatch_mats(
            &self.q4q,
            &self.ink2q,
            &self.exl3,
            &exl3_x_rot_v,
            cmd,
            &[
                (&dl.wq, q_v.clone(), q_dim),
                (&dl.wk, k_v.clone(), kv_dim),
                (&dl.wv, v_v.clone(), kv_dim),
            ],
            &conv_in_v,
            Some(&xh_v),
            d,
            nb_u32,
            &self.mat_mode,
            self.mma_nsg,
        )?;
        cmd.memory_barrier_buffers();

        let blk_qk_p = DflQkRopeParams {
            n_tok: nb_u32,
            n_heads: dcfg.n_heads as u32,
            n_kv_heads: dcfg.n_kv_heads as u32,
            hd: dcfg.head_dim as u32,
            rope_dim: dcfg.rope_dim as u32,
            pos0: rope_pos0,
            kv_dim,
            inject_mode: 0,
            eps: dcfg.rms_norm_eps,
            ..Default::default()
        };
        let blk_attn_p = DflBlockAttnParams {
            n_ctx: n_ctx_eff,
            n_block: nb_u32,
            n_heads: dcfg.n_heads as u32,
            n_kv_heads: dcfg.n_kv_heads as u32,
            hd: dcfg.head_dim as u32,
            kv_dim,
            sliding_window: dcfg.sliding_window as u32,
            is_swa,
            n_splits,
            scale: attn_scale,
            ctx_cap: dfl.ctx_cap_layer[il] as u32,
            ..Default::default()
        };
        if dfl.ctx_kv_q8 {
            let ctx_ks_v = full_view(dfl.ctx_ks[il].as_ref().unwrap());
            let ctx_vs_v = full_view(dfl.ctx_vs[il].as_ref().unwrap());
            dfl.dfl_ops.qk_norm_rope_neox_q8(
                cmd,
                &q_v,
                &k_v,
                &v_v,
                &dl.q_norm,
                &dl.k_norm,
                &rope_v,
                &full_view(&dfl.ctx_k[il]),
                &full_view(&dfl.ctx_v[il]),
                &ctx_ks_v,
                &ctx_vs_v,
                blk_qk_p,
            )?;
            cmd.memory_barrier_buffers();

            // 3. Non-causal block attention over [ctx_k/v (INT8) || blk_k/v (F32)]
            dfl.dfl_ops.block_attn_q8(
                cmd,
                &q_v,
                &full_view(&dfl.ctx_k[il]),
                &full_view(&dfl.ctx_v[il]),
                &ctx_ks_v,
                &ctx_vs_v,
                &k_v,
                &v_v,
                &attn_part_v,
                &attn_out_v,
                blk_attn_p,
            )?;
        } else {
            dfl.dfl_ops.qk_norm_rope_neox(
                cmd,
                &q_v,
                &k_v,
                &v_v,
                &dl.q_norm,
                &dl.k_norm,
                &rope_v,
                &full_view(&dfl.ctx_k[il]),
                &full_view(&dfl.ctx_v[il]),
                blk_qk_p,
            )?;
            cmd.memory_barrier_buffers();

            // 3. Non-causal block attention over [ctx_k/v || blk_k/v]
            dfl.dfl_ops.block_attn(
                cmd,
                &q_v,
                &full_view(&dfl.ctx_k[il]),
                &full_view(&dfl.ctx_v[il]),
                &k_v,
                &v_v,
                &attn_part_v,
                &attn_out_v,
                blk_attn_p,
            )?;
        }
        if act_q != 0 {
            cmd.memory_barrier_buffers();
            self.ops.fake_quant(
                cmd,
                &attn_out_v,
                GlmRmsParams {
                    n_tok: nb_u32,
                    d: q_dim,
                    x_stride: q_dim,
                    out_stride: q_dim,
                    act_quant: act_q,
                    ..Default::default()
                },
            )?;
        }
        cmd.memory_barrier_buffers();

        // 4. Attn output proj + conv side 1 + residual add
        Self::dispatch_mats(
            &self.q4q,
            &self.ink2q,
            &self.exl3,
            &exl3_x_rot_v,
            cmd,
            &[(&dl.wo, y_o_v.clone(), d)],
            &attn_out_v,
            Some(&xh_v),
            q_dim,
            nb_u32,
            &self.mat_mode,
            self.mma_nsg,
        )?;
        cmd.memory_barrier_buffers();

        dfl.dfl_ops.conv_side(
            cmd,
            &y_o_v,
            &dyn_v,
            &dl.attn_conv_base,
            &x_v,
            &conv_in_v,
            DflConvParams {
                n_block: nb_u32,
                d,
                kernel_sz: dcfg.conv_kernel as u32,
                groups: conv_groups,
                group_size: dcfg.conv_group_size as u32,
                side: 1,
                add_res: 1,
                _pad0: 0,
            },
        )?;
        cmd.memory_barrier_buffers();

        // 5. FFN RMSNorm (+ fused NAX `xh` staging) + dyn conv proj + conv side 0
        let stage_ffn_conv = can_fuse_d_nax
            && self.q4q.nax.as_ref().is_some_and(|nax| {
                nax.takes(&dl.ffn_conv_proj.to_q4_mat(dyn_v.clone(), conv_proj_dim), nb_u32)
            });
        let ffn_rms_p = GlmRmsParams {
            n_tok: nb_u32,
            d,
            x_stride: d,
            out_stride: d,
            act_quant: 0,
            eps: dcfg.rms_norm_eps,
            ..Default::default()
        };
        if stage_ffn_conv {
            self.ops.rms_norm_nax(cmd, &conv_in_v, &dl.ffn_norm, &h_v, &xh_v, ffn_rms_p)?;
        } else {
            self.ops.rms_norm(cmd, &conv_in_v, &dl.ffn_norm, &h_v, ffn_rms_p)?;
        }
        cmd.memory_barrier_buffers();

        Self::dispatch_mats_ex(
            &self.q4q,
            &self.ink2q,
            &self.exl3,
            &exl3_x_rot_v,
            cmd,
            &[(&dl.ffn_conv_proj, dyn_v.clone(), conv_proj_dim)],
            &h_v,
            Some(&xh_v),
            d,
            nb_u32,
            &self.mat_mode,
            self.mma_nsg,
            stage_ffn_conv,
        )?;
        cmd.memory_barrier_buffers();

        dfl.dfl_ops.conv_side(
            cmd,
            &h_v,
            &dyn_v,
            &dl.ffn_conv_base,
            &conv_in_v,
            &y_o_v,
            DflConvParams {
                n_block: nb_u32,
                d,
                kernel_sz: dcfg.conv_kernel as u32,
                groups: conv_groups,
                group_size: dcfg.conv_group_size as u32,
                side: 0,
                add_res: 0,
                _pad0: 0,
            },
        )?;
        if act_q != 0 {
            cmd.memory_barrier_buffers();
            self.ops.fake_quant(
                cmd,
                &y_o_v,
                GlmRmsParams {
                    n_tok: nb_u32,
                    d,
                    x_stride: d,
                    out_stride: d,
                    act_quant: act_q,
                    ..Default::default()
                },
            )?;
        }
        cmd.memory_barrier_buffers();

        // 6. Gate + Up + SwiGLU + Down -> h_v (fused NAX `gate_up_swiglu` / `swiglu_nax` when eligible).
        // When `ff_gate` and `ff_up` are contiguous (aliased in `scratch.taps`), their combined
        // span (`2 * nb * ff * 4` bytes = `2 * 64 * ff` at `nb=16`) is disjoint from `dfl.xh` and
        // holds the direct NAX-permuted f16 output of `gate_up_swiglu` with zero extra allocation!
        let dfl_ff_xh_out = if Arc::ptr_eq(&ff_gate_v.buffer, &ff_up_v.buffer)
            && ff_gate_v.offset + ff_gate_v.len == ff_up_v.offset
        {
            BufferView {
                buffer: ff_gate_v.buffer.clone(),
                offset: ff_gate_v.offset,
                len: ff_gate_v.len + ff_up_v.len,
            }
        } else {
            ff_gate_v.clone()
        };
        Self::encode_ffn(
            &self.ops,
            &self.q4q,
            &self.ink2q,
            &self.exl3,
            &exl3_x_rot_v,
            cmd,
            &dl.gate,
            &dl.up,
            &dl.down,
            &y_o_v,
            &xh_v,
            false,
            &ff_gate_v,
            &ff_up_v,
            &ff_mid_v,
            &dfl_ff_xh_out,
            &h_v,
            d,
            ff,
            nb_u32,
            act_q,
            &self.mat_mode,
            self.mma_nsg,
        )?;

        // 7. FFN conv side 1 + residual `conv_in_v` -> writes back into `x_v`!
        dfl.dfl_ops.conv_side(
            cmd,
            &h_v,
            &dyn_v,
            &dl.ffn_conv_base,
            &conv_in_v,
            &x_v,
            DflConvParams {
                n_block: nb_u32,
                d,
                kernel_sz: dcfg.conv_kernel as u32,
                groups: conv_groups,
                group_size: dcfg.conv_group_size as u32,
                side: 1,
                add_res: 1,
                _pad0: 0,
            },
        )?;
        cmd.memory_barrier_buffers();
        Ok(())
    }

    /// Encodes one DFlash-2 draft block pass into `cmd` with predictions starting at `start_slot`
    /// (`1` for `[anchor, <mask>*]`, `2` for `[anchor, fork_tok, <mask>*]`), using `n_ctx_eff`
    /// context tokens and RoPE position `rope_pos0`.
    fn encode_draft_lattice<'a>(
        &'a self,
        cmd: CommandBatch<'a>,
        n_block: usize,
        n_ctx_eff: u32,
        rope_pos0: u32,
        fc_in_flight: bool,
    ) -> Result<CommandBatch<'a>> {
        self.encode_draft_lattice_from(cmd, n_block, 1, n_ctx_eff, rope_pos0, fc_in_flight)
    }

    fn encode_draft_lattice_from<'a>(
        &'a self,
        mut cmd: CommandBatch<'a>,
        n_block: usize,
        start_slot: usize,
        n_ctx_eff: u32,
        rope_pos0: u32,
        fc_in_flight: bool,
    ) -> Result<CommandBatch<'a>> {
        let dfl = self
            .drafter
            .as_ref()
            .ok_or_else(|| EngineError::Unsupported("no DFlash-2 drafter loaded".into()))?;
        let dcfg = dfl.weights.config();
        let n_slots = n_block.saturating_sub(start_slot);
        if n_slots == 0 {
            return Err(EngineError::InvalidArgument(format!(
                "encode_draft_lattice_from: start_slot {start_slot} >= n_block {n_block}"
            )));
        }
        let top_k = dcfg.selector_top_k;
        let rank = dcfg.selector_rank;
        let d = dcfg.hidden_size as u32;
        let vocab = self.weights.config().vocab_size as u32;
        let nb_u32 = n_block as u32;
        let act_q = act_code(self.opts.drafter_act);

        let h_v = dfl.h.clone();
        let hidden_v = dfl.hidden.clone();
        let xh_v = dfl.xh.clone();

        let total_keys = n_ctx_eff + nb_u32;
        let n_splits = GlimmerOps::choose_splits(total_keys.max(1), nb_u32, dcfg.n_heads as u32)
            .min(DFL_METAL_MAX_SPLITS);
        let attn_scale = 1.0f32 / (dcfg.head_dim as f32).sqrt();

        let n_res = dfl.weights.n_resident_layers();
        // When partial-resident drafter (`n_res > 0`) AND streamed layers coexist, kick off
        // background HW IO prefetch for streamed `Layer(0)` (and `Layer(1)` in 2-slot mode)
        // BEFORE encoding the resident layers so DMA overlaps with resident drafter compute!
        if n_res > 0 {
            if let Some(st) = dfl.weights.streamer() {
                let ns = st.layers.len();
                if ns > 0 && st.has_hw_io() && !(fc_in_flight && st.fc.is_some()) {
                    let n_buf_slots = st.n_slots();
                    let base_slot = if n_buf_slots >= 2
                        && st.slot_item(1) == Some(DflStreamItem::Layer(0))
                    {
                        1
                    } else {
                        0
                    };
                    if st.slot_item(base_slot) != Some(DflStreamItem::Layer(0)) {
                        let _ = st.enqueue_hw_load_bg(DflStreamItem::Layer(0), base_slot);
                    }
                    if n_buf_slots >= 2 && ns > 1 {
                        let s1_slot = (base_slot + 1) % n_buf_slots;
                        if st.slot_item(s1_slot) != Some(DflStreamItem::Layer(1)) {
                            let _ = st.enqueue_hw_load_bg(DflStreamItem::Layer(1), s1_slot);
                        }
                    }
                }
            }
        }
        for il in 0..n_res {
            self.encode_draft_layer(
                &cmd,
                dfl,
                il,
                &dfl.weights.layers[il],
                nb_u32,
                n_ctx_eff,
                rope_pos0,
                n_splits,
                attn_scale,
                act_q,
            )?;
        }

        if let Some(st) = dfl.weights.streamer() {
            let ns = st.layers.len();
            if ns > 0 {
                if st.has_hw_io() {
                    let io_ev = st.io_done_event().unwrap();
                    let free_ev = st.slot_free_event().unwrap();
                    let n_buf_slots = st.n_slots();
                    // If `dfl_inject` just read `fc.weight` from slot 0 in this CB, signal slot 0
                    // free and flush asynchronously before any streamed layer overwrites slot 0!
                    if fc_in_flight && st.fc.is_some() {
                        let free_v = st.next_event_value();
                        cmd.encode_signal_event(free_ev, free_v)?;
                        cmd.flush_async("dfl_inj_free")?;
                        st.record_slot_free(0, free_v);
                    }
                    let base_slot = if n_buf_slots >= 2
                        && st.slot_item(1) == Some(DflStreamItem::Layer(0))
                    {
                        1
                    } else {
                        0
                    };
                    // Overlap prefetch of the first 1..2 streamed drafter layers ahead of compute!
                    if n_buf_slots >= 2 {
                        let s0_slot = base_slot;
                        if st.slot_item(s0_slot) != Some(DflStreamItem::Layer(0)) {
                            let _ = st.enqueue_hw_load_bg(DflStreamItem::Layer(0), s0_slot);
                        }
                        if ns > 1 {
                            let s1_slot = (base_slot + 1) % n_buf_slots;
                            if st.slot_item(s1_slot) != Some(DflStreamItem::Layer(1)) {
                                let _ = st.enqueue_hw_load_bg(DflStreamItem::Layer(1), s1_slot);
                            }
                        }
                    }
                    for s in 0..ns {
                        let il = n_res + s;
                        let buf_slot = (base_slot + s) % n_buf_slots;
                        if st.slot_item(buf_slot) == Some(DflStreamItem::Layer(s)) {
                            if let Some(ev) = st.take_pending_io(buf_slot) {
                                cmd.encode_wait_event(io_ev, ev)?;
                            }
                        } else {
                            let ev = st.enqueue_hw_load_bg(DflStreamItem::Layer(s), buf_slot).unwrap();
                            cmd.encode_wait_event(io_ev, ev)?;
                            let _ = st.take_pending_io(buf_slot);
                        }
                        let dl = st.layer_views(s, buf_slot);
                        self.encode_draft_layer(
                            &cmd,
                            dfl,
                            il,
                            &dl,
                            nb_u32,
                            n_ctx_eff,
                            rope_pos0,
                            n_splits,
                            attn_scale,
                            act_q,
                        )?;
                        if s + n_buf_slots < ns {
                            let free_v = st.next_event_value();
                            cmd.encode_signal_event(free_ev, free_v)?;
                            cmd.flush_async("dfl_stream_next")?;
                            st.record_slot_free(buf_slot, free_v);
                            let _ = st.enqueue_hw_load_bg(
                                DflStreamItem::Layer(s + n_buf_slots),
                                buf_slot,
                            );
                        }
                    }
                } else {
                    // CPU fallback: drain any prior GPU work reading `staging[0]`, then stream
                    // each layer synchronously into its staging buffer.
                    cmd.commit_and_wait()?;
                    st.mark_gpu_idle();
                    for s in 0..ns {
                        let il = n_res + s;
                        let buf_slot = s % st.n_slots();
                        st.load_item_cpu(
                            dfl.weights.gguf(),
                            dfl.weights.pack(),
                            DflStreamItem::Layer(s),
                            buf_slot,
                        )?;
                        let dl = st.layer_views(s, buf_slot);
                        let lcmd = self.begin_drafter_cmd("dfl_stream_layer")?;
                        self.encode_draft_layer(
                            &lcmd,
                            dfl,
                            il,
                            &dl,
                            nb_u32,
                            n_ctx_eff,
                            rope_pos0,
                            n_splits,
                            attn_scale,
                            act_q,
                        )?;
                        lcmd.commit_and_wait()?;
                    }
                    cmd = self.begin_drafter_cmd("dfl_stream_tail")?;
                }
            }
        }

        // Final output norm on slots `start_slot..n_block` (skipping fixed prefix slots!)
        let x_slots = BufferView {
            buffer: dfl.x.buffer.clone(),
            offset: dfl.x.offset + start_slot * (d as usize) * 4,
            len: n_slots * (d as usize) * 4,
        };
        let stage_sel_nax = d.is_multiple_of(64)
            && self.q4q.nax.as_ref().is_some_and(|nax| {
                Self::nax_mode_allowed(&self.mat_mode)
                    && NaxQuant::can_stage(&hidden_v, &xh_v, d, n_slots as u32)
                    && nax.takes(
                        &dfl.weights.selector_hidden.to_q4_mat(full_view(&dfl.sel_gate), rank as u32),
                        n_slots as u32,
                    )
            });
        let out_rms_p = GlmRmsParams {
            n_tok: n_slots as u32,
            d,
            x_stride: d,
            out_stride: d,
            act_quant: 0,
            eps: dcfg.rms_norm_eps,
            ..Default::default()
        };
        if stage_sel_nax {
            self.ops.rms_norm_nax(&cmd, &x_slots, &dfl.weights.output_norm, &hidden_v, &xh_v, out_rms_p)?;
        } else {
            self.ops.rms_norm(&cmd, &x_slots, &dfl.weights.output_norm, &hidden_v, out_rms_p)?;
        }
        cmd.memory_barrier_buffers();

        // Selector hidden projection: gate[n_slots][rank]
        let exl3_x_rot_v = full_view(&self.scratch.exl3_x_rot);
        Self::dispatch_mats_ex(
            &self.q4q,
            &self.ink2q,
            &self.exl3,
            &exl3_x_rot_v,
            &cmd,
            &[(&dfl.weights.selector_hidden, full_view(&dfl.sel_gate), rank as u32)],
            &hidden_v,
            Some(&xh_v),
            d,
            n_slots as u32,
            &self.mat_mode,
            self.mma_nsg,
            stage_sel_nax,
        )?;
        // `head_coarse_1b` (disk-backed path) does not touch `xh_v`, so it can overlap directly
        // with `selector_hidden`; only insert a barrier when the head below reuses `xh_v`.
        if self.q4q.nax.is_some() && !(self.weights.output_disk_backed && self.weights.output_1b.is_some()) {
            cmd.memory_barrier_buffers();
        }

        let head_in = if act_q != 0 {
            self.ops.rms_norm(
                &cmd,
                &x_slots,
                &dfl.weights.output_norm,
                &h_v,
                GlmRmsParams {
                    n_tok: n_slots as u32,
                    d,
                    x_stride: d,
                    out_stride: d,
                    act_quant: act_q,
                    eps: dcfg.rms_norm_eps,
                    ..Default::default()
                },
            )?;
            cmd.memory_barrier_buffers();
            &h_v
        } else {
            &hidden_v
        };

        let softcap_pre = if dcfg.final_logit_softcap > 0.0 && !dcfg.softcap_after_correction {
            dcfg.final_logit_softcap
        } else {
            0.0
        };

        if let Some(head_exl3) = self.weights.output.to_exl3_mat(full_view(&dfl.logits), vocab) {
            let h1b_forced = matches!(
                std::env::var("LOOPY_GLIMMER_HEAD_2STAGE").ok().as_deref().map(str::trim),
                Some("1" | "true" | "on")
            );
            let allow_h1b = n_slots < 8 && (!self.weights.config().is_qwen3() || h1b_forced);
            if let Some(h1b) = self.weights.output_1b.as_ref().filter(|_| allow_h1b) {
                let cand_ids_v = full_view(&dfl.cand_ids);
                let cand_logits_v = full_view(&dfl.cand_logits);
                let m_cand = h1b.n_tg * h1b.k_tg;
                let top_m = std::env::var("LOOPY_GLIMMER_EXL3_HEAD_TOPM")
                    .ok()
                    .and_then(|v| v.trim().parse::<u32>().ok())
                    .unwrap_or(64)
                    .clamp(top_k.max(16) as u32, m_cand.min(256));
                self.q4q.head_coarse_1b(
                    &cmd,
                    vocab,
                    d,
                    &h1b.w_bits,
                    &h1b.rnorm,
                    head_in,
                    &cand_ids_v,
                    &cand_logits_v,
                    n_slots as u32,
                    d,
                    h1b.n_tg,
                    h1b.k_tg,
                )?;
                cmd.memory_barrier_buffers();
                self.exl3.lm_head_shortlist_filtered_topk(
                    &cmd,
                    &head_exl3,
                    head_in,
                    &exl3_x_rot_v,
                    &full_view(&self.scratch.exl3_shortlist_scratch),
                    d,
                    &cand_ids_v,
                    &cand_logits_v,
                    &full_view(&dfl.out_cand),
                    &full_view(&dfl.out_unary),
                    m_cand,
                    top_m,
                    top_k as u32,
                    n_slots as u32,
                    dcfg.logit_scale,
                    softcap_pre,
                )?;
            } else {
                let logits_v = full_view(&dfl.logits);
                self.exl3.lm_head_full(&cmd, &head_exl3, head_in, &exl3_x_rot_v, d, n_slots as u32)?;
                cmd.memory_barrier_buffers();
                dfl.dfl_ops.topk(
                    &cmd,
                    &logits_v,
                    &dfl.part_tok,
                    &dfl.part_val,
                    &full_view(&dfl.out_cand),
                    &full_view(&dfl.out_unary),
                    DflTopkParams {
                        n_slots: n_slots as u32,
                        vocab,
                        top_k: top_k as u32,
                        n_tg: DFL_METAL_TOPK_TGS,
                        logit_scale: dcfg.logit_scale,
                        softcap: softcap_pre,
                        ..Default::default()
                    },
                )?;
            }
        } else if let Some(ref h1b) = self.weights.output_1b {
            if self.weights.output_disk_backed {
                self.q4q.head_coarse_1b(
                    &cmd,
                    vocab,
                    d,
                    &h1b.w_bits,
                    &h1b.rnorm,
                    head_in,
                    &full_view(&dfl.cand_ids),
                    &full_view(&dfl.cand_logits),
                    n_slots as u32,
                    d,
                    h1b.n_tg,
                    h1b.k_tg,
                )?;
            } else {
                let w_exact = self.weights.output.to_q4_mat(full_view(&dfl.logits), vocab);
                self.q4q.head_2stage_1b(
                    &cmd,
                    &w_exact,
                    &h1b.w_bits,
                    &h1b.rnorm,
                    head_in,
                    &xh_v,
                    &full_view(&dfl.cand_ids),
                    &full_view(&dfl.cand_logits),
                    &full_view(&dfl.out_cand),
                    &full_view(&dfl.out_unary),
                    n_slots as u32,
                    d,
                    h1b.n_tg,
                    h1b.k_tg,
                    top_k as u32,
                    dcfg.logit_scale,
                    softcap_pre,
                )?;
            }
        } else {
            let logits_v = full_view(&dfl.logits);
            Self::dispatch_mats(
                &self.q4q,
                &self.ink2q,
                &self.exl3,
                &exl3_x_rot_v,
                &cmd,
                &[(&self.weights.output, logits_v.clone(), vocab)],
                head_in,
                Some(&xh_v),
                d,
                n_slots as u32,
                &self.mat_mode,
                self.mma_nsg,
            )?;
            cmd.memory_barrier_buffers();

            dfl.dfl_ops.topk(
                &cmd,
                &logits_v,
                &dfl.part_tok,
                &dfl.part_val,
                &full_view(&dfl.out_cand),
                &full_view(&dfl.out_unary),
                DflTopkParams {
                    n_slots: n_slots as u32,
                    vocab,
                    top_k: top_k as u32,
                    n_tg: DFL_METAL_TOPK_TGS,
                    logit_scale: dcfg.logit_scale,
                    softcap: softcap_pre,
                    ..Default::default()
                },
            )?;
        }
        Ok(cmd)
    }

    /// Reads back `(cand, unary, gates)` after a drafter CB completes and builds pairwise scores
    /// (plus optional per-slot `lse_top_m` from disk-backed head refinement).
    #[allow(clippy::type_complexity)]
    fn finish_draft_lattice(
        &self,
        anchor: u32,
        n_block: usize,
    ) -> Result<(Vec<u32>, Vec<f32>, Vec<f32>, usize, Option<Vec<f32>>)> {
        self.finish_draft_lattice_slots(anchor, n_block - 1)
    }

    #[allow(clippy::type_complexity)]
    fn finish_draft_lattice_slots(
        &self,
        pred0: u32,
        n_slots: usize,
    ) -> Result<(Vec<u32>, Vec<f32>, Vec<f32>, usize, Option<Vec<f32>>)> {
        let dfl = self
            .drafter
            .as_ref()
            .ok_or_else(|| EngineError::Unsupported("no DFlash-2 drafter loaded".into()))?;
        let dcfg = dfl.weights.config();
        let top_k = dcfg.selector_top_k;
        let rank = dcfg.selector_rank;

        let lse_top_m = if self.weights.output_disk_backed && self.weights.output_1b.is_some() {
            let act_q = act_code(self.opts.drafter_act);
            let head_in = if act_q != 0 {
                dfl.h.clone()
            } else {
                dfl.hidden.clone()
            };
            let softcap_pre = if dcfg.final_logit_softcap > 0.0 && !dcfg.softcap_after_correction {
                dcfg.final_logit_softcap
            } else {
                0.0
            };
            self.refine_head_from_disk(
                &head_in,
                &dfl.cand_ids,
                &dfl.cand_logits,
                &dfl.out_cand,
                &dfl.out_unary,
                n_slots,
                top_k as u32,
                dcfg.logit_scale,
                softcap_pre,
            )?
        } else {
            None
        };

        let t_sel = Instant::now();
        let cand = dfl.out_cand.read_vec::<u32>(n_slots * top_k);
        let unary = dfl.out_unary.read_vec::<f32>(n_slots * top_k);
        let gates = dfl.sel_gate.read_vec::<f32>(n_slots * rank);

        let softcap_post = if dcfg.final_logit_softcap > 0.0 && dcfg.softcap_after_correction {
            dcfg.final_logit_softcap
        } else {
            0.0
        };
        // Collect all unique selector rows needed this step, sort by row index, and serve hits
        // from the clock caches (parallel-preading misses in ascending file-offset order).
        let mut prev_needed: Vec<u32> = Vec::with_capacity(1 + n_slots.saturating_sub(1) * top_k);
        prev_needed.push(pred0);
        if n_slots > 1 {
            prev_needed.extend_from_slice(&cand[..(n_slots - 1) * top_k]);
        }
        prev_needed.sort_unstable();
        prev_needed.dedup();
        let mut next_needed: Vec<u32> = cand.clone();
        next_needed.sort_unstable();
        next_needed.dedup();

        let dfl_gguf = dfl.weights.gguf();
        let sel_prev = &dfl.weights.selector_prev;
        let sel_next = &dfl.weights.selector_next;
        let mut prev_cache = dfl.selector_prev_cache.borrow_mut();
        let (prev_staged, prev_misses) = prev_cache.load_parallel(&prev_needed, &|r, dst| {
            sel_prev.read_row_bytes(dfl_gguf, r as usize, dst)
        })?;
        let mut next_cache = dfl.selector_next_cache.borrow_mut();
        let (next_staged, next_misses) = next_cache.load_parallel(&next_needed, &|r, dst| {
            sel_next.read_row_bytes(dfl_gguf, r as usize, dst)
        })?;
        self.diag_sel_misses
            .set(self.diag_sel_misses.get() + prev_misses + next_misses);

        let prev_ty = dfl.weights.selector_prev.ggml_type;
        let next_ty = dfl.weights.selector_next.ggml_type;
        let prev_cache_ref = &*prev_cache;
        let next_cache_ref = &*next_cache;
        let prev_staged_ref = &prev_staged;
        let next_staged_ref = &next_staged;
        let mut scores = vec![0.0f32; n_slots * top_k * top_k];

        let score_slot = |s: usize, sc_out: &mut [f32]| -> Result<()> {
            let g_row = &gates[s * rank..(s + 1) * rank];
            let n_preds = if s == 0 { 1 } else { top_k };
            // Avoid heap allocations for the standard DFlash-2 case (`rank <= 256, top_k <= 16`).
            let mut pred_stack = [0.0f32; GLM_MAX_TOPK * 256];
            let mut succ_stack = [0.0f32; 256];
            let mut pred_heap = Vec::new();
            let mut succ_heap = Vec::new();
            let pred_rows: &mut [f32] = if rank <= 256 && n_preds <= GLM_MAX_TOPK {
                &mut pred_stack[..n_preds * rank]
            } else {
                pred_heap.resize(n_preds * rank, 0.0);
                &mut pred_heap
            };
            let succ_buf: &mut [f32] = if rank <= 256 {
                &mut succ_stack[..rank]
            } else {
                succ_heap.resize(rank, 0.0);
                &mut succ_heap
            };
            for j in 0..n_preds {
                let ptok = if s == 0 { pred0 } else { cand[(s - 1) * top_k + j] };
                let raw = prev_cache_ref.row(prev_staged_ref, ptok)?;
                dequant_mul_row_fast(prev_ty, raw, g_row, &mut pred_rows[j * rank..(j + 1) * rank])?;
            }
            for ci in 0..top_k {
                let ctok = cand[s * top_k + ci];
                let raw = next_cache_ref.row(next_staged_ref, ctok)?;
                let u = unary[s * top_k + ci];
                if s == 0 {
                    let dot = dot_row_f32_fast(next_ty, raw, &pred_rows[0..rank])?;
                    let mut sc = u + dot;
                    if softcap_post > 0.0 {
                        sc = softcap_post * (sc / softcap_post).tanh();
                    }
                    for j in 0..top_k {
                        sc_out[ci + top_k * j] = sc;
                    }
                } else {
                    dequant_row_fast(next_ty, raw, succ_buf)?;
                    for j in 0..top_k {
                        let dot = dot_f32_fast(succ_buf, &pred_rows[j * rank..(j + 1) * rank]);
                        let mut sc = u + dot;
                        if softcap_post > 0.0 {
                            sc = softcap_post * (sc / softcap_post).tanh();
                        }
                        sc_out[ci + top_k * j] = sc;
                    }
                }
            }
            Ok(())
        };

        let n_threads = cpu_pool_max_threads();
        let slot_stride = top_k * top_k;
        if n_slots >= 4 && n_threads > 1 {
            let scores_ptr = scores.as_mut_ptr() as usize;
            let first_err: std::sync::Mutex<Option<EngineError>> = std::sync::Mutex::new(None);
            parallel_for(n_slots, n_threads.min(n_slots), |s| {
                // Safety: each slot `s` writes a strictly disjoint `[s*slot_stride..(s+1)*slot_stride]`.
                let out_slice = unsafe {
                    std::slice::from_raw_parts_mut((scores_ptr as *mut f32).add(s * slot_stride), slot_stride)
                };
                if let Err(e) = score_slot(s, out_slice) {
                    let mut g = first_err.lock().unwrap_or_else(|x| x.into_inner());
                    if g.is_none() {
                        *g = Some(e);
                    }
                }
            })?;
            if let Some(e) = first_err.into_inner().unwrap_or_else(|x| x.into_inner()) {
                return Err(e);
            }
        } else {
            for s in 0..n_slots {
                score_slot(s, &mut scores[s * slot_stride..(s + 1) * slot_stride])?;
            }
        }
        self.diag_draft_head_secs
            .set(self.diag_draft_head_secs.get() + t_sel.elapsed().as_secs_f64());
        Ok((cand, unary, scores, top_k, lse_top_m))
    }

    fn write_drafter_prefix(&self, prefix: &[u32], n_block: usize) -> Result<()> {
        let dfl = self
            .drafter
            .as_ref()
            .ok_or_else(|| EngineError::Unsupported("no DFlash-2 drafter loaded".into()))?;
        let du = dfl.weights.config().hidden_size;
        let mut needed: Vec<u32> = prefix.to_vec();
        needed.sort_unstable();
        needed.dedup();
        let embd = self.weights.embd_backing();
        let mut embd_cache = self.scratch.embd_row_cache.borrow_mut();
        let (staged, _) = embd_cache.load_parallel(&needed, &|r, dst| {
            embd.read_row_bytes(r as usize, dst)
        })?;
        let mut row = vec![0.0f32; du];
        for (i, &tok) in prefix.iter().enumerate() {
            let raw = embd_cache.row(&staged, tok)?;
            embd.dequant_row_from_bytes(raw, &mut row)?;
            dfl.x.buffer.write_slice(dfl.x.offset + i * du * 4, &row);
        }
        for s in prefix.len()..n_block {
            dfl.x.buffer.write_slice(dfl.x.offset + s * du * 4, &dfl.mask_embd);
        }
        Ok(())
    }

    fn write_drafter_anchor(&self, anchor: u32, n_block: usize) -> Result<()> {
        self.write_drafter_prefix(&[anchor], n_block)
    }

    /// Runs one DFlash-2 draft block pass (`[anchor, <mask> * (n_block - 1)]`).
    #[allow(clippy::type_complexity)]
    pub fn draft_lattice(
        &mut self,
        anchor: u32,
        n_block: usize,
    ) -> Result<(Vec<u32>, Vec<f32>, Vec<f32>, usize)> {
        let (c, u, sc, tk, _) = self.draft_lattice_with_lse(anchor, n_block)?;
        Ok((c, u, sc, tk))
    }

    #[allow(clippy::type_complexity)]
    fn draft_lattice_with_lse(
        &mut self,
        anchor: u32,
        n_block: usize,
    ) -> Result<(Vec<u32>, Vec<f32>, Vec<f32>, usize, Option<Vec<f32>>)> {
        let (n_block, n_ctx) = {
            let dfl = self
                .drafter
                .as_ref()
                .ok_or_else(|| EngineError::Unsupported("no DFlash-2 drafter loaded".into()))?;
            (n_block.clamp(2, dfl.weights.config().block_size), dfl.n_ctx as u32)
        };
        self.write_drafter_anchor(anchor, n_block)?;
        let cmd = self.begin_drafter_cmd("dfl_draft")?;
        let cmd = self.encode_draft_lattice(cmd, n_block, n_ctx, n_ctx, false)?;
        cmd.commit_and_wait()?;
        if let Some(st) = self.drafter.as_ref().and_then(|d| d.weights.streamer()) {
            st.mark_gpu_idle();
        }
        self.finish_draft_lattice(anchor, n_block)
    }

    /// Runs a secondary Block-2 DFlash-2 draft pass anchored at `spine_leaf` (`pos0 = n_ctx + pos_offset`)
    /// without mutating `dfl.n_ctx` (used for 2-block speculative chaining).
    #[allow(clippy::type_complexity)]
    fn draft_lattice_chain(
        &mut self,
        spine_leaf: u32,
        n_block: usize,
        pos_offset: usize,
    ) -> Result<(Vec<u32>, Vec<f32>, Vec<f32>, usize, Option<Vec<f32>>)> {
        let (n_block, n_ctx) = {
            let dfl = self
                .drafter
                .as_ref()
                .ok_or_else(|| EngineError::Unsupported("no DFlash-2 drafter loaded".into()))?;
            (n_block.clamp(2, dfl.weights.config().block_size), dfl.n_ctx as u32)
        };
        self.write_drafter_anchor(spine_leaf, n_block)?;
        let cmd = self.begin_drafter_cmd("dfl_chain")?;
        let cmd = self.encode_draft_lattice(cmd, n_block, n_ctx, n_ctx + pos_offset as u32, false)?;
        cmd.commit_and_wait()?;
        if let Some(st) = self.drafter.as_ref().and_then(|d| d.weights.streamer()) {
            st.mark_gpu_idle();
        }
        self.finish_draft_lattice(spine_leaf, n_block)
    }

    /// Runs a conditional depth-1 fork DFlash-2 pass (`[anchor, fork_tok, <mask>*(n_block-2)]`)
    /// without mutating `dfl.n_ctx`, returning conditioned slots `0..(n_block-2)` starting right
    /// after `fork_tok` with exact pairwise selector conditioning on `fork_tok`.
    #[allow(clippy::type_complexity)]
    fn draft_lattice_fork(
        &mut self,
        anchor: u32,
        fork_tok: u32,
        n_block: usize,
    ) -> Result<(Vec<u32>, Vec<f32>, Vec<f32>, usize, Option<Vec<f32>>)> {
        let (n_block, n_ctx) = {
            let dfl = self
                .drafter
                .as_ref()
                .ok_or_else(|| EngineError::Unsupported("no DFlash-2 drafter loaded".into()))?;
            (n_block.clamp(3, dfl.weights.config().block_size), dfl.n_ctx as u32)
        };
        self.write_drafter_prefix(&[anchor, fork_tok], n_block)?;
        let cmd = self.begin_drafter_cmd("dfl_fork")?;
        let cmd = self.encode_draft_lattice_from(cmd, n_block, 2, n_ctx, n_ctx, false)?;
        cmd.commit_and_wait()?;
        if let Some(st) = self.drafter.as_ref().and_then(|d| d.weights.streamer()) {
            st.mark_gpu_idle();
        }
        self.finish_draft_lattice_slots(fork_tok, n_block - 2)
    }

    /// Fused single-command-buffer commit + tap gather + drafter KV inject + next DFlash-2 draft pass!
    /// Eliminates 3 intermediate GPU-CPU synchronization round-trips per speculative step.
    #[allow(clippy::type_complexity)]
    fn commit_inject_and_draft(
        &mut self,
        keep_tree: Option<&[u32]>,
        accepted_tokens: &[u32],
        pos0: usize,
        next_anchor: u32,
        next_n_block: Option<usize>,
    ) -> Result<Option<(Vec<u32>, Vec<f32>, Vec<f32>, usize, Option<Vec<f32>>)>> {
        let n_keep = accepted_tokens.len();
        self.ensure_kv_capacity(pos0 + n_keep)?;
        if let Some(keep) = keep_tree {
            self.scratch.keep.write_slice(0, keep);
            self.note_target_write(pos0 + n_keep);
        }
        self.note_drafter_write(pos0 + n_keep);
        let next_nb = next_n_block.and_then(|nb| {
            self.drafter
                .as_ref()
                .map(|d| nb.clamp(2, d.weights.config().block_size))
        });
        if let Some(nb) = next_nb {
            self.write_drafter_anchor(next_anchor, nb)?;
        }

        let mut cmd = self.begin_drafter_cmd("glm_commit_inject_draft")?;
        if keep_tree.is_some() {
            self.encode_tree_commit(&cmd, n_keep, pos0 as u32)?;
            cmd.memory_barrier_buffers();
        }
        let release_fc = next_nb.is_some();
        if let Some(keep) = keep_tree {
            self.encode_inject_drafter_selected(&mut cmd, keep, pos0, release_fc)?;
        } else {
            self.encode_inject_drafter_from(&mut cmd, &full_view(&self.scratch.taps), n_keep, pos0, release_fc)?;
        }
        let new_n_ctx = (pos0 + n_keep) as u32;
        if let Some(nb) = next_nb {
            cmd.memory_barrier_buffers();
            // `fc` was already released & flushed inside `encode_inject_drafter_from` when HW IO is active.
            cmd = self.encode_draft_lattice(cmd, nb, new_n_ctx, new_n_ctx, false)?;
        }
        cmd.commit_and_wait()?;
        if let Some(st) = self.drafter.as_ref().and_then(|d| d.weights.streamer()) {
            st.mark_gpu_idle();
        }

        if keep_tree.is_some() {
            self.slot_seq_len[0] += n_keep;
            self.history.extend_from_slice(accepted_tokens);
            self.tree_pending_n = 0;
        }
        if let Some(dfl) = self.drafter.as_mut() {
            if pos0 + n_keep <= dfl.ctx_cap {
                dfl.n_ctx = pos0 + n_keep;
            }
        }
        match next_nb {
            Some(nb) => Ok(Some(self.finish_draft_lattice(next_anchor, nb)?)),
            None => Ok(None),
        }
    }

    /// Greedy walk over the DFlash-2 selector lattice, returning drafted tokens.
    pub fn draft(&mut self, anchor: u32, max_draft: usize, p_min: f32) -> Result<Vec<u32>> {
        if max_draft == 0 {
            return Ok(Vec::new());
        }
        let n_block = (max_draft + 1).min(self.max_draft() + 1);
        let (cand, _, scores, top_k) = self.draft_lattice(anchor, n_block)?;
        let n_slots = n_block - 1;
        let mut out = Vec::with_capacity(n_slots);
        let mut pred = 0usize;
        for s in 0..n_slots {
            let col = &scores[s * top_k * top_k + pred * top_k..s * top_k * top_k + (pred + 1) * top_k];
            let mut best = 0usize;
            for k in 1..top_k {
                if col[k] > col[best] {
                    best = k;
                }
            }
            if p_min > 0.0 {
                let sum: f32 = col.iter().map(|&v| (v - col[best]).exp()).sum();
                if 1.0 / sum < p_min {
                    break;
                }
            }
            pred = best;
            out.push(cand[s * top_k + best]);
        }
        Ok(out)
    }

    /// Target-only plain greedy generation (for benchmarking & parity ground truth).
    pub fn bench_target(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        stop: &[u32],
    ) -> Result<(Vec<u32>, GlimmerRunStats)> {
        self.reset()?;
        self.reset_loop_stats();
        let mut stats = GlimmerRunStats {
            prompt_tokens: prompt.len(),
            ..Default::default()
        };
        let t0 = Instant::now();
        let first = self.prefill(prompt)?;
        stats.prefill_secs = t0.elapsed().as_secs_f64();
        if max_tokens == 0 {
            stats.loop_tier_counts = self.loop_tier_counts();
            stats.loop_avg_passes = loop_avg_passes_from_counts(stats.loop_tier_counts);
            return Ok((Vec::new(), stats));
        }

        let mut out = Vec::with_capacity(max_tokens);
        out.push(first);
        if stop.contains(&first) || max_tokens == 1 {
            stats.generated = out.len();
            stats.loop_tier_counts = self.loop_tier_counts();
            stats.loop_avg_passes = loop_avg_passes_from_counts(stats.loop_tier_counts);
            return Ok((out, stats));
        }
        let td = Instant::now();
        let mut cur = first;
        while out.len() < max_tokens && self.seq_len() < self.opts.ctx_len {
            let (ot, _) = self.forward_slot(0, &[cur], HeadMode::All)?;
            cur = ot[0];
            out.push(cur);
            if stop.contains(&cur) {
                break;
            }
        }
        stats.decode_secs = td.elapsed().as_secs_f64();
        stats.target_secs = stats.decode_secs;
        stats.generated = out.len();
        stats.loop_tier_counts = self.loop_tier_counts();
        stats.loop_avg_passes = loop_avg_passes_from_counts(stats.loop_tier_counts);
        Ok((out, stats))
    }

    /// Plain greedy generation (no drafter).
    pub fn generate_greedy<F: FnMut(u32)>(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        stop: &[u32],
        mut on_token: F,
    ) -> Result<(Vec<u32>, GlimmerRunStats)> {
        self.generate_until_with_pmin(prompt, max_tokens, stop, 0, 0.0, |tok| {
            on_token(tok);
            true
        })
    }

    /// Single-user generation (DFlash-2 + adaptive depth-32 trees + SAM copy-lookup when a
    /// drafter is attached, or plain greedy decode otherwise).
    pub fn generate_dflash2<F: FnMut(u32)>(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        stop: &[u32],
        draft_len: usize,
        p_min: f32,
        mut on_token: F,
    ) -> Result<(Vec<u32>, GlimmerRunStats)> {
        self.generate_until_with_pmin(prompt, max_tokens, stop, draft_len, p_min, |tok| {
            on_token(tok);
            true
        })
    }

    /// Cancellable generation (stops immediately when `on_token` returns `false`).
    pub fn generate_until<F: FnMut(u32) -> bool>(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        stop: &[u32],
        draft_len: usize,
        on_token: F,
    ) -> Result<(Vec<u32>, GlimmerRunStats)> {
        self.generate_until_with_pmin(prompt, max_tokens, stop, draft_len, 0.0, on_token)
    }

    fn generate_until_with_pmin<F: FnMut(u32) -> bool>(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        stop: &[u32],
        draft_len: usize,
        p_min: f32,
        mut on_token: F,
    ) -> Result<(Vec<u32>, GlimmerRunStats)> {
        // Even a reply that ends on its first token starts a new measurement.
        self.verify_ms.clear();
        self.reset_loop_stats();
        let mut stats = GlimmerRunStats {
            prompt_tokens: prompt.len(),
            ..Default::default()
        };
        if max_tokens == 0 {
            return Ok((Vec::new(), stats));
        }

        let t0 = Instant::now();
        let mut anchor = self.prefill(prompt)?;
        stats.prefill_secs = t0.elapsed().as_secs_f64();

        let mut out = Vec::with_capacity(max_tokens);
        out.push(anchor);
        if !on_token(anchor) || stop.contains(&anchor) || max_tokens == 1 {
            stats.generated = out.len();
            stats.loop_tier_counts = self.loop_tier_counts();
            stats.loop_avg_passes = loop_avg_passes_from_counts(stats.loop_tier_counts);
            return Ok((out, stats));
        }

        // Calibrate T=16 vs T=32 once on a warm GPU (after prefill, before decode timer).
        if draft_len > 0 {
            self.ensure_t32_calibrated();
        }

        let td = Instant::now();
        self.diag_draft_head_secs.set(0.0);
        self.diag_target_head_secs.set(0.0);
        self.diag_head_misses.set(0);
        self.diag_sel_misses.set(0);
        self.diag_target_split_steps.set(0);
        self.diag_target_res_ms.set(0.0);
        self.diag_target_io_ms.set(0.0);
        self.diag.decode_begins();
        // Every verification pass needs one target slot for the anchor. A single-slot engine
        // can still decode normally, but cannot verify even a one-token draft.
        let verify_cap = verification_capacity(self.opts.max_tok, self.scratch.max_head_tok);
        let max_d = draft_len.min(self.max_draft()).min(verify_cap);
        let lazy_disk_head = self.weights.output_disk_backed
            && self.weights.output_1b.is_some()
            && env_flag("LOOPY_GLIMMER_LAZY_HEAD", true);

        if max_d == 0 {
            // Target-only SAM copy-lookup self-speculation (0 extra GPU RAM, exact greedy parity!).
            // When the suffix of `history + anchor` matches an earlier span in the conversation or
            // prompt (e.g. code edits, structured lists, follow-ups), verify 7..24 copied tokens in
            // one batched MMA pass instead of 1-token GEMV steps.
            let target_lookup = self.opts.lookup > 0
                && self.opts.max_tok >= 8
                && env_flag("LOOPY_GLIMMER_TARGET_LOOKUP", true);
            let mut sam = target_lookup.then(|| {
                let mut s = SamLookup::new();
                s.update(&self.history);
                s
            });
            let mut cooldown = false;
            while out.len() < max_tokens && self.seq_len() < self.opts.ctx_len {
                let room = (max_tokens - out.len()).min(self.opts.ctx_len - self.seq_len() - 1);
                if let Some(ref mut sam) = sam {
                    if !cooldown && room >= 4 {
                        let max_cap = room
                            .min(self.opts.lookup)
                            .min(verify_cap)
                            .min(15);
                        let (copy_toks, copy_m) = sam.query(&self.history, &[anchor], 4, max_cap);
                        if copy_m >= 4 && copy_toks.len() >= 3 {
                            // Prefer T=8 (7 draft + 1 anchor) for fast q4q_mma_hq_body, or up to 16 on strong matches.
                            let cap_len = if copy_m >= 8 {
                                copy_toks.len().min(15)
                            } else {
                                copy_toks.len().min(7)
                            };
                            let mut pass = Vec::with_capacity(1 + cap_len);
                            pass.push(anchor);
                            pass.extend_from_slice(&copy_toks[..cap_len]);
                            let pos_before = self.seq_len();
                            let tt = Instant::now();
                            let (matched, next_anchor) = if lazy_disk_head {
                                self.forward_slot_coarse(0, &pass)?;
                                let mut m = 0usize;
                                let next_a = loop {
                                    let pred = self.refine_target_node_from_disk(m)?;
                                    if m < cap_len && pred == copy_toks[m] {
                                        m += 1;
                                    } else {
                                        break pred;
                                    }
                                };
                                (m, next_a)
                            } else {
                                let (preds, _) = self.forward_slot(0, &pass, HeadMode::All)?;
                                let mut m = 0usize;
                                while m < cap_len && preds[m] == copy_toks[m] {
                                    m += 1;
                                }
                                (m, preds[m])
                            };
                            stats.target_secs += tt.elapsed().as_secs_f64();
                            stats.pass_tokens += pass.len();
                            stats.spec.steps += 1;
                            stats.spec.drafted += cap_len;
                            stats.lookup_drafted += cap_len;

                            let keep_pos = pos_before + matched + 1;
                            if keep_pos < self.seq_len() {
                                self.truncate(keep_pos)?;
                            }
                            stats.spec.accepted += matched;
                            stats.lookup_accepted += matched;
                            cooldown = matched < 2;

                            let mut stopped = false;
                            for &t in &copy_toks[..matched] {
                                out.push(t);
                                if !on_token(t) || stop.contains(&t) || out.len() >= max_tokens {
                                    stopped = true;
                                    break;
                                }
                            }
                            if stopped {
                                break;
                            }
                            anchor = next_anchor;
                            out.push(anchor);
                            if !on_token(anchor) || stop.contains(&anchor) || out.len() >= max_tokens {
                                break;
                            }
                            sam.update(&self.history);
                            continue;
                        }
                    }
                    cooldown = false;
                }

                let tt = Instant::now();
                let (ot, _) = self.forward_slot(0, &[anchor], HeadMode::All)?;
                stats.target_secs += tt.elapsed().as_secs_f64();
                anchor = ot[0];
                out.push(anchor);
                if let Some(ref mut sam) = sam {
                    sam.update(&self.history);
                }
                if !on_token(anchor) || stop.contains(&anchor) {
                    break;
                }
            }
            stats.decode_secs = td.elapsed().as_secs_f64();
            stats.generated = out.len();
            stats.draft_head_secs = self.diag_draft_head_secs.get();
            stats.target_head_secs = self.diag_target_head_secs.get();
            stats.head_cache_misses = self.diag_head_misses.get();
            stats.selector_cache_misses = self.diag_sel_misses.get();
            stats.target_res_ms = self.diag_target_res_ms.get();
            stats.target_io_ms = self.diag_target_io_ms.get();
            stats.loop_tier_counts = self.loop_tier_counts();
            stats.loop_avg_passes = loop_avg_passes_from_counts(stats.loop_tier_counts);
            return Ok((out, stats));
        }

        // Wave 5.6+ Speculative DFlash-2 + depth-32 adaptive trees + 2-block chaining + Depth1Fork
        // + SAM copy-lookup (skip & post-block linear extension) + exact `lse_top_m` + dynamic
        // T=16/T=32 latency curve calibration (100% exact greedy parity!).
        let mut sam = SamLookup::new();
        sam.update(&self.history);
        let lookup_max = self.opts.lookup.min(self.opts.max_tok.saturating_sub(1));
        let max_lookup_level = LOOKUP_STEPS
            .iter()
            .rposition(|&s| s <= lookup_max)
            .unwrap_or(0);
        let strong_level = self.opts.lookup_strong_level.min(max_lookup_level);
        let skip_min_env = std::env::var("LOOPY_GLIMMER_SKIP_DRAFT_MIN_MATCH")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok());
        let skip_min_explicit = skip_min_env.is_some();
        let skip_min = skip_min_env.unwrap_or(self.opts.lookup_strong_match);
        let skip_min_len = std::env::var("LOOPY_GLIMMER_SKIP_DRAFT_MIN_LEN")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(max_d, |v| v.clamp(4, max_d.max(4)));
        let cold_skip_cap = tuning("LOOPY_GLIMMER_LOOKUP_COLD_SKIP_CAP", 47.) as usize;
        let skip_warm_ema = tuning("LOOPY_GLIMMER_SKIP_WARM_EMA", 0.0).clamp(0.0, 1.0);
        let ext_min_path_p = tuning("LOOPY_GLIMMER_LOOKUP_EXT_PATH_P", 0.05);
        let hybrid_copy_min_p = tuning("LOOPY_GLIMMER_HYBRID_COPY_MIN_P", 0.25).clamp(0.0, 1.0);
        let adaptive_tree = env_flag("LOOPY_GLIMMER_ADAPTIVE_TREE", true);
        // Calibrated for Apple Silicon Metal using live measured T=16 vs T=32 FFN probe ratio
        // when available (auto-unlocks T=32 trees when single-weight-read `M=32` NAX is active!).
        let streamed = self.weights.has_streamed_layers();
        let dfl_streamed = self.drafter_streamed_layers() > 0;
        let nax_reg = self.nax_reg_active();
        let t32_ratio = match (self.t16_ffn_ms, self.t32_ffn_ms) {
            (Some(t16), Some(t32)) if t16 > 0.05 && t32 > 0.05 => Some((t32 / t16) as f32),
            _ => None,
        };
        let fast_m32 = nax_reg && t32_ratio.is_some_and(|r| r <= 1.10);
        let default_draft_ms = if let Some(dms) = self.dfl_probe_ms {
            (dms as f32 * 1.35).clamp(6.0, 300.0)
        } else if streamed || dfl_streamed {
            48.0
        } else {
            16.0
        };
        let adaptive_draft_ms = tuning("LOOPY_GLIMMER_ADAPTIVE_DRAFT_MS", default_draft_ms);
        // When `q4q_nax_reg` (`NAX_M=16`) is active, T=16 executes in the same tile as T=8 and
        // unlocks NAX for all 3/4/5-bit weight types, so floor `tree_min_k` at 15 (unless capped).
        let tree_min_default = if nax_reg && max_d >= 15 && self.opts.tree_nodes >= 15 { 15. } else { 7. };
        let tree_min_k = (tuning("LOOPY_GLIMMER_TREE_MIN_K", tree_min_default) as usize).clamp(7, GLM_MAX_TREE - 1);
        let tree_max_default = if fast_m32 && self.opts.max_tok >= 32 {
            // Single-weight-read M=32 NAX active with <=10% warm GPU overhead over T=16: unlocks
            // wider trees + 2-block chaining + Depth1Fork on both Mac and iPhone 17 Pro.
            31.
        } else if cfg!(target_os = "ios") {
            if nax_reg { 15. } else { 7. }
        } else if nax_reg && !streamed {
            15.
        } else {
            31.
        };
        let tree_max = (tuning("LOOPY_GLIMMER_TREE_MAX", tree_max_default) as usize).min(GLM_MAX_TREE - 1);
        let cut_tail_scale = tuning("LOOPY_GLIMMER_CUT_TAIL_SCALE", 1.0).clamp(0.05, 2.0);
        let cut_corr_decay = tuning("LOOPY_GLIMMER_CUT_CORR_DECAY", 0.0).clamp(0.0, 1.0);
        let tree_lat = if std::env::var("LOOPY_GLIMMER_TREE_LAT_MS").is_ok() {
            TreeLatencyCurve::from_env()
        } else if streamed && nax_reg {
            // Streamed-layer NAX profile (e.g. WSP 36/52 on 8 GiB iPhone): NVMe DMA is fixed
            // across T=8..16 and NAX makes T=16 faster than T=8 non-NAX.
            let r = t32_ratio.unwrap_or(1.18).clamp(1.0, 1.8);
            TreeLatencyCurve {
                ms_t8: 440.0,
                ms: [440.0, 440.0 * r, 440.0 * r, 660.0, 800.0, 1100.0, 1400.0],
            }
        } else if streamed {
            // Streamed-layer non-NAX profile: NVMe DMA is fixed across T=8..16.
            TreeLatencyCurve { ms_t8: 440.0, ms: [520.0, 680.0, 820.0, 1100.0, 1400.0, 1950.0, 2500.0] }
        } else if nax_reg {
            // Scale target latency directly from live measured `t16_ffn_ms` / `t32_ffn_ms`.
            // FFN is ~65% of a full target layer (QKVG + Wo + GQA attn + head_coarse_1b add ~50%
            // on top and grow faster than FFN from T=16 to T=32, so full-pass ratio >= 1.28 on M6).
            let scale = self.weights.config().n_layers as f32 * 1.50;
            let t16 = self
                .t16_ffn_ms
                .map_or(108.0f32, |m| (m as f32 * scale).clamp(50.0, 500.0));
            let r = t32_ratio.map_or(1.58, |r| (r * 1.12).max(1.28)).clamp(1.08, 2.2);
            let t32 = t16 * r;
            TreeLatencyCurve {
                ms_t8: t16 * 1.02,
                ms: [t16, t32, t32, t32 * 1.45, t32 * 1.88, t32 * 2.80, t32 * 3.70],
            }
        } else {
            // Measured pre-NAX Apple M6 curve: T8=113ms, T16=196ms, T24/32=355ms, T48=520ms, T64=680ms.
            TreeLatencyCurve { ms_t8: 113.0, ms: [196.0, 355.0, 355.0, 520.0, 680.0, 1000.0, 1320.0] }
        };
        let mut tree_cal = TreeCalibration::from_env();
        let mut graft_cfg = UnifiedGraftConfig::from_env(lookup_max > 0);
        if tree_min_k <= 7 {
            // On compact T=8 trees, the wide-tree defaults (shallow_temp=1.35, shape_decay=0.15)
            // over-widen depth 1-2 and increase verified tokens per reply, and weak m=2..4 SAM
            // grafts displace higher-probability draft nodes.
            if std::env::var("LOOPY_GLIMMER_TREE_SHALLOW_TEMP").is_err() {
                tree_cal.shallow_temp = 0.0;
            }
            if std::env::var("LOOPY_GLIMMER_TREE_SHAPE_DECAY").is_err() {
                tree_cal.shape_decay = 0.0;
            }
            if std::env::var("LOOPY_GLIMMER_GRAFT_MIN_MATCH").is_err()
                && std::env::var("LOOPY_GLIMMER_GRAFT_MIN_M").is_err()
            {
                graft_cfg.min_match = graft_cfg.min_match.max(5);
            }
            if std::env::var("LOOPY_GLIMMER_GRAFT_BIGRAM").is_err() {
                graft_cfg.allow_bigram_topk = false;
            }
        }
        let dyn_block = env_flag("LOOPY_GLIMMER_DYN_BLOCK", true);
        let default_chain_p = if fast_m32 && !dfl_streamed { 0.45 } else { 0.65 };
        let chain_tree_p = tuning("LOOPY_GLIMMER_CHAIN_TREE_P", default_chain_p);
        let chain_tree_bias = tuning("LOOPY_GLIMMER_CHAIN_TREE_BIAS", -0.35).min(0.0);
        let fork_draft = env_flag("LOOPY_GLIMMER_FORK_DRAFT", false);
        let fork_max_p1 = tuning("LOOPY_GLIMMER_FORK_MAX_P1", 0.55);
        let fork_min_p2 = tuning("LOOPY_GLIMMER_FORK_MIN_P2", 0.25);
        let fork_block = (tuning("LOOPY_GLIMMER_FORK_BLOCK", 8.0) as usize).clamp(4, GLM_MAX_BLOCK);

        let mut lookup_level = 0usize;
        let mut ema = 0.35f32;
        let mut cooldown = false;
        let hist_cap = max_d + 2;
        stats.spec.hist = vec![0; hist_cap];

        // Prefetched DFlash-2 lattice from the previous step's fused `commit_inject_and_draft` CB.
        #[allow(clippy::type_complexity)]
        let mut pending_lattice: Option<(u32, usize, Vec<u32>, Vec<f32>, Vec<f32>, usize, Option<Vec<f32>>)> = None;
        let mut window_buf: Vec<u32> = Vec::with_capacity(max_d + 2);

        while out.len() < max_tokens && self.seq_len() < self.opts.ctx_len {
            let room = (max_tokens - out.len()).min(self.opts.ctx_len - self.seq_len() - 1);
            if room == 0 {
                let tt = Instant::now();
                let (ot, _) = self.forward_slot(0, &[anchor], HeadMode::All)?;
                stats.target_secs += tt.elapsed().as_secs_f64();
                anchor = ot[0];
                out.push(anchor);
                let _ = on_token(anchor);
                break;
            }

            // Check SAM copy continuation from earlier context ending with `anchor`.
            let (copy_toks, copy_m) = if lookup_max > 0 {
                sam.query(
                    &self.history,
                    &[anchor],
                    self.opts.lookup_min_match.max(4),
                    room.min(max_d + lookup_max),
                )
            } else {
                (Vec::new(), 0)
            };

            let eff_skip_min = effective_skip_min(
                skip_min,
                skip_min_explicit,
                graft_cfg.hybrid_copy_tree,
                self.opts.tree_nodes > 0,
                lookup_level,
                ema,
                skip_warm_ema,
            );
            let skip_cap = if lookup_max > 0 {
                skip_draft_limit_with_min_len(
                    copy_m,
                    copy_toks.len(),
                    lookup_level,
                    strong_level,
                    max_lookup_level,
                    eff_skip_min,
                    cold_skip_cap,
                    max_d,
                    skip_min_len,
                    cooldown,
                )
            } else {
                None
            };

            if let Some(cap) = skip_cap {
                // Discard any prefetched lattice since we are skipping drafting on this copy streak.
                pending_lattice = None;
                let cap_len = cap.min(copy_toks.len()).min(room).min(verify_cap);
                let mut pass = Vec::with_capacity(1 + cap_len);
                pass.push(anchor);
                pass.extend_from_slice(&copy_toks[..cap_len]);
                let pos_before = self.seq_len();
                let tt = Instant::now();
                let (matched, next_anchor) = if lazy_disk_head {
                    self.forward_slot_coarse(0, &pass)?;
                    let mut m = 0usize;
                    let mut wave = [0usize; 8];
                    let next_a = loop {
                        if m.is_multiple_of(8) {
                            let w_end = (m + 8).min(pass.len());
                            for (wi, idx) in (m..w_end).enumerate() {
                                wave[wi] = idx;
                            }
                            self.prefetch_target_nodes_from_disk(&wave[..w_end - m])?;
                        }
                        let pred = self.refine_target_node_from_disk(m)?;
                        if m < cap_len && pred == copy_toks[m] {
                            m += 1;
                        } else {
                            break pred;
                        }
                    };
                    (m, next_a)
                } else {
                    let (preds, _) = self.forward_slot(0, &pass, HeadMode::All)?;
                    let mut m = 0usize;
                    while m < cap_len && preds[m] == copy_toks[m] {
                        m += 1;
                    }
                    (m, preds[m])
                };
                stats.target_secs += tt.elapsed().as_secs_f64();
                stats.draft_skipped_steps += 1;
                stats.pass_tokens += pass.len();
                stats.spec.steps += 1;
                stats.spec.drafted += cap_len;
                stats.lookup_drafted += cap_len;

                let accept_total = matched + 1;
                let keep_pos = pos_before + accept_total;
                if keep_pos < self.seq_len() {
                    self.truncate(keep_pos)?;
                }

                stats.spec.accepted += matched;
                stats.lookup_accepted += matched;
                let hb = matched.min(hist_cap - 1);
                stats.spec.hist[hb] += 1;
                let used_lvl = LOOKUP_STEPS
                    .iter()
                    .position(|&s| s >= cap_len)
                    .unwrap_or(max_lookup_level);
                lookup_level = if matched == cap_len {
                    promote_lookup_level(used_lvl, lookup_level, self.opts.lookup_ramp, max_lookup_level)
                } else {
                    0
                };
                cooldown = matched < 3;
                ema = 0.7 * ema + 0.3 * (matched as f32 / cap_len.max(1) as f32);

                let mut stopped = false;
                for &t in &copy_toks[..matched] {
                    out.push(t);
                    if !on_token(t) || stop.contains(&t) || out.len() >= max_tokens {
                        stopped = true;
                        break;
                    }
                }
                if stopped {
                    break;
                }
                anchor = next_anchor;
                out.push(anchor);
                if !on_token(anchor) || stop.contains(&anchor) || out.len() >= max_tokens {
                    break;
                }
                sam.update(&self.history);
                // Inject accepted taps; skip prefetching draft if we're in a hot verbatim streak!
                let t_dr = Instant::now();
                let rem_room = (max_tokens - out.len()).min(self.opts.ctx_len.saturating_sub(self.seq_len() + 1));
                let next_has_skip = lookup_max > 0 && {
                    let (_, nm) = sam.query(&self.history, &[anchor], self.opts.lookup_min_match.max(4), 1);
                    nm >= eff_skip_min
                };
                let want_prefetch = lookup_level == 0 && !next_has_skip && rem_room >= 2;
                let eff_tree_cap = if self.opts.tree_nodes > 0 && p_min == 0.0 {
                    (if adaptive_tree {
                        self.opts.tree_nodes.max(tree_max)
                    } else {
                        self.opts.tree_nodes
                    })
                    .min(self.effective_thermal_tree_cap())
                    .min(GLM_MAX_TREE - 1)
                    .min(self.scratch.max_head_tok - 1)
                    .max(1)
                } else {
                    max_d
                };
                let pref_d = if dyn_block && adaptive_tree && tree_min_k <= 7 && ema < 0.45 && lookup_level == 0 {
                    7usize.min(max_d)
                } else {
                    max_d
                }
                .min(eff_tree_cap);
                let next_nb = if want_prefetch {
                    Some((pref_d + 1).min(rem_room + 1))
                } else {
                    None
                };
                if let Some((c, u, sc, tk, lse)) =
                    self.commit_inject_and_draft(None, &pass[..accept_total], pos_before, anchor, next_nb)?
                {
                    pending_lattice = Some((anchor, next_nb.unwrap(), c, u, sc, tk, lse));
                }
                stats.draft_secs += t_dr.elapsed().as_secs_f64();
                continue;
            }

            // Dynamic draft block size on M6: draft 8 tokens (mma_f32 + T8 head = ~8ms) when EMA
            // is low and adaptive_tree_cut targets T=8; expand to 16 tokens when confident.
            // Never draft slots past the active tree budget (unreachable in a `tree_cap`-node tree).
            let eff_tree_cap = if self.opts.tree_nodes > 0 && room >= 2 && p_min == 0.0 {
                (if adaptive_tree {
                    self.opts.tree_nodes.max(tree_max)
                } else {
                    self.opts.tree_nodes
                })
                .min(self.effective_thermal_tree_cap())
                .min(GLM_MAX_TREE - 1)
                .min(self.scratch.max_head_tok - 1)
                .max(1)
            } else {
                max_d
            };
            let step_d = if dyn_block && self.opts.tree_nodes > 0 && adaptive_tree && tree_min_k <= 7 && ema < 0.45 && lookup_level == 0 {
                7usize.min(max_d)
            } else {
                max_d
            }
            .min(eff_tree_cap);
            let n_block = (step_d + 1).min(room + 1);
            let (cand, _unary, scores, top_k, lse_top_m) = match pending_lattice.take() {
                Some((pa, pnb, c, u, sc, tk, lse)) if pa == anchor && pnb == n_block => {
                    (c, u, sc, tk, lse)
                }
                _ => {
                    let t_dr = Instant::now();
                    let lat = self.draft_lattice_with_lse(anchor, n_block)?;
                    stats.draft_secs += t_dr.elapsed().as_secs_f64();
                    lat
                }
            };
            let n_slots = n_block - 1;

            // Walk Block 1's greedy spine + confidence product for 2-block chaining & linear lookup ext.
            let mut spine_tokens = [0u32; GLM_MAX_BLOCK];
            let mut spine_len = 0usize;
            let mut path_p = 1.0f32;
            {
                let mut pred = 0usize;
                for s in 0..n_slots.min(GLM_MAX_BLOCK) {
                    let col = &scores[s * top_k * top_k + pred * top_k..s * top_k * top_k + (pred + 1) * top_k];
                    let mut best = 0usize;
                    for k in 1..top_k {
                        if col[k] > col[best] {
                            best = k;
                        }
                    }
                    let sum: f32 = col.iter().map(|&v| (v - col[best]).exp()).sum();
                    let p = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                    if p_min > 0.0 && p < p_min {
                        break;
                    }
                    path_p *= p;
                    pred = best;
                    spine_tokens[s] = cand[s * top_k + best];
                    spine_len = s + 1;
                }
            }

            // Linear post-block SAM lookup extension (ported from CUDA engine): when DFlash-2's
            // confident 15-token block enters a strong/warm suffix match, swallow 16..112 copied
            // tokens in one linear verification pass instead of trapping them inside a 15/31 tree.
            let mut linear_ext_toks: Vec<u32> = Vec::new();
            let mut linear_ext_level: usize = 0;
            let linear_room = room.min(verify_cap);
            if lookup_max > 0
                && spine_len == max_d
                && linear_room > spine_len
                && (lookup_level > 0 || self.opts.lookup_strong_match > 0)
            {
                window_buf.clear();
                window_buf.push(anchor);
                window_buf.extend_from_slice(&spine_tokens[..spine_len]);
                let min_m = if ema < 0.25 {
                    self.opts.lookup_min_match.max(6)
                } else {
                    self.opts.lookup_min_match
                };
                let ext_cap = lookup_max.min(linear_room - spine_len);
                let (mut more, matched) = sam.query(&self.history, &window_buf, min_m, ext_cap);
                let strong = self.opts.lookup_strong_match;
                let confident_block = path_p >= ext_min_path_p || self.opts.tree_nodes == 0;
                let cap_level = max_lookup_level.min(3);
                let level = if self.opts.tree_nodes > 0 && graft_cfg.enabled {
                    if strong > 0 && matched >= strong {
                        if graft_cfg.hybrid_copy_tree && lookup_level == 0 && path_p < hybrid_copy_min_p {
                            0
                        } else if lookup_level == 0 && matched < 16 {
                            2.min(cap_level)
                        } else {
                            lookup_level.max(strong_level).min(cap_level)
                        }
                    } else if confident_block && lookup_level >= 1 && matched >= 6 {
                        lookup_level.min(cap_level)
                    } else {
                        0
                    }
                } else if strong > 0 && matched >= strong {
                    if lookup_level == 0 && matched < 16 {
                        2.min(cap_level)
                    } else {
                        lookup_level.max(strong_level).min(cap_level)
                    }
                } else if (self.opts.tree_nodes > 0 && matched < 6) || (ema < 0.25 && lookup_level <= 1) {
                    0
                } else {
                    lookup_level.min(cap_level)
                };
                if level > 0 && !more.is_empty() {
                    more.truncate(LOOKUP_STEPS[level].min(ext_cap));
                    if !more.is_empty() {
                        linear_ext_toks = more;
                        linear_ext_level = level;
                    }
                }
            }

            let use_tree = linear_ext_toks.is_empty() && self.opts.tree_nodes > 0 && room >= 2 && p_min == 0.0;
            if use_tree {
                let max_depth = (GLM_TREE_DEPTH - 1).min(room);
                let limit = verify_cap.min(GLM_MAX_TREE - 1).min(self.effective_thermal_tree_cap());
                let max_budget = if adaptive_tree {
                    self.opts.tree_nodes.max(tree_max)
                } else {
                    self.opts.tree_nodes
                }
                .min(limit)
                .min(room);

                // Optional secondary DFlash-2 lattice merged into the unified tree:
                // 1) Tree-preserving 2-block speculative chaining when Block 1 is confident, OR
                // 2) Conditional depth-1 fork drafting (`LOOPY_GLIMMER_FORK_DRAFT`) on high-entropy forks.
                let can_chain = can_chain_tree_step(
                    chain_tree_p,
                    path_p,
                    n_slots,
                    spine_len,
                    max_d,
                    max_depth,
                    max_budget,
                    self.seq_len(),
                    self.opts.ctx_len,
                );
                let sam_leaf_matched = if can_chain && lookup_max > 0 {
                    window_buf.clear();
                    window_buf.push(anchor);
                    window_buf.extend_from_slice(&spine_tokens[..spine_len]);
                    sam.query(&self.history, &window_buf, 4, 1).1 >= 4
                } else {
                    false
                };
                #[allow(clippy::type_complexity)]
                let sec_lat_owned: Option<(SecondaryAttach, Vec<u32>, Vec<f32>, usize, usize, Option<Vec<f32>>)> =
                    if can_chain && !sam_leaf_matched {
                        let td2 = Instant::now();
                        let (c2, _u2, sc2, tk2, lse2) =
                            self.draft_lattice_chain(spine_tokens[spine_len - 1], n_block, spine_len)?;
                        stats.draft_secs += td2.elapsed().as_secs_f64();
                        stats.chained_steps += 1;
                        Some((
                            SecondaryAttach::DepthEndLeaf {
                                spine_tokens,
                                spine_len,
                                attach_logp_bias: chain_tree_bias,
                            },
                            c2,
                            sc2,
                            tk2,
                            n_slots,
                            lse2,
                        ))
                    } else if fork_draft && !dfl_streamed && n_slots >= 2 && max_depth >= 2 && max_budget >= 15 {
                        if let Some(fork_tok) = select_depth1_fork(&cand, &scores, top_k, fork_max_p1, fork_min_p2) {
                            let td2 = Instant::now();
                            let fb = fork_block.min(n_block).max(4);
                            let (c2, _u2, sc2, tk2, lse2) = self.draft_lattice_fork(anchor, fork_tok, fb)?;
                            stats.draft_secs += td2.elapsed().as_secs_f64();
                            Some((
                                SecondaryAttach::Depth1Fork { fork_tok },
                                c2,
                                sc2,
                                tk2,
                                fb - 2,
                                lse2,
                            ))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                let sec_ref = sec_lat_owned.as_ref().map(|(attach, c2, sc2, tk2, ns2, lse2)| SecondaryLattice {
                    attach: *attach,
                    cand: c2.as_slice(),
                    scores: sc2.as_slice(),
                    top_k: *tk2,
                    n_slots: *ns2,
                    lse_top_m: lse2.as_deref(),
                });

                let (mut tree_toks, mut tree_parents, tree_logps, mut tree_is_lookup) =
                    build_hybrid_tree_with_secondary(
                        &cand,
                        &scores,
                        top_k,
                        n_slots,
                        max_budget,
                        max_depth,
                        tree_cal,
                        lse_top_m.as_deref(),
                        sec_ref.as_ref(),
                        if lookup_max > 0 || tree_cal.context_prior > 0.0 {
                            Some(&sam)
                        } else {
                            None
                        },
                        &self.history,
                        anchor,
                        graft_cfg,
                        ema,
                    );

                if adaptive_tree && tree_toks.len() > tree_min_k {
                    let step_draft_ms = if sec_ref.is_some() {
                        2.0 * adaptive_draft_ms
                    } else {
                        adaptive_draft_ms
                    };
                    let cut = adaptive_tree_cut_damped(
                        &tree_logps,
                        Some(&tree_parents),
                        room,
                        step_draft_ms,
                        tree_lat,
                        tree_min_k.min(max_budget),
                        cut_tail_scale,
                        cut_corr_decay,
                    );
                    tree_toks.truncate(cut);
                    tree_parents.truncate(cut);
                    tree_is_lookup.truncate(cut);
                }

                let grafted = tree_is_lookup.iter().filter(|&&b| b).count();
                let mut pass_toks = Vec::with_capacity(1 + tree_toks.len());
                pass_toks.push(anchor);
                pass_toks.extend_from_slice(&tree_toks);
                let mut pass_parents = Vec::with_capacity(1 + tree_parents.len());
                pass_parents.push(0u8);
                pass_parents.extend_from_slice(&tree_parents);

                let pos_before = self.seq_len();
                let tt = Instant::now();
                let mut keep = vec![0u32];
                let mut accepted_pass = vec![anchor];
                let mut accepted_drafts = Vec::new();
                let mut lk_acc = 0usize;
                let next_anchor = if lazy_disk_head {
                    self.forward_tree_coarse(&pass_toks, &pass_parents)?;
                    let mut cur = 0usize;
                    let mut final_pred = None;
                    while accepted_drafts.len() < room {
                        let want = self.refine_target_node_from_disk(cur)?;
                        let child = (cur + 1..pass_toks.len())
                            .find(|&i| pass_parents[i] as usize == cur && pass_toks[i] == want);
                        match child {
                            Some(ch) => {
                                keep.push(ch as u32);
                                accepted_pass.push(want);
                                accepted_drafts.push(want);
                                if tree_is_lookup[ch - 1] {
                                    lk_acc += 1;
                                }
                                cur = ch;
                            }
                            None => {
                                final_pred = Some(want);
                                break;
                            }
                        }
                    }
                    match final_pred {
                        Some(p) => p,
                        None => self.refine_target_node_from_disk(cur)?,
                    }
                } else {
                    let (preds, _) = self.forward_tree(&pass_toks, &pass_parents)?;
                    let mut cur = 0usize;
                    while accepted_drafts.len() < room {
                        let want = preds[cur];
                        let child = (cur + 1..pass_toks.len())
                            .find(|&i| pass_parents[i] as usize == cur && pass_toks[i] == want);
                        match child {
                            Some(ch) => {
                                keep.push(ch as u32);
                                accepted_pass.push(want);
                                accepted_drafts.push(want);
                                if tree_is_lookup[ch - 1] {
                                    lk_acc += 1;
                                }
                                cur = ch;
                            }
                            None => break,
                        }
                    }
                    preds[cur]
                };
                stats.target_secs += tt.elapsed().as_secs_f64();
                stats.pass_tokens += pass_toks.len();
                stats.spec.steps += 1;
                stats.spec.drafted += tree_toks.len();
                stats.lookup_drafted += grafted;
                let matched = accepted_drafts.len();
                stats.spec.accepted += matched;
                stats.lookup_accepted += lk_acc;
                let hb = matched.min(hist_cap - 1);
                stats.spec.hist[hb] += 1;
                if matched >= n_slots {
                    lookup_level = (lookup_level + 1).min(max_lookup_level);
                } else {
                    lookup_level = 0;
                }
                cooldown = false;
                ema = 0.7 * ema + 0.3 * (matched as f32 / n_slots.max(1) as f32);

                let mut stopped = false;
                for &t in &accepted_drafts {
                    out.push(t);
                    if !on_token(t) || stop.contains(&t) || out.len() >= max_tokens {
                        stopped = true;
                        break;
                    }
                }
                let will_stop = stopped || {
                    out.push(next_anchor);
                    !on_token(next_anchor) || stop.contains(&next_anchor) || out.len() >= max_tokens
                };

                // Fused single-CB tree_commit + tap_gather + dfl_inject + next draft_lattice!
                let t_dr = Instant::now();
                let next_pos = pos_before + keep.len();
                let next_room = (max_tokens.saturating_sub(out.len()))
                    .min(self.opts.ctx_len.saturating_sub(next_pos + 1));
                let next_has_skip = lookup_max > 0 && !cooldown && {
                    let mut tail = Vec::with_capacity(accepted_pass.len() + 1);
                    tail.extend_from_slice(&accepted_pass);
                    tail.push(next_anchor);
                    let (_, nm) = sam.query(&self.history, &tail, self.opts.lookup_min_match.max(4), 1);
                    nm >= eff_skip_min
                };
                let eff_tree_cap = if self.opts.tree_nodes > 0 && p_min == 0.0 {
                    (if adaptive_tree {
                        self.opts.tree_nodes.max(tree_max)
                    } else {
                        self.opts.tree_nodes
                    })
                    .min(self.effective_thermal_tree_cap())
                    .min(GLM_MAX_TREE - 1)
                    .min(self.scratch.max_head_tok - 1)
                    .max(1)
                } else {
                    max_d
                };
                let pref_d = if dyn_block && adaptive_tree && tree_min_k <= 7 && ema < 0.45 && lookup_level == 0 {
                    7usize.min(max_d)
                } else {
                    max_d
                }
                .min(eff_tree_cap);
                let next_nb = if !will_stop && !next_has_skip && next_room >= 2 {
                    Some((pref_d + 1).min(next_room + 1))
                } else {
                    None
                };
                if let Some((c, u, sc, tk, lse)) = self.commit_inject_and_draft(
                    Some(&keep),
                    &accepted_pass,
                    pos_before,
                    next_anchor,
                    next_nb,
                )? {
                    pending_lattice = Some((next_anchor, next_nb.unwrap(), c, u, sc, tk, lse));
                }
                stats.draft_secs += t_dr.elapsed().as_secs_f64();
                sam.update(&self.history);

                if will_stop {
                    break;
                }
                anchor = next_anchor;
            } else {
                // Linear chain walk (or DFlash-2 block + linear SAM lookup extension)
                let mut draft = Vec::with_capacity(spine_len + linear_ext_toks.len());
                draft.extend_from_slice(&spine_tokens[..spine_len]);
                let ext_len = linear_ext_toks.len();
                draft.extend_from_slice(&linear_ext_toks);
                let mut pass = Vec::with_capacity(1 + draft.len());
                pass.push(anchor);
                pass.extend_from_slice(&draft);
                let pos_before = self.seq_len();
                let tt = Instant::now();
                let (matched, next_anchor) = if lazy_disk_head {
                    self.forward_slot_coarse(0, &pass)?;
                    let mut m = 0usize;
                    let mut wave = [0usize; 8];
                    let next_a = loop {
                        if ext_len > 0 && m.is_multiple_of(8) {
                            let w_end = (m + 8).min(pass.len());
                            for (wi, idx) in (m..w_end).enumerate() {
                                wave[wi] = idx;
                            }
                            self.prefetch_target_nodes_from_disk(&wave[..w_end - m])?;
                        }
                        let pred = self.refine_target_node_from_disk(m)?;
                        if m < draft.len() && pred == draft[m] {
                            m += 1;
                        } else {
                            break pred;
                        }
                    };
                    (m, next_a)
                } else {
                    let (preds, _) = self.forward_slot(0, &pass, HeadMode::All)?;
                    let mut m = 0usize;
                    while m < draft.len() && preds[m] == draft[m] {
                        m += 1;
                    }
                    (m, preds[m])
                };
                stats.target_secs += tt.elapsed().as_secs_f64();
                stats.pass_tokens += pass.len();
                stats.spec.steps += 1;
                stats.spec.drafted += draft.len();
                stats.lookup_drafted += ext_len;

                let accept_total = matched + 1;
                let keep_pos = pos_before + accept_total;
                if keep_pos < self.seq_len() {
                    self.truncate(keep_pos)?;
                }

                stats.spec.accepted += matched;
                let lk_acc = matched.saturating_sub(spine_len);
                stats.lookup_accepted += lk_acc;
                let hb = matched.min(hist_cap - 1);
                stats.spec.hist[hb] += 1;
                if ext_len > 0 {
                    lookup_level = if matched == draft.len() {
                        promote_lookup_level(
                            linear_ext_level,
                            lookup_level,
                            self.opts.lookup_ramp,
                            max_lookup_level,
                        )
                    } else if lk_acc > 0 {
                        lookup_level.max(1).min(max_lookup_level)
                    } else {
                        0
                    };
                    ema = 0.7 * ema + 0.3 * (matched as f32 / draft.len().max(1) as f32);
                }

                let mut stopped = false;
                for &t in &draft[..matched] {
                    out.push(t);
                    if !on_token(t) || stop.contains(&t) || out.len() >= max_tokens {
                        stopped = true;
                        break;
                    }
                }
                let will_stop = stopped || {
                    out.push(next_anchor);
                    !on_token(next_anchor) || stop.contains(&next_anchor) || out.len() >= max_tokens
                };

                let t_dr = Instant::now();
                let next_room = (max_tokens.saturating_sub(out.len()))
                    .min(self.opts.ctx_len.saturating_sub(self.seq_len() + 1));
                let next_has_skip = lookup_max > 0 && ext_len > 0 && {
                    let (_, nm) = sam.query(&self.history, &[next_anchor], self.opts.lookup_min_match.max(4), 1);
                    nm >= eff_skip_min
                };
                let next_nb = if !will_stop && !next_has_skip && next_room >= 2 {
                    Some((max_d + 1).min(next_room + 1))
                } else {
                    None
                };
                if let Some((c, u, sc, tk, lse)) = self.commit_inject_and_draft(
                    None,
                    &pass[..accept_total],
                    pos_before,
                    next_anchor,
                    next_nb,
                )? {
                    pending_lattice = Some((next_anchor, next_nb.unwrap(), c, u, sc, tk, lse));
                }
                stats.draft_secs += t_dr.elapsed().as_secs_f64();
                sam.update(&self.history);

                if will_stop {
                    break;
                }
                anchor = next_anchor;
            }
        }

        stats.decode_secs = td.elapsed().as_secs_f64();
        stats.generated = out.len();
        stats.draft_head_secs = self.diag_draft_head_secs.get();
        stats.target_head_secs = self.diag_target_head_secs.get();
        stats.head_cache_misses = self.diag_head_misses.get();
        stats.selector_cache_misses = self.diag_sel_misses.get();
        stats.target_res_ms = self.diag_target_res_ms.get();
        stats.target_io_ms = self.diag_target_io_ms.get();
        stats.loop_tier_counts = self.loop_tier_counts();
        stats.loop_avg_passes = loop_avg_passes_from_counts(stats.loop_tier_counts);
        Ok((out, stats))
    }

    /// Multi-user synchronous batched greedy generation for benchmarking & parity verification.
    pub fn generate_batch_greedy(
        &mut self,
        prompts: &[&[u32]],
        max_tokens: &[usize],
        stop: &[u32],
    ) -> Result<GlimmerBatchRunStats> {
        let b = prompts.len();
        if b == 0 || b > self.max_batch || max_tokens.len() != b {
            return Err(EngineError::InvalidArgument(format!(
                "batch size {b} outside 1..={} (max_tokens len {})",
                self.max_batch,
                max_tokens.len()
            )));
        }
        self.reset_all_slots();
        let t_wall = Instant::now();
        let mut streams: Vec<Vec<u32>> = max_tokens.iter().map(|&m| Vec::with_capacity(m)).collect();
        let mut active: Vec<(usize, u32)> = Vec::with_capacity(b);
        let mut prompt_tokens = 0usize;

        for (slot, p) in prompts.iter().enumerate() {
            prompt_tokens += p.len();
            if max_tokens[slot] == 0 {
                continue;
            }
            let first = self.prefill_slot(slot, p)?;
            streams[slot].push(first);
            if !stop.contains(&first)
                && max_tokens[slot] > 1
                && self.seq_len_slot(slot) < self.opts.ctx_len
            {
                active.push((slot, first));
            }
        }
        let prefill_secs = t_wall.elapsed().as_secs_f64();

        let t_dec = Instant::now();
        let mut decode_steps = 0usize;
        while !active.is_empty() {
            let preds = self.step_batch(&active)?;
            decode_steps += 1;
            let mut new_active = Vec::with_capacity(preds.len());
            for (slot, tok) in preds {
                streams[slot].push(tok);
                let done = stop.contains(&tok)
                    || streams[slot].len() >= max_tokens[slot]
                    || self.seq_len_slot(slot) + 1 > self.opts.ctx_len;
                if !done {
                    new_active.push((slot, tok));
                }
            }
            active = new_active;
        }
        let decode_secs = t_dec.elapsed().as_secs_f64();
        let wall_secs = t_wall.elapsed().as_secs_f64();
        let generated_tokens: usize = streams.iter().map(Vec::len).sum();

        Ok(GlimmerBatchRunStats {
            batch_size: b,
            prompt_tokens,
            generated_tokens,
            prefill_secs,
            decode_secs,
            wall_secs,
            decode_steps,
            streams,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_load_does_not_leave_a_check_running_during_fallback() {
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let worker = std::thread::spawn(move || {
            // The channel closes when the worker releases its marker.
            drop(tx);
        });
        drop(NaxCheck(Some(worker)));
        assert_eq!(rx.try_recv(), Err(std::sync::mpsc::TryRecvError::Disconnected));
    }

    #[test]
    fn accelerator_timing_distinguishes_slow_passes_from_failed_commands() {
        for (short, slow, rounds, use_fast) in [(true, false, 5, true), (false, false, 3, true), (false, true, 7, false)] {
            for fail in 0..=rounds + 1 {
                let mut calls = 0;
                let (on, _, ms) = time_accelerator(short, || Ok(1.0), || {
                    calls += 1;
                    if calls == fail {
                        return Err(EngineError::InvalidConfig("injected failure".into()));
                    }
                    Ok(if slow { 1.2 } else { 0.5 })
                }).unwrap();
                assert_eq!(calls, if fail == 0 { rounds + 1 } else { fail });
                assert_eq!(on, fail == 0 && use_fast);
                assert_eq!(ms.is_infinite(), fail != 0);
            }
        }
        assert!(time_accelerator(false, || Err(EngineError::Cancelled), || Ok(0.1)).is_err());
    }

    fn fill(row: u32, dst: &mut [u8]) -> Result<()> {
        dst.fill(row as u8);
        Ok(())
    }

    fn check(cache: &DiskHeadRowCache, staged: &StagedHeadRows, rows: &[u32]) {
        for &r in rows {
            assert_eq!(cache.row(staged, r).unwrap(), [r as u8; 4], "row {r}");
        }
    }

    #[test]
    fn head_row_cache_keeps_every_row_of_the_step() {
        let mut cache = DiskHeadRowCache::new(4, 4);
        let staged = cache.load(&[1, 2, 3, 4], fill).unwrap();
        check(&cache, &staged, &[1, 2, 3, 4]);

        // Full cache, and the step hits row 1, the next one to be evicted, next to two misses.
        let mut read = Vec::new();
        let staged = cache
            .load(&[1, 5, 6], |r, dst| {
                read.push(r);
                fill(r, dst)
            })
            .unwrap();
        assert_eq!(read, [5, 6]);
        check(&cache, &staged, &[1, 5, 6]);
        assert!(staged.row_to_idx.is_empty());

        // More rows than the cache holds: misses are staged and the hits stay.
        let staged = cache.load(&[1, 5, 6, 7, 8], fill).unwrap();
        check(&cache, &staged, &[1, 5, 6, 7, 8]);
        assert_eq!(staged.row_to_idx.len(), 2);

        // No cache at all.
        let mut none = DiskHeadRowCache::new(4, 0);
        let staged = none.load(&[1, 2], fill).unwrap();
        check(&none, &staged, &[1, 2]);
    }

    #[test]
    fn head_row_cache_reports_missing_rows() {
        let mut cache = DiskHeadRowCache::new(4, 2);
        let staged = cache.load(&[1, 2], fill).unwrap();
        assert!(cache.row(&staged, 3).is_err());

        // A failed read must not leave a slot that looks valid.
        assert!(cache.load(&[3], |_, _| Err(EngineError::Unsupported("read failed".into()))).is_err());
        assert!(cache.row(&staged, 3).is_err());
    }

    #[test]
    fn head_row_cache_clock_retains_hot_rows() {
        let mut cache = DiskHeadRowCache::new(4, 3);
        // Fill slots 0, 1, 2 with rows 10, 20, 30. All start referenced=true, hand at 0.
        let staged = cache.load(&[10, 20, 30], fill).unwrap();
        check(&cache, &staged, &[10, 20, 30]);

        // Evict one slot for row 40: hand sweeps 0,1,2 clearing referenced, then evicts slot 0 (row 10).
        // Now slots hold [40 (ref=T), 20 (ref=F), 30 (ref=F)], hand at 1.
        let staged = cache.load(&[40], fill).unwrap();
        check(&cache, &staged, &[40]);
        assert!(cache.get(10).is_none());

        // Touch row 20 (hot!) so its referenced bit becomes true, while row 30 stays cold (ref=F).
        let staged = cache.load(&[20], fill).unwrap();
        check(&cache, &staged, &[20]);

        // Insert row 50: hand at 1 sees row 20 is referenced -> gives second chance and evicts cold row 30!
        let mut reads = Vec::new();
        let staged = cache
            .load(&[50], |r, dst| {
                reads.push(r);
                fill(r, dst)
            })
            .unwrap();
        assert_eq!(reads, [50]);
        check(&cache, &staged, &[50]);
        assert!(cache.get(20).is_some(), "hot row 20 should be retained by clock second-chance");
        assert!(cache.get(30).is_none(), "cold row 30 should be evicted before hot row 20");
    }

    #[test]
    fn head_row_cache_load_parallel_matches_serial() {
        let mut cache = DiskHeadRowCache::new(4, 32);
        let rows: Vec<u32> = (1..=24).collect();
        let (staged, misses) = cache.load_parallel(&rows, &fill).unwrap();
        assert_eq!(misses, 24);
        check(&cache, &staged, &rows);

        // Second call with partial overlap hits cached rows and parallel-fetches only the 12 new ones.
        let rows2: Vec<u32> = (13..=36).collect();
        let (staged2, misses2) = cache.load_parallel(&rows2, &fill).unwrap();
        assert_eq!(misses2, 12);
        check(&cache, &staged2, &rows2);

        // Overflow (> cap) goes cleanly to staging without evicting existing entries.
        let rows3: Vec<u32> = (100..=140).collect();
        let (staged3, misses3) = cache.load_parallel(&rows3, &fill).unwrap();
        assert_eq!(misses3, 41);
        check(&cache, &staged3, &rows3);
    }

    /// The one-time measurement runs on the warmed-up context, which the first chat then continues.
    /// Both setups of the memory trial must be timed with the same kernels.
    #[test]
    fn a_second_engine_takes_over_the_kernels() {
        use loopy_gguf::synthetic::{build_mini_glimmer_gguf, MiniGlimmerSpec};
        let gguf = Arc::new(GgufFile::from_bytes(build_mini_glimmer_gguf(&MiniGlimmerSpec::default())).unwrap());
        let load = |kernels| {
            let opts = GlimmerMetalOptions { ctx_len: 128, max_tok: 64, kernels, ..Default::default() };
            MetalGlimmerEngine::load(MetalDevice::system_default().unwrap(), gguf.clone(), opts, &[]).unwrap()
        };
        let mut first = load(None);
        first.autotune_small_batch_kernel().unwrap();
        // Whatever the timing said here: short windows on, off, and no accelerators at all.
        let with = |short: bool| first.nax.as_ref().map(|n| Arc::new(if short { n.with_short_windows() } else { (**n).clone() }));
        for nax in [with(true), with(false), None] {
            let choice = KernelChoice { mat_mode: "mma2".into(), mma_nsg: 2, nax: nax.clone(), ..first.kernel_choice() };
            let second = load(Some(choice));
            assert_eq!((second.mat_mode.as_str(), second.mma_nsg), ("mma2", 2));
            assert_eq!(second.kernel_profile, first.kernel_profile);
            // The very same kernels, so nothing was checked again.
            assert_eq!(second.q4q.nax.as_ref().map(Arc::as_ptr), nax.as_ref().map(Arc::as_ptr));
        }
    }

    #[test]
    fn measuring_leaves_the_context_as_it_was() {
        use loopy_gguf::synthetic::{
            build_mini_dflash2_gguf, build_mini_glimmer_gguf, MiniDFlash2Spec, MiniGlimmerSpec,
        };
        let dev = MetalDevice::system_default().expect("Metal device");
        let spec = MiniGlimmerSpec { sliding_window: 64, ..Default::default() };
        let dspec = MiniDFlash2Spec { sliding_window: 64, ..Default::default() };
        let target = Arc::new(GgufFile::from_bytes(build_mini_glimmer_gguf(&spec)).unwrap());
        let drafter = Arc::new(GgufFile::from_bytes(build_mini_dflash2_gguf(&dspec)).unwrap());
        let ids: Vec<u32> = (0..400).map(|i| 20 + (i * 37 + i * i * 5) % 230).collect();
        // Below the window, where the rings have grown, and where they are short and have wrapped.
        for (len, ring_rollback) in [(40, 512), (300, 512), (300, 0)] {
            let run = |measure: bool| {
                let opts = GlimmerMetalOptions { ctx_len: 512, max_tok: 64, kv_q8: true, ring_rollback, ..Default::default() };
                let (t, d) = (target.clone(), drafter.clone());
                let mut e = MetalGlimmerEngine::load_with_drafter(dev.clone(), t, d, opts).unwrap();
                e.prefill(&ids[..len]).unwrap();
                if measure {
                    e.measure_step().unwrap();
                }
                let d = e.drafter.as_ref().unwrap();
                let memory = (e.kv_low, e.memory_low, e.ring_capacity(), e.device_bytes().unwrap());
                let state = (memory, d.ctx_low, d.n_ctx, d.ctx_cap_layer.clone(), e.seq_len(), e.history.clone());
                // Goes back 30 tokens like a chat turn, then reads on and replies.
                let next: Vec<u32> = ids[..len - 30].iter().chain(&ids[350..360]).copied().collect();
                let cached = e.reuse_prefix(&next).unwrap();
                let n = e.max_draft();
                let (out, _) = e.generate_dflash2(&next[cached..], 24, &[], n, 0.0, |_| {}).unwrap();
                (state, cached, out)
            };
            assert_eq!(run(true), run(false), "{len} tokens, rollback {ring_rollback}");
        }
    }

    /// An app loads its model again and again in one process, also after a pass failed.
    #[test]
    fn streaming_works_after_many_reloads_and_failed_passes() {
        use loopy_gguf::synthetic::{build_mini_glimmer_gguf, MiniGlimmerSpec, MINI_GLIMMER_BOS};
        let dev = MetalDevice::system_default().expect("Metal device");
        let path = std::env::temp_dir().join(format!("loopy_reload_{}.gguf", std::process::id()));
        std::fs::write(&path, build_mini_glimmer_gguf(&MiniGlimmerSpec::default())).unwrap();
        let target = Arc::new(GgufFile::open(&path).unwrap());

        let start = Instant::now();
        let mut want = None;
        for round in 0..14 {
            let opts = GlimmerMetalOptions {
                ctx_len: 128,
                max_tok: 64,
                resident_layers_override: Some(4),
                ..GlimmerMetalOptions::default()
            };
            let mut e = MetalGlimmerEngine::load(dev.clone(), target.clone(), opts, &[]).unwrap();
            assert!(e.hw_io_streaming());
            let res = e.generate_greedy(&[MINI_GLIMMER_BOS, 65, 66, 67], 8, &[], |_| {});
            let (out, _) = res.unwrap_or_else(|err| panic!("load {round}: {err}"));
            assert_eq!(want.get_or_insert(out.clone()), &out, "load {round}");
            // What a pass that failed on the GPU leaves behind: a read waiting for a slot nobody frees.
            let st = e.weights.streamer().unwrap();
            let never = st.next_event_value();
            st.enqueue_hw_load(0, 0, Some(never), st.next_event_value());
        }
        // Takes 0.3 s. If those reads block the queue, each load waits 5 s until Metal gives up on them.
        assert!(start.elapsed().as_secs() < 30, "{:?}", start.elapsed());
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn verification_capacity_includes_the_anchor_on_cold_copies() {
        // A 12-token suffix can offer seven drafts plus seven lookup tokens for an eight-row target.
        let history: Vec<_> = (65..125).chain(65..76).collect();
        let mut sam = SamLookup::new();
        sam.update(&history);
        let (copy, matched) = sam.query(&history, &[76], 4, 14);
        let cap = skip_draft_limit_with_min_len(matched, copy.len(), 0, 0, 0, 12, 47, 7, 7, false).unwrap();
        assert_eq!(cap, 14);
        assert_eq!(1 + cap.min(verification_capacity(8, 64)), 8);
        assert_eq!(verification_capacity(1, 64), 0);
        assert_eq!(verification_capacity(512, 64), 63);
    }

    #[test]
    fn tree_len_checks_scratch_and_metadata_before_dispatch() {
        assert!(validate_tree_len(8, 8, 8).is_ok());
        assert!(validate_tree_len(GLM_MAX_TREE, GLM_MAX_TREE, 512).is_ok());
        for (n, parents, max_tok) in [(0, 0, 8), (8, 7, 8), (16, 16, 8), (65, 65, 512)] {
            assert!(matches!(
                validate_tree_len(n, parents, max_tok),
                Err(EngineError::InvalidArgument(_))
            ));
        }
    }

    #[test]
    fn thermal_tree_nodes_respects_ios_nax_and_fallback_caps() {
        // Without NAX reg: preserve legacy iOS T=8 cap.
        assert_eq!(thermal_tree_nodes(true, true, false, 0), 7);
        assert_eq!(thermal_tree_nodes(true, false, false, 0), 7);
        assert_eq!(thermal_tree_nodes(true, true, false, 1), 7);
        assert_eq!(thermal_tree_nodes(true, true, false, 2), 7);
        assert_eq!(thermal_tree_nodes(true, true, false, 3), 4);
        // With NAX reg (`NAX_M=16`): unlock T=16 (15 nodes) on iOS, stepping down to 7 on critical heat.
        assert_eq!(thermal_tree_nodes(true, false, true, 0), 15);
        assert_eq!(thermal_tree_nodes(true, true, true, 1), 15);
        assert_eq!(thermal_tree_nodes(true, false, true, 2), 15);
        assert_eq!(thermal_tree_nodes(true, false, true, 3), 7);
        // Desktop macOS unchanged.
        assert_eq!(thermal_tree_nodes(false, true, true, 0), 31);
        assert_eq!(thermal_tree_nodes(false, false, true, 0), 15);
        assert_eq!(thermal_tree_nodes(false, true, false, 2), 8);
        assert_eq!(thermal_tree_nodes(false, false, false, 3), 4);
    }

    #[test]
    fn scratch_kv_estimate_scales_with_model_and_kv_q8() {
        use loopy_gguf::synthetic::{build_mini_dflash2_gguf, build_mini_glimmer_gguf, MiniDFlash2Spec, MiniGlimmerSpec};
        let target = GgufFile::from_bytes(build_mini_glimmer_gguf(&MiniGlimmerSpec::default())).unwrap();
        let drafter = GgufFile::from_bytes(build_mini_dflash2_gguf(&MiniDFlash2Spec::default())).unwrap();
        let mut opts_q8 = GlimmerMetalOptions {
            ctx_len: 4096,
            max_tok: 64,
            kv_q8: true,
            kv_q8_hybrid: false,
            head_disk_refine: true,
            ..Default::default()
        };
        let est_q8 = estimate_engine_scratch_kv_bytes(&target, Some(&drafter), &opts_q8);
        opts_q8.kv_q8 = false;
        let est_f16 = estimate_engine_scratch_kv_bytes(&target, Some(&drafter), &opts_q8);
        assert!(est_q8 > 0 && est_q8 < est_f16, "q8 ({est_q8}) should be < f16 ({est_f16})");
    }

    #[test]
    fn context_buffers_double_up_to_the_window_and_then_grow_by_quarters() {
        // Global layers (4096), rings of the normal size (2112) and longer ones (4096) of the real model.
        let sizes = |max: usize| {
            let (mut rows, mut out) = (512, vec![512]);
            for end in (8..=4096).step_by(8) {
                let need = end.min(max);
                let next = grown_rows(rows, need, max, 2048);
                assert!(next >= need.max(rows) && next <= max, "{rows} to {next} rows for {need}");
                if next != rows {
                    out.push(next);
                }
                rows = next;
            }
            out
        };
        assert_eq!(sizes(4096), [512, 1024, 2048, 2560, 3072, 3584, 4096]);
        assert_eq!(sizes(2112), [512, 1024, 2048, 2112]);
        assert_eq!(grown_rows(2112, 2113, 4096, 2048), 2560);
        assert_eq!(grown_rows(3000, 100, 2112, 2048), 3000, "never shrinks");
    }

    #[test]
    fn ring_runs_move_every_kept_position() {
        for (old, new, keep) in [(4, 8, 0..4), (6, 16, 9..15), (16, 6, 9..15), (6, 6, 5..11), (5, 7, 20..25), (8, 8, 3..3)] {
            let mut from = vec![usize::MAX; old];
            keep.clone().for_each(|p| from[p % old] = p);
            let mut to = vec![usize::MAX; new];
            for (s, d, n) in ring_runs(old, new, keep.clone()) {
                to[d..d + n].copy_from_slice(&from[s..s + n]);
            }
            assert!(keep.clone().all(|p| to[p % new] == p), "{old} -> {new}, {keep:?}");
        }
    }

    #[test]
    fn auto_disable_head_disk_refine_for_small_models_with_headroom() {
        let gib = 1usize << 30;
        let mib = 1usize << 20;
        // Qwen3-1.7B (~1.0 GiB) and Qwen3-4B (~1.7 GiB) on 8 GiB working set: auto-disable disk refine!
        assert!(should_auto_disable_head_disk_refine(gib, 150 * mib, 8 * gib));
        assert!(should_auto_disable_head_disk_refine(1750 * mib, 220 * mib, 8 * gib));
        // Tight working set (2 GiB): keep disk refine enabled.
        assert!(!should_auto_disable_head_disk_refine(1750 * mib, 220 * mib, 2 * gib));
        // Large 30B model (>= 4 GiB): keep disk refine enabled even on large working sets.
        assert!(!should_auto_disable_head_disk_refine(9 * gib, 300 * mib, 16 * gib));
        // Tiny synthetic test models (< 256 MiB): preserve explicit `head_disk_refine: true`.
        assert!(!should_auto_disable_head_disk_refine(16 * mib, 4 * mib, 8 * gib));
    }

    #[test]
    fn v5_lock_free_atomic_thermal_and_3axis_governor() {
        let nom = thermal_governor_policy(0);
        assert_eq!(nom.max_loop_passes, 3);
        assert_eq!(nom.max_vote_batch, 3);
        assert_eq!(nom.chunk_budget_layers, 0);
        assert!(!nom.force_express_r1);

        let fair = thermal_governor_policy(1);
        assert_eq!(fair.max_loop_passes, 3);
        assert_eq!(fair.max_vote_batch, 3);

        let ser = thermal_governor_policy(2);
        assert_eq!(ser.max_loop_passes, 2);
        assert_eq!(ser.max_vote_batch, 1);
        assert_eq!(ser.chunk_budget_layers, 4);
        assert!(!ser.force_express_r1);

        let crit = thermal_governor_policy(3);
        assert_eq!(crit.max_loop_passes, 1);
        assert_eq!(crit.max_vote_batch, 1);
        assert_eq!(crit.chunk_budget_layers, 2);
        assert!(crit.force_express_r1);

        // Verify lock-free cross-thread thermal update on a real MetalGlimmerEngine without `&mut self`.
        use loopy_gguf::synthetic::{build_mini_glimmer_gguf, MiniGlimmerSpec};
        let bytes = build_mini_glimmer_gguf(&MiniGlimmerSpec::default());
        let gguf = Arc::new(GgufFile::from_bytes(bytes).unwrap());
        let dev = MetalDevice::system_default().expect("Metal device");
        let opts = GlimmerMetalOptions { ctx_len: 64, max_tok: 16, ..Default::default() };
        let engine = MetalGlimmerEngine::load(dev, gguf, opts, &[]).unwrap();
        let handle = engine.thermal_level_handle();
        assert_eq!(engine.thermal_level(), 0);
        let cap0 = engine.effective_thermal_tree_cap();

        // Update from a separate thread while holding only `&engine` (never `&mut engine`!).
        std::thread::scope(|s| {
            s.spawn(|| {
                handle.store(3, AtomicOrdering::Release);
            });
        });
        assert_eq!(engine.thermal_level(), 3);
        assert!(engine.thermal_governor_policy().force_express_r1);
        assert!(engine.effective_thermal_tree_cap() < cap0);

        engine.set_thermal_level_atomic(0);
        assert_eq!(engine.thermal_level(), 0);
        assert_eq!(engine.effective_thermal_tree_cap(), cap0);
    }

    #[test]
    fn v5_asym_int4_kv_engine_forward_and_saved_context_format2() {
        use loopy_gguf::synthetic::{build_mini_glimmer_gguf, MiniGlimmerSpec};
        let bytes = build_mini_glimmer_gguf(&MiniGlimmerSpec::default());
        let gguf = Arc::new(GgufFile::from_bytes(bytes).unwrap());
        let dev = MetalDevice::system_default().expect("Metal device");

        let opts_q4 = GlimmerMetalOptions {
            ctx_len: 128,
            max_tok: 32,
            kv_q4: true,
            shared_kv: true,
            ..Default::default()
        };
        let mut eng = MetalGlimmerEngine::load(dev.clone(), Arc::clone(&gguf), opts_q4.clone(), &[]).unwrap();
        assert!(eng.scratch.kv_q4);
        assert!(eng.scratch.kv_q4_layer.iter().all(|&b| b));

        let prompt: Vec<u32> = (1..=12).collect();
        let tok0 = eng.prefill(&prompt).unwrap();
        let (tok1, _) = eng.forward_slot(0, &[tok0], HeadMode::Last).unwrap();
        assert!(tok1[0] < eng.config().vocab_size as u32);

        // Save & restore under SavedContext FORMAT=2 (when disk has >= 500 MiB reserve).
        let ctx_path = std::env::temp_dir().join(format!("loopy_v5_q4_ctx_{}.ctx", std::process::id()));
        remove_saved_context(&ctx_path);
        if let Some(written) = eng.save_context(&ctx_path, prompt.len() + 1, "v5-test", b"q4", |_, _| true).unwrap() {
            assert!(written > 0);
            let mut eng2 = MetalGlimmerEngine::load(dev, gguf, opts_q4, &[]).unwrap();
            let saved = eng2.open_context(&ctx_path, "v5-test").unwrap().expect("must open FORMAT=2 Q4 context");
            assert_eq!(saved.note(), b"q4");
            eng2.restore_context(saved).unwrap();
            let (tok2_orig, _) = eng.forward_slot(0, &[tok1[0]], HeadMode::Last).unwrap();
            let (tok2_rest, _) = eng2.forward_slot(0, &[tok1[0]], HeadMode::Last).unwrap();
            assert_eq!(tok2_orig, tok2_rest, "restored FORMAT=2 Q4 KV must match bit-for-bit!");
        }
        remove_saved_context(&ctx_path);
    }

    #[test]
    fn qwen3_disables_auto_h1b_head_2stage_unless_explicitly_requested() {
        use crate::glimmer_weights::exl3_head_2stage_enabled;

        // Real Qwen3-4B dimensions: vocab=151936, d=2560, 4-bit EXL3 lm_head (~194 MiB).
        let vocab = 151_936usize;
        let cols = 2560usize;
        let full_bytes = (vocab.next_multiple_of(128) * cols) / 2;
        let shortlist_64_bytes = 64 * (128 * cols) / 2;

        // Qwen3 MUST default to false when env is unset or explicitly 0, and true ONLY on explicit opt-in.
        assert!(!exl3_head_2stage_enabled(true, vocab, cols, full_bytes, shortlist_64_bytes, None));
        assert!(!exl3_head_2stage_enabled(true, vocab, cols, full_bytes, shortlist_64_bytes, Some("0")));
        assert!(exl3_head_2stage_enabled(true, vocab, cols, full_bytes, shortlist_64_bytes, Some("1")));
        assert!(exl3_head_2stage_enabled(true, vocab, cols, full_bytes, shortlist_64_bytes, Some("true")));

        // Runtime dispatch helper also defaults to false on Qwen3 unless explicitly forced.
        assert!(!MetalGlimmerEngine::exl3_use_h1b_shortlist(true, false, 1, false, None));
        assert!(!MetalGlimmerEngine::exl3_use_h1b_shortlist(true, false, 1, false, Some("0")));
        assert!(MetalGlimmerEngine::exl3_use_h1b_shortlist(true, false, 1, false, Some("1")));
        assert!(!MetalGlimmerEngine::exl3_use_h1b_shortlist(true, false, 8, false, Some("1")));
        assert!(!MetalGlimmerEngine::exl3_use_h1b_shortlist(true, true, 1, false, Some("1")));

        // Muse-Glimmer (non-Qwen3) preserves its default auto-enable behavior untouched.
        assert!(exl3_head_2stage_enabled(false, vocab, cols, full_bytes, shortlist_64_bytes, None));
        assert!(!exl3_head_2stage_enabled(false, vocab, cols, full_bytes, shortlist_64_bytes, Some("0")));
        assert!(MetalGlimmerEngine::exl3_use_h1b_shortlist(false, false, 1, false, None));
        assert!(!MetalGlimmerEngine::exl3_use_h1b_shortlist(false, false, 1, true, None));
        assert!(MetalGlimmerEngine::exl3_use_h1b_shortlist(false, false, 1, true, Some("1")));
    }
}
