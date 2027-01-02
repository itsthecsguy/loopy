//! Muse 4B V4-Loop-Pro (`v5`) runtime execution for [`MetalGlimmerEngine`].
//!
//! Only active when `weights.loop_sidecar()` is `Some` — standard unlooped checkpoints
//! (Muse 4B V4 / V3 / 30B Glimmer) never allocate [`LoopScratch`] or enter this path.

use std::path::Path;
use std::sync::Arc;

use loopy_core::GlimmerConfig;
use loopy_metal::glimmer_ops::{
    GlmAttnParams, GlmAttnQ4Params, GlmCopyTapParams, GlmKvExpressModeParams,
    GlmPostNormResParams, GlmQ8LoraDirectParams, GlmQkRopeKvParams, GlmQkRopeKvQ4Params,
    GlmRmsParams, GlmSwigluParams, GlmV5AttnResParams, GlmV5BoundaryParams,
    GlmV5CopyKvPassParams, GlmV5CopyParams, GlmV5MhcParams, GlmV5OuroGateParams, GlmV5PrmParams,
    GLM_KV_Q4_GROUP, GLM_KV_Q4_SINKS,
};
use loopy_metal::{BufferView, CommandBatch, MetalBuffer, MetalDevice};

use super::{alloc_kv, full_view, sub_view, MetalGlimmerEngine, TargetScratch, GLM_MAX_TREE};
use crate::error::{EngineError, Result};
use crate::glimmer_weights::{GlimmerLayerWeights, LoopLayerLoras, LoopLoraAdapter, LoopSidecarWeights};

/// Reasoning effort preference mapped from iOS `EffortMode` / `LoopyGlimmerConfig.reasoning_strength`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LoopEffortMode {
    /// Dynamic Ouro early-exit up to T2 (`reasoning_strength <= 8` or `0`).
    #[default]
    Auto,
    /// Deeper thinking: disables T0 Express and raises Ouro exit threshold, up to T2 (`9..=64`, e.g. `32`).
    Deep,
    /// Maximum depth up to T3 (84L) (`65..=384`, e.g. `256`).
    Max,
    /// Peak depth up to T3 (84L) with highest Ouro threshold (`> 384`, e.g. `512`).
    Ultra,
}

impl LoopEffortMode {
    pub const fn from_reasoning_strength(strength: u32) -> Self {
        match strength {
            0..=8 => Self::Auto,
            9..=64 => Self::Deep,
            65..=384 => Self::Max,
            _ => Self::Ultra,
        }
    }
}

/// Optional explicit depth override from `LOOPY_LOOP_TIER` (`0`, `1`, `2`, `3`, or `auto`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LoopTierOverride {
    #[default]
    Auto,
    T0,
    T1,
    T2,
    T3,
}

impl LoopTierOverride {
    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Some(Self::Auto),
            "0" | "t0" | "express" => Some(Self::T0),
            "1" | "t1" => Some(Self::T1),
            "2" | "t2" => Some(Self::T2),
            "3" | "t3" => Some(Self::T3),
            _ => None,
        }
    }

    pub fn from_env() -> Self {
        std::env::var("LOOPY_LOOP_TIER")
            .ok()
            .and_then(|v| Self::from_name(&v))
            .unwrap_or(Self::Auto)
    }
}

#[derive(Clone, Copy, Debug)]
enum ResolvedLoopPlan {
    FixedT0,
    FixedLoops(usize), // 1, 2, or 3
    DynamicOuro {
        max_passes: usize,
        allow_t0: bool,
        t0_thresh: f32,
        gate1_thresh: f32,
    },
}

/// Dedicated per-pass Core KV cache buffers for one extra loop pass (`r >= 1`), allocated ONLY
/// for Core layers (`core_start..core_end`) and matching the engine's active KV format (FP16, Q8,
/// or Asym INT4 + FP16 sinks 0..3) plus tree node buffers (`GLM_MAX_TREE`).
pub(super) struct PerPassCoreKv {
    pub(super) kv_k: Vec<Arc<MetalBuffer>>,
    pub(super) kv_v: Vec<Arc<MetalBuffer>>,
    pub(super) kv_ks: Vec<Option<Arc<MetalBuffer>>>,
    pub(super) kv_vs: Vec<Option<Arc<MetalBuffer>>>,
    pub(super) kv_sink_k: Vec<Option<Arc<MetalBuffer>>>,
    pub(super) kv_sink_v: Vec<Option<Arc<MetalBuffer>>>,
    pub(super) node_k: Vec<Arc<MetalBuffer>>,
    pub(super) node_v: Vec<Arc<MetalBuffer>>,
    pub(super) node_ks: Vec<Option<Arc<MetalBuffer>>>,
    pub(super) node_vs: Vec<Option<Arc<MetalBuffer>>>,
}

struct LayerKvViews {
    kv_k: BufferView,
    kv_v: BufferView,
    kv_ks: Option<BufferView>,
    kv_vs: Option<BufferView>,
    kv_sink_k: Option<BufferView>,
    kv_sink_v: Option<BufferView>,
    node_k: BufferView,
    node_v: BufferView,
    node_ks: Option<BufferView>,
    node_vs: Option<BufferView>,
}

/// Dedicated GPU scratch buffers for v5 looped execution (allocated ONLY when `loop_sidecar` is loaded).
pub(super) struct LoopScratch {
    pub(super) sources: Arc<MetalBuffer>, // [4][mt][d] f32 (slots: h_pre, h_core_0, h_core_1, h_core_2)
    pub(super) ar_tmp: Arc<MetalBuffer>,  // [mt][d] f32
    pub(super) coda_sel: Arc<MetalBuffer>, // [mt][d] f32
    pub(super) lane_mem: Option<Arc<MetalBuffer>>, // [mt][d] f32 (only for mhc_2lane)
    pub(super) lora_tmp: Arc<MetalBuffer>, // [mt][max_rank] f32
    pub(super) gate_logits: Arc<MetalBuffer>, // [mt] f32 (shared)
    pub(super) gate_probs: Arc<MetalBuffer>, // [mt] f32 (shared)
    pub(super) tok_mask: Arc<MetalBuffer>, // [mt] u32 (shared)
    pub(super) slot_elems: usize,          // mt * d
    pub(super) core_start: usize,
    pub(super) core_end: usize,
    /// Per-pass Core KV buffers for passes `r = 1 .. max_loop_passes` (index `r - 1`).
    /// Pass `r = 0` continues using `TargetScratch`'s primary `kv_*` / `node_*` buffers.
    pub(super) per_pass_kv: Vec<PerPassCoreKv>,
    pub(super) total_bytes: usize,
}

impl LoopScratch {
    pub(super) fn alloc(
        device: &MetalDevice,
        cfg: &GlimmerConfig,
        sidecar: &LoopSidecarWeights,
        scratch: &TargetScratch,
        shared_kv: bool,
        max_batch: usize,
        max_tok: usize,
    ) -> Result<Self> {
        let d = cfg.hidden_size;
        let kv_dim = cfg.kv_dim();
        let slot_elems = max_tok * d;
        let rank = sidecar.config.lora_rank.max(64);
        let total_bytes = std::cell::Cell::new(0usize);
        let alloc_priv = |elems: usize, eb: usize, label: &str| -> Result<Arc<MetalBuffer>> {
            let bytes = (elems.max(1) * eb).next_multiple_of(16);
            let buf = device.alloc_private(bytes, Some(label))?;
            total_bytes.set(total_bytes.get() + buf.len());
            Ok(buf)
        };
        let alloc_shared = |elems: usize, eb: usize, label: &str| -> Result<Arc<MetalBuffer>> {
            let bytes = (elems.max(1) * eb).next_multiple_of(16);
            let buf = device.alloc_shared_zeroed(bytes, Some(label))?;
            total_bytes.set(total_bytes.get() + buf.len());
            Ok(buf)
        };
        let kv_buf = |elems: usize, eb: usize, label: &str| -> Result<Arc<MetalBuffer>> {
            let bytes = (elems.max(1) * eb).next_multiple_of(16);
            let buf = alloc_kv(device, shared_kv, bytes, label)?;
            total_bytes.set(total_bytes.get() + buf.len());
            Ok(buf)
        };

        let sources = alloc_priv(4 * slot_elems, 4, "glm_v5_sources")?;
        let ar_tmp = alloc_priv(slot_elems, 4, "glm_v5_ar_tmp")?;
        let coda_sel = alloc_priv(slot_elems, 4, "glm_v5_coda_sel")?;
        let lane_mem = if sidecar.mhc.is_some() {
            Some(alloc_priv(slot_elems, 4, "glm_v5_mhc_lane")?)
        } else {
            None
        };
        let lora_tmp = alloc_priv(max_tok * rank, 4, "glm_v5_lora_tmp")?;
        let gate_logits = alloc_shared(max_tok, 4, "glm_v5_gate_logits")?;
        let gate_probs = alloc_shared(max_tok, 4, "glm_v5_gate_probs")?;
        let tok_mask = alloc_shared(max_tok, 4, "glm_v5_tok_mask")?;

        let core_start = sidecar.config.core_start;
        let core_end = sidecar.config.core_end;
        let n_core = core_end.saturating_sub(core_start);
        let extra_passes = sidecar.config.max_loop_passes.clamp(1, 3).saturating_sub(1);
        let node_layer_elems = if max_batch == 1 { GLM_MAX_TREE * kv_dim } else { 1 };
        let node_scale_elems = if max_batch == 1 { GLM_MAX_TREE * cfg.n_kv_heads } else { 1 };

        let mut per_pass_kv = Vec::with_capacity(extra_passes);
        for p in 0..extra_passes {
            let pass_r = p + 1;
            let mut kv_k = Vec::with_capacity(n_core);
            let mut kv_v = Vec::with_capacity(n_core);
            let mut kv_ks = Vec::with_capacity(n_core);
            let mut kv_vs = Vec::with_capacity(n_core);
            let mut kv_sink_k = Vec::with_capacity(n_core);
            let mut kv_sink_v = Vec::with_capacity(n_core);
            let mut node_k = Vec::with_capacity(n_core);
            let mut node_v = Vec::with_capacity(n_core);
            let mut node_ks = Vec::with_capacity(n_core);
            let mut node_vs = Vec::with_capacity(n_core);
            for il in core_start..core_end {
                let cap = scratch.kv_cap_layer[il];
                let kv_scale_elems = max_batch * cap * cfg.n_kv_heads;
                if scratch.kv_q4_layer[il] {
                    let k_layer_bytes = max_batch * cap * kv_dim;
                    let v_layer_bytes = max_batch * cap * (kv_dim / 2);
                    let node_k_bytes = if max_batch == 1 { GLM_MAX_TREE * kv_dim } else { 1 };
                    let node_v_bytes = if max_batch == 1 { GLM_MAX_TREE * (kv_dim / 2) } else { 1 };
                    let n_kv_groups = kv_dim / GLM_KV_Q4_GROUP;
                    let kv_q4_scale_elems = max_batch * cap * n_kv_groups;
                    let node_q4_scale_elems = if max_batch == 1 { GLM_MAX_TREE * n_kv_groups } else { 1 };
                    let sink_elems = max_batch * (GLM_KV_Q4_SINKS as usize) * kv_dim;
                    kv_k.push(kv_buf(k_layer_bytes, 1, &format!("glm_v5_r{pass_r}_kv_k_q4_{il}"))?);
                    kv_v.push(kv_buf(v_layer_bytes, 1, &format!("glm_v5_r{pass_r}_kv_v_q4_{il}"))?);
                    node_k.push(alloc_priv(node_k_bytes, 1, &format!("glm_v5_r{pass_r}_node_k_q4_{il}"))?);
                    node_v.push(alloc_priv(node_v_bytes, 1, &format!("glm_v5_r{pass_r}_node_v_q4_{il}"))?);
                    kv_ks.push(Some(kv_buf(kv_q4_scale_elems, 2, &format!("glm_v5_r{pass_r}_kv_ks_q4_{il}"))?));
                    kv_vs.push(Some(kv_buf(kv_q4_scale_elems, 4, &format!("glm_v5_r{pass_r}_kv_vs_q4_{il}"))?));
                    kv_sink_k.push(Some(kv_buf(sink_elems, 2, &format!("glm_v5_r{pass_r}_kv_sink_k_{il}"))?));
                    kv_sink_v.push(Some(kv_buf(sink_elems, 2, &format!("glm_v5_r{pass_r}_kv_sink_v_{il}"))?));
                    node_ks.push(Some(alloc_priv(node_q4_scale_elems, 2, &format!("glm_v5_r{pass_r}_node_ks_q4_{il}"))?));
                    node_vs.push(Some(alloc_priv(node_q4_scale_elems, 4, &format!("glm_v5_r{pass_r}_node_vs_q4_{il}"))?));
                } else {
                    let eb = if scratch.kv_q8_layer[il] { 1 } else { 2 };
                    let kv_layer_elems = max_batch * cap * kv_dim;
                    kv_k.push(kv_buf(kv_layer_elems, eb, &format!("glm_v5_r{pass_r}_kv_k_{il}"))?);
                    kv_v.push(kv_buf(kv_layer_elems, eb, &format!("glm_v5_r{pass_r}_kv_v_{il}"))?);
                    node_k.push(alloc_priv(node_layer_elems, eb, &format!("glm_v5_r{pass_r}_node_k_{il}"))?);
                    node_v.push(alloc_priv(node_layer_elems, eb, &format!("glm_v5_r{pass_r}_node_v_{il}"))?);
                    kv_sink_k.push(None);
                    kv_sink_v.push(None);
                    if scratch.kv_q8_layer[il] {
                        kv_ks.push(Some(kv_buf(kv_scale_elems, 2, &format!("glm_v5_r{pass_r}_kv_ks_{il}"))?));
                        kv_vs.push(Some(kv_buf(kv_scale_elems, 2, &format!("glm_v5_r{pass_r}_kv_vs_{il}"))?));
                        node_ks.push(Some(alloc_priv(node_scale_elems, 2, &format!("glm_v5_r{pass_r}_node_ks_{il}"))?));
                        node_vs.push(Some(alloc_priv(node_scale_elems, 2, &format!("glm_v5_r{pass_r}_node_vs_{il}"))?));
                    } else {
                        kv_ks.push(None);
                        kv_vs.push(None);
                        node_ks.push(None);
                        node_vs.push(None);
                    }
                }
            }
            per_pass_kv.push(PerPassCoreKv {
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
            });
        }

        Ok(Self {
            sources,
            ar_tmp,
            coda_sel,
            lane_mem,
            lora_tmp,
            gate_logits,
            gate_probs,
            tok_mask,
            slot_elems,
            core_start,
            core_end,
            per_pass_kv,
            total_bytes: total_bytes.get(),
        })
    }

    #[inline]
    pub(super) fn source_slot_view(&self, slot_idx: usize) -> BufferView {
        sub_view(&self.sources, slot_idx * self.slot_elems * 4, self.slot_elems * 4)
    }

    #[inline]
    pub(super) fn core_offset(&self, il: usize) -> Option<usize> {
        (il >= self.core_start && il < self.core_end).then(|| il - self.core_start)
    }

    #[inline]
    pub(super) fn extra_passes(&self) -> usize {
        self.per_pass_kv.len()
    }
}

/// Computes `loop_avg_passes` from `[T0, T1, T2, T3]` counts (`T0=0, T1=1, T2=2, T3=3`).
pub(super) fn loop_avg_passes_from_counts(counts: [u32; 4]) -> f64 {
    let total: u64 = counts.iter().map(|&c| u64::from(c)).sum();
    if total == 0 {
        return 0.0;
    }
    let weighted = u64::from(counts[1]) + 2 * u64::from(counts[2]) + 3 * u64::from(counts[3]);
    weighted as f64 / total as f64
}

impl MetalGlimmerEngine {
    pub fn is_looped_v5(&self) -> bool {
        self.weights.loop_sidecar().is_some()
    }

    pub fn set_loop_effort(&mut self, effort: LoopEffortMode) {
        self.loop_effort = effort;
    }

    pub fn loop_effort(&self) -> LoopEffortMode {
        self.loop_effort
    }

    pub fn set_loop_tier_override(&mut self, tier: LoopTierOverride) {
        self.loop_tier_override = tier;
    }

    pub fn loop_tier_override(&self) -> LoopTierOverride {
        self.loop_tier_override
    }

    pub fn loop_tier_counts(&self) -> [u32; 4] {
        [
            self.loop_tier_counts[0].get(),
            self.loop_tier_counts[1].get(),
            self.loop_tier_counts[2].get(),
            self.loop_tier_counts[3].get(),
        ]
    }

    pub fn loop_avg_passes(&self) -> f64 {
        loop_avg_passes_from_counts(self.loop_tier_counts())
    }

    pub fn reset_loop_stats(&self) {
        for c in &self.loop_tier_counts {
            c.set(0);
        }
        self.last_loop_gate0_logits.borrow_mut().clear();
        self.last_loop_gate1_logits.borrow_mut().clear();
    }

    /// Enables capturing Ouro `Gate0` / `Gate1` logits even on fixed-tier passes (for parity tests).
    pub fn set_record_loop_gates(&mut self, enable: bool) {
        self.record_loop_gates = enable;
    }

    pub fn last_loop_gate0_logits(&self) -> Vec<f32> {
        self.last_loop_gate0_logits.borrow().clone()
    }

    pub fn last_loop_gate1_logits(&self) -> Vec<Vec<f32>> {
        self.last_loop_gate1_logits.borrow().clone()
    }

    /// Attaches a `loop_sidecar.safetensors` to an already-loaded engine and allocates [`LoopScratch`].
    pub fn attach_loop_sidecar(&mut self, path: impl AsRef<Path>) -> Result<()> {
        self.weights.attach_loop_sidecar(path)?;
        let sidecar = self.weights.loop_sidecar().expect("attached sidecar");
        let lsc = LoopScratch::alloc(
            self.weights.device(),
            self.weights.config(),
            sidecar,
            &self.scratch,
            self.opts.shared_kv,
            self.max_batch,
            self.opts.max_tok,
        )?;
        self.loop_scratch = Some(lsc);
        self.reset_all_slots();
        Ok(())
    }

    /// Evaluates the loaded `TinyPRMValueHead` on `(h_coda_r2, h_coda_r1)` (`[n_tok * d]` each)
    /// and returns `(prm_logits, prm_probs)`.
    pub fn eval_loop_prm(&self, h_coda_r2: &[f32], h_coda_r1: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        let sidecar = self.weights.loop_sidecar().ok_or_else(|| {
            EngineError::Unsupported("eval_loop_prm requires a loaded loop sidecar".into())
        })?;
        let prm = sidecar.prm.as_ref().ok_or_else(|| {
            EngineError::Unsupported("loop sidecar has no PRM head weights".into())
        })?;
        let cfg = self.weights.config();
        let d = cfg.hidden_size;
        if h_coda_r2.len() != h_coda_r1.len() || h_coda_r2.is_empty() || !h_coda_r2.len().is_multiple_of(d) {
            return Err(EngineError::InvalidArgument(format!(
                "eval_loop_prm: invalid hidden sizes ({}, {}) for d={d}",
                h_coda_r2.len(),
                h_coda_r1.len()
            )));
        }
        let n_tok = h_coda_r2.len() / d;
        let dev = self.weights.device();
        let b_r2 = dev.alloc_shared_init(h_coda_r2, Some("glm_prm_r2"))?;
        let b_r1 = dev.alloc_shared_init(h_coda_r1, Some("glm_prm_r1"))?;
        let b_logits = dev.alloc_shared_zeroed((n_tok * 4).next_multiple_of(16), Some("glm_prm_l"))?;
        let b_probs = dev.alloc_shared_zeroed((n_tok * 4).next_multiple_of(16), Some("glm_prm_p"))?;
        let w2 = prm.w2.as_ref().unwrap_or(&prm.w1);
        let b2 = prm.b2.as_ref().unwrap_or(&prm.b1);
        let cmd = CommandBatch::begin(dev, None, Some("glm_v5_prm"))?;
        self.ops.v5_prm_score(
            &cmd,
            &full_view(&b_r2),
            &full_view(&b_r1),
            &prm.coda_norm,
            &prm.w1,
            &prm.b1,
            w2,
            b2,
            &full_view(&b_logits),
            &full_view(&b_probs),
            GlmV5PrmParams {
                n_tok: n_tok as u32,
                d: d as u32,
                mlp_hidden: prm.mlp_hidden,
                stride: d as u32,
                eps: cfg.rms_norm_eps,
                ..Default::default()
            },
        )?;
        cmd.commit_and_wait()?;
        Ok((b_logits.read_vec::<f32>(n_tok), b_probs.read_vec::<f32>(n_tok)))
    }

    fn resolve_loop_plan(&self, sidecar: &LoopSidecarWeights) -> ResolvedLoopPlan {
        let v5 = &sidecar.config;
        let max_cfg = v5.max_loop_passes.clamp(1, 3);
        match self.loop_tier_override {
            LoopTierOverride::T0 => {
                if v5.kv_express_enabled && !v5.effective_kv_express_layers().is_empty() {
                    ResolvedLoopPlan::FixedT0
                } else {
                    ResolvedLoopPlan::FixedLoops(1)
                }
            }
            LoopTierOverride::T1 => ResolvedLoopPlan::FixedLoops(1),
            LoopTierOverride::T2 => ResolvedLoopPlan::FixedLoops(2.min(max_cfg)),
            LoopTierOverride::T3 => ResolvedLoopPlan::FixedLoops(3.min(max_cfg)),
            LoopTierOverride::Auto => {
                let thermal = self.thermal_governor_policy();
                let has_ouro = sidecar.ouro.is_some() && v5.has_ouro_gate;
                let has_t0 = v5.kv_express_enabled && !v5.effective_kv_express_layers().is_empty();
                match self.loop_effort {
                    LoopEffortMode::Auto => {
                        let max_passes = 2usize.min(thermal.max_loop_passes).min(max_cfg).max(1);
                        if !has_ouro {
                            ResolvedLoopPlan::FixedLoops(max_passes)
                        } else {
                            // Stage 3 calibrated Ouro exit probabilities average p_t0=0.071,
                            // p_t1=0.621, p_t2=0.911: threshold 0.60 keeps ~80% of easy tokens
                            // at fast T1 while escalating genuinely uncertain tokens to T2
                            // (live M6: easy 1.15 -> math 1.22 -> hard 1.27 avg passes).
                            let gate1_thresh = std::env::var("LOOPY_OURO_GATE1_THRESH")
                                .ok()
                                .and_then(|v| v.trim().parse::<f32>().ok())
                                .unwrap_or(0.60)
                                .clamp(0.0, 1.0);
                            ResolvedLoopPlan::DynamicOuro {
                                max_passes,
                                allow_t0: has_t0,
                                t0_thresh: 0.50,
                                gate1_thresh,
                            }
                        }
                    }
                    LoopEffortMode::Deep => {
                        // Deep -> T2 (60L), thermally clamped to T1 under Critical.
                        let max_passes = 2usize.min(thermal.max_loop_passes).min(max_cfg).max(1);
                        if thermal.force_express_r1 && has_ouro && has_t0 {
                            ResolvedLoopPlan::DynamicOuro {
                                max_passes,
                                allow_t0: true,
                                t0_thresh: 0.50,
                                gate1_thresh: 1.0,
                            }
                        } else {
                            ResolvedLoopPlan::FixedLoops(max_passes)
                        }
                    }
                    LoopEffortMode::Max | LoopEffortMode::Ultra => {
                        // Max / Ultra -> T3 (84L), thermally clamped Serious<=T2, Critical<=T1.
                        let max_passes = 3usize.min(thermal.max_loop_passes).min(max_cfg).max(1);
                        if thermal.force_express_r1 && has_ouro && has_t0 {
                            ResolvedLoopPlan::DynamicOuro {
                                max_passes,
                                allow_t0: true,
                                t0_thresh: 0.50,
                                gate1_thresh: 1.0,
                            }
                        } else {
                            ResolvedLoopPlan::FixedLoops(max_passes)
                        }
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_q8_lora_opt(
        &self,
        cmd: &CommandBatch<'_>,
        adapter: Option<&LoopLoraAdapter>,
        x: &BufferView,
        y: &BufferView,
        lora_tmp: &BufferView,
        n_tok: u32,
        x_stride: u32,
        y_stride: u32,
        rank: u32,
        scale: f32,
    ) -> Result<()> {
        let Some(ad) = adapter else {
            return Ok(());
        };
        self.ops.q8_lora_add_direct(
            cmd,
            x,
            &ad.lora_a_q8,
            &ad.lora_b_q8,
            lora_tmp,
            y,
            GlmQ8LoraDirectParams {
                n_tok,
                in_dim: ad.in_dim,
                out_dim: ad.out_dim,
                rank,
                x_stride,
                y_stride,
                scale,
                _pad0: 0,
            },
        )?;
        cmd.memory_barrier_buffers();
        Ok(())
    }

    fn layer_kv_views(&self, il: usize, pass_idx: usize) -> LayerKvViews {
        if pass_idx > 0 {
            let lsc = self.loop_scratch.as_ref().expect("loop scratch");
            let c = lsc
                .core_offset(il)
                .expect("per-pass KV requested for non-Core layer");
            let pk = &lsc.per_pass_kv[pass_idx - 1];
            LayerKvViews {
                kv_k: full_view(&pk.kv_k[c]),
                kv_v: full_view(&pk.kv_v[c]),
                kv_ks: pk.kv_ks[c].as_ref().map(full_view),
                kv_vs: pk.kv_vs[c].as_ref().map(full_view),
                kv_sink_k: pk.kv_sink_k[c].as_ref().map(full_view),
                kv_sink_v: pk.kv_sink_v[c].as_ref().map(full_view),
                node_k: full_view(&pk.node_k[c]),
                node_v: full_view(&pk.node_v[c]),
                node_ks: pk.node_ks[c].as_ref().map(full_view),
                node_vs: pk.node_vs[c].as_ref().map(full_view),
            }
        } else {
            LayerKvViews {
                kv_k: full_view(&self.scratch.kv_k[il]),
                kv_v: full_view(&self.scratch.kv_v[il]),
                kv_ks: self.scratch.kv_ks[il].as_ref().map(full_view),
                kv_vs: self.scratch.kv_vs[il].as_ref().map(full_view),
                kv_sink_k: self.scratch.kv_sink_k[il].as_ref().map(full_view),
                kv_sink_v: self.scratch.kv_sink_v[il].as_ref().map(full_view),
                node_k: full_view(&self.scratch.node_k[il]),
                node_v: full_view(&self.scratch.node_v[il]),
                node_ks: self.scratch.node_ks[il].as_ref().map(full_view),
                node_vs: self.scratch.node_vs[il].as_ref().map(full_view),
            }
        }
    }

    /// Propagates newly written KV entries from `last_executed_r` into any unexecuted higher-pass
    /// Core KV buffers (`dst_pass in (last_executed_r + 1)..=extra_passes`), guaranteeing that
    /// `DynamicOuro` early exits or mid-stream tier switches NEVER read uninitialized zero KV.
    #[allow(clippy::too_many_arguments)]
    fn encode_propagate_unexecuted_kv(
        &self,
        cmd: &CommandBatch<'_>,
        last_executed_r: usize,
        cfg: &GlimmerConfig,
        n_u32: u32,
        pos0: u32,
        slot: usize,
        mode: u32,
    ) -> Result<()> {
        let lsc = self.loop_scratch.as_ref().expect("loop scratch");
        let extra_passes = lsc.extra_passes();
        if last_executed_r >= extra_passes {
            return Ok(());
        }
        let kv_dim = cfg.kv_dim() as u32;
        let meta_v = full_view(&self.scratch.meta);
        for dst_pass in (last_executed_r + 1)..=extra_passes {
            for il in lsc.core_start..lsc.core_end {
                let src = self.layer_kv_views(il, last_executed_r);
                let dst = self.layer_kv_views(il, dst_pass);
                let kv_format = if self.scratch.kv_q4_layer[il] {
                    2u32
                } else if self.scratch.kv_q8_layer[il] {
                    1u32
                } else {
                    0u32
                };
                let (sk, sv, sks, svs, dk, dv, dks, dvs) = if mode == 2 {
                    (
                        &src.node_k,
                        &src.node_v,
                        src.node_ks.as_ref().unwrap_or(&src.node_k),
                        src.node_vs.as_ref().unwrap_or(&src.node_v),
                        &dst.node_k,
                        &dst.node_v,
                        dst.node_ks.as_ref().unwrap_or(&dst.node_k),
                        dst.node_vs.as_ref().unwrap_or(&dst.node_v),
                    )
                } else {
                    (
                        &src.kv_k,
                        &src.kv_v,
                        src.kv_ks.as_ref().unwrap_or(&src.kv_k),
                        src.kv_vs.as_ref().unwrap_or(&src.kv_v),
                        &dst.kv_k,
                        &dst.kv_v,
                        dst.kv_ks.as_ref().unwrap_or(&dst.kv_k),
                        dst.kv_vs.as_ref().unwrap_or(&dst.kv_v),
                    )
                };
                let src_sink_k = src.kv_sink_k.as_ref().unwrap_or(sk);
                let src_sink_v = src.kv_sink_v.as_ref().unwrap_or(sv);
                let dst_sink_k = dst.kv_sink_k.as_ref().unwrap_or(dk);
                let dst_sink_v = dst.kv_sink_v.as_ref().unwrap_or(dv);

                self.ops.v5_copy_kv_pass(
                    cmd,
                    sk,
                    sv,
                    sks,
                    svs,
                    src_sink_k,
                    src_sink_v,
                    dk,
                    dv,
                    dks,
                    dvs,
                    dst_sink_k,
                    dst_sink_v,
                    &meta_v,
                    GlmV5CopyKvPassParams {
                        n_tok: n_u32,
                        n_kv_heads: cfg.n_kv_heads as u32,
                        hd: cfg.head_dim as u32,
                        kv_dim,
                        kv_slot_stride: self.scratch.kv_slot_stride[il],
                        pos0,
                        slot0: slot as u32,
                        mode,
                        is_swa: u32::from(cfg.layer_is_swa[il]),
                        kv_format,
                        n_sinks: GLM_KV_Q4_SINKS,
                        shared_prefix_len: self.shared_prefix_len as u32,
                    },
                )?;
            }
        }
        cmd.memory_barrier_buffers();
        Ok(())
    }

    /// Encodes one transformer layer with optional pre-norm and optional Q8_0 recursive LoRA adapters.
    #[allow(clippy::too_many_arguments)]
    fn encode_target_layer_looped(
        &self,
        cmd: &CommandBatch<'_>,
        il: usize,
        pass_idx: usize,
        layer: &GlimmerLayerWeights,
        next_attn_norm: Option<&BufferView>,
        need_pre_norm: bool,
        loras: Option<&LoopLayerLoras>,
        lora_rank: u32,
        lora_scale: f32,
        lora_tmp: &BufferView,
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

        // 1. Attention pre-norm
        if need_pre_norm {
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

        // 2. Q, K, V (+ optional Gate) projections + recursive LoRA deltas (r >= 1)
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

        if let Some(ll) = loras {
            self.encode_q8_lora_opt(cmd, ll.q_proj.as_ref(), &h_v, &q_v, lora_tmp, n_u32, d, q_dim, lora_rank, lora_scale)?;
            self.encode_q8_lora_opt(cmd, ll.k_proj.as_ref(), &h_v, &k_v, lora_tmp, n_u32, d, kv_dim, lora_rank, lora_scale)?;
            self.encode_q8_lora_opt(cmd, ll.v_proj.as_ref(), &h_v, &v_v, lora_tmp, n_u32, d, kv_dim, lora_rank, lora_scale)?;
        }

        // 3. Per-head Q/K norm + RoPE + KV cache write + 4. Causal GQA attention
        let kv_views = self.layer_kv_views(il, pass_idx);
        let kv_k_v = kv_views.kv_k;
        let kv_v_v = kv_views.kv_v;
        let node_k_v = kv_views.node_k;
        let node_v_v = kv_views.node_v;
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
            let kv_ks_v = kv_views.kv_ks.unwrap();
            let kv_vs_v = kv_views.kv_vs.unwrap();
            let kv_sink_k_v = kv_views.kv_sink_k.unwrap();
            let kv_sink_v_v = kv_views.kv_sink_v.unwrap();
            let node_ks_v = kv_views.node_ks.unwrap();
            let node_vs_v = kv_views.node_vs.unwrap();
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
            let kv_ks_v = kv_views.kv_ks.unwrap();
            let kv_vs_v = kv_views.kv_vs.unwrap();
            let node_ks_v = kv_views.node_ks.unwrap();
            let node_vs_v = kv_views.node_vs.unwrap();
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

        // 5. Output projection + optional o_proj LoRA + residual add + FFN pre-norm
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

        if let Some(ll) = loras {
            self.encode_q8_lora_opt(cmd, ll.o_proj.as_ref(), &attn_out_v, &y_o_v, lora_tmp, n_u32, q_dim, d, lora_rank, lora_scale)?;
        }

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

        // 6-7. FFN (+ optional gate_proj / up_proj / down_proj LoRAs)
        let has_gu_lora = loras.is_some_and(|ll| ll.gate_proj.is_some() || ll.up_proj.is_some());
        let has_down_lora = loras.is_some_and(|ll| ll.down_proj.is_some());

        if has_gu_lora {
            let ll = loras.unwrap();
            Self::dispatch_mats(
                &self.q4q,
                &self.ink2q,
                &self.exl3,
                &exl3_x_rot_v,
                cmd,
                &[
                    (&layer.ffn_gate, ff_gate_v.clone(), ff),
                    (&layer.ffn_up, ff_up_v.clone(), ff),
                ],
                &h_v,
                Some(&xh_v),
                d,
                n_u32,
                &self.mat_mode,
                self.mma_nsg,
            )?;
            cmd.memory_barrier_buffers();
            self.encode_q8_lora_opt(cmd, ll.gate_proj.as_ref(), &h_v, &ff_gate_v, lora_tmp, n_u32, d, ff, lora_rank, lora_scale)?;
            self.encode_q8_lora_opt(cmd, ll.up_proj.as_ref(), &h_v, &ff_up_v, lora_tmp, n_u32, d, ff, lora_rank, lora_scale)?;
            self.ops.swiglu(
                cmd,
                &ff_gate_v,
                &ff_up_v,
                &ff_mid_v,
                GlmSwigluParams {
                    n_tok: n_u32,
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
                &self.q4q,
                &self.ink2q,
                &self.exl3,
                &exl3_x_rot_v,
                cmd,
                &[(&layer.ffn_down, y_o_v.clone(), d)],
                &ff_mid_v,
                Some(&xh_v),
                ff,
                n_u32,
                &self.mat_mode,
                self.mma_nsg,
            )?;
            cmd.memory_barrier_buffers();
            self.encode_q8_lora_opt(cmd, ll.down_proj.as_ref(), &ff_mid_v, &y_o_v, lora_tmp, n_u32, ff, d, lora_rank, lora_scale)?;
        } else if has_down_lora {
            let ll = loras.unwrap();
            if act_q == 0 {
                if let (Some(gate_e), Some(up_e)) = (
                    layer.ffn_gate.to_exl3_mat(ff_gate_v.clone(), ff),
                    layer.ffn_up.to_exl3_mat(ff_up_v.clone(), ff),
                ) {
                    self.exl3.gate_up_swiglu(cmd, &gate_e, &up_e, &h_v, &exl3_x_rot_v, d, &ff_mid_v, ff, n_u32)?;
                    cmd.memory_barrier_buffers();
                } else {
                    Self::dispatch_mats(
                        &self.q4q,
                        &self.ink2q,
                        &self.exl3,
                        &exl3_x_rot_v,
                        cmd,
                        &[
                            (&layer.ffn_gate, ff_gate_v.clone(), ff),
                            (&layer.ffn_up, ff_up_v.clone(), ff),
                        ],
                        &h_v,
                        Some(&xh_v),
                        d,
                        n_u32,
                        &self.mat_mode,
                        self.mma_nsg,
                    )?;
                    cmd.memory_barrier_buffers();
                    self.ops.swiglu(
                        cmd,
                        &ff_gate_v,
                        &ff_up_v,
                        &ff_mid_v,
                        GlmSwigluParams {
                            n_tok: n_u32,
                            ff,
                            gate_stride: ff,
                            up_stride: ff,
                            out_stride: ff,
                            act_quant: act_q,
                            ..Default::default()
                        },
                    )?;
                    cmd.memory_barrier_buffers();
                }
            } else {
                Self::dispatch_mats(
                    &self.q4q,
                    &self.ink2q,
                    &self.exl3,
                    &exl3_x_rot_v,
                    cmd,
                    &[
                        (&layer.ffn_gate, ff_gate_v.clone(), ff),
                        (&layer.ffn_up, ff_up_v.clone(), ff),
                    ],
                    &h_v,
                    Some(&xh_v),
                    d,
                    n_u32,
                    &self.mat_mode,
                    self.mma_nsg,
                )?;
                cmd.memory_barrier_buffers();
                self.ops.swiglu(
                    cmd,
                    &ff_gate_v,
                    &ff_up_v,
                    &ff_mid_v,
                    GlmSwigluParams {
                        n_tok: n_u32,
                        ff,
                        gate_stride: ff,
                        up_stride: ff,
                        out_stride: ff,
                        act_quant: act_q,
                        ..Default::default()
                    },
                )?;
                cmd.memory_barrier_buffers();
            }
            Self::dispatch_mats(
                &self.q4q,
                &self.ink2q,
                &self.exl3,
                &exl3_x_rot_v,
                cmd,
                &[(&layer.ffn_down, y_o_v.clone(), d)],
                &ff_mid_v,
                Some(&xh_v),
                ff,
                n_u32,
                &self.mat_mode,
                self.mma_nsg,
            )?;
            cmd.memory_barrier_buffers();
            self.encode_q8_lora_opt(cmd, ll.down_proj.as_ref(), &ff_mid_v, &y_o_v, lora_tmp, n_u32, ff, d, lora_rank, lora_scale)?;
        } else {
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
        }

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

    /// Encodes one Tier-0 KV-Only Express layer (`core_b`): computes K/V projections, K-norm, RoPE,
    /// and writes to KV cache (or tree node KV), leaving `scratch.x` untouched and skipping Q/O/MLP.
    #[allow(clippy::too_many_arguments)]
    fn encode_target_layer_kv_express(
        &self,
        cmd: &CommandBatch<'_>,
        il: usize,
        layer: &GlimmerLayerWeights,
        cfg: &GlimmerConfig,
        n_u32: u32,
        pos0: u32,
        slot: usize,
        mode: u32,
        act_q: u32,
        capture_taps: bool,
        n_taps: u32,
    ) -> Result<()> {
        if let Some(lr) = self.weights.layer_residency() {
            lr.use_layer(cmd, il);
        }
        let d = cfg.hidden_size as u32;
        let kv_dim = cfg.kv_dim() as u32;
        let x_v = full_view(&self.scratch.x);
        let h_v = full_view(&self.scratch.h);
        let k_v = full_view(&self.scratch.k);
        let v_v = full_view(&self.scratch.v);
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

        // 1. Pre-norm x -> h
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

        // 2. K and V projections ONLY (no Q, no gate, no attention, no O, no MLP!)
        Self::dispatch_mats(
            &self.q4q,
            &self.ink2q,
            &self.exl3,
            &exl3_x_rot_v,
            cmd,
            &[(&layer.wk, k_v.clone(), kv_dim), (&layer.wv, v_v.clone(), kv_dim)],
            &h_v,
            Some(&xh_v),
            d,
            n_u32,
            &self.mat_mode,
            self.mma_nsg,
        )?;
        cmd.memory_barrier_buffers();

        // 3. K-norm + RoPE + KV cache / tree-node write
        let is_swa = u32::from(cfg.layer_is_swa[il]);
        let rope_mode = if cfg.rope_neox {
            if cfg.layer_has_rope(il) { 2 } else { 3 }
        } else if cfg.rope_on_global {
            1
        } else {
            0
        };
        let kv_format = if self.scratch.kv_q4_layer[il] {
            2u32
        } else if self.scratch.kv_q8_layer[il] {
            1u32
        } else {
            0u32
        };
        let kv_k_v = full_view(&self.scratch.kv_k[il]);
        let kv_v_v = full_view(&self.scratch.kv_v[il]);
        let node_k_v = full_view(&self.scratch.node_k[il]);
        let node_v_v = full_view(&self.scratch.node_v[il]);
        let kv_ks_v = self.scratch.kv_ks[il].as_ref().map(full_view).unwrap_or_else(|| kv_k_v.clone());
        let kv_vs_v = self.scratch.kv_vs[il].as_ref().map(full_view).unwrap_or_else(|| kv_v_v.clone());
        let sink_k_v = self.scratch.kv_sink_k[il].as_ref().map(full_view).unwrap_or_else(|| kv_k_v.clone());
        let sink_v_v = self.scratch.kv_sink_v[il].as_ref().map(full_view).unwrap_or_else(|| kv_v_v.clone());
        let node_ks_v = self.scratch.node_ks[il].as_ref().map(full_view).unwrap_or_else(|| node_k_v.clone());
        let node_vs_v = self.scratch.node_vs[il].as_ref().map(full_view).unwrap_or_else(|| node_v_v.clone());

        self.ops.kv_express_write_mode(
            cmd,
            &k_v,
            &v_v,
            &layer.k_norm,
            &rope_v,
            &kv_k_v,
            &kv_v_v,
            &kv_ks_v,
            &kv_vs_v,
            &sink_k_v,
            &sink_v_v,
            &node_k_v,
            &node_v_v,
            &node_ks_v,
            &node_vs_v,
            &meta_v,
            GlmKvExpressModeParams {
                n_tok: n_u32,
                n_kv_heads: cfg.n_kv_heads as u32,
                hd: cfg.head_dim as u32,
                rope_dim: cfg.rope_dim as u32,
                k_stride: kv_dim,
                v_stride: kv_dim,
                kv_dim,
                kv_slot_stride: self.scratch.kv_slot_stride[il],
                pos0,
                slot0: slot as u32,
                mode,
                is_swa,
                rope_mode,
                eps: cfg.rms_norm_eps,
                kv_format,
                n_sinks: GLM_KV_Q4_SINKS,
                shared_prefix_len: self.shared_prefix_len as u32,
                _pad0: 0,
            },
        )?;
        cmd.memory_barrier_buffers();
        self.diag.trace.layer_encoded(il);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer_span_looped<'a>(
        &'a self,
        cmd: &mut CommandBatch<'a>,
        range: std::ops::Range<usize>,
        pass_idx: usize,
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
        cb_chunk: usize,
        layers_done: &mut usize,
    ) -> Result<()> {
        let sidecar = self.weights.loop_sidecar().expect("loop sidecar");
        let lsc = self.loop_scratch.as_ref().expect("loop scratch");
        let lora_tmp = full_view(&lsc.lora_tmp);
        let lora_rank = sidecar.config.lora_rank as u32;
        let lora_scale = sidecar.config.lora_scaling();
        let n_res = self.weights.n_resident_layers();
        let end = range.end;

        for (local_i, il) in range.enumerate() {
            let need_pre_norm = local_i == 0;
            let next_norm = (il + 1 < end).then(|| self.weights.layer_attn_norm(il + 1));
            let loras = if pass_idx > 0 {
                sidecar
                    .loras
                    .get(pass_idx - 1)
                    .and_then(|per_l| per_l.get(il))
                    .and_then(Option::as_ref)
            } else {
                None
            };
            if il < n_res {
                self.encode_target_layer_looped(
                    cmd,
                    il,
                    pass_idx,
                    &self.weights.layers[il],
                    next_norm,
                    need_pre_norm,
                    loras,
                    lora_rank,
                    lora_scale,
                    &lora_tmp,
                    cfg,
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
            } else {
                // CPU staging fallback for streamed layers (rare on 4B looped models).
                let st = self.weights.streamer().expect("streamed layer");
                let s = il - n_res;
                let buf_slot = s & 1;
                let old_cmd = std::mem::replace(cmd, self.begin_target_cmd("glm_v5_stream")?);
                old_cmd.commit_and_wait()?;
                if self.is_cancelled() {
                    return Err(EngineError::Cancelled);
                }
                self.weights.load_streamed_layer_cpu(s, buf_slot)?;
                let lv = st.layer_views(s, buf_slot);
                self.encode_target_layer_looped(
                    cmd,
                    il,
                    pass_idx,
                    &lv,
                    next_norm,
                    need_pre_norm,
                    loras,
                    lora_rank,
                    lora_scale,
                    &lora_tmp,
                    cfg,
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
                let old_cmd = std::mem::replace(cmd, self.begin_target_cmd("glm_v5_stream_next")?);
                old_cmd.commit_and_wait()?;
            }
            *layers_done += 1;
            if cb_chunk > 0 && (*layers_done).is_multiple_of(cb_chunk) && il + 1 < end {
                if self.is_cancelled() {
                    let old_cmd = std::mem::replace(cmd, self.begin_target_cmd("glm_v5_cancel")?);
                    old_cmd.commit_and_wait()?;
                    return Err(EngineError::Cancelled);
                }
                cmd.flush_async("glm_v5_chunk")?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_v5_attnres(
        &self,
        cmd: &CommandBatch<'_>,
        sidecar: &LoopSidecarWeights,
        lsc: &LoopScratch,
        m: usize,
        slot_idx: usize,
        dst: &BufferView,
        n_u32: u32,
        d: u32,
        eps: f32,
    ) -> Result<()> {
        if let Some(ref ar) = sidecar.attnres {
            let max_src = ar.queries.len();
            let slot = slot_idx.min(max_src.saturating_sub(1));
            let mut bias = [0.0f32; 4];
            for j in 0..m.min(4) {
                bias[j] = if j + 1 == m {
                    ar.last_bias[slot]
                } else {
                    ar.prior_biases[slot][j.min(max_src.saturating_sub(1))]
                };
            }
            self.ops.v5_attnres(
                cmd,
                &full_view(&lsc.sources),
                &ar.queries[slot],
                &ar.norms[slot],
                dst,
                GlmV5AttnResParams {
                    n_tok: n_u32,
                    d,
                    stride: d,
                    src_slot_stride: lsc.slot_elems as u32,
                    m: m as u32,
                    eps,
                    bias0: bias[0],
                    bias1: bias[1],
                    bias2: bias[2],
                    bias3: bias[3],
                    ..Default::default()
                },
            )?;
            cmd.memory_barrier_buffers();
        } else {
            // Pass-through last source
            let src = lsc.source_slot_view(m.saturating_sub(1));
            self.ops.v5_copy_rows(
                cmd,
                &src,
                dst,
                GlmV5CopyParams {
                    n_tok: n_u32,
                    d,
                    src_stride: d,
                    dst_stride: d,
                    ..Default::default()
                },
            )?;
            cmd.memory_barrier_buffers();
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_v5_boundary_entry(
        &self,
        cmd: &CommandBatch<'_>,
        sidecar: &LoopSidecarWeights,
        lsc: &LoopScratch,
        pass_r: usize, // r >= 1
        n_u32: u32,
        d: u32,
        eps: f32,
    ) -> Result<()> {
        let ar_tmp_v = full_view(&lsc.ar_tmp);
        let h_pre_v = lsc.source_slot_view(0);
        let x_v = full_view(&self.scratch.x);

        // 1. Cross-Loop AttnRes over sources[0..=pass_r] (`m = pass_r + 1`), slot = pass_r - 1
        self.encode_v5_attnres(cmd, sidecar, lsc, pass_r + 1, pass_r - 1, &ar_tmp_v, n_u32, d, eps)?;

        // 2. Optional A2 2-lane Birkhoff mHC
        if let (Some(ref mhc), Some(ref lane_mem)) = (&sidecar.mhc, &lsc.lane_mem) {
            let idx = (pass_r - 1).min(mhc.norms.len().saturating_sub(1));
            self.ops.v5_mhc_2lane(
                cmd,
                &ar_tmp_v,
                &full_view(lane_mem),
                &mhc.norms[idx],
                &mhc.beta_projs[idx],
                &mhc.beta_biases[idx],
                GlmV5MhcParams {
                    n_tok: n_u32,
                    d,
                    stride: d,
                    eps,
                },
            )?;
            cmd.memory_barrier_buffers();
        }

        // 3. Diag-Gated + Rank-64 Boundary Injection (`h_prev = ar_tmp`, `h_pre = sources[0]` -> `x`)
        if let Some(ref bd) = sidecar.boundary {
            let idx = (pass_r - 1).min(bd.g_z.len().saturating_sub(1));
            let p_idx = if bd.share_proj { 0 } else { idx.min(bd.w_down.len().saturating_sub(1)) };
            self.ops.v5_boundary_diag_r64(
                cmd,
                &ar_tmp_v,
                &h_pre_v,
                &bd.norm_prev,
                &bd.norm_pre,
                &bd.g_z[idx],
                &bd.u_z[idx],
                &bd.b_z[idx],
                &bd.gamma[idx],
                &bd.w_down[p_idx],
                &bd.w_up[p_idx],
                &x_v,
                GlmV5BoundaryParams {
                    n_tok: n_u32,
                    d,
                    rank: bd.rank,
                    stride: d,
                    eps,
                    ..Default::default()
                },
            )?;
            cmd.memory_barrier_buffers();
        } else {
            self.ops.v5_copy_rows(
                cmd,
                &ar_tmp_v,
                &x_v,
                GlmV5CopyParams {
                    n_tok: n_u32,
                    d,
                    src_stride: d,
                    dst_stride: d,
                    ..Default::default()
                },
            )?;
            cmd.memory_barrier_buffers();
        }
        Ok(())
    }

    /// Encodes the full Muse v5 looped transformer body (`Prelude -> Core x R -> Coda`) directly
    /// into `cmd`, leaving final hidden states in `self.scratch.x` ready for the standard
    /// post-last-layer tap and LM-head tail (zero extra CB sync on fixed tiers!).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_target_pass_looped<'a>(
        &'a self,
        cmd: &mut CommandBatch<'a>,
        n_u32: u32,
        pos0: u32,
        slot: usize,
        mode: u32,
        n_splits: u32,
        attn_scale: f32,
        act_q: u32,
        capture_taps: bool,
        n_taps: u32,
        cb_chunk: usize,
    ) -> Result<()> {
        let cfg = self.weights.config().clone();
        let n = n_u32 as usize;
        let d = cfg.hidden_size as u32;
        let eps = cfg.rms_norm_eps;
        let sidecar = self.weights.loop_sidecar().expect("loop sidecar");
        let lsc = self.loop_scratch.as_ref().expect("loop scratch");
        let core_start = sidecar.config.core_start;
        let core_end = sidecar.config.core_end;
        let core_a_end = sidecar.config.effective_core_a_end();
        let max_loops = sidecar.config.max_loop_passes;
        let has_mhc = sidecar.mhc.is_some();
        let plan = self.resolve_loop_plan(sidecar);

        let record_gates = self.record_loop_gates;
        self.last_loop_gate0_logits.borrow_mut().clear();
        self.last_loop_gate1_logits.borrow_mut().clear();

        let x_v = full_view(&self.scratch.x);
        let copy_p = GlmV5CopyParams {
            n_tok: n_u32,
            d,
            src_stride: d,
            dst_stride: d,
            ..Default::default()
        };

        let mut layers_done = 0usize;

        // 1. Prelude (`0 .. core_start`)
        self.run_layer_span_looped(
            cmd,
            0..core_start,
            0,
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
            cb_chunk,
            &mut layers_done,
        )?;

        // Save h_pre -> sources[0] (+ lane_mem if mhc_2lane)
        {
            let src0 = lsc.source_slot_view(0);
            self.ops.v5_copy_rows(cmd, &x_v, &src0, copy_p)?;
            if has_mhc {
                if let Some(ref lm) = lsc.lane_mem {
                    self.ops.v5_copy_rows(cmd, &x_v, &full_view(lm), copy_p)?;
                }
            }
            cmd.memory_barrier_buffers();
        }

        let mut step_tier_counts = [0u32; 4];
        let mut recorded_g0: Option<Vec<f32>> = None;
        let mut recorded_g1: Vec<Vec<f32>> = Vec::new();
        let mut last_executed_r = 0usize;

        match plan {
            ResolvedLoopPlan::FixedT0 => {
                // Core-A (`core_start .. core_a_end`) full layers
                self.run_layer_span_looped(
                    cmd,
                    core_start..core_a_end,
                    0,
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
                    cb_chunk,
                    &mut layers_done,
                )?;
                if record_gates {
                    if let Some(ref ouro) = sidecar.ouro {
                        self.ops.v5_ouro_gate(
                            cmd,
                            &x_v,
                            &ouro.norm0,
                            &ouro.gate0_w,
                            &ouro.gate0_b,
                            &full_view(&lsc.gate_logits),
                            &full_view(&lsc.gate_probs),
                            GlmV5OuroGateParams { n_tok: n_u32, d, stride: d, eps },
                        )?;
                        let old = std::mem::replace(cmd, self.begin_target_cmd("glm_v5_t0_kv")?);
                        old.commit_and_wait()?;
                        recorded_g0 = Some(lsc.gate_logits.read_vec::<f32>(n));
                    }
                }
                // Core-B (`core_a_end .. core_end`) KV-Only Express (skip Q/O/MLP, keep x untouched!)
                let n_res = self.weights.n_resident_layers();
                for il in core_a_end..core_end {
                    if il < n_res {
                        self.encode_target_layer_kv_express(
                            cmd,
                            il,
                            &self.weights.layers[il],
                            &cfg,
                            n_u32,
                            pos0,
                            slot,
                            mode,
                            act_q,
                            capture_taps,
                            n_taps,
                        )?;
                    } else {
                        let st = self.weights.streamer().expect("streamed layer");
                        let s = il - n_res;
                        let buf_slot = s & 1;
                        let old = std::mem::replace(cmd, self.begin_target_cmd("glm_v5_t0_stream")?);
                        old.commit_and_wait()?;
                        self.weights.load_streamed_layer_cpu(s, buf_slot)?;
                        let lv = st.layer_views(s, buf_slot);
                        self.encode_target_layer_kv_express(
                            cmd,
                            il,
                            &lv,
                            &cfg,
                            n_u32,
                            pos0,
                            slot,
                            mode,
                            act_q,
                            capture_taps,
                            n_taps,
                        )?;
                        let old = std::mem::replace(cmd, self.begin_target_cmd("glm_v5_t0_next")?);
                        old.commit_and_wait()?;
                    }
                }
                step_tier_counts[0] += n_u32;
            }
            ResolvedLoopPlan::FixedLoops(num_loops) => {
                for r in 0..num_loops {
                    if r > 0 {
                        self.encode_v5_boundary_entry(cmd, sidecar, lsc, r, n_u32, d, eps)?;
                    }
                    let pass_taps = capture_taps && (r + 1 == num_loops);
                    if r == 0 && record_gates && core_a_end > core_start && core_a_end < core_end {
                        self.run_layer_span_looped(
                            cmd,
                            core_start..core_a_end,
                            0,
                            &cfg,
                            n_u32,
                            pos0,
                            slot,
                            mode,
                            n_splits,
                            attn_scale,
                            act_q,
                            pass_taps,
                            n_taps,
                            cb_chunk,
                            &mut layers_done,
                        )?;
                        if let Some(ref ouro) = sidecar.ouro {
                            self.ops.v5_ouro_gate(
                                cmd,
                                &x_v,
                                &ouro.norm0,
                                &ouro.gate0_w,
                                &ouro.gate0_b,
                                &full_view(&lsc.gate_logits),
                                &full_view(&lsc.gate_probs),
                                GlmV5OuroGateParams { n_tok: n_u32, d, stride: d, eps },
                            )?;
                            let old = std::mem::replace(cmd, self.begin_target_cmd("glm_v5_core_b")?);
                            old.commit_and_wait()?;
                            recorded_g0 = Some(lsc.gate_logits.read_vec::<f32>(n));
                        }
                        self.run_layer_span_looped(
                            cmd,
                            core_a_end..core_end,
                            0,
                            &cfg,
                            n_u32,
                            pos0,
                            slot,
                            mode,
                            n_splits,
                            attn_scale,
                            act_q,
                            pass_taps,
                            n_taps,
                            cb_chunk,
                            &mut layers_done,
                        )?;
                    } else {
                        self.run_layer_span_looped(
                            cmd,
                            core_start..core_end,
                            r,
                            &cfg,
                            n_u32,
                            pos0,
                            slot,
                            mode,
                            n_splits,
                            attn_scale,
                            act_q,
                            pass_taps,
                            n_taps,
                            cb_chunk,
                            &mut layers_done,
                        )?;
                    }

                    // Save h_core^(r) -> sources[r + 1]
                    if num_loops > 1 {
                        let dst = lsc.source_slot_view(r + 1);
                        self.ops.v5_copy_rows(cmd, &x_v, &dst, copy_p)?;
                        cmd.memory_barrier_buffers();
                    }

                    if record_gates && r + 1 < max_loops {
                        if let Some(ref ouro) = sidecar.ouro {
                            let gidx = r.min(ouro.gate1_w.len().saturating_sub(1));
                            self.ops.v5_ouro_gate(
                                cmd,
                                &x_v,
                                &ouro.norm1,
                                &ouro.gate1_w[gidx],
                                &ouro.gate1_b[gidx],
                                &full_view(&lsc.gate_logits),
                                &full_view(&lsc.gate_probs),
                                GlmV5OuroGateParams { n_tok: n_u32, d, stride: d, eps },
                            )?;
                            let old = std::mem::replace(cmd, self.begin_target_cmd("glm_v5_after_g1")?);
                            old.commit_and_wait()?;
                            recorded_g1.push(lsc.gate_logits.read_vec::<f32>(n));
                        }
                    }
                }
                // Coda AttnRes readout: strictly bypassed on R=1 (`num_loops == 1`) for Step-0 bit-exactness!
                if num_loops > 1 {
                    self.encode_v5_attnres(
                        cmd,
                        sidecar,
                        lsc,
                        num_loops + 1,
                        max_loops.saturating_sub(1),
                        &x_v,
                        n_u32,
                        d,
                        eps,
                    )?;
                }
                last_executed_r = num_loops.saturating_sub(1);
                step_tier_counts[num_loops.min(3)] += n_u32;
            }
            ResolvedLoopPlan::DynamicOuro {
                max_passes,
                allow_t0,
                t0_thresh,
                gate1_thresh,
            } => {
                // Run Core-A (`core_start .. core_a_end`) with pass 0
                self.run_layer_span_looped(
                    cmd,
                    core_start..core_a_end,
                    0,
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
                    cb_chunk,
                    &mut layers_done,
                )?;

                // Evaluate Gate0 after Core-A when T0 Express is allowed (or gate recording requested)
                let mut take_t0 = false;
                if allow_t0 || record_gates {
                    if let Some(ref ouro) = sidecar.ouro {
                        self.ops.v5_ouro_gate(
                            cmd,
                            &x_v,
                            &ouro.norm0,
                            &ouro.gate0_w,
                            &ouro.gate0_b,
                            &full_view(&lsc.gate_logits),
                            &full_view(&lsc.gate_probs),
                            GlmV5OuroGateParams { n_tok: n_u32, d, stride: d, eps },
                        )?;
                        let old = std::mem::replace(cmd, self.begin_target_cmd("glm_v5_ouro_post_g0")?);
                        old.commit_and_wait()?;
                        let probs = lsc.gate_probs.read_vec::<f32>(n);
                        if record_gates {
                            recorded_g0 = Some(lsc.gate_logits.read_vec::<f32>(n));
                        }
                        take_t0 = allow_t0 && probs.iter().all(|&p| p >= t0_thresh);
                    }
                }

                if take_t0 {
                    let n_res = self.weights.n_resident_layers();
                    for il in core_a_end..core_end {
                        if il < n_res {
                            self.encode_target_layer_kv_express(
                                cmd,
                                il,
                                &self.weights.layers[il],
                                &cfg,
                                n_u32,
                                pos0,
                                slot,
                                mode,
                                act_q,
                                capture_taps,
                                n_taps,
                            )?;
                        } else {
                            let st = self.weights.streamer().expect("streamed layer");
                            let s = il - n_res;
                            let buf_slot = s & 1;
                            let old = std::mem::replace(cmd, self.begin_target_cmd("glm_v5_ouro_t0_stream")?);
                            old.commit_and_wait()?;
                            self.weights.load_streamed_layer_cpu(s, buf_slot)?;
                            let lv = st.layer_views(s, buf_slot);
                            self.encode_target_layer_kv_express(
                                cmd,
                                il,
                                &lv,
                                &cfg,
                                n_u32,
                                pos0,
                                slot,
                                mode,
                                act_q,
                                capture_taps,
                                n_taps,
                            )?;
                            let old = std::mem::replace(cmd, self.begin_target_cmd("glm_v5_ouro_t0_next")?);
                            old.commit_and_wait()?;
                        }
                    }
                    step_tier_counts[0] += n_u32;
                } else {
                    // Complete Core-B (`core_a_end .. core_end`) for pass r = 0
                    self.run_layer_span_looped(
                        cmd,
                        core_a_end..core_end,
                        0,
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
                        cb_chunk,
                        &mut layers_done,
                    )?;
                    // Save h_core_0 -> sources[1]
                    {
                        let src1 = lsc.source_slot_view(1);
                        self.ops.v5_copy_rows(cmd, &x_v, &src1, copy_p)?;
                        cmd.memory_barrier_buffers();
                    }

                    if max_passes <= 1 {
                        step_tier_counts[1] += n_u32;
                    } else {
                        let mut tok_tier = vec![0u32; n];
                        let mut active_cnt = n;
                        let mut mixed_exits = false;
                        let mut final_uniform_tier = 1usize;

                        for r in 0..max_passes {
                            let tier_now = r + 1;
                            if r > 0 {
                                self.encode_v5_boundary_entry(cmd, sidecar, lsc, r, n_u32, d, eps)?;
                                self.run_layer_span_looped(
                                    cmd,
                                    core_start..core_end,
                                    r,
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
                                    cb_chunk,
                                    &mut layers_done,
                                )?;
                                let dst = lsc.source_slot_view(r + 1);
                                self.ops.v5_copy_rows(cmd, &x_v, &dst, copy_p)?;
                                cmd.memory_barrier_buffers();
                                last_executed_r = r;
                            }

                            let is_last = r + 1 >= max_passes;
                            let probs = if !is_last {
                                let ouro = sidecar.ouro.as_ref().unwrap();
                                let gidx = r.min(ouro.gate1_w.len().saturating_sub(1));
                                self.ops.v5_ouro_gate(
                                    cmd,
                                    &x_v,
                                    &ouro.norm1,
                                    &ouro.gate1_w[gidx],
                                    &ouro.gate1_b[gidx],
                                    &full_view(&lsc.gate_logits),
                                    &full_view(&lsc.gate_probs),
                                    GlmV5OuroGateParams { n_tok: n_u32, d, stride: d, eps },
                                )?;
                                let old = std::mem::replace(cmd, self.begin_target_cmd("glm_v5_ouro_step")?);
                                old.commit_and_wait()?;
                                let p = lsc.gate_probs.read_vec::<f32>(n);
                                if record_gates {
                                    recorded_g1.push(lsc.gate_logits.read_vec::<f32>(n));
                                }
                                Some(p)
                            } else {
                                None
                            };

                            let mut newly_exited = 0usize;
                            for t in 0..n {
                                if tok_tier[t] == 0 {
                                    let exit_here = is_last
                                        || probs.as_ref().is_some_and(|p| p[t] >= gate1_thresh);
                                    if exit_here {
                                        tok_tier[t] = tier_now as u32;
                                        newly_exited += 1;
                                    }
                                }
                            }
                            active_cnt -= newly_exited;

                            if newly_exited == n && !mixed_exits {
                                final_uniform_tier = tier_now;
                                if r > 0 {
                                    self.encode_v5_attnres(
                                        cmd,
                                        sidecar,
                                        lsc,
                                        r + 2,
                                        max_loops.saturating_sub(1),
                                        &x_v,
                                        n_u32,
                                        d,
                                        eps,
                                    )?;
                                }
                                break;
                            }

                            if newly_exited > 0 {
                                mixed_exits = true;
                                lsc.tok_mask.write_slice(0, &tok_tier);
                                let coda_sel_v = full_view(&lsc.coda_sel);
                                let mask_v = full_view(&lsc.tok_mask);
                                let src_for_copy = if r == 0 {
                                    lsc.source_slot_view(1)
                                } else {
                                    let ar_v = full_view(&lsc.ar_tmp);
                                    self.encode_v5_attnres(
                                        cmd,
                                        sidecar,
                                        lsc,
                                        r + 2,
                                        max_loops.saturating_sub(1),
                                        &ar_v,
                                        n_u32,
                                        d,
                                        eps,
                                    )?;
                                    ar_v
                                };
                                self.ops.v5_masked_copy_rows(
                                    cmd,
                                    &src_for_copy,
                                    &coda_sel_v,
                                    &mask_v,
                                    GlmV5CopyParams {
                                        n_tok: n_u32,
                                        d,
                                        src_stride: d,
                                        dst_stride: d,
                                        match_val: tier_now as u32,
                                        ..Default::default()
                                    },
                                )?;
                                cmd.memory_barrier_buffers();
                            }

                            if active_cnt == 0 {
                                break;
                            }
                        }

                        if mixed_exits {
                            self.ops.v5_copy_rows(cmd, &full_view(&lsc.coda_sel), &x_v, copy_p)?;
                            cmd.memory_barrier_buffers();
                            for &tt in &tok_tier {
                                step_tier_counts[(tt as usize).min(3)] += 1;
                            }
                        } else {
                            step_tier_counts[final_uniform_tier.min(3)] += n_u32;
                        }
                    }
                }
            }
        }

        // Populate any unexecuted higher-pass Core KV buffers from `last_executed_r` so later
        // tokens taking deeper passes (DynamicOuro / tier switch) never attend to uninitialized KV.
        self.encode_propagate_unexecuted_kv(cmd, last_executed_r, &cfg, n_u32, pos0, slot, mode)?;

        // 3. Coda (`core_end .. n_layers`)
        self.run_layer_span_looped(
            cmd,
            core_end..cfg.n_layers,
            0,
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
            cb_chunk,
            &mut layers_done,
        )?;

        for i in 0..4 {
            self.loop_tier_counts[i].set(self.loop_tier_counts[i].get().saturating_add(step_tier_counts[i]));
        }
        if let Some(g0) = recorded_g0 {
            *self.last_loop_gate0_logits.borrow_mut() = g0;
        }
        *self.last_loop_gate1_logits.borrow_mut() = recorded_g1;
        Ok(())
    }
}
