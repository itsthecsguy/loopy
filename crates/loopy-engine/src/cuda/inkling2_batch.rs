//! Batched Inkling 2 CUDA decode engine (up to `INK2B_MAX_BATCH = 128` concurrent sequences).
//!
//! Combines `inkling2_batch.cu` kernels (batched embedding+norm, heterogeneous split-K F16/FP8 KV
//! attention with short convs and dynamic taps, post-conv residual, output norm, soft-capped
//! argmax) with `inkling2_prefill.cu` tensor-core GEMMs/MoE when `B >= 8` and `inkling2.cu` GEMV /
//! controller kernels for small batches (`B < 8`) or unaligned shapes.
//!
//! Environment switches:
//! * `LOOPY_INKLING2_BATCH_FP8_KV`: `1`/`0`/`auto` (default `auto`: enabled when `max_batch >= 32`)
//! * `LOOPY_INKLING2_BATCH_GRAPH`: `1`/`0` (default `1` unless `profile` is enabled)
//! * `LOOPY_INKLING2_BATCH_FP4`: `int` (default), `nvfp4`, `nvfp4x2` (sm_120a only)
//! * `LOOPY_INKLING2_BATCH_Q8_INT8`: `1`/`0` (default `0`, preserves int16 activation precision)
//! * `LOOPY_INKLING2_CTX`: per-slot context capacity (default 32768, clamped to model limit)

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use loopy_core::{
    Inkling2Config, INKLING2_CTRL_COUNT, INKLING2_CTRL_FFN,
};
use loopy_cuda::inkling2::{
    self as k, Ink2CtrlArgs, Ink2GemvArgs, Ink2Mat, Ink2Seg, INK2_MAX_CONV, INK2_MAX_GQA,
    INK2_MAX_SEGS, INK2_MAX_TOK, INK2_POST_NONE,
};
use loopy_cuda::inkling2_attn as ka;
use loopy_cuda::inkling2_batch::{
    self as kb, Ink2BatchArgmaxArgs, Ink2BatchArgmaxPartArgs, Ink2BatchAttnArgs,
    Ink2BatchCombinePostArgs, Ink2BatchEmbedArgs, Ink2BatchKvQuantArgs, Ink2BatchNormArgs,
    Ink2BatchPostArgs, Ink2BatchState, INK2B_MAX_BATCH, INK2B_MAX_SPLITS,
};
use loopy_cuda::inkling2_prefill::{
    self as pf, Ink2PfAct, Ink2PfBgemmArgs, Ink2PfMixArgs, Ink2PfMixCol, Ink2PfMmArgs,
    Ink2PfPrepArgs, Ink2PfPrepMultiArgs, Ink2PfRouteArgs, Ink2PfSeg, INK2PF_ACT_BF16, INK2PF_ACT_BF16_SPLIT,
    INK2PF_ACT_FP4, INK2PF_ACT_FP4X2, INK2PF_ACT_INT16, INK2PF_ACT_INT8, INK2PF_BEPI_STORE,
    INK2PF_BM, INK2PF_EPI_ARGMAX, INK2PF_EPI_SITU, INK2PF_EPI_STORE, INK2PF_FMT_BF16,
    INK2PF_FMT_F32, INK2PF_FMT_NVFP4, INK2PF_FMT_Q8_0, INK2PF_MAX_EXPERTS, INK2PF_MAX_TOPK,
    INK2PF_MM_BN16, INK2PF_MM_CURSOR1, INK2PF_MM_PERSIST, INK2PF_PREP_BF16, INK2PF_PREP_FP4,
    INK2PF_PREP_INT16, INK2PF_PREP_INT8, INK2PF_SITU_ROWS,
};
use loopy_cuda::inkling2_prefill_host::{self as host, Fp4Tier, SPLITK_PART_BYTES};
use loopy_cuda::{
    CudaBuffer, CudaDevice, CudaEvent, CudaGraphExec, CudaStream, GraphCapture, PinnedHostBuffer,
};

use crate::cuda::batch::{BatchEngineConfig, BatchRunStats, BatchStepOutput, BatchStreamOutput};
use crate::cuda::gemma4::{PrefillOutput, SamplingMode};
use crate::cuda::inkling2_prefill::{
    build_plan, Inkling2FastPrefill, Inkling2PrefillSlot, PfPlan, INKLING2_FAST_PREFILL_MIN_TOKENS,
};
use crate::cuda::inkling2_weights::{Inkling2LoopWeights, Inkling2Weights};
use crate::error::{EngineError, Result};
use crate::StopReason;

/// Maximum active batch size supported by `BatchInkling2Engine`.
pub const INKLING2_MAX_BATCH_SEQS: usize = INK2B_MAX_BATCH;

const SWA_EXTRA_ROWS: usize = 0;
const DEFAULT_MAX_CONTEXT: usize = 32768;
const CTRL_EPS: f32 = 1e-6;
const LM_CHUNK: usize = 16;

const BATCH_STAGE_NAMES: [&str; 11] = [
    "embed",
    "mix",
    "ctrl",
    "qkv",
    "attn",
    "wo+conv",
    "ffn mix/ctrl",
    "prep+router",
    "gate_up",
    "down+tail",
    "head+argmax",
];
const BS_EMBED: usize = 0;
const BS_MIX: usize = 1;
const BS_CTRL: usize = 2;
const BS_QKV: usize = 3;
const BS_ATTN: usize = 4;
const BS_WO: usize = 5;
const BS_FFN_MIX: usize = 6;
const BS_ROUTER: usize = 7;
const BS_GATE_UP: usize = 8;
const BS_DOWN_TAIL: usize = 9;
const BS_HEAD: usize = 10;

fn env_flag(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(v) if !v.trim().is_empty() => v.trim() != "0",
        _ => default,
    }
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name)
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
}

fn env_fp8_kv(max_batch: usize) -> bool {
    match std::env::var("LOOPY_INKLING2_BATCH_FP8_KV") {
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "on" => true,
            "0" | "false" | "off" => false,
            _ => max_batch >= 32,
        },
        Err(_) => max_batch >= 32,
    }
}

fn env_fp4_tier(hidden_size: usize, max_batch: usize) -> Fp4Tier {
    let want = std::env::var("LOOPY_INKLING2_BATCH_FP4")
        .ok()
        .and_then(|s| Fp4Tier::parse(&s))
        .unwrap_or_else(|| {
            if pf::fp4_available() && hidden_size >= 256 && max_batch >= 16 {
                Fp4Tier::Nvfp4
            } else {
                Fp4Tier::Int
            }
        });
    if want != Fp4Tier::Int && !pf::fp4_available() {
        Fp4Tier::Int
    } else {
        want
    }
}

fn resolve_max_context(cfg: &Inkling2Config) -> usize {
    let raw = std::env::var("LOOPY_INKLING2_CTX")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_MAX_CONTEXT);
    let ceil = cfg.context_length.max(64);
    raw.clamp(64, ceil)
}

fn is_bf_mat(m: &Ink2Mat) -> bool {
    m.fmt == INK2PF_FMT_F32 || m.fmt == INK2PF_FMT_BF16
}

fn bf_act(p: BfPair) -> Ink2PfAct {
    Ink2PfAct {
        q: p.hi,
        q2: p.lo,
        kind: if p.lo != 0 {
            INK2PF_ACT_BF16_SPLIT
        } else {
            INK2PF_ACT_BF16
        },
        ..Ink2PfAct::default()
    }
}

fn split_bucket(n_keys: usize, n_active: usize, n_kv_heads: usize, sm_count: u32) -> u32 {
    if n_keys <= 128 {
        return 1;
    }
    static TARGET_MULT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    static MIN_SPLITS_LT32: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    static MIN_SPLITS_GE32: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let target_mult =
        *TARGET_MULT.get_or_init(|| env_usize("LOOPY_INKLING2_BATCH_TARGET_MULT").unwrap_or(2).max(1));
    let min_lt32 = *MIN_SPLITS_LT32
        .get_or_init(|| env_usize("LOOPY_INKLING2_BATCH_MIN_SPLITS").unwrap_or(8).max(1));
    let min_ge32 = *MIN_SPLITS_GE32
        .get_or_init(|| env_usize("LOOPY_INKLING2_BATCH_MIN_SPLITS").unwrap_or(4).max(1));
    let target_ctas = (sm_count as usize).max(1) * target_mult;
    let base_ctas = (n_active * n_kv_heads).max(1);
    let want = target_ctas.div_ceil(base_ctas).next_power_of_two();
    let key_cap = n_keys.div_ceil(128).next_power_of_two();
    let min_splits = if n_keys > 1024 {
        if n_active >= 32 {
            min_ge32
        } else {
            min_lt32
        }
    } else {
        1
    };
    (want.max(min_splits).min(key_cap) as u32).min(INK2B_MAX_SPLITS as u32)
}

fn apply_softcap_host(logits: &mut [f32], softcap: f32) {
    if softcap != 0.0 {
        let inv = 1.0f32 / softcap;
        for v in logits.iter_mut() {
            *v = (*v * inv).tanh() * softcap;
        }
    }
}

#[derive(Clone, Copy, Default)]
struct BfPair {
    hi: u64,
    lo: u64,
}

#[derive(Clone, Copy)]
struct DenseSeg {
    w: Ink2Mat,
    out: u64,
    ldo: u32,
}

struct PreparedDenseGroup {
    x: u64,
    gamma: u64,
    k_dim: u32,
    gemm_segs: Vec<DenseSeg>,
    gemv_segs: Vec<DenseSeg>,
    prep_args: Option<Ink2PfPrepArgs>,
    act_q8: Ink2PfAct,
    act_int16: Ink2PfAct,
    fp4_buf: Option<Ink2PfAct>,
    bf_buf: BfPair,
}

struct CacheSlot {
    kv_k: Arc<CudaBuffer>,
    kv_v: Arc<CudaBuffer>,
    kv_k_scale: Option<Arc<CudaBuffer>>,
    kv_v_scale: Option<Arc<CudaBuffer>>,
    hist: Arc<CudaBuffer>,
    kv_cap: usize,
    is_swa: bool,
}

struct StageKvSlot {
    kv_k: Arc<CudaBuffer>,
    kv_v: Arc<CudaBuffer>,
    kv_cap: usize,
    is_swa: bool,
}

struct BatchBufs {
    st_buf: Arc<CudaBuffer>,
    pool: Vec<u64>,
    mixed: [u64; 3],
    msg: [u64; 4],
    u_in: [u64; 3],
    x_mid: u64,
    ffn_mixed: u64,
    u_ffn: u64,
    h_final: u64,
    h_norm: u64,
    q_raw: u64,
    gate_raw: u64,
    k_raw: u64,
    v_raw: u64,
    r_raw: u64,
    sink: u64,
    k_taps: u64,
    v_taps: u64,
    attn_out: u64,
    attn_part: u64,
    wo_out: u64,
    router_logits: u64,
    sel: u64,
    weight: u64,
    pair_tok: u64,
    slot_pos: u64,
    plan: u64,
    y: u64,
    lm_logits: u64,
    lm_part_val: u64,
    lm_part_idx: u64,
    lm_n_part: u32,
    act_in: [Ink2PfAct; 3],
    fp4_in: [Ink2PfAct; 3],
    bf_in: [BfPair; 3],
    act_ao: Ink2PfAct,
    fp4_ao: Ink2PfAct,
    bf_ao: BfPair,
    bf_ffn: BfPair,
    act_mid: Ink2PfAct,
    bf_mid: BfPair,
    fp4_ffn: Ink2PfAct,
    fp4_mid: Ink2PfAct,
    bf_ctrl: BfPair,
    bf_g: BfPair,
    ctrl_g: [u64; 3],
    rank_pad: u32,
    part: u64,
    part_cap: u64,
    _owned: Vec<Arc<CudaBuffer>>,
}

/// Concurrent batched decode engine for `inkling2` and `inkling2_loop`.
pub struct BatchInkling2Engine {
    device: Arc<CudaDevice>,
    stream: CudaStream,
    weights: Arc<Inkling2Weights>,
    plan: PfPlan,
    cache_slots: Vec<CacheSlot>,
    bufs: BatchBufs,
    st_host: PinnedHostBuffer,
    max_batch: usize,
    max_context: usize,
    hist_rows: usize,
    swa_cap: usize,
    full_cap: usize,
    fp8_kv: bool,
    fp4_tier: Fp4Tier,
    q8_int8: bool,
    dense_fp4: bool,
    moe_persist: bool,
    gemm_min: usize,
    profile: bool,
    prof_ms: RefCell<[f64; 11]>,
    prof_steps: Cell<u64>,
    ctrl_batch_ok: bool,
    sm_count: u32,
    use_graph: bool,
    slot_lens: Vec<usize>,
    graphs: HashMap<(usize, u32, u32), CudaGraphExec>,
    ev_start: CudaEvent,
    ev_end: CudaEvent,
    fast_prefill: Inkling2FastPrefill,
    fp8_stage_kv: Option<Vec<StageKvSlot>>,
}

impl BatchInkling2Engine {
    /// Constructs a batched Inkling 2 engine using environment defaults for FP8 KV and CUDA graph.
    pub fn from_weights(weights: Arc<Inkling2Weights>, config: BatchEngineConfig) -> Result<Self> {
        let max_batch = config.max_batch.clamp(1, INKLING2_MAX_BATCH_SEQS);
        let fp8_kv = env_fp8_kv(max_batch);
        Self::with_fp8_kv(weights, config, fp8_kv)
    }

    /// Constructs a batched Inkling 2 engine with explicit F16 or FP8 E4M3 KV storage.
    pub fn with_fp8_kv(
        weights: Arc<Inkling2Weights>,
        config: BatchEngineConfig,
        fp8_kv: bool,
    ) -> Result<Self> {
        let cfg = weights.config().clone();
        let max_batch = config.max_batch.clamp(1, INKLING2_MAX_BATCH_SEQS);
        let ctx_env_set = std::env::var("LOOPY_INKLING2_CTX")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .is_some();
        let mut max_context = resolve_max_context(&cfg);
        let hist_rows = cfg.conv_kernel.next_power_of_two().max(4);

        if cfg.head_dim == 0
            || cfg.head_dim > 128
            || !cfg.head_dim.is_multiple_of(8)
            || cfg.rel_dim > 16
            || cfg.gqa_group() == 0
            || cfg.gqa_group() > INK2_MAX_GQA
        {
            return Err(EngineError::Unsupported(format!(
                "inkling2 batch: unsupported attention geometry head_dim={} rel_dim={} gqa={}",
                cfg.head_dim,
                cfg.rel_dim,
                cfg.gqa_group()
            )));
        }
        if cfg.conv_kernel == 0 || cfg.conv_kernel > INK2_MAX_CONV || cfg.conv_kernel > hist_rows {
            return Err(EngineError::Unsupported(format!(
                "inkling2 batch: unsupported conv_kernel={}",
                cfg.conv_kernel
            )));
        }
        if !cfg.hidden_size.is_multiple_of(64)
            || !cfg.expert_ff_dim.is_multiple_of(64)
            || !cfg.expert_ff_dim.is_multiple_of(INK2PF_SITU_ROWS)
            || cfg.n_experts > INK2PF_MAX_EXPERTS
            || cfg.n_experts_used == 0
            || cfg.n_experts_used > INK2PF_MAX_TOPK
            || cfg.n_experts_used > cfg.n_experts
            || cfg.situ_beta == 0.0
        {
            return Err(EngineError::Unsupported(format!(
                "inkling2 batch: unsupported MoE geometry d={} ff={} n_exp={} topk={} situ_beta={}",
                cfg.hidden_size,
                cfg.expert_ff_dim,
                cfg.n_experts,
                cfg.n_experts_used,
                cfg.situ_beta
            )));
        }
        if !cfg.kv_dim().is_multiple_of(8)
            || !cfg.q_dim().is_multiple_of(8)
            || 2 * cfg.hidden_size + 8 > 12 * 1024
            || cfg.q_dim() + 8 > 12 * 1024
        {
            return Err(EngineError::Unsupported(
                "inkling2 batch: projection dimensions out of kernel alignment/smem limits".into(),
            ));
        }
        for (il, lw) in weights.layers.iter().enumerate() {
            if !pf::gemm_supported(lw.gate_up.fmt, lw.gate_up.n_cols, true)
                || !pf::gemm_supported(lw.down.fmt, lw.down.n_cols, true)
            {
                return Err(EngineError::Unsupported(format!(
                    "inkling2 batch: layer {il} MoE expert format/width not supported by tensor-core GEMM"
                )));
            }
        }

        let plan = build_plan(&cfg)?;

        // Prepare shared memory limits and FP4 availability outside any graph capture.
        k::init()?;
        pf::prepare_attrs()?;
        ka::pf_fa_prepare_attrs()?;

        let dev = Arc::new(weights.device().clone());
        let stream = CudaStream::new()?;
        let sm_count = dev.info().sm_count.max(1) as u32;
        let fp4_tier = env_fp4_tier(cfg.hidden_size, max_batch);
        let bf16_split = env_flag("LOOPY_INKLING2_BATCH_BF16_SPLIT", fp4_tier == Fp4Tier::Int);
        let needs_bf_experts = weights
            .layers
            .iter()
            .any(|lw| lw.gate_up.fmt == INK2PF_FMT_BF16 || lw.down.fmt == INK2PF_FMT_BF16);
        let q8_int8 = env_flag("LOOPY_INKLING2_BATCH_Q8_INT8", fp4_tier != Fp4Tier::Int);
        let dense_fp4 = env_flag("LOOPY_INKLING2_BATCH_DENSE_FP4", true);
        let moe_persist = env_flag("LOOPY_INKLING2_BATCH_MOE_PERSIST", true);
        let gemm_min = env_usize("LOOPY_INKLING2_BATCH_GEMM_MIN").unwrap_or(8).max(1);
        let profile = config.profile || env_flag("LOOPY_INKLING2_BATCH_PROFILE", false);
        let use_graph = !profile && env_flag("LOOPY_INKLING2_BATCH_GRAPH", true);

        let elem_bytes = if fp8_kv { 1 } else { 2 };
        let kv_row_bytes = cfg.kv_dim() * elem_bytes;
        let sc_row_bytes = cfg.n_kv_heads * 4;
        let hist_slot_bytes = hist_rows * cfg.conv_channels() * 4;
        let n_slots = cfg.n_slots();
        let n_full_cap_layers = (0..n_slots)
            .filter(|&s| cfg.sliding_window == 0 || !cfg.layer_is_swa[cfg.layer_phys(s)])
            .count();
        let n_swa_layers = n_slots - n_full_cap_layers;
        let swa_est_cap = if cfg.sliding_window > 0 {
            cfg.sliding_window + SWA_EXTRA_ROWS
        } else {
            0
        };
        if !ctx_env_set && n_full_cap_layers > 0 {
            if let Ok((free_bytes, _total_bytes)) = pf::mem_info() {
                let reserve = 1_800u64 * 1024 * 1024;
                let per_row_bytes = 2 * kv_row_bytes + if fp8_kv { 2 * sc_row_bytes } else { 0 };
                let fixed_bytes = (n_swa_layers as u64)
                    * (max_batch as u64)
                    * (swa_est_cap as u64)
                    * (per_row_bytes as u64)
                    + (n_slots as u64) * (max_batch as u64) * (hist_slot_bytes as u64);
                let budget = free_bytes.saturating_sub(reserve.saturating_add(fixed_bytes));
                let per_tok_full = (max_batch as u64) * (n_full_cap_layers as u64) * (per_row_bytes as u64);
                if let Some(tokens) = budget.checked_div(per_tok_full) {
                    let fit_ctx = (tokens as usize / 64 * 64).max(64);
                    if fit_ctx < max_context {
                        max_context = fit_ctx;
                    }
                }
            }
        }

        let full_cap = config
            .initial_full_kv_capacity
            .max(64)
            .min(max_context);
        let swa_cap = if cfg.sliding_window > 0 {
            cfg.sliding_window + SWA_EXTRA_ROWS
        } else {
            full_cap
        };

        let mut cache_slots = Vec::with_capacity(n_slots);
        for s in 0..cfg.n_slots() {
            let is_swa = cfg.layer_is_swa[cfg.layer_phys(s)];
            let kv_cap = if is_swa { swa_cap } else { full_cap };
            let kv_k = dev.alloc_zeroed(max_batch * kv_cap * kv_row_bytes + 64, Some("ink2b.kv_k"))?;
            let kv_v = dev.alloc_zeroed(max_batch * kv_cap * kv_row_bytes + 64, Some("ink2b.kv_v"))?;
            let (kv_k_scale, kv_v_scale) = if fp8_kv {
                (
                    Some(dev.alloc_zeroed(
                        max_batch * kv_cap * sc_row_bytes + 64,
                        Some("ink2b.kv_ks"),
                    )?),
                    Some(dev.alloc_zeroed(
                        max_batch * kv_cap * sc_row_bytes + 64,
                        Some("ink2b.kv_vs"),
                    )?),
                )
            } else {
                (None, None)
            };
            let hist = dev.alloc_zeroed(max_batch * hist_slot_bytes + 64, Some("ink2b.hist"))?;
            cache_slots.push(CacheSlot {
                kv_k,
                kv_v,
                kv_k_scale,
                kv_v_scale,
                hist,
                kv_cap,
                is_swa,
            });
        }

        let ctrl_batch_ok = if cfg.has_loop() {
            let rank_ok = cfg.loop_gate_rank > 0
                && cfg.loop_gate_rank <= 2048
                && cfg.loop_gate_rank.is_multiple_of(8)
                && cfg.hidden_size.is_multiple_of(32);
            let fmt_ok = weights.layers.iter().all(|lw| {
                lw.loop_w
                    .as_ref()
                    .is_none_or(|lp| is_bf_mat(&lp.down[0]) && is_bf_mat(&lp.gain_t[0]))
            });
            rank_ok && fmt_ok
        } else {
            false
        };

        let bufs = alloc_batch_bufs(
            &dev,
            &cfg,
            &plan,
            max_batch,
            fp4_tier.terms(),
            bf16_split,
            needs_bf_experts,
        )?;
        let st_host = PinnedHostBuffer::alloc(std::mem::size_of::<Ink2BatchState>())?;
        let ev_start = CudaEvent::new()?;
        let ev_end = CudaEvent::new()?;
        let fast_prefill = Inkling2FastPrefill::new(&weights);

        Ok(Self {
            device: dev,
            stream,
            weights,
            plan,
            cache_slots,
            bufs,
            st_host,
            max_batch,
            max_context,
            hist_rows,
            swa_cap,
            full_cap,
            fp8_kv,
            fp4_tier,
            q8_int8,
            dense_fp4,
            moe_persist,
            gemm_min,
            profile,
            prof_ms: RefCell::new([0.0; 11]),
            prof_steps: Cell::new(0),
            ctrl_batch_ok,
            sm_count,
            use_graph,
            slot_lens: vec![0; max_batch],
            graphs: HashMap::new(),
            ev_start,
            ev_end,
            fast_prefill,
            fp8_stage_kv: None,
        })
    }

    /// Toggles CUDA graph capture on `step_batch` (clearing cached graphs when turned off).
    pub fn set_graph_enabled(&mut self, enabled: bool) {
        self.use_graph = enabled;
        if !enabled {
            self.graphs.clear();
        }
    }

    pub fn weights(&self) -> &Inkling2Weights {
        &self.weights
    }

    pub fn max_batch(&self) -> usize {
        self.max_batch
    }

    pub fn max_context(&self) -> usize {
        self.max_context
    }

    pub fn fp8_kv(&self) -> bool {
        self.fp8_kv
    }

    pub fn slot_len(&self, slot: usize) -> usize {
        self.slot_lens[slot]
    }

    pub fn reset_slot(&mut self, slot: usize) -> Result<()> {
        if slot >= self.max_batch {
            return Err(EngineError::InvalidArgument(format!(
                "slot {slot} out of range (max_batch={})",
                self.max_batch
            )));
        }
        self.slot_lens[slot] = 0;
        Ok(())
    }

    pub fn clear(&mut self) {
        self.slot_lens.fill(0);
    }

    /// Runs dummy decode steps so CUDA graph captures and per-kernel attributes are warmed up.
    pub fn warmup(&mut self) -> Result<()> {
        self.clear();
        self.prof_ms.borrow_mut().fill(0.0);
        self.prof_steps.set(0);
        let _ = self.step_batch(&[(0, 0)])?;
        if self.max_batch >= 8 {
            let batch8: Vec<(usize, u32)> = (0..8).map(|s| (s, 0)).collect();
            let _ = self.step_batch(&batch8)?;
        }
        self.clear();
        self.prof_ms.borrow_mut().fill(0.0);
        self.prof_steps.set(0);
        Ok(())
    }

    /// Prefills `slot` from position 0 and returns the first sampled token (and optional logits).
    pub fn prefill_slot(
        &mut self,
        slot: usize,
        tokens: &[u32],
        _chunk_size: usize,
        sampling_mode: SamplingMode,
    ) -> Result<PrefillOutput> {
        if slot >= self.max_batch {
            return Err(EngineError::InvalidArgument(format!(
                "slot {slot} out of range (max_batch={})",
                self.max_batch
            )));
        }
        if tokens.is_empty() {
            return Err(EngineError::InvalidArgument(
                "inkling2 batch prefill requires at least one token".into(),
            ));
        }
        let t_wall = Instant::now();
        self.reset_slot(slot)?;
        self.ensure_capacity(tokens.len())?;

        if tokens.len() > INKLING2_FAST_PREFILL_MIN_TOKENS && self.fast_prefill.wants(tokens.len()) {
            match self.try_fast_prefill(slot, tokens, sampling_mode, t_wall)? {
                Some(out) => return Ok(out),
                None => {
                    self.reset_slot(slot)?;
                }
            }
        }

        // Short prompts and fast-prefill fallbacks use single-row decode steps.
        let mut last_tok = 0u32;
        let mut gpu_ms = 0.0f64;
        for &tok in tokens {
            let step = self.step_batch(&[(slot, tok)])?;
            last_tok = step.slot_tokens[0].1;
            gpu_ms += step.gpu_ms;
        }
        let logits = if sampling_mode == SamplingMode::Logits {
            // At a GEMM threshold of one fused decode writes only argmax
            // partials. Recompute just the final projection for logits callers.
            if self.fuses_lm_argmax(1) {
                self.materialize_lm_chunk(0, 1)?;
            }
            Some(self.read_lm_logits(0)?)
        } else {
            None
        };
        let wall_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
        let eff_gb_s = if gpu_ms > 0.0 {
            let total_bytes = (tokens.len() as f64) * (self.weights.active_bytes_per_token() as f64);
            total_bytes / (gpu_ms * 1e6)
        } else {
            0.0
        };
        Ok(PrefillOutput {
            next_token_id: last_tok,
            logits,
            prompt_tokens: tokens.len(),
            gpu_ms,
            wall_ms,
            eff_gb_s,
        })
    }

    fn try_fast_prefill(
        &mut self,
        slot: usize,
        tokens: &[u32],
        sampling_mode: SamplingMode,
        t_wall: Instant,
    ) -> Result<Option<PrefillOutput>> {
        let cfg = self.weights.config().clone();
        let kv_dim = cfg.kv_dim();
        let conv_channels = cfg.conv_channels();

        if self.fp8_kv {
            self.ensure_fp8_stage(tokens.len())?;
        }

        let slot_views: Vec<Inkling2PrefillSlot> = (0..self.cache_slots.len())
            .map(|k| {
                let cs = &self.cache_slots[k];
                let hist = cs.hist.dev_ptr() + (slot * self.hist_rows * conv_channels * 4) as u64;
                if let Some(stage) = self.fp8_stage_kv.as_ref() {
                    let st = &stage[k];
                    Inkling2PrefillSlot {
                        kv_k: st.kv_k.dev_ptr(),
                        kv_v: st.kv_v.dev_ptr(),
                        hist,
                        kv_cap: st.kv_cap,
                        is_swa: st.is_swa,
                    }
                } else {
                    let off = (slot * cs.kv_cap * kv_dim * 2) as u64;
                    Inkling2PrefillSlot {
                        kv_k: cs.kv_k.dev_ptr() + off,
                        kv_v: cs.kv_v.dev_ptr() + off,
                        hist,
                        kv_cap: cs.kv_cap,
                        is_swa: cs.is_swa,
                    }
                }
            })
            .collect();

        self.fast_prefill.note_slots(&slot_views, self.hist_rows);
        self.ev_start.record(&self.stream)?;
        match self
            .fast_prefill
            .run(&self.stream, &self.weights, &slot_views, self.hist_rows, tokens, 0)
        {
            Ok(()) => {}
            Err(EngineError::Unsupported(_)) => return Ok(None),
            Err(e) => return Err(e),
        }

        if let Some(stage) = self.fp8_stage_kv.as_ref() {
            for (k, st) in stage.iter().enumerate() {
                let cs = &self.cache_slots[k];
                let src_cap = st.kv_cap;
                let n_pos = tokens.len().min(src_cap);
                let pos0 = tokens.len().saturating_sub(src_cap);
                let qa = Ink2BatchKvQuantArgs {
                    k_f16: st.kv_k.dev_ptr(),
                    v_f16: st.kv_v.dev_ptr(),
                    k_fp8: cs.kv_k.dev_ptr(),
                    v_fp8: cs.kv_v.dev_ptr(),
                    k_scale: cs.kv_k_scale.as_ref().expect("fp8 scale").dev_ptr(),
                    v_scale: cs.kv_v_scale.as_ref().expect("fp8 scale").dev_ptr(),
                    slot: slot as u32,
                    pos0: pos0 as u32,
                    n_pos: n_pos as u32,
                    src_cap: src_cap as u32,
                    dst_cap: cs.kv_cap as u32,
                    n_kv_heads: cfg.n_kv_heads as u32,
                    head_dim: cfg.head_dim as u32,
                    pad: 0,
                };
                kb::kv_f16_to_fp8(&self.stream, &qa)?;
            }
        }

        let (states, final_x) = self
            .fast_prefill
            .final_views()
            .ok_or_else(|| EngineError::InvalidConfig("inkling2 fast prefill missing final views".into()))?;
        let states_owned = states.to_vec();
        let d = cfg.hidden_size as u32;
        let vocab = cfg.vocab_size_unpadded as u32;

        let mut mix_out = Ink2PfMixArgs {
            n_col: 1,
            n_tok: 1,
            d,
            ..Ink2PfMixArgs::default()
        };
        fill_pf_ptrs(&mut mix_out.col[0], &states_owned);
        mix_out.col[0].cur = final_x;
        mix_out.col[0].query = self.weights.output_res_query;
        mix_out.col[0].out = self.bufs.h_final;
        pf::mix(&self.stream, &mix_out)?;

        kb::output_norm(
            &self.stream,
            &Ink2BatchNormArgs {
                x: self.bufs.h_final,
                gamma: self.weights.output_norm,
                out: self.bufs.h_norm,
                n_rows: 1,
                d,
                eps: cfg.rms_norm_eps,
                pad: 0,
            },
        )?;

        let mut ga = Ink2GemvArgs {
            n_seg: 1,
            n_tok: 1,
            x_stride: d,
            post: INK2_POST_NONE,
            eps: cfg.rms_norm_eps,
            ..Ink2GemvArgs::default()
        };
        ga.seg[0] = Ink2Seg {
            w: self.weights.output,
            x: self.bufs.h_norm,
            out: self.bufs.lm_logits,
            out_stride: vocab,
            ..Ink2Seg::default()
        };
        k::gemv(&self.stream, &ga)?;

        kb::argmax(
            &self.stream,
            &Ink2BatchArgmaxArgs {
                st: self.bufs.st_buf.dev_ptr(),
                logits: self.bufs.lm_logits,
                b0: 0,
                n_rows: 1,
                vocab,
                softcap: cfg.final_logit_softcap,
            },
        )?;
        self.ev_end.record(&self.stream)?;
        let st = self.read_state()?;
        self.slot_lens[slot] = tokens.len();

        let logits = if sampling_mode == SamplingMode::Logits {
            Some(self.read_lm_logits(0)?)
        } else {
            None
        };
        let gpu_ms = CudaEvent::elapsed_ms(&self.ev_start, &self.ev_end).unwrap_or(0.0);
        let wall_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
        let eff_gb_s = if gpu_ms > 0.0 {
            let total_bytes = (tokens.len() as f64) * (self.weights.active_bytes_per_token() as f64);
            total_bytes / (gpu_ms * 1e6)
        } else {
            0.0
        };
        Ok(Some(PrefillOutput {
            next_token_id: st.out_tok[0],
            logits,
            prompt_tokens: tokens.len(),
            gpu_ms,
            wall_ms,
            eff_gb_s,
        }))
    }

    fn ensure_fp8_stage(&mut self, needed_full: usize) -> Result<()> {
        let cfg = self.weights.config().clone();
        let kv_dim = cfg.kv_dim();
        let need_alloc = match self.fp8_stage_kv.as_ref() {
            None => true,
            Some(v) => v.iter().any(|s| !s.is_swa && s.kv_cap < needed_full),
        };
        if !need_alloc {
            return Ok(());
        }
        let target_full = self.full_cap.max(needed_full);
        self.stream.synchronize()?;
        self.fp8_stage_kv = None;
        let mut stage = Vec::with_capacity(cfg.n_slots());
        for s in 0..cfg.n_slots() {
            let is_swa = cfg.layer_is_swa[cfg.layer_phys(s)];
            let kv_cap = if is_swa { self.swa_cap } else { target_full };
            let kv_k = self.device.alloc_zeroed(kv_cap * kv_dim * 2 + 64, Some("ink2b.stage_k"))?;
            let kv_v = self.device.alloc_zeroed(kv_cap * kv_dim * 2 + 64, Some("ink2b.stage_v"))?;
            stage.push(StageKvSlot {
                kv_k,
                kv_v,
                kv_cap,
                is_swa,
            });
        }
        self.fp8_stage_kv = Some(stage);
        Ok(())
    }

    fn ensure_capacity(&mut self, end_pos: usize) -> Result<()> {
        if end_pos <= self.full_cap {
            return Ok(());
        }
        if end_pos > self.max_context {
            return Err(EngineError::InvalidArgument(format!(
                "sequence of {end_pos} tokens exceeds max_context={} (LOOPY_INKLING2_CTX)",
                self.max_context
            )));
        }
        let new_cap = end_pos
            .next_power_of_two()
            .max(self.full_cap * 2)
            .min(self.max_context);
        let cfg = self.weights.config().clone();
        let elem_bytes = if self.fp8_kv { 1 } else { 2 };
        let kv_row_bytes = cfg.kv_dim() * elem_bytes;
        let sc_row_bytes = cfg.n_kv_heads * 4;

        self.stream.synchronize()?;
        self.graphs.clear();

        for slot_cache in self.cache_slots.iter_mut().filter(|s| !s.is_swa) {
            let old_cap = slot_cache.kv_cap;
            let new_k = self.device.alloc_zeroed(
                self.max_batch * new_cap * kv_row_bytes + 64,
                Some("ink2b.kv_k"),
            )?;
            let new_v = self.device.alloc_zeroed(
                self.max_batch * new_cap * kv_row_bytes + 64,
                Some("ink2b.kv_v"),
            )?;
            let (new_ks, new_vs) = if self.fp8_kv {
                (
                    Some(self.device.alloc_zeroed(
                        self.max_batch * new_cap * sc_row_bytes + 64,
                        Some("ink2b.kv_ks"),
                    )?),
                    Some(self.device.alloc_zeroed(
                        self.max_batch * new_cap * sc_row_bytes + 64,
                        Some("ink2b.kv_vs"),
                    )?),
                )
            } else {
                (None, None)
            };

            for b in 0..self.max_batch {
                let keep = self.slot_lens[b].min(old_cap);
                if keep == 0 {
                    continue;
                }
                let src_off = (b * old_cap * kv_row_bytes) as u64;
                let dst_off = b * new_cap * kv_row_bytes;
                let bytes = keep * kv_row_bytes;
                new_k.copy_d2d_async(dst_off, slot_cache.kv_k.dev_ptr() + src_off, bytes, &self.stream)?;
                new_v.copy_d2d_async(dst_off, slot_cache.kv_v.dev_ptr() + src_off, bytes, &self.stream)?;

                if self.fp8_kv {
                    let s_src_off = (b * old_cap * sc_row_bytes) as u64;
                    let s_dst_off = b * new_cap * sc_row_bytes;
                    let s_bytes = keep * sc_row_bytes;
                    new_ks.as_ref().unwrap().copy_d2d_async(
                        s_dst_off,
                        slot_cache.kv_k_scale.as_ref().unwrap().dev_ptr() + s_src_off,
                        s_bytes,
                        &self.stream,
                    )?;
                    new_vs.as_ref().unwrap().copy_d2d_async(
                        s_dst_off,
                        slot_cache.kv_v_scale.as_ref().unwrap().dev_ptr() + s_src_off,
                        s_bytes,
                        &self.stream,
                    )?;
                }
            }
            self.stream.synchronize()?;
            slot_cache.kv_k = new_k;
            slot_cache.kv_v = new_v;
            slot_cache.kv_k_scale = new_ks;
            slot_cache.kv_v_scale = new_vs;
            slot_cache.kv_cap = new_cap;
        }
        self.full_cap = new_cap;
        Ok(())
    }

    fn read_state(&mut self) -> Result<Ink2BatchState> {
        let size = std::mem::size_of::<Ink2BatchState>();
        self.bufs.st_buf.download_to_pinned_async(&self.stream, &mut self.st_host, size)?;
        self.stream.synchronize()?;
        Ok(self.st_host.read_pod::<Ink2BatchState>()?)
    }

    fn fuses_lm_argmax(&self, n_active: usize) -> bool {
        let w = self.weights.output;
        n_active >= self.gemm_min
            && w.fmt != INK2PF_FMT_F32
            && pf::gemm_supported(w.fmt, w.n_cols, false)
    }

    fn materialize_lm_chunk(&self, start: usize, count: usize) -> Result<()> {
        let cfg = self.weights.config();
        let seg = [DenseSeg {
            w: self.weights.output,
            out: self.bufs.lm_logits,
            ldo: cfg.vocab_size_unpadded as u32,
        }];
        self.run_dense_group(
            self.bufs.h_norm + (start * cfg.hidden_size * size_of::<f32>()) as u64,
            0,
            cfg.hidden_size as u32,
            &seg,
            self.bufs.act_in[0],
            self.bufs.fp4_in[0],
            self.bufs.bf_in[0],
            count,
        )
    }

    fn read_lm_logits(&self, row: usize) -> Result<Vec<f32>> {
        debug_assert!(row < LM_CHUNK);
        let cfg = self.weights.config();
        let vocab = cfg.vocab_size_unpadded;
        let mut out = vec![0.0f32; vocab];
        loopy_cuda::ffi::check_cuda(unsafe {
            loopy_cuda::ffi::loopy_cuda_memcpy_d2h(
                out.as_mut_ptr() as *mut std::ffi::c_void,
                self.bufs.lm_logits + (row * vocab * size_of::<f32>()) as u64,
                (vocab * 4) as u64,
                self.stream.raw(),
            )
        })?;
        self.stream.synchronize()?;
        apply_softcap_host(&mut out, cfg.final_logit_softcap);
        Ok(out)
    }

    /// Runs one decode step across `active` `(slot, token_id)` pairs in parallel.
    pub fn step_batch(&mut self, active: &[(usize, u32)]) -> Result<BatchStepOutput> {
        let n_active = active.len();
        if n_active == 0 {
            return Ok(BatchStepOutput {
                slot_tokens: Vec::new(),
                gpu_ms: 0.0,
                wall_ms: 0.0,
            });
        }
        if n_active > self.max_batch {
            return Err(EngineError::InvalidArgument(format!(
                "active batch {n_active} exceeds max_batch={}",
                self.max_batch
            )));
        }

        let cfg = self.weights.config().clone();
        let t_wall = Instant::now();
        let mut st = Ink2BatchState {
            n_active: n_active as u32,
            ..Ink2BatchState::default()
        };
        let mut max_pos = 0usize;
        let mut seen = [false; INKLING2_MAX_BATCH_SEQS];
        for (i, &(slot, tok)) in active.iter().enumerate() {
            if slot >= self.max_batch {
                return Err(EngineError::InvalidArgument(format!(
                    "slot {slot} out of range (max_batch={})",
                    self.max_batch
                )));
            }
            if seen[slot] {
                return Err(EngineError::InvalidArgument(format!(
                    "duplicate slot {slot} in active batch"
                )));
            }
            seen[slot] = true;
            if (tok as usize) >= cfg.vocab_size {
                return Err(EngineError::InvalidArgument(format!(
                    "token id {tok} exceeds vocab_size={}",
                    cfg.vocab_size
                )));
            }
            let pos = self.slot_lens[slot];
            max_pos = max_pos.max(pos);
            st.slot[i] = slot as u32;
            st.pos[i] = pos as u32;
            st.tok[i] = tok;
        }

        self.ensure_capacity(max_pos + 1)?;
        self.st_host.write_pod(&[st])?;
        self.bufs.st_buf.upload_from_pinned_async(
            &self.stream, &self.st_host, std::mem::size_of::<Ink2BatchState>(),
        )?;

        let n_kv_heads = cfg.n_kv_heads;
        let full_splits = split_bucket(max_pos + 1, n_active, n_kv_heads, self.sm_count);
        let swa_splits = if cfg.sliding_window > 0 {
            split_bucket(
                (max_pos + 1).min(cfg.sliding_window),
                n_active,
                n_kv_heads,
                self.sm_count,
            )
        } else {
            full_splits
        };

        self.ev_start.record(&self.stream)?;
        let key = (n_active, full_splits, swa_splits);
        if self.use_graph {
            if let Some(exec) = self.graphs.get(&key) {
                exec.launch(&self.stream)?;
            } else if self.graphs.len() < 64 {
                GraphCapture::begin(&self.stream)?;
                let res = self.launch_step_ops(n_active, full_splits, swa_splits);
                let captured = GraphCapture::end_instantiate(&self.stream);
                res?;
                let exec = captured?;
                exec.launch(&self.stream)?;
                self.graphs.insert(key, exec);
            } else {
                self.launch_step_ops(n_active, full_splits, swa_splits)?;
            }
        } else {
            self.launch_step_ops(n_active, full_splits, swa_splits)?;
        }
        self.ev_end.record(&self.stream)?;

        let out_st = self.read_state()?;
        let gpu_ms = CudaEvent::elapsed_ms(&self.ev_start, &self.ev_end).unwrap_or(0.0);
        let wall_ms = t_wall.elapsed().as_secs_f64() * 1000.0;

        let mut slot_tokens = Vec::with_capacity(n_active);
        for (i, &(slot, _)) in active.iter().enumerate() {
            self.slot_lens[slot] += 1;
            slot_tokens.push((slot, out_st.out_tok[i]));
        }
        Ok(BatchStepOutput {
            slot_tokens,
            gpu_ms,
            wall_ms,
        })
    }

    /// Runs [`Self::step_batch`] and materializes slot 0's soft-capped logits (diagnostic helper).
    #[doc(hidden)]
    pub fn step_batch_with_slot0_logits(
        &mut self,
        active: &[(usize, u32)],
    ) -> Result<(BatchStepOutput, Vec<f32>)> {
        let row = active.iter().position(|&(slot, _)| slot == 0).ok_or_else(|| {
            EngineError::InvalidArgument("slot 0 must be active to request its logits".into())
        })?;
        let step = self.step_batch(active)?;
        let start = row / LM_CHUNK * LM_CHUNK;
        let count = (active.len() - start).min(LM_CHUNK);
        // Unfused decode leaves the final chunk available in lm_logits.
        if self.fuses_lm_argmax(active.len()) || start + count != active.len() {
            self.materialize_lm_chunk(start, count)?;
        }
        let logits = self.read_lm_logits(row - start)?;
        Ok((step, logits))
    }

    fn launch_step_ops(
        &self,
        n_active: usize,
        full_splits: u32,
        swa_splits: u32,
    ) -> Result<()> {
        let cfg = self.weights.config();
        let d = cfg.hidden_size as u32;
        let q_dim = cfg.q_dim() as u32;
        let kv_dim = cfg.kv_dim() as u32;
        let ff = cfg.expert_ff_dim as u32;
        let n_exp = cfg.n_experts as u32;
        let topk = cfg.n_experts_used as u32;
        let n_u32 = n_active as u32;
        let n_pairs = n_u32 * topk;
        let b = &self.bufs;
        let situ_g = host::fp4_situ_scale(cfg.situ_beta, cfg.situ_linear_beta);

        let t_st = if self.profile { Some(Instant::now()) } else { None };
        kb::embed(
            &self.stream,
            &Ink2BatchEmbedArgs {
                embd: self.weights.token_embd,
                st: b.st_buf.dev_ptr(),
                gamma: self.weights.token_norm,
                out: b.pool[self.plan.x0],
                n_active: n_u32,
                eps: cfg.rms_norm_eps,
            },
        )?;
        if let Some(t0) = t_st {
            self.stream.synchronize()?;
            self.prof_ms.borrow_mut()[BS_EMBED] += t0.elapsed().as_secs_f64() * 1000.0;
        }

        for p in &self.plan.visits {
            let lw = &self.weights.layers[p.phys];
            let cs = &self.cache_slots[p.slot];
            let x_in = b.pool[p.x_in];
            let x_out = b.pool[p.x_out];
            let lp = if p.has_messages { lw.loop_w.as_ref() } else { None };

            // 1. Attention residual mix (+ 4 message mixes on later loop passes).
            let t_st = if self.profile { Some(Instant::now()) } else { None };
            let mut mix = Ink2PfMixArgs {
                n_tok: n_u32,
                d,
                ..Ink2PfMixArgs::default()
            };
            let mut n_col = lw.n_attn_queries.max(1) as usize;
            for c in 0..n_col {
                let col = &mut mix.col[c];
                fill_pf_states(col, &p.attn_states, &b.pool);
                col.cur = x_in;
                col.query = lw.attn_res_query + (c as u64) * (d as u64) * 4;
                col.out = b.mixed[c];
                if c == 0 {
                    col.push = p.push.map_or(0, |id| b.pool[id]);
                }
            }
            if let Some(lp) = lp {
                for c in 0..INKLING2_CTRL_COUNT {
                    let col = &mut mix.col[n_col + c];
                    fill_pf_states(col, &p.bank, &b.pool);
                    col.cur = b.pool[p.bank_out];
                    col.query = lp.msg_query + (c as u64) * (d as u64) * 4;
                    col.out = b.msg[c];
                }
                n_col += INKLING2_CTRL_COUNT;
            }
            mix.n_col = n_col as u32;
            pf::mix(&self.stream, &mix)?;
            if let Some(t0) = t_st {
                self.stream.synchronize()?;
                self.prof_ms.borrow_mut()[BS_MIX] += t0.elapsed().as_secs_f64() * 1000.0;
            }

            // 2. Attention loop controllers on later passes.
            let mut inp = [b.mixed[0]; 3];
            if lw.n_attn_queries == 3 {
                inp = b.mixed;
            }
            if let Some(lp) = lp {
                let t_st = if self.profile { Some(Instant::now()) } else { None };
                let msg3 = [b.msg[0], b.msg[1], b.msg[2]];
                self.run_controllers(lp, 0, &inp, &msg3, &b.u_in, n_active)?;
                inp = b.u_in;
                if let Some(t0) = t_st {
                    self.stream.synchronize()?;
                    self.prof_ms.borrow_mut()[BS_CTRL] += t0.elapsed().as_secs_f64() * 1000.0;
                }
            }

            // 3. Attention projections grouped by distinct (input, norm gamma).
            let t_st = if self.profile { Some(Instant::now()) } else { None };
            let mut keys: Vec<(u64, u64)> = Vec::with_capacity(3);
            let mut which = [0usize; 3];
            for j in 0..3 {
                let key = (inp[j], lw.inp_norm[j]);
                which[j] = match keys.iter().position(|k| *k == key) {
                    Some(idx) => idx,
                    None => {
                        keys.push(key);
                        keys.len() - 1
                    }
                };
            }
            let mut segs: [Vec<DenseSeg>; 3] = Default::default();
            let mk = |w: Ink2Mat, out: u64| DenseSeg { w, out, ldo: w.n_rows };
            segs[which[0]].extend([
                mk(lw.wq, b.q_raw),
                mk(lw.gate, b.gate_raw),
                mk(lw.rel, b.r_raw),
                mk(lw.sink, b.sink),
            ]);
            segs[which[1]].push(mk(lw.wk, b.k_raw));
            segs[which[2]].push(mk(lw.wv, b.v_raw));
            let mut k_taps = 0u64;
            let mut v_taps = 0u64;
            if let (Some(kp), Some(vp)) = (lw.k_conv_proj, lw.v_conv_proj) {
                segs[which[1]].push(mk(kp, b.k_taps));
                segs[which[2]].push(mk(vp, b.v_taps));
                k_taps = b.k_taps;
                v_taps = b.v_taps;
            }
            if keys.len() > 1 && n_active >= self.gemm_min {
                let mut groups = Vec::with_capacity(keys.len());
                let mut multi = Ink2PfPrepMultiArgs::default();
                for (i, &(x, gamma)) in keys.iter().enumerate() {
                    let g = self.prepare_dense_group(
                        x, gamma, d, &segs[i], b.act_in[i], b.fp4_in[i], b.bf_in[i], n_active,
                    );
                    if let Some(p) = g.prep_args {
                        multi.item[multi.n_items as usize] = p;
                        multi.n_items += 1;
                    }
                    groups.push(g);
                }
                if multi.n_items > 1 {
                    pf::prep_multi(&self.stream, &multi)?;
                } else if multi.n_items == 1 {
                    pf::prep(&self.stream, &multi.item[0])?;
                }
                for g in &groups {
                    self.execute_prepared_dense_group(g, n_active)?;
                }
            } else {
                for (i, &(x, gamma)) in keys.iter().enumerate() {
                    self.run_dense_group(x, gamma, d, &segs[i], b.act_in[i], b.fp4_in[i], b.bf_in[i], n_active)?;
                }
            }
            if let Some(t0) = t_st {
                self.stream.synchronize()?;
                self.prof_ms.borrow_mut()[BS_QKV] += t0.elapsed().as_secs_f64() * 1000.0;
            }

            // 4. Batched split-K attention + KV conv/norm/write + dynamic taps.
            let t_st = if self.profile { Some(Instant::now()) } else { None };
            kb::attn(
                &self.stream,
                &Ink2BatchAttnArgs {
                    st: b.st_buf.dev_ptr(),
                    q_raw: b.q_raw,
                    k_raw: b.k_raw,
                    v_raw: b.v_raw,
                    r_raw: b.r_raw,
                    sink: b.sink,
                    gate_raw: b.gate_raw,
                    k_taps,
                    v_taps,
                    q_clip: lw.q_clip,
                    rel_clip: lw.rel_clip,
                    k_conv_w: lw.k_conv,
                    v_conv_w: lw.v_conv,
                    rel_bias: lw.rel_bias,
                    kv_k: cs.kv_k.dev_ptr(),
                    kv_v: cs.kv_v.dev_ptr(),
                    kv_k_scale: cs.kv_k_scale.as_ref().map_or(0, |s| s.dev_ptr()),
                    kv_v_scale: cs.kv_v_scale.as_ref().map_or(0, |s| s.dev_ptr()),
                    hist: cs.hist.dev_ptr(),
                    part: b.attn_part,
                    out: b.attn_out,
                    n_active: n_u32,
                    fp8_kv: u32::from(self.fp8_kv),
                    n_heads: cfg.n_heads as u32,
                    n_kv_heads: cfg.n_kv_heads as u32,
                    head_dim: cfg.head_dim as u32,
                    rel_dim: cfg.rel_dim as u32,
                    extent: lw.rel_extent,
                    window: if cs.is_swa { cfg.sliding_window as u32 } else { 0 },
                    kv_cap: cs.kv_cap as u32,
                    hist_rows: self.hist_rows as u32,
                    hist_stride: cfg.conv_channels() as u32,
                    k_off: 0,
                    v_off: kv_dim,
                    conv_k: cfg.conv_kernel as u32,
                    is_full: u32::from(!cs.is_swa),
                    n_splits: if cs.is_swa { swa_splits } else { full_splits },
                    qk_clip: cfg.qk_clip,
                    rel_clip_t: cfg.rel_clip,
                    eps: cfg.rms_norm_eps,
                    kq_scale: 1.0 / (cfg.head_dim as f32).sqrt(),
                    conv_scale: cfg.conv_out_scale(k_taps != 0),
                    inv_log_floor: 1.0f32 / cfg.log_scale_floor as f32,
                    log_alpha: cfg.log_scale_alpha,
                    pad_f: 0.0,
                },
            )?;
            if let Some(t0) = t_st {
                self.stream.synchronize()?;
                self.prof_ms.borrow_mut()[BS_ATTN] += t0.elapsed().as_secs_f64() * 1000.0;
            }

            // 5. Attention output projection + post short conv + residual.
            let t_st = if self.profile { Some(Instant::now()) } else { None };
            self.run_dense_group(
                b.attn_out,
                0,
                q_dim,
                &[DenseSeg {
                    w: lw.wo,
                    out: b.wo_out,
                    ldo: d,
                }],
                b.act_ao,
                b.fp4_ao,
                b.bf_ao,
                n_active,
            )?;
            kb::post_conv_resid(
                &self.stream,
                &Ink2BatchPostArgs {
                    st: b.st_buf.dev_ptr(),
                    y: b.wo_out,
                    conv_w: lw.attn_post_conv,
                    hist: cs.hist.dev_ptr(),
                    resid: if p.starts_block { 0 } else { x_in },
                    out: b.x_mid,
                    n_active: n_u32,
                    d,
                    conv_k: cfg.conv_kernel as u32,
                    hist_rows: self.hist_rows as u32,
                    hist_stride: cfg.conv_channels() as u32,
                    hist_off: 2 * kv_dim,
                    conv_scale: cfg.conv_out_scale(false),
                    pad: 0,
                },
            )?;
            if let Some(t0) = t_st {
                self.stream.synchronize()?;
                self.prof_ms.borrow_mut()[BS_WO] += t0.elapsed().as_secs_f64() * 1000.0;
            }

            // 6. FFN mix + optional loop controller.
            let t_st = if self.profile { Some(Instant::now()) } else { None };
            let mut mix_ffn = Ink2PfMixArgs {
                n_col: 1,
                n_tok: n_u32,
                d,
                ..Ink2PfMixArgs::default()
            };
            fill_pf_states(&mut mix_ffn.col[0], &p.ffn_states, &b.pool);
            mix_ffn.col[0].cur = b.x_mid;
            mix_ffn.col[0].query = lw.ffn_res_query;
            mix_ffn.col[0].out = b.ffn_mixed;
            pf::mix(&self.stream, &mix_ffn)?;

            let mut ffn_in = b.ffn_mixed;
            if let Some(lp) = lp {
                let cur1 = [b.ffn_mixed];
                let msg1 = [b.msg[INKLING2_CTRL_FFN]];
                let out1 = [b.u_ffn];
                self.run_controllers(lp, INKLING2_CTRL_FFN, &cur1, &msg1, &out1, n_active)?;
                ffn_in = b.u_ffn;
            }
            if let Some(t0) = t_st {
                self.stream.synchronize()?;
                self.prof_ms.borrow_mut()[BS_FFN_MIX] += t0.elapsed().as_secs_f64() * 1000.0;
            }

            // 7. Prep FFN input (always prepares expert encoding; router uses GEMM if B >= gemm_min).
            let t_st = if self.profile { Some(Instant::now()) } else { None };
            let router_gemm =
                n_active >= self.gemm_min && pf::gemm_supported(lw.router.fmt, lw.router.n_cols, false);
            let router_bf = router_gemm && is_bf_mat(&lw.router);
            let router_f4 = router_gemm
                && self.dense_fp4
                && lw.router.fmt == INK2PF_FMT_NVFP4
                && self.fp4_tier != Fp4Tier::Int
                && b.fp4_ffn.q != 0;
            let router_int = router_gemm && !router_bf && !router_f4;
            let gu_bf = lw.gate_up.fmt == INK2PF_FMT_BF16;
            let gu_fp4 =
                lw.gate_up.fmt == INK2PF_FMT_NVFP4 && self.fp4_tier != Fp4Tier::Int && b.fp4_ffn.q != 0;
            let down_bf = lw.down.fmt == INK2PF_FMT_BF16;
            let down_fp4 = lw.down.fmt == INK2PF_FMT_NVFP4
                && self.fp4_tier != Fp4Tier::Int
                && b.fp4_mid.q != 0
                && situ_g.is_some();
            let need_ffn_bf = router_bf || gu_bf;
            let need_ffn_int = router_int || (!gu_bf && !gu_fp4);
            let ffn_needs_int16 = (router_int && lw.router.fmt != INK2PF_FMT_Q8_0)
                || (!gu_bf && !gu_fp4 && lw.gate_up.fmt != INK2PF_FMT_Q8_0);
            let mut ffn_act = b.act_in[0];
            if need_ffn_int && self.q8_int8 && !ffn_needs_int16 {
                ffn_act.kind = INK2PF_ACT_INT8;
            }
            let mut prep_flags = 0u32;
            if need_ffn_bf {
                prep_flags |= INK2PF_PREP_BF16;
            }
            if gu_fp4 || router_f4 {
                prep_flags |= INK2PF_PREP_FP4;
            }
            if need_ffn_int {
                prep_flags |= if ffn_act.kind == INK2PF_ACT_INT8 {
                    INK2PF_PREP_INT8
                } else {
                    INK2PF_PREP_INT16
                };
            }
            pf::prep(
                &self.stream,
                &Ink2PfPrepArgs {
                    x: ffn_in,
                    gamma: lw.ffn_norm,
                    bf_hi: b.bf_ffn.hi,
                    bf_lo: b.bf_ffn.lo,
                    a_int: ffn_act,
                    a_fp4: b.fp4_ffn,
                    n_tok: n_u32,
                    d,
                    norm: u32::from(lw.ffn_norm != 0),
                    flags: prep_flags,
                    eps: cfg.rms_norm_eps,
                    ..Ink2PfPrepArgs::default()
                },
            )?;

            // Router logits -> top-k plan.
            let rseg = [DenseSeg {
                w: lw.router,
                out: b.router_logits,
                ldo: n_exp,
            }];
            if router_gemm {
                self.launch_dense_gemm_only(
                    &rseg,
                    &ffn_act,
                    &b.act_in[0],
                    if router_f4 { Some(b.fp4_ffn) } else { None },
                    b.bf_ffn,
                    n_u32,
                )?;
            } else {
                self.launch_dense_gemv_only(ffn_in, lw.ffn_norm, d, &rseg, n_active)?;
            }

            let use_persist = self.moe_persist && n_exp > 1;
            let bn_uniform: u32 = if use_persist {
                if (n_pairs / n_exp) >= 14 { 32 } else { 16 }
            } else {
                0
            };
            let max_tiles = pf::plan_slots_ex(n_pairs, n_exp, bn_uniform).0;
            pf::route(
                &self.stream,
                &Ink2PfRouteArgs {
                    logits: b.router_logits,
                    sel_bias: lw.sel_bias,
                    sel: b.sel,
                    weight: b.weight,
                    plan: b.plan,
                    pair_tok: b.pair_tok,
                    slot_pos: b.slot_pos,
                    n_tok: n_u32,
                    n_exp,
                    topk,
                    max_tiles,
                    w_scale: cfg.expert_weights_scale,
                    bn_uniform,
                },
            )?;
            if let Some(t0) = t_st {
                self.stream.synchronize()?;
                self.prof_ms.borrow_mut()[BS_ROUTER] += t0.elapsed().as_secs_f64() * 1000.0;
            }

            // 8. Expert gate/up (+ SiTU), down, fused combine + post conv + residual.
            let t_st = if self.profile { Some(Instant::now()) } else { None };
            let persist_flags = if bn_uniform != 0 {
                INK2PF_MM_PERSIST | if bn_uniform == 16 { INK2PF_MM_BN16 } else { 0 }
            } else {
                0
            };
            let mut mid_int = b.act_mid;
            if !down_bf && !down_fp4 && self.q8_int8 && lw.down.fmt == INK2PF_FMT_Q8_0 {
                mid_int.kind = INK2PF_ACT_INT8;
            }
            let mid = if down_bf {
                bf_act(b.bf_mid)
            } else if down_fp4 {
                Ink2PfAct {
                    gconst: situ_g.unwrap_or(0.0),
                    ..b.fp4_mid
                }
            } else {
                mid_int
            };
            let mut gate_up = Ink2PfMmArgs {
                act: if gu_bf {
                    bf_act(b.bf_ffn)
                } else if gu_fp4 {
                    b.fp4_ffn
                } else {
                    ffn_act
                },
                act_out: mid,
                plan: b.plan,
                gather: b.pair_tok,
                n_seg: 1,
                n_tok: n_pairs,
                rows_per_expert: 2 * ff,
                epi: INK2PF_EPI_SITU,
                sm_count: self.sm_count,
                fp4_flags: persist_flags,
                situ_beta: cfg.situ_beta,
                situ_lb: cfg.situ_linear_beta,
                ..Ink2PfMmArgs::default()
            };
            gate_up.seg[0] = Ink2PfSeg {
                w: lw.gate_up,
                ..Ink2PfSeg::default()
            };
            pf::mm(&self.stream, &gate_up)?;
            if let Some(t0) = t_st {
                self.stream.synchronize()?;
                self.prof_ms.borrow_mut()[BS_GATE_UP] += t0.elapsed().as_secs_f64() * 1000.0;
            }

            let t_st = if self.profile { Some(Instant::now()) } else { None };
            let mut down = Ink2PfMmArgs {
                act: mid,
                plan: b.plan,
                n_seg: 1,
                n_tok: n_pairs,
                rows_per_expert: d,
                epi: INK2PF_EPI_STORE,
                sm_count: self.sm_count,
                fp4_flags: persist_flags | if bn_uniform != 0 { INK2PF_MM_CURSOR1 } else { 0 },
                ..Ink2PfMmArgs::default()
            };
            down.seg[0] = Ink2PfSeg {
                w: lw.down,
                out: b.y,
                ldo: d,
                pad: 0,
            };
            pf::mm(&self.stream, &down)?;

            kb::moe_combine_post_conv(
                &self.stream,
                &Ink2BatchCombinePostArgs {
                    st: b.st_buf.dev_ptr(),
                    y: b.y,
                    slot_pos: b.slot_pos,
                    weight: b.weight,
                    conv_w: lw.ffn_post_conv,
                    hist: cs.hist.dev_ptr(),
                    resid: b.x_mid,
                    out: x_out,
                    n_active: n_u32,
                    d,
                    topk,
                    conv_k: cfg.conv_kernel as u32,
                    hist_rows: self.hist_rows as u32,
                    hist_stride: cfg.conv_channels() as u32,
                    hist_off: 2 * kv_dim + d,
                    conv_scale: cfg.conv_out_scale(false),
                },
            )?;
            if let Some(t0) = t_st {
                self.stream.synchronize()?;
                self.prof_ms.borrow_mut()[BS_DOWN_TAIL] += t0.elapsed().as_secs_f64() * 1000.0;
            }
        }

        // 9. Final residual mix + output RMS norm.
        let t_st = if self.profile { Some(Instant::now()) } else { None };
        let mut mix_out = Ink2PfMixArgs {
            n_col: 1,
            n_tok: n_u32,
            d,
            ..Ink2PfMixArgs::default()
        };
        fill_pf_states(&mut mix_out.col[0], &self.plan.final_states, &b.pool);
        mix_out.col[0].cur = b.pool[self.plan.final_x];
        mix_out.col[0].query = self.weights.output_res_query;
        mix_out.col[0].out = b.h_final;
        pf::mix(&self.stream, &mix_out)?;

        kb::output_norm(
            &self.stream,
            &Ink2BatchNormArgs {
                x: b.h_final,
                gamma: self.weights.output_norm,
                out: b.h_norm,
                n_rows: n_u32,
                d,
                eps: cfg.rms_norm_eps,
                pad: 0,
            },
        )?;

        // 10. LM head + greedy argmax: single-pass fused argmax GEMM when eligible, else LM_CHUNK.
        let vocab = cfg.vocab_size_unpadded as u32;
        let out_w = self.weights.output;
        if self.fuses_lm_argmax(n_active) {
            let lm_bf = out_w.fmt == INK2PF_FMT_BF16;
            let lm_fp4 = !lm_bf
                && self.dense_fp4
                && out_w.fmt == INK2PF_FMT_NVFP4
                && self.fp4_tier != Fp4Tier::Int
                && b.fp4_in[0].q != 0;
            let lm_q8_int8 = !lm_bf && self.q8_int8 && out_w.fmt == INK2PF_FMT_Q8_0;
            let mut lm_act = b.act_in[0];
            if lm_q8_int8 {
                lm_act.kind = INK2PF_ACT_INT8;
            }
            let flags = if lm_bf {
                INK2PF_PREP_BF16
            } else if lm_fp4 {
                INK2PF_PREP_FP4
            } else if lm_q8_int8 {
                INK2PF_PREP_INT8
            } else {
                INK2PF_PREP_INT16
            };
            pf::prep(
                &self.stream,
                &Ink2PfPrepArgs {
                    x: b.h_norm,
                    bf_hi: b.bf_in[0].hi,
                    bf_lo: b.bf_in[0].lo,
                    a_int: lm_act,
                    a_fp4: if lm_fp4 { b.fp4_in[0] } else { Ink2PfAct::default() },
                    n_tok: n_u32,
                    d,
                    norm: 0,
                    flags,
                    eps: cfg.rms_norm_eps,
                    ..Ink2PfPrepArgs::default()
                },
            )?;
            let mut lm_mm = Ink2PfMmArgs {
                act: if lm_bf {
                    bf_act(b.bf_in[0])
                } else if lm_fp4 {
                    b.fp4_in[0]
                } else {
                    lm_act
                },
                act_out: Ink2PfAct {
                    q: b.lm_part_idx,
                    ..Ink2PfAct::default()
                },
                part: b.part,
                part_cap: b.part_cap,
                n_seg: 1,
                n_tok: n_u32,
                epi: INK2PF_EPI_ARGMAX,
                sm_count: self.sm_count,
                situ_beta: cfg.final_logit_softcap,
                ..Ink2PfMmArgs::default()
            };
            lm_mm.seg[0] = Ink2PfSeg {
                w: out_w,
                out: b.lm_part_val,
                ldo: b.lm_n_part,
                pad: 0,
            };
            pf::mm(&self.stream, &lm_mm)?;
            kb::argmax_partials(
                &self.stream,
                &Ink2BatchArgmaxPartArgs {
                    st: b.st_buf.dev_ptr(),
                    part_val: b.lm_part_val,
                    part_idx: b.lm_part_idx,
                    b0: 0,
                    n_rows: n_u32,
                    n_part: b.lm_n_part,
                    pad: 0,
                },
            )?;
        } else {
            for b0 in (0..n_active).step_by(LM_CHUNK) {
                let cnt = (n_active - b0).min(LM_CHUNK);
                self.materialize_lm_chunk(b0, cnt)?;
                kb::argmax(
                    &self.stream,
                    &Ink2BatchArgmaxArgs {
                        st: b.st_buf.dev_ptr(),
                        logits: b.lm_logits,
                        b0: b0 as u32,
                        n_rows: cnt as u32,
                        vocab,
                        softcap: cfg.final_logit_softcap,
                    },
                )?;
            }
        }
        if let Some(t0) = t_st {
            self.stream.synchronize()?;
            self.prof_ms.borrow_mut()[BS_HEAD] += t0.elapsed().as_secs_f64() * 1000.0;
        }
        if self.profile {
            self.prof_steps.set(self.prof_steps.get() + 1);
        }
        Ok(())
    }

    fn run_controllers(
        &self,
        lp: &Inkling2LoopWeights,
        idx0: usize,
        cur: &[u64],
        msg: &[u64],
        out: &[u64],
        n_active: usize,
    ) -> Result<()> {
        let cfg = self.weights.config();
        let d = cfg.hidden_size as u32;
        let b = &self.bufs;
        let n_ctrl = cur.len();
        debug_assert_eq!(msg.len(), n_ctrl);
        debug_assert_eq!(out.len(), n_ctrl);

        if n_active >= 8 && self.ctrl_batch_ok {
            let mut batch = pf::Ink2PfCtrlBatchArgs {
                bf_ctrl_hi: b.bf_ctrl.hi,
                bf_ctrl_lo: b.bf_ctrl.lo,
                bf_g_hi: b.bf_g.hi,
                bf_g_lo: b.bf_g.lo,
                part: b.part,
                part_cap: b.part_cap,
                n_ctrl: n_ctrl as u32,
                m_rank: cfg.loop_gate_rank as u32,
                d,
                n_tok: n_active as u32,
                ldx: b.rank_pad,
                sm_count: self.sm_count,
                eps: CTRL_EPS,
                pad: 0,
                ..pf::Ink2PfCtrlBatchArgs::default()
            };
            for c in 0..n_ctrl {
                let w_idx = idx0 + c;
                batch.down[c] = lp.down[w_idx];
                batch.gain_t[c] = lp.gain_t[w_idx];
                batch.forget_t[c] = lp.forget_t[w_idx];
                batch.cur[c] = cur[c];
                batch.msg[c] = msg[c];
                batch.out[c] = out[c];
            }
            pf::ctrl_batch(&self.stream, &batch)?;
            return Ok(());
        }

        let rank = cfg.loop_gate_rank as u32;
        for b0 in (0..n_active).step_by(INK2_MAX_TOK) {
            let cnt = (n_active - b0).min(INK2_MAX_TOK);
            let off = (b0 as u64) * (d as u64) * 4;
            let mut ca = Ink2CtrlArgs {
                n_ctrl: n_ctrl as u32,
                n_tok: cnt as u32,
                d,
                rank,
                ..Ink2CtrlArgs::default()
            };
            for c in 0..n_ctrl {
                let w_idx = idx0 + c;
                ca.w_down[c] = lp.down[w_idx];
                ca.w_gain[c] = lp.gain_t[w_idx];
                ca.w_forget[c] = lp.forget_t[w_idx];
                ca.cur[c] = cur[c] + off;
                ca.msg[c] = msg[c] + off;
                ca.g[c] = b.ctrl_g[c];
                ca.out[c] = out[c] + off;
            }
            k::ctrl_down(&self.stream, &ca)?;
            k::ctrl_apply(&self.stream, &ca)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_dense_group(
        &self,
        x: u64,
        gamma: u64,
        k_dim: u32,
        segs: &[DenseSeg],
        act_buf: Ink2PfAct,
        fp4_buf: Ink2PfAct,
        bf_buf: BfPair,
        n_active: usize,
    ) -> PreparedDenseGroup {
        let mut gemm_segs = Vec::with_capacity(segs.len());
        let mut gemv_segs = Vec::with_capacity(segs.len());
        for &s in segs {
            if n_active >= self.gemm_min && pf::gemm_supported(s.w.fmt, s.w.n_cols, false) {
                gemm_segs.push(s);
            } else {
                gemv_segs.push(s);
            }
        }
        let mut act_q8 = act_buf;
        let mut use_f4 = false;
        let prep_args = if !gemm_segs.is_empty() {
            let any_q8 = gemm_segs.iter().any(|s| s.w.fmt == INK2PF_FMT_Q8_0);
            let any_f4 = gemm_segs.iter().any(|s| s.w.fmt == INK2PF_FMT_NVFP4);
            let any_bf = gemm_segs.iter().any(|s| is_bf_mat(&s.w));
            use_f4 = self.dense_fp4
                && any_f4
                && self.fp4_tier != Fp4Tier::Int
                && fp4_buf.q != 0;
            let need_int16 = any_f4 && !use_f4;
            let use_int8 = self.q8_int8 && any_q8 && !need_int16;
            if use_int8 {
                act_q8.kind = INK2PF_ACT_INT8;
            }
            let mut flags = if any_bf { INK2PF_PREP_BF16 } else { 0 };
            if use_f4 {
                flags |= INK2PF_PREP_FP4;
            }
            if use_int8 {
                flags |= INK2PF_PREP_INT8;
            } else if any_q8 || need_int16 {
                flags |= INK2PF_PREP_INT16;
            }
            Some(Ink2PfPrepArgs {
                x,
                gamma,
                bf_hi: bf_buf.hi,
                bf_lo: bf_buf.lo,
                a_int: act_q8,
                a_fp4: if use_f4 { fp4_buf } else { Ink2PfAct::default() },
                n_tok: n_active as u32,
                d: k_dim,
                norm: u32::from(gamma != 0),
                flags,
                eps: self.weights.config().rms_norm_eps,
                ..Ink2PfPrepArgs::default()
            })
        } else {
            None
        };
        PreparedDenseGroup {
            x,
            gamma,
            k_dim,
            gemm_segs,
            gemv_segs,
            prep_args,
            act_q8,
            act_int16: act_buf,
            fp4_buf: if use_f4 { Some(fp4_buf) } else { None },
            bf_buf,
        }
    }

    fn execute_prepared_dense_group(&self, g: &PreparedDenseGroup, n_active: usize) -> Result<()> {
        if !g.gemm_segs.is_empty() {
            self.launch_dense_gemm_only(
                &g.gemm_segs,
                &g.act_q8,
                &g.act_int16,
                g.fp4_buf,
                g.bf_buf,
                n_active as u32,
            )?;
        }
        if !g.gemv_segs.is_empty() {
            self.launch_dense_gemv_only(g.x, g.gamma, g.k_dim, &g.gemv_segs, n_active)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_dense_group(
        &self,
        x: u64,
        gamma: u64,
        k_dim: u32,
        segs: &[DenseSeg],
        act_buf: Ink2PfAct,
        fp4_buf: Ink2PfAct,
        bf_buf: BfPair,
        n_active: usize,
    ) -> Result<()> {
        if segs.is_empty() {
            return Ok(());
        }
        let g = self.prepare_dense_group(x, gamma, k_dim, segs, act_buf, fp4_buf, bf_buf, n_active);
        if let Some(ref prep) = g.prep_args {
            pf::prep(&self.stream, prep)?;
        }
        self.execute_prepared_dense_group(&g, n_active)
    }

    fn launch_dense_gemm_only(
        &self,
        segs: &[DenseSeg],
        act_q8: &Ink2PfAct,
        act_int16: &Ink2PfAct,
        act_fp4: Option<Ink2PfAct>,
        bf: BfPair,
        n: u32,
    ) -> Result<()> {
        let mut quant: Vec<DenseSeg> = segs.iter().copied().filter(|s| s.w.fmt != INK2PF_FMT_F32).collect();
        while !quant.is_empty() {
            let key = (quant[0].w.fmt, quant[0].w.n_cols);
            let act = match key.0 {
                INK2PF_FMT_Q8_0 => *act_q8,
                INK2PF_FMT_NVFP4 => act_fp4.unwrap_or(*act_int16),
                INK2PF_FMT_BF16 => bf_act(bf),
                _ => *act_int16,
            };
            let mut a = Ink2PfMmArgs {
                act,
                part: self.bufs.part,
                part_cap: self.bufs.part_cap,
                n_tok: n,
                epi: INK2PF_EPI_STORE,
                sm_count: self.sm_count,
                fp4_flags: 0,
                ..Ink2PfMmArgs::default()
            };
            let mut rest = Vec::new();
            for s in quant.drain(..) {
                if (s.w.fmt, s.w.n_cols) == key && (a.n_seg as usize) < INK2_MAX_SEGS {
                    a.seg[a.n_seg as usize] = Ink2PfSeg {
                        w: s.w,
                        out: s.out,
                        ldo: s.ldo,
                        pad: 0,
                    };
                    a.n_seg += 1;
                } else {
                    rest.push(s);
                }
            }
            quant = rest;
            pf::mm(&self.stream, &a)?;
        }

        for s in segs.iter().filter(|s| s.w.fmt == INK2PF_FMT_F32) {
            pf::bgemm(
                &self.stream,
                &Ink2PfBgemmArgs {
                    w: s.w,
                    x_hi: bf.hi,
                    x_lo: bf.lo,
                    out: s.out,
                    part: self.bufs.part,
                    part_cap: self.bufs.part_cap,
                    m: s.w.n_rows,
                    k: s.w.n_cols,
                    n_tok: n,
                    ldo: s.ldo,
                    epi: INK2PF_BEPI_STORE,
                    sm_count: self.sm_count,
                    ..Ink2PfBgemmArgs::default()
                },
            )?;
        }
        Ok(())
    }

    fn launch_dense_gemv_only(
        &self,
        x: u64,
        gamma: u64,
        k_dim: u32,
        segs: &[DenseSeg],
        n_active: usize,
    ) -> Result<()> {
        let eps = self.weights.config().rms_norm_eps;
        let norm = u32::from(gamma != 0);
        for seg_chunk in segs.chunks(INK2_MAX_SEGS) {
            for b0 in (0..n_active).step_by(INK2_MAX_TOK) {
                let cnt = (n_active - b0).min(INK2_MAX_TOK);
                let x_off = (b0 as u64) * (k_dim as u64) * 4;
                let mut ga = Ink2GemvArgs {
                    n_seg: seg_chunk.len() as u32,
                    n_tok: cnt as u32,
                    x_stride: k_dim,
                    post: INK2_POST_NONE,
                    eps,
                    ..Ink2GemvArgs::default()
                };
                for (i, s) in seg_chunk.iter().enumerate() {
                    ga.seg[i] = Ink2Seg {
                        w: s.w,
                        x: x + x_off,
                        gamma,
                        out: s.out + (b0 as u64) * (s.ldo as u64) * 4,
                        norm,
                        out_stride: s.ldo,
                        ..Ink2Seg::default()
                    };
                }
                k::gemv(&self.stream, &ga)?;
            }
        }
        Ok(())
    }

    /// Runs continuous-batching greedy generation across all `prompts` using up to `max_batch`
    /// concurrent slots.
    pub fn generate_batch_greedy(
        &mut self,
        prompts: &[&[u32]],
        max_tokens: usize,
        eos_token_id: Option<u32>,
        stop_token_ids: &[u32],
        chunk_size: usize,
    ) -> Result<BatchRunStats> {
        if max_tokens == 0 {
            return Err(EngineError::InvalidArgument(
                "generate_batch_greedy requires max_tokens >= 1".to_string(),
            ));
        }
        for (i, p) in prompts.iter().enumerate() {
            if p.is_empty() {
                return Err(EngineError::InvalidArgument(format!(
                    "prompt {i} cannot be empty"
                )));
            }
        }
        if prompts.is_empty() {
            return Ok(BatchRunStats {
                streams: Vec::new(),
                prefill_wall_ms: 0.0,
                decode_wall_ms: 0.0,
                decode_gpu_ms: 0.0,
                total_generated: 0,
                decode_tokens: 0,
                agg_decode_tok_per_sec: 0.0,
            });
        }

        self.clear();
        self.prof_ms.borrow_mut().fill(0.0);
        self.prof_steps.set(0);
        struct ActiveSlot {
            request_index: usize,
            pending_tok: u32,
            generated: Vec<u32>,
            ttft_ms: f64,
            prompt_tokens: usize,
        }

        let mut slot_state: Vec<Option<ActiveSlot>> = (0..self.max_batch).map(|_| None).collect();
        let mut completed: Vec<Option<BatchStreamOutput>> = (0..prompts.len()).map(|_| None).collect();
        let mut next_req = 0usize;
        let t_batch_start = Instant::now();
        let mut prefill_wall_ms = 0.0f64;
        let mut decode_wall_ms = 0.0f64;
        let mut decode_gpu_ms = 0.0f64;
        let mut decode_tokens = 0usize;

        let check_stop = |tok: u32| -> Option<StopReason> {
            if eos_token_id == Some(tok) {
                Some(StopReason::Eos)
            } else if stop_token_ids.contains(&tok) {
                Some(StopReason::Stop)
            } else {
                None
            }
        };

        loop {
            for (slot, entry) in slot_state.iter_mut().enumerate() {
                while entry.is_none() && next_req < prompts.len() {
                    let req_idx = next_req;
                    next_req += 1;
                    let prompt = prompts[req_idx];
                    let t0 = Instant::now();
                    let out = self.prefill_slot(slot, prompt, chunk_size, SamplingMode::Greedy)?;
                    prefill_wall_ms += t0.elapsed().as_secs_f64() * 1000.0;
                    let ttft_ms = t_batch_start.elapsed().as_secs_f64() * 1000.0;

                    let first_tok = out.next_token_id;
                    let stop_hit = check_stop(first_tok);
                    if stop_hit.is_some() || max_tokens == 1 {
                        completed[req_idx] = Some(BatchStreamOutput {
                            request_index: req_idx,
                            slot,
                            prompt_tokens: prompt.len(),
                            generated: vec![first_tok],
                            ttft_ms,
                            finished: true,
                            stop_reason: stop_hit.unwrap_or(StopReason::Length),
                        });
                        self.reset_slot(slot)?;
                    } else {
                        *entry = Some(ActiveSlot {
                            request_index: req_idx,
                            pending_tok: first_tok,
                            generated: vec![first_tok],
                            ttft_ms,
                            prompt_tokens: prompt.len(),
                        });
                    }
                }
            }

            let active: Vec<(usize, u32)> = slot_state
                .iter()
                .enumerate()
                .filter_map(|(slot, s)| s.as_ref().map(|a| (slot, a.pending_tok)))
                .collect();
            if active.is_empty() {
                break;
            }

            let t_dec = Instant::now();
            let step = self.step_batch(&active)?;
            decode_wall_ms += t_dec.elapsed().as_secs_f64() * 1000.0;
            decode_gpu_ms += step.gpu_ms;
            decode_tokens += step.slot_tokens.len();

            for (slot, next_tok) in step.slot_tokens {
                let finish_reason = {
                    let st = slot_state[slot].as_mut().expect("active slot present");
                    st.generated.push(next_tok);
                    st.pending_tok = next_tok;
                    if let Some(sr) = check_stop(next_tok) {
                        Some(sr)
                    } else if st.generated.len() >= max_tokens {
                        Some(StopReason::Length)
                    } else {
                        None
                    }
                };
                if let Some(reason) = finish_reason {
                    let st = slot_state[slot].take().expect("active slot present");
                    completed[st.request_index] = Some(BatchStreamOutput {
                        request_index: st.request_index,
                        slot,
                        prompt_tokens: st.prompt_tokens,
                        generated: st.generated,
                        ttft_ms: st.ttft_ms,
                        finished: true,
                        stop_reason: reason,
                    });
                    self.reset_slot(slot)?;
                }
            }
        }

        let streams: Vec<BatchStreamOutput> = completed
            .into_iter()
            .enumerate()
            .map(|(i, s)| s.unwrap_or_else(|| panic!("missing completed stream {i}")))
            .collect();
        let total_generated = streams.iter().map(|s| s.generated.len()).sum();
        let agg_decode_tok_per_sec = if decode_wall_ms > 0.0 {
            (decode_tokens as f64) / (decode_wall_ms * 1e-3)
        } else {
            0.0
        };

        if self.profile && self.prof_steps.get() > 0 {
            let steps = self.prof_steps.get() as f64;
            let ms = self.prof_ms.borrow();
            let tot: f64 = ms.iter().sum();
            eprintln!("inkling2 batch profile ({:.0} steps, {:.2} ms/step sum):", steps, tot / steps);
            for (i, name) in BATCH_STAGE_NAMES.iter().enumerate() {
                let pct = if tot > 0.0 { 100.0 * ms[i] / tot } else { 0.0 };
                eprintln!("  {:14} {:8.2} ms  ({:5.1}%)", name, ms[i] / steps, pct);
            }
        }

        Ok(BatchRunStats {
            streams,
            prefill_wall_ms,
            decode_wall_ms,
            decode_gpu_ms,
            total_generated,
            decode_tokens,
            agg_decode_tok_per_sec,
        })
    }
}

fn fill_pf_states(col: &mut Ink2PfMixCol, states: &[usize], pool: &[u64]) {
    for (i, &s) in states.iter().enumerate() {
        col.states[i] = pool[s];
    }
    col.n_states = states.len() as u32;
}

fn fill_pf_ptrs(col: &mut Ink2PfMixCol, ptrs: &[u64]) {
    for (i, &ptr) in ptrs.iter().enumerate() {
        col.states[i] = ptr;
    }
    col.n_states = ptrs.len() as u32;
}

fn alloc_batch_bufs(
    dev: &CudaDevice,
    cfg: &Inkling2Config,
    plan: &PfPlan,
    max_batch: usize,
    fp4_terms: usize,
    bf16_split: bool,
    needs_bf_experts: bool,
) -> Result<BatchBufs> {
    let owned = std::cell::RefCell::new(Vec::new());
    let alloc = |bytes: usize, label: &str, zero: bool| -> Result<Arc<CudaBuffer>> {
        let b = if zero {
            dev.alloc_zeroed(bytes + 64, Some(label))?
        } else {
            dev.alloc_uninit(bytes + 64, Some(label))?
        };
        owned.borrow_mut().push(Arc::clone(&b));
        Ok(b)
    };

    let d = cfg.hidden_size;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let ff = cfg.expert_ff_dim;
    let topk = cfg.n_experts_used;
    let pairs = max_batch * topk;
    let rank = cfg.loop_gate_rank.max(1);
    let rank_pad = rank.next_multiple_of(32);

    let st_buf = alloc(std::mem::size_of::<Ink2BatchState>(), "ink2b.state", true)?;
    let f = |rows: usize, floats: usize, label: &str| -> Result<u64> {
        Ok(alloc(rows * floats * 4, label, false)?.dev_ptr())
    };
    let mut pool = Vec::with_capacity(plan.n_pool);
    for _ in 0..plan.n_pool {
        pool.push(f(max_batch, d, "ink2b.stream")?);
    }
    let mixed = [
        f(max_batch, d, "ink2b.mixed")?,
        f(max_batch, d, "ink2b.mixed")?,
        f(max_batch, d, "ink2b.mixed")?,
    ];
    let msg = [
        f(max_batch, d, "ink2b.msg")?,
        f(max_batch, d, "ink2b.msg")?,
        f(max_batch, d, "ink2b.msg")?,
        f(max_batch, d, "ink2b.msg")?,
    ];
    let u_in = [
        f(max_batch, d, "ink2b.u_in")?,
        f(max_batch, d, "ink2b.u_in")?,
        f(max_batch, d, "ink2b.u_in")?,
    ];
    let x_mid = f(max_batch, d, "ink2b.x_mid")?;
    let ffn_mixed = f(max_batch, d, "ink2b.ffn_mixed")?;
    let u_ffn = f(max_batch, d, "ink2b.u_ffn")?;
    let h_final = f(max_batch, d, "ink2b.h_final")?;
    let h_norm = f(max_batch, d, "ink2b.h_norm")?;
    let q_raw = f(max_batch, q_dim, "ink2b.q")?;
    let gate_raw = f(max_batch, q_dim, "ink2b.gate")?;
    let k_raw = f(max_batch, kv_dim, "ink2b.k")?;
    let v_raw = f(max_batch, kv_dim, "ink2b.v")?;
    let r_raw = f(max_batch, cfg.rel_proj_dim(), "ink2b.r")?;
    let sink = f(max_batch, cfg.n_heads, "ink2b.sink")?;
    let k_taps = f(max_batch, cfg.conv_proj_dim().max(1), "ink2b.k_taps")?;
    let v_taps = f(max_batch, cfg.conv_proj_dim().max(1), "ink2b.v_taps")?;
    let attn_out = f(max_batch, q_dim, "ink2b.attn_out")?;
    let attn_part = f(
        max_batch * cfg.n_heads,
        INK2B_MAX_SPLITS * (cfg.head_dim + 2),
        "ink2b.attn_part",
    )?;
    let wo_out = f(max_batch, d, "ink2b.wo_out")?;
    let router_logits = f(max_batch, cfg.n_experts, "ink2b.router")?;
    let sel = alloc(pairs * 4, "ink2b.sel", false)?.dev_ptr();
    let weight = f(max_batch, topk, "ink2b.weight")?;
    let pair_tok = alloc(pairs * 4, "ink2b.pair_tok", false)?.dev_ptr();
    let slot_pos = alloc(pairs * 4, "ink2b.slot_pos", false)?.dev_ptr();
    let plan_buf = alloc(host::moe_plan_bytes(pairs, cfg.n_experts), "ink2b.plan", false)?.dev_ptr();
    let y = f(pairs, d, "ink2b.y")?;
    let lm_n_part = cfg.vocab_size_unpadded.div_ceil(INK2PF_BM) as u32;
    let lm_logits = f(LM_CHUNK, cfg.vocab_size_unpadded, "ink2b.lm_logits")?;
    let lm_part_val = f(max_batch, lm_n_part as usize, "ink2b.lm_pv")?;
    let lm_part_idx = alloc(max_batch * lm_n_part as usize * 4, "ink2b.lm_pi", false)?.dev_ptr();

    let int16 = |rows: usize, k: usize, label: &str| -> Result<Ink2PfAct> {
        Ok(Ink2PfAct {
            q: alloc(rows * k, label, false)?.dev_ptr(),
            q2: alloc(rows * k, label, false)?.dev_ptr(),
            scale: alloc(rows * (k / 32) * 4, label, false)?.dev_ptr(),
            kind: INK2PF_ACT_INT16,
            ..Ink2PfAct::default()
        })
    };
    let act_in = [
        int16(max_batch, d, "ink2b.act_in")?,
        int16(max_batch, d, "ink2b.act_in")?,
        int16(max_batch, d, "ink2b.act_in")?,
    ];
    let act_ao = int16(max_batch, q_dim, "ink2b.act_ao")?;
    let act_mid = int16(pairs, ff, "ink2b.act_mid")?;

    let bf = |rows: usize, k: usize, label: &str, zero: bool| -> Result<BfPair> {
        Ok(BfPair {
            hi: alloc(rows * k * 2, label, zero)?.dev_ptr(),
            lo: if bf16_split {
                alloc(rows * k * 2, label, zero)?.dev_ptr()
            } else {
                0
            },
        })
    };
    let bf_in = [
        bf(max_batch, d, "ink2b.bf_in", false)?,
        bf(max_batch, d, "ink2b.bf_in", false)?,
        bf(max_batch, d, "ink2b.bf_in", false)?,
    ];
    let bf_ao = bf(max_batch, q_dim, "ink2b.bf_ao", false)?;
    let bf_ffn = bf(max_batch, d, "ink2b.bf_ffn", false)?;
    let bf_mid = if needs_bf_experts {
        bf(pairs, ff, "ink2b.bf_mid", false)?
    } else {
        BfPair::default()
    };
    let (bf_ctrl, bf_g, ctrl_g) = if cfg.has_loop() {
        (
            bf(3 * max_batch, 2 * d, "ink2b.bf_ctrl", false)?,
            bf(3 * max_batch, rank_pad, "ink2b.bf_g", true)?,
            [
                f(max_batch.min(INK2_MAX_TOK), rank, "ink2b.ctrl_g")?,
                f(max_batch.min(INK2_MAX_TOK), rank, "ink2b.ctrl_g")?,
                f(max_batch.min(INK2_MAX_TOK), rank, "ink2b.ctrl_g")?,
            ],
        )
    } else {
        (BfPair::default(), BfPair::default(), [0; 3])
    };

    let fp4 = |rows: usize, k: usize, per_row_g: bool, label: &str| -> Result<Ink2PfAct> {
        let mut a = Ink2PfAct {
            kind: if fp4_terms == 2 {
                INK2PF_ACT_FP4X2
            } else {
                INK2PF_ACT_FP4
            },
            q: alloc(rows * k / 2, label, false)?.dev_ptr(),
            scale: alloc(rows * k / 16, label, false)?.dev_ptr(),
            ..Ink2PfAct::default()
        };
        if fp4_terms == 2 {
            a.q2 = alloc(rows * k / 2, label, false)?.dev_ptr();
            a.scale2 = alloc(rows * k / 16, label, false)?.dev_ptr();
        }
        if per_row_g {
            a.gscale = alloc(rows * 4, label, false)?.dev_ptr();
        }
        Ok(a)
    };
    let (fp4_in, fp4_ao, fp4_ffn, fp4_mid) = if fp4_terms > 0 {
        (
            [
                fp4(max_batch, d, true, "ink2b.fp4_in")?,
                fp4(max_batch, d, true, "ink2b.fp4_in")?,
                fp4(max_batch, d, true, "ink2b.fp4_in")?,
            ],
            fp4(max_batch, q_dim, true, "ink2b.fp4_ao")?,
            fp4(max_batch, d, true, "ink2b.fp4_ffn")?,
            fp4(pairs, ff, false, "ink2b.fp4_mid")?,
        )
    } else {
        (
            [Ink2PfAct::default(); 3],
            Ink2PfAct::default(),
            Ink2PfAct::default(),
            Ink2PfAct::default(),
        )
    };
    let part = alloc(SPLITK_PART_BYTES, "ink2b.splitk", false)?.dev_ptr();

    Ok(BatchBufs {
        st_buf,
        pool,
        mixed,
        msg,
        u_in,
        x_mid,
        ffn_mixed,
        u_ffn,
        h_final,
        h_norm,
        q_raw,
        gate_raw,
        k_raw,
        v_raw,
        r_raw,
        sink,
        k_taps,
        v_taps,
        attn_out,
        attn_part,
        wo_out,
        router_logits,
        sel,
        weight,
        pair_tok,
        slot_pos,
        plan: plan_buf,
        y,
        lm_logits,
        lm_part_val,
        lm_part_idx,
        lm_n_part,
        act_in,
        fp4_in,
        bf_in,
        act_ao,
        fp4_ao,
        bf_ao,
        bf_ffn,
        act_mid,
        bf_mid,
        fp4_ffn,
        fp4_mid,
        bf_ctrl,
        bf_g,
        ctrl_g,
        rank_pad: rank_pad as u32,
        part,
        part_cap: (SPLITK_PART_BYTES / 4) as u64,
        _owned: owned.into_inner(),
    })
}
