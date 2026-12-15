//! Fast prefill for Inkling 2: a whole prompt chunk per kernel launch.
//!
//! The exact window path in `inkling2.rs` runs 16 tokens per step with GEMV kernels. This path
//! runs up to `chunk` tokens per step with the tensor-core GEMMs of `inkling2_prefill.cu`. It
//! reads the same device weight buffers and writes the same state: f16 K and V rows at
//! `position % kv_cap` and the raw short-conv inputs of the last positions in the history ring.
//! Decode continues from that state.
//!
//! Every prompt token runs here, the last one included. The engine then runs the output mix and
//! the LM head on the last token's row (`final_views`), so no token takes the exact path.
//!
//! Per layer visit:
//! * residual mix (one launch for all columns, loop passes add the four message columns)
//! * loop controllers on BF16 tensor cores: prep of `[rms(cur); rms(msg)]` as two bf16 planes,
//!   the down projection with a bf16 hi and lo epilogue, then gain and forget in one dual GEMM
//!   whose epilogue applies the controller
//! * norm and activation encoding once per distinct attention input, then every Q, K and V side
//!   matrix that shares the input in one multi-segment GEMM (all eight on sliding visits
//!   without messages)
//! * attention (`inkling2_prefill_attn.cu` or the fallback kernel), output GEMM with conv and
//!   residual
//! * FFN mix, controller, norm with every encoding the router and experts need, router on BF16
//!   tensor cores, top k and the expert plan on the device
//! * expert gate/up GEMM with SiTU and the down activation encoding in its epilogue, expert down
//!   GEMM, combine, conv and residual
//!
//! Results differ from the exact path in low bits. With the default `int` tier, activations
//! entering a quantized matmul are rounded to 16 bits per 32-element block, and sums run in a
//! different order. The `nvfp4` tiers round expert activations much more coarsely (see
//! `loopy_cuda::inkling2_prefill_host`).
//!
//! Switches:
//!   `LOOPY_INKLING2_FAST_PREFILL=0`      always use the exact path
//!   `LOOPY_INKLING2_PREFILL_CHUNK=n`     tokens per step (default: 2048, or less when free
//!                                        memory at engine creation is short)
//!   `LOOPY_INKLING2_PREFILL_FP4=tier`    NVFP4 expert activations: `int` (default), `nvfp4` or
//!                                        `nvfp4x2`. The FP4 tiers need an sm_120a build and
//!                                        fall back to `int` elsewhere.
//!   LOOPY_INKLING2_PREFILL_FA_SPLIT      use hi/lo query and relative-bias planes in flash
//!                                        attention (default on for int, off for FP4 tiers)
//!   `LOOPY_INKLING2_FP4_SF_SWAP=1`       swap the two lanes that feed the FP4 MMA weight scales
//!                                        (a switch for the first box run, see the .cu)
//!   `LOOPY_INKLING2_PREFILL_PROFILE=1`   sync after every stage and keep per-stage times

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::time::Instant;

use loopy_core::{Inkling2Config, INKLING2_CTRL_FFN};
use loopy_cuda::inkling2::Ink2Mat;
use loopy_cuda::inkling2_attn::{
    self as ka, Ink2PfFaArgs, INK2PF_FA_GQA3, INK2PF_FA_SINGLE_F16,
};
use loopy_cuda::inkling2_prefill::{
    self as pf, Ink2PfAct, Ink2PfAttnArgs, Ink2PfBgemmArgs, Ink2PfCombineArgs, Ink2PfCombineConvArgs,
    Ink2PfConvArgs, Ink2PfCtrlBatchArgs, Ink2PfEmbedArgs, Ink2PfHistArgs, Ink2PfMixArgs,
    Ink2PfMixCol, Ink2PfMmArgs, Ink2PfPrepArgs, Ink2PfRouteArgs, Ink2PfSeg,
    INK2PF_ACT_BF16, INK2PF_ACT_BF16_SPLIT, INK2PF_ACT_FP4, INK2PF_ACT_FP4X2, INK2PF_ACT_INT16,
    INK2PF_ACT_INT8, INK2PF_BEPI_CTRL, INK2PF_BEPI_SPLIT, INK2PF_BEPI_STORE, INK2PF_EPI_SITU,
    INK2PF_EPI_STORE, INK2PF_FMT_BF16,
    INK2PF_FMT_F32, INK2PF_FMT_NVFP4, INK2PF_FMT_Q8_0, INK2PF_MAX_CONV, INK2PF_MAX_EXPERTS,
    INK2PF_MAX_GQA, INK2PF_MAX_SEGS, INK2PF_MAX_STATES, INK2PF_MAX_TOPK, INK2PF_MM_BN128,
    INK2PF_MM_BN64, INK2PF_MM_CURSOR1, INK2PF_MM_PERSIST, INK2PF_PREP_BF16, INK2PF_PREP_FP4,
    INK2PF_PREP_INT16,
    INK2PF_PREP_INT8, INK2PF_SITU_ROWS,
};
use loopy_cuda::inkling2_prefill_host::{self as host, Fp4Tier, PfDims};
use loopy_cuda::{CudaBuffer, CudaDevice, CudaGraphExec, CudaStream, GraphCapture};

use crate::cuda::inkling2_weights::{Inkling2LoopWeights, Inkling2Weights};
use crate::error::{EngineError, Result};

/// Prompts up to this length use the exact path. Longer ones run every token here.
pub const INKLING2_FAST_PREFILL_MIN_TOKENS: usize = 16;
const MAX_CHUNK: usize = 8192;
/// Context the decode reserve assumes when `LOOPY_INKLING2_CTX` is not set. Same default as
/// the engine.
const DEFAULT_MAX_CONTEXT: usize = 32768;
/// RMS norm epsilon of the controller inputs, `MIX_EPS` in the CPU reference.
const CTRL_EPS: f32 = 1e-6;

const STAGE_NAMES: [&str; 11] = [
    "embed",
    "mix",
    "ctrl",
    "prep",
    "qkv gemm",
    "attention",
    "attn out",
    "router",
    "gate/up+situ",
    "down gemm",
    "combine+conv",
];
const S_EMBED: usize = 0;
const S_MIX: usize = 1;
const S_CTRL: usize = 2;
const S_PREP: usize = 3;
const S_QKV: usize = 4;
const S_ATTN: usize = 5;
const S_ATTN_OUT: usize = 6;
const S_ROUTER: usize = 7;
const S_GATE_UP: usize = 8;
const S_DOWN: usize = 9;
const S_TAIL: usize = 10;

/// Device state of one cache slot, as the decode engine owns it.
#[derive(Clone, Copy, Debug)]
pub struct Inkling2PrefillSlot {
    /// f16 `[kv_cap][kv_dim]`, row = position % kv_cap.
    pub kv_k: u64,
    pub kv_v: u64,
    /// f32 `[hist_rows][conv_channels]`, row = position % hist_rows.
    pub hist: u64,
    pub kv_cap: usize,
    pub is_swa: bool,
}

/// Data flow of one layer visit. Stream and block entries index the residual buffer pool.
pub(crate) struct PfVisit {
    pub(crate) phys: usize,
    pub(crate) slot: usize,
    pub(crate) has_messages: bool,
    pub(crate) starts_block: bool,
    pub(crate) x_in: usize,
    pub(crate) x_out: usize,
    /// Normalized blocks the attention mix sees, newest first.
    pub(crate) attn_states: Vec<usize>,
    /// Block this visit fills with its normalized input.
    pub(crate) push: Option<usize>,
    /// Blocks the FFN mix sees (includes `push`), newest first.
    pub(crate) ffn_states: Vec<usize>,
    /// Blocks of the pass before, newest first, for the loop messages.
    pub(crate) bank: Vec<usize>,
    /// Output of the pass before.
    pub(crate) bank_out: usize,
}

pub(crate) struct PfPlan {
    pub(crate) visits: Vec<PfVisit>,
    /// Residual buffers the pool needs.
    pub(crate) n_pool: usize,
    /// Pool entry the embedding writes.
    pub(crate) x0: usize,
    /// Blocks the output mix reads, newest first, and the final residual stream. The pool keeps
    /// them until the end of the chunk.
    pub(crate) final_states: Vec<usize>,
    pub(crate) final_x: usize,
}

/// bf16 hi and lo planes of one activation, `x = hi + lo`.
#[derive(Clone, Copy, Debug, Default)]
struct BfPair {
    hi: u64,
    lo: u64,
}

struct PfBufs {
    cap: usize,
    /// FP4 terms and BF16 split setting the buffers were sized for.
    fp4_terms: usize,
    bf16_split: bool,
    tokens: Arc<CudaBuffer>,
    pool: Vec<u64>,
    mixed: [u64; 3],
    msg: [u64; 4],
    u_in: [u64; 3],
    x_mid: u64,
    ffn_mixed: u64,
    u_ffn: u64,
    /// INT16 encodings of up to three distinct attention inputs. Entry 0 also holds the FFN
    /// input, whose prep runs after the attention GEMMs.
    act_in: [Ink2PfAct; 3],
    /// bf16 planes of the attention inputs, only when a dense attention matrix is F32 or BF16.
    bf_in: [BfPair; 3],
    act_ao: Ink2PfAct,
    bf_ao: BfPair,
    bf_ffn: BfPair,
    /// FP4 encodings of dense attention inputs and `wo` input (per-row global scale), FP4 tiers only.
    fp4_in: [Ink2PfAct; 3],
    fp4_ao: Ink2PfAct,
    /// FP4 encoding of the FFN input (per-row global scale), FP4 tiers only.
    fp4_ffn: Ink2PfAct,
    /// Down GEMM input in pair order: INT16, and FP4 or BF16 when the experts use those formats.
    act_mid: Ink2PfAct,
    bf_mid: BfPair,
    fp4_mid: Ink2PfAct,
    /// Controller input `[rms(cur); rms(msg)]` and bottleneck, bf16 pairs. The bottleneck rows
    /// have `rank_pad` columns, zero past `rank`.
    bf_ctrl: BfPair,
    bf_g: BfPair,
    rank_pad: u32,
    q_raw: u64,
    gate_raw: u64,
    k_raw: u64,
    v_raw: u64,
    r_raw: u64,
    sink: u64,
    k_taps: u64,
    v_taps: u64,
    kc: u64,
    vc: u64,
    attn_out: u64,
    wo_out: u64,
    router_logits: u64,
    sel: u64,
    weight: u64,
    plan: u64,
    pair_tok: u64,
    slot_pos: u64,
    y: u64,
    moe_out: u64,
    /// Split-K partials, `part_cap` floats.
    part: u64,
    part_cap: u64,
    bytes: usize,
    _owned: Vec<Arc<CudaBuffer>>,
}

#[derive(Default)]
struct PfProfile {
    enabled: bool,
    ms: [f64; STAGE_NAMES.len()],
    count: [u64; STAGE_NAMES.len()],
}

fn env_override(name: &str) -> Option<bool> {
    let v = std::env::var(name).ok()?;
    (!v.trim().is_empty()).then(|| v.trim() != "0")
}

fn env_flag(name: &str, default: bool) -> bool {
    env_override(name).unwrap_or(default)
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok().and_then(|v| v.trim().parse::<usize>().ok())
}

/// Runs one stage. With the profile on it also waits for the stage and books its time.
fn stage(
    prof: &mut PfProfile,
    stream: &CudaStream,
    kind: usize,
    f: impl FnOnce() -> loopy_cuda::Result<()>,
) -> Result<()> {
    if !prof.enabled {
        f()?;
        return Ok(());
    }
    let t0 = Instant::now();
    f()?;
    stream.synchronize()?;
    prof.ms[kind] += t0.elapsed().as_secs_f64() * 1000.0;
    prof.count[kind] += 1;
    Ok(())
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let man = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            // Subnormal: shift the mantissa up until its top bit reaches bit 10.
            let shift = man.leading_zeros() - 21;
            let man = (man << shift) & 0x3FF;
            sign | ((113 - shift) << 23) | (man << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (man << 13)
    } else {
        sign | ((exp + 112) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

/// True for the weight formats the BF16 tensor-core GEMM reads.
fn is_bf_mat(m: &Ink2Mat) -> bool {
    m.fmt == INK2PF_FMT_F32 || m.fmt == INK2PF_FMT_BF16
}

fn bf_act(p: BfPair) -> Ink2PfAct {
    Ink2PfAct {
        q: p.hi,
        q2: p.lo,
        kind: if p.lo != 0 { INK2PF_ACT_BF16_SPLIT } else { INK2PF_ACT_BF16 },
        ..Ink2PfAct::default()
    }
}

/// Walks the visit schedule the way the decode engine does and assigns every residual stream
/// and block a pool buffer. A buffer returns to the pool after the last visit that reads it.
/// The blocks and the stream the output mix reads stay allocated to the end.
pub(crate) fn build_plan(cfg: &Inkling2Config) -> Result<PfPlan> {
    struct Sym {
        x_in: usize,
        x_out: usize,
        attn_states: Vec<usize>,
        push: Option<usize>,
        ffn_states: Vec<usize>,
        bank: Vec<usize>,
        bank_out: Option<usize>,
    }
    let schedule = cfg.visit_schedule();
    let mut n_ids = 0usize;
    let mut new_id = || {
        n_ids += 1;
        n_ids - 1
    };
    let x0 = new_id();
    let mut blocks: Vec<usize> = Vec::new();
    let mut prelude_x = x0;
    let mut prelude_len = 0usize;
    let mut bank: Vec<usize> = Vec::new();
    let mut bank_out: Option<usize> = None;
    let mut cur_x = x0;
    let mut syms = Vec::with_capacity(schedule.len());
    let newest_first = |b: &[usize]| -> Vec<usize> { b.iter().rev().copied().collect() };
    for v in &schedule {
        if cfg.has_loop() && v.phys == cfg.loop_start && v.pass == 0 {
            prelude_x = cur_x;
            prelude_len = blocks.len();
        }
        if v.resets_to_prelude {
            bank = blocks[(prelude_len + 1).min(blocks.len())..].to_vec();
            bank_out = Some(cur_x);
            cur_x = prelude_x;
            blocks.truncate(prelude_len);
        }
        let attn_states = newest_first(&blocks);
        let push = if v.starts_block {
            let b = new_id();
            blocks.push(b);
            Some(b)
        } else {
            None
        };
        let ffn_states = newest_first(&blocks);
        if ffn_states.len() > INK2PF_MAX_STATES || bank.len() > INK2PF_MAX_STATES {
            return Err(EngineError::Unsupported(format!(
                "inkling2 fast prefill: more than {INK2PF_MAX_STATES} residual blocks at visit {}",
                v.visit
            )));
        }
        if v.has_messages && bank_out.is_none() {
            return Err(EngineError::InvalidConfig(format!(
                "inkling2 fast prefill: visit {} has messages before any loop pass finished",
                v.visit
            )));
        }
        let x_out = new_id();
        syms.push(Sym {
            x_in: cur_x,
            x_out,
            attn_states,
            push,
            ffn_states,
            bank: if v.has_messages { newest_first(&bank) } else { Vec::new() },
            bank_out: if v.has_messages { bank_out } else { None },
        });
        cur_x = x_out;
    }
    let final_ids = newest_first(&blocks);
    let final_x_id = cur_x;

    let refs = |s: &Sym| -> Vec<usize> {
        let mut r = vec![s.x_in, s.x_out];
        r.extend(&s.attn_states);
        r.extend(s.push);
        r.extend(&s.ffn_states);
        r.extend(&s.bank);
        r.extend(s.bank_out);
        r.sort_unstable();
        r.dedup();
        r
    };
    let mut last_use = vec![0usize; n_ids];
    for (i, s) in syms.iter().enumerate() {
        for id in refs(s) {
            last_use[id] = i;
        }
    }
    for &id in final_ids.iter().chain(std::iter::once(&final_x_id)) {
        last_use[id] = usize::MAX;
    }

    let mut phys = vec![usize::MAX; n_ids];
    let mut free: Vec<usize> = Vec::new();
    let mut n_pool = 0usize;
    let mut take = |free: &mut Vec<usize>| {
        free.pop().unwrap_or_else(|| {
            n_pool += 1;
            n_pool - 1
        })
    };
    phys[x0] = take(&mut free);
    let mut visits = Vec::with_capacity(syms.len());
    for (i, (s, v)) in syms.iter().zip(&schedule).enumerate() {
        // Buffers this visit writes come from the pool before anything it reads goes back, so
        // an output never shares a buffer with an input of the same visit.
        if let Some(p) = s.push {
            phys[p] = take(&mut free);
        }
        phys[s.x_out] = take(&mut free);
        let map = |ids: &[usize]| -> Vec<usize> { ids.iter().map(|&id| phys[id]).collect() };
        visits.push(PfVisit {
            phys: v.phys,
            slot: v.slot,
            has_messages: v.has_messages,
            starts_block: v.starts_block,
            x_in: phys[s.x_in],
            x_out: phys[s.x_out],
            attn_states: map(&s.attn_states),
            push: s.push.map(|p| phys[p]),
            ffn_states: map(&s.ffn_states),
            bank: map(&s.bank),
            bank_out: s.bank_out.map_or(0, |b| phys[b]),
        });
        for id in refs(s) {
            if last_use[id] == i {
                free.push(phys[id]);
            }
        }
    }
    Ok(PfPlan {
        visits,
        n_pool,
        x0: phys[x0],
        final_states: final_ids.iter().map(|&id| phys[id]).collect(),
        final_x: phys[final_x_id],
    })
}

/// Checks every limit of the kernels in `inkling2_prefill.cu`. An error here means the exact
/// path must run instead. Nothing has been launched yet when this returns.
fn check_supported(weights: &Inkling2Weights) -> Result<()> {
    let cfg = weights.config();
    let no = |msg: String| Err(EngineError::Unsupported(format!("inkling2 fast prefill: {msg}")));
    let d = cfg.hidden_size;
    if !d.is_multiple_of(32) || !cfg.q_dim().is_multiple_of(32) || !cfg.expert_ff_dim.is_multiple_of(32) {
        return no(format!(
            "hidden {d}, query width {} and expert width {} must be multiples of 32",
            cfg.q_dim(),
            cfg.expert_ff_dim
        ));
    }
    // The prep kernel keeps one row in shared memory: the controller input is 2 d floats.
    if 2 * d + 8 > 12 * 1024 || cfg.q_dim() + 8 > 12 * 1024 {
        return no(format!("hidden {d} or query width {} too wide for the prep kernel", cfg.q_dim()));
    }
    if !cfg.kv_dim().is_multiple_of(8) || cfg.head_dim > 256 {
        return no(format!("KV width {} or head dim {} out of range", cfg.kv_dim(), cfg.head_dim));
    }
    if cfg.n_kv_heads == 0
        || !cfg.n_heads.is_multiple_of(cfg.n_kv_heads)
        || cfg.gqa_group() > INK2PF_MAX_GQA
    {
        return no(format!("{} query heads per KV head", cfg.gqa_group()));
    }
    if cfg.rel_dim == 0 || cfg.rel_dim > 32 {
        return no(format!("relative width {}", cfg.rel_dim));
    }
    if cfg.conv_kernel == 0 || cfg.conv_kernel > INK2PF_MAX_CONV {
        return no(format!("conv kernel {}", cfg.conv_kernel));
    }
    if cfg.n_experts > INK2PF_MAX_EXPERTS
        || cfg.n_experts_used > INK2PF_MAX_TOPK
        || cfg.n_experts_used == 0
        || cfg.n_experts_used > cfg.n_experts
    {
        return no(format!("{} experts with top {}", cfg.n_experts, cfg.n_experts_used));
    }
    if cfg.has_loop() && (cfg.loop_gate_rank == 0 || cfg.loop_gate_rank > 2048 || !d.is_multiple_of(8)) {
        return no(format!("controller rank {}", cfg.loop_gate_rank));
    }
    if cfg.situ_beta == 0.0 {
        return no("situ_beta is zero".into());
    }
    let embd = weights.token_embd;
    if embd.fmt != INK2PF_FMT_Q8_0 && embd.fmt != INK2PF_FMT_BF16 && embd.fmt != INK2PF_FMT_F32 {
        return no(format!("token embedding format {}", embd.fmt));
    }
    let rank = cfg.loop_gate_rank as u32;
    let d32 = d as u32;
    for (il, lw) in weights.layers.iter().enumerate() {
        let mut dense: Vec<(&str, Ink2Mat)> = vec![
            ("attn_q", lw.wq),
            ("attn_k", lw.wk),
            ("attn_v", lw.wv),
            ("attn_out", lw.wo),
            ("attn_gate", lw.gate),
            ("attn_sink", lw.sink),
            ("attn_rel", lw.rel),
            ("ffn_gate_inp", lw.router),
        ];
        if let Some(m) = lw.k_conv_proj {
            dense.push(("attn_k_conv_proj", m));
        }
        if let Some(m) = lw.v_conv_proj {
            dense.push(("attn_v_conv_proj", m));
        }
        for (name, m) in dense {
            if !pf::gemm_supported(m.fmt, m.n_cols, false) {
                return no(format!("layer {il} {name}: format {} with {} columns", m.fmt, m.n_cols));
            }
        }
        for (name, m) in [("ffn_gate_up_exps", lw.gate_up), ("ffn_down_exps", lw.down)] {
            if (m.fmt != INK2PF_FMT_Q8_0 && m.fmt != INK2PF_FMT_NVFP4 && m.fmt != INK2PF_FMT_BF16)
                || !pf::gemm_supported(m.fmt, m.n_cols, true)
            {
                return no(format!("layer {il} {name}: format {} with {} columns", m.fmt, m.n_cols));
            }
        }
        if lw.gate_up.n_rows as usize != cfg.n_experts * 2 * cfg.expert_ff_dim
            || lw.down.n_rows as usize != cfg.n_experts * d
        {
            return no(format!("layer {il}: unexpected expert stack shape"));
        }
        if !(2 * cfg.expert_ff_dim).is_multiple_of(2 * INK2PF_SITU_ROWS) {
            return no(format!("expert width {} is not a multiple of {INK2PF_SITU_ROWS}", cfg.expert_ff_dim));
        }
        if let Some(lp) = lw.loop_w {
            for j in 0..lp.down.len() {
                let (dn, g, f) = (lp.down[j], lp.gain_t[j], lp.forget_t[j]);
                let shapes_ok = dn.n_rows == rank
                    && dn.n_cols == 2 * d32
                    && g.n_rows == rank
                    && g.n_cols == d32
                    && f.n_rows == rank
                    && f.n_cols == d32
                    && g.fmt == f.fmt;
                if !shapes_ok || !is_bf_mat(&dn) || !is_bf_mat(&g) {
                    return no(format!("layer {il} controller {j}: unexpected format or shape"));
                }
            }
        }
    }
    Ok(())
}

/// What the scratch buffers must hold beyond the default set, found from the weights.
#[derive(Clone, Copy, Debug, Default)]
struct PfNeeds {
    bf_attn_in: bool,
    bf_ao: bool,
    bf_experts: bool,
    nvfp4_experts: bool,
    nvfp4_in: bool,
    nvfp4_ao: bool,
}

fn needs_of(weights: &Inkling2Weights) -> PfNeeds {
    let mut n = PfNeeds::default();
    for lw in &weights.layers {
        let mut attn = vec![lw.wq, lw.wk, lw.wv, lw.gate, lw.sink, lw.rel];
        attn.extend(lw.k_conv_proj);
        attn.extend(lw.v_conv_proj);
        n.bf_attn_in |= attn.iter().any(is_bf_mat);
        n.bf_ao |= is_bf_mat(&lw.wo);
        n.bf_experts |= lw.gate_up.fmt == INK2PF_FMT_BF16 || lw.down.fmt == INK2PF_FMT_BF16;
        n.nvfp4_experts |= lw.gate_up.fmt == INK2PF_FMT_NVFP4 || lw.down.fmt == INK2PF_FMT_NVFP4;
        n.nvfp4_in |= attn.iter().any(|m| m.fmt == INK2PF_FMT_NVFP4);
        n.nvfp4_ao |= lw.wo.fmt == INK2PF_FMT_NVFP4;
    }
    n
}

fn dims_of(cfg: &Inkling2Config, n_pool: usize, needs: PfNeeds) -> PfDims {
    PfDims {
        d: cfg.hidden_size,
        q_dim: cfg.q_dim(),
        kv_dim: cfg.kv_dim(),
        ff: cfg.expert_ff_dim,
        topk: cfg.n_experts_used,
        n_exp: cfg.n_experts,
        rank: cfg.loop_gate_rank.next_multiple_of(32),
        rel_proj: cfg.rel_proj_dim(),
        conv_proj: cfg.conv_proj_dim(),
        n_heads: cfg.n_heads,
        n_pool,
        bf16_attn_inputs: if needs.bf_attn_in { 3 } else { 0 },
        bf16_experts: needs.bf_experts,
    }
}

fn alloc_bufs(
    device: &CudaDevice,
    cfg: &Inkling2Config,
    needs: PfNeeds,
    n_pool: usize,
    cap: usize,
    fp4_terms: usize,
    bf16_split: bool,
) -> Result<PfBufs> {
    let mut owned: Vec<Arc<CudaBuffer>> = Vec::new();
    let mut bytes_total = 0usize;
    // 64 spare bytes per buffer, the same margin the decode engine keeps.
    let mut alloc = |bytes: usize, label: &str, zeroed: bool| -> Result<Arc<CudaBuffer>> {
        let buf = if zeroed {
            device.alloc_zeroed(bytes + host::ALLOC_MARGIN, Some(label))?
        } else {
            device.alloc_uninit(bytes + host::ALLOC_MARGIN, Some(label))?
        };
        bytes_total += bytes + host::ALLOC_MARGIN;
        owned.push(Arc::clone(&buf));
        Ok(buf)
    };
    let d = cfg.hidden_size;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let ff = cfg.expert_ff_dim;
    let topk = cfg.n_experts_used;
    let pairs = cap * topk;
    let rank_pad = cfg.loop_gate_rank.max(1).next_multiple_of(32);

    let tokens = alloc(cap * 4, "ink2pf.tokens", false)?;
    let mut f = |rows: usize, floats: usize, label: &str| -> Result<u64> {
        Ok(alloc(rows * floats * 4, label, false)?.dev_ptr())
    };
    let mut pool = Vec::with_capacity(n_pool);
    for _ in 0..n_pool {
        pool.push(f(cap, d, "ink2pf.stream")?);
    }
    let mut mixed = [0u64; 3];
    let mut u_in = [0u64; 3];
    for c in 0..3 {
        mixed[c] = f(cap, d, "ink2pf.mixed")?;
        u_in[c] = f(cap, d, "ink2pf.u_in")?;
    }
    let mut msg = [0u64; 4];
    for m in msg.iter_mut() {
        *m = f(cap, d, "ink2pf.msg")?;
    }
    let x_mid = f(cap, d, "ink2pf.x_mid")?;
    let ffn_mixed = f(cap, d, "ink2pf.ffn_mixed")?;
    let u_ffn = f(cap, d, "ink2pf.u_ffn")?;
    let q_raw = f(cap, q_dim, "ink2pf.q")?;
    let gate_raw = f(cap, q_dim, "ink2pf.gate")?;
    let k_raw = f(cap, kv_dim, "ink2pf.k")?;
    let v_raw = f(cap, kv_dim, "ink2pf.v")?;
    let r_raw = f(cap, cfg.rel_proj_dim(), "ink2pf.r")?;
    let sink = f(cap, cfg.n_heads, "ink2pf.sink")?;
    let k_taps = f(cap, cfg.conv_proj_dim().max(1), "ink2pf.k_taps")?;
    let v_taps = f(cap, cfg.conv_proj_dim().max(1), "ink2pf.v_taps")?;
    let attn_out = f(cap, q_dim, "ink2pf.attn_out")?;
    let wo_out = f(cap, d, "ink2pf.wo_out")?;
    let router_logits = f(cap, cfg.n_experts, "ink2pf.router")?;
    let weight = f(cap, topk, "ink2pf.weight")?;
    let y = f(pairs, d, "ink2pf.y")?;
    let moe_out = f(cap, d, "ink2pf.moe_out")?;

    let kc = alloc(cap * kv_dim * 2, "ink2pf.kc", false)?.dev_ptr();
    let vc = alloc(cap * kv_dim * 2, "ink2pf.vc", false)?.dev_ptr();
    let sel = alloc(pairs * 4, "ink2pf.sel", false)?.dev_ptr();
    let pair_tok = alloc(pairs * 4, "ink2pf.pair_tok", false)?.dev_ptr();
    let slot_pos = alloc(pairs * 4, "ink2pf.slot_pos", false)?.dev_ptr();
    let plan = alloc(host::moe_plan_bytes(pairs, cfg.n_experts), "ink2pf.plan", false)?.dev_ptr();

    let mut int16 = |rows: usize, k: usize, label: &str| -> Result<Ink2PfAct> {
        Ok(Ink2PfAct {
            q: alloc(rows * k, label, false)?.dev_ptr(),
            q2: alloc(rows * k, label, false)?.dev_ptr(),
            scale: alloc(rows * (k / 32) * 4, label, false)?.dev_ptr(),
            kind: INK2PF_ACT_INT16,
            ..Ink2PfAct::default()
        })
    };
    let act_in = [
        int16(cap, d, "ink2pf.act_in")?,
        int16(cap, d, "ink2pf.act_in")?,
        int16(cap, d, "ink2pf.act_in")?,
    ];
    let act_ao = int16(cap, q_dim, "ink2pf.act_ao")?;
    let act_mid = int16(pairs, ff, "ink2pf.act_mid")?;

    let mut bf = |rows: usize, k: usize, label: &str, zeroed: bool| -> Result<BfPair> {
        Ok(BfPair {
            hi: alloc(rows * k * 2, label, zeroed)?.dev_ptr(),
            lo: if bf16_split { alloc(rows * k * 2, label, zeroed)?.dev_ptr() } else { 0 },
        })
    };
    let mut bf_in = [BfPair::default(); 3];
    if needs.bf_attn_in {
        for p in bf_in.iter_mut() {
            *p = bf(cap, d, "ink2pf.bf_attn", false)?;
        }
    }
    let bf_ao = if needs.bf_ao { bf(cap, q_dim, "ink2pf.bf_ao", false)? } else { BfPair::default() };
    let bf_ffn = bf(cap, d, "ink2pf.bf_ffn", false)?;
    let bf_mid = if needs.bf_experts { bf(pairs, ff, "ink2pf.bf_mid", false)? } else { BfPair::default() };
    let (bf_ctrl, bf_g) = if cfg.has_loop() {
        // Space for up to 3 batched controllers; bottleneck columns past the rank stay zero.
        (bf(3 * cap, 2 * d, "ink2pf.bf_ctrl", false)?, bf(3 * cap, rank_pad, "ink2pf.bf_g", true)?)
    } else {
        (BfPair::default(), BfPair::default())
    };

    let mut fp4 = |rows: usize, k: usize, per_row_g: bool, label: &str| -> Result<Ink2PfAct> {
        let mut a = Ink2PfAct {
            kind: if fp4_terms == 2 { INK2PF_ACT_FP4X2 } else { INK2PF_ACT_FP4 },
            ..Ink2PfAct::default()
        };
        a.q = alloc(rows * k / 2, label, false)?.dev_ptr();
        a.scale = alloc(rows * k / 16, label, false)?.dev_ptr();
        if fp4_terms == 2 {
            a.q2 = alloc(rows * k / 2, label, false)?.dev_ptr();
            a.scale2 = alloc(rows * k / 16, label, false)?.dev_ptr();
        }
        if per_row_g {
            a.gscale = alloc(rows * 4, label, false)?.dev_ptr();
        }
        Ok(a)
    };
    let (fp4_ffn, fp4_mid) = if fp4_terms > 0 && needs.nvfp4_experts {
        (fp4(cap, d, true, "ink2pf.fp4_ffn")?, fp4(pairs, ff, false, "ink2pf.fp4_mid")?)
    } else {
        (Ink2PfAct::default(), Ink2PfAct::default())
    };
    let fp4_in = if fp4_terms > 0 && needs.nvfp4_in {
        [
            fp4(cap, d, true, "ink2pf.fp4_in")?,
            fp4(cap, d, true, "ink2pf.fp4_in")?,
            fp4(cap, d, true, "ink2pf.fp4_in")?,
        ]
    } else {
        [Ink2PfAct::default(); 3]
    };
    let fp4_ao = if fp4_terms > 0 && needs.nvfp4_ao {
        fp4(cap, q_dim, true, "ink2pf.fp4_ao")?
    } else {
        Ink2PfAct::default()
    };
    let part = alloc(host::SPLITK_PART_BYTES, "ink2pf.splitk", false)?.dev_ptr();

    Ok(PfBufs {
        cap,
        fp4_terms,
        bf16_split,
        tokens,
        pool,
        mixed,
        msg,
        u_in,
        x_mid,
        ffn_mixed,
        u_ffn,
        act_in,
        bf_in,
        act_ao,
        bf_ao,
        bf_ffn,
        fp4_in,
        fp4_ao,
        fp4_ffn,
        act_mid,
        bf_mid,
        fp4_mid,
        bf_ctrl,
        bf_g,
        rank_pad: rank_pad as u32,
        q_raw,
        gate_raw,
        k_raw,
        v_raw,
        r_raw,
        sink,
        k_taps,
        v_taps,
        kc,
        vc,
        attn_out,
        wo_out,
        router_logits,
        sel,
        weight,
        plan,
        pair_tok,
        slot_pos,
        y,
        moe_out,
        part,
        part_cap: (host::SPLITK_PART_BYTES / 4) as u64,
        bytes: bytes_total,
        _owned: owned,
    })
}

fn fill_states(col: &mut Ink2PfMixCol, states: &[usize], pool: &[u64]) {
    for (i, &s) in states.iter().enumerate() {
        col.states[i] = pool[s];
    }
    col.n_states = states.len() as u32;
}

/// Launch settings every GEMM shares.
#[derive(Clone, Copy)]
struct GemmCtx {
    part: u64,
    part_cap: u64,
    sm_count: u32,
    fp4_flags: u32,
}

/// One dense output: `out[t * ldo + r] = W[r] . x[t]`.
#[derive(Clone, Copy)]
struct DenseSeg {
    w: Ink2Mat,
    out: u64,
    ldo: u32,
}

/// Launches the GEMMs of segments that share one input. Quantized and BF16 matrices with the same
/// format and row length go into one multi-segment launch (up to eight). F32 matrices
/// run one by one on `pf::bgemm`.
#[allow(clippy::too_many_arguments)]
fn dense_gemms(
    stream: &CudaStream,
    ctx: GemmCtx,
    segs: &[DenseSeg],
    act_q8: &Ink2PfAct,
    act_int16: &Ink2PfAct,
    act_fp4: Option<Ink2PfAct>,
    bf: BfPair,
    n: u32,
) -> loopy_cuda::Result<()> {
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
            part: ctx.part,
            part_cap: ctx.part_cap,
            n_tok: n,
            epi: INK2PF_EPI_STORE,
            sm_count: ctx.sm_count,
            fp4_flags: ctx.fp4_flags,
            ..Ink2PfMmArgs::default()
        };
        let mut rest = Vec::new();
        for s in quant.drain(..) {
            if (s.w.fmt, s.w.n_cols) == key && (a.n_seg as usize) < INK2PF_MAX_SEGS {
                a.seg[a.n_seg as usize] = Ink2PfSeg { w: s.w, out: s.out, ldo: s.ldo, pad: 0 };
                a.n_seg += 1;
            } else {
                rest.push(s);
            }
        }
        quant = rest;
        pf::mm(stream, &a)?;
    }
    for s in segs.iter().filter(|s| s.w.fmt == INK2PF_FMT_F32) {
        let a = Ink2PfBgemmArgs {
            w: s.w,
            x_hi: bf.hi,
            x_lo: bf.lo,
            out: s.out,
            part: ctx.part,
            part_cap: ctx.part_cap,
            m: s.w.n_rows,
            k: s.w.n_cols,
            n_tok: n,
            ldo: s.ldo,
            epi: INK2PF_BEPI_STORE,
            sm_count: ctx.sm_count,
            ..Ink2PfBgemmArgs::default()
        };
        pf::bgemm(stream, &a)?;
    }
    Ok(())
}

/// Loop controller `j` on BF16 tensor cores: `out = (cur - tanh(f) cur) + tanh(g) msg` with
/// `[g; f]` from the low-rank projection of `[rms(cur); rms(msg)]`.
#[allow(clippy::too_many_arguments)]
fn controller(
    stream: &CudaStream,
    ctx: GemmCtx,
    b: &PfBufs,
    lp: &Inkling2LoopWeights,
    j: usize,
    cur: u64,
    msg: u64,
    out: u64,
    n: u32,
    d: u32,
) -> loopy_cuda::Result<()> {
    let prep = Ink2PfPrepArgs {
        x: cur,
        x2: msg,
        bf_hi: b.bf_ctrl.hi,
        bf_lo: b.bf_ctrl.lo,
        n_tok: n,
        d,
        norm: 1,
        flags: INK2PF_PREP_BF16,
        eps: CTRL_EPS,
        ..Ink2PfPrepArgs::default()
    };
    pf::prep(stream, &prep)?;
    let down = lp.down[j];
    let g = Ink2PfBgemmArgs {
        w: down,
        x_hi: b.bf_ctrl.hi,
        x_lo: b.bf_ctrl.lo,
        out: b.bf_g.hi,
        out_lo: b.bf_g.lo,
        part: ctx.part,
        part_cap: ctx.part_cap,
        m: down.n_rows,
        k: down.n_cols,
        n_tok: n,
        ldo: b.rank_pad,
        epi: INK2PF_BEPI_SPLIT,
        sm_count: ctx.sm_count,
        ..Ink2PfBgemmArgs::default()
    };
    pf::bgemm(stream, &g)?;
    let apply = Ink2PfBgemmArgs {
        w: lp.gain_t[j],
        w2: lp.forget_t[j],
        x_hi: b.bf_g.hi,
        x_lo: b.bf_g.lo,
        out,
        cur,
        msg,
        trans: 1,
        m: d,
        k: down.n_rows,
        n_tok: n,
        ldo: d,
        epi: INK2PF_BEPI_CTRL,
        sm_count: ctx.sm_count,
        ldx: b.rank_pad,
        ..Ink2PfBgemmArgs::default()
    };
    pf::bgemm(stream, &apply)
}

/// Fast prefill state of one engine: the visit plan and the chunk scratch buffers.
pub struct Inkling2FastPrefill {
    device: CudaDevice,
    cfg: Inkling2Config,
    needs: PfNeeds,
    enabled: bool,
    chunk: usize,
    tier: Fp4Tier,
    fp4_flags: u32,
    sm_count: u32,
    q8_int8_override: Option<bool>,
    bf16_split_override: Option<bool>,
    dense_fp4: bool,
    ctrl_batch: bool,
    moe_persist: bool,
    fuse_combine: bool,
    fa_split_override: Option<bool>,
    fa_gqa3: bool,
    fa_fuse_quant: bool,
    use_graph: bool,
    graphs: HashMap<(u32, u32, u64), CudaGraphExec>,
    plan: Option<PfPlan>,
    bufs: Option<PfBufs>,
    /// Why the fast path cannot run this model. Set by the first attempt.
    unsupported: Option<String>,
    profile: PfProfile,
    /// Slot views of the latest prefill, kept for the state readers below.
    slots: Vec<Inkling2PrefillSlot>,
    hist_rows: usize,
    /// Tokens the latest prefill ran through the fast path.
    last_fast_tokens: usize,
    /// Rows of the last prompt token the output mix reads: the final blocks, newest first, and
    /// the final residual stream. Valid until the next run.
    final_rows: Option<(Vec<u64>, u64)>,
    /// One `[chunk][hidden_size]` f32 buffer per captured visit input (`run_with_taps`).
    tap_bufs: Vec<Arc<CudaBuffer>>,
    tap_rows: usize,
}

/// Rows `run_with_taps` hands its sink after each chunk. Every pointer is the chunk's first
/// row, one row of `hidden_size` f32 per chunk token, valid until the next chunk runs.
pub struct PrefillTapChunk<'a> {
    /// Position of the chunk's first token.
    pub pos0: usize,
    pub n: usize,
    /// Residual stream input of each requested visit, in request order.
    pub visit_rows: &'a [u64],
    /// The blocks the output mix reads (newest first) and the final residual stream.
    pub final_states: &'a [u64],
    pub final_x: u64,
}

impl Inkling2FastPrefill {
    /// Call after the decode engine has allocated its buffers: the default chunk comes from the
    /// memory still free at this point.
    pub fn new(weights: &Inkling2Weights) -> Self {
        let cfg = weights.config().clone();
        let device = weights.device().clone();
        let profile = PfProfile {
            enabled: env_flag("LOOPY_INKLING2_PREFILL_PROFILE", false),
            ..PfProfile::default()
        };
        let needs = needs_of(weights);
        let want = std::env::var("LOOPY_INKLING2_PREFILL_FP4").ok();
        let has_fp4 = pf::fp4_available();
        let tier = match want.as_deref().map(Fp4Tier::parse) {
            Some(Some(t)) => t,
            Some(None) => {
                eprintln!("inkling2 fast prefill: unknown LOOPY_INKLING2_PREFILL_FP4 tier, using int");
                Fp4Tier::Int
            }
            None => {
                if has_fp4 {
                    if cfg.hidden_size >= 256 {
                        Fp4Tier::Nvfp4
                    } else {
                        Fp4Tier::Nvfp4x2
                    }
                } else {
                    Fp4Tier::Int
                }
            }
        };
        let tier = if tier != Fp4Tier::Int && !has_fp4 { Fp4Tier::Int } else { tier };
        let q8_int8_override = match std::env::var("LOOPY_INKLING2_PREFILL_Q8").as_deref().map(|s| s.trim().to_ascii_lowercase()) {
            Ok(ref v) if v == "int16" || v == "0" => Some(false),
            Ok(ref v) if v == "int8" || v == "1" => Some(true),
            _ => None,
        };
        let chunk = match env_usize("LOOPY_INKLING2_PREFILL_CHUNK") {
            Some(c) => c.clamp(1, MAX_CHUNK),
            None => Self::default_chunk(&cfg, needs, tier),
        };
        Self {
            sm_count: device.info().sm_count.max(1) as u32,
            device,
            cfg,
            needs,
            enabled: env_flag("LOOPY_INKLING2_FAST_PREFILL", true),
            chunk,
            tier,
            fp4_flags: u32::from(env_flag("LOOPY_INKLING2_FP4_SF_SWAP", false)),
            q8_int8_override,
            bf16_split_override: env_override("LOOPY_INKLING2_PREFILL_BF16_SPLIT"),
            dense_fp4: env_flag("LOOPY_INKLING2_DENSE_FP4", true),
            ctrl_batch: env_flag("LOOPY_INKLING2_PREFILL_CTRL_BATCH", true),
            moe_persist: env_flag("LOOPY_INKLING2_PREFILL_MOE_PERSIST", true),
            fuse_combine: env_flag("LOOPY_INKLING2_PREFILL_FUSE_COMBINE", true),
            fa_split_override: env_override("LOOPY_INKLING2_PREFILL_FA_SPLIT"),
            fa_gqa3: env_flag("LOOPY_INKLING2_PREFILL_FA_GQA3", true),
            fa_fuse_quant: env_flag("LOOPY_INKLING2_PREFILL_FA_FUSE_QUANT", true),
            use_graph: env_flag("LOOPY_INKLING2_PREFILL_GRAPH", true),
            graphs: HashMap::new(),
            plan: None,
            bufs: None,
            unsupported: None,
            profile,
            slots: Vec::new(),
            hist_rows: 0,
            last_fast_tokens: 0,
            final_rows: None,
            tap_bufs: Vec::new(),
            tap_rows: 0,
        }
    }

    /// Largest of 2048, 1024, ... 128 tokens whose scratch fits next to what decode still needs:
    /// the full-attention KV cache at the context limit, its attention scratch and 1 GiB.
    fn default_chunk(cfg: &Inkling2Config, needs: PfNeeds, tier: Fp4Tier) -> usize {
        let Ok((free, _total)) = pf::mem_info() else {
            return 512;
        };
        let n_pool = build_plan(cfg).map_or(16, |p| p.n_pool);
        let n_full = cfg.visit_schedule().iter().filter(|v| !v.is_swa).count();
        let max_ctx = env_usize("LOOPY_INKLING2_CTX")
            .unwrap_or(DEFAULT_MAX_CONTEXT)
            .min(cfg.context_length.max(1));
        let reserve = host::decode_reserve_bytes(n_full, cfg.kv_dim(), cfg.n_heads, max_ctx);
        host::default_chunk(&dims_of(cfg, n_pool, needs), tier, free.saturating_sub(reserve))
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    pub fn chunk(&self) -> usize {
        self.chunk
    }

    /// Tokens per step. Scratch memory grows with it, about 0.45 MB per token on Inkling 2
    /// Mini.
    pub fn set_chunk(&mut self, chunk: usize) {
        self.chunk = chunk.clamp(1, MAX_CHUNK);
    }

    /// Activation tier of the NVFP4 expert GEMMs.
    pub fn tier(&self) -> Fp4Tier {
        self.tier
    }

    /// Sets the tier. The FP4 tiers need the native FP4 MMA. Without it this keeps `int` and
    /// returns false.
    pub fn set_tier(&mut self, tier: Fp4Tier) -> bool {
        let ok = tier == Fp4Tier::Int || pf::fp4_available();
        self.tier = if ok { tier } else { Fp4Tier::Int };
        ok
    }

    pub fn set_profile(&mut self, enabled: bool) {
        self.profile.enabled = enabled;
    }

    pub fn reset_profile(&mut self) {
        self.profile.ms = [0.0; STAGE_NAMES.len()];
        self.profile.count = [0; STAGE_NAMES.len()];
    }

    /// Per-stage wall time of the profiled runs. Empty unless the profile is on.
    pub fn profile_table(&self) -> String {
        let total: f64 = self.profile.ms.iter().sum();
        let mut out = String::new();
        for (i, name) in STAGE_NAMES.iter().enumerate() {
            if self.profile.count[i] == 0 {
                continue;
            }
            out.push_str(&format!(
                "{name:<14} {:>8} launches {:>10.2} ms {:>5.1}%\n",
                self.profile.count[i],
                self.profile.ms[i],
                100.0 * self.profile.ms[i] / total.max(1e-9)
            ));
        }
        out
    }

    /// Why the fast path refused this model, if it did.
    pub fn unsupported_reason(&self) -> Option<&str> {
        self.unsupported.as_deref()
    }

    /// Bytes of chunk scratch currently allocated.
    pub fn scratch_bytes(&self) -> usize {
        self.bufs.as_ref().map_or(0, |b| b.bytes)
    }

    /// Tokens the latest prefill ran through the fast path (0 = the exact path ran all of it).
    pub fn last_fast_tokens(&self) -> usize {
        self.last_fast_tokens
    }

    /// True when a prompt of `n_tokens` should take the fast path.
    pub fn wants(&self, n_tokens: usize) -> bool {
        self.enabled && self.unsupported.is_none() && n_tokens > INKLING2_FAST_PREFILL_MIN_TOKENS
    }

    /// Records the slot views of a prefill. The engine calls this for both paths, so the state
    /// readers work after either one.
    pub fn note_slots(&mut self, slots: &[Inkling2PrefillSlot], hist_rows: usize) {
        self.slots.clear();
        self.slots.extend_from_slice(slots);
        self.hist_rows = hist_rows;
        self.last_fast_tokens = 0;
        self.final_rows = None;
    }

    /// Device addresses of the last prompt token's rows after `run`: the blocks the output mix
    /// reads (newest first) and the final residual stream, each one row of `hidden_size` f32.
    pub fn final_views(&self) -> Option<(&[u64], u64)> {
        self.final_rows.as_ref().map(|(s, x)| (s.as_slice(), *x))
    }

    fn prepare(&mut self, weights: &Inkling2Weights, cap: usize) -> Result<()> {
        if let Some(reason) = &self.unsupported {
            return Err(EngineError::Unsupported(reason.clone()));
        }
        if self.plan.is_none() {
            let built = check_supported(weights).and_then(|()| build_plan(&self.cfg));
            match built {
                Ok(plan) => self.plan = Some(plan),
                Err(EngineError::Unsupported(reason)) => {
                    self.unsupported = Some(reason.clone());
                    return Err(EngineError::Unsupported(reason));
                }
                Err(e) => return Err(e),
            }
        }
        let terms = self.tier.terms();
        let bf16_split = self.bf16_split_override.unwrap_or(self.tier == Fp4Tier::Int);
        if self.bufs.as_ref().is_none_or(|b| b.cap < cap || b.fp4_terms != terms || b.bf16_split != bf16_split) {
            // Free the old scratch and invalidate captured CUDA graphs before allocating new buffers.
            self.graphs.clear();
            self.bufs = None;
            let n_pool = self.plan.as_ref().map_or(0, |p| p.n_pool);
            self.bufs = Some(alloc_bufs(
                &self.device,
                &self.cfg,
                self.needs,
                n_pool,
                cap,
                terms,
                bf16_split,
            )?);
            let _ = pf::prepare_attrs();
            let _ = ka::pf_fa_prepare_attrs();
        }
        Ok(())
    }

    /// Runs `tokens` at positions `pos0..` and leaves the slot state ready for the next token.
    /// Afterwards `final_views` points at the rows of the last token.
    ///
    /// `slots` must hold every cache slot in slot order, and the full-attention slots must
    /// already have room for `pos0 + tokens.len()` rows. Returns `EngineError::Unsupported`
    /// before touching any state when the model has a weight shape these kernels do not handle.
    pub fn run(
        &mut self,
        stream: &CudaStream,
        weights: &Inkling2Weights,
        slots: &[Inkling2PrefillSlot],
        hist_rows: usize,
        tokens: &[u32],
        pos0: usize,
    ) -> Result<()> {
        self.run_with_taps(stream, weights, slots, hist_rows, tokens, pos0, &[], &mut |_| Ok(()))
    }

    /// `run`, and after each chunk `sink` gets the residual stream input of the visits in
    /// `tap_visits` (execution order indexes) and the output mix inputs, for every chunk token.
    /// The sink must enqueue its reads on `stream`. The cache state is the same as `run`'s.
    #[allow(clippy::too_many_arguments)]
    pub fn run_with_taps(
        &mut self,
        stream: &CudaStream,
        weights: &Inkling2Weights,
        slots: &[Inkling2PrefillSlot],
        hist_rows: usize,
        tokens: &[u32],
        pos0: usize,
        tap_visits: &[usize],
        sink: &mut dyn FnMut(&PrefillTapChunk) -> Result<()>,
    ) -> Result<()> {
        self.final_rows = None;
        if tokens.is_empty() {
            return Ok(());
        }
        if slots.len() != self.cfg.n_slots() || hist_rows == 0 {
            return Err(EngineError::InvalidArgument(format!(
                "inkling2 fast prefill: {} slots given, the model has {}",
                slots.len(),
                self.cfg.n_slots()
            )));
        }
        if pos0 + tokens.len() > u32::MAX as usize / 2 {
            return Err(EngineError::InvalidArgument("inkling2 fast prefill: position out of range".into()));
        }
        for s in slots.iter().filter(|s| !s.is_swa) {
            if s.kv_cap < pos0 + tokens.len() {
                return Err(EngineError::InvalidArgument(format!(
                    "inkling2 fast prefill: full-attention cache holds {} rows, {} needed",
                    s.kv_cap,
                    pos0 + tokens.len()
                )));
            }
        }
        let chunk = self.chunk;
        self.prepare(weights, chunk.min(tokens.len()))?;
        let n_visits = self.plan.as_ref().map_or(0, |p| p.visits.len());
        if let Some(&bad) = tap_visits.iter().find(|&&v| v >= n_visits) {
            return Err(EngineError::InvalidArgument(format!(
                "inkling2 fast prefill: tap visit {bad} is past the {n_visits} visits"
            )));
        }
        let rows = chunk.min(tokens.len());
        if !tap_visits.is_empty() && (self.tap_bufs.len() < tap_visits.len() || self.tap_rows < rows) {
            self.tap_bufs.clear();
            let bytes = rows * self.cfg.hidden_size * 4;
            for _ in 0..tap_visits.len() {
                self.tap_bufs.push(self.device.alloc_zeroed(bytes + 64, Some("ink2pf.tap"))?);
            }
            self.tap_rows = rows;
        }
        let taps: Vec<(usize, Arc<CudaBuffer>)> =
            tap_visits.iter().zip(&self.tap_bufs).map(|(&v, b)| (v, Arc::clone(b))).collect();
        let tap_ptrs: Vec<u64> = taps.iter().map(|(_, b)| b.dev_ptr()).collect();

        let mut pos = pos0;
        let mut last_len = 0usize;
        for part in tokens.chunks(chunk) {
            self.run_chunk(stream, weights, slots, hist_rows, part, pos, &taps)?;
            if !taps.is_empty() {
                if let (Some(plan), Some(b)) = (self.plan.as_ref(), self.bufs.as_ref()) {
                    let states: Vec<u64> = plan.final_states.iter().map(|&i| b.pool[i]).collect();
                    sink(&PrefillTapChunk {
                        pos0: pos,
                        n: part.len(),
                        visit_rows: &tap_ptrs,
                        final_states: &states,
                        final_x: b.pool[plan.final_x],
                    })?;
                }
            }
            pos += part.len();
            last_len = part.len();
        }
        self.last_fast_tokens = tokens.len();
        if let (Some(plan), Some(b)) = (self.plan.as_ref(), self.bufs.as_ref()) {
            let off = ((last_len - 1) * self.cfg.hidden_size * 4) as u64;
            let states = plan.final_states.iter().map(|&i| b.pool[i] + off).collect();
            self.final_rows = Some((states, b.pool[plan.final_x] + off));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_chunk(
        &mut self,
        stream: &CudaStream,
        weights: &Inkling2Weights,
        slots: &[Inkling2PrefillSlot],
        hist_rows: usize,
        tokens: &[u32],
        pos0: usize,
        taps: &[(usize, Arc<CudaBuffer>)],
    ) -> Result<()> {
        let Some(b) = self.bufs.as_ref() else {
            return Err(EngineError::InvalidConfig("inkling2 fast prefill: not prepared".into()));
        };
        // cudaMemcpyAsync stages pageable host memory before it returns, so `tokens` may go
        // away right after this call and captured graphs safely read the fixed `b.tokens` buffer.
        b.tokens.upload_pod_async(stream, tokens)?;

        let graph_key = if self.use_graph && taps.is_empty() && !self.profile.enabled {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            hist_rows.hash(&mut h);
            (self.tier as u8).hash(&mut h);
            self.q8_int8_override.unwrap_or(self.tier != Fp4Tier::Int).hash(&mut h);
            self.bf16_split_override.unwrap_or(self.tier == Fp4Tier::Int).hash(&mut h);
            self.ctrl_batch.hash(&mut h);
            self.moe_persist.hash(&mut h);
            self.fuse_combine.hash(&mut h);
            self.fa_split_override.unwrap_or(self.tier == Fp4Tier::Int).hash(&mut h);
            env_flag("LOOPY_INKLING2_PREFILL_FA", true).hash(&mut h);
            self.fa_gqa3.hash(&mut h);
            self.fa_fuse_quant.hash(&mut h);
            self.fp4_flags.hash(&mut h);
            for s in slots {
                s.kv_k.hash(&mut h);
                s.kv_v.hash(&mut h);
                s.hist.hash(&mut h);
                s.kv_cap.hash(&mut h);
            }
            Some((tokens.len() as u32, pos0 as u32, h.finish()))
        } else {
            None
        };

        if let Some(key) = graph_key {
            if let Some(exec) = self.graphs.get(&key) {
                return Ok(exec.launch(stream)?);
            }
            if self.graphs.len() < 64 {
                GraphCapture::begin(stream)?;
                let res = self.run_chunk_ops(stream, weights, slots, hist_rows, tokens.len(), pos0, taps);
                let captured = GraphCapture::end_instantiate(stream);
                res?;
                let exec = captured?;
                exec.launch(stream)?;
                self.graphs.insert(key, exec);
                return Ok(());
            }
        }
        self.run_chunk_ops(stream, weights, slots, hist_rows, tokens.len(), pos0, taps)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_chunk_ops(
        &mut self,
        stream: &CudaStream,
        weights: &Inkling2Weights,
        slots: &[Inkling2PrefillSlot],
        hist_rows: usize,
        n_tokens: usize,
        pos0: usize,
        taps: &[(usize, Arc<CudaBuffer>)],
    ) -> Result<()> {
        let Self {
            cfg,
            plan,
            bufs,
            profile,
            tier,
            sm_count,
            fp4_flags,
            q8_int8_override,
            dense_fp4,
            ctrl_batch,
            moe_persist,
            fuse_combine,
            fa_split_override,
            fa_gqa3,
            fa_fuse_quant,
            ..
        } = self;
        let (Some(plan), Some(b)) = (plan.as_ref(), bufs.as_ref()) else {
            return Err(EngineError::InvalidConfig("inkling2 fast prefill: not prepared".into()));
        };
        let ctx = GemmCtx {
            part: b.part,
            part_cap: b.part_cap,
            sm_count: *sm_count,
            fp4_flags: *fp4_flags,
        };
        let tier = *tier;
        let q8_int8 = q8_int8_override.unwrap_or(tier != Fp4Tier::Int);
        let dense_fp4 = *dense_fp4;
        let ctrl_batch = *ctrl_batch;
        let moe_persist = *moe_persist;
        let fuse_combine = *fuse_combine;
        // Match the activation precision of the selected tier, even if set_tier
        // changes after construction. A single f16 plane can change MoE routing.
        let fa_split = fa_split_override.unwrap_or(tier == Fp4Tier::Int);
        let fa_gqa3 = *fa_gqa3;
        let fa_fuse_quant = *fa_fuse_quant;
        let n = n_tokens as u32;
        let pos0 = pos0 as u32;
        let d = cfg.hidden_size as u32;
        let row = (cfg.hidden_size * 4) as u64;
        let q_dim = cfg.q_dim() as u32;
        let kv_dim = cfg.kv_dim() as u32;
        let ff = cfg.expert_ff_dim as u32;
        let topk = cfg.n_experts_used as u32;
        let n_pairs = n * topk;
        let conv_k = cfg.conv_kernel as u32;
        let hist_stride = cfg.conv_channels() as u32;
        let hist_rows = hist_rows as u32;
        let eps = cfg.rms_norm_eps;
        let pool = &b.pool;
        let moe_bn_env = env_usize("LOOPY_INKLING2_MOE_BN").filter(|&b| matches!(b, 0 | 16 | 32 | 64 | 128));
        let bn_uniform: u32 = if let Some(b) = moe_bn_env {
            if moe_persist && cfg.n_experts > 1 { b as u32 } else { 0 }
        } else if moe_persist && cfg.n_experts > 1 {
            let avg = n_pairs / (cfg.n_experts as u32);
            if avg >= 28 { 128 } else if avg >= 8 { 64 } else { 32 }
        } else {
            0
        };
        let (plan_slots, _) = pf::plan_slots_ex(n_pairs, cfg.n_experts as u32, bn_uniform);
        // SiTU output bound for the FP4 down input. Without a linear clamp there is none, and
        // the down GEMM takes the INT8/INT16 encoding.
        let situ_g = host::fp4_situ_scale(cfg.situ_beta, cfg.situ_linear_beta);

        let embed = Ink2PfEmbedArgs {
            embd: weights.token_embd,
            tokens: b.tokens.dev_ptr(),
            gamma: weights.token_norm,
            out: pool[plan.x0],
            n_tok: n,
            eps,
        };
        stage(profile, stream, S_EMBED, || pf::embed(stream, &embed))?;

        for (vi, p) in plan.visits.iter().enumerate() {
            let lw = &weights.layers[p.phys];
            let slot = &slots[p.slot];
            for (_, buf) in taps.iter().filter(|(v, _)| *v == vi) {
                buf.copy_d2d_async(0, pool[p.x_in], n_tokens * cfg.hidden_size * 4, stream)?;
            }
            let lp = if p.has_messages { lw.loop_w } else { None };
            if p.has_messages && lp.is_none() {
                return Err(EngineError::InvalidConfig(format!(
                    "inkling2: layer {} has no loop controller weights",
                    p.phys
                )));
            }
            let x_in = pool[p.x_in];
            let x_out = pool[p.x_out];

            // Attention mix. Loop passes add the four message columns to the same launch.
            let mut mix = Ink2PfMixArgs {
                n_tok: n,
                d,
                ..Ink2PfMixArgs::default()
            };
            let nq = lw.n_attn_queries.max(1) as usize;
            for c in 0..nq {
                let col = &mut mix.col[c];
                fill_states(col, &p.attn_states, pool);
                col.cur = x_in;
                col.query = if lw.n_attn_queries > 0 { lw.attn_res_query + c as u64 * row } else { 0 };
                col.out = b.mixed[c];
                col.push = if c == 0 { p.push.map_or(0, |i| pool[i]) } else { 0 };
            }
            let mut n_col = nq;
            if let Some(lp) = lp {
                for c in 0..4 {
                    let col = &mut mix.col[n_col + c];
                    fill_states(col, &p.bank, pool);
                    col.cur = pool[p.bank_out];
                    col.query = lp.msg_query + c as u64 * row;
                    col.out = b.msg[c];
                }
                n_col += 4;
            }
            mix.n_col = n_col as u32;
            stage(profile, stream, S_MIX, || pf::mix(stream, &mix))?;

            // Q, K and V inputs: one mixed stream on sliding layers and layer 0, three on full
            // layers. The loop controllers rewrite each of them on later passes.
            let mut inp = [b.mixed[0]; 3];
            if lw.n_attn_queries == 3 {
                inp = b.mixed;
            }
            if let Some(lp) = lp.as_ref() {
                if ctrl_batch {
                    let batch = Ink2PfCtrlBatchArgs {
                        down: [lp.down[0], lp.down[1], lp.down[2]],
                        gain_t: [lp.gain_t[0], lp.gain_t[1], lp.gain_t[2]],
                        forget_t: [lp.forget_t[0], lp.forget_t[1], lp.forget_t[2]],
                        cur: inp,
                        msg: [b.msg[0], b.msg[1], b.msg[2]],
                        out: b.u_in,
                        bf_ctrl_hi: b.bf_ctrl.hi,
                        bf_ctrl_lo: b.bf_ctrl.lo,
                        bf_g_hi: b.bf_g.hi,
                        bf_g_lo: b.bf_g.lo,
                        part: ctx.part,
                        part_cap: ctx.part_cap,
                        n_ctrl: 3,
                        m_rank: lp.down[0].n_rows,
                        d,
                        n_tok: n,
                        ldx: b.rank_pad,
                        sm_count: ctx.sm_count,
                        eps: CTRL_EPS,
                        pad: 0,
                    };
                    stage(profile, stream, S_CTRL, || pf::ctrl_batch(stream, &batch))?;
                } else {
                    for (j, &cur) in inp.iter().enumerate() {
                        let (msg, out) = (b.msg[j], b.u_in[j]);
                        stage(profile, stream, S_CTRL, || controller(stream, ctx, b, lp, j, cur, msg, out, n, d))?;
                    }
                }
                inp = b.u_in;
            }

            // Norm and encodings, once per distinct (input, norm weight) pair.
            let mut keys: Vec<(u64, u64)> = Vec::with_capacity(3);
            let mut which = [0usize; 3];
            for j in 0..3 {
                let key = (inp[j], lw.inp_norm[j]);
                which[j] = match keys.iter().position(|k| *k == key) {
                    Some(i) => i,
                    None => {
                        keys.push(key);
                        keys.len() - 1
                    }
                };
            }
            let mut segs: [Vec<DenseSeg>; 3] = Default::default();
            let seg = |w: Ink2Mat, out: u64| DenseSeg { w, out, ldo: w.n_rows };
            segs[which[0]].extend([
                seg(lw.wq, b.q_raw),
                seg(lw.gate, b.gate_raw),
                seg(lw.rel, b.r_raw),
                seg(lw.sink, b.sink),
            ]);
            segs[which[1]].push(seg(lw.wk, b.k_raw));
            segs[which[2]].push(seg(lw.wv, b.v_raw));
            let mut k_taps = 0u64;
            let mut v_taps = 0u64;
            if let (Some(kp), Some(vp)) = (lw.k_conv_proj, lw.v_conv_proj) {
                segs[which[1]].push(seg(kp, b.k_taps));
                segs[which[2]].push(seg(vp, b.v_taps));
                k_taps = b.k_taps;
                v_taps = b.v_taps;
            }
            let mut q8_acts = [b.act_in[0], b.act_in[1], b.act_in[2]];
            let mut f4_acts: [Option<Ink2PfAct>; 3] = [None, None, None];
            for (i, &(x, gamma)) in keys.iter().enumerate() {
                let any_q8 = segs[i].iter().any(|s| s.w.fmt == INK2PF_FMT_Q8_0);
                let any_f4 = segs[i].iter().any(|s| s.w.fmt == INK2PF_FMT_NVFP4);
                let any_b = segs[i].iter().any(|s| is_bf_mat(&s.w));
                let use_f4 = dense_fp4 && any_f4 && tier != Fp4Tier::Int && b.fp4_in[i].q != 0;
                if use_f4 {
                    f4_acts[i] = Some(b.fp4_in[i]);
                }
                let need_int16 = any_f4 && !use_f4;
                let use_int8 = q8_int8 && any_q8 && !need_int16;
                if use_int8 {
                    q8_acts[i].kind = INK2PF_ACT_INT8;
                }
                let q_flag = if use_int8 {
                    INK2PF_PREP_INT8
                } else if any_q8 || need_int16 {
                    INK2PF_PREP_INT16
                } else {
                    0
                } | if use_f4 { INK2PF_PREP_FP4 } else { 0 };
                let prep = Ink2PfPrepArgs {
                    x,
                    gamma,
                    bf_hi: b.bf_in[i].hi,
                    bf_lo: b.bf_in[i].lo,
                    a_int: q8_acts[i],
                    a_fp4: if use_f4 { b.fp4_in[i] } else { Ink2PfAct::default() },
                    n_tok: n,
                    d,
                    // The decode path skips the norm when a layer has no norm weights.
                    norm: u32::from(gamma != 0),
                    flags: q_flag | if any_b { INK2PF_PREP_BF16 } else { 0 },
                    eps,
                    ..Ink2PfPrepArgs::default()
                };
                stage(profile, stream, S_PREP, || pf::prep(stream, &prep))?;
            }
            stage(profile, stream, S_QKV, || {
                for (i, s) in segs.iter().enumerate().take(keys.len()) {
                    dense_gemms(stream, ctx, s, &q8_acts[i], &b.act_in[i], f4_acts[i], b.bf_in[i], n)?;
                }
                Ok(())
            })?;

            let attn = Ink2PfAttnArgs {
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
                kv_k: slot.kv_k,
                kv_v: slot.kv_v,
                hist: slot.hist,
                kc: b.kc,
                vc: b.vc,
                out: b.attn_out,
                n_tok: n,
                pos0,
                n_heads: cfg.n_heads as u32,
                n_kv_heads: cfg.n_kv_heads as u32,
                head_dim: cfg.head_dim as u32,
                rel_dim: cfg.rel_dim as u32,
                extent: lw.rel_extent,
                window: if slot.is_swa { cfg.sliding_window as u32 } else { 0 },
                kv_cap: slot.kv_cap as u32,
                hist_rows,
                hist_stride,
                k_off: 0,
                v_off: kv_dim,
                conv_k,
                is_full: u32::from(!slot.is_swa),
                pad: 0,
                qk_clip: cfg.qk_clip,
                rel_clip_t: cfg.rel_clip,
                eps,
                kq_scale: 1.0 / (cfg.head_dim as f32).sqrt(),
                conv_scale: cfg.conv_out_scale(k_taps != 0),
                inv_log_floor: 1.0f32 / cfg.log_scale_floor as f32,
                log_alpha: cfg.log_scale_alpha,
                pad2: 0.0,
            };
            // Chunk keys go to kc and vc first. Attention reads them from there, and the cache
            // gets them afterwards, so a ring slot never loses a row a chunk token still needs.
            // LOOPY_INKLING2_PREFILL_FA=0 keeps the old one-CTA-per-token kernel.
            let flash = env_flag("LOOPY_INKLING2_PREFILL_FA", true)
                && ka::pf_fa_supported(attn.head_dim, attn.rel_dim, attn.n_heads, attn.n_kv_heads);
            let wo_bf = is_bf_mat(&lw.wo);
            let wo_fp4 = dense_fp4 && !wo_bf && lw.wo.fmt == INK2PF_FMT_NVFP4 && tier != Fp4Tier::Int && b.fp4_ao.q != 0;
            let wo_q8_int8 = q8_int8 && !wo_bf && lw.wo.fmt == INK2PF_FMT_Q8_0;
            let mut act_ao_use = b.act_ao;
            if wo_q8_int8 {
                act_ao_use.kind = INK2PF_ACT_INT8;
            }
            let fa_quant = flash && fa_fuse_quant && !wo_bf && !wo_fp4;
            stage(profile, stream, S_ATTN, || {
                pf::kv_prep(stream, &attn)?;
                if flash {
                    let g = attn.n_heads / attn.n_kv_heads.max(1);
                    let single = !fa_split;
                    let use_gqa3 = single && fa_gqa3 && g == 3;
                    let fa_args = Ink2PfFaArgs {
                        base: attn,
                        act_out: act_ao_use,
                        fuse_quant: u32::from(fa_quant),
                        fa_flags: if single { INK2PF_FA_SINGLE_F16 } else { 0 }
                            | if use_gqa3 { INK2PF_FA_GQA3 } else { 0 },
                    };
                    ka::pf_fa_v2(stream, &fa_args)?;
                } else {
                    pf::attn(stream, &attn)?;
                }
                pf::kv_commit(stream, &attn)
            })?;

            let prep_ao = Ink2PfPrepArgs {
                x: b.attn_out,
                bf_hi: b.bf_ao.hi,
                bf_lo: b.bf_ao.lo,
                a_int: act_ao_use,
                a_fp4: if wo_fp4 { b.fp4_ao } else { Ink2PfAct::default() },
                n_tok: n,
                d: q_dim,
                flags: if wo_bf {
                    INK2PF_PREP_BF16
                } else if wo_fp4 {
                    INK2PF_PREP_FP4
                } else if wo_q8_int8 {
                    INK2PF_PREP_INT8
                } else {
                    INK2PF_PREP_INT16
                },
                eps,
                ..Ink2PfPrepArgs::default()
            };
            let wo = [DenseSeg { w: lw.wo, out: b.wo_out, ldo: d }];
            let conv_attn = Ink2PfConvArgs {
                y: b.wo_out,
                conv_w: lw.attn_post_conv,
                hist: slot.hist,
                resid: if p.starts_block { 0 } else { x_in },
                out: b.x_mid,
                n_tok: n,
                n: d,
                conv_k,
                hist_rows,
                hist_stride,
                hist_off: 2 * kv_dim,
                pos0,
                scale: cfg.conv_out_scale(false),
            };
            stage(profile, stream, S_ATTN_OUT, || {
                if !fa_quant {
                    pf::prep(stream, &prep_ao)?;
                }
                dense_gemms(
                    stream,
                    ctx,
                    &wo,
                    &act_ao_use,
                    &b.act_ao,
                    if wo_fp4 { Some(b.fp4_ao) } else { None },
                    b.bf_ao,
                    n,
                )?;
                pf::conv_resid(stream, &conv_attn)
            })?;

            // FFN input: mix over depth, loop controller, norm.
            let mut mix_ffn = Ink2PfMixArgs {
                n_col: 1,
                n_tok: n,
                d,
                ..Ink2PfMixArgs::default()
            };
            {
                let col = &mut mix_ffn.col[0];
                fill_states(col, &p.ffn_states, pool);
                col.cur = b.x_mid;
                col.query = lw.ffn_res_query;
                col.out = b.ffn_mixed;
            }
            stage(profile, stream, S_MIX, || pf::mix(stream, &mix_ffn))?;
            let mut ffn_in = b.ffn_mixed;
            if let Some(lp) = lp.as_ref() {
                let j = INKLING2_CTRL_FFN;
                let (msg, out) = (b.msg[j], b.u_ffn);
                stage(profile, stream, S_CTRL, || controller(stream, ctx, b, lp, j, ffn_in, msg, out, n, d))?;
                ffn_in = b.u_ffn;
            }

            // Encodings of the FFN input: bf16 for router/BF16 experts, INT8/INT16 for Q8_0 experts,
            // INT16 or FP4 for NVFP4 experts on the FP4 tiers.
            let router_bf = is_bf_mat(&lw.router);
            let gu_bf = lw.gate_up.fmt == INK2PF_FMT_BF16;
            let gu_fp4 = lw.gate_up.fmt == INK2PF_FMT_NVFP4 && tier != Fp4Tier::Int && b.fp4_ffn.q != 0;
            let down_bf = lw.down.fmt == INK2PF_FMT_BF16;
            let down_fp4 = lw.down.fmt == INK2PF_FMT_NVFP4 && tier != Fp4Tier::Int && b.fp4_mid.q != 0 && situ_g.is_some();
            let need_ffn_bf = router_bf || gu_bf;
            let need_ffn_int = !router_bf || (!gu_bf && !gu_fp4);
            let ffn_needs_int16 = (!router_bf && lw.router.fmt != INK2PF_FMT_Q8_0)
                || (!gu_bf && !gu_fp4 && lw.gate_up.fmt != INK2PF_FMT_Q8_0);
            let mut ffn_act = b.act_in[0];
            if need_ffn_int && q8_int8 && !ffn_needs_int16 {
                ffn_act.kind = INK2PF_ACT_INT8;
            }
            let mut flags = 0u32;
            if need_ffn_bf {
                flags |= INK2PF_PREP_BF16;
            }
            if gu_fp4 {
                flags |= INK2PF_PREP_FP4;
            }
            if need_ffn_int {
                flags |= if ffn_act.kind == INK2PF_ACT_INT8 {
                    INK2PF_PREP_INT8
                } else {
                    INK2PF_PREP_INT16
                };
            }
            let prep_ffn = Ink2PfPrepArgs {
                x: ffn_in,
                gamma: lw.ffn_norm,
                bf_hi: b.bf_ffn.hi,
                bf_lo: b.bf_ffn.lo,
                a_int: ffn_act,
                a_fp4: b.fp4_ffn,
                n_tok: n,
                d,
                norm: u32::from(lw.ffn_norm != 0),
                flags,
                eps,
                ..Ink2PfPrepArgs::default()
            };
            stage(profile, stream, S_PREP, || pf::prep(stream, &prep_ffn))?;

            // Router, top k and the expert-sorted plan, all on the device.
            let router = [DenseSeg { w: lw.router, out: b.router_logits, ldo: cfg.n_experts as u32 }];
            let route = Ink2PfRouteArgs {
                logits: b.router_logits,
                sel_bias: lw.sel_bias,
                sel: b.sel,
                weight: b.weight,
                plan: b.plan,
                pair_tok: b.pair_tok,
                slot_pos: b.slot_pos,
                n_tok: n,
                n_exp: cfg.n_experts as u32,
                topk,
                max_tiles: plan_slots,
                w_scale: cfg.expert_weights_scale,
                bn_uniform,
            };
            stage(profile, stream, S_ROUTER, || {
                dense_gemms(stream, ctx, &router, &ffn_act, &b.act_in[0], None, b.bf_ffn, n)?;
                pf::route(stream, &route)
            })?;

            // Experts: persistent uniform-BN or 4-class tiled GEMMs.
            let mut mid_int = b.act_mid;
            if !down_bf && !down_fp4 && q8_int8 && lw.down.fmt == INK2PF_FMT_Q8_0 {
                mid_int.kind = INK2PF_ACT_INT8;
            }
            let mid = if down_bf {
                bf_act(b.bf_mid)
            } else if down_fp4 {
                Ink2PfAct { gconst: situ_g.unwrap_or(0.0), ..b.fp4_mid }
            } else {
                mid_int
            };
            let persist_flags = match bn_uniform {
                16 => INK2PF_MM_PERSIST | loopy_cuda::inkling2_prefill::INK2PF_MM_BN16,
                32 => INK2PF_MM_PERSIST,
                64 => INK2PF_MM_PERSIST | INK2PF_MM_BN64,
                128 => INK2PF_MM_PERSIST | INK2PF_MM_BN128,
                _ => 0,
            };
            let mut gate_up = Ink2PfMmArgs {
                act: if gu_bf { bf_act(b.bf_ffn) } else if gu_fp4 { b.fp4_ffn } else { ffn_act },
                act_out: mid,
                plan: b.plan,
                gather: b.pair_tok,
                n_seg: 1,
                n_tok: n_pairs,
                rows_per_expert: 2 * ff,
                epi: INK2PF_EPI_SITU,
                sm_count: ctx.sm_count,
                fp4_flags: ctx.fp4_flags | persist_flags,
                situ_beta: cfg.situ_beta,
                situ_lb: cfg.situ_linear_beta,
                ..Ink2PfMmArgs::default()
            };
            gate_up.seg[0] = Ink2PfSeg { w: lw.gate_up, ..Ink2PfSeg::default() };
            stage(profile, stream, S_GATE_UP, || pf::mm(stream, &gate_up))?;
            let mut down = Ink2PfMmArgs {
                act: mid,
                plan: b.plan,
                n_seg: 1,
                n_tok: n_pairs,
                rows_per_expert: d,
                epi: INK2PF_EPI_STORE,
                sm_count: ctx.sm_count,
                fp4_flags: ctx.fp4_flags | persist_flags | if bn_uniform != 0 { INK2PF_MM_CURSOR1 } else { 0 },
                ..Ink2PfMmArgs::default()
            };
            down.seg[0] = Ink2PfSeg { w: lw.down, out: b.y, ldo: d, pad: 0 };
            stage(profile, stream, S_DOWN, || pf::mm(stream, &down))?;

            let combine = Ink2PfCombineArgs {
                y: b.y,
                slot_pos: b.slot_pos,
                weight: b.weight,
                out: b.moe_out,
                n_tok: n,
                topk,
                d,
                pad: 0,
            };
            let conv_ffn = Ink2PfConvArgs {
                y: b.moe_out,
                conv_w: lw.ffn_post_conv,
                hist: slot.hist,
                resid: b.x_mid,
                out: x_out,
                n_tok: n,
                n: d,
                conv_k,
                hist_rows,
                hist_stride,
                hist_off: 2 * kv_dim + d,
                pos0,
                scale: cfg.conv_out_scale(false),
            };
            let combine_conv = Ink2PfCombineConvArgs {
                y: b.y,
                slot_pos: b.slot_pos,
                weight: b.weight,
                conv_w: lw.ffn_post_conv,
                hist: slot.hist,
                resid: b.x_mid,
                out: x_out,
                moe_out: b.moe_out,
                n_tok: n,
                topk,
                d,
                conv_k,
                hist_rows,
                hist_stride,
                hist_off: 2 * kv_dim + d,
                pos0,
                scale: cfg.conv_out_scale(false),
                pad: 0,
            };
            // The ring gets this chunk's conv inputs last. Every conv of the visit has read the
            // rows of the previous chunk by then.
            let hist = Ink2PfHistArgs {
                src: [b.k_raw, b.v_raw, b.wo_out, b.moe_out],
                n: [kv_dim, kv_dim, d, d],
                off: [0, kv_dim, 2 * kv_dim, 2 * kv_dim + d],
                hist: slot.hist,
                n_seg: 4,
                n_tok: n,
                hist_rows,
                hist_stride,
                pos0,
                pad: 0,
            };
            stage(profile, stream, S_TAIL, || {
                if fuse_combine && conv_k > 0 && conv_k <= INK2PF_MAX_CONV as u32 {
                    pf::moe_combine_conv(stream, &combine_conv)?;
                } else {
                    pf::moe_combine(stream, &combine)?;
                    pf::conv_resid(stream, &conv_ffn)?;
                }
                pf::hist_commit(stream, &hist)
            })?;
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // State readers for tests. They read the slots of the latest prefill.
    // -----------------------------------------------------------------------

    fn read_bytes(&self, ptr: u64, out: &mut [u8]) -> Result<()> {
        let stream = self.device.default_stream();
        loopy_cuda::ffi::check_cuda(unsafe {
            loopy_cuda::ffi::loopy_cuda_memcpy_d2h(
                out.as_mut_ptr() as *mut std::ffi::c_void,
                ptr,
                out.len() as u64,
                stream.raw(),
            )
        })?;
        stream.synchronize()?;
        Ok(())
    }

    fn slot(&self, slot: usize) -> Result<Inkling2PrefillSlot> {
        self.slots.get(slot).copied().ok_or_else(|| {
            EngineError::InvalidArgument(format!("inkling2 fast prefill: no slot {slot} recorded"))
        })
    }

    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    pub fn slot_is_swa(&self, slot: usize) -> Result<bool> {
        Ok(self.slot(slot)?.is_swa)
    }

    /// Cache row that holds position `pos` in `slot`.
    pub fn kv_row_of(&self, slot: usize, pos: usize) -> Result<usize> {
        Ok(pos % self.slot(slot)?.kv_cap)
    }

    /// The K and V caches of `slot` as f32, `[kv_cap][kv_dim]` each. Call after the engine
    /// stream is idle (prefill and decode calls return that way).
    pub fn read_kv(&self, slot: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let s = self.slot(slot)?;
        let halfs = s.kv_cap * self.cfg.kv_dim();
        let read = |ptr: u64| -> Result<Vec<f32>> {
            let mut raw = vec![0u8; halfs * 2];
            self.read_bytes(ptr, &mut raw)?;
            Ok(raw
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        };
        Ok((read(s.kv_k)?, read(s.kv_v)?))
    }

    /// The conv history ring of `slot`, `[hist_rows][conv_channels]`.
    pub fn read_hist(&self, slot: usize) -> Result<Vec<f32>> {
        let s = self.slot(slot)?;
        let floats = self.hist_rows * self.cfg.conv_channels();
        let mut raw = vec![0u8; floats * 4];
        self.read_bytes(s.hist, &mut raw)?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    pub fn hist_rows(&self) -> usize {
        self.hist_rows
    }
}

#[cfg(test)]
mod tests {
    use super::f16_to_f32;

    #[test]
    fn f16_decode_matches_known_values() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f16_to_f32(0x3555), 0.333_251_95);
        assert_eq!(f16_to_f32(0x7BFF), 65504.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x03FF), 1023.0 * 2f32.powi(-24));
        assert!(f16_to_f32(0x7C00).is_infinite());
        assert!(f16_to_f32(0x7E00).is_nan());
    }
}
