//! CUDA engine for Inkling 2 (`inkling2`, `inkling2_loop`). Not yet run on a GPU.
//!
//! # What runs per token
//!
//! One decode step is a fixed list of kernel launches: embed, six launches per plain layer visit,
//! ten per loop pass visit, then one LM head launch. That is 1 + 24 * 6 + 24 * 10 + 1 = 386
//! launches per token for Inkling 2 Mini (412 before the QKV mix and LM head folds). The host
//! builds the list once from `Inkling2Config::visit_schedule`. Nothing inside a step goes back to
//! the host. Greedy decode captures the list in a CUDA graph.
//!
//! Plain visit: QKV GEMV with the attention mix folded in (every CTA recomputes the softmax
//! weights and stream norm, the first CTA writes the block buffer), attention, output GEMV with
//! conv and residual, FFN mix with the router rows and expert selection, expert gate/up, expert
//! down. Loop pass visit: attention mix with the controller projections, controller apply, QKV,
//! attention, output GEMV, FFN mix with the FFN controller projection, controller apply, router
//! GEMV with expert selection, gate/up, down. The LM head folds the output mix and output norm
//! and its last CTA picks the greedy token, so no argmax launch follows.
//!
//! Expert selection runs once per token, in the router launch (the last CTA to finish ranks the
//! experts and writes ids and weights). The MoE kernels group the window by expert: each CTA
//! takes one distinct expert of the window and reads its weights once for every token that
//! picked it. The last CTA of each row group combines the experts in rank order, runs the conv
//! and adds the residual.
//!
//! Switches for bisecting on the box. All default on except `LOOPY_INKLING2_FUSE`:
//! * `LOOPY_INKLING2_FUSE=1`: fold the controller projections and the router into the mix
//!   launches. Off by default because it measured slower on the RTX 5090, 143 tok/s fused
//!   against 153 tok/s unfused on the real model.
//! * `LOOPY_INKLING2_FUSE_CTRL=0`: with `FUSE=1`, controller projections as their own launches.
//! * `LOOPY_INKLING2_FUSE_ROUTER=0`: with `FUSE=1`, router as its own launch after the FFN mix.
//! * `LOOPY_INKLING2_FUSE_QKV_MIX=0`: separate attention mix launch on plain visits.
//! * `LOOPY_INKLING2_FUSE_HEAD=0`: separate output mix, LM head and argmax launches.
//! * `LOOPY_INKLING2_TOPK_ONCE=0`: router writes logits only, a separate top-k launch selects.
//! * `LOOPY_INKLING2_L2_PERSIST=0`: no L2 persistence window over the state arena.
//! * Kernel side (read at launch, see `inkling2.cu`): `LOOPY_INKLING2_PDL`,
//!   `LOOPY_INKLING2_PDL_MAX_TOK` (default 4), `LOOPY_INKLING2_PREFETCH`, `LOOPY_INKLING2_LPR`,
//!   `LOOPY_INKLING2_TANH_GUARD`, `LOOPY_INKLING2_GEMV_RPW`, `LOOPY_INKLING2_GEMV_WAVES`,
//!   `LOOPY_INKLING2_GATE_UP_RPW`, `LOOPY_INKLING2_DOWN_RPW`, `LOOPY_INKLING2_SMEM_KB`.
//!
//! All fused and unfused forms give the same bits (the fused kernels run the same arithmetic).
//!
//! Greedy decode takes the argmax of the soft-capped logits and the lower token id wins a tie,
//! the same rule as `loopy_core::greedy_argmax` over the logits of `SamplingMode::Logits`. The
//! LM head only computes the cap of a row whose raw logit can still win (`tanh` is monotone).
//!
//! The same kernels take 1 to 16 tokens. The arithmetic of a token does not depend on how many
//! tokens share a launch, so a verify window gives the same bits as single steps. At hidden size
//! 2304 a 16-token window does not fit the shared memory opt-in limit (about 99 KiB on sm_120),
//! so those launches stage the activations in chunks; chunk edges are multiples of 32 weight
//! units, so the per-lane order, and the bits, stay the same.
//!
//! # State layout
//!
//! Everything is indexed by absolute token position, never by "how many tokens ran". That makes
//! rollback free: `seq_len` is the only thing that moves, and later tokens overwrite the rows of
//! rejected ones.
//!
//! Per cache slot (one per layer visit, 48 for Inkling 2 Mini):
//! * `kv_k`, `kv_v`: f16 `[kv_cap][kv_dim]`. The row of position `p` is `p % kv_cap`.
//!   K rows hold the conv-filtered, clipped keys. V rows hold the conv-filtered, per-head
//!   normalized values. Sliding slots use `kv_cap = window + 32`, so a 16-token window that gets
//!   rejected cannot overwrite a key the next step still needs. Full slots start at
//!   `EngineConfig::initial_full_kv_capacity` and double on demand up to the context limit.
//! * `hist`: f32 `[32][conv_channels]`. Row `p % 32` holds the raw short-conv inputs of position
//!   `p`. Channel offsets are `Inkling2Config::conv_offsets`: K, V, attention output, FFN
//!   output. Kernels treat positions below zero as zeros, so `reset` only sets `seq_len = 0`.
//!
//! Per engine:
//! * `step`: `Ink2Step` (window start position, input tokens, greedy outputs). Kernels read the
//!   position from it, so one captured graph serves every position. The single-token graph also
//!   feeds its output token back as the next input and adds one to the position.
//! * `xs[v]`: the residual stream before visit `v` (`xs[0]` is the embedding output). All of
//!   them stay alive during a step because later loop passes read the prelude output and the
//!   output of the pass before.
//! * One normalized block buffer per "starts a block" visit. The residual mix reads them.
//! * Per-visit scratch (mix outputs, messages, controller outputs, Q/K/V, router logits, expert
//!   ids, weights, activations and down outputs) that every visit reuses.
//! * One state arena holds the scratch, `xs`, the block buffers and the conv history rings, in
//!   that order. An L2 persistence window covers it (clipped to the persist limit). The KV cache,
//!   logits and argmax partials live outside it.
//! * `sync`: u32 completion counters for the last-CTA handoffs. Every last CTA resets its
//!   counter, so launches in stream order share the buffer.
//!
//! # Prefill
//!
//! Prompts longer than 16 tokens run every token through the chunked tensor-core path in
//! `inkling2_prefill.rs`, which writes the KV rows and history rows above for every position.
//! `prefill` then runs the output mix and the LM head on the last token's rows and sets
//! `seq_len` to the prompt length, so decode continues as if the window path had run. Shorter
//! prompts, and models the fast kernels do not take, run the window path in chunks of 16 tokens
//! with the LM head on the last chunk only.

use std::sync::Arc;
use std::time::Instant;

use loopy_core::{
    Inkling2Config, Inkling2Visit, Sampler, SuffixDrafter, SuffixDrafterConfig, INKLING2_CTRL_FFN,
};
use loopy_cuda::inkling2::{
    self as k, Ink2ArgmaxArgs, Ink2AttnArgs, Ink2CtrlArgs, Ink2EmbedArgs, Ink2GemvArgs, Ink2Mat,
    Ink2MixArgs, Ink2MixCol, Ink2MixTail, Ink2MoeArgs, Ink2Seg, Ink2Step, Ink2TopK, Ink2TopkArgs,
    INK2_FMT_BF16, INK2_FMT_F32, INK2_GEMV_MIX_COLS, INK2_MAX_CONV, INK2_MAX_EXPERTS, INK2_MAX_GQA,
    INK2_MAX_STATES, INK2_MAX_TOK, INK2_MAX_TOPK, INK2_NO_COL, INK2_POST_ARGMAX,
    INK2_POST_CONV_RESID, INK2_POST_NONE, INK2_POST_SOFTCAP, INK2_POST_TOPK, INK2_SYNC_WORDS,
    INK2_TAIL_CTRL, INK2_TAIL_ROUTER,
};
use loopy_cuda::{
    CudaBuffer, CudaDevice, CudaEvent, CudaGraphExec, CudaStream, GraphCapture, PinnedHostBuffer,
};
use loopy_cuda::inkling2_attn::{self as ka, Ink2AttnSplitArgs};
use loopy_cuda::inkling2_mega::{self as km, Ink2MegaArgs, Ink2MegaVisit};

use crate::cuda::gemma4::{EngineConfig, ForwardWindowOutput, PrefillOutput, SamplingMode};
use crate::cuda::inkling2_prefill::{Inkling2FastPrefill, Inkling2PrefillSlot, PrefillTapChunk};
use crate::cuda::inkling2_weights::Inkling2Weights;
use crate::error::{EngineError, Result};
use crate::speculative::{GenerateConfig, GenerationOutput, SpecMode, SpecStats, StopReason};

/// Largest window one launch takes (input token plus 15 drafts).
pub const INKLING2_MAX_WINDOW: usize = INK2_MAX_TOK;

/// Rows of the conv history ring. Must be at least `window + conv_kernel - 1` plus the rollback
/// margin (see the module docs).
const HIST_ROWS: usize = 32;
/// Extra key rows of a sliding slot past the window.
const SWA_EXTRA_ROWS: usize = 2 * INK2_MAX_TOK;
/// Default cap on the context when `LOOPY_INKLING2_CTX` is not set. The model allows far more
/// than fits next to the weights, and full-attention slots cost 4 KiB per position each.
const DEFAULT_MAX_CONTEXT: usize = 32768;
const PIPE_SLOTS: usize = 8;
/// Completion counters (u32) in `Bufs::sync`. MoE down uses one per row group from 0.
const SYNC_WORDS: usize = 2 * INK2_SYNC_WORDS;
const SYNC_TOPK: usize = INK2_SYNC_WORDS;
const SYNC_HEAD: usize = INK2_SYNC_WORDS + 64;

const PROF_NAMES: [&str; 14] = [
    "embed",
    "mix",
    "ctrl_down",
    "ctrl_apply",
    "gemv_qkv",
    "attention",
    "gemv_attn_out",
    "gemv_router",
    "moe_gate_up",
    "moe_down",
    "lm_head",
    "argmax",
    "mix_tail_ctrl",
    "mix_tail_router",
];
const P_EMBED: usize = 0;
const P_MIX: usize = 1;
const P_CTRL_DOWN: usize = 2;
const P_CTRL_APPLY: usize = 3;
const P_QKV: usize = 4;
const P_ATTN: usize = 5;
const P_ATTN_OUT: usize = 6;
const P_ROUTER: usize = 7;
const P_GATE_UP: usize = 8;
const P_DOWN: usize = 9;
const P_HEAD: usize = 10;
const P_ARGMAX: usize = 11;
const P_MIX_CTRL: usize = 12;
const P_MIX_ROUTER: usize = 13;

fn env_flag(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(v) if !v.trim().is_empty() => v.trim() != "0",
        _ => default,
    }
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok().and_then(|v| v.trim().parse::<usize>().ok())
}

/// What the end of a step computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Head {
    /// Stop after the last layer. Prefill chunks that need no token use this.
    None,
    /// LM head with argmax on the device. `advance` also feeds the token back (single-token
    /// free-running decode).
    Argmax { advance: bool },
    /// LM head writing soft-capped logits for host sampling.
    Logits,
}

/// A range of the state arena.
#[derive(Clone, Copy)]
struct DevSpan {
    ptr: u64,
}

impl DevSpan {
    fn dev_ptr(&self) -> u64 {
        self.ptr
    }
}

/// Bump allocator over one zeroed device buffer (see "State layout").
struct Arena {
    base: u64,
    cap: usize,
    off: usize,
}

impl Arena {
    fn take(&mut self, bytes: usize, label: &str) -> Result<u64> {
        let off = self.off.next_multiple_of(256);
        if off + bytes > self.cap {
            return Err(EngineError::InvalidConfig(format!(
                "inkling2: state arena too small for {label} ({} + {bytes} > {})",
                off, self.cap
            )));
        }
        self.off = off + bytes;
        Ok(self.base + off as u64)
    }
}

struct SlotState {
    kv_k: Arc<CudaBuffer>,
    kv_v: Arc<CudaBuffer>,
    hist: DevSpan,
    is_swa: bool,
    kv_cap: usize,
}

/// Static data flow of one layer visit: which buffers it reads and writes.
struct VisitPlan {
    v: Inkling2Visit,
    x_in: u64,
    x_out: u64,
    /// Normalized blocks the attention mix sees, newest first.
    attn_states: Vec<u64>,
    /// Block buffer this visit fills with its normalized input, or 0.
    push: u64,
    /// Blocks the FFN mix sees (includes `push`), newest first.
    ffn_states: Vec<u64>,
    /// Blocks of the pass before, newest first, for the loop messages.
    bank: Vec<u64>,
    /// Output of the pass before.
    bank_out: u64,
}

#[derive(Clone, Copy, Default)]
struct Bufs {
    step: u64,
    mixed: [u64; 3],
    msg: [u64; 4],
    u_in: [u64; 3],
    ctrl_g: [u64; 4],
    x_mid: u64,
    ffn_mixed: u64,
    u_ffn: u64,
    q_raw: u64,
    k_raw: u64,
    v_raw: u64,
    r_raw: u64,
    sink: u64,
    gate_raw: u64,
    k_taps: u64,
    v_taps: u64,
    attn_out: u64,
    router_logits: u64,
    /// RMS scale of the FFN input per token, written by the router launch for gate/up.
    router_inv: u64,
    /// Selected experts `[t][topk]` (u32) and their weights (f32).
    topk_ids: u64,
    topk_w: u64,
    moe_act: u64,
    /// Down projection per selected expert `[t][topk][d]`.
    moe_y: u64,
    /// `SYNC_WORDS` u32 completion counters: MoE down row groups at 0, top-k at
    /// `SYNC_TOPK`, LM head at `SYNC_HEAD`.
    sync: u64,
    h_final: u64,
    part_val: u64,
    part_idx: u64,
    logits: u64,
}

/// Launch arguments of one visit, in launch order.
struct VisitArgs {
    mix_attn: Ink2MixArgs,
    ctrl_attn: Option<Ink2CtrlArgs>,
    qkv: Ink2GemvArgs,
    attn: Ink2AttnArgs,
    /// Split-K attention (`LOOPY_INKLING2_ATTN_SPLITK`, default on). None runs `attn`.
    attn_split: Option<Ink2AttnSplitArgs>,
    attn_out: Ink2GemvArgs,
    mix_ffn: Ink2MixArgs,
    ctrl_ffn: Option<Ink2CtrlArgs>,
    router: Ink2GemvArgs,
    /// Standalone selection after the router (`LOOPY_INKLING2_TOPK_ONCE=0`).
    topk: Option<Ink2TopkArgs>,
    moe: Ink2MoeArgs,
    /// QKV with the attention mix folded in (plain visits, `LOOPY_INKLING2_FUSE_QKV_MIX`).
    qkv_mix: Option<Ink2GemvArgs>,
    /// Fused launches (`LOOPY_INKLING2_FUSE`): the controller projections ride on the attention
    /// mix, and the FFN mix carries either the FFN controller projection or the router.
    tail_attn: Option<Ink2MixTail>,
    tail_ffn_ctrl: Option<Ink2MixTail>,
    tail_router: Option<Ink2MixTail>,
}

#[derive(Default)]
struct Profile {
    enabled: bool,
    ms: [f64; PROF_NAMES.len()],
    count: [u64; PROF_NAMES.len()],
}

pub struct CudaInkling2Engine {
    weights: Arc<Inkling2Weights>,
    config: EngineConfig,
    device: CudaDevice,
    stream: CudaStream,
    slots: Vec<SlotState>,
    plan: Vec<VisitPlan>,
    final_states: Vec<u64>,
    final_x: u64,
    xs: Vec<u64>,
    bufs: Bufs,
    step_buf: Arc<CudaBuffer>,
    scratch: Arc<CudaBuffer>,
    scratch_keys: usize,
    /// Split-K attention buffers (partials, counters). When set, the old kernel's logit scratch
    /// is not allocated.
    attn_splitk: Option<(Arc<CudaBuffer>, Arc<CudaBuffer>)>,
    part_stride: usize,
    full_cap: usize,
    max_context: usize,
    seq_len: usize,
    /// Greedy graphs by `(n_tok - 1) * 2 + has_head`.
    graphs: Vec<Option<CudaGraphExec>>,
    use_graph: bool,
    /// `LOOPY_INKLING2_FUSE` (default off, see the module doc): fold the controller projections
    /// and the router into the residual mix launches. Off runs every stage as its own launch.
    fuse: bool,
    /// `LOOPY_INKLING2_FUSE_QKV_MIX`: fold the attention mix of plain visits into the QKV GEMV.
    fuse_qkv_mix: bool,
    /// `LOOPY_INKLING2_FUSE_HEAD`: fold the output mix and argmax into the LM head launch.
    fuse_head: bool,
    /// `LOOPY_INKLING2_TOPK_ONCE`: the router launch selects the experts.
    topk_once: bool,
    /// `LOOPY_INKLING2_FUSE_CTRL`: the controller projections ride on the mix launches. Needs
    /// `fuse`.
    fuse_ctrl: bool,
    /// `LOOPY_INKLING2_FUSE_ROUTER`: the router rows ride on the FFN mix launch. Needs `fuse`.
    fuse_router: bool,
    /// L2 persist limit applied for the state arena window (0 = off).
    l2_persist_limit: u64,
    pipe: Option<(PinnedHostBuffer, Vec<CudaEvent>)>,
    pipe_depth: usize,
    profile: Profile,
    warmed_up: bool,
    /// Chunked tensor-core prefill for prompts longer than 16 tokens (`inkling2_prefill.rs`).
    pub fast_prefill: Inkling2FastPrefill,
    mega_enabled: bool,
    mega_dirty: bool,
    mega_bar: Arc<CudaBuffer>,
    mega_visits_buf: Arc<CudaBuffer>,
    mega_attn_part: Arc<CudaBuffer>,
    mega_max_ctas: u32,
    _owned: Vec<Arc<CudaBuffer>>,
}

/// Fusion switches of the decode step. `fuse` gates the others except `topk_once`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inkling2Fusion {
    /// Controller projections and router rows ride on the mix launches (`LOOPY_INKLING2_FUSE`).
    pub fuse: bool,
    /// Attention mix inside the QKV GEMV on plain visits (`LOOPY_INKLING2_FUSE_QKV_MIX`).
    pub qkv_mix: bool,
    /// Output mix, norm and argmax inside the LM head (`LOOPY_INKLING2_FUSE_HEAD`).
    pub head: bool,
    /// Expert selection inside the router launch (`LOOPY_INKLING2_TOPK_ONCE`).
    pub topk_once: bool,
}

impl Drop for CudaInkling2Engine {
    fn drop(&mut self) {
        if self.l2_persist_limit > 0 {
            let _ = self.stream.set_l2_persist(0, 0, 0.0);
            let _ = self.device.set_l2_persist_limit(0);
        }
    }
}

fn fill_states(col: &mut Ink2MixCol, states: &[u64]) {
    for (i, &s) in states.iter().enumerate() {
        col.states[i] = s;
    }
    col.n_states = states.len() as u32;
}

impl CudaInkling2Engine {
    pub fn new(weights: Arc<Inkling2Weights>, config: EngineConfig) -> Result<Self> {
        let cfg = weights.config().clone();
        let device = weights.device().clone();
        let d = cfg.hidden_size;
        let bad = |msg: String| Err(EngineError::InvalidConfig(msg));

        // Limits of the kernels in inkling2.cu.
        if !d.is_multiple_of(8) || d > 5888 {
            return bad(format!("inkling2: hidden size {d} must be a multiple of 8 and at most 5888"));
        }
        if !cfg.head_dim.is_multiple_of(8) || cfg.head_dim > 256 {
            return bad(format!("inkling2: head dim {} must be a multiple of 8 and at most 256", cfg.head_dim));
        }
        if cfg.gqa_group() > INK2_MAX_GQA {
            return bad(format!("inkling2: {} query heads per KV head, at most {INK2_MAX_GQA} supported", cfg.gqa_group()));
        }
        if cfg.conv_kernel > INK2_MAX_CONV {
            return bad(format!("inkling2: conv kernel {} exceeds {INK2_MAX_CONV}", cfg.conv_kernel));
        }
        if cfg.n_experts > INK2_MAX_EXPERTS || cfg.n_experts_used > INK2_MAX_TOPK {
            return bad(format!(
                "inkling2: {} experts with top {} exceeds {INK2_MAX_EXPERTS} and {INK2_MAX_TOPK}",
                cfg.n_experts, cfg.n_experts_used
            ));
        }
        if !cfg.expert_ff_dim.is_multiple_of(32) {
            return bad(format!("inkling2: expert width {} must be a multiple of 32", cfg.expert_ff_dim));
        }
        if cfg.rel_dim > 64 || cfg.loop_gate_rank > 8192 {
            return bad("inkling2: relative width or controller rank too large".into());
        }
        if cfg.sliding_window + SWA_EXTRA_ROWS > u32::MAX as usize / 2 {
            return bad("inkling2: sliding window too large".into());
        }

        let max_context = env_usize("LOOPY_INKLING2_CTX")
            .unwrap_or(DEFAULT_MAX_CONTEXT)
            .clamp(INK2_MAX_TOK, cfg.context_length.max(INK2_MAX_TOK));
        let full_cap = config.initial_full_kv_capacity.min(max_context).max(INK2_MAX_TOK);

        let stream = CudaStream::new()?;
        // Opt the kernels into the device's full shared memory before any launch or capture.
        k::init()?;
        let mut owned: Vec<Arc<CudaBuffer>> = Vec::new();
        let mut alloc = |bytes: usize, label: &str| -> Result<Arc<CudaBuffer>> {
            let buf = device.alloc_zeroed(bytes + 64, Some(label))?;
            owned.push(Arc::clone(&buf));
            Ok(buf)
        };
        let t = INK2_MAX_TOK;

        // State arena: scratch first (every visit touches it), then the streams and blocks, then
        // the conv history rings. A dry run of the scratch layout gives its size.
        let schedule = cfg.visit_schedule();
        let n_visits = schedule.len();
        let n_blocks = schedule.iter().filter(|v| v.starts_block).count();
        let item = |floats: usize| (t * floats.max(1) * 4 + 64).next_multiple_of(256);
        let hist_bytes = HIST_ROWS * cfg.conv_channels() * 4;
        let scratch_bytes = {
            let mut dry = Arena { base: 0, cap: usize::MAX, off: 0 };
            Self::alloc_scratch(&mut dry, &cfg)?;
            dry.off.next_multiple_of(256)
        };
        let arena_bytes = scratch_bytes
            + (n_visits + 1 + n_blocks) * item(d)
            + cfg.n_slots() * (hist_bytes + 64).next_multiple_of(256)
            + 256;
        let arena_buf = alloc(arena_bytes, "ink2.arena")?;
        let mut arena = Arena {
            base: arena_buf.dev_ptr(),
            cap: arena_bytes,
            off: 0,
        };
        let mut bufs = Self::alloc_scratch(&mut arena, &cfg)?;
        let mut fbuf = |floats: usize, label: &str| -> Result<u64> { arena.take(t * floats * 4 + 64, label) };

        let mut xs = Vec::with_capacity(n_visits + 1);
        for _ in 0..=n_visits {
            xs.push(fbuf(d, "ink2.xs")?);
        }

        // Walk the schedule once the way llama.cpp builds its graph and record, per visit, the
        // block buffers and streams it touches.
        let mut blocks: Vec<u64> = Vec::new();
        let mut prelude_x = 0u64;
        let mut prelude_len = 0usize;
        let mut bank: Vec<u64> = Vec::new();
        let mut bank_out = 0u64;
        let mut cur_x = xs[0];
        let mut plan = Vec::with_capacity(n_visits);
        for v in &schedule {
            if cfg.has_loop() && v.phys == cfg.loop_start && v.pass == 0 {
                prelude_x = cur_x;
                prelude_len = blocks.len();
            }
            if v.resets_to_prelude {
                bank = blocks[(prelude_len + 1).min(blocks.len())..].to_vec();
                bank_out = cur_x;
                cur_x = prelude_x;
                blocks.truncate(prelude_len);
            }
            let newest_first = |b: &[u64]| -> Vec<u64> { b.iter().rev().copied().collect() };
            let attn_states = newest_first(&blocks);
            let push = if v.starts_block {
                let b = fbuf(d, "ink2.block")?;
                blocks.push(b);
                b
            } else {
                0
            };
            let ffn_states = newest_first(&blocks);
            if ffn_states.len() > INK2_MAX_STATES || bank.len() > INK2_MAX_STATES {
                return bad(format!(
                    "inkling2: more than {INK2_MAX_STATES} residual blocks are visible at visit {}",
                    v.visit
                ));
            }
            let x_out = xs[v.visit + 1];
            plan.push(VisitPlan {
                v: *v,
                x_in: cur_x,
                x_out,
                attn_states,
                push,
                ffn_states,
                bank: if v.has_messages { newest_first(&bank) } else { Vec::new() },
                bank_out: if v.has_messages { bank_out } else { 0 },
            });
            if v.has_messages && weights.layers[v.phys].loop_w.is_none() {
                return bad(format!("inkling2: layer {} has no loop controller weights", v.phys));
            }
            cur_x = x_out;
        }
        let final_states: Vec<u64> = blocks.iter().rev().copied().collect();
        let final_x = cur_x;

        let kv_dim = cfg.kv_dim();
        let part_stride = cfg.vocab_size_unpadded.div_ceil(8) + 8;
        bufs.part_val = alloc(t * part_stride * 4, "ink2.part_val")?.dev_ptr();
        bufs.part_idx = alloc(t * part_stride * 4, "ink2.part_idx")?.dev_ptr();
        bufs.logits = alloc(t * cfg.vocab_size_unpadded * 4, "ink2.logits")?.dev_ptr();
        bufs.sync = alloc(SYNC_WORDS * 4, "ink2.sync")?.dev_ptr();
        let step_buf = alloc(std::mem::size_of::<Ink2Step>(), "ink2.step")?;
        bufs.step = step_buf.dev_ptr();

        let mut slots = Vec::with_capacity(cfg.n_slots());
        for slot in 0..cfg.n_slots() {
            let is_swa = cfg.layer_is_swa[cfg.layer_phys(slot)];
            let kv_cap = if is_swa { cfg.sliding_window + SWA_EXTRA_ROWS } else { full_cap };
            slots.push(SlotState {
                kv_k: alloc(kv_cap * kv_dim * 2, "ink2.kv_k")?,
                kv_v: alloc(kv_cap * kv_dim * 2, "ink2.kv_v")?,
                hist: DevSpan {
                    ptr: arena.take(hist_bytes + 64, "ink2.hist")?,
                },
                is_swa,
                kv_cap,
            });
        }
        // LOOPY_INKLING2_ATTN_SPLITK=0 keeps the old one-CTA-per-head kernel and its logit
        // scratch, which grows with the context. The split-K kernel needs fixed buffers only.
        let attn_splitk = if env_flag("LOOPY_INKLING2_ATTN_SPLITK", true)
            && ka::split_supported(cfg.head_dim, cfg.n_heads, cfg.n_kv_heads, cfg.rel_dim)
        {
            let part = device.alloc_zeroed(ka::part_bytes(cfg.n_heads, cfg.head_dim) + 64, Some("ink2.attn_part"))?;
            let counters = device.alloc_zeroed(ka::counter_bytes(cfg.n_kv_heads) + 64, Some("ink2.attn_counters"))?;
            Some((part, counters))
        } else {
            None
        };
        let scratch_keys = if attn_splitk.is_some() { 0 } else { full_cap.max(cfg.sliding_window) };
        let scratch = device.alloc_zeroed(t * cfg.n_heads * scratch_keys * 4 + 64, Some("ink2.attn_scratch"))?;

        let profile = Profile {
            enabled: config.profile || env_flag("LOOPY_INKLING2_PROFILE", false),
            ..Profile::default()
        };
        let use_graph = env_flag("LOOPY_INKLING2_GRAPH", true) && !profile.enabled;
        let pipe_depth = env_usize("LOOPY_INKLING2_PIPE_DEPTH").unwrap_or(3).clamp(1, PIPE_SLOTS);
        let mut graphs = Vec::with_capacity(2 * INK2_MAX_TOK);
        graphs.resize_with(2 * INK2_MAX_TOK, || None);

        // L2 persistence over the state arena (LOOPY_INKLING2_L2_PERSIST=0 turns it off). The
        // window is a stream attribute, so captured graphs carry it too.
        let arena_used = arena.off as u64;
        let mut l2_persist_limit = 0u64;
        if env_flag("LOOPY_INKLING2_L2_PERSIST", true) {
            let want = env_usize("LOOPY_INKLING2_L2_PERSIST_MB").unwrap_or(64) as u64 * 1024 * 1024;
            l2_persist_limit = device.set_l2_persist_limit(want.min(arena_used)).unwrap_or(0);
            if l2_persist_limit > 0 {
                let win = arena_used.min(l2_persist_limit);
                if stream.set_l2_persist(arena.base, win, 1.0).is_err() {
                    let _ = device.set_l2_persist_limit(0);
                    l2_persist_limit = 0;
                }
            }
            if std::env::var_os("LOOPY_VERBOSE").is_some() {
                eprintln!(
                    "[loopy] inkling2 state arena {:.1} MiB, L2 persist window {:.1} MiB",
                    arena_used as f64 / (1024.0 * 1024.0),
                    arena_used.min(l2_persist_limit) as f64 / (1024.0 * 1024.0)
                );
            }
        }

        let fast_prefill = Inkling2FastPrefill::new(&weights);
        let mega_bar = alloc(64, "ink2.mega_bar")?;
        let mega_visits_buf =
            alloc(n_visits * std::mem::size_of::<Ink2MegaVisit>(), "ink2.mega_visits")?;
        let mega_attn_part = alloc(ka::part_bytes(cfg.n_heads, cfg.head_dim), "ink2.mega_attn_part")?;

        let mut engine = Self {
            weights,
            config,
            device,
            stream,
            slots,
            plan,
            final_states,
            final_x,
            xs,
            bufs,
            step_buf,
            scratch,
            scratch_keys,
            attn_splitk,
            part_stride,
            full_cap,
            max_context,
            seq_len: 0,
            graphs,
            use_graph,
            fuse: env_flag("LOOPY_INKLING2_FUSE", false),
            fuse_qkv_mix: env_flag("LOOPY_INKLING2_FUSE_QKV_MIX", true),
            fuse_head: env_flag("LOOPY_INKLING2_FUSE_HEAD", true),
            topk_once: env_flag("LOOPY_INKLING2_TOPK_ONCE", true),
            fuse_ctrl: env_flag("LOOPY_INKLING2_FUSE_CTRL", true),
            fuse_router: env_flag("LOOPY_INKLING2_FUSE_ROUTER", true),
            l2_persist_limit,
            pipe: None,
            pipe_depth,
            profile,
            warmed_up: false,
            fast_prefill,
            mega_enabled: env_flag("LOOPY_INKLING2_MEGA", false),
            mega_dirty: true,
            mega_bar,
            mega_visits_buf,
            mega_attn_part,
            mega_max_ctas: 0,
            _owned: owned,
        };
        let cfg_ref = engine.weights.config();
        if cfg_ref.head_dim <= 128 && cfg_ref.rel_dim <= 16 && cfg_ref.hidden_size.is_multiple_of(32) {
            let probe = engine.build_mega_args(true);
            if let Ok(cap) = km::max_ctas(&probe) {
                let req = env_usize("LOOPY_INKLING2_MEGA_CTAS").unwrap_or(0) as u32;
                engine.mega_max_ctas = if req > 0 { req.min(cap) } else { cap };
            }
        }
        Ok(engine)
    }

    /// Per-visit scratch in the state arena. Also run on a dry arena to size it.
    fn alloc_scratch(arena: &mut Arena, cfg: &Inkling2Config) -> Result<Bufs> {
        let t = INK2_MAX_TOK;
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let topk = cfg.n_experts_used;
        let mut f = |floats: usize, label: &str| arena.take(t * floats.max(1) * 4 + 64, label);
        let mut b = Bufs::default();
        for c in 0..3 {
            b.mixed[c] = f(d, "ink2.mixed")?;
            b.u_in[c] = f(d, "ink2.u_in")?;
        }
        for c in 0..4 {
            b.msg[c] = f(d, "ink2.msg")?;
            b.ctrl_g[c] = f(cfg.loop_gate_rank, "ink2.ctrl_g")?;
        }
        b.x_mid = f(d, "ink2.x_mid")?;
        b.ffn_mixed = f(d, "ink2.ffn_mixed")?;
        b.u_ffn = f(d, "ink2.u_ffn")?;
        b.q_raw = f(q_dim, "ink2.q")?;
        b.k_raw = f(kv_dim, "ink2.k")?;
        b.v_raw = f(kv_dim, "ink2.v")?;
        b.r_raw = f(cfg.rel_proj_dim(), "ink2.r")?;
        b.sink = f(cfg.n_heads, "ink2.sink")?;
        b.gate_raw = f(q_dim, "ink2.gate")?;
        b.k_taps = f(cfg.conv_proj_dim(), "ink2.k_taps")?;
        b.v_taps = f(cfg.conv_proj_dim(), "ink2.v_taps")?;
        b.attn_out = f(q_dim, "ink2.attn_out")?;
        b.router_logits = f(cfg.n_experts, "ink2.router")?;
        b.router_inv = f(1, "ink2.router_inv")?;
        b.topk_ids = f(topk, "ink2.topk_ids")?;
        b.topk_w = f(topk, "ink2.topk_w")?;
        b.moe_act = f(topk * cfg.expert_ff_dim, "ink2.moe_act")?;
        b.moe_y = f(topk * d, "ink2.moe_y")?;
        b.h_final = f(d, "ink2.h_final")?;
        Ok(b)
    }

    /// Expert selection outputs of a visit (the router launch or the standalone top-k fills them).
    fn topk_spec(&self, lw: &crate::cuda::inkling2_weights::Inkling2LayerWeights) -> Ink2TopK {
        let cfg = self.weights.config();
        Ink2TopK {
            sel_bias: lw.sel_bias,
            ids: self.bufs.topk_ids,
            w: self.bufs.topk_w,
            counter: self.bufs.sync + (SYNC_TOPK * 4) as u64,
            n_exp: cfg.n_experts as u32,
            topk: cfg.n_experts_used as u32,
            w_scale: cfg.expert_weights_scale,
            pad: 0,
        }
    }

    pub fn weights(&self) -> &Arc<Inkling2Weights> {
        &self.weights
    }

    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    pub fn model_config(&self) -> &Inkling2Config {
        self.weights.config()
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Inkling 2 has no draft head.
    pub fn has_mtp(&self) -> bool {
        false
    }

    /// Largest sequence this engine instance accepts (`LOOPY_INKLING2_CTX`, capped by the model).
    pub fn max_context(&self) -> usize {
        self.max_context
    }

    /// Captures the single-token decode graph and, on a fresh engine, runs it once so the first
    /// timed step does not pay one-time costs.
    pub fn warmup(&mut self) -> Result<()> {
        if self.warmed_up {
            return Ok(());
        }
        if self.use_graph {
            self.ensure_graph(1, Head::Argmax { advance: true })?;
            if self.seq_len == 0 {
                self.upload_step(0, &[0])?;
                self.run_step(1, Head::Argmax { advance: true })?;
            }
        }
        self.stream.synchronize()?;
        self.warmed_up = true;
        Ok(())
    }

    /// Forgets the sequence. State rows are indexed by position and positions below zero read as
    /// zeros, so nothing on the device needs clearing.
    pub fn reset(&mut self) -> Result<()> {
        self.stream.synchronize()?;
        self.seq_len = 0;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Profiling
    // -----------------------------------------------------------------------

    /// With profiling on, every launch is followed by a stream sync and timed. Graphs are off.
    pub fn set_profile(&mut self, enabled: bool) {
        self.profile.enabled = enabled;
        if enabled {
            self.use_graph = false;
        } else {
            self.use_graph = env_flag("LOOPY_INKLING2_GRAPH", true);
        }
    }

    /// Turns the CUDA graphs on or off. Off launches every kernel directly, which gives the
    /// same tokens and is the path the profiler uses.
    pub fn set_graph_enabled(&mut self, enabled: bool) {
        self.use_graph = enabled && !self.profile.enabled;
    }

    /// Whether the 170-CTA persistent decode megakernel (`LOOPY_INKLING2_MEGA`) is enabled.
    pub fn mega_enabled(&self) -> bool {
        self.mega_enabled && self.mega_max_ctas > 0
    }

    /// Toggles the persistent single-token decode megakernel and invalidates captured graphs.
    pub fn set_mega_enabled(&mut self, enabled: bool) {
        if self.mega_enabled != enabled {
            self.mega_enabled = enabled;
            self.mega_dirty = true;
            for g in self.graphs.iter_mut() {
                *g = None;
            }
        }
    }

    /// Turns the fused mix launches on or off (see the module docs). Captured graphs are
    /// dropped because they hold the old launch list.
    pub fn set_fuse_enabled(&mut self, enabled: bool) {
        if self.fuse != enabled {
            self.fuse = enabled;
            for g in self.graphs.iter_mut() {
                *g = None;
            }
        }
    }

    /// Current fusion switches (see the module docs).
    pub fn fusion(&self) -> Inkling2Fusion {
        Inkling2Fusion {
            fuse: self.fuse,
            qkv_mix: self.fuse_qkv_mix,
            head: self.fuse_head,
            topk_once: self.topk_once,
        }
    }

    /// Sets every fusion switch. Captured graphs are dropped. All settings give the same bits.
    pub fn set_fusion(&mut self, f: Inkling2Fusion) {
        if f != self.fusion() {
            self.fuse = f.fuse;
            self.fuse_qkv_mix = f.qkv_mix;
            self.fuse_head = f.head;
            self.topk_once = f.topk_once;
            for g in self.graphs.iter_mut() {
                *g = None;
            }
        }
    }

    pub fn reset_profile(&mut self) {
        self.profile.ms = [0.0; PROF_NAMES.len()];
        self.profile.count = [0; PROF_NAMES.len()];
    }

    /// Per kernel kind: name, launches, total milliseconds.
    pub fn profile_rows(&self) -> Vec<(&'static str, u64, f64)> {
        (0..PROF_NAMES.len())
            .map(|i| (PROF_NAMES[i], self.profile.count[i], self.profile.ms[i]))
            .collect()
    }

    pub fn profile_table(&self) -> String {
        let total: f64 = self.profile.ms.iter().sum();
        let mut out = String::from("kernel            launches      ms      %\n");
        for (name, count, ms) in self.profile_rows() {
            let pct = if total > 0.0 { 100.0 * ms / total } else { 0.0 };
            out.push_str(&format!("{name:<16} {count:>9} {ms:>7.2} {pct:>6.1}\n"));
        }
        out.push_str(&format!("total                      {total:>7.2}\n"));
        out
    }

    fn run<F>(&mut self, kind: usize, f: F) -> Result<()>
    where
        F: FnOnce(&CudaStream) -> loopy_cuda::Result<()>,
    {
        if self.profile.enabled {
            let t0 = Instant::now();
            f(&self.stream)?;
            self.stream.synchronize()?;
            self.profile.ms[kind] += t0.elapsed().as_secs_f64() * 1000.0;
            self.profile.count[kind] += 1;
        } else {
            f(&self.stream)?;
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Launch arguments
    // -----------------------------------------------------------------------

    fn visit_args(&self, vi: usize, n: u32) -> VisitArgs {
        let cfg = self.weights.config();
        let p = &self.plan[vi];
        let lw = &self.weights.layers[p.v.phys];
        let b = &self.bufs;
        let slot = &self.slots[p.v.slot];
        let d = cfg.hidden_size as u32;
        let row = (cfg.hidden_size * 4) as u64;
        let kv_dim = cfg.kv_dim() as u32;
        let conv_k = cfg.conv_kernel as u32;
        let hist_stride = cfg.conv_channels() as u32;
        let rank = cfg.loop_gate_rank as u32;
        let eps = cfg.rms_norm_eps;
        let lp = if p.v.has_messages { lw.loop_w } else { None };

        // Attention mix. Loop passes add the four message columns to the same launch.
        let mut mix_attn = Ink2MixArgs {
            n_tok: n,
            d,
            eps_post: eps,
            ..Ink2MixArgs::default()
        };
        let nq = lw.n_attn_queries.max(1) as usize;
        for c in 0..nq {
            let col = &mut mix_attn.col[c];
            fill_states(col, &p.attn_states);
            col.cur = p.x_in;
            col.query = if lw.n_attn_queries > 0 { lw.attn_res_query + c as u64 * row } else { 0 };
            col.out = b.mixed[c];
            col.push = if c == 0 { p.push } else { 0 };
        }
        let mut n_col = nq;
        if let Some(lp) = lp {
            for c in 0..4 {
                let col = &mut mix_attn.col[n_col + c];
                fill_states(col, &p.bank);
                col.cur = p.bank_out;
                col.query = lp.msg_query + c as u64 * row;
                col.out = b.msg[c];
            }
            n_col += 4;
        }
        mix_attn.n_col = n_col as u32;

        // Q, K and V inputs: one mixed stream on sliding layers and layer 0, three on full layers.
        let mut inp = [b.mixed[0]; 3];
        if lw.n_attn_queries == 3 {
            inp = b.mixed;
        }
        let ctrl_attn = lp.map(|lp| {
            let mut a = Ink2CtrlArgs {
                n_ctrl: 3,
                n_tok: n,
                d,
                rank,
                ..Ink2CtrlArgs::default()
            };
            for (j, &cur_ptr) in inp.iter().enumerate() {
                a.w_down[j] = lp.down[j];
                a.w_gain[j] = lp.gain_t[j];
                a.w_forget[j] = lp.forget_t[j];
                a.cur[j] = cur_ptr;
                a.msg[j] = b.msg[j];
                a.g[j] = b.ctrl_g[j];
                a.out[j] = b.u_in[j];
            }
            a
        });
        if ctrl_attn.is_some() {
            inp = b.u_in;
        }

        let seg = |w: Ink2Mat, x: u64, gamma: u64, out: u64| Ink2Seg {
            w,
            x,
            gamma,
            out,
            norm: u32::from(gamma != 0),
            out_stride: w.n_rows,
            ..Ink2Seg::default()
        };
        let mut qkv = Ink2GemvArgs {
            n_tok: n,
            x_stride: d,
            post: INK2_POST_NONE,
            eps,
            ..Ink2GemvArgs::default()
        };
        qkv.seg[0] = seg(lw.wq, inp[0], lw.inp_norm[0], b.q_raw);
        qkv.seg[1] = seg(lw.gate, inp[0], lw.inp_norm[0], b.gate_raw);
        qkv.seg[2] = seg(lw.wk, inp[1], lw.inp_norm[1], b.k_raw);
        qkv.seg[3] = seg(lw.wv, inp[2], lw.inp_norm[2], b.v_raw);
        qkv.seg[4] = seg(lw.rel, inp[0], lw.inp_norm[0], b.r_raw);
        qkv.seg[5] = seg(lw.sink, inp[0], lw.inp_norm[0], b.sink);
        qkv.n_seg = 6;
        let mut k_taps = 0u64;
        let mut v_taps = 0u64;
        if let (Some(kp), Some(vp)) = (lw.k_conv_proj, lw.v_conv_proj) {
            qkv.seg[6] = seg(kp, inp[1], lw.inp_norm[1], b.k_taps);
            qkv.seg[7] = seg(vp, inp[2], lw.inp_norm[2], b.v_taps);
            qkv.n_seg = 8;
            k_taps = b.k_taps;
            v_taps = b.v_taps;
        }
        let dynamic = k_taps != 0;

        // Plain visits: the QKV launch computes the attention mix itself. Segment inputs that
        // read mixed column c read mix column c of the launch instead.
        let qkv_mix = if lp.is_none() && self.fuse && self.fuse_qkv_mix && nq <= INK2_GEMV_MIX_COLS {
            let mut f = qkv;
            for c in 0..nq {
                f.mix[c] = mix_attn.col[c];
            }
            for sg in f.seg.iter_mut().take(f.n_seg as usize) {
                if let Some(c) = (0..nq).find(|&c| sg.x == b.mixed[c]) {
                    sg.mix_col = c as u32 + 1;
                }
            }
            Some(f)
        } else {
            None
        };

        let attn = Ink2AttnArgs {
            st: b.step,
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
            kv_k: slot.kv_k.dev_ptr(),
            kv_v: slot.kv_v.dev_ptr(),
            hist: slot.hist.dev_ptr(),
            scratch: self.scratch.dev_ptr(),
            out: b.attn_out,
            n_tok: n,
            n_heads: cfg.n_heads as u32,
            n_kv_heads: cfg.n_kv_heads as u32,
            head_dim: cfg.head_dim as u32,
            rel_dim: cfg.rel_dim as u32,
            extent: lw.rel_extent,
            window: if slot.is_swa { cfg.sliding_window as u32 } else { 0 },
            kv_cap: slot.kv_cap as u32,
            hist_rows: HIST_ROWS as u32,
            hist_stride,
            k_off: 0,
            v_off: kv_dim,
            conv_k,
            is_full: u32::from(!slot.is_swa),
            scratch_keys: self.scratch_keys as u32,
            pad: 0,
            qk_clip: cfg.qk_clip,
            rel_clip_t: cfg.rel_clip,
            eps,
            kq_scale: 1.0 / (cfg.head_dim as f32).sqrt(),
            conv_scale: cfg.conv_out_scale(dynamic),
            inv_log_floor: 1.0f32 / cfg.log_scale_floor as f32,
            log_alpha: cfg.log_scale_alpha,
            pad2: 0.0,
        };
        let attn_split = self.attn_splitk.as_ref().map(|(part, counters)| Ink2AttnSplitArgs {
            base: attn,
            part: part.dev_ptr(),
            counters: counters.dev_ptr(),
        });

        let mut attn_out = Ink2GemvArgs {
            n_seg: 1,
            n_tok: n,
            x_stride: cfg.q_dim() as u32,
            post: INK2_POST_CONV_RESID,
            st: b.step,
            conv_w: lw.attn_post_conv,
            hist: slot.hist.dev_ptr(),
            resid: if p.v.starts_block { 0 } else { p.x_in },
            conv_k,
            hist_rows: HIST_ROWS as u32,
            hist_stride,
            hist_off: 2 * kv_dim,
            eps,
            conv_scale: cfg.conv_out_scale(false),
            ..Ink2GemvArgs::default()
        };
        attn_out.seg[0] = seg(lw.wo, b.attn_out, 0, b.x_mid);

        let mut mix_ffn = Ink2MixArgs {
            n_col: 1,
            n_tok: n,
            d,
            eps_post: eps,
            ..Ink2MixArgs::default()
        };
        {
            let col = &mut mix_ffn.col[0];
            fill_states(col, &p.ffn_states);
            col.cur = b.x_mid;
            col.query = lw.ffn_res_query;
            col.out = b.ffn_mixed;
        }
        let ctrl_ffn = lp.map(|lp| {
            let mut a = Ink2CtrlArgs {
                n_ctrl: 1,
                n_tok: n,
                d,
                rank,
                ..Ink2CtrlArgs::default()
            };
            a.w_down[0] = lp.down[INKLING2_CTRL_FFN];
            a.w_gain[0] = lp.gain_t[INKLING2_CTRL_FFN];
            a.w_forget[0] = lp.forget_t[INKLING2_CTRL_FFN];
            a.cur[0] = b.ffn_mixed;
            a.msg[0] = b.msg[INKLING2_CTRL_FFN];
            a.g[0] = b.ctrl_g[INKLING2_CTRL_FFN];
            a.out[0] = b.u_ffn;
            a
        });
        let ffn_in = if ctrl_ffn.is_some() { b.u_ffn } else { b.ffn_mixed };

        let tk = self.topk_spec(lw);
        let mut router = Ink2GemvArgs {
            n_seg: 1,
            n_tok: n,
            x_stride: d,
            post: if self.topk_once { INK2_POST_TOPK } else { INK2_POST_NONE },
            topk: if self.topk_once { tk } else { Ink2TopK::default() },
            eps,
            ..Ink2GemvArgs::default()
        };
        router.seg[0] = seg(lw.router, ffn_in, lw.ffn_norm, b.router_logits);
        router.inv_out = b.router_inv;
        let topk = (!self.topk_once).then_some(Ink2TopkArgs {
            logits: b.router_logits,
            topk: tk,
            n_tok: n,
            pad: 0,
        });

        let mut moe = Ink2MoeArgs {
            st: b.step,
            ids: b.topk_ids,
            wts: b.topk_w,
            gate_up: lw.gate_up,
            down: lw.down,
            x: ffn_in,
            gamma: lw.ffn_norm,
            act: b.moe_act,
            ybuf: b.moe_y,
            counter: b.sync,
            conv_w: lw.ffn_post_conv,
            hist: slot.hist.dev_ptr(),
            resid: b.x_mid,
            out: p.x_out,
            n_tok: n,
            n_exp: cfg.n_experts as u32,
            topk: cfg.n_experts_used as u32,
            d,
            ff: cfg.expert_ff_dim as u32,
            conv_k,
            hist_rows: HIST_ROWS as u32,
            hist_stride,
            hist_off: 2 * kv_dim + d,
            eps,
            situ_beta: cfg.situ_beta,
            situ_linear_beta: cfg.situ_linear_beta,
            conv_scale: cfg.conv_out_scale(false),
            ..Ink2MoeArgs::default()
        };

        // Fused forms. The row CTAs redo the mix they need, so `mix_attn` and `mix_ffn` stay as
        // they are and still write the mixed vectors and messages for the later launches.
        let tail_attn = lp.map(|lp| {
            let mut tl = Ink2MixTail {
                mode: INK2_TAIL_CTRL,
                n_job: 3,
                n_rows: rank,
                ..Ink2MixTail::default()
            };
            for j in 0..3 {
                tl.w[j] = lp.down[j];
                tl.out[j] = b.ctrl_g[j];
                // Same inputs as `ctrl_attn`: mixed column j (column 0 when the layer has one
                // query or none) and message column j, which follows the mixed columns.
                tl.a_col[j] = if lw.n_attn_queries == 3 { j as u32 } else { 0 };
                tl.b_col[j] = (nq + j) as u32;
            }
            tl
        });
        let tail_ffn_ctrl = lp.map(|lp| {
            let mut tl = Ink2MixTail {
                mode: INK2_TAIL_CTRL,
                n_job: 1,
                n_rows: rank,
                ..Ink2MixTail::default()
            };
            tl.w[0] = lp.down[INKLING2_CTRL_FFN];
            tl.out[0] = b.ctrl_g[INKLING2_CTRL_FFN];
            tl.a_col[0] = 0;
            tl.b_col[0] = INK2_NO_COL;
            tl.b_buf[0] = b.msg[INKLING2_CTRL_FFN];
            tl
        });
        let float_router = lw.router.fmt == INK2_FMT_F32 || lw.router.fmt == INK2_FMT_BF16;
        let tail_router = if lp.is_none() && float_router {
            let mut tl = Ink2MixTail {
                mode: INK2_TAIL_ROUTER,
                n_job: 1,
                n_rows: lw.router.n_rows,
                gamma: lw.ffn_norm,
                topk: if self.topk_once { tk } else { Ink2TopK::default() },
                eps,
                ..Ink2MixTail::default()
            };
            tl.w[0] = lw.router;
            tl.out[0] = b.router_logits;
            tl.a_col[0] = 0;
            tl.b_col[0] = INK2_NO_COL;
            Some(tl)
        } else {
            None
        };
        // Gate/up reuses the router's norm scale unless the router rides on the FFN mix launch
        // (the forward loop's fused router branch), which does not write it.
        if !(self.fuse && self.fuse_router && ctrl_ffn.is_none() && tail_router.is_some()) {
            moe.xinv = b.router_inv;
        }

        VisitArgs {
            mix_attn,
            ctrl_attn,
            qkv,
            attn,
            attn_split,
            attn_out,
            mix_ffn,
            ctrl_ffn,
            router,
            topk,
            moe,
            qkv_mix,
            tail_attn,
            tail_ffn_ctrl,
            tail_router,
        }
    }

    fn build_mega_visits(&self) -> Vec<Ink2MegaVisit> {
        let cfg = self.weights.config();
        let mut out = Vec::with_capacity(self.plan.len());
        for p in &self.plan {
            let lw = &self.weights.layers[p.v.phys];
            let slot = &self.slots[p.v.slot];
            let mut v = Ink2MegaVisit {
                x_in: p.x_in,
                x_out: p.x_out,
                push: p.push,
                attn_res_query: lw.attn_res_query,
                ffn_res_query: lw.ffn_res_query,
                bank_out: p.bank_out,
                inp_norm: lw.inp_norm,
                q_clip: lw.q_clip,
                rel_clip: lw.rel_clip,
                rel_bias: lw.rel_bias,
                k_conv_w: lw.k_conv,
                v_conv_w: lw.v_conv,
                attn_post_conv: lw.attn_post_conv,
                ffn_post_conv: lw.ffn_post_conv,
                kv_k: slot.kv_k.dev_ptr(),
                kv_v: slot.kv_v.dev_ptr(),
                hist: slot.hist.dev_ptr(),
                ffn_norm: lw.ffn_norm,
                sel_bias: lw.sel_bias,
                wq: lw.wq,
                wk: lw.wk,
                wv: lw.wv,
                wo: lw.wo,
                gate: lw.gate,
                sink: lw.sink,
                rel: lw.rel,
                k_conv_proj: lw.k_conv_proj.unwrap_or_default(),
                v_conv_proj: lw.v_conv_proj.unwrap_or_default(),
                router: lw.router,
                gate_up: lw.gate_up,
                down: lw.down,
                n_attn_states: p.attn_states.len() as u32,
                n_attn_queries: lw.n_attn_queries,
                n_ffn_states: p.ffn_states.len() as u32,
                n_bank: p.bank.len() as u32,
                is_full: u32::from(!slot.is_swa),
                window: if slot.is_swa { cfg.sliding_window as u32 } else { 0 },
                kv_cap: slot.kv_cap as u32,
                rel_extent: lw.rel_extent,
                starts_block: u32::from(p.v.starts_block),
                ..Ink2MegaVisit::default()
            };
            for (i, &s) in p.attn_states.iter().enumerate() {
                v.attn_states[i] = s;
            }
            for (i, &s) in p.ffn_states.iter().enumerate() {
                v.ffn_states[i] = s;
            }
            for (i, &s) in p.bank.iter().enumerate() {
                v.bank[i] = s;
            }
            if p.v.has_messages {
                if let Some(lp) = lw.loop_w {
                    v.has_ctrl = 1;
                    v.msg_query = lp.msg_query;
                    v.ctrl_down = lp.down;
                    v.ctrl_gain = lp.gain_t;
                    v.ctrl_forget = lp.forget_t;
                }
            }
            out.push(v);
        }
        out
    }

    fn build_mega_args(&self, advance: bool) -> Ink2MegaArgs {
        let cfg = self.weights.config();
        let b = &self.bufs;
        let mut final_states = [0u64; INK2_MAX_STATES];
        for (i, &s) in self.final_states.iter().enumerate() {
            final_states[i] = s;
        }
        Ink2MegaArgs {
            token_embd: self.weights.token_embd,
            output: self.weights.output,
            st: b.step,
            bar: self.mega_bar.dev_ptr(),
            visits: self.mega_visits_buf.dev_ptr(),
            token_norm: self.weights.token_norm,
            output_norm: self.weights.output_norm,
            output_res_query: self.weights.output_res_query,
            final_x: self.final_x,
            final_states,
            xs0: self.xs[0],
            mixed: b.mixed,
            msg: b.msg,
            u_in: b.u_in,
            ctrl_g: b.ctrl_g,
            x_mid: b.x_mid,
            ffn_mixed: b.ffn_mixed,
            u_ffn: b.u_ffn,
            q_raw: b.q_raw,
            k_raw: b.k_raw,
            v_raw: b.v_raw,
            r_raw: b.r_raw,
            sink: b.sink,
            gate_raw: b.gate_raw,
            k_taps: b.k_taps,
            v_taps: b.v_taps,
            attn_out: b.attn_out,
            attn_part: self.mega_attn_part.dev_ptr(),
            router_logits: b.router_logits,
            router_inv: b.router_inv,
            topk_ids: b.topk_ids,
            topk_w: b.topk_w,
            moe_act: b.moe_act,
            h_final: b.h_final,
            part_val: b.part_val,
            part_idx: b.part_idx,
            n_final_states: self.final_states.len() as u32,
            n_visits: self.plan.len() as u32,
            d: cfg.hidden_size as u32,
            n_heads: cfg.n_heads as u32,
            n_kv_heads: cfg.n_kv_heads as u32,
            head_dim: cfg.head_dim as u32,
            rel_dim: cfg.rel_dim as u32,
            conv_k: cfg.conv_kernel as u32,
            hist_rows: HIST_ROWS as u32,
            hist_stride: cfg.conv_channels() as u32,
            rank: cfg.loop_gate_rank as u32,
            n_exp: cfg.n_experts as u32,
            topk: cfg.n_experts_used as u32,
            ff: cfg.expert_ff_dim as u32,
            n_final_out: cfg.vocab_size_unpadded as u32,
            part_stride: self.part_stride as u32,
            advance: u32::from(advance),
            max_ctas: self.mega_max_ctas,
            eps: cfg.rms_norm_eps,
            qk_clip: cfg.qk_clip,
            rel_clip_t: cfg.rel_clip,
            kq_scale: 1.0 / (cfg.head_dim as f32).sqrt(),
            conv_scale_static: cfg.conv_out_scale(false),
            conv_scale_dyn: cfg.conv_out_scale(true),
            inv_log_floor: 1.0f32 / cfg.log_scale_floor as f32,
            log_alpha: cfg.log_scale_alpha,
            exp_w_scale: cfg.expert_weights_scale,
            situ_beta: cfg.situ_beta,
            situ_linear_beta: cfg.situ_linear_beta,
            softcap: cfg.final_logit_softcap,
        }
    }

    fn use_mega_for(&self, n: usize, head: Head) -> bool {
        self.mega_enabled() && n == 1 && matches!(head, Head::Argmax { .. })
    }

    fn sync_mega_visits(&mut self) -> Result<()> {
        if self.mega_dirty {
            let visits = self.build_mega_visits();
            self.mega_visits_buf.upload_pod_async(&self.stream, &visits)?;
            self.mega_dirty = false;
        }
        Ok(())
    }

    /// Enqueues every kernel of one step for `n` tokens. Reads the window start and the input
    /// tokens from the device step state.
    fn launch_step(&mut self, n: usize, head: Head) -> Result<()> {
        if let (true, Head::Argmax { advance }) = (self.use_mega_for(n, head), head) {
            let mega_args = self.build_mega_args(advance);
            return self.run(P_HEAD, |s| km::decode(s, &mega_args));
        }
        let n_tok = n as u32;
        let cfg = self.weights.config().clone();
        let b = self.bufs;
        let embed = Ink2EmbedArgs {
            st: b.step,
            embd: self.weights.token_embd,
            gamma: self.weights.token_norm,
            out: self.xs[0],
            n_tok,
            eps: cfg.rms_norm_eps,
        };
        self.run(P_EMBED, |s| k::embed(s, &embed))?;

        for vi in 0..self.plan.len() {
            let a = self.visit_args(vi, n_tok);
            let fuse_ctrl = self.fuse && self.fuse_ctrl;
            let fuse_router = self.fuse && self.fuse_router;
            if let Some(q) = a.qkv_mix.as_ref() {
                // Plain visit: the attention mix runs inside the QKV launch.
                self.run(P_QKV, |s| k::gemv(s, q).map(|_| ()))?;
            } else {
                match (a.ctrl_attn.as_ref(), a.tail_attn.as_ref()) {
                    (Some(c), Some(tl)) if fuse_ctrl => {
                        self.run(P_MIX_CTRL, |s| k::mix_tail(s, &a.mix_attn, tl))?;
                        self.run(P_CTRL_APPLY, |s| k::ctrl_apply(s, c))?;
                    }
                    (c, _) => {
                        self.run(P_MIX, |s| k::mix(s, &a.mix_attn))?;
                        if let Some(c) = c {
                            self.run(P_CTRL_DOWN, |s| k::ctrl_down(s, c))?;
                            self.run(P_CTRL_APPLY, |s| k::ctrl_apply(s, c))?;
                        }
                    }
                }
                self.run(P_QKV, |s| k::gemv(s, &a.qkv).map(|_| ()))?;
            }
            match a.attn_split.as_ref() {
                Some(sa) => self.run(P_ATTN, |s| ka::attn_split(s, sa))?,
                None => self.run(P_ATTN, |s| k::attn(s, &a.attn))?,
            }
            self.run(P_ATTN_OUT, |s| k::gemv(s, &a.attn_out).map(|_| ()))?;
            match (a.ctrl_ffn.as_ref(), a.tail_ffn_ctrl.as_ref(), a.tail_router.as_ref()) {
                (Some(c), Some(tl), _) if fuse_ctrl => {
                    self.run(P_MIX_CTRL, |s| k::mix_tail(s, &a.mix_ffn, tl))?;
                    self.run(P_CTRL_APPLY, |s| k::ctrl_apply(s, c))?;
                    self.run(P_ROUTER, |s| k::gemv(s, &a.router).map(|_| ()))?;
                }
                (None, _, Some(tl)) if fuse_router => {
                    // The router rows ride on the FFN mix launch.
                    self.run(P_MIX_ROUTER, |s| k::mix_tail(s, &a.mix_ffn, tl))?;
                }
                (c, _, _) => {
                    self.run(P_MIX, |s| k::mix(s, &a.mix_ffn))?;
                    if let Some(c) = c {
                        self.run(P_CTRL_DOWN, |s| k::ctrl_down(s, c))?;
                        self.run(P_CTRL_APPLY, |s| k::ctrl_apply(s, c))?;
                    }
                    self.run(P_ROUTER, |s| k::gemv(s, &a.router).map(|_| ()))?;
                }
            }
            if let Some(tk) = a.topk.as_ref() {
                self.run(P_ROUTER, |s| k::topk(s, tk))?;
            }
            self.run(P_GATE_UP, |s| k::moe_gate_up(s, &a.moe))?;
            self.run(P_DOWN, |s| k::moe_down(s, &a.moe))?;
        }

        if head == Head::None {
            return Ok(());
        }
        let (states, x) = (self.final_states.clone(), self.final_x);
        self.launch_head(&states, x, n_tok, head)
    }

    /// Output mix, output norm, LM head and (greedy) argmax for `n_tok` window tokens whose final
    /// stream is `x` with blocks `states` (newest first). With `fuse_head` it is one launch: the
    /// LM head computes the mix and the norm (its first CTA writes `h_final`) and its last CTA
    /// picks the tokens.
    fn launch_head(&mut self, states: &[u64], x: u64, n_tok: u32, head: Head) -> Result<()> {
        let cfg = self.weights.config().clone();
        let b = self.bufs;
        let mut mix_out = Ink2MixArgs {
            n_col: 1,
            n_tok,
            d: cfg.hidden_size as u32,
            eps_post: cfg.rms_norm_eps,
            ..Ink2MixArgs::default()
        };
        {
            let col = &mut mix_out.col[0];
            fill_states(col, states);
            col.cur = x;
            col.query = self.weights.output_res_query;
            col.out = b.h_final;
            col.gamma = self.weights.output_norm;
        }
        let fused = self.fuse && self.fuse_head;
        if !fused {
            self.run(P_MIX, |s| k::mix(s, &mix_out))?;
        }

        let greedy = matches!(head, Head::Argmax { .. });
        let mut lm = Ink2GemvArgs {
            n_seg: 1,
            n_tok,
            x_stride: cfg.hidden_size as u32,
            // ARGMAX applies the same soft cap as SOFTCAP before it compares, so a greedy
            // token is the lowest id among the largest capped logits on both paths.
            post: if greedy {
                INK2_POST_ARGMAX
            } else if cfg.final_logit_softcap != 0.0 {
                INK2_POST_SOFTCAP
            } else {
                INK2_POST_NONE
            },
            part_val: b.part_val,
            part_idx: b.part_idx,
            part_stride: self.part_stride as u32,
            softcap: cfg.final_logit_softcap,
            eps: cfg.rms_norm_eps,
            ..Ink2GemvArgs::default()
        };
        lm.seg[0] = Ink2Seg {
            w: self.weights.output,
            x: b.h_final,
            out: b.logits,
            out_stride: cfg.vocab_size_unpadded as u32,
            ..Ink2Seg::default()
        };
        if fused {
            // Same arithmetic as the mix kernel's post norm: the segment norm with the output
            // norm weights is the column gamma.
            lm.mix[0] = mix_out.col[0];
            lm.seg[0].mix_col = 1;
            lm.seg[0].norm = 1;
            lm.seg[0].gamma = self.weights.output_norm;
            if let Head::Argmax { advance } = head {
                lm.st = b.step;
                lm.counter = b.sync + (SYNC_HEAD * 4) as u64;
                lm.advance = u32::from(advance);
            }
            return self.run(P_HEAD, |s| k::gemv(s, &lm).map(|_| ()));
        }
        let mut n_part = 0u32;
        self.run(P_HEAD, |s| {
            n_part = k::gemv(s, &lm)?;
            Ok(())
        })?;
        if let Head::Argmax { advance } = head {
            let am = Ink2ArgmaxArgs {
                st: b.step,
                part_val: b.part_val,
                part_idx: b.part_idx,
                n_tok,
                n_part,
                part_stride: self.part_stride as u32,
                advance: u32::from(advance),
            };
            self.run(P_ARGMAX, |s| k::argmax_stage2(s, &am))?;
        }
        Ok(())
    }

    fn graph_index(n: usize, head: Head) -> Option<usize> {
        match head {
            Head::None => Some((n - 1) * 2),
            Head::Argmax { advance } if advance == (n == 1) => Some((n - 1) * 2 + 1),
            _ => None,
        }
    }

    fn ensure_graph(&mut self, n: usize, head: Head) -> Result<Option<usize>> {
        if !self.use_graph {
            return Ok(None);
        }
        if self.use_mega_for(n, head) {
            self.sync_mega_visits()?;
        }
        let Some(idx) = Self::graph_index(n, head) else {
            return Ok(None);
        };
        if self.graphs[idx].is_none() {
            GraphCapture::begin(&self.stream)?;
            let launched = self.launch_step(n, head);
            let graph = GraphCapture::end_instantiate(&self.stream);
            launched?;
            self.graphs[idx] = Some(graph?);
        }
        Ok(Some(idx))
    }

    /// Runs one step through its graph when there is one, else launch by launch. Does not sync.
    fn run_step(&mut self, n: usize, head: Head) -> Result<()> {
        match self.ensure_graph(n, head)? {
            Some(idx) => Ok(self.graphs[idx].as_ref().unwrap().launch(&self.stream)?),
            None => {
                if self.use_mega_for(n, head) {
                    self.sync_mega_visits()?;
                }
                self.launch_step(n, head)
            }
        }
    }

    fn upload_step(&mut self, pos0: usize, tokens: &[u32]) -> Result<()> {
        let mut st = Ink2Step {
            pos0: pos0 as u32,
            n_tok: tokens.len() as u32,
            ..Ink2Step::default()
        };
        st.tok[..tokens.len()].copy_from_slice(tokens);
        self.step_buf.upload_pod_async(&self.stream, &[st])?;
        Ok(())
    }

    fn read_step(&self) -> Result<Ink2Step> {
        Ok(self.step_buf.read_pod::<Ink2Step>(&self.stream)?)
    }

    fn read_f32_at(&self, ptr: u64, count: usize) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; count];
        loopy_cuda::ffi::check_cuda(unsafe {
            loopy_cuda::ffi::loopy_cuda_memcpy_d2h(
                out.as_mut_ptr() as *mut std::ffi::c_void,
                ptr,
                (count * 4) as u64,
                self.stream.raw(),
            )
        })?;
        self.stream.synchronize()?;
        Ok(out)
    }

    /// Makes room for positions below `end_pos` in the full-attention slots.
    fn ensure_capacity(&mut self, end_pos: usize) -> Result<()> {
        if end_pos <= self.full_cap {
            return Ok(());
        }
        if end_pos > self.max_context {
            return Err(EngineError::InvalidArgument(format!(
                "sequence of {end_pos} tokens exceeds the context limit {} (set LOOPY_INKLING2_CTX to raise it, the model allows {})",
                self.max_context,
                self.weights.config().context_length
            )));
        }
        let new_cap = end_pos.next_power_of_two().max(self.full_cap * 2).min(self.max_context);
        let cfg = self.weights.config().clone();
        let row_bytes = cfg.kv_dim() * 2;
        self.stream.synchronize()?;
        for slot in self.slots.iter_mut().filter(|s| !s.is_swa) {
            let keep = self.seq_len.min(slot.kv_cap) * row_bytes;
            let new_k = self.device.alloc_zeroed(new_cap * row_bytes + 64, Some("ink2.kv_k"))?;
            let new_v = self.device.alloc_zeroed(new_cap * row_bytes + 64, Some("ink2.kv_v"))?;
            new_k.copy_d2d_async(0, slot.kv_k.dev_ptr(), keep, &self.stream)?;
            new_v.copy_d2d_async(0, slot.kv_v.dev_ptr(), keep, &self.stream)?;
            self.stream.synchronize()?;
            slot.kv_k = new_k;
            slot.kv_v = new_v;
            slot.kv_cap = new_cap;
        }
        if self.attn_splitk.is_none() {
            self.scratch_keys = new_cap.max(cfg.sliding_window);
            self.scratch = self.device.alloc_zeroed(
                INK2_MAX_TOK * cfg.n_heads * self.scratch_keys * 4 + 64,
                Some("ink2.attn_scratch"),
            )?;
        }
        self.full_cap = new_cap;
        self.mega_dirty = true;
        // Captured graphs hold the old buffer addresses.
        for g in self.graphs.iter_mut() {
            *g = None;
        }
        Ok(())
    }

    /// Fast prefill of `tokens` that also hands the DSpark drafter its taps. `layers` are tap
    /// indexes as in `dspark_tap_ptrs`: a visit index for that visit's residual stream input, or
    /// the visit count for the final norm output. For every run of up to 16 prompt positions
    /// `sink` gets (stream, first position, count, one row pointer per layer) and must enqueue
    /// its reads on that stream. The cache state, and so every later token, is the same as
    /// after `prefill`. Returns `None`, with no sink calls, when the prompt does not take the
    /// fast path; the caller then runs the exact windows.
    #[allow(clippy::type_complexity)]
    pub(crate) fn prefill_fast_with_taps(
        &mut self,
        tokens: &[u32],
        layers: &[usize],
        sink: &mut dyn FnMut(&CudaStream, usize, usize, &[u64]) -> Result<()>,
    ) -> Result<Option<u32>> {
        if tokens.is_empty() {
            return Err(EngineError::InvalidArgument("prefill requires >= 1 token".into()));
        }
        self.check_tokens(tokens)?;
        if !self.fast_prefill.wants(tokens.len()) {
            return Ok(None);
        }
        let n_visits = self.plan.len();
        if let Some(&bad) = layers.iter().find(|&&l| l > n_visits) {
            return Err(EngineError::InvalidArgument(format!(
                "DSpark tap {bad} is past the {n_visits} layer visits"
            )));
        }
        self.warmup()?;
        self.reset()?;
        self.ensure_capacity(tokens.len())?;
        let wall = Instant::now();
        let slot_views: Vec<Inkling2PrefillSlot> = self
            .slots
            .iter()
            .map(|s| Inkling2PrefillSlot {
                kv_k: s.kv_k.dev_ptr(),
                kv_v: s.kv_v.dev_ptr(),
                hist: s.hist.dev_ptr(),
                kv_cap: s.kv_cap,
                is_swa: s.is_swa,
            })
            .collect();
        self.fast_prefill.note_slots(&slot_views, HIST_ROWS);
        let visit_taps: Vec<usize> = layers.iter().copied().filter(|&l| l < n_visits).collect();
        let want_final = layers.contains(&n_visits);
        let cfg = self.weights.config().clone();
        let d = cfg.hidden_size;
        let h_final = self.bufs.h_final;
        let query = self.weights.output_res_query;
        let gamma = self.weights.output_norm;
        let stream = &self.stream;
        let mut per_chunk = |c: &PrefillTapChunk| -> Result<()> {
            let mut done = 0usize;
            while done < c.n {
                let m = (c.n - done).min(INK2_MAX_TOK);
                let off = (done * d * 4) as u64;
                if want_final {
                    // The decode path's own output mix and final norm, over m rows.
                    let mut mix_out = Ink2MixArgs {
                        n_col: 1,
                        n_tok: m as u32,
                        d: d as u32,
                        eps_post: cfg.rms_norm_eps,
                        ..Ink2MixArgs::default()
                    };
                    let states: Vec<u64> = c.final_states.iter().map(|&s| s + off).collect();
                    let col = &mut mix_out.col[0];
                    fill_states(col, &states);
                    col.cur = c.final_x + off;
                    col.query = query;
                    col.out = h_final;
                    col.gamma = gamma;
                    k::mix(stream, &mix_out)?;
                }
                let mut vi = 0usize;
                let ptrs: Vec<u64> = layers
                    .iter()
                    .map(|&l| {
                        if l < n_visits {
                            vi += 1;
                            c.visit_rows[vi - 1] + off
                        } else {
                            h_final
                        }
                    })
                    .collect();
                sink(stream, c.pos0 + done, m, &ptrs)?;
                done += m;
            }
            Ok(())
        };
        match self.fast_prefill.run_with_taps(
            &self.stream,
            &self.weights,
            &slot_views,
            HIST_ROWS,
            tokens,
            0,
            &visit_taps,
            &mut per_chunk,
        ) {
            Ok(()) => {}
            Err(EngineError::Unsupported(_)) => return Ok(None),
            Err(e) => return Err(e),
        }
        let out = self.finish_fast_prefill(tokens, SamplingMode::Greedy, wall)?;
        Ok(Some(out.next_token_id))
    }

    fn check_tokens(&self, tokens: &[u32]) -> Result<()> {
        let vocab = self.weights.config().vocab_size_unpadded as u32;
        if let Some(&bad) = tokens.iter().find(|&&t| t >= vocab) {
            return Err(EngineError::InvalidArgument(format!(
                "token id {bad} is outside the vocabulary of {vocab}"
            )));
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Public prefill, window and verify API
    // -----------------------------------------------------------------------

    /// Output mix and LM head on the last prompt row after a fast prefill.
    fn finish_fast_prefill(&mut self, tokens: &[u32], sampling: SamplingMode, wall: Instant) -> Result<PrefillOutput> {
        let (states, x) = self
            .fast_prefill
            .final_views()
            .map(|(s, x)| (s.to_vec(), x))
            .ok_or_else(|| EngineError::InvalidConfig("inkling2: no fast prefill rows".into()))?;
        let n = tokens.len();
        self.seq_len = n;
        self.upload_step(n - 1, &tokens[n - 1..])?;
        let cfg = self.weights.config().clone();
        let b = self.bufs;
        let mut mix_out = Ink2MixArgs {
            n_col: 1,
            n_tok: 1,
            d: cfg.hidden_size as u32,
            eps_post: cfg.rms_norm_eps,
            ..Ink2MixArgs::default()
        };
        {
            let col = &mut mix_out.col[0];
            fill_states(col, &states);
            col.cur = x;
            col.query = self.weights.output_res_query;
            col.out = b.h_final;
            col.gamma = self.weights.output_norm;
        }
        self.run(P_MIX, |s| k::mix(s, &mix_out))?;
        let greedy = sampling == SamplingMode::Greedy;
        let mut lm = Ink2GemvArgs {
            n_seg: 1,
            n_tok: 1,
            x_stride: cfg.hidden_size as u32,
            post: if greedy {
                INK2_POST_ARGMAX
            } else if cfg.final_logit_softcap != 0.0 {
                INK2_POST_SOFTCAP
            } else {
                INK2_POST_NONE
            },
            part_val: b.part_val,
            part_idx: b.part_idx,
            part_stride: self.part_stride as u32,
            softcap: cfg.final_logit_softcap,
            eps: cfg.rms_norm_eps,
            ..Ink2GemvArgs::default()
        };
        lm.seg[0] = Ink2Seg {
            w: self.weights.output,
            x: b.h_final,
            out: b.logits,
            out_stride: cfg.vocab_size_unpadded as u32,
            ..Ink2Seg::default()
        };
        let mut n_part = 0u32;
        self.run(P_HEAD, |s| {
            n_part = k::gemv(s, &lm)?;
            Ok(())
        })?;
        let (next_token_id, logits) = if greedy {
            let am = Ink2ArgmaxArgs {
                st: b.step,
                part_val: b.part_val,
                part_idx: b.part_idx,
                n_tok: 1,
                n_part,
                part_stride: self.part_stride as u32,
                advance: 0,
            };
            self.run(P_ARGMAX, |s| k::argmax_stage2(s, &am))?;
            (self.read_step()?.out_tok[0], None)
        } else {
            let row = self.read_f32_at(b.logits, cfg.vocab_size_unpadded)?;
            (loopy_core::greedy_argmax(&row), Some(row))
        };
        let ms = wall.elapsed().as_secs_f64() * 1000.0;
        let eff_gb_s = if ms > 0.0 {
            (n as f64) * (self.weights.active_bytes_per_token() as f64) / (ms * 1e6)
        } else {
            0.0
        };
        Ok(PrefillOutput {
            next_token_id,
            logits,
            prompt_tokens: n,
            gpu_ms: ms,
            wall_ms: ms,
            eff_gb_s,
        })
    }

    /// Resets the sequence and runs the prompt. Returns the greedy next token, plus the logits
    /// of the last prompt token with `SamplingMode::Logits`.
    pub fn prefill(&mut self, tokens: &[u32], sampling: SamplingMode) -> Result<PrefillOutput> {
        if tokens.is_empty() {
            return Err(EngineError::InvalidArgument("prefill requires >= 1 token".into()));
        }
        self.check_tokens(tokens)?;
        self.warmup()?;
        self.reset()?;
        self.ensure_capacity(tokens.len())?;
        let wall = Instant::now();

        // Prompts longer than 16 tokens run every token through the fast chunked path, then the
        // output mix and the LM head run on the last token's rows. A model the fast kernels do
        // not handle reports `Unsupported` before it touches any state, and the exact window
        // path below runs the whole prompt instead.
        let slot_views: Vec<Inkling2PrefillSlot> = self
            .slots
            .iter()
            .map(|s| Inkling2PrefillSlot {
                kv_k: s.kv_k.dev_ptr(),
                kv_v: s.kv_v.dev_ptr(),
                hist: s.hist.dev_ptr(),
                kv_cap: s.kv_cap,
                is_swa: s.is_swa,
            })
            .collect();
        self.fast_prefill.note_slots(&slot_views, HIST_ROWS);
        if self.fast_prefill.wants(tokens.len()) {
            match self.fast_prefill.run(&self.stream, &self.weights, &slot_views, HIST_ROWS, tokens, 0) {
                Ok(()) => {}
                Err(EngineError::Unsupported(_)) => {}
                Err(e) => return Err(e),
            }
        }
        if self.fast_prefill.final_views().is_some() {
            return self.finish_fast_prefill(tokens, sampling, wall);
        }
        self.seq_len = 0;
        let tokens_all = tokens;

        let n_chunks = tokens.len().div_ceil(INK2_MAX_TOK);
        let mut last_n = 0usize;
        for (ci, chunk) in tokens.chunks(INK2_MAX_TOK).enumerate() {
            let head = if ci + 1 < n_chunks {
                Head::None
            } else {
                match sampling {
                    SamplingMode::Greedy => Head::Argmax { advance: chunk.len() == 1 },
                    SamplingMode::Logits => Head::Logits,
                }
            };
            self.upload_step(self.seq_len, chunk)?;
            self.run_step(chunk.len(), head)?;
            self.seq_len += chunk.len();
            last_n = chunk.len();
        }
        let (next_token_id, logits) = match sampling {
            SamplingMode::Greedy => (self.read_step()?.out_tok[last_n - 1], None),
            SamplingMode::Logits => {
                let vocab = self.weights.config().vocab_size_unpadded;
                let row = self.read_f32_at(self.bufs.logits + ((last_n - 1) * vocab * 4) as u64, vocab)?;
                (loopy_core::greedy_argmax(&row), Some(row))
            }
        };
        let ms = wall.elapsed().as_secs_f64() * 1000.0;
        let eff_gb_s = if ms > 0.0 {
            (tokens_all.len() as f64) * (self.weights.active_bytes_per_token() as f64) / (ms * 1e6)
        } else {
            0.0
        };
        Ok(PrefillOutput {
            next_token_id,
            logits,
            prompt_tokens: tokens_all.len(),
            gpu_ms: ms,
            wall_ms: ms,
            eff_gb_s,
        })
    }

    /// Runs 1 to 16 tokens at the end of the sequence and keeps all of them. `token_ids[i]` is
    /// the greedy token after `tokens[i]`. With `SamplingMode::Logits`, `logits` holds the
    /// soft-capped logits after the last token.
    pub fn forward_window(&mut self, tokens: &[u32], sampling: SamplingMode) -> Result<ForwardWindowOutput> {
        let wall = Instant::now();
        let n = tokens.len();
        if n == 0 || n > INK2_MAX_TOK {
            return Err(EngineError::InvalidArgument(format!(
                "window len {n} must be in 1..={INK2_MAX_TOK}"
            )));
        }
        self.check_tokens(tokens)?;
        self.ensure_capacity(self.seq_len + n)?;
        let head = match sampling {
            SamplingMode::Greedy => Head::Argmax { advance: n == 1 },
            SamplingMode::Logits => Head::Logits,
        };
        self.upload_step(self.seq_len, tokens)?;
        self.run_step(n, head)?;
        let (token_ids, logits) = match sampling {
            SamplingMode::Greedy => (self.read_step()?.out_tok[..n].to_vec(), None),
            SamplingMode::Logits => {
                let vocab = self.weights.config().vocab_size_unpadded;
                let all = self.read_f32_at(self.bufs.logits, n * vocab)?;
                let ids = all.chunks(vocab).map(loopy_core::greedy_argmax).collect();
                (ids, Some(all[(n - 1) * vocab..].to_vec()))
            }
        };
        self.seq_len += n;
        let ms = wall.elapsed().as_secs_f64() * 1000.0;
        Ok(ForwardWindowOutput {
            token_ids,
            logits,
            gpu_ms: ms,
            wall_ms: ms,
        })
    }

    /// Runs a verify window `[current token, drafts...]`. The sequence advances by the whole
    /// window until `commit_verify_replay` trims it. No snapshot is taken: state rows are
    /// indexed by position, so trimming is exact.
    pub fn forward_verify_with_replay(&mut self, tokens: &[u32], sampling: SamplingMode) -> Result<ForwardWindowOutput> {
        self.forward_window(tokens, sampling)
    }

    /// Keeps the first `n_keep` tokens of the verify window that started at `verify_start_pos`.
    /// `accepted_tokens` and `refresh_mtp` exist for signature parity with the Qwen4 engine.
    pub fn commit_verify_replay(
        &mut self,
        verify_start_pos: usize,
        n_verify: usize,
        n_keep: usize,
        _accepted_tokens: &[u32],
        _refresh_mtp: bool,
    ) -> Result<()> {
        if n_keep == 0 || n_keep > n_verify || verify_start_pos + n_verify != self.seq_len {
            return Err(EngineError::InvalidArgument(format!(
                "commit_verify_replay: n_keep={n_keep}, n_verify={n_verify}, start={verify_start_pos}, seq_len={}",
                self.seq_len
            )));
        }
        self.seq_len = verify_start_pos + n_keep;
        Ok(())
    }

    /// Moves the end of the sequence back to `len` tokens.
    pub fn truncate(&mut self, len: usize) -> Result<()> {
        if len > self.seq_len {
            return Err(EngineError::InvalidArgument(format!(
                "truncate to {len} is past the sequence end {}",
                self.seq_len
            )));
        }
        let cfg = self.weights.config();
        // A sliding slot keeps `window + 32` rows, so a cut deeper than 32 tokens can need keys
        // that later tokens already overwrote.
        if self.seq_len - len > SWA_EXTRA_ROWS && self.seq_len > cfg.sliding_window {
            return Err(EngineError::InvalidArgument(format!(
                "truncate by {} tokens exceeds the {SWA_EXTRA_ROWS} rows of rollback room",
                self.seq_len - len
            )));
        }
        self.seq_len = len;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Debug readbacks for tests
    // -----------------------------------------------------------------------

    /// Layer outputs of window token `t` from the last step, one vector per visit in execution
    /// order. They match the odd entries of `CpuInkling2State::taps`.
    pub fn read_layer_outputs(&self, t: usize) -> Result<Vec<Vec<f32>>> {
        let d = self.weights.config().hidden_size;
        self.stream.synchronize()?;
        let mut out = Vec::with_capacity(self.plan.len());
        for p in &self.plan {
            out.push(self.read_f32_at(p.x_out + (t * d * 4) as u64, d)?);
        }
        Ok(out)
    }

    // -----------------------------------------------------------------------
    // DSpark drafter hooks (`inkling2_dspark.rs`)
    // -----------------------------------------------------------------------

    /// The stream every step runs on. The DSpark drafter enqueues on it too, so it reads the
    /// taps of a step in stream order.
    pub(crate) fn dspark_stream(&self) -> &CudaStream {
        &self.stream
    }

    /// Device pointers to the DSpark feature taps of the last step, one `[n_tok][d]` f32 buffer
    /// per entry of `layers`. Index `v` below the visit count is the residual stream entering
    /// visit `v` (llama.cpp `t_layer_inp[v]`, which is the prelude output on a visit that
    /// restarts the loop), index `n_visits` is the final norm output. The buffers hold the
    /// window of the last step and need a step with a head for the final norm output.
    pub(crate) fn dspark_tap_ptrs(&self, layers: &[usize]) -> Result<Vec<u64>> {
        let n_visits = self.plan.len();
        layers
            .iter()
            .map(|&l| {
                if l < n_visits {
                    Ok(self.plan[l].x_in)
                } else if l == n_visits {
                    Ok(self.bufs.h_final)
                } else {
                    Err(EngineError::InvalidArgument(format!(
                        "DSpark tap {l} is past the {n_visits} layer visits"
                    )))
                }
            })
            .collect()
    }

    /// Final norm output (the LM head input) of window token `t` from the last step with a head.
    pub fn read_final_hidden(&self, t: usize) -> Result<Vec<f32>> {
        let d = self.weights.config().hidden_size;
        self.stream.synchronize()?;
        self.read_f32_at(self.bufs.h_final + (t * d * 4) as u64, d)
    }

    // -----------------------------------------------------------------------
    // Generation
    // -----------------------------------------------------------------------

    /// Greedy decode with the device feeding each token back. Up to `pipe_depth` steps are in
    /// flight, so the host never waits between steps. `emit` returns false to stop.
    fn decode_greedy_pipelined<F: FnMut(u32) -> bool>(&mut self, first_tok: u32, max_new: usize, mut emit: F) -> Result<()> {
        if max_new == 0 {
            return Ok(());
        }
        if self.pipe.is_none() {
            let ring = PinnedHostBuffer::alloc(PIPE_SLOTS * 4)?;
            let events = (0..PIPE_SLOTS)
                .map(|_| CudaEvent::new())
                .collect::<std::result::Result<Vec<_>, _>>()?;
            self.pipe = Some((ring, events));
        }
        let out_tok_ptr = self.bufs.step + std::mem::offset_of!(Ink2Step, out_tok) as u64;
        let mut produced = 0usize;
        let mut input_tok = first_tok;
        let mut stopped = false;
        while !stopped && produced < max_new {
            let p0 = self.seq_len;
            self.ensure_capacity(p0 + 1)?;
            let seg = (max_new - produced).min(self.full_cap - p0);
            let Some(gi) = self.ensure_graph(1, Head::Argmax { advance: true })? else {
                return Err(EngineError::InvalidArgument("decode graph capture failed".into()));
            };
            self.upload_step(p0, &[input_tok])?;
            let depth = self.pipe_depth;
            let mut launched = 0usize;
            let mut consumed = 0usize;
            let result = (|| -> Result<()> {
                loop {
                    while !stopped && launched < seg && launched - consumed < depth {
                        self.graphs[gi].as_ref().unwrap().launch(&self.stream)?;
                        let slot = launched % PIPE_SLOTS;
                        let (ring, events) = self.pipe.as_mut().unwrap();
                        loopy_cuda::ffi::check_cuda(unsafe {
                            loopy_cuda::ffi::loopy_cuda_memcpy_d2h(
                                (ring.raw_mut_ptr() as *mut u8).add(slot * 4) as *mut std::ffi::c_void,
                                out_tok_ptr,
                                4,
                                self.stream.raw(),
                            )
                        })?;
                        events[slot].record(&self.stream)?;
                        launched += 1;
                    }
                    if consumed == launched {
                        return Ok(());
                    }
                    let slot = consumed % PIPE_SLOTS;
                    let tok = {
                        let (ring, events) = self.pipe.as_ref().unwrap();
                        events[slot].synchronize()?;
                        unsafe { *(ring.raw_ptr() as *const u32).add(slot) }
                    };
                    consumed += 1;
                    input_tok = tok;
                    if !emit(tok) {
                        // Steps still in flight ran past the stop. Their tokens are dropped
                        // and their state rows sit beyond `seq_len`, where nothing reads them.
                        stopped = true;
                        return Ok(());
                    }
                }
            })();
            self.stream.synchronize()?;
            self.seq_len = p0 + consumed;
            produced += consumed;
            result?;
        }
        Ok(())
    }

    /// End-to-end generation. `SpecMode::Off` and `Auto` decode one token per step,
    /// `SpecMode::Suffix` verifies suffix-match drafts in windows of up to 16 tokens.
    /// Inkling 2 has no draft head, so `SpecMode::Mtp` is an error.
    pub fn generate_with_callback<F>(&mut self, prompt_tokens: &[u32], cfg: &GenerateConfig, mut on_tokens: F) -> Result<GenerationOutput>
    where
        F: FnMut(&[u32]) -> bool,
    {
        if prompt_tokens.is_empty() {
            return Err(EngineError::InvalidArgument("prompt cannot be empty".into()));
        }
        if matches!(cfg.spec_mode, SpecMode::Mtp { .. }) {
            return Err(EngineError::Unsupported(
                "Inkling 2 has no MTP draft head: use spec mode off or suffix".into(),
            ));
        }
        let greedy = cfg.sampling.is_greedy();
        let mode = if greedy { SamplingMode::Greedy } else { SamplingMode::Logits };

        let t0 = Instant::now();
        let prefill_out = self.prefill(prompt_tokens, mode)?;
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let prefill_tok_s = if prefill_ms > 0.0 {
            (prompt_tokens.len() as f64) / (prefill_ms / 1000.0)
        } else {
            0.0
        };
        let active_bytes = self.weights.active_bytes_per_token() as f64;

        let mut sampler = Sampler::new(cfg.sampling);
        let mut generated: Vec<u32> = Vec::with_capacity(cfg.max_tokens);
        let mut spec_stats = SpecStats::default();
        let mut stop_reason = StopReason::Length;
        let is_stop = |tok: u32| -> Option<StopReason> {
            if cfg.eos_token_id == Some(tok) {
                Some(StopReason::Eos)
            } else if cfg.stop_token_ids.contains(&tok) {
                Some(StopReason::Stop)
            } else {
                None
            }
        };
        let finish = |generated: Vec<u32>, decode_ms: f64, spec_stats: SpecStats, stop_reason: StopReason| {
            let decode_toks = generated.len().saturating_sub(1);
            let decode_tok_s = if decode_ms > 0.0 && decode_toks > 0 {
                (decode_toks as f64) / (decode_ms / 1000.0)
            } else {
                0.0
            };
            GenerationOutput {
                token_ids: generated,
                prompt_tokens: prompt_tokens.len(),
                reused_prefix_tokens: 0,
                ttft_ms: prefill_ms,
                prefill_ms,
                prefill_gpu_ms: prefill_out.gpu_ms,
                prefill_eff_gb_s: prefill_out.eff_gb_s,
                decode_ms,
                decode_tok_s,
                prefill_tok_s,
                decode_eff_gb_s: decode_tok_s * active_bytes / 1e9,
                spec_stats,
                stop_reason,
            }
        };
        if cfg.max_tokens == 0 {
            return Ok(finish(generated, 0.0, spec_stats, stop_reason));
        }

        let first_tok = if greedy {
            prefill_out.next_token_id
        } else {
            let logits = prefill_out.logits.as_ref().ok_or_else(|| {
                EngineError::InvalidArgument("missing logits for non-greedy sampling".into())
            })?;
            sampler.sample(logits)
        };
        if let Some(reason) = is_stop(first_tok) {
            return Ok(finish(generated, 0.0, spec_stats, reason));
        }
        generated.push(first_tok);
        if !on_tokens(&[first_tok]) {
            stop_reason = StopReason::Stop;
        }

        let mut suffix_drafter = if greedy && matches!(cfg.spec_mode, SpecMode::Suffix) {
            let mut sd = SuffixDrafter::new(SuffixDrafterConfig::default());
            sd.push_slice(prompt_tokens);
            sd.push_token(first_tok);
            Some(sd)
        } else {
            None
        };

        let decode_start = Instant::now();
        let mut cur_tok = first_tok;

        // Plain greedy decode: the captured graph runs free with the device feeding tokens back.
        if greedy
            && suffix_drafter.is_none()
            && self.use_graph
            && stop_reason == StopReason::Length
            && generated.len() < cfg.max_tokens
        {
            let max_new = cfg.max_tokens - generated.len();
            self.decode_greedy_pipelined(cur_tok, max_new, |tok| {
                if let Some(reason) = is_stop(tok) {
                    stop_reason = reason;
                    return false;
                }
                generated.push(tok);
                if !on_tokens(&[tok]) {
                    stop_reason = StopReason::Stop;
                    return false;
                }
                true
            })?;
            cur_tok = *generated.last().unwrap_or(&first_tok);
        }

        while generated.len() < cfg.max_tokens && stop_reason == StopReason::Length {
            let remaining = cfg.max_tokens - generated.len();
            let mut draft: Vec<u32> = Vec::new();
            if let Some(sd) = suffix_drafter.as_mut() {
                let max_draft = remaining.saturating_sub(1).min(INK2_MAX_TOK - 1);
                if max_draft > 0 {
                    draft.resize(max_draft, 0);
                    let n = sd.propose(&mut draft);
                    draft.truncate(n);
                }
            }

            if draft.is_empty() {
                let out = self.forward_window(&[cur_tok], mode)?;
                let next_tok = if greedy {
                    out.token_ids[0]
                } else {
                    sampler.sample_with_history(
                        out.logits.as_ref().ok_or_else(|| {
                            EngineError::InvalidArgument("missing logits for non-greedy sampling".into())
                        })?,
                        &generated,
                    )
                };
                if let Some(reason) = is_stop(next_tok) {
                    stop_reason = reason;
                    break;
                }
                generated.push(next_tok);
                if let Some(sd) = suffix_drafter.as_mut() {
                    sd.push_token(next_tok);
                }
                if !on_tokens(&[next_tok]) {
                    stop_reason = StopReason::Stop;
                    break;
                }
                cur_tok = next_tok;
                continue;
            }

            // Verify window: [current token, drafts]. Output i is the model's token after window
            // token i, so draft i is right when it equals output i.
            let mut window = Vec::with_capacity(1 + draft.len());
            window.push(cur_tok);
            window.extend_from_slice(&draft);
            let verify_start = self.seq_len;
            let out = self.forward_verify_with_replay(&window, SamplingMode::Greedy)?;
            let mut accepted = 0usize;
            while accepted < draft.len() && draft[accepted] == out.token_ids[accepted] {
                accepted += 1;
            }
            let bonus_tok = out.token_ids[accepted];
            spec_stats.verify_steps += 1;
            spec_stats.suffix_steps += 1;
            spec_stats.drafted += draft.len();
            spec_stats.accepted += accepted;
            if let Some(sd) = suffix_drafter.as_mut() {
                sd.record_outcome(draft.len(), accepted);
            }

            let mut step_emitted = Vec::with_capacity(accepted + 1);
            let mut hit_stop = false;
            for &tok in &draft[..accepted] {
                if let Some(reason) = is_stop(tok) {
                    stop_reason = reason;
                    hit_stop = true;
                    break;
                }
                step_emitted.push(tok);
                if generated.len() + step_emitted.len() >= cfg.max_tokens {
                    break;
                }
            }
            if !hit_stop && generated.len() + step_emitted.len() < cfg.max_tokens {
                if let Some(reason) = is_stop(bonus_tok) {
                    stop_reason = reason;
                    hit_stop = true;
                } else {
                    step_emitted.push(bonus_tok);
                }
            }
            // The sequence keeps the current token plus the emitted tokens that became inputs.
            // The last emitted token is the next step's input, so it is not part of the count.
            let n_keep = step_emitted.len().clamp(1, accepted + 1);
            self.commit_verify_replay(verify_start, window.len(), n_keep, &draft[..accepted], false)?;

            if !step_emitted.is_empty() {
                generated.extend_from_slice(&step_emitted);
                if let Some(sd) = suffix_drafter.as_mut() {
                    sd.push_slice(&step_emitted);
                }
                if !on_tokens(&step_emitted) {
                    stop_reason = StopReason::Stop;
                    break;
                }
                cur_tok = *step_emitted.last().unwrap();
            }
            if hit_stop {
                break;
            }
        }

        let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
        Ok(finish(generated, decode_ms, spec_stats, stop_reason))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BatchEngineConfig, BatchInkling2Engine, Device};
    use loopy_gguf::{build_mini_inkling2_gguf, GgufFile, MiniInkling2Spec, Tokenizer};

    #[test]
    fn one_attention_split_keeps_the_whole_sliding_window_at_block_boundaries() {
        let bytes = build_mini_inkling2_gguf(&MiniInkling2Spec::default());
        let gguf = Arc::new(GgufFile::from_bytes(bytes).unwrap());
        let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
        let prompt = tokenizer
            .encode(&"The moon and stars ".repeat(7), tokenizer.add_bos_token())
            .unwrap();
        assert_eq!(prompt.len(), 126);
        let device = Device::system_default().unwrap();
        let weights = Arc::new(Inkling2Weights::load_from_gguf_file(device, gguf).unwrap());
        let mut single = CudaInkling2Engine::new(weights.clone(), EngineConfig::default()).unwrap();
        let mut batch = BatchInkling2Engine::with_fp8_kv(
            weights,
            BatchEngineConfig {
                max_batch: 2,
                initial_full_kv_capacity: 256,
                ..Default::default()
            },
            false,
        )
        .unwrap();

        // Restrict the persistent grid without changing other tests' environment.
        assert!(single.mega_max_ctas > 0);
        single.mega_max_ctas = 1;
        let cfg = GenerateConfig {
            max_tokens: 16,
            spec_mode: SpecMode::Off,
            ..Default::default()
        };
        for len in [62, 126] {
            let input = &prompt[..len];
            single.set_mega_enabled(false);
            let expected = single
                .generate_with_callback(input, &cfg, |_| true)
                .unwrap()
                .token_ids;
            assert_eq!(expected.len(), cfg.max_tokens);
            single.set_mega_enabled(true);
            let mega = single
                .generate_with_callback(input, &cfg, |_| true)
                .unwrap()
                .token_ids;
            assert_eq!(mega, expected, "persistent grid at {len}");
            for graph in [false, true] {
                batch.set_graph_enabled(graph);
                let out = batch
                    .generate_batch_greedy(&[&prompt[..16], input], cfg.max_tokens, None, &[], 0)
                    .unwrap();
                assert_eq!(
                    out.streams[1].generated, expected,
                    "batch at {len}, graph={graph}"
                );
            }
        }
    }
}
