use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use loopy_core::{PleHasher, Qwen4Config};
use loopy_cuda::{
    CudaBuffer, CudaDevice, CudaEvent, CudaGraphExec, CudaKernels, CudaStream, GraphCapture,
    PinnedHostBuffer, MAX_ATTN_SPLITS, MAX_BATCH_SEQS, MAX_VERIFY_TOKENS, MOE_PREFILL_MAX_PAIRS,
    QWEN4_MOE_PLAN_BYTES,
};

use crate::cuda::batch::{BatchEngineConfig, BatchRunStats, BatchStepOutput, BatchStreamOutput};
use crate::cuda::gemma4::{PrefillOutput, SamplingMode};
use crate::cuda::qwen4::{
    cache_size, exact_prefill_max_tokens, gather_ple_rows_parallel, qsa_capacity, qwen4_dense_gqa8_enabled,
    qwen4_fuse_gdn_ba_enabled, qwen4_fuse_gdn_conv_enabled, qwen4_fuse_gdn_norm_enabled,
    qwen4_fuse_hcup_enabled, qwen4_fuse_postnorm_enabled, qwen4_fuse_router_enabled,
    qwen4_hc_postnorm_down_mode, qwen4_merge_ple_kv_enabled, qwen4_merge_qkv_enabled,
};
use crate::cuda::qwen4_weights::{
    Qwen4AttentionWeights, Qwen4GdnBetaAlpha, Qwen4GdnQkvGate, Qwen4GdnWeights, Qwen4HcDownProj,
    Qwen4HcWeights, Qwen4MatrixWeight, Qwen4MoeWeights, Qwen4PleWeights, Qwen4QsaWeights,
    Qwen4Weights,
};
use crate::error::{EngineError, Result};
use crate::speculative::StopReason;

/// Dense QSA split count used by single-stream decode (`qwen4.rs`). Batched decode uses the
/// same count and the 256-thread split-K kernel so every slot reproduces Off attention.
const QWEN4_DENSE_ATTN_SPLITS: u32 = 16;

/// `LOOPY_QWEN4_BATCH_EXACT=0` restores the old batched numerics (tensor-core n_tok GEMMs,
/// per-bucket split counts, one sparse/dense choice for the whole batch, PX off). By default
/// every slot runs the per-token arithmetic of single-stream Off, so batch output == Off output.
fn batch_exact_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LOOPY_QWEN4_BATCH_EXACT").map_or(true, |v| v.trim() != "0"))
}

/// Picks the Q8_0 GEMM flavour for 2..16 rows while the batched engine encodes. In exact
/// mode it keeps the bit-exact kernels that mirror the 1-token GEMV, and it leaves the
/// LOOPY_QWEN4_PX mode alone, because the exact kernels must use the same arithmetic as
/// single-stream decode. In legacy mode it selects the faster tensor-core kernels and turns
/// the f32-activation PX kernels off for this thread (legacy batch output does not match Off
/// anyway, and PX cost the legacy path 2 to 3 percent of batch-8/16 decode throughput).
struct FastNtokGemmGuard {
    prev: bool,
    prev_bx16: bool,
    prev_px: Option<i32>,
}

impl FastNtokGemmGuard {
    fn new() -> Self {
        let exact = batch_exact_enabled();
        Self {
            prev: CudaKernels::qwen4_set_ntok_exact(exact),
            prev_bx16: CudaKernels::qwen4_set_batch_x16(true),
            prev_px: if exact { None } else { Some(CudaKernels::qwen4_set_px_override(0)) },
        }
    }
}

impl Drop for FastNtokGemmGuard {
    fn drop(&mut self) {
        CudaKernels::qwen4_set_ntok_exact(self.prev);
        CudaKernels::qwen4_set_batch_x16(self.prev_bx16);
        if let Some(px) = self.prev_px {
            CudaKernels::qwen4_set_px_override(px);
        }
    }
}

struct BatchedGdnState {
    conv_state: Arc<CudaBuffer>,
    ssm_state: Arc<CudaBuffer>,
    conv_slot_elems: usize,
    ssm_slot_elems: usize,
}

impl BatchedGdnState {
    fn alloc(device: &CudaDevice, cfg: &Qwen4Config, max_batch: usize) -> Result<Self> {
        let conv_slot_elems = cfg.ssm_conv_history() * cfg.ssm_conv_channels();
        let ssm_slot_elems = cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size;
        Ok(Self {
            conv_state: device.alloc_zeroed(
                (max_batch * conv_slot_elems * 4).max(16),
                Some("q4b_gdn_conv"),
            )?,
            ssm_state: device.alloc_zeroed(
                (max_batch * ssm_slot_elems * 4).max(16),
                Some("q4b_gdn_ssm"),
            )?,
            conv_slot_elems,
            ssm_slot_elems,
        })
    }
}

struct BatchedQsaCache {
    k_buf: Arc<CudaBuffer>,
    v_buf: Arc<CudaBuffer>,
    k_raw_buf: Option<Arc<CudaBuffer>>,
    k_pool_buf: Option<Arc<CudaBuffer>>,
    max_batch: usize,
    n_kv_heads: usize,
    head_dim: usize,
    #[allow(dead_code)]
    value_dim: usize,
    indexer_head_dim: usize,
    compress_ratio: usize,
    capacity: usize,
}

impl BatchedQsaCache {
    fn alloc(
        device: &CudaDevice,
        cfg: &Qwen4Config,
        compress_ratio: usize,
        max_batch: usize,
        cap: usize,
    ) -> Result<Self> {
        let cap = qsa_capacity(cap, 0, compress_ratio)?;
        let kv_bytes = cache_size(&[max_batch, cap, cfg.n_kv_heads, cfg.head_dim, 2])?;
        let k_buf = device.alloc_zeroed(kv_bytes.max(16), Some("q4b_kv_k"))?;
        let v_buf = device.alloc_zeroed(kv_bytes.max(16), Some("q4b_kv_v"))?;
        let (k_raw_buf, k_pool_buf) = if let Some(blocks) = cap.checked_div(compress_ratio) {
            let max_blocks = blocks.max(1);
            let raw_bytes = cache_size(&[max_batch, cap, cfg.indexer_head_dim, 4])?;
            let pool_bytes = cache_size(&[max_batch, max_blocks, cfg.indexer_head_dim, 4])?;
            (
                Some(device.alloc_zeroed(
                    raw_bytes.max(16),
                    Some("q4b_idx_kraw"),
                )?),
                Some(device.alloc_zeroed(
                    pool_bytes.max(16),
                    Some("q4b_idx_kpool"),
                )?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            k_buf,
            v_buf,
            k_raw_buf,
            k_pool_buf,
            max_batch,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            value_dim: cfg.value_dim,
            indexer_head_dim: cfg.indexer_head_dim,
            compress_ratio,
            capacity: cap,
        })
    }

    #[inline]
    fn kv_slot_elems(&self) -> usize {
        self.capacity * self.n_kv_heads * self.head_dim
    }

    #[inline]
    fn max_blocks(&self) -> usize {
        self.capacity.checked_div(self.compress_ratio).unwrap_or(1).max(1)
    }

    #[inline]
    fn kraw_slot_elems(&self) -> usize {
        self.capacity * self.indexer_head_dim
    }

    #[inline]
    fn kpool_slot_elems(&self) -> usize {
        self.max_blocks() * self.indexer_head_dim
    }

    fn grow(
        &mut self,
        device: &CudaDevice,
        stream: &CudaStream,
        new_cap: usize,
        slot_lens: &[usize],
    ) -> Result<()> {
        let next_cap = qsa_capacity(new_cap, self.capacity, self.compress_ratio)?;
        let old_kv_slot = self.kv_slot_elems();
        let new_kv_slot = cache_size(&[next_cap, self.n_kv_heads, self.head_dim])?;
        let kv_bytes = cache_size(&[self.max_batch, new_kv_slot, 2])?;
        let next_k =
            device.alloc_zeroed(kv_bytes.max(16), Some("q4b_kv_k"))?;
        let next_v =
            device.alloc_zeroed(kv_bytes.max(16), Some("q4b_kv_v"))?;

        for (s, &slen) in slot_lens.iter().enumerate().take(self.max_batch) {
            let copy_len = slen.min(self.capacity);
            if copy_len > 0 {
                let copy_bytes = copy_len * self.n_kv_heads * self.head_dim * 2;
                let src_off = (s * old_kv_slot * 2) as u64;
                let dst_off = s * new_kv_slot * 2;
                next_k.copy_d2d_async(dst_off, self.k_buf.dev_ptr() + src_off, copy_bytes, stream)?;
                next_v.copy_d2d_async(dst_off, self.v_buf.dev_ptr() + src_off, copy_bytes, stream)?;
            }
        }

        if let Some(blocks) = next_cap.checked_div(self.compress_ratio) {
            let old_raw_slot = self.kraw_slot_elems();
            let old_pool_slot = self.kpool_slot_elems();
            let new_max_blocks = blocks.max(1);
            let new_raw_slot = cache_size(&[next_cap, self.indexer_head_dim])?;
            let new_pool_slot = cache_size(&[new_max_blocks, self.indexer_head_dim])?;
            let next_raw = device.alloc_zeroed(
                cache_size(&[self.max_batch, new_raw_slot, 4])?.max(16),
                Some("q4b_idx_kraw"),
            )?;
            let next_pool = device.alloc_zeroed(
                cache_size(&[self.max_batch, new_pool_slot, 4])?.max(16),
                Some("q4b_idx_kpool"),
            )?;
            for (s, &slen) in slot_lens.iter().enumerate().take(self.max_batch) {
                let copy_len = slen.min(self.capacity);
                if copy_len > 0 {
                    if let Some(old_raw) = &self.k_raw_buf {
                        next_raw.copy_d2d_async(
                            s * new_raw_slot * 4,
                            old_raw.dev_ptr() + (s * old_raw_slot * 4) as u64,
                            copy_len * self.indexer_head_dim * 4,
                            stream,
                        )?;
                    }
                    let copy_blocks = copy_len / self.compress_ratio;
                    if copy_blocks > 0 {
                        if let Some(old_pool) = &self.k_pool_buf {
                            next_pool.copy_d2d_async(
                                s * new_pool_slot * 4,
                                old_pool.dev_ptr() + (s * old_pool_slot * 4) as u64,
                                copy_blocks * self.indexer_head_dim * 4,
                                stream,
                            )?;
                        }
                    }
                }
            }
            self.k_raw_buf = Some(next_raw);
            self.k_pool_buf = Some(next_pool);
        }

        // Publish the buffers and their stride together, after every fallible
        // allocation and enqueue. A failed resize leaves the old layout usable.
        self.k_buf = next_k;
        self.v_buf = next_v;
        self.capacity = next_cap;
        Ok(())
    }
}

struct BatchQwen4Scratch {
    max_tok: usize,
    tok_ids: Arc<CudaBuffer>,
    embd: Arc<CudaBuffer>,
    res_hc: Arc<CudaBuffer>,
    res_hc_alt: Arc<CudaBuffer>,
    hc_xn: Arc<CudaBuffer>,
    hc_lo_inject: Arc<CudaBuffer>,
    hc_lo: Arc<CudaBuffer>,
    hc_inject: Arc<CudaBuffer>,
    hc_gate: Arc<CudaBuffer>,
    cur: Arc<CudaBuffer>,
    block_out: Arc<CudaBuffer>,
    ple_emb: Option<Arc<CudaBuffer>>,
    ple_key: Option<Arc<CudaBuffer>>,
    ple_val: Option<Arc<CudaBuffer>>,
    ple_kv_out: Option<Arc<CudaBuffer>>,
    ple_gated: Option<Arc<CudaBuffer>>,
    ple_normed: Option<Arc<CudaBuffer>>,
    gdn_qkvz: Arc<CudaBuffer>,
    gdn_ba: Arc<CudaBuffer>,
    gdn_beta: Arc<CudaBuffer>,
    gdn_g: Arc<CudaBuffer>,
    gdn_q: Arc<CudaBuffer>,
    gdn_k: Arc<CudaBuffer>,
    gdn_v: Arc<CudaBuffer>,
    gdn_out: Arc<CudaBuffer>,
    gdn_done: Arc<CudaBuffer>,
    qsa_qkv: Arc<CudaBuffer>,
    qsa_q_full: Arc<CudaBuffer>,
    qsa_q: Arc<CudaBuffer>,
    qsa_gate: Arc<CudaBuffer>,
    qsa_k: Arc<CudaBuffer>,
    qsa_v: Arc<CudaBuffer>,
    qsa_attn_out: Arc<CudaBuffer>,
    qsa_idx_q: Arc<CudaBuffer>,
    qsa_idx_k: Arc<CudaBuffer>,
    qsa_block_scores: Option<Arc<CudaBuffer>>,
    qsa_block_scores_cap: usize,
    qsa_top_blocks: Option<Arc<CudaBuffer>>,
    qsa_top_blocks_cap: usize,
    attn_partial_o: Arc<CudaBuffer>,
    attn_partial_ml: Arc<CudaBuffer>,
    router_logits: Arc<CudaBuffer>,
    router_done: Arc<CudaBuffer>,
    topk_experts: Arc<CudaBuffer>,
    topk_weights: Arc<CudaBuffer>,
    moe_plan: Arc<CudaBuffer>,
    moe_slot_inter: Arc<CudaBuffer>,
    moe_slot_out: Arc<CudaBuffer>,
    shexp_inter: Arc<CudaBuffer>,
    argmax_partial_vals: Arc<CudaBuffer>,
    argmax_partial_idxs: Arc<CudaBuffer>,
    lmh_done: Arc<CudaBuffer>,
    lmh_x_norm: Arc<CudaBuffer>,
    lmh_lb_u32: Arc<CudaBuffer>,
    out_tokens: Arc<CudaBuffer>,
    logits: Option<Arc<CudaBuffer>>,
    logits_cap: usize,
    batch_slots: Arc<CudaBuffer>,
    batch_pos: Arc<CudaBuffer>,
    batch_kv_offsets: Arc<CudaBuffer>,
    host_tok_ids: PinnedHostBuffer,
    host_out_tokens: PinnedHostBuffer,
    host_ple: Option<PinnedHostBuffer>,
    host_batch_slots: PinnedHostBuffer,
    host_batch_pos: PinnedHostBuffer,
    host_batch_kv_offsets: PinnedHostBuffer,
    ev_start: CudaEvent,
    ev_end: CudaEvent,
}

impl BatchQwen4Scratch {
    fn alloc(device: &CudaDevice, cfg: &Qwen4Config, max_tok: usize, max_batch: usize) -> Result<Self> {
        let max_tok = max_tok.max(max_batch).max(MAX_VERIFY_TOKENS);
        let d = cfg.hidden_size;
        let hc = cfg.hc_count;
        let hc_dim = cfg.hc_dim();
        let hc_lr = cfg.hc_low_rank;
        let conv_ch = cfg.ssm_conv_channels();
        let val_dim = cfg.ssm_value_dim();
        let key_dim = cfg.ssm_key_dim();
        let h_v = cfg.ssm_time_step_rank;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let idx_q_dim = cfg.indexer_n_heads * cfg.indexer_head_dim;
        let idx_k_dim = cfg.indexer_head_dim;
        let top_k = cfg.n_experts_used;
        let moe_pairs = (max_tok * top_k).min(MOE_PREFILL_MAX_PAIRS);
        let am_toks = max_batch.max(MAX_VERIFY_TOKENS);

        let (ple_emb, ple_key, ple_val, ple_kv_out, ple_gated, ple_normed, host_ple) = if cfg.has_ple() {
            let ple_dim = cfg.ple_dim();
            (
                Some(device.alloc_uninit((max_tok * ple_dim * 4).max(16), Some("q4b_ple_emb"))?),
                Some(device.alloc_uninit((max_tok * hc_dim * 4).max(16), Some("q4b_ple_key"))?),
                Some(device.alloc_uninit((max_tok * d * 4).max(16), Some("q4b_ple_val"))?),
                Some(device.alloc_uninit((max_tok * (hc_dim + d) * 4).max(16), Some("q4b_ple_kv"))?),
                Some(device.alloc_uninit((max_tok * hc_dim * 4).max(16), Some("q4b_ple_gated"))?),
                Some(device.alloc_uninit((max_tok * hc_dim * 4).max(16), Some("q4b_ple_normed"))?),
                Some(PinnedHostBuffer::alloc((max_tok * ple_dim * 4).max(64))?),
            )
        } else {
            (None, None, None, None, None, None, None)
        };

        Ok(Self {
            max_tok,
            tok_ids: device.alloc_uninit((max_tok * 4).max(16), Some("q4b_tok_ids"))?,
            embd: device.alloc_uninit((max_tok * d * 4).max(16), Some("q4b_embd"))?,
            res_hc: device.alloc_uninit((max_tok * hc_dim * 4).max(16), Some("q4b_res_hc"))?,
            res_hc_alt: device.alloc_uninit((max_tok * hc_dim * 4).max(16), Some("q4b_res_hc_alt"))?,
            hc_xn: device.alloc_uninit((max_tok * hc_dim * 4).max(16), Some("q4b_hc_xn"))?,
            hc_lo_inject: device
                .alloc_uninit((max_tok * (hc_lr + hc) * 4).max(16), Some("q4b_hc_li"))?,
            hc_lo: device.alloc_uninit((max_tok * hc_lr * 4).max(16), Some("q4b_hc_lo"))?,
            hc_inject: device.alloc_uninit((max_tok * hc * 4).max(16), Some("q4b_hc_inj"))?,
            hc_gate: device.alloc_uninit((max_tok * hc_dim * 4).max(16), Some("q4b_hc_gate"))?,
            cur: device.alloc_uninit((max_tok * d * 4).max(16), Some("q4b_cur"))?,
            block_out: device.alloc_uninit((max_tok * d * 4).max(16), Some("q4b_blk_out"))?,
            ple_emb,
            ple_key,
            ple_val,
            ple_kv_out,
            ple_gated,
            ple_normed,
            gdn_qkvz: device
                .alloc_uninit((max_tok * (conv_ch + val_dim) * 4).max(16), Some("q4b_gdn_qkvz"))?,
            gdn_ba: device.alloc_uninit((max_tok * 2 * h_v * 4).max(16), Some("q4b_gdn_ba"))?,
            gdn_beta: device.alloc_uninit((max_tok * h_v * 4).max(16), Some("q4b_gdn_beta"))?,
            gdn_g: device.alloc_uninit((max_tok * h_v * 4).max(16), Some("q4b_gdn_g"))?,
            gdn_q: device.alloc_uninit((max_tok * key_dim * 4).max(16), Some("q4b_gdn_q"))?,
            gdn_k: device.alloc_uninit((max_tok * key_dim * 4).max(16), Some("q4b_gdn_k"))?,
            gdn_v: device.alloc_uninit((max_tok * val_dim * 4).max(16), Some("q4b_gdn_v"))?,
            gdn_out: device.alloc_uninit((max_tok * val_dim * 4).max(16), Some("q4b_gdn_out"))?,
            gdn_done: device.alloc_zeroed((am_toks * h_v * 4).max(16), Some("q4b_gdn_done"))?,
            qsa_qkv: device.alloc_uninit(
                (max_tok * (2 * q_dim + 2 * kv_dim) * 4).max(16),
                Some("q4b_qsa_qkv"),
            )?,
            qsa_q_full: device
                .alloc_uninit((max_tok * 2 * q_dim * 4).max(16), Some("q4b_qsa_qf"))?,
            qsa_q: device.alloc_uninit((max_tok * q_dim * 4).max(16), Some("q4b_qsa_q"))?,
            qsa_gate: device.alloc_uninit((max_tok * q_dim * 4).max(16), Some("q4b_qsa_gate"))?,
            qsa_k: device.alloc_uninit((max_tok * kv_dim * 4).max(16), Some("q4b_qsa_k"))?,
            qsa_v: device.alloc_uninit((max_tok * kv_dim * 4).max(16), Some("q4b_qsa_v"))?,
            qsa_attn_out: device
                .alloc_uninit((max_tok * q_dim * 4).max(16), Some("q4b_qsa_out"))?,
            qsa_idx_q: device
                .alloc_uninit((max_tok * idx_q_dim * 4).max(16), Some("q4b_idx_q"))?,
            qsa_idx_k: device
                .alloc_uninit((max_tok * idx_k_dim * 4).max(16), Some("q4b_idx_k"))?,
            qsa_block_scores: None,
            qsa_block_scores_cap: 0,
            qsa_top_blocks: None,
            qsa_top_blocks_cap: 0,
            // Split-K partials: one row per batched token, or per token of a <= 16-token
            // prefill chunk (which runs the decode split-K kernel, as single-stream does).
            attn_partial_o: device.alloc_zeroed(
                (am_toks * MAX_ATTN_SPLITS * cfg.n_heads * cfg.value_dim * 4).max(16),
                Some("q4b_part_o"),
            )?,
            attn_partial_ml: device.alloc_zeroed(
                (am_toks * MAX_ATTN_SPLITS * cfg.n_heads * 2 * 4).max(16),
                Some("q4b_part_ml"),
            )?,
            router_logits: device
                .alloc_uninit((max_tok * cfg.n_experts * 4).max(16), Some("q4b_router"))?,
            router_done: device.alloc_zeroed(16, Some("q4b_router_done"))?,
            topk_experts: device
                .alloc_uninit((max_tok * top_k * 4).max(16), Some("q4b_topk_e"))?,
            topk_weights: device
                .alloc_uninit((max_tok * top_k * 4).max(16), Some("q4b_topk_w"))?,
            moe_plan: device.alloc_zeroed(QWEN4_MOE_PLAN_BYTES, Some("q4b_moe_plan"))?,
            moe_slot_inter: device.alloc_uninit(
                // Prefill uses moe_pairs slots; the fused 1..16-token decode path uses
                // (top_k + 1) slots plus one shared-expert gate scalar per token.
                (moe_pairs * cfg.expert_ff)
                    .max(max_tok.min(16) * ((top_k + 1) * cfg.expert_ff + 1))
                    .max(4)
                    * 4,
                Some("q4b_moe_inter"),
            )?,
            moe_slot_out: device.alloc_uninit(
                (moe_pairs * d)
                    .max(max_tok.min(16) * (top_k + 1) * d)
                    .max(4)
                    * 4,
                Some("q4b_moe_out"),
            )?,
            shexp_inter: device
                .alloc_uninit((max_tok * cfg.shared_expert_ff * 4).max(16), Some("q4b_sh_inter"))?,
            argmax_partial_vals: device
                .alloc_zeroed((am_toks * 2048 * 4).max(16), Some("q4b_am_vals"))?,
            argmax_partial_idxs: device
                .alloc_zeroed((am_toks * 2048 * 4).max(16), Some("q4b_am_idxs"))?,
            lmh_done: device.alloc_zeroed(16, Some("q4b_lmh_done"))?,
            lmh_x_norm: device.alloc_uninit((am_toks * 4).max(16), Some("q4b_lmh_xnorm"))?,
            lmh_lb_u32: device.alloc_uninit((am_toks * 4).max(16), Some("q4b_lmh_lbu32"))?,
            out_tokens: device.alloc_zeroed((am_toks * 4).max(16), Some("q4b_out_toks"))?,
            logits: None,
            logits_cap: 0,
            batch_slots: device.alloc_zeroed((max_batch * 4).max(16), Some("q4b_slots"))?,
            batch_pos: device.alloc_zeroed((max_batch * 4).max(16), Some("q4b_pos"))?,
            batch_kv_offsets: device.alloc_zeroed((max_batch * 8).max(16), Some("q4b_kv_offs"))?,
            host_tok_ids: PinnedHostBuffer::alloc((max_tok * 4).max(64))?,
            host_out_tokens: PinnedHostBuffer::alloc((am_toks * 4).max(64))?,
            host_ple,
            host_batch_slots: PinnedHostBuffer::alloc((max_batch * 4).max(64))?,
            host_batch_pos: PinnedHostBuffer::alloc((max_batch * 4).max(64))?,
            host_batch_kv_offsets: PinnedHostBuffer::alloc((max_batch * 8).max(64))?,
            ev_start: CudaEvent::new()?,
            ev_end: CudaEvent::new()?,
        })
    }

    fn ensure_logits(&mut self, device: &CudaDevice, needed_floats: usize) -> Result<u64> {
        if self.logits.is_none() || self.logits_cap < needed_floats {
            let cap = needed_floats.max(16);
            self.logits = Some(device.alloc_uninit(cap * 4, Some("q4b_logits"))?);
            self.logits_cap = cap;
        }
        Ok(self.logits.as_ref().unwrap().dev_ptr())
    }

    fn ensure_indexer_scratch(
        &mut self,
        device: &CudaDevice,
        stream: &CudaStream,
        n_tok: usize,
        max_blocks: usize,
        n_top_pool: usize,
    ) -> Result<(u64, u64, bool)> {
        let mut reallocated = false;
        let need_scores = n_tok * max_blocks;
        if self.qsa_block_scores.is_none() || self.qsa_block_scores_cap < need_scores {
            if self.qsa_block_scores.is_some() {
                stream.synchronize()?;
            }
            let cap = need_scores.max(4096);
            self.qsa_block_scores = Some(device.alloc_uninit(cap * 4, Some("q4b_idx_scores"))?);
            self.qsa_block_scores_cap = cap;
            reallocated = true;
        }
        let need_top = n_tok * n_top_pool.max(1);
        if self.qsa_top_blocks.is_none() || self.qsa_top_blocks_cap < need_top {
            if self.qsa_top_blocks.is_some() {
                stream.synchronize()?;
            }
            let cap = need_top.max(1024);
            self.qsa_top_blocks = Some(device.alloc_uninit(cap * 4, Some("q4b_idx_top"))?);
            self.qsa_top_blocks_cap = cap;
            reallocated = true;
        }
        Ok((
            self.qsa_block_scores.as_ref().unwrap().dev_ptr(),
            self.qsa_top_blocks.as_ref().unwrap().dev_ptr(),
            reallocated,
        ))
    }
}

/// Concurrent multi-stream CUDA batch engine for Qwen4-35B-A3B (`qwen4exp`).
pub struct BatchQwen4Engine {
    weights: Arc<Qwen4Weights>,
    device: CudaDevice,
    stream: CudaStream,
    kernels: CudaKernels,
    config: BatchEngineConfig,
    max_batch: usize,
    ple_hasher: Option<PleHasher>,
    ple_hist: Option<Arc<CudaBuffer>>,
    ple_hist_slot_elems: usize,
    ple_slot_elems: usize,
    ple_states: Vec<Option<Arc<CudaBuffer>>>,
    gdn_states: Vec<Option<BatchedGdnState>>,
    qsa_caches: Vec<Option<BatchedQsaCache>>,
    zero_template: Arc<CudaBuffer>,
    slot_history: Vec<Vec<u32>>,
    slot_lens: Vec<usize>,
    scratch: BatchQwen4Scratch,
    batch_graphs: HashMap<(usize, usize, usize), CudaGraphExec>,
    warmed_up: bool,
}

impl BatchQwen4Engine {
    pub fn from_weights(weights: Arc<Qwen4Weights>, config: BatchEngineConfig) -> Result<Self> {
        let device = weights.device().clone();
        let stream = CudaStream::new()?;
        let kernels = CudaKernels::new();
        let cfg = weights.config();
        if cfg.n_experts == 0
            || cfg.n_experts > 256
            || cfg.n_experts_used == 0
            || cfg.n_experts_used > 32
            || cfg.n_experts_used > cfg.n_experts
        {
            return Err(EngineError::Unsupported(format!(
                "qwen4 batched CUDA: {} experts with top {} exceeds kernel limits (256 and 32)",
                cfg.n_experts, cfg.n_experts_used
            )));
        }

        let max_batch = config.max_batch.clamp(1, MAX_BATCH_SEQS);
        let init_cap = config.initial_full_kv_capacity.max(256);
        let max_moe_tok = (MOE_PREFILL_MAX_PAIRS / cfg.n_experts_used.max(1)).max(1);
        let max_prefill_chunk = config
            .max_prefill_chunk
            .clamp(MAX_VERIFY_TOKENS, 2048)
            .min(max_moe_tok.max(MAX_VERIFY_TOKENS));

        let ple_hasher = if cfg.has_ple() {
            Some(PleHasher::from_config(cfg)?)
        } else {
            None
        };
        let ple_slot_elems = cfg.ple_conv_history() * cfg.hc_dim();
        let gdn_conv_bytes = cfg.ssm_conv_history() * cfg.ssm_conv_channels() * 4;
        let gdn_ssm_bytes = cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size * 4;
        let max_zero_bytes = gdn_ssm_bytes
            .max(gdn_conv_bytes)
            .max(ple_slot_elems * 4)
            .max(16);
        let zero_template = device.alloc_zeroed(max_zero_bytes, Some("q4b_zero_tpl"))?;

        let mut ple_states = Vec::with_capacity(cfg.n_trunk_layers);
        let mut gdn_states = Vec::with_capacity(cfg.n_trunk_layers);
        let mut qsa_caches = Vec::with_capacity(cfg.n_trunk_layers);

        for lcfg in cfg.layers.iter().take(cfg.n_trunk_layers) {
            if lcfg.has_ple {
                ple_states.push(Some(device.alloc_zeroed(
                    (max_batch * ple_slot_elems * 4).max(16),
                    Some("q4b_ple_conv"),
                )?));
            } else {
                ple_states.push(None);
            }
            if lcfg.is_recurrent {
                gdn_states.push(Some(BatchedGdnState::alloc(&device, cfg, max_batch)?));
                qsa_caches.push(None);
            } else {
                gdn_states.push(None);
                qsa_caches.push(Some(BatchedQsaCache::alloc(
                    &device,
                    cfg,
                    lcfg.compress_ratio,
                    max_batch,
                    init_cap,
                )?));
            }
        }

        let scratch = BatchQwen4Scratch::alloc(&device, cfg, max_prefill_chunk, max_batch)?;
        let ple_hist_slot_elems = init_cap.max(4096);
        let ple_hist = if cfg.has_ple() && weights.ple_gpu().is_some() {
            Some(device.alloc_zeroed(
                (max_batch * ple_hist_slot_elems * 4).max(16),
                Some("q4b_ple_hist"),
            )?)
        } else {
            None
        };

        Ok(Self {
            weights,
            device,
            stream,
            kernels,
            config,
            max_batch,
            ple_hasher,
            ple_hist,
            ple_hist_slot_elems,
            ple_slot_elems,
            ple_states,
            gdn_states,
            qsa_caches,
            zero_template,
            slot_history: (0..max_batch).map(|_| Vec::new()).collect(),
            slot_lens: vec![0usize; max_batch],
            scratch,
            batch_graphs: HashMap::new(),
            warmed_up: false,
        })
    }

    pub fn weights(&self) -> &Arc<Qwen4Weights> {
        &self.weights
    }

    pub fn max_batch(&self) -> usize {
        self.max_batch
    }

    pub fn slot_len(&self, slot: usize) -> usize {
        self.slot_lens.get(slot).copied().unwrap_or(0)
    }

    pub fn warmup(&mut self) -> Result<()> {
        let _fast_gemm = FastNtokGemmGuard::new();
        if !self.warmed_up {
            self.kernels.qwen4_quant_warmup(&self.stream)?;
            self.kernels.prefill_warmup(&self.stream)?;
            self.stream.synchronize()?;
            self.warmed_up = true;
        }
        Ok(())
    }

    pub fn reset_slot(&mut self, slot: usize) -> Result<()> {
        if slot >= self.max_batch {
            return Err(EngineError::InvalidArgument(format!(
                "slot {slot} out of range (max_batch={})",
                self.max_batch
            )));
        }
        let ple_bytes = self.ple_slot_elems * 4;
        for ple in self.ple_states.iter().flatten() {
            if ple_bytes > 0 {
                ple.copy_d2d_async(
                    slot * ple_bytes,
                    self.zero_template.dev_ptr(),
                    ple_bytes,
                    &self.stream,
                )?;
            }
        }
        for gdn in self.gdn_states.iter().flatten() {
            let conv_bytes = gdn.conv_slot_elems * 4;
            let ssm_bytes = gdn.ssm_slot_elems * 4;
            gdn.conv_state.copy_d2d_async(
                slot * conv_bytes,
                self.zero_template.dev_ptr(),
                conv_bytes,
                &self.stream,
            )?;
            gdn.ssm_state.copy_d2d_async(
                slot * ssm_bytes,
                self.zero_template.dev_ptr(),
                ssm_bytes,
                &self.stream,
            )?;
        }
        self.slot_history[slot].clear();
        self.slot_lens[slot] = 0;
        Ok(())
    }

    fn ensure_kv_capacity(&mut self, needed: usize) -> Result<()> {
        let growing = self.qsa_caches.iter().flatten().any(|c| c.capacity < needed)
            || (self.ple_hist.is_some() && self.ple_hist_slot_elems < needed);
        if !growing {
            return Ok(());
        }
        // A later layer can run out of memory after a previous layer was
        // replaced. Retire graphs before replacing their first address.
        self.stream.synchronize()?;
        self.batch_graphs.clear();
        for cache in self.qsa_caches.iter_mut().flatten() {
            if cache.capacity < needed {
                cache.grow(&self.device, &self.stream, needed, &self.slot_lens)?;
            }
        }
        if let Some(old_hist) = self.ple_hist.as_ref() {
            if self.ple_hist_slot_elems < needed {
                let next_cap = qsa_capacity(needed, self.ple_hist_slot_elems, 1)?;
                let next_hist = self.device.alloc_zeroed(
                    cache_size(&[self.max_batch, next_cap, 4])?.max(16),
                    Some("q4b_ple_hist"),
                )?;
                for (s, &slen) in self.slot_lens.iter().enumerate().take(self.max_batch) {
                    let copy_len = slen.min(self.ple_hist_slot_elems);
                    if copy_len > 0 {
                        next_hist.copy_d2d_async(
                            s * next_cap * 4,
                            old_hist.dev_ptr() + (s * self.ple_hist_slot_elems * 4) as u64,
                            copy_len * 4,
                            &self.stream,
                        )?;
                    }
                }
                self.ple_hist = Some(next_hist);
                self.ple_hist_slot_elems = next_cap;
            }
        }
        self.stream.synchronize()?;
        Ok(())
    }

    #[inline]
    fn batch_bucket_for_pos(&self, max_pos: usize) -> usize {
        let cfg = self.weights.config();
        let kpool = cfg
            .layers
            .iter()
            .find(|l| !l.is_recurrent)
            .map(|l| l.compress_ratio)
            .unwrap_or(0);
        if kpool > 0 && (max_pos + 1) / kpool > cfg.indexer_top_k / kpool {
            3
        } else if max_pos <= 256 {
            0
        } else if max_pos <= 1024 {
            1
        } else {
            2
        }
    }

    #[inline]
    fn batched_n_splits_for_bucket(bucket: usize) -> u32 {
        match bucket {
            0 => 1,
            1 => 2,
            _ => 4,
        }
    }

    // -----------------------------------------------------------------------
    // Shared encoders
    // -----------------------------------------------------------------------

    fn encode_embed(
        weights: &Qwen4Weights,
        kernels: &CudaKernels,
        stream: &CudaStream,
        tok_ids: u64,
        n_tok: u32,
        out_embd: u64,
    ) -> Result<()> {
        let cfg = weights.config();
        let vocab = cfg.vocab_size as u32;
        let d = cfg.hidden_size as u32;
        match &weights.token_embd {
            Qwen4MatrixWeight::Q8_0(p) => kernels.embed_lookup_q8_0(
                stream,
                p.qs.dev_ptr(),
                p.scales.dev_ptr(),
                vocab,
                d,
                tok_ids,
                n_tok,
                0,
                0,
                false,
                out_embd,
            )?,
            Qwen4MatrixWeight::Q6_K(p) => kernels.embed_q6k(
                stream,
                p.as_view(),
                tok_ids,
                n_tok,
                0,
                0,
                false,
                1.0,
                out_embd,
            )?,
            _ => {
                let (qt, view) = weights.token_embd_raw.as_ref().ok_or_else(|| {
                    EngineError::Unsupported("missing raw token_embd fallback".into())
                })?;
                kernels.embed_raw(
                    stream,
                    *qt,
                    view.dev_ptr(),
                    vocab,
                    d,
                    tok_ids,
                    n_tok,
                    0,
                    false,
                    1.0,
                    out_embd,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_hc_pre_mix(
        hc_w: &Qwen4HcWeights,
        cfg: &Qwen4Config,
        kernels: &CudaKernels,
        stream: &CudaStream,
        scratch: &BatchQwen4Scratch,
        res_hc_ptr: u64,
        res_hc_out_ptr: u64,
        in_inject_ptr: u64,
        out_inject_ptr: u64,
        n_tok: u32,
        want_inject: bool,
        fuse_post: bool,
    ) -> Result<bool> {
        let hc = cfg.hc_count as u32;
        let d = cfg.hidden_size as u32;
        let hc_lr = cfg.hc_low_rank as u32;
        let eps = cfg.rms_norm_eps;

        let try_fused_hcup = |lo_stride: u32, inj_ptr: u64| -> Result<bool> {
            if !qwen4_fuse_hcup_enabled() {
                return Ok(false);
            }
            let Qwen4MatrixWeight::Q8_0(up) = &hc_w.up else {
                return Ok(false);
            };
            if up.n_rows != (hc * d) as usize || up.n_cols != hc_lr as usize {
                return Ok(false);
            }
            if n_tok == 1 {
                Ok(kernels.qwen4_hc_up_collapse_q8_0(
                    stream,
                    up.qs.dev_ptr(),
                    up.scales.dev_ptr(),
                    hc,
                    d,
                    hc_lr,
                    scratch.hc_lo_inject.dev_ptr(),
                    inj_ptr,
                    scratch.hc_xn.dev_ptr(),
                    scratch.cur.dev_ptr(),
                )?)
            } else if n_tok <= 16 {
                Ok(kernels.qwen4_hc_up_collapse_q8_0_ntok(
                    stream,
                    up.qs.dev_ptr(),
                    up.scales.dev_ptr(),
                    hc,
                    d,
                    hc_lr,
                    lo_stride,
                    scratch.hc_lo_inject.dev_ptr(),
                    n_tok,
                    inj_ptr,
                    scratch.hc_xn.dev_ptr(),
                    scratch.cur.dev_ptr(),
                )?)
            } else {
                Ok(false)
            }
        };

        let pn_mode = qwen4_hc_postnorm_down_mode();
        let can_flip = !fuse_post || (res_hc_out_ptr != 0 && res_hc_out_ptr != res_hc_ptr);
        if pn_mode > 0 && can_flip && (1..=4).contains(&n_tok) && hc == 4 && d == 2048 {
            let down_match = match &hc_w.down_proj {
                Qwen4HcDownProj::Merged(Qwen4MatrixWeight::Q8_0(w)) if w.n_cols == 8192 => {
                    Some((w, hc_lr + hc, if want_inject { out_inject_ptr } else { 0 }))
                }
                Qwen4HcDownProj::Split {
                    down: Qwen4MatrixWeight::Q8_0(w),
                    inject,
                } if (!want_inject || inject.is_none()) && w.n_cols == 8192 => {
                    Some((w, hc_lr, 0))
                }
                _ => None,
            };
            if let Some((down_w, lo_stride, inj_ptr)) = down_match {
                if kernels.qwen4_hc_postnorm_down_q8_0(
                    stream,
                    res_hc_ptr,
                    res_hc_out_ptr,
                    scratch.block_out.dev_ptr(),
                    in_inject_ptr,
                    hc_w.norm.dev_ptr(),
                    down_w.qs.dev_ptr(),
                    down_w.scales.dev_ptr(),
                    down_w.n_rows as u32,
                    n_tok,
                    hc,
                    d,
                    eps,
                    u32::from(fuse_post),
                    scratch.hc_xn.dev_ptr(),
                    scratch.hc_lo_inject.dev_ptr(),
                    pn_mode,
                )? {
                    if try_fused_hcup(lo_stride, inj_ptr)? {
                        return Ok(fuse_post);
                    }
                    kernels.qwen4_hc_silu_scale_split(
                        stream,
                        scratch.hc_lo_inject.dev_ptr(),
                        n_tok,
                        hc,
                        hc_lr,
                        scratch.hc_lo.dev_ptr(),
                        inj_ptr,
                    )?;
                    hc_w.up.encode_gemm(
                        kernels,
                        stream,
                        scratch.hc_lo.dev_ptr(),
                        n_tok,
                        scratch.hc_gate.dev_ptr(),
                    )?;
                    kernels.qwen4_hc_gate_collapse(
                        stream,
                        scratch.hc_xn.dev_ptr(),
                        scratch.hc_gate.dev_ptr(),
                        n_tok,
                        hc,
                        d,
                        scratch.cur.dev_ptr(),
                    )?;
                    return Ok(fuse_post);
                }
            }
        }

        if fuse_post {
            kernels.qwen4_hc_post_combine_rmsnorm(
                stream,
                res_hc_ptr,
                scratch.block_out.dev_ptr(),
                in_inject_ptr,
                hc_w.norm.dev_ptr(),
                n_tok,
                hc,
                d,
                eps,
                scratch.hc_xn.dev_ptr(),
            )?;
        } else {
            kernels.qwen4_grouped_rmsnorm(
                stream,
                res_hc_ptr,
                hc_w.norm.dev_ptr(),
                n_tok,
                hc,
                d,
                eps,
                scratch.hc_xn.dev_ptr(),
            )?;
        }

        match &hc_w.down_proj {
            Qwen4HcDownProj::Merged(w) => {
                w.encode_gemm(
                    kernels,
                    stream,
                    scratch.hc_xn.dev_ptr(),
                    n_tok,
                    scratch.hc_lo_inject.dev_ptr(),
                )?;
                let inj_ptr = if want_inject { out_inject_ptr } else { 0 };
                if try_fused_hcup(hc_lr + hc, inj_ptr)? {
                    return Ok(false);
                }
                kernels.qwen4_hc_silu_scale_split(
                    stream,
                    scratch.hc_lo_inject.dev_ptr(),
                    n_tok,
                    hc,
                    hc_lr,
                    scratch.hc_lo.dev_ptr(),
                    inj_ptr,
                )?;
            }
            Qwen4HcDownProj::Split { down, inject } => {
                down.encode_gemm(
                    kernels,
                    stream,
                    scratch.hc_xn.dev_ptr(),
                    n_tok,
                    scratch.hc_lo_inject.dev_ptr(),
                )?;
                if (!want_inject || inject.is_none()) && try_fused_hcup(hc_lr, 0)? {
                    return Ok(false);
                }
                kernels.qwen4_hc_silu_scale_split(
                    stream,
                    scratch.hc_lo_inject.dev_ptr(),
                    n_tok,
                    hc,
                    hc_lr,
                    scratch.hc_lo.dev_ptr(),
                    0,
                )?;
                if want_inject {
                    if let Some(inj_w) = inject {
                        inj_w.encode_gemm(
                            kernels,
                            stream,
                            scratch.hc_xn.dev_ptr(),
                            n_tok,
                            scratch.hc_lo_inject.dev_ptr(),
                        )?;
                        kernels.qwen4_hc_silu_scale_split(
                            stream,
                            scratch.hc_lo_inject.dev_ptr(),
                            n_tok,
                            hc,
                            0,
                            0,
                            out_inject_ptr,
                        )?;
                    }
                }
            }
        }

        hc_w.up.encode_gemm(
            kernels,
            stream,
            scratch.hc_lo.dev_ptr(),
            n_tok,
            scratch.hc_gate.dev_ptr(),
        )?;
        kernels.qwen4_hc_gate_collapse(
            stream,
            scratch.hc_xn.dev_ptr(),
            scratch.hc_gate.dev_ptr(),
            n_tok,
            hc,
            d,
            scratch.cur.dev_ptr(),
        )?;
        Ok(false)
    }

    fn encode_moe(
        moe_w: &Qwen4MoeWeights,
        cfg: &Qwen4Config,
        kernels: &CudaKernels,
        stream: &CudaStream,
        scratch: &BatchQwen4Scratch,
        n_tok: u32,
    ) -> Result<()> {
        let d = cfg.hidden_size as u32;
        let n_exp = cfg.n_experts as u32;
        let top_k = cfg.n_experts_used as u32;
        let moe_ff = cfg.expert_ff as u32;
        let sh_ff = cfg.shared_expert_ff as u32;

        let mut routed = false;
        if qwen4_fuse_router_enabled() {
            if let Qwen4MatrixWeight::F32 {
                view,
                n_rows,
                n_cols,
                ..
            } = &moe_w.router
            {
                if *n_rows == n_exp as usize && *n_cols == d as usize {
                    if n_tok == 1 {
                        routed = kernels.qwen4_router_gemv_topk_f32(
                            stream,
                            view.dev_ptr(),
                            n_exp,
                            d,
                            scratch.cur.dev_ptr(),
                            scratch.router_logits.dev_ptr(),
                            top_k,
                            scratch.topk_experts.dev_ptr(),
                            scratch.topk_weights.dev_ptr(),
                            scratch.router_done.dev_ptr(),
                        )?;
                    } else if (2..=16).contains(&n_tok) {
                        routed = kernels.qwen4_router_gemv_topk_f32_ntok(
                            stream,
                            view.dev_ptr(),
                            n_exp,
                            d,
                            scratch.cur.dev_ptr(),
                            n_tok,
                            scratch.router_logits.dev_ptr(),
                            top_k,
                            scratch.topk_experts.dev_ptr(),
                            scratch.topk_weights.dev_ptr(),
                            scratch.router_done.dev_ptr(),
                        )?;
                    }
                }
            }
        }
        if !routed {
            moe_w.router.encode_gemm(
                kernels,
                stream,
                scratch.cur.dev_ptr(),
                n_tok,
                scratch.router_logits.dev_ptr(),
            )?;
            kernels.qwen4_router_softmax_topk(
                stream,
                scratch.router_logits.dev_ptr(),
                n_tok,
                n_exp,
                top_k,
                scratch.topk_experts.dev_ptr(),
                scratch.topk_weights.dev_ptr(),
            )?;
        }

        let (g_qt, g_p0, g_p1) = moe_w.shexp_gate.as_shexp_ptrs().ok_or_else(|| {
            EngineError::Unsupported(format!(
                "Qwen4 shexp gate requires Q8_0/Q4_0, got {:?}",
                moe_w.shexp_gate.qtype()
            ))
        })?;
        let (_, u_p0, u_p1) = moe_w.shexp_up.as_shexp_ptrs().ok_or_else(|| {
            EngineError::Unsupported(format!(
                "Qwen4 shexp up requires Q8_0/Q4_0, got {:?}",
                moe_w.shexp_up.qtype()
            ))
        })?;
        let (_, d_p0, d_p1) = moe_w.shexp_down.as_shexp_ptrs().ok_or_else(|| {
            EngineError::Unsupported(format!(
                "Qwen4 shexp down requires Q8_0/Q4_0, got {:?}",
                moe_w.shexp_down.qtype()
            ))
        })?;


        let mut fused = if (5..=16).contains(&n_tok) {
            kernels.qwen4_moe_shexp_fused_batched(
                stream,
                scratch.topk_experts.dev_ptr(),
                scratch.topk_weights.dev_ptr(),
                n_tok,
                top_k,
                n_exp,
                d,
                moe_ff,
                scratch.cur.dev_ptr(),
                moe_w.gate_exps.as_moe_view()?,
                moe_w.up_exps.as_moe_view()?,
                moe_w.down_exps.as_moe_view()?,
                moe_w.shexp_gate_inp.dev_ptr(),
                g_qt,
                (g_p0, g_p1),
                (u_p0, u_p1),
                (d_p0, d_p1),
                sh_ff,
                scratch.moe_slot_inter.dev_ptr(),
                scratch.moe_slot_out.dev_ptr(),
                scratch.block_out.dev_ptr(),
                scratch.moe_plan.dev_ptr(),
            )?
        } else {
            false
        };
        if !fused {
            fused = kernels.qwen4_moe_shexp_fused(
                stream,
                scratch.topk_experts.dev_ptr(),
                scratch.topk_weights.dev_ptr(),
                n_tok,
                top_k,
                n_exp,
                d,
                moe_ff,
                scratch.cur.dev_ptr(),
                moe_w.gate_exps.as_moe_view()?,
                moe_w.up_exps.as_moe_view()?,
                moe_w.down_exps.as_moe_view()?,
                moe_w.shexp_gate_inp.dev_ptr(),
                g_qt,
                (g_p0, g_p1),
                (u_p0, u_p1),
                (d_p0, d_p1),
                sh_ff,
                scratch.moe_slot_inter.dev_ptr(),
                scratch.block_out.dev_ptr(),
            )?;
        }
        if fused {
            return Ok(());
        }

        kernels.qwen4_moe_routed_forward(
            stream,
            scratch.topk_experts.dev_ptr(),
            scratch.topk_weights.dev_ptr(),
            n_tok,
            top_k,
            n_exp,
            d,
            moe_ff,
            scratch.cur.dev_ptr(),
            moe_w.gate_exps.as_moe_view()?,
            moe_w.up_exps.as_moe_view()?,
            moe_w.down_exps.as_moe_view()?,
            scratch.moe_plan.dev_ptr(),
            scratch.moe_slot_inter.dev_ptr(),
            scratch.moe_slot_out.dev_ptr(),
            scratch.block_out.dev_ptr(),
        )?;

        kernels.qwen4_shexp_swiglu_add(
            stream,
            scratch.cur.dev_ptr(),
            moe_w.shexp_gate_inp.dev_ptr(),
            g_qt,
            g_p0,
            g_p1,
            u_p0,
            u_p1,
            d_p0,
            d_p1,
            d,
            sh_ff,
            n_tok,
            scratch.shexp_inter.dev_ptr(),
            scratch.block_out.dev_ptr(),
        )?;
        Ok(())
    }

    fn encode_lm_head_argmax(
        weights: &Qwen4Weights,
        kernels: &CudaKernels,
        stream: &CudaStream,
        scratch: &BatchQwen4Scratch,
        cur_ptr: u64,
        n_tok: u32,
    ) -> Result<()> {
        match weights.lm_head() {
            Qwen4MatrixWeight::Q6_K(p) => kernels.lm_head_q6k_argmax(
                stream,
                p.as_view(),
                cur_ptr,
                n_tok,
                scratch.argmax_partial_vals.dev_ptr(),
                scratch.argmax_partial_idxs.dev_ptr(),
                scratch.out_tokens.dev_ptr(),
                0,
                false,
            )?,
            Qwen4MatrixWeight::Q8_0(p) => {
                if let (true, Some(bp4)) = (
                    super::qwen4_weights::lmh_exact_prune_enabled()
                        && (1..=16).contains(&n_tok)
                        && p.n_cols == 2048,
                    weights.lm_head_bp4.as_ref(),
                ) {
                    let seed_ptr = if n_tok > 1 { scratch.tok_ids.dev_ptr() } else { 0 };
                    kernels.lm_head_q8_0_argmax_prune4(
                        stream,
                        p.qs.dev_ptr(),
                        p.scales.dev_ptr(),
                        bp4.w_hi.dev_ptr(),
                        bp4.r_norm.dev_ptr(),
                        p.n_rows as u32,
                        p.n_cols as u32,
                        cur_ptr,
                        n_tok,
                        seed_ptr,
                        scratch.lmh_x_norm.dev_ptr(),
                        scratch.lmh_lb_u32.dev_ptr(),
                        scratch.argmax_partial_vals.dev_ptr(),
                        scratch.argmax_partial_idxs.dev_ptr(),
                        scratch.out_tokens.dev_ptr(),
                        0,
                        false,
                        scratch.lmh_done.dev_ptr(),
                    )?;
                } else {
                    kernels.lm_head_q8_0_argmax_fused(
                        stream,
                        p.qs.dev_ptr(),
                        p.scales.dev_ptr(),
                        p.n_rows as u32,
                        p.n_cols as u32,
                        cur_ptr,
                        n_tok,
                        scratch.argmax_partial_vals.dev_ptr(),
                        scratch.argmax_partial_idxs.dev_ptr(),
                        scratch.out_tokens.dev_ptr(),
                        0,
                        false,
                        scratch.lmh_done.dev_ptr(),
                    )?;
                }
            }
            _ => {
                let (qt, view) = weights.output_weight_raw.as_ref().ok_or_else(|| {
                    EngineError::Unsupported("missing raw lm_head fallback".into())
                })?;
                let cfg = weights.config();
                kernels.lm_head_raw_argmax(
                    stream,
                    *qt,
                    view.dev_ptr(),
                    cfg.vocab_size as u32,
                    cfg.hidden_size as u32,
                    cur_ptr,
                    n_tok,
                    scratch.argmax_partial_vals.dev_ptr(),
                    scratch.argmax_partial_idxs.dev_ptr(),
                    scratch.out_tokens.dev_ptr(),
                    0,
                    false,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_layers(
        &self,
        n_tok: u32,
        slot_single: Option<(usize, u32)>,
        dense_splits: u32,
        n_dense: u32,
        max_blocks: u32,
        block_scores_ptr: u64,
        top_blocks_ptr: u64,
    ) -> Result<()> {
        let cfg = self.weights.config();
        let hc = cfg.hc_count as u32;
        let d = cfg.hidden_size as u32;
        let is_batched = slot_single.is_none();
        let batch_slots_ptr = if is_batched {
            self.scratch.batch_slots.dev_ptr()
        } else {
            0
        };

        if let Qwen4MatrixWeight::Q8_0(p) = &self.weights.token_embd {
            self.kernels.qwen4_embed_lookup_hc_init_q8_0(
                &self.stream,
                p.qs.dev_ptr(),
                p.scales.dev_ptr(),
                cfg.vocab_size as u32,
                d,
                self.scratch.tok_ids.dev_ptr(),
                n_tok,
                0,
                0,
                false,
                self.scratch.embd.dev_ptr(),
                hc,
                self.scratch.res_hc.dev_ptr(),
            )?;
        } else {
            Self::encode_embed(
                &self.weights,
                &self.kernels,
                &self.stream,
                self.scratch.tok_ids.dev_ptr(),
                n_tok,
                self.scratch.embd.dev_ptr(),
            )?;
            self.kernels.qwen4_hc_init(
                &self.stream,
                self.scratch.embd.dev_ptr(),
                n_tok,
                hc,
                d,
                self.scratch.res_hc.dev_ptr(),
            )?;
        }

        if is_batched {
            if let (Some(pg), Some(hist), Some(hasher), Some(ple_emb)) = (
                self.weights.ple_gpu(),
                self.ple_hist.as_ref(),
                self.ple_hasher.as_ref(),
                self.scratch.ple_emb.as_ref(),
            ) {
                self.kernels.qwen4_ple_gather_batched(
                    &self.stream,
                    pg.table_dev,
                    pg.ggml_type,
                    pg.row_bytes,
                    pg.n_rows,
                    hasher.head_dim() as u32,
                    hasher.n_heads() as u32,
                    hasher.heads_per_ngram as u32,
                    hasher.ngram_size as u32,
                    hasher.eos_token_id,
                    pg.params.dev_ptr(),
                    hist.dev_ptr(),
                    self.ple_hist_slot_elems as u64,
                    self.scratch.batch_pos.dev_ptr(),
                    self.scratch.batch_slots.dev_ptr(),
                    self.scratch.tok_ids.dev_ptr(),
                    n_tok,
                    pg.scale,
                    ple_emb.dev_ptr(),
                )?;
            }
        }

        let base_res_ptr = self.scratch.res_hc.dev_ptr();
        let alt_res_ptr = self.scratch.res_hc_alt.dev_ptr();
        let other_res = |p: u64| if p == base_res_ptr { alt_res_ptr } else { base_res_ptr };
        let mut active_res_ptr = base_res_ptr;
        let fuse_post = qwen4_fuse_postnorm_enabled();
        let mut pending_post = false;

        for (il, lw) in self.weights.trunk_layers.iter().enumerate() {
            if let Some(ple_w) = &lw.ple {
                if active_res_ptr != base_res_ptr {
                    self.scratch.res_hc.copy_d2d_async(
                        0,
                        active_res_ptr,
                        (n_tok as usize) * cfg.hc_dim() * 4,
                        &self.stream,
                    )?;
                    active_res_ptr = base_res_ptr;
                }
                if pending_post {
                    self.kernels.qwen4_hc_post_combine(
                        &self.stream,
                        active_res_ptr,
                        self.scratch.block_out.dev_ptr(),
                        self.scratch.hc_inject.dev_ptr(),
                        n_tok,
                        hc,
                        d,
                    )?;
                    pending_post = false;
                }
                let ple_buf = self.ple_states[il].as_ref().unwrap();
                let (ple_state_ptr, stride) = match slot_single {
                    Some((slot, _)) => (
                        ple_buf.dev_ptr() + (slot * self.ple_slot_elems * 4) as u64,
                        0u64,
                    ),
                    None => (ple_buf.dev_ptr(), self.ple_slot_elems as u64),
                };
                Self::encode_ple_layer(
                    ple_w,
                    ple_state_ptr,
                    batch_slots_ptr,
                    stride,
                    cfg,
                    &self.kernels,
                    &self.stream,
                    &self.scratch,
                    n_tok,
                )?;
            }

            let attn_out_ptr = other_res(active_res_ptr);
            if Self::encode_hc_pre_mix(
                &lw.hc_attn,
                cfg,
                &self.kernels,
                &self.stream,
                &self.scratch,
                active_res_ptr,
                attn_out_ptr,
                self.scratch.hc_inject.dev_ptr(),
                self.scratch.hc_inject.dev_ptr(),
                n_tok,
                true,
                pending_post,
            )? {
                active_res_ptr = attn_out_ptr;
            }
            pending_post = false;

            match &lw.attn {
                Qwen4AttentionWeights::Gdn(gdn_w) => {
                    let gdn_st = self.gdn_states[il].as_ref().unwrap();
                    let (conv_ptr, conv_stride, ssm_ptr, ssm_stride) = match slot_single {
                        Some((slot, _)) => (
                            gdn_st.conv_state.dev_ptr() + (slot * gdn_st.conv_slot_elems * 4) as u64,
                            0u64,
                            gdn_st.ssm_state.dev_ptr() + (slot * gdn_st.ssm_slot_elems * 4) as u64,
                            0u64,
                        ),
                        None => (
                            gdn_st.conv_state.dev_ptr(),
                            gdn_st.conv_slot_elems as u64,
                            gdn_st.ssm_state.dev_ptr(),
                            gdn_st.ssm_slot_elems as u64,
                        ),
                    };
                    Self::encode_gdn_layer(
                        gdn_w,
                        conv_ptr,
                        conv_stride,
                        ssm_ptr,
                        ssm_stride,
                        batch_slots_ptr,
                        cfg,
                        &self.kernels,
                        &self.stream,
                        &self.scratch,
                        n_tok,
                    )?;
                }
                Qwen4AttentionWeights::Qsa(qsa_w) => {
                    let cache = self.qsa_caches[il].as_ref().unwrap();
                    Self::encode_qsa_layer(
                        qsa_w,
                        cache,
                        slot_single,
                        dense_splits,
                        n_dense,
                        max_blocks,
                        block_scores_ptr,
                        top_blocks_ptr,
                        cfg,
                        &self.kernels,
                        &self.stream,
                        &self.scratch,
                        n_tok,
                    )?;
                }
            }

            if fuse_post {
                pending_post = true;
            } else {
                self.kernels.qwen4_hc_post_combine(
                    &self.stream,
                    active_res_ptr,
                    self.scratch.block_out.dev_ptr(),
                    self.scratch.hc_inject.dev_ptr(),
                    n_tok,
                    hc,
                    d,
                )?;
            }

            let next_has_ple = self
                .weights
                .trunk_layers
                .get(il + 1)
                .is_some_and(|next| next.ple.is_some());
            let ffn_out_ptr = if next_has_ple {
                if active_res_ptr == base_res_ptr {
                    0
                } else {
                    base_res_ptr
                }
            } else {
                other_res(active_res_ptr)
            };
            if Self::encode_hc_pre_mix(
                &lw.hc_ffn,
                cfg,
                &self.kernels,
                &self.stream,
                &self.scratch,
                active_res_ptr,
                ffn_out_ptr,
                self.scratch.hc_inject.dev_ptr(),
                self.scratch.hc_inject.dev_ptr(),
                n_tok,
                true,
                pending_post,
            )? {
                active_res_ptr = ffn_out_ptr;
            }
            pending_post = false;

            Self::encode_moe(
                &lw.moe,
                cfg,
                &self.kernels,
                &self.stream,
                &self.scratch,
                n_tok,
            )?;

            if fuse_post {
                pending_post = true;
            } else {
                self.kernels.qwen4_hc_post_combine(
                    &self.stream,
                    active_res_ptr,
                    self.scratch.block_out.dev_ptr(),
                    self.scratch.hc_inject.dev_ptr(),
                    n_tok,
                    hc,
                    d,
                )?;
            }
        }

        let final_out_ptr = other_res(active_res_ptr);
        if Self::encode_hc_pre_mix(
            &self.weights.output_hc,
            cfg,
            &self.kernels,
            &self.stream,
            &self.scratch,
            active_res_ptr,
            final_out_ptr,
            self.scratch.hc_inject.dev_ptr(),
            self.scratch.hc_inject.dev_ptr(),
            n_tok,
            false,
            pending_post,
        )? {
            active_res_ptr = final_out_ptr;
        }
        if active_res_ptr != base_res_ptr {
            self.scratch.res_hc.copy_d2d_async(
                0,
                active_res_ptr,
                (n_tok as usize) * cfg.hc_dim() * 4,
                &self.stream,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_ple_layer(
        ple_w: &Qwen4PleWeights,
        ple_state_ptr: u64,
        batch_slots_ptr: u64,
        batch_state_stride: u64,
        cfg: &Qwen4Config,
        kernels: &CudaKernels,
        stream: &CudaStream,
        scratch: &BatchQwen4Scratch,
        n_tok: u32,
    ) -> Result<()> {
        let hc = cfg.hc_count as u32;
        let d = cfg.hidden_size as u32;
        let hc_dim = cfg.hc_dim() as u32;
        let ple_emb = scratch.ple_emb.as_ref().unwrap().dev_ptr();
        let ple_key = scratch.ple_key.as_ref().unwrap().dev_ptr();
        let ple_val = scratch.ple_val.as_ref().unwrap().dev_ptr();
        let ple_gated = scratch.ple_gated.as_ref().unwrap().dev_ptr();
        let ple_normed = scratch.ple_normed.as_ref().unwrap().dev_ptr();

        let (key_ptr, val_ptr, kv_stride) = match (
            qwen4_merge_ple_kv_enabled(),
            &ple_w.ple_kv,
            &scratch.ple_kv_out,
        ) {
            (true, Some(kv_w), Some(kv_buf)) => {
                let p = kv_buf.dev_ptr();
                kv_w.encode_gemm(kernels, stream, ple_emb, n_tok, p)?;
                (p, p + ((hc_dim as usize) * 4) as u64, hc_dim + d)
            }
            _ => {
                ple_w.ple_key.encode_gemm(kernels, stream, ple_emb, n_tok, ple_key)?;
                ple_w.ple_value.encode_gemm(kernels, stream, ple_emb, n_tok, ple_val)?;
                (ple_key, ple_val, 0u32)
            }
        };
        if kv_stride > 0 {
            kernels.qwen4_ple_gate_norm_strided(
                stream,
                key_ptr,
                val_ptr,
                scratch.res_hc.dev_ptr(),
                ple_w.norm_key.dev_ptr(),
                ple_w.norm_query.dev_ptr(),
                ple_w.norm_conv.dev_ptr(),
                n_tok,
                hc,
                d,
                kv_stride,
                cfg.rms_norm_eps,
                ple_gated,
                ple_normed,
            )?;
        } else {
            kernels.qwen4_ple_gate_norm(
                stream,
                key_ptr,
                val_ptr,
                scratch.res_hc.dev_ptr(),
                ple_w.norm_key.dev_ptr(),
                ple_w.norm_query.dev_ptr(),
                ple_w.norm_conv.dev_ptr(),
                n_tok,
                hc,
                d,
                cfg.rms_norm_eps,
                ple_gated,
                ple_normed,
            )?;
        }
        kernels.qwen4_ple_dilated_conv1d_add(
            stream,
            ple_normed,
            ple_gated,
            ple_w.conv1d_f16.dev_ptr(),
            ple_state_ptr,
            n_tok,
            hc_dim,
            cfg.ple_conv_kernel as u32,
            cfg.ple_conv_dilation() as u32,
            batch_slots_ptr,
            batch_state_stride,
            scratch.res_hc.dev_ptr(),
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gdn_layer(
        gdn_w: &Qwen4GdnWeights,
        conv_ptr: u64,
        conv_stride: u64,
        ssm_ptr: u64,
        ssm_stride: u64,
        batch_slots_ptr: u64,
        cfg: &Qwen4Config,
        kernels: &CudaKernels,
        stream: &CudaStream,
        scratch: &BatchQwen4Scratch,
        n_tok: u32,
    ) -> Result<()> {
        let conv_ch = cfg.ssm_conv_channels() as u32;
        let val_dim = cfg.ssm_value_dim() as u32;
        let h_k = cfg.ssm_group_count as u32;
        let h_v = cfg.ssm_time_step_rank as u32;
        let hd = cfg.ssm_state_size as u32;
        let d_conv = cfg.ssm_conv_kernel as u32;
        let eps = cfg.rms_norm_eps;

        let (qkv_ptr, qkv_stride, z_ptr, z_stride, z_offset) = match &gdn_w.qkv_gate {
            Qwen4GdnQkvGate::Merged(w) => {
                w.encode_gemm(
                    kernels,
                    stream,
                    scratch.cur.dev_ptr(),
                    n_tok,
                    scratch.gdn_qkvz.dev_ptr(),
                )?;
                let stride = conv_ch + val_dim;
                (
                    scratch.gdn_qkvz.dev_ptr(),
                    stride,
                    scratch.gdn_qkvz.dev_ptr(),
                    stride,
                    conv_ch,
                )
            }
            Qwen4GdnQkvGate::Split { qkv, gate } => {
                let qkv_p = scratch.gdn_qkvz.dev_ptr();
                let z_p = qkv_p + ((n_tok as usize) * (conv_ch as usize) * 4) as u64;
                qkv.encode_gemm(kernels, stream, scratch.cur.dev_ptr(), n_tok, qkv_p)?;
                gate.encode_gemm(kernels, stream, scratch.cur.dev_ptr(), n_tok, z_p)?;
                (qkv_p, conv_ch, z_p, val_dim, 0)
            }
        };

        let fuse_conv_ba: Option<(u64, u32, u32)> = match &gdn_w.beta_alpha {
            Qwen4GdnBetaAlpha::Merged(Qwen4MatrixWeight::F32 {
                view,
                n_rows,
                n_cols,
                ..
            }) if hd == 128
                && qwen4_fuse_gdn_ba_enabled()
                && qwen4_fuse_gdn_conv_enabled()
                && ((batch_slots_ptr != 0 && (1..=16).contains(&n_tok))
                    || (batch_slots_ptr == 0 && (n_tok == 1 || (2..=8).contains(&n_tok)))) =>
            {
                Some((view.dev_ptr(), *n_rows as u32, *n_cols as u32))
            }
            _ => None,
        };

        let mut conv_done = false;
        let mut ba_raw_ready = false;
        let mut ba_processed_in_conv = false;
        if let Some((ba_w, ba_rows, ba_cols)) = fuse_conv_ba {
            if batch_slots_ptr != 0 {
                conv_done = kernels.qwen4_gdn_conv1d_ba_batched(
                    stream,
                    qkv_ptr,
                    qkv_stride,
                    gdn_w.conv1d.dev_ptr(),
                    conv_ptr,
                    batch_slots_ptr,
                    conv_stride,
                    n_tok,
                    h_k,
                    h_v,
                    hd,
                    hd,
                    d_conv,
                    eps,
                    scratch.gdn_q.dev_ptr(),
                    scratch.gdn_k.dev_ptr(),
                    scratch.gdn_v.dev_ptr(),
                    ba_w,
                    ba_rows,
                    ba_cols,
                    scratch.cur.dev_ptr(),
                    gdn_w.dt_bias.dev_ptr(),
                    gdn_w.ssm_a.dev_ptr(),
                    scratch.gdn_beta.dev_ptr(),
                    scratch.gdn_g.dev_ptr(),
                )?;
                ba_processed_in_conv = conv_done;
            } else if n_tok == 1 {
                conv_done = kernels.qwen4_gdn_conv1d_ba_1tok(
                    stream,
                    qkv_ptr,
                    gdn_w.conv1d.dev_ptr(),
                    conv_ptr,
                    h_k,
                    h_v,
                    hd,
                    hd,
                    d_conv,
                    eps,
                    scratch.gdn_q.dev_ptr(),
                    scratch.gdn_k.dev_ptr(),
                    scratch.gdn_v.dev_ptr(),
                    ba_w,
                    ba_rows,
                    ba_cols,
                    scratch.cur.dev_ptr(),
                    scratch.gdn_ba.dev_ptr(),
                )?;
                ba_raw_ready = conv_done;
            } else {
                conv_done = kernels.qwen4_gdn_conv1d_ba_ntok(
                    stream,
                    qkv_ptr,
                    qkv_stride,
                    gdn_w.conv1d.dev_ptr(),
                    conv_ptr,
                    n_tok,
                    h_k,
                    h_v,
                    hd,
                    hd,
                    d_conv,
                    eps,
                    scratch.gdn_q.dev_ptr(),
                    scratch.gdn_k.dev_ptr(),
                    scratch.gdn_v.dev_ptr(),
                    ba_w,
                    ba_rows,
                    ba_cols,
                    scratch.cur.dev_ptr(),
                    gdn_w.dt_bias.dev_ptr(),
                    gdn_w.ssm_a.dev_ptr(),
                    scratch.gdn_beta.dev_ptr(),
                    scratch.gdn_g.dev_ptr(),
                )?;
                ba_processed_in_conv = conv_done;
            }
        }

        let (ba_ptr, alpha_ptr) = match &gdn_w.beta_alpha {
            Qwen4GdnBetaAlpha::Merged(_) if ba_raw_ready || ba_processed_in_conv => {
                (scratch.gdn_ba.dev_ptr(), 0u64)
            }
            Qwen4GdnBetaAlpha::Merged(w) => {
                w.encode_gemm(
                    kernels,
                    stream,
                    scratch.cur.dev_ptr(),
                    n_tok,
                    scratch.gdn_ba.dev_ptr(),
                )?;
                (scratch.gdn_ba.dev_ptr(), 0u64)
            }
            Qwen4GdnBetaAlpha::Split { beta, alpha } => {
                let b_p = scratch.gdn_ba.dev_ptr();
                let a_p = b_p + ((n_tok as usize) * (h_v as usize) * 4) as u64;
                beta.encode_gemm(kernels, stream, scratch.cur.dev_ptr(), n_tok, b_p)?;
                alpha.encode_gemm(kernels, stream, scratch.cur.dev_ptr(), n_tok, a_p)?;
                (b_p, a_p)
            }
        };

        let fuse_1tok_ba = batch_slots_ptr == 0
            && n_tok == 1
            && alpha_ptr == 0
            && hd == 128
            && qwen4_fuse_gdn_ba_enabled();
        if !fuse_1tok_ba && !ba_processed_in_conv {
            kernels.qwen4_gdn_beta_decay(
                stream,
                ba_ptr,
                alpha_ptr,
                gdn_w.dt_bias.dev_ptr(),
                gdn_w.ssm_a.dev_ptr(),
                n_tok,
                h_v,
                scratch.gdn_beta.dev_ptr(),
                scratch.gdn_g.dev_ptr(),
            )?;
        }

        if !conv_done {
            kernels.qwen4_gdn_conv1d_silu_l2norm(
                stream,
                qkv_ptr,
                qkv_stride,
                gdn_w.conv1d.dev_ptr(),
                conv_ptr,
                n_tok,
                h_k,
                h_v,
                hd,
                hd,
                d_conv,
                eps,
                batch_slots_ptr,
                conv_stride,
                scratch.gdn_q.dev_ptr(),
                scratch.gdn_k.dev_ptr(),
                scratch.gdn_v.dev_ptr(),
            )?;
        }

        let fuse_gdn_norm = qwen4_fuse_gdn_norm_enabled() && hd <= 256;
        if fuse_gdn_norm {
            if fuse_1tok_ba {
                kernels.qwen4_gdn_recurrence_1tok_ba_gated(
                    stream,
                    scratch.gdn_q.dev_ptr(),
                    scratch.gdn_k.dev_ptr(),
                    scratch.gdn_v.dev_ptr(),
                    ba_ptr,
                    gdn_w.dt_bias.dev_ptr(),
                    gdn_w.ssm_a.dev_ptr(),
                    ssm_ptr,
                    h_k,
                    h_v,
                    hd,
                    scratch.gdn_out.dev_ptr(),
                    z_ptr,
                    z_stride,
                    z_offset,
                    gdn_w.ssm_norm.dev_ptr(),
                    eps,
                    scratch.gdn_done.dev_ptr(),
                )?;
            } else {
                kernels.qwen4_gdn_recurrence_gated(
                    stream,
                    scratch.gdn_q.dev_ptr(),
                    scratch.gdn_k.dev_ptr(),
                    scratch.gdn_v.dev_ptr(),
                    scratch.gdn_g.dev_ptr(),
                    scratch.gdn_beta.dev_ptr(),
                    ssm_ptr,
                    n_tok,
                    h_k,
                    h_v,
                    hd,
                    hd,
                    batch_slots_ptr,
                    ssm_stride,
                    scratch.gdn_out.dev_ptr(),
                    z_ptr,
                    z_stride,
                    z_offset,
                    gdn_w.ssm_norm.dev_ptr(),
                    eps,
                    scratch.gdn_done.dev_ptr(),
                )?;
            }
        } else {
            kernels.qwen4_gdn_recurrence(
                stream,
                scratch.gdn_q.dev_ptr(),
                scratch.gdn_k.dev_ptr(),
                scratch.gdn_v.dev_ptr(),
                scratch.gdn_g.dev_ptr(),
                scratch.gdn_beta.dev_ptr(),
                ssm_ptr,
                n_tok,
                h_k,
                h_v,
                hd,
                hd,
                batch_slots_ptr,
                ssm_stride,
                scratch.gdn_out.dev_ptr(),
            )?;

            kernels.qwen4_gdn_sigmoid_gated_rmsnorm(
                stream,
                scratch.gdn_out.dev_ptr(),
                z_ptr,
                z_stride,
                z_offset,
                gdn_w.ssm_norm.dev_ptr(),
                n_tok,
                h_v,
                hd,
                eps,
                scratch.gdn_out.dev_ptr(),
            )?;
        }

        gdn_w.ssm_out.encode_gemm(
            kernels,
            stream,
            scratch.gdn_out.dev_ptr(),
            n_tok,
            scratch.block_out.dev_ptr(),
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_qsa_layer(
        qsa_w: &Qwen4QsaWeights,
        cache: &BatchedQsaCache,
        slot_single: Option<(usize, u32)>,
        dense_splits: u32,
        n_dense: u32,
        max_blocks: u32,
        block_scores_ptr: u64,
        top_blocks_ptr: u64,
        cfg: &Qwen4Config,
        kernels: &CudaKernels,
        stream: &CudaStream,
        scratch: &BatchQwen4Scratch,
        n_tok: u32,
    ) -> Result<()> {
        let n_heads = cfg.n_heads as u32;
        let n_kv = cfg.n_kv_heads as u32;
        let hd = cfg.head_dim as u32;
        let vd = cfg.value_dim as u32;
        let rope_dim = cfg.rope_dim as u32;
        let rope_theta = cfg.rope_theta;
        let eps = cfg.rms_norm_eps;
        let attn_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();

        let (kv_k_ptr, kv_v_ptr, imm_start_pos, batch_pos_ptr, batch_kv_off_ptr, batch_slots_ptr) =
            match slot_single {
                Some((slot, start_pos)) => {
                    let kv_byte_off = (slot * cache.kv_slot_elems() * 2) as u64;
                    (
                        cache.k_buf.dev_ptr() + kv_byte_off,
                        cache.v_buf.dev_ptr() + kv_byte_off,
                        start_pos,
                        0u64,
                        0u64,
                        0u64,
                    )
                }
                None => (
                    cache.k_buf.dev_ptr(),
                    cache.v_buf.dev_ptr(),
                    0u32,
                    scratch.batch_pos.dev_ptr(),
                    scratch.batch_kv_offsets.dev_ptr(),
                    scratch.batch_slots.dev_ptr(),
                ),
            };

        if qwen4_merge_qkv_enabled() && hd == vd && n_tok <= 16 {
            if let Some(qkv_w) = &qsa_w.attn_qkv {
                let q_dim = n_heads * hd;
                let kv_dim = n_kv * hd;
                let qkv_ptr = scratch.qsa_qkv.dev_ptr();
                qkv_w.encode_gemm(kernels, stream, scratch.cur.dev_ptr(), n_tok, qkv_ptr)?;
                kernels.qwen4_qsa_qknorm_rope_kvwrite_packed(
                    stream,
                    qkv_ptr,
                    qkv_ptr + (2 * q_dim as u64) * 4,
                    qkv_ptr + ((2 * q_dim + kv_dim) as u64) * 4,
                    qsa_w.attn_q_norm.dev_ptr(),
                    qsa_w.attn_k_norm.dev_ptr(),
                    kv_k_ptr,
                    kv_v_ptr,
                    n_tok,
                    n_heads,
                    n_kv,
                    hd,
                    rope_dim,
                    rope_theta,
                    eps,
                    imm_start_pos,
                    0,
                    false,
                    batch_pos_ptr,
                    batch_kv_off_ptr,
                    batch_kv_off_ptr,
                    scratch.qsa_q.dev_ptr(),
                    scratch.qsa_gate.dev_ptr(),
                    2 * q_dim + 2 * kv_dim,
                )?;
            } else {
                qsa_w.attn_q.encode_gemm(
                    kernels,
                    stream,
                    scratch.cur.dev_ptr(),
                    n_tok,
                    scratch.qsa_q_full.dev_ptr(),
                )?;
                qsa_w.attn_k.encode_gemm(
                    kernels,
                    stream,
                    scratch.cur.dev_ptr(),
                    n_tok,
                    scratch.qsa_k.dev_ptr(),
                )?;
                qsa_w.attn_v.encode_gemm(
                    kernels,
                    stream,
                    scratch.cur.dev_ptr(),
                    n_tok,
                    scratch.qsa_v.dev_ptr(),
                )?;

                kernels.qwen4_qsa_qknorm_rope_kvwrite(
                    stream,
                    scratch.qsa_q_full.dev_ptr(),
                    scratch.qsa_k.dev_ptr(),
                    scratch.qsa_v.dev_ptr(),
                    qsa_w.attn_q_norm.dev_ptr(),
                    qsa_w.attn_k_norm.dev_ptr(),
                    kv_k_ptr,
                    kv_v_ptr,
                    n_tok,
                    n_heads,
                    n_kv,
                    hd,
                    rope_dim,
                    rope_theta,
                    eps,
                    imm_start_pos,
                    0,
                    false,
                    batch_pos_ptr,
                    batch_kv_off_ptr,
                    batch_kv_off_ptr,
                    scratch.qsa_q.dev_ptr(),
                    scratch.qsa_gate.dev_ptr(),
                )?;
            }
        } else {
            qsa_w.attn_q.encode_gemm(
                kernels,
                stream,
                scratch.cur.dev_ptr(),
                n_tok,
                scratch.qsa_q_full.dev_ptr(),
            )?;
            qsa_w.attn_k.encode_gemm(
                kernels,
                stream,
                scratch.cur.dev_ptr(),
                n_tok,
                scratch.qsa_k.dev_ptr(),
            )?;
            qsa_w.attn_v.encode_gemm(
                kernels,
                stream,
                scratch.cur.dev_ptr(),
                n_tok,
                scratch.qsa_v.dev_ptr(),
            )?;

            kernels.qwen4_qsa_qknorm_rope_kvwrite(
                stream,
                scratch.qsa_q_full.dev_ptr(),
                scratch.qsa_k.dev_ptr(),
                scratch.qsa_v.dev_ptr(),
                qsa_w.attn_q_norm.dev_ptr(),
                qsa_w.attn_k_norm.dev_ptr(),
                kv_k_ptr,
                kv_v_ptr,
                n_tok,
                n_heads,
                n_kv,
                hd,
                rope_dim,
                rope_theta,
                eps,
                imm_start_pos,
                0,
                false,
                batch_pos_ptr,
                batch_kv_off_ptr,
                batch_kv_off_ptr,
                scratch.qsa_q.dev_ptr(),
                scratch.qsa_gate.dev_ptr(),
            )?;
        }

        if let Some(idx_w) = &qsa_w.indexer {
            if let (Some(k_raw_buf), Some(k_pool_buf)) = (&cache.k_raw_buf, &cache.k_pool_buf) {
                let (k_raw_ptr, k_pool_ptr, kraw_stride, kpool_stride) = match slot_single {
                    Some((slot, _)) => (
                        k_raw_buf.dev_ptr() + (slot * cache.kraw_slot_elems() * 4) as u64,
                        k_pool_buf.dev_ptr() + (slot * cache.kpool_slot_elems() * 4) as u64,
                        0u64,
                        0u64,
                    ),
                    None => (
                        k_raw_buf.dev_ptr(),
                        k_pool_buf.dev_ptr(),
                        cache.kraw_slot_elems() as u64,
                        cache.kpool_slot_elems() as u64,
                    ),
                };

                idx_w.k_proj.encode_gemm(
                    kernels,
                    stream,
                    scratch.cur.dev_ptr(),
                    n_tok,
                    scratch.qsa_idx_k.dev_ptr(),
                )?;
                kernels.qwen4_qsa_indexer_update_pool(
                    stream,
                    scratch.qsa_idx_k.dev_ptr(),
                    idx_w.k_norm.dev_ptr(),
                    k_raw_ptr,
                    k_pool_ptr,
                    n_tok,
                    cfg.indexer_head_dim as u32,
                    cache.compress_ratio as u32,
                    rope_dim,
                    rope_theta,
                    eps,
                    imm_start_pos,
                    0,
                    false,
                    batch_pos_ptr,
                    batch_slots_ptr,
                    kraw_stride,
                    kpool_stride,
                )?;

                // Tokens [n_dense, n_tok) use the sparse indexer path (single-stream bucket 4).
                let n_sparse = n_tok - n_dense.min(n_tok);
                if n_sparse > 0 {
                    let off = n_dense as u64;
                    let tok_f32 = |base: u64, dim: u32| base + off * dim as u64 * 4;
                    idx_w.q_proj.encode_gemm(
                        kernels,
                        stream,
                        tok_f32(scratch.cur.dev_ptr(), cfg.hidden_size as u32),
                        n_sparse,
                        scratch.qsa_idx_q.dev_ptr(),
                    )?;
                    let sub = |p: u64, elem: u64| if p == 0 { 0 } else { p + off * elem };
                    kernels.qwen4_qsa_indexer_topk_and_attn_gated(
                        stream,
                        scratch.qsa_idx_q.dev_ptr(),
                        idx_w.q_norm.dev_ptr(),
                        k_pool_ptr,
                        tok_f32(scratch.qsa_q.dev_ptr(), n_heads * hd),
                        kv_k_ptr,
                        kv_v_ptr,
                        n_sparse,
                        n_heads,
                        n_kv,
                        hd,
                        cfg.indexer_n_heads as u32,
                        cfg.indexer_head_dim as u32,
                        cache.compress_ratio as u32,
                        cfg.indexer_top_k as u32,
                        rope_dim,
                        rope_theta,
                        eps,
                        attn_scale,
                        imm_start_pos,
                        0,
                        false,
                        sub(batch_pos_ptr, 4),
                        sub(batch_kv_off_ptr, 8),
                        sub(batch_kv_off_ptr, 8),
                        sub(batch_slots_ptr, 4),
                        kpool_stride,
                        max_blocks,
                        block_scores_ptr,
                        top_blocks_ptr,
                        tok_f32(scratch.qsa_attn_out.dev_ptr(), n_heads * vd),
                        tok_f32(scratch.qsa_gate.dev_ptr(), n_heads * vd),
                    )?;
                }
            }
        }

        let n_dense = n_dense.min(n_tok);
        let exact = batch_exact_enabled();
        let can_gqa8 = qwen4_dense_gqa8_enabled()
            && hd == 256
            && vd == 256
            && n_kv > 0
            && n_heads == n_kv * 8
            && n_heads <= 16;
        let mut dense_gate_applied = false;
        if n_dense > 0 {
            if let Some((_, start_pos)) = slot_single {
                if can_gqa8 && (n_tok == 1 || (exact && (n_tok as usize) <= MAX_VERIFY_TOKENS)) {
                    kernels.qwen4_qsa_dense_attn_gqa8_gated(
                        stream,
                        scratch.qsa_q.dev_ptr(),
                        kv_k_ptr,
                        kv_v_ptr,
                        n_tok,
                        n_heads,
                        n_kv,
                        hd,
                        0,
                        attn_scale,
                        start_pos,
                        0,
                        false,
                        0,
                        0,
                        0,
                        0,
                        scratch.qsa_attn_out.dev_ptr(),
                        scratch.qsa_gate.dev_ptr(),
                    )?;
                    dense_gate_applied = true;
                } else if n_tok == 1 {
                    kernels.flash_decoding_splitk_indirect_mode_gated(
                        stream,
                        scratch.qsa_q.dev_ptr(),
                        kv_k_ptr,
                        kv_v_ptr,
                        n_heads,
                        n_kv,
                        hd,
                        vd,
                        attn_scale,
                        0.0,
                        0,
                        0,
                        if exact { QWEN4_DENSE_ATTN_SPLITS } else { dense_splits },
                        1,
                        start_pos,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        scratch.attn_partial_o.dev_ptr(),
                        scratch.attn_partial_ml.dev_ptr(),
                        scratch.qsa_attn_out.dev_ptr(),
                        scratch.qsa_gate.dev_ptr(),
                    )?;
                    dense_gate_applied = true;
                } else if exact && (n_tok as usize) <= MAX_VERIFY_TOKENS {
                    // Short prefill chunk: same kernel and splits as single-stream prefill.
                    kernels.flash_decoding_splitk_indirect_mode_wide_gated(
                        stream,
                        scratch.qsa_q.dev_ptr(),
                        kv_k_ptr,
                        kv_v_ptr,
                        n_heads,
                        n_kv,
                        hd,
                        vd,
                        attn_scale,
                        0.0,
                        0,
                        0,
                        QWEN4_DENSE_ATTN_SPLITS,
                        n_tok,
                        start_pos,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        scratch.attn_partial_o.dev_ptr(),
                        scratch.attn_partial_ml.dev_ptr(),
                        scratch.qsa_attn_out.dev_ptr(),
                        scratch.qsa_gate.dev_ptr(),
                    )?;
                    dense_gate_applied = true;
                } else {
                    kernels.flash_attention_prefill(
                        stream,
                        scratch.qsa_q.dev_ptr(),
                        kv_k_ptr,
                        kv_v_ptr,
                        n_tok,
                        start_pos,
                        0,
                        false,
                        n_heads,
                        n_kv,
                        hd,
                        vd,
                        attn_scale,
                        0.0,
                        0,
                        0,
                        0,
                        0,
                        scratch.qsa_attn_out.dev_ptr(),
                    )?;
                }
            } else if can_gqa8 && (n_dense as usize) <= 16 {
                kernels.qwen4_qsa_dense_attn_gqa8_gated(
                    stream,
                    scratch.qsa_q.dev_ptr(),
                    kv_k_ptr,
                    kv_v_ptr,
                    n_dense,
                    n_heads,
                    n_kv,
                    hd,
                    if exact { 0 } else { dense_splits },
                    attn_scale,
                    0,
                    0,
                    false,
                    0,
                    batch_pos_ptr,
                    batch_kv_off_ptr,
                    batch_kv_off_ptr,
                    scratch.qsa_attn_out.dev_ptr(),
                    scratch.qsa_gate.dev_ptr(),
                )?;
                dense_gate_applied = true;
            } else if exact {
                // One token per slot: the 256-thread split-K kernel with the single-stream
                // split count gives each slot the exact arithmetic of 1-token decode.
                kernels.flash_decoding_splitk_indirect_mode_wide_gated(
                    stream,
                    scratch.qsa_q.dev_ptr(),
                    kv_k_ptr,
                    kv_v_ptr,
                    n_heads,
                    n_kv,
                    hd,
                    vd,
                    attn_scale,
                    0.0,
                    0,
                    0,
                    QWEN4_DENSE_ATTN_SPLITS,
                    n_dense,
                    0,
                    0,
                    0,
                    0,
                    batch_pos_ptr,
                    batch_kv_off_ptr,
                    batch_kv_off_ptr,
                    scratch.attn_partial_o.dev_ptr(),
                    scratch.attn_partial_ml.dev_ptr(),
                    scratch.qsa_attn_out.dev_ptr(),
                    scratch.qsa_gate.dev_ptr(),
                )?;
                dense_gate_applied = true;
            } else {
                kernels.flash_decoding_splitk_indirect_mode_gated(
                    stream,
                    scratch.qsa_q.dev_ptr(),
                    kv_k_ptr,
                    kv_v_ptr,
                    n_heads,
                    n_kv,
                    hd,
                    vd,
                    attn_scale,
                    0.0,
                    0,
                    0,
                    dense_splits,
                    n_dense,
                    0,
                    0,
                    0,
                    0,
                    batch_pos_ptr,
                    batch_kv_off_ptr,
                    batch_kv_off_ptr,
                    scratch.attn_partial_o.dev_ptr(),
                    scratch.attn_partial_ml.dev_ptr(),
                    scratch.qsa_attn_out.dev_ptr(),
                    scratch.qsa_gate.dev_ptr(),
                )?;
                dense_gate_applied = true;
            }
        }

        if n_dense > 0 && !dense_gate_applied {
            kernels.qwen4_qsa_sigmoid_gate(
                stream,
                scratch.qsa_attn_out.dev_ptr(),
                scratch.qsa_gate.dev_ptr(),
                n_dense * n_heads * vd,
            )?;
        }

        qsa_w.attn_output.encode_gemm(
            kernels,
            stream,
            scratch.qsa_attn_out.dev_ptr(),
            n_tok,
            scratch.block_out.dev_ptr(),
        )?;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Public Batch API
    // -----------------------------------------------------------------------

    pub fn prefill_slot(
        &mut self,
        slot: usize,
        tokens: &[u32],
        chunk_size: usize,
        sampling_mode: SamplingMode,
    ) -> Result<PrefillOutput> {
        let _fast_gemm = FastNtokGemmGuard::new();
        if tokens.is_empty() {
            return Err(EngineError::InvalidArgument(
                "prefill_slot requires >= 1 token".into(),
            ));
        }
        self.warmup()?;
        self.reset_slot(slot)?;
        self.ensure_kv_capacity(tokens.len() + 64)?;

        let wall_start = Instant::now();
        let cfg = self.weights.config().clone();
        let max_moe_tok = (MOE_PREFILL_MAX_PAIRS / cfg.n_experts_used.max(1)).max(1);
        let mut eff_chunk = chunk_size
            .clamp(1, self.scratch.max_tok)
            .min(max_moe_tok);
        // Same short-prompt rule as single-stream prefill (LOOPY_QWEN4_EXACT_PREFILL): short
        // prompts prefill in verify-sized windows so each slot matches single-stream Off.
        if batch_exact_enabled() && tokens.len() <= exact_prefill_max_tokens() {
            eff_chunk = eff_chunk.min(MAX_VERIFY_TOKENS);
        }
        let kpool = cfg
            .layers
            .iter()
            .find(|l| !l.is_recurrent)
            .map(|l| l.compress_ratio)
            .unwrap_or(0);
        let dense_limit = if kpool > 0 {
            cfg.indexer_top_k + kpool - 1
        } else {
            usize::MAX
        };

        self.slot_history[slot].extend_from_slice(tokens);

        let mut total_gpu_ms = 0.0f64;
        let mut first_token = 0u32;
        let mut last_logits = None;

        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk_len = (tokens.len() - offset).min(eff_chunk);
            let chunk = &tokens[offset..offset + chunk_len];
            let is_last_chunk = offset + chunk_len == tokens.len();
            let end_pos = offset + chunk_len - 1;
            let use_sparse = kpool > 0 && (end_pos + 1) > dense_limit;

            let (max_blocks, scores_ptr, top_ptr) = if use_sparse {
                let mb = self
                    .qsa_caches
                    .iter()
                    .flatten()
                    .map(BatchedQsaCache::max_blocks)
                    .max()
                    .unwrap_or(1);
                let n_top = (cfg.indexer_top_k / kpool).max(1);
                let (sp, tp, reallocated) = self.scratch.ensure_indexer_scratch(
                    &self.device,
                    &self.stream,
                    chunk_len,
                    mb,
                    n_top,
                )?;
                if reallocated {
                    self.batch_graphs.clear();
                }
                (mb as u32, sp, tp)
            } else {
                (0, 0, 0)
            };

            self.scratch.host_tok_ids.write_pod(chunk)?;
            self.scratch.tok_ids.upload_from_pinned_async(
                &self.stream,
                &self.scratch.host_tok_ids,
                chunk_len * 4,
            )?;

            if let (Some(pg), Some(hist), Some(hasher), Some(ple_emb)) = (
                self.weights.ple_gpu(),
                self.ple_hist.as_ref(),
                self.ple_hasher.as_ref(),
                self.scratch.ple_emb.as_ref(),
            ) {
                hist.copy_d2d_async(
                    (slot * self.ple_hist_slot_elems + offset) * 4,
                    self.scratch.tok_ids.dev_ptr(),
                    chunk_len * 4,
                    &self.stream,
                )?;
                self.kernels.qwen4_ple_gather(
                    &self.stream,
                    pg.table_dev,
                    pg.ggml_type,
                    pg.row_bytes,
                    pg.n_rows,
                    hasher.head_dim() as u32,
                    hasher.n_heads() as u32,
                    hasher.heads_per_ngram as u32,
                    hasher.ngram_size as u32,
                    hasher.eos_token_id,
                    pg.params.dev_ptr(),
                    hist.dev_ptr() + (slot * self.ple_hist_slot_elems * 4) as u64,
                    0,
                    offset as u32,
                    chunk_len as u32,
                    pg.scale,
                    ple_emb.dev_ptr(),
                )?;
            } else if let Some(hasher) = &self.ple_hasher {
                let ple_dim = hasher.output_dim();
                let host_buf = self.scratch.host_ple.as_mut().unwrap();
                let dev_buf = self.scratch.ple_emb.as_ref().unwrap();
                let elems = chunk_len * ple_dim;
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(host_buf.raw_mut_ptr() as *mut f32, elems)
                };
                gather_ple_rows_parallel(
                    hasher,
                    self.weights.gguf(),
                    &self.slot_history[slot],
                    offset,
                    chunk_len,
                    dst,
                )?;
                dev_buf.upload_from_pinned_async(&self.stream, host_buf, elems * 4)?;
            }

            self.scratch.ev_start.record(&self.stream)?;
            self.encode_layers(
                chunk_len as u32,
                Some((slot, offset as u32)),
                1,
                if use_sparse { 0 } else { chunk_len as u32 },
                max_blocks,
                scores_ptr,
                top_ptr,
            )?;

            if is_last_chunk {
                let last_cur_ptr =
                    self.scratch.cur.dev_ptr() + ((chunk_len - 1) * cfg.hidden_size * 4) as u64;
                match sampling_mode {
                    SamplingMode::Greedy => {
                        Self::encode_lm_head_argmax(
                            &self.weights,
                            &self.kernels,
                            &self.stream,
                            &self.scratch,
                            last_cur_ptr,
                            1,
                        )?;
                        self.scratch.out_tokens.download_to_pinned_async(
                            &self.stream,
                            &mut self.scratch.host_out_tokens,
                            4,
                        )?;
                    }
                    SamplingMode::Logits => {
                        let logits_ptr = self.scratch.ensure_logits(&self.device, cfg.vocab_size)?;
                        match self.weights.lm_head() {
                            Qwen4MatrixWeight::Q6_K(p) => self.kernels.lm_head_q6k_logits(
                                &self.stream,
                                p.as_view(),
                                last_cur_ptr,
                                1,
                                0.0,
                                logits_ptr,
                            )?,
                            Qwen4MatrixWeight::Q8_0(p) => self.kernels.lm_head_q8_0_logits(
                                &self.stream,
                                p.qs.dev_ptr(),
                                p.scales.dev_ptr(),
                                p.n_rows as u32,
                                p.n_cols as u32,
                                last_cur_ptr,
                                1,
                                logits_ptr,
                            )?,
                            _ => {
                                let (qt, view) =
                                    self.weights.output_weight_raw.as_ref().ok_or_else(|| {
                                        EngineError::Unsupported(
                                            "missing raw lm_head fallback".into(),
                                        )
                                    })?;
                                self.kernels.lm_head_raw_logits(
                                    &self.stream,
                                    *qt,
                                    view.dev_ptr(),
                                    cfg.vocab_size as u32,
                                    cfg.hidden_size as u32,
                                    last_cur_ptr,
                                    1,
                                    0.0,
                                    logits_ptr,
                                )?;
                            }
                        }
                    }
                }
            }

            self.scratch.ev_end.record(&self.stream)?;
            self.stream.synchronize()?;
            total_gpu_ms += CudaEvent::elapsed_ms(&self.scratch.ev_start, &self.scratch.ev_end)?;

            if is_last_chunk {
                match sampling_mode {
                    SamplingMode::Greedy => {
                        first_token = self.scratch.host_out_tokens.read_pod::<u32>()?;
                    }
                    SamplingMode::Logits => {
                        let v = self
                            .scratch
                            .logits
                            .as_ref()
                            .unwrap()
                            .read_f32(&self.stream, cfg.vocab_size)?;
                        first_token = loopy_core::greedy_argmax(&v);
                        last_logits = Some(v);
                    }
                }
            }

            offset += chunk_len;
        }

        self.slot_lens[slot] = tokens.len();
        let wall_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
        let eff_gb_s = if total_gpu_ms > 0.0 {
            (tokens.len() as f64) * (self.weights.active_bytes_per_token() as f64)
                / (total_gpu_ms * 1e6)
        } else {
            0.0
        };

        Ok(PrefillOutput {
            next_token_id: first_token,
            logits: last_logits,
            prompt_tokens: tokens.len(),
            gpu_ms: total_gpu_ms,
            wall_ms,
            eff_gb_s,
        })
    }

    fn encode_lm_head_logits_slice(
        weights: &Qwen4Weights,
        kernels: &CudaKernels,
        stream: &CudaStream,
        cur_ptr: u64,
        n_tok: u32,
        logits_ptr: u64,
    ) -> Result<()> {
        let cfg = weights.config();
        match weights.lm_head() {
            Qwen4MatrixWeight::Q6_K(p) => kernels.lm_head_q6k_logits(
                stream,
                p.as_view(),
                cur_ptr,
                n_tok,
                0.0,
                logits_ptr,
            )?,
            Qwen4MatrixWeight::Q8_0(p) => kernels.lm_head_q8_0_logits(
                stream,
                p.qs.dev_ptr(),
                p.scales.dev_ptr(),
                p.n_rows as u32,
                p.n_cols as u32,
                cur_ptr,
                n_tok,
                logits_ptr,
            )?,
            _ => {
                let (qt, view) = weights.output_weight_raw.as_ref().ok_or_else(|| {
                    EngineError::Unsupported("missing raw lm_head fallback".into())
                })?;
                kernels.lm_head_raw_logits(
                    stream,
                    *qt,
                    view.dev_ptr(),
                    cfg.vocab_size as u32,
                    cfg.hidden_size as u32,
                    cur_ptr,
                    n_tok,
                    0.0,
                    logits_ptr,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::type_complexity)]
    fn prepare_batch_step(
        &mut self,
        active: &[(usize, u32)],
    ) -> Result<(Vec<usize>, usize, u32, u32, u32, u64, u64)> {
        let n_active = active.len();
        let mut max_pos = 0usize;
        for &(slot, _) in active {
            if slot >= self.max_batch {
                return Err(EngineError::InvalidArgument(format!(
                    "slot {slot} out of range (max_batch={})",
                    self.max_batch
                )));
            }
            max_pos = max_pos.max(self.slot_lens[slot]);
        }
        self.ensure_kv_capacity(max_pos + 32)?;

        let kv_slot_elems = self
            .qsa_caches
            .iter()
            .flatten()
            .next()
            .map(BatchedQsaCache::kv_slot_elems)
            .unwrap_or(0);

        let exact = batch_exact_enabled();
        let bucket = self.batch_bucket_for_pos(max_pos);
        // Exact mode decides sparse vs dense attention per slot (as single-stream decode does
        // at that slot's position) and orders dense slots first so each attention kernel
        // runs on a contiguous token range. Legacy mode uses one choice for the whole batch.
        let slot_sparse = |pos: usize| -> bool {
            if exact {
                self.batch_bucket_for_pos(pos) == 3
            } else {
                bucket == 3
            }
        };
        let mut order: Vec<usize> = (0..n_active).collect();
        if exact {
            order.sort_by_key(|&i| slot_sparse(self.slot_lens[active[i].0]));
        }
        let n_dense = order
            .iter()
            .filter(|&&i| !slot_sparse(self.slot_lens[active[i].0]))
            .count();
        let use_sparse = n_dense < n_active;

        let mut tok_ids = Vec::with_capacity(n_active);
        let mut slots_u32 = Vec::with_capacity(n_active);
        let mut pos_u32 = Vec::with_capacity(n_active);
        let mut kv_offs = Vec::with_capacity(n_active);
        for &i in &order {
            let (slot, tok) = active[i];
            let pos = self.slot_lens[slot];
            tok_ids.push(tok);
            slots_u32.push(slot as u32);
            pos_u32.push(pos as u32);
            kv_offs.push((slot * kv_slot_elems) as u64);
            self.slot_history[slot].push(tok);
        }

        self.scratch.host_tok_ids.write_pod(&tok_ids)?;
        self.scratch.tok_ids.upload_from_pinned_async(
            &self.stream,
            &self.scratch.host_tok_ids,
            n_active * 4,
        )?;
        self.scratch.host_batch_slots.write_pod(&slots_u32)?;
        self.scratch.batch_slots.upload_from_pinned_async(
            &self.stream,
            &self.scratch.host_batch_slots,
            n_active * 4,
        )?;
        self.scratch.host_batch_pos.write_pod(&pos_u32)?;
        self.scratch.batch_pos.upload_from_pinned_async(
            &self.stream,
            &self.scratch.host_batch_pos,
            n_active * 4,
        )?;
        self.scratch.host_batch_kv_offsets.write_pod(&kv_offs)?;
        self.scratch.batch_kv_offsets.upload_from_pinned_async(
            &self.stream,
            &self.scratch.host_batch_kv_offsets,
            n_active * 8,
        )?;

        if self.ple_hist.is_none() || self.weights.ple_gpu().is_none() {
            if let Some(hasher) = &self.ple_hasher {
                let ple_dim = hasher.output_dim();
                let host_buf = self.scratch.host_ple.as_mut().unwrap();
                let dev_buf = self.scratch.ple_emb.as_ref().unwrap();
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        host_buf.raw_mut_ptr() as *mut f32,
                        n_active * ple_dim,
                    )
                };
                for (b, &i) in order.iter().enumerate() {
                    let slot = active[i].0;
                    let pos = self.slot_lens[slot];
                    hasher.gather_ple_rows_f32(
                        self.weights.gguf(),
                        &self.slot_history[slot],
                        pos,
                        1,
                        &mut dst[b * ple_dim..(b + 1) * ple_dim],
                    )?;
                }
                dev_buf.upload_from_pinned_async(&self.stream, host_buf, n_active * ple_dim * 4)?;
            }
        }

        let dense_splits = Self::batched_n_splits_for_bucket(bucket);
        let (max_blocks, scores_ptr, top_ptr) = if use_sparse {
            let cfg = self.weights.config();
            let mb = self
                .qsa_caches
                .iter()
                .flatten()
                .map(BatchedQsaCache::max_blocks)
                .max()
                .unwrap_or(1);
            let kpool = self
                .qsa_caches
                .iter()
                .flatten()
                .map(|c| c.compress_ratio)
                .find(|&r| r > 0)
                .unwrap_or(4);
            let n_top = (cfg.indexer_top_k / kpool).max(1);
            let (sp, tp, reallocated) = self.scratch.ensure_indexer_scratch(
                &self.device,
                &self.stream,
                n_active,
                mb,
                n_top,
            )?;
            if reallocated {
                self.batch_graphs.clear();
            }
            (mb as u32, sp, tp)
        } else {
            (0, 0, 0)
        };

        Ok((order, n_dense, dense_splits, if exact { 0 } else { bucket as u32 }, max_blocks, scores_ptr, top_ptr))
    }

    pub fn step_batch(&mut self, active: &[(usize, u32)]) -> Result<BatchStepOutput> {
        let _fast_gemm = FastNtokGemmGuard::new();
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

        let wall_start = Instant::now();
        self.warmup()?;

        let (order, n_dense, dense_splits, bucket_key, max_blocks, scores_ptr, top_ptr) =
            self.prepare_batch_step(active)?;

        self.scratch.ev_start.record(&self.stream)?;
        // CUDA Graph per (batch size, dense slot count, split bucket).
        if n_active <= 16 {
            let key = (n_active, n_dense, bucket_key as usize);
            if !self.batch_graphs.contains_key(&key) {
                GraphCapture::begin(&self.stream)?;
                let res = (|| -> Result<()> {
                    self.encode_layers(
                        n_active as u32,
                        None,
                        dense_splits,
                        n_dense as u32,
                        max_blocks,
                        scores_ptr,
                        top_ptr,
                    )?;
                    Self::encode_lm_head_argmax(
                        &self.weights,
                        &self.kernels,
                        &self.stream,
                        &self.scratch,
                        self.scratch.cur.dev_ptr(),
                        n_active as u32,
                    )?;
                    Ok(())
                })();
                match res {
                    Ok(()) => {
                        let exec = GraphCapture::end_instantiate(&self.stream)?;
                        self.batch_graphs.insert(key, exec);
                    }
                    Err(e) => {
                        let _ = GraphCapture::end_instantiate(&self.stream);
                        return Err(e);
                    }
                }
            }
            self.batch_graphs.get(&key).unwrap().launch(&self.stream)?;
        } else {
            self.encode_layers(
                n_active as u32,
                None,
                dense_splits,
                n_dense as u32,
                max_blocks,
                scores_ptr,
                top_ptr,
            )?;
            Self::encode_lm_head_argmax(
                &self.weights,
                &self.kernels,
                &self.stream,
                &self.scratch,
                self.scratch.cur.dev_ptr(),
                n_active as u32,
            )?;
        }

        self.scratch.out_tokens.download_to_pinned_async(
            &self.stream,
            &mut self.scratch.host_out_tokens,
            n_active * 4,
        )?;
        self.scratch.ev_end.record(&self.stream)?;
        self.stream.synchronize()?;

        let gpu_ms = CudaEvent::elapsed_ms(&self.scratch.ev_start, &self.scratch.ev_end)?;
        let out_toks = self.scratch.host_out_tokens.read_pod_vec::<u32>(n_active)?;
        let mut by_input = vec![0u32; n_active];
        for (b, &i) in order.iter().enumerate() {
            by_input[i] = out_toks[b];
        }
        let mut slot_tokens = Vec::with_capacity(n_active);
        for (i, &(slot, _)) in active.iter().enumerate() {
            self.slot_lens[slot] += 1;
            slot_tokens.push((slot, by_input[i]));
        }

        Ok(BatchStepOutput {
            slot_tokens,
            gpu_ms,
            wall_ms: wall_start.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Runs one batched decode step across `active` slots and returns `(slot, logits)` for host sampling.
    #[allow(clippy::type_complexity)]
    pub fn step_batch_logits(
        &mut self,
        active: &[(usize, u32)],
    ) -> Result<(Vec<(usize, Vec<f32>)>, f64, f64)> {
        let _fast_gemm = FastNtokGemmGuard::new();
        let n_active = active.len();
        if n_active == 0 {
            return Ok((Vec::new(), 0.0, 0.0));
        }
        if n_active > self.max_batch {
            return Err(EngineError::InvalidArgument(format!(
                "active batch {n_active} exceeds max_batch={}",
                self.max_batch
            )));
        }

        let wall_start = Instant::now();
        self.warmup()?;

        let vocab_size = self.weights.config().vocab_size;
        let (order, n_dense, dense_splits, _bucket_key, max_blocks, scores_ptr, top_ptr) =
            self.prepare_batch_step(active)?;
        let logits_ptr = self.scratch.ensure_logits(&self.device, n_active * vocab_size)?;

        self.scratch.ev_start.record(&self.stream)?;
        self.encode_layers(
            n_active as u32,
            None,
            dense_splits,
            n_dense as u32,
            max_blocks,
            scores_ptr,
            top_ptr,
        )?;
        Self::encode_lm_head_logits_slice(
            &self.weights,
            &self.kernels,
            &self.stream,
            self.scratch.cur.dev_ptr(),
            n_active as u32,
            logits_ptr,
        )?;
        self.scratch.ev_end.record(&self.stream)?;
        self.stream.synchronize()?;

        let gpu_ms = CudaEvent::elapsed_ms(&self.scratch.ev_start, &self.scratch.ev_end)?;
        let flat = self
            .scratch
            .logits
            .as_ref()
            .unwrap()
            .read_f32(&self.stream, n_active * vocab_size)?;
        let mut by_input: Vec<Vec<f32>> = vec![Vec::new(); n_active];
        for (b, &i) in order.iter().enumerate() {
            by_input[i] = flat[b * vocab_size..(b + 1) * vocab_size].to_vec();
        }
        let mut out = Vec::with_capacity(n_active);
        for (i, &(slot, _)) in active.iter().enumerate() {
            self.slot_lens[slot] += 1;
            out.push((slot, std::mem::take(&mut by_input[i])));
        }

        Ok((out, gpu_ms, wall_start.elapsed().as_secs_f64() * 1000.0))
    }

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
                "generate_batch_greedy requires max_tokens >= 1".into(),
            ));
        }
        for (i, p) in prompts.iter().enumerate() {
            if p.is_empty() {
                return Err(EngineError::InvalidArgument(format!("prompt {i} is empty")));
            }
        }
        let n_req = prompts.len();
        if n_req == 0 {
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

        let eff_chunk = if chunk_size == 0 {
            self.config.max_prefill_chunk
        } else {
            chunk_size
        };

        let is_stop = |tok: u32| -> Option<StopReason> {
            if eos_token_id == Some(tok) {
                Some(StopReason::Eos)
            } else if stop_token_ids.contains(&tok) {
                Some(StopReason::Stop)
            } else {
                None
            }
        };

        let mut streams: Vec<BatchStreamOutput> = (0..n_req)
            .map(|i| BatchStreamOutput {
                request_index: i,
                slot: i % self.max_batch,
                prompt_tokens: prompts[i].len(),
                generated: Vec::with_capacity(max_tokens),
                ttft_ms: 0.0,
                finished: false,
                stop_reason: StopReason::Length,
            })
            .collect();

        // Admission order. LOOPY_QWEN4_BATCH_SJF=1 (default) prefills shorter prompts first:
        // every request still gets the same tokens, but short prompts reach their first token
        // without waiting behind long prefills, which lowers mean TTFT.
        let sjf = std::env::var("LOOPY_QWEN4_BATCH_SJF").map_or(true, |v| v.trim() != "0");
        let mut admit_order: Vec<usize> = (0..n_req).collect();
        if sjf {
            admit_order.sort_by_key(|&i| prompts[i].len());
        }
        let mut next_req = 0usize;
        // (slot, request_index, pending_input_token)
        let mut active: Vec<(usize, usize, u32)> = Vec::with_capacity(self.max_batch);
        let mut free_slots: Vec<usize> = (0..self.max_batch).rev().collect();

        let mut prefill_wall_ms = 0.0f64;
        let mut decode_wall_ms = 0.0f64;
        let mut decode_gpu_ms = 0.0f64;
        let mut decode_tokens = 0usize;

        let run_start = Instant::now();

        loop {
            // Fill free slots with queued prompts.
            while next_req < n_req && !free_slots.is_empty() {
                let slot = free_slots.pop().unwrap();
                let req_idx = admit_order[next_req];
                next_req += 1;

                let t_pf = Instant::now();
                let pf = self.prefill_slot(slot, prompts[req_idx], eff_chunk, SamplingMode::Greedy)?;
                prefill_wall_ms += t_pf.elapsed().as_secs_f64() * 1000.0;

                let st = &mut streams[req_idx];
                st.slot = slot;
                st.ttft_ms = run_start.elapsed().as_secs_f64() * 1000.0;

                let first_tok = pf.next_token_id;
                if let Some(reason) = is_stop(first_tok) {
                    st.finished = true;
                    st.stop_reason = reason;
                    free_slots.push(slot);
                } else {
                    st.generated.push(first_tok);
                    if st.generated.len() >= max_tokens {
                        st.finished = true;
                        st.stop_reason = StopReason::Length;
                        free_slots.push(slot);
                    } else {
                        active.push((slot, req_idx, first_tok));
                    }
                }
            }

            if active.is_empty() {
                break;
            }

            let step_in: Vec<(usize, u32)> = active.iter().map(|&(s, _, tok)| (s, tok)).collect();
            let step_out = self.step_batch(&step_in)?;
            decode_wall_ms += step_out.wall_ms;
            decode_gpu_ms += step_out.gpu_ms;
            decode_tokens += step_out.slot_tokens.len();

            let mut next_active = Vec::with_capacity(active.len());
            for (i, &(slot, req_idx, _)) in active.iter().enumerate() {
                let next_tok = step_out.slot_tokens[i].1;
                let st = &mut streams[req_idx];
                if let Some(reason) = is_stop(next_tok) {
                    st.finished = true;
                    st.stop_reason = reason;
                    free_slots.push(slot);
                } else {
                    st.generated.push(next_tok);
                    if st.generated.len() >= max_tokens {
                        st.finished = true;
                        st.stop_reason = StopReason::Length;
                        free_slots.push(slot);
                    } else {
                        next_active.push((slot, req_idx, next_tok));
                    }
                }
            }
            active = next_active;
        }

        let total_generated: usize = streams.iter().map(|s| s.generated.len()).sum();
        let agg_decode_tok_per_sec = if decode_wall_ms > 0.0 {
            (decode_tokens as f64) / (decode_wall_ms / 1000.0)
        } else {
            0.0
        };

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

#[cfg(test)]
mod cache_tests {
    use super::*;

    #[test]
    fn growth_checks_overflow_and_keeps_the_old_layout_on_error() {
        assert_eq!(qsa_capacity(65, 0, 4).unwrap(), 68);
        assert!(qsa_capacity(usize::MAX, 0, 4).is_err());
        assert!(qsa_capacity(1, usize::MAX, 1).is_err());
        assert!(cache_size(&[2, usize::MAX]).is_err());

        let dev = CudaDevice::system_default().unwrap();
        let stream = dev.default_stream();
        let mut data = [0u8; 256];
        data[0] = 42;
        data[128] = 23;
        let mut cache = BatchedQsaCache {
            k_buf: dev.alloc_shared_init(&data, None).unwrap(),
            v_buf: dev.alloc_shared_init(&data, None).unwrap(),
            k_raw_buf: Some(dev.alloc_zeroed(512, None).unwrap()),
            k_pool_buf: Some(dev.alloc_zeroed(128, None).unwrap()),
            max_batch: 2,
            n_kv_heads: 1,
            head_dim: 1,
            value_dim: 1,
            // Force a checked error after allocating the next K/V pair.
            indexer_head_dim: usize::MAX / 64,
            compress_ratio: 4,
            capacity: 64,
        };
        let old = (cache.k_buf.dev_ptr(), cache.v_buf.dev_ptr());
        assert!(cache.grow(&dev, stream, 128, &[1, 1]).is_err());
        assert_eq!(cache.capacity, 64);
        assert_eq!((cache.k_buf.dev_ptr(), cache.v_buf.dev_ptr()), old);

        cache.indexer_head_dim = 1;
        cache.grow(&dev, stream, 128, &[1, 1]).unwrap();
        for buf in [&cache.k_buf, &cache.v_buf] {
            let bytes = buf.read_pod::<[u8; 512]>(stream).unwrap();
            assert_eq!((bytes[0], bytes[128], bytes[256]), (42, 0, 23));
        }
    }
}
