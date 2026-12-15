use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

use loopy_core::{GemmaConfig, GemmaVariant};
use loopy_cuda::{
    CudaBuffer, CudaBufferView, CudaDevice, CudaEvent, CudaGraphExec, CudaKernels, CudaMoeVerifyPlan,
    DeviceStepState, GraphCapture, PinnedHostBuffer, MAX_ATTN_SPLITS, MAX_BATCH_SEQS,
    MAX_VERIFY_TOKENS, MOE_MAX_EXPERTS, MOE_MAX_TOP_K, MOE_PREFILL_MAX_PAIRS,
};

use crate::cuda::assistant::Gemma4Assistant;
use crate::cuda::kv_cache::{BatchedKvCache, KvCache, DEFAULT_SWA_SLACK};
use crate::cuda::weights::{ModelWeights, MoeGateUpWeight, QuantWeight};
use crate::error::{EngineError, Result};
use crate::profiler::EngineProfile;

const MAX_CHAIN_HISTORY: usize = 64;
const DECODE_SPLIT_BUCKETS: usize = 4;

#[inline]
fn decode_split_bucket_index(max_pos: usize) -> usize {
    if max_pos <= 64 {
        0
    } else if max_pos <= 256 {
        1
    } else if max_pos <= 1024 {
        2
    } else {
        3
    }
}

#[inline]
fn decode_split_bucket_cap(bucket: usize) -> usize {
    match bucket {
        0 => 64,
        1 => 256,
        2 => 1024,
        _ => 8192,
    }
}

#[inline]
fn select_single_n_splits(eff_pos: usize) -> u32 {
    if eff_pos <= 64 {
        1
    } else if eff_pos <= 256 {
        4
    } else if eff_pos <= 1024 {
        8
    } else {
        16
    }
}

#[inline]
fn select_batched_n_splits(eff_pos: usize) -> u32 {
    if eff_pos <= 256 {
        1
    } else if eff_pos <= 1024 {
        2
    } else {
        4
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SamplingMode {
    Greedy,
    Logits,
}

#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub fp16_acc: bool,
    pub profile: bool,
    pub precompile_shaders: bool,
    pub initial_full_kv_capacity: usize,
    pub swa_slack: usize,
    pub max_batch_tokens: usize,
    pub default_chunk_size: usize,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            fp16_acc: false,
            profile: EngineProfile::from_env().enabled,
            precompile_shaders: true,
            initial_full_kv_capacity: 8192,
            swa_slack: DEFAULT_SWA_SLACK,
            max_batch_tokens: 2048,
            default_chunk_size: 2048,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ForwardWindowOutput {
    pub token_ids: Vec<u32>,
    pub logits: Option<Vec<f32>>,
    pub gpu_ms: f64,
    pub wall_ms: f64,
}

#[derive(Clone, Debug)]
pub struct PrefillOutput {
    pub next_token_id: u32,
    pub logits: Option<Vec<f32>>,
    pub prompt_tokens: usize,
    pub gpu_ms: f64,
    pub wall_ms: f64,
    pub eff_gb_s: f64,
}

pub(crate) enum AttentionKvMode<'a> {
    Single {
        kv: &'a KvCache,
        start_pos: usize,
        indirect_pos: bool,
        split_cap: usize,
    },
    SingleSlot {
        kv: &'a BatchedKvCache,
        slot: usize,
        start_pos: usize,
    },
    Batched {
        kv: &'a BatchedKvCache,
        batch_pos: &'a CudaBuffer,
        swa_k_offsets: &'a CudaBuffer,
        swa_v_offsets: &'a CudaBuffer,
        full_k_offsets: &'a CudaBuffer,
        full_v_offsets: &'a CudaBuffer,
        max_kv_pos: usize,
    },
}

pub(crate) enum KvTargetMut<'a> {
    Single(&'a mut KvCache),
    Slot {
        kv: &'a mut BatchedKvCache,
        slot: usize,
    },
}

impl KvTargetMut<'_> {
    fn ensure_capacity(&mut self, needed: usize) -> Result<()> {
        match self {
            Self::Single(kv) => kv.ensure_capacity(needed),
            Self::Slot { kv, .. } => kv.ensure_slot_capacity(needed),
        }
    }

    fn set_len(&mut self, new_len: usize) {
        match self {
            Self::Single(kv) => kv.set_len(new_len),
            Self::Slot { kv, slot } => kv.set_slot_len(*slot, new_len),
        }
    }

    fn as_attention_mode(&self, start_pos: usize, indirect_pos: bool) -> AttentionKvMode<'_> {
        match self {
            Self::Single(kv) => AttentionKvMode::Single {
                kv,
                start_pos,
                indirect_pos,
                split_cap: start_pos,
            },
            Self::Slot { kv, slot } => AttentionKvMode::SingleSlot {
                kv,
                slot: *slot,
                start_pos,
            },
        }
    }
}

pub(crate) struct ScratchBuffers {
    pub(crate) tok_ids: Arc<CudaBuffer>,
    pub(crate) inp_l: Arc<CudaBuffer>,
    pub(crate) norm: Arc<CudaBuffer>,
    pub(crate) q: Arc<CudaBuffer>,
    pub(crate) k: Arc<CudaBuffer>,
    pub(crate) v: Arc<CudaBuffer>,
    pub(crate) attn_res: Arc<CudaBuffer>,
    pub(crate) tmp_o: Arc<CudaBuffer>,
    pub(crate) attn_out: Arc<CudaBuffer>,
    pub(crate) ffn_in: Arc<CudaBuffer>,
    pub(crate) mlp_inter: Arc<CudaBuffer>,
    pub(crate) mlp_up_tmp: Arc<CudaBuffer>,
    pub(crate) mlp_down: Arc<CudaBuffer>,
    pub(crate) x_moe: Arc<CudaBuffer>,
    pub(crate) tmp_router: Arc<CudaBuffer>,
    pub(crate) router_logits: Arc<CudaBuffer>,
    pub(crate) topk_experts: Arc<CudaBuffer>,
    pub(crate) topk_weights: Arc<CudaBuffer>,
    pub(crate) moe_inter: Arc<CudaBuffer>,
    pub(crate) moe_slot_out: Arc<CudaBuffer>,
    pub(crate) moe_acc: Arc<CudaBuffer>,
    pub(crate) moe_plan: Arc<CudaBuffer>,
    pub(crate) partial_o: Arc<CudaBuffer>,
    pub(crate) partial_ml: Arc<CudaBuffer>,
    pub(crate) h_final: Arc<CudaBuffer>,
    pub(crate) h_nextn: Arc<CudaBuffer>,
    pub(crate) argmax_partial_vals: Arc<CudaBuffer>,
    pub(crate) argmax_partial_idxs: Arc<CudaBuffer>,
    pub(crate) out_tokens: Arc<CudaBuffer>,
    pub(crate) step_state: Arc<CudaBuffer>,
    pub(crate) logits: Option<Arc<CudaBuffer>>,
    pub(crate) ev_start: CudaEvent,
    pub(crate) ev_end: CudaEvent,
    pub(crate) host_state: PinnedHostBuffer,
    pub(crate) host_tok_ids: PinnedHostBuffer,
    pub(crate) host_out_tokens: PinnedHostBuffer,
    pub(crate) max_batch_tokens: usize,
}

impl ScratchBuffers {
    pub(crate) fn new(device: &CudaDevice, cfg: &GemmaConfig, max_batch: usize) -> Result<Self> {
        let d = cfg.hidden_size;
        let ff = cfg.feed_forward_length;
        let max_hd = cfg.head_dim_swa.max(cfg.head_dim_full);
        let max_vd = cfg.value_dim_swa.max(cfg.value_dim_full);
        let max_q_dim = cfg.n_heads * max_hd;
        let max_kv_heads = cfg.n_kv_heads_per_layer.iter().copied().max().unwrap_or(1);
        let max_kv_dim = max_kv_heads * max_hd.max(max_vd);

        let top_k = cfg.n_experts_used.max(1);
        let n_exp = cfg.n_experts.max(1);
        let moe_ff = cfg.expert_feed_forward_length.max(32);
        let moe_pairs = (max_batch * top_k).min(MOE_PREFILL_MAX_PAIRS).max(MAX_VERIFY_TOKENS * top_k);

        // `partial_o`/`partial_ml` are only used by `flash_decoding_splitk` (decode/verify/batched, <= MAX_BATCH_SEQS).
        let attn_slots = MAX_BATCH_SEQS.max(MAX_VERIFY_TOKENS);

        Ok(Self {
            tok_ids: device.alloc_zeroed(max_batch * 4, Some("sc_tok_ids"))?,
            inp_l: device.alloc_zeroed(max_batch * d * 4, Some("sc_inp_l"))?,
            norm: device.alloc_zeroed(max_batch * d * 4, Some("sc_norm"))?,
            q: device.alloc_zeroed(max_batch * max_q_dim * 4, Some("sc_q"))?,
            k: device.alloc_zeroed(max_batch * max_kv_dim * 4, Some("sc_k"))?,
            v: device.alloc_zeroed(max_batch * max_kv_dim * 4, Some("sc_v"))?,
            attn_res: device.alloc_zeroed(max_batch * cfg.n_heads * max_vd * 4, Some("sc_attn_res"))?,
            tmp_o: device.alloc_zeroed(max_batch * d * 4, Some("sc_tmp_o"))?,
            attn_out: device.alloc_zeroed(max_batch * d * 4, Some("sc_attn_out"))?,
            ffn_in: device.alloc_zeroed(max_batch * d * 4, Some("sc_ffn_in"))?,
            mlp_inter: device.alloc_zeroed(max_batch * ff * 4, Some("sc_mlp_inter"))?,
            mlp_up_tmp: device.alloc_zeroed(max_batch * ff * 4, Some("sc_mlp_up"))?,
            mlp_down: device.alloc_zeroed(max_batch * d * 4, Some("sc_mlp_down"))?,
            x_moe: device.alloc_zeroed(max_batch * d * 4, Some("sc_x_moe"))?,
            tmp_router: device.alloc_zeroed(max_batch * d * 4, Some("sc_tmp_router"))?,
            router_logits: device.alloc_zeroed(max_batch * n_exp * 4, Some("sc_router_logits"))?,
            topk_experts: device.alloc_zeroed(max_batch * top_k * 4, Some("sc_topk_e"))?,
            topk_weights: device.alloc_zeroed(max_batch * top_k * 4, Some("sc_topk_w"))?,
            moe_inter: device.alloc_zeroed(moe_pairs * moe_ff * 4, Some("sc_moe_inter"))?,
            moe_slot_out: device.alloc_zeroed(moe_pairs * d * 4, Some("sc_moe_slot_out"))?,
            moe_acc: device.alloc_zeroed(max_batch * d * 4, Some("sc_moe_acc"))?,
            moe_plan: device.alloc_zeroed(std::mem::size_of::<CudaMoeVerifyPlan>(), Some("sc_moe_plan"))?,
            partial_o: device.alloc_zeroed(
                attn_slots * cfg.n_heads * MAX_ATTN_SPLITS * max_vd * 4,
                Some("sc_part_o"),
            )?,
            partial_ml: device.alloc_zeroed(
                attn_slots * cfg.n_heads * MAX_ATTN_SPLITS * 2 * 4,
                Some("sc_part_ml"),
            )?,
            h_final: device.alloc_zeroed(max_batch * d * 4, Some("sc_h_final"))?,
            h_nextn: device.alloc_zeroed(d * 4, Some("sc_h_nextn"))?,
            argmax_partial_vals: device.alloc_zeroed(
                max_batch.max(MAX_BATCH_SEQS) * 2048 * 4,
                Some("sc_am_vals"),
            )?,
            argmax_partial_idxs: device.alloc_zeroed(
                max_batch.max(MAX_BATCH_SEQS) * 2048 * 4,
                Some("sc_am_idxs"),
            )?,
            out_tokens: device.alloc_zeroed(max_batch.max(MAX_BATCH_SEQS) * 4, Some("sc_out_toks"))?,
            step_state: device.alloc_zeroed(std::mem::size_of::<DeviceStepState>(), Some("sc_state"))?,
            logits: None,
            ev_start: CudaEvent::new()?,
            ev_end: CudaEvent::new()?,
            host_state: PinnedHostBuffer::alloc(std::mem::size_of::<DeviceStepState>())?,
            host_tok_ids: PinnedHostBuffer::alloc(max_batch.max(MAX_BATCH_SEQS) * 4)?,
            host_out_tokens: PinnedHostBuffer::alloc(max_batch.max(MAX_BATCH_SEQS) * 4)?,
            max_batch_tokens: max_batch,
        })
    }

    pub(crate) fn ensure_logits(&mut self, device: &CudaDevice, n_tok: usize, vocab_size: usize) -> Result<u64> {
        let needed_bytes = n_tok * vocab_size * 4;
        let need = self
            .logits
            .as_ref()
            .is_none_or(|b| b.len() < needed_bytes);
        if need {
            self.logits = Some(device.alloc_zeroed(needed_bytes, Some("sc_logits"))?);
        }
        Ok(self.logits.as_ref().unwrap().dev_ptr())
    }
}

pub struct Gemma4Engine {
    device: Arc<CudaDevice>,
    kernels: CudaKernels,
    weights: ModelWeights,
    kv: KvCache,
    scratch: ScratchBuffers,
    config: EngineConfig,
    profile: EngineProfile,
    cached_tokens: Vec<u32>,
    decode_graphs: [Option<(u64, CudaGraphExec)>; DECODE_SPLIT_BUCKETS],
    verify_graphs: HashMap<usize, (u64, CudaGraphExec)>,
    pending_h_nextn_idx: AtomicUsize,
}

impl Gemma4Engine {
    pub fn from_weights(weights: ModelWeights, config: EngineConfig) -> Result<Self> {
        let gcfg = weights.config();
        if gcfg.variant == GemmaVariant::Gemma4EdgePle {
            return Err(EngineError::Unsupported(
                "Gemma4EdgePle is not yet implemented in CUDA Gemma4Engine".into(),
            ));
        }
        // The MoE kernels index fixed arrays by expert id (`LOOPY_MOE_MAX_EXPERTS`) and by
        // top-k slot (`LOOPY_MOE_MAX_TOP_K`) in common.cuh.
        gcfg.check_moe_limits("CUDA", MOE_MAX_EXPERTS, MOE_MAX_TOP_K)?;
        let max_hd = gcfg.head_dim_swa.max(gcfg.head_dim_full);
        if max_hd < 32 || !max_hd.is_multiple_of(32) || max_hd > 512 {
            return Err(EngineError::InvalidConfig(format!(
                "unsupported head_dim={max_hd} (expected multiple of 32 in 32..=512)"
            )));
        }

        let dev = weights.device().clone();
        let top_k = gcfg.n_experts_used.max(1);
        let max_moe_batch = if gcfg.is_moe() {
            MOE_PREFILL_MAX_PAIRS / top_k
        } else {
            config.max_batch_tokens
        };
        let max_batch = config
            .max_batch_tokens
            .clamp(MAX_VERIFY_TOKENS, 2048)
            .min(max_moe_batch.max(MAX_VERIFY_TOKENS));
        let swa_slack = config.swa_slack.max(max_batch);

        let kv = KvCache::new(dev.clone(), gcfg, config.initial_full_kv_capacity, swa_slack)?;
        let scratch = ScratchBuffers::new(&dev, gcfg, max_batch)?;
        let kernels = CudaKernels::new();
        kernels.prefill_warmup(dev.default_stream())?;
        let profile = EngineProfile::new(config.profile);

        let mut engine = Self {
            device: Arc::new(dev),
            kernels,
            weights,
            kv,
            scratch,
            config: EngineConfig {
                max_batch_tokens: max_batch,
                swa_slack,
                ..config
            },
            profile,
            cached_tokens: Vec::new(),
            decode_graphs: [None, None, None, None],
            verify_graphs: HashMap::new(),
            pending_h_nextn_idx: AtomicUsize::new(usize::MAX),
        };
        if engine.supports_indirect_decode() {
            for bucket in 0..DECODE_SPLIT_BUCKETS {
                engine.ensure_decode_graph(bucket)?;
            }
            for n_tok in 2..=7usize.min(max_batch) {
                engine.ensure_verify_graph(n_tok)?;
            }
        }
        Ok(engine)
    }

    pub fn device(&self) -> &CudaDevice {
        &self.device
    }

    pub fn pipeline_cache(&self) -> &Arc<CudaDevice> {
        &self.device
    }

    pub fn weights(&self) -> &ModelWeights {
        &self.weights
    }

    pub fn model_config(&self) -> &GemmaConfig {
        self.weights.config()
    }

    pub fn engine_config(&self) -> &EngineConfig {
        &self.config
    }

    pub fn kv_cache(&self) -> &KvCache {
        &self.kv
    }

    pub fn kv_cache_mut(&mut self) -> &mut KvCache {
        &mut self.kv
    }

    pub fn kv_len(&self) -> usize {
        self.kv.len()
    }

    pub fn cached_tokens(&self) -> &[u32] {
        &self.cached_tokens
    }

    pub fn push_committed_token(&mut self, token: u32) {
        self.cached_tokens.push(token);
    }

    pub fn set_cached_tokens(&mut self, tokens: Vec<u32>) {
        self.cached_tokens = tokens;
    }

    pub fn reset(&mut self) {
        self.kv.clear();
        self.cached_tokens.clear();
        self.pending_h_nextn_idx.store(usize::MAX, Ordering::Release);
    }

    pub fn truncate_to(&mut self, pos: usize) {
        self.kv.truncate_to(pos);
        if pos < self.cached_tokens.len() {
            self.cached_tokens.truncate(pos);
        }
    }

    pub fn profile(&self) -> &EngineProfile {
        &self.profile
    }

    pub fn profile_mut(&mut self) -> &mut EngineProfile {
        &mut self.profile
    }

    pub fn clear_profile(&mut self) {
        self.profile.clear();
    }

    pub fn set_profiling(&mut self, enabled: bool) {
        self.profile.enabled = enabled;
    }

    fn flush_h_nextn(&self) -> Result<()> {
        let idx = self.pending_h_nextn_idx.swap(usize::MAX, Ordering::AcqRel);
        if idx != usize::MAX {
            copy_h_nextn_from_window_async(&self.device, &self.weights, &self.scratch, idx)?;
        }
        Ok(())
    }

    pub fn draft_mtp(
        &mut self,
        assistant: &mut Gemma4Assistant,
        cur_tok: u32,
        start_pos: usize,
        k: usize,
    ) -> Result<Vec<u32>> {
        self.flush_h_nextn()?;
        let h_view = self.scratch.h_nextn.full_view();
        assistant.draft_k(
            &self.weights,
            &self.kv,
            &h_view,
            cur_tok,
            start_pos,
            k,
            Some(&mut self.profile),
        )
    }

    pub fn draft_mtp_with_conf(
        &mut self,
        assistant: &mut Gemma4Assistant,
        cur_tok: u32,
        start_pos: usize,
        max_k: usize,
        draft_conf: f32,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        self.flush_h_nextn()?;
        let h_view = self.scratch.h_nextn.full_view();
        assistant.draft_k_with_conf(
            &self.weights,
            &self.kv,
            &h_view,
            cur_tok,
            start_pos,
            max_k,
            draft_conf,
            Some(&mut self.profile),
        )
    }

    pub fn supports_indirect_decode(&self) -> bool {
        !self.profile.enabled
    }

    fn ensure_decode_graph(&mut self, bucket: usize) -> Result<()> {
        let kv_gen = self.kv.generation();
        if let Some((g, _)) = &self.decode_graphs[bucket] {
            if *g == kv_gen {
                return Ok(());
            }
        }
        self.decode_graphs[bucket] = None;
        let split_cap = decode_split_bucket_cap(bucket);
        let stream = self.device.default_stream();
        GraphCapture::begin(stream)?;
        let encode_res = (|| -> Result<()> {
            encode_embed_and_layers(
                &self.device,
                &self.kernels,
                &self.weights,
                &self.scratch,
                AttentionKvMode::Single {
                    kv: &self.kv,
                    start_pos: 0,
                    indirect_pos: true,
                    split_cap,
                },
                1,
                true,
                0,
            )?;
            encode_lm_head_greedy(
                &self.device,
                &self.kernels,
                &self.weights,
                &self.scratch,
                1,
                self.scratch.h_final.dev_ptr(),
                true,
            )
        })();
        if let Err(e) = encode_res {
            let _ = GraphCapture::end_instantiate(stream);
            return Err(e);
        }
        let exec = GraphCapture::end_instantiate(stream)?;
        self.decode_graphs[bucket] = Some((kv_gen, exec));
        Ok(())
    }

    fn ensure_verify_graph(&mut self, n_tok: usize) -> Result<()> {
        let kv_gen = self.kv.generation();
        if let Some((g, _)) = self.verify_graphs.get(&n_tok) {
            if *g == kv_gen {
                return Ok(());
            }
        }
        self.verify_graphs.remove(&n_tok);
        let stream = self.device.default_stream();
        GraphCapture::begin(stream)?;
        let encode_res = (|| -> Result<()> {
            encode_embed_and_layers(
                &self.device,
                &self.kernels,
                &self.weights,
                &self.scratch,
                AttentionKvMode::Single {
                    kv: &self.kv,
                    start_pos: 0,
                    indirect_pos: true,
                    split_cap: 0,
                },
                n_tok,
                false,
                0,
            )?;
            encode_lm_head_greedy(
                &self.device,
                &self.kernels,
                &self.weights,
                &self.scratch,
                n_tok,
                self.scratch.h_final.dev_ptr(),
                false,
            )
        })();
        if let Err(e) = encode_res {
            let _ = GraphCapture::end_instantiate(stream);
            return Err(e);
        }
        let exec = GraphCapture::end_instantiate(stream)?;
        self.verify_graphs.insert(n_tok, (kv_gen, exec));
        Ok(())
    }

    pub fn forward_chain_greedy(
        &mut self,
        first_tok: u32,
        start_pos: usize,
        n_steps: usize,
    ) -> Result<ForwardWindowOutput> {
        if n_steps == 0 || n_steps > MAX_CHAIN_HISTORY {
            return Err(EngineError::InvalidArgument(format!(
                "forward_chain_greedy requires 1..={MAX_CHAIN_HISTORY} steps, got {n_steps}"
            )));
        }
        if !self.supports_indirect_decode() {
            return Err(EngineError::InvalidArgument(
                "forward_chain_greedy requires disabled per-stage profiling".to_string(),
            ));
        }

        let bucket = decode_split_bucket_index(start_pos + n_steps - 1);
        self.kv.ensure_capacity(start_pos + n_steps)?;
        self.ensure_decode_graph(bucket)?;
        let stream = self.device.default_stream();
        let state_init = DeviceStepState {
            cur_tok: first_tok,
            cur_pos: start_pos as u32,
            out_tok: 0,
            chain_len: 0,
            chain_tokens: [0u32; 64],
        };
        let state_bytes = std::mem::size_of::<DeviceStepState>();
        let t0 = Instant::now();
        self.scratch.host_state.write_pod(&[state_init])?;
        self.scratch
            .step_state
            .upload_from_pinned_async(stream, &self.scratch.host_state, state_bytes)?;

        self.scratch.ev_start.record(stream)?;
        let (_, graph) = self.decode_graphs[bucket]
            .as_ref()
            .expect("decode_graph captured");
        for _ in 0..n_steps {
            graph.launch(stream)?;
        }
        self.scratch.ev_end.record(stream)?;
        self.scratch.step_state.download_to_pinned_async(
            stream,
            &mut self.scratch.host_state,
            state_bytes,
        )?;
        stream.synchronize()?;

        let gpu_ms = CudaEvent::elapsed_ms(&self.scratch.ev_start, &self.scratch.ev_end)?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let state_out = self.scratch.host_state.read_pod::<DeviceStepState>()?;
        let token_ids = state_out.chain_tokens[..n_steps].to_vec();
        self.kv.set_len(start_pos + n_steps);
        self.pending_h_nextn_idx.store(0, Ordering::Release);

        let step_bytes =
            estimate_model_step_bytes(&self.weights, 1, start_pos, true) * (n_steps as u64);
        self.profile
            .record_async_steps(gpu_ms, wall_ms, step_bytes, n_steps);

        Ok(ForwardWindowOutput {
            token_ids,
            logits: None,
            gpu_ms,
            wall_ms,
        })
    }

    pub fn h_nextn_view(&self) -> CudaBufferView {
        let _ = self.flush_h_nextn();
        self.scratch.h_nextn.full_view()
    }

    pub fn h_final_view(&self) -> CudaBufferView {
        self.scratch.h_final.full_view()
    }

    pub fn read_h_nextn(&self) -> Vec<f32> {
        let _ = self.flush_h_nextn();
        let d = self.weights.config().hidden_size;
        self.scratch
            .h_nextn
            .read_f32(self.device.default_stream(), d)
            .unwrap_or_default()
    }

    pub fn select_h_nextn_from_window(&self, token_idx: usize) -> Result<()> {
        let d = self.weights.config().hidden_size;
        let needed_bytes = (token_idx + 1) * d * 4;
        if needed_bytes > self.scratch.h_final.len() {
            return Err(EngineError::InvalidArgument(format!(
                "h_final index {token_idx} out of bounds"
            )));
        }
        self.pending_h_nextn_idx.store(token_idx, Ordering::Release);
        Ok(())
    }

    pub fn forward_window(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        sampling_mode: SamplingMode,
    ) -> Result<ForwardWindowOutput> {
        if start_pos > self.kv.len() {
            return Err(EngineError::InvalidArgument(format!(
                "start_pos={start_pos} exceeds kv_len={}",
                self.kv.len()
            )));
        }
        if start_pos < self.kv.len() {
            self.kv.truncate_to(start_pos);
        }
        let n_tok = tokens.len();
        if n_tok == 0 || n_tok > self.scratch.max_batch_tokens {
            return Err(EngineError::InvalidArgument(format!(
                "forward_window token count {n_tok} out of 1..={}",
                self.scratch.max_batch_tokens
            )));
        }
        if sampling_mode == SamplingMode::Greedy
            && n_tok == 1
            && self.supports_indirect_decode()
        {
            let bucket = decode_split_bucket_index(start_pos);
            self.kv.ensure_capacity(start_pos + 1)?;
            self.ensure_decode_graph(bucket)?;
            let stream = self.device.default_stream();
            let t0 = Instant::now();
            let st = DeviceStepState {
                cur_tok: tokens[0],
                cur_pos: start_pos as u32,
                ..DeviceStepState::default()
            };
            let state_bytes = std::mem::size_of::<DeviceStepState>();
            self.scratch.host_state.write_pod(&[st])?;
            self.scratch
                .step_state
                .upload_from_pinned_async(stream, &self.scratch.host_state, state_bytes)?;

            self.scratch.ev_start.record(stream)?;
            self.decode_graphs[bucket]
                .as_ref()
                .unwrap()
                .1
                .launch(stream)?;
            self.scratch.ev_end.record(stream)?;
            self.scratch.out_tokens.download_to_pinned_async(
                stream,
                &mut self.scratch.host_out_tokens,
                4,
            )?;
            stream.synchronize()?;

            let gpu_ms = CudaEvent::elapsed_ms(&self.scratch.ev_start, &self.scratch.ev_end)?;
            let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
            self.kv.set_len(start_pos + 1);
            let token_ids = self.scratch.host_out_tokens.read_pod_vec::<u32>(1)?;
            self.pending_h_nextn_idx.store(0, Ordering::Release);
            let step_bytes = estimate_model_step_bytes(&self.weights, 1, start_pos, true);
            self.profile.record_step(gpu_ms, wall_ms, step_bytes, 1);
            return Ok(ForwardWindowOutput {
                token_ids,
                logits: None,
                gpu_ms,
                wall_ms,
            });
        }
        if sampling_mode == SamplingMode::Greedy
            && (2..=MAX_VERIFY_TOKENS).contains(&n_tok)
            && self.supports_indirect_decode()
        {
            self.kv.ensure_capacity(start_pos + n_tok)?;
            self.ensure_verify_graph(n_tok)?;
            let stream = self.device.default_stream();
            let t0 = Instant::now();
            let tok_bytes = self.scratch.host_tok_ids.write_pod(tokens)?;
            self.scratch
                .tok_ids
                .upload_from_pinned_async(stream, &self.scratch.host_tok_ids, tok_bytes)?;
            let st = DeviceStepState {
                cur_tok: tokens[0],
                cur_pos: start_pos as u32,
                ..DeviceStepState::default()
            };
            let state_bytes = std::mem::size_of::<DeviceStepState>();
            self.scratch.host_state.write_pod(&[st])?;
            self.scratch
                .step_state
                .upload_from_pinned_async(stream, &self.scratch.host_state, state_bytes)?;

            self.scratch.ev_start.record(stream)?;
            self.verify_graphs
                .get(&n_tok)
                .unwrap()
                .1
                .launch(stream)?;
            self.scratch.ev_end.record(stream)?;
            self.scratch.out_tokens.download_to_pinned_async(
                stream,
                &mut self.scratch.host_out_tokens,
                n_tok * 4,
            )?;
            stream.synchronize()?;

            let gpu_ms = CudaEvent::elapsed_ms(&self.scratch.ev_start, &self.scratch.ev_end)?;
            let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
            self.kv.set_len(start_pos + n_tok);
            let token_ids = self.scratch.host_out_tokens.read_pod_vec::<u32>(n_tok)?;
            self.pending_h_nextn_idx.store(n_tok - 1, Ordering::Release);
            let step_bytes = estimate_model_step_bytes(&self.weights, n_tok, start_pos, true);
            self.profile.record_step(gpu_ms, wall_ms, step_bytes, n_tok);
            return Ok(ForwardWindowOutput {
                token_ids,
                logits: None,
                gpu_ms,
                wall_ms,
            });
        }

        let out = run_forward_window(
            &self.device,
            &self.kernels,
            &self.weights,
            &mut self.scratch,
            &mut self.profile,
            &mut KvTargetMut::Single(&mut self.kv),
            tokens,
            start_pos,
            sampling_mode,
        )?;
        self.pending_h_nextn_idx.store(usize::MAX, Ordering::Release);
        Ok(out)
    }

    pub fn prefill(
        &mut self,
        tokens: &[u32],
        chunk_size: usize,
        sampling_mode: SamplingMode,
    ) -> Result<PrefillOutput> {
        self.prefill_at(tokens, self.kv.len(), chunk_size, sampling_mode)
    }

    pub fn prefill_at(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        chunk_size: usize,
        sampling_mode: SamplingMode,
    ) -> Result<PrefillOutput> {
        if start_pos > self.kv.len() {
            return Err(EngineError::InvalidArgument(format!(
                "prefill start_pos={start_pos} exceeds kv_len={}",
                self.kv.len()
            )));
        }
        if start_pos < self.kv.len() {
            self.kv.truncate_to(start_pos);
        }
        let out = run_prefill(
            &self.device,
            &self.kernels,
            &self.weights,
            &mut self.scratch,
            &mut self.profile,
            &mut KvTargetMut::Single(&mut self.kv),
            self.config.max_batch_tokens,
            tokens,
            start_pos,
            chunk_size,
            sampling_mode,
        )?;
        self.pending_h_nextn_idx.store(usize::MAX, Ordering::Release);
        Ok(out)
    }

    pub fn prefill_with_prefix_cache(
        &mut self,
        full_prompt: &[u32],
        chunk_size: usize,
        sampling_mode: SamplingMode,
    ) -> Result<(PrefillOutput, usize)> {
        if full_prompt.is_empty() {
            return Err(EngineError::InvalidArgument("prompt cannot be empty".into()));
        }
        let max_match = self
            .cached_tokens
            .len()
            .min(self.kv.len())
            .min(full_prompt.len());
        let mut lcp = 0usize;
        while lcp < max_match && self.cached_tokens[lcp] == full_prompt[lcp] {
            lcp += 1;
        }
        if lcp == full_prompt.len() && lcp > 0 {
            lcp -= 1;
        }
        if self.kv.swa_capacity() > 0
            && self.kv.len() > self.kv.swa_capacity()
            && lcp < self.kv.len().saturating_sub(self.config.swa_slack)
        {
            lcp = 0;
        }
        self.truncate_to(lcp);
        let out = self.prefill_at(&full_prompt[lcp..], lcp, chunk_size, sampling_mode)?;
        self.cached_tokens = full_prompt.to_vec();
        Ok((out, lcp))
    }

    pub fn estimate_step_bytes(&self, n_tok: usize, start_pos: usize, include_lm_head: bool) -> u64 {
        estimate_model_step_bytes(&self.weights, n_tok, start_pos, include_lm_head)
    }
}

pub(crate) fn copy_h_nextn_from_window_async(
    device: &CudaDevice,
    weights: &ModelWeights,
    scratch: &ScratchBuffers,
    token_idx: usize,
) -> Result<()> {
    let d = weights.config().hidden_size;
    let needed_bytes = (token_idx + 1) * d * 4;
    if needed_bytes > scratch.h_final.len() {
        return Err(EngineError::InvalidArgument(format!(
            "h_final index {token_idx} out of bounds"
        )));
    }
    let stream = device.default_stream();
    scratch.h_nextn.copy_d2d_async(
        0,
        scratch.h_final.dev_ptr() + (token_idx * d * 4) as u64,
        d * 4,
        stream,
    )?;
    Ok(())
}

pub(crate) fn run_linear_1_or_ntok(
    kernels: &CudaKernels,
    stream: &loopy_cuda::CudaStream,
    w: &QuantWeight,
    x_ptr: u64,
    n_tok: usize,
    out_ptr: u64,
) -> Result<()> {
    if n_tok == 1 {
        if let Some(ref pk) = w.packed_q4 {
            Ok(kernels.gemv_q4(stream, pk.as_view(), x_ptr, out_ptr)?)
        } else {
            Ok(kernels.gemv_raw(
                stream,
                w.qtype,
                w.view.dev_ptr(),
                w.n_rows as u32,
                w.n_cols as u32,
                x_ptr,
                out_ptr,
            )?)
        }
    } else if let Some(ref pk) = w.packed_q4 {
        Ok(kernels.gemm_q4(
            stream,
            pk.as_view(),
            x_ptr,
            n_tok as u32,
            0,
            0,
            0,
            false,
            out_ptr,
            0,
            0,
        )?)
    } else {
        Ok(kernels.gemm_raw(
            stream,
            w.qtype,
            w.view.dev_ptr(),
            w.n_rows as u32,
            w.n_cols as u32,
            x_ptr,
            n_tok as u32,
            0,
            0,
            0,
            false,
            out_ptr,
            0,
            0,
        )?)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_embed_and_layers(
    device: &CudaDevice,
    kernels: &CudaKernels,
    weights: &ModelWeights,
    scratch: &ScratchBuffers,
    kv_mode: AttentionKvMode<'_>,
    n_tok: usize,
    indirect_tok: bool,
    step_tok_imm: u32,
) -> Result<()> {
    let gcfg = weights.config();
    let d = gcfg.hidden_size;
    let eps = gcfg.rms_norm_eps;
    let ff = gcfg.feed_forward_length;
    let stream = device.default_stream();
    let emb_scale = (d as f32).sqrt();
    let global_rope_freqs_ptr = weights.rope_freqs.as_ref().map_or(0, |v| v.dev_ptr());

    // 1. Embedding lookup + sqrt(d) scale -> scratch.inp_l
    if let Some(ref pk6) = weights.packed_embd {
        kernels.embed_q6k(
            stream,
            pk6.as_view(),
            scratch.tok_ids.dev_ptr(),
            n_tok as u32,
            scratch.step_state.dev_ptr(),
            step_tok_imm,
            indirect_tok,
            emb_scale,
            scratch.inp_l.dev_ptr(),
        )?;
    } else {
        kernels.embed_raw(
            stream,
            weights.token_embd.qtype,
            weights.token_embd.view.dev_ptr(),
            gcfg.vocab_size as u32,
            d as u32,
            scratch.tok_ids.dev_ptr(),
            n_tok as u32,
            scratch.step_state.dev_ptr(),
            indirect_tok,
            emb_scale,
            scratch.inp_l.dev_ptr(),
        )?;
    }

    let (kv_indirect, kv_imm_start_pos, kv_max_pos) = match &kv_mode {
        AttentionKvMode::Single {
            start_pos,
            indirect_pos,
            split_cap,
            ..
        } => (
            *indirect_pos,
            *start_pos,
            if *indirect_pos { *split_cap } else { *start_pos },
        ),
        AttentionKvMode::SingleSlot { start_pos, .. } => (false, *start_pos, *start_pos),
        AttentionKvMode::Batched { max_kv_pos, .. } => (false, *max_kv_pos, *max_kv_pos),
    };

    for (layer_idx, lcfg) in gcfg.layers.iter().enumerate() {
        let lw = &weights.layers[layer_idx];
        let hd = lcfg.head_dim;
        let vd = lcfg.value_dim;
        let n_heads = lcfg.n_heads;
        let n_kv = lcfg.n_kv_heads;
        let q_dim = n_heads * hd;
        let k_dim = n_kv * hd;
        let v_dim = if lcfg.k_eq_v { 0 } else { n_kv * vd };
        let qn_ptr = lw.attn_q_norm.as_ref().map_or(0, |v| v.dev_ptr());
        let kn_ptr = lw.attn_k_norm.as_ref().map_or(0, |v| v.dev_ptr());
        let rope_freqs_ptr = if lcfg.uses_rope_freqs {
            global_rope_freqs_ptr
        } else {
            0
        };

        // A. QKV projection (+ attn_norm)
        if n_tok == 1 && d <= 8192 {
            if lcfg.kv_source_layer.is_none() {
                if let Some(ref pk_qkv) = lw.attn_qkv_packed {
                    kernels.fused_rmsnorm_qkv_q4(
                        stream,
                        scratch.inp_l.dev_ptr(),
                        lw.attn_norm.dev_ptr(),
                        eps,
                        pk_qkv.as_view(),
                        q_dim as u32,
                        k_dim as u32,
                        v_dim as u32,
                        scratch.q.dev_ptr(),
                        scratch.k.dev_ptr(),
                        if v_dim > 0 { scratch.v.dev_ptr() } else { 0 },
                    )?;
                } else {
                    kernels.rms_norm(
                        stream,
                        scratch.inp_l.dev_ptr(),
                        lw.attn_norm.dev_ptr(),
                        d as u32,
                        1,
                        eps,
                        scratch.norm.dev_ptr(),
                    )?;
                    run_linear_1_or_ntok(kernels, stream, &lw.attn_q, scratch.norm.dev_ptr(), 1, scratch.q.dev_ptr())?;
                    if let Some(ref wk) = lw.attn_k {
                        run_linear_1_or_ntok(kernels, stream, wk, scratch.norm.dev_ptr(), 1, scratch.k.dev_ptr())?;
                    }
                    if let Some(ref wv) = lw.attn_v {
                        run_linear_1_or_ntok(kernels, stream, wv, scratch.norm.dev_ptr(), 1, scratch.v.dev_ptr())?;
                    }
                }
            } else if let Some(ref pk_q) = lw.attn_q.packed_q4 {
                kernels.fused_rmsnorm_qkv_q4(
                    stream,
                    scratch.inp_l.dev_ptr(),
                    lw.attn_norm.dev_ptr(),
                    eps,
                    pk_q.as_view(),
                    q_dim as u32,
                    0,
                    0,
                    scratch.q.dev_ptr(),
                    0,
                    0,
                )?;
            } else {
                kernels.rms_norm(
                    stream,
                    scratch.inp_l.dev_ptr(),
                    lw.attn_norm.dev_ptr(),
                    d as u32,
                    1,
                    eps,
                    scratch.norm.dev_ptr(),
                )?;
                run_linear_1_or_ntok(kernels, stream, &lw.attn_q, scratch.norm.dev_ptr(), 1, scratch.q.dev_ptr())?;
            }
        } else {
            kernels.rms_norm(
                stream,
                scratch.inp_l.dev_ptr(),
                lw.attn_norm.dev_ptr(),
                d as u32,
                n_tok as u32,
                eps,
                scratch.norm.dev_ptr(),
            )?;
            if lcfg.kv_source_layer.is_none() {
                if let Some(ref pk_qkv) = lw.attn_qkv_packed {
                    kernels.gemm_q4(
                        stream,
                        pk_qkv.as_view(),
                        scratch.norm.dev_ptr(),
                        n_tok as u32,
                        q_dim as u32,
                        k_dim as u32,
                        v_dim as u32,
                        true,
                        scratch.q.dev_ptr(),
                        scratch.k.dev_ptr(),
                        if v_dim > 0 { scratch.v.dev_ptr() } else { 0 },
                    )?;
                } else {
                    run_linear_1_or_ntok(kernels, stream, &lw.attn_q, scratch.norm.dev_ptr(), n_tok, scratch.q.dev_ptr())?;
                    if let Some(ref wk) = lw.attn_k {
                        run_linear_1_or_ntok(kernels, stream, wk, scratch.norm.dev_ptr(), n_tok, scratch.k.dev_ptr())?;
                    }
                    if let Some(ref wv) = lw.attn_v {
                        run_linear_1_or_ntok(kernels, stream, wv, scratch.norm.dev_ptr(), n_tok, scratch.v.dev_ptr())?;
                    }
                }
            } else {
                run_linear_1_or_ntok(kernels, stream, &lw.attn_q, scratch.norm.dev_ptr(), n_tok, scratch.q.dev_ptr())?;
            }
        }

        // B. Q/K norm, NEOX RoPE, V norm, and KV write + Attention
        let swa_window = if lcfg.is_swa { gcfg.sliding_window } else { 0 };
        let softcap = gcfg.attn_logit_softcap.unwrap_or(0.0);

        match &kv_mode {
            AttentionKvMode::Single { kv, .. } => {
                let swa_cap = if lcfg.is_swa && kv.swa_capacity() > 0 {
                    kv.swa_capacity()
                } else {
                    0
                };
                let skip_kv = lcfg.kv_source_layer.is_some();
                let (kv_k_ptr, kv_v_ptr) = (
                    kv.k_view(layer_idx).dev_ptr(),
                    kv.v_view(layer_idx).dev_ptr(),
                );
                kernels.qk_v_norm_rope_kv_write(
                    stream,
                    scratch.q.dev_ptr(),
                    scratch.k.dev_ptr(),
                    if v_dim > 0 { scratch.v.dev_ptr() } else { 0 },
                    qn_ptr,
                    kn_ptr,
                    rope_freqs_ptr,
                    kv_k_ptr,
                    kv_v_ptr,
                    n_heads as u32,
                    n_kv as u32,
                    hd as u32,
                    vd as u32,
                    lcfg.rope_dim as u32,
                    lcfg.rope_theta,
                    eps,
                    lcfg.k_eq_v,
                    skip_kv,
                    swa_cap as u32,
                    kv.layer_capacity(layer_idx) as u32,
                    n_tok as u32,
                    kv_imm_start_pos as u32,
                    scratch.step_state.dev_ptr(),
                    kv_indirect,
                    0,
                    0,
                    0,
                )?;
                if n_tok == 1 {
                    let eff_pos = if lcfg.is_swa && swa_window > 0 {
                        kv_max_pos.min(swa_window)
                    } else {
                        kv_max_pos
                    };
                    let n_splits = select_single_n_splits(eff_pos);
                    kernels.flash_decoding_splitk(
                        stream,
                        scratch.q.dev_ptr(),
                        kv_k_ptr,
                        kv_v_ptr,
                        n_heads as u32,
                        n_kv as u32,
                        hd as u32,
                        vd as u32,
                        gcfg.attn_scale,
                        softcap,
                        swa_window as u32,
                        swa_cap as u32,
                        n_splits,
                        1,
                        kv_imm_start_pos as u32,
                        scratch.step_state.dev_ptr(),
                        kv_indirect,
                        0,
                        0,
                        0,
                        0,
                        scratch.partial_o.dev_ptr(),
                        scratch.partial_ml.dev_ptr(),
                        scratch.attn_res.dev_ptr(),
                    )?;
                } else {
                    kernels.flash_attention_prefill(
                        stream,
                        scratch.q.dev_ptr(),
                        kv_k_ptr,
                        kv_v_ptr,
                        n_tok as u32,
                        kv_imm_start_pos as u32,
                        scratch.step_state.dev_ptr(),
                        kv_indirect,
                        n_heads as u32,
                        n_kv as u32,
                        hd as u32,
                        vd as u32,
                        gcfg.attn_scale,
                        softcap,
                        swa_window as u32,
                        swa_cap as u32,
                        0,
                        0,
                        scratch.attn_res.dev_ptr(),
                    )?;
                }
            }
            AttentionKvMode::SingleSlot { kv, slot, .. } => {
                let swa_cap = if lcfg.is_swa && kv.swa_slot_capacity() > 0 {
                    kv.swa_slot_capacity()
                } else {
                    0
                };
                let skip_kv = lcfg.kv_source_layer.is_some();
                let k_base_ptr = kv.k_view(layer_idx).dev_ptr();
                let v_base_ptr = kv.v_view(layer_idx).dev_ptr();
                let k_slot_elem = kv.slot_k_elem_offset(layer_idx, *slot);
                let v_slot_elem = kv.slot_v_elem_offset(layer_idx, *slot);
                let kv_k_ptr = k_base_ptr + k_slot_elem * 2;
                let kv_v_ptr = v_base_ptr + v_slot_elem * 2;

                kernels.qk_v_norm_rope_kv_write(
                    stream,
                    scratch.q.dev_ptr(),
                    scratch.k.dev_ptr(),
                    if v_dim > 0 { scratch.v.dev_ptr() } else { 0 },
                    qn_ptr,
                    kn_ptr,
                    rope_freqs_ptr,
                    kv_k_ptr,
                    kv_v_ptr,
                    n_heads as u32,
                    n_kv as u32,
                    hd as u32,
                    vd as u32,
                    lcfg.rope_dim as u32,
                    lcfg.rope_theta,
                    eps,
                    lcfg.k_eq_v,
                    skip_kv,
                    swa_cap as u32,
                    kv.layer_slot_capacity(layer_idx) as u32,
                    n_tok as u32,
                    kv_imm_start_pos as u32,
                    0,
                    false,
                    0,
                    0,
                    0,
                )?;
                if n_tok == 1 {
                    let eff_pos = if lcfg.is_swa && swa_window > 0 {
                        kv_max_pos.min(swa_window)
                    } else {
                        kv_max_pos
                    };
                    let n_splits = select_single_n_splits(eff_pos);
                    kernels.flash_decoding_splitk(
                        stream,
                        scratch.q.dev_ptr(),
                        kv_k_ptr,
                        kv_v_ptr,
                        n_heads as u32,
                        n_kv as u32,
                        hd as u32,
                        vd as u32,
                        gcfg.attn_scale,
                        softcap,
                        swa_window as u32,
                        swa_cap as u32,
                        n_splits,
                        1,
                        kv_imm_start_pos as u32,
                        0,
                        false,
                        0,
                        0,
                        0,
                        0,
                        scratch.partial_o.dev_ptr(),
                        scratch.partial_ml.dev_ptr(),
                        scratch.attn_res.dev_ptr(),
                    )?;
                } else {
                    kernels.flash_attention_prefill(
                        stream,
                        scratch.q.dev_ptr(),
                        kv_k_ptr,
                        kv_v_ptr,
                        n_tok as u32,
                        kv_imm_start_pos as u32,
                        0,
                        false,
                        n_heads as u32,
                        n_kv as u32,
                        hd as u32,
                        vd as u32,
                        gcfg.attn_scale,
                        softcap,
                        swa_window as u32,
                        swa_cap as u32,
                        0,
                        0,
                        scratch.attn_res.dev_ptr(),
                    )?;
                }
            }
            AttentionKvMode::Batched {
                kv,
                batch_pos,
                swa_k_offsets,
                swa_v_offsets,
                full_k_offsets,
                full_v_offsets,
                max_kv_pos,
            } => {
                let swa_cap = if lcfg.is_swa && kv.swa_slot_capacity() > 0 {
                    kv.swa_slot_capacity()
                } else {
                    0
                };
                let (k_offs_buf, v_offs_buf) = if lcfg.is_swa && swa_cap > 0 {
                    (swa_k_offsets, swa_v_offsets)
                } else {
                    (full_k_offsets, full_v_offsets)
                };
                let skip_kv = lcfg.kv_source_layer.is_some();
                let kv_k_ptr = kv.k_view(layer_idx).dev_ptr();
                let kv_v_ptr = kv.v_view(layer_idx).dev_ptr();

                kernels.qk_v_norm_rope_kv_write(
                    stream,
                    scratch.q.dev_ptr(),
                    scratch.k.dev_ptr(),
                    if v_dim > 0 { scratch.v.dev_ptr() } else { 0 },
                    qn_ptr,
                    kn_ptr,
                    rope_freqs_ptr,
                    kv_k_ptr,
                    kv_v_ptr,
                    n_heads as u32,
                    n_kv as u32,
                    hd as u32,
                    vd as u32,
                    lcfg.rope_dim as u32,
                    lcfg.rope_theta,
                    eps,
                    lcfg.k_eq_v,
                    skip_kv,
                    swa_cap as u32,
                    kv.layer_slot_capacity(layer_idx) as u32,
                    n_tok as u32,
                    0,
                    0,
                    false,
                    batch_pos.dev_ptr(),
                    k_offs_buf.dev_ptr(),
                    v_offs_buf.dev_ptr(),
                )?;

                let eff_pos = if lcfg.is_swa && swa_window > 0 {
                    (*max_kv_pos).min(swa_window)
                } else {
                    *max_kv_pos
                };
                let n_splits = select_batched_n_splits(eff_pos);
                kernels.flash_decoding_splitk(
                    stream,
                    scratch.q.dev_ptr(),
                    kv_k_ptr,
                    kv_v_ptr,
                    n_heads as u32,
                    n_kv as u32,
                    hd as u32,
                    vd as u32,
                    gcfg.attn_scale,
                    softcap,
                    swa_window as u32,
                    swa_cap as u32,
                    n_splits,
                    n_tok as u32,
                    0,
                    0,
                    false,
                    0,
                    batch_pos.dev_ptr(),
                    k_offs_buf.dev_ptr(),
                    v_offs_buf.dev_ptr(),
                    scratch.partial_o.dev_ptr(),
                    scratch.partial_ml.dev_ptr(),
                    scratch.attn_res.dev_ptr(),
                )?;
            }
        }

        // C. O projection + Post-Attention Prep
        run_linear_1_or_ntok(
            kernels,
            stream,
            &lw.attn_output,
            scratch.attn_res.dev_ptr(),
            n_tok,
            scratch.tmp_o.dev_ptr(),
        )?;

        let (pre_moe_ptr, gate_scale_ptr) = if let Some(ref moe) = lw.moe {
            (moe.pre_ffw_norm_2.dev_ptr(), moe.gate_inp_scale.dev_ptr())
        } else {
            (0, 0)
        };
        kernels.fused_post_attn_prep(
            stream,
            scratch.tmp_o.dev_ptr(),
            scratch.inp_l.dev_ptr(),
            lw.post_attention_norm.dev_ptr(),
            lw.ffn_norm.dev_ptr(),
            pre_moe_ptr,
            gate_scale_ptr,
            d as u32,
            n_tok as u32,
            eps,
            lw.moe.is_some(),
            scratch.attn_out.dev_ptr(),
            scratch.ffn_in.dev_ptr(),
            scratch.x_moe.dev_ptr(),
            scratch.tmp_router.dev_ptr(),
        )?;

        // D. Shared MLP + Routed MoE
        if let Some(ref moe) = lw.moe {
            let top_k = gcfg.n_experts_used;
            let n_exp = gcfg.n_experts;
            let moe_ff = gcfg.expert_feed_forward_length;

            // Router
            if let Some(ref f16_router) = moe.gate_inp_f16 {
                kernels.router_f16(
                    stream,
                    f16_router.dev_ptr(),
                    moe.down_exps_scale.dev_ptr(),
                    scratch.tmp_router.dev_ptr(),
                    n_exp as u32,
                    top_k as u32,
                    d as u32,
                    n_tok as u32,
                    scratch.router_logits.dev_ptr(),
                    scratch.topk_experts.dev_ptr(),
                    scratch.topk_weights.dev_ptr(),
                )?;
            } else {
                kernels.router_raw(
                    stream,
                    moe.gate_inp_weight.qtype,
                    moe.gate_inp_weight.view.dev_ptr(),
                    moe.down_exps_scale.dev_ptr(),
                    scratch.tmp_router.dev_ptr(),
                    n_exp as u32,
                    top_k as u32,
                    d as u32,
                    n_tok as u32,
                    scratch.router_logits.dev_ptr(),
                    scratch.topk_experts.dev_ptr(),
                    scratch.topk_weights.dev_ptr(),
                )?;
            }

            let can_fused_single = n_tok == 1
                && lw.shared_gate_up_packed.is_some()
                && lw.ffn_down.packed_q4.is_some()
                && moe.packed_moe.is_some()
                && (ff + top_k * moe_ff) <= 8192
                && d <= 8192;

            if can_fused_single {
                let sgu = lw.shared_gate_up_packed.as_ref().unwrap();
                let sd = lw.ffn_down.packed_q4.as_ref().unwrap();
                let pm = moe.packed_moe.as_ref().unwrap();
                kernels.fused_shared_moe_gu_q4(
                    stream,
                    scratch.ffn_in.dev_ptr(),
                    scratch.x_moe.dev_ptr(),
                    sgu.as_view(),
                    ff as u32,
                    pm.gate_qs.dev_ptr(),
                    pm.gate_scales.dev_ptr(),
                    pm.up_qs.dev_ptr(),
                    pm.up_scales.dev_ptr(),
                    moe_ff as u32,
                    d as u32,
                    top_k as u32,
                    scratch.topk_experts.dev_ptr(),
                    scratch.mlp_inter.dev_ptr(),
                    scratch.moe_inter.dev_ptr(),
                )?;
                kernels.fused_shared_moe_down_q4(
                    stream,
                    scratch.mlp_inter.dev_ptr(),
                    scratch.moe_inter.dev_ptr(),
                    sd.as_view(),
                    pm.down_qs.dev_ptr(),
                    pm.down_scales.dev_ptr(),
                    d as u32,
                    ff as u32,
                    moe_ff as u32,
                    top_k as u32,
                    scratch.topk_experts.dev_ptr(),
                    scratch.topk_weights.dev_ptr(),
                    scratch.mlp_down.dev_ptr(),
                    scratch.moe_acc.dev_ptr(),
                )?;
            } else {
                // General multi-token or raw path: Shared MLP
                if (2..=16).contains(&n_tok) {
                    if let (Some(g_pk), Some(u_pk)) =
                        (&lw.ffn_gate.packed_q4, &lw.ffn_up.packed_q4)
                    {
                        kernels.gemm_ntok_gate_up_geglu_q4(
                            stream,
                            g_pk.as_view(),
                            u_pk.as_view(),
                            scratch.ffn_in.dev_ptr(),
                            ff as u32,
                            d as u32,
                            n_tok as u32,
                            scratch.mlp_inter.dev_ptr(),
                        )?;
                    } else {
                        run_linear_1_or_ntok(kernels, stream, &lw.ffn_gate, scratch.ffn_in.dev_ptr(), n_tok, scratch.mlp_inter.dev_ptr())?;
                        run_linear_1_or_ntok(kernels, stream, &lw.ffn_up, scratch.ffn_in.dev_ptr(), n_tok, scratch.mlp_up_tmp.dev_ptr())?;
                        kernels.mul_gelu_tanh(stream, scratch.mlp_inter.dev_ptr(), scratch.mlp_up_tmp.dev_ptr(), (n_tok * ff) as u32)?;
                    }
                } else if n_tok > 16 && lw.shared_gate_up_packed.is_some() {
                    // For n_tok > 16 packed -> single fused Marlin MMA GEMM over [2*ff, d], splitting gate & up.
                    let sgu = lw.shared_gate_up_packed.as_ref().unwrap();
                    kernels.gemm_q4(
                        stream,
                        sgu.as_view(),
                        scratch.ffn_in.dev_ptr(),
                        n_tok as u32,
                        ff as u32,
                        ff as u32,
                        0,
                        true,
                        scratch.mlp_inter.dev_ptr(),
                        scratch.mlp_up_tmp.dev_ptr(),
                        0,
                    )?;
                    kernels.mul_gelu_tanh(
                        stream,
                        scratch.mlp_inter.dev_ptr(),
                        scratch.mlp_up_tmp.dev_ptr(),
                        (n_tok * ff) as u32,
                    )?;
                } else {
                    run_linear_1_or_ntok(kernels, stream, &lw.ffn_gate, scratch.ffn_in.dev_ptr(), n_tok, scratch.mlp_inter.dev_ptr())?;
                    run_linear_1_or_ntok(kernels, stream, &lw.ffn_up, scratch.ffn_in.dev_ptr(), n_tok, scratch.mlp_up_tmp.dev_ptr())?;
                    kernels.mul_gelu_tanh(stream, scratch.mlp_inter.dev_ptr(), scratch.mlp_up_tmp.dev_ptr(), (n_tok * ff) as u32)?;
                }
                run_linear_1_or_ntok(kernels, stream, &lw.ffn_down, scratch.mlp_inter.dev_ptr(), n_tok, scratch.mlp_down.dev_ptr())?;

                // Routed MoE
                if let Some(ref pm) = moe.packed_moe {
                    kernels.moe_grouped_q4_ntok(
                        stream,
                        scratch.topk_experts.dev_ptr(),
                        scratch.topk_weights.dev_ptr(),
                        n_tok as u32,
                        top_k as u32,
                        n_exp as u32,
                        d as u32,
                        moe_ff as u32,
                        scratch.x_moe.dev_ptr(),
                        pm.gate_qs.dev_ptr(),
                        pm.gate_scales.dev_ptr(),
                        pm.up_qs.dev_ptr(),
                        pm.up_scales.dev_ptr(),
                        pm.down_qs.dev_ptr(),
                        pm.down_scales.dev_ptr(),
                        scratch.moe_plan.dev_ptr(),
                        scratch.moe_inter.dev_ptr(),
                        scratch.moe_slot_out.dev_ptr(),
                        scratch.moe_acc.dev_ptr(),
                    )?;
                } else {
                    let (gu_qtype, gate_raw, up_raw, is_fused_gu) = match &moe.gate_up {
                        MoeGateUpWeight::Fused(w) => (w.qtype, w.view.dev_ptr(), 0, true),
                        MoeGateUpWeight::Split { gate, up } => {
                            (gate.qtype, gate.view.dev_ptr(), up.view.dev_ptr(), false)
                        }
                    };
                    for t in 0..n_tok {
                        kernels.moe_raw_single_token(
                            stream,
                            gu_qtype,
                            moe.down_exps.qtype,
                            gate_raw,
                            up_raw,
                            is_fused_gu,
                            moe.down_exps.view.dev_ptr(),
                            scratch.x_moe.dev_ptr() + (t * d * 4) as u64,
                            d as u32,
                            moe_ff as u32,
                            top_k as u32,
                            scratch.topk_experts.dev_ptr() + (t * top_k * 4) as u64,
                            scratch.topk_weights.dev_ptr() + (t * top_k * 4) as u64,
                            scratch.moe_inter.dev_ptr(),
                            scratch.moe_acc.dev_ptr() + (t * d * 4) as u64,
                        )?;
                    }
                }
            }

            let p1_ptr = lw.post_ffw_norm_1.as_ref().map_or(0, |v| v.dev_ptr());
            kernels.fused_post_ffn_combine(
                stream,
                scratch.mlp_down.dev_ptr(),
                scratch.moe_acc.dev_ptr(),
                scratch.attn_out.dev_ptr(),
                p1_ptr,
                moe.post_ffw_norm_2.dev_ptr(),
                lw.post_ffw_norm.dev_ptr(),
                d as u32,
                n_tok as u32,
                eps,
                lw.layer_output_scale,
                true,
                scratch.inp_l.dev_ptr(),
            )?;
        } else {
            if n_tok == 1 {
                if let (Some(g_pk), Some(u_pk)) = (&lw.ffn_gate.packed_q4, &lw.ffn_up.packed_q4) {
                    kernels.dense_gu_q4(
                        stream,
                        scratch.ffn_in.dev_ptr(),
                        g_pk.as_view(),
                        u_pk.as_view(),
                        ff as u32,
                        d as u32,
                        scratch.mlp_inter.dev_ptr(),
                    )?;
                } else {
                    run_linear_1_or_ntok(kernels, stream, &lw.ffn_gate, scratch.ffn_in.dev_ptr(), 1, scratch.mlp_inter.dev_ptr())?;
                    run_linear_1_or_ntok(kernels, stream, &lw.ffn_up, scratch.ffn_in.dev_ptr(), 1, scratch.mlp_up_tmp.dev_ptr())?;
                    kernels.mul_gelu_tanh(stream, scratch.mlp_inter.dev_ptr(), scratch.mlp_up_tmp.dev_ptr(), ff as u32)?;
                }
            } else if (2..=16).contains(&n_tok)
                && lw.ffn_gate.packed_q4.is_some()
                && lw.ffn_up.packed_q4.is_some()
            {
                let g_pk = lw.ffn_gate.packed_q4.as_ref().unwrap();
                let u_pk = lw.ffn_up.packed_q4.as_ref().unwrap();
                kernels.gemm_ntok_gate_up_geglu_q4(
                    stream,
                    g_pk.as_view(),
                    u_pk.as_view(),
                    scratch.ffn_in.dev_ptr(),
                    ff as u32,
                    d as u32,
                    n_tok as u32,
                    scratch.mlp_inter.dev_ptr(),
                )?;
            } else if let Some(sgu) = lw.shared_gate_up_packed.as_ref().filter(|_| n_tok > 16) {
                kernels.gemm_q4(
                    stream,
                    sgu.as_view(),
                    scratch.ffn_in.dev_ptr(),
                    n_tok as u32,
                    ff as u32,
                    ff as u32,
                    0,
                    true,
                    scratch.mlp_inter.dev_ptr(),
                    scratch.mlp_up_tmp.dev_ptr(),
                    0,
                )?;
                kernels.mul_gelu_tanh(
                    stream,
                    scratch.mlp_inter.dev_ptr(),
                    scratch.mlp_up_tmp.dev_ptr(),
                    (n_tok * ff) as u32,
                )?;
            } else {
                run_linear_1_or_ntok(kernels, stream, &lw.ffn_gate, scratch.ffn_in.dev_ptr(), n_tok, scratch.mlp_inter.dev_ptr())?;
                run_linear_1_or_ntok(kernels, stream, &lw.ffn_up, scratch.ffn_in.dev_ptr(), n_tok, scratch.mlp_up_tmp.dev_ptr())?;
                kernels.mul_gelu_tanh(stream, scratch.mlp_inter.dev_ptr(), scratch.mlp_up_tmp.dev_ptr(), (n_tok * ff) as u32)?;
            }
            run_linear_1_or_ntok(kernels, stream, &lw.ffn_down, scratch.mlp_inter.dev_ptr(), n_tok, scratch.mlp_down.dev_ptr())?;
            kernels.fused_post_ffn_combine(
                stream,
                scratch.mlp_down.dev_ptr(),
                0,
                scratch.attn_out.dev_ptr(),
                0,
                0,
                lw.post_ffw_norm.dev_ptr(),
                d as u32,
                n_tok as u32,
                eps,
                lw.layer_output_scale,
                false,
                scratch.inp_l.dev_ptr(),
            )?;
        }
    }

    // Final output norm into scratch.h_final
    kernels.lm_head_final_norm(
        stream,
        scratch.inp_l.dev_ptr(),
        weights.output_norm.dev_ptr(),
        d as u32,
        n_tok as u32,
        eps,
        scratch.h_final.dev_ptr(),
    )?;

    Ok(())
}

pub(crate) fn encode_lm_head_greedy(
    device: &CudaDevice,
    kernels: &CudaKernels,
    weights: &ModelWeights,
    scratch: &ScratchBuffers,
    n_tok: usize,
    h_final_ptr: u64,
    update_state: bool,
) -> Result<()> {
    let stream = device.default_stream();
    let gcfg = weights.config();
    if let Some(ref pk6) = weights.packed_lm_head {
        Ok(kernels.lm_head_q6k_argmax(
            stream,
            pk6.as_view(),
            h_final_ptr,
            n_tok as u32,
            scratch.argmax_partial_vals.dev_ptr(),
            scratch.argmax_partial_idxs.dev_ptr(),
            scratch.out_tokens.dev_ptr(),
            scratch.step_state.dev_ptr(),
            update_state,
        )?)
    } else {
        let lm_w = weights.lm_head();
        Ok(kernels.lm_head_raw_argmax(
            stream,
            lm_w.qtype,
            lm_w.view.dev_ptr(),
            gcfg.vocab_size as u32,
            gcfg.hidden_size as u32,
            h_final_ptr,
            n_tok as u32,
            scratch.argmax_partial_vals.dev_ptr(),
            scratch.argmax_partial_idxs.dev_ptr(),
            scratch.out_tokens.dev_ptr(),
            scratch.step_state.dev_ptr(),
            update_state,
        )?)
    }
}

pub(crate) fn encode_lm_head_logits(
    device: &CudaDevice,
    kernels: &CudaKernels,
    weights: &ModelWeights,
    h_final_ptr: u64,
    n_tok: usize,
    logits_ptr: u64,
) -> Result<()> {
    let stream = device.default_stream();
    let gcfg = weights.config();
    let softcap = gcfg.final_logit_softcap.unwrap_or(0.0);
    if let Some(ref pk6) = weights.packed_lm_head {
        Ok(kernels.lm_head_q6k_logits(
            stream,
            pk6.as_view(),
            h_final_ptr,
            n_tok as u32,
            softcap,
            logits_ptr,
        )?)
    } else {
        let lm_w = weights.lm_head();
        Ok(kernels.lm_head_raw_logits(
            stream,
            lm_w.qtype,
            lm_w.view.dev_ptr(),
            gcfg.vocab_size as u32,
            gcfg.hidden_size as u32,
            h_final_ptr,
            n_tok as u32,
            softcap,
            logits_ptr,
        )?)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_forward_window(
    device: &CudaDevice,
    kernels: &CudaKernels,
    weights: &ModelWeights,
    scratch: &mut ScratchBuffers,
    profile: &mut EngineProfile,
    kv_target: &mut KvTargetMut<'_>,
    tokens: &[u32],
    start_pos: usize,
    sampling_mode: SamplingMode,
) -> Result<ForwardWindowOutput> {
    let n_tok = tokens.len();
    if n_tok == 0 || n_tok > scratch.max_batch_tokens {
        return Err(EngineError::InvalidArgument(format!(
            "forward_window token count {n_tok} out of 1..={}",
            scratch.max_batch_tokens
        )));
    }
    kv_target.ensure_capacity(start_pos + n_tok)?;
    let stream = device.default_stream();
    let gcfg = weights.config();
    let d = gcfg.hidden_size;
    let vocab = gcfg.vocab_size;

    let t0 = Instant::now();
    let tok_bytes = scratch.host_tok_ids.write_pod(tokens)?;
    scratch
        .tok_ids
        .upload_from_pinned_async(stream, &scratch.host_tok_ids, tok_bytes)?;
    scratch.ev_start.record(stream)?;

    encode_embed_and_layers(
        device,
        kernels,
        weights,
        scratch,
        kv_target.as_attention_mode(start_pos, false),
        n_tok,
        false,
        tokens[0],
    )?;

    match sampling_mode {
        SamplingMode::Greedy => {
            encode_lm_head_greedy(
                device,
                kernels,
                weights,
                scratch,
                n_tok,
                scratch.h_final.dev_ptr(),
                false,
            )?;
        }
        SamplingMode::Logits => {
            let logits_ptr = scratch.ensure_logits(device, n_tok, vocab)?;
            encode_lm_head_logits(
                device,
                kernels,
                weights,
                scratch.h_final.dev_ptr(),
                n_tok,
                logits_ptr,
            )?;
        }
    }

    scratch.h_nextn.copy_d2d_async(
        0,
        scratch.h_final.dev_ptr() + ((n_tok - 1) * d * 4) as u64,
        d * 4,
        stream,
    )?;
    scratch.ev_end.record(stream)?;
    if sampling_mode == SamplingMode::Greedy {
        scratch.out_tokens.download_to_pinned_async(
            stream,
            &mut scratch.host_out_tokens,
            n_tok * 4,
        )?;
    }
    stream.synchronize()?;

    let gpu_ms = CudaEvent::elapsed_ms(&scratch.ev_start, &scratch.ev_end)?;
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    kv_target.set_len(start_pos + n_tok);

    let (token_ids, logits) = match sampling_mode {
        SamplingMode::Greedy => (scratch.host_out_tokens.read_pod_vec::<u32>(n_tok)?, None),
        SamplingMode::Logits => {
            let log = scratch
                .logits
                .as_ref()
                .unwrap()
                .read_f32(stream, n_tok * vocab)?;
            let ids = (0..n_tok)
                .map(|t| loopy_core::greedy_argmax(&log[t * vocab..(t + 1) * vocab]))
                .collect();
            (ids, Some(log))
        }
    };

    let step_bytes = estimate_model_step_bytes(weights, n_tok, start_pos, true);
    profile.record_step(gpu_ms, wall_ms, step_bytes, n_tok);

    Ok(ForwardWindowOutput {
        token_ids,
        logits,
        gpu_ms,
        wall_ms,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_prefill(
    device: &CudaDevice,
    kernels: &CudaKernels,
    weights: &ModelWeights,
    scratch: &mut ScratchBuffers,
    profile: &mut EngineProfile,
    kv_target: &mut KvTargetMut<'_>,
    max_batch_tokens: usize,
    tokens: &[u32],
    start_pos: usize,
    chunk_size: usize,
    sampling_mode: SamplingMode,
) -> Result<PrefillOutput> {
    if tokens.is_empty() {
        return Err(EngineError::InvalidArgument(
            "prefill requires at least 1 token".to_string(),
        ));
    }
    let eff_chunk = if chunk_size == 0 {
        max_batch_tokens
    } else {
        chunk_size.min(max_batch_tokens)
    }
    .max(1);

    let total_len = start_pos + tokens.len();
    kv_target.ensure_capacity(total_len)?;

    let stream = device.default_stream();
    let gcfg = weights.config();
    let d = gcfg.hidden_size;
    let vocab = gcfg.vocab_size;

    let t0 = Instant::now();
    let mut gpu_ms = 0.0f64;
    let mut total_bytes = 0u64;
    let mut pos = start_pos;
    let mut offset = 0usize;
    let mut last_token_id = 0u32;
    let mut last_logits = None;

    while offset < tokens.len() {
        let len = (tokens.len() - offset).min(eff_chunk);
        let chunk = &tokens[offset..offset + len];
        let is_last = offset + len == tokens.len();

        let tok_bytes = scratch.host_tok_ids.write_pod(chunk)?;
        scratch
            .tok_ids
            .upload_from_pinned_async(stream, &scratch.host_tok_ids, tok_bytes)?;
        scratch.ev_start.record(stream)?;

        encode_embed_and_layers(
            device,
            kernels,
            weights,
            scratch,
            kv_target.as_attention_mode(pos, false),
            len,
            false,
            chunk[0],
        )?;

        if is_last {
            let last_h_ptr = scratch.h_final.dev_ptr() + ((len - 1) * d * 4) as u64;
            match sampling_mode {
                SamplingMode::Greedy => {
                    encode_lm_head_greedy(
                        device,
                        kernels,
                        weights,
                        scratch,
                        1,
                        last_h_ptr,
                        false,
                    )?;
                }
                SamplingMode::Logits => {
                    let logits_ptr = scratch.ensure_logits(device, 1, vocab)?;
                    encode_lm_head_logits(device, kernels, weights, last_h_ptr, 1, logits_ptr)?;
                }
            }
            scratch
                .h_nextn
                .copy_d2d_async(0, last_h_ptr, d * 4, stream)?;
        }

        scratch.ev_end.record(stream)?;
        if is_last && sampling_mode == SamplingMode::Greedy {
            scratch
                .out_tokens
                .download_to_pinned_async(stream, &mut scratch.host_out_tokens, 4)?;
        }
        stream.synchronize()?;

        let c_gpu = CudaEvent::elapsed_ms(&scratch.ev_start, &scratch.ev_end)?;
        gpu_ms += c_gpu;
        let c_bytes = estimate_model_step_bytes(weights, len, pos, is_last);
        total_bytes = total_bytes.saturating_add(c_bytes);
        profile.record_step(c_gpu, c_gpu, c_bytes, len);

        if is_last {
            match sampling_mode {
                SamplingMode::Greedy => {
                    last_token_id = scratch.host_out_tokens.read_pod::<u32>()?;
                }
                SamplingMode::Logits => {
                    let log = scratch.logits.as_ref().unwrap().read_f32(stream, vocab)?;
                    last_token_id = loopy_core::greedy_argmax(&log);
                    last_logits = Some(log);
                }
            }
        }

        kv_target.set_len(pos + len);
        pos += len;
        offset += len;
    }

    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let eff_gb_s = if gpu_ms > 0.0 {
        (total_bytes as f64) / (gpu_ms * 1e-3) / 1e9
    } else {
        0.0
    };

    Ok(PrefillOutput {
        next_token_id: last_token_id,
        logits: last_logits,
        prompt_tokens: tokens.len(),
        gpu_ms,
        wall_ms,
        eff_gb_s,
    })
}

pub(crate) fn estimate_model_step_bytes(
    weights: &ModelWeights,
    n_tok: usize,
    _start_pos: usize,
    include_lm_head: bool,
) -> u64 {
    let gcfg = weights.config();
    let stats = weights.param_stats();
    let per_tok = stats.active_bytes_per_token as u64;
    let lm = if include_lm_head {
        weights.lm_head().byte_size as u64
    } else {
        0
    };
    let dense_base = per_tok.saturating_sub(lm);
    if n_tok <= 1 {
        per_tok
    } else {
        // Dense weights + LM head read once, experts fan out across tokens up to ~n_experts.
        let exp_factor = (n_tok.min(gcfg.n_experts.max(1))) as u64;
        dense_base + lm + (per_tok / 4).min(dense_base) * (exp_factor.saturating_sub(1))
    }
}
