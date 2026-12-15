use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use loopy_core::GemmaVariant;
pub use loopy_cuda::MAX_BATCH_SEQS;
use loopy_cuda::{
    CudaBuffer, CudaDevice, CudaEvent, CudaGraphExec, CudaKernels, GraphCapture, PinnedHostBuffer,
    MAX_VERIFY_TOKENS, MOE_MAX_EXPERTS, MOE_MAX_TOP_K, MOE_PREFILL_MAX_PAIRS,
};

use crate::cuda::gemma4::{
    encode_embed_and_layers, encode_lm_head_greedy, encode_lm_head_logits, estimate_model_step_bytes, run_prefill,
    AttentionKvMode, KvTargetMut, PrefillOutput, SamplingMode, ScratchBuffers,
};
use crate::cuda::kv_cache::{BatchedKvCache, DEFAULT_SWA_SLACK};
use crate::cuda::weights::ModelWeights;
use crate::batch_sampling::{sample_rows, validate_slots, BatchSampler};
use crate::error::{EngineError, Result};
use crate::profiler::EngineProfile;
use crate::speculative::StopReason;

#[derive(Clone, Debug)]
pub struct BatchEngineConfig {
    pub max_batch: usize,
    pub fp16_acc: bool,
    pub initial_full_kv_capacity: usize,
    pub swa_slack: usize,
    pub max_prefill_chunk: usize,
    pub precompile_shaders: bool,
    pub profile: bool,
}

impl Default for BatchEngineConfig {
    fn default() -> Self {
        Self {
            max_batch: 8,
            fp16_acc: false,
            initial_full_kv_capacity: 2048,
            swa_slack: DEFAULT_SWA_SLACK,
            max_prefill_chunk: 2048,
            precompile_shaders: true,
            profile: EngineProfile::from_env().enabled,
        }
    }
}

#[derive(Clone, Debug)]
pub struct BatchStepOutput {
    pub slot_tokens: Vec<(usize, u32)>,
    pub gpu_ms: f64,
    pub wall_ms: f64,
}

#[derive(Clone, Debug)]
pub struct BatchStreamOutput {
    pub request_index: usize,
    pub slot: usize,
    pub prompt_tokens: usize,
    pub generated: Vec<u32>,
    pub ttft_ms: f64,
    pub finished: bool,
    pub stop_reason: StopReason,
}

#[derive(Clone, Debug)]
pub struct BatchRunStats {
    pub streams: Vec<BatchStreamOutput>,
    pub prefill_wall_ms: f64,
    pub decode_wall_ms: f64,
    pub decode_gpu_ms: f64,
    pub total_generated: usize,
    pub decode_tokens: usize,
    pub agg_decode_tok_per_sec: f64,
}

pub struct BatchGemma4Engine {
    device: Arc<CudaDevice>,
    kernels: CudaKernels,
    weights: ModelWeights,
    kv: BatchedKvCache,
    scratch: ScratchBuffers,
    swa_k_offsets_buf: Arc<CudaBuffer>,
    swa_v_offsets_buf: Arc<CudaBuffer>,
    full_k_offsets_buf: Arc<CudaBuffer>,
    full_v_offsets_buf: Arc<CudaBuffer>,
    batch_pos_buf: Arc<CudaBuffer>,
    host_batch_pos: PinnedHostBuffer,
    host_swa_ko: PinnedHostBuffer,
    host_swa_vo: PinnedHostBuffer,
    host_full_ko: PinnedHostBuffer,
    host_full_vo: PinnedHostBuffer,
    first_swa_layer: Option<usize>,
    first_full_layer: Option<usize>,
    batch_graphs: HashMap<(usize, usize, bool), (u64, CudaGraphExec)>,
    config: BatchEngineConfig,
    profile: EngineProfile,
}

impl BatchGemma4Engine {
    pub fn from_weights(weights: ModelWeights, config: BatchEngineConfig) -> Result<Self> {
        let gcfg = weights.config();
        if gcfg.variant == GemmaVariant::Gemma4EdgePle {
            return Err(EngineError::Unsupported(
                "Gemma4EdgePle is not yet implemented in BatchGemma4Engine".into(),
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
        let max_batch = config.max_batch.clamp(1, MAX_BATCH_SEQS);
        let top_k = gcfg.n_experts_used.max(1);
        let max_moe_batch = if gcfg.is_moe() {
            MOE_PREFILL_MAX_PAIRS / top_k
        } else {
            config.max_prefill_chunk
        };
        let max_prefill_chunk = config
            .max_prefill_chunk
            .clamp(MAX_VERIFY_TOKENS, 2048)
            .min(max_moe_batch.max(MAX_VERIFY_TOKENS));
        let swa_slack = config.swa_slack.max(max_prefill_chunk);

        let dev = weights.device().clone();
        let kv = BatchedKvCache::new(
            dev.clone(),
            gcfg,
            max_batch,
            config.initial_full_kv_capacity,
            swa_slack,
        )?;
        let scratch_tokens = max_prefill_chunk.max(max_batch);
        let scratch = ScratchBuffers::new(&dev, gcfg, scratch_tokens)?;

        let swa_k_offsets_buf = dev.alloc_zeroed(MAX_BATCH_SEQS * 8, Some("batch_swa_ko"))?;
        let swa_v_offsets_buf = dev.alloc_zeroed(MAX_BATCH_SEQS * 8, Some("batch_swa_vo"))?;
        let full_k_offsets_buf = dev.alloc_zeroed(MAX_BATCH_SEQS * 8, Some("batch_full_ko"))?;
        let full_v_offsets_buf = dev.alloc_zeroed(MAX_BATCH_SEQS * 8, Some("batch_full_vo"))?;
        let batch_pos_buf = dev.alloc_zeroed(MAX_BATCH_SEQS * 4, Some("batch_pos"))?;
        let host_batch_pos = PinnedHostBuffer::alloc(MAX_BATCH_SEQS * 4)?;
        let host_swa_ko = PinnedHostBuffer::alloc(MAX_BATCH_SEQS * 8)?;
        let host_swa_vo = PinnedHostBuffer::alloc(MAX_BATCH_SEQS * 8)?;
        let host_full_ko = PinnedHostBuffer::alloc(MAX_BATCH_SEQS * 8)?;
        let host_full_vo = PinnedHostBuffer::alloc(MAX_BATCH_SEQS * 8)?;

        let first_swa_layer = gcfg
            .layers
            .iter()
            .position(|l| l.is_swa && l.kv_source_layer.is_none());
        let first_full_layer = gcfg
            .layers
            .iter()
            .position(|l| !l.is_swa && l.kv_source_layer.is_none());

        let kernels = CudaKernels::new();
        kernels.prefill_warmup(dev.default_stream())?;
        let profile = EngineProfile::new(config.profile);

        let mut engine = Self {
            device: Arc::new(dev),
            kernels,
            weights,
            kv,
            scratch,
            swa_k_offsets_buf,
            swa_v_offsets_buf,
            full_k_offsets_buf,
            full_v_offsets_buf,
            batch_pos_buf,
            host_batch_pos,
            host_swa_ko,
            host_swa_vo,
            host_full_ko,
            host_full_vo,
            first_swa_layer,
            first_full_layer,
            batch_graphs: HashMap::new(),
            config: BatchEngineConfig {
                max_batch,
                max_prefill_chunk,
                swa_slack,
                ..config
            },
            profile,
        };
        if !engine.profile.enabled && max_batch <= MAX_VERIFY_TOKENS {
            for split_bucket in [256usize, 1024, 8192] {
                engine.ensure_batch_graph(max_batch, split_bucket, None)?;
            }
        }
        Ok(engine)
    }

    fn encode_batch_head(&self, n_active: usize, logits: Option<u64>) -> Result<()> {
        let hidden = self.scratch.h_final.dev_ptr();
        if let Some(ptr) = logits {
            encode_lm_head_logits(&self.device, &self.kernels, &self.weights, hidden, n_active, ptr)
        } else {
            encode_lm_head_greedy(
                &self.device,
                &self.kernels,
                &self.weights,
                &self.scratch,
                n_active,
                hidden,
                false,
            )
        }
    }

    fn ensure_batch_graph(&mut self, n_active: usize, split_bucket: usize, logits: Option<u64>) -> Result<()> {
        let kv_gen = self.kv.generation();
        let graph_key = (n_active, split_bucket, logits.is_some());
        if self
            .batch_graphs
            .get(&graph_key)
            .is_some_and(|(g, _)| *g == kv_gen)
        {
            return Ok(());
        }
        self.batch_graphs.remove(&graph_key);
        let stream = self.device.default_stream();
        GraphCapture::begin(stream)?;
        let cap_res = (|| -> Result<()> {
            encode_embed_and_layers(
                &self.device,
                &self.kernels,
                &self.weights,
                &self.scratch,
                AttentionKvMode::Batched {
                    kv: &self.kv,
                    batch_pos: &self.batch_pos_buf,
                    swa_k_offsets: &self.swa_k_offsets_buf,
                    swa_v_offsets: &self.swa_v_offsets_buf,
                    full_k_offsets: &self.full_k_offsets_buf,
                    full_v_offsets: &self.full_v_offsets_buf,
                    max_kv_pos: split_bucket,
                },
                n_active,
                false,
                0,
            )?;
            self.encode_batch_head(n_active, logits)
        })();
        if let Err(e) = cap_res {
            let _ = GraphCapture::end_instantiate(stream);
            return Err(e);
        }
        let exec = GraphCapture::end_instantiate(stream)?;
        self.batch_graphs.insert(graph_key, (kv_gen, exec));
        Ok(())
    }

    pub fn max_batch(&self) -> usize {
        self.kv.max_batch()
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

    pub fn kv(&self) -> &BatchedKvCache {
        &self.kv
    }

    pub fn profile(&self) -> &EngineProfile {
        &self.profile
    }

    pub fn clear_profile(&mut self) {
        self.profile.clear();
    }

    pub fn slot_len(&self, slot: usize) -> usize {
        self.kv.slot_len(slot)
    }

    pub fn reset_slot(&mut self, slot: usize) -> Result<()> {
        if slot >= self.kv.max_batch() {
            return Err(EngineError::InvalidArgument(format!(
                "slot {slot} out of range (max_batch={})",
                self.kv.max_batch()
            )));
        }
        self.kv.reset_slot(slot);
        Ok(())
    }

    pub fn clear(&mut self) {
        self.kv.clear();
    }

    pub fn prefill_slot(
        &mut self,
        slot: usize,
        tokens: &[u32],
        chunk_size: usize,
        sampling_mode: SamplingMode,
    ) -> Result<PrefillOutput> {
        self.reset_slot(slot)?;
        self.prefill_slot_at(slot, tokens, 0, chunk_size, sampling_mode)
    }

    pub fn prefill_slot_at(
        &mut self,
        slot: usize,
        tokens: &[u32],
        start_pos: usize,
        chunk_size: usize,
        sampling_mode: SamplingMode,
    ) -> Result<PrefillOutput> {
        if slot >= self.kv.max_batch() {
            return Err(EngineError::InvalidArgument(format!(
                "slot {slot} out of range (max_batch={})",
                self.kv.max_batch()
            )));
        }
        if start_pos > self.kv.slot_len(slot) {
            return Err(EngineError::InvalidArgument(format!(
                "slot {slot} prefill start_pos={start_pos} exceeds slot_len={}",
                self.kv.slot_len(slot)
            )));
        }
        self.kv.set_slot_len(slot, start_pos);
        run_prefill(
            &self.device,
            &self.kernels,
            &self.weights,
            &mut self.scratch,
            &mut self.profile,
            &mut KvTargetMut::Slot {
                kv: &mut self.kv,
                slot,
            },
            self.config.max_prefill_chunk,
            tokens,
            start_pos,
            chunk_size,
            sampling_mode,
        )
    }

    pub(crate) fn step_batch_inner(
        &mut self,
        active: &[(usize, u32)],
        sample: Option<&mut BatchSampler<'_>>,
    ) -> Result<BatchStepOutput> {
        let n_active = active.len();
        if n_active == 0 {
            return Ok(BatchStepOutput {
                slot_tokens: Vec::new(),
                gpu_ms: 0.0,
                wall_ms: 0.0,
            });
        }
        let max_batch = self.kv.max_batch();
        let vocab = self.weights.config().vocab_size;
        validate_slots(active, max_batch, vocab)?;
        // Graphs capture this pointer. Allocate the full batch capacity once,
        // on the first sampled step, so later prefills and steps cannot move it.
        let logits = if sample.is_some() {
            Some(self.scratch.ensure_logits(&self.device, max_batch, vocab)?)
        } else {
            None
        };
        let mut max_needed = 0usize;
        let mut max_pos = 0usize;
        let mut tok_ids = [0u32; MAX_BATCH_SEQS];
        let mut positions = [0u32; MAX_BATCH_SEQS];
        let mut swa_ko = [0u64; MAX_BATCH_SEQS];
        let mut swa_vo = [0u64; MAX_BATCH_SEQS];
        let mut full_ko = [0u64; MAX_BATCH_SEQS];
        let mut full_vo = [0u64; MAX_BATCH_SEQS];

        for (idx, &(slot, tok)) in active.iter().enumerate() {
            let pos = self.kv.slot_len(slot);
            max_pos = max_pos.max(pos);
            max_needed = max_needed.max(pos + 1);
            tok_ids[idx] = tok;
            positions[idx] = pos as u32;
        }
        self.kv.ensure_slot_capacity(max_needed)?;

        for (idx, &(slot, _)) in active.iter().enumerate() {
            if let Some(li) = self.first_swa_layer {
                swa_ko[idx] = self.kv.slot_k_elem_offset(li, slot);
                swa_vo[idx] = self.kv.slot_v_elem_offset(li, slot);
            }
            if let Some(li) = self.first_full_layer {
                full_ko[idx] = self.kv.slot_k_elem_offset(li, slot);
                full_vo[idx] = self.kv.slot_v_elem_offset(li, slot);
            }
        }

        // Match split-k bucket so cached CUDA Graphs match split selection cleanly.
        // gemm_mma.cu keeps n_tok <= MAX_VERIFY_TOKENS (16) 100% GPU-driven and CUDA-Graph-safe.
        let split_bucket = if max_pos <= 256 {
            256
        } else if max_pos <= 1024 {
            1024
        } else {
            8192
        };
        let graph_key = (n_active, split_bucket, logits.is_some());
        let use_graph = !self.profile.enabled && n_active <= MAX_VERIFY_TOKENS;

        if use_graph {
            self.ensure_batch_graph(n_active, split_bucket, logits)?;
        }

        let stream = self.device.default_stream();
        let t0 = Instant::now();
        let u32_bytes = n_active * 4;
        let u64_bytes = n_active * 8;
        self.scratch.host_tok_ids.write_pod(&tok_ids[..n_active])?;
        self.host_batch_pos.write_pod(&positions[..n_active])?;
        self.host_swa_ko.write_pod(&swa_ko[..n_active])?;
        self.host_swa_vo.write_pod(&swa_vo[..n_active])?;
        self.host_full_ko.write_pod(&full_ko[..n_active])?;
        self.host_full_vo.write_pod(&full_vo[..n_active])?;

        self.scratch
            .tok_ids
            .upload_from_pinned_async(stream, &self.scratch.host_tok_ids, u32_bytes)?;
        self.batch_pos_buf
            .upload_from_pinned_async(stream, &self.host_batch_pos, u32_bytes)?;
        self.swa_k_offsets_buf
            .upload_from_pinned_async(stream, &self.host_swa_ko, u64_bytes)?;
        self.swa_v_offsets_buf
            .upload_from_pinned_async(stream, &self.host_swa_vo, u64_bytes)?;
        self.full_k_offsets_buf
            .upload_from_pinned_async(stream, &self.host_full_ko, u64_bytes)?;
        self.full_v_offsets_buf
            .upload_from_pinned_async(stream, &self.host_full_vo, u64_bytes)?;

        if use_graph {
            self.scratch.ev_start.record(stream)?;
            self.batch_graphs
                .get(&graph_key)
                .unwrap()
                .1
                .launch(stream)?;
            self.scratch.ev_end.record(stream)?;
        } else {
            self.scratch.ev_start.record(stream)?;
            encode_embed_and_layers(
                &self.device,
                &self.kernels,
                &self.weights,
                &self.scratch,
                AttentionKvMode::Batched {
                    kv: &self.kv,
                    batch_pos: &self.batch_pos_buf,
                    swa_k_offsets: &self.swa_k_offsets_buf,
                    swa_v_offsets: &self.swa_v_offsets_buf,
                    full_k_offsets: &self.full_k_offsets_buf,
                    full_v_offsets: &self.full_v_offsets_buf,
                    max_kv_pos: max_pos,
                },
                n_active,
                false,
                tok_ids[0],
            )?;
            self.encode_batch_head(n_active, logits)?;
            self.scratch.ev_end.record(stream)?;
        }

        let out_ids = if let Some(select) = sample {
            let rows = self.scratch.logits.as_ref().unwrap().read_f32(stream, n_active * vocab)?;
            sample_rows(active, &rows, vocab, select)
        } else {
            self.scratch.out_tokens.download_to_pinned_async(
                stream,
                &mut self.scratch.host_out_tokens,
                u32_bytes,
            )?;
            stream.synchronize()?;
            self.scratch.host_out_tokens.read_pod_vec::<u32>(n_active)?
        };
        let gpu_ms = CudaEvent::elapsed_ms(&self.scratch.ev_start, &self.scratch.ev_end)?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut slot_tokens = Vec::with_capacity(n_active);
        for (i, &(slot, _)) in active.iter().enumerate() {
            let cur = self.kv.slot_len(slot);
            self.kv.set_slot_len(slot, cur + 1);
            slot_tokens.push((slot, out_ids[i]));
        }

        let step_bytes = estimate_model_step_bytes(&self.weights, n_active, max_pos, true);
        self.profile
            .record_step(gpu_ms, wall_ms, step_bytes, n_active);

        Ok(BatchStepOutput {
            slot_tokens,
            gpu_ms,
            wall_ms,
        })
    }

    pub fn estimate_batch_step_bytes(&self, positions: &[usize], include_lm_head: bool) -> u64 {
        let max_p = positions.iter().copied().max().unwrap_or(0);
        estimate_model_step_bytes(&self.weights, positions.len(), max_p, include_lm_head)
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
        let max_batch = self.kv.max_batch();
        let eff_chunk = if chunk_size == 0 {
            self.config.max_prefill_chunk
        } else {
            chunk_size.min(self.config.max_prefill_chunk)
        };

        struct ActiveSlot {
            request_index: usize,
            pending_tok: u32,
            generated: Vec<u32>,
            ttft_ms: f64,
            prompt_tokens: usize,
        }

        let mut slot_state: Vec<Option<ActiveSlot>> = (0..max_batch).map(|_| None).collect();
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
                    let out = self.prefill_slot(slot, prompt, eff_chunk, SamplingMode::Greedy)?;
                    let pf_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let ttft_ms = t_batch_start.elapsed().as_secs_f64() * 1000.0;
                    prefill_wall_ms += pf_ms;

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
