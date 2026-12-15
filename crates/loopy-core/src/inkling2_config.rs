//! Inkling 2 (`inkling2`, `inkling2_loop`) model configuration.
//!
//! The loop variant runs physical layers `loop_start..loop_end` `loop_count` times. Every visit
//! of a layer gets its own cache slot (KV cache and short-conv state) while the weights stay
//! shared. Slot numbering follows llama.cpp: slots `0..n_phys_layers` are the first visit of
//! each physical layer, then one run of `loop_end - loop_start` slots per extra pass.

use loopy_gguf::{GgufArray, GgufFile, GgufValue};
use serde::{Deserialize, Serialize};

use crate::config::ParamStats;
use crate::error::{CoreError, Result};

/// Which input of a core layer a loop controller rewrites.
pub const INKLING2_CTRL_Q: usize = 0;
pub const INKLING2_CTRL_K: usize = 1;
pub const INKLING2_CTRL_V: usize = 2;
pub const INKLING2_CTRL_FFN: usize = 3;
pub const INKLING2_CTRL_COUNT: usize = 4;
/// Tensor name infix per controller: `blk.N.loop_{q,k,v,ffn}_ctrl_{down,gain,forget}.weight`.
pub const INKLING2_CTRL_NAMES: [&str; INKLING2_CTRL_COUNT] = ["q", "k", "v", "ffn"];

/// One layer visit in execution order.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Inkling2Visit {
    /// Position in execution order, `0..n_visits`.
    pub visit: usize,
    /// Cache slot (own KV cache and conv state).
    pub slot: usize,
    /// Physical layer whose weights this visit uses.
    pub phys: usize,
    /// Loop pass. `0` for prelude, first core pass and coda.
    pub pass: usize,
    /// `true` on core visits of pass 1 and later, where loop controllers rewrite Q, K, V and FFN inputs.
    pub has_messages: bool,
    /// `true` for sliding-window layers, `false` for full attention.
    pub is_swa: bool,
    /// `true` when `phys % attn_res_block_size == 0`. The layer input joins the block list and
    /// the attention output replaces the residual stream instead of adding to it.
    pub starts_block: bool,
    /// `true` on the first core visit of a pass after the first. The stream resets to the
    /// prelude output and the block list resets to the prelude blocks before this visit.
    pub resets_to_prelude: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Inkling2Config {
    pub arch: String,
    pub model_name: Option<String>,
    /// Physical layer count (`block_count`).
    pub n_phys_layers: usize,
    pub context_length: usize,
    /// Rows in `token_embd` and `output` (padded past the tokenizer vocabulary).
    pub vocab_size: usize,
    /// Tokenizer vocabulary. Logits past this index are dropped.
    pub vocab_size_unpadded: usize,
    pub hidden_size: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    /// L2 clip threshold for Q and K head vectors.
    pub qk_clip: f32,
    /// L2 clip threshold for the relative-position query.
    pub rel_clip: f32,
    /// Relative-position feature width per head (`attention.relative_length`).
    pub rel_dim: usize,
    /// Distances `0..rel_extent` get a learned bias, larger distances get zero.
    pub rel_extent: usize,
    pub sliding_window: usize,
    /// Per physical layer, `true` = sliding window.
    pub layer_is_swa: Vec<bool>,
    /// Short-conv taps (`shortconv.l_cache`). The state keeps `conv_kernel - 1` past inputs.
    pub conv_kernel: usize,
    pub attn_res_block_size: usize,
    pub log_scale_floor: usize,
    pub log_scale_alpha: f32,
    pub n_experts: usize,
    pub n_experts_used: usize,
    /// Expert hidden width. `ffn_gate_up_exps` has `2 * expert_ff_dim` rows per expert.
    pub expert_ff_dim: usize,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    /// Multiplies the normalized router weights. `0.0` means absent.
    pub expert_weights_scale: f32,
    /// `0.0` means no soft cap.
    pub final_logit_softcap: f32,
    /// First looped physical layer. Equal to `loop_end` when the model has no loop.
    pub loop_start: usize,
    pub loop_end: usize,
    /// Number of passes over the loop core. `1` when the model has no loop.
    pub loop_count: usize,
    pub loop_gate_rank: usize,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
}

/// Router weights are normalized with this epsilon (`expert_weights_norm_eps` in llama.cpp).
pub const INKLING2_ROUTER_NORM_EPS: f32 = 1e-20;

impl Inkling2Config {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let arch = gguf
            .get_str("general.architecture")
            .ok_or_else(|| {
                CoreError::InvalidConfig("missing 'general.architecture' metadata".into())
            })?
            .to_string();
        if arch != "inkling2" && arch != "inkling2_loop" {
            return Err(CoreError::UnsupportedArchitecture(arch));
        }
        let p = arch.as_str();

        let n_phys_layers = req_usize(gguf, p, "block_count")?;
        let hidden_size = req_usize(gguf, p, "embedding_length")?;
        // The real GGUF stores both head counts as per-layer arrays. Every layer must agree.
        let n_heads = uniform_usize(gguf, p, "attention.head_count", n_phys_layers)?.ok_or_else(
            || CoreError::InvalidConfig(format!("missing key '{p}.attention.head_count'")),
        )?;
        let n_kv_heads =
            uniform_usize(gguf, p, "attention.head_count_kv", n_phys_layers)?.unwrap_or(n_heads);
        let head_dim = match opt_usize(gguf, p, "attention.key_length") {
            Some(v) => v,
            None => hidden_size / n_heads.max(1),
        };
        if let Some(v) = opt_usize(gguf, p, "attention.value_length") {
            if v != head_dim {
                return Err(CoreError::InvalidConfig(format!(
                    "inkling2 needs key_length == value_length, got {head_dim} and {v}"
                )));
            }
        }
        let context_length = req_usize(gguf, p, "context_length")?;
        let vocab_size = req_usize(gguf, p, "vocab_size")?;
        let vocab_size_unpadded = req_usize(gguf, p, "vocab_size_unpadded")?;

        let rms_norm_eps = req_f32(gguf, p, "attention.layer_norm_rms_epsilon")?;
        let qk_clip = req_f32(gguf, p, "attention.qk_clip")?;
        let rel_clip = req_f32(gguf, p, "attention.relative_clip")?;
        let rel_dim = req_usize(gguf, p, "attention.relative_length")?;
        let rel_extent = req_usize(gguf, p, "attention.relative_extent")?;
        let sliding_window = req_usize(gguf, p, "attention.sliding_window")?;
        let conv_kernel = req_usize(gguf, p, "shortconv.l_cache")?;
        let attn_res_block_size = req_usize(gguf, p, "attn_res.block_size")?;
        let log_scale_floor = req_usize(gguf, p, "attention.log_scale_floor")?;
        let log_scale_alpha = req_f32(gguf, p, "attention.log_scale_alpha")?;

        let pattern_key = format!("{p}.attention.sliding_window_pattern");
        let layer_is_swa = gguf
            .get_metadata(&pattern_key)
            .and_then(bool_vec)
            .ok_or_else(|| {
                CoreError::InvalidConfig(format!("missing or invalid bool array '{pattern_key}'"))
            })?;

        let n_experts = req_usize(gguf, p, "expert_count")?;
        let n_experts_used = req_usize(gguf, p, "expert_used_count")?;
        let ff_key = format!("{p}.expert_feed_forward_length");
        let expert_ff_dim = match gguf.get_metadata(&ff_key) {
            Some(v) => match v.as_usize() {
                Some(n) => n,
                None => {
                    let arr = v.as_usize_vec().ok_or_else(|| {
                        CoreError::InvalidConfig(format!("key '{ff_key}' must be an integer or integer array"))
                    })?;
                    let first = *arr.first().ok_or_else(|| {
                        CoreError::InvalidConfig(format!("key '{ff_key}' is an empty array"))
                    })?;
                    if arr.iter().take(n_phys_layers).any(|&n| n != first) {
                        return Err(CoreError::InvalidConfig(format!(
                            "key '{ff_key}' varies per layer, which this engine does not support"
                        )));
                    }
                    first
                }
            },
            None => {
                return Err(CoreError::InvalidConfig(format!("missing key '{ff_key}'")));
            }
        };
        let situ_beta = req_f32(gguf, p, "activation.situ_beta")?;
        let situ_linear_beta = req_f32(gguf, p, "activation.situ_linear_beta")?;
        let expert_weights_scale = opt_f32(gguf, p, "expert_weights_scale").unwrap_or(0.0);
        let final_logit_softcap = opt_f32(gguf, p, "final_logit_softcapping").unwrap_or(0.0);

        let (loop_start, loop_end, loop_count, loop_gate_rank) = if arch == "inkling2_loop" {
            if gguf
                .get_bool(&format!("{p}.loop.varying"))
                .unwrap_or(false)
            {
                return Err(CoreError::InvalidConfig(
                    "inkling2_loop with a varying pass count is not supported".into(),
                ));
            }
            (
                req_usize(gguf, p, "loop.start")?,
                req_usize(gguf, p, "loop.end")?,
                req_usize(gguf, p, "loop.count")?,
                req_usize(gguf, p, "loop.gate_rank")?,
            )
        } else {
            (n_phys_layers, n_phys_layers, 1, 0)
        };

        let cfg = Self {
            arch,
            model_name: gguf.get_str("general.name").map(str::to_string),
            n_phys_layers,
            context_length,
            vocab_size,
            vocab_size_unpadded,
            hidden_size,
            n_heads,
            n_kv_heads,
            head_dim,
            rms_norm_eps,
            qk_clip,
            rel_clip,
            rel_dim,
            rel_extent,
            sliding_window,
            layer_is_swa,
            conv_kernel,
            attn_res_block_size,
            log_scale_floor,
            log_scale_alpha,
            n_experts,
            n_experts_used,
            expert_ff_dim,
            situ_beta,
            situ_linear_beta,
            expert_weights_scale,
            final_logit_softcap,
            loop_start,
            loop_end,
            loop_count,
            loop_gate_rank,
            bos_token_id: gguf.get_u32("tokenizer.ggml.bos_token_id"),
            eos_token_id: gguf.get_u32("tokenizer.ggml.eos_token_id"),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        let bad = |msg: String| Err(CoreError::InvalidConfig(msg));
        if self.n_phys_layers == 0 || self.hidden_size == 0 || self.head_dim == 0 {
            return bad("inkling2: zero layer count, hidden size or head dim".into());
        }
        if self.n_kv_heads == 0 || !self.n_heads.is_multiple_of(self.n_kv_heads) {
            return bad(format!(
                "inkling2: head_count {} must be a multiple of head_count_kv {}",
                self.n_heads, self.n_kv_heads
            ));
        }
        if self.layer_is_swa.len() != self.n_phys_layers {
            return bad(format!(
                "inkling2: sliding_window_pattern has {} entries for {} layers",
                self.layer_is_swa.len(),
                self.n_phys_layers
            ));
        }
        if self.rel_dim == 0
            || self.rel_extent == 0
            || self.sliding_window == 0
            || self.attn_res_block_size == 0
            || self.log_scale_floor == 0
            || !(2..=64).contains(&self.conv_kernel)
        {
            return bad("inkling2: invalid relative, window, block or conv dimensions".into());
        }
        if self.vocab_size_unpadded == 0 || self.vocab_size_unpadded > self.vocab_size {
            return bad(format!(
                "inkling2: vocab_size_unpadded {} must be in 1..={}",
                self.vocab_size_unpadded, self.vocab_size
            ));
        }
        for v in [
            self.rms_norm_eps,
            self.qk_clip,
            self.rel_clip,
            self.situ_beta,
            self.situ_linear_beta,
        ] {
            if !v.is_finite() || v <= 0.0 {
                return bad("inkling2: eps, clip and SiTU parameters must be finite and positive".into());
            }
        }
        if !self.log_scale_alpha.is_finite() || self.log_scale_alpha < 0.0 {
            return bad("inkling2: invalid log_scale_alpha".into());
        }
        if self.n_experts_used == 0 || self.n_experts_used > self.n_experts || self.expert_ff_dim == 0
        {
            return bad("inkling2: invalid expert dimensions".into());
        }
        if self.has_loop() {
            let b = self.attn_res_block_size;
            if self.loop_count < 2
                || self.loop_gate_rank == 0
                || self.loop_start == 0
                || self.loop_start >= self.loop_end
                || self.loop_end > self.n_phys_layers
                || !self.loop_start.is_multiple_of(b)
                || !self.loop_end.is_multiple_of(b)
            {
                return bad(format!(
                    "inkling2_loop: invalid loop core [{}, {}) with block size {}, {} passes, gate rank {} for {} layers",
                    self.loop_start, self.loop_end, b, self.loop_count, self.loop_gate_rank, self.n_phys_layers
                ));
            }
        }
        Ok(())
    }

    pub fn has_loop(&self) -> bool {
        self.arch == "inkling2_loop"
    }

    /// Core layers per pass.
    pub fn loop_len(&self) -> usize {
        self.loop_end - self.loop_start
    }

    /// Cache slot count, which also equals the layer visit count per token.
    pub fn n_slots(&self) -> usize {
        self.n_phys_layers + (self.loop_count - 1) * self.loop_len()
    }

    pub fn n_visits(&self) -> usize {
        self.n_slots()
    }

    /// Physical layer behind a cache slot.
    pub fn layer_phys(&self, slot: usize) -> usize {
        if slot < self.n_phys_layers {
            slot
        } else {
            self.loop_start + (slot - self.n_phys_layers) % self.loop_len()
        }
    }

    /// Layer visits in execution order: prelude, each core pass, coda.
    pub fn visit_schedule(&self) -> Vec<Inkling2Visit> {
        let mut out = Vec::with_capacity(self.n_visits());
        let mut push = |slot: usize, phys: usize, pass: usize, cfg: &Self| {
            out.push(Inkling2Visit {
                visit: out.len(),
                slot,
                phys,
                pass,
                has_messages: pass > 0,
                is_swa: cfg.layer_is_swa[phys],
                starts_block: phys.is_multiple_of(cfg.attn_res_block_size),
                resets_to_prelude: pass > 0 && phys == cfg.loop_start,
            });
        };
        for il in 0..self.loop_start {
            push(il, il, 0, self);
        }
        for pass in 0..self.loop_count {
            for ip in self.loop_start..self.loop_end {
                let slot = if pass == 0 {
                    ip
                } else {
                    self.n_phys_layers + (pass - 1) * self.loop_len() + (ip - self.loop_start)
                };
                push(slot, ip, pass, self);
            }
        }
        for il in self.loop_end..self.n_phys_layers {
            push(il, il, 0, self);
        }
        out
    }

    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    /// Q heads per KV head.
    pub fn gqa_group(&self) -> usize {
        self.n_heads / self.n_kv_heads
    }

    /// Width of the relative-position projection (`attn_rel` rows).
    pub fn rel_proj_dim(&self) -> usize {
        self.rel_dim * self.n_heads
    }

    /// Past inputs each short conv keeps.
    pub fn conv_history(&self) -> usize {
        self.conv_kernel - 1
    }

    /// Conv state channel offsets inside one slot: K, V, attention output, FFN output.
    pub fn conv_offsets(&self) -> [usize; 4] {
        let kv = self.kv_dim();
        [0, kv, 2 * kv, 2 * kv + self.hidden_size]
    }

    /// Conv state channels per slot (`2 * kv_dim + 2 * hidden_size`).
    pub fn conv_channels(&self) -> usize {
        2 * self.kv_dim() + 2 * self.hidden_size
    }

    /// Width of the dynamic conv tap projection (`attn_{k,v}_conv_proj` rows) on full layers.
    pub fn conv_proj_dim(&self) -> usize {
        self.conv_kernel * self.n_kv_heads
    }

    /// Query columns in `attn_res_query` for a physical layer (absent on layer 0).
    pub fn attn_res_queries(&self, phys: usize) -> usize {
        if phys == 0 {
            0
        } else if self.layer_is_swa[phys] {
            1
        } else {
            3
        }
    }

    /// Log position scale for full-attention layers: `1 + alpha * ln(max(1, (pos + 1) / floor))`.
    /// llama.cpp evaluates this in f32 and multiplies by the reciprocal of the floor, so the
    /// reference does too.
    pub fn tau(&self, pos: usize) -> f32 {
        let n = (pos as f32 + 1.0) * (1.0f32 / self.log_scale_floor as f32);
        self.log_scale_alpha * n.max(1.0).ln() + 1.0
    }

    /// Distances covered by `attn_rel_bias` on a physical layer. llama.cpp sizes the table by
    /// the window on sliding layers and by `rel_extent` on full layers.
    pub fn layer_rel_extent(&self, phys: usize) -> usize {
        if self.layer_is_swa[phys] {
            self.sliding_window
        } else {
            self.rel_extent
        }
    }

    /// Output scale of a short conv: `1 / sqrt(taps + 1)` where dynamic taps double the count.
    pub fn conv_out_scale(&self, dynamic: bool) -> f32 {
        let taps = if dynamic { 2 } else { 1 } * self.conv_kernel + 1;
        1.0 / (taps as f32).sqrt()
    }

    /// Parameter and byte counts. "Active" counts what one decoded token reads: every dense
    /// tensor once per visit of its layer, `n_experts_used` experts per visit, one embedding
    /// row and the whole LM head.
    pub fn estimate_params(&self, gguf: &GgufFile) -> ParamStats {
        self.estimate_params_with_storage(gguf, |_| None)
    }

    /// Estimate active bytes using each tensor's runtime payload, excluding allocation padding.
    /// Return None to use the GGUF representation, or Some(0) for an unused tensor. Runtime
    /// expert scales are expanded to one value per row. Parameter counts and total file tensor
    /// bytes always refer to the source model.
    pub fn estimate_params_with_storage(
        &self,
        gguf: &GgufFile,
        mut stored_bytes: impl FnMut(&str) -> Option<usize>,
    ) -> ParamStats {
        let mut visits_per_layer = vec![0u64; self.n_phys_layers];
        let mut ctrl_visits_per_layer = vec![0u64; self.n_phys_layers];
        for v in self.visit_schedule() {
            visits_per_layer[v.phys] += 1;
            if v.has_messages {
                ctrl_visits_per_layer[v.phys] += 1;
            }
        }
        let mut total_params = 0u64;
        let mut active_params = 0u64;
        let mut active_bytes = 0u64;
        for t in gguf.tensors() {
            let n = t.n_elements() as u64;
            let storage = stored_bytes(&t.name);
            let bytes = storage.unwrap_or_else(|| gguf.tensor_data(t).len()) as u64;
            total_params += n;
            let name = t.name.as_str();
            let layer = name
                .strip_prefix("blk.")
                .and_then(|r| r.split('.').next())
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&l| l < self.n_phys_layers);
            match layer {
                Some(l) => {
                    let is_expert = name.contains("_exps.");
                    let is_loop = name.contains(".loop_");
                    let visits = if is_loop {
                        ctrl_visits_per_layer[l]
                    } else {
                        visits_per_layer[l]
                    };
                    let active = |x: u64, expanded: bool| {
                        if is_expert && (expanded || !name.ends_with(".scale")) {
                            x * self.n_experts_used as u64 / self.n_experts as u64
                        } else {
                            x
                        }
                    };
                    active_params += active(n, false) * visits;
                    active_bytes += active(bytes, storage.is_some()) * visits;
                }
                None => {
                    if name == "token_embd.weight" {
                        let rows = self.vocab_size.max(1) as u64;
                        active_params += n / rows;
                        active_bytes += bytes / rows;
                    } else {
                        active_params += n;
                        active_bytes += bytes;
                    }
                }
            }
        }
        ParamStats {
            total_params,
            active_params,
            total_tensor_bytes: gguf.total_tensor_bytes(),
            active_bytes_per_token: active_bytes as usize,
        }
    }
}

fn bool_vec(v: &GgufValue) -> Option<Vec<bool>> {
    if let Some(b) = v.as_bool_vec() {
        return Some(b);
    }
    match v.as_array()? {
        GgufArray::U8(a) => Some(a.iter().map(|&x| x != 0).collect()),
        GgufArray::I8(a) => Some(a.iter().map(|&x| x != 0).collect()),
        GgufArray::U32(a) => Some(a.iter().map(|&x| x != 0).collect()),
        GgufArray::I32(a) => Some(a.iter().map(|&x| x != 0).collect()),
        _ => None,
    }
}

/// Reads a key that is either one integer or a per-layer integer array with one value.
fn uniform_usize(
    gguf: &GgufFile,
    prefix: &str,
    suffix: &str,
    n_layers: usize,
) -> Result<Option<usize>> {
    let key = format!("{prefix}.{suffix}");
    let Some(v) = gguf.get_metadata(&key) else {
        return Ok(None);
    };
    if let Some(n) = v.as_usize() {
        return Ok(Some(n));
    }
    let arr = v.as_usize_vec().ok_or_else(|| {
        CoreError::InvalidConfig(format!("key '{key}' must be an integer or integer array"))
    })?;
    let first = *arr
        .first()
        .ok_or_else(|| CoreError::InvalidConfig(format!("key '{key}' is an empty array")))?;
    if arr.iter().take(n_layers).any(|&n| n != first) {
        return Err(CoreError::InvalidConfig(format!(
            "key '{key}' varies per layer, which this engine does not support"
        )));
    }
    Ok(Some(first))
}

fn req_usize(gguf: &GgufFile, prefix: &str, suffix: &str) -> Result<usize> {
    let key = format!("{prefix}.{suffix}");
    gguf.get_metadata(&key)
        .and_then(GgufValue::as_usize)
        .ok_or_else(|| CoreError::InvalidConfig(format!("missing or invalid integer key '{key}'")))
}

fn opt_usize(gguf: &GgufFile, prefix: &str, suffix: &str) -> Option<usize> {
    gguf.get_metadata(&format!("{prefix}.{suffix}"))
        .and_then(GgufValue::as_usize)
}

fn req_f32(gguf: &GgufFile, prefix: &str, suffix: &str) -> Result<f32> {
    let key = format!("{prefix}.{suffix}");
    gguf.get_f32(&key)
        .ok_or_else(|| CoreError::InvalidConfig(format!("missing or invalid float key '{key}'")))
}

fn opt_f32(gguf: &GgufFile, prefix: &str, suffix: &str) -> Option<f32> {
    gguf.get_f32(&format!("{prefix}.{suffix}"))
}
