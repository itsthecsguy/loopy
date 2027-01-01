//! Muse Glimmer (`muse-glimmer`) model configuration.
//!
//! A dense pre/post-norm transformer: every layer has gated GQA attention (the gate is a
//! projection of the attention input, applied to the attention output before `attn_output`)
//! and a SwiGLU FFN. Sliding-window layers use RoPE, global layers use no position encoding.
//! The checkpoints are trained with quantization in the loop: 4-bit weights in groups of 256 and
//! per-token int8 activations in front of every linear layer (`GlimmerActQuant`).

use loopy_gguf::{GgufArray, GgufFile, GgufValue};
use serde::{Deserialize, Serialize};

use crate::config::ParamStats;
use crate::error::{CoreError, Result};

/// `ggml_rms_norm` epsilon of the post-attention and post-FFN norms. llama.cpp hard-codes it
/// (`post_norm_eps` in `src/models/muse-glimmer.cpp`); it is not a GGUF key.
pub const GLIMMER_POST_NORM_EPS: f32 = 1e-8;

/// Smallest activation scale, `2^-24` (the smallest positive f16).
pub const GLIMMER_ACT_SCALE_MIN: f32 = 5.960_464_5e-8;

/// Largest int16 activation code. `32639 = 0x7F7F`, so both bytes of a code fit in int8 when the
/// low byte is read as signed: `a = 256 * hi + lo` with `hi, lo` in `-128..=127`.
pub const GLIMMER_ACT16_MAX: i32 = 32639;

/// How the input of each linear layer is quantized.
///
/// `Int8` is the scheme the INT4 checkpoint was trained with (`qat_quantization_spec.json`,
/// "INT4w / INT8a"): one symmetric scale per token, `scale = f16(max(amax / 127, 2^-24))`,
/// `q = rtne(x / scale)` clamped to `-127..=127`. `Int16` uses the same rule with
/// `amax / 32639` and an f32 scale. `None` keeps the activations in floating point.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GlimmerActQuant {
    None,
    Int8,
    Int16,
}

impl GlimmerActQuant {
    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" | "off" | "float" | "f32" | "0" => Some(Self::None),
            "int8" | "a8" | "8" => Some(Self::Int8),
            "int16" | "a16" | "16" => Some(Self::Int16),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Int8 => "int8",
            Self::Int16 => "int16",
        }
    }

    /// `LOOPY_GLIMMER_ACT` (`int8`, `int16` or `none`), else `default`.
    pub fn from_env_or(default: Self) -> Self {
        std::env::var("LOOPY_GLIMMER_ACT")
            .ok()
            .and_then(|v| Self::from_name(&v))
            .unwrap_or(default)
    }
}

/// Per-token int8 activation codes and their scale. Returns the scale as f32 (an exact f16).
pub fn glimmer_quantize_act_i8(x: &[f32], q: &mut [i8]) -> f32 {
    debug_assert_eq!(x.len(), q.len());
    let mut amax = 0.0f32;
    for &v in x {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    let raw = (amax / 127.0).max(GLIMMER_ACT_SCALE_MIN);
    let h = half::f16::from_f32(raw);
    let scale = if h.is_finite() { h.to_f32() } else { half::f16::MAX.to_f32() };
    for (o, &v) in q.iter_mut().zip(x) {
        *o = (v / scale).round_ties_even().clamp(-127.0, 127.0) as i8;
    }
    scale
}

/// Per-token int16 activation codes in `-32639..=32639` and their f32 scale.
pub fn glimmer_quantize_act_i16(x: &[f32], q: &mut [i16]) -> f32 {
    debug_assert_eq!(x.len(), q.len());
    let mut amax = 0.0f32;
    for &v in x {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    let lim = GLIMMER_ACT16_MAX as f32;
    let scale = (amax / lim).max(GLIMMER_ACT_SCALE_MIN);
    for (o, &v) in q.iter_mut().zip(x) {
        *o = (v / scale).round_ties_even().clamp(-lim, lim) as i16;
    }
    scale
}

/// Replaces `x` by its quantized-then-dequantized value (`code * scale`).
pub fn glimmer_fake_quant(x: &mut [f32], mode: GlimmerActQuant) {
    match mode {
        GlimmerActQuant::None => {}
        GlimmerActQuant::Int8 => {
            let mut q = vec![0i8; x.len()];
            let s = glimmer_quantize_act_i8(x, &mut q);
            for (v, &c) in x.iter_mut().zip(&q) {
                *v = c as f32 * s;
            }
        }
        GlimmerActQuant::Int16 => {
            let mut q = vec![0i16; x.len()];
            let s = glimmer_quantize_act_i16(x, &mut q);
            for (v, &c) in x.iter_mut().zip(&q) {
                *v = c as f32 * s;
            }
        }
    }
}

/// Optional Muse 4B V4-Loop-Pro (v5) looped-transformer metadata parsed from `loop_sidecar.safetensors`
/// or checkpoint config. All fields default cleanly for standard unlooped checkpoints (`looped_v5: None`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LoopedV5Config {
    /// First layer index of the recurrent core (inclusive, e.g. `6` for L6..L29).
    pub core_start: usize,
    /// End layer index of the recurrent core (exclusive, e.g. `30` for 24L core L6..L29).
    pub core_end: usize,
    /// Maximum recurrent core passes (`R=1..=max_loop_passes`, e.g. `3`).
    pub max_loop_passes: usize,
    /// Q8_0 LoRA rank for Verifier (`r=1`) and Critic (`r=2`) passes (e.g. `24` or `32`).
    pub lora_rank: usize,
    /// LoRA alpha scaling factor (`0.0` defaults to `lora_rank as f32` -> `scaling = 1.0`).
    #[serde(default)]
    pub lora_alpha: f32,
    /// Linear projections carrying recursive LoRAs (default: `q_proj, k_proj, v_proj, o_proj, down_proj`).
    #[serde(default = "default_v5_lora_targets")]
    pub lora_targets: Vec<String>,
    /// Cross-loop AttnRes depth-mixing weights enabled.
    #[serde(default)]
    pub has_attnres: bool,
    /// Diagonal + Rank-64 boundary residual adapter enabled.
    #[serde(default)]
    pub has_diag_r64: bool,
    /// Rank of the boundary low-rank projection (default `64`).
    #[serde(default = "default_v5_boundary_rank")]
    pub boundary_rank: usize,
    /// Whether `w_down` / `w_up` boundary projections are shared across passes `r=1,2`.
    #[serde(default)]
    pub share_boundary_proj: bool,
    /// Step-level PRM verification head enabled.
    #[serde(default)]
    pub has_prm_head: bool,
    /// Hidden width of the PRM MLP (`128` for MLP_128, `0` for linear head).
    #[serde(default = "default_v5_prm_hidden")]
    pub prm_hidden_dim: usize,
    /// Ouroboros Gate0/Gate1 early-exit router enabled.
    #[serde(default)]
    pub has_ouro_gate: bool,
    /// Tier-0 KV-only Express Lane enabled (bypassing MLP & Q/O on `kv_express_layers`).
    #[serde(default)]
    pub kv_express_enabled: bool,
    /// End layer index (exclusive) of Core-A where Ouro Gate0 runs (e.g. `14` -> after L13).
    /// `0` derives from `kv_express_layers` or `core_start + (core_end - core_start) / 3`.
    #[serde(default)]
    pub core_a_end: usize,
    /// Core-B layer indices that execute KV-Only Express in Tier-0 (e.g. `14..30`).
    #[serde(default)]
    pub kv_express_layers: Vec<usize>,
    /// Loop topology preset (`"core_24x2"`, `"late_12x3"`, `"stacked_2x12"`).
    #[serde(default = "default_v5_topology")]
    pub core_topology: String,
    /// Residual mixing mode (`"attnres"`, `"block_attnres"`, `"mhc_2lane"`).
    #[serde(default = "default_v5_residual_mode")]
    pub residual_mode: String,
    /// Stride for `"block_attnres"` intra-core mixing.
    #[serde(default = "default_v5_block_stride")]
    pub block_attnres_stride: usize,
    /// Whether A4 zero-byte `<|pause|>` vocab slots are enabled.
    #[serde(default)]
    pub use_pause_tokens: bool,
    /// Vocab IDs of `<|pause|>` tokens (e.g. `[151669, 151670, 151671, 151672]`).
    #[serde(default)]
    pub pause_token_ids: Vec<u32>,
}

fn default_v5_lora_targets() -> Vec<String> {
    ["q_proj", "k_proj", "v_proj", "o_proj", "down_proj"]
        .into_iter()
        .map(String::from)
        .collect()
}

const fn default_v5_boundary_rank() -> usize {
    64
}

const fn default_v5_prm_hidden() -> usize {
    128
}

fn default_v5_topology() -> String {
    "core_24x2".to_string()
}

fn default_v5_residual_mode() -> String {
    "attnres".to_string()
}

const fn default_v5_block_stride() -> usize {
    4
}

impl Default for LoopedV5Config {
    fn default() -> Self {
        Self {
            core_start: 6,
            core_end: 30,
            max_loop_passes: 3,
            lora_rank: 24,
            lora_alpha: 24.0,
            lora_targets: default_v5_lora_targets(),
            has_attnres: true,
            has_diag_r64: true,
            boundary_rank: 64,
            share_boundary_proj: false,
            has_prm_head: true,
            prm_hidden_dim: 128,
            has_ouro_gate: true,
            kv_express_enabled: true,
            core_a_end: 14,
            kv_express_layers: (14..30).collect(),
            core_topology: default_v5_topology(),
            residual_mode: default_v5_residual_mode(),
            block_attnres_stride: 4,
            use_pause_tokens: false,
            pause_token_ids: Vec::new(),
        }
    }
}

impl LoopedV5Config {
    /// Parses `LoopArchConfig.to_dict()` JSON stored in `loop_sidecar.safetensors`
    /// `__metadata__.config_json`, matching `scripts/muse_distill/loop_arch.py` partition rules.
    pub fn from_loop_arch_json(json_str: &str) -> Result<Self> {
        #[derive(Deserialize)]
        struct RawLoopArch {
            #[serde(default = "default_raw_n_layers")]
            n_layers: usize,
            #[serde(default = "default_v5_topology")]
            topology: String,
            #[serde(default = "default_v5_residual_mode")]
            residual_mode: String,
            #[serde(default = "default_raw_preset")]
            lora_preset: String,
            #[serde(default)]
            use_pause_tokens: bool,
            #[serde(default)]
            pause_token_ids: Vec<u32>,
            #[serde(default = "default_raw_max_loops")]
            max_loops: usize,
            #[serde(default = "default_v5_boundary_rank")]
            boundary_rank: usize,
            #[serde(default)]
            share_boundary_proj: bool,
            #[serde(default = "default_v5_prm_hidden")]
            prm_hidden_dim: usize,
            #[serde(default = "default_v5_block_stride")]
            block_attnres_stride: usize,
            #[serde(default)]
            lora_rank_override: usize,
            #[serde(default)]
            lora_alpha_override: f32,
        }
        const fn default_raw_n_layers() -> usize {
            36
        }
        fn default_raw_preset() -> String {
            "r24_qkvod".to_string()
        }
        const fn default_raw_max_loops() -> usize {
            3
        }

        let raw: RawLoopArch = serde_json::from_str(json_str).map_err(|e| {
            CoreError::InvalidConfig(format!("invalid loop_sidecar config_json: {e}"))
        })?;
        let (preset_rank, targets): (usize, Vec<String>) = match raw.lora_preset.as_str() {
            "r24_qkvod" => (24, default_v5_lora_targets()),
            "r32_qkvod" => (32, default_v5_lora_targets()),
            "r24_all7" => (
                24,
                [
                    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                ]
                .into_iter()
                .map(String::from)
                .collect(),
            ),
            other => {
                return Err(CoreError::InvalidConfig(format!(
                    "unsupported loop_sidecar lora_preset '{other}'"
                )));
            }
        };
        let lora_rank = if raw.lora_rank_override > 0 {
            raw.lora_rank_override
        } else {
            preset_rank
        };
        let lora_alpha = if raw.lora_alpha_override > 0.0 {
            raw.lora_alpha_override
        } else {
            lora_rank as f32
        };

        // Exact layer partition rules matching `LoopArchConfig.layer_partitions()` in loop_arch.py.
        let n = raw.n_layers;
        let (core_start, core_end, core_a_end) = if n == 36 {
            match raw.topology.as_str() {
                "core_24x2" | "stacked_2x12" => (6, 30, 14),
                "late_12x3" => (18, 30, 22),
                other => {
                    return Err(CoreError::InvalidConfig(format!(
                        "unsupported loop_sidecar topology '{other}'"
                    )));
                }
            }
        } else {
            if n < 4 {
                return Err(CoreError::InvalidConfig(format!(
                    "loop_sidecar requires n_layers >= 4, got {n}"
                )));
            }
            let mut p_len = if raw.topology == "late_12x3" {
                (n / 2).max(1)
            } else {
                (n / 6).max(1)
            };
            let mut coda_len = (n / 6).max(1);
            if n.saturating_sub(p_len + coda_len) < 2 {
                p_len = 1;
                coda_len = 1;
            }
            let c_start = p_len;
            let c_end = n - coda_len;
            let split = ((c_end - c_start) / 3).max(1);
            (c_start, c_end, c_start + split)
        };
        let kv_express_layers: Vec<usize> = (core_a_end..core_end).collect();

        Ok(Self {
            core_start,
            core_end,
            max_loop_passes: raw.max_loops.clamp(1, 4),
            lora_rank,
            lora_alpha,
            lora_targets: targets,
            has_attnres: true,
            has_diag_r64: true,
            boundary_rank: raw.boundary_rank,
            share_boundary_proj: raw.share_boundary_proj,
            has_prm_head: true,
            prm_hidden_dim: raw.prm_hidden_dim,
            has_ouro_gate: true,
            kv_express_enabled: !kv_express_layers.is_empty(),
            core_a_end,
            kv_express_layers,
            core_topology: raw.topology,
            residual_mode: raw.residual_mode,
            block_attnres_stride: raw.block_attnres_stride.max(1),
            use_pause_tokens: raw.use_pause_tokens,
            pause_token_ids: raw.pause_token_ids,
        })
    }

    pub fn effective_lora_alpha(&self) -> f32 {
        if self.lora_alpha > 0.0 {
            self.lora_alpha
        } else {
            self.lora_rank as f32
        }
    }

    pub fn lora_scaling(&self) -> f32 {
        self.effective_lora_alpha() / (self.lora_rank.max(1) as f32)
    }

    pub fn effective_core_a_end(&self) -> usize {
        if self.core_a_end > self.core_start && self.core_a_end <= self.core_end {
            self.core_a_end
        } else if let Some(&first_b) = self.kv_express_layers.first() {
            first_b.clamp(self.core_start, self.core_end)
        } else {
            let split = ((self.core_end.saturating_sub(self.core_start)) / 3).max(1);
            (self.core_start + split).min(self.core_end)
        }
    }

    pub fn effective_kv_express_layers(&self) -> Vec<usize> {
        if !self.kv_express_layers.is_empty() {
            self.kv_express_layers.clone()
        } else {
            (self.effective_core_a_end()..self.core_end).collect()
        }
    }

    pub fn has_lora_target(&self, name: &str) -> bool {
        self.lora_targets.iter().any(|t| t == name)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GlimmerConfig {
    pub arch: String,
    pub model_name: Option<String>,
    pub n_layers: usize,
    pub context_length: usize,
    pub vocab_size: usize,
    pub hidden_size: usize,
    /// SwiGLU width (`feed_forward_length`).
    pub ff_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    /// Epsilon of the embedding, pre-attention, pre-FFN, QK and final norms.
    pub rms_norm_eps: f32,
    /// Epsilon of the post-attention and post-FFN norms.
    pub post_norm_eps: f32,
    pub sliding_window: usize,
    /// Per layer, `true` = sliding window with RoPE, `false` = global attention without
    /// position encoding.
    pub layer_is_swa: Vec<bool>,
    /// RoPE base of the sliding-window layers.
    pub rope_theta: f32,
    /// Rotated dimensions per head (`rope.dimension_count`, the head dim when absent).
    pub rope_dim: usize,
    /// `0.0` means no soft cap.
    pub final_logit_softcap: f32,
    /// Multiplies the LM head output before the soft cap (`logit_scale`).
    pub logit_scale: f32,
    /// Apply weightless RMSNorm to token embeddings (`true` for `muse-glimmer`, `false` for `qwen3`).
    #[serde(default = "default_true")]
    pub has_embd_norm: bool,
    /// Per-layer attention output gate `attn * sigmoid(attn_gate(h))` (`true` for `muse-glimmer`, `false` for `qwen3`).
    #[serde(default = "default_true")]
    pub has_attn_gate: bool,
    /// Post-attention and post-FFN RMSNorms before residual add (`true` for `muse-glimmer`, `false` for `qwen3`).
    #[serde(default = "default_true")]
    pub has_post_norms: bool,
    /// Split-half NeoX RoPE (`true` for `qwen3`) vs interleaved RoPE (`false` for `muse-glimmer`).
    #[serde(default)]
    pub rope_neox: bool,
    /// Apply RoPE on global layers as well as SWA layers (`true` for `qwen3`, `false` for `muse-glimmer` NoPE globals).
    #[serde(default)]
    pub rope_on_global: bool,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub eot_token_id: Option<u32>,
    pub add_bos: bool,
    /// Optional Muse v5 looped-transformer configuration (absent for unlooped checkpoints).
    #[serde(default)]
    pub looped_v5: Option<LoopedV5Config>,
}

const fn default_true() -> bool {
    true
}

impl GlimmerConfig {
    pub const ARCH: &'static str = "muse-glimmer";
    pub const QWEN3_ARCH: &'static str = "qwen3";

    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let arch = gguf
            .get_str("general.architecture")
            .ok_or_else(|| {
                CoreError::InvalidConfig("missing 'general.architecture' metadata".into())
            })?
            .to_string();
        let is_qwen3 = match arch.as_str() {
            Self::ARCH => false,
            Self::QWEN3_ARCH => true,
            _ => return Err(CoreError::UnsupportedArchitecture(arch)),
        };
        let p = arch.as_str();

        let n_layers = req_usize(gguf, p, "block_count")?;
        let hidden_size = req_usize(gguf, p, "embedding_length")?;
        let ff_dim = req_usize(gguf, p, "feed_forward_length")?;
        let n_heads = req_usize(gguf, p, "attention.head_count")?;
        let n_kv_heads = opt_usize(gguf, p, "attention.head_count_kv").unwrap_or(n_heads);
        let head_dim = match opt_usize(gguf, p, "attention.key_length") {
            Some(v) => v,
            None => hidden_size / n_heads.max(1),
        };
        if let Some(v) = opt_usize(gguf, p, "attention.value_length") {
            if v != head_dim {
                return Err(CoreError::InvalidConfig(format!(
                    "{p} needs key_length == value_length, got {head_dim} and {v}"
                )));
            }
        }
        let context_length = if is_qwen3 {
            opt_usize(gguf, p, "context_length").unwrap_or(40_960)
        } else {
            req_usize(gguf, p, "context_length")?
        };
        let vocab_size = match opt_usize(gguf, p, "vocab_size") {
            Some(v) => v,
            None => {
                let info = gguf.require_tensor("token_embd.weight")?;
                info.dims[1] as usize
            }
        };
        let rms_norm_eps = if is_qwen3 {
            opt_f32(gguf, p, "attention.layer_norm_rms_epsilon").unwrap_or(1e-6)
        } else {
            req_f32(gguf, p, "attention.layer_norm_rms_epsilon")?
        };
        let sliding_window = if is_qwen3 {
            opt_usize(gguf, p, "attention.sliding_window").unwrap_or(0)
        } else {
            req_usize(gguf, p, "attention.sliding_window")?
        };
        let pattern_key = format!("{p}.attention.sliding_window_pattern");
        let layer_is_swa = match gguf.get_metadata(&pattern_key) {
            Some(v) => bool_vec(v).ok_or_else(|| {
                CoreError::InvalidConfig(format!("invalid bool array '{pattern_key}'"))
            })?,
            None if is_qwen3 => vec![false; n_layers],
            // llama.cpp's default for muse-glimmer: every fourth layer is global.
            None => (0..n_layers).map(|il| il % 4 != 3).collect(),
        };
        let default_rope_base = if is_qwen3 { 1_000_000.0 } else { 10_000.0 };
        let rope_base = opt_f32(gguf, p, "rope.freq_base").unwrap_or(default_rope_base);
        let rope_theta = if is_qwen3 {
            rope_base
        } else {
            opt_f32(gguf, p, "rope.freq_base_swa").unwrap_or(rope_base)
        };
        let rope_dim = opt_usize(gguf, p, "rope.dimension_count").unwrap_or(head_dim);
        let final_logit_softcap = opt_f32(gguf, p, "final_logit_softcapping").unwrap_or(0.0);
        let logit_scale = if is_qwen3 {
            opt_f32(gguf, p, "logit_scale").unwrap_or(1.0)
        } else {
            req_f32(gguf, p, "logit_scale")?
        };

        let cfg = Self {
            arch,
            model_name: gguf.get_str("general.name").map(str::to_string),
            n_layers,
            context_length,
            vocab_size,
            hidden_size,
            ff_dim,
            n_heads,
            n_kv_heads,
            head_dim,
            rms_norm_eps,
            post_norm_eps: GLIMMER_POST_NORM_EPS,
            sliding_window,
            layer_is_swa,
            rope_theta,
            rope_dim,
            final_logit_softcap,
            logit_scale,
            has_embd_norm: !is_qwen3,
            has_attn_gate: !is_qwen3,
            has_post_norms: !is_qwen3,
            rope_neox: is_qwen3,
            rope_on_global: is_qwen3,
            bos_token_id: gguf.get_u32("tokenizer.ggml.bos_token_id"),
            eos_token_id: gguf.get_u32("tokenizer.ggml.eos_token_id"),
            eot_token_id: gguf.get_u32("tokenizer.ggml.eot_token_id"),
            add_bos: gguf.get_bool("tokenizer.ggml.add_bos_token").unwrap_or(false),
            looped_v5: None,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn is_looped_v5(&self) -> bool {
        self.looped_v5.is_some()
    }

    pub fn is_qwen3(&self) -> bool {
        self.arch == Self::QWEN3_ARCH
    }

    /// Whether layer `il` rotates Q and K with RoPE.
    pub fn layer_has_rope(&self, il: usize) -> bool {
        self.rope_on_global || self.layer_is_swa[il]
    }

    /// Sliding window length, or `None` when every layer is global (e.g. `qwen3`).
    pub fn swa_window(&self) -> Option<usize> {
        (self.sliding_window > 0 && self.n_swa_layers() > 0).then_some(self.sliding_window)
    }

    /// Final logit soft-cap value, or `None` when disabled (`0.0`).
    pub fn final_logit_softcap_opt(&self) -> Option<f32> {
        (self.final_logit_softcap > 0.0).then_some(self.final_logit_softcap)
    }

    pub fn validate(&self) -> Result<()> {
        let bad = |msg: String| Err(CoreError::InvalidConfig(msg));
        if self.n_layers == 0 || self.hidden_size == 0 || self.head_dim == 0 || self.ff_dim == 0 {
            return bad("muse-glimmer: zero layer count, hidden size, head dim or FFN width".into());
        }
        if self.vocab_size == 0 {
            return bad("muse-glimmer: zero vocabulary".into());
        }
        if self.n_kv_heads == 0 || !self.n_heads.is_multiple_of(self.n_kv_heads) {
            return bad(format!(
                "muse-glimmer: head_count {} must be a multiple of head_count_kv {}",
                self.n_heads, self.n_kv_heads
            ));
        }
        if self.layer_is_swa.len() < self.n_layers {
            return bad(format!(
                "muse-glimmer: sliding_window_pattern has {} entries for {} layers",
                self.layer_is_swa.len(),
                self.n_layers
            ));
        }
        if self.n_swa_layers() > 0 && self.sliding_window == 0 {
            return bad("muse-glimmer: zero sliding window".into());
        }
        if self.rope_dim == 0 || self.rope_dim > self.head_dim || !self.rope_dim.is_multiple_of(2) {
            return bad(format!(
                "muse-glimmer: rope dimension count {} must be even and at most the head dim {}",
                self.rope_dim, self.head_dim
            ));
        }
        for v in [self.rms_norm_eps, self.post_norm_eps, self.rope_theta, self.logit_scale] {
            if !v.is_finite() || v <= 0.0 {
                return bad("muse-glimmer: eps, rope base and logit scale must be finite and positive".into());
            }
        }
        if !self.final_logit_softcap.is_finite() || self.final_logit_softcap < 0.0 {
            return bad("muse-glimmer: invalid final_logit_softcapping".into());
        }
        Ok(())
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

    pub fn n_swa_layers(&self) -> usize {
        self.layer_is_swa[..self.n_layers].iter().filter(|&&b| b).count()
    }

    /// First visible key position for a query at `pos` on layer `il`. llama.cpp masks a key at
    /// distance `>= sliding_window` on sliding layers (`LLAMA_SWA_TYPE_STANDARD`).
    pub fn first_visible(&self, il: usize, pos: usize) -> usize {
        if self.layer_is_swa[il] {
            (pos + 1).saturating_sub(self.sliding_window)
        } else {
            0
        }
    }

    /// Parameter and byte counts. "Active" is what one decoded token reads: every layer tensor,
    /// one embedding row and the whole LM head.
    pub fn estimate_params(&self, gguf: &GgufFile) -> ParamStats {
        let mut total_params = 0u64;
        let mut active_params = 0u64;
        let mut active_bytes = 0u64;
        let tied_output = gguf.tensor("output.weight").is_none();
        for t in gguf.tensors() {
            let n = t.n_elements() as u64;
            let bytes = gguf.tensor_data(t).len() as u64;
            total_params += n;
            if t.name == "token_embd.weight" && !tied_output {
                let rows = self.vocab_size.max(1) as u64;
                active_params += n / rows;
                active_bytes += bytes / rows;
            } else {
                active_params += n;
                active_bytes += bytes;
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
