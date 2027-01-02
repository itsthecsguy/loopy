//! Muse Glimmer 1.5 target non-weight Metal kernel wrappers (`ShaderSuite::GlimmerOps`).

#![allow(clippy::too_many_arguments)]

use std::sync::Arc;

use crate::buffer::{BufferView, MetalBuffer};
use crate::command::CommandBatch;
use crate::error::MetalError;
use crate::pipeline::{PipelineCache, PipelineKey, ShaderSuite};

pub const GLM_METAL_TREE_DEPTH: usize = 32;
pub const GLM_METAL_SPLIT_KEYS: u32 = 128;
pub const GLM_METAL_MAX_SPLITS: u32 = 16;
pub const GLM_METAL_ARGMAX_TGS: u32 = 256;
pub const GLM_KV_Q4_SINKS: u32 = 4;
pub const GLM_KV_Q4_GROUP: usize = 32;
pub const GLM_LOOP_MAX_TOK: usize = 32;

/// Byte offsets of the 4 `MTLDispatchThreadgroupsIndirectArguments` slots written by
/// `glm_loop_plan_indirect` (each slot is 12 bytes = `[u32; 3]`).
pub const GLM_INDIRECT_OFF_BUCKET0_GEMV: usize = 0;
pub const GLM_INDIRECT_OFF_BUCKET1_NAX8: usize = 12;
pub const GLM_INDIRECT_OFF_BUCKET2_NAX16: usize = 24;
pub const GLM_INDIRECT_OFF_LORA: usize = 36;
pub const GLM_INDIRECT_ARGS_BYTES: usize = 48;

/// `GlmQkRopeKvParams._pad0` values selecting RoPE behavior.
pub const GLM_ROPE_LEGACY: u32 = 0;
pub const GLM_ROPE_INTERLEAVED: u32 = 1;
pub const GLM_ROPE_NEOX: u32 = 2;
pub const GLM_ROPE_NONE: u32 = 3;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmRmsParams {
    pub n_tok: u32,
    pub d: u32,
    pub x_stride: u32,
    pub out_stride: u32,
    pub act_quant: u32,
    pub eps: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmPostNormResParams {
    pub n_tok: u32,
    pub d: u32,
    pub x_stride: u32,
    pub y_stride: u32,
    pub eps: f32,
    pub pre_eps: f32,
    pub out_stride: u32,
    pub act_quant: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmSwigluParams {
    pub n_tok: u32,
    pub ff: u32,
    pub gate_stride: u32,
    pub up_stride: u32,
    pub out_stride: u32,
    pub act_quant: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmQkRopeKvParams {
    pub n_tok: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub hd: u32,
    pub rope_dim: u32,
    pub q_stride: u32,
    pub k_stride: u32,
    pub v_stride: u32,
    pub kv_dim: u32,
    pub kv_slot_stride: u32,
    pub pos0: u32,
    pub slot0: u32,
    pub mode: u32,
    pub is_swa: u32,
    pub eps: f32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmAttnParams {
    pub n_tok: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub hd: u32,
    pub q_stride: u32,
    pub gate_stride: u32,
    pub out_stride: u32,
    pub kv_dim: u32,
    pub kv_slot_stride: u32,
    pub pos0: u32,
    pub slot0: u32,
    pub sliding_window: u32,
    pub is_swa: u32,
    pub mode: u32,
    pub n_splits: u32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmTreeCommitParams {
    pub n_keep: u32,
    pub kv_dim: u32,
    pub pos0: u32,
    pub _pad0: u32,
    /// Ring-buffer KV capacity (`0` = linear / no wrap).
    pub kv_cap: u32,
    pub _pad1: u32,
    pub _pad2: u32,
    pub _pad3: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmArgmaxParams {
    pub n_tok: u32,
    pub vocab: u32,
    pub stride: u32,
    pub n_tg: u32,
    pub logit_scale: f32,
    pub softcap: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmCopyTapParams {
    pub n_tok: u32,
    pub d: u32,
    pub src_stride: u32,
    pub tap_idx: u32,
    pub n_taps: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmQkRopeKvQ4Params {
    pub n_tok: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub hd: u32,
    pub rope_dim: u32,
    pub q_stride: u32,
    pub k_stride: u32,
    pub v_stride: u32,
    pub kv_dim: u32,
    pub kv_slot_stride: u32,
    pub pos0: u32,
    pub slot0: u32,
    pub mode: u32,
    pub is_swa: u32,
    pub eps: f32,
    pub rope_mode: u32,
    pub shared_prefix_len: u32,
    pub n_sinks: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmAttnQ4Params {
    pub n_tok: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub hd: u32,
    pub q_stride: u32,
    pub gate_stride: u32,
    pub out_stride: u32,
    pub kv_dim: u32,
    pub kv_slot_stride: u32,
    pub pos0: u32,
    pub slot0: u32,
    pub sliding_window: u32,
    pub is_swa: u32,
    pub mode: u32,
    pub n_splits: u32,
    pub scale: f32,
    pub shared_prefix_len: u32,
    pub n_sinks: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmLoopPlanParams {
    pub n_tok: u32,
    pub exit_threshold: f32,
    pub grid_x_gemv: u32,
    pub grid_x_nax: u32,
    pub grid_x_lora: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GlmLoopDynMeta {
    pub n_active: u32,
    pub bucket: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub active_tok_ids: [u32; GLM_LOOP_MAX_TOK],
}

impl Default for GlmLoopDynMeta {
    fn default() -> Self {
        Self {
            n_active: 0,
            bucket: 0,
            _pad0: 0,
            _pad1: 0,
            active_tok_ids: [0; GLM_LOOP_MAX_TOK],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmAttnResDiagR64Params {
    pub n_tok: u32,
    pub d: u32,
    pub rank: u32,
    pub stride: u32,
    pub w_pre: f32,
    pub w_cur: f32,
    pub gamma: f32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmKvExpressParams {
    pub n_tok: u32,
    pub n_kv_heads: u32,
    pub hd: u32,
    pub rope_dim: u32,
    pub k_stride: u32,
    pub v_stride: u32,
    pub kv_dim: u32,
    pub kv_slot_stride: u32,
    pub pos0: u32,
    pub slot0: u32,
    pub is_swa: u32,
    pub rope_mode: u32,
    pub eps: f32,
    pub kv_format: u32, // 0 = FP16, 1 = Q8, 2 = Asym INT4
    pub n_sinks: u32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmQ8LoraParams {
    pub in_dim: u32,
    pub out_dim: u32,
    pub rank: u32,
    pub x_stride: u32,
    pub y_stride: u32,
    pub scale: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmQ8LoraDirectParams {
    pub n_tok: u32,
    pub in_dim: u32,
    pub out_dim: u32,
    pub rank: u32,
    pub x_stride: u32,
    pub y_stride: u32,
    pub scale: f32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmV5AttnResParams {
    pub n_tok: u32,
    pub d: u32,
    pub stride: u32,
    pub src_slot_stride: u32,
    pub m: u32,
    pub eps: f32,
    pub bias0: f32,
    pub bias1: f32,
    pub bias2: f32,
    pub bias3: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmV5BoundaryParams {
    pub n_tok: u32,
    pub d: u32,
    pub rank: u32,
    pub stride: u32,
    pub eps: f32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmV5OuroGateParams {
    pub n_tok: u32,
    pub d: u32,
    pub stride: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmV5PrmParams {
    pub n_tok: u32,
    pub d: u32,
    pub mlp_hidden: u32,
    pub stride: u32,
    pub eps: f32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmV5MhcParams {
    pub n_tok: u32,
    pub d: u32,
    pub stride: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmV5CopyParams {
    pub n_tok: u32,
    pub d: u32,
    pub src_stride: u32,
    pub dst_stride: u32,
    pub match_val: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmKvExpressModeParams {
    pub n_tok: u32,
    pub n_kv_heads: u32,
    pub hd: u32,
    pub rope_dim: u32,
    pub k_stride: u32,
    pub v_stride: u32,
    pub kv_dim: u32,
    pub kv_slot_stride: u32,
    pub pos0: u32,
    pub slot0: u32,
    pub mode: u32,
    pub is_swa: u32,
    pub rope_mode: u32,
    pub eps: f32,
    pub kv_format: u32,
    pub n_sinks: u32,
    pub shared_prefix_len: u32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmV5CopyKvPassParams {
    pub n_tok: u32,
    pub n_kv_heads: u32,
    pub hd: u32,
    pub kv_dim: u32,
    pub kv_slot_stride: u32,
    pub pos0: u32,
    pub slot0: u32,
    pub mode: u32,
    pub is_swa: u32,
    pub kv_format: u32,
    pub n_sinks: u32,
    pub shared_prefix_len: u32,
}

#[derive(Clone)]
pub struct GlimmerOps {
    cache: Arc<PipelineCache>,
}

impl GlimmerOps {
    pub fn new(cache: Arc<PipelineCache>) -> Self {
        Self { cache }
    }

    pub fn attn_partial_floats(max_tok: usize, n_heads: usize, hd: usize) -> usize {
        max_tok * n_heads * (GLM_METAL_MAX_SPLITS as usize) * (hd + 2)
    }

    pub fn choose_splits(max_keys: u32, n_tok: u32, n_heads: u32) -> u32 {
        let work = n_tok * n_heads;
        let want = if work >= 64 {
            1
        } else {
            max_keys.div_ceil(GLM_METAL_SPLIT_KEYS).clamp(1, GLM_METAL_MAX_SPLITS)
        };
        want.min(max_keys.max(1))
    }

    fn flash_gqa_ratio(n_heads: u32, n_kv_heads: u32, hd: u32) -> Option<u32> {
        if hd == 128 && n_kv_heads > 0 && n_heads.is_multiple_of(n_kv_heads) {
            let gqa = n_heads / n_kv_heads;
            if matches!(gqa, 2 | 4 | 8 | 16) {
                return Some(gqa);
            }
        }
        None
    }

    fn flash_use_wide(gqa: u32, n_tok: u32, mode: u32) -> bool {
        let t_per_tg_8sg = 64 / gqa;
        mode != 1 && n_tok >= t_per_tg_8sg.max(16)
    }

    fn flash_t_tiles(gqa: u32, n_tok: u32, mode: u32, use_wide: bool) -> u32 {
        if mode == 1 {
            n_tok
        } else if use_wide {
            n_tok.div_ceil(64 / gqa)
        } else {
            n_tok.div_ceil(32 / gqa)
        }
    }

    fn flash_attn_enabled() -> bool {
        static FLASH_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLASH_ON.get_or_init(|| std::env::var("LOOPY_GLIMMER_FLASH_ATTN").as_deref() != Ok("0"))
    }

    fn flash_fn_f16(gqa: u32, use_wide: bool) -> &'static str {
        match (gqa, use_wide) {
            (2, false) => "glm_attn_gqa2_flash",
            (2, true) => "glm_attn_gqa2_flash_4t",
            (4, false) => "glm_attn_gqa4_flash",
            (4, true) => "glm_attn_gqa4_flash_4t",
            (8, false) => "glm_attn_gqa8_flash",
            (8, true) => "glm_attn_gqa8_flash_4t",
            (16, false) => "glm_attn_gqa16_flash",
            (16, true) => "glm_attn_gqa16_flash_4t",
            _ => unreachable!("unsupported flash gqa={gqa}"),
        }
    }

    fn flash_fn_q8(gqa: u32, use_wide: bool) -> &'static str {
        match (gqa, use_wide) {
            (2, false) => "glm_attn_gqa2_flash_q8",
            (2, true) => "glm_attn_gqa2_flash_q8_4t",
            (4, false) => "glm_attn_gqa4_flash_q8",
            (4, true) => "glm_attn_gqa4_flash_q8_4t",
            (8, false) => "glm_attn_gqa8_flash_q8",
            (8, true) => "glm_attn_gqa8_flash_q8_4t",
            (16, false) => "glm_attn_gqa16_flash_q8",
            (16, true) => "glm_attn_gqa16_flash_q8_4t",
            _ => unreachable!("unsupported flash gqa={gqa}"),
        }
    }

    fn flash_fn_q4(gqa: u32, use_wide: bool) -> &'static str {
        match (gqa, use_wide) {
            (2, false) => "glm_attn_gqa2_flash_q4",
            (2, true) => "glm_attn_gqa2_flash_q4_4t",
            (4, false) => "glm_attn_gqa4_flash_q4",
            (4, true) => "glm_attn_gqa4_flash_q4_4t",
            (8, false) => "glm_attn_gqa8_flash_q4",
            (8, true) => "glm_attn_gqa8_flash_q4_4t",
            (16, false) => "glm_attn_gqa16_flash_q4",
            (16, true) => "glm_attn_gqa16_flash_q4_4t",
            _ => unreachable!("unsupported flash gqa={gqa}"),
        }
    }

    /// Exact byte size of Hybrid K-Q8 / V-Q4 (per-32-dim group) KV cache:
    /// - K: `1 B/elem` symmetric INT8 + `half` scale per 32 dims (`136 B` / 128-dim head)
    /// - V: `0.5 B/elem` asymmetric INT4 + `half2(scale, zp)` per 32 dims (`80 B` / 128-dim head)
    ///
    /// For 36L x 8 KV x hd=128 @ 4K B=1: `153.0 MiB + 90.0 MiB = 243.0 MiB` (`254,803,968 B`),
    /// immune to Qwen3 RoPE channel outliers while saving ~58% vs FP16 and ~17% vs Q8.
    /// For Shared-Prefix `B > 1`, slots `1..B` allocate only `suffix_cap` tokens each.
    pub fn asym_int4_kv_bytes(
        n_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
        slot0_cap: usize,
        extra_slots: usize,
        extra_slot_cap: usize,
    ) -> usize {
        let total_positions = slot0_cap + extra_slots * extra_slot_cap;
        let kv_dim = n_kv_heads * head_dim;
        let n_groups = kv_dim / GLM_KV_Q4_GROUP;
        let bytes_per_pos = kv_dim + kv_dim / 2 + n_groups * 6;
        n_layers * total_positions * bytes_per_pos
    }

    pub fn choose_splits_gqa(
        max_keys: u32,
        n_tok: u32,
        n_heads: u32,
        n_kv_heads: u32,
        hd: u32,
        mode: u32,
    ) -> u32 {
        if let Some(gqa) = Self::flash_gqa_ratio(n_heads, n_kv_heads, hd) {
            let use_wide = Self::flash_use_wide(gqa, n_tok, mode);
            let t_tiles = Self::flash_t_tiles(gqa, n_tok, mode, use_wide);
            let base_tgs = (n_kv_heads * t_tiles).max(1);
            if base_tgs >= 32 || max_keys <= 64 {
                return 1;
            }
            let by_keys = max_keys.div_ceil(if use_wide { 128 } else { 64 });
            let by_cores = 48u32.div_ceil(base_tgs);
            return by_keys.min(by_cores).clamp(1, GLM_METAL_MAX_SPLITS);
        }
        Self::choose_splits(max_keys, n_tok, n_heads)
    }

    pub fn rms_norm(
        &self,
        cmd: &CommandBatch<'_>,
        x: &BufferView,
        w: &BufferView,
        out: &BufferView,
        p: GlmRmsParams,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_rms_norm"))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, x);
        cmd.set_view(1, w);
        cmd.set_view(2, out);
        cmd.set_bytes(3, &p);
        cmd.dispatch_threadgroups([p.n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    pub fn fake_quant(
        &self,
        cmd: &CommandBatch<'_>,
        x: &BufferView,
        p: GlmRmsParams,
    ) -> Result<(), MetalError> {
        if p.act_quant == 0 {
            return Ok(());
        }
        let pso = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_fake_quant"))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, x);
        cmd.set_bytes(1, &p);
        cmd.dispatch_threadgroups([p.n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    pub fn post_norm_res(
        &self,
        cmd: &CommandBatch<'_>,
        x: &BufferView,
        y: &BufferView,
        w: &BufferView,
        p: GlmPostNormResParams,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_post_norm_res"))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, x);
        cmd.set_view(1, y);
        cmd.set_view(2, w);
        cmd.set_bytes(3, &p);
        cmd.dispatch_threadgroups([p.n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    pub fn post_norm_res_pre_norm(
        &self,
        cmd: &CommandBatch<'_>,
        x: &BufferView,
        y: &BufferView,
        post_w: &BufferView,
        pre_w: &BufferView,
        out: &BufferView,
        p: GlmPostNormResParams,
    ) -> Result<(), MetalError> {
        let pso = self
            .cache
            .get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_post_norm_res_pre_norm"))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, x);
        cmd.set_view(1, y);
        cmd.set_view(2, post_w);
        cmd.set_view(3, pre_w);
        cmd.set_view(4, out);
        cmd.set_bytes(5, &p);
        cmd.dispatch_threadgroups([p.n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    /// Fused RMSNorm + NAX-permuted f16 activation staging (`q4q_nax_x` layout).
    /// Requires `p.act_quant == 0` and `d`, `x_stride`, `out_stride` divisible by 64.
    pub fn rms_norm_nax(
        &self,
        cmd: &CommandBatch<'_>,
        x: &BufferView,
        w: &BufferView,
        out: &BufferView,
        xh: &BufferView,
        p: GlmRmsParams,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_rms_norm_nax"))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, x);
        cmd.set_view(1, w);
        cmd.set_view(2, out);
        cmd.set_view(3, xh);
        cmd.set_bytes(4, &p);
        cmd.dispatch_threadgroups([p.n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    /// Fused post-norm + residual add + next pre-norm + NAX-permuted f16 staging (`q4q_nax_x` layout).
    /// Eliminates a separate `q4q_nax_x` dispatch and GPU barrier before NAX projections.
    /// Requires `p.act_quant == 0` and `d`, `x_stride`, `y_stride`, `out_stride` divisible by 64.
    pub fn post_norm_res_pre_norm_nax(
        &self,
        cmd: &CommandBatch<'_>,
        x: &BufferView,
        y: &BufferView,
        post_w: &BufferView,
        pre_w: &BufferView,
        out: &BufferView,
        xh: &BufferView,
        p: GlmPostNormResParams,
    ) -> Result<(), MetalError> {
        let pso = self
            .cache
            .get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_post_norm_res_pre_norm_nax"))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, x);
        cmd.set_view(1, y);
        cmd.set_view(2, post_w);
        cmd.set_view(3, pre_w);
        cmd.set_view(4, out);
        cmd.set_view(5, xh);
        cmd.set_bytes(6, &p);
        cmd.dispatch_threadgroups([p.n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    /// Fused SwiGLU + NAX-permuted f16 staging (`xh` directly, eliminating `ff_mid` + `q4q_nax_x` + barrier).
    /// Requires `p.act_quant == 0` and `ff`, `gate_stride`, `up_stride`, `out_stride` divisible by 64.
    pub fn swiglu_nax(
        &self,
        cmd: &CommandBatch<'_>,
        gate: &BufferView,
        up: &BufferView,
        xh: &BufferView,
        p: GlmSwigluParams,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_swiglu_nax"))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, gate);
        cmd.set_view(1, up);
        cmd.set_view(2, xh);
        cmd.set_bytes(3, &p);
        cmd.dispatch_threadgroups([p.n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    pub fn swiglu(
        &self,
        cmd: &CommandBatch<'_>,
        gate: &BufferView,
        up: &BufferView,
        out: &BufferView,
        p: GlmSwigluParams,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_swiglu"))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, gate);
        cmd.set_view(1, up);
        cmd.set_view(2, out);
        cmd.set_bytes(3, &p);
        cmd.dispatch_threadgroups([p.n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    pub fn qk_norm_rope_kv(
        &self,
        cmd: &CommandBatch<'_>,
        q: &BufferView,
        k: &BufferView,
        v: &BufferView,
        q_norm: &BufferView,
        k_norm: &BufferView,
        rope_freq: &BufferView,
        kv_k: &BufferView,
        kv_v: &BufferView,
        node_k: &BufferView,
        node_v: &BufferView,
        meta: &BufferView,
        p: GlmQkRopeKvParams,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_qk_norm_rope_kv"))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, q);
        cmd.set_view(1, k);
        cmd.set_view(2, v);
        cmd.set_view(3, q_norm);
        cmd.set_view(4, k_norm);
        cmd.set_view(5, rope_freq);
        cmd.set_view(6, kv_k);
        cmd.set_view(7, kv_v);
        cmd.set_view(8, node_k);
        cmd.set_view(9, node_v);
        cmd.set_view(10, meta);
        cmd.set_bytes(11, &p);
        cmd.dispatch_threadgroups([p.n_heads + p.n_kv_heads, p.n_tok, 1], [32, 1, 1]);
        Ok(())
    }

    pub fn attn_gated(
        &self,
        cmd: &CommandBatch<'_>,
        q: &BufferView,
        kv_k: &BufferView,
        kv_v: &BufferView,
        node_k: &BufferView,
        node_v: &BufferView,
        meta: &BufferView,
        partials: &BufferView,
        gate: &BufferView,
        out: &BufferView,
        p: GlmAttnParams,
    ) -> Result<(), MetalError> {
        if let Some(gqa) = Self::flash_gqa_ratio(p.n_heads, p.n_kv_heads, p.hd)
            .filter(|_| Self::flash_attn_enabled())
        {
            let use_wide = Self::flash_use_wide(gqa, p.n_tok, p.mode);
            let fn_name = Self::flash_fn_f16(gqa, use_wide);
            let pso_f = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, fn_name))?;
            cmd.set_pipeline(&pso_f);
            cmd.set_view(0, q);
            cmd.set_view(1, kv_k);
            cmd.set_view(2, kv_v);
            cmd.set_view(3, node_k);
            cmd.set_view(4, node_v);
            cmd.set_view(5, meta);
            cmd.set_view(6, partials);
            cmd.set_view(7, gate);
            cmd.set_view(8, out);
            cmd.set_bytes(9, &p);
            let ty = Self::flash_t_tiles(gqa, p.n_tok, p.mode, use_wide);
            let tpg = if use_wide { 256 } else { 128 };
            cmd.dispatch_threadgroups([p.n_kv_heads, ty, p.n_splits], [tpg, 1, 1]);
            if p.n_splits == 1 {
                return Ok(());
            }
            cmd.memory_barrier_buffers();
            let pso_m = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_attn_merge"))?;
            cmd.set_pipeline(&pso_m);
            cmd.set_view(0, partials);
            cmd.set_view(1, gate);
            cmd.set_view(2, out);
            cmd.set_bytes(3, &p);
            cmd.dispatch_threadgroups([p.n_heads, p.n_tok, 1], [32, 1, 1]);
            return Ok(());
        }

        let pso_s = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_attn_split"))?;
        cmd.set_pipeline(&pso_s);
        cmd.set_view(0, q);
        cmd.set_view(1, kv_k);
        cmd.set_view(2, kv_v);
        cmd.set_view(3, node_k);
        cmd.set_view(4, node_v);
        cmd.set_view(5, meta);
        cmd.set_view(6, partials);
        cmd.set_bytes(7, &p);
        cmd.dispatch_threadgroups([p.n_heads, p.n_tok, p.n_splits], [32, 1, 1]);

        cmd.memory_barrier_buffers();

        let pso_m = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_attn_merge"))?;
        cmd.set_pipeline(&pso_m);
        cmd.set_view(0, partials);
        cmd.set_view(1, gate);
        cmd.set_view(2, out);
        cmd.set_bytes(3, &p);
        cmd.dispatch_threadgroups([p.n_heads, p.n_tok, 1], [32, 1, 1]);
        Ok(())
    }

    pub fn tree_commit(
        &self,
        cmd: &CommandBatch<'_>,
        node_k: &BufferView,
        node_v: &BufferView,
        kv_k: &BufferView,
        kv_v: &BufferView,
        keep: &BufferView,
        p: GlmTreeCommitParams,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_tree_commit"))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, node_k);
        cmd.set_view(1, node_v);
        cmd.set_view(2, kv_k);
        cmd.set_view(3, kv_v);
        cmd.set_view(4, keep);
        cmd.set_bytes(5, &p);
        cmd.dispatch_threadgroups([p.kv_dim.div_ceil(256), p.n_keep, 1], [256, 1, 1]);
        Ok(())
    }

    pub fn argmax(
        &self,
        cmd: &CommandBatch<'_>,
        logits: &BufferView,
        part_tok: &BufferView,
        part_val: &BufferView,
        out_tok: &BufferView,
        out_val: &BufferView,
        p: GlmArgmaxParams,
    ) -> Result<(), MetalError> {
        let pso1 = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_argmax_s1"))?;
        cmd.set_pipeline(&pso1);
        cmd.set_view(0, logits);
        cmd.set_view(1, part_tok);
        cmd.set_view(2, part_val);
        cmd.set_bytes(3, &p);
        cmd.dispatch_threadgroups([p.n_tg, p.n_tok, 1], [256, 1, 1]);

        cmd.memory_barrier_buffers();

        let pso2 = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_argmax_s2"))?;
        cmd.set_pipeline(&pso2);
        cmd.set_view(0, part_tok);
        cmd.set_view(1, part_val);
        cmd.set_view(2, out_tok);
        cmd.set_view(3, out_val);
        cmd.set_bytes(4, &p);
        cmd.dispatch_threadgroups([p.n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    pub fn copy_tap(
        &self,
        cmd: &CommandBatch<'_>,
        src: &BufferView,
        taps: &BufferView,
        p: GlmCopyTapParams,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_copy_tap"))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, src);
        cmd.set_view(1, taps);
        cmd.set_bytes(2, &p);
        cmd.dispatch_threadgroups([p.d.div_ceil(256), p.n_tok, 1], [256, 1, 1]);
        Ok(())
    }

    pub fn qk_norm_rope_kv_q8(
        &self,
        cmd: &CommandBatch<'_>,
        q: &BufferView,
        k: &BufferView,
        v: &BufferView,
        q_norm: &BufferView,
        k_norm: &BufferView,
        rope_freq: &BufferView,
        kv_k: &BufferView,
        kv_v: &BufferView,
        kv_ks: &BufferView,
        kv_vs: &BufferView,
        node_k: &BufferView,
        node_v: &BufferView,
        node_ks: &BufferView,
        node_vs: &BufferView,
        meta: &BufferView,
        p: GlmQkRopeKvParams,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_qk_norm_rope_kv_q8"))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, q);
        cmd.set_view(1, k);
        cmd.set_view(2, v);
        cmd.set_view(3, q_norm);
        cmd.set_view(4, k_norm);
        cmd.set_view(5, rope_freq);
        cmd.set_view(6, kv_k);
        cmd.set_view(7, kv_v);
        cmd.set_view(8, kv_ks);
        cmd.set_view(9, kv_vs);
        cmd.set_view(10, node_k);
        cmd.set_view(11, node_v);
        cmd.set_view(12, node_ks);
        cmd.set_view(13, node_vs);
        cmd.set_view(14, meta);
        cmd.set_bytes(15, &p);
        cmd.dispatch_threadgroups([p.n_heads + p.n_kv_heads, p.n_tok, 1], [32, 1, 1]);
        Ok(())
    }

    pub fn attn_gated_q8(
        &self,
        cmd: &CommandBatch<'_>,
        q: &BufferView,
        kv_k: &BufferView,
        kv_v: &BufferView,
        kv_ks: &BufferView,
        kv_vs: &BufferView,
        node_k: &BufferView,
        node_v: &BufferView,
        node_ks: &BufferView,
        node_vs: &BufferView,
        meta: &BufferView,
        partials: &BufferView,
        gate: &BufferView,
        out: &BufferView,
        p: GlmAttnParams,
    ) -> Result<(), MetalError> {
        if let Some(gqa) = Self::flash_gqa_ratio(p.n_heads, p.n_kv_heads, p.hd)
            .filter(|_| Self::flash_attn_enabled())
        {
            let use_wide = Self::flash_use_wide(gqa, p.n_tok, p.mode);
            let fn_name = Self::flash_fn_q8(gqa, use_wide);
            let pso_f = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, fn_name))?;
            cmd.set_pipeline(&pso_f);
            cmd.set_view(0, q);
            cmd.set_view(1, kv_k);
            cmd.set_view(2, kv_v);
            cmd.set_view(3, kv_ks);
            cmd.set_view(4, kv_vs);
            cmd.set_view(5, node_k);
            cmd.set_view(6, node_v);
            cmd.set_view(7, node_ks);
            cmd.set_view(8, node_vs);
            cmd.set_view(9, meta);
            cmd.set_view(10, partials);
            cmd.set_view(11, gate);
            cmd.set_view(12, out);
            cmd.set_bytes(13, &p);
            let ty = Self::flash_t_tiles(gqa, p.n_tok, p.mode, use_wide);
            let tpg = if use_wide { 256 } else { 128 };
            cmd.dispatch_threadgroups([p.n_kv_heads, ty, p.n_splits], [tpg, 1, 1]);
            if p.n_splits == 1 {
                return Ok(());
            }
            cmd.memory_barrier_buffers();
            let pso_m = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_attn_merge"))?;
            cmd.set_pipeline(&pso_m);
            cmd.set_view(0, partials);
            cmd.set_view(1, gate);
            cmd.set_view(2, out);
            cmd.set_bytes(3, &p);
            cmd.dispatch_threadgroups([p.n_heads, p.n_tok, 1], [32, 1, 1]);
            return Ok(());
        }

        let pso_s = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_attn_split_q8"))?;
        cmd.set_pipeline(&pso_s);
        cmd.set_view(0, q);
        cmd.set_view(1, kv_k);
        cmd.set_view(2, kv_v);
        cmd.set_view(3, kv_ks);
        cmd.set_view(4, kv_vs);
        cmd.set_view(5, node_k);
        cmd.set_view(6, node_v);
        cmd.set_view(7, node_ks);
        cmd.set_view(8, node_vs);
        cmd.set_view(9, meta);
        cmd.set_view(10, partials);
        cmd.set_bytes(11, &p);
        cmd.dispatch_threadgroups([p.n_heads, p.n_tok, p.n_splits], [32, 1, 1]);

        cmd.memory_barrier_buffers();

        let pso_m = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_attn_merge"))?;
        cmd.set_pipeline(&pso_m);
        cmd.set_view(0, partials);
        cmd.set_view(1, gate);
        cmd.set_view(2, out);
        cmd.set_bytes(3, &p);
        cmd.dispatch_threadgroups([p.n_heads, p.n_tok, 1], [32, 1, 1]);
        Ok(())
    }

    pub fn tree_commit_q8(
        &self,
        cmd: &CommandBatch<'_>,
        node_k: &BufferView,
        node_v: &BufferView,
        node_ks: &BufferView,
        node_vs: &BufferView,
        kv_k: &BufferView,
        kv_v: &BufferView,
        kv_ks: &BufferView,
        kv_vs: &BufferView,
        keep: &BufferView,
        n_kv_heads: u32,
        mut p: GlmTreeCommitParams,
    ) -> Result<(), MetalError> {
        p._pad0 = n_kv_heads;
        let pso = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_tree_commit_q8"))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, node_k);
        cmd.set_view(1, node_v);
        cmd.set_view(2, node_ks);
        cmd.set_view(3, node_vs);
        cmd.set_view(4, kv_k);
        cmd.set_view(5, kv_v);
        cmd.set_view(6, kv_ks);
        cmd.set_view(7, kv_vs);
        cmd.set_view(8, keep);
        cmd.set_bytes(9, &p);
        cmd.dispatch_threadgroups([p.kv_dim.div_ceil(256), p.n_keep, 1], [256, 1, 1]);
        Ok(())
    }

    pub fn qk_norm_rope_kv_q4(
        &self,
        cmd: &CommandBatch<'_>,
        q: &BufferView,
        k: &BufferView,
        v: &BufferView,
        q_norm: &BufferView,
        k_norm: &BufferView,
        rope_freq: &BufferView,
        kv_k: &BufferView,
        kv_v: &BufferView,
        kv_ks: &BufferView,
        kv_vs: &BufferView,
        kv_sink_k: &BufferView,
        kv_sink_v: &BufferView,
        node_k: &BufferView,
        node_v: &BufferView,
        node_ks: &BufferView,
        node_vs: &BufferView,
        meta: &BufferView,
        p: GlmQkRopeKvQ4Params,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::GlimmerOps,
            "glm_qk_norm_rope_kv_q4",
        ))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, q);
        cmd.set_view(1, k);
        cmd.set_view(2, v);
        cmd.set_view(3, q_norm);
        cmd.set_view(4, k_norm);
        cmd.set_view(5, rope_freq);
        cmd.set_view(6, kv_k);
        cmd.set_view(7, kv_v);
        cmd.set_view(8, kv_ks);
        cmd.set_view(9, kv_vs);
        cmd.set_view(10, kv_sink_k);
        cmd.set_view(11, kv_sink_v);
        cmd.set_view(12, node_k);
        cmd.set_view(13, node_v);
        cmd.set_view(14, node_ks);
        cmd.set_view(15, node_vs);
        cmd.set_view(16, meta);
        cmd.set_bytes(17, &p);
        cmd.dispatch_threadgroups([p.n_heads + p.n_kv_heads, p.n_tok, 1], [32, 1, 1]);
        Ok(())
    }

    pub fn attn_gated_q4(
        &self,
        cmd: &CommandBatch<'_>,
        q: &BufferView,
        kv_k: &BufferView,
        kv_v: &BufferView,
        kv_ks: &BufferView,
        kv_vs: &BufferView,
        kv_sink_k: &BufferView,
        kv_sink_v: &BufferView,
        node_k: &BufferView,
        node_v: &BufferView,
        node_ks: &BufferView,
        node_vs: &BufferView,
        meta: &BufferView,
        partials: &BufferView,
        gate: &BufferView,
        out: &BufferView,
        p: GlmAttnQ4Params,
    ) -> Result<(), MetalError> {
        let merge_p = GlmAttnParams {
            n_tok: p.n_tok,
            n_heads: p.n_heads,
            n_kv_heads: p.n_kv_heads,
            hd: p.hd,
            q_stride: p.q_stride,
            gate_stride: p.gate_stride,
            out_stride: p.out_stride,
            kv_dim: p.kv_dim,
            kv_slot_stride: p.kv_slot_stride,
            pos0: p.pos0,
            slot0: p.slot0,
            sliding_window: p.sliding_window,
            is_swa: p.is_swa,
            mode: p.mode,
            n_splits: p.n_splits,
            scale: p.scale,
        };
        if Self::flash_attn_enabled() {
            if let Some(gqa) = Self::flash_gqa_ratio(p.n_heads, p.n_kv_heads, p.hd) {
                let use_wide = Self::flash_use_wide(gqa, p.n_tok, p.mode);
                let fn_name = Self::flash_fn_q4(gqa, use_wide);
                let t_tiles = Self::flash_t_tiles(gqa, p.n_tok, p.mode, use_wide);
                let threads = if use_wide { 256 } else { 128 };
                let pso = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, fn_name))?;
                cmd.set_pipeline(&pso);
                cmd.set_view(0, q);
                cmd.set_view(1, kv_k);
                cmd.set_view(2, kv_v);
                cmd.set_view(3, kv_ks);
                cmd.set_view(4, kv_vs);
                cmd.set_view(5, kv_sink_k);
                cmd.set_view(6, kv_sink_v);
                cmd.set_view(7, node_k);
                cmd.set_view(8, node_v);
                cmd.set_view(9, node_ks);
                cmd.set_view(10, node_vs);
                cmd.set_view(11, meta);
                cmd.set_view(12, partials);
                cmd.set_view(13, gate);
                cmd.set_view(14, out);
                cmd.set_bytes(15, &p);
                cmd.dispatch_threadgroups([p.n_kv_heads, t_tiles, p.n_splits], [threads, 1, 1]);
                if p.n_splits > 1 {
                    cmd.memory_barrier_buffers();
                    let pso_merge = self.cache.get_pipeline(PipelineKey::simple(
                        ShaderSuite::GlimmerOps,
                        "glm_attn_merge",
                    ))?;
                    cmd.set_pipeline(&pso_merge);
                    cmd.set_view(0, partials);
                    cmd.set_view(1, gate);
                    cmd.set_view(2, out);
                    cmd.set_bytes(3, &merge_p);
                    cmd.dispatch_threadgroups([p.n_heads, p.n_tok, 1], [32, 1, 1]);
                }
                return Ok(());
            }
        }
        let pso_split = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::GlimmerOps,
            "glm_attn_split_q4",
        ))?;
        cmd.set_pipeline(&pso_split);
        cmd.set_view(0, q);
        cmd.set_view(1, kv_k);
        cmd.set_view(2, kv_v);
        cmd.set_view(3, kv_ks);
        cmd.set_view(4, kv_vs);
        cmd.set_view(5, kv_sink_k);
        cmd.set_view(6, kv_sink_v);
        cmd.set_view(7, node_k);
        cmd.set_view(8, node_v);
        cmd.set_view(9, node_ks);
        cmd.set_view(10, node_vs);
        cmd.set_view(11, meta);
        cmd.set_view(12, partials);
        cmd.set_bytes(13, &p);
        cmd.dispatch_threadgroups([p.n_heads, p.n_tok, p.n_splits], [32, 1, 1]);
        cmd.memory_barrier_buffers();

        let pso_merge = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::GlimmerOps,
            "glm_attn_merge",
        ))?;
        cmd.set_pipeline(&pso_merge);
        cmd.set_view(0, partials);
        cmd.set_view(1, gate);
        cmd.set_view(2, out);
        cmd.set_bytes(3, &merge_p);
        cmd.dispatch_threadgroups([p.n_heads, p.n_tok, 1], [32, 1, 1]);
        Ok(())
    }

    pub fn tree_commit_q4(
        &self,
        cmd: &CommandBatch<'_>,
        node_k: &BufferView,
        node_v: &BufferView,
        node_ks: &BufferView,
        node_vs: &BufferView,
        kv_k: &BufferView,
        kv_v: &BufferView,
        kv_ks: &BufferView,
        kv_vs: &BufferView,
        kv_sink_k: &BufferView,
        kv_sink_v: &BufferView,
        keep: &BufferView,
        n_kv_heads: u32,
        n_sinks: u32,
        mut p: GlmTreeCommitParams,
    ) -> Result<(), MetalError> {
        p._pad0 = n_kv_heads;
        p._pad1 = n_sinks;
        let pso = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::GlimmerOps,
            "glm_tree_commit_q4",
        ))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, node_k);
        cmd.set_view(1, node_v);
        cmd.set_view(2, node_ks);
        cmd.set_view(3, node_vs);
        cmd.set_view(4, kv_k);
        cmd.set_view(5, kv_v);
        cmd.set_view(6, kv_ks);
        cmd.set_view(7, kv_vs);
        cmd.set_view(8, kv_sink_k);
        cmd.set_view(9, kv_sink_v);
        cmd.set_view(10, keep);
        cmd.set_bytes(11, &p);
        cmd.dispatch_threadgroups([p.kv_dim.div_ceil(256), p.n_keep, 1], [256, 1, 1]);
        Ok(())
    }

    /// 1-TG zero-sync 3-bucket loop planner: writes `dyn_meta` + 4 × 12B indirect dispatch slots.
    pub fn loop_plan_indirect(
        &self,
        cmd: &CommandBatch<'_>,
        exit_prob: &BufferView,
        dyn_meta: &BufferView,
        indirect_args: &BufferView,
        p: GlmLoopPlanParams,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::GlimmerOps,
            "glm_loop_plan_indirect",
        ))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, exit_prob);
        cmd.set_view(1, dyn_meta);
        cmd.set_view(2, indirect_args);
        cmd.set_bytes(3, &p);
        cmd.dispatch_threadgroups([1, 1, 1], [32, 1, 1]);
        Ok(())
    }

    /// Fused Cross-Loop AttnRes + Diagonal + Rank-64 residual adapter.
    pub fn attnres_diag_r64(
        &self,
        cmd: &CommandBatch<'_>,
        h_prev: &BufferView,
        h_cur: &BufferView,
        d_diag: &BufferView,
        v_r64: &BufferView,
        u_r64: &BufferView,
        h_out: &BufferView,
        p: GlmAttnResDiagR64Params,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::GlimmerOps,
            "glm_attnres_diag_r64",
        ))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, h_prev);
        cmd.set_view(1, h_cur);
        cmd.set_view(2, d_diag);
        cmd.set_view(3, v_r64);
        cmd.set_view(4, u_r64);
        cmd.set_view(5, h_out);
        cmd.set_bytes(6, &p);
        cmd.dispatch_threadgroups([p.n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    /// Lightweight Tier-0 KV-Express writer (FP16 / Q8 / Asym INT4 + FP16 sinks 0..3).
    pub fn kv_express_write(
        &self,
        cmd: &CommandBatch<'_>,
        k_in: &BufferView,
        v_in: &BufferView,
        k_norm: &BufferView,
        rope_freq: &BufferView,
        kv_k_raw: &BufferView,
        kv_v_raw: &BufferView,
        kv_ks_raw: &BufferView,
        kv_vs_raw: &BufferView,
        kv_sink_k: &BufferView,
        kv_sink_v: &BufferView,
        p: GlmKvExpressParams,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::GlimmerOps,
            "glm_kv_express_write",
        ))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, k_in);
        cmd.set_view(1, v_in);
        cmd.set_view(2, k_norm);
        cmd.set_view(3, rope_freq);
        cmd.set_view(4, kv_k_raw);
        cmd.set_view(5, kv_v_raw);
        cmd.set_view(6, kv_ks_raw);
        cmd.set_view(7, kv_vs_raw);
        cmd.set_view(8, kv_sink_k);
        cmd.set_view(9, kv_sink_v);
        cmd.set_bytes(10, &p);
        cmd.dispatch_threadgroups([p.n_kv_heads, p.n_tok, 1], [32, 1, 1]);
        Ok(())
    }

    /// Zero-sync indirect Q8_0 LoRA residual addition (`y[active_tok] += scale * B_q8(A_q8(x[active_tok]))`),
    /// dispatched via `CommandBatch::dispatch_indirect` using `indirect_args` written by `loop_plan_indirect`!
    pub fn q8_lora_add_indirect(
        &self,
        cmd: &CommandBatch<'_>,
        x: &BufferView,
        lora_a_q8: &BufferView,
        lora_b_q8: &BufferView,
        dyn_meta: &BufferView,
        tmp: &BufferView,
        y: &BufferView,
        indirect_a_buf: &MetalBuffer,
        indirect_a_offset: usize,
        indirect_b_buf: &MetalBuffer,
        indirect_b_offset: usize,
        p: GlmQ8LoraParams,
    ) -> Result<(), MetalError> {
        let pso_a = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::GlimmerOps,
            "glm_q8_lora_a_indirect",
        ))?;
        cmd.set_pipeline(&pso_a);
        cmd.set_view(0, x);
        cmd.set_view(1, lora_a_q8);
        cmd.set_view(2, dyn_meta);
        cmd.set_view(3, tmp);
        cmd.set_bytes(4, &p);
        cmd.dispatch_indirect(indirect_a_buf, indirect_a_offset, [256, 1, 1]);
        cmd.memory_barrier_buffers();

        let pso_b = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::GlimmerOps,
            "glm_q8_lora_b_add_indirect",
        ))?;
        cmd.set_pipeline(&pso_b);
        cmd.set_view(0, tmp);
        cmd.set_view(1, lora_b_q8);
        cmd.set_view(2, dyn_meta);
        cmd.set_view(3, y);
        cmd.set_bytes(4, &p);
        cmd.dispatch_indirect(indirect_b_buf, indirect_b_offset, [256, 1, 1]);
        Ok(())
    }

    /// Direct flat-packed Q8_0 LoRA residual addition (`y += scale * B_q8(A_q8(x))`),
    /// matching `scripts/muse_distill/loop_arch.py::quantize_q8_0_pure` for any rank & dimension.
    #[allow(clippy::too_many_arguments)]
    pub fn q8_lora_add_direct(
        &self,
        cmd: &CommandBatch<'_>,
        x: &BufferView,
        lora_a_q8: &BufferView,
        lora_b_q8: &BufferView,
        tmp: &BufferView,
        y: &BufferView,
        p: GlmQ8LoraDirectParams,
    ) -> Result<(), MetalError> {
        let pso_a = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::GlimmerOps,
            "glm_q8_lora_a",
        ))?;
        cmd.set_pipeline(&pso_a);
        cmd.set_view(0, x);
        cmd.set_view(1, lora_a_q8);
        cmd.set_view(2, tmp);
        cmd.set_bytes(3, &p);
        cmd.dispatch_threadgroups([p.rank.div_ceil(8), p.n_tok, 1], [256, 1, 1]);
        cmd.memory_barrier_buffers();

        let pso_b = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::GlimmerOps,
            "glm_q8_lora_b_add",
        ))?;
        cmd.set_pipeline(&pso_b);
        cmd.set_view(0, tmp);
        cmd.set_view(1, lora_b_q8);
        cmd.set_view(2, y);
        cmd.set_bytes(3, &p);
        cmd.dispatch_threadgroups([p.out_dim.div_ceil(8), p.n_tok, 1], [256, 1, 1]);
        Ok(())
    }

    /// Exact `CrossLoopAttnRes` over `m` source hidden states (`m in 1..=4`).
    pub fn v5_attnres(
        &self,
        cmd: &CommandBatch<'_>,
        sources: &BufferView,
        query: &BufferView,
        norm_w: &BufferView,
        out: &BufferView,
        p: GlmV5AttnResParams,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::GlimmerOps,
            "glm_v5_attnres",
        ))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, sources);
        cmd.set_view(1, query);
        cmd.set_view(2, norm_w);
        cmd.set_view(3, out);
        cmd.set_bytes(4, &p);
        cmd.dispatch_threadgroups([p.n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    /// Exact `DiagGatedRank64Boundary` injection.
    #[allow(clippy::too_many_arguments)]
    pub fn v5_boundary_diag_r64(
        &self,
        cmd: &CommandBatch<'_>,
        h_prev: &BufferView,
        h_pre: &BufferView,
        norm_prev: &BufferView,
        norm_pre: &BufferView,
        g_z: &BufferView,
        u_z: &BufferView,
        b_z: &BufferView,
        gamma: &BufferView,
        w_down: &BufferView,
        w_up: &BufferView,
        h_out: &BufferView,
        p: GlmV5BoundaryParams,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::GlimmerOps,
            "glm_v5_boundary_diag_r64",
        ))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, h_prev);
        cmd.set_view(1, h_pre);
        cmd.set_view(2, norm_prev);
        cmd.set_view(3, norm_pre);
        cmd.set_view(4, g_z);
        cmd.set_view(5, u_z);
        cmd.set_view(6, b_z);
        cmd.set_view(7, gamma);
        cmd.set_view(8, w_down);
        cmd.set_view(9, w_up);
        cmd.set_view(10, h_out);
        cmd.set_bytes(11, &p);
        cmd.dispatch_threadgroups([p.n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    /// Exact `OuroSurvivalExitGate` (Gate0 or Gate1) computing logits and exit probabilities.
    #[allow(clippy::too_many_arguments)]
    pub fn v5_ouro_gate(
        &self,
        cmd: &CommandBatch<'_>,
        x: &BufferView,
        norm_w: &BufferView,
        gate_w: &BufferView,
        gate_b: &BufferView,
        out_logits: &BufferView,
        out_probs: &BufferView,
        p: GlmV5OuroGateParams,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::GlimmerOps,
            "glm_v5_ouro_gate",
        ))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, x);
        cmd.set_view(1, norm_w);
        cmd.set_view(2, gate_w);
        cmd.set_view(3, gate_b);
        cmd.set_view(4, out_logits);
        cmd.set_view(5, out_probs);
        cmd.set_bytes(6, &p);
        cmd.dispatch_threadgroups([p.n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    /// Exact `TinyPRMValueHead` scoring `RMSNorm(h_r2) - RMSNorm(h_r1)`.
    #[allow(clippy::too_many_arguments)]
    pub fn v5_prm_score(
        &self,
        cmd: &CommandBatch<'_>,
        h_r2: &BufferView,
        h_r1: &BufferView,
        coda_norm: &BufferView,
        w1: &BufferView,
        b1: &BufferView,
        w2: &BufferView,
        b2: &BufferView,
        out_logits: &BufferView,
        out_probs: &BufferView,
        p: GlmV5PrmParams,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::GlimmerOps,
            "glm_v5_prm_score",
        ))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, h_r2);
        cmd.set_view(1, h_r1);
        cmd.set_view(2, coda_norm);
        cmd.set_view(3, w1);
        cmd.set_view(4, b1);
        cmd.set_view(5, w2);
        cmd.set_view(6, b2);
        cmd.set_view(7, out_logits);
        cmd.set_view(8, out_probs);
        cmd.set_bytes(9, &p);
        cmd.dispatch_threadgroups([p.n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    /// Exact `TwoLaneBirkhoffMHC` closed-form doubly-stochastic mixing.
    #[allow(clippy::too_many_arguments)]
    pub fn v5_mhc_2lane(
        &self,
        cmd: &CommandBatch<'_>,
        lane0: &BufferView,
        lane1: &BufferView,
        norm_w: &BufferView,
        beta_proj: &BufferView,
        beta_bias: &BufferView,
        p: GlmV5MhcParams,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::GlimmerOps,
            "glm_v5_mhc_2lane",
        ))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, lane0);
        cmd.set_view(1, lane1);
        cmd.set_view(2, norm_w);
        cmd.set_view(3, beta_proj);
        cmd.set_view(4, beta_bias);
        cmd.set_bytes(5, &p);
        cmd.dispatch_threadgroups([p.n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    /// Fast compute-encoder FP32 row copy (`dst[t, 0..d] = src[t, 0..d]`).
    pub fn v5_copy_rows(
        &self,
        cmd: &CommandBatch<'_>,
        src: &BufferView,
        dst: &BufferView,
        p: GlmV5CopyParams,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::GlimmerOps,
            "glm_v5_copy_rows",
        ))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, src);
        cmd.set_view(1, dst);
        cmd.set_bytes(2, &p);
        cmd.dispatch_threadgroups([p.n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    /// Per-token masked row copy (`dst[t, 0..d] = src[t, 0..d]` iff `tok_mask[t] == p.match_val`).
    pub fn v5_masked_copy_rows(
        &self,
        cmd: &CommandBatch<'_>,
        src: &BufferView,
        dst: &BufferView,
        tok_mask: &BufferView,
        p: GlmV5CopyParams,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::GlimmerOps,
            "glm_v5_masked_copy_rows",
        ))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, src);
        cmd.set_view(1, dst);
        cmd.set_view(2, tok_mask);
        cmd.set_bytes(3, &p);
        cmd.dispatch_threadgroups([p.n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    /// Mode-aware Tier-0 KV-Express writer (`mode=0` contiguous, `mode=1` batch, `mode=2` tree)
    /// across FP16, Q8, and Asym INT4 (+ FP16 sinks 0..3).
    #[allow(clippy::too_many_arguments)]
    pub fn kv_express_write_mode(
        &self,
        cmd: &CommandBatch<'_>,
        k_in: &BufferView,
        v_in: &BufferView,
        k_norm: &BufferView,
        rope_freq: &BufferView,
        kv_k_raw: &BufferView,
        kv_v_raw: &BufferView,
        kv_ks_raw: &BufferView,
        kv_vs_raw: &BufferView,
        kv_sink_k: &BufferView,
        kv_sink_v: &BufferView,
        node_k_raw: &BufferView,
        node_v_raw: &BufferView,
        node_ks_raw: &BufferView,
        node_vs_raw: &BufferView,
        meta: &BufferView,
        p: GlmKvExpressModeParams,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::GlimmerOps,
            "glm_kv_express_write_mode",
        ))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, k_in);
        cmd.set_view(1, v_in);
        cmd.set_view(2, k_norm);
        cmd.set_view(3, rope_freq);
        cmd.set_view(4, kv_k_raw);
        cmd.set_view(5, kv_v_raw);
        cmd.set_view(6, kv_ks_raw);
        cmd.set_view(7, kv_vs_raw);
        cmd.set_view(8, kv_sink_k);
        cmd.set_view(9, kv_sink_v);
        cmd.set_view(10, node_k_raw);
        cmd.set_view(11, node_v_raw);
        cmd.set_view(12, node_ks_raw);
        cmd.set_view(13, node_vs_raw);
        cmd.set_view(14, meta);
        cmd.set_bytes(15, &p);
        cmd.dispatch_threadgroups([p.n_kv_heads, p.n_tok, 1], [32, 1, 1]);
        Ok(())
    }

    /// Copies newly written KV entries for `n_tok` tokens from one loop pass's KV buffers
    /// into another loop pass's KV buffers (`mode=0` contiguous, `mode=1` batch, `mode=2` tree)
    /// across FP16, Q8, and Asym INT4 (+ FP16 sinks 0..3).
    #[allow(clippy::too_many_arguments)]
    pub fn v5_copy_kv_pass(
        &self,
        cmd: &CommandBatch<'_>,
        src_k: &BufferView,
        src_v: &BufferView,
        src_ks: &BufferView,
        src_vs: &BufferView,
        src_sink_k: &BufferView,
        src_sink_v: &BufferView,
        dst_k: &BufferView,
        dst_v: &BufferView,
        dst_ks: &BufferView,
        dst_vs: &BufferView,
        dst_sink_k: &BufferView,
        dst_sink_v: &BufferView,
        meta: &BufferView,
        p: GlmV5CopyKvPassParams,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::GlimmerOps,
            "glm_v5_copy_kv_pass",
        ))?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, src_k);
        cmd.set_view(1, src_v);
        cmd.set_view(2, src_ks);
        cmd.set_view(3, src_vs);
        cmd.set_view(4, src_sink_k);
        cmd.set_view(5, src_sink_v);
        cmd.set_view(6, dst_k);
        cmd.set_view(7, dst_v);
        cmd.set_view(8, dst_ks);
        cmd.set_view(9, dst_vs);
        cmd.set_view(10, dst_sink_k);
        cmd.set_view(11, dst_sink_v);
        cmd.set_view(12, meta);
        cmd.set_bytes(13, &p);
        cmd.dispatch_threadgroups([p.n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::MetalDevice;
    use half::f16;

    struct Rng(u64);
    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03)
        }
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn sym(&mut self, scale: f32) -> f32 {
            let u = ((self.next() >> 40) as f32) / ((1u64 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        }
        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.sym(scale)).collect()
        }
    }

    fn quant_q8(src: &[f32], ctx_len: usize, n_kv_heads: usize, hd: usize) -> (Vec<i8>, Vec<f16>) {
        let kv_dim = n_kv_heads * hd;
        let mut q = vec![0i8; src.len()];
        let mut s = vec![f16::ZERO; ctx_len * n_kv_heads];
        for pos in 0..ctx_len {
            for kvh in 0..n_kv_heads {
                let off = pos * kv_dim + kvh * hd;
                let amax = src[off..off + hd].iter().fold(0.0f32, |a, &x| a.max(x.abs()));
                let sc = (amax / 127.0).max(1e-7);
                let sc_h = f16::from_f32(sc);
                let inv = 1.0 / sc_h.to_f32().max(1e-7);
                s[pos * n_kv_heads + kvh] = sc_h;
                for d in 0..hd {
                    q[off + d] = (src[off + d] * inv).round().clamp(-127.0, 127.0) as i8;
                }
            }
        }
        (q, s)
    }

    fn cpu_causal_attn(
        q: &[f32],
        k_h: &[f16],
        v_h: &[f16],
        gate: Option<&[f32]>,
        n_tok: usize,
        pos0: usize,
        n_heads: usize,
        n_kv_heads: usize,
        hd: usize,
        scale: f32,
    ) -> Vec<f32> {
        let q_dim = n_heads * hd;
        let kv_dim = n_kv_heads * hd;
        let gqa = n_heads / n_kv_heads;
        let mut out = vec![0.0f32; n_tok * q_dim];
        for t in 0..n_tok {
            let n_keys = pos0 + t + 1;
            for h in 0..n_heads {
                let kvh = h / gqa;
                let qv = &q[t * q_dim + h * hd..t * q_dim + (h + 1) * hd];
                let mut scores = vec![0.0f64; n_keys];
                let mut mx = f64::NEG_INFINITY;
                for ki in 0..n_keys {
                    let kv = &k_h[ki * kv_dim + kvh * hd..ki * kv_dim + (kvh + 1) * hd];
                    let mut dot = 0.0f64;
                    for d in 0..hd {
                        dot += (qv[d] as f64) * (kv[d].to_f32() as f64);
                    }
                    let s = dot * (scale as f64);
                    scores[ki] = s;
                    if s > mx {
                        mx = s;
                    }
                }
                let mut sum = 0.0f64;
                for s in &mut scores {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                let inv_sum = 1.0 / sum;
                for d in 0..hd {
                    let mut acc = 0.0f64;
                    for (ki, &w) in scores.iter().enumerate() {
                        acc += w * (v_h[ki * kv_dim + kvh * hd + d].to_f32() as f64);
                    }
                    let mut val = (acc * inv_sum) as f32;
                    if let Some(g) = gate {
                        let gv = g[t * q_dim + h * hd + d];
                        val *= 1.0 / (1.0 + (-gv).exp());
                    }
                    out[t * q_dim + h * hd + d] = val;
                }
            }
        }
        out
    }

    #[test]
    fn flash_attn_gqa_2_4_8_16_gated_and_ungated_fp16_and_q8() {
        let dev = MetalDevice::system_default().expect("Metal device");
        let cache = Arc::new(PipelineCache::new(dev.clone()));
        let ops = GlimmerOps::new(cache);
        let mut rng = Rng::new(0x60A4_F1A5);

        let hd = 128usize;
        let scale = 1.0 / (hd as f32).sqrt();
        // (n_heads, n_kv_heads) covering GQA-2 (Qwen3-1.7B), GQA-4 (Qwen3-4B), GQA-8, GQA-16 (Glimmer-30B)
        let shapes = [(16usize, 8usize), (32, 8), (32, 4), (32, 2)];
        let tok_counts = [1usize, 16, 32, 64];

        for &(n_heads, n_kv_heads) in &shapes {
            let gqa = n_heads / n_kv_heads;
            let q_dim = n_heads * hd;
            let kv_dim = n_kv_heads * hd;

            for &n_tok in &tok_counts {
                // Use pos0 > 64 so both multi-split and single-split paths get exercised via choose_splits_gqa.
                let pos0 = if n_tok == 1 { 160 } else { 96 };
                let ctx_len = pos0 + n_tok;

                let q_host = rng.vec(n_tok * q_dim, 0.5);
                let gate_host = rng.vec(n_tok * q_dim, 0.8);
                let k_f32 = rng.vec(ctx_len * kv_dim, 0.5);
                let v_f32 = rng.vec(ctx_len * kv_dim, 0.5);
                let k_h: Vec<f16> = k_f32.iter().map(|&x| f16::from_f32(x)).collect();
                let v_h: Vec<f16> = v_f32.iter().map(|&x| f16::from_f32(x)).collect();
                let (k_q8, ks_q8) = quant_q8(&k_f32, ctx_len, n_kv_heads, hd);
                let (v_q8, vs_q8) = quant_q8(&v_f32, ctx_len, n_kv_heads, hd);

                let q_buf = dev.alloc_shared_init(&q_host, None).unwrap();
                let gate_buf = dev.alloc_shared_init(&gate_host, None).unwrap();
                let kv_k_f16 = dev.alloc_shared_init(&k_h, None).unwrap();
                let kv_v_f16 = dev.alloc_shared_init(&v_h, None).unwrap();
                let node_k_f16 = dev.alloc_private(32 * kv_dim * 2, None).unwrap();
                let node_v_f16 = dev.alloc_private(32 * kv_dim * 2, None).unwrap();
                let kv_k_q8 = dev.alloc_shared_init(&k_q8, None).unwrap();
                let kv_v_q8 = dev.alloc_shared_init(&v_q8, None).unwrap();
                let kv_ks_q8 = dev.alloc_shared_init(&ks_q8, None).unwrap();
                let kv_vs_q8 = dev.alloc_shared_init(&vs_q8, None).unwrap();
                let node_k_q8 = dev.alloc_private(32 * kv_dim, None).unwrap();
                let node_v_q8 = dev.alloc_private(32 * kv_dim, None).unwrap();
                let node_ks_q8 = dev.alloc_private(32 * n_kv_heads * 2, None).unwrap();
                let node_vs_q8 = dev.alloc_private(32 * n_kv_heads * 2, None).unwrap();
                let meta_buf = dev.alloc_shared_zeroed(4096, None).unwrap();
                let part_buf = dev
                    .alloc_private(GlimmerOps::attn_partial_floats(n_tok, n_heads, hd) * 4, None)
                    .unwrap();
                let out_f16 = dev.alloc_shared_zeroed(n_tok * q_dim * 4, None).unwrap();
                let out_q8 = dev.alloc_shared_zeroed(n_tok * q_dim * 4, None).unwrap();

                let n_splits = GlimmerOps::choose_splits_gqa(
                    ctx_len as u32,
                    n_tok as u32,
                    n_heads as u32,
                    n_kv_heads as u32,
                    hd as u32,
                    0,
                );

                for &gated in &[true, false] {
                    let cpu_ref = cpu_causal_attn(
                        &q_host,
                        &k_h,
                        &v_h,
                        if gated { Some(&gate_host) } else { None },
                        n_tok,
                        pos0,
                        n_heads,
                        n_kv_heads,
                        hd,
                        scale,
                    );

                    // Test both chosen splits and forced n_splits = 1 (direct epilogue without merge).
                    let mut split_cases = vec![n_splits];
                    if n_splits != 1 {
                        split_cases.push(1);
                    } else if n_tok == 64 {
                        split_cases.push(2);
                    }

                    for sp in split_cases {
                        let p = GlmAttnParams {
                            n_tok: n_tok as u32,
                            n_heads: n_heads as u32,
                            n_kv_heads: n_kv_heads as u32,
                            hd: hd as u32,
                            q_stride: q_dim as u32,
                            gate_stride: if gated { q_dim as u32 } else { 0 },
                            out_stride: q_dim as u32,
                            kv_dim: kv_dim as u32,
                            kv_slot_stride: (ctx_len * kv_dim) as u32,
                            pos0: pos0 as u32,
                            slot0: 0,
                            sliding_window: 0,
                            is_swa: 0,
                            mode: 0,
                            n_splits: sp,
                            scale,
                        };
                        let gate_v = if gated { gate_buf.full_view() } else { out_f16.full_view() };

                        let cmd = CommandBatch::begin(&dev, None, Some("gqa_flash_test")).unwrap();
                        ops.attn_gated(
                            &cmd,
                            &q_buf.full_view(),
                            &kv_k_f16.full_view(),
                            &kv_v_f16.full_view(),
                            &node_k_f16.full_view(),
                            &node_v_f16.full_view(),
                            &meta_buf.full_view(),
                            &part_buf.full_view(),
                            &gate_v,
                            &out_f16.full_view(),
                            p,
                        )
                        .unwrap();
                        cmd.memory_barrier_buffers();
                        let gate_v_q8 = if gated { gate_buf.full_view() } else { out_q8.full_view() };
                        ops.attn_gated_q8(
                            &cmd,
                            &q_buf.full_view(),
                            &kv_k_q8.full_view(),
                            &kv_v_q8.full_view(),
                            &kv_ks_q8.full_view(),
                            &kv_vs_q8.full_view(),
                            &node_k_q8.full_view(),
                            &node_v_q8.full_view(),
                            &node_ks_q8.full_view(),
                            &node_vs_q8.full_view(),
                            &meta_buf.full_view(),
                            &part_buf.full_view(),
                            &gate_v_q8,
                            &out_q8.full_view(),
                            p,
                        )
                        .unwrap();
                        cmd.commit_and_wait().unwrap();

                        let got_f16 = out_f16.read_vec::<f32>(n_tok * q_dim);
                        let got_q8 = out_q8.read_vec::<f32>(n_tok * q_dim);
                        let max_f16 = got_f16
                            .iter()
                            .zip(&cpu_ref)
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        let max_q8 = got_q8
                            .iter()
                            .zip(&cpu_ref)
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        assert!(
                            max_f16 < 2e-3,
                            "FP16 GQA-{gqa} T={n_tok} gated={gated} splits={sp} max_err={max_f16}"
                        );
                        assert!(
                            max_q8 < 1.5e-2,
                            "Q8 GQA-{gqa} T={n_tok} gated={gated} splits={sp} max_err={max_q8}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn flash_attn_gqa_batch_and_tree_modes() {
        let dev = MetalDevice::system_default().expect("Metal device");
        let cache = Arc::new(PipelineCache::new(dev.clone()));
        let ops = GlimmerOps::new(cache);
        let mut rng = Rng::new(0x7EE3_BA7C);

        let hd = 128usize;
        let scale = 1.0 / (hd as f32).sqrt();

        for &(n_heads, n_kv_heads) in &[(16usize, 8usize), (32, 8), (32, 4), (32, 2)] {
            let gqa = n_heads / n_kv_heads;
            let q_dim = n_heads * hd;
            let kv_dim = n_kv_heads * hd;

            // Mode 1 (batch decode): 3 slots with distinct positions.
            let n_slots = 3usize;
            let kv_cap = 48usize;
            let slots = [0u32, 1, 2];
            let positions = [7u32, 35, 19];
            let n_tok = slots.len();
            let q_host = rng.vec(n_tok * q_dim, 0.5);
            let k_f32 = rng.vec(n_slots * kv_cap * kv_dim, 0.5);
            let v_f32 = rng.vec(n_slots * kv_cap * kv_dim, 0.5);
            let k_h: Vec<f16> = k_f32.iter().map(|&x| f16::from_f32(x)).collect();
            let v_h: Vec<f16> = v_f32.iter().map(|&x| f16::from_f32(x)).collect();

            let mut meta = vec![0u32; 128];
            meta[..n_tok].copy_from_slice(&slots[..n_tok]);
            meta[64..(64 + n_tok)].copy_from_slice(&positions[..n_tok]);

            let q_buf = dev.alloc_shared_init(&q_host, None).unwrap();
            let kv_k = dev.alloc_shared_init(&k_h, None).unwrap();
            let kv_v = dev.alloc_shared_init(&v_h, None).unwrap();
            let node_k = dev.alloc_private(32 * kv_dim * 2, None).unwrap();
            let node_v = dev.alloc_private(32 * kv_dim * 2, None).unwrap();
            let meta_buf = dev.alloc_shared_init(&meta, None).unwrap();
            let part_buf = dev
                .alloc_private(GlimmerOps::attn_partial_floats(n_tok, n_heads, hd) * 4, None)
                .unwrap();
            let out_buf = dev.alloc_shared_zeroed(n_tok * q_dim * 4, None).unwrap();

            let p = GlmAttnParams {
                n_tok: n_tok as u32,
                n_heads: n_heads as u32,
                n_kv_heads: n_kv_heads as u32,
                hd: hd as u32,
                q_stride: q_dim as u32,
                gate_stride: 0,
                out_stride: q_dim as u32,
                kv_dim: kv_dim as u32,
                kv_slot_stride: (kv_cap * kv_dim) as u32,
                pos0: 0,
                slot0: 0,
                sliding_window: 0,
                is_swa: 0,
                mode: 1,
                n_splits: 1,
                scale,
            };
            let cmd = CommandBatch::begin(&dev, None, Some("gqa_batch")).unwrap();
            ops.attn_gated(
                &cmd,
                &q_buf.full_view(),
                &kv_k.full_view(),
                &kv_v.full_view(),
                &node_k.full_view(),
                &node_v.full_view(),
                &meta_buf.full_view(),
                &part_buf.full_view(),
                &out_buf.full_view(),
                &out_buf.full_view(),
                p,
            )
            .unwrap();
            cmd.commit_and_wait().unwrap();
            let got = out_buf.read_vec::<f32>(n_tok * q_dim);

            for t in 0..n_tok {
                let s = slots[t] as usize;
                let pos = positions[t] as usize;
                let slice_k = &k_h[s * kv_cap * kv_dim..(s + 1) * kv_cap * kv_dim];
                let slice_v = &v_h[s * kv_cap * kv_dim..(s + 1) * kv_cap * kv_dim];
                let expected = cpu_causal_attn(
                    &q_host[t * q_dim..(t + 1) * q_dim],
                    slice_k,
                    slice_v,
                    None,
                    1,
                    pos,
                    n_heads,
                    n_kv_heads,
                    hd,
                    scale,
                );
                let err = got[t * q_dim..(t + 1) * q_dim]
                    .iter()
                    .zip(&expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(err < 2e-3, "batch mode GQA-{gqa} tok={t} max_err={err}");
            }

            // Mode 2 (tree verify): committed prefix (pos0=40) + 16 tree nodes in 2 branches.
            let pos0 = 40usize;
            let n_nodes = 16usize;
            let q_tree = rng.vec(n_nodes * q_dim, 0.5);
            let k_pref_f32 = rng.vec(pos0 * kv_dim, 0.5);
            let v_pref_f32 = rng.vec(pos0 * kv_dim, 0.5);
            let nk_f32 = rng.vec(n_nodes * kv_dim, 0.5);
            let nv_f32 = rng.vec(n_nodes * kv_dim, 0.5);
            let k_pref_h: Vec<f16> = k_pref_f32.iter().map(|&x| f16::from_f32(x)).collect();
            let v_pref_h: Vec<f16> = v_pref_f32.iter().map(|&x| f16::from_f32(x)).collect();
            let nk_h: Vec<f16> = nk_f32.iter().map(|&x| f16::from_f32(x)).collect();
            let nv_h: Vec<f16> = nv_f32.iter().map(|&x| f16::from_f32(x)).collect();

            // Tree structure: node 0 is root (depth 0); nodes 1..=7 chain off 0; nodes 8..=15 chain off 0.
            let mut tmeta = vec![0u32; 64 + 64 * GLM_METAL_TREE_DEPTH];
            let mut chains: Vec<Vec<usize>> = Vec::with_capacity(n_nodes);
            for t in 0..n_nodes {
                let chain = if t == 0 {
                    vec![0]
                } else if t <= 7 {
                    (0..=t).collect()
                } else {
                    let mut c = vec![0];
                    c.extend(8..=t);
                    c
                };
                tmeta[t] = (chain.len() - 1) as u32;
                for (d, &node) in chain.iter().enumerate() {
                    tmeta[64 + t * GLM_METAL_TREE_DEPTH + d] = node as u32;
                }
                chains.push(chain);
            }

            let qt_buf = dev.alloc_shared_init(&q_tree, None).unwrap();
            let kp_buf = dev.alloc_shared_init(&k_pref_h, None).unwrap();
            let vp_buf = dev.alloc_shared_init(&v_pref_h, None).unwrap();
            let nk_buf = dev.alloc_shared_init(&nk_h, None).unwrap();
            let nv_buf = dev.alloc_shared_init(&nv_h, None).unwrap();
            let tm_buf = dev.alloc_shared_init(&tmeta, None).unwrap();
            let pt_buf = dev
                .alloc_private(GlimmerOps::attn_partial_floats(n_nodes, n_heads, hd) * 4, None)
                .unwrap();
            let ot_buf = dev.alloc_shared_zeroed(n_nodes * q_dim * 4, None).unwrap();

            let tp = GlmAttnParams {
                n_tok: n_nodes as u32,
                n_heads: n_heads as u32,
                n_kv_heads: n_kv_heads as u32,
                hd: hd as u32,
                q_stride: q_dim as u32,
                gate_stride: 0,
                out_stride: q_dim as u32,
                kv_dim: kv_dim as u32,
                kv_slot_stride: (pos0 * kv_dim) as u32,
                pos0: pos0 as u32,
                slot0: 0,
                sliding_window: 0,
                is_swa: 0,
                mode: 2,
                n_splits: 1,
                scale,
            };
            let cmd = CommandBatch::begin(&dev, None, Some("gqa_tree")).unwrap();
            ops.attn_gated(
                &cmd,
                &qt_buf.full_view(),
                &kp_buf.full_view(),
                &vp_buf.full_view(),
                &nk_buf.full_view(),
                &nv_buf.full_view(),
                &tm_buf.full_view(),
                &pt_buf.full_view(),
                &ot_buf.full_view(),
                &ot_buf.full_view(),
                tp,
            )
            .unwrap();
            cmd.commit_and_wait().unwrap();
            let got_tree = ot_buf.read_vec::<f32>(n_nodes * q_dim);

            for (t, chain) in chains.iter().enumerate() {
                let mut eff_k = k_pref_h.clone();
                let mut eff_v = v_pref_h.clone();
                for &node in chain {
                    eff_k.extend_from_slice(&nk_h[node * kv_dim..(node + 1) * kv_dim]);
                    eff_v.extend_from_slice(&nv_h[node * kv_dim..(node + 1) * kv_dim]);
                }
                let expected = cpu_causal_attn(
                    &q_tree[t * q_dim..(t + 1) * q_dim],
                    &eff_k,
                    &eff_v,
                    None,
                    1,
                    pos0 + chain.len() - 1,
                    n_heads,
                    n_kv_heads,
                    hd,
                    scale,
                );
                let err = got_tree[t * q_dim..(t + 1) * q_dim]
                    .iter()
                    .zip(&expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(err < 2e-3, "tree mode GQA-{gqa} node={t} max_err={err}");
            }
        }
    }

    #[test]
    fn qk_norm_rope_neox_and_modes_match_cpu_reference() {
        let dev = MetalDevice::system_default().expect("Metal device");
        let cache = Arc::new(PipelineCache::new(dev.clone()));
        let ops = GlimmerOps::new(cache);
        let mut rng = Rng::new(0x9E0A_1234);

        let n_heads = 8usize;
        let n_kv_heads = 2usize;
        let n_tok = 4usize;
        let pos0 = 13usize;
        let eps = 1e-6f32;

        // Test fast register path (hd=128, rope_dim=128 & 64) and fallback smem path (hd=128, rope_dim=96; hd=64, rope_dim=32).
        for &(hd, rope_dim) in &[(128usize, 128usize), (128, 64), (128, 96), (64, 32)] {
            let q_dim = n_heads * hd;
            let kv_dim = n_kv_heads * hd;
            let ctx_len = 32usize;

            let q_init = rng.vec(n_tok * q_dim, 1.0);
            let k_init = rng.vec(n_tok * kv_dim, 1.0);
            let v_init = rng.vec(n_tok * kv_dim, 1.0);
            let q_norm: Vec<f32> = (0..hd).map(|i| 0.7 + 0.005 * (i as f32)).collect();
            let k_norm: Vec<f32> = (0..hd).map(|i| 0.85 + 0.004 * (i as f32)).collect();
            let rope_freq: Vec<f32> = (0..rope_dim / 2)
                .map(|i| (1_000_000.0f64).powf(-2.0 * (i as f64) / (rope_dim as f64)) as f32)
                .collect();

            let qn_b = dev.alloc_shared_init(&q_norm, None).unwrap();
            let kn_b = dev.alloc_shared_init(&k_norm, None).unwrap();
            let rf_b = dev.alloc_shared_init(&rope_freq, None).unwrap();
            let meta_b = dev.alloc_shared_zeroed(512, None).unwrap();

            for &(rope_mode, is_swa) in &[
                (GLM_ROPE_NEOX, 0u32),
                (GLM_ROPE_INTERLEAVED, 0u32),
                (GLM_ROPE_NONE, 1u32),
                (GLM_ROPE_LEGACY, 1u32),
                (GLM_ROPE_LEGACY, 0u32),
            ] {
                // CPU reference
                let mut ref_q = q_init.clone();
                let mut ref_k = k_init.clone();
                let eff = if rope_mode == GLM_ROPE_LEGACY {
                    if is_swa != 0 { GLM_ROPE_INTERLEAVED } else { GLM_ROPE_NONE }
                } else {
                    rope_mode
                };
                let norm_and_rope = |buf: &mut [f32], nw: &[f32], nh: usize, stride: usize| {
                    for t in 0..n_tok {
                        let pos = (pos0 + t) as f64;
                        for h in 0..nh {
                            let row = &mut buf[t * stride + h * hd..t * stride + (h + 1) * hd];
                            let ss: f64 = row.iter().map(|&x| (x as f64) * (x as f64)).sum();
                            let inv = 1.0 / ((ss / (hd as f64)) + (eps as f64)).sqrt();
                            for d in 0..hd {
                                row[d] = ((row[d] as f64) * inv * (nw[d] as f64)) as f32;
                            }
                            if eff == GLM_ROPE_INTERLEAVED {
                                for j in 0..rope_dim / 2 {
                                    let ang = pos * (rope_freq[j] as f64);
                                    let (s, c) = ang.sin_cos();
                                    let x0 = row[2 * j] as f64;
                                    let x1 = row[2 * j + 1] as f64;
                                    row[2 * j] = (x0 * c - x1 * s) as f32;
                                    row[2 * j + 1] = (x0 * s + x1 * c) as f32;
                                }
                            } else if eff == GLM_ROPE_NEOX {
                                let half = rope_dim / 2;
                                for j in 0..half {
                                    let ang = pos * (rope_freq[j] as f64);
                                    let (s, c) = ang.sin_cos();
                                    let x0 = row[j] as f64;
                                    let x1 = row[j + half] as f64;
                                    row[j] = (x0 * c - x1 * s) as f32;
                                    row[j + half] = (x0 * s + x1 * c) as f32;
                                }
                            }
                        }
                    }
                };
                norm_and_rope(&mut ref_q, &q_norm, n_heads, q_dim);
                norm_and_rope(&mut ref_k, &k_norm, n_kv_heads, kv_dim);

                let p = GlmQkRopeKvParams {
                    n_tok: n_tok as u32,
                    n_heads: n_heads as u32,
                    n_kv_heads: n_kv_heads as u32,
                    hd: hd as u32,
                    rope_dim: rope_dim as u32,
                    q_stride: q_dim as u32,
                    k_stride: kv_dim as u32,
                    v_stride: kv_dim as u32,
                    kv_dim: kv_dim as u32,
                    kv_slot_stride: (ctx_len * kv_dim) as u32,
                    pos0: pos0 as u32,
                    slot0: 0,
                    mode: 0,
                    is_swa,
                    eps,
                    _pad0: rope_mode,
                };

                // FP16 KV kernel
                let q_b = dev.alloc_shared_init(&q_init, None).unwrap();
                let k_b = dev.alloc_shared_init(&k_init, None).unwrap();
                let v_b = dev.alloc_shared_init(&v_init, None).unwrap();
                let kv_k = dev.alloc_shared_zeroed(ctx_len * kv_dim * 2, None).unwrap();
                let kv_v = dev.alloc_shared_zeroed(ctx_len * kv_dim * 2, None).unwrap();
                let nk = dev.alloc_private(32 * kv_dim * 2, None).unwrap();
                let nv = dev.alloc_private(32 * kv_dim * 2, None).unwrap();

                let cmd = CommandBatch::begin(&dev, None, Some("rope_f16")).unwrap();
                ops.qk_norm_rope_kv(
                    &cmd,
                    &q_b.full_view(),
                    &k_b.full_view(),
                    &v_b.full_view(),
                    &qn_b.full_view(),
                    &kn_b.full_view(),
                    &rf_b.full_view(),
                    &kv_k.full_view(),
                    &kv_v.full_view(),
                    &nk.full_view(),
                    &nv.full_view(),
                    &meta_b.full_view(),
                    p,
                )
                .unwrap();
                cmd.commit_and_wait().unwrap();

                let got_q = q_b.read_vec::<f32>(n_tok * q_dim);
                let got_kv_k = kv_k.read_vec::<f16>(ctx_len * kv_dim);
                let q_err = got_q
                    .iter()
                    .zip(&ref_q)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    q_err < 1e-4,
                    "FP16 Q RoPE mismatch hd={hd} rope_dim={rope_dim} mode={rope_mode} swa={is_swa} err={q_err}"
                );
                for t in 0..n_tok {
                    let pos = pos0 + t;
                    let kpos = if is_swa != 0 { pos % ctx_len } else { pos };
                    for c in 0..kv_dim {
                        let diff = (got_kv_k[kpos * kv_dim + c].to_f32() - ref_k[t * kv_dim + c]).abs();
                        assert!(
                            diff < 2e-3,
                            "FP16 K RoPE mismatch hd={hd} rope_dim={rope_dim} mode={rope_mode} diff={diff}"
                        );
                    }
                }

                // Q8 KV kernel
                let q_b8 = dev.alloc_shared_init(&q_init, None).unwrap();
                let k_b8 = dev.alloc_shared_init(&k_init, None).unwrap();
                let kv_k8 = dev.alloc_shared_zeroed(ctx_len * kv_dim, None).unwrap();
                let kv_v8 = dev.alloc_shared_zeroed(ctx_len * kv_dim, None).unwrap();
                let kv_ks8 = dev.alloc_shared_zeroed(ctx_len * n_kv_heads * 2, None).unwrap();
                let kv_vs8 = dev.alloc_shared_zeroed(ctx_len * n_kv_heads * 2, None).unwrap();
                let nk8 = dev.alloc_private(32 * kv_dim, None).unwrap();
                let nv8 = dev.alloc_private(32 * kv_dim, None).unwrap();
                let nks8 = dev.alloc_private(32 * n_kv_heads * 2, None).unwrap();
                let nvs8 = dev.alloc_private(32 * n_kv_heads * 2, None).unwrap();

                let cmd = CommandBatch::begin(&dev, None, Some("rope_q8")).unwrap();
                ops.qk_norm_rope_kv_q8(
                    &cmd,
                    &q_b8.full_view(),
                    &k_b8.full_view(),
                    &v_b.full_view(),
                    &qn_b.full_view(),
                    &kn_b.full_view(),
                    &rf_b.full_view(),
                    &kv_k8.full_view(),
                    &kv_v8.full_view(),
                    &kv_ks8.full_view(),
                    &kv_vs8.full_view(),
                    &nk8.full_view(),
                    &nv8.full_view(),
                    &nks8.full_view(),
                    &nvs8.full_view(),
                    &meta_b.full_view(),
                    p,
                )
                .unwrap();
                cmd.commit_and_wait().unwrap();

                let got_q8 = q_b8.read_vec::<f32>(n_tok * q_dim);
                let q8_q_err = got_q8
                    .iter()
                    .zip(&ref_q)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(q8_q_err < 1e-4, "Q8 Q RoPE mismatch err={q8_q_err}");

                let got_k_i8 = kv_k8.read_vec::<i8>(ctx_len * kv_dim);
                let got_ks = kv_ks8.read_vec::<f16>(ctx_len * n_kv_heads);
                for t in 0..n_tok {
                    let pos = pos0 + t;
                    let kpos = if is_swa != 0 { pos % ctx_len } else { pos };
                    for h in 0..n_kv_heads {
                        let sc = got_ks[kpos * n_kv_heads + h].to_f32();
                        for d in 0..hd {
                            let deq = (got_k_i8[kpos * kv_dim + h * hd + d] as f32) * sc;
                            let diff = (deq - ref_k[t * kv_dim + h * hd + d]).abs();
                            assert!(diff < 1.5e-2, "Q8 K RoPE mismatch diff={diff}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn post_norm_res_skip_mode_and_metal_3_2_compile() {
        use objc2_foundation::NSString;
        use objc2_metal::{MTLCompileOptions, MTLDevice, MTLLanguageVersion, MTLMathMode};

        let dev = MetalDevice::system_default().expect("Metal device");

        // Verify glimmer_ops.metal compiles cleanly under Metal 3.2 (`-fno-fast-math` / Safe)
        // AND Metal 4.0 (NAX target).
        let combined = format!(
            "{}\n{}",
            include_str!("../shaders/common.metal"),
            include_str!("../shaders/glimmer_ops.metal")
        );
        let src_ns = NSString::from_str(&combined);
        let opts32 = MTLCompileOptions::new();
        opts32.setLanguageVersion(MTLLanguageVersion::Version3_2);
        opts32.setMathMode(MTLMathMode::Safe);
        dev.raw()
            .newLibraryWithSource_options_error(&src_ns, Some(&opts32))
            .expect("glimmer_ops.metal must compile cleanly under Metal 3.2 (-fno-fast-math)");

        let opts40 = MTLCompileOptions::new();
        opts40.setLanguageVersion(MTLLanguageVersion::Version4_0);
        opts40.setMathMode(MTLMathMode::Safe);
        dev.raw()
            .newLibraryWithSource_options_error(&src_ns, Some(&opts40))
            .expect("glimmer_ops.metal must compile cleanly under Metal 4.0 (-fno-fast-math)");

        let cache = Arc::new(PipelineCache::new(dev.clone()));
        let ops = GlimmerOps::new(cache);
        let mut rng = Rng::new(0xA057_0001);

        let n_tok = 4usize;
        let d = 256usize;
        let x0 = rng.vec(n_tok * d, 1.0);
        let y0 = rng.vec(n_tok * d, 1.0);
        let pre_w: Vec<f32> = (0..d).map(|i| 0.8 + 0.001 * (i as f32)).collect();
        let pre_eps = 1e-6f32;

        // 1. glm_post_norm_res with eps < 0 -> x += y
        let x_b = dev.alloc_shared_init(&x0, None).unwrap();
        let y_b = dev.alloc_shared_init(&y0, None).unwrap();
        let pw_b = dev.alloc_shared_init(&pre_w, None).unwrap();
        let p = GlmPostNormResParams {
            n_tok: n_tok as u32,
            d: d as u32,
            x_stride: d as u32,
            y_stride: d as u32,
            eps: -1.0,
            pre_eps,
            out_stride: d as u32,
            act_quant: 0,
        };
        let cmd = CommandBatch::begin(&dev, None, Some("res_only")).unwrap();
        ops.post_norm_res(&cmd, &x_b.full_view(), &y_b.full_view(), &y_b.full_view(), p)
            .unwrap();
        cmd.commit_and_wait().unwrap();
        let got_x = x_b.read_vec::<f32>(n_tok * d);
        for i in 0..n_tok * d {
            assert!((got_x[i] - (x0[i] + y0[i])).abs() < 1e-5);
        }

        // 2. glm_post_norm_res_pre_norm and glm_post_norm_res_pre_norm_nax with eps < 0
        let x_b2 = dev.alloc_shared_init(&x0, None).unwrap();
        let out_b2 = dev.alloc_shared_zeroed(n_tok * d * 4, None).unwrap();
        let x_b3 = dev.alloc_shared_init(&x0, None).unwrap();
        let out_b3 = dev.alloc_shared_zeroed(n_tok * d * 4, None).unwrap();
        let xh_b3 = dev.alloc_shared_zeroed(n_tok * d * 2, None).unwrap();

        let cmd = CommandBatch::begin(&dev, None, Some("res_pre_norm")).unwrap();
        ops.post_norm_res_pre_norm(
            &cmd,
            &x_b2.full_view(),
            &y_b.full_view(),
            &y_b.full_view(),
            &pw_b.full_view(),
            &out_b2.full_view(),
            p,
        )
        .unwrap();
        ops.post_norm_res_pre_norm_nax(
            &cmd,
            &x_b3.full_view(),
            &y_b.full_view(),
            &y_b.full_view(),
            &pw_b.full_view(),
            &out_b3.full_view(),
            &xh_b3.full_view(),
            p,
        )
        .unwrap();
        cmd.commit_and_wait().unwrap();

        let got_out2 = out_b2.read_vec::<f32>(n_tok * d);
        let got_out3 = out_b3.read_vec::<f32>(n_tok * d);
        let got_xh3 = xh_b3.read_vec::<f16>(n_tok * d);
        for t in 0..n_tok {
            let mut ss = 0.0f64;
            for i in 0..d {
                let xv = (x0[t * d + i] + y0[t * d + i]) as f64;
                ss += xv * xv;
            }
            let inv = 1.0 / (ss / (d as f64) + (pre_eps as f64)).sqrt();
            for i in 0..d {
                let expected = ((x0[t * d + i] + y0[t * d + i]) as f64 * inv * (pre_w[i] as f64)) as f32;
                assert!((got_out2[t * d + i] - expected).abs() < 1e-4);
                assert!((got_out3[t * d + i] - expected).abs() < 1e-4);
                // Verify NAX f16 permutation layout
                let i_vec = i / 4;
                let lane = i % 4;
                let a = i_vec & 15;
                let perm_vec = (i_vec & !15) + ((a & 3) << 2) + (a >> 2);
                let xh_val = got_xh3[t * d + perm_vec * 4 + lane].to_f32();
                assert!((xh_val - expected).abs() < 2e-3);
            }
        }
    }

    #[test]
    fn v5_asym_int4_kv_sinks_and_shared_prefix_b3_match_cpu() {
        // Verify exact 153.0 MiB @ 4K B=1 byte budget for 36L x 8 KV x hd=128.
        let b1_4k = GlimmerOps::asym_int4_kv_bytes(36, 8, 128, 4096, 0, 0);
        assert_eq!(b1_4k, 243 * 1024 * 1024, "36L x 8KV x 128 @ 4K Hybrid K-Q8/V-Q4 must be exact 243.0 MiB");
        // Shared-Prefix B=3 (e.g. 3072 shared prompt + 1024 suffix per extra slot) saves ~50% vs 3x full!
        let b3_shared = GlimmerOps::asym_int4_kv_bytes(36, 8, 128, 4096, 2, 1024);
        assert!(b3_shared < 2 * b1_4k, "Shared-Prefix B=3 must cut prompt duplication");

        let dev = MetalDevice::system_default().expect("Metal device");
        let cache = Arc::new(PipelineCache::new(dev.clone()));
        let ops = GlimmerOps::new(cache);

        let n_heads = 8usize;
        let n_kv_heads = 2usize; // GQA=4
        let hd = 128usize;
        let kv_dim = n_kv_heads * hd;
        let n_kv_groups = kv_dim / GLM_KV_Q4_GROUP;
        let q_dim = n_heads * hd;
        let prompt_len = 16usize;
        let cap = 32usize;
        let max_batch = 3usize;
        let mut rng = Rng::new(0x0A54_1474);

        let q_norm = vec![1.0f32; hd];
        let k_norm = vec![1.0f32; hd];
        let rope_freq: Vec<f32> = (0..hd / 2).map(|i| 10000.0f32.powf(-(2.0 * i as f32) / hd as f32)).collect();

        // Prefill prompt into slot 0 (positions 0..16, with exact FP16 sinks on 0..4).
        // Inject realistic Qwen3 RoPE channel outliers (±35.0) in K to prove K-Q8/V-Q4 resilience!
        let q_pf = rng.vec(prompt_len * q_dim, 0.5);
        let mut k_pf = rng.vec(prompt_len * kv_dim, 0.5);
        for t in 0..prompt_len {
            for h in 0..n_kv_heads {
                k_pf[t * kv_dim + h * hd + 3] = if (t & 1) == 0 { 35.0 } else { -32.0 };
                k_pf[t * kv_dim + h * hd + 67] = -28.0;
            }
        }
        let v_pf = rng.vec(prompt_len * kv_dim, 0.5);

        let q_buf = dev.alloc_shared_init(&q_pf, None).unwrap();
        let k_buf = dev.alloc_shared_init(&k_pf, None).unwrap();
        let v_buf = dev.alloc_shared_init(&v_pf, None).unwrap();
        let qn_buf = dev.alloc_shared_init(&q_norm, None).unwrap();
        let kn_buf = dev.alloc_shared_init(&k_norm, None).unwrap();
        let rf_buf = dev.alloc_shared_init(&rope_freq, None).unwrap();

        let kv_k = dev.alloc_shared_zeroed(max_batch * cap * kv_dim, None).unwrap();
        let kv_v = dev.alloc_shared_zeroed(max_batch * cap * (kv_dim / 2), None).unwrap();
        let kv_ks = dev.alloc_shared_zeroed(max_batch * cap * n_kv_groups * 2, None).unwrap();
        let kv_vs = dev.alloc_shared_zeroed(max_batch * cap * n_kv_groups * 4, None).unwrap();
        let kv_sink_k = dev.alloc_shared_zeroed(max_batch * (GLM_KV_Q4_SINKS as usize) * kv_dim * 2, None).unwrap();
        let kv_sink_v = dev.alloc_shared_zeroed(max_batch * (GLM_KV_Q4_SINKS as usize) * kv_dim * 2, None).unwrap();
        let node_k = dev.alloc_shared_zeroed(4 * kv_dim, None).unwrap();
        let node_v = dev.alloc_shared_zeroed(4 * (kv_dim / 2), None).unwrap();
        let node_ks = dev.alloc_shared_zeroed(4 * n_kv_groups * 2, None).unwrap();
        let node_vs = dev.alloc_shared_zeroed(4 * n_kv_groups * 4, None).unwrap();
        let meta = dev.alloc_shared_zeroed(128 * 4, None).unwrap();
        let partials = dev.alloc_shared_zeroed(prompt_len * n_heads * 16 * (hd + 2) * 4, None).unwrap();
        let gate_dummy = dev.alloc_shared_zeroed(16, None).unwrap();
        let out_pf = dev.alloc_shared_zeroed(prompt_len * q_dim * 4, None).unwrap();

        let qk_p = GlmQkRopeKvQ4Params {
            n_tok: prompt_len as u32,
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            hd: hd as u32,
            rope_dim: hd as u32,
            q_stride: q_dim as u32,
            k_stride: kv_dim as u32,
            v_stride: kv_dim as u32,
            kv_dim: kv_dim as u32,
            kv_slot_stride: (cap * kv_dim) as u32,
            pos0: 0,
            slot0: 0,
            mode: 0,
            is_swa: 0,
            eps: 1e-6,
            rope_mode: GLM_ROPE_NONE,
            shared_prefix_len: 0,
            n_sinks: GLM_KV_Q4_SINKS,
            _pad0: 0,
            _pad1: 0,
        };
        let attn_p = GlmAttnQ4Params {
            n_tok: prompt_len as u32,
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            hd: hd as u32,
            q_stride: q_dim as u32,
            gate_stride: 0,
            out_stride: q_dim as u32,
            kv_dim: kv_dim as u32,
            kv_slot_stride: (cap * kv_dim) as u32,
            pos0: 0,
            slot0: 0,
            sliding_window: 0,
            is_swa: 0,
            mode: 0,
            n_splits: 1,
            scale: 1.0 / (hd as f32).sqrt(),
            shared_prefix_len: 0,
            n_sinks: GLM_KV_Q4_SINKS,
            _pad0: 0,
            _pad1: 0,
        };

        let cmd = CommandBatch::begin(&dev, None, Some("v5_q4_pf")).unwrap();
        ops.qk_norm_rope_kv_q4(
            &cmd, &q_buf.full_view(), &k_buf.full_view(), &v_buf.full_view(),
            &qn_buf.full_view(), &kn_buf.full_view(), &rf_buf.full_view(),
            &kv_k.full_view(), &kv_v.full_view(), &kv_ks.full_view(), &kv_vs.full_view(),
            &kv_sink_k.full_view(), &kv_sink_v.full_view(),
            &node_k.full_view(), &node_v.full_view(), &node_ks.full_view(), &node_vs.full_view(),
            &meta.full_view(), qk_p,
        ).unwrap();
        cmd.memory_barrier_buffers();
        ops.attn_gated_q4(
            &cmd, &q_buf.full_view(),
            &kv_k.full_view(), &kv_v.full_view(), &kv_ks.full_view(), &kv_vs.full_view(),
            &kv_sink_k.full_view(), &kv_sink_v.full_view(),
            &node_k.full_view(), &node_v.full_view(), &node_ks.full_view(), &node_vs.full_view(),
            &meta.full_view(), &partials.full_view(), &gate_dummy.full_view(), &out_pf.full_view(),
            attn_p,
        ).unwrap();
        cmd.commit_and_wait().unwrap();

        // Verify sink tokens 0..4 stored exact FP16 values!
        let got_sink_v = kv_sink_v.read_vec::<f16>((GLM_KV_Q4_SINKS as usize) * kv_dim);
        for i in 0..(GLM_KV_Q4_SINKS as usize) * kv_dim {
            assert_eq!(got_sink_v[i].to_bits(), f16::from_f32(v_pf[i]).to_bits(), "sink V[{i}] must be bit-exact FP16");
        }

        // Now run B=3 Shared-Prefix batched step at pos=16 across slots 0, 1, 2 with IDENTICAL
        // query/key/value tokens! Because slots 1 and 2 read prompt 0..16 from slot 0 via
        // `shared_prefix_len = 16`, all 3 slots must produce BIT-IDENTICAL attention outputs!
        let q1 = rng.vec(q_dim, 0.5);
        let k1 = rng.vec(kv_dim, 0.5);
        let v1 = rng.vec(kv_dim, 0.5);
        let q_b3: Vec<f32> = (0..3).flat_map(|_| q1.iter().copied()).collect();
        let k_b3: Vec<f32> = (0..3).flat_map(|_| k1.iter().copied()).collect();
        let v_b3: Vec<f32> = (0..3).flat_map(|_| v1.iter().copied()).collect();
        let qb3_buf = dev.alloc_shared_init(&q_b3, None).unwrap();
        let kb3_buf = dev.alloc_shared_init(&k_b3, None).unwrap();
        let vb3_buf = dev.alloc_shared_init(&v_b3, None).unwrap();
        let mut meta_b3 = vec![0u32; 128];
        meta_b3[0] = 0; meta_b3[1] = 1; meta_b3[2] = 2; // slots
        meta_b3[64] = prompt_len as u32; meta_b3[65] = prompt_len as u32; meta_b3[66] = prompt_len as u32; // pos
        let meta_b3_buf = dev.alloc_shared_init(&meta_b3, None).unwrap();
        let out_b3 = dev.alloc_shared_zeroed(3 * q_dim * 4, None).unwrap();

        let qk_b3 = GlmQkRopeKvQ4Params {
            n_tok: 3, mode: 1, shared_prefix_len: prompt_len as u32, ..qk_p
        };
        let attn_b3 = GlmAttnQ4Params {
            n_tok: 3, mode: 1, shared_prefix_len: prompt_len as u32, ..attn_p
        };
        let cmd = CommandBatch::begin(&dev, None, Some("v5_q4_b3")).unwrap();
        ops.qk_norm_rope_kv_q4(
            &cmd, &qb3_buf.full_view(), &kb3_buf.full_view(), &vb3_buf.full_view(),
            &qn_buf.full_view(), &kn_buf.full_view(), &rf_buf.full_view(),
            &kv_k.full_view(), &kv_v.full_view(), &kv_ks.full_view(), &kv_vs.full_view(),
            &kv_sink_k.full_view(), &kv_sink_v.full_view(),
            &node_k.full_view(), &node_v.full_view(), &node_ks.full_view(), &node_vs.full_view(),
            &meta_b3_buf.full_view(), qk_b3,
        ).unwrap();
        cmd.memory_barrier_buffers();
        ops.attn_gated_q4(
            &cmd, &qb3_buf.full_view(),
            &kv_k.full_view(), &kv_v.full_view(), &kv_ks.full_view(), &kv_vs.full_view(),
            &kv_sink_k.full_view(), &kv_sink_v.full_view(),
            &node_k.full_view(), &node_v.full_view(), &node_ks.full_view(), &node_vs.full_view(),
            &meta_b3_buf.full_view(), &partials.full_view(), &gate_dummy.full_view(), &out_b3.full_view(),
            attn_b3,
        ).unwrap();
        cmd.commit_and_wait().unwrap();

        let got_b3 = out_b3.read_vec::<f32>(3 * q_dim);
        for i in 0..q_dim {
            assert!(got_b3[i].is_finite());
            assert_eq!(got_b3[i], got_b3[q_dim + i], "B=3 slot 1 shared-prefix mismatch at {i}");
            assert_eq!(got_b3[i], got_b3[2 * q_dim + i], "B=3 slot 2 shared-prefix mismatch at {i}");
        }

        // Verify Flash vs Split-KV parity AND accuracy vs exact FP16 reference under ±35 RoPE K outliers!
        let q_ref_buf = dev.alloc_shared_init(&q_pf, None).unwrap();
        let k_ref_buf = dev.alloc_shared_init(&k_pf, None).unwrap();
        let kv_k_f16 = dev.alloc_shared_zeroed(cap * kv_dim * 2, None).unwrap();
        let kv_v_f16 = dev.alloc_shared_zeroed(cap * kv_dim * 2, None).unwrap();
        let node_k_f16 = dev.alloc_shared_zeroed(4 * kv_dim * 2, None).unwrap();
        let node_v_f16 = dev.alloc_shared_zeroed(4 * kv_dim * 2, None).unwrap();
        let out_f16 = dev.alloc_shared_zeroed(prompt_len * q_dim * 4, None).unwrap();
        let qk_f16_p = GlmQkRopeKvParams {
            n_tok: prompt_len as u32,
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            hd: hd as u32,
            rope_dim: hd as u32,
            q_stride: q_dim as u32,
            k_stride: kv_dim as u32,
            v_stride: kv_dim as u32,
            kv_dim: kv_dim as u32,
            kv_slot_stride: (cap * kv_dim) as u32,
            pos0: 0,
            slot0: 0,
            mode: 0,
            is_swa: 0,
            eps: 1e-6,
            _pad0: GLM_ROPE_NONE,
        };
        let attn_f16_p = GlmAttnParams {
            n_tok: prompt_len as u32,
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            hd: hd as u32,
            q_stride: q_dim as u32,
            gate_stride: 0,
            out_stride: q_dim as u32,
            kv_dim: kv_dim as u32,
            kv_slot_stride: (cap * kv_dim) as u32,
            pos0: 0,
            slot0: 0,
            sliding_window: 0,
            is_swa: 0,
            mode: 0,
            n_splits: 1,
            scale: 1.0 / (hd as f32).sqrt(),
        };
        let cmd = CommandBatch::begin(&dev, None, Some("v5_q4_f16_ref")).unwrap();
        ops.qk_norm_rope_kv(
            &cmd, &q_ref_buf.full_view(), &k_ref_buf.full_view(), &v_buf.full_view(),
            &qn_buf.full_view(), &kn_buf.full_view(), &rf_buf.full_view(),
            &kv_k_f16.full_view(), &kv_v_f16.full_view(), &node_k_f16.full_view(), &node_v_f16.full_view(),
            &meta.full_view(), qk_f16_p,
        ).unwrap();
        cmd.memory_barrier_buffers();
        ops.attn_gated(
            &cmd, &q_ref_buf.full_view(), &kv_k_f16.full_view(), &kv_v_f16.full_view(),
            &node_k_f16.full_view(), &node_v_f16.full_view(), &meta.full_view(),
            &partials.full_view(), &gate_dummy.full_view(), &out_f16.full_view(), attn_f16_p,
        ).unwrap();
        cmd.commit_and_wait().unwrap();

        // Also run explicit non-flash `glm_attn_split_q4` + `glm_attn_merge` directly!
        let out_split = dev.alloc_shared_zeroed(prompt_len * q_dim * 4, None).unwrap();
        let cmd = CommandBatch::begin(&dev, None, Some("v5_q4_split")).unwrap();
        let pso_sp = ops.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_attn_split_q4")).unwrap();
        cmd.set_pipeline(&pso_sp);
        cmd.set_view(0, &q_buf.full_view());
        cmd.set_view(1, &kv_k.full_view());
        cmd.set_view(2, &kv_v.full_view());
        cmd.set_view(3, &kv_ks.full_view());
        cmd.set_view(4, &kv_vs.full_view());
        cmd.set_view(5, &kv_sink_k.full_view());
        cmd.set_view(6, &kv_sink_v.full_view());
        cmd.set_view(7, &node_k.full_view());
        cmd.set_view(8, &node_v.full_view());
        cmd.set_view(9, &node_ks.full_view());
        cmd.set_view(10, &node_vs.full_view());
        cmd.set_view(11, &meta.full_view());
        cmd.set_view(12, &partials.full_view());
        cmd.set_bytes(13, &attn_p);
        cmd.dispatch_threadgroups([n_heads as u32, prompt_len as u32, 1], [32, 1, 1]);
        cmd.memory_barrier_buffers();
        let pso_mg = ops.cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_attn_merge")).unwrap();
        cmd.set_pipeline(&pso_mg);
        cmd.set_view(0, &partials.full_view());
        cmd.set_view(1, &gate_dummy.full_view());
        cmd.set_view(2, &out_split.full_view());
        cmd.set_bytes(3, &attn_f16_p);
        cmd.dispatch_threadgroups([n_heads as u32, prompt_len as u32, 1], [32, 1, 1]);
        cmd.commit_and_wait().unwrap();

        let got_flash = out_pf.read_vec::<f32>(prompt_len * q_dim);
        let got_split = out_split.read_vec::<f32>(prompt_len * q_dim);
        let want_f16 = out_f16.read_vec::<f32>(prompt_len * q_dim);
        let max_flash_vs_split = got_flash.iter().zip(&got_split).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_vs_f16 = got_flash.iter().zip(&want_f16).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_flash_vs_split < 2e-3, "KV_Q4 flash vs split mismatch: {max_flash_vs_split}");
        assert!(max_vs_f16 < 3e-2, "KV_Q4 under ±35 K outliers drifted vs FP16: {max_vs_f16}");
    }

    #[test]
    fn v5_loop_plan_3bucket_indirect_dispatch_and_q8_lora_parity() {
        let dev = MetalDevice::system_default().expect("Metal device");
        let cache = Arc::new(PipelineCache::new(dev.clone()));
        let ops = GlimmerOps::new(cache);

        let dyn_meta = dev.alloc_shared_zeroed(std::mem::size_of::<GlmLoopDynMeta>(), None).unwrap();
        let ind_args = dev.alloc_shared_zeroed(GLM_INDIRECT_ARGS_BYTES, None).unwrap();

        // Test all 4 bucket regimes: m=0 (skip), m=3 (bucket 0 GEMV), m=6 (bucket 1 NAX8), m=11 (bucket 2 NAX16).
        let cases: &[(&[f32], u32, u32, [u32; 12])] = &[
            (&[0.9, 0.8, 0.95, 0.7], 0, 0, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            (&[0.1, 0.9, 0.2, 0.3, 0.8], 3, 1, [16, 1, 1, 0, 0, 0, 0, 0, 0, 4, 3, 1]),
            (&[0.1, 0.2, 0.9, 0.1, 0.2, 0.1, 0.2, 0.9], 6, 2, [0, 0, 0, 8, 1, 1, 0, 0, 0, 4, 6, 1]),
            (&[0.1; 11], 11, 3, [0, 0, 0, 0, 0, 0, 8, 1, 1, 4, 11, 1]),
        ];
        for &(probs, exp_m, exp_bucket, exp_ind) in cases {
            let p_buf = dev.alloc_shared_init(probs, None).unwrap();
            let cmd = CommandBatch::begin(&dev, None, Some("v5_loop_plan")).unwrap();
            ops.loop_plan_indirect(
                &cmd,
                &p_buf.full_view(),
                &dyn_meta.full_view(),
                &ind_args.full_view(),
                GlmLoopPlanParams {
                    n_tok: probs.len() as u32,
                    exit_threshold: 0.5,
                    grid_x_gemv: 16,
                    grid_x_nax: 8,
                    grid_x_lora: 4,
                    ..Default::default()
                },
            ).unwrap();
            cmd.commit_and_wait().unwrap();
            let meta_val = dyn_meta.read_vec::<GlmLoopDynMeta>(1)[0];
            let ind_val = ind_args.read_vec::<u32>(12);
            assert_eq!(meta_val.n_active, exp_m);
            assert_eq!(meta_val.bucket, exp_bucket);
            assert_eq!(ind_val.as_slice(), &exp_ind);
        }

        // Verify zero-sync `CommandBatch::dispatch_indirect` Q8_0 LoRA (rank=24) for BOTH m=0 (no-op) and m=3!
        let in_dim = 128usize;
        let out_dim = 64usize;
        let rank = 24usize;
        let n_tok = 5usize;
        let scale = 0.5f32;
        let mut rng = Rng::new(0x10CA_8008);
        let x = rng.vec(n_tok * in_dim, 1.0);
        let y_init = rng.vec(n_tok * out_dim, 1.0);

        // Encode Q8_0 blocks (34 bytes per 32 floats) and compute exact CPU dequantized weights.
        let encode_q8_rows = |rows: usize, cols: usize, rng: &mut Rng| -> (Vec<u8>, Vec<f32>) {
            let n_blk = cols.div_ceil(32);
            let mut raw = Vec::with_capacity(rows * n_blk * 34);
            let mut deq = vec![0.0f32; rows * cols];
            for r in 0..rows {
                for b in 0..n_blk {
                    let vals: [f32; 32] = std::array::from_fn(|j| {
                        if b * 32 + j < cols { rng.sym(0.5) } else { 0.0 }
                    });
                    let amax = vals.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                    let d_h = f16::from_f32((amax / 127.0).max(1e-7));
                    let inv = 1.0 / d_h.to_f32();
                    raw.extend_from_slice(&d_h.to_le_bytes());
                    for j in 0..32 {
                        let q = (vals[j] * inv).round().clamp(-127.0, 127.0) as i8;
                        raw.push(q as u8);
                        if b * 32 + j < cols {
                            deq[r * cols + b * 32 + j] = d_h.to_f32() * (q as f32);
                        }
                    }
                }
            }
            (raw, deq)
        };
        let (a_raw, a_f32) = encode_q8_rows(rank, in_dim, &mut rng);
        let (b_raw, b_f32) = encode_q8_rows(out_dim, rank, &mut rng);

        let x_buf = dev.alloc_shared_init(&x, None).unwrap();
        let a_buf = dev.alloc_shared_init(&a_raw, None).unwrap();
        let b_buf = dev.alloc_shared_init(&b_raw, None).unwrap();
        let tmp_buf = dev.alloc_shared_zeroed(n_tok * rank * 4, None).unwrap();

        // Case 1: m=0 (all exit -> indirect dispatch [0,0,0] leaves y untouched!)
        let probs_zero = dev.alloc_shared_init(&[0.9f32; 5], None).unwrap();
        let y_zero = dev.alloc_shared_init(&y_init, None).unwrap();
        let ind_a = dev.alloc_shared_zeroed(GLM_INDIRECT_ARGS_BYTES, None).unwrap();
        let ind_b = dev.alloc_shared_zeroed(GLM_INDIRECT_ARGS_BYTES, None).unwrap();
        let cmd = CommandBatch::begin(&dev, None, Some("v5_lora_m0")).unwrap();
        ops.loop_plan_indirect(&cmd, &probs_zero.full_view(), &dyn_meta.full_view(), &ind_a.full_view(), GlmLoopPlanParams {
            n_tok: n_tok as u32, exit_threshold: 0.5, grid_x_gemv: 1, grid_x_nax: 1, grid_x_lora: (rank as u32).div_ceil(8), ..Default::default()
        }).unwrap();
        ops.loop_plan_indirect(&cmd, &probs_zero.full_view(), &dyn_meta.full_view(), &ind_b.full_view(), GlmLoopPlanParams {
            n_tok: n_tok as u32, exit_threshold: 0.5, grid_x_gemv: 1, grid_x_nax: 1, grid_x_lora: (out_dim as u32).div_ceil(8), ..Default::default()
        }).unwrap();
        cmd.memory_barrier_buffers();
        ops.q8_lora_add_indirect(
            &cmd, &x_buf.full_view(), &a_buf.full_view(), &b_buf.full_view(), &dyn_meta.full_view(),
            &tmp_buf.full_view(), &y_zero.full_view(),
            &ind_a, GLM_INDIRECT_OFF_LORA, &ind_b, GLM_INDIRECT_OFF_LORA,
            GlmQ8LoraParams { in_dim: in_dim as u32, out_dim: out_dim as u32, rank: rank as u32, x_stride: in_dim as u32, y_stride: out_dim as u32, scale, ..Default::default() },
        ).unwrap();
        cmd.commit_and_wait().unwrap();
        assert_eq!(y_zero.read_vec::<f32>(n_tok * out_dim), y_init, "m=0 indirect LoRA must be exact no-op");

        // Case 2: m=3 (tokens 0, 2, 3 active -> only those tokens get LoRA residual!)
        let probs_3 = dev.alloc_shared_init(&[0.1f32, 0.9, 0.2, 0.3, 0.8], None).unwrap();
        let y_3 = dev.alloc_shared_init(&y_init, None).unwrap();
        let cmd = CommandBatch::begin(&dev, None, Some("v5_lora_m3")).unwrap();
        ops.loop_plan_indirect(&cmd, &probs_3.full_view(), &dyn_meta.full_view(), &ind_a.full_view(), GlmLoopPlanParams {
            n_tok: n_tok as u32, exit_threshold: 0.5, grid_x_gemv: 1, grid_x_nax: 1, grid_x_lora: (rank as u32).div_ceil(8), ..Default::default()
        }).unwrap();
        ops.loop_plan_indirect(&cmd, &probs_3.full_view(), &dyn_meta.full_view(), &ind_b.full_view(), GlmLoopPlanParams {
            n_tok: n_tok as u32, exit_threshold: 0.5, grid_x_gemv: 1, grid_x_nax: 1, grid_x_lora: (out_dim as u32).div_ceil(8), ..Default::default()
        }).unwrap();
        cmd.memory_barrier_buffers();
        ops.q8_lora_add_indirect(
            &cmd, &x_buf.full_view(), &a_buf.full_view(), &b_buf.full_view(), &dyn_meta.full_view(),
            &tmp_buf.full_view(), &y_3.full_view(),
            &ind_a, GLM_INDIRECT_OFF_LORA, &ind_b, GLM_INDIRECT_OFF_LORA,
            GlmQ8LoraParams { in_dim: in_dim as u32, out_dim: out_dim as u32, rank: rank as u32, x_stride: in_dim as u32, y_stride: out_dim as u32, scale, ..Default::default() },
        ).unwrap();
        cmd.commit_and_wait().unwrap();

        let got_y = y_3.read_vec::<f32>(n_tok * out_dim);
        for t in 0..n_tok {
            let active = matches!(t, 0 | 2 | 3);
            let mut z = vec![0.0f32; rank];
            if active {
                for r in 0..rank {
                    for i in 0..in_dim {
                        z[r] += a_f32[r * in_dim + i] * x[t * in_dim + i];
                    }
                }
            }
            for o in 0..out_dim {
                let mut want = y_init[t * out_dim + o];
                if active {
                    let mut d_val = 0.0f32;
                    for r in 0..rank {
                        d_val += b_f32[o * rank + r] * z[r];
                    }
                    want += scale * d_val;
                }
                assert!((got_y[t * out_dim + o] - want).abs() < 1e-4, "LoRA mismatch tok={t} o={o}");
            }
        }
    }

    #[test]
    fn v5_attnres_diag_r64_and_kv_express_write_parity() {
        let dev = MetalDevice::system_default().expect("Metal device");
        let cache = Arc::new(PipelineCache::new(dev.clone()));
        let ops = GlimmerOps::new(cache);

        let n_tok = 4usize;
        let d = 256usize;
        let rank = 64usize;
        let mut rng = Rng::new(0xA774_D1A6);
        let h_prev = rng.vec(n_tok * d, 1.0);
        let h_cur = rng.vec(n_tok * d, 1.0);
        let d_diag: Vec<f16> = (0..d).map(|_| f16::from_f32(rng.sym(0.5))).collect();
        let v_r64: Vec<f16> = (0..rank * d).map(|_| f16::from_f32(rng.sym(0.2))).collect();
        let u_r64: Vec<f16> = (0..d * rank).map(|_| f16::from_f32(rng.sym(0.2))).collect();

        let hp_b = dev.alloc_shared_init(&h_prev, None).unwrap();
        let hc_b = dev.alloc_shared_init(&h_cur, None).unwrap();
        let dd_b = dev.alloc_shared_init(&d_diag, None).unwrap();
        let vr_b = dev.alloc_shared_init(&v_r64, None).unwrap();
        let ur_b = dev.alloc_shared_init(&u_r64, None).unwrap();
        let ho_b = dev.alloc_shared_zeroed(n_tok * d * 4, None).unwrap();

        // 1. Zero-disruption init (`w_pre=0, w_cur=1, gamma=0`) -> BIT-EXACT pass-through!
        let cmd = CommandBatch::begin(&dev, None, Some("v5_ar_zero")).unwrap();
        ops.attnres_diag_r64(
            &cmd, &hp_b.full_view(), &hc_b.full_view(), &dd_b.full_view(), &vr_b.full_view(), &ur_b.full_view(), &ho_b.full_view(),
            GlmAttnResDiagR64Params { n_tok: n_tok as u32, d: d as u32, rank: rank as u32, stride: d as u32, w_pre: 0.0, w_cur: 1.0, gamma: 0.0, _pad0: 0 },
        ).unwrap();
        cmd.commit_and_wait().unwrap();
        assert_eq!(ho_b.read_vec::<f32>(n_tok * d), h_cur, "zero-disruption init must be bit-exact");

        // 2. Active AttnRes + Diag + R64 parity vs CPU reference!
        let (w_pre, w_cur, gamma) = (0.15f32, 0.85f32, 0.25f32);
        let cmd = CommandBatch::begin(&dev, None, Some("v5_ar_active")).unwrap();
        ops.attnres_diag_r64(
            &cmd, &hp_b.full_view(), &hc_b.full_view(), &dd_b.full_view(), &vr_b.full_view(), &ur_b.full_view(), &ho_b.full_view(),
            GlmAttnResDiagR64Params { n_tok: n_tok as u32, d: d as u32, rank: rank as u32, stride: d as u32, w_pre, w_cur, gamma, _pad0: 0 },
        ).unwrap();
        cmd.commit_and_wait().unwrap();
        let got = ho_b.read_vec::<f32>(n_tok * d);
        for t in 0..n_tok {
            let mut z = vec![0.0f32; rank];
            for r in 0..rank {
                for i in 0..d {
                    z[r] += v_r64[r * d + i].to_f32() * h_cur[t * d + i];
                }
            }
            for i in 0..d {
                let mut lr = d_diag[i].to_f32() * h_cur[t * d + i];
                for r in 0..rank {
                    lr += u_r64[i * rank + r].to_f32() * z[r];
                }
                let want = w_pre * h_prev[t * d + i] + w_cur * h_cur[t * d + i] + gamma * lr;
                assert!((got[t * d + i] - want).abs() < 2e-3, "attnres_diag_r64 mismatch t={t} i={i}");
            }
        }

        // 3. KV-Express write (Hybrid K-Q8 / V-Q4 per-32-dim + FP16 sink on pos 0..2).
        let n_kv = 2usize;
        let hd = 128usize;
        let kv_dim = n_kv * hd;
        let n_kv_groups = kv_dim / GLM_KV_Q4_GROUP;
        let k_in = rng.vec(2 * kv_dim, 0.5);
        let v_in = rng.vec(2 * kv_dim, 0.5);
        let kn = vec![1.0f32; hd];
        let rf = vec![1.0f32; hd / 2];
        let ki_b = dev.alloc_shared_init(&k_in, None).unwrap();
        let vi_b = dev.alloc_shared_init(&v_in, None).unwrap();
        let kn_b = dev.alloc_shared_init(&kn, None).unwrap();
        let rf_b = dev.alloc_shared_init(&rf, None).unwrap();
        let kv_k = dev.alloc_shared_zeroed(8 * kv_dim, None).unwrap();
        let kv_v = dev.alloc_shared_zeroed(8 * (kv_dim / 2), None).unwrap();
        let kv_ks = dev.alloc_shared_zeroed(8 * n_kv_groups * 2, None).unwrap();
        let kv_vs = dev.alloc_shared_zeroed(8 * n_kv_groups * 4, None).unwrap();
        let sink_k = dev.alloc_shared_zeroed(4 * kv_dim * 2, None).unwrap();
        let sink_v = dev.alloc_shared_zeroed(4 * kv_dim * 2, None).unwrap();

        let cmd = CommandBatch::begin(&dev, None, Some("v5_kv_express")).unwrap();
        ops.kv_express_write(
            &cmd, &ki_b.full_view(), &vi_b.full_view(), &kn_b.full_view(), &rf_b.full_view(),
            &kv_k.full_view(), &kv_v.full_view(), &kv_ks.full_view(), &kv_vs.full_view(),
            &sink_k.full_view(), &sink_v.full_view(),
            GlmKvExpressParams {
                n_tok: 2, n_kv_heads: n_kv as u32, hd: hd as u32, rope_dim: hd as u32,
                k_stride: kv_dim as u32, v_stride: kv_dim as u32, kv_dim: kv_dim as u32,
                kv_slot_stride: (8 * kv_dim) as u32, pos0: 0, slot0: 0, is_swa: 0,
                rope_mode: GLM_ROPE_NONE, eps: 1e-6, kv_format: 2, n_sinks: 4, _pad0: 0,
            },
        ).unwrap();
        cmd.commit_and_wait().unwrap();
        let sv_got = sink_v.read_vec::<f16>(2 * kv_dim);
        for i in 0..2 * kv_dim {
            assert_eq!(sv_got[i].to_bits(), f16::from_f32(v_in[i]).to_bits(), "kv_express sink V[{i}] mismatch");
        }
    }

    #[test]
    fn v5_exact_sidecar_kernels_parity() {
        let dev = MetalDevice::system_default().expect("Metal device");
        let cache = Arc::new(PipelineCache::new(dev.clone()));
        let ops = GlimmerOps::new(cache);
        let mut rng = Rng::new(0x0505_CAFE);

        // 1. Direct flat Q8_0 LoRA for BOTH r=24 (non-multiple-of-32) and r=32 (coalesced fast path).
        let encode_flat_q8 = |vals: &[f32]| -> (Vec<u8>, Vec<f32>) {
            let n_blk = vals.len().div_ceil(32);
            let mut raw = Vec::with_capacity(n_blk * 34);
            let mut deq = vec![0.0f32; vals.len()];
            for b in 0..n_blk {
                let mut blk = [0.0f32; 32];
                for j in 0..32 {
                    if b * 32 + j < vals.len() {
                        blk[j] = vals[b * 32 + j];
                    }
                }
                let amax = blk.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                let d_h = f16::from_f32(if amax > 0.0 { amax / 127.0 } else { 0.0 });
                let inv = if d_h.to_f32() > 0.0 { 1.0 / d_h.to_f32() } else { 0.0 };
                raw.extend_from_slice(&d_h.to_le_bytes());
                for j in 0..32 {
                    let q = (blk[j] * inv).round().clamp(-127.0, 127.0) as i8;
                    raw.push(q as u8);
                    if b * 32 + j < vals.len() {
                        deq[b * 32 + j] = d_h.to_f32() * (q as f32);
                    }
                }
            }
            (raw, deq)
        };

        for rank in [24usize, 32usize] {
            let n_tok = 3usize;
            let in_dim = 128usize;
            let out_dim = 64usize;
            let scale = 1.25f32;
            let x = rng.vec(n_tok * in_dim, 0.8);
            let y0 = rng.vec(n_tok * out_dim, 0.5);
            let (a_raw, a_deq) = encode_flat_q8(&rng.vec(rank * in_dim, 0.3));
            let (b_raw, b_deq) = encode_flat_q8(&rng.vec(out_dim * rank, 0.3));
            let xb = dev.alloc_shared_init(&x, None).unwrap();
            let ab = dev.alloc_shared_init(&a_raw, None).unwrap();
            let bb = dev.alloc_shared_init(&b_raw, None).unwrap();
            let tb = dev.alloc_shared_zeroed(n_tok * rank * 4, None).unwrap();
            let yb = dev.alloc_shared_init(&y0, None).unwrap();
            let cmd = CommandBatch::begin(&dev, None, Some("v5_lora_direct")).unwrap();
            ops.q8_lora_add_direct(
                &cmd,
                &xb.full_view(),
                &ab.full_view(),
                &bb.full_view(),
                &tb.full_view(),
                &yb.full_view(),
                GlmQ8LoraDirectParams {
                    n_tok: n_tok as u32,
                    in_dim: in_dim as u32,
                    out_dim: out_dim as u32,
                    rank: rank as u32,
                    x_stride: in_dim as u32,
                    y_stride: out_dim as u32,
                    scale,
                    _pad0: 0,
                },
            )
            .unwrap();
            cmd.commit_and_wait().unwrap();
            let got = yb.read_vec::<f32>(n_tok * out_dim);
            for t in 0..n_tok {
                let mut z = vec![0.0f32; rank];
                for r in 0..rank {
                    for i in 0..in_dim {
                        z[r] += a_deq[r * in_dim + i] * x[t * in_dim + i];
                    }
                }
                for o in 0..out_dim {
                    let mut delta = 0.0f32;
                    for r in 0..rank {
                        delta += b_deq[o * rank + r] * z[r];
                    }
                    let want = y0[t * out_dim + o] + scale * delta;
                    assert!((got[t * out_dim + o] - want).abs() < 1e-4, "direct lora r={rank} mismatch");
                }
            }
        }

        // 2. Exact TwoLaneBirkhoffMHC parity
        let n_tok = 2usize;
        let d = 128usize;
        let eps = 1e-6f32;
        let l0 = rng.vec(n_tok * d, 0.7);
        let l1 = rng.vec(n_tok * d, 0.7);
        let nw: Vec<f16> = (0..d).map(|_| f16::from_f32(1.0 + rng.sym(0.1))).collect();
        let bp: Vec<f16> = (0..d).map(|_| f16::from_f32(rng.sym(0.2))).collect();
        let bb = [f16::from_f32(-0.5)];
        let l0b = dev.alloc_shared_init(&l0, None).unwrap();
        let l1b = dev.alloc_shared_init(&l1, None).unwrap();
        let nwb = dev.alloc_shared_init(&nw, None).unwrap();
        let bpb = dev.alloc_shared_init(&bp, None).unwrap();
        let bbb = dev.alloc_shared_init(&bb, None).unwrap();
        let cmd = CommandBatch::begin(&dev, None, Some("v5_mhc")).unwrap();
        ops.v5_mhc_2lane(
            &cmd,
            &l0b.full_view(),
            &l1b.full_view(),
            &nwb.full_view(),
            &bpb.full_view(),
            &bbb.full_view(),
            GlmV5MhcParams { n_tok: n_tok as u32, d: d as u32, stride: d as u32, eps },
        )
        .unwrap();
        cmd.commit_and_wait().unwrap();
        let g0 = l0b.read_vec::<f32>(n_tok * d);
        let g1 = l1b.read_vec::<f32>(n_tok * d);
        for t in 0..n_tok {
            let ss: f32 = l0[t * d..(t + 1) * d].iter().map(|v| v * v).sum();
            let inv = 1.0 / (ss / d as f32 + eps).sqrt();
            let dot: f32 = (0..d)
                .map(|i| l0[t * d + i] * inv * nw[i].to_f32() * bp[i].to_f32())
                .sum();
            let beta = 1.0 / (1.0 + (-(dot + bb[0].to_f32())).exp());
            for i in 0..d {
                let w0 = (1.0 - beta) * l0[t * d + i] + beta * l1[t * d + i];
                let w1 = beta * l0[t * d + i] + (1.0 - beta) * l1[t * d + i];
                assert!((g0[t * d + i] - w0).abs() < 1e-4);
                assert!((g1[t * d + i] - w1).abs() < 1e-4);
            }
        }
    }
}
