//! Muse Glimmer 1.5 target non-weight Metal kernel wrappers (`ShaderSuite::GlimmerOps`).

#![allow(clippy::too_many_arguments)]

use std::sync::Arc;

use crate::buffer::BufferView;
use crate::command::CommandBatch;
use crate::error::MetalError;
use crate::pipeline::{PipelineCache, PipelineKey, ShaderSuite};

pub const GLM_METAL_TREE_DEPTH: usize = 32;
pub const GLM_METAL_SPLIT_KEYS: u32 = 128;
pub const GLM_METAL_MAX_SPLITS: u32 = 16;
pub const GLM_METAL_ARGMAX_TGS: u32 = 256;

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
        use objc2_metal::{MTLCompileOptions, MTLDevice, MTLLanguageVersion};

        let dev = MetalDevice::system_default().expect("Metal device");

        // Verify glimmer_ops.metal compiles cleanly under Metal 3.2 (iOS 18 target).
        let combined = format!(
            "{}\n{}",
            include_str!("../shaders/common.metal"),
            include_str!("../shaders/glimmer_ops.metal")
        );
        let opts = MTLCompileOptions::new();
        opts.setLanguageVersion(MTLLanguageVersion::Version3_2);
        dev.raw()
            .newLibraryWithSource_options_error(&NSString::from_str(&combined), Some(&opts))
            .expect("glimmer_ops.metal must compile cleanly under Metal 3.2");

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
}
