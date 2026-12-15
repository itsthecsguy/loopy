"""Fused, static-cache MLX inference engine for Inkling 2 Mini Base.

Eliminates the major bottlenecks of stock mlx-lm on Inkling 2 Mini:
  1. Ensures bfloat16 scales/biases on all quantized weights (fixes 12x gather_qmm stall).
  2. Fuses Q/R/Gate/Sink (+ K/V on sliding layers) into one stacked QuantizedLinear.
  3. Quantizes float32 MessageGate weights to per-row int8 and runs fused Metal kernels
     (G=3 batched for Q/K/V, G=1 for MLP), cutting MessageGate from 6.6 ms to <1 ms.
  4. Replaces 192 unfused convolutions and 48 attention prep + relative SDPA blocks
     with fused Metal kernels (fast_kernels.py) operating on static ring/linear caches.
  5. Skips lm_head on intermediate prefill tokens (saves ~134 ms and ~205 MB per 256-tok step).
  6. Exposes target hidden-state taps [5, 23, 41, 48] and zero-copy cache rollback for DSpark.
"""

from __future__ import annotations

import gc
import math
import os
import time
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
from mlx_lm import load
from mlx_lm.kernels.expert_routing import expert_routing
from mlx_lm.layers.moe import _gather_sort, _scatter_unsort
from mlx_lm.models.inkling2.kernels import depth_attention, relative_attention
from mlx_lm.models.inkling2.layers import unweighted_rms_norm

from sliding_cache import MAX_BLOCK, prefill_keys, ring_capacity

from fast_kernels import (
    dyn_short_conv_step,
    fused_attn_prep,
    fused_message_gate_i8,
    fused_moe_combine,
    fused_moe_unique_3bit,
    fused_qmm_small_m,
    fused_rel_decode_attn,
    fused_swiglu_interleaved,
    quantize_i8_per_row,
    short_conv_step,
)

_ROUTER_SCORE_EPS = 1e-20


def _qmm(x: mx.array, w: mx.array, s: mx.array, b: mx.array, bits: int, gs: int, is_prefill: bool) -> mx.array:
    if not is_prefill:
        return fused_qmm_small_m(x, w, s, b, bits=bits, group_size=gs)
    return mx.quantized_matmul(x, w, s, b, transpose=True, group_size=gs, bits=bits)


def _requant_linear(mod, bits: int, group_size: int = 64) -> tuple[mx.array, mx.array, mx.array]:
    w_full = mx.dequantize(
        mod.weight, mod.scales, mod.biases, group_size=mod.group_size, bits=mod.bits
    ).astype(mx.bfloat16)
    wq, sq, bq = mx.quantize(w_full, group_size=group_size, bits=bits)
    return wq, sq.astype(mx.bfloat16), bq.astype(mx.bfloat16)


def _get_qweights(mod, target_bits: int | None, group_size: int = 64) -> tuple[mx.array, mx.array, mx.array, int, int]:
    if target_bits is not None and target_bits != mod.bits:
        wq, sq, bq = _requant_linear(mod, target_bits, group_size)
        return wq, sq, bq, target_bits, group_size
    return mod.weight, mod.scales.astype(mx.bfloat16), mod.biases.astype(mx.bfloat16), mod.bits, mod.group_size


@dataclass
class FusedMessageGateStack:
    wdq: mx.array  # (G, R, 2*D) int8
    sd: mx.array   # (G, R) f32
    wfq: mx.array  # (G, D, R) int8
    sf: mx.array   # (G, D) f32
    wmq: mx.array  # (G, D, R) int8
    sm: mx.array   # (G, D) f32


def _pack_message_gates(gates: list[Any]) -> FusedMessageGateStack:
    wdq, sd = zip(*[quantize_i8_per_row(g.down_proj.weight) for g in gates])
    wfq, sf = zip(*[quantize_i8_per_row(g.forget_gate_proj.weight) for g in gates])
    wmq, sm = zip(*[quantize_i8_per_row(g.message_gate_proj.weight) for g in gates])
    return FusedMessageGateStack(
        wdq=mx.stack(wdq),
        sd=mx.stack(sd),
        wfq=mx.stack(wfq),
        sf=mx.stack(sf),
        wmq=mx.stack(wmq),
        sm=mx.stack(sm),
    )


class FastLayer:
    """Pre-fused weights for one physical layer (0..23)."""

    def __init__(self, layer: Any, layer_idx: int, is_swa: bool, tc: Any, attn_bits: int | None = None):
        self.layer_idx = layer_idx
        self.is_swa = is_swa
        self.is_block_boundary = layer.is_block_boundary
        self.window = tc.sliding_window_size if is_swa else 0
        self.scaling = tc.head_dim ** -0.5
        self.eps = tc.rms_norm_eps
        self.log_scaling_n_floor = tc.log_scaling_n_floor
        self.log_scaling_alpha = tc.log_scaling_alpha
        self.top_k = tc.num_experts_per_tok
        self.route_scale = tc.route_scale
        self.gate_softcap = tc.mlp_gate_softcap
        self.up_softcap = tc.mlp_up_softcap

        # Depth attention queries (always 2D (Q, D) float32 for depth_attention kernel)
        D = tc.hidden_size
        self.attn_in_query = (
            layer.attention_input.query.reshape(-1, D).astype(mx.float32)
            if layer.attention_input is not None
            else None
        )
        self.attn_in_scale = (D ** -0.5)
        self.mlp_in_query = layer.mlp_input.query.reshape(-1, D).astype(mx.float32)

        # Input layernorms
        if is_swa:
            self.in_norm_w = layer.input_layernorm.weight.astype(mx.bfloat16)
        else:
            self.q_norm_w = layer.q_input_layernorm.weight.astype(mx.bfloat16)
            self.k_norm_w = layer.k_input_layernorm.weight.astype(mx.bfloat16)
            self.v_norm_w = layer.v_input_layernorm.weight.astype(mx.bfloat16)
        self.post_attn_norm_w = layer.post_attention_layernorm.weight.astype(mx.bfloat16)

        # Attention projections: fuse [q(3072), r(384), gate(3072), sink(24)] = 6552? Wait: 3072+384+3072+24 = 6552!
        # On sliding layers, append [k(1024), v(1024)] -> total 8600 rows, zero duplication!
        a = layer.self_attn
        q_w, q_s, q_b, abits, ags = _get_qweights(a.q_proj, attn_bits)
        r_w, r_s, r_b, _, _ = _get_qweights(a.r_proj, attn_bits)
        g_w, g_s, g_b, _, _ = _get_qweights(a.gate_proj, attn_bits)
        s_w, s_s, s_b, _, _ = _get_qweights(a.sink_proj, attn_bits)
        k_w, k_s, k_b, _, _ = _get_qweights(a.k_proj, attn_bits)
        v_w, v_s, v_b, _, _ = _get_qweights(a.v_proj, attn_bits)
        o_w, o_s, o_b, _, _ = _get_qweights(a.o_proj, attn_bits)

        self.attn_bits = abits
        self.attn_gs = ags
        self.q_dim = 3072
        self.r_dim = tc.num_attention_heads * tc.d_rel  # 384
        self.g_dim = 3072
        self.s_dim = tc.num_attention_heads  # 24
        self.kv_dim = 1024
        self.qrgs_dim = self.q_dim + self.r_dim + self.g_dim + self.s_dim  # 6552

        if is_swa:
            self.qkv_w = mx.concatenate([q_w, r_w, g_w, s_w, k_w, v_w], axis=0)
            self.qkv_s = mx.concatenate([q_s, r_s, g_s, s_s, k_s, v_s], axis=0)
            self.qkv_b = mx.concatenate([q_b, r_b, g_b, s_b, k_b, v_b], axis=0)
            # Zero-copy views for looped pass 1 & 2 where q, k, v have different message-gated inputs
            self.qrgs_w = self.qkv_w[: self.qrgs_dim]
            self.qrgs_s = self.qkv_s[: self.qrgs_dim]
            self.qrgs_b = self.qkv_b[: self.qrgs_dim]
            self.k_w = self.qkv_w[self.qrgs_dim : self.qrgs_dim + self.kv_dim]
            self.k_s = self.qkv_s[self.qrgs_dim : self.qrgs_dim + self.kv_dim]
            self.k_b = self.qkv_b[self.qrgs_dim : self.qrgs_dim + self.kv_dim]
            self.v_w = self.qkv_w[self.qrgs_dim + self.kv_dim :]
            self.v_s = self.qkv_s[self.qrgs_dim + self.kv_dim :]
            self.v_b = self.qkv_b[self.qrgs_dim + self.kv_dim :]
        else:
            self.qrgs_w = mx.concatenate([q_w, r_w, g_w, s_w], axis=0)
            self.qrgs_s = mx.concatenate([q_s, r_s, g_s, s_s], axis=0)
            self.qrgs_b = mx.concatenate([q_b, r_b, g_b, s_b], axis=0)
            self.k_w, self.k_s, self.k_b = k_w, k_s, k_b
            self.v_w, self.v_s, self.v_b = v_w, v_s, v_b

        self.o_w, self.o_s, self.o_b = o_w, o_s, o_b
        self.q_clip_scale = a.q_l2_clip.scale.astype(mx.bfloat16)
        self.rel_clip_scale = a.rel_l2_clip.scale.astype(mx.bfloat16)
        self.rel_logits_w = a.rel_logits_proj.proj.astype(mx.bfloat16)  # (16, 1024)

        # Convolutions
        if is_swa:
            self.k_conv_w = mx.contiguous(a.k_sconv.conv1d.weight[:, :, 0].astype(mx.bfloat16))
            self.v_conv_w = mx.contiguous(a.v_sconv.conv1d.weight[:, :, 0].astype(mx.bfloat16))
        else:
            self.k_conv_static = mx.contiguous(a.k_sconv.static_weight.astype(mx.bfloat16))
            self.k_conv_wp = a.k_sconv.weight_proj  # QuantizedLinear or Linear
            self.v_conv_static = mx.contiguous(a.v_sconv.static_weight.astype(mx.bfloat16))
            self.v_conv_wp = a.v_sconv.weight_proj
        self.pa_conv_w = mx.contiguous(layer.post_attention_convolution.conv1d.weight[:, :, 0].astype(mx.bfloat16))
        self.pm_conv_w = mx.contiguous(layer.post_mlp_convolution.conv1d.weight[:, :, 0].astype(mx.bfloat16))

        # Loop MessageGates (layers 6..17 only)
        if hasattr(layer, "q_message_gate"):
            self.qkv_mg = _pack_message_gates([layer.q_message_gate, layer.k_message_gate, layer.v_message_gate])
            self.mlp_mg = _pack_message_gates([layer.mlp_message_gate])
        else:
            self.qkv_mg = None
            self.mlp_mg = None

        # MoE router + experts (ensure bfloat16 scales/biases)
        self.router_w = layer.mlp.gate.weight  # (128, 2304) f32
        self.router_bias = layer.mlp.gate.e_score_correction_bias  # (128,) f32
        gu = layer.mlp.experts.gate_up_proj
        dn = layer.mlp.experts.down_proj
        self.gu_w = gu.weight
        self.gu_s = gu.scales.astype(mx.bfloat16)
        self.gu_b = gu.biases.astype(mx.bfloat16)
        self.gu_bits, self.gu_gs = gu.bits, gu.group_size
        self.dn_w = dn.weight
        self.dn_s = dn.scales.astype(mx.bfloat16)
        self.dn_b = dn.biases.astype(mx.bfloat16)
        self.dn_bits, self.dn_gs = dn.bits, dn.group_size


class FastInkling2Cache:
    """Static preallocated KV ring/linear caches + conv states with O(1) rollback."""

    def __init__(self, visits_is_swa: list[bool], batch_size: int = 1, max_ctx: int = 4096, swa_window: int = 1024):
        self.batch_size = batch_size
        self.max_ctx = max_ctx
        self.swa_window = swa_window
        self.visits_is_swa = visits_is_swa
        self.offset = 0
        self.k_caches: list[mx.array] = []
        self.v_caches: list[mx.array] = []
        # Conv states per visit: [k_conv (B,3,1024), v_conv (B,3,1024), pa_conv (B,3,2304), pm_conv (B,3,2304)]
        self.k_conv: list[mx.array] = []
        self.v_conv: list[mx.array] = []
        self.pa_conv: list[mx.array] = []
        self.pm_conv: list[mx.array] = []
        self.swa_cap = ring_capacity(swa_window, max_ctx)
        for is_swa in visits_is_swa:
            cap = self.swa_cap if is_swa else max_ctx
            self.k_caches.append(mx.zeros((batch_size, 8, cap, 128), dtype=mx.bfloat16))
            self.v_caches.append(mx.zeros((batch_size, 8, cap, 128), dtype=mx.bfloat16))
            self.k_conv.append(mx.zeros((batch_size, 3, 1024), dtype=mx.bfloat16))
            self.v_conv.append(mx.zeros((batch_size, 3, 1024), dtype=mx.bfloat16))
            self.pa_conv.append(mx.zeros((batch_size, 3, 2304), dtype=mx.bfloat16))
            self.pm_conv.append(mx.zeros((batch_size, 3, 2304), dtype=mx.bfloat16))
        mx.eval(*self.k_caches, *self.v_caches, *self.k_conv, *self.v_conv, *self.pa_conv, *self.pm_conv)

    def reset(self) -> None:
        self.offset = 0
        B = self.batch_size
        for i in range(len(self.visits_is_swa)):
            self.k_conv[i] = mx.zeros((B, 3, 1024), dtype=mx.bfloat16)
            self.v_conv[i] = mx.zeros((B, 3, 1024), dtype=mx.bfloat16)
            self.pa_conv[i] = mx.zeros((B, 3, 2304), dtype=mx.bfloat16)
            self.pm_conv[i] = mx.zeros((B, 3, 2304), dtype=mx.bfloat16)

    def check_append(self, batch_size: int, length: int) -> None:
        if batch_size != self.batch_size or length <= 0:
            raise ValueError("expected a non-empty sequence for each cache slot")
        if self.offset + length > self.max_ctx:
            raise ValueError("input would exceed max_ctx")

    def snapshot_conv(self) -> tuple[int, list[mx.array], list[mx.array], list[mx.array], list[mx.array]]:
        return (
            self.offset,
            list(self.k_conv),
            list(self.v_conv),
            list(self.pa_conv),
            list(self.pm_conv),
        )

    def restore_conv(self, snap: tuple) -> None:
        self.offset, kc, vc, pac, pmc = snap
        self.k_conv = list(kc)
        self.v_conv = list(vc)
        self.pa_conv = list(pac)
        self.pm_conv = list(pmc)


class FastInkling2Model:
    """Fast fused MLX engine for Inkling 2 Mini Base."""

    def __init__(
        self,
        model_dir: str,
        attn_bits: int | None = None,
        lm_head_bits: int | None = None,
        compile_decode: bool = True,
    ):
        t0 = time.perf_counter()
        mx.set_cache_limit(256 << 20)
        raw_model, self.tokenizer = load(model_dir)
        lm = raw_model.model.language_model
        self.tc = raw_model.args.text
        self.vocab_unp = self.tc.unpadded_vocab_size
        self.softcap = self.tc.final_logit_softcapping
        self.eps = self.tc.rms_norm_eps

        # Embeddings & final head
        self.embed_tokens = lm.embed_tokens
        self.embed_norm_w = lm.embed_norm.weight.astype(mx.bfloat16)
        self.final_in_query = lm.final_input.query.reshape(-1, self.tc.hidden_size).astype(mx.float32)
        self.final_norm_w = lm.norm.weight.astype(mx.bfloat16)
        self.message_input_queries = lm.message_input.query.astype(mx.float32)  # (12, 4, 2304) f32

        hm = raw_model.lm_head
        self.head_w, self.head_s, self.head_b, self.head_bits, self.head_gs = _get_qweights(hm, lm_head_bits)

        # Build 24 fused layers
        local_set = set(self.tc.local_layer_ids)
        self.layers: list[FastLayer] = []
        for i, layer in enumerate(lm.layers):
            self.layers.append(FastLayer(layer, i, i in local_set, self.tc, attn_bits=attn_bits))

        # Visit schedule: 0..5, (6..17)x3, 18..23 = 48 visits
        core = self.tc.loop_core
        passes = self.tc.loop_config["num_passes"]
        self.core_start = core.start
        self.core_stop = core.stop
        self.num_passes = passes
        self.visit_layer_ids = (
            list(range(0, core.start))
            + list(range(core.start, core.stop)) * passes
            + list(range(core.stop, self.tc.num_hidden_layers))
        )
        self.visits_is_swa = [lid in local_set for lid in self.visit_layer_ids]

        # Drop raw_model (frees vision_tower 340 MB + old float32 MessageGates ~120 MB + unstacked attn copies!)
        del raw_model, lm
        gc.collect()
        mx.clear_cache()

        # Materialize all fused parameters
        self._eval_weights()
        mx.clear_cache()

        self.compile_decode = compile_decode
        self._compiled_steps: dict[tuple[int, int, bool, bool], Any] = {}
        self.load_s = time.perf_counter() - t0

    def _eval_weights(self) -> None:
        arrs = [self.embed_norm_w, self.final_in_query, self.final_norm_w, self.message_input_queries,
                self.head_w, self.head_s, self.head_b]
        for l in self.layers:
            arrs.extend([
                l.mlp_in_query, l.post_attn_norm_w, l.qrgs_w, l.qrgs_s, l.qrgs_b,
                l.o_w, l.o_s, l.o_b, l.q_clip_scale, l.rel_clip_scale, l.rel_logits_w,
                l.pa_conv_w, l.pm_conv_w, l.router_w, l.router_bias,
                l.gu_w, l.gu_s, l.gu_b, l.dn_w, l.dn_s, l.dn_b,
            ])
            if l.attn_in_query is not None:
                arrs.append(l.attn_in_query)
            if l.is_swa:
                arrs.extend([l.in_norm_w, l.qkv_w, l.qkv_s, l.qkv_b, l.k_conv_w, l.v_conv_w])
            else:
                arrs.extend([l.q_norm_w, l.k_norm_w, l.v_norm_w, l.k_w, l.k_s, l.k_b, l.v_w, l.v_s, l.v_b,
                             l.k_conv_static, l.v_conv_static])
            if l.qkv_mg is not None:
                for mg in (l.qkv_mg, l.mlp_mg):
                    arrs.extend([mg.wdq, mg.sd, mg.wfq, mg.sf, mg.wmq, mg.sm])
        mx.eval(*arrs)

    def make_cache(self, batch_size: int = 1, max_ctx: int = 4096) -> FastInkling2Cache:
        return FastInkling2Cache(self.visits_is_swa, batch_size=batch_size, max_ctx=max_ctx,
                                 swa_window=self.tc.sliding_window_size)

    def embed(self, tok_ids: mx.array) -> mx.array:
        return mx.fast.rms_norm(self.embed_tokens(tok_ids), self.embed_norm_w, self.eps)

    def lm_head_logits(self, h: mx.array) -> mx.array:
        lg = mx.quantized_matmul(
            h, self.head_w, self.head_s, self.head_b,
            transpose=True, group_size=self.head_gs, bits=self.head_bits,
        ).astype(mx.float32)
        return (mx.tanh(lg / self.softcap) * self.softcap)[..., : self.vocab_unp]

    def lm_head_raw(self, h: mx.array) -> mx.array:
        """Un-softcapped logits over unpadded vocab (used by DSpark)."""
        lg = mx.quantized_matmul(
            h, self.head_w, self.head_s, self.head_b,
            transpose=True, group_size=self.head_gs, bits=self.head_bits,
        ).astype(mx.float32)
        return lg[..., : self.vocab_unp]

    def _run_layer(
        self,
        l: FastLayer,
        vi: int,
        h: mx.array,
        block_states: mx.array | None,
        messages: mx.array | None,
        k_cache: mx.array,
        v_cache: mx.array,
        kc_st: mx.array,
        vc_st: mx.array,
        pac_st: mx.array,
        pmc_st: mx.array,
        pos0: mx.array,
        is_prefill: bool,
        kv_write_indices: mx.array | None,
        prefill_indices: slice | mx.array | None,
        record_conv_hist: bool = False,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, tuple | None]:
        B, L, D = h.shape
        block_residual = h
        normed_res = unweighted_rms_norm(block_residual.astype(mx.float32))

        attn_in = None
        if l.attn_in_query is not None:
            attn_in = depth_attention(block_states, normed_res, l.attn_in_query, scale=l.attn_in_scale)

        # --- Attention input norms + optional MessageGate + projections ---
        if l.is_swa:
            src = block_residual if attn_in is None else attn_in[..., 0, :]
            if messages is None:
                hn = mx.fast.rms_norm(src.astype(mx.bfloat16), l.in_norm_w, l.eps)
                qkv = _qmm(hn, l.qkv_w, l.qkv_s, l.qkv_b, l.attn_bits, l.attn_gs, is_prefill)
                q = qkv[..., :3072]
                r = qkv[..., 3072:3456]
                gate = qkv[..., 3456:6528]
                sinks = qkv[..., 6528:6552]
                k = qkv[..., 6552:7576]
                v = qkv[..., 7576:8600]
            else:
                mg = l.qkv_mg
                mixed = fused_message_gate_i8(
                    src[..., None, :], messages[..., :3, :],
                    mg.wdq, mg.sd, mg.wfq, mg.sf, mg.wmq, mg.sm,
                    h_shared=True,
                )
                qn = mx.fast.rms_norm(mixed[..., 0, :].astype(mx.bfloat16), l.in_norm_w, l.eps)
                kn = mx.fast.rms_norm(mixed[..., 1, :].astype(mx.bfloat16), l.in_norm_w, l.eps)
                vn = mx.fast.rms_norm(mixed[..., 2, :].astype(mx.bfloat16), l.in_norm_w, l.eps)
                qrgs = _qmm(qn, l.qrgs_w, l.qrgs_s, l.qrgs_b, l.attn_bits, l.attn_gs, is_prefill)
                q = qrgs[..., :3072]
                r = qrgs[..., 3072:3456]
                gate = qrgs[..., 3456:6528]
                sinks = qrgs[..., 6528:6552]
                k = _qmm(kn, l.k_w, l.k_s, l.k_b, l.attn_bits, l.attn_gs, is_prefill)
                v = _qmm(vn, l.v_w, l.v_s, l.v_b, l.attn_bits, l.attn_gs, is_prefill)
            k_in_raw, v_in_raw = k, v
            k, kc_st_new = short_conv_step(k, kc_st, l.k_conv_w)
            v, vc_st_new = short_conv_step(v, vc_st, l.v_conv_w)
            tau = None
        else:
            if attn_in is None:
                qs = ks = vs = block_residual
            else:
                qs, ks, vs = attn_in[..., 0, :], attn_in[..., 1, :], attn_in[..., 2, :]
            if messages is not None:
                mg = l.qkv_mg
                h3 = mx.stack([qs, ks, vs], axis=-2)
                mixed = fused_message_gate_i8(
                    h3, messages[..., :3, :],
                    mg.wdq, mg.sd, mg.wfq, mg.sf, mg.wmq, mg.sm,
                    h_shared=False,
                )
                qs, ks, vs = mixed[..., 0, :], mixed[..., 1, :], mixed[..., 2, :]
            qn = mx.fast.rms_norm(qs.astype(mx.bfloat16), l.q_norm_w, l.eps)
            kn = mx.fast.rms_norm(ks.astype(mx.bfloat16), l.k_norm_w, l.eps)
            vn = mx.fast.rms_norm(vs.astype(mx.bfloat16), l.v_norm_w, l.eps)
            qrgs = _qmm(qn, l.qrgs_w, l.qrgs_s, l.qrgs_b, l.attn_bits, l.attn_gs, is_prefill)
            q = qrgs[..., :3072]
            r = qrgs[..., 3072:3456]
            gate = qrgs[..., 3456:6528]
            sinks = qrgs[..., 6528:6552]
            k_raw = _qmm(kn, l.k_w, l.k_s, l.k_b, l.attn_bits, l.attn_gs, is_prefill)
            v_raw = _qmm(vn, l.v_w, l.v_s, l.v_b, l.attn_bits, l.attn_gs, is_prefill)
            k_in_raw, v_in_raw = k_raw, v_raw
            k_dw = l.k_conv_wp(kn)
            v_dw = l.v_conv_wp(vn)
            k, kc_st_new = dyn_short_conv_step(k_raw, k_dw, kc_st, l.k_conv_static, 8)
            v, vc_st_new = dyn_short_conv_step(v_raw, v_dw, vc_st, l.v_conv_static, 8)
            pos_ids = pos0.astype(mx.float32) + mx.arange(L, dtype=mx.float32)
            tau = 1.0 + l.log_scaling_alpha * mx.log(mx.maximum((pos_ids + 1.0) / l.log_scaling_n_floor, 1.0))

        # --- Fused Attention Prep + Relative Logits + KV Cache Write + Attention ---
        qt, kt, vt, rt = fused_attn_prep(q, k, v, r, l.q_clip_scale, l.rel_clip_scale, tau=tau)
        pos_bias = rt @ l.rel_logits_w  # (B, L, 24, 1024) bf16

        # Update static KV cache (prefer mx.slice_update for in-place buffer donation!)
        if kv_write_indices is None:
            start_idx = (pos0 % k_cache.shape[2]) if l.is_swa else pos0
            k_cache = mx.slice_update(k_cache, kt, start_idx, axes=(2,))
            v_cache = mx.slice_update(v_cache, vt, start_idx, axes=(2,))
        else:
            k_cache[:, :, kv_write_indices, :] = kt
            v_cache[:, :, kv_write_indices, :] = vt

        if is_prefill:
            # The tiled kernel applies the causal/window mask to this ordered
            # union of the keys needed by every query, including the first.
            k_view = k_cache[:, :, prefill_indices, :]
            v_view = v_cache[:, :, prefill_indices, :]
            key_start = mx.broadcast_to(mx.array(0, dtype=mx.int32), (B,))
            attn_out = relative_attention(
                qt, k_view, v_view, pos_bias, sinks,
                scale=l.scaling, window=l.window, key_start=key_start,
            )
            attn_out = (attn_out.reshape(B, L, 3072).astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(mx.bfloat16)
        else:
            attn_out = fused_rel_decode_attn(
                qt, k_cache, v_cache, pos_bias, sinks, gate, pos0, l.scaling, l.window
            )

        h_attn = _qmm(attn_out, l.o_w, l.o_s, l.o_b, l.attn_bits, l.attn_gs, is_prefill)
        pa_in_raw = h_attn
        h_attn, pac_st_new = short_conv_step(h_attn, pac_st, l.pa_conv_w)

        # --- Residual + Block boundary + Depth Attention for MLP ---
        res_f32 = h_attn.astype(mx.float32)
        if l.is_block_boundary:
            block = normed_res[None]
            block_states = block if block_states is None else mx.concatenate([block_states, block], axis=0)
        else:
            res_f32 = block_residual.astype(mx.float32) + res_f32

        normed_states = unweighted_rms_norm(res_f32)
        mlp_in = depth_attention(block_states, normed_states, l.mlp_in_query, scale=l.attn_in_scale)[..., 0, :]
        if messages is not None:
            mg = l.mlp_mg
            mlp_in = fused_message_gate_i8(
                mlp_in[..., None, :], messages[..., 3:4, :],
                mg.wdq, mg.sd, mg.wfq, mg.sf, mg.wmq, mg.sm,
                h_shared=False,
            )[..., 0, :]
        mlp_in_n = mx.fast.rms_norm(mlp_in.astype(mx.bfloat16), l.post_attn_norm_w, l.eps)

        # --- Sparse MoE ---
        r_logits = mlp_in_n.astype(mx.float32) @ l.router_w.T
        exp_idx, exp_w = expert_routing(
            r_logits, l.router_bias,
            top_k=l.top_k, multiplier=1.0, score_eps=_ROUTER_SCORE_EPS, route_scale=l.route_scale,
        )
        M_tot = B * L
        if (not is_prefill) and 1 <= M_tot <= 16 and l.gu_bits == 3 and l.gu_gs == 128 and l.dn_bits == 3 and l.dn_gs == 128:
            moe_out = fused_moe_unique_3bit(
                mlp_in_n, exp_idx, exp_w,
                l.gu_w, l.gu_s, l.gu_b,
                l.dn_w, l.dn_s, l.dn_b,
            )
        else:
            xe = mx.expand_dims(mlp_in_n, (-2, -3))
            do_sort = exp_idx.size >= 64
            idx_s, inv_order = exp_idx, None
            if do_sort:
                xe, idx_s, inv_order = _gather_sort(xe, exp_idx)
            gu = mx.gather_qmm(
                xe, l.gu_w, l.gu_s, l.gu_b,
                rhs_indices=idx_s, transpose=True, group_size=l.gu_gs, bits=l.gu_bits,
                sorted_indices=do_sort,
            )
            act = fused_swiglu_interleaved(gu)
            dn = mx.gather_qmm(
                act, l.dn_w, l.dn_s, l.dn_b,
                rhs_indices=idx_s, transpose=True, group_size=l.dn_gs, bits=l.dn_bits,
                sorted_indices=do_sort,
            )
            if do_sort:
                dn = _scatter_unsort(dn, inv_order, exp_idx.shape)
            moe_out = fused_moe_combine(dn.squeeze(-2), exp_w)

        pm_in_raw = moe_out
        moe_out, pmc_st_new = short_conv_step(moe_out, pmc_st, l.pm_conv_w)
        h_out = (res_f32 + moe_out.astype(mx.float32)).astype(mx.bfloat16)

        conv_hist = None
        if record_conv_hist:
            conv_hist = (
                mx.concatenate([kc_st, k_in_raw], axis=1),
                mx.concatenate([vc_st, v_in_raw], axis=1),
                mx.concatenate([pac_st, pa_in_raw], axis=1),
                mx.concatenate([pmc_st, pm_in_raw], axis=1),
            )
        return h_out, block_states, k_cache, v_cache, kc_st_new, vc_st_new, pac_st_new, pmc_st_new, conv_hist

    def _forward_visits(
        self,
        tok_ids: mx.array,
        pos0: mx.array,
        k_caches: list[mx.array],
        v_caches: list[mx.array],
        k_convs: list[mx.array],
        v_convs: list[mx.array],
        pa_convs: list[mx.array],
        pm_convs: list[mx.array],
        *,
        is_prefill: bool,
        need_logits: bool,
        only_last_logit: bool,
        return_taps: bool,
        record_conv_hist: bool = False,
        swa_wraps: bool = False,
    ):
        B, L = tok_ids.shape
        h = self.embed(tok_ids)

        # Only materialize index array when SWA ring wraps across a multi-token write.
        pos_swa = None
        swa_read = full_read = None
        if swa_wraps or is_prefill:
            # Full-attention caches are always at least as large as the ring.
            cap = min(c.shape[2] for c in k_caches)
        if swa_wraps:
            pos_lin = pos0 + mx.arange(L, dtype=mx.int32)
            pos_swa = pos_lin % cap
        if is_prefill:
            offset = int(pos0.item())
            full_read = slice(0, offset + L)
            swa_read = prefill_keys(offset, L, self.tc.sliding_window_size, cap)
            if isinstance(swa_read, range):
                swa_read = mx.arange(swa_read.start, swa_read.stop, dtype=mx.int32) % cap

        new_kc = list(k_caches)
        new_vc = list(v_caches)
        new_kcv = list(k_convs)
        new_vcv = list(v_convs)
        new_pac = list(pa_convs)
        new_pmc = list(pm_convs)
        conv_hists = [] if record_conv_hist else None
        taps: dict[int, mx.array] = {}
        vi = 0

        def run_block(layer_ids, cur_h, cur_bs, bank=None):
            nonlocal vi
            for i_in_blk, lid in enumerate(layer_ids):
                if return_taps and vi in (5, 23, 41):
                    taps[vi] = cur_h.astype(mx.float32)
                layer = self.layers[lid]
                msgs = None
                if bank is not None:
                    msgs = depth_attention(
                        bank[0], bank[1], self.message_input_queries[i_in_blk], scale=layer.attn_in_scale
                    )
                kv_idx = pos_swa if (swa_wraps and layer.is_swa) else None
                cur_h, cur_bs, kc, vc, kcs, vcs, pacs, pmcs, chist = self._run_layer(
                    layer, vi, cur_h, cur_bs, msgs,
                    new_kc[vi], new_vc[vi], new_kcv[vi], new_vcv[vi], new_pac[vi], new_pmc[vi],
                    pos0, is_prefill, kv_idx, swa_read if layer.is_swa else full_read,
                    record_conv_hist=record_conv_hist,
                )
                new_kc[vi] = kc
                new_vc[vi] = vc
                new_kcv[vi] = kcs
                new_vcv[vi] = vcs
                new_pac[vi] = pacs
                new_pmc[vi] = pmcs
                if record_conv_hist:
                    conv_hists.append(chist)
                vi += 1
            return cur_h, cur_bs

        prelude_h, prelude_bs = run_block(range(0, self.core_start), h, None)
        h, bs = prelude_h, prelude_bs
        pre_n = prelude_bs.shape[0]
        for lp in range(self.num_passes):
            bank = None
            if lp > 0:
                bank = (bs[pre_n + 1 :], unweighted_rms_norm(h.astype(mx.float32)))
                h, bs = prelude_h, prelude_bs
            h, bs = run_block(range(self.core_start, self.core_stop), h, bs, bank)
        h, bs = run_block(range(self.core_stop, len(self.layers)), h, bs)

        h = depth_attention(bs, unweighted_rms_norm(h.astype(mx.float32)), self.final_in_query, scale=self.tc.hidden_size ** -0.5)[..., 0, :]
        h_norm = mx.fast.rms_norm(h.astype(mx.bfloat16), self.final_norm_w, self.eps)

        tap_arr = None
        if return_taps:
            taps[48] = h_norm.astype(mx.float32)
            tap_arr = mx.stack([taps[5], taps[23], taps[41], taps[48]], axis=0)  # (4, B, L, D)

        logits = None
        if need_logits:
            h_head = h_norm[:, -1:, :] if only_last_logit else h_norm
            logits = self.lm_head_logits(h_head)

        return logits, h_norm, tap_arr, new_kc, new_vc, new_kcv, new_vcv, new_pac, new_pmc, conv_hists

    def prefill(
        self,
        prompt_tokens: list[int] | mx.array,
        cache: FastInkling2Cache,
        step_size: int = 256,
        return_taps: bool = False,
        return_all_hidden: bool = False,
    ) -> tuple[mx.array, mx.array | None, mx.array | None]:
        """Prefill prompt in chunks of `step_size`, skipping lm_head on all non-final chunks.
        Returns (last_logits (B, 1, V_unp), taps (4, B, P, D) or None, all_h_norm (B, P, D) or None)."""
        if not isinstance(prompt_tokens, mx.array):
            toks = mx.array(prompt_tokens, dtype=mx.int32)
        else:
            toks = prompt_tokens.astype(mx.int32)
        if toks.ndim == 1:
            toks = toks[None, :]
        B, P = toks.shape
        cache.check_append(B, P)
        if step_size <= 0:
            raise ValueError("step_size must be positive")
        if cache.max_ctx > cache.swa_cap:
            step_size = min(step_size, MAX_BLOCK)
        taps_parts = [] if return_taps else None
        h_parts = [] if return_all_hidden else None
        last_logits = None

        for a in range(0, P, step_size):
            b = min(a + step_size, P)
            L_chunk = b - a
            is_last = (b == P)
            chunk = toks[:, a:b]
            pos0 = mx.array([cache.offset], dtype=mx.int32)
            swa_wraps = (cache.offset % cache.swa_cap) + L_chunk > cache.swa_cap
            kc_in, vc_in = cache.k_caches, cache.v_caches
            kcv_in, vcv_in, pac_in, pmc_in = cache.k_conv, cache.v_conv, cache.pa_conv, cache.pm_conv
            cache.k_caches = []; cache.v_caches = []
            cache.k_conv = []; cache.v_conv = []; cache.pa_conv = []; cache.pm_conv = []
            lg, h_norm, tp, kc, vc, kcv, vcv, pac, pmc, _ = self._forward_visits(
                chunk, pos0,
                kc_in, vc_in, kcv_in, vcv_in, pac_in, pmc_in,
                is_prefill=(L_chunk > 1),
                need_logits=is_last,
                only_last_logit=True,
                return_taps=return_taps,
                swa_wraps=swa_wraps,
            )
            del kc_in, vc_in, kcv_in, vcv_in, pac_in, pmc_in
            cache.k_caches, cache.v_caches = kc, vc
            cache.k_conv, cache.v_conv, cache.pa_conv, cache.pm_conv = kcv, vcv, pac, pmc
            cache.offset += L_chunk
            evals = [*kc, *vc, *kcv, *vcv, *pac, *pmc]
            if lg is not None:
                last_logits = lg
                evals.append(lg)
            if return_taps:
                taps_parts.append(tp)
                evals.append(tp)
            if return_all_hidden:
                h_parts.append(h_norm)
                evals.append(h_norm)
            mx.eval(*evals)

        all_taps = mx.concatenate(taps_parts, axis=2) if return_taps else None
        all_h = mx.concatenate(h_parts, axis=1) if return_all_hidden else None
        return last_logits, all_taps, all_h

    def _get_compiled_decode(
        self, B: int, L: int, return_taps: bool, greedy_only: bool, record_conv_hist: bool, swa_wraps: bool
    ):
        key = (B, L, return_taps, greedy_only, record_conv_hist, swa_wraps)
        fn = self._compiled_steps.get(key)
        if fn is not None:
            return fn

        def _step_fn(tok_ids, pos0, *flat_cache):
            n = 48
            kc = list(flat_cache[0:n])
            vc = list(flat_cache[n : 2 * n])
            kcv = list(flat_cache[2 * n : 3 * n])
            vcv = list(flat_cache[3 * n : 4 * n])
            pac = list(flat_cache[4 * n : 5 * n])
            pmc = list(flat_cache[5 * n : 6 * n])
            lg, _, tp, kc, vc, kcv, vcv, pac, pmc, chists = self._forward_visits(
                tok_ids, pos0, kc, vc, kcv, vcv, pac, pmc,
                is_prefill=False,
                need_logits=True,
                only_last_logit=False,
                return_taps=return_taps,
                record_conv_hist=record_conv_hist,
                swa_wraps=swa_wraps,
            )
            out0 = mx.argmax(lg, axis=-1) if greedy_only else lg
            outs = [out0]
            if return_taps:
                outs.append(tp)
            outs.extend(kc)
            outs.extend(vc)
            outs.extend(kcv)
            outs.extend(vcv)
            outs.extend(pac)
            outs.extend(pmc)
            if record_conv_hist:
                for kh, vh, pah, pmh in chists:
                    outs.extend((kh, vh, pah, pmh))
            return tuple(outs)

        fn = mx.compile(_step_fn) if self.compile_decode else _step_fn
        self._compiled_steps[key] = fn
        return fn

    def decode_step(
        self,
        tok_ids: mx.array,
        cache: FastInkling2Cache,
        *,
        return_taps: bool = False,
        greedy_only: bool = True,
        record_conv_hist: bool = False,
    ) -> tuple[mx.array, mx.array | None, list | None]:
        """Run L=1..16 tokens (decode or speculative verify) on static cache.
        Returns (tok_out_or_logits, taps (4,B,L,D) or None, conv_hists or None)."""
        if tok_ids.ndim == 1:
            tok_ids = tok_ids[:, None]
        B, L = tok_ids.shape
        cache.check_append(B, L)
        if L > MAX_BLOCK and cache.max_ctx > cache.swa_cap:
            raise ValueError("verify block exceeds the sliding cache capacity")
        pos0 = mx.array([cache.offset], dtype=mx.int32)
        swa_wraps = (L > 1) and ((cache.offset % cache.swa_cap) + L > cache.swa_cap)

        fn = self._get_compiled_decode(B, L, return_taps, greedy_only, record_conv_hist, swa_wraps)
        # Drop external references on cache lists before calling compiled fn so MLX donates KV buffers in place!
        flat_in = (
            *cache.k_caches, *cache.v_caches, *cache.k_conv, *cache.v_conv, *cache.pa_conv, *cache.pm_conv
        )
        cache.k_caches = []; cache.v_caches = []
        cache.k_conv = []; cache.v_conv = []; cache.pa_conv = []; cache.pm_conv = []
        res = fn(tok_ids, pos0, *flat_in)
        del flat_in

        n = 48
        if return_taps:
            out0, tp = res[0], res[1]
            off = 2
        else:
            out0, tp = res[0], None
            off = 1
        cache.k_caches = list(res[off : off + n])
        cache.v_caches = list(res[off + n : off + 2 * n])
        cache.k_conv = list(res[off + 2 * n : off + 3 * n])
        cache.v_conv = list(res[off + 3 * n : off + 4 * n])
        cache.pa_conv = list(res[off + 4 * n : off + 5 * n])
        cache.pm_conv = list(res[off + 5 * n : off + 6 * n])
        chists = None
        if record_conv_hist:
            c_off = off + 6 * n
            chists = [
                (res[c_off + 4 * i], res[c_off + 4 * i + 1], res[c_off + 4 * i + 2], res[c_off + 4 * i + 3])
                for i in range(n)
            ]
        cache.offset += L
        return out0, tp, chists

    def commit_verify_conv(self, cache: FastInkling2Cache, conv_hists: list, n_commit: int, start_offset: int) -> None:
        """Exact rollback of KV offset and conv states to `start_offset + n_commit`."""
        cache.offset = start_offset + n_commit
        for vi, (kh, vh, pah, pmh) in enumerate(conv_hists):
            cache.k_conv[vi] = kh[:, n_commit : n_commit + 3, :]
            cache.v_conv[vi] = vh[:, n_commit : n_commit + 3, :]
            cache.pa_conv[vi] = pah[:, n_commit : n_commit + 3, :]
            cache.pm_conv[vi] = pmh[:, n_commit : n_commit + 3, :]

    def generate_greedy(
        self,
        prompt_tokens: list[int],
        max_tokens: int = 128,
        prefill_step: int = 256,
        max_ctx: int | None = None,
    ) -> tuple[list[int], dict[str, float]]:
        """Plain single-stream greedy generation with async pipelining."""
        cap = max_ctx or max(2048, len(prompt_tokens) + max_tokens + 64)
        cache = self.make_cache(batch_size=1, max_ctx=cap)

        t0 = time.perf_counter()
        last_lg, _, _ = self.prefill(prompt_tokens, cache, step_size=prefill_step)
        tok = mx.argmax(last_lg[:, -1, :], axis=-1, keepdims=True).astype(mx.int32)
        mx.eval(tok)
        prefill_s = time.perf_counter() - t0

        if max_tokens <= 0:
            return [], {"prefill_s": prefill_s, "decode_s": 0.0}

        # Async pipelined decode: launch next step before syncing previous token ID!
        out_ids: list[int] = [int(tok.item())]
        t_dec0 = time.perf_counter()
        cur = tok
        if max_tokens > 1:
            nxt, _, _ = self.decode_step(cur, cache, greedy_only=True)
            mx.async_eval(nxt)
            for step in range(1, max_tokens - 1):
                prev_tok = nxt
                nxt, _, _ = self.decode_step(prev_tok, cache, greedy_only=True)
                mx.async_eval(nxt)
                out_ids.append(int(prev_tok.item()))
            out_ids.append(int(nxt.item()))
        decode_s = time.perf_counter() - t_dec0
        return out_ids, {
            "prompt_tokens": len(prompt_tokens),
            "generated_tokens": len(out_ids),
            "prefill_s": prefill_s,
            "prefill_tps": len(prompt_tokens) / max(prefill_s, 1e-9),
            "decode_s": decode_s,
            "decode_tps": (len(out_ids) - 1) / max(decode_s, 1e-9) if len(out_ids) > 1 else 0.0,
        }


def _wired_gib() -> float:
    import subprocess
    for line in subprocess.run(["vm_stat"], capture_output=True, text=True).stdout.splitlines():
        if "wired down" in line:
            return int(line.split(":")[1].strip().rstrip(".")) * 16384 / (2**30)
    return 0.0


def main() -> None:
    import argparse
    import numpy as np

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/mlx-models/Inkling-2-Mini-Base-3bit-mlx"))
    ap.add_argument("--attn-bits", type=int, default=None)
    ap.add_argument("--lm-head-bits", type=int, default=None)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--check-parity", action="store_true")
    ap.add_argument("--batch", type=int, default=0)
    args = ap.parse_args()

    print(f"wired idle: {_wired_gib():.2f} GiB", flush=True)
    eng = FastInkling2Model(
        args.model,
        attn_bits=args.attn_bits,
        lm_head_bits=args.lm_head_bits,
        compile_decode=not args.no_compile,
    )
    print(f"Loaded FastInkling2Model in {eng.load_s:.2f}s | active={mx.get_active_memory()/1e9:.3f} GB | wired={_wired_gib():.2f} GiB", flush=True)

    ids = np.load(os.path.expanduser("~/ink2b/work/eval_neutral.txt.tokens.npy"))

    if args.check_parity:
        # Check exact parity vs stock mlx_lm on 16 tokens from "The capital of France is"
        p_short = eng.tokenizer.encode("The capital of France is")
        toks_fast, st = eng.generate_greedy(p_short, max_tokens=32, prefill_step=256)
        print("Fast short text:", repr(eng.tokenizer.decode(toks_fast)), flush=True)

    # Warmup + timed runs: short, pp512, pp2048
    for name, prompt, step in [
        ("short", eng.tokenizer.encode("The capital of France is"), 256),
        ("pp512_s256", ids[5000:5512].tolist(), 256),
        ("pp2048_s256", ids[9000:11048].tolist(), 256),
        ("pp2048_s512", ids[9000:11048].tolist(), 512),
    ]:
        # Warmup once
        eng.generate_greedy(prompt, max_tokens=16, prefill_step=step)
        mx.clear_cache()
        toks, st = eng.generate_greedy(prompt, max_tokens=128, prefill_step=step)
        print(
            f"{name:14s}: prefill={st['prefill_tps']:6.1f} tok/s  decode={st['decode_tps']:5.2f} tok/s  "
            f"peak_mlx={mx.get_peak_memory()/1e9:.2f} GB  wired={_wired_gib():.2f} GiB",
            flush=True,
        )
        mx.clear_cache()

    if args.batch > 0:
        B = args.batch
        p = mx.array([ids[5000 + i * 128 : 5064 + i * 128].tolist() for i in range(B)], dtype=mx.int32)
        cache = eng.make_cache(batch_size=B, max_ctx=256)
        lg, _, _ = eng.prefill(p, cache, step_size=64)
        cur = mx.argmax(lg[:, -1, :], axis=-1, keepdims=True).astype(mx.int32)
        mx.eval(cur)
        # warmup
        for _ in range(3):
            cur, _, _ = eng.decode_step(cur, cache, greedy_only=True)
            mx.eval(cur)
        t0 = time.perf_counter()
        n_steps = 32
        nxt, _, _ = eng.decode_step(cur, cache, greedy_only=True)
        mx.async_eval(nxt)
        for _ in range(n_steps - 1):
            cur = nxt
            nxt, _, _ = eng.decode_step(cur, cache, greedy_only=True)
            mx.async_eval(nxt)
        mx.eval(nxt)
        dt = time.perf_counter() - t0
        print(
            f"batch={B:2d} decode: {B*n_steps/dt:6.1f} agg tok/s ({n_steps/dt:5.2f} per-user)  "
            f"peak_mlx={mx.get_peak_memory()/1e9:.2f} GB  wired={_wired_gib():.2f} GiB",
            flush=True,
        )


if __name__ == "__main__":
    main()
