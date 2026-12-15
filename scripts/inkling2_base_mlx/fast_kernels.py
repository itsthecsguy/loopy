"""Fused Metal kernels (via mx.fast.metal_kernel) for fast Inkling 2 Mini on MLX.

Each kernel eliminates dozens of unfused MLX ops per layer visit while staying
100% compatible with static-shape mx.compile and zero-copy speculative rollback.
"""

from __future__ import annotations

import math
import mlx.core as mx


# ---------------------------------------------------------------------------
# 1. Fused ShortConvolution (K=4) -> (out, next_state)
# ---------------------------------------------------------------------------
_SHORT_CONV_SRC = """
    uint d = thread_position_in_grid.x;
    uint b = thread_position_in_grid.y;
    if (d >= D || b >= B) return;

    float w0 = float(weight[d * 4u + 0u]);
    float w1 = float(weight[d * 4u + 1u]);
    float w2 = float(weight[d * 4u + 2u]);
    float w3 = float(weight[d * 4u + 3u]);

    size_t st_base = size_t(b) * 3u * D + d;
    float s0 = float(state[st_base + 0u * D]);
    float s1 = float(state[st_base + 1u * D]);
    float s2 = float(state[st_base + 2u * D]);

    const float inv_scale = 0.4472135954999579f; // 1 / sqrt(5)
    size_t x_base = size_t(b) * L * D + d;
    for (uint l = 0u; l < L; ++l) {
        float xl = float(x[x_base + size_t(l) * D]);
        float acc = fma(w0, s0, fma(w1, s1, fma(w2, s2, fma(w3, xl, xl))));
        out[x_base + size_t(l) * D] = bfloat16_t(acc * inv_scale);
        s0 = s1;
        s1 = s2;
        s2 = xl;
    }
    next_state[st_base + 0u * D] = bfloat16_t(s0);
    next_state[st_base + 1u * D] = bfloat16_t(s1);
    next_state[st_base + 2u * D] = bfloat16_t(s2);
"""

_short_conv_kernel = mx.fast.metal_kernel(
    name="ink2_fast_short_conv",
    input_names=["x", "state", "weight"],
    output_names=["out", "next_state"],
    source=_SHORT_CONV_SRC,
)


def short_conv_step(x: mx.array, state: mx.array, weight: mx.array) -> tuple[mx.array, mx.array]:
    """x: (B, L, D) bf16, state: (B, 3, D) bf16, weight: (D, 4) f32/bf16.
    Returns (out: (B, L, D) bf16, next_state: (B, 3, D) bf16)."""
    B, L, D = x.shape
    gx = ((D + 255) // 256) * 256
    return _short_conv_kernel(
        inputs=[x, state, weight],
        template=[("B", B), ("L", L), ("D", D)],
        grid=(gx, B, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(B, L, D), (B, 3, D)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )


# ---------------------------------------------------------------------------
# 2. Fused DynamicShortConvolution (K=4, H=8, HD=128) -> (out, next_state)
# ---------------------------------------------------------------------------
_DYN_SHORT_CONV_SRC = """
    uint d = thread_position_in_grid.x;
    uint b = thread_position_in_grid.y;
    if (d >= D || b >= B) return;

    uint h = d / HD;
    // static_w layout: (4, D), lag 0..3
    float sw0 = float(static_w[0u * D + d]);
    float sw1 = float(static_w[1u * D + d]);
    float sw2 = float(static_w[2u * D + d]);
    float sw3 = float(static_w[3u * D + d]);

    size_t st_base = size_t(b) * 3u * D + d;
    float s0 = float(state[st_base + 0u * D]); // oldest (lag 3)
    float s1 = float(state[st_base + 1u * D]); // lag 2
    float s2 = float(state[st_base + 2u * D]); // lag 1

    const float inv_scale = 0.3333333333333333f; // 1 / sqrt(2*4 + 1) = 1/3
    size_t x_base = size_t(b) * L * D + d;
    size_t dw_base = size_t(b) * L * H * 4u + h * 4u;
    for (uint l = 0u; l < L; ++l) {
        float xl = float(x[x_base + size_t(l) * D]);
        size_t dwo = dw_base + size_t(l) * H * 4u;
        float w0 = sw0 + float(dyn_w[dwo + 0u]); // lag 0 -> xl
        float w1 = sw1 + float(dyn_w[dwo + 1u]); // lag 1 -> s2
        float w2 = sw2 + float(dyn_w[dwo + 2u]); // lag 2 -> s1
        float w3 = sw3 + float(dyn_w[dwo + 3u]); // lag 3 -> s0
        float acc = fma(w0, xl, fma(w1, s2, fma(w2, s1, fma(w3, s0, xl))));
        out[x_base + size_t(l) * D] = bfloat16_t(acc * inv_scale);
        s0 = s1;
        s1 = s2;
        s2 = xl;
    }
    next_state[st_base + 0u * D] = bfloat16_t(s0);
    next_state[st_base + 1u * D] = bfloat16_t(s1);
    next_state[st_base + 2u * D] = bfloat16_t(s2);
"""

_dyn_short_conv_kernel = mx.fast.metal_kernel(
    name="ink2_fast_dyn_short_conv",
    input_names=["x", "dyn_w", "state", "static_w"],
    output_names=["out", "next_state"],
    source=_DYN_SHORT_CONV_SRC,
)


def dyn_short_conv_step(
    x: mx.array, dyn_w: mx.array, state: mx.array, static_w: mx.array, num_heads: int = 8
) -> tuple[mx.array, mx.array]:
    """x: (B, L, D) bf16, dyn_w: (B, L, H*4) bf16, state: (B, 3, D) bf16, static_w: (4, D) bf16."""
    B, L, D = x.shape
    HD = D // num_heads
    gx = ((D + 255) // 256) * 256
    return _dyn_short_conv_kernel(
        inputs=[x, dyn_w, state, static_w],
        template=[("B", B), ("L", L), ("D", D), ("H", num_heads), ("HD", HD)],
        grid=(gx, B, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(B, L, D), (B, 3, D)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )


# ---------------------------------------------------------------------------
# 3. Fused MessageGate (int8 per-row quantized weights, supports G gates at once)
#    Stage A: fused unweighted_rms_norm(h), unweighted_rms_norm(msg) + down_proj -> z (N, G, 64) f32
#    Stage B: fused forget_proj(z), msg_proj(z), tanh, (1-fg)*h + mg*msg -> out (N, G, D) bf16
# ---------------------------------------------------------------------------
def quantize_i8_per_row(w: mx.array) -> tuple[mx.array, mx.array]:
    """Symmetric per-row int8 quantization: w (..., cols) -> (q int8, scale f32)."""
    wf = w.astype(mx.float32)
    amax = mx.maximum(mx.max(mx.abs(wf), axis=-1), 1e-8)
    scale = amax / 127.0
    q = mx.clip(mx.round(wf / scale[..., None]), -127.0, 127.0).astype(mx.int8)
    return q, scale


_MSG_GATE_DOWN_SRC = """
    // Grid: (128 * (R/4), N, G) -> 4 simdgroups per TG, each simdgroup computes 1 rank row r.
    // h: (N, H_G, D) bf16 (H_G is 1 if shared across G gates else G), msg: (N, G, D) f32/bf16
    // w_down_q: (G, R, 2*D) int8, s_down: (G, R) f32
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    uint tid = thread_position_in_threadgroup.x;
    uint r = threadgroup_position_in_grid.x * 4u + sg;
    uint n = threadgroup_position_in_grid.y;
    uint g = threadgroup_position_in_grid.z;
    if (r >= R || n >= N || g >= G) return;

    uint hg = (H_SHARED != 0) ? 0u : g;
    device const bfloat16_t* hp = h + (size_t(n) * (H_SHARED != 0 ? 1u : G) + hg) * D;
    device const float* mp = msg + (size_t(n) * G + g) * D;

    // Compute inv_rms(h) and inv_rms(msg) cooperatively across 128 threads in TG.
    threadgroup float tg_sh[4];
    threadgroup float tg_sm[4];
    float sh_loc = 0.0f;
    float sm_loc = 0.0f;
    for (uint i = tid; i < D; i += 128u) {
        float hv = float(hp[i]);
        float mv = mp[i];
        sh_loc = fma(hv, hv, sh_loc);
        sm_loc = fma(mv, mv, sm_loc);
    }
    sh_loc = simd_sum(sh_loc);
    sm_loc = simd_sum(sm_loc);
    if (lane == 0u) {
        tg_sh[sg] = sh_loc;
        tg_sm[sg] = sm_loc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_h = rsqrt((tg_sh[0] + tg_sh[1] + tg_sh[2] + tg_sh[3]) / float(D) + 1e-6f);
    float inv_m = rsqrt((tg_sm[0] + tg_sm[1] + tg_sm[2] + tg_sm[3]) / float(D) + 1e-6f);

    // Dot normalized [h, msg] with w_down_q[g, r, 0..2D]
    device const int8_t* wrow = w_down_q + (size_t(g) * R + r) * (2u * D);
    device const int8_t* wrow_m = wrow + D;
    float acc_h = 0.0f;
    float acc_m = 0.0f;
    // D = 2304 -> 576 char4s -> 18 iterations across 32 lanes
    for (uint k = lane * 4u; k < D; k += 128u) {
        char4 wh = *(device const char4*)(wrow + k);
        char4 wm = *(device const char4*)(wrow_m + k);
        float4 hv = float4(float(hp[k]), float(hp[k + 1u]), float(hp[k + 2u]), float(hp[k + 3u]));
        float4 mv = *(device const float4*)(mp + k);
        acc_h += float(wh.x) * hv.x + float(wh.y) * hv.y + float(wh.z) * hv.z + float(wh.w) * hv.w;
        acc_m += float(wm.x) * mv.x + float(wm.y) * mv.y + float(wm.z) * mv.z + float(wm.w) * mv.w;
    }
    float dot = simd_sum(acc_h * inv_h + acc_m * inv_m);
    if (lane == 0u) {
        z[(size_t(n) * G + g) * R + r] = dot * s_down[g * R + r];
    }
"""

_msg_gate_down_kernel = mx.fast.metal_kernel(
    name="ink2_fast_msg_gate_down",
    input_names=["h", "msg", "w_down_q", "s_down"],
    output_names=["z"],
    source=_MSG_GATE_DOWN_SRC,
)

_MSG_GATE_APPLY_SRC = """
    // Grid: (128 * (D/32), N, G). 4 lanes per output dim d -> 32 dims per TG of 128 threads.
    // w_f_q, w_m_q: (G, D, R) int8, s_f, s_m: (G, D) f32, z: (N, G, R) f32
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint n = threadgroup_position_in_grid.y;
    uint g = threadgroup_position_in_grid.z;
    if (n >= N || g >= G) return;

    threadgroup float sz[R];
    device const float* zp = z + (size_t(n) * G + g) * R;
    if (tid < R) sz[tid] = zp[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint d = threadgroup_position_in_grid.x * 32u + (tid >> 2);
    uint sub = tid & 3u; // 0..3, each handles 16 of R=64 (4 char4s)
    if (d >= D) return;

    device const int8_t* wf = w_f_q + (size_t(g) * D + d) * R + sub * 16u;
    device const int8_t* wm = w_m_q + (size_t(g) * D + d) * R + sub * 16u;
    float af = 0.0f;
    float am = 0.0f;
    for (uint j = 0u; j < 16u; j += 4u) {
        char4 qf = *(device const char4*)(wf + j);
        char4 qm = *(device const char4*)(wm + j);
        uint k = sub * 16u + j;
        float z0 = sz[k], z1 = sz[k + 1u], z2 = sz[k + 2u], z3 = sz[k + 3u];
        af += float(qf.x) * z0 + float(qf.y) * z1 + float(qf.z) * z2 + float(qf.w) * z3;
        am += float(qm.x) * z0 + float(qm.y) * z1 + float(qm.z) * z2 + float(qm.w) * z3;
    }
    af += simd_shuffle_xor(af, 1u);
    af += simd_shuffle_xor(af, 2u);
    am += simd_shuffle_xor(am, 1u);
    am += simd_shuffle_xor(am, 2u);

    if (sub == 0u) {
        uint hg = (H_SHARED != 0) ? 0u : g;
        float hv = float(h[(size_t(n) * (H_SHARED != 0 ? 1u : G) + hg) * D + d]);
        float mv = msg[(size_t(n) * G + g) * D + d];
        float fg = tanh(af * s_f[g * D + d]);
        float mg = tanh(am * s_m[g * D + d]);
        out[(size_t(n) * G + g) * D + d] = (1.0f - fg) * hv + mg * mv;
    }
"""

_msg_gate_apply_kernel = mx.fast.metal_kernel(
    name="ink2_fast_msg_gate_apply",
    input_names=["h", "msg", "z", "w_f_q", "s_f", "w_m_q", "s_m"],
    output_names=["out"],
    source=_MSG_GATE_APPLY_SRC,
)


def fused_message_gate_i8(
    h: mx.array,
    msg: mx.array,
    w_down_q: mx.array,
    s_down: mx.array,
    w_f_q: mx.array,
    s_f: mx.array,
    w_m_q: mx.array,
    s_m: mx.array,
    h_shared: bool = False,
) -> mx.array:
    """Applies G=1 or G=3 message gates in 2 fused int8 Metal kernels.
    h: (..., 1, D) bf16 if h_shared else (..., G, D) bf16.
    msg: (..., G, D) f32.
    Returns (..., G, D) f32 (matches reference MessageGate float32 output)."""
    orig_prefix = msg.shape[:-2]
    G, D = msg.shape[-2], msg.shape[-1]
    R = w_down_q.shape[1]
    N = msg.size // (G * D)
    h_flat = h.reshape(N, 1 if h_shared else G, D).astype(mx.bfloat16)
    m_flat = msg.reshape(N, G, D).astype(mx.float32)

    if N >= 16:
        # Prefill / large-batch path: hardware-tiled MMA instead of 1-token scalar Metal kernel.
        hf = h_flat.astype(mx.float32)
        hn = hf * mx.rsqrt(mx.mean(hf * hf, axis=-1, keepdims=True) + 1e-6)
        mn = m_flat * mx.rsqrt(mx.mean(m_flat * m_flat, axis=-1, keepdims=True) + 1e-6)
        if h_shared and G > 1:
            hn = mx.broadcast_to(hn, m_flat.shape)
        x = mx.concatenate([hn, mn], axis=-1).astype(mx.bfloat16).transpose(1, 0, 2)  # (G, N, 2D)
        wd = w_down_q.astype(mx.bfloat16) * s_down[:, :, None].astype(mx.bfloat16)
        wf = w_f_q.astype(mx.bfloat16) * s_f[:, :, None].astype(mx.bfloat16)
        wm = w_m_q.astype(mx.bfloat16) * s_m[:, :, None].astype(mx.bfloat16)
        z = mx.matmul(x, wd.swapaxes(-1, -2))  # (G, N, R) bf16
        fg = mx.tanh(mx.matmul(z, wf.swapaxes(-1, -2)).astype(mx.float32)).transpose(1, 0, 2)
        mg = mx.tanh(mx.matmul(z, wm.swapaxes(-1, -2)).astype(mx.float32)).transpose(1, 0, 2)
        out = (1.0 - fg) * hf + mg * m_flat
        return out.reshape(*orig_prefix, G, D)

    z = _msg_gate_down_kernel(
        inputs=[h_flat, m_flat, w_down_q, s_down],
        template=[("N", N), ("G", G), ("D", D), ("R", R), ("H_SHARED", 1 if h_shared else 0)],
        grid=((R // 4) * 128, N, G),
        threadgroup=(128, 1, 1),
        output_shapes=[(N, G, R)],
        output_dtypes=[mx.float32],
    )[0]
    out = _msg_gate_apply_kernel(
        inputs=[h_flat, m_flat, z, w_f_q, s_f, w_m_q, s_m],
        template=[("N", N), ("G", G), ("D", D), ("R", R), ("H_SHARED", 1 if h_shared else 0)],
        grid=(((D + 31) // 32) * 128, N, G),
        threadgroup=(128, 1, 1),
        output_shapes=[(N, G, D)],
        output_dtypes=[mx.float32],
    )[0]
    return out.reshape(*orig_prefix, G, D)


# ---------------------------------------------------------------------------
# 4. Fused Attention Prep: L2Clip(Q*q_scale)*tau, L2Clip(K), RMSNorm(V), L2Clip(R*r_scale)*tau
#    Also outputs transposed (B, H, L, HD) directly!
# ---------------------------------------------------------------------------
_ATTN_PREP_SRC = """
    // Grid: (32 * 64, B * L, 1), TG: (32, 1, 1). 1 simdgroup per head:
    // hid 0..23 -> Q (24 heads, HD=128)
    // hid 24..31 -> K (8 heads, HD=128)
    // hid 32..39 -> V (8 heads, HD=128)
    // hid 40..63 -> R (24 heads, DR=16)
    uint hid = threadgroup_position_in_grid.x;
    uint bl = threadgroup_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    uint b = bl / L;
    uint l = bl % L;
    if (b >= B) return;

    const float qk_clip = 22.627416997969522f;
    const float rel_clip = 8.0f;
    float tval = (HAS_TAU != 0) ? tau[l] : 1.0f;

    if (hid < 24u) {
        uint h = hid;
        size_t in_off = (size_t(bl) * 24u + h) * 128u + lane * 4u;
        size_t sc_off = size_t(h) * 128u + lane * 4u;
        float4 qv = float4(
            float(q_in[in_off + 0u]) * float(q_scale[sc_off + 0u]),
            float(q_in[in_off + 1u]) * float(q_scale[sc_off + 1u]),
            float(q_in[in_off + 2u]) * float(q_scale[sc_off + 2u]),
            float(q_in[in_off + 3u]) * float(q_scale[sc_off + 3u]));
        float ss = simd_sum(dot(qv, qv));
        float mult = min(qk_clip / (sqrt(ss) + 1e-6f), 1.0f) * tval;
        qv *= mult;
        size_t out_off = ((size_t(b) * 24u + h) * L + l) * 128u + lane * 4u;
        q_out[out_off + 0u] = bfloat16_t(qv.x);
        q_out[out_off + 1u] = bfloat16_t(qv.y);
        q_out[out_off + 2u] = bfloat16_t(qv.z);
        q_out[out_off + 3u] = bfloat16_t(qv.w);
    } else if (hid < 32u) {
        uint h = hid - 24u;
        size_t in_off = (size_t(bl) * 8u + h) * 128u + lane * 4u;
        float4 kv = float4(
            float(k_in[in_off + 0u]), float(k_in[in_off + 1u]),
            float(k_in[in_off + 2u]), float(k_in[in_off + 3u]));
        float ss = simd_sum(dot(kv, kv));
        float mult = min(qk_clip / (sqrt(ss) + 1e-6f), 1.0f);
        kv *= mult;
        size_t out_off = ((size_t(b) * 8u + h) * L + l) * 128u + lane * 4u;
        k_out[out_off + 0u] = bfloat16_t(kv.x);
        k_out[out_off + 1u] = bfloat16_t(kv.y);
        k_out[out_off + 2u] = bfloat16_t(kv.z);
        k_out[out_off + 3u] = bfloat16_t(kv.w);
    } else if (hid < 40u) {
        uint h = hid - 32u;
        size_t in_off = (size_t(bl) * 8u + h) * 128u + lane * 4u;
        float4 vv = float4(
            float(v_in[in_off + 0u]), float(v_in[in_off + 1u]),
            float(v_in[in_off + 2u]), float(v_in[in_off + 3u]));
        float ss = simd_sum(dot(vv, vv));
        float inv = rsqrt(ss * (1.0f / 128.0f) + 1e-6f);
        vv *= inv;
        size_t out_off = ((size_t(b) * 8u + h) * L + l) * 128u + lane * 4u;
        v_out[out_off + 0u] = bfloat16_t(vv.x);
        v_out[out_off + 1u] = bfloat16_t(vv.y);
        v_out[out_off + 2u] = bfloat16_t(vv.z);
        v_out[out_off + 3u] = bfloat16_t(vv.w);
    } else {
        uint h = hid - 40u;
        float rv = 0.0f;
        if (lane < 16u) {
            size_t in_off = (size_t(bl) * 24u + h) * 16u + lane;
            size_t sc_off = size_t(h) * 16u + lane;
            rv = float(r_in[in_off]) * float(r_scale[sc_off]);
        }
        float ss = simd_sum(rv * rv);
        if (lane < 16u) {
            float mult = min(rel_clip / (sqrt(ss) + 1e-6f), 1.0f) * tval;
            size_t out_off = (size_t(bl) * 24u + h) * 16u + lane;
            r_out[out_off] = bfloat16_t(rv * mult);
        }
    }
"""

_attn_prep_kernel = mx.fast.metal_kernel(
    name="ink2_fast_attn_prep",
    input_names=["q_in", "k_in", "v_in", "r_in", "q_scale", "r_scale", "tau"],
    output_names=["q_out", "k_out", "v_out", "r_out"],
    source=_ATTN_PREP_SRC,
)


def fused_attn_prep(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    r: mx.array,
    q_scale: mx.array,
    r_scale: mx.array,
    tau: mx.array | None = None,
    qk_clip: float = 22.627416997969522,
    rel_clip: float = 8.0,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Returns (q (B,24,L,128), k (B,8,L,128), v (B,8,L,128), r (B,L,24,16)) bf16."""
    B, L, _ = q.shape
    has_tau = tau is not None
    tau_arr = tau.reshape(L).astype(mx.float32) if has_tau else mx.ones((L,), dtype=mx.float32)
    return _attn_prep_kernel(
        inputs=[q, k, v, r, q_scale, r_scale, tau_arr],
        template=[
            ("B", B),
            ("L", L),
            ("HAS_TAU", 1 if has_tau else 0),
        ],
        grid=(32 * 64, B * L, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(B, 24, L, 128), (B, 8, L, 128), (B, 8, L, 128), (B, L, 24, 16)],
        output_dtypes=[mx.bfloat16, mx.bfloat16, mx.bfloat16, mx.bfloat16],
    )


# ---------------------------------------------------------------------------
# 5. Fused Relative-Bias Decode & Verify Attention + Sigmoid Output Gate
#    GQA-grouped (3 Q heads share 1 KV load = 3x less KV DRAM traffic!) +
#    Split-K (4 splits for small B*L to saturate all 20 M4 Pro GPU cores).
# ---------------------------------------------------------------------------
_REL_DECODE_ATTN_GQA1_SRC = """
    // Single-pass GQA-grouped kernel (SPLIT_K == 1).
    // Grid: (128 * 8, L, B), TG: (128, 1, 1) -> 1 TG per KV head (handles all 3 Q heads!).
    uint kvh = threadgroup_position_in_grid.x;
    uint l = threadgroup_position_in_grid.y;
    uint b = threadgroup_position_in_grid.z;
    uint tid = thread_position_in_threadgroup.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    if (kvh >= 8u || l >= L || b >= B) return;

    uint h0 = kvh * 3u;
    int qpos = q_pos0[0] + int(l);
    int p_start = (WINDOW > 0 && qpos >= WINDOW) ? (qpos - WINDOW + 1) : 0;
    int p_end = qpos;

    const float inv_sqrt_hd = 0.08838834764831845f;
    const float LOG2E = 1.4426950408889634f;

    size_t q_base = ((size_t(b) * 24u + h0) * L + l) * 128u + lane * 4u;
    size_t q_h_stride = size_t(L) * 128u;
    float4 q0 = float4(float(q[q_base]), float(q[q_base+1u]), float(q[q_base+2u]), float(q[q_base+3u])) * inv_sqrt_hd;
    size_t q1_off = q_base + q_h_stride;
    float4 q1 = float4(float(q[q1_off]), float(q[q1_off+1u]), float(q[q1_off+2u]), float(q[q1_off+3u])) * inv_sqrt_hd;
    size_t q2_off = q1_off + q_h_stride;
    float4 q2 = float4(float(q[q2_off]), float(q[q2_off+1u]), float(q[q2_off+2u]), float(q[q2_off+3u])) * inv_sqrt_hd;

    size_t kv_base = (size_t(b) * 8u + kvh) * size_t(MAX_S) * 128u + lane * 4u;
    device const bfloat16_t* pb0 = pos_bias + ((size_t(b) * L + l) * 24u + h0) * size_t(REL_R);
    device const bfloat16_t* pb1 = pb0 + size_t(REL_R);
    device const bfloat16_t* pb2 = pb1 + size_t(REL_R);

    float m0 = -INFINITY, l0 = 0.0f; float4 o0 = float4(0.0f);
    float m1 = -INFINITY, l1 = 0.0f; float4 o1 = float4(0.0f);
    float m2 = -INFINITY, l2 = 0.0f; float4 o2 = float4(0.0f);

    for (int p = p_start + int(sg); p <= p_end; p += 4) {
        uint slot = (WINDOW > 0) ? ((MAX_S_POW2 != 0) ? (uint(p) & uint(MAX_S - 1)) : (uint(p) % uint(MAX_S))) : uint(p);
        size_t koff = kv_base + size_t(slot) * 128u;
        float4 kv = float4(float(k_cache[koff]), float(k_cache[koff+1u]), float(k_cache[koff+2u]), float(k_cache[koff+3u]));
        float4 vv = float4(float(v_cache[koff]), float(v_cache[koff+1u]), float(v_cache[koff+2u]), float(v_cache[koff+3u]));

        float s0 = simd_sum(dot(q0, kv));
        float s1 = simd_sum(dot(q1, kv));
        float s2 = simd_sum(dot(q2, kv));
        int dist = qpos - p;
        if (dist < REL_R) {
            s0 += float(pb0[dist]);
            s1 += float(pb1[dist]);
            s2 += float(pb2[dist]);
        }
        {
            float mn = max(m0, s0);
            float a = (m0 == -INFINITY) ? 0.0f : fast::exp2((m0 - mn) * LOG2E);
            float bt = fast::exp2((s0 - mn) * LOG2E);
            o0 = o0 * a + vv * bt; l0 = l0 * a + bt; m0 = mn;
        }
        {
            float mn = max(m1, s1);
            float a = (m1 == -INFINITY) ? 0.0f : fast::exp2((m1 - mn) * LOG2E);
            float bt = fast::exp2((s1 - mn) * LOG2E);
            o1 = o1 * a + vv * bt; l1 = l1 * a + bt; m1 = mn;
        }
        {
            float mn = max(m2, s2);
            float a = (m2 == -INFINITY) ? 0.0f : fast::exp2((m2 - mn) * LOG2E);
            float bt = fast::exp2((s2 - mn) * LOG2E);
            o2 = o2 * a + vv * bt; l2 = l2 * a + bt; m2 = mn;
        }
    }

    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_o[4 * 128];

    for (uint qj = 0u; qj < 3u; ++qj) {
        float mj = (qj == 0u) ? m0 : ((qj == 1u) ? m1 : m2);
        float lj = (qj == 0u) ? l0 : ((qj == 1u) ? l1 : l2);
        float4 oj = (qj == 0u) ? o0 : ((qj == 1u) ? o1 : o2);
        if (lane == 0u) {
            tg_m[sg] = mj;
            tg_l[sg] = lj;
        }
        tg_o[sg * 128u + lane * 4u + 0u] = oj.x;
        tg_o[sg * 128u + lane * 4u + 1u] = oj.y;
        tg_o[sg * 128u + lane * 4u + 2u] = oj.z;
        tg_o[sg * 128u + lane * 4u + 3u] = oj.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint h = h0 + qj;
        float sink = float(sinks[(size_t(b) * L + l) * 24u + h]);
        float m_tot = max(sink, max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3])));
        float l_tot = fast::exp2((sink - m_tot) * LOG2E);
        float o_val = 0.0f;
        for (uint sgi = 0u; sgi < 4u; ++sgi) {
            if (tg_l[sgi] > 0.0f) {
                float c = fast::exp2((tg_m[sgi] - m_tot) * LOG2E);
                l_tot += tg_l[sgi] * c;
                o_val += tg_o[sgi * 128u + tid] * c;
            }
        }
        size_t g_off = (size_t(b) * L + l) * 3072u + h * 128u + tid;
        float gv = float(gate[g_off]);
        float sig = 1.0f / (1.0f + fast::exp2(-gv * LOG2E));
        out[g_off] = bfloat16_t((o_val / l_tot) * sig);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_REL_DECODE_ATTN_SPLIT_S1_SRC = """
    // Stage 1 of Split-K GQA-grouped attention (SPLIT_K splits per KV head).
    // Grid: (128 * 8 * SPLIT_K, L, B), TG: (128, 1, 1).
    uint tgx = threadgroup_position_in_grid.x;
    uint kvh = tgx / SPLIT_K;
    uint sk = tgx % SPLIT_K;
    uint l = threadgroup_position_in_grid.y;
    uint b = threadgroup_position_in_grid.z;
    uint tid = thread_position_in_threadgroup.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    if (kvh >= 8u || l >= L || b >= B) return;

    uint h0 = kvh * 3u;
    int qpos = q_pos0[0] + int(l);
    int p_start = (WINDOW > 0 && qpos >= WINDOW) ? (qpos - WINDOW + 1) : 0;
    int p_end = qpos;

    const float inv_sqrt_hd = 0.08838834764831845f;
    const float LOG2E = 1.4426950408889634f;

    size_t q_base = ((size_t(b) * 24u + h0) * L + l) * 128u + lane * 4u;
    size_t q_h_stride = size_t(L) * 128u;
    float4 q0 = float4(float(q[q_base]), float(q[q_base+1u]), float(q[q_base+2u]), float(q[q_base+3u])) * inv_sqrt_hd;
    size_t q1_off = q_base + q_h_stride;
    float4 q1 = float4(float(q[q1_off]), float(q[q1_off+1u]), float(q[q1_off+2u]), float(q[q1_off+3u])) * inv_sqrt_hd;
    size_t q2_off = q1_off + q_h_stride;
    float4 q2 = float4(float(q[q2_off]), float(q[q2_off+1u]), float(q[q2_off+2u]), float(q[q2_off+3u])) * inv_sqrt_hd;

    size_t kv_base = (size_t(b) * 8u + kvh) * size_t(MAX_S) * 128u + lane * 4u;
    device const bfloat16_t* pb0 = pos_bias + ((size_t(b) * L + l) * 24u + h0) * size_t(REL_R);
    device const bfloat16_t* pb1 = pb0 + size_t(REL_R);
    device const bfloat16_t* pb2 = pb1 + size_t(REL_R);

    float m0 = -INFINITY, l0 = 0.0f; float4 o0 = float4(0.0f);
    float m1 = -INFINITY, l1 = 0.0f; float4 o1 = float4(0.0f);
    float m2 = -INFINITY, l2 = 0.0f; float4 o2 = float4(0.0f);

    int step_id = int(sk * 4u + sg);
    int stride = int(SPLIT_K * 4u);
    for (int p = p_start + step_id; p <= p_end; p += stride) {
        uint slot = (WINDOW > 0) ? ((MAX_S_POW2 != 0) ? (uint(p) & uint(MAX_S - 1)) : (uint(p) % uint(MAX_S))) : uint(p);
        size_t koff = kv_base + size_t(slot) * 128u;
        float4 kv = float4(float(k_cache[koff]), float(k_cache[koff+1u]), float(k_cache[koff+2u]), float(k_cache[koff+3u]));
        float4 vv = float4(float(v_cache[koff]), float(v_cache[koff+1u]), float(v_cache[koff+2u]), float(v_cache[koff+3u]));

        float s0 = simd_sum(dot(q0, kv));
        float s1 = simd_sum(dot(q1, kv));
        float s2 = simd_sum(dot(q2, kv));
        int dist = qpos - p;
        if (dist < REL_R) {
            s0 += float(pb0[dist]);
            s1 += float(pb1[dist]);
            s2 += float(pb2[dist]);
        }
        {
            float mn = max(m0, s0);
            float a = (m0 == -INFINITY) ? 0.0f : fast::exp2((m0 - mn) * LOG2E);
            float bt = fast::exp2((s0 - mn) * LOG2E);
            o0 = o0 * a + vv * bt; l0 = l0 * a + bt; m0 = mn;
        }
        {
            float mn = max(m1, s1);
            float a = (m1 == -INFINITY) ? 0.0f : fast::exp2((m1 - mn) * LOG2E);
            float bt = fast::exp2((s1 - mn) * LOG2E);
            o1 = o1 * a + vv * bt; l1 = l1 * a + bt; m1 = mn;
        }
        {
            float mn = max(m2, s2);
            float a = (m2 == -INFINITY) ? 0.0f : fast::exp2((m2 - mn) * LOG2E);
            float bt = fast::exp2((s2 - mn) * LOG2E);
            o2 = o2 * a + vv * bt; l2 = l2 * a + bt; m2 = mn;
        }
    }

    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_o[4 * 128];

    for (uint qj = 0u; qj < 3u; ++qj) {
        float mj = (qj == 0u) ? m0 : ((qj == 1u) ? m1 : m2);
        float lj = (qj == 0u) ? l0 : ((qj == 1u) ? l1 : l2);
        float4 oj = (qj == 0u) ? o0 : ((qj == 1u) ? o1 : o2);
        if (lane == 0u) {
            tg_m[sg] = mj;
            tg_l[sg] = lj;
        }
        tg_o[sg * 128u + lane * 4u + 0u] = oj.x;
        tg_o[sg * 128u + lane * 4u + 1u] = oj.y;
        tg_o[sg * 128u + lane * 4u + 2u] = oj.z;
        tg_o[sg * 128u + lane * 4u + 3u] = oj.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint h = h0 + qj;
        size_t p_idx = ((size_t(b) * L + l) * 24u + h) * SPLIT_K + sk;
        float m_tg = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
        if (m_tg == -INFINITY) {
            if (tid == 0u) {
                part_m[p_idx] = -INFINITY;
                part_l[p_idx] = 0.0f;
            }
            part_o[p_idx * 128u + tid] = 0.0f;
        } else {
            float l_tg = 0.0f;
            float o_val = 0.0f;
            for (uint sgi = 0u; sgi < 4u; ++sgi) {
                if (tg_l[sgi] > 0.0f) {
                    float c = fast::exp2((tg_m[sgi] - m_tg) * LOG2E);
                    l_tg += tg_l[sgi] * c;
                    o_val += tg_o[sgi * 128u + tid] * c;
                }
            }
            if (tid == 0u) {
                part_m[p_idx] = m_tg;
                part_l[p_idx] = l_tg;
            }
            part_o[p_idx * 128u + tid] = o_val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_REL_DECODE_ATTN_SPLIT_S2_SRC = """
    // Stage 2 of Split-K attention: merge SPLIT_K partials + sink + sigmoid gate.
    // Grid: (128 * 24, L, B), TG: (128, 1, 1).
    uint h = threadgroup_position_in_grid.x;
    uint l = threadgroup_position_in_grid.y;
    uint b = threadgroup_position_in_grid.z;
    uint tid = thread_position_in_threadgroup.x;
    if (h >= 24u || l >= L || b >= B) return;

    const float LOG2E = 1.4426950408889634f;
    size_t base_idx = ((size_t(b) * L + l) * 24u + h) * SPLIT_K;
    float sink = float(sinks[(size_t(b) * L + l) * 24u + h]);
    float m_tot = sink;
    for (uint sk = 0u; sk < SPLIT_K; ++sk) {
        m_tot = max(m_tot, part_m[base_idx + sk]);
    }
    float l_tot = fast::exp2((sink - m_tot) * LOG2E);
    float o_val = 0.0f;
    for (uint sk = 0u; sk < SPLIT_K; ++sk) {
        float pl = part_l[base_idx + sk];
        if (pl > 0.0f) {
            float c = fast::exp2((part_m[base_idx + sk] - m_tot) * LOG2E);
            l_tot += pl * c;
            o_val += part_o[(base_idx + sk) * 128u + tid] * c;
        }
    }
    size_t g_off = (size_t(b) * L + l) * 3072u + h * 128u + tid;
    float gv = float(gate[g_off]);
    float sig = 1.0f / (1.0f + fast::exp2(-gv * LOG2E));
    out[g_off] = bfloat16_t((o_val / l_tot) * sig);
"""

_rel_decode_attn_gqa1_kernel = mx.fast.metal_kernel(
    name="ink2_fast_rel_decode_attn_gqa1",
    input_names=["q", "k_cache", "v_cache", "pos_bias", "sinks", "gate", "q_pos0"],
    output_names=["out"],
    source=_REL_DECODE_ATTN_GQA1_SRC,
)

_rel_decode_attn_split_s1_kernel = mx.fast.metal_kernel(
    name="ink2_fast_rel_decode_attn_split_s1",
    input_names=["q", "k_cache", "v_cache", "pos_bias", "q_pos0"],
    output_names=["part_m", "part_l", "part_o"],
    source=_REL_DECODE_ATTN_SPLIT_S1_SRC,
)

_rel_decode_attn_split_s2_kernel = mx.fast.metal_kernel(
    name="ink2_fast_rel_decode_attn_split_s2",
    input_names=["part_m", "part_l", "part_o", "sinks", "gate"],
    output_names=["out"],
    source=_REL_DECODE_ATTN_SPLIT_S2_SRC,
)


def fused_rel_decode_attn(
    q: mx.array,
    k_cache: mx.array,
    v_cache: mx.array,
    pos_bias: mx.array,
    sinks: mx.array,
    gate: mx.array,
    q_pos0: mx.array,
    scale: float,
    window: int,
) -> mx.array:
    """q: (B, 24, L, 128), k/v_cache: (B, 8, MAX_S, 128), pos_bias: (B, L, 24, R),
    sinks: (B, L, 24), gate: (B, L, 3072), q_pos0: (1,) int32. Returns (B, L, 3072) bf16."""
    B, _, L, _ = q.shape
    MAX_S = k_cache.shape[2]
    REL_R = pos_bias.shape[-1]
    is_pow2 = 1 if (MAX_S > 0 and (MAX_S & (MAX_S - 1)) == 0) else 0
    if B * L <= 2:
        split_k = 4
        part_m, part_l, part_o = _rel_decode_attn_split_s1_kernel(
            inputs=[q, k_cache, v_cache, pos_bias, q_pos0],
            template=[
                ("B", B),
                ("L", L),
                ("MAX_S", MAX_S),
                ("MAX_S_POW2", is_pow2),
                ("REL_R", REL_R),
                ("WINDOW", window),
                ("SPLIT_K", split_k),
            ],
            grid=(128 * 8 * split_k, L, B),
            threadgroup=(128, 1, 1),
            output_shapes=[(B, L, 24, split_k), (B, L, 24, split_k), (B, L, 24, split_k, 128)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
        return _rel_decode_attn_split_s2_kernel(
            inputs=[part_m, part_l, part_o, sinks, gate],
            template=[("B", B), ("L", L), ("SPLIT_K", split_k)],
            grid=(128 * 24, L, B),
            threadgroup=(128, 1, 1),
            output_shapes=[(B, L, 3072)],
            output_dtypes=[mx.bfloat16],
        )[0]
    return _rel_decode_attn_gqa1_kernel(
        inputs=[q, k_cache, v_cache, pos_bias, sinks, gate, q_pos0],
        template=[
            ("B", B),
            ("L", L),
            ("MAX_S", MAX_S),
            ("MAX_S_POW2", is_pow2),
            ("REL_R", REL_R),
            ("WINDOW", window),
        ],
        grid=(128 * 8, L, B),
        threadgroup=(128, 1, 1),
        output_shapes=[(B, L, 3072)],
        output_dtypes=[mx.bfloat16],
    )[0]


# ---------------------------------------------------------------------------
# 6. Fused Interleaved SoftcappedSwiGLU (avoids 0::2 / 1::2 strided copies)
# ---------------------------------------------------------------------------
_SWIGLU_SRC = """
    uint i = thread_position_in_grid.x;
    if (i >= N_ELEM) return;
    float g = float(gu[size_t(i) * 2u]);
    float u = float(gu[size_t(i) * 2u + 1u]);
    float gc = tanh(clamp(g * 0.25f, -40.0f, 40.0f)) * 4.0f;
    float uc = tanh(clamp(u * 0.04f, -40.0f, 40.0f)) * 25.0f;
    float sig = 1.0f / (1.0f + exp(-g));
    out[i] = bfloat16_t(gc * sig * uc);
"""

_swiglu_kernel = mx.fast.metal_kernel(
    name="ink2_fast_swiglu_interleaved",
    input_names=["gu"],
    output_names=["out"],
    source=_SWIGLU_SRC,
)


def fused_swiglu_interleaved(
    gu: mx.array, gate_softcap: float = 4.0, up_softcap: float = 25.0
) -> mx.array:
    """gu: (..., 2*H) bf16 interleaved [g0, u0, g1, u1, ...] -> (..., H) bf16."""
    out_shape = gu.shape[:-1] + (gu.shape[-1] // 2,)
    n_elem = gu.size // 2
    gx = ((n_elem + 255) // 256) * 256
    return _swiglu_kernel(
        inputs=[gu],
        template=[("N_ELEM", n_elem)],
        grid=(gx, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[mx.bfloat16],
    )[0]


# ---------------------------------------------------------------------------
# 7. Fused MoE Weighted Combine: (N, K, D) bf16 x (N, K) f32 -> (N, D) bf16
# ---------------------------------------------------------------------------
_MOE_COMBINE_SRC = """
    uint d4 = thread_position_in_grid.x;
    uint n = thread_position_in_grid.y;
    uint D4 = D >> 2;
    if (d4 >= D4 || n >= N) return;
    float4 acc = float4(0.0f);
    device const bfloat4* yp = (device const bfloat4*)(y + size_t(n) * K * D);
    size_t wbase = size_t(n) * K;
    for (uint k = 0u; k < K; ++k) {
        float4 yv = float4(yp[size_t(k) * D4 + d4]);
        acc = fma(yv, float(w[wbase + k]), acc);
    }
    ((device bfloat4*)(out + size_t(n) * D))[d4] = bfloat4(acc);
"""

_moe_combine_kernel = mx.fast.metal_kernel(
    name="ink2_fast_moe_combine",
    input_names=["y", "w"],
    output_names=["out"],
    source=_MOE_COMBINE_SRC,
)


def fused_moe_combine(y: mx.array, w: mx.array) -> mx.array:
    """y: (..., K, D) bf16 (D % 4 == 0), w: (..., K) f32/bf16 -> (..., D) bf16."""
    orig_prefix = y.shape[:-2]
    K, D = y.shape[-2], y.shape[-1]
    N = y.size // (K * D)
    D4 = D // 4
    gx = ((D4 + 127) // 128) * 128
    out = _moe_combine_kernel(
        inputs=[y.reshape(N, K, D), w.reshape(N, K).astype(mx.float32)],
        template=[("N", N), ("K", K), ("D", D)],
        grid=(gx, N, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(N, D)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out.reshape(*orig_prefix, D)


# ---------------------------------------------------------------------------
# 8. Multi-Token Small-M Quantized Matmul (M=2..16, bits in {4, 6, 8}, group_size=64)
#    - M=1: delegates to mx.quantized_matmul (fastest qmv on Apple Silicon, 5.15 ms)
#    - M=2..4: scalar register kernel with cooperative TG half4 shX (6.19..8.17 ms)
#    - M=5..16: simdgroup_half8x8 MMA kernel (NSG=4, BN=32, 8.6..12.2 ms for M=6..16)
# ---------------------------------------------------------------------------
_QMM_SMALL_M_SRC = """
    // Grid: (128 * ceil(N/16), 1, 1), TG: (128, 1, 1) -> 4 simdgroups * 4 rows = 16 rows/TG.
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    uint tid = thread_position_in_threadgroup.x;
    uint r_in_sg = lane >> 3;  // 0..3
    uint q = lane & 7u;        // 0..7 (16 weights/lane -> 128 weights = 2 groups of 64 per iter)
    uint grp_half = q >> 2;    // 0 or 1
    uint sub4 = q & 3u;        // 0..3 (16-weight chunk inside the 64-weight group)

    uint n = threadgroup_position_in_grid.x * 16u + sg * 4u + r_in_sg;
    const uint N_GRP = K / 64u;
    const size_t sb_row = size_t(n < N ? n : 0u) * N_GRP;

    // Cooperative TG cache for 128 halfs (= 32 half4s) per token: at most 8 * 256 B = 2 KB!
    threadgroup half4 shX[M * 32u];
    const uint so = grp_half * 16u + sub4 * 4u;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (uint g2 = 0u; g2 < K / 128u; ++g2) {
        if (M > 1) {
            for (uint li = tid; li < M * 32u; li += 128u) {
                uint mi = li >> 5;
                uint ki = li & 31u;
                device const bfloat4* xp = (device const bfloat4*)(x + size_t(mi) * K) + (g2 * 32u + ki);
                shX[li] = half4(float4(xp[0]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (n < N) {
            uint g_idx = g2 * 2u + grp_half;
            float sc = float(s[sb_row + g_idx]);
            float bi = float(b[sb_row + g_idx]);

            half4 q0, q1, q2, q3;
            if (BITS == 4) {
                device const uint32_t* wp = w + (sb_row + g_idx) * 8u + sub4 * 2u;
                uint w0 = wp[0], w1 = wp[1];
                q0 = as_type<half4>(ushort4((w0 & 15u) | 0x6400u, ((w0 >> 4) & 15u) | 0x6400u, ((w0 >> 8) & 15u) | 0x6400u, ((w0 >> 12) & 15u) | 0x6400u)) - 1024.0h;
                q1 = as_type<half4>(ushort4(((w0 >> 16) & 15u) | 0x6400u, ((w0 >> 20) & 15u) | 0x6400u, ((w0 >> 24) & 15u) | 0x6400u, ((w0 >> 28) & 15u) | 0x6400u)) - 1024.0h;
                q2 = as_type<half4>(ushort4((w1 & 15u) | 0x6400u, ((w1 >> 4) & 15u) | 0x6400u, ((w1 >> 8) & 15u) | 0x6400u, ((w1 >> 12) & 15u) | 0x6400u)) - 1024.0h;
                q3 = as_type<half4>(ushort4(((w1 >> 16) & 15u) | 0x6400u, ((w1 >> 20) & 15u) | 0x6400u, ((w1 >> 24) & 15u) | 0x6400u, ((w1 >> 28) & 15u) | 0x6400u)) - 1024.0h;
            } else if (BITS == 6) {
                device const uint32_t* wp = w + (sb_row + g_idx) * 12u + sub4 * 3u;
                uint w0 = wp[0], w1 = wp[1], w2 = wp[2];
                q0 = as_type<half4>(ushort4((w0 & 63u) | 0x6400u, ((w0 >> 6) & 63u) | 0x6400u, ((w0 >> 12) & 63u) | 0x6400u, ((w0 >> 18) & 63u) | 0x6400u)) - 1024.0h;
                q1 = as_type<half4>(ushort4(((w0 >> 24) & 63u) | 0x6400u, (((w0 >> 30) | ((w1 & 15u) << 2)) & 63u) | 0x6400u, ((w1 >> 4) & 63u) | 0x6400u, ((w1 >> 10) & 63u) | 0x6400u)) - 1024.0h;
                q2 = as_type<half4>(ushort4(((w1 >> 16) & 63u) | 0x6400u, ((w1 >> 22) & 63u) | 0x6400u, (((w1 >> 28) | ((w2 & 3u) << 4)) & 63u) | 0x6400u, ((w2 >> 2) & 63u) | 0x6400u)) - 1024.0h;
                q3 = as_type<half4>(ushort4(((w2 >> 8) & 63u) | 0x6400u, ((w2 >> 14) & 63u) | 0x6400u, ((w2 >> 20) & 63u) | 0x6400u, ((w2 >> 26) & 63u) | 0x6400u)) - 1024.0h;
            } else {
                device const uint32_t* wp = w + (sb_row + g_idx) * 16u + sub4 * 4u;
                uint w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];
                q0 = as_type<half4>(ushort4((w0 & 255u) | 0x6400u, ((w0 >> 8) & 255u) | 0x6400u, ((w0 >> 16) & 255u) | 0x6400u, ((w0 >> 24) & 255u) | 0x6400u)) - 1024.0h;
                q1 = as_type<half4>(ushort4((w1 & 255u) | 0x6400u, ((w1 >> 8) & 255u) | 0x6400u, ((w1 >> 16) & 255u) | 0x6400u, ((w1 >> 24) & 255u) | 0x6400u)) - 1024.0h;
                q2 = as_type<half4>(ushort4((w2 & 255u) | 0x6400u, ((w2 >> 8) & 255u) | 0x6400u, ((w2 >> 16) & 255u) | 0x6400u, ((w2 >> 24) & 255u) | 0x6400u)) - 1024.0h;
                q3 = as_type<half4>(ushort4((w3 & 255u) | 0x6400u, ((w3 >> 8) & 255u) | 0x6400u, ((w3 >> 16) & 255u) | 0x6400u, ((w3 >> 24) & 255u) | 0x6400u)) - 1024.0h;
            }

            if (M == 1) {
                device const bfloat4* xp = ((device const bfloat4*)x) + (g2 * 32u + so);
                half4 x0 = half4(float4(xp[0])), x1 = half4(float4(xp[1]));
                half4 x2 = half4(float4(xp[2])), x3 = half4(float4(xp[3]));
                half dq = dot(q0, x0) + dot(q1, x1) + dot(q2, x2) + dot(q3, x3);
                half4 sx4 = (x0 + x1) + (x2 + x3);
                half sx = (sx4.x + sx4.y) + (sx4.z + sx4.w);
                a0 = fma(float(dq), sc, fma(float(sx), bi, a0));
            } else {
                #define DOT16_SH(mi, av) do { \
                    threadgroup const half4* xp = shX + (mi) * 32u + so; \
                    half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3]; \
                    half dq = dot(q0, x0) + dot(q1, x1) + dot(q2, x2) + dot(q3, x3); \
                    half4 sx4 = (x0 + x1) + (x2 + x3); \
                    half sx = (sx4.x + sx4.y) + (sx4.z + sx4.w); \
                    av = fma(float(dq), sc, fma(float(sx), bi, av)); \
                } while (0)
                DOT16_SH(0u, a0);
                if (M > 1) DOT16_SH(1u, a1);
                if (M > 2) DOT16_SH(2u, a2);
                if (M > 3) DOT16_SH(3u, a3);
                if (M > 4) DOT16_SH(4u, a4);
                if (M > 5) DOT16_SH(5u, a5);
                if (M > 6) DOT16_SH(6u, a6);
                if (M > 7) DOT16_SH(7u, a7);
                #undef DOT16_SH
            }
        }
        if (M > 1) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (n >= N) return;
    #define STORE_QMM(mi, av) do { \
        float v = av; \
        v += simd_shuffle_xor(v, 1u); \
        v += simd_shuffle_xor(v, 2u); \
        v += simd_shuffle_xor(v, 4u); \
        if (q == 0u) out[size_t(mi) * N + n] = bfloat16_t(v); \
    } while (0)
    STORE_QMM(0u, a0);
    if (M > 1) STORE_QMM(1u, a1);
    if (M > 2) STORE_QMM(2u, a2);
    if (M > 3) STORE_QMM(3u, a3);
    if (M > 4) STORE_QMM(4u, a4);
    if (M > 5) STORE_QMM(5u, a5);
    if (M > 6) STORE_QMM(6u, a6);
    if (M > 7) STORE_QMM(7u, a7);
    #undef STORE_QMM
"""

_qmm_small_m_kernel = mx.fast.metal_kernel(
    name="ink2_fast_qmm_small_m",
    input_names=["x", "w", "s", "b"],
    output_names=["out"],
    source=_QMM_SMALL_M_SRC,
)

_QMM_MMA_SRC = """
    // Grid: (128 * ceil(N/32), 1, 1), TG: (128, 1, 1) -> 4 simdgroups * 8 rows = 32 rows/TG.
    // Handles M=5..16 (BM=8 for M<=8, BM=16 for 9<=M<=16) with simdgroup_half8x8 MMA.
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    uint tid = thread_position_in_threadgroup.x;
    uint tg_n = threadgroup_position_in_grid.x * 32u;

    const uint N_GRP = K / 64u;
    const uint r_sg = lane >> 2;      // 0..7
    const uint sub4 = lane & 3u;      // 0..3 (16 weights/lane)
    const uint n_row = tg_n + sg * 8u + r_sg;
    const size_t sb_row = size_t(n_row < N ? n_row : 0u) * N_GRP;

    constexpr uint SX = 72u;
    threadgroup half shX[BM * SX];
    threadgroup half shW[4 * 8 * SX];

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint x_m_base = tid >> 4;          // 0..7
    uint x_k_base = (tid & 15u) * 4u;  // 0..60 step 4

    for (uint g = 0u; g < N_GRP; ++g) {
        uint k0 = g * 64u;
        if (x_m_base < M) {
            device const bfloat4* xp = (device const bfloat4*)(x + size_t(x_m_base) * K + k0 + x_k_base);
            *((threadgroup half4*)(shX + x_m_base * SX + x_k_base)) = half4(float4(xp[0]));
        } else {
            *((threadgroup half4*)(shX + x_m_base * SX + x_k_base)) = half4(0.0h);
        }
        if (BM > 8) {
            uint m2 = x_m_base + 8u;
            if (m2 < M) {
                device const bfloat4* xp = (device const bfloat4*)(x + size_t(m2) * K + k0 + x_k_base);
                *((threadgroup half4*)(shX + m2 * SX + x_k_base)) = half4(float4(xp[0]));
            } else {
                *((threadgroup half4*)(shX + m2 * SX + x_k_base)) = half4(0.0h);
            }
        }

        half sc = half(float(s[sb_row + g]));
        half bi = half(float(b[sb_row + g]));
        threadgroup half* wdst = shW + (sg * 8u + r_sg) * SX + sub4 * 16u;
        if (BITS == 4) {
            device const uint32_t* wp = w + (sb_row + g) * 8u + sub4 * 2u;
            uint w0 = wp[0], w1 = wp[1];
            half4 q0 = as_type<half4>(ushort4((w0 & 15u) | 0x6400u, ((w0 >> 4) & 15u) | 0x6400u, ((w0 >> 8) & 15u) | 0x6400u, ((w0 >> 12) & 15u) | 0x6400u)) - 1024.0h;
            half4 q1 = as_type<half4>(ushort4(((w0 >> 16) & 15u) | 0x6400u, ((w0 >> 20) & 15u) | 0x6400u, ((w0 >> 24) & 15u) | 0x6400u, ((w0 >> 28) & 15u) | 0x6400u)) - 1024.0h;
            half4 q2 = as_type<half4>(ushort4((w1 & 15u) | 0x6400u, ((w1 >> 4) & 15u) | 0x6400u, ((w1 >> 8) & 15u) | 0x6400u, ((w1 >> 12) & 15u) | 0x6400u)) - 1024.0h;
            half4 q3 = as_type<half4>(ushort4(((w1 >> 16) & 15u) | 0x6400u, ((w1 >> 20) & 15u) | 0x6400u, ((w1 >> 24) & 15u) | 0x6400u, ((w1 >> 28) & 15u) | 0x6400u)) - 1024.0h;
            *((threadgroup half4*)(wdst + 0u)) = fma(q0, sc, bi);
            *((threadgroup half4*)(wdst + 4u)) = fma(q1, sc, bi);
            *((threadgroup half4*)(wdst + 8u)) = fma(q2, sc, bi);
            *((threadgroup half4*)(wdst + 12u)) = fma(q3, sc, bi);
        } else if (BITS == 6) {
            device const uint32_t* wp = w + (sb_row + g) * 12u + sub4 * 3u;
            uint w0 = wp[0], w1 = wp[1], w2 = wp[2];
            half4 q0 = as_type<half4>(ushort4((w0 & 63u) | 0x6400u, ((w0 >> 6) & 63u) | 0x6400u, ((w0 >> 12) & 63u) | 0x6400u, ((w0 >> 18) & 63u) | 0x6400u)) - 1024.0h;
            half4 q1 = as_type<half4>(ushort4(((w0 >> 24) & 63u) | 0x6400u, (((w0 >> 30) | ((w1 & 15u) << 2)) & 63u) | 0x6400u, ((w1 >> 4) & 63u) | 0x6400u, ((w1 >> 10) & 63u) | 0x6400u)) - 1024.0h;
            half4 q2 = as_type<half4>(ushort4(((w1 >> 16) & 63u) | 0x6400u, ((w1 >> 22) & 63u) | 0x6400u, (((w1 >> 28) | ((w2 & 3u) << 4)) & 63u) | 0x6400u, ((w2 >> 2) & 63u) | 0x6400u)) - 1024.0h;
            half4 q3 = as_type<half4>(ushort4(((w2 >> 8) & 63u) | 0x6400u, ((w2 >> 14) & 63u) | 0x6400u, ((w2 >> 20) & 63u) | 0x6400u, ((w2 >> 26) & 63u) | 0x6400u)) - 1024.0h;
            *((threadgroup half4*)(wdst + 0u)) = fma(q0, sc, bi);
            *((threadgroup half4*)(wdst + 4u)) = fma(q1, sc, bi);
            *((threadgroup half4*)(wdst + 8u)) = fma(q2, sc, bi);
            *((threadgroup half4*)(wdst + 12u)) = fma(q3, sc, bi);
        } else {
            device const uint32_t* wp = w + (sb_row + g) * 16u + sub4 * 4u;
            uint w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];
            half4 q0 = as_type<half4>(ushort4((w0 & 255u) | 0x6400u, ((w0 >> 8) & 255u) | 0x6400u, ((w0 >> 16) & 255u) | 0x6400u, ((w0 >> 24) & 255u) | 0x6400u)) - 1024.0h;
            half4 q1 = as_type<half4>(ushort4((w1 & 255u) | 0x6400u, ((w1 >> 8) & 255u) | 0x6400u, ((w1 >> 16) & 255u) | 0x6400u, ((w1 >> 24) & 255u) | 0x6400u)) - 1024.0h;
            half4 q2 = as_type<half4>(ushort4((w2 & 255u) | 0x6400u, ((w2 >> 8) & 255u) | 0x6400u, ((w2 >> 16) & 255u) | 0x6400u, ((w2 >> 24) & 255u) | 0x6400u)) - 1024.0h;
            half4 q3 = as_type<half4>(ushort4((w3 & 255u) | 0x6400u, ((w3 >> 8) & 255u) | 0x6400u, ((w3 >> 16) & 255u) | 0x6400u, ((w3 >> 24) & 255u) | 0x6400u)) - 1024.0h;
            *((threadgroup half4*)(wdst + 0u)) = fma(q0, sc, bi);
            *((threadgroup half4*)(wdst + 4u)) = fma(q1, sc, bi);
            *((threadgroup half4*)(wdst + 8u)) = fma(q2, sc, bi);
            *((threadgroup half4*)(wdst + 12u)) = fma(q3, sc, bi);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half* wbase = shW + (sg * 8u) * SX;
        #pragma clang loop unroll(full)
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_half8x8 Bmat, A0;
            simdgroup_load(Bmat, wbase + ks, SX, ulong2(0, 0), true);
            simdgroup_load(A0, shX + ks, SX, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(C0, A0, Bmat, C0);
            if (BM > 8) {
                simdgroup_half8x8 A1;
                simdgroup_load(A1, shX + 8u * SX + ks, SX, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(C1, A1, Bmat, C1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float shC[4 * 64];
    threadgroup float* myc = shC + sg * 64u;
    simdgroup_store(C0, myc, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = lane; idx < 64u; idx += 32u) {
        uint mi = idx >> 3;
        uint ni = tg_n + sg * 8u + (idx & 7u);
        if (mi < M && ni < N) out[size_t(mi) * N + ni] = bfloat16_t(myc[idx]);
    }
    if (BM > 8) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(C1, myc, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 64u; idx += 32u) {
            uint mi = 8u + (idx >> 3);
            uint ni = tg_n + sg * 8u + (idx & 7u);
            if (mi < M && ni < N) out[size_t(mi) * N + ni] = bfloat16_t(myc[idx]);
        }
    }
"""

_qmm_mma_kernel = mx.fast.metal_kernel(
    name="ink2_fast_qmm_mma",
    input_names=["x", "w", "s", "b"],
    output_names=["out"],
    source=_QMM_MMA_SRC,
)


def fused_qmm_small_m(
    x: mx.array,
    w: mx.array,
    s: mx.array,
    b: mx.array,
    *,
    bits: int,
    group_size: int = 64,
) -> mx.array:
    """Fast multi-token quantized matmul for small M (1..16), bits in (4, 6, 8), group_size=64.
    Routes M=1 to mx.quantized_matmul, M=2..4 to scalar TG-shX kernel, M=5..16 to simdgroup MMA."""
    K = x.shape[-1]
    M = x.size // K
    if M <= 1 or M > 16 or bits not in (4, 6, 8) or group_size != 64 or (K % 128 != 0):
        return mx.quantized_matmul(x, w, s, b, transpose=True, group_size=group_size, bits=bits)
    N = w.shape[0]
    x_flat = x.reshape(M, K).astype(mx.bfloat16)
    if M <= 4:
        out = _qmm_small_m_kernel(
            inputs=[x_flat, w, s, b],
            template=[("M", M), ("N", N), ("K", K), ("BITS", bits)],
            grid=(((N + 15) // 16) * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(M, N)],
            output_dtypes=[mx.bfloat16],
        )[0]
    else:
        BM = 8 if M <= 8 else 16
        out = _qmm_mma_kernel(
            inputs=[x_flat, w, s, b],
            template=[("M", M), ("BM", BM), ("N", N), ("K", K), ("BITS", bits)],
            grid=(((N + 31) // 32) * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(M, N)],
            output_dtypes=[mx.bfloat16],
        )[0]
    return out.reshape(*x.shape[:-1], N)


# ---------------------------------------------------------------------------
# 9. Expert-Coalesced 3-Bit MoE (M=1..16, E=128, top_k=8, gs=128)
#    - M=1: dedicated zero-grouping low-register kernel with half x + precomputed x_sum
#    - M=2..16: 2-bucket pipeline separating cnt==1 (ultra-low-register, ~230 GB/s)
#      from cnt>=2 (2-token threadgroup shX, 1 KB shared memory) + fused combine.
# ---------------------------------------------------------------------------
_MOE_M1_GU_3BIT_SRC = """
    // Grid: (128 * ceil(FF/8), 8, 1), TG: (128, 1, 1). Low-register 1-token path with half x + precomputed x_sum.
    uint s = threadgroup_position_in_grid.y;
    uint e = exp_idx[s];
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    uint r_in_sg = lane >> 3;
    uint q = lane & 7u;
    uint grp_half = q >> 2;
    uint sub4 = q & 3u;

    uint row_local = threadgroup_position_in_grid.x * 16u + sg * 4u + r_in_sg;
    if (row_local >= 2u * FF) return;

    const uint N_GRP = K / 128u;
    const size_t row_abs = size_t(e) * (2u * FF) + row_local;
    device const half4* x_row = (device const half4*)x_h;

    float acc = 0.0f;
    for (uint g2 = 0u; g2 < N_GRP / 2u; ++g2) {
        uint g = g2 * 2u + grp_half;
        size_t sb_off = row_abs * N_GRP + g;
        float sc = float(gu_s[sb_off]), bi = float(gu_b[sb_off]);
        device const uint32_t* wp = gu_w + sb_off * 12u + sub4 * 3u;
        uint w0 = wp[0], w1 = wp[1], w2 = wp[2];
        device const half4* xp = x_row + (g * 32u + sub4 * 8u);
        half dq = 0.0h;
        { half4 qA = as_type<half4>(ushort4((w0&7u)|0x6400u,((w0>>3)&7u)|0x6400u,((w0>>6)&7u)|0x6400u,((w0>>9)&7u)|0x6400u))-1024.0h; half4 qB = as_type<half4>(ushort4(((w0>>12)&7u)|0x6400u,((w0>>15)&7u)|0x6400u,((w0>>18)&7u)|0x6400u,((w0>>21)&7u)|0x6400u))-1024.0h; dq += dot(qA, xp[0]) + dot(qB, xp[1]); }
        { half4 qA = as_type<half4>(ushort4(((w0>>24)&7u)|0x6400u,((w0>>27)&7u)|0x6400u,(((w0>>30)|((w1&1u)<<2))&7u)|0x6400u,((w1>>1)&7u)|0x6400u))-1024.0h; half4 qB = as_type<half4>(ushort4(((w1>>4)&7u)|0x6400u,((w1>>7)&7u)|0x6400u,((w1>>10)&7u)|0x6400u,((w1>>13)&7u)|0x6400u))-1024.0h; dq += dot(qA, xp[2]) + dot(qB, xp[3]); }
        { half4 qA = as_type<half4>(ushort4(((w1>>16)&7u)|0x6400u,((w1>>19)&7u)|0x6400u,((w1>>22)&7u)|0x6400u,((w1>>25)&7u)|0x6400u))-1024.0h; half4 qB = as_type<half4>(ushort4(((w1>>28)&7u)|0x6400u,(((w1>>31)|((w2&3u)<<1))&7u)|0x6400u,((w2>>2)&7u)|0x6400u,((w2>>5)&7u)|0x6400u))-1024.0h; dq += dot(qA, xp[4]) + dot(qB, xp[5]); }
        { half4 qA = as_type<half4>(ushort4(((w2>>8)&7u)|0x6400u,((w2>>11)&7u)|0x6400u,((w2>>14)&7u)|0x6400u,((w2>>17)&7u)|0x6400u))-1024.0h; half4 qB = as_type<half4>(ushort4(((w2>>20)&7u)|0x6400u,((w2>>23)&7u)|0x6400u,((w2>>26)&7u)|0x6400u,((w2>>29)&7u)|0x6400u))-1024.0h; dq += dot(qA, xp[6]) + dot(qB, xp[7]); }
        acc = fma(float(dq), sc, acc);
        if (sub4 == 0u) acc = fma(x_sum[g], bi, acc);
    }
    acc += simd_shuffle_xor(acc, 1u);
    acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 4u);
    float peer = simd_shuffle_xor(acc, 8u);
    if (q == 0u && ((r_in_sg & 1u) == 0u)) {
        uint j_out = row_local >> 1;
        float gc = tanh(clamp(acc * 0.25f, -40.0f, 40.0f)) * 4.0f;
        float uc = tanh(clamp(peer * 0.04f, -40.0f, 40.0f)) * 25.0f;
        act[size_t(s) * FF + j_out] = half(gc * (1.0f / (1.0f + exp(-acc))) * uc);
    }
"""

_MOE_M1_DN_3BIT_SRC = """
    // Grid: (128 * ceil(K/16), 8, 1), TG: (128, 1, 1).
    uint s = threadgroup_position_in_grid.y;
    uint e = exp_idx[s];
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    uint r_in_sg = lane >> 3;
    uint q = lane & 7u;
    uint grp_half = q >> 2;
    uint sub4 = q & 3u;
    uint d = threadgroup_position_in_grid.x * 16u + sg * 4u + r_in_sg;
    if (d >= K) return;

    const uint N_GRP = FF / 128u;
    const size_t row_abs = size_t(e) * K + d;
    device const half4* a_row = (device const half4*)(act + size_t(s) * FF);

    float acc = 0.0f;
    for (uint g2 = 0u; g2 < (N_GRP + 1u) / 2u; ++g2) {
        uint g = g2 * 2u + grp_half;
        if (g < N_GRP) {
            size_t sb_off = row_abs * N_GRP + g;
            float sc = float(dn_s[sb_off]), bi = float(dn_b[sb_off]);
            device const uint32_t* wp = dn_w + sb_off * 12u + sub4 * 3u;
            uint w0 = wp[0], w1 = wp[1], w2 = wp[2];
            device const half4* ap = a_row + (g * 32u + sub4 * 8u);
            half dq = 0.0h; half sx = 0.0h;
            { half4 a0=ap[0], a1=ap[1]; half4 qA = as_type<half4>(ushort4((w0&7u)|0x6400u,((w0>>3)&7u)|0x6400u,((w0>>6)&7u)|0x6400u,((w0>>9)&7u)|0x6400u))-1024.0h; half4 qB = as_type<half4>(ushort4(((w0>>12)&7u)|0x6400u,((w0>>15)&7u)|0x6400u,((w0>>18)&7u)|0x6400u,((w0>>21)&7u)|0x6400u))-1024.0h; dq += dot(qA,a0)+dot(qB,a1); half4 s4=a0+a1; sx += (s4.x+s4.y)+(s4.z+s4.w); }
            { half4 a0=ap[2], a1=ap[3]; half4 qA = as_type<half4>(ushort4(((w0>>24)&7u)|0x6400u,((w0>>27)&7u)|0x6400u,(((w0>>30)|((w1&1u)<<2))&7u)|0x6400u,((w1>>1)&7u)|0x6400u))-1024.0h; half4 qB = as_type<half4>(ushort4(((w1>>4)&7u)|0x6400u,((w1>>7)&7u)|0x6400u,((w1>>10)&7u)|0x6400u,((w1>>13)&7u)|0x6400u))-1024.0h; dq += dot(qA,a0)+dot(qB,a1); half4 s4=a0+a1; sx += (s4.x+s4.y)+(s4.z+s4.w); }
            { half4 a0=ap[4], a1=ap[5]; half4 qA = as_type<half4>(ushort4(((w1>>16)&7u)|0x6400u,((w1>>19)&7u)|0x6400u,((w1>>22)&7u)|0x6400u,((w1>>25)&7u)|0x6400u))-1024.0h; half4 qB = as_type<half4>(ushort4(((w1>>28)&7u)|0x6400u,(((w1>>31)|((w2&3u)<<1))&7u)|0x6400u,((w2>>2)&7u)|0x6400u,((w2>>5)&7u)|0x6400u))-1024.0h; dq += dot(qA,a0)+dot(qB,a1); half4 s4=a0+a1; sx += (s4.x+s4.y)+(s4.z+s4.w); }
            { half4 a0=ap[6], a1=ap[7]; half4 qA = as_type<half4>(ushort4(((w2>>8)&7u)|0x6400u,((w2>>11)&7u)|0x6400u,((w2>>14)&7u)|0x6400u,((w2>>17)&7u)|0x6400u))-1024.0h; half4 qB = as_type<half4>(ushort4(((w2>>20)&7u)|0x6400u,((w2>>23)&7u)|0x6400u,((w2>>26)&7u)|0x6400u,((w2>>29)&7u)|0x6400u))-1024.0h; dq += dot(qA,a0)+dot(qB,a1); half4 s4=a0+a1; sx += (s4.x+s4.y)+(s4.z+s4.w); }
            acc = fma(float(dq), sc, fma(float(sx), bi, acc));
        }
    }
    acc += simd_shuffle_xor(acc, 1u); acc += simd_shuffle_xor(acc, 2u); acc += simd_shuffle_xor(acc, 4u);
    if (q == 0u) slot_out[size_t(s) * K + d] = bfloat16_t(acc);
"""

_moe_m1_gu_3bit_kernel = mx.fast.metal_kernel(
    name="ink2_fast_moe_m1_gu_3bit",
    input_names=["x_h", "x_sum", "exp_idx", "gu_w", "gu_s", "gu_b"],
    output_names=["act"],
    source=_MOE_M1_GU_3BIT_SRC,
)

_moe_m1_dn_3bit_kernel = mx.fast.metal_kernel(
    name="ink2_fast_moe_m1_dn_3bit",
    input_names=["act", "exp_idx", "dn_w", "dn_s", "dn_b"],
    output_names=["slot_out"],
    source=_MOE_M1_DN_3BIT_SRC,
)

_MOE_GROUP2_SRC = """
    // Single TG (128 threads, 1 per expert e in 0..127). M in 2..16, TOPK = 8.
    // Partitions unique active experts into Bucket 1 (cnt == 1) and Bucket 2 (cnt >= 2).
    uint e = thread_position_in_threadgroup.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    threadgroup uint sh_idx[128];
    if (e < M * 8u) { sh_idx[e] = exp_idx[e]; slot_b1_u[e] = -1; }
    if (e < MAX_U1) b1_e[e] = -1;
    if (e < MAX_U2) { b2_e[e] = -1; b2_c[e] = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint8_t my_t[16];
    uint8_t my_s[16];
    uint cnt = 0u;
    for (uint p = 0u; p < M * 8u; ++p) {
        if (sh_idx[p] == e) {
            my_t[cnt] = uint8_t(p >> 3);
            my_s[cnt] = uint8_t(p & 7u);
            cnt++;
        }
    }

    uint is1 = (cnt == 1u) ? 1u : 0u;
    uint is2 = (cnt >= 2u) ? 1u : 0u;
    uint off1 = simd_prefix_exclusive_sum(is1), tot1 = simd_sum(is1);
    uint off2 = simd_prefix_exclusive_sum(is2), tot2 = simd_sum(is2);
    threadgroup uint t1[4], t2[4];
    if (lane == 0u) { t1[sg] = tot1; t2[sg] = tot2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base1 = 0u, base2 = 0u;
    for (uint i = 0u; i < sg; ++i) { base1 += t1[i]; base2 += t2[i]; }

    if (is1 != 0u) {
        uint u = base1 + off1;
        b1_e[u] = int(e);
        b1_t[u] = uint(my_t[0]);
        slot_b1_u[uint(my_t[0]) * 8u + uint(my_s[0])] = int(u);
    } else if (is2 != 0u) {
        uint u = base2 + off2;
        b2_e[u] = int(e);
        b2_c[u] = cnt;
        for (uint ci = 0u; ci < cnt; ++ci) {
            b2_t[u * M + ci] = uint(my_t[ci]);
            b2_s[u * M + ci] = uint(my_s[ci]);
        }
    }
"""

_moe_group2_kernel = mx.fast.metal_kernel(
    name="ink2_fast_moe_group2_experts",
    input_names=["exp_idx"],
    output_names=["b1_e", "b1_t", "b2_e", "b2_c", "b2_t", "b2_s", "slot_b1_u"],
    source=_MOE_GROUP2_SRC,
)

_MOE_B1_GU_3BIT_SRC = """
    uint u = threadgroup_position_in_grid.y;
    int e = b1_e[u];
    if (e < 0) return;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    uint r_in_sg = lane >> 3; uint q = lane & 7u; uint grp_half = q >> 2; uint sub4 = q & 3u;
    uint row_local = threadgroup_position_in_grid.x * 16u + sg * 4u + r_in_sg;
    if (row_local >= 2u * FF) return;
    uint t0 = b1_t[u];
    const uint N_GRP = K / 128u;
    const size_t row_abs = size_t(e) * (2u * FF) + row_local;
    device const half4* x_row = (device const half4*)(x_h + size_t(t0) * K);
    float acc = 0.0f;
    for (uint g2 = 0u; g2 < N_GRP / 2u; ++g2) {
        uint g = g2 * 2u + grp_half;
        size_t sb_off = row_abs * N_GRP + g;
        float sc = float(gu_s[sb_off]), bi = float(gu_b[sb_off]);
        device const uint32_t* wp = gu_w + sb_off * 12u + sub4 * 3u;
        uint w0 = wp[0], w1 = wp[1], w2 = wp[2];
        device const half4* xp = x_row + (g * 32u + sub4 * 8u);
        half dq = 0.0h;
        { half4 qA = as_type<half4>(ushort4((w0&7u)|0x6400u,((w0>>3)&7u)|0x6400u,((w0>>6)&7u)|0x6400u,((w0>>9)&7u)|0x6400u))-1024.0h; half4 qB = as_type<half4>(ushort4(((w0>>12)&7u)|0x6400u,((w0>>15)&7u)|0x6400u,((w0>>18)&7u)|0x6400u,((w0>>21)&7u)|0x6400u))-1024.0h; dq += dot(qA, xp[0]) + dot(qB, xp[1]); }
        { half4 qA = as_type<half4>(ushort4(((w0>>24)&7u)|0x6400u,((w0>>27)&7u)|0x6400u,(((w0>>30)|((w1&1u)<<2))&7u)|0x6400u,((w1>>1)&7u)|0x6400u))-1024.0h; half4 qB = as_type<half4>(ushort4(((w1>>4)&7u)|0x6400u,((w1>>7)&7u)|0x6400u,((w1>>10)&7u)|0x6400u,((w1>>13)&7u)|0x6400u))-1024.0h; dq += dot(qA, xp[2]) + dot(qB, xp[3]); }
        { half4 qA = as_type<half4>(ushort4(((w1>>16)&7u)|0x6400u,((w1>>19)&7u)|0x6400u,((w1>>22)&7u)|0x6400u,((w1>>25)&7u)|0x6400u))-1024.0h; half4 qB = as_type<half4>(ushort4(((w1>>28)&7u)|0x6400u,(((w1>>31)|((w2&3u)<<1))&7u)|0x6400u,((w2>>2)&7u)|0x6400u,((w2>>5)&7u)|0x6400u))-1024.0h; dq += dot(qA, xp[4]) + dot(qB, xp[5]); }
        { half4 qA = as_type<half4>(ushort4(((w2>>8)&7u)|0x6400u,((w2>>11)&7u)|0x6400u,((w2>>14)&7u)|0x6400u,((w2>>17)&7u)|0x6400u))-1024.0h; half4 qB = as_type<half4>(ushort4(((w2>>20)&7u)|0x6400u,((w2>>23)&7u)|0x6400u,((w2>>26)&7u)|0x6400u,((w2>>29)&7u)|0x6400u))-1024.0h; dq += dot(qA, xp[6]) + dot(qB, xp[7]); }
        acc = fma(float(dq), sc, acc);
        if (sub4 == 0u) acc = fma(x_sum[t0 * N_GRP + g], bi, acc);
    }
    acc += simd_shuffle_xor(acc, 1u); acc += simd_shuffle_xor(acc, 2u); acc += simd_shuffle_xor(acc, 4u);
    float peer = simd_shuffle_xor(acc, 8u);
    if (q == 0u && ((r_in_sg & 1u) == 0u)) {
        uint j_out = row_local >> 1;
        float gc = tanh(clamp(acc * 0.25f, -40.0f, 40.0f)) * 4.0f;
        float uc = tanh(clamp(peer * 0.04f, -40.0f, 40.0f)) * 25.0f;
        act1[size_t(u) * FF + j_out] = half(gc * (1.0f / (1.0f + exp(-acc))) * uc);
    }
"""

_MOE_B1_DN_3BIT_SRC = """
    uint u = threadgroup_position_in_grid.y;
    int e = b1_e[u];
    if (e < 0) return;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    uint r_in_sg = lane >> 3; uint q = lane & 7u; uint grp_half = q >> 2; uint sub4 = q & 3u;
    uint d = threadgroup_position_in_grid.x * 16u + sg * 4u + r_in_sg;
    if (d >= K) return;
    const uint N_GRP = FF / 128u;
    const size_t row_abs = size_t(e) * K + d;
    device const half4* a_row = (device const half4*)(act1 + size_t(u) * FF);
    float acc = 0.0f;
    for (uint g2 = 0u; g2 < (N_GRP + 1u) / 2u; ++g2) {
        uint g = g2 * 2u + grp_half;
        if (g < N_GRP) {
            size_t sb_off = row_abs * N_GRP + g;
            float sc = float(dn_s[sb_off]), bi = float(dn_b[sb_off]);
            device const uint32_t* wp = dn_w + sb_off * 12u + sub4 * 3u;
            uint w0 = wp[0], w1 = wp[1], w2 = wp[2];
            device const half4* ap = a_row + (g * 32u + sub4 * 8u);
            half dq = 0.0h; half sx = 0.0h;
            { half4 a0=ap[0], a1=ap[1]; half4 qA = as_type<half4>(ushort4((w0&7u)|0x6400u,((w0>>3)&7u)|0x6400u,((w0>>6)&7u)|0x6400u,((w0>>9)&7u)|0x6400u))-1024.0h; half4 qB = as_type<half4>(ushort4(((w0>>12)&7u)|0x6400u,((w0>>15)&7u)|0x6400u,((w0>>18)&7u)|0x6400u,((w0>>21)&7u)|0x6400u))-1024.0h; dq += dot(qA,a0)+dot(qB,a1); half4 s4=a0+a1; sx += (s4.x+s4.y)+(s4.z+s4.w); }
            { half4 a0=ap[2], a1=ap[3]; half4 qA = as_type<half4>(ushort4(((w0>>24)&7u)|0x6400u,((w0>>27)&7u)|0x6400u,(((w0>>30)|((w1&1u)<<2))&7u)|0x6400u,((w1>>1)&7u)|0x6400u))-1024.0h; half4 qB = as_type<half4>(ushort4(((w1>>4)&7u)|0x6400u,((w1>>7)&7u)|0x6400u,((w1>>10)&7u)|0x6400u,((w1>>13)&7u)|0x6400u))-1024.0h; dq += dot(qA,a0)+dot(qB,a1); half4 s4=a0+a1; sx += (s4.x+s4.y)+(s4.z+s4.w); }
            { half4 a0=ap[4], a1=ap[5]; half4 qA = as_type<half4>(ushort4(((w1>>16)&7u)|0x6400u,((w1>>19)&7u)|0x6400u,((w1>>22)&7u)|0x6400u,((w1>>25)&7u)|0x6400u))-1024.0h; half4 qB = as_type<half4>(ushort4(((w1>>28)&7u)|0x6400u,(((w1>>31)|((w2&3u)<<1))&7u)|0x6400u,((w2>>2)&7u)|0x6400u,((w2>>5)&7u)|0x6400u))-1024.0h; dq += dot(qA,a0)+dot(qB,a1); half4 s4=a0+a1; sx += (s4.x+s4.y)+(s4.z+s4.w); }
            { half4 a0=ap[6], a1=ap[7]; half4 qA = as_type<half4>(ushort4(((w2>>8)&7u)|0x6400u,((w2>>11)&7u)|0x6400u,((w2>>14)&7u)|0x6400u,((w2>>17)&7u)|0x6400u))-1024.0h; half4 qB = as_type<half4>(ushort4(((w2>>20)&7u)|0x6400u,((w2>>23)&7u)|0x6400u,((w2>>26)&7u)|0x6400u,((w2>>29)&7u)|0x6400u))-1024.0h; dq += dot(qA,a0)+dot(qB,a1); half4 s4=a0+a1; sx += (s4.x+s4.y)+(s4.z+s4.w); }
            acc = fma(float(dq), sc, fma(float(sx), bi, acc));
        }
    }
    acc += simd_shuffle_xor(acc, 1u); acc += simd_shuffle_xor(acc, 2u); acc += simd_shuffle_xor(acc, 4u);
    if (q == 0u) out1[size_t(u) * K + d] = bfloat16_t(acc);
"""

_MOE_B2_GU_3BIT_SRC = """
    uint u = threadgroup_position_in_grid.y;
    int e = b2_e[u];
    if (e < 0) return;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    uint tid = thread_position_in_threadgroup.x;
    uint r_in_sg = lane >> 3; uint q = lane & 7u; uint grp_half = q >> 2; uint sub4 = q & 3u;
    uint row_local = threadgroup_position_in_grid.x * 16u + sg * 4u + r_in_sg;
    if (row_local >= 2u * FF) return;
    uint cnt = b2_c[u];
    const uint N_GRP = K / 128u;
    const size_t row_abs = size_t(e) * (2u * FF) + row_local;
    threadgroup half4 shX[2 * 64];
    uint so = grp_half * 32u + sub4 * 8u;

    for (uint c0 = 0u; c0 < cnt; c0 += 2u) {
        uint t0 = b2_t[u * M + c0];
        bool has1 = (c0 + 1u < cnt);
        uint t1 = has1 ? b2_t[u * M + c0 + 1u] : t0;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint g2 = 0u; g2 < N_GRP / 2u; ++g2) {
            uint g = g2 * 2u + grp_half;
            if (tid < 64u) shX[tid] = ((device const half4*)(x_h + size_t(t0) * K))[g2 * 64u + tid];
            else shX[64u + (tid - 64u)] = ((device const half4*)(x_h + size_t(t1) * K))[g2 * 64u + (tid - 64u)];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            size_t sb_off = row_abs * N_GRP + g;
            float sc = float(gu_s[sb_off]), bi = float(gu_b[sb_off]);
            device const uint32_t* wp = gu_w + sb_off * 12u + sub4 * 3u;
            uint w0 = wp[0], w1 = wp[1], w2 = wp[2];
            half dq0 = 0.0h, dq1 = 0.0h;
            { half4 qA = as_type<half4>(ushort4((w0&7u)|0x6400u,((w0>>3)&7u)|0x6400u,((w0>>6)&7u)|0x6400u,((w0>>9)&7u)|0x6400u))-1024.0h; half4 qB = as_type<half4>(ushort4(((w0>>12)&7u)|0x6400u,((w0>>15)&7u)|0x6400u,((w0>>18)&7u)|0x6400u,((w0>>21)&7u)|0x6400u))-1024.0h; dq0 += dot(qA, shX[so+0])+dot(qB, shX[so+1]); dq1 += dot(qA, shX[64+so+0])+dot(qB, shX[64+so+1]); }
            { half4 qA = as_type<half4>(ushort4(((w0>>24)&7u)|0x6400u,((w0>>27)&7u)|0x6400u,(((w0>>30)|((w1&1u)<<2))&7u)|0x6400u,((w1>>1)&7u)|0x6400u))-1024.0h; half4 qB = as_type<half4>(ushort4(((w1>>4)&7u)|0x6400u,((w1>>7)&7u)|0x6400u,((w1>>10)&7u)|0x6400u,((w1>>13)&7u)|0x6400u))-1024.0h; dq0 += dot(qA, shX[so+2])+dot(qB, shX[so+3]); dq1 += dot(qA, shX[64+so+2])+dot(qB, shX[64+so+3]); }
            { half4 qA = as_type<half4>(ushort4(((w1>>16)&7u)|0x6400u,((w1>>19)&7u)|0x6400u,((w1>>22)&7u)|0x6400u,((w1>>25)&7u)|0x6400u))-1024.0h; half4 qB = as_type<half4>(ushort4(((w1>>28)&7u)|0x6400u,(((w1>>31)|((w2&3u)<<1))&7u)|0x6400u,((w2>>2)&7u)|0x6400u,((w2>>5)&7u)|0x6400u))-1024.0h; dq0 += dot(qA, shX[so+4])+dot(qB, shX[so+5]); dq1 += dot(qA, shX[64+so+4])+dot(qB, shX[64+so+5]); }
            { half4 qA = as_type<half4>(ushort4(((w2>>8)&7u)|0x6400u,((w2>>11)&7u)|0x6400u,((w2>>14)&7u)|0x6400u,((w2>>17)&7u)|0x6400u))-1024.0h; half4 qB = as_type<half4>(ushort4(((w2>>20)&7u)|0x6400u,((w2>>23)&7u)|0x6400u,((w2>>26)&7u)|0x6400u,((w2>>29)&7u)|0x6400u))-1024.0h; dq0 += dot(qA, shX[so+6])+dot(qB, shX[so+7]); dq1 += dot(qA, shX[64+so+6])+dot(qB, shX[64+so+7]); }
            acc0 = fma(float(dq0), sc, acc0);
            acc1 = fma(float(dq1), sc, acc1);
            if (sub4 == 0u) {
                acc0 = fma(x_sum[t0 * N_GRP + g], bi, acc0);
                acc1 = fma(x_sum[t1 * N_GRP + g], bi, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #define FIN2(sl, ti, av) do { \
            float v = av; v += simd_shuffle_xor(v,1u); v += simd_shuffle_xor(v,2u); v += simd_shuffle_xor(v,4u); float peer = simd_shuffle_xor(v,8u); \
            if (q == 0u && ((r_in_sg & 1u) == 0u)) { uint j = row_local >> 1; float gc = tanh(clamp(v*0.25f,-40.0f,40.0f))*4.0f; float uc = tanh(clamp(peer*0.04f,-40.0f,40.0f))*25.0f; act2[(size_t(ti)*8u+(sl))*FF+j] = half(gc * (1.0f/(1.0f+exp(-v))) * uc); } \
        } while (0)
        FIN2(b2_s[u * M + c0], t0, acc0);
        if (has1) FIN2(b2_s[u * M + c0 + 1u], t1, acc1);
        #undef FIN2
    }
"""

_MOE_B2_DN_3BIT_SRC = """
    uint u = threadgroup_position_in_grid.y;
    int e = b2_e[u];
    if (e < 0) return;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    uint tid = thread_position_in_threadgroup.x;
    uint r_in_sg = lane >> 3; uint q = lane & 7u; uint grp_half = q >> 2; uint sub4 = q & 3u;
    uint d = threadgroup_position_in_grid.x * 16u + sg * 4u + r_in_sg;
    if (d >= K) return;
    uint cnt = b2_c[u];
    const uint N_GRP = FF / 128u;
    const size_t row_abs = size_t(e) * K + d;
    threadgroup half4 shA[2 * 64];
    uint so = grp_half * 32u + sub4 * 8u;

    for (uint c0 = 0u; c0 < cnt; c0 += 2u) {
        size_t o0 = size_t(b2_t[u*M+c0]) * 8u + b2_s[u*M+c0];
        bool has1 = (c0 + 1u < cnt);
        size_t o1 = has1 ? (size_t(b2_t[u*M+c0+1u]) * 8u + b2_s[u*M+c0+1u]) : o0;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint g2 = 0u; g2 < (N_GRP + 1u) / 2u; ++g2) {
            uint g = g2 * 2u + grp_half;
            uint k_off0 = g2 * 64u + (tid & 63u);
            if (tid < 64u) shA[tid] = (k_off0 < (FF >> 2)) ? ((device const half4*)(act2 + o0 * FF))[k_off0] : half4(0.0h);
            else shA[64u + (tid - 64u)] = (k_off0 < (FF >> 2)) ? ((device const half4*)(act2 + o1 * FF))[k_off0] : half4(0.0h);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (g < N_GRP) {
                size_t sb_off = row_abs * N_GRP + g;
                float sc = float(dn_s[sb_off]), bi = float(dn_b[sb_off]);
                device const uint32_t* wp = dn_w + sb_off * 12u + sub4 * 3u;
                uint w0 = wp[0], w1 = wp[1], w2 = wp[2];
                half dq0=0.0h, dq1=0.0h, sx0=0.0h, sx1=0.0h;
                #define DA(qA, qB, o) do { \
                    half4 a0=shA[so+(o)], a1=shA[so+(o)+1]; dq0+=dot(qA,a0)+dot(qB,a1); half4 s4=a0+a1; sx0+=(s4.x+s4.y)+(s4.z+s4.w); \
                    half4 b0=shA[64+so+(o)], b1=shA[64+so+(o)+1]; dq1+=dot(qA,b0)+dot(qB,b1); half4 t4=b0+b1; sx1+=(t4.x+t4.y)+(t4.z+t4.w); \
                } while (0)
                { half4 qA = as_type<half4>(ushort4((w0&7u)|0x6400u,((w0>>3)&7u)|0x6400u,((w0>>6)&7u)|0x6400u,((w0>>9)&7u)|0x6400u))-1024.0h; half4 qB = as_type<half4>(ushort4(((w0>>12)&7u)|0x6400u,((w0>>15)&7u)|0x6400u,((w0>>18)&7u)|0x6400u,((w0>>21)&7u)|0x6400u))-1024.0h; DA(qA,qB,0); }
                { half4 qA = as_type<half4>(ushort4(((w0>>24)&7u)|0x6400u,((w0>>27)&7u)|0x6400u,(((w0>>30)|((w1&1u)<<2))&7u)|0x6400u,((w1>>1)&7u)|0x6400u))-1024.0h; half4 qB = as_type<half4>(ushort4(((w1>>4)&7u)|0x6400u,((w1>>7)&7u)|0x6400u,((w1>>10)&7u)|0x6400u,((w1>>13)&7u)|0x6400u))-1024.0h; DA(qA,qB,2); }
                { half4 qA = as_type<half4>(ushort4(((w1>>16)&7u)|0x6400u,((w1>>19)&7u)|0x6400u,((w1>>22)&7u)|0x6400u,((w1>>25)&7u)|0x6400u))-1024.0h; half4 qB = as_type<half4>(ushort4(((w1>>28)&7u)|0x6400u,(((w1>>31)|((w2&3u)<<1))&7u)|0x6400u,((w2>>2)&7u)|0x6400u,((w2>>5)&7u)|0x6400u))-1024.0h; DA(qA,qB,4); }
                { half4 qA = as_type<half4>(ushort4(((w2>>8)&7u)|0x6400u,((w2>>11)&7u)|0x6400u,((w2>>14)&7u)|0x6400u,((w2>>17)&7u)|0x6400u))-1024.0h; half4 qB = as_type<half4>(ushort4(((w2>>20)&7u)|0x6400u,((w2>>23)&7u)|0x6400u,((w2>>26)&7u)|0x6400u,((w2>>29)&7u)|0x6400u))-1024.0h; DA(qA,qB,6); }
                #undef DA
                acc0 = fma(float(dq0), sc, fma(float(sx0), bi, acc0));
                acc1 = fma(float(dq1), sc, fma(float(sx1), bi, acc1));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        acc0 += simd_shuffle_xor(acc0,1u); acc0 += simd_shuffle_xor(acc0,2u); acc0 += simd_shuffle_xor(acc0,4u);
        if (q == 0u) out2[o0 * K + d] = bfloat16_t(acc0);
        if (has1) {
            acc1 += simd_shuffle_xor(acc1,1u); acc1 += simd_shuffle_xor(acc1,2u); acc1 += simd_shuffle_xor(acc1,4u);
            if (q == 0u) out2[o1 * K + d] = bfloat16_t(acc1);
        }
    }
"""

_MOE_COMBINE2_SRC = """
    uint d4 = thread_position_in_grid.x;
    uint n = thread_position_in_grid.y;
    uint D4 = D >> 2;
    if (d4 >= D4 || n >= N) return;
    float4 acc = float4(0.0f);
    device const bfloat4* p1 = (device const bfloat4*)out1;
    device const bfloat4* p2 = (device const bfloat4*)out2;
    size_t wbase = size_t(n) * 8u;
    for (uint k = 0u; k < 8u; ++k) {
        int u1 = slot_b1_u[wbase + k];
        float4 yv = (u1 >= 0) ? float4(p1[size_t(u1) * D4 + d4]) : float4(p2[(wbase + k) * D4 + d4]);
        acc = fma(yv, float(w[wbase + k]), acc);
    }
    ((device bfloat4*)(out + size_t(n) * D))[d4] = bfloat4(acc);
"""

_moe_b1_gu_3bit_kernel = mx.fast.metal_kernel(
    name="ink2_fast_moe_b1_gu_3bit",
    input_names=["x_h", "x_sum", "gu_w", "gu_s", "gu_b", "b1_e", "b1_t"],
    output_names=["act1"],
    source=_MOE_B1_GU_3BIT_SRC,
)

_moe_b1_dn_3bit_kernel = mx.fast.metal_kernel(
    name="ink2_fast_moe_b1_dn_3bit",
    input_names=["act1", "dn_w", "dn_s", "dn_b", "b1_e"],
    output_names=["out1"],
    source=_MOE_B1_DN_3BIT_SRC,
)

_moe_b2_gu_3bit_kernel = mx.fast.metal_kernel(
    name="ink2_fast_moe_b2_gu_3bit",
    input_names=["x_h", "x_sum", "gu_w", "gu_s", "gu_b", "b2_e", "b2_c", "b2_t", "b2_s"],
    output_names=["act2"],
    source=_MOE_B2_GU_3BIT_SRC,
)

_moe_b2_dn_3bit_kernel = mx.fast.metal_kernel(
    name="ink2_fast_moe_b2_dn_3bit",
    input_names=["act2", "dn_w", "dn_s", "dn_b", "b2_e", "b2_c", "b2_t", "b2_s"],
    output_names=["out2"],
    source=_MOE_B2_DN_3BIT_SRC,
)

_moe_combine2_kernel = mx.fast.metal_kernel(
    name="ink2_fast_moe_combine2",
    input_names=["out1", "out2", "slot_b1_u", "w"],
    output_names=["out"],
    source=_MOE_COMBINE2_SRC,
)


def fused_moe_unique_3bit(
    x: mx.array,
    exp_idx: mx.array,
    exp_w: mx.array,
    gu_w: mx.array,
    gu_s: mx.array,
    gu_b: mx.array,
    dn_w: mx.array,
    dn_s: mx.array,
    dn_b: mx.array,
) -> mx.array:
    """Expert-coalesced 3-bit MoE for M in 1..16 (B*L <= 16), top_k=8, E=128, gs=128.
    x: (..., K) bf16, exp_idx: (..., 8) uint32, exp_w: (..., 8) f32 -> (..., K) bf16."""
    orig_prefix = x.shape[:-1]
    K = x.shape[-1]
    M = x.size // K
    FF = gu_w.shape[1] // 2
    n_grp = K // 128

    if M == 1:
        xh = x.reshape(K).astype(mx.float16)
        xs = mx.sum(xh.reshape(n_grp, 128).astype(mx.float32), axis=-1)
        idx8 = exp_idx.reshape(8).astype(mx.uint32)
        act = _moe_m1_gu_3bit_kernel(
            inputs=[xh, xs, idx8, gu_w, gu_s, gu_b],
            template=[("K", K), ("FF", FF)],
            grid=(((FF + 7) // 8) * 128, 8, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(8, FF)],
            output_dtypes=[mx.float16],
        )[0]
        slot_out = _moe_m1_dn_3bit_kernel(
            inputs=[act, idx8, dn_w, dn_s, dn_b],
            template=[("K", K), ("FF", FF)],
            grid=(((K + 15) // 16) * 128, 8, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(8, K)],
            output_dtypes=[mx.bfloat16],
        )[0]
        return fused_moe_combine(slot_out[None, :, :], exp_w.reshape(1, 8)).reshape(*orig_prefix, K)

    max_u1 = min(M * 8, 128)
    max_u2 = min(M * 4, 128)
    xh = x.reshape(M, K).astype(mx.float16)
    xs = mx.sum(xh.reshape(M, n_grp, 128).astype(mx.float32), axis=-1)
    idx_flat = exp_idx.reshape(M * 8).astype(mx.uint32)

    b1_e, b1_t, b2_e, b2_c, b2_t, b2_s, slot_b1_u = _moe_group2_kernel(
        inputs=[idx_flat],
        template=[("M", M), ("MAX_U1", max_u1), ("MAX_U2", max_u2)],
        grid=(128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(max_u1,), (max_u1,), (max_u2,), (max_u2,), (max_u2, M), (max_u2, M), (M * 8,)],
        output_dtypes=[mx.int32, mx.uint32, mx.int32, mx.uint32, mx.uint32, mx.uint32, mx.int32],
    )
    act1 = _moe_b1_gu_3bit_kernel(
        inputs=[xh, xs, gu_w, gu_s, gu_b, b1_e, b1_t],
        template=[("M", M), ("K", K), ("FF", FF)],
        grid=(((FF + 7) // 8) * 128, max_u1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(max_u1, FF)],
        output_dtypes=[mx.float16],
    )[0]
    out1 = _moe_b1_dn_3bit_kernel(
        inputs=[act1, dn_w, dn_s, dn_b, b1_e],
        template=[("K", K), ("FF", FF)],
        grid=(((K + 15) // 16) * 128, max_u1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(max_u1, K)],
        output_dtypes=[mx.bfloat16],
    )[0]
    act2 = _moe_b2_gu_3bit_kernel(
        inputs=[xh, xs, gu_w, gu_s, gu_b, b2_e, b2_c, b2_t, b2_s],
        template=[("M", M), ("K", K), ("FF", FF)],
        grid=(((FF + 7) // 8) * 128, max_u2, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(M * 8, FF)],
        output_dtypes=[mx.float16],
    )[0]
    out2 = _moe_b2_dn_3bit_kernel(
        inputs=[act2, dn_w, dn_s, dn_b, b2_e, b2_c, b2_t, b2_s],
        template=[("M", M), ("K", K), ("FF", FF)],
        grid=(((K + 15) // 16) * 128, max_u2, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(M * 8, K)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return _moe_combine2_kernel(
        inputs=[out1, out2, slot_b1_u, exp_w.reshape(M, 8).astype(mx.float32)],
        template=[("N", M), ("D", K)],
        grid=((((K // 4) + 127) // 128) * 128, M, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(M, K)],
        output_dtypes=[mx.bfloat16],
    )[0].reshape(*orig_prefix, K)


def self_test() -> None:
    """Verify every fused kernel matches the reference mlx_lm math."""
    import time
    from mlx_lm.models.inkling2.layers import (
        DynamicShortConvolution,
        MessageGate,
        ShortConvolution,
        _attention_reference,
        _l2_clip,
        _softcapped_swiglu,
        unweighted_rms_norm,
    )

    mx.random.seed(42)

    # 1. ShortConvolution
    for B, L, D in [(1, 1, 2304), (1, 4, 2304), (4, 1, 1024)]:
        sc = ShortConvolution(D, 4)
        sc.conv1d.weight = mx.random.normal((D, 4, 1)).astype(mx.bfloat16) * 0.2
        x = mx.random.normal((B, L, D)).astype(mx.bfloat16)
        st = mx.random.normal((B, 3, D)).astype(mx.bfloat16)
        ref_out, ref_win = sc(x, st, None)
        ref_st = ref_win[:, -3:, :]
        got_out, got_st = short_conv_step(x, st, sc.conv1d.weight[:, :, 0])
        err_o = float(mx.max(mx.abs(ref_out.astype(mx.float32) - got_out.astype(mx.float32))).item())
        err_s = float(mx.max(mx.abs(ref_st.astype(mx.float32) - got_st.astype(mx.float32))).item())
        assert err_o < 2e-2 and err_s == 0.0, (B, L, D, err_o, err_s)
    print("short_conv_step: PASS")

    # 2. DynamicShortConvolution
    for B, L in [(1, 1), (1, 4), (4, 1)]:
        D, H = 1024, 8
        dsc = DynamicShortConvolution(D, 2304, H, 4)
        dsc.static_weight = mx.random.normal((4, D)).astype(mx.bfloat16) * 0.2
        dsc.weight_proj.weight = mx.random.normal((H * 4, 2304)).astype(mx.bfloat16) * 0.02
        x = mx.random.normal((B, L, D)).astype(mx.bfloat16)
        din = mx.random.normal((B, L, 2304)).astype(mx.bfloat16)
        st = mx.random.normal((B, 3, D)).astype(mx.bfloat16)
        ref_out, ref_win = dsc(x, din, st, None)
        ref_st = ref_win[:, -3:, :]
        dyn_w = dsc.weight_proj(din)
        got_out, got_st = dyn_short_conv_step(x, dyn_w, st, dsc.static_weight, H)
        err_o = float(mx.max(mx.abs(ref_out.astype(mx.float32) - got_out.astype(mx.float32))).item())
        err_s = float(mx.max(mx.abs(ref_st.astype(mx.float32) - got_st.astype(mx.float32))).item())
        assert err_o < 2e-2 and err_s == 0.0, (B, L, err_o, err_s)
    print("dyn_short_conv_step: PASS")

    # 3. MessageGate (G=1 and G=3 shared h)
    D, R = 2304, 64
    gates = []
    for _ in range(3):
        mg = MessageGate(D, R)
        mg.down_proj.weight = mx.random.normal((R, 2 * D)).astype(mx.bfloat16) * 0.02
        mg.forget_gate_proj.weight = mx.random.normal((D, R)).astype(mx.float32) * 0.05
        mg.message_gate_proj.weight = mx.random.normal((D, R)).astype(mx.float32) * 0.05
        gates.append(mg)
    h = mx.random.normal((2, 3, D)).astype(mx.bfloat16)
    msgs = mx.random.normal((2, 3, 3, D)).astype(mx.float32)
    ref_list = [gates[i](h.astype(mx.float32), msgs[..., i, :], mx.bfloat16) for i in range(3)]
    ref_3 = mx.stack(ref_list, axis=-2)
    wdq, sd = zip(*[quantize_i8_per_row(g.down_proj.weight) for g in gates])
    wfq, sf = zip(*[quantize_i8_per_row(g.forget_gate_proj.weight) for g in gates])
    wmq, sm = zip(*[quantize_i8_per_row(g.message_gate_proj.weight) for g in gates])
    got_3 = fused_message_gate_i8(
        h[..., None, :], msgs,
        mx.stack(wdq), mx.stack(sd),
        mx.stack(wfq), mx.stack(sf),
        mx.stack(wmq), mx.stack(sm),
        h_shared=True,
    )
    # Check exact match against dequantized int8 weights (proves zero kernel bug!)
    ref_dq_list = []
    for i in range(3):
        st = mx.concatenate([unweighted_rms_norm(h.astype(mx.float32)), unweighted_rms_norm(msgs[..., i, :])], axis=-1)
        z = st @ (wdq[i].astype(mx.float32) * sd[i][:, None]).T
        fg = mx.tanh(z @ (wfq[i].astype(mx.float32) * sf[i][:, None]).T)
        mg = mx.tanh(z @ (wmq[i].astype(mx.float32) * sm[i][:, None]).T)
        ref_dq_list.append((1.0 - fg) * h.astype(mx.float32) + mg * msgs[..., i, :])
    ref_dq = mx.stack(ref_dq_list, axis=-2)
    err_exact = float(mx.max(mx.abs(ref_dq - got_3)).item())
    err_mg_mean = float(mx.mean(mx.abs(ref_3 - got_3)).item())
    assert err_exact < 2e-3, f"MessageGate exact kernel err={err_exact}"
    print(f"fused_message_gate_i8 (G=3): PASS (kernel_err={err_exact:.5f}, i8_vs_f32_mean={err_mg_mean:.5f})")

    # 4. Attn prep
    B, L = 2, 4
    q = mx.random.normal((B, L, 3072)).astype(mx.bfloat16) * 5.0
    k = mx.random.normal((B, L, 1024)).astype(mx.bfloat16) * 5.0
    v = mx.random.normal((B, L, 1024)).astype(mx.bfloat16)
    r = mx.random.normal((B, L, 384)).astype(mx.bfloat16) * 3.0
    qsc = mx.random.normal((24, 128)).astype(mx.bfloat16) + 1.0
    rsc = mx.random.normal((24, 16)).astype(mx.bfloat16) + 1.0
    tau = mx.array([1.0, 1.05, 1.1, 1.15], dtype=mx.float32)
    gq, gk, gv, gr = fused_attn_prep(q, k, v, r, qsc, rsc, tau=tau)
    rq = (_l2_clip(q.reshape(B, L, 24, 128), qsc, 22.627416997969522).astype(mx.float32) * tau[None, :, None, None]).astype(mx.bfloat16).transpose(0, 2, 1, 3)
    rk = _l2_clip(k.reshape(B, L, 8, 128), 1.0, 22.627416997969522).transpose(0, 2, 1, 3)
    rv = unweighted_rms_norm(v.reshape(B, L, 8, 128).astype(mx.float32), 1e-6).astype(mx.bfloat16).transpose(0, 2, 1, 3)
    rr = (_l2_clip(r.reshape(B, L, 24, 16), rsc, 8.0).astype(mx.float32) * tau[None, :, None, None]).astype(mx.bfloat16)
    for name, a, b in [("q", rq, gq), ("k", rk, gk), ("v", rv, gv), ("r", rr, gr)]:
        diff = mx.abs(a.astype(mx.float32) - b.astype(mx.float32))
        emax = float(mx.max(diff).item())
        emean = float(mx.mean(diff).item())
        assert emax <= 0.125 and emean < 5e-3, (name, emax, emean)
    print("fused_attn_prep: PASS")

    # 5. Relative decode/verify attention (linear full AND wrapped SWA ring!)
    for window, max_s, qpos0, L in [(0, 256, 70, 4), (1024, 1279, 1277, 4), (1024, 1024, 25, 1)]:
        B = 2
        q_a = mx.random.normal((B, 24, L, 128)).astype(mx.bfloat16) * 0.2
        k_full = mx.random.normal((B, 8, qpos0 + L, 128)).astype(mx.bfloat16) * 0.2
        v_full = mx.random.normal((B, 8, qpos0 + L, 128)).astype(mx.bfloat16) * 0.2
        # Build ring/linear cache
        kc = mx.zeros((B, 8, max_s, 128), dtype=mx.bfloat16)
        vc = mx.zeros((B, 8, max_s, 128), dtype=mx.bfloat16)
        if window > 0:
            p0 = max(0, qpos0 + L - max_s)
            idxs = mx.array([p % max_s for p in range(p0, qpos0 + L)], dtype=mx.int32)
            kc[:, :, idxs, :] = k_full[:, :, p0:, :]
            vc[:, :, idxs, :] = v_full[:, :, p0:, :]
        else:
            kc[:, :, : qpos0 + L, :] = k_full
            vc[:, :, : qpos0 + L, :] = v_full
        pb = mx.random.normal((B, L, 24, 1024)).astype(mx.bfloat16) * 0.1
        sk = mx.random.normal((B, L, 24)).astype(mx.bfloat16) * 0.1
        gt = mx.random.normal((B, L, 3072)).astype(mx.bfloat16)
        got = fused_rel_decode_attn(q_a, kc, vc, pb, sk, gt, mx.array([qpos0], dtype=mx.int32), 128**-0.5, window)
        qp = mx.arange(qpos0, qpos0 + L)
        kp = mx.arange(0, qpos0 + L)
        ref = _attention_reference(q_a, k_full, v_full, pb, sk, scale=128**-0.5, window=window, query_positions=qp, key_positions=kp)
        ref = (ref.reshape(B, L, 3072).astype(mx.float32) * mx.sigmoid(gt.astype(mx.float32))).astype(mx.bfloat16)
        e = float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))).item())
        assert e < 2e-2, (window, qpos0, L, e)
    print("fused_rel_decode_attn (full + SWA wrapped ring): PASS")

    # 6. SwiGLU + Combine
    gu = mx.random.normal((2, 4, 8, 1, 2304)).astype(mx.bfloat16)
    ref_sw = _softcapped_swiglu(gu[..., 0::2], gu[..., 1::2], 4.0, 25.0)
    got_sw = fused_swiglu_interleaved(gu)
    assert float(mx.max(mx.abs(ref_sw.astype(mx.float32) - got_sw.astype(mx.float32))).item()) < 2e-2
    yy = mx.random.normal((2, 4, 8, 2304)).astype(mx.bfloat16)
    ww = mx.random.normal((2, 4, 8)).astype(mx.float32)
    ref_cb = (yy * ww[..., None]).sum(axis=-2).astype(mx.bfloat16)
    got_cb = fused_moe_combine(yy, ww)
    assert float(mx.max(mx.abs(ref_cb.astype(mx.float32) - got_cb.astype(mx.float32))).item()) < 5e-2
    print("fused_swiglu_interleaved & fused_moe_combine: PASS")

    # 7. fused_qmm_small_m (bits=4, 6, 8 across M=1, 4, 6, 16)
    W_q = mx.random.normal((512, 2304)).astype(mx.bfloat16) * 0.05
    for bits in (4, 6, 8):
        wq, ws, wb = mx.quantize(W_q, group_size=64, bits=bits)
        ws, wb = ws.astype(mx.bfloat16), wb.astype(mx.bfloat16)
        for M_q in (1, 4, 6, 16):
            xm = mx.random.normal((1, M_q, 2304)).astype(mx.bfloat16)
            ref = mx.quantized_matmul(xm, wq, ws, wb, transpose=True, group_size=64, bits=bits)
            got = fused_qmm_small_m(xm, wq, ws, wb, bits=bits, group_size=64)
            diff = mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))
            e_ref = float(mx.max(diff).item())
            e_mean = float(mx.mean(diff).item())
            assert e_ref <= 0.125 and e_mean < 5e-3, (bits, M_q, e_ref, e_mean)
    print("fused_qmm_small_m (4/6/8-bit, M=1, 4, 6, 16): PASS")

    # 8. fused_moe_unique_3bit (M=1, 6, 16 + bit-exact M=1==M=6[0]!)
    import numpy as np
    E_t, K_t, FF_t = 128, 256, 256
    Wgu = mx.random.normal((E_t, 2 * FF_t, K_t)).astype(mx.bfloat16) * 0.05
    Wdn = mx.random.normal((E_t, K_t, FF_t)).astype(mx.bfloat16) * 0.05
    gu_w, gu_s, gu_b = mx.quantize(Wgu, group_size=128, bits=3)
    dn_w, dn_s, dn_b = mx.quantize(Wdn, group_size=128, bits=3)
    gu_s, gu_b, dn_s, dn_b = gu_s.astype(mx.bfloat16), gu_b.astype(mx.bfloat16), dn_s.astype(mx.bfloat16), dn_b.astype(mx.bfloat16)
    for M_t in (1, 6, 16):
        xm = mx.random.normal((1, M_t, K_t)).astype(mx.bfloat16)
        # Create realistic overlapping top-8 distinct experts per token (pool of 24 hot experts!)
        np_idx = np.array([np.random.choice(24, size=8, replace=False) for _ in range(M_t)], dtype=np.uint32)[None]
        im = mx.array(np_idx, dtype=mx.uint32)
        wm = mx.softmax(mx.random.normal((1, M_t, 8)), axis=-1).astype(mx.float32)
        xe = mx.expand_dims(xm, (-2, -3))
        gu_ref = mx.gather_qmm(xe, gu_w, gu_s, gu_b, rhs_indices=im, transpose=True, group_size=128, bits=3)
        act_ref = fused_swiglu_interleaved(gu_ref)
        dn_ref = mx.gather_qmm(act_ref, dn_w, dn_s, dn_b, rhs_indices=im, transpose=True, group_size=128, bits=3)
        ref_m = fused_moe_combine(dn_ref.squeeze(-2), wm)
        got_m = fused_moe_unique_3bit(xm, im, wm, gu_w, gu_s, gu_b, dn_w, dn_s, dn_b)
        e_m = float(mx.max(mx.abs(ref_m.astype(mx.float32) - got_m.astype(mx.float32))).item())
        assert e_m < 5e-2, (M_t, e_m)
        if M_t == 6:
            got_1 = fused_moe_unique_3bit(xm[:, :1, :], im[:, :1, :], wm[:, :1, :], gu_w, gu_s, gu_b, dn_w, dn_s, dn_b)
            e_bit = float(mx.max(mx.abs(got_1[0, 0].astype(mx.float32) - got_m[0, 0].astype(mx.float32))).item())
            assert e_bit == 0.0, f"MoE M=1 vs M=6[0] not bit-exact: {e_bit}"
    print("fused_moe_unique_3bit (M=1, 6, 16, bit-exact M=1==M=6[0]): PASS")

    # Quick micro-benchmark of 192x convs + 24x(3+1) MessageGates vs old times (4.20 ms & 6.59 ms)!
    x1 = mx.random.normal((1, 1, 2304)).astype(mx.bfloat16)
    s1 = mx.zeros((1, 3, 2304), dtype=mx.bfloat16)
    w1 = mx.random.normal((2304, 4)).astype(mx.bfloat16) * 0.2
    mx.eval(x1, s1, w1)
    def run_192_conv():
        h, st = x1, s1
        for _ in range(192):
            h, st = short_conv_step(h, st, w1)
        return h
    mx.eval(run_192_conv())
    t0 = time.perf_counter()
    for _ in range(10):
        mx.eval(run_192_conv())
    print(f"192x fused short_conv_step: {(time.perf_counter()-t0)/10*1000:.2f} ms (was 4.20 ms)")

    h_mg = mx.random.normal((1, 1, 1, 2304)).astype(mx.bfloat16)
    m_mg = mx.random.normal((1, 1, 3, 2304)).astype(mx.float32)
    wdq_s, sd_s = mx.stack(wdq), mx.stack(sd)
    wfq_s, sf_s = mx.stack(wfq), mx.stack(sf)
    wmq_s, sm_s = mx.stack(wmq), mx.stack(sm)
    mx.eval(h_mg, m_mg, wdq_s, sd_s, wfq_s, sf_s, wmq_s, sm_s)
    def run_mg_24():
        o = h_mg
        for _ in range(24):
            o = fused_message_gate_i8(h_mg, m_mg, wdq_s, sd_s, wfq_s, sf_s, wmq_s, sm_s, h_shared=True)
        return o
    mx.eval(run_mg_24())
    t0 = time.perf_counter()
    for _ in range(10):
        mx.eval(run_mg_24())
    print(f"24x3 fused_message_gate_i8: {(time.perf_counter()-t0)/10*1000:.2f} ms (was 6.59 ms for 24x4)")


if __name__ == "__main__":
    self_test()
