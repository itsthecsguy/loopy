// Muse Glimmer 1.5 target non-weight Metal kernels (`ShaderSuite::GlimmerOps`).
// All kernels target standard Metal 2.4 (`simd_sum` / `simd_max`, no Metal 3/4 features)
// so they run identically on bare-metal Apple Silicon and virtualized M6 (Apple Paravirtual).

#define GLM_TREE_DEPTH 32u
#define GLM_SPLIT_KEYS 128u
#define GLM_MAX_HD 256u

struct GlmRmsParams {
    uint n_tok;
    uint d;
    uint x_stride;
    uint out_stride;
    uint act_quant;   // 0 = None, 1 = Int8, 2 = Int16
    float eps;
    uint _pad0;
    uint _pad1;
};

struct GlmPostNormResParams {
    uint n_tok;
    uint d;
    uint x_stride;
    uint y_stride;
    float eps;
    float pre_eps;
    uint out_stride;
    uint act_quant;
};

struct GlmSwigluParams {
    uint n_tok;
    uint ff;
    uint gate_stride;
    uint up_stride;
    uint out_stride;
    uint act_quant;   // 0 = None, 1 = Int8, 2 = Int16
    uint _pad0;
    uint _pad1;
};

struct GlmQkRopeKvParams {
    uint n_tok;
    uint n_heads;
    uint n_kv_heads;
    uint hd;
    uint rope_dim;
    uint q_stride;
    uint k_stride;
    uint v_stride;
    uint kv_dim;
    uint kv_slot_stride; // elements per slot (kv_cap * kv_dim)
    uint pos0;
    uint slot0;
    uint mode;           // 0 = contiguous, 1 = batch, 2 = tree
    uint is_swa;         // 1 = ring-buffer SWA KV wrap (and legacy RoPE when _pad0 == 0)
    float eps;
    uint _pad0;          // rope_mode: 0 = legacy glimmer, 1 = interleaved, 2 = NeoX split-half, 3 = NoPE
};

struct GlmAttnParams {
    uint n_tok;
    uint n_heads;
    uint n_kv_heads;
    uint hd;
    uint q_stride;
    uint gate_stride;
    uint out_stride;
    uint kv_dim;
    uint kv_slot_stride;
    uint pos0;
    uint slot0;
    uint sliding_window;
    uint is_swa;
    uint mode;           // 0 = contiguous, 1 = batch, 2 = tree
    uint n_splits;
    float scale;
};

struct GlmTreeCommitParams {
    uint n_keep;
    uint kv_dim;
    uint pos0;
    uint _pad0;
    uint kv_cap;
    uint _pad1;
    uint _pad2;
    uint _pad3;
};

inline uint glm_kv_pos(uint pos, uint kv_cap, uint is_swa) {
    if (is_swa == 0u || kv_cap == 0u) return pos;
    return ((kv_cap & (kv_cap - 1u)) == 0u) ? (pos & (kv_cap - 1u)) : (pos % kv_cap);
}

struct GlmArgmaxParams {
    uint n_tok;
    uint vocab;
    uint stride;
    uint n_tg;
    float logit_scale;
    float softcap;
    uint _pad0;
    uint _pad1;
};

struct GlmCopyTapParams {
    uint n_tok;
    uint d;
    uint src_stride;
    uint tap_idx;
    uint n_taps;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

inline float glm_tg_sum(float val, uint lid, uint nthr, threadgroup float* smem) {
    float s = simd_sum(val);
    if ((lid & 31u) == 0u) smem[lid >> 5] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (nthr + 31u) >> 5;
    float total = 0.0f;
    if (lid < 32u) {
        total = (lid < n_sg) ? smem[lid] : 0.0f;
        total = simd_sum(total);
        if (lid == 0u) smem[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

inline float glm_tg_max(float val, uint lid, uint nthr, threadgroup float* smem) {
    float m = simd_max(val);
    if ((lid & 31u) == 0u) smem[lid >> 5] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (nthr + 31u) >> 5;
    float total = -INFINITY;
    if (lid < 32u) {
        total = (lid < n_sg) ? smem[lid] : -INFINITY;
        total = simd_max(total);
        if (lid == 0u) smem[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

inline float glm_act_scale(float amax, uint act_quant) {
    if (act_quant == 1u) {
        float raw = max(amax / 127.0f, 5.9604645e-8f);
        float s = float(half(raw));
        return isfinite(s) ? s : 65504.0f;
    }
    return max(amax / 32639.0f, 5.9604645e-8f);
}

inline float glm_quant_val(float v, float scale, uint act_quant) {
    float lim = (act_quant == 1u) ? 127.0f : 32639.0f;
    return clamp(rint(v / scale), -lim, lim) * scale;
}

// 1 threadgroup (256 threads) per token.
kernel void glm_rms_norm(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GlmRmsParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint nthr [[threads_per_threadgroup]]
) {
    if (tgid >= p.n_tok) return;
    threadgroup float smem[32];
    device const float* xr = x + ulong(tgid) * p.x_stride;
    device float* yr = out + ulong(tgid) * p.out_stride;

    float ss = 0.0f;
    for (uint i = lid; i < p.d; i += nthr) {
        float v = xr[i];
        ss += v * v;
    }
    float mean_sq = glm_tg_sum(ss, lid, nthr, smem) / float(p.d);
    float inv = rsqrt(mean_sq + p.eps);

    if (p.act_quant == 0u) {
        for (uint i = lid; i < p.d; i += nthr) {
            yr[i] = xr[i] * inv * w[i];
        }
        return;
    }

    float amax = 0.0f;
    for (uint i = lid; i < p.d; i += nthr) {
        float v = xr[i] * inv * w[i];
        yr[i] = v;
        amax = max(amax, fabs(v));
    }
    amax = glm_tg_max(amax, lid, nthr, smem);
    float scale = glm_act_scale(amax, p.act_quant);
    for (uint i = lid; i < p.d; i += nthr) {
        yr[i] = glm_quant_val(yr[i], scale, p.act_quant);
    }
}

// Standalone in-place activation fake-quantization over [n_tok][d].
kernel void glm_fake_quant(
    device float* x [[buffer(0)]],
    constant GlmRmsParams& p [[buffer(1)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint nthr [[threads_per_threadgroup]]
) {
    if (tgid >= p.n_tok || p.act_quant == 0u) return;
    threadgroup float smem[32];
    device float* xr = x + ulong(tgid) * p.x_stride;
    float amax = 0.0f;
    for (uint i = lid; i < p.d; i += nthr) {
        amax = max(amax, fabs(xr[i]));
    }
    amax = glm_tg_max(amax, lid, nthr, smem);
    float scale = glm_act_scale(amax, p.act_quant);
    for (uint i = lid; i < p.d; i += nthr) {
        xr[i] = glm_quant_val(xr[i], scale, p.act_quant);
    }
}

// Fused post-norm + residual add: x[t] += rms_norm(y[t], eps) * post_w.
// When `p.eps < 0.0f`, skips post-norm and `w` read and does plain `x[t] += y[t]`.
kernel void glm_post_norm_res(
    device float* x [[buffer(0)]],
    device const float* y [[buffer(1)]],
    device const float* w [[buffer(2)]],
    constant GlmPostNormResParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint nthr [[threads_per_threadgroup]]
) {
    if (tgid >= p.n_tok) return;
    threadgroup float smem[32];
    device float* xr = x + ulong(tgid) * p.x_stride;
    device const float* yr = y + ulong(tgid) * p.y_stride;

    if (p.eps < 0.0f) {
        for (uint i = lid; i < p.d; i += nthr) {
            xr[i] += yr[i];
        }
        return;
    }

    float ss = 0.0f;
    for (uint i = lid; i < p.d; i += nthr) {
        float v = yr[i];
        ss += v * v;
    }
    float inv = rsqrt(glm_tg_sum(ss, lid, nthr, smem) / float(p.d) + p.eps);
    for (uint i = lid; i < p.d; i += nthr) {
        xr[i] += yr[i] * inv * w[i];
    }
}

// Fused post-norm + residual add + next pre-norm:
//   x[t] += (p.eps < 0 ? y[t] : rms_norm(y[t], eps) * post_w)
//   out[t] = rms_norm(x[t], pre_eps) * pre_w (+ optional act_quant)
// Eliminates 103 full-tensor kernel launches + 103 GPU barriers + 103 round-trips of x per pass.
kernel void glm_post_norm_res_pre_norm(
    device float* x [[buffer(0)]],
    device const float* y [[buffer(1)]],
    device const float* post_w [[buffer(2)]],
    device const float* pre_w [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant GlmPostNormResParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint nthr [[threads_per_threadgroup]]
) {
    if (tgid >= p.n_tok) return;
    threadgroup float smem[32];
    device float* xr = x + ulong(tgid) * p.x_stride;
    device const float* yr = y + ulong(tgid) * p.y_stride;
    device float* hr = out + ulong(tgid) * p.out_stride;

    float ssx = 0.0f;
    if (p.eps < 0.0f) {
        for (uint i = lid; i < p.d; i += nthr) {
            float xv = xr[i] + yr[i];
            xr[i] = xv;
            ssx += xv * xv;
        }
    } else {
        float ssy = 0.0f;
        for (uint i = lid; i < p.d; i += nthr) {
            float v = yr[i];
            ssy += v * v;
        }
        float inv_y = rsqrt(glm_tg_sum(ssy, lid, nthr, smem) / float(p.d) + p.eps);

        for (uint i = lid; i < p.d; i += nthr) {
            float xv = xr[i] + yr[i] * inv_y * post_w[i];
            xr[i] = xv;
            ssx += xv * xv;
        }
    }
    float inv_x = rsqrt(glm_tg_sum(ssx, lid, nthr, smem) / float(p.d) + p.pre_eps);

    if (p.act_quant == 0u) {
        for (uint i = lid; i < p.d; i += nthr) {
            hr[i] = xr[i] * inv_x * pre_w[i];
        }
        return;
    }

    float amax = 0.0f;
    for (uint i = lid; i < p.d; i += nthr) {
        float v = xr[i] * inv_x * pre_w[i];
        hr[i] = v;
        amax = max(amax, fabs(v));
    }
    amax = glm_tg_max(amax, lid, nthr, smem);
    float scale = glm_act_scale(amax, p.act_quant);
    for (uint i = lid; i < p.d; i += nthr) {
        hr[i] = glm_quant_val(hr[i], scale, p.act_quant);
    }
}

// Fused SwiGLU: out = silu(gate) * up, with optional per-token activation quantization.
kernel void glm_swiglu(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GlmSwigluParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint nthr [[threads_per_threadgroup]]
) {
    if (tgid >= p.n_tok) return;
    threadgroup float smem[32];
    device const float* gr = gate + ulong(tgid) * p.gate_stride;
    device const float* ur = up + ulong(tgid) * p.up_stride;
    device float* yr = out + ulong(tgid) * p.out_stride;

    if (p.act_quant == 0u) {
        for (uint i = lid; i < p.ff; i += nthr) {
            float g = gr[i];
            float s = g / (1.0f + exp(-g));
            yr[i] = s * ur[i];
        }
        return;
    }

    float amax = 0.0f;
    for (uint i = lid; i < p.ff; i += nthr) {
        float g = gr[i];
        float v = (g / (1.0f + exp(-g))) * ur[i];
        yr[i] = v;
        amax = max(amax, fabs(v));
    }
    amax = glm_tg_max(amax, lid, nthr, smem);
    float scale = glm_act_scale(amax, p.act_quant);
    for (uint i = lid; i < p.ff; i += nthr) {
        yr[i] = glm_quant_val(yr[i], scale, p.act_quant);
    }
}

inline uint glm_nax_perm_vec(uint i_vec) {
    uint a = i_vec & 15u;
    return (i_vec & ~15u) + ((a & 3u) << 2) + (a >> 2);
}

// Fused RMSNorm + NAX-permuted f16 activation staging (`q4q_nax_x` layout).
// Writes both `out` (f32) and `xh` (permuted f16) in one pass when act_quant == 0 (d, x_stride, out_stride % 64 == 0).
kernel void glm_rms_norm_nax(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    device half4* xh [[buffer(3)]],
    constant GlmRmsParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint nthr [[threads_per_threadgroup]]
) {
    if (tgid >= p.n_tok) return;
    threadgroup float smem[32];
    device const float4* xr = (device const float4*)(x + ulong(tgid) * p.x_stride);
    device const float4* wr = (device const float4*)w;
    device float4* yr = (device float4*)(out + ulong(tgid) * p.out_stride);
    device half4* xhr = xh + ulong(tgid) * (p.out_stride >> 2);
    uint d4 = p.d >> 2;

    float ss = 0.0f;
    for (uint i = lid; i < d4; i += nthr) {
        float4 v = xr[i];
        ss += dot(v, v);
    }
    float inv = rsqrt(glm_tg_sum(ss, lid, nthr, smem) / float(p.d) + p.eps);

    for (uint i = lid; i < d4; i += nthr) {
        float4 v = xr[i] * inv * wr[i];
        yr[i] = v;
        xhr[glm_nax_perm_vec(i)] = half4(clamp(v, -65504.0f, 65504.0f));
    }
}

// Fused post-norm + residual add + next pre-norm + NAX-permuted f16 staging (`q4q_nax_x` layout).
// Eliminates `q4q_nax_x` dispatch + GPU barrier + round-trip of `h` before Q/K/V/Gate and Gate/Up!
kernel void glm_post_norm_res_pre_norm_nax(
    device float* x [[buffer(0)]],
    device const float* y [[buffer(1)]],
    device const float* post_w [[buffer(2)]],
    device const float* pre_w [[buffer(3)]],
    device float* out [[buffer(4)]],
    device half4* xh [[buffer(5)]],
    constant GlmPostNormResParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint nthr [[threads_per_threadgroup]]
) {
    if (tgid >= p.n_tok) return;
    threadgroup float smem[32];
    device float4* xr = (device float4*)(x + ulong(tgid) * p.x_stride);
    device const float4* yr = (device const float4*)(y + ulong(tgid) * p.y_stride);
    device const float4* pw = (device const float4*)post_w;
    device const float4* nw = (device const float4*)pre_w;
    device float4* hr = (device float4*)(out + ulong(tgid) * p.out_stride);
    device half4* xhr = xh + ulong(tgid) * (p.out_stride >> 2);
    uint d4 = p.d >> 2;

    float ssx = 0.0f;
    if (p.eps < 0.0f) {
        for (uint i = lid; i < d4; i += nthr) {
            float4 xv = xr[i] + yr[i];
            xr[i] = xv;
            ssx += dot(xv, xv);
        }
    } else {
        float ssy = 0.0f;
        for (uint i = lid; i < d4; i += nthr) {
            float4 v = yr[i];
            ssy += dot(v, v);
        }
        float inv_y = rsqrt(glm_tg_sum(ssy, lid, nthr, smem) / float(p.d) + p.eps);

        for (uint i = lid; i < d4; i += nthr) {
            float4 xv = xr[i] + yr[i] * inv_y * pw[i];
            xr[i] = xv;
            ssx += dot(xv, xv);
        }
    }
    float inv_x = rsqrt(glm_tg_sum(ssx, lid, nthr, smem) / float(p.d) + p.pre_eps);

    for (uint i = lid; i < d4; i += nthr) {
        float4 v = xr[i] * inv_x * nw[i];
        hr[i] = v;
        xhr[glm_nax_perm_vec(i)] = half4(clamp(v, -65504.0f, 65504.0f));
    }
}

// Fused SwiGLU + NAX-permuted f16 staging: writes `xh` directly (eliminating `ff_mid` + `q4q_nax_x` + barrier).
kernel void glm_swiglu_nax(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device half4* xh [[buffer(2)]],
    constant GlmSwigluParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint nthr [[threads_per_threadgroup]]
) {
    if (tgid >= p.n_tok) return;
    device const float4* gr = (device const float4*)(gate + ulong(tgid) * p.gate_stride);
    device const float4* ur = (device const float4*)(up + ulong(tgid) * p.up_stride);
    device half4* xhr = xh + ulong(tgid) * (p.out_stride >> 2);
    uint ff4 = p.ff >> 2;
    for (uint i = lid; i < ff4; i += nthr) {
        float4 g = gr[i];
        float4 v = (g / (1.0f + exp(-g))) * ur[i];
        xhr[glm_nax_perm_vec(i)] = half4(clamp(v, -65504.0f, 65504.0f));
    }
}

// Apply RoPE in-place to per-lane register vector `vals[8]` (element `i = lane + r*32`).
// `rope_mode`: 0 = legacy glimmer (interleaved iff is_swa != 0), 1 = force interleaved,
//              2 = force NeoX split-half `(j, j + rope_dim/2)`, 3 = force NoPE.
inline void glm_apply_rope(
    thread float* vals,
    device const float* rope_freq,
    threadgroup float* smem,
    uint rope_dim,
    uint pos,
    uint is_swa,
    uint rope_mode,
    uint lane
) {
    if (rope_dim == 0u) return;
    uint eff = (rope_mode == 0u) ? ((is_swa != 0u) ? 1u : 3u) : rope_mode;
    if (eff == 3u) return;

    if (eff == 1u) {
        for (uint r = 0u; r < 8u; ++r) {
            uint i = lane + r * 32u;
            if (i < rope_dim) {
                uint pair = i >> 1;
                float ang = float(pos) * rope_freq[pair];
                float s = sin(ang);
                float c = cos(ang);
                float partner = simd_shuffle_xor(vals[r], 1u);
                if ((i & 1u) == 0u) {
                    vals[r] = vals[r] * c - partner * s;
                } else {
                    vals[r] = partner * s + vals[r] * c;
                }
            }
        }
        return;
    }

    if (eff == 2u) {
        uint half_dim = rope_dim >> 1;
        if ((half_dim & 31u) == 0u) {
            uint stride_r = half_dim >> 5;
            for (uint r = 0u; r < stride_r; ++r) {
                uint j = lane + r * 32u;
                float ang = float(pos) * rope_freq[j];
                float s = sin(ang);
                float c = cos(ang);
                float x0 = vals[r];
                float x1 = vals[r + stride_r];
                vals[r] = x0 * c - x1 * s;
                vals[r + stride_r] = x0 * s + x1 * c;
            }
        } else {
            for (uint r = 0u; r < 8u; ++r) {
                uint i = lane + r * 32u;
                if (i < rope_dim) smem[i] = vals[r];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint j = lane; j < half_dim; j += 32u) {
                float ang = float(pos) * rope_freq[j];
                float s = sin(ang);
                float c = cos(ang);
                float x0 = smem[j];
                float x1 = smem[j + half_dim];
                smem[j] = x0 * c - x1 * s;
                smem[j + half_dim] = x0 * s + x1 * c;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = 0u; r < 8u; ++r) {
                uint i = lane + r * 32u;
                if (i < rope_dim) vals[r] = smem[i];
            }
        }
    }
}

// Per-head Q & K RMSNorm + RoPE (legacy/interleaved/NeoX/NoPE via `_pad0`) + KV cache write.
// Grid: [n_heads + n_kv_heads, n_tok, 1], TPG: [32, 1, 1] (one simdgroup per head).
kernel void glm_qk_norm_rope_kv(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* q_norm [[buffer(3)]],
    device const float* k_norm [[buffer(4)]],
    device const float* rope_freq [[buffer(5)]],
    device half* kv_k [[buffer(6)]],
    device half* kv_v [[buffer(7)]],
    device half* node_k [[buffer(8)]],
    device half* node_v [[buffer(9)]],
    device const uint* meta [[buffer(10)]], // batch: [slots(64), pos(64)]; tree: [depth(64), anc(64*32)]
    constant GlmQkRopeKvParams& p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h_idx = tgid.x;
    uint t = tgid.y;
    if (t >= p.n_tok) return;

    uint pos = p.pos0 + t;
    uint slot = p.slot0;
    if (p.mode == 1u) {
        slot = meta[t];
        pos = meta[64u + t];
    } else if (p.mode == 2u) {
        pos = p.pos0 + meta[t];
    }

    bool is_q = (h_idx < p.n_heads);
    uint h = is_q ? h_idx : (h_idx - p.n_heads);
    device float* vec = is_q
        ? (q + ulong(t) * p.q_stride + h * p.hd)
        : (k + ulong(t) * p.k_stride + h * p.hd);
    device const float* nw = is_q ? q_norm : k_norm;

    float ss = 0.0f;
    for (uint i = lane; i < p.hd; i += 32u) {
        float x = vec[i];
        ss += x * x;
    }
    float inv = rsqrt(simd_sum(ss) / float(p.hd) + p.eps);

    // Load normalized values into registers (up to 8 per lane for hd <= 256).
    float vals[8];
    for (uint r = 0u; r < 8u; ++r) {
        uint i = lane + r * 32u;
        if (i < p.hd) vals[r] = vec[i] * inv * nw[i];
    }

    threadgroup float rope_smem[GLM_MAX_HD];
    glm_apply_rope(vals, rope_freq, rope_smem, p.rope_dim, pos, p.is_swa, p._pad0, lane);

    if (is_q) {
        for (uint r = 0u; r < 8u; ++r) {
            uint i = lane + r * 32u;
            if (i < p.hd) vec[i] = vals[r];
        }
    } else {
        device const float* vr = v + ulong(t) * p.v_stride + h * p.hd;
        device half* dst_k;
        device half* dst_v;
        if (p.mode == 2u) {
            ulong off = ulong(t) * p.kv_dim + h * p.hd;
            dst_k = node_k + off;
            dst_v = node_v + off;
        } else {
            uint kv_cap = p.kv_slot_stride / p.kv_dim;
            uint kpos = glm_kv_pos(pos, kv_cap, p.is_swa);
            ulong off = ulong(slot) * p.kv_slot_stride + ulong(kpos) * p.kv_dim + h * p.hd;
            dst_k = kv_k + off;
            dst_v = kv_v + off;
        }
        for (uint r = 0u; r < 8u; ++r) {
            uint i = lane + r * 32u;
            if (i < p.hd) {
                dst_k[i] = half(vals[r]);
                dst_v[i] = half(vr[i]);
            }
        }
    }
}

// Split-K causal GQA attention (contiguous, batch, or ancestor-masked tree).
// Grid: [n_heads, n_tok, n_splits], TPG: [32, 1, 1] (one simdgroup per (head, token, split)).
// Partials layout: [t][h][split][hd + 2] where last 2 floats are (m, l).
kernel void glm_attn_split(
    device const float* q [[buffer(0)]],
    device const half* kv_k [[buffer(1)]],
    device const half* kv_v [[buffer(2)]],
    device const half* node_k [[buffer(3)]],
    device const half* node_v [[buffer(4)]],
    device const uint* meta [[buffer(5)]],
    device float* partials [[buffer(6)]],
    constant GlmAttnParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    uint sp = tgid.z;
    if (h >= p.n_heads || t >= p.n_tok || sp >= p.n_splits) return;

    uint pos = p.pos0 + t;
    uint slot = p.slot0;
    uint tree_d = 0u;
    if (p.mode == 1u) {
        slot = meta[t];
        pos = meta[64u + t];
    } else if (p.mode == 2u) {
        tree_d = meta[t];
        pos = p.pos0 + tree_d;
    }

    uint first = (p.is_swa != 0u && p.sliding_window > 0u && pos >= p.sliding_window)
        ? (pos + 1u - p.sliding_window) : 0u;

    uint n_committed = 0u;
    uint total_keys = 0u;
    if (p.mode == 2u) {
        n_committed = (p.pos0 > first) ? (p.pos0 - first) : 0u;
        total_keys = n_committed + (tree_d + 1u);
    } else {
        total_keys = pos + 1u - first;
        n_committed = total_keys;
    }

    uint chunk = (total_keys + p.n_splits - 1u) / p.n_splits;
    uint k_beg = sp * chunk;
    uint k_end = min(k_beg + chunk, total_keys);

    ulong part_stride = ulong(p.hd + 2u);
    device float* pout = partials + ((ulong(t) * p.n_heads + h) * p.n_splits + sp) * part_stride;

    if (k_beg >= k_end) {
        if (lane == 0u) {
            pout[p.hd] = -INFINITY;
            pout[p.hd + 1u] = 0.0f;
        }
        return;
    }

    uint gqa = p.n_heads / p.n_kv_heads;
    uint kvh = h / gqa;
    device const float* qv = q + ulong(t) * p.q_stride + h * p.hd;
    float qreg[8];
    float acc[8];
    for (uint r = 0u; r < 8u; ++r) {
        uint i = lane + r * 32u;
        qreg[r] = (i < p.hd) ? qv[i] : 0.0f;
        acc[r] = 0.0f;
    }

    ulong slot_off = ulong(slot) * p.kv_slot_stride + kvh * p.hd;
    uint kv_cap = p.kv_slot_stride / p.kv_dim;
    float m = -INFINITY;
    float l = 0.0f;

    for (uint ki = k_beg; ki < k_end; ++ki) {
        device const half* kp;
        device const half* vp;
        if (ki < n_committed) {
            uint kpos = glm_kv_pos(first + ki, kv_cap, p.is_swa);
            ulong off = slot_off + ulong(kpos) * p.kv_dim;
            kp = kv_k + off;
            vp = kv_v + off;
        } else {
            uint anc_idx = ki - n_committed;
            uint node = meta[64u + t * GLM_TREE_DEPTH + anc_idx];
            ulong off = ulong(node) * p.kv_dim + kvh * p.hd;
            kp = node_k + off;
            vp = node_v + off;
        }

        float dot = 0.0f;
        for (uint r = 0u; r < 8u; ++r) {
            uint i = lane + r * 32u;
            if (i < p.hd) dot += qreg[r] * float(kp[i]);
        }
        float score = simd_sum(dot) * p.scale;

        float m_new = max(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
        float w = exp(score - m_new);
        l = l * alpha + w;
        m = m_new;
        for (uint r = 0u; r < 8u; ++r) {
            uint i = lane + r * 32u;
            if (i < p.hd) acc[r] = acc[r] * alpha + w * float(vp[i]);
        }
    }

    for (uint r = 0u; r < 8u; ++r) {
        uint i = lane + r * 32u;
        if (i < p.hd) pout[i] = acc[r];
    }
    if (lane == 0u) {
        pout[p.hd] = m;
        pout[p.hd + 1u] = l;
    }
}

// Merge split-K partials + fused output gate: out = (attn) * sigmoid(gate).
// Grid: [n_heads, n_tok, 1], TPG: [32, 1, 1].
kernel void glm_attn_merge(
    device const float* partials [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GlmAttnParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.n_tok) return;

    ulong part_stride = ulong(p.hd + 2u);
    device const float* base = partials + (ulong(t) * p.n_heads + h) * p.n_splits * part_stride;

    float m_max = -INFINITY;
    for (uint sp = 0u; sp < p.n_splits; ++sp) {
        m_max = max(m_max, base[sp * part_stride + p.hd]);
    }

    float l_sum = 0.0f;
    float acc[8];
    for (uint r = 0u; r < 8u; ++r) acc[r] = 0.0f;

    for (uint sp = 0u; sp < p.n_splits; ++sp) {
        device const float* pr = base + sp * part_stride;
        float lsp = pr[p.hd + 1u];
        if (lsp == 0.0f) continue;
        float w = exp(pr[p.hd] - m_max);
        l_sum += lsp * w;
        for (uint r = 0u; r < 8u; ++r) {
            uint i = lane + r * 32u;
            if (i < p.hd) acc[r] += pr[i] * w;
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device float* yr = out + ulong(t) * p.out_stride + h * p.hd;
    if (p.gate_stride != 0u) {
        device const float* gr = gate + ulong(t) * p.gate_stride + h * p.hd;
        for (uint r = 0u; r < 8u; ++r) {
            uint i = lane + r * 32u;
            if (i < p.hd) {
                float gv = gr[i];
                float sig = 1.0f / (1.0f + exp(-gv));
                yr[i] = (acc[r] * inv_l) * sig;
            }
        }
    } else {
        for (uint r = 0u; r < 8u; ++r) {
            uint i = lane + r * 32u;
            if (i < p.hd) {
                yr[i] = acc[r] * inv_l;
            }
        }
    }
}

inline uint glm_mma_fm(uint l) { return ((l >> 2) & 4u) + ((l >> 1) & 3u); }

// Generalized GQA-{2,4,8,16} FlashAttention-2 with simdgroup_half8x8 MMA (`hd == 128`).
// Each simdgroup computes 8 Q rows x 128 dims (`Q[16]` + `O[16]`, zero register spilling):
//   - GQA-16: 2 simdgroups/token (8 heads/sg); N_SG=4 => 2 tok/TG, N_SG=8 => 4 tok/TG
//   - GQA-8:  1 simdgroup/token  (8 heads/sg); N_SG=4 => 4 tok/TG, N_SG=8 => 8 tok/TG
//   - GQA-4:  2 tokens/simdgroup (4 heads/tok); N_SG=4 => 8 tok/TG, N_SG=8 => 16 tok/TG
//   - GQA-2:  4 tokens/simdgroup (2 heads/tok); N_SG=4 => 16 tok/TG, N_SG=8 => 32 tok/TG
// When `p.n_splits == 1`, writes directly to `out` (fusing `* sigmoid(gate)` iff `p.gate_stride != 0`).
template <uint GQA, uint N_SG>
inline void glm_attn_gqa_flash_f16_impl(
    device const float* q,
    device const half* kv_k,
    device const half* kv_v,
    device const half* node_k,
    device const half* node_v,
    device const uint* meta,
    device float* partials,
    device const float* gate,
    device float* out,
    constant GlmAttnParams& p,
    threadgroup half* kv_tile,
    threadgroup float* s_buf,
    threadgroup float* alpha_buf,
    uint3 tgid,
    uint tid,
    uint sgid,
    uint lane
) {
    constexpr uint TOKS_PER_SG = (GQA < 8u) ? (8u / GQA) : 1u;
    constexpr uint TOKS_PER_TG = (N_SG * 8u) / GQA;
    constexpr uint SG_PER_TOK_BATCH = (GQA > 8u) ? (GQA / 8u) : 1u;
    constexpr uint R_LOAD = 32u / N_SG;
    constexpr uint N_THR = N_SG * 32u;
    constexpr uint KV_LD = 136u;

    const uint kvh = tgid.x;
    const uint sp = tgid.z;
    if (kvh >= p.n_kv_heads || sp >= p.n_splits) return;

    const bool is_batch = (N_SG == 4u) && (p.mode == 1u);
    const uint tok0 = is_batch ? tgid.y : (tgid.y * TOKS_PER_TG);
    if (tok0 >= p.n_tok) return;

    uint slot = p.slot0;
    uint tok_t[TOKS_PER_SG];
    uint tok_pos[TOKS_PER_SG];
    uint tok_first[TOKS_PER_SG];
    uint tok_tree_d[TOKS_PER_SG];
    bool tok_active[TOKS_PER_SG];

    uint row_t[8];
    uint row_h[8];
    bool row_active[8];
    bool sg_active = false;

    uint tg_k_first = 0u;
    uint tg_k_end = 0u;

    if (is_batch) {
        slot = meta[tok0];
        uint pos_b = meta[64u + tok0];
        uint first_b = (p.is_swa != 0u && p.sliding_window > 0u && pos_b >= p.sliding_window)
            ? (pos_b + 1u - p.sliding_window) : 0u;
        sg_active = (sgid < SG_PER_TOK_BATCH);
        tok_t[0] = tok0;
        tok_pos[0] = pos_b;
        tok_first[0] = first_b;
        tok_tree_d[0] = 0u;
        tok_active[0] = sg_active;
        _Pragma("clang loop unroll(full)") for (uint u = 1u; u < TOKS_PER_SG; ++u) {
            tok_t[u] = tok0;
            tok_pos[u] = pos_b;
            tok_first[u] = first_b;
            tok_tree_d[u] = 0u;
            tok_active[u] = false;
        }
        _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 8u; ++r) {
            uint h_local = sgid * 8u + r;
            row_t[r] = tok0;
            row_h[r] = kvh * GQA + h_local;
            row_active[r] = sg_active && (h_local < GQA);
        }
        tg_k_first = first_b;
        tg_k_end = pos_b + 1u;
    } else {
        uint sg_tok0 = tok0 + ((GQA == 16u) ? (sgid >> 1) : (sgid * TOKS_PER_SG));
        _Pragma("clang loop unroll(full)") for (uint u = 0u; u < TOKS_PER_SG; ++u) {
            uint tu = sg_tok0 + u;
            bool act = (tu < p.n_tok);
            uint td = (p.mode == 2u && act) ? meta[tu] : 0u;
            uint pu = (p.mode == 2u) ? (p.pos0 + td) : (p.pos0 + tu);
            tok_t[u] = tu;
            tok_active[u] = act;
            tok_tree_d[u] = td;
            tok_pos[u] = pu;
            tok_first[u] = (p.is_swa != 0u && p.sliding_window > 0u && pu >= p.sliding_window)
                ? (pu + 1u - p.sliding_window) : 0u;
        }
        sg_active = tok_active[0];
        _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 8u; ++r) {
            if (GQA == 16u) {
                row_t[r] = sg_tok0;
                row_h[r] = kvh * 16u + (sgid & 1u) * 8u + r;
                row_active[r] = tok_active[0];
            } else {
                const uint u = r / GQA;
                row_t[r] = sg_tok0 + u;
                row_h[r] = kvh * GQA + (r % GQA);
                row_active[r] = tok_active[u];
            }
        }
        if (p.mode == 0u) {
            uint pos_lo = p.pos0 + tok0;
            uint t_hi = min(tok0 + TOKS_PER_TG, p.n_tok) - 1u;
            tg_k_first = (p.is_swa != 0u && p.sliding_window > 0u && pos_lo >= p.sliding_window)
                ? (pos_lo + 1u - p.sliding_window) : 0u;
            tg_k_end = p.pos0 + t_hi + 1u;
        } else {
            tg_k_first = (p.is_swa != 0u && p.sliding_window > 0u && p.pos0 >= p.sliding_window)
                ? (p.pos0 + 1u - p.sliding_window) : 0u;
            tg_k_end = p.pos0 + p.n_tok;
        }
    }

    uint total_k = (tg_k_end > tg_k_first) ? (tg_k_end - tg_k_first) : 0u;
    uint n_blocks_all = (total_k + 31u) >> 5;
    uint b_per_sp = (n_blocks_all + p.n_splits - 1u) / p.n_splits;
    uint k_beg = tg_k_first + sp * b_per_sp * 32u;
    uint k_end = min(tg_k_first + (sp + 1u) * b_per_sp * 32u, tg_k_end);

    if (k_beg >= k_end) {
        if (sg_active && p.n_splits > 1u) {
            ulong part_stride = 130ul;
            for (uint r = 0u; r < 8u; ++r) {
                if (!row_active[r]) continue;
                device float* pout = partials + ((ulong(row_t[r]) * p.n_heads + ulong(row_h[r])) * p.n_splits + sp) * part_stride;
                if (lane == 0u) {
                    pout[128u] = -INFINITY;
                    pout[129u] = 0.0f;
                }
            }
        }
        return;
    }

    // Load Q (8 x 128) pre-scaled by p.scale * log2(e) into simdgroup_half8x8 registers for 1-cycle exp2 softmax.
    const float q_scale = p.scale * 1.4426950408889634f;
    simdgroup_half8x8 Q[16];
    constexpr uint N_Q_PASSES = (N_SG == 8u) ? 2u : 1u;
    for (uint pass = 0u; pass < N_Q_PASSES; ++pass) {
        if (N_SG == 4u || (sgid >> 2) == pass) {
            threadgroup half* qdst = kv_tile + (sgid & 3u) * 1024u;
            if (sg_active) {
                _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 8u; ++r) {
                    half4 qv = half4(0.0h);
                    if (row_active[r]) {
                        device const float* qrow = q + ulong(row_t[r]) * p.q_stride + ulong(row_h[r]) * 128u;
                        qv = half4(*(device const float4*)(qrow + lane * 4u) * q_scale);
                    }
                    *(threadgroup half4*)(qdst + r * 128u + lane * 4u) = qv;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_active) {
                _Pragma("clang loop unroll(full)") for (uint di = 0u; di < 16u; ++di) {
                    simdgroup_load(Q[di], qdst + di * 8u, 128u);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_float8x8 O[16];
    _Pragma("clang loop unroll(full)") for (uint di = 0u; di < 16u; ++di) {
        O[di] = simdgroup_float8x8(0.0f);
    }

    float m_row[8];
    float l_row[8];
    _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 8u; ++r) {
        m_row[r] = -INFINITY;
        l_row[r] = 0.0f;
    }

    const ulong slot_off = ulong(slot) * p.kv_slot_stride + ulong(kvh) * 128u;
    const uint kv_cap = p.kv_slot_stride / p.kv_dim;
    const uint fm = glm_mma_fm(lane);
    threadgroup float* sg_s = s_buf + sgid * 256u;
    threadgroup half* sg_p = (threadgroup half*)sg_s;
    threadgroup float* sg_alpha = alpha_buf + sgid * 8u;

    for (uint k0 = k_beg; k0 < k_end; k0 += 32u) {
        // 1. Cooperatively load 32 x 128 half K tile into padded kv_tile (100% coalesced).
        _Pragma("clang loop unroll(full)") for (uint r = 0u; r < R_LOAD; ++r) {
            uint idx = tid + r * N_THR;
            uint kr = idx >> 5;
            uint kc = (idx & 31u) * 4u;
            uint k_idx = k0 + kr;
            half4 kv = half4(0.0h);
            if (k_idx < k_end) {
                if (p.mode == 2u && k_idx >= p.pos0) {
                    uint node = k_idx - p.pos0;
                    kv = *(device const half4*)(node_k + ulong(node) * p.kv_dim + ulong(kvh) * 128u + kc);
                } else {
                    uint kpos = glm_kv_pos(k_idx, kv_cap, p.is_swa);
                    kv = *(device const half4*)(kv_k + slot_off + ulong(kpos) * p.kv_dim + kc);
                }
            }
            *(threadgroup half4*)(kv_tile + kr * KV_LD + kc) = kv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. S[8x32] = Q[8x128] @ K^T[128x32] + online exp2 softmax + conditional O rescale.
        bool do_pv = false;
        if (sg_active) {
            uint k_lane = k0 + lane;
            bool in_range = (k_lane < k_end);
            bool tok_valid_k[TOKS_PER_SG];
            bool any_valid_lane = false;
            _Pragma("clang loop unroll(full)") for (uint u = 0u; u < TOKS_PER_SG; ++u) {
                bool vk = tok_active[u] && in_range;
                if (vk) {
                    if (p.mode == 0u || is_batch) {
                        vk = (k_lane >= tok_first[u]) && (k_lane <= tok_pos[u]);
                    } else if (k_lane < p.pos0) {
                        vk = (k_lane >= tok_first[u]);
                    } else {
                        uint node = k_lane - p.pos0;
                        uint nd = meta[node];
                        vk = (nd <= tok_tree_d[u])
                            && (meta[64u + tok_t[u] * GLM_TREE_DEPTH + nd] == node)
                            && ((p.pos0 + nd) >= tok_first[u]);
                    }
                }
                tok_valid_k[u] = vk;
                any_valid_lane = any_valid_lane || vk;
            }

            if (simd_any(any_valid_lane)) {
                do_pv = true;
                simdgroup_float8x8 S[4];
                _Pragma("clang loop unroll(full)") for (uint kj = 0u; kj < 4u; ++kj) {
                    S[kj] = simdgroup_float8x8(0.0f);
                }
                _Pragma("clang loop unroll(full)") for (uint di = 0u; di < 16u; ++di) {
                    _Pragma("clang loop unroll(full)") for (uint kj = 0u; kj < 4u; ++kj) {
                        simdgroup_half8x8 Kt;
                        simdgroup_load(Kt, kv_tile + kj * 8u * KV_LD + di * 8u, KV_LD, ulong2(0u, 0u), true);
                        simdgroup_multiply_accumulate(S[kj], Q[di], Kt, S[kj]);
                    }
                }
                _Pragma("clang loop unroll(full)") for (uint kj = 0u; kj < 4u; ++kj) {
                    simdgroup_store(S[kj], sg_s + kj * 8u, 32u);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                half w_reg[8];
                _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 8u; ++r) {
                    const uint u = (GQA < 8u) ? (r / GQA) : 0u;
                    bool vk = row_active[r] && tok_valid_k[u];
                    if (!simd_any(vk)) {
                        if (lane == 0u) sg_alpha[r] = 1.0f;
                        w_reg[r] = 0.0h;
                    } else {
                        float sc = vk ? sg_s[r * 32u + lane] : -3.402823466e+38f;
                        float rmax = simd_max(sc);
                        float m_old = m_row[r];
                        float m_new = (l_row[r] == 0.0f) ? rmax : max(m_old, rmax);
                        float alpha = (l_row[r] == 0.0f) ? 0.0f : exp2(m_old - m_new);
                        float w = vk ? exp2(sc - m_new) : 0.0f;
                        float rsum = simd_sum(w);
                        l_row[r] = l_row[r] * alpha + rsum;
                        m_row[r] = m_new;
                        if (lane == 0u) sg_alpha[r] = alpha;
                        w_reg[r] = half(w);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 8u; ++r) {
                    sg_p[r * 32u + lane] = w_reg[r];
                }
                float a0 = sg_alpha[fm];
                if (!simd_all(a0 == 1.0f)) {
                    _Pragma("clang loop unroll(full)") for (uint di = 0u; di < 16u; ++di) {
                        O[di].thread_elements()[0] *= a0;
                        O[di].thread_elements()[1] *= a0;
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Cooperatively load 32 x 128 half V tile into padded kv_tile.
        _Pragma("clang loop unroll(full)") for (uint r = 0u; r < R_LOAD; ++r) {
            uint idx = tid + r * N_THR;
            uint kr = idx >> 5;
            uint kc = (idx & 31u) * 4u;
            uint k_idx = k0 + kr;
            half4 vv = half4(0.0h);
            if (k_idx < k_end) {
                if (p.mode == 2u && k_idx >= p.pos0) {
                    uint node = k_idx - p.pos0;
                    vv = *(device const half4*)(node_v + ulong(node) * p.kv_dim + ulong(kvh) * 128u + kc);
                } else {
                    uint kpos = glm_kv_pos(k_idx, kv_cap, p.is_swa);
                    vv = *(device const half4*)(kv_v + slot_off + ulong(kpos) * p.kv_dim + kc);
                }
            }
            *(threadgroup half4*)(kv_tile + kr * KV_LD + kc) = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. O[8x128] += P[8x32] @ V[32x128].
        if (do_pv) {
            _Pragma("clang loop unroll(full)") for (uint kj = 0u; kj < 4u; ++kj) {
                simdgroup_half8x8 P0;
                simdgroup_load(P0, sg_p + kj * 8u, 32u);
                _Pragma("clang loop unroll(full)") for (uint di = 0u; di < 16u; ++di) {
                    simdgroup_half8x8 Vm;
                    simdgroup_load(Vm, kv_tile + kj * 8u * KV_LD + di * 8u, KV_LD);
                    simdgroup_multiply_accumulate(O[di], P0, Vm, O[di]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 5. Epilogue: write directly to `out` (with optional fused sigmoid(gate)) if n_splits == 1, else `partials`.
    if (!sg_active) return;
    if (p.n_splits == 1u) {
        for (uint ch = 0u; ch < 4u; ++ch) {
            _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
                simdgroup_store(O[ch * 4u + j], sg_s + j * 8u, 32u);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint col = ch * 32u + lane;
            for (uint r = 0u; r < 8u; ++r) {
                if (!row_active[r]) continue;
                float inv_l = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
                float val = sg_s[r * 32u + lane] * inv_l;
                if (p.gate_stride != 0u) {
                    float gv = gate[ulong(row_t[r]) * p.gate_stride + ulong(row_h[r]) * 128u + col];
                    val *= 1.0f / (1.0f + exp(-gv));
                }
                out[ulong(row_t[r]) * p.out_stride + ulong(row_h[r]) * 128u + col] = val;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        ulong part_stride = 130ul;
        for (uint ch = 0u; ch < 4u; ++ch) {
            _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
                simdgroup_store(O[ch * 4u + j], sg_s + j * 8u, 32u);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint col = ch * 32u + lane;
            for (uint r = 0u; r < 8u; ++r) {
                if (!row_active[r]) continue;
                device float* pout = partials + ((ulong(row_t[r]) * p.n_heads + ulong(row_h[r])) * p.n_splits + sp) * part_stride;
                pout[col] = sg_s[r * 32u + lane];
                if (ch == 0u && lane == 0u) {
                    pout[128u] = (l_row[r] > 0.0f) ? (m_row[r] * 0.6931471805599453f) : -INFINITY;
                    pout[129u] = l_row[r];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#define GLM_DEFINE_FLASH_F16_KERNEL(NAME, GQA_VAL, NSG_VAL) \
kernel void NAME( \
    device const float* q [[buffer(0)]], \
    device const half* kv_k [[buffer(1)]], \
    device const half* kv_v [[buffer(2)]], \
    device const half* node_k [[buffer(3)]], \
    device const half* node_v [[buffer(4)]], \
    device const uint* meta [[buffer(5)]], \
    device float* partials [[buffer(6)]], \
    device const float* gate [[buffer(7)]], \
    device float* out [[buffer(8)]], \
    constant GlmAttnParams& p [[buffer(9)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint sgid [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup half kv_tile[32u * 136u]; \
    threadgroup float s_buf[(NSG_VAL) * 8u * 32u]; \
    threadgroup float alpha_buf[(NSG_VAL) * 8u]; \
    glm_attn_gqa_flash_f16_impl<(GQA_VAL), (NSG_VAL)>( \
        q, kv_k, kv_v, node_k, node_v, meta, partials, gate, out, p, \
        kv_tile, s_buf, alpha_buf, tgid, tid, sgid, lane); \
}

GLM_DEFINE_FLASH_F16_KERNEL(glm_attn_gqa2_flash,      2u, 4u)
GLM_DEFINE_FLASH_F16_KERNEL(glm_attn_gqa2_flash_4t,   2u, 8u)
GLM_DEFINE_FLASH_F16_KERNEL(glm_attn_gqa4_flash,      4u, 4u)
GLM_DEFINE_FLASH_F16_KERNEL(glm_attn_gqa4_flash_4t,   4u, 8u)
GLM_DEFINE_FLASH_F16_KERNEL(glm_attn_gqa8_flash,      8u, 4u)
GLM_DEFINE_FLASH_F16_KERNEL(glm_attn_gqa8_flash_4t,   8u, 8u)
GLM_DEFINE_FLASH_F16_KERNEL(glm_attn_gqa16_flash,    16u, 4u)
GLM_DEFINE_FLASH_F16_KERNEL(glm_attn_gqa16_flash_4t, 16u, 8u)
#undef GLM_DEFINE_FLASH_F16_KERNEL

// Copy accepted tree nodes from node_k/node_v into committed slot-0 kv_k/kv_v.
// Grid: [ceil(kv_dim / 256), n_keep, 1], TPG: [256, 1, 1].
kernel void glm_tree_commit(
    device const half* node_k [[buffer(0)]],
    device const half* node_v [[buffer(1)]],
    device half* kv_k [[buffer(2)]],
    device half* kv_v [[buffer(3)]],
    device const uint* keep [[buffer(4)]],
    constant GlmTreeCommitParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint j = gid.y;
    if (c >= p.kv_dim || j >= p.n_keep) return;
    uint node = keep[j];
    uint dpos = glm_kv_pos(p.pos0 + j, p.kv_cap, p.kv_cap != 0u ? 1u : 0u);
    ulong src = ulong(node) * p.kv_dim + c;
    ulong dst = ulong(dpos) * p.kv_dim + c;
    kv_k[dst] = node_k[src];
    kv_v[dst] = node_v[src];
}

// Stage 1 argmax over logits with optional logit_scale + softcap.
// Grid: [n_tg, n_tok, 1], TPG: [256, 1, 1].
kernel void glm_argmax_s1(
    device const float* logits [[buffer(0)]],
    device uint* part_tok [[buffer(1)]],
    device float* part_val [[buffer(2)]],
    constant GlmArgmaxParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint2 tpg [[threads_per_threadgroup]]
) {
    uint tg = tgid.x;
    uint t = tgid.y;
    uint nthr = tpg.x;
    if (tg >= p.n_tg || t >= p.n_tok) return;

    device const float* row = logits + ulong(t) * p.stride;
    uint chunk = (p.vocab + p.n_tg - 1u) / p.n_tg;
    uint beg = tg * chunk;
    uint end = min(beg + chunk, p.vocab);

    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint i = beg + lid; i < end; i += nthr) {
        float v = row[i];
        if (p.logit_scale != 0.0f) v *= p.logit_scale;
        if (p.softcap > 0.0f) v = p.softcap * tanh(v / p.softcap);
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    threadgroup float sm_v[32];
    threadgroup uint sm_i[32];
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        uint oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if ((lid & 31u) == 0u) {
        sm_v[lid >> 5] = best_v;
        sm_i[lid >> 5] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < 32u) {
        uint n_sg = (nthr + 31u) >> 5;
        best_v = (lid < n_sg) ? sm_v[lid] : -INFINITY;
        best_i = (lid < n_sg) ? sm_i[lid] : 0u;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            uint oi = simd_shuffle_down(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lid == 0u) {
            part_tok[ulong(t) * p.n_tg + tg] = best_i;
            part_val[ulong(t) * p.n_tg + tg] = best_v;
        }
    }
}

// Stage 2 argmax reduction across n_tg partials -> out_tok[n_tok], out_val[n_tok].
// Grid: [n_tok, 1, 1], TPG: [256, 1, 1].
kernel void glm_argmax_s2(
    device const uint* part_tok [[buffer(0)]],
    device const float* part_val [[buffer(1)]],
    device uint* out_tok [[buffer(2)]],
    device float* out_val [[buffer(3)]],
    constant GlmArgmaxParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint nthr [[threads_per_threadgroup]]
) {
    uint t = tgid;
    if (t >= p.n_tok) return;
    float best_v = -INFINITY;
    uint best_i = 0u;
    ulong base = ulong(t) * p.n_tg;
    for (uint i = lid; i < p.n_tg; i += nthr) {
        float v = part_val[base + i];
        uint tok = part_tok[base + i];
        if (v > best_v || (v == best_v && tok < best_i)) {
            best_v = v;
            best_i = tok;
        }
    }
    threadgroup float sm_v[32];
    threadgroup uint sm_i[32];
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        uint oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if ((lid & 31u) == 0u) {
        sm_v[lid >> 5] = best_v;
        sm_i[lid >> 5] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < 32u) {
        uint n_sg = (nthr + 31u) >> 5;
        best_v = (lid < n_sg) ? sm_v[lid] : -INFINITY;
        best_i = (lid < n_sg) ? sm_i[lid] : 0u;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            uint oi = simd_shuffle_down(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lid == 0u) {
            out_tok[t] = best_i;
            out_val[t] = best_v;
        }
    }
}

// Copy residual stream [n_tok][d] into taps[t][tap_idx * d .. (tap_idx + 1) * d].
kernel void glm_copy_tap(
    device const float* src [[buffer(0)]],
    device float* taps [[buffer(1)]],
    constant GlmCopyTapParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= p.d || t >= p.n_tok) return;
    taps[(ulong(t) * p.n_taps + p.tap_idx) * p.d + c] = src[ulong(t) * p.src_stride + c];
}

// ===========================================================================
// Per-head symmetric INT8 (Q8) KV cache kernels (halves KV RAM: 104 MiB @ 4K)
// ===========================================================================
// Data layout:
//   kv_k / kv_v:   char  [max_batch][ctx_len][n_kv_heads][hd] (1 byte/elem)
//   kv_ks / kv_vs: half  [max_batch][ctx_len][n_kv_heads]     (1 scale/head)
//   node_k / node_v:   char [GLM_MAX_TREE][n_kv_heads][hd]
//   node_ks / node_vs: half [GLM_MAX_TREE][n_kv_heads]

kernel void glm_qk_norm_rope_kv_q8(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* q_norm [[buffer(3)]],
    device const float* k_norm [[buffer(4)]],
    device const float* rope_freq [[buffer(5)]],
    device char* kv_k [[buffer(6)]],
    device char* kv_v [[buffer(7)]],
    device half* kv_ks [[buffer(8)]],
    device half* kv_vs [[buffer(9)]],
    device char* node_k [[buffer(10)]],
    device char* node_v [[buffer(11)]],
    device half* node_ks [[buffer(12)]],
    device half* node_vs [[buffer(13)]],
    device const uint* meta [[buffer(14)]],
    constant GlmQkRopeKvParams& p [[buffer(15)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h_idx = tgid.x;
    uint t = tgid.y;
    if (t >= p.n_tok) return;

    uint pos = p.pos0 + t;
    uint slot = p.slot0;
    if (p.mode == 1u) {
        slot = meta[t];
        pos = meta[64u + t];
    } else if (p.mode == 2u) {
        pos = p.pos0 + meta[t];
    }

    bool is_q = (h_idx < p.n_heads);
    uint h = is_q ? h_idx : (h_idx - p.n_heads);
    device float* vec = is_q
        ? (q + ulong(t) * p.q_stride + h * p.hd)
        : (k + ulong(t) * p.k_stride + h * p.hd);
    device const float* nw = is_q ? q_norm : k_norm;

    float ss = 0.0f;
    for (uint i = lane; i < p.hd; i += 32u) {
        float x = vec[i];
        ss += x * x;
    }
    float inv = rsqrt(simd_sum(ss) / float(p.hd) + p.eps);

    float vals[8];
    for (uint r = 0u; r < 8u; ++r) {
        uint i = lane + r * 32u;
        if (i < p.hd) vals[r] = vec[i] * inv * nw[i];
    }

    threadgroup float rope_smem[GLM_MAX_HD];
    glm_apply_rope(vals, rope_freq, rope_smem, p.rope_dim, pos, p.is_swa, p._pad0, lane);

    if (is_q) {
        for (uint r = 0u; r < 8u; ++r) {
            uint i = lane + r * 32u;
            if (i < p.hd) vec[i] = vals[r];
        }
    } else {
        device const float* vr = v + ulong(t) * p.v_stride + h * p.hd;
        float vvals[8];
        float k_amax = 0.0f;
        float v_amax = 0.0f;
        for (uint r = 0u; r < 8u; ++r) {
            uint i = lane + r * 32u;
            if (i < p.hd) {
                k_amax = max(k_amax, fabs(vals[r]));
                float vv = vr[i];
                vvals[r] = vv;
                v_amax = max(v_amax, fabs(vv));
            }
        }
        k_amax = simd_max(k_amax);
        v_amax = simd_max(v_amax);
        half ks_h = half(max(k_amax / 127.0f, 1e-7f));
        half vs_h = half(max(v_amax / 127.0f, 1e-7f));
        float inv_ks = 1.0f / max(float(ks_h), 1e-7f);
        float inv_vs = 1.0f / max(float(vs_h), 1e-7f);

        device char* dst_k;
        device char* dst_v;
        device half* dst_ks;
        device half* dst_vs;
        if (p.mode == 2u) {
            ulong off = ulong(t) * p.kv_dim + h * p.hd;
            ulong soff = ulong(t) * p.n_kv_heads + h;
            dst_k = node_k + off;
            dst_v = node_v + off;
            dst_ks = node_ks + soff;
            dst_vs = node_vs + soff;
        } else {
            uint kv_cap = p.kv_slot_stride / p.kv_dim;
            uint kpos = glm_kv_pos(pos, kv_cap, p.is_swa);
            ulong off = ulong(slot) * p.kv_slot_stride + ulong(kpos) * p.kv_dim + h * p.hd;
            ulong scale_slot_stride = ulong(p.kv_slot_stride) / ulong(p.hd);
            ulong soff = ulong(slot) * scale_slot_stride + ulong(kpos) * p.n_kv_heads + h;
            dst_k = kv_k + off;
            dst_v = kv_v + off;
            dst_ks = kv_ks + soff;
            dst_vs = kv_vs + soff;
        }
        if (lane == 0u) {
            dst_ks[0] = ks_h;
            dst_vs[0] = vs_h;
        }
        for (uint r = 0u; r < 8u; ++r) {
            uint i = lane + r * 32u;
            if (i < p.hd) {
                dst_k[i] = char(clamp(rint(vals[r] * inv_ks), -127.0f, 127.0f));
                dst_v[i] = char(clamp(rint(vvals[r] * inv_vs), -127.0f, 127.0f));
            }
        }
    }
}

kernel void glm_attn_split_q8(
    device const float* q [[buffer(0)]],
    device const char* kv_k [[buffer(1)]],
    device const char* kv_v [[buffer(2)]],
    device const half* kv_ks [[buffer(3)]],
    device const half* kv_vs [[buffer(4)]],
    device const char* node_k [[buffer(5)]],
    device const char* node_v [[buffer(6)]],
    device const half* node_ks [[buffer(7)]],
    device const half* node_vs [[buffer(8)]],
    device const uint* meta [[buffer(9)]],
    device float* partials [[buffer(10)]],
    constant GlmAttnParams& p [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    uint sp = tgid.z;
    if (h >= p.n_heads || t >= p.n_tok || sp >= p.n_splits) return;

    uint pos = p.pos0 + t;
    uint slot = p.slot0;
    uint tree_d = 0u;
    if (p.mode == 1u) {
        slot = meta[t];
        pos = meta[64u + t];
    } else if (p.mode == 2u) {
        tree_d = meta[t];
        pos = p.pos0 + tree_d;
    }

    uint first = (p.is_swa != 0u && p.sliding_window > 0u && pos >= p.sliding_window)
        ? (pos + 1u - p.sliding_window) : 0u;

    uint n_committed = 0u;
    uint total_keys = 0u;
    if (p.mode == 2u) {
        n_committed = (p.pos0 > first) ? (p.pos0 - first) : 0u;
        total_keys = n_committed + (tree_d + 1u);
    } else {
        total_keys = pos + 1u - first;
        n_committed = total_keys;
    }

    uint chunk = (total_keys + p.n_splits - 1u) / p.n_splits;
    uint k_beg = sp * chunk;
    uint k_end = min(k_beg + chunk, total_keys);

    ulong part_stride = ulong(p.hd + 2u);
    device float* pout = partials + ((ulong(t) * p.n_heads + h) * p.n_splits + sp) * part_stride;

    if (k_beg >= k_end) {
        if (lane == 0u) {
            pout[p.hd] = -INFINITY;
            pout[p.hd + 1u] = 0.0f;
        }
        return;
    }

    uint gqa = p.n_heads / p.n_kv_heads;
    uint kvh = h / gqa;
    device const float* qv = q + ulong(t) * p.q_stride + h * p.hd;
    float qreg[8];
    float acc[8];
    for (uint r = 0u; r < 8u; ++r) {
        uint i = lane + r * 32u;
        qreg[r] = (i < p.hd) ? qv[i] : 0.0f;
        acc[r] = 0.0f;
    }

    ulong slot_off = ulong(slot) * p.kv_slot_stride + kvh * p.hd;
    ulong scale_slot_off = ulong(slot) * (ulong(p.kv_slot_stride) / ulong(p.hd)) + kvh;
    float m = -INFINITY;
    float l = 0.0f;

    for (uint ki = k_beg; ki < k_end; ++ki) {
        device const char* kp;
        device const char* vp;
        float ks;
        float vs;
        if (ki < n_committed) {
            uint kv_cap = p.kv_slot_stride / p.kv_dim;
            uint kpos = glm_kv_pos(first + ki, kv_cap, p.is_swa);
            ulong off = slot_off + ulong(kpos) * p.kv_dim;
            ulong soff = scale_slot_off + ulong(kpos) * p.n_kv_heads;
            kp = kv_k + off;
            vp = kv_v + off;
            ks = float(kv_ks[soff]);
            vs = float(kv_vs[soff]);
        } else {
            uint anc_idx = ki - n_committed;
            uint node = meta[64u + t * GLM_TREE_DEPTH + anc_idx];
            ulong off = ulong(node) * p.kv_dim + kvh * p.hd;
            ulong soff = ulong(node) * p.n_kv_heads + kvh;
            kp = node_k + off;
            vp = node_v + off;
            ks = float(node_ks[soff]);
            vs = float(node_vs[soff]);
        }

        float dot = 0.0f;
        for (uint r = 0u; r < 8u; ++r) {
            uint i = lane + r * 32u;
            if (i < p.hd) dot += qreg[r] * float(kp[i]);
        }
        float score = simd_sum(dot) * (ks * p.scale);

        float m_new = max(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
        float w = exp(score - m_new);
        float wv = w * vs;
        l = l * alpha + w;
        m = m_new;
        for (uint r = 0u; r < 8u; ++r) {
            uint i = lane + r * 32u;
            if (i < p.hd) acc[r] = acc[r] * alpha + wv * float(vp[i]);
        }
    }

    for (uint r = 0u; r < 8u; ++r) {
        uint i = lane + r * 32u;
        if (i < p.hd) pout[i] = acc[r];
    }
    if (lane == 0u) {
        pout[p.hd] = m;
        pout[p.hd + 1u] = l;
    }
}

// Generalized GQA-{2,4,8,16} FlashAttention-2 with INT8 KV cache dequantized on-the-fly into the 32x128 half tile.
template <uint GQA, uint N_SG>
inline void glm_attn_gqa_flash_q8_impl(
    device const float* q,
    device const char* kv_k,
    device const char* kv_v,
    device const half* kv_ks,
    device const half* kv_vs,
    device const char* node_k,
    device const char* node_v,
    device const half* node_ks,
    device const half* node_vs,
    device const uint* meta,
    device float* partials,
    device const float* gate,
    device float* out,
    constant GlmAttnParams& p,
    threadgroup half* kv_tile,
    threadgroup float* s_buf,
    threadgroup float* alpha_buf,
    uint3 tgid,
    uint tid,
    uint sgid,
    uint lane
) {
    constexpr uint TOKS_PER_SG = (GQA < 8u) ? (8u / GQA) : 1u;
    constexpr uint TOKS_PER_TG = (N_SG * 8u) / GQA;
    constexpr uint SG_PER_TOK_BATCH = (GQA > 8u) ? (GQA / 8u) : 1u;
    constexpr uint R_LOAD = 32u / N_SG;
    constexpr uint N_THR = N_SG * 32u;
    constexpr uint KV_LD = 136u;

    const uint kvh = tgid.x;
    const uint sp = tgid.z;
    if (kvh >= p.n_kv_heads || sp >= p.n_splits) return;

    const bool is_batch = (N_SG == 4u) && (p.mode == 1u);
    const uint tok0 = is_batch ? tgid.y : (tgid.y * TOKS_PER_TG);
    if (tok0 >= p.n_tok) return;

    uint slot = p.slot0;
    uint tok_t[TOKS_PER_SG];
    uint tok_pos[TOKS_PER_SG];
    uint tok_first[TOKS_PER_SG];
    uint tok_tree_d[TOKS_PER_SG];
    bool tok_active[TOKS_PER_SG];

    uint row_t[8];
    uint row_h[8];
    bool row_active[8];
    bool sg_active = false;

    uint tg_k_first = 0u;
    uint tg_k_end = 0u;

    if (is_batch) {
        slot = meta[tok0];
        uint pos_b = meta[64u + tok0];
        uint first_b = (p.is_swa != 0u && p.sliding_window > 0u && pos_b >= p.sliding_window)
            ? (pos_b + 1u - p.sliding_window) : 0u;
        sg_active = (sgid < SG_PER_TOK_BATCH);
        tok_t[0] = tok0;
        tok_pos[0] = pos_b;
        tok_first[0] = first_b;
        tok_tree_d[0] = 0u;
        tok_active[0] = sg_active;
        _Pragma("clang loop unroll(full)") for (uint u = 1u; u < TOKS_PER_SG; ++u) {
            tok_t[u] = tok0;
            tok_pos[u] = pos_b;
            tok_first[u] = first_b;
            tok_tree_d[u] = 0u;
            tok_active[u] = false;
        }
        _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 8u; ++r) {
            uint h_local = sgid * 8u + r;
            row_t[r] = tok0;
            row_h[r] = kvh * GQA + h_local;
            row_active[r] = sg_active && (h_local < GQA);
        }
        tg_k_first = first_b;
        tg_k_end = pos_b + 1u;
    } else {
        uint sg_tok0 = tok0 + ((GQA == 16u) ? (sgid >> 1) : (sgid * TOKS_PER_SG));
        _Pragma("clang loop unroll(full)") for (uint u = 0u; u < TOKS_PER_SG; ++u) {
            uint tu = sg_tok0 + u;
            bool act = (tu < p.n_tok);
            uint td = (p.mode == 2u && act) ? meta[tu] : 0u;
            uint pu = (p.mode == 2u) ? (p.pos0 + td) : (p.pos0 + tu);
            tok_t[u] = tu;
            tok_active[u] = act;
            tok_tree_d[u] = td;
            tok_pos[u] = pu;
            tok_first[u] = (p.is_swa != 0u && p.sliding_window > 0u && pu >= p.sliding_window)
                ? (pu + 1u - p.sliding_window) : 0u;
        }
        sg_active = tok_active[0];
        _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 8u; ++r) {
            if (GQA == 16u) {
                row_t[r] = sg_tok0;
                row_h[r] = kvh * 16u + (sgid & 1u) * 8u + r;
                row_active[r] = tok_active[0];
            } else {
                const uint u = r / GQA;
                row_t[r] = sg_tok0 + u;
                row_h[r] = kvh * GQA + (r % GQA);
                row_active[r] = tok_active[u];
            }
        }
        if (p.mode == 0u) {
            uint pos_lo = p.pos0 + tok0;
            uint t_hi = min(tok0 + TOKS_PER_TG, p.n_tok) - 1u;
            tg_k_first = (p.is_swa != 0u && p.sliding_window > 0u && pos_lo >= p.sliding_window)
                ? (pos_lo + 1u - p.sliding_window) : 0u;
            tg_k_end = p.pos0 + t_hi + 1u;
        } else {
            tg_k_first = (p.is_swa != 0u && p.sliding_window > 0u && p.pos0 >= p.sliding_window)
                ? (p.pos0 + 1u - p.sliding_window) : 0u;
            tg_k_end = p.pos0 + p.n_tok;
        }
    }

    uint total_k = (tg_k_end > tg_k_first) ? (tg_k_end - tg_k_first) : 0u;
    uint n_blocks_all = (total_k + 31u) >> 5;
    uint b_per_sp = (n_blocks_all + p.n_splits - 1u) / p.n_splits;
    uint k_beg = tg_k_first + sp * b_per_sp * 32u;
    uint k_end = min(tg_k_first + (sp + 1u) * b_per_sp * 32u, tg_k_end);

    if (k_beg >= k_end) {
        if (sg_active && p.n_splits > 1u) {
            ulong part_stride = 130ul;
            for (uint r = 0u; r < 8u; ++r) {
                if (!row_active[r]) continue;
                device float* pout = partials + ((ulong(row_t[r]) * p.n_heads + ulong(row_h[r])) * p.n_splits + sp) * part_stride;
                if (lane == 0u) {
                    pout[128u] = -INFINITY;
                    pout[129u] = 0.0f;
                }
            }
        }
        return;
    }

    const float q_scale = p.scale * 1.4426950408889634f;
    simdgroup_half8x8 Q[16];
    constexpr uint N_Q_PASSES = (N_SG == 8u) ? 2u : 1u;
    for (uint pass = 0u; pass < N_Q_PASSES; ++pass) {
        if (N_SG == 4u || (sgid >> 2) == pass) {
            threadgroup half* qdst = kv_tile + (sgid & 3u) * 1024u;
            if (sg_active) {
                _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 8u; ++r) {
                    half4 qv = half4(0.0h);
                    if (row_active[r]) {
                        device const float* qrow = q + ulong(row_t[r]) * p.q_stride + ulong(row_h[r]) * 128u;
                        qv = half4(*(device const float4*)(qrow + lane * 4u) * q_scale);
                    }
                    *(threadgroup half4*)(qdst + r * 128u + lane * 4u) = qv;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_active) {
                _Pragma("clang loop unroll(full)") for (uint di = 0u; di < 16u; ++di) {
                    simdgroup_load(Q[di], qdst + di * 8u, 128u);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_float8x8 O[16];
    _Pragma("clang loop unroll(full)") for (uint di = 0u; di < 16u; ++di) {
        O[di] = simdgroup_float8x8(0.0f);
    }

    float m_row[8];
    float l_row[8];
    _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 8u; ++r) {
        m_row[r] = -INFINITY;
        l_row[r] = 0.0f;
    }

    const ulong slot_off = ulong(slot) * p.kv_slot_stride + ulong(kvh) * 128u;
    const ulong scale_slot_off = ulong(slot) * (ulong(p.kv_slot_stride) >> 7) + ulong(kvh);
    const uint kv_cap = p.kv_slot_stride / p.kv_dim;
    const uint fm = glm_mma_fm(lane);
    threadgroup float* sg_s = s_buf + sgid * 256u;
    threadgroup half* sg_p = (threadgroup half*)sg_s;
    threadgroup float* sg_alpha = alpha_buf + sgid * 8u;

    for (uint k0 = k_beg; k0 < k_end; k0 += 32u) {
        // 1. Dequantize 32 x 128 INT8 K tile into padded half kv_tile.
        _Pragma("clang loop unroll(full)") for (uint r = 0u; r < R_LOAD; ++r) {
            uint idx = tid + r * N_THR;
            uint kr = idx >> 5;
            uint kc = (idx & 31u) * 4u;
            uint k_idx = k0 + kr;
            half4 kv = half4(0.0h);
            if (k_idx < k_end) {
                if (p.mode == 2u && k_idx >= p.pos0) {
                    uint node = k_idx - p.pos0;
                    char4 q4 = *(device const char4*)(node_k + ulong(node) * p.kv_dim + ulong(kvh) * 128u + kc);
                    half s = node_ks[ulong(node) * p.n_kv_heads + kvh];
                    kv = half4(q4) * s;
                } else {
                    uint kpos = glm_kv_pos(k_idx, kv_cap, p.is_swa);
                    char4 q4 = *(device const char4*)(kv_k + slot_off + ulong(kpos) * p.kv_dim + kc);
                    half s = kv_ks[scale_slot_off + ulong(kpos) * p.n_kv_heads];
                    kv = half4(q4) * s;
                }
            }
            *(threadgroup half4*)(kv_tile + kr * KV_LD + kc) = kv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool do_pv = false;
        if (sg_active) {
            uint k_lane = k0 + lane;
            bool in_range = (k_lane < k_end);
            bool tok_valid_k[TOKS_PER_SG];
            bool any_valid_lane = false;
            _Pragma("clang loop unroll(full)") for (uint u = 0u; u < TOKS_PER_SG; ++u) {
                bool vk = tok_active[u] && in_range;
                if (vk) {
                    if (p.mode == 0u || is_batch) {
                        vk = (k_lane >= tok_first[u]) && (k_lane <= tok_pos[u]);
                    } else if (k_lane < p.pos0) {
                        vk = (k_lane >= tok_first[u]);
                    } else {
                        uint node = k_lane - p.pos0;
                        uint nd = meta[node];
                        vk = (nd <= tok_tree_d[u])
                            && (meta[64u + tok_t[u] * GLM_TREE_DEPTH + nd] == node)
                            && ((p.pos0 + nd) >= tok_first[u]);
                    }
                }
                tok_valid_k[u] = vk;
                any_valid_lane = any_valid_lane || vk;
            }

            if (simd_any(any_valid_lane)) {
                do_pv = true;
                simdgroup_float8x8 S[4];
                _Pragma("clang loop unroll(full)") for (uint kj = 0u; kj < 4u; ++kj) {
                    S[kj] = simdgroup_float8x8(0.0f);
                }
                _Pragma("clang loop unroll(full)") for (uint di = 0u; di < 16u; ++di) {
                    _Pragma("clang loop unroll(full)") for (uint kj = 0u; kj < 4u; ++kj) {
                        simdgroup_half8x8 Kt;
                        simdgroup_load(Kt, kv_tile + kj * 8u * KV_LD + di * 8u, KV_LD, ulong2(0u, 0u), true);
                        simdgroup_multiply_accumulate(S[kj], Q[di], Kt, S[kj]);
                    }
                }
                _Pragma("clang loop unroll(full)") for (uint kj = 0u; kj < 4u; ++kj) {
                    simdgroup_store(S[kj], sg_s + kj * 8u, 32u);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                half w_reg[8];
                _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 8u; ++r) {
                    const uint u = (GQA < 8u) ? (r / GQA) : 0u;
                    bool vk = row_active[r] && tok_valid_k[u];
                    if (!simd_any(vk)) {
                        if (lane == 0u) sg_alpha[r] = 1.0f;
                        w_reg[r] = 0.0h;
                    } else {
                        float sc = vk ? sg_s[r * 32u + lane] : -3.402823466e+38f;
                        float rmax = simd_max(sc);
                        float m_old = m_row[r];
                        float m_new = (l_row[r] == 0.0f) ? rmax : max(m_old, rmax);
                        float alpha = (l_row[r] == 0.0f) ? 0.0f : exp2(m_old - m_new);
                        float w = vk ? exp2(sc - m_new) : 0.0f;
                        float rsum = simd_sum(w);
                        l_row[r] = l_row[r] * alpha + rsum;
                        m_row[r] = m_new;
                        if (lane == 0u) sg_alpha[r] = alpha;
                        w_reg[r] = half(w);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 8u; ++r) {
                    sg_p[r * 32u + lane] = w_reg[r];
                }
                float a0 = sg_alpha[fm];
                if (!simd_all(a0 == 1.0f)) {
                    _Pragma("clang loop unroll(full)") for (uint di = 0u; di < 16u; ++di) {
                        O[di].thread_elements()[0] *= a0;
                        O[di].thread_elements()[1] *= a0;
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Dequantize 32 x 128 INT8 V tile into padded half kv_tile.
        _Pragma("clang loop unroll(full)") for (uint r = 0u; r < R_LOAD; ++r) {
            uint idx = tid + r * N_THR;
            uint kr = idx >> 5;
            uint kc = (idx & 31u) * 4u;
            uint k_idx = k0 + kr;
            half4 vv = half4(0.0h);
            if (k_idx < k_end) {
                if (p.mode == 2u && k_idx >= p.pos0) {
                    uint node = k_idx - p.pos0;
                    char4 q4 = *(device const char4*)(node_v + ulong(node) * p.kv_dim + ulong(kvh) * 128u + kc);
                    half s = node_vs[ulong(node) * p.n_kv_heads + kvh];
                    vv = half4(q4) * s;
                } else {
                    uint kpos = glm_kv_pos(k_idx, kv_cap, p.is_swa);
                    char4 q4 = *(device const char4*)(kv_v + slot_off + ulong(kpos) * p.kv_dim + kc);
                    half s = kv_vs[scale_slot_off + ulong(kpos) * p.n_kv_heads];
                    vv = half4(q4) * s;
                }
            }
            *(threadgroup half4*)(kv_tile + kr * KV_LD + kc) = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (do_pv) {
            _Pragma("clang loop unroll(full)") for (uint kj = 0u; kj < 4u; ++kj) {
                simdgroup_half8x8 P0;
                simdgroup_load(P0, sg_p + kj * 8u, 32u);
                _Pragma("clang loop unroll(full)") for (uint di = 0u; di < 16u; ++di) {
                    simdgroup_half8x8 Vm;
                    simdgroup_load(Vm, kv_tile + kj * 8u * KV_LD + di * 8u, KV_LD);
                    simdgroup_multiply_accumulate(O[di], P0, Vm, O[di]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_active) return;
    if (p.n_splits == 1u) {
        for (uint ch = 0u; ch < 4u; ++ch) {
            _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
                simdgroup_store(O[ch * 4u + j], sg_s + j * 8u, 32u);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint col = ch * 32u + lane;
            for (uint r = 0u; r < 8u; ++r) {
                if (!row_active[r]) continue;
                float inv_l = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
                float val = sg_s[r * 32u + lane] * inv_l;
                if (p.gate_stride != 0u) {
                    float gv = gate[ulong(row_t[r]) * p.gate_stride + ulong(row_h[r]) * 128u + col];
                    val *= 1.0f / (1.0f + exp(-gv));
                }
                out[ulong(row_t[r]) * p.out_stride + ulong(row_h[r]) * 128u + col] = val;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        ulong part_stride = 130ul;
        for (uint ch = 0u; ch < 4u; ++ch) {
            _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
                simdgroup_store(O[ch * 4u + j], sg_s + j * 8u, 32u);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint col = ch * 32u + lane;
            for (uint r = 0u; r < 8u; ++r) {
                if (!row_active[r]) continue;
                device float* pout = partials + ((ulong(row_t[r]) * p.n_heads + ulong(row_h[r])) * p.n_splits + sp) * part_stride;
                pout[col] = sg_s[r * 32u + lane];
                if (ch == 0u && lane == 0u) {
                    pout[128u] = (l_row[r] > 0.0f) ? (m_row[r] * 0.6931471805599453f) : -INFINITY;
                    pout[129u] = l_row[r];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#define GLM_DEFINE_FLASH_Q8_KERNEL(NAME, GQA_VAL, NSG_VAL) \
kernel void NAME( \
    device const float* q [[buffer(0)]], \
    device const char* kv_k [[buffer(1)]], \
    device const char* kv_v [[buffer(2)]], \
    device const half* kv_ks [[buffer(3)]], \
    device const half* kv_vs [[buffer(4)]], \
    device const char* node_k [[buffer(5)]], \
    device const char* node_v [[buffer(6)]], \
    device const half* node_ks [[buffer(7)]], \
    device const half* node_vs [[buffer(8)]], \
    device const uint* meta [[buffer(9)]], \
    device float* partials [[buffer(10)]], \
    device const float* gate [[buffer(11)]], \
    device float* out [[buffer(12)]], \
    constant GlmAttnParams& p [[buffer(13)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint sgid [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup half kv_tile[32u * 136u]; \
    threadgroup float s_buf[(NSG_VAL) * 8u * 32u]; \
    threadgroup float alpha_buf[(NSG_VAL) * 8u]; \
    glm_attn_gqa_flash_q8_impl<(GQA_VAL), (NSG_VAL)>( \
        q, kv_k, kv_v, kv_ks, kv_vs, node_k, node_v, node_ks, node_vs, \
        meta, partials, gate, out, p, \
        kv_tile, s_buf, alpha_buf, tgid, tid, sgid, lane); \
}

GLM_DEFINE_FLASH_Q8_KERNEL(glm_attn_gqa2_flash_q8,      2u, 4u)
GLM_DEFINE_FLASH_Q8_KERNEL(glm_attn_gqa2_flash_q8_4t,   2u, 8u)
GLM_DEFINE_FLASH_Q8_KERNEL(glm_attn_gqa4_flash_q8,      4u, 4u)
GLM_DEFINE_FLASH_Q8_KERNEL(glm_attn_gqa4_flash_q8_4t,   4u, 8u)
GLM_DEFINE_FLASH_Q8_KERNEL(glm_attn_gqa8_flash_q8,      8u, 4u)
GLM_DEFINE_FLASH_Q8_KERNEL(glm_attn_gqa8_flash_q8_4t,   8u, 8u)
GLM_DEFINE_FLASH_Q8_KERNEL(glm_attn_gqa16_flash_q8,    16u, 4u)
GLM_DEFINE_FLASH_Q8_KERNEL(glm_attn_gqa16_flash_q8_4t, 16u, 8u)
#undef GLM_DEFINE_FLASH_Q8_KERNEL

kernel void glm_tree_commit_q8(
    device const char* node_k [[buffer(0)]],
    device const char* node_v [[buffer(1)]],
    device const half* node_ks [[buffer(2)]],
    device const half* node_vs [[buffer(3)]],
    device char* kv_k [[buffer(4)]],
    device char* kv_v [[buffer(5)]],
    device half* kv_ks [[buffer(6)]],
    device half* kv_vs [[buffer(7)]],
    device const uint* keep [[buffer(8)]],
    constant GlmTreeCommitParams& p [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint j = gid.y;
    if (c >= p.kv_dim || j >= p.n_keep) return;
    uint node = keep[j];
    uint dpos = glm_kv_pos(p.pos0 + j, p.kv_cap, p.kv_cap != 0u ? 1u : 0u);
    ulong src = ulong(node) * p.kv_dim + c;
    ulong dst = ulong(dpos) * p.kv_dim + c;
    kv_k[dst] = node_k[src];
    kv_v[dst] = node_v[src];
    // `_pad0` carries `n_kv_heads` for Q8 scale commit.
    if (c < p._pad0) {
        ulong ssrc = ulong(node) * p._pad0 + c;
        ulong sdst = ulong(dpos) * p._pad0 + c;
        kv_ks[sdst] = node_ks[ssrc];
        kv_vs[sdst] = node_vs[ssrc];
    }
}

// ===========================================================================
// v5 Looped-Transformer + Asymmetric INT4 KV (FP16 sinks 0..3) + Shared-Prefix B=3
// + 3-Bucket Zero-Sync Indirect Dispatch + AttnRes/Diag-R64 + KV-Express + Q8_0 LoRA
// ===========================================================================

#define GLM_KV_Q4_SINKS 4u
#define GLM_KV_Q4_GROUP 32u
#define GLM_LOOP_MAX_TOK 32u

struct GlmQkRopeKvQ4Params {
    uint n_tok;
    uint n_heads;
    uint n_kv_heads;
    uint hd;
    uint rope_dim;
    uint q_stride;
    uint k_stride;
    uint v_stride;
    uint kv_dim;            // n_kv_heads * hd (K bytes = kv_dim, V packed bytes = kv_dim / 2)
    uint kv_slot_stride;    // elements per slot (kv_cap * kv_dim; K byte stride = kv_slot_stride, V = /2, scale groups = /32)
    uint pos0;
    uint slot0;
    uint mode;              // 0 = contiguous, 1 = batch, 2 = tree
    uint is_swa;
    float eps;
    uint rope_mode;         // 0 = legacy, 1 = interleaved, 2 = NeoX, 3 = NoPE
    uint shared_prefix_len; // >0 for Shared-Prefix B=3: slots > 0 store suffix starting at pos - shared_prefix_len
    uint n_sinks;           // number of exact FP16 sink tokens (default 4 -> pos 0..3)
    uint _pad0;
    uint _pad1;
};

struct GlmAttnQ4Params {
    uint n_tok;
    uint n_heads;
    uint n_kv_heads;
    uint hd;
    uint q_stride;
    uint gate_stride;
    uint out_stride;
    uint kv_dim;
    uint kv_slot_stride;    // elements per slot (K byte stride = kv_slot_stride, V = /2, scale groups = /32)
    uint pos0;
    uint slot0;
    uint sliding_window;
    uint is_swa;
    uint mode;              // 0 = contiguous, 1 = batch, 2 = tree
    uint n_splits;
    float scale;
    uint shared_prefix_len; // >0 for Shared-Prefix B=3: k_idx < shared_prefix_len reads from slot 0!
    uint n_sinks;           // exact FP16 sink count (default 4 -> k_idx < 4 reads kv_sink_{k,v})
    uint _pad0;
    uint _pad1;
};

// Hybrid K-Q8 / V-Q4 per-32-dim group KV write (+ exact FP16 sinks 0..n_sinks):
// - K: symmetric INT8 per 32-dim group (`char` + `half` scale) -> immune to Qwen3 RoPE channel outliers!
// - V: asymmetric INT4 per 32-dim group (packed nibbles + `half2(scale, zp)`) -> compact & outlier-safe!
// Grid: [n_heads + n_kv_heads, n_tok, 1], Threads: [32, 1, 1].
kernel void glm_qk_norm_rope_kv_q4(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* q_norm [[buffer(3)]],
    device const float* k_norm [[buffer(4)]],
    device const float* rope_freq [[buffer(5)]],
    device char* kv_k [[buffer(6)]],
    device uchar* kv_v [[buffer(7)]],
    device half* kv_ks [[buffer(8)]],
    device half2* kv_vs [[buffer(9)]],
    device half* kv_sink_k [[buffer(10)]],
    device half* kv_sink_v [[buffer(11)]],
    device char* node_k [[buffer(12)]],
    device uchar* node_v [[buffer(13)]],
    device half* node_ks [[buffer(14)]],
    device half2* node_vs [[buffer(15)]],
    device const uint* meta [[buffer(16)]],
    constant GlmQkRopeKvQ4Params& p [[buffer(17)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h_idx = tgid.x;
    uint t = tgid.y;
    if (t >= p.n_tok) return;

    uint pos = p.pos0 + t;
    uint slot = p.slot0;
    if (p.mode == 1u) {
        slot = meta[t];
        pos = meta[64u + t];
    } else if (p.mode == 2u) {
        pos = p.pos0 + meta[t];
    }

    bool is_q = (h_idx < p.n_heads);
    uint h = is_q ? h_idx : (h_idx - p.n_heads);
    device float* vec = is_q
        ? (q + ulong(t) * p.q_stride + h * p.hd)
        : (k + ulong(t) * p.k_stride + h * p.hd);
    device const float* nw = is_q ? q_norm : k_norm;

    float ss = 0.0f;
    for (uint i = lane; i < p.hd; i += 32u) {
        float x = vec[i];
        ss += x * x;
    }
    float inv = rsqrt(simd_sum(ss) / float(p.hd) + p.eps);

    float vals[8];
    for (uint r = 0u; r < 8u; ++r) {
        uint i = lane + r * 32u;
        if (i < p.hd) vals[r] = vec[i] * inv * nw[i];
    }

    threadgroup float rope_smem[GLM_MAX_HD];
    glm_apply_rope(vals, rope_freq, rope_smem, p.rope_dim, pos, p.is_swa, p.rope_mode, lane);

    if (is_q) {
        for (uint r = 0u; r < 8u; ++r) {
            uint i = lane + r * 32u;
            if (i < p.hd) vec[i] = vals[r];
        }
        return;
    }

    device const float* vr = v + ulong(t) * p.v_stride + h * p.hd;

    // Write exact FP16 sinks for positions 0..n_sinks when writing committed KV (not tree nodes).
    uint eff_slot = slot;
    uint eff_pos = pos;
    if (p.mode == 1u && p.shared_prefix_len > 0u && slot > 0u) {
        if (pos < p.shared_prefix_len) {
            eff_slot = 0u;
        } else {
            eff_pos = pos - p.shared_prefix_len;
        }
    }
    if (p.mode != 2u && pos < p.n_sinks) {
        ulong sink_slot_stride = ulong(p.n_sinks) * ulong(p.kv_dim);
        ulong sink_off = ulong(eff_slot) * sink_slot_stride + ulong(pos) * ulong(p.kv_dim) + ulong(h) * p.hd;
        for (uint r = 0u; r < 8u; ++r) {
            uint i = lane + r * 32u;
            if (i < p.hd) {
                kv_sink_k[sink_off + i] = half(vals[r]);
                kv_sink_v[sink_off + i] = half(vr[i]);
            }
        }
    }

    uint n_grp = p.hd >> 5;
    uint n_kv_groups = p.kv_dim >> 5;
    uint v_dim_bytes = p.kv_dim >> 1;
    uint v_hd_bytes = p.hd >> 1;
    device char* dst_k;
    device uchar* dst_v;
    device half* dst_ks;
    device half2* dst_vs;
    if (p.mode == 2u) {
        ulong koff = ulong(t) * p.kv_dim + ulong(h) * p.hd;
        ulong voff = ulong(t) * v_dim_bytes + ulong(h) * v_hd_bytes;
        ulong soff = ulong(t) * n_kv_groups + ulong(h) * n_grp;
        dst_k = node_k + koff;
        dst_v = node_v + voff;
        dst_ks = node_ks + soff;
        dst_vs = node_vs + soff;
    } else {
        uint kv_cap = p.kv_slot_stride / p.kv_dim;
        uint kpos = glm_kv_pos(eff_pos, kv_cap, p.is_swa);
        ulong k_slot_bytes = ulong(p.kv_slot_stride);
        ulong v_slot_bytes = ulong(p.kv_slot_stride) >> 1;
        ulong scale_slot_stride = ulong(p.kv_slot_stride) >> 5;
        ulong koff = ulong(eff_slot) * k_slot_bytes + ulong(kpos) * p.kv_dim + ulong(h) * p.hd;
        ulong voff = ulong(eff_slot) * v_slot_bytes + ulong(kpos) * v_dim_bytes + ulong(h) * v_hd_bytes;
        ulong soff = ulong(eff_slot) * scale_slot_stride + ulong(kpos) * n_kv_groups + ulong(h) * n_grp;
        dst_k = kv_k + koff;
        dst_v = kv_v + voff;
        dst_ks = kv_ks + soff;
        dst_vs = kv_vs + soff;
    }

    for (uint g = 0u; g < n_grp; ++g) {
        uint i = g * 32u + lane;
        float kv = vals[g];
        float vv = vr[i];

        float ka = simd_max(fabs(kv));
        half k_sc = half(max(ka / 127.0f, 1e-7f));
        float inv_ks = 1.0f / max(float(k_sc), 1e-7f);
        dst_k[i] = char(clamp(rint(kv * inv_ks), -127.0f, 127.0f));

        float v_lo = simd_min(vv);
        float v_hi = simd_max(vv);
        half v_zp = half(v_lo);
        half v_sc = half(max((v_hi - float(v_zp)) / 15.0f, 1e-7f));
        float inv_vs = 1.0f / max(float(v_sc), 1e-7f);
        uint vq = uint(clamp(rint((vv - float(v_zp)) * inv_vs), 0.0f, 15.0f));
        uint vq_hi = simd_shuffle_down(vq, 1u);
        if ((lane & 1u) == 0u) {
            dst_v[g * 16u + (lane >> 1)] = uchar((vq & 0xFu) | ((vq_hi & 0xFu) << 4));
        }

        if (lane == 0u) {
            dst_ks[g] = k_sc;
            dst_vs[g] = half2(v_sc, v_zp);
        }
    }
}

// Helper: resolve (slot, position) for Shared-Prefix B=3 paged KV.
inline void glm_q4_resolve_slot_pos(
    uint slot, uint k_idx, uint shared_prefix_len, uint mode,
    thread uint& out_slot, thread uint& out_pos)
{
    if (mode == 1u && shared_prefix_len > 0u && slot > 0u) {
        if (k_idx < shared_prefix_len) {
            out_slot = 0u;
            out_pos = k_idx;
        } else {
            out_slot = slot;
            out_pos = k_idx - shared_prefix_len;
        }
    } else {
        out_slot = slot;
        out_pos = k_idx;
    }
}

// Helper: unpack 2 packed INT4 bytes (4 nibbles) into half4 with asymmetric (scale, zp).
inline half4 glm_unpack_q4_4(uchar b0, uchar b1, half2 sz) {
    half4 q = half4(
        half(b0 & 0xFu),
        half((b0 >> 4) & 0xFu),
        half(b1 & 0xFu),
        half((b1 >> 4) & 0xFu));
    return fma(q, half4(sz.x), half4(sz.y));
}

// Split-KV exact reference attention kernel for Hybrid K-Q8 / V-Q4 (per-32-dim group) + FP16 sinks 0..3 + Shared-Prefix B=3.
kernel void glm_attn_split_q4(
    device const float* q [[buffer(0)]],
    device const char* kv_k [[buffer(1)]],
    device const uchar* kv_v [[buffer(2)]],
    device const half* kv_ks [[buffer(3)]],
    device const half2* kv_vs [[buffer(4)]],
    device const half* kv_sink_k [[buffer(5)]],
    device const half* kv_sink_v [[buffer(6)]],
    device const char* node_k [[buffer(7)]],
    device const uchar* node_v [[buffer(8)]],
    device const half* node_ks [[buffer(9)]],
    device const half2* node_vs [[buffer(10)]],
    device const uint* meta [[buffer(11)]],
    device float* partials [[buffer(12)]],
    constant GlmAttnQ4Params& p [[buffer(13)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    uint sp = tgid.z;
    if (h >= p.n_heads || t >= p.n_tok || sp >= p.n_splits) return;

    uint pos = p.pos0 + t;
    uint slot = p.slot0;
    uint tree_d = 0u;
    if (p.mode == 1u) {
        slot = meta[t];
        pos = meta[64u + t];
    } else if (p.mode == 2u) {
        tree_d = meta[t];
        pos = p.pos0 + tree_d;
    }

    uint first = (p.is_swa != 0u && p.sliding_window > 0u && pos >= p.sliding_window)
        ? (pos + 1u - p.sliding_window) : 0u;

    uint n_committed = 0u;
    uint total_keys = 0u;
    if (p.mode == 2u) {
        n_committed = (p.pos0 > first) ? (p.pos0 - first) : 0u;
        total_keys = n_committed + (tree_d + 1u);
    } else {
        total_keys = pos + 1u - first;
        n_committed = total_keys;
    }

    uint chunk = (total_keys + p.n_splits - 1u) / p.n_splits;
    uint k_beg = sp * chunk;
    uint k_end = min(k_beg + chunk, total_keys);

    ulong part_stride = ulong(p.hd + 2u);
    device float* pout = partials + ((ulong(t) * p.n_heads + h) * p.n_splits + sp) * part_stride;

    if (k_beg >= k_end) {
        if (lane == 0u) {
            pout[p.hd] = -INFINITY;
            pout[p.hd + 1u] = 0.0f;
        }
        return;
    }

    uint gqa = p.n_heads / p.n_kv_heads;
    uint kvh = h / gqa;
    device const float* qv = q + ulong(t) * p.q_stride + h * p.hd;
    float qreg[8];
    float acc[8];
    for (uint r = 0u; r < 8u; ++r) {
        uint i = lane + r * 32u;
        qreg[r] = (i < p.hd) ? qv[i] : 0.0f;
        acc[r] = 0.0f;
    }

    uint kv_cap = p.kv_slot_stride / p.kv_dim;
    ulong k_slot_bytes = ulong(p.kv_slot_stride);
    ulong v_slot_bytes = ulong(p.kv_slot_stride) >> 1;
    uint v_dim_bytes = p.kv_dim >> 1;
    uint v_hd_bytes = p.hd >> 1;
    uint n_grp = p.hd >> 5;
    uint n_kv_groups = p.kv_dim >> 5;
    ulong scale_slot_stride = ulong(p.kv_slot_stride) >> 5;
    ulong sink_slot_stride = ulong(p.n_sinks) * ulong(p.kv_dim);
    float m = -INFINITY;
    float l = 0.0f;

    for (uint ki = k_beg; ki < k_end; ++ki) {
        float dot = 0.0f;
        float v_deq[8];
        if (ki < n_committed) {
            uint abs_pos = first + ki;
            uint r_slot, r_pos;
            glm_q4_resolve_slot_pos(slot, abs_pos, p.shared_prefix_len, p.mode, r_slot, r_pos);
            if (abs_pos < p.n_sinks) {
                ulong soff = ulong(r_slot) * sink_slot_stride + ulong(abs_pos) * p.kv_dim + ulong(kvh) * p.hd;
                device const half* kp = kv_sink_k + soff;
                device const half* vp = kv_sink_v + soff;
                for (uint r = 0u; r < 8u; ++r) {
                    uint i = lane + r * 32u;
                    if (i < p.hd) {
                        dot += qreg[r] * float(kp[i]);
                        v_deq[r] = float(vp[i]);
                    }
                }
            } else {
                uint kpos = glm_kv_pos(r_pos, kv_cap, p.is_swa);
                ulong koff = ulong(r_slot) * k_slot_bytes + ulong(kpos) * p.kv_dim + ulong(kvh) * p.hd;
                ulong voff = ulong(r_slot) * v_slot_bytes + ulong(kpos) * v_dim_bytes + ulong(kvh) * v_hd_bytes;
                ulong soff = ulong(r_slot) * scale_slot_stride + ulong(kpos) * n_kv_groups + ulong(kvh) * n_grp;
                device const char* kp = kv_k + koff;
                device const uchar* vp = kv_v + voff;
                device const half* ksp = kv_ks + soff;
                device const half2* vsp = kv_vs + soff;
                for (uint r = 0u; r < 8u; ++r) {
                    uint i = lane + r * 32u;
                    if (i < p.hd) {
                        float ks = float(ksp[r]);
                        half2 vsz = vsp[r];
                        float vs = float(vsz.x), vz = float(vsz.y);
                        uchar vb = vp[i >> 1];
                        uint vq = ((i & 1u) == 0u) ? (vb & 0xFu) : ((vb >> 4) & 0xFu);
                        dot += qreg[r] * (float(kp[i]) * ks);
                        v_deq[r] = float(vq) * vs + vz;
                    }
                }
            }
        } else {
            uint anc_idx = ki - n_committed;
            uint node = meta[64u + t * GLM_TREE_DEPTH + anc_idx];
            ulong koff = ulong(node) * p.kv_dim + ulong(kvh) * p.hd;
            ulong voff = ulong(node) * v_dim_bytes + ulong(kvh) * v_hd_bytes;
            ulong soff = ulong(node) * n_kv_groups + ulong(kvh) * n_grp;
            device const char* kp = node_k + koff;
            device const uchar* vp = node_v + voff;
            device const half* ksp = node_ks + soff;
            device const half2* vsp = node_vs + soff;
            for (uint r = 0u; r < 8u; ++r) {
                uint i = lane + r * 32u;
                if (i < p.hd) {
                    float ks = float(ksp[r]);
                    half2 vsz = vsp[r];
                    float vs = float(vsz.x), vz = float(vsz.y);
                    uchar vb = vp[i >> 1];
                    uint vq = ((i & 1u) == 0u) ? (vb & 0xFu) : ((vb >> 4) & 0xFu);
                    dot += qreg[r] * (float(kp[i]) * ks);
                    v_deq[r] = float(vq) * vs + vz;
                }
            }
        }

        float score = simd_sum(dot) * p.scale;
        float m_new = max(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
        float w = exp(score - m_new);
        l = l * alpha + w;
        m = m_new;
        for (uint r = 0u; r < 8u; ++r) {
            uint i = lane + r * 32u;
            if (i < p.hd) acc[r] = acc[r] * alpha + w * v_deq[r];
        }
    }

    for (uint r = 0u; r < 8u; ++r) {
        uint i = lane + r * 32u;
        if (i < p.hd) pout[i] = acc[r];
    }
    if (lane == 0u) {
        pout[p.hd] = m;
        pout[p.hd + 1u] = l;
    }
}

// Generalized GQA-{2,4,8,16} FlashAttention-2 with Hybrid K-Q8 / V-Q4 (per-32-dim) + FP16 Sinks 0..3 +
// Shared-Prefix B=3 zero-copy prompt pointer!
template <uint GQA, uint N_SG>
inline void glm_attn_gqa_flash_q4_impl(
    device const float* q,
    device const char* kv_k,
    device const uchar* kv_v,
    device const half* kv_ks,
    device const half2* kv_vs,
    device const half* kv_sink_k,
    device const half* kv_sink_v,
    device const char* node_k,
    device const uchar* node_v,
    device const half* node_ks,
    device const half2* node_vs,
    device const uint* meta,
    device float* partials,
    device const float* gate,
    device float* out,
    constant GlmAttnQ4Params& p,
    threadgroup half* kv_tile,
    threadgroup float* s_buf,
    threadgroup float* alpha_buf,
    uint3 tgid,
    uint tid,
    uint sgid,
    uint lane
) {
    constexpr uint TOKS_PER_SG = (GQA < 8u) ? (8u / GQA) : 1u;
    constexpr uint TOKS_PER_TG = (N_SG * 8u) / GQA;
    constexpr uint SG_PER_TOK_BATCH = (GQA > 8u) ? (GQA / 8u) : 1u;
    constexpr uint R_LOAD = 32u / N_SG;
    constexpr uint N_THR = N_SG * 32u;
    constexpr uint KV_LD = 136u;

    const uint kvh = tgid.x;
    const uint sp = tgid.z;
    if (kvh >= p.n_kv_heads || sp >= p.n_splits) return;

    const bool is_batch = (N_SG == 4u) && (p.mode == 1u);
    const uint tok0 = is_batch ? tgid.y : (tgid.y * TOKS_PER_TG);
    if (tok0 >= p.n_tok) return;

    uint slot = p.slot0;
    uint tok_t[TOKS_PER_SG];
    uint tok_pos[TOKS_PER_SG];
    uint tok_first[TOKS_PER_SG];
    uint tok_tree_d[TOKS_PER_SG];
    bool tok_active[TOKS_PER_SG];

    uint row_t[8];
    uint row_h[8];
    bool row_active[8];
    bool sg_active = false;

    uint tg_k_first = 0u;
    uint tg_k_end = 0u;

    if (is_batch) {
        slot = meta[tok0];
        uint pos_b = meta[64u + tok0];
        uint first_b = (p.is_swa != 0u && p.sliding_window > 0u && pos_b >= p.sliding_window)
            ? (pos_b + 1u - p.sliding_window) : 0u;
        sg_active = (sgid < SG_PER_TOK_BATCH);
        tok_t[0] = tok0;
        tok_pos[0] = pos_b;
        tok_first[0] = first_b;
        tok_tree_d[0] = 0u;
        tok_active[0] = sg_active;
        _Pragma("clang loop unroll(full)") for (uint u = 1u; u < TOKS_PER_SG; ++u) {
            tok_t[u] = tok0;
            tok_pos[u] = pos_b;
            tok_first[u] = first_b;
            tok_tree_d[u] = 0u;
            tok_active[u] = false;
        }
        _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 8u; ++r) {
            uint h_local = sgid * 8u + r;
            row_t[r] = tok0;
            row_h[r] = kvh * GQA + h_local;
            row_active[r] = sg_active && (h_local < GQA);
        }
        tg_k_first = first_b;
        tg_k_end = pos_b + 1u;
    } else {
        uint sg_tok0 = tok0 + ((GQA == 16u) ? (sgid >> 1) : (sgid * TOKS_PER_SG));
        _Pragma("clang loop unroll(full)") for (uint u = 0u; u < TOKS_PER_SG; ++u) {
            uint tu = sg_tok0 + u;
            bool act = (tu < p.n_tok);
            uint td = (p.mode == 2u && act) ? meta[tu] : 0u;
            uint pu = (p.mode == 2u) ? (p.pos0 + td) : (p.pos0 + tu);
            tok_t[u] = tu;
            tok_active[u] = act;
            tok_tree_d[u] = td;
            tok_pos[u] = pu;
            tok_first[u] = (p.is_swa != 0u && p.sliding_window > 0u && pu >= p.sliding_window)
                ? (pu + 1u - p.sliding_window) : 0u;
        }
        sg_active = tok_active[0];
        _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 8u; ++r) {
            if (GQA == 16u) {
                row_t[r] = sg_tok0;
                row_h[r] = kvh * 16u + (sgid & 1u) * 8u + r;
                row_active[r] = tok_active[0];
            } else {
                const uint u = r / GQA;
                row_t[r] = sg_tok0 + u;
                row_h[r] = kvh * GQA + (r % GQA);
                row_active[r] = tok_active[u];
            }
        }
        if (p.mode == 0u) {
            uint pos_lo = p.pos0 + tok0;
            uint t_hi = min(tok0 + TOKS_PER_TG, p.n_tok) - 1u;
            tg_k_first = (p.is_swa != 0u && p.sliding_window > 0u && pos_lo >= p.sliding_window)
                ? (pos_lo + 1u - p.sliding_window) : 0u;
            tg_k_end = p.pos0 + t_hi + 1u;
        } else {
            tg_k_first = (p.is_swa != 0u && p.sliding_window > 0u && p.pos0 >= p.sliding_window)
                ? (p.pos0 + 1u - p.sliding_window) : 0u;
            tg_k_end = p.pos0 + p.n_tok;
        }
    }

    uint total_k = (tg_k_end > tg_k_first) ? (tg_k_end - tg_k_first) : 0u;
    uint n_blocks_all = (total_k + 31u) >> 5;
    uint b_per_sp = (n_blocks_all + p.n_splits - 1u) / p.n_splits;
    uint k_beg = tg_k_first + sp * b_per_sp * 32u;
    uint k_end = min(tg_k_first + (sp + 1u) * b_per_sp * 32u, tg_k_end);

    if (k_beg >= k_end) {
        if (sg_active && p.n_splits > 1u) {
            ulong part_stride = 130ul;
            for (uint r = 0u; r < 8u; ++r) {
                if (!row_active[r]) continue;
                device float* pout = partials + ((ulong(row_t[r]) * p.n_heads + ulong(row_h[r])) * p.n_splits + sp) * part_stride;
                if (lane == 0u) {
                    pout[128u] = -INFINITY;
                    pout[129u] = 0.0f;
                }
            }
        }
        return;
    }

    const float q_scale = p.scale * 1.4426950408889634f;
    simdgroup_half8x8 Q[16];
    constexpr uint N_Q_PASSES = (N_SG == 8u) ? 2u : 1u;
    for (uint pass = 0u; pass < N_Q_PASSES; ++pass) {
        if (N_SG == 4u || (sgid >> 2) == pass) {
            threadgroup half* qdst = kv_tile + (sgid & 3u) * 1024u;
            if (sg_active) {
                _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 8u; ++r) {
                    half4 qv = half4(0.0h);
                    if (row_active[r]) {
                        device const float* qrow = q + ulong(row_t[r]) * p.q_stride + ulong(row_h[r]) * 128u;
                        qv = half4(*(device const float4*)(qrow + lane * 4u) * q_scale);
                    }
                    *(threadgroup half4*)(qdst + r * 128u + lane * 4u) = qv;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_active) {
                _Pragma("clang loop unroll(full)") for (uint di = 0u; di < 16u; ++di) {
                    simdgroup_load(Q[di], qdst + di * 8u, 128u);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_float8x8 O[16];
    _Pragma("clang loop unroll(full)") for (uint di = 0u; di < 16u; ++di) {
        O[di] = simdgroup_float8x8(0.0f);
    }

    float m_row[8];
    float l_row[8];
    _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 8u; ++r) {
        m_row[r] = -INFINITY;
        l_row[r] = 0.0f;
    }

    const uint kv_cap = p.kv_slot_stride / p.kv_dim;
    const ulong k_slot_bytes = ulong(p.kv_slot_stride);
    const ulong v_slot_bytes = ulong(p.kv_slot_stride) >> 1;
    const uint v_dim_bytes = p.kv_dim >> 1;
    const uint n_kv_groups = p.kv_dim >> 5;
    const ulong scale_slot_stride = ulong(p.kv_slot_stride) >> 5;
    const ulong sink_slot_stride = ulong(p.n_sinks) * ulong(p.kv_dim);
    const uint fm = glm_mma_fm(lane);
    threadgroup float* sg_s = s_buf + sgid * 256u;
    threadgroup half* sg_p = (threadgroup half*)sg_s;
    threadgroup float* sg_alpha = alpha_buf + sgid * 8u;

    for (uint k0 = k_beg; k0 < k_end; k0 += 32u) {
        // 1. Load 32 x 128 K tile (FP16 sinks for k_idx < n_sinks, else per-32-dim INT8 on-the-fly!).
        _Pragma("clang loop unroll(full)") for (uint r = 0u; r < R_LOAD; ++r) {
            uint idx = tid + r * N_THR;
            uint kr = idx >> 5;
            uint kc = (idx & 31u) * 4u;
            uint grp = kc >> 5;
            uint k_idx = k0 + kr;
            half4 kv = half4(0.0h);
            if (k_idx < k_end) {
                if (p.mode == 2u && k_idx >= p.pos0) {
                    uint node = k_idx - p.pos0;
                    ulong koff = ulong(node) * p.kv_dim + ulong(kvh) * 128u + kc;
                    ulong soff = ulong(node) * n_kv_groups + ulong(kvh) * 4u + grp;
                    char4 kq = *(device const char4*)(node_k + koff);
                    kv = half4(kq) * node_ks[soff];
                } else {
                    uint r_slot, r_pos;
                    glm_q4_resolve_slot_pos(slot, k_idx, p.shared_prefix_len, p.mode, r_slot, r_pos);
                    if (k_idx < p.n_sinks) {
                        ulong soff = ulong(r_slot) * sink_slot_stride + ulong(k_idx) * p.kv_dim + ulong(kvh) * 128u + kc;
                        kv = *(device const half4*)(kv_sink_k + soff);
                    } else {
                        uint kpos = glm_kv_pos(r_pos, kv_cap, p.is_swa);
                        ulong koff = ulong(r_slot) * k_slot_bytes + ulong(kpos) * p.kv_dim + ulong(kvh) * 128u + kc;
                        ulong soff = ulong(r_slot) * scale_slot_stride + ulong(kpos) * n_kv_groups + ulong(kvh) * 4u + grp;
                        char4 kq = *(device const char4*)(kv_k + koff);
                        kv = half4(kq) * kv_ks[soff];
                    }
                }
            }
            *(threadgroup half4*)(kv_tile + kr * KV_LD + kc) = kv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool do_pv = false;
        if (sg_active) {
            uint k_lane = k0 + lane;
            bool in_range = (k_lane < k_end);
            bool tok_valid_k[TOKS_PER_SG];
            bool any_valid_lane = false;
            _Pragma("clang loop unroll(full)") for (uint u = 0u; u < TOKS_PER_SG; ++u) {
                bool vk = tok_active[u] && in_range;
                if (vk) {
                    if (p.mode == 0u || is_batch) {
                        vk = (k_lane >= tok_first[u]) && (k_lane <= tok_pos[u]);
                    } else if (k_lane < p.pos0) {
                        vk = (k_lane >= tok_first[u]);
                    } else {
                        uint node = k_lane - p.pos0;
                        uint nd = meta[node];
                        vk = (nd <= tok_tree_d[u])
                            && (meta[64u + tok_t[u] * GLM_TREE_DEPTH + nd] == node)
                            && ((p.pos0 + nd) >= tok_first[u]);
                    }
                }
                tok_valid_k[u] = vk;
                any_valid_lane = any_valid_lane || vk;
            }

            if (simd_any(any_valid_lane)) {
                do_pv = true;
                simdgroup_float8x8 S[4];
                _Pragma("clang loop unroll(full)") for (uint kj = 0u; kj < 4u; ++kj) {
                    S[kj] = simdgroup_float8x8(0.0f);
                }
                _Pragma("clang loop unroll(full)") for (uint di = 0u; di < 16u; ++di) {
                    _Pragma("clang loop unroll(full)") for (uint kj = 0u; kj < 4u; ++kj) {
                        simdgroup_half8x8 Kt;
                        simdgroup_load(Kt, kv_tile + kj * 8u * KV_LD + di * 8u, KV_LD, ulong2(0u, 0u), true);
                        simdgroup_multiply_accumulate(S[kj], Q[di], Kt, S[kj]);
                    }
                }
                _Pragma("clang loop unroll(full)") for (uint kj = 0u; kj < 4u; ++kj) {
                    simdgroup_store(S[kj], sg_s + kj * 8u, 32u);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                half w_reg[8];
                _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 8u; ++r) {
                    const uint u = (GQA < 8u) ? (r / GQA) : 0u;
                    bool vk = row_active[r] && tok_valid_k[u];
                    if (!simd_any(vk)) {
                        if (lane == 0u) sg_alpha[r] = 1.0f;
                        w_reg[r] = 0.0h;
                    } else {
                        float sc = vk ? sg_s[r * 32u + lane] : -3.402823466e+38f;
                        float rmax = simd_max(sc);
                        float m_old = m_row[r];
                        float m_new = (l_row[r] == 0.0f) ? rmax : max(m_old, rmax);
                        float alpha = (l_row[r] == 0.0f) ? 0.0f : exp2(m_old - m_new);
                        float w = vk ? exp2(sc - m_new) : 0.0f;
                        float rsum = simd_sum(w);
                        l_row[r] = l_row[r] * alpha + rsum;
                        m_row[r] = m_new;
                        if (lane == 0u) sg_alpha[r] = alpha;
                        w_reg[r] = half(w);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 8u; ++r) {
                    sg_p[r * 32u + lane] = w_reg[r];
                }
                float a0 = sg_alpha[fm];
                if (!simd_all(a0 == 1.0f)) {
                    _Pragma("clang loop unroll(full)") for (uint di = 0u; di < 16u; ++di) {
                        O[di].thread_elements()[0] *= a0;
                        O[di].thread_elements()[1] *= a0;
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Load 32 x 128 V tile (FP16 sinks for k_idx < n_sinks, else per-32-dim Asym INT4 on-the-fly!).
        _Pragma("clang loop unroll(full)") for (uint r = 0u; r < R_LOAD; ++r) {
            uint idx = tid + r * N_THR;
            uint kr = idx >> 5;
            uint kc = (idx & 31u) * 4u;
            uint grp = kc >> 5;
            uint k_idx = k0 + kr;
            half4 vv = half4(0.0h);
            if (k_idx < k_end) {
                if (p.mode == 2u && k_idx >= p.pos0) {
                    uint node = k_idx - p.pos0;
                    ulong boff = ulong(node) * v_dim_bytes + ulong(kvh) * 64u + (kc >> 1);
                    half2 sz = node_vs[ulong(node) * n_kv_groups + ulong(kvh) * 4u + grp];
                    vv = glm_unpack_q4_4(node_v[boff], node_v[boff + 1u], sz);
                } else {
                    uint r_slot, r_pos;
                    glm_q4_resolve_slot_pos(slot, k_idx, p.shared_prefix_len, p.mode, r_slot, r_pos);
                    if (k_idx < p.n_sinks) {
                        ulong soff = ulong(r_slot) * sink_slot_stride + ulong(k_idx) * p.kv_dim + ulong(kvh) * 128u + kc;
                        vv = *(device const half4*)(kv_sink_v + soff);
                    } else {
                        uint kpos = glm_kv_pos(r_pos, kv_cap, p.is_swa);
                        ulong boff = ulong(r_slot) * v_slot_bytes + ulong(kpos) * v_dim_bytes + ulong(kvh) * 64u + (kc >> 1);
                        half2 sz = kv_vs[ulong(r_slot) * scale_slot_stride + ulong(kpos) * n_kv_groups + ulong(kvh) * 4u + grp];
                        vv = glm_unpack_q4_4(kv_v[boff], kv_v[boff + 1u], sz);
                    }
                }
            }
            *(threadgroup half4*)(kv_tile + kr * KV_LD + kc) = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (do_pv) {
            _Pragma("clang loop unroll(full)") for (uint kj = 0u; kj < 4u; ++kj) {
                simdgroup_half8x8 P0;
                simdgroup_load(P0, sg_p + kj * 8u, 32u);
                _Pragma("clang loop unroll(full)") for (uint di = 0u; di < 16u; ++di) {
                    simdgroup_half8x8 Vm;
                    simdgroup_load(Vm, kv_tile + kj * 8u * KV_LD + di * 8u, KV_LD);
                    simdgroup_multiply_accumulate(O[di], P0, Vm, O[di]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_active) return;
    if (p.n_splits == 1u) {
        for (uint ch = 0u; ch < 4u; ++ch) {
            _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
                simdgroup_store(O[ch * 4u + j], sg_s + j * 8u, 32u);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint col = ch * 32u + lane;
            for (uint r = 0u; r < 8u; ++r) {
                if (!row_active[r]) continue;
                float inv_l = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
                float val = sg_s[r * 32u + lane] * inv_l;
                if (p.gate_stride != 0u) {
                    float gv = gate[ulong(row_t[r]) * p.gate_stride + ulong(row_h[r]) * 128u + col];
                    val *= 1.0f / (1.0f + exp(-gv));
                }
                out[ulong(row_t[r]) * p.out_stride + ulong(row_h[r]) * 128u + col] = val;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        ulong part_stride = 130ul;
        for (uint ch = 0u; ch < 4u; ++ch) {
            _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
                simdgroup_store(O[ch * 4u + j], sg_s + j * 8u, 32u);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint col = ch * 32u + lane;
            for (uint r = 0u; r < 8u; ++r) {
                if (!row_active[r]) continue;
                device float* pout = partials + ((ulong(row_t[r]) * p.n_heads + ulong(row_h[r])) * p.n_splits + sp) * part_stride;
                pout[col] = sg_s[r * 32u + lane];
                if (ch == 0u && lane == 0u) {
                    pout[128u] = (l_row[r] > 0.0f) ? (m_row[r] * 0.6931471805599453f) : -INFINITY;
                    pout[129u] = l_row[r];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#define GLM_DEFINE_FLASH_Q4_KERNEL(NAME, GQA_VAL, NSG_VAL) \
kernel void NAME( \
    device const float* q [[buffer(0)]], \
    device const char* kv_k [[buffer(1)]], \
    device const uchar* kv_v [[buffer(2)]], \
    device const half* kv_ks [[buffer(3)]], \
    device const half2* kv_vs [[buffer(4)]], \
    device const half* kv_sink_k [[buffer(5)]], \
    device const half* kv_sink_v [[buffer(6)]], \
    device const char* node_k [[buffer(7)]], \
    device const uchar* node_v [[buffer(8)]], \
    device const half* node_ks [[buffer(9)]], \
    device const half2* node_vs [[buffer(10)]], \
    device const uint* meta [[buffer(11)]], \
    device float* partials [[buffer(12)]], \
    device const float* gate [[buffer(13)]], \
    device float* out [[buffer(14)]], \
    constant GlmAttnQ4Params& p [[buffer(15)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint sgid [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup half kv_tile[32u * 136u]; \
    threadgroup float s_buf[(NSG_VAL) * 8u * 32u]; \
    threadgroup float alpha_buf[(NSG_VAL) * 8u]; \
    glm_attn_gqa_flash_q4_impl<(GQA_VAL), (NSG_VAL)>( \
        q, kv_k, kv_v, kv_ks, kv_vs, kv_sink_k, kv_sink_v, \
        node_k, node_v, node_ks, node_vs, \
        meta, partials, gate, out, p, \
        kv_tile, s_buf, alpha_buf, tgid, tid, sgid, lane); \
}

GLM_DEFINE_FLASH_Q4_KERNEL(glm_attn_gqa2_flash_q4,      2u, 4u)
GLM_DEFINE_FLASH_Q4_KERNEL(glm_attn_gqa2_flash_q4_4t,   2u, 8u)
GLM_DEFINE_FLASH_Q4_KERNEL(glm_attn_gqa4_flash_q4,      4u, 4u)
GLM_DEFINE_FLASH_Q4_KERNEL(glm_attn_gqa4_flash_q4_4t,   4u, 8u)
GLM_DEFINE_FLASH_Q4_KERNEL(glm_attn_gqa8_flash_q4,      8u, 4u)
GLM_DEFINE_FLASH_Q4_KERNEL(glm_attn_gqa8_flash_q4_4t,   8u, 8u)
GLM_DEFINE_FLASH_Q4_KERNEL(glm_attn_gqa16_flash_q4,    16u, 4u)
GLM_DEFINE_FLASH_Q4_KERNEL(glm_attn_gqa16_flash_q4_4t, 16u, 8u)
#undef GLM_DEFINE_FLASH_Q4_KERNEL

kernel void glm_tree_commit_q4(
    device const char* node_k [[buffer(0)]],
    device const uchar* node_v [[buffer(1)]],
    device const half* node_ks [[buffer(2)]],
    device const half2* node_vs [[buffer(3)]],
    device char* kv_k [[buffer(4)]],
    device uchar* kv_v [[buffer(5)]],
    device half* kv_ks [[buffer(6)]],
    device half2* kv_vs [[buffer(7)]],
    device half* kv_sink_k [[buffer(8)]],
    device half* kv_sink_v [[buffer(9)]],
    device const uint* keep [[buffer(10)]],
    constant GlmTreeCommitParams& p [[buffer(11)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint elem = gid.x;
    uint j = gid.y;
    if (elem >= p.kv_dim || j >= p.n_keep) return;
    uint node = keep[j];
    uint abs_pos = p.pos0 + j;
    uint dpos = glm_kv_pos(abs_pos, p.kv_cap, p.kv_cap != 0u ? 1u : 0u);
    ulong ksrc = ulong(node) * p.kv_dim + elem;
    ulong kdst = ulong(dpos) * p.kv_dim + elem;
    char kq = node_k[ksrc];
    kv_k[kdst] = kq;

    uint v_dim_bytes = p.kv_dim >> 1;
    uint n_kv_groups = p.kv_dim >> 5;
    uint n_sinks = p._pad1;
    if (elem < v_dim_bytes) {
        ulong vsrc = ulong(node) * v_dim_bytes + elem;
        ulong vdst = ulong(dpos) * v_dim_bytes + elem;
        kv_v[vdst] = node_v[vsrc];
    }
    if (elem < n_kv_groups) {
        ulong ssrc = ulong(node) * n_kv_groups + elem;
        ulong sdst = ulong(dpos) * n_kv_groups + elem;
        kv_ks[sdst] = node_ks[ssrc];
        kv_vs[sdst] = node_vs[ssrc];
    }
    if (abs_pos < n_sinks) {
        ulong sink_base = ulong(abs_pos) * p.kv_dim;
        uint grp = elem >> 5;
        kv_sink_k[sink_base + elem] = half(kq) * node_ks[ulong(node) * n_kv_groups + grp];
        if (elem < v_dim_bytes) {
            uchar vb = node_v[ulong(node) * v_dim_bytes + elem];
            uint v_elem = elem * 2u;
            half2 vsz = node_vs[ulong(node) * n_kv_groups + (v_elem >> 5)];
            kv_sink_v[sink_base + v_elem]      = fma(half(vb & 0xFu), vsz.x, vsz.y);
            kv_sink_v[sink_base + v_elem + 1u] = fma(half((vb >> 4) & 0xFu), vsz.x, vsz.y);
        }
    }
}

// ---------------------------------------------------------------------------
// 3-Bucket Zero-Sync Indirect Dispatch Planner (`glm_loop_plan_indirect`)
// ---------------------------------------------------------------------------

struct GlmLoopPlanParams {
    uint n_tok;
    float exit_threshold;
    uint grid_x_gemv;
    uint grid_x_nax;
    uint grid_x_lora;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct GlmLoopDynMeta {
    uint n_active;
    uint bucket; // 0 = skip (m==0), 1 = gemv (1..4), 2 = nax_m8 (5..8), 3 = nax_m16 (9..32)
    uint _pad0;
    uint _pad1;
    uint active_tok_ids[GLM_LOOP_MAX_TOK];
};

struct GlmIndirectDispatchArgs {
    uint threadgroups_x;
    uint threadgroups_y;
    uint threadgroups_z;
};

// 1-TG zero-sync loop router: compacts tokens with `exit_prob[t] < exit_threshold` into
// `dyn_meta.active_tok_ids[0..m]` and populates 4 indirect dispatch slots (36B + 12B LoRA):
//   slot 0 (offset  0): Bucket 0 (m in 1..4)  -> [grid_x_gemv, 1, 1]
//   slot 1 (offset 12): Bucket 1 (m in 5..8)  -> [grid_x_nax,  1, 1]
//   slot 2 (offset 24): Bucket 2 (m >= 9)     -> [grid_x_nax,  ceil(m / 16), 1]
//   slot 3 (offset 36): Indirect LoRA (m >= 1)-> [grid_x_lora, m, 1]
// All inactive slots are written as [0, 0, 0], skipping the entire 24L loop in 0-sync when m == 0!
// Grid: [1, 1, 1], Threads: [32, 1, 1].
kernel void glm_loop_plan_indirect(
    device const float* exit_prob [[buffer(0)]],
    device GlmLoopDynMeta* dyn_meta [[buffer(1)]],
    device GlmIndirectDispatchArgs* indirect_args [[buffer(2)]],
    constant GlmLoopPlanParams& p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (lane == 0u) {
        uint n = min(p.n_tok, GLM_LOOP_MAX_TOK);
        uint m = 0u;
        for (uint t = 0u; t < n; ++t) {
            if (exit_prob[t] < p.exit_threshold) {
                dyn_meta->active_tok_ids[m++] = t;
            }
        }
        for (uint t = m; t < GLM_LOOP_MAX_TOK; ++t) {
            dyn_meta->active_tok_ids[t] = 0u;
        }
        uint bucket = (m == 0u) ? 0u : ((m <= 4u) ? 1u : ((m <= 8u) ? 2u : 3u));
        dyn_meta->n_active = m;
        dyn_meta->bucket = bucket;
        dyn_meta->_pad0 = 0u;
        dyn_meta->_pad1 = 0u;

        // Zero all 4 indirect command slots first.
        for (uint s = 0u; s < 4u; ++s) {
            indirect_args[s] = GlmIndirectDispatchArgs{ 0u, 0u, 0u };
        }
        if (bucket == 1u) {
            indirect_args[0] = GlmIndirectDispatchArgs{ p.grid_x_gemv, 1u, 1u };
        } else if (bucket == 2u) {
            indirect_args[1] = GlmIndirectDispatchArgs{ p.grid_x_nax, 1u, 1u };
        } else if (bucket == 3u) {
            indirect_args[2] = GlmIndirectDispatchArgs{ p.grid_x_nax, (m + 15u) >> 4, 1u };
        }
        if (m > 0u && p.grid_x_lora > 0u) {
            indirect_args[3] = GlmIndirectDispatchArgs{ p.grid_x_lora, m, 1u };
        }
    }
}

// ---------------------------------------------------------------------------
// Fused Cross-Loop AttnRes + Diagonal-Gated + Rank-64 Boundary Adapter
// ---------------------------------------------------------------------------

struct GlmAttnResDiagR64Params {
    uint n_tok;
    uint d;
    uint rank;       // <= 64
    uint stride;
    float w_pre;     // AttnRes weight on h_prev (0.0 at zero-disruption init)
    float w_cur;     // AttnRes weight on h_cur  (1.0 at zero-disruption init)
    float gamma;     // global residual gate     (0.0 at zero-disruption init)
    uint _pad0;
};

// Computes:
//   h_out[t, i] = w_pre * h_prev[t, i] + w_cur * h_cur[t, i]
//               + gamma * (d_diag[i] * h_cur[t, i] + sum_r u_r64[i, r] * (v_r64[r, :] . h_cur[t]))
// Bit-exact pass-through (`h_out == h_cur`) when `w_pre == 0, w_cur == 1, gamma == 0`.
// Grid: [n_tok, 1, 1], Threads: [256, 1, 1].
kernel void glm_attnres_diag_r64(
    device const float* h_prev [[buffer(0)]],
    device const float* h_cur [[buffer(1)]],
    device const half* d_diag [[buffer(2)]],
    device const half* v_r64 [[buffer(3)]], // [rank][d] row-major
    device const half* u_r64 [[buffer(4)]], // [d][rank] row-major
    device float* h_out [[buffer(5)]],
    constant GlmAttnResDiagR64Params& p [[buffer(6)]],
    uint tok [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tok >= p.n_tok) return;
    device const float* xp = h_prev + ulong(tok) * p.stride;
    device const float* xc = h_cur + ulong(tok) * p.stride;
    device float* xo = h_out + ulong(tok) * p.stride;

    // Fast exact pass-through when zero-disruption init is active.
    if (p.w_pre == 0.0f && p.w_cur == 1.0f && p.gamma == 0.0f) {
        for (uint i = tid; i < p.d; i += 256u) {
            xo[i] = xc[i];
        }
        return;
    }

    // 1. Compute z[r] = dot(v_r64[r, 0..d], h_cur[tok, 0..d]) for r in 0..rank (<= 64).
    // 8 simdgroups collaboratively compute 8 ranks at a time.
    threadgroup float z_tg[64];
    uint rank = min(p.rank, 64u);
    for (uint r0 = 0u; r0 < rank; r0 += 8u) {
        uint r = r0 + sgid;
        if (r < rank) {
            device const half* vr = v_r64 + ulong(r) * p.d;
            float acc = 0.0f;
            for (uint i = lane; i < p.d; i += 32u) {
                acc += float(vr[i]) * xc[i];
            }
            float s = simd_sum(acc);
            if (lane == 0u) z_tg[r] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Fuse AttnRes + diagonal + rank-64 up-projection in one pass over d.
    for (uint i = tid; i < p.d; i += 256u) {
        float base = p.w_pre * xp[i] + p.w_cur * xc[i];
        if (p.gamma != 0.0f) {
            float lr = float(d_diag[i]) * xc[i];
            device const half* ui = u_r64 + ulong(i) * rank;
            for (uint r = 0u; r < rank; ++r) {
                lr += float(ui[r]) * z_tg[r];
            }
            base += p.gamma * lr;
        }
        xo[i] = base;
    }
}

// ---------------------------------------------------------------------------
// Tier-0 KV-Express Write (`glm_kv_express_write`) — MLP-bypassed Express Lane
// ---------------------------------------------------------------------------

struct GlmKvExpressParams {
    uint n_tok;
    uint n_kv_heads;
    uint hd;
    uint rope_dim;
    uint k_stride;
    uint v_stride;
    uint kv_dim;
    uint kv_slot_stride;
    uint pos0;
    uint slot0;
    uint is_swa;
    uint rope_mode;
    float eps;
    uint kv_format; // 0 = FP16, 1 = Q8, 2 = Asym INT4 (+ FP16 sinks 0..3)
    uint n_sinks;
    uint _pad0;
};

// Lightweight Express-Lane KV writer: applies K-norm + RoPE and commits K/V directly to KV cache
// without running Q/O/MLP projections (used on Tier-0 Express layers).
// Grid: [n_kv_heads, n_tok, 1], Threads: [32, 1, 1].
kernel void glm_kv_express_write(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device const float* k_norm [[buffer(2)]],
    device const float* rope_freq [[buffer(3)]],
    device uchar* kv_k_raw [[buffer(4)]],
    device uchar* kv_v_raw [[buffer(5)]],
    device uchar* kv_ks_raw [[buffer(6)]],
    device uchar* kv_vs_raw [[buffer(7)]],
    device half* kv_sink_k [[buffer(8)]],
    device half* kv_sink_v [[buffer(9)]],
    constant GlmKvExpressParams& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_kv_heads || t >= p.n_tok) return;
    uint pos = p.pos0 + t;
    uint kv_cap = p.kv_slot_stride / p.kv_dim;
    uint kpos = glm_kv_pos(pos, kv_cap, p.is_swa);

    device const float* kr = k_in + ulong(t) * p.k_stride + h * p.hd;
    device const float* vr = v_in + ulong(t) * p.v_stride + h * p.hd;

    float ss = 0.0f;
    for (uint i = lane; i < p.hd; i += 32u) {
        float x = kr[i];
        ss += x * x;
    }
    float inv = rsqrt(simd_sum(ss) / float(p.hd) + p.eps);

    float kvals[8];
    float vvals[8];
    for (uint r = 0u; r < 8u; ++r) {
        uint i = lane + r * 32u;
        if (i < p.hd) {
            kvals[r] = kr[i] * inv * k_norm[i];
            vvals[r] = vr[i];
        }
    }
    threadgroup float rope_smem[GLM_MAX_HD];
    glm_apply_rope(kvals, rope_freq, rope_smem, p.rope_dim, pos, p.is_swa, p.rope_mode, lane);

    if (p.kv_format == 0u) {
        device half* dst_k = (device half*)kv_k_raw + ulong(p.slot0) * p.kv_slot_stride + ulong(kpos) * p.kv_dim + h * p.hd;
        device half* dst_v = (device half*)kv_v_raw + ulong(p.slot0) * p.kv_slot_stride + ulong(kpos) * p.kv_dim + h * p.hd;
        for (uint r = 0u; r < 8u; ++r) {
            uint i = lane + r * 32u;
            if (i < p.hd) {
                dst_k[i] = half(kvals[r]);
                dst_v[i] = half(vvals[r]);
            }
        }
    } else if (p.kv_format == 1u) {
        float ka = 0.0f, va = 0.0f;
        for (uint r = 0u; r < 8u; ++r) {
            uint i = lane + r * 32u;
            if (i < p.hd) { ka = max(ka, fabs(kvals[r])); va = max(va, fabs(vvals[r])); }
        }
        half ks = half(max(simd_max(ka) / 127.0f, 1e-7f));
        half vs = half(max(simd_max(va) / 127.0f, 1e-7f));
        float ik = 1.0f / max(float(ks), 1e-7f);
        float iv = 1.0f / max(float(vs), 1e-7f);
        ulong off = ulong(p.slot0) * p.kv_slot_stride + ulong(kpos) * p.kv_dim + h * p.hd;
        ulong soff = ulong(p.slot0) * (ulong(p.kv_slot_stride) / ulong(p.hd)) + ulong(kpos) * p.n_kv_heads + h;
        device char* dst_k = (device char*)kv_k_raw + off;
        device char* dst_v = (device char*)kv_v_raw + off;
        if (lane == 0u) {
            ((device half*)kv_ks_raw)[soff] = ks;
            ((device half*)kv_vs_raw)[soff] = vs;
        }
        for (uint r = 0u; r < 8u; ++r) {
            uint i = lane + r * 32u;
            if (i < p.hd) {
                dst_k[i] = char(clamp(rint(kvals[r] * ik), -127.0f, 127.0f));
                dst_v[i] = char(clamp(rint(vvals[r] * iv), -127.0f, 127.0f));
            }
        }
    } else {
        // Hybrid K-Q8 / V-Q4 (per-32-dim group) + exact FP16 sinks 0..n_sinks.
        if (pos < p.n_sinks) {
            ulong sink_off = ulong(p.slot0) * ulong(p.n_sinks) * p.kv_dim + ulong(pos) * p.kv_dim + h * p.hd;
            for (uint r = 0u; r < 8u; ++r) {
                uint i = lane + r * 32u;
                if (i < p.hd) {
                    kv_sink_k[sink_off + i] = half(kvals[r]);
                    kv_sink_v[sink_off + i] = half(vvals[r]);
                }
            }
        }
        uint n_grp = p.hd >> 5;
        uint n_kv_groups = p.kv_dim >> 5;
        uint v_dim_bytes = p.kv_dim >> 1;
        uint v_hd_bytes = p.hd >> 1;
        ulong koff = ulong(p.slot0) * ulong(p.kv_slot_stride) + ulong(kpos) * p.kv_dim + ulong(h) * p.hd;
        ulong voff = ulong(p.slot0) * (ulong(p.kv_slot_stride) >> 1) + ulong(kpos) * v_dim_bytes + ulong(h) * v_hd_bytes;
        ulong soff = ulong(p.slot0) * (ulong(p.kv_slot_stride) >> 5) + ulong(kpos) * n_kv_groups + ulong(h) * n_grp;
        device char* dst_k = (device char*)kv_k_raw + koff;
        device uchar* dst_v = kv_v_raw + voff;
        device half* dst_ks = (device half*)kv_ks_raw + soff;
        device half2* dst_vs = (device half2*)kv_vs_raw + soff;
        for (uint g = 0u; g < n_grp; ++g) {
            uint i = g * 32u + lane;
            float kv = kvals[g];
            float vv = vvals[g];
            half ks = half(max(simd_max(fabs(kv)) / 127.0f, 1e-7f));
            float ik = 1.0f / max(float(ks), 1e-7f);
            dst_k[i] = char(clamp(rint(kv * ik), -127.0f, 127.0f));
            half vz = half(simd_min(vv));
            half vs = half(max((simd_max(vv) - float(vz)) / 15.0f, 1e-7f));
            float iv = 1.0f / max(float(vs), 1e-7f);
            uint vq = uint(clamp(rint((vv - float(vz)) * iv), 0.0f, 15.0f));
            uint vq_hi = simd_shuffle_down(vq, 1u);
            if ((lane & 1u) == 0u) {
                dst_v[g * 16u + (lane >> 1)] = uchar((vq & 0xFu) | ((vq_hi & 0xFu) << 4));
            }
            if (lane == 0u) {
                dst_ks[g] = ks;
                dst_vs[g] = half2(vs, vz);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Q8_0 Indirect LoRA Hooks (`glm_q8_lora_a_indirect` + `glm_q8_lora_b_add_indirect`)
// ---------------------------------------------------------------------------
// Standard GGML Q8_0 block layout: 34 bytes per 32 weights (2B f16 scale `d` + 32 x int8 `qs`).
// Dispatched via `CommandBatch::dispatch_indirect` (slot 3 from `glm_loop_plan_indirect`),
// reading active token indices from `dyn_meta` with ZERO CPU sync!

struct GlmQ8LoraParams {
    uint in_dim;       // multiple of 32
    uint out_dim;
    uint rank;         // <= 64 (e.g. 24)
    uint x_stride;
    uint y_stride;
    float scale;       // alpha / rank
    uint _pad0;
    uint _pad1;
};

// Stage 1: `tmp[ai, r] = dot_q8_0(lora_a[r, 0..in_dim], x[active_tok_ids[ai], 0..in_dim])`.
// Grid (indirect): [1, m, 1] (or [ceil(rank / 8), m, 1]), Threads: [256, 1, 1] (8 SGs -> 8 ranks/TG).
kernel void glm_q8_lora_a_indirect(
    device const float* x [[buffer(0)]],
    device const uchar* lora_a_q8 [[buffer(1)]], // [rank][in_dim/32 * 34B]
    device const GlmLoopDynMeta* dyn_meta [[buffer(2)]],
    device float* tmp [[buffer(3)]],             // [m][rank]
    constant GlmQ8LoraParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint ai = tgp.y;
    if (ai >= dyn_meta->n_active) return;
    uint r = tgp.x * 8u + sgid;
    if (r >= p.rank) return;

    uint tok = dyn_meta->active_tok_ids[ai];
    device const float* xr = x + ulong(tok) * p.x_stride;
    uint n_blk = p.in_dim >> 5;
    ulong row_bytes = ulong(n_blk) * 34ul;
    device const uchar* arow = lora_a_q8 + ulong(r) * row_bytes;

    float acc = 0.0f;
    for (uint b = 0u; b < n_blk; ++b) {
        device const uchar* blk = arow + ulong(b) * 34ul;
        half dh = as_type<half>(ushort(uint(blk[0]) | (uint(blk[1]) << 8)));
        char qv = char(blk[2u + lane]);
        acc += (float(dh) * float(qv)) * xr[b * 32u + lane];
    }
    float s = simd_sum(acc);
    if (lane == 0u) {
        tmp[ulong(ai) * p.rank + r] = s;
    }
}

// Stage 2: `y[active_tok_ids[ai], o] += scale * dot_q8_0(lora_b[o, 0..rank_pad], tmp[ai, 0..rank])`.
// Supports Q8_0 packed B rows (`ceil(rank / 32) * 34B` per row; padding weights beyond `rank` are 0).
// Grid (indirect): [ceil(out_dim / 8), m, 1], Threads: [256, 1, 1] (8 SGs -> 8 output rows/TG).
kernel void glm_q8_lora_b_add_indirect(
    device const float* tmp [[buffer(0)]],       // [m][rank]
    device const uchar* lora_b_q8 [[buffer(1)]], // [out_dim][ceil(rank/32) * 34B]
    device const GlmLoopDynMeta* dyn_meta [[buffer(2)]],
    device float* y [[buffer(3)]],               // [n_tok][y_stride]
    constant GlmQ8LoraParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint ai = tgp.y;
    if (ai >= dyn_meta->n_active) return;
    uint o = tgp.x * 8u + sgid;
    if (o >= p.out_dim) return;

    uint tok = dyn_meta->active_tok_ids[ai];
    device const float* tr = tmp + ulong(ai) * p.rank;
    uint n_blk = (p.rank + 31u) >> 5;
    ulong row_bytes = ulong(n_blk) * 34ul;
    device const uchar* brow = lora_b_q8 + ulong(o) * row_bytes;

    float acc = 0.0f;
    for (uint b = 0u; b < n_blk; ++b) {
        uint ri = b * 32u + lane;
        float tv = (ri < p.rank) ? tr[ri] : 0.0f;
        device const uchar* blk = brow + ulong(b) * 34ul;
        half dh = as_type<half>(ushort(uint(blk[0]) | (uint(blk[1]) << 8)));
        char qv = char(blk[2u + lane]);
        acc += (float(dh) * float(qv)) * tv;
    }
    float delta = simd_sum(acc) * p.scale;
    if (lane == 0u) {
        y[ulong(tok) * p.y_stride + o] += delta;
    }
}

// ===========================================================================
// Muse 4B V4-Loop-Pro (v5) Exact Sidecar Runtime Kernels
// ===========================================================================
// Exact FP32-accumulated Metal implementations matching `scripts/muse_distill/loop_arch.py`:
//   - Flat-packed Q8_0 LoRA (`glm_q8_lora_a` + `glm_q8_lora_b_add`)
//   - Cross-Loop AttnRes (`glm_v5_attnres`)
//   - Diag-Gated + Rank-64 Boundary Injection (`glm_v5_boundary_diag_r64`)
//   - Ouro Survival Exit Gate (`glm_v5_ouro_gate`)
//   - Tiny PRM Value Head (`glm_v5_prm_score`)
//   - 2-Lane Birkhoff mHC (`glm_v5_mhc_2lane`)
//   - Row copy / masked selection (`glm_v5_copy_rows`, `glm_v5_masked_copy_rows`)
//   - Mode-aware Tier-0 KV-Express write (`glm_kv_express_write_mode`: contiguous, batch, tree)

inline float glm_q8_0_read_flat(device const uchar* raw, ulong elem) {
    ulong blk = elem >> 5;
    uint off = uint(elem & 31ul);
    device const uchar* b = raw + blk * 34ul;
    half dh = as_type<half>(ushort(uint(b[0]) | (uint(b[1]) << 8)));
    return float(dh) * float(char(b[2u + off]));
}

struct GlmQ8LoraDirectParams {
    uint n_tok;
    uint in_dim;
    uint out_dim;
    uint rank;
    uint x_stride;
    uint y_stride;
    float scale;
    uint _pad0;
};

// Direct flat-packed Q8_0 LoRA Stage 1: `tmp[t, r] = dot(lora_a[r, 0..in_dim], x[t, 0..in_dim])`.
// Supports ANY `in_dim` (coalesced fast path when `in_dim % 32 == 0`, exact flat block indexing otherwise).
// Grid: [ceil(rank / 8), n_tok, 1], Threads: [256, 1, 1].
kernel void glm_q8_lora_a(
    device const float* x [[buffer(0)]],
    device const uchar* lora_a_q8 [[buffer(1)]],
    device float* tmp [[buffer(2)]],
    constant GlmQ8LoraDirectParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t = tgp.y;
    uint r = tgp.x * 8u + sgid;
    if (t >= p.n_tok || r >= p.rank) return;

    device const float* xr = x + ulong(t) * p.x_stride;
    float acc = 0.0f;
    if ((p.in_dim & 31u) == 0u) {
        uint n_blk = p.in_dim >> 5;
        device const uchar* arow = lora_a_q8 + ulong(r) * ulong(n_blk) * 34ul;
        for (uint b = 0u; b < n_blk; ++b) {
            device const uchar* blk = arow + ulong(b) * 34ul;
            half dh = as_type<half>(ushort(uint(blk[0]) | (uint(blk[1]) << 8)));
            char qv = char(blk[2u + lane]);
            acc += (float(dh) * float(qv)) * xr[b * 32u + lane];
        }
    } else {
        ulong row_base = ulong(r) * ulong(p.in_dim);
        for (uint i = lane; i < p.in_dim; i += 32u) {
            acc += glm_q8_0_read_flat(lora_a_q8, row_base + ulong(i)) * xr[i];
        }
    }
    float s = simd_sum(acc);
    if (lane == 0u) {
        tmp[ulong(t) * p.rank + r] = s;
    }
}

// Direct flat-packed Q8_0 LoRA Stage 2: `y[t, o] += scale * dot(lora_b[o, 0..rank], tmp[t, 0..rank])`.
// Supports ANY `rank` (coalesced fast path for r=32/64, exact flat block indexing for r=24 etc.).
// Grid: [ceil(out_dim / 8), n_tok, 1], Threads: [256, 1, 1].
kernel void glm_q8_lora_b_add(
    device const float* tmp [[buffer(0)]],
    device const uchar* lora_b_q8 [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GlmQ8LoraDirectParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t = tgp.y;
    uint o = tgp.x * 8u + sgid;
    if (t >= p.n_tok || o >= p.out_dim) return;

    device const float* tr = tmp + ulong(t) * p.rank;
    float acc = 0.0f;
    if ((p.rank & 31u) == 0u) {
        uint n_blk = p.rank >> 5;
        device const uchar* brow = lora_b_q8 + ulong(o) * ulong(n_blk) * 34ul;
        for (uint b = 0u; b < n_blk; ++b) {
            device const uchar* blk = brow + ulong(b) * 34ul;
            half dh = as_type<half>(ushort(uint(blk[0]) | (uint(blk[1]) << 8)));
            char qv = char(blk[2u + lane]);
            acc += (float(dh) * float(qv)) * tr[b * 32u + lane];
        }
    } else {
        ulong row_base = ulong(o) * ulong(p.rank);
        for (uint r = lane; r < p.rank; r += 32u) {
            acc += glm_q8_0_read_flat(lora_b_q8, row_base + ulong(r)) * tr[r];
        }
    }
    float delta = simd_sum(acc) * p.scale;
    if (lane == 0u) {
        y[ulong(t) * p.y_stride + o] += delta;
    }
}

struct GlmV5AttnResParams {
    uint n_tok;
    uint d;
    uint stride;
    uint src_slot_stride; // elements per source slot (`max_tok * d`)
    uint m;               // number of sources in 1..=4
    float eps;
    float bias0;
    float bias1;
    float bias2;
    float bias3;
    uint _pad0;
    uint _pad1;
};

// Exact `CrossLoopAttnRes`:
//   alpha_j = softmax_j(dot(RMSNormFP32(v_j, norm_w, eps), query) + bias_j)
//   out[t, i] = sum_{j=0..m-1} alpha_j * v_j[t, i]
// Grid: [n_tok, 1, 1], Threads: [256, 1, 1].
kernel void glm_v5_attnres(
    device const float* sources [[buffer(0)]], // [m][src_slot_stride]
    device const half* query [[buffer(1)]],    // [d]
    device const half* norm_w [[buffer(2)]],   // [d]
    device float* out [[buffer(3)]],           // [n_tok][stride]
    constant GlmV5AttnResParams& p [[buffer(4)]],
    uint tok [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tok >= p.n_tok) return;
    uint m = min(max(p.m, 1u), 4u);
    device float* xo = out + ulong(tok) * p.stride;
    if (m == 1u) {
        device const float* v0 = sources + ulong(tok) * p.stride;
        for (uint i = tid; i < p.d; i += 256u) {
            xo[i] = v0[i];
        }
        return;
    }

    threadgroup float sg_red[8];
    threadgroup float inv_tg;
    threadgroup float scores[4];
    threadgroup float alpha[4];
    float biases[4] = { p.bias0, p.bias1, p.bias2, p.bias3 };

    for (uint j = 0u; j < m; ++j) {
        device const float* vj = sources + ulong(j) * ulong(p.src_slot_stride) + ulong(tok) * p.stride;
        float ss = 0.0f;
        for (uint i = tid; i < p.d; i += 256u) {
            float v = vj[i];
            ss += v * v;
        }
        float s_sg = simd_sum(ss);
        if (lane == 0u) sg_red[sgid] = s_sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3]
                      + sg_red[4] + sg_red[5] + sg_red[6] + sg_red[7];
            inv_tg = rsqrt(tot / float(p.d) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float inv = inv_tg;
        float dot = 0.0f;
        for (uint i = tid; i < p.d; i += 256u) {
            dot += (vj[i] * inv * float(norm_w[i])) * float(query[i]);
        }
        float d_sg = simd_sum(dot);
        if (lane == 0u) sg_red[sgid] = d_sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot_dot = sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3]
                          + sg_red[4] + sg_red[5] + sg_red[6] + sg_red[7];
            scores[j] = tot_dot + biases[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float smax = scores[0];
        for (uint j = 1u; j < m; ++j) smax = max(smax, scores[j]);
        float denom = 0.0f;
        for (uint j = 0u; j < m; ++j) {
            alpha[j] = exp(scores[j] - smax);
            denom += alpha[j];
        }
        float inv_d = 1.0f / denom;
        for (uint j = 0u; j < m; ++j) {
            alpha[j] *= inv_d;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < p.d; i += 256u) {
        float acc = 0.0f;
        for (uint j = 0u; j < m; ++j) {
            device const float* vj = sources + ulong(j) * ulong(p.src_slot_stride) + ulong(tok) * p.stride;
            acc += alpha[j] * vj[i];
        }
        xo[i] = acc;
    }
}

struct GlmV5BoundaryParams {
    uint n_tok;
    uint d;
    uint rank;   // <= 128
    uint stride;
    float eps;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// Exact `DiagGatedRank64Boundary`:
//   h_prev_n = RMSNormFP32(h_prev, norm_prev, eps)
//   h_pre_n  = RMSNormFP32(h_pre,  norm_pre,  eps)
//   z_r = sigmoid(g_z * h_prev_n + u_z * h_pre_n + b_z)
//   lr  = W_up(SiLU(W_down(h_prev_n)))
//   out = h_prev + z_r * (h_pre - h_prev) + gamma * lr
// Grid: [n_tok, 1, 1], Threads: [256, 1, 1].
kernel void glm_v5_boundary_diag_r64(
    device const float* h_prev [[buffer(0)]],
    device const float* h_pre [[buffer(1)]],
    device const half* norm_prev [[buffer(2)]],
    device const half* norm_pre [[buffer(3)]],
    device const half* g_z [[buffer(4)]],
    device const half* u_z [[buffer(5)]],
    device const half* b_z [[buffer(6)]],
    device const half* gamma [[buffer(7)]],
    device const half* w_down [[buffer(8)]], // [rank][d]
    device const half* w_up [[buffer(9)]],   // [d][rank]
    device float* h_out [[buffer(10)]],
    constant GlmV5BoundaryParams& p [[buffer(11)]],
    uint tok [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tok >= p.n_tok) return;
    device const float* xp = h_prev + ulong(tok) * p.stride;
    device const float* xpre = h_pre + ulong(tok) * p.stride;
    device float* xo = h_out + ulong(tok) * p.stride;

    threadgroup float sg_p[8];
    threadgroup float sg_pre[8];
    threadgroup float inv_prev_tg;
    threadgroup float inv_pre_tg;
    threadgroup float z_mid[128];

    float ssp = 0.0f;
    float sspre = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        float vp = xp[i];
        float vpre = xpre[i];
        ssp += vp * vp;
        sspre += vpre * vpre;
    }
    float sp_sg = simd_sum(ssp);
    float spre_sg = simd_sum(sspre);
    if (lane == 0u) {
        sg_p[sgid] = sp_sg;
        sg_pre[sgid] = spre_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tp = sg_p[0] + sg_p[1] + sg_p[2] + sg_p[3] + sg_p[4] + sg_p[5] + sg_p[6] + sg_p[7];
        float tpre = sg_pre[0] + sg_pre[1] + sg_pre[2] + sg_pre[3] + sg_pre[4] + sg_pre[5] + sg_pre[6] + sg_pre[7];
        inv_prev_tg = rsqrt(tp / float(p.d) + p.eps);
        inv_pre_tg = rsqrt(tpre / float(p.d) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_prev = inv_prev_tg;
    float inv_pre = inv_pre_tg;
    uint rank = min(p.rank, 128u);

    for (uint r0 = 0u; r0 < rank; r0 += 8u) {
        uint r = r0 + sgid;
        if (r < rank) {
            device const half* wd = w_down + ulong(r) * p.d;
            float acc = 0.0f;
            for (uint i = lane; i < p.d; i += 32u) {
                float hp_n = xp[i] * inv_prev * float(norm_prev[i]);
                acc += float(wd[i]) * hp_n;
            }
            float s = simd_sum(acc);
            if (lane == 0u) {
                z_mid[r] = s / (1.0f + exp(-s)); // SiLU(s)
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < p.d; i += 256u) {
        float hp_n = xp[i] * inv_prev * float(norm_prev[i]);
        float hpre_n = xpre[i] * inv_pre * float(norm_pre[i]);
        float gl = float(g_z[i]) * hp_n + float(u_z[i]) * hpre_n + float(b_z[i]);
        float z_r = 1.0f / (1.0f + exp(-gl));
        float lr = 0.0f;
        device const half* wu = w_up + ulong(i) * rank;
        for (uint r = 0u; r < rank; ++r) {
            lr += float(wu[r]) * z_mid[r];
        }
        xo[i] = xp[i] + z_r * (xpre[i] - xp[i]) + float(gamma[i]) * lr;
    }
}

struct GlmV5OuroGateParams {
    uint n_tok;
    uint d;
    uint stride;
    float eps;
};

// Exact `OuroSurvivalExitGate` (Gate0 or Gate1):
//   logit[t] = dot(RMSNormFP32(x[t], norm_w, eps), gate_w) + gate_b[0]
//   prob[t]  = sigmoid(logit[t])
// Grid: [n_tok, 1, 1], Threads: [256, 1, 1].
kernel void glm_v5_ouro_gate(
    device const float* x [[buffer(0)]],
    device const half* norm_w [[buffer(1)]],
    device const half* gate_w [[buffer(2)]],
    device const half* gate_b [[buffer(3)]],
    device float* out_logits [[buffer(4)]],
    device float* out_probs [[buffer(5)]],
    constant GlmV5OuroGateParams& p [[buffer(6)]],
    uint tok [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tok >= p.n_tok) return;
    device const float* xt = x + ulong(tok) * p.stride;
    threadgroup float sg_red[8];
    threadgroup float inv_tg;

    float ss = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        float v = xt[i];
        ss += v * v;
    }
    float s_sg = simd_sum(ss);
    if (lane == 0u) sg_red[sgid] = s_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3]
                  + sg_red[4] + sg_red[5] + sg_red[6] + sg_red[7];
        inv_tg = rsqrt(tot / float(p.d) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = inv_tg;
    float dot = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        dot += (xt[i] * inv * float(norm_w[i])) * float(gate_w[i]);
    }
    float d_sg = simd_sum(dot);
    if (lane == 0u) sg_red[sgid] = d_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot_dot = sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3]
                      + sg_red[4] + sg_red[5] + sg_red[6] + sg_red[7];
        float logit = tot_dot + float(gate_b[0]);
        out_logits[tok] = logit;
        out_probs[tok] = 1.0f / (1.0f + exp(-logit));
    }
}

struct GlmV5PrmParams {
    uint n_tok;
    uint d;
    uint mlp_hidden; // 0 = linear, >0 = MLP_hidden (<= 256)
    uint stride;
    float eps;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// Exact `TinyPRMValueHead`:
//   h_critic = RMSNormFP32(h_r2, coda_norm, eps) - RMSNormFP32(h_r1, coda_norm, eps)
//   logit = net(h_critic), prob = sigmoid(logit)
// Grid: [n_tok, 1, 1], Threads: [256, 1, 1].
kernel void glm_v5_prm_score(
    device const float* h_r2 [[buffer(0)]],
    device const float* h_r1 [[buffer(1)]],
    device const half* coda_norm [[buffer(2)]],
    device const half* w1 [[buffer(3)]], // [mlp_hidden or 1][d]
    device const half* b1 [[buffer(4)]], // [mlp_hidden or 1]
    device const half* w2 [[buffer(5)]], // [1][mlp_hidden] (unused when mlp_hidden == 0)
    device const half* b2 [[buffer(6)]], // [1] (unused when mlp_hidden == 0)
    device float* out_logits [[buffer(7)]],
    device float* out_probs [[buffer(8)]],
    constant GlmV5PrmParams& p [[buffer(9)]],
    uint tok [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tok >= p.n_tok) return;
    device const float* x2 = h_r2 + ulong(tok) * p.stride;
    device const float* x1 = h_r1 + ulong(tok) * p.stride;
    threadgroup float sg_2[8];
    threadgroup float sg_1[8];
    threadgroup float inv2_tg;
    threadgroup float inv1_tg;
    threadgroup float hid_tg[256];

    float ss2 = 0.0f;
    float ss1 = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        float v2 = x2[i];
        float v1 = x1[i];
        ss2 += v2 * v2;
        ss1 += v1 * v1;
    }
    float s2_sg = simd_sum(ss2);
    float s1_sg = simd_sum(ss1);
    if (lane == 0u) {
        sg_2[sgid] = s2_sg;
        sg_1[sgid] = s1_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float t2 = sg_2[0] + sg_2[1] + sg_2[2] + sg_2[3] + sg_2[4] + sg_2[5] + sg_2[6] + sg_2[7];
        float t1 = sg_1[0] + sg_1[1] + sg_1[2] + sg_1[3] + sg_1[4] + sg_1[5] + sg_1[6] + sg_1[7];
        inv2_tg = rsqrt(t2 / float(p.d) + p.eps);
        inv1_tg = rsqrt(t1 / float(p.d) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv2 = inv2_tg;
    float inv1 = inv1_tg;
    if (p.mlp_hidden == 0u) {
        float dot = 0.0f;
        for (uint i = tid; i < p.d; i += 256u) {
            float hc = (x2[i] * inv2 - x1[i] * inv1) * float(coda_norm[i]);
            dot += hc * float(w1[i]);
        }
        float d_sg = simd_sum(dot);
        if (lane == 0u) sg_2[sgid] = d_sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = sg_2[0] + sg_2[1] + sg_2[2] + sg_2[3] + sg_2[4] + sg_2[5] + sg_2[6] + sg_2[7];
            float logit = tot + float(b1[0]);
            out_logits[tok] = logit;
            out_probs[tok] = 1.0f / (1.0f + exp(-logit));
        }
        return;
    }

    uint mh = min(p.mlp_hidden, 256u);
    for (uint h0 = 0u; h0 < mh; h0 += 8u) {
        uint k = h0 + sgid;
        if (k < mh) {
            device const half* wk = w1 + ulong(k) * p.d;
            float acc = 0.0f;
            for (uint i = lane; i < p.d; i += 32u) {
                float hc = (x2[i] * inv2 - x1[i] * inv1) * float(coda_norm[i]);
                acc += hc * float(wk[i]);
            }
            float s = simd_sum(acc) + float(b1[k]);
            if (lane == 0u) {
                hid_tg[k] = s / (1.0f + exp(-s)); // SiLU
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float dot2 = 0.0f;
    for (uint k = tid; k < mh; k += 256u) {
        dot2 += hid_tg[k] * float(w2[k]);
    }
    float d2_sg = simd_sum(dot2);
    if (lane == 0u) sg_2[sgid] = d2_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = sg_2[0] + sg_2[1] + sg_2[2] + sg_2[3] + sg_2[4] + sg_2[5] + sg_2[6] + sg_2[7];
        float logit = tot + float(b2[0]);
        out_logits[tok] = logit;
        out_probs[tok] = 1.0f / (1.0f + exp(-logit));
    }
}

struct GlmV5MhcParams {
    uint n_tok;
    uint d;
    uint stride;
    float eps;
};

// Exact `TwoLaneBirkhoffMHC` in-place mix on `(lane0, lane1)`:
//   beta = sigmoid(dot(RMSNormFP32(lane0, norm_w, eps), beta_proj) + beta_bias[0])
//   new0 = (1 - beta) * lane0 + beta * lane1
//   new1 = beta * lane0 + (1 - beta) * lane1
// Grid: [n_tok, 1, 1], Threads: [256, 1, 1].
kernel void glm_v5_mhc_2lane(
    device float* lane0 [[buffer(0)]],
    device float* lane1 [[buffer(1)]],
    device const half* norm_w [[buffer(2)]],
    device const half* beta_proj [[buffer(3)]],
    device const half* beta_bias [[buffer(4)]],
    constant GlmV5MhcParams& p [[buffer(5)]],
    uint tok [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tok >= p.n_tok) return;
    device float* l0 = lane0 + ulong(tok) * p.stride;
    device float* l1 = lane1 + ulong(tok) * p.stride;
    threadgroup float sg_red[8];
    threadgroup float inv_tg;
    threadgroup float beta_tg;

    float ss = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        float v = l0[i];
        ss += v * v;
    }
    float s_sg = simd_sum(ss);
    if (lane == 0u) sg_red[sgid] = s_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3]
                  + sg_red[4] + sg_red[5] + sg_red[6] + sg_red[7];
        inv_tg = rsqrt(tot / float(p.d) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = inv_tg;
    float dot = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        dot += (l0[i] * inv * float(norm_w[i])) * float(beta_proj[i]);
    }
    float d_sg = simd_sum(dot);
    if (lane == 0u) sg_red[sgid] = d_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3]
                  + sg_red[4] + sg_red[5] + sg_red[6] + sg_red[7];
        beta_tg = 1.0f / (1.0f + exp(-(tot + float(beta_bias[0]))));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float b = beta_tg;
    float omb = 1.0f - b;
    for (uint i = tid; i < p.d; i += 256u) {
        float a0 = l0[i];
        float a1 = l1[i];
        l0[i] = omb * a0 + b * a1;
        l1[i] = b * a0 + omb * a1;
    }
}

struct GlmV5CopyParams {
    uint n_tok;
    uint d;
    uint src_stride;
    uint dst_stride;
    uint match_val;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// Fast compute-encoder row copy (`dst[t, 0..d] = src[t, 0..d]`).
// Grid: [n_tok, 1, 1], Threads: [256, 1, 1].
kernel void glm_v5_copy_rows(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant GlmV5CopyParams& p [[buffer(2)]],
    uint tok [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tok >= p.n_tok) return;
    device const float* sr = src + ulong(tok) * p.src_stride;
    device float* dr = dst + ulong(tok) * p.dst_stride;
    for (uint i = tid; i < p.d; i += 256u) {
        dr[i] = sr[i];
    }
}

// Per-token masked row copy: copies `src[t, 0..d]` -> `dst[t, 0..d]` iff `tok_mask[t] == p.match_val`.
// Grid: [n_tok, 1, 1], Threads: [256, 1, 1].
kernel void glm_v5_masked_copy_rows(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    device const uint* tok_mask [[buffer(2)]],
    constant GlmV5CopyParams& p [[buffer(3)]],
    uint tok [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tok >= p.n_tok || tok_mask[tok] != p.match_val) return;
    device const float* sr = src + ulong(tok) * p.src_stride;
    device float* dr = dst + ulong(tok) * p.dst_stride;
    for (uint i = tid; i < p.d; i += 256u) {
        dr[i] = sr[i];
    }
}

struct GlmKvExpressModeParams {
    uint n_tok;
    uint n_kv_heads;
    uint hd;
    uint rope_dim;
    uint k_stride;
    uint v_stride;
    uint kv_dim;
    uint kv_slot_stride;
    uint pos0;
    uint slot0;
    uint mode; // 0 = contiguous, 1 = batch, 2 = tree
    uint is_swa;
    uint rope_mode;
    float eps;
    uint kv_format; // 0 = FP16, 1 = Q8, 2 = Asym INT4
    uint n_sinks;
    uint shared_prefix_len;
    uint _pad0;
};

// Mode-aware Tier-0 KV-Express writer supporting contiguous (`mode=0`), batch (`mode=1`),
// and DFlash-2 tree (`mode=2`) across FP16, Q8, and Asym INT4 (+ FP16 sinks 0..3).
// Grid: [n_kv_heads, n_tok, 1], Threads: [32, 1, 1].
kernel void glm_kv_express_write_mode(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device const float* k_norm [[buffer(2)]],
    device const float* rope_freq [[buffer(3)]],
    device uchar* kv_k_raw [[buffer(4)]],
    device uchar* kv_v_raw [[buffer(5)]],
    device uchar* kv_ks_raw [[buffer(6)]],
    device uchar* kv_vs_raw [[buffer(7)]],
    device half* kv_sink_k [[buffer(8)]],
    device half* kv_sink_v [[buffer(9)]],
    device uchar* node_k_raw [[buffer(10)]],
    device uchar* node_v_raw [[buffer(11)]],
    device uchar* node_ks_raw [[buffer(12)]],
    device uchar* node_vs_raw [[buffer(13)]],
    device const uint* meta [[buffer(14)]],
    constant GlmKvExpressModeParams& p [[buffer(15)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_kv_heads || t >= p.n_tok) return;

    uint pos = p.pos0 + t;
    uint slot = p.slot0;
    if (p.mode == 1u) {
        slot = meta[t];
        pos = meta[64u + t];
    } else if (p.mode == 2u) {
        pos = p.pos0 + meta[t];
    }

    device const float* kr = k_in + ulong(t) * p.k_stride + h * p.hd;
    device const float* vr = v_in + ulong(t) * p.v_stride + h * p.hd;

    float ss = 0.0f;
    for (uint i = lane; i < p.hd; i += 32u) {
        float x = kr[i];
        ss += x * x;
    }
    float inv = rsqrt(simd_sum(ss) / float(p.hd) + p.eps);

    float kvals[8];
    float vvals[8];
    for (uint r = 0u; r < 8u; ++r) {
        uint i = lane + r * 32u;
        if (i < p.hd) {
            kvals[r] = kr[i] * inv * k_norm[i];
            vvals[r] = vr[i];
        }
    }
    threadgroup float rope_smem[GLM_MAX_HD];
    glm_apply_rope(kvals, rope_freq, rope_smem, p.rope_dim, pos, p.is_swa, p.rope_mode, lane);

    uint eff_slot = slot;
    uint eff_pos = pos;
    if (p.mode == 1u && p.shared_prefix_len > 0u && slot > 0u) {
        if (pos < p.shared_prefix_len) {
            eff_slot = 0u;
        } else {
            eff_pos = pos - p.shared_prefix_len;
        }
    }
    uint kv_cap = p.kv_slot_stride / p.kv_dim;
    uint kpos = glm_kv_pos(eff_pos, kv_cap, p.is_swa);

    if (p.kv_format == 0u) {
        device half* dst_k = (p.mode == 2u)
            ? ((device half*)node_k_raw + ulong(t) * p.kv_dim + h * p.hd)
            : ((device half*)kv_k_raw + ulong(eff_slot) * p.kv_slot_stride + ulong(kpos) * p.kv_dim + h * p.hd);
        device half* dst_v = (p.mode == 2u)
            ? ((device half*)node_v_raw + ulong(t) * p.kv_dim + h * p.hd)
            : ((device half*)kv_v_raw + ulong(eff_slot) * p.kv_slot_stride + ulong(kpos) * p.kv_dim + h * p.hd);
        for (uint r = 0u; r < 8u; ++r) {
            uint i = lane + r * 32u;
            if (i < p.hd) {
                dst_k[i] = half(kvals[r]);
                dst_v[i] = half(vvals[r]);
            }
        }
    } else if (p.kv_format == 1u) {
        float ka = 0.0f, va = 0.0f;
        for (uint r = 0u; r < 8u; ++r) {
            uint i = lane + r * 32u;
            if (i < p.hd) { ka = max(ka, fabs(kvals[r])); va = max(va, fabs(vvals[r])); }
        }
        half ks = half(max(simd_max(ka) / 127.0f, 1e-7f));
        half vs = half(max(simd_max(va) / 127.0f, 1e-7f));
        float ik = 1.0f / max(float(ks), 1e-7f);
        float iv = 1.0f / max(float(vs), 1e-7f);
        device char* dst_k;
        device char* dst_v;
        device half* dst_ks;
        device half* dst_vs;
        if (p.mode == 2u) {
            ulong off = ulong(t) * p.kv_dim + h * p.hd;
            ulong soff = ulong(t) * p.n_kv_heads + h;
            dst_k = (device char*)node_k_raw + off;
            dst_v = (device char*)node_v_raw + off;
            dst_ks = (device half*)node_ks_raw + soff;
            dst_vs = (device half*)node_vs_raw + soff;
        } else {
            ulong off = ulong(eff_slot) * p.kv_slot_stride + ulong(kpos) * p.kv_dim + h * p.hd;
            ulong soff = ulong(eff_slot) * (ulong(p.kv_slot_stride) / ulong(p.hd)) + ulong(kpos) * p.n_kv_heads + h;
            dst_k = (device char*)kv_k_raw + off;
            dst_v = (device char*)kv_v_raw + off;
            dst_ks = (device half*)kv_ks_raw + soff;
            dst_vs = (device half*)kv_vs_raw + soff;
        }
        if (lane == 0u) {
            dst_ks[0] = ks;
            dst_vs[0] = vs;
        }
        for (uint r = 0u; r < 8u; ++r) {
            uint i = lane + r * 32u;
            if (i < p.hd) {
                dst_k[i] = char(clamp(rint(kvals[r] * ik), -127.0f, 127.0f));
                dst_v[i] = char(clamp(rint(vvals[r] * iv), -127.0f, 127.0f));
            }
        }
    } else {
        if (p.mode != 2u && pos < p.n_sinks) {
            ulong sink_off = ulong(eff_slot) * ulong(p.n_sinks) * p.kv_dim + ulong(pos) * p.kv_dim + h * p.hd;
            for (uint r = 0u; r < 8u; ++r) {
                uint i = lane + r * 32u;
                if (i < p.hd) {
                    kv_sink_k[sink_off + i] = half(kvals[r]);
                    kv_sink_v[sink_off + i] = half(vvals[r]);
                }
            }
        }
        uint n_grp = p.hd >> 5;
        uint n_kv_groups = p.kv_dim >> 5;
        uint v_dim_bytes = p.kv_dim >> 1;
        uint v_hd_bytes = p.hd >> 1;
        device char* dst_k;
        device uchar* dst_v;
        device half* dst_ks;
        device half2* dst_vs;
        if (p.mode == 2u) {
            ulong koff = ulong(t) * p.kv_dim + ulong(h) * p.hd;
            ulong voff = ulong(t) * v_dim_bytes + ulong(h) * v_hd_bytes;
            ulong soff = ulong(t) * n_kv_groups + ulong(h) * n_grp;
            dst_k = (device char*)node_k_raw + koff;
            dst_v = node_v_raw + voff;
            dst_ks = (device half*)node_ks_raw + soff;
            dst_vs = (device half2*)node_vs_raw + soff;
        } else {
            ulong koff = ulong(eff_slot) * ulong(p.kv_slot_stride) + ulong(kpos) * p.kv_dim + ulong(h) * p.hd;
            ulong voff = ulong(eff_slot) * (ulong(p.kv_slot_stride) >> 1) + ulong(kpos) * v_dim_bytes + ulong(h) * v_hd_bytes;
            ulong soff = ulong(eff_slot) * (ulong(p.kv_slot_stride) >> 5) + ulong(kpos) * n_kv_groups + ulong(h) * n_grp;
            dst_k = (device char*)kv_k_raw + koff;
            dst_v = kv_v_raw + voff;
            dst_ks = (device half*)kv_ks_raw + soff;
            dst_vs = (device half2*)kv_vs_raw + soff;
        }
        for (uint g = 0u; g < n_grp; ++g) {
            uint i = g * 32u + lane;
            float kv = kvals[g];
            float vv = vvals[g];
            half ks = half(max(simd_max(fabs(kv)) / 127.0f, 1e-7f));
            float ik = 1.0f / max(float(ks), 1e-7f);
            dst_k[i] = char(clamp(rint(kv * ik), -127.0f, 127.0f));
            half vz = half(simd_min(vv));
            half vs = half(max((simd_max(vv) - float(vz)) / 15.0f, 1e-7f));
            float iv = 1.0f / max(float(vs), 1e-7f);
            uint vq = uint(clamp(rint((vv - float(vz)) * iv), 0.0f, 15.0f));
            uint vq_hi = simd_shuffle_down(vq, 1u);
            if ((lane & 1u) == 0u) {
                dst_v[g * 16u + (lane >> 1)] = uchar((vq & 0xFu) | ((vq_hi & 0xFu) << 4));
            }
            if (lane == 0u) {
                dst_ks[g] = ks;
                dst_vs[g] = half2(vs, vz);
            }
        }
    }
}

struct GlmV5CopyKvPassParams {
    uint n_tok;
    uint n_kv_heads;
    uint hd;
    uint kv_dim;
    uint kv_slot_stride;
    uint pos0;
    uint slot0;
    uint mode; // 0 = contiguous, 1 = batch, 2 = tree
    uint is_swa;
    uint kv_format; // 0 = FP16, 1 = Q8, 2 = Asym INT4
    uint n_sinks;
    uint shared_prefix_len;
};

// Copies newly written KV entries for `n_tok` tokens from one pass's KV buffers into another
// pass's KV buffers (propagating r=0/r=1 KV into unexecuted higher-pass KV buffers on T0/T1/T2
// or DynamicOuro early exit so later deeper-pass tokens never attend to uninitialized KV).
// Grid: [n_tok, 1, 1], Threads: [256, 1, 1].
kernel void glm_v5_copy_kv_pass(
    device const uchar* src_k [[buffer(0)]],
    device const uchar* src_v [[buffer(1)]],
    device const uchar* src_ks [[buffer(2)]],
    device const uchar* src_vs [[buffer(3)]],
    device const half* src_sink_k [[buffer(4)]],
    device const half* src_sink_v [[buffer(5)]],
    device uchar* dst_k [[buffer(6)]],
    device uchar* dst_v [[buffer(7)]],
    device uchar* dst_ks [[buffer(8)]],
    device uchar* dst_vs [[buffer(9)]],
    device half* dst_sink_k [[buffer(10)]],
    device half* dst_sink_v [[buffer(11)]],
    device const uint* meta [[buffer(12)]],
    constant GlmV5CopyKvPassParams& p [[buffer(13)]],
    uint tok [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tok >= p.n_tok) return;

    uint pos = p.pos0 + tok;
    uint slot = p.slot0;
    if (p.mode == 1u) {
        slot = meta[tok];
        pos = meta[64u + tok];
    }

    uint eff_slot = slot;
    uint eff_pos = pos;
    if (p.mode == 1u && p.shared_prefix_len > 0u && slot > 0u) {
        if (pos < p.shared_prefix_len) {
            eff_slot = 0u;
        } else {
            eff_pos = pos - p.shared_prefix_len;
        }
    }

    uint kv_cap = p.kv_slot_stride / p.kv_dim;
    uint kpos = glm_kv_pos(eff_pos, kv_cap, p.is_swa);

    if (p.kv_format == 0u) {
        uint row_bytes = p.kv_dim * 2u;
        ulong base_bytes = (p.mode == 2u)
            ? (ulong(tok) * row_bytes)
            : ((ulong(eff_slot) * p.kv_slot_stride + ulong(kpos) * p.kv_dim) * 2u);
        for (uint i = tid; i < row_bytes; i += 256u) {
            dst_k[base_bytes + i] = src_k[base_bytes + i];
            dst_v[base_bytes + i] = src_v[base_bytes + i];
        }
    } else if (p.kv_format == 1u) {
        uint row_bytes = p.kv_dim;
        ulong base_bytes = (p.mode == 2u)
            ? (ulong(tok) * row_bytes)
            : (ulong(eff_slot) * p.kv_slot_stride + ulong(kpos) * p.kv_dim);
        for (uint i = tid; i < row_bytes; i += 256u) {
            dst_k[base_bytes + i] = src_k[base_bytes + i];
            dst_v[base_bytes + i] = src_v[base_bytes + i];
        }
        uint scale_row_bytes = p.n_kv_heads * 2u;
        ulong scale_base_bytes = (p.mode == 2u)
            ? (ulong(tok) * scale_row_bytes)
            : ((ulong(eff_slot) * (ulong(p.kv_slot_stride) / ulong(p.hd)) + ulong(kpos) * p.n_kv_heads) * 2u);
        for (uint i = tid; i < scale_row_bytes; i += 256u) {
            dst_ks[scale_base_bytes + i] = src_ks[scale_base_bytes + i];
            dst_vs[scale_base_bytes + i] = src_vs[scale_base_bytes + i];
        }
    } else {
        // Hybrid K-Q8 / V-Q4 (per-32-dim group): K = kv_dim B, V = kv_dim/2 B, ks = half/32, vs = half2/32.
        uint k_row_bytes = p.kv_dim;
        uint v_row_bytes = p.kv_dim >> 1;
        ulong k_base = (p.mode == 2u)
            ? (ulong(tok) * k_row_bytes)
            : (ulong(eff_slot) * ulong(p.kv_slot_stride) + ulong(kpos) * k_row_bytes);
        ulong v_base = (p.mode == 2u)
            ? (ulong(tok) * v_row_bytes)
            : (ulong(eff_slot) * (ulong(p.kv_slot_stride) >> 1) + ulong(kpos) * v_row_bytes);
        for (uint i = tid; i < k_row_bytes; i += 256u) {
            dst_k[k_base + i] = src_k[k_base + i];
        }
        for (uint i = tid; i < v_row_bytes; i += 256u) {
            dst_v[v_base + i] = src_v[v_base + i];
        }
        uint n_kv_groups = p.kv_dim >> 5;
        ulong s_base_elems = (p.mode == 2u)
            ? (ulong(tok) * n_kv_groups)
            : (ulong(eff_slot) * (ulong(p.kv_slot_stride) >> 5) + ulong(kpos) * n_kv_groups);
        uint ks_row_bytes = n_kv_groups * 2u;
        uint vs_row_bytes = n_kv_groups * 4u;
        ulong ks_base = s_base_elems * 2ul;
        ulong vs_base = s_base_elems * 4ul;
        for (uint i = tid; i < ks_row_bytes; i += 256u) {
            dst_ks[ks_base + i] = src_ks[ks_base + i];
        }
        for (uint i = tid; i < vs_row_bytes; i += 256u) {
            dst_vs[vs_base + i] = src_vs[vs_base + i];
        }
    }

    if (p.kv_format == 2u && p.mode != 2u && pos < p.n_sinks) {
        ulong sink_off = ulong(eff_slot) * ulong(p.n_sinks) * ulong(p.kv_dim) + ulong(pos) * ulong(p.kv_dim);
        for (uint i = tid; i < p.kv_dim; i += 256u) {
            dst_sink_k[sink_off + i] = src_sink_k[sink_off + i];
            dst_sink_v[sink_off + i] = src_sink_v[sink_off + i];
        }
    }
}
