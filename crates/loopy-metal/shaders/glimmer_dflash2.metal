// Muse Glimmer DFlash-2 speculative drafter non-weight Metal kernels (`ShaderSuite::GlimmerDFlash2`).

#define DFL_MAX_TOPK 16u

struct DflConvParams {
    uint n_block;
    uint d;
    uint kernel_sz;
    uint groups;
    uint group_size;
    uint side;       // 0 = input conv, 1 = output conv
    uint add_res;    // 1 = out += res
    uint _pad0;
};

struct DflQkRopeParams {
    uint n_tok;
    uint n_heads;
    uint n_kv_heads;
    uint hd;
    uint rope_dim;
    uint pos0;
    uint kv_dim;
    uint inject_mode; // 1 = K-only norm+RoPE + write F16 ctx_k/ctx_v; 0 = in-place Q&K norm+RoPE
    float eps;
    uint ctx_cap;     // >0: ring-buffer wrap capacity for ctx_k/ctx_v
    uint _pad1;
    uint _pad2;
};

struct DflBlockAttnParams {
    uint n_ctx;
    uint n_block;
    uint n_heads;
    uint n_kv_heads;
    uint hd;
    uint kv_dim;
    uint sliding_window;
    uint is_swa;
    uint n_splits;
    float scale;
    uint ctx_cap;     // >0: ring-buffer wrap capacity for ctx_k/ctx_v
    uint _pad1;
};

struct DflTopkParams {
    uint n_slots;    // n_block - 1 (slots 1..n_block)
    uint vocab;
    uint top_k;
    uint n_tg;
    float logit_scale;
    float softcap;   // >0 only when !softcap_after_correction
    uint _pad0;
    uint _pad1;
};

struct DflSelectorParams {
    uint n_slots;    // n_block - 1
    uint top_k;
    uint rank;
    float softcap;   // >0 only when softcap_after_correction
};

// Dynamic grouped depthwise conv over [n_block][d].
// Grid: [ceil(d / 256), n_block, 1], TPG: [256, 1, 1].
kernel void dfl_conv_side(
    device const float* x [[buffer(0)]],
    device const float* dyn [[buffer(1)]],
    device const float* base [[buffer(2)]],
    device const float* res [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant DflConvParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= p.d || t >= p.n_block) return;

    uint g = c / p.group_size;
    uint n_taps = min(p.kernel_sz, t + 1u);
    uint dyn_stride = 2u * p.kernel_sz * p.groups;
    float acc = (p.add_res != 0u) ? res[ulong(t) * p.d + c] : 0.0f;

    for (uint tap = 0u; tap < n_taps; ++tap) {
        uint st = p.side * p.kernel_sz + tap;
        float coeff = dyn[ulong(t) * dyn_stride + st * p.groups + g] + base[ulong(st) * p.d + c];
        acc += coeff * x[ulong(t - tap) * p.d + c];
    }
    out[ulong(t) * p.d + c] = acc;
}

// Per-head Q/K RMSNorm + NeoX (rotate-half) RoPE.
// inject_mode == 1: Grid [n_kv_heads, n_tok, 1], TPG [32, 1, 1] -> writes F16 ctx_k/ctx_v.
// inject_mode == 0: Grid [n_heads + n_kv_heads, n_tok, 1], TPG [32, 1, 1] -> in-place F32 Q/K.
kernel void dfl_qk_norm_rope_neox(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* q_norm [[buffer(3)]],
    device const float* k_norm [[buffer(4)]],
    device const float* rope_freq [[buffer(5)]],
    device half* ctx_k [[buffer(6)]],
    device half* ctx_v [[buffer(7)]],
    constant DflQkRopeParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h_idx = tgid.x;
    uint t = tgid.y;
    if (t >= p.n_tok) return;

    bool is_q = (p.inject_mode == 0u) && (h_idx < p.n_heads);
    uint h = is_q ? h_idx : (p.inject_mode == 1u ? h_idx : (h_idx - p.n_heads));
    uint stride = is_q ? (p.n_heads * p.hd) : p.kv_dim;
    device float* vec = (is_q ? q : k) + ulong(t) * stride + h * p.hd;
    device const float* nw = is_q ? q_norm : k_norm;

    float ss = 0.0f;
    for (uint i = lane; i < p.hd; i += 32u) {
        float x = vec[i];
        ss += x * x;
    }
    float inv = rsqrt(simd_sum(ss) / float(p.hd) + p.eps);

    // Write normalized values to threadgroup memory for clean NeoX rotate-half indexing.
    threadgroup float buf[256];
    for (uint i = lane; i < p.hd; i += 32u) {
        buf[i] = vec[i] * inv * nw[i];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint half_rot = p.rope_dim >> 1;
    uint pos = p.pos0 + t;
    for (uint i = lane; i < half_rot; i += 32u) {
        float ang = float(pos) * rope_freq[i];
        float s = sin(ang);
        float c = cos(ang);
        float x0 = buf[i];
        float x1 = buf[i + half_rot];
        buf[i] = x0 * c - x1 * s;
        buf[i + half_rot] = x0 * s + x1 * c;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (p.inject_mode != 0u) {
        uint slot = (p.ctx_cap > 0u) ? (pos % p.ctx_cap) : pos;
        ulong dst = ulong(slot) * p.kv_dim + h * p.hd;
        device const float* vr = v + ulong(t) * p.kv_dim + h * p.hd;
        for (uint i = lane; i < p.hd; i += 32u) {
            ctx_k[dst + i] = half(buf[i]);
            ctx_v[dst + i] = half(vr[i]);
        }
    } else {
        for (uint i = lane; i < p.hd; i += 32u) {
            vec[i] = buf[i];
        }
    }
}

// Non-causal block attention split-K over [ctx_k/v (F16) || block_k/v (F32)].
// Grid: [n_heads, n_block, n_splits], TPG: [32, 1, 1].
kernel void dfl_block_attn_split(
    device const float* q [[buffer(0)]],
    device const half* ctx_k [[buffer(1)]],
    device const half* ctx_v [[buffer(2)]],
    device const float* blk_k [[buffer(3)]],
    device const float* blk_v [[buffer(4)]],
    device float* partials [[buffer(5)]],
    constant DflBlockAttnParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    uint sp = tgid.z;
    if (h >= p.n_heads || t >= p.n_block || sp >= p.n_splits) return;

    uint pos = p.n_ctx + t;
    uint first = (p.is_swa != 0u && p.sliding_window > 0u && pos >= p.sliding_window)
        ? min(pos + 1u - p.sliding_window, p.n_ctx) : 0u;
    uint n_c = p.n_ctx - first;
    uint total = n_c + p.n_block;

    uint chunk = (total + p.n_splits - 1u) / p.n_splits;
    uint k_beg = sp * chunk;
    uint k_end = min(k_beg + chunk, total);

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
    device const float* qv = q + ulong(t) * (p.n_heads * p.hd) + h * p.hd;
    float qreg[8];
    float acc[8];
    for (uint r = 0u; r < 8u; ++r) {
        uint i = lane + r * 32u;
        qreg[r] = (i < p.hd) ? qv[i] : 0.0f;
        acc[r] = 0.0f;
    }

    float m = -INFINITY;
    float l = 0.0f;

    for (uint ki = k_beg; ki < k_end; ++ki) {
        float dot = 0.0f;
        if (ki < n_c) {
            uint kpos = first + ki;
            uint slot = (p.ctx_cap > 0u) ? (kpos % p.ctx_cap) : kpos;
            ulong off = ulong(slot) * p.kv_dim + kvh * p.hd;
            device const half* kp = ctx_k + off;
            device const half* vp = ctx_v + off;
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
        } else {
            uint b = ki - n_c;
            if (p.is_swa != 0u && p.sliding_window > 0u && t >= b && (t - b) >= p.sliding_window) {
                continue;
            }
            ulong off = ulong(b) * p.kv_dim + kvh * p.hd;
            device const float* kp = blk_k + off;
            device const float* vp = blk_v + off;
            for (uint r = 0u; r < 8u; ++r) {
                uint i = lane + r * 32u;
                if (i < p.hd) dot += qreg[r] * kp[i];
            }
            float score = simd_sum(dot) * p.scale;
            float m_new = max(m, score);
            float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
            float w = exp(score - m_new);
            l = l * alpha + w;
            m = m_new;
            for (uint r = 0u; r < 8u; ++r) {
                uint i = lane + r * 32u;
                if (i < p.hd) acc[r] = acc[r] * alpha + w * vp[i];
            }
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

inline uint dfl_mma_fm(uint l) { return ((l >> 2) & 4u) + ((l >> 1) & 3u); }

// GQA-2 / GQA-4 x n_block (<= 16) FlashAttention-2 with simdgroup_half8x8 MMA for DFlash-2 (`hd == 128`).
// 1 TG (128 threads = 4 simdgroups) owns 1 KV head x 32 queries (shares every 32x128 K/V tile -> 32x less KV BW):
// - gqa == 2: sgid & 1 = GQA head, sgid >> 1 = 8-tok chunk (covers up to 16 block tokens in 1 TG)
// - gqa == 4: sgid = GQA head (0..3), tgid.y = 8-tok chunk (covers 8 block tokens per TG, all 4 GQA heads)
// Grid: [n_kv_heads, (gqa == 4 ? ceil(n_block / 8) : 1), n_splits], TPG: [128, 1, 1].
kernel void dfl_block_attn_flash(
    device const float* q [[buffer(0)]],
    device const half* ctx_k [[buffer(1)]],
    device const half* ctx_v [[buffer(2)]],
    device const float* blk_k [[buffer(3)]],
    device const float* blk_v [[buffer(4)]],
    device float* partials [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant DflBlockAttnParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint kvh = tgid.x;
    const uint sp = tgid.z;
    if (kvh >= p.n_kv_heads || sp >= p.n_splits) return;

    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint h = (gqa == 4u) ? (kvh * 4u + sgid) : (kvh * 2u + (sgid & 1u));
    const uint t0 = (gqa == 4u) ? (tgid.y * 8u) : ((sgid >> 1) * 8u);
    const uint nt = (t0 < p.n_block) ? min(8u, p.n_block - t0) : 0u;
    const bool active = (nt > 0u);

    const uint tg_first = (p.is_swa != 0u && p.sliding_window > 0u && p.n_ctx >= p.sliding_window)
        ? min(p.n_ctx + 1u - p.sliding_window, p.n_ctx) : 0u;
    const uint n_c = p.n_ctx - tg_first;
    const uint total = n_c + p.n_block;

    const uint n_blocks_all = (total + 31u) >> 5;
    const uint b_per_sp = (n_blocks_all + p.n_splits - 1u) / p.n_splits;
    const uint k_beg = sp * b_per_sp * 32u;
    const uint k_end = min((sp + 1u) * b_per_sp * 32u, total);

    if (k_beg >= k_end) {
        if (active && p.n_splits > 1u) {
            ulong part_stride = 130ul;
            for (uint lt = 0u; lt < nt; ++lt) {
                device float* pout = partials + ((ulong(t0 + lt) * p.n_heads + h) * p.n_splits + sp) * part_stride;
                if (lane == 0u) {
                    pout[128u] = -INFINITY;
                    pout[129u] = 0.0f;
                }
            }
        }
        return;
    }

    // 12.5 KB TG memory: padded 32x136 half K/V tile (breaks 8-way TG bank conflicts) + 4 KB S/P scratch.
    const uint KV_LD = 136u;
    threadgroup half kv_tile[32u * KV_LD];
    threadgroup float s_buf[4u * 8u * 32u];
    threadgroup float alpha_buf[4u * 8u];

    // Load Q (8 tokens x 128 dims) pre-scaled by p.scale * log2(e) into simdgroup_half8x8 Q[16].
    const float q_scale = p.scale * 1.4426950408889634f;
    simdgroup_half8x8 Q[16];
    {
        threadgroup half* qdst = kv_tile + sgid * 1024u;
        if (active) {
            for (uint lt = 0u; lt < 8u; ++lt) {
                if (lt < nt) {
                    device const float* qsrc = q + ulong(t0 + lt) * (p.n_heads * 128u) + ulong(h) * 128u;
                    float4 v = *(device const float4*)(qsrc + lane * 4u) * q_scale;
                    *(threadgroup half4*)(qdst + lt * 128u + lane * 4u) = half4(v);
                } else {
                    *(threadgroup half4*)(qdst + lt * 128u + lane * 4u) = half4(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            _Pragma("clang loop unroll(full)") for (uint di = 0u; di < 16u; ++di) {
                simdgroup_load(Q[di], qdst + di * 8u, 128u);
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
    _Pragma("clang loop unroll(full)") for (uint lt = 0u; lt < 8u; ++lt) {
        m_row[lt] = -INFINITY;
        l_row[lt] = 0.0f;
    }

    const uint fm = dfl_mma_fm(lane);
    threadgroup float* sg_s = s_buf + sgid * 256u;
    threadgroup half* sg_p = (threadgroup half*)sg_s;
    threadgroup float* sg_alpha = alpha_buf + sgid * 8u;

    for (uint k0 = k_beg; k0 < k_end; k0 += 32u) {
        // 1. Cooperatively load 32 x 128 half K tile into padded kv_tile.
        _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 8u; ++r) {
            uint idx = tid + r * 128u;
            uint kr = idx >> 5;
            uint kc = (idx & 31u) * 4u;
            uint ki = k0 + kr;
            half4 kv = half4(0.0h);
            if (ki < k_end) {
                if (ki < n_c) {
                    uint kpos = tg_first + ki;
                    uint slot = (p.ctx_cap > 0u) ? (kpos % p.ctx_cap) : kpos;
                    kv = *(device const half4*)(ctx_k + ulong(slot) * p.kv_dim + ulong(kvh) * 128u + kc);
                } else {
                    uint b = ki - n_c;
                    kv = half4(*(device const float4*)(blk_k + ulong(b) * p.kv_dim + ulong(kvh) * 128u + kc));
                }
            }
            *(threadgroup half4*)(kv_tile + kr * KV_LD + kc) = kv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. S[8x32] = Q[8x128] @ K^T[128x32] + online exp2 softmax + conditional O rescale.
        if (active) {
            simdgroup_float8x8 S[4];
            _Pragma("clang loop unroll(full)") for (uint kj = 0u; kj < 4u; ++kj) S[kj] = simdgroup_float8x8(0.0f);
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

            uint ki = k0 + lane;
            half w_reg[8];
            _Pragma("clang loop unroll(full)") for (uint lt = 0u; lt < 8u; ++lt) {
                if (lt < nt) {
                    uint t = t0 + lt;
                    uint pos = p.n_ctx + t;
                    uint first_t = (p.is_swa != 0u && p.sliding_window > 0u && pos >= p.sliding_window)
                        ? min(pos + 1u - p.sliding_window, p.n_ctx) : 0u;
                    bool valid_k = (ki < k_end);
                    if (valid_k) {
                        if (ki < n_c) {
                            valid_k = (tg_first + ki) >= first_t;
                        } else {
                            uint b = ki - n_c;
                            if (p.is_swa != 0u && p.sliding_window > 0u && t >= b && (t - b) >= p.sliding_window) {
                                valid_k = false;
                            }
                        }
                    }
                    float sc = valid_k ? sg_s[lt * 32u + lane] : -INFINITY;
                    float rmax = simd_max(sc);
                    if (rmax == -INFINITY) {
                        if (lane == 0u) sg_alpha[lt] = 1.0f;
                        w_reg[lt] = 0.0h;
                    } else {
                        float m_old = m_row[lt];
                        float m_new = max(m_old, rmax);
                        float alpha = (m_old == -INFINITY) ? 0.0f : exp2(m_old - m_new);
                        float w = valid_k ? exp2(sc - m_new) : 0.0f;
                        float rsum = simd_sum(w);
                        l_row[lt] = l_row[lt] * alpha + rsum;
                        m_row[lt] = m_new;
                        if (lane == 0u) sg_alpha[lt] = alpha;
                        w_reg[lt] = half(w);
                    }
                } else {
                    if (lane == 0u) sg_alpha[lt] = 1.0f;
                    w_reg[lt] = 0.0h;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            _Pragma("clang loop unroll(full)") for (uint lt = 0u; lt < 8u; ++lt) {
                sg_p[lt * 32u + lane] = w_reg[lt];
            }
            float a = sg_alpha[fm];
            if (!simd_all(a == 1.0f)) {
                _Pragma("clang loop unroll(full)") for (uint di = 0u; di < 16u; ++di) {
                    O[di].thread_elements()[0] *= a;
                    O[di].thread_elements()[1] *= a;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Cooperatively load 32 x 128 half V tile into padded kv_tile.
        _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 8u; ++r) {
            uint idx = tid + r * 128u;
            uint kr = idx >> 5;
            uint kc = (idx & 31u) * 4u;
            uint ki = k0 + kr;
            half4 vv = half4(0.0h);
            if (ki < k_end) {
                if (ki < n_c) {
                    uint kpos = tg_first + ki;
                    uint slot = (p.ctx_cap > 0u) ? (kpos % p.ctx_cap) : kpos;
                    vv = *(device const half4*)(ctx_v + ulong(slot) * p.kv_dim + ulong(kvh) * 128u + kc);
                } else {
                    uint b = ki - n_c;
                    vv = half4(*(device const float4*)(blk_v + ulong(b) * p.kv_dim + ulong(kvh) * 128u + kc));
                }
            }
            *(threadgroup half4*)(kv_tile + kr * KV_LD + kc) = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. O[8x128] += P[8x32] @ V[32x128].
        if (active) {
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

    if (!active) return;
    if (p.n_splits == 1u) {
        for (uint ch = 0u; ch < 4u; ++ch) {
            _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
                simdgroup_store(O[ch * 4u + j], sg_s + j * 8u, 32u);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint col = ch * 32u + lane;
            for (uint lt = 0u; lt < nt; ++lt) {
                float inv_l = (l_row[lt] > 0.0f) ? (1.0f / l_row[lt]) : 0.0f;
                out[ulong(t0 + lt) * (p.n_heads * 128u) + ulong(h) * 128u + col] = sg_s[lt * 32u + lane] * inv_l;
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
            for (uint lt = 0u; lt < nt; ++lt) {
                device float* pout = partials + ((ulong(t0 + lt) * p.n_heads + h) * p.n_splits + sp) * part_stride;
                pout[col] = sg_s[lt * 32u + lane];
                if (ch == 0u && lane == 0u) {
                    pout[128u] = m_row[lt] * 0.6931471805599453f;
                    pout[129u] = l_row[lt];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Merge DFlash-2 block attention partials (no output gate).
// Grid: [n_heads, n_block, 1], TPG: [32, 1, 1].
kernel void dfl_block_attn_merge(
    device const float* partials [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant DflBlockAttnParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.n_block) return;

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
    device float* yr = out + ulong(t) * (p.n_heads * p.hd) + h * p.hd;
    for (uint r = 0u; r < 8u; ++r) {
        uint i = lane + r * 32u;
        if (i < p.hd) yr[i] = acc[r] * inv_l;
    }
}

// Helper: insert (v, i) into descending top-K array of size k (<= 16).
inline void dfl_insert_topk(thread float* vals, thread uint* idxs, uint k, float v, uint idx) {
    if (v < vals[k - 1u] || (v == vals[k - 1u] && idx >= idxs[k - 1u])) return;
    uint pos = k - 1u;
    while (pos > 0u && (v > vals[pos - 1u] || (v == vals[pos - 1u] && idx < idxs[pos - 1u]))) {
        vals[pos] = vals[pos - 1u];
        idxs[pos] = idxs[pos - 1u];
        pos--;
    }
    vals[pos] = v;
    idxs[pos] = idx;
}

// Exact GPU Top-K Stage 1: each TG scans a slice of vocab for one slot, emits top_k candidates.
// Grid: [n_tg, n_slots, 1], TPG: [128, 1, 1].
kernel void dfl_topk_s1(
    device const float* logits [[buffer(0)]],
    device uint* part_tok [[buffer(1)]],
    device float* part_val [[buffer(2)]],
    constant DflTopkParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint2 tpg [[threads_per_threadgroup]]
) {
    uint tg = tgid.x;
    uint slot = tgid.y;
    uint nthr = tpg.x;
    if (tg >= p.n_tg || slot >= p.n_slots) return;

    uint k = p.top_k;
    device const float* row = logits + ulong(slot) * p.vocab;
    uint chunk = (p.vocab + p.n_tg - 1u) / p.n_tg;
    uint beg = tg * chunk;
    uint end = min(beg + chunk, p.vocab);

    float lv[DFL_MAX_TOPK];
    uint li[DFL_MAX_TOPK];
    for (uint j = 0u; j < k; ++j) {
        lv[j] = -INFINITY;
        li[j] = 0xFFFFFFFFu;
    }
    for (uint i = beg + lid; i < end; i += nthr) {
        float v = row[i];
        if (p.logit_scale != 0.0f) v *= p.logit_scale;
        if (p.softcap > 0.0f) v = p.softcap * tanh(v / p.softcap);
        dfl_insert_topk(lv, li, k, v, i);
    }

    // Reduce across 128 threads via threadgroup staging (128 * 16 * 8B = 16 KB).
    threadgroup float sm_v[128 * DFL_MAX_TOPK];
    threadgroup uint sm_i[128 * DFL_MAX_TOPK];
    for (uint j = 0u; j < k; ++j) {
        sm_v[lid * DFL_MAX_TOPK + j] = lv[j];
        sm_i[lid * DFL_MAX_TOPK + j] = li[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = nthr >> 1; stride > 0u; stride >>= 1) {
        if (lid < stride) {
            uint other = (lid + stride) * DFL_MAX_TOPK;
            for (uint j = 0u; j < k; ++j) {
                float ov = sm_v[other + j];
                uint oi = sm_i[other + j];
                if (oi != 0xFFFFFFFFu) dfl_insert_topk(lv, li, k, ov, oi);
            }
            for (uint j = 0u; j < k; ++j) {
                sm_v[lid * DFL_MAX_TOPK + j] = lv[j];
                sm_i[lid * DFL_MAX_TOPK + j] = li[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lid < k) {
        ulong dst = (ulong(slot) * p.n_tg + tg) * k + lid;
        part_tok[dst] = sm_i[lid];
        part_val[dst] = sm_v[lid];
    }
}

// Exact GPU Top-K Stage 2: merge n_tg * top_k partials -> cand[slot][top_k], unary[slot][top_k].
// Grid: [n_slots, 1, 1], TPG: [128, 1, 1].
kernel void dfl_topk_s2(
    device const uint* part_tok [[buffer(0)]],
    device const float* part_val [[buffer(1)]],
    device uint* out_cand [[buffer(2)]],
    device float* out_unary [[buffer(3)]],
    constant DflTopkParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint nthr [[threads_per_threadgroup]]
) {
    uint slot = tgid;
    if (slot >= p.n_slots) return;
    uint k = p.top_k;
    uint total = p.n_tg * k;
    ulong base = ulong(slot) * total;

    float lv[DFL_MAX_TOPK];
    uint li[DFL_MAX_TOPK];
    for (uint j = 0u; j < k; ++j) {
        lv[j] = -INFINITY;
        li[j] = 0xFFFFFFFFu;
    }
    for (uint i = lid; i < total; i += nthr) {
        uint tok = part_tok[base + i];
        if (tok != 0xFFFFFFFFu) {
            dfl_insert_topk(lv, li, k, part_val[base + i], tok);
        }
    }

    threadgroup float sm_v[128 * DFL_MAX_TOPK];
    threadgroup uint sm_i[128 * DFL_MAX_TOPK];
    for (uint j = 0u; j < k; ++j) {
        sm_v[lid * DFL_MAX_TOPK + j] = lv[j];
        sm_i[lid * DFL_MAX_TOPK + j] = li[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = nthr >> 1; stride > 0u; stride >>= 1) {
        if (lid < stride) {
            uint other = (lid + stride) * DFL_MAX_TOPK;
            for (uint j = 0u; j < k; ++j) {
                float ov = sm_v[other + j];
                uint oi = sm_i[other + j];
                if (oi != 0xFFFFFFFFu) dfl_insert_topk(lv, li, k, ov, oi);
            }
            for (uint j = 0u; j < k; ++j) {
                sm_v[lid * DFL_MAX_TOPK + j] = lv[j];
                sm_i[lid * DFL_MAX_TOPK + j] = li[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lid < k) {
        ulong dst = ulong(slot) * k + lid;
        out_cand[dst] = sm_i[lid];
        out_unary[dst] = sm_v[lid];
    }
}

// Compute pairwise selector scores[slot][ci + top_k * j] from pre-dequantized prev/succ rows.
// prev_rows layout: slot 0 uses row 0 (anchor), slot s > 0 uses rows [1 + (s-1)*k .. 1 + s*k).
// succ_rows layout: slot s uses rows [s*k .. (s+1)*k).
// Grid: [top_k, top_k, n_slots], TPG: [32, 1, 1].
kernel void dfl_selector_scores(
    device const float* gate [[buffer(0)]],       // [n_slots][rank]
    device const float* unary [[buffer(1)]],      // [n_slots][top_k]
    device const float* prev_rows [[buffer(2)]],  // [1 + (n_slots - 1) * top_k][rank]
    device const float* succ_rows [[buffer(3)]],  // [n_slots * top_k][rank]
    device float* scores [[buffer(4)]],           // [n_slots][top_k * top_k]
    constant DflSelectorParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint ci = tgid.x;
    uint j = tgid.y;
    uint slot = tgid.z;
    if (ci >= p.top_k || j >= p.top_k || slot >= p.n_slots) return;

    uint prev_row_idx = (slot == 0u) ? 0u : (1u + (slot - 1u) * p.top_k + j);
    uint succ_row_idx = slot * p.top_k + ci;
    device const float* gr = gate + ulong(slot) * p.rank;
    device const float* pr = prev_rows + ulong(prev_row_idx) * p.rank;
    device const float* sr = succ_rows + ulong(succ_row_idx) * p.rank;

    float dot = 0.0f;
    for (uint r = lane; r < p.rank; r += 32u) {
        dot += sr[r] * (gr[r] * pr[r]);
    }
    float total = simd_sum(dot);
    if (lane == 0u) {
        float s = unary[ulong(slot) * p.top_k + ci] + total;
        if (p.softcap > 0.0f) {
            s = p.softcap * tanh(s / p.softcap);
        }
        scores[ulong(slot) * p.top_k * p.top_k + ci + p.top_k * j] = s;
    }
}

// ===========================================================================
// DFlash-2 per-head symmetric INT8 (Q8) context KV cache kernels
// ===========================================================================
// Layout (for ctx_k/ctx_v; block_k/block_v remain FP32):
//   ctx_k / ctx_v:   char [ctx_cap][n_kv_heads][hd] (1 byte/elem)
//   ctx_ks / ctx_vs: half [ctx_cap][n_kv_heads]     (1 scale/head/pos)

kernel void dfl_qk_norm_rope_neox_q8(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* q_norm [[buffer(3)]],
    device const float* k_norm [[buffer(4)]],
    device const float* rope_freq [[buffer(5)]],
    device char* ctx_k [[buffer(6)]],
    device char* ctx_v [[buffer(7)]],
    device half* ctx_ks [[buffer(8)]],
    device half* ctx_vs [[buffer(9)]],
    constant DflQkRopeParams& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h_idx = tgid.x;
    uint t = tgid.y;
    if (t >= p.n_tok) return;

    bool is_q = (p.inject_mode == 0u) && (h_idx < p.n_heads);
    uint h = is_q ? h_idx : (p.inject_mode == 1u ? h_idx : (h_idx - p.n_heads));
    uint stride = is_q ? (p.n_heads * p.hd) : p.kv_dim;
    device float* vec = (is_q ? q : k) + ulong(t) * stride + h * p.hd;
    device const float* nw = is_q ? q_norm : k_norm;

    float ss = 0.0f;
    for (uint i = lane; i < p.hd; i += 32u) {
        float x = vec[i];
        ss += x * x;
    }
    float inv = rsqrt(simd_sum(ss) / float(p.hd) + p.eps);

    threadgroup float buf[256];
    for (uint i = lane; i < p.hd; i += 32u) {
        buf[i] = vec[i] * inv * nw[i];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint half_rot = p.rope_dim >> 1;
    uint pos = p.pos0 + t;
    for (uint i = lane; i < half_rot; i += 32u) {
        float ang = float(pos) * rope_freq[i];
        float s = sin(ang);
        float c = cos(ang);
        float x0 = buf[i];
        float x1 = buf[i + half_rot];
        buf[i] = x0 * c - x1 * s;
        buf[i + half_rot] = x0 * s + x1 * c;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (p.inject_mode != 0u) {
        uint slot = (p.ctx_cap > 0u) ? (pos % p.ctx_cap) : pos;
        ulong dst = ulong(slot) * p.kv_dim + h * p.hd;
        ulong sdst = ulong(slot) * p.n_kv_heads + h;
        device const float* vr = v + ulong(t) * p.kv_dim + h * p.hd;
        float vvals[8];
        float k_amax = 0.0f;
        float v_amax = 0.0f;
        for (uint r = 0u; r < 8u; ++r) {
            uint i = lane + r * 32u;
            if (i < p.hd) {
                k_amax = max(k_amax, fabs(buf[i]));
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
        if (lane == 0u) {
            ctx_ks[sdst] = ks_h;
            ctx_vs[sdst] = vs_h;
        }
        for (uint r = 0u; r < 8u; ++r) {
            uint i = lane + r * 32u;
            if (i < p.hd) {
                ctx_k[dst + i] = char(clamp(rint(buf[i] * inv_ks), -127.0f, 127.0f));
                ctx_v[dst + i] = char(clamp(rint(vvals[r] * inv_vs), -127.0f, 127.0f));
            }
        }
    } else {
        for (uint i = lane; i < p.hd; i += 32u) {
            vec[i] = buf[i];
        }
    }
}

// Non-causal block attention split-K over [ctx_k/v (INT8 + F16 scale) || block_k/v (F32)].
// Grid: [n_heads, n_block, n_splits], TPG: [32, 1, 1].
kernel void dfl_block_attn_split_q8(
    device const float* q [[buffer(0)]],
    device const char* ctx_k [[buffer(1)]],
    device const char* ctx_v [[buffer(2)]],
    device const half* ctx_ks [[buffer(3)]],
    device const half* ctx_vs [[buffer(4)]],
    device const float* blk_k [[buffer(5)]],
    device const float* blk_v [[buffer(6)]],
    device float* partials [[buffer(7)]],
    constant DflBlockAttnParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    uint sp = tgid.z;
    if (h >= p.n_heads || t >= p.n_block || sp >= p.n_splits) return;

    uint pos = p.n_ctx + t;
    uint first = (p.is_swa != 0u && p.sliding_window > 0u && pos >= p.sliding_window)
        ? min(pos + 1u - p.sliding_window, p.n_ctx) : 0u;
    uint n_c = p.n_ctx - first;
    uint total = n_c + p.n_block;

    uint chunk = (total + p.n_splits - 1u) / p.n_splits;
    uint k_beg = sp * chunk;
    uint k_end = min(k_beg + chunk, total);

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
    device const float* qv = q + ulong(t) * (p.n_heads * p.hd) + h * p.hd;
    float qreg[8];
    float acc[8];
    for (uint r = 0u; r < 8u; ++r) {
        uint i = lane + r * 32u;
        qreg[r] = (i < p.hd) ? qv[i] : 0.0f;
        acc[r] = 0.0f;
    }

    float m = -INFINITY;
    float l = 0.0f;

    for (uint ki = k_beg; ki < k_end; ++ki) {
        float dot = 0.0f;
        if (ki < n_c) {
            uint kpos = first + ki;
            uint slot = (p.ctx_cap > 0u) ? (kpos % p.ctx_cap) : kpos;
            ulong off = ulong(slot) * p.kv_dim + kvh * p.hd;
            ulong soff = ulong(slot) * p.n_kv_heads + kvh;
            device const char* kp = ctx_k + off;
            device const char* vp = ctx_v + off;
            float ks = float(ctx_ks[soff]);
            float vs = float(ctx_vs[soff]);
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
        } else {
            uint b = ki - n_c;
            if (p.is_swa != 0u && p.sliding_window > 0u && t >= b && (t - b) >= p.sliding_window) {
                continue;
            }
            ulong off = ulong(b) * p.kv_dim + kvh * p.hd;
            device const float* kp = blk_k + off;
            device const float* vp = blk_v + off;
            for (uint r = 0u; r < 8u; ++r) {
                uint i = lane + r * 32u;
                if (i < p.hd) dot += qreg[r] * kp[i];
            }
            float score = simd_sum(dot) * p.scale;
            float m_new = max(m, score);
            float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
            float w = exp(score - m_new);
            l = l * alpha + w;
            m = m_new;
            for (uint r = 0u; r < 8u; ++r) {
                uint i = lane + r * 32u;
                if (i < p.hd) acc[r] = acc[r] * alpha + w * vp[i];
            }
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

// GQA-2 / GQA-4 x n_block (<= 16) FlashAttention-2 with INT8 ctx_k/v dequantized on-the-fly.
// Grid: [n_kv_heads, (gqa == 4 ? ceil(n_block / 8) : 1), n_splits], TPG: [128, 1, 1].
kernel void dfl_block_attn_flash_q8(
    device const float* q [[buffer(0)]],
    device const char* ctx_k [[buffer(1)]],
    device const char* ctx_v [[buffer(2)]],
    device const half* ctx_ks [[buffer(3)]],
    device const half* ctx_vs [[buffer(4)]],
    device const float* blk_k [[buffer(5)]],
    device const float* blk_v [[buffer(6)]],
    device float* partials [[buffer(7)]],
    device float* out [[buffer(8)]],
    constant DflBlockAttnParams& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint kvh = tgid.x;
    const uint sp = tgid.z;
    if (kvh >= p.n_kv_heads || sp >= p.n_splits) return;

    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint h = (gqa == 4u) ? (kvh * 4u + sgid) : (kvh * 2u + (sgid & 1u));
    const uint t0 = (gqa == 4u) ? (tgid.y * 8u) : ((sgid >> 1) * 8u);
    const uint nt = (t0 < p.n_block) ? min(8u, p.n_block - t0) : 0u;
    const bool active = (nt > 0u);

    const uint tg_first = (p.is_swa != 0u && p.sliding_window > 0u && p.n_ctx >= p.sliding_window)
        ? min(p.n_ctx + 1u - p.sliding_window, p.n_ctx) : 0u;
    const uint n_c = p.n_ctx - tg_first;
    const uint total = n_c + p.n_block;

    const uint n_blocks_all = (total + 31u) >> 5;
    const uint b_per_sp = (n_blocks_all + p.n_splits - 1u) / p.n_splits;
    const uint k_beg = sp * b_per_sp * 32u;
    const uint k_end = min((sp + 1u) * b_per_sp * 32u, total);

    if (k_beg >= k_end) {
        if (active && p.n_splits > 1u) {
            ulong part_stride = 130ul;
            for (uint lt = 0u; lt < nt; ++lt) {
                device float* pout = partials + ((ulong(t0 + lt) * p.n_heads + h) * p.n_splits + sp) * part_stride;
                if (lane == 0u) {
                    pout[128u] = -INFINITY;
                    pout[129u] = 0.0f;
                }
            }
        }
        return;
    }

    const uint KV_LD = 136u;
    threadgroup half kv_tile[32u * KV_LD];
    threadgroup float s_buf[4u * 8u * 32u];
    threadgroup float alpha_buf[4u * 8u];

    const float q_scale = p.scale * 1.4426950408889634f;
    simdgroup_half8x8 Q[16];
    {
        threadgroup half* qdst = kv_tile + sgid * 1024u;
        if (active) {
            for (uint lt = 0u; lt < 8u; ++lt) {
                if (lt < nt) {
                    device const float* qsrc = q + ulong(t0 + lt) * (p.n_heads * 128u) + ulong(h) * 128u;
                    float4 v = *(device const float4*)(qsrc + lane * 4u) * q_scale;
                    *(threadgroup half4*)(qdst + lt * 128u + lane * 4u) = half4(v);
                } else {
                    *(threadgroup half4*)(qdst + lt * 128u + lane * 4u) = half4(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            _Pragma("clang loop unroll(full)") for (uint di = 0u; di < 16u; ++di) {
                simdgroup_load(Q[di], qdst + di * 8u, 128u);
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
    _Pragma("clang loop unroll(full)") for (uint lt = 0u; lt < 8u; ++lt) {
        m_row[lt] = -INFINITY;
        l_row[lt] = 0.0f;
    }

    const uint fm = dfl_mma_fm(lane);
    threadgroup float* sg_s = s_buf + sgid * 256u;
    threadgroup half* sg_p = (threadgroup half*)sg_s;
    threadgroup float* sg_alpha = alpha_buf + sgid * 8u;

    for (uint k0 = k_beg; k0 < k_end; k0 += 32u) {
        // 1. Dequantize 32 x 128 INT8 ctx_k (or FP32 blk_k) into padded half kv_tile.
        _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 8u; ++r) {
            uint idx = tid + r * 128u;
            uint kr = idx >> 5;
            uint kc = (idx & 31u) * 4u;
            uint ki = k0 + kr;
            half4 kv = half4(0.0h);
            if (ki < k_end) {
                if (ki < n_c) {
                    uint kpos = tg_first + ki;
                    uint slot = (p.ctx_cap > 0u) ? (kpos % p.ctx_cap) : kpos;
                    char4 q4 = *(device const char4*)(ctx_k + ulong(slot) * p.kv_dim + ulong(kvh) * 128u + kc);
                    half s = ctx_ks[ulong(slot) * p.n_kv_heads + kvh];
                    kv = half4(q4) * s;
                } else {
                    uint b = ki - n_c;
                    kv = half4(*(device const float4*)(blk_k + ulong(b) * p.kv_dim + ulong(kvh) * 128u + kc));
                }
            }
            *(threadgroup half4*)(kv_tile + kr * KV_LD + kc) = kv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. S[8x32] = Q[8x128] @ K^T[128x32] + online exp2 softmax + conditional O rescale.
        if (active) {
            simdgroup_float8x8 S[4];
            _Pragma("clang loop unroll(full)") for (uint kj = 0u; kj < 4u; ++kj) S[kj] = simdgroup_float8x8(0.0f);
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

            uint ki = k0 + lane;
            half w_reg[8];
            _Pragma("clang loop unroll(full)") for (uint lt = 0u; lt < 8u; ++lt) {
                if (lt < nt) {
                    uint t = t0 + lt;
                    uint pos = p.n_ctx + t;
                    uint first_t = (p.is_swa != 0u && p.sliding_window > 0u && pos >= p.sliding_window)
                        ? min(pos + 1u - p.sliding_window, p.n_ctx) : 0u;
                    bool valid_k = (ki < k_end);
                    if (valid_k) {
                        if (ki < n_c) {
                            valid_k = (tg_first + ki) >= first_t;
                        } else {
                            uint b = ki - n_c;
                            if (p.is_swa != 0u && p.sliding_window > 0u && t >= b && (t - b) >= p.sliding_window) {
                                valid_k = false;
                            }
                        }
                    }
                    float sc = valid_k ? sg_s[lt * 32u + lane] : -INFINITY;
                    float rmax = simd_max(sc);
                    if (rmax == -INFINITY) {
                        if (lane == 0u) sg_alpha[lt] = 1.0f;
                        w_reg[lt] = 0.0h;
                    } else {
                        float m_old = m_row[lt];
                        float m_new = max(m_old, rmax);
                        float alpha = (m_old == -INFINITY) ? 0.0f : exp2(m_old - m_new);
                        float w = valid_k ? exp2(sc - m_new) : 0.0f;
                        float rsum = simd_sum(w);
                        l_row[lt] = l_row[lt] * alpha + rsum;
                        m_row[lt] = m_new;
                        if (lane == 0u) sg_alpha[lt] = alpha;
                        w_reg[lt] = half(w);
                    }
                } else {
                    if (lane == 0u) sg_alpha[lt] = 1.0f;
                    w_reg[lt] = 0.0h;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            _Pragma("clang loop unroll(full)") for (uint lt = 0u; lt < 8u; ++lt) {
                sg_p[lt * 32u + lane] = w_reg[lt];
            }
            float a = sg_alpha[fm];
            if (!simd_all(a == 1.0f)) {
                _Pragma("clang loop unroll(full)") for (uint di = 0u; di < 16u; ++di) {
                    O[di].thread_elements()[0] *= a;
                    O[di].thread_elements()[1] *= a;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Dequantize 32 x 128 INT8 ctx_v (or FP32 blk_v) into padded half kv_tile.
        _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 8u; ++r) {
            uint idx = tid + r * 128u;
            uint kr = idx >> 5;
            uint kc = (idx & 31u) * 4u;
            uint ki = k0 + kr;
            half4 vv = half4(0.0h);
            if (ki < k_end) {
                if (ki < n_c) {
                    uint kpos = tg_first + ki;
                    uint slot = (p.ctx_cap > 0u) ? (kpos % p.ctx_cap) : kpos;
                    char4 q4 = *(device const char4*)(ctx_v + ulong(slot) * p.kv_dim + ulong(kvh) * 128u + kc);
                    half s = ctx_vs[ulong(slot) * p.n_kv_heads + kvh];
                    vv = half4(q4) * s;
                } else {
                    uint b = ki - n_c;
                    vv = half4(*(device const float4*)(blk_v + ulong(b) * p.kv_dim + ulong(kvh) * 128u + kc));
                }
            }
            *(threadgroup half4*)(kv_tile + kr * KV_LD + kc) = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. O[8x128] += P[8x32] @ V[32x128].
        if (active) {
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

    if (!active) return;
    if (p.n_splits == 1u) {
        for (uint ch = 0u; ch < 4u; ++ch) {
            _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
                simdgroup_store(O[ch * 4u + j], sg_s + j * 8u, 32u);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint col = ch * 32u + lane;
            for (uint lt = 0u; lt < nt; ++lt) {
                float inv_l = (l_row[lt] > 0.0f) ? (1.0f / l_row[lt]) : 0.0f;
                out[ulong(t0 + lt) * (p.n_heads * 128u) + ulong(h) * 128u + col] = sg_s[lt * 32u + lane] * inv_l;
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
            for (uint lt = 0u; lt < nt; ++lt) {
                device float* pout = partials + ((ulong(t0 + lt) * p.n_heads + h) * p.n_splits + sp) * part_stride;
                pout[col] = sg_s[lt * 32u + lane];
                if (ch == 0u && lane == 0u) {
                    pout[128u] = m_row[lt] * 0.6931471805599453f;
                    pout[129u] = l_row[lt];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
