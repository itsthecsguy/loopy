// Grouped-query attention of Muse Glimmer 1.5 on the GPU neural accelerators (Apple10 and later):
// 16 heads of 128 per key/value head, keys and values as INT8 with a scale per row or as halves.
// Standalone Metal 4.0 library for iOS / macOS 26.0. Host: src/glimmer_nax.rs.
//
// A simdgroup owns one token, one key/value head and one range of keys. It walks the keys in blocks
// of 64: scores = q K^T, softmax over the block with the running maximum, out = out * alpha + p V.
// Both products read the ring in place. The lanes keep scores and sums in the registers of the
// cooperative tensors, whose layout is implementation defined, so the host checks the result
// before it uses this kernel.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define GNA_UNROLL _Pragma("clang loop unroll(full)")

// Same as GlmAttnParams of glimmer_ops.metal.
struct GlmNaxAttnParams {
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
    uint mode;           // 0 = contiguous, 2 = tree
    uint n_splits;
    float scale;
};

#define GNA_H 16u     // heads per simdgroup
#define GNA_B 64u     // keys per block
#define GNA_HD 128u
#define GNA_DEPTH 32u
#define GNA_LOW -1e30f
// Keeps p * scale of a value row out of the subnormal halves.
#define GNA_PSCALE 256.0f

// Queries times the attention scale as halves.
kernel void glm_nax_q(
    device const float4* q [[buffer(0)]],
    device half4* y [[buffer(1)]],
    constant float& scale [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i < n) y[i] = half4(q[i] * scale);
}

inline float2 gna_row_max(float2 v) {
    v = max(v, simd_shuffle_xor(v, 1u));
    return max(v, simd_shuffle_xor(v, 8u));
}

inline float2 gna_row_sum(float2 v) {
    v += simd_shuffle_xor(v, 1u);
    return v + simd_shuffle_xor(v, 8u);
}

inline half gna_row_scale(device int8_t*, device const half* s, ulong i) { return s[i]; }
inline half gna_row_scale(device half*, device const half*, ulong) { return 1.0h; }

// Grid: ceil(n_kv_heads * n_splits * n_tok / 4) threadgroups of 4 simdgroups, tokens first so that
// the simdgroups of a threadgroup read the same keys.
template <typename T>
inline void glm_nax_attn_body(
    device half* q, device T* kv_k, device T* kv_v, device const half* kv_ks, device const half* kv_vs,
    device T* node_k, device T* node_v, device const half* node_ks, device const half* node_vs,
    device const uint* meta, device float* partials, device const float* gate, device float* out,
    constant GlmNaxAttnParams& p, threadgroup half* pt, uint unit, uint lane)
{
    const uint t = unit % p.n_tok, sp = (unit / p.n_tok) % p.n_splits, kvh = unit / (p.n_tok * p.n_splits);
    if (kvh >= p.n_kv_heads) return;
    const uint h0 = kvh * GNA_H;
    const bool tree = p.mode == 2u;
    const uint depth = tree ? meta[t] : 0u, pos = p.pos0 + (tree ? depth : t);

    // Keys in the ring [k_lo, k_hi), then one block of tree nodes.
    const uint k_lo = (p.is_swa != 0u && p.sliding_window > 0u && pos >= p.sliding_window) ? pos + 1u - p.sliding_window : 0u;
    const uint k_hi = tree ? p.pos0 : pos + 1u;
    const uint b_lo = k_lo / GNA_B, b_ring = k_hi > k_lo ? (k_hi + GNA_B - 1u) / GNA_B : b_lo;
    const uint b_hi = b_ring + (tree ? 1u : 0u), per = (b_hi - b_lo + p.n_splits - 1u) / p.n_splits;
    const uint b0 = b_lo + sp * per, b1 = min(b0 + per, b_hi);

    constexpr auto ds = matmul2d_descriptor(GNA_H, GNA_B, GNA_HD, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto dv = matmul2d_descriptor(GNA_H, GNA_HD, GNA_B, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<ds, execution_simdgroup> score;
    matmul2d<dv, execution_simdgroup> value;
    typedef tensor<device half, extents<int, GNA_HD, GNA_H>, tensor_inline> TQ;
    typedef tensor<device T, extents<int, GNA_HD, GNA_B>, tensor_inline> TK;
    typedef tensor<threadgroup half, extents<int, GNA_B, GNA_H>, tensor_inline> TP;
    const array<int, 2> sk = {1, int(p.kv_dim)};
    TQ Q(q + ulong(t) * p.q_stride + h0 * GNA_HD, extents<int, GNA_HD, GNA_H>(), array<int, 2>{1, int(GNA_HD)});
    TP P(pt, extents<int, GNA_B, GNA_H>(), array<int, 2>{1, int(GNA_B)});
    auto S = score.template get_destination_cooperative_tensor<TQ, TK, float>();
    auto O = value.template get_destination_cooperative_tensor<TP, TK, float>();
    // A different layout must fail the numeric probe before any fixed-index accesses.
    if (S.get_capacity() != 32u || O.get_capacity() != 64u) return;
    GNA_UNROLL for (uint i = 0u; i < 64u; ++i) O[i] = 0.0f;

    // Lane l holds columns 16 n + 4 g .. + 3 of heads y and y + 8 of both results.
    const uint g = (lane & 1u) + 2u * ((lane >> 3) & 1u), y = ((lane >> 1) & 3u) + 4u * (lane >> 4);
    float2 m = GNA_LOW, l = 0.0f;

    const uint cap = p.kv_slot_stride / p.kv_dim;
    for (uint b = b0; b < b1; ++b) {
        const bool nodes = b >= b_ring;
        const uint k0 = b * GNA_B, row = nodes ? 0u : (p.is_swa != 0u ? k0 % cap : k0);
        const ulong off = ulong(row) * p.kv_dim + kvh * GNA_HD + (nodes ? 0ul : ulong(p.slot0) * p.kv_slot_stride);
        const ulong soff = ulong(row) * p.n_kv_heads + kvh + (nodes ? 0ul : ulong(p.slot0) * (p.kv_slot_stride / GNA_HD));
        TK K((nodes ? node_k : kv_k) + off, extents<int, GNA_HD, GNA_B>(), sk);
        TK V((nodes ? node_v : kv_v) + off, extents<int, GNA_HD, GNA_B>(), sk);
        device const half* ks = (nodes ? node_ks : kv_ks) + soff;
        device const half* vs = (nodes ? node_vs : kv_vs) + soff;
        score.run(Q, K, S);

        float s[2][16];
        float2 hi = GNA_LOW;
        bool ok[16];
        GNA_UNROLL for (uint i = 0u; i < 16u; ++i) {
            const uint n = 16u * (i >> 2) + 4u * g + (i & 3u);
            if (nodes) {
                const uint nd = n < p.n_tok ? meta[n] : 0u;
                ok[i] = n < p.n_tok && nd <= depth && meta[64u + t * GNA_DEPTH + nd] == n && p.pos0 + nd >= k_lo;
            } else {
                ok[i] = k0 + n >= k_lo && k0 + n < k_hi;
            }
            const float sc = ok[i] ? float(gna_row_scale(kv_k, ks, ulong(n) * p.n_kv_heads)) : 0.0f;
            GNA_UNROLL for (uint r = 0u; r < 2u; ++r) {
                s[r][i] = ok[i] ? S[8u * (i >> 2) + 4u * r + (i & 3u)] * sc : GNA_LOW;
                hi[r] = max(hi[r], s[r][i]);
            }
        }
        const float2 m1 = max(m, gna_row_max(hi)), alpha = exp(m - m1);
        float2 sum = 0.0f;
        GNA_UNROLL for (uint i = 0u; i < 16u; ++i) {
            const uint n = 16u * (i >> 2) + 4u * g + (i & 3u);
            const float sc = ok[i] ? float(gna_row_scale(kv_v, vs, ulong(n) * p.n_kv_heads)) * GNA_PSCALE : 0.0f;
            GNA_UNROLL for (uint r = 0u; r < 2u; ++r) {
                const float w = ok[i] ? exp(s[r][i] - m1[r]) : 0.0f;
                sum[r] += w;
                pt[(y + 8u * r) * GNA_B + n] = ok[i] ? half(min(w * sc, 65504.0f)) : 0.0h;
            }
        }
        m = m1;
        l = l * alpha + gna_row_sum(sum);
        GNA_UNROLL for (uint i = 0u; i < 64u; ++i) O[i] *= alpha[(i >> 2) & 1u];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        value.run(P, V, O);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    GNA_UNROLL for (uint r = 0u; r < 2u; ++r) {
        const uint h = h0 + y + 8u * r;
        if (p.n_splits == 1u) {
            const float inv = l[r] > 0.0f ? 1.0f / (l[r] * GNA_PSCALE) : 0.0f;
            GNA_UNROLL for (uint n = 0u; n < 8u; ++n) {
                const uint c = h * GNA_HD + 16u * n + 4u * g;
                const float4 gv = *(device const float4*)(gate + ulong(t) * p.gate_stride + c);
                const float4 v = float4(O[8u * n + 4u * r], O[8u * n + 4u * r + 1u], O[8u * n + 4u * r + 2u], O[8u * n + 4u * r + 3u]);
                *(device float4*)(out + ulong(t) * p.out_stride + c) = v * inv / (1.0f + exp(-gv));
            }
        } else {
            device float* po = partials + ((ulong(t) * p.n_heads + h) * p.n_splits + sp) * (GNA_HD + 2u);
            GNA_UNROLL for (uint n = 0u; n < 8u; ++n) {
                GNA_UNROLL for (uint j = 0u; j < 4u; ++j) po[16u * n + 4u * g + j] = O[8u * n + 4u * r + j] * (1.0f / GNA_PSCALE);
            }
            if (g == 0u) {
                po[GNA_HD] = m[r];
                po[GNA_HD + 1u] = l[r];
            }
        }
    }
}

#define GNA_KERNEL(NAME, T)                                                                              \
    kernel void NAME(                                                                                    \
        device half* q [[buffer(0)]], device T* kv_k [[buffer(1)]], device T* kv_v [[buffer(2)]],        \
        device const half* kv_ks [[buffer(3)]], device const half* kv_vs [[buffer(4)]],                  \
        device T* node_k [[buffer(5)]], device T* node_v [[buffer(6)]],                                  \
        device const half* node_ks [[buffer(7)]], device const half* node_vs [[buffer(8)]],              \
        device const uint* meta [[buffer(9)]], device float* partials [[buffer(10)]],                    \
        device const float* gate [[buffer(11)]], device float* out [[buffer(12)]],                       \
        constant GlmNaxAttnParams& p [[buffer(13)]], threadgroup half* pt [[threadgroup(0)]],            \
        uint tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],        \
        uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]])                \
    {                                                                                                    \
        glm_nax_attn_body<T>(q, kv_k, kv_v, kv_ks, kv_vs, node_k, node_v, node_ks, node_vs, meta,        \
            partials, gate, out, p, pt + sgid * (GNA_H * GNA_B), tgid * nsg + sgid, lane);               \
    }

GNA_KERNEL(glm_nax_attn_q8, int8_t)
GNA_KERNEL(glm_nax_attn_f16, half)
