// Dense matmuls of long token windows on the GPU neural accelerators (Apple10 and later), through
// matmul2d of Metal Performance Primitives. Compiled as COMMON + qwen4_quant.metal with
// LOOPY_DECODE_ONLY + this file, as Metal 4.0. Host: src/q4q_nax.rs.
//
// Both kernels compute out[tok * out_stride + row] = sum_k W[row, k] * x[tok, k] from the same GGUF
// or interleaved blocks as q4q_mmh. Weights and inputs are halves, sums are floats, and the scale
// of a 256-column block multiplies the float sum of that block, so the rounding is that of q4q_mmh.
//
//   q4q_nax_tile  weights go through threadgroup memory. Needs iOS / macOS 26.0.
//   q4q_nax_reg   weights are decoded straight into the registers of the right operand. Needs
//                 iOS / macOS 26.2 (LOOPY_NAX_REG) and assumes which lane holds which element. The
//                 layout is implementation defined, so the host checks the result before it uses
//                 this kernel.
//
// Column order: q4q_nax_x stages x as halves with the columns of every 64-column step permuted,
// slot 16 kt + 4 g + j <- column 16 g + 4 kt + j (kt, g, j < 4). A lane of q4q_nax_reg owns slots
// 4 g .. 4 g + 3 of each 16-column tile kt, which are then the 16 contiguous weights of one slice.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

struct Q4qNaxParams {
    uint rows;
    uint cols;
    uint row_bytes;
    uint n_tok;
    uint x_stride;
    uint out_stride;
};

#define NAX_M 16u       // tokens per simdgroup
#define NAX_KC 64u      // columns per step
#define NAX_TILE_LD 72u // padded row stride (halfs) in TG tile: 144B breaks 8-way bank conflicts

// Fast Q4_K / Q5_K 16-weight decode using an already-loaded 16-byte block header.
template <uint QT>
inline void q4q_nax_decode_k(device const uchar* blk, uint4 hdr, uint sub, thread half4* v) {
    uint j = sub >> 1, c = j >> 1, hi = j & 1u, hh = sub & 1u;
    half2 dd = as_type<half2>(hdr.x);
    float d = float(dd.x), dmin = float(dd.y);
    uint s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
    uint sh = 16u * (c & 1u);
    bool lo = c < 2u;
    uint a0 = (lo ? s0 : s1) >> sh;
    uint b0 = (lo ? s1 : s2) >> sh;
    uint lo4 = s0 >> sh, hi4 = s1 >> sh;
    uint sc = hi == 0u
        ? (lo ? (a0 & 63u) : ((b0 & 0x0Fu) | (((lo4 >> 6) & 3u) << 4)))
        : (lo ? ((a0 >> 8) & 63u) : (((b0 >> 8) & 0x0Fu) | (((lo4 >> 14) & 3u) << 4)));
    uint mn = hi == 0u
        ? (lo ? (b0 & 63u) : (((b0 >> 4) & 0x0Fu) | (((hi4 >> 6) & 3u) << 4)))
        : (lo ? ((b0 >> 8) & 63u) : (((b0 >> 12) & 0x0Fu) | (((hi4 >> 14) & 3u) << 4)));
    float s_f = d * float(sc);
    float m_f = dmin * float(mn);
    uint sh4 = 4u * hi;
    if (QT == Q4T_Q5K) {
        uint l = 16u * hh;
        uint4 qlo = (*(device const uint4*)(blk + 48u + 32u * c + l) >> sh4) & 0x0F0F0F0Fu;
        uint4 qhi = (*(device const uint4*)(blk + 16u + l) >> j) & 0x01010101u;
        uint4 q = qlo | (qhi << 4);
        v[0] = half4(fma(q4q_bytes4(q.x), s_f, -m_f));
        v[1] = half4(fma(q4q_bytes4(q.y), s_f, -m_f));
        v[2] = half4(fma(q4q_bytes4(q.z), s_f, -m_f));
        v[3] = half4(fma(q4q_bytes4(q.w), s_f, -m_f));
    } else {
        uint4 q4 = *(device const uint4*)(blk + 16u + 32u * c + 16u * hh);
        v[0] = half4(fma(q4q_bytes4((q4.x >> sh4) & 0x0F0F0F0Fu), s_f, -m_f));
        v[1] = half4(fma(q4q_bytes4((q4.y >> sh4) & 0x0F0F0F0Fu), s_f, -m_f));
        v[2] = half4(fma(q4q_bytes4((q4.z >> sh4) & 0x0F0F0F0Fu), s_f, -m_f));
        v[3] = half4(fma(q4q_bytes4((q4.w >> sh4) & 0x0F0F0F0Fu), s_f, -m_f));
    }
}

// The 16 weights of slice `sub` of a block as halves, without the block scale for the types of
// q4q_hq_defer.
template <uint QT>
inline void q4q_nax_decode(device const uchar* blk, uint sub, Q4qHGrid grid, thread half4* v) {
    if (QT == Q4T_Q4K || QT == Q4T_Q5K) {
        q4q_nax_decode_k<QT>(blk, *(device const uint4*)blk, sub, v);
    } else if (q4q_hq_defer<QT>()) {
        q4q_decode_hq<QT>(blk, sub, grid, v);
    } else {
        q4q_x_decode<QT>(blk, sub, grid, v);
    }
}

#define NAX_SWITCH_QT_OF(CONST_QT, MACRO)               \
    switch (CONST_QT) {                                 \
        case Q4T_Q4_0:   { MACRO(Q4T_Q4_0); } break;    \
        case Q4T_Q8_0:   { MACRO(Q4T_Q8_0); } break;    \
        case Q4T_Q3K:    { MACRO(Q4T_Q3K); } break;     \
        case Q4T_Q4K:    { MACRO(Q4T_Q4K); } break;     \
        case Q4T_Q5K:    { MACRO(Q4T_Q5K); } break;     \
        case Q4T_Q6K:    { MACRO(Q4T_Q6K); } break;     \
        case Q4T_IQ1S:   { MACRO(Q4T_IQ1S); } break;    \
        case Q4T_IQ2XXS: { MACRO(Q4T_IQ2XXS); } break;  \
        case Q4T_IQ2XS:  { MACRO(Q4T_IQ2XS); } break;   \
        case Q4T_IQ2S:   { MACRO(Q4T_IQ2S); } break;    \
        case Q4T_IQ3XXS: { MACRO(Q4T_IQ3XXS); } break;  \
        case Q4T_IQ3S:   { MACRO(Q4T_IQ3S); } break;    \
        case Q4T_IQ4XS:  { MACRO(Q4T_IQ4XS); } break;   \
        default: break;                                 \
    }

#define NAX_SWITCH_QT(MACRO) NAX_SWITCH_QT_OF(FC_QUANT_TYPE, MACRO)

// q4q_hq_scale(block) / d.
template <uint QT>
inline float q4q_hq_mul() {
    return (QT == Q4T_IQ2XXS || QT == Q4T_IQ2XS || QT == Q4T_IQ2S) ? 0.125f : (QT == Q4T_IQ3XXS ? 0.25f : 1.0f);
}

#ifndef LOOPY_NAX_REG

// Half copy of the activations, saturated at the largest finite half. Grid: ceil(stride / 4 * n_tok / 256).
kernel void q4q_nax_x(
    device const float4* x [[buffer(0)]],
    device half4* y [[buffer(1)]],
    constant uint& n_vec [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n_vec) return;
    uint a = i & 15u;
    y[(i & ~15u) + ((a & 3u) << 2) + (a >> 2)] = half4(clamp(x[i], -65504.0f, 65504.0f));
}

// FC_N_TOK simdgroups (2 or 4) share a tile of NAX_R rows and multiply 16 tokens each. They
// decode a step of the tile together into threadgroup(1), which alternates between two halves so
// that a step needs one barrier. Block scales sit behind the tiles.
// Grid (ceil(rows / (NAX_R * tiles)), ceil(n_tok / (16 * FC_N_TOK))), 32 * FC_N_TOK * tiles threads.
#define NAX_R 32u

template <uint QT>
inline void q4q_nax_tile_body(
    device const uchar* w, device half* xh, device float* o, constant Q4qNaxParams& p, Q4qHGrid grid,
    threadgroup half* st, threadgroup float* sc, uint tr0, uint tok0, uint ltid)
{
    constexpr auto desc = matmul2d_descriptor(
        NAX_M, NAX_R, NAX_KC, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    typedef extents<int, NAX_KC, NAX_M> EA;
    typedef extents<int, NAX_KC, NAX_R> EB;
    typedef tensor<device half, EA, tensor_inline> TA;
    typedef tensor<threadgroup half, EB, tensor_inline> TB;
    const array<int, 2> sa = {1, int(p.x_stride)};
    const array<int, 2> sb = {1, int(NAX_TILE_LD)};
    auto C = op.template get_destination_cooperative_tensor<TA, TB, float>();
    auto T = op.template get_destination_cooperative_tensor<TA, TB, float>();
    Q4Q_UNROLL for (ushort i = 0; i < C.get_capacity(); ++i) { C[i] = 0.0f; T[i] = 0.0f; }

    const uint NSL = 4u / FC_N_TOK;  // slices a thread decodes per step
    const bool DEFER = q4q_hq_defer<QT>();
    const bool live = tok0 < p.n_tok;
    device const uchar* rps[2];
    uint rs_idx[2];
    uint gs_idx[2];
    Q4Q_UNROLL for (uint u = 0u; u < NSL; ++u) {
        uint sl = ltid * NSL + u;
        rs_idx[u] = sl >> 2;
        gs_idx[u] = sl & 3u;
        rps[u] = q4q_rowp(w, min(tr0 + rs_idx[u], p.rows - 1u), p.row_bytes);
    }

    const uint n_step = p.cols / NAX_KC;
    for (uint s = 0u; s < n_step; ++s) {
        uint b = s >> 2, q = s & 3u;
        threadgroup half* tile = st + (s & 1u) * (NAX_R * NAX_TILE_LD);
        Q4Q_UNROLL for (uint u = 0u; u < NSL; ++u) {
            uint r = rs_idx[u], g = gs_idx[u];
            device const uchar* blk = q4q_blk_ptr<QT>(rps[u], b);
            half4 v[4];
            q4q_nax_decode<QT>(blk, 4u * q + g, grid, v);
            threadgroup half* dst = tile + r * NAX_TILE_LD + 4u * g;
            Q4Q_UNROLL for (uint kt = 0u; kt < 4u; ++kt) {
                *(threadgroup half4*)(dst + 16u * kt) = v[kt];
            }
            if (DEFER && q == 0u && g == 0u) {
                sc[(b & 1u) * NAX_R + r] = FC_ILV_PAIR
                    ? q4q_blk_d<QT>(rps[u], b) * q4q_hq_mul<QT>()
                    : q4q_hq_scale<QT>(blk);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live) {
            TA A(xh + tok0 * p.x_stride + s * NAX_KC, EA(), sa);
            TB B(tile, EB(), sb);
            if (DEFER) {
                op.run(A, B, T);
                if (q == 3u) {
                    Q4Q_UNROLL for (ushort i = 0; i < C.get_capacity(); ++i) {
                        if (C.is_valid_element(i)) C[i] += T[i] * sc[(b & 1u) * NAX_R + C.get_multidimensional_index(i)[0]];
                        T[i] = 0.0f;
                    }
                }
            } else {
                op.run(A, B, C);
            }
        }
    }
    if (!live) return;
    Q4Q_UNROLL for (ushort i = 0; i < C.get_capacity(); ++i) {
        if (!C.is_valid_element(i)) continue;
        auto ix = C.get_multidimensional_index(i);
        uint row = tr0 + ix[0], tok = tok0 + ix[1];
        if (row < p.rows && tok < p.n_tok) o[tok * p.out_stride + row] = C[i];
    }
}

kernel void q4q_nax_tile(
    device const uchar* w [[buffer(0)]],
    device half* xh [[buffer(1)]],
    device float* o [[buffer(2)]],
    constant Q4qNaxParams& p [[buffer(3)]],
    threadgroup uint* grid [[threadgroup(0)]],
    threadgroup half* st [[threadgroup(1)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint nsg [[simdgroups_per_threadgroup]],
    uint2 ntg [[threads_per_threadgroup]])
{
    Q4qHGrid g = q4q_load_hgrid(FC_QUANT_TYPE, grid, tid, ntg.x);
    const uint SGT = FC_N_TOK;
    uint nt = nsg / SGT, ti = sgid / SGT, si = sgid % SGT;
    threadgroup half* tile = st + ti * (2u * NAX_R * NAX_TILE_LD);
    threadgroup float* sc = (threadgroup float*)(st + nt * (2u * NAX_R * NAX_TILE_LD)) + ti * (2u * NAX_R);
    uint tr0 = (tgp.x * nt + ti) * NAX_R, tok0 = (tgp.y * SGT + si) * NAX_M;
#define NAX_CALL(Q) q4q_nax_tile_body<Q>(w, xh, o, p, g, tile, sc, tr0, tok0, si * 32u + lane)
    NAX_SWITCH_QT(NAX_CALL)
#undef NAX_CALL
}

#else  // LOOPY_NAX_REG

struct Q4qNaxGateUpParams {
    uint rows;
    uint cols;
    uint gate_row_bytes;
    uint up_row_bytes;
    uint n_tok;
    uint x_stride;
    uint out_stride;
    uint _pad0;
};

// Lane l holds, in every 16 x 16 tile (kt, nt) of the right operand (K x N, transposed), slots
// 4 g .. 4 g + 3 of rows y and y + 8, with g = (l & 1) + 2 ((l >> 3) & 1) and
// y = ((l >> 1) & 3) + 4 (l >> 4), rows first in element order. In the destination it holds, for
// m = y and y + 8, rows 4 g .. 4 g + 3.
// Grid (ceil(rows / (16 * simdgroups)), ceil(n_tok / (M_TILE * MT))).
#define NAX_R 16u

template <uint QT, uint M_TILE, uint MT>
inline void q4q_nax_reg_accum(
    device const uchar* w, device half* xh, uint rows, uint cols, uint row_bytes, uint x_stride,
    Q4qHGrid grid, uint row0, uint tok0, uint lane, thread float4* C)
{
    constexpr auto desc = matmul2d_descriptor(
        M_TILE, NAX_R, NAX_KC, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    typedef extents<int, NAX_KC, M_TILE> EA;
    typedef tensor<device half, EA, tensor_inline> TA;
    const array<int, 2> sa = {1, int(x_stride)};
    auto B = op.template get_right_input_cooperative_tensor<half, half, float>();
    typedef remove_addrspace_t<decltype(B)> TB;
    auto D = op.template get_destination_cooperative_tensor<TA, TB, float>();

    const bool DEFER = q4q_hq_defer<QT>();
    const bool UNROLL_Q = (M_TILE <= 16u && MT == 1u) && (QT != Q4T_IQ2XXS);
    const uint NM = M_TILE >> 3;
    const uint bb = q4q_bbs<QT>();
    const uint g = (lane & 1u) + 2u * ((lane >> 3) & 1u), y = ((lane >> 1) & 3u) + 4u * (lane >> 4);

    device const uchar* rp[2];
    Q4Q_UNROLL for (uint r = 0u; r < 2u; ++r) rp[r] = q4q_rowp(w, min(row0 + y + 8u * r, rows - 1u), row_bytes);
    device const uchar* rs0 = (FC_ILV || FC_ILV_PAIR) ? q4q_rowp(w, min(row0 + 4u * g, rows - 1u), row_bytes) : w;

    Q4Q_UNROLL for (uint idx = 0u; idx < MT * NM; ++idx) C[idx] = float4(0.0f);

    for (uint b = 0u; b < (cols >> 8); ++b) {
        device const uchar* blk[2] = { q4q_blk_ptr<QT>(rp[0], b), q4q_blk_ptr<QT>(rp[1], b) };
        float4 T[MT * NM];
        if (DEFER) {
            Q4Q_UNROLL for (uint idx = 0u; idx < MT * NM; ++idx) T[idx] = float4(0.0f);
        }
        if (UNROLL_Q) {
            Q4Q_UNROLL for (uint q = 0u; q < 4u; ++q) {
                Q4Q_UNROLL for (uint r = 0u; r < 2u; ++r) {
                    half4 v[4];
                    q4q_nax_decode<QT>(blk[r], 4u * q + g, grid, v);
                    Q4Q_UNROLL for (uint kt = 0u; kt < 4u; ++kt) {
                        Q4Q_UNROLL for (uint j = 0u; j < 4u; ++j) B[(2u * kt + r) * 4u + j] = v[kt][j];
                    }
                }
                Q4Q_UNROLL for (uint t = 0u; t < MT; ++t) {
                    TA A(xh + (tok0 + t * M_TILE) * x_stride + b * 256u + q * NAX_KC, EA(), sa);
                    op.run(A, B, D);
                    if (DEFER) {
                        Q4Q_UNROLL for (uint m = 0u; m < NM; ++m) {
                            T[t * NM + m] += float4(D[4u * m], D[4u * m + 1u], D[4u * m + 2u], D[4u * m + 3u]);
                        }
                    } else {
                        Q4Q_UNROLL for (uint m = 0u; m < NM; ++m) {
                            C[t * NM + m] += float4(D[4u * m], D[4u * m + 1u], D[4u * m + 2u], D[4u * m + 3u]);
                        }
                    }
                }
            }
        } else {
            _Pragma("clang loop unroll(disable)") for (uint q = 0u; q < 4u; ++q) {
                Q4Q_UNROLL for (uint r = 0u; r < 2u; ++r) {
                    half4 v[4];
                    q4q_nax_decode<QT>(blk[r], 4u * q + g, grid, v);
                    Q4Q_UNROLL for (uint kt = 0u; kt < 4u; ++kt) {
                        Q4Q_UNROLL for (uint j = 0u; j < 4u; ++j) B[(2u * kt + r) * 4u + j] = v[kt][j];
                    }
                }
                Q4Q_UNROLL for (uint t = 0u; t < MT; ++t) {
                    TA A(xh + (tok0 + t * M_TILE) * x_stride + b * 256u + q * NAX_KC, EA(), sa);
                    op.run(A, B, D);
                    if (DEFER) {
                        Q4Q_UNROLL for (uint m = 0u; m < NM; ++m) {
                            T[t * NM + m] += float4(D[4u * m], D[4u * m + 1u], D[4u * m + 2u], D[4u * m + 3u]);
                        }
                    } else {
                        Q4Q_UNROLL for (uint m = 0u; m < NM; ++m) {
                            C[t * NM + m] += float4(D[4u * m], D[4u * m + 1u], D[4u * m + 2u], D[4u * m + 3u]);
                        }
                    }
                }
            }
        }
        if (DEFER) {
            float4 sc;
            if (FC_ILV_PAIR) {
                uint4 u = *(device const uint4*)(rs0 + (b >> 1) * (8u * q4q_bb<QT>()));
                sc = float4(as_type<half4>(ushort4((u >> ((b & 1u) << 4)) & 0xFFFFu))) * q4q_hq_mul<QT>();
            } else if (FC_ILV) {
                uint4 u = *(device const uint4*)(rs0 + b * bb);
                sc = float4(as_type<half4>(ushort4(u & 0xFFFFu))) * q4q_hq_mul<QT>();
            } else {
                Q4Q_UNROLL for (uint r = 0u; r < 4u; ++r) {
                    device const uchar* rsr = q4q_rowp(w, min(row0 + 4u * g + r, rows - 1u), row_bytes);
                    sc[r] = q4q_hq_scale<QT>(rsr + b * bb);
                }
            }
            Q4Q_UNROLL for (uint idx = 0u; idx < MT * NM; ++idx) {
                C[idx] = fma(T[idx], sc, C[idx]);
            }
        }
    }
}

template <uint QT, uint M_TILE, uint MT>
inline void q4q_nax_reg_body(
    device const uchar* w, device half* xh, device float* o,
    uint rows, uint cols, uint row_bytes, uint n_tok, uint x_stride, uint out_stride,
    Q4qHGrid grid, uint row0, uint tok0, uint lane)
{
    const uint NM = M_TILE >> 3;
    const uint g = (lane & 1u) + 2u * ((lane >> 3) & 1u), y = ((lane >> 1) & 3u) + 4u * (lane >> 4);
    float4 C[MT * NM];
    q4q_nax_reg_accum<QT, M_TILE, MT>(w, xh, rows, cols, row_bytes, x_stride, grid, row0, tok0, lane, C);
    uint row = row0 + 4u * g;
    Q4Q_UNROLL for (uint t = 0u; t < MT; ++t) {
        Q4Q_UNROLL for (uint m = 0u; m < NM; ++m) {
            uint tok = tok0 + t * M_TILE + y + 8u * m;
            if (tok >= n_tok) continue;
            Q4Q_UNROLL for (uint r = 0u; r < 4u; ++r) {
                if (row + r < rows) o[tok * out_stride + row + r] = C[t * NM + m][r];
            }
        }
    }
}

kernel void q4q_nax_reg(
    device const uchar* w [[buffer(0)]],
    device half* xh [[buffer(1)]],
    device float* o [[buffer(2)]],
    constant Q4qNaxParams& p [[buffer(3)]],
    threadgroup uint* grid [[threadgroup(0)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint nsg [[simdgroups_per_threadgroup]],
    uint2 ntg [[threads_per_threadgroup]])
{
    Q4qHGrid g = q4q_load_hgrid(FC_QUANT_TYPE, grid, tid, ntg.x);
    uint m_span = (FC_N_TOK == 8u) ? 8u : ((FC_N_TOK == 32u) ? 32u : 16u);
    uint row0 = (tgp.x * nsg + sgid) * NAX_R, tok0 = tgp.y * m_span;
#define NAX_CALL(Q) \
    if (FC_N_TOK == 8u) q4q_nax_reg_body<Q, 8u, 1u>(w, xh, o, p.rows, p.cols, p.row_bytes, p.n_tok, p.x_stride, p.out_stride, g, row0, tok0, lane); \
    else if (FC_N_TOK == 32u) q4q_nax_reg_body<Q, 32u, 1u>(w, xh, o, p.rows, p.cols, p.row_bytes, p.n_tok, p.x_stride, p.out_stride, g, row0, tok0, lane); \
    else q4q_nax_reg_body<Q, 16u, 1u>(w, xh, o, p.rows, p.cols, p.row_bytes, p.n_tok, p.x_stride, p.out_stride, g, row0, tok0, lane);
    NAX_SWITCH_QT(NAX_CALL)
#undef NAX_CALL
}

// Fused Gate + Up + SwiGLU (+ optional direct NAX-permuted f16 xh output when FC_USE_SOFTCAP).
template <uint M_TILE, uint MT>
inline void q4q_nax_reg_gate_up_swiglu_body(
    device const uchar* w_gate,
    device const uchar* w_up,
    device half* xh,
    device uchar* out_raw,
    constant Q4qNaxGateUpParams& p,
    Q4qHGrid g_gate,
    Q4qHGrid g_up,
    uint row0,
    uint tok0,
    uint lane)
{
    const uint NM = M_TILE >> 3;
    const uint g = (lane & 1u) + 2u * ((lane >> 3) & 1u), y = ((lane >> 1) & 3u) + 4u * (lane >> 4);
    float4 cg[MT * NM];
    float4 cu[MT * NM];
#define NAX_GU_GATE(Q) q4q_nax_reg_accum<Q, M_TILE, MT>(w_gate, xh, p.rows, p.cols, p.gate_row_bytes, p.x_stride, g_gate, row0, tok0, lane, cg);
    NAX_SWITCH_QT(NAX_GU_GATE)
#undef NAX_GU_GATE
#define NAX_GU_UP(Q) q4q_nax_reg_accum<Q, M_TILE, MT>(w_up, xh, p.rows, p.cols, p.up_row_bytes, p.x_stride, g_up, row0, tok0, lane, cu);
    NAX_SWITCH_QT_OF(FC_QUANT_TYPE_2, NAX_GU_UP)
#undef NAX_GU_UP

    uint row = row0 + 4u * g;
    if (FC_USE_SOFTCAP) {
        // Direct NAX-staged permuted f16 output (`xh` layout of q4q_nax_x). Requires rows % 4 == 0.
        if (row < p.rows) {
            device half* out_xh = (device half*)out_raw;
            uint iv = row >> 2;
            uint a = iv & 15u;
            uint perm_col = ((iv & ~15u) + ((a & 3u) << 2) + (a >> 2)) << 2;
            Q4Q_UNROLL for (uint t = 0u; t < MT; ++t) {
                Q4Q_UNROLL for (uint m = 0u; m < NM; ++m) {
                    uint tok = tok0 + t * M_TILE + y + 8u * m;
                    if (tok >= p.n_tok) continue;
                    float4 gv = cg[t * NM + m];
                    float4 ov = (gv / (1.0f + exp(-gv))) * cu[t * NM + m];
                    *(device half4*)(out_xh + tok * p.out_stride + perm_col) = half4(clamp(ov, -65504.0f, 65504.0f));
                }
            }
        }
    } else {
        device float* out_f32 = (device float*)out_raw;
        Q4Q_UNROLL for (uint t = 0u; t < MT; ++t) {
            Q4Q_UNROLL for (uint m = 0u; m < NM; ++m) {
                uint tok = tok0 + t * M_TILE + y + 8u * m;
                if (tok >= p.n_tok) continue;
                float4 gv = cg[t * NM + m];
                float4 ov = (gv / (1.0f + exp(-gv))) * cu[t * NM + m];
                Q4Q_UNROLL for (uint r = 0u; r < 4u; ++r) {
                    if (row + r < p.rows) out_f32[tok * p.out_stride + row + r] = ov[r];
                }
            }
        }
    }
}

kernel void q4q_nax_reg_gate_up_swiglu(
    device const uchar* w_gate [[buffer(0)]],
    device const uchar* w_up [[buffer(1)]],
    device half* xh [[buffer(2)]],
    device uchar* out_raw [[buffer(3)]],
    constant Q4qNaxGateUpParams& p [[buffer(4)]],
    threadgroup uint* grid0 [[threadgroup(0)]],
    threadgroup uint* grid1 [[threadgroup(1)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint nsg [[simdgroups_per_threadgroup]],
    uint2 ntg [[threads_per_threadgroup]])
{
    Q4qHGrid g0 = q4q_load_hgrid(FC_QUANT_TYPE, grid0, tid, ntg.x);
    Q4qHGrid g1 = (FC_QUANT_TYPE_2 == FC_QUANT_TYPE) ? g0 : q4q_load_hgrid(FC_QUANT_TYPE_2, grid1, tid, ntg.x);
    uint m_span = (FC_N_TOK == 8u) ? 8u : ((FC_N_TOK == 32u) ? 32u : 16u);
    uint row0 = (tgp.x * nsg + sgid) * NAX_R, tok0 = tgp.y * m_span;
    if (FC_N_TOK == 8u) {
        q4q_nax_reg_gate_up_swiglu_body<8u, 1u>(w_gate, w_up, xh, out_raw, p, g0, g1, row0, tok0, lane);
    } else if (FC_N_TOK == 32u) {
        q4q_nax_reg_gate_up_swiglu_body<32u, 1u>(w_gate, w_up, xh, out_raw, p, g0, g1, row0, tok0, lane);
    } else {
        q4q_nax_reg_gate_up_swiglu_body<16u, 1u>(w_gate, w_up, xh, out_raw, p, g0, g1, row0, tok0, lane);
    }
}

#endif  // LOOPY_NAX_REG
