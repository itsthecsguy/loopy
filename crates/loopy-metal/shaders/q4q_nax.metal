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

#define NAX_M 16u    // tokens per simdgroup
#define NAX_KC 64u   // columns per step

// The 16 weights of slice `sub` of a block as halves, without the block scale for the types of
// q4q_hq_defer.
template <uint QT>
inline void q4q_nax_decode(device const uchar* blk, uint sub, Q4qHGrid grid, thread half4* v) {
    if (QT == Q4T_Q5K) {
        uint j = sub >> 1, c = sub >> 2, l = 16u * (sub & 1u);
        uint d6, m6;
        q4q_scale_min_k4(j, blk + 4u, d6, m6);
        float s = q4q_f16(blk) * float(d6), mn = q4q_f16(blk + 2u) * float(m6);
        uint4 lo = (*(device const uint4*)(blk + 48u + 32u * c + l) >> (4u * (j & 1u))) & 0x0F0F0F0Fu;
        uint4 hi = (*(device const uint4*)(blk + 16u + l) >> j) & 0x01010101u;
        uint4 q = lo | (hi << 4);
        Q4Q_UNROLL for (uint i = 0u; i < 4u; ++i) v[i] = half4(q4q_bytes4(q[i]) * s - mn);
    } else {
        q4q_x_decode<QT>(blk, sub, grid, v);
    }
}

#define NAX_SWITCH_QT(MACRO)                            \
    switch (FC_QUANT_TYPE) {                            \
        case Q4T_Q4K:    { MACRO(Q4T_Q4K); } break;     \
        case Q4T_Q5K:    { MACRO(Q4T_Q5K); } break;     \
        case Q4T_IQ1S:   { MACRO(Q4T_IQ1S); } break;    \
        case Q4T_IQ2XXS: { MACRO(Q4T_IQ2XXS); } break;  \
        case Q4T_IQ2XS:  { MACRO(Q4T_IQ2XS); } break;   \
        case Q4T_IQ2S:   { MACRO(Q4T_IQ2S); } break;    \
        case Q4T_IQ3XXS: { MACRO(Q4T_IQ3XXS); } break;  \
        case Q4T_IQ3S:   { MACRO(Q4T_IQ3S); } break;    \
        case Q4T_IQ4XS:  { MACRO(Q4T_IQ4XS); } break;   \
        default: break;                                 \
    }

// q4q_hq_scale(block) / d.
template <uint QT>
inline float q4q_hq_mul() {
    return (QT == Q4T_IQ2XXS || QT == Q4T_IQ2XS || QT == Q4T_IQ2S) ? 0.125f : (QT == Q4T_IQ3XXS ? 0.25f : 1.0f);
}

#ifndef LOOPY_NAX_REG

// Half copy of the activations, saturated at the largest finite half. Grid: stride / 4 * n_tok.
kernel void q4q_nax_x(
    device const float4* x [[buffer(0)]],
    device half4* y [[buffer(1)]],
    uint i [[thread_position_in_grid]])
{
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
    const array<int, 2> sb = {1, int(NAX_KC)};
    auto C = op.template get_destination_cooperative_tensor<TA, TB, float>();
    auto T = op.template get_destination_cooperative_tensor<TA, TB, float>();
    Q4Q_UNROLL for (ushort i = 0; i < C.get_capacity(); ++i) { C[i] = 0.0f; T[i] = 0.0f; }

    const uint NSL = 4u / FC_N_TOK;  // slices a thread decodes per step
    const bool live = tok0 < p.n_tok;
    const uint n_step = p.cols / NAX_KC;
    for (uint s = 0u; s < n_step; ++s) {
        uint b = s >> 2, q = s & 3u;
        threadgroup half* tile = st + (s & 1u) * (NAX_R * NAX_KC);
        for (uint u = 0u; u < NSL; ++u) {
            uint sl = ltid * NSL + u, r = sl >> 2, g = sl & 3u;
            device const uchar* rp = q4q_rowp(w, min(tr0 + r, p.rows - 1u), p.row_bytes);
            device const uchar* blk = q4q_blk_ptr<QT>(rp, b);
            half4 v[4];
            q4q_nax_decode<QT>(blk, 4u * q + g, grid, v);
            Q4Q_UNROLL for (uint kt = 0u; kt < 4u; ++kt) {
                *(threadgroup half4*)(tile + r * NAX_KC + 16u * kt + 4u * g) = v[kt];
            }
            if (q == 0u && g == 0u) {
                sc[(b & 1u) * NAX_R + r] = q4q_hq_defer<QT>()
                    ? (FC_ILV_PAIR ? q4q_blk_d<QT>(rp, b) * q4q_hq_mul<QT>() : q4q_hq_scale<QT>(blk))
                    : 1.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live) {
            TA A(xh + tok0 * p.x_stride + s * NAX_KC, EA(), sa);
            TB B(tile, EB(), sb);
            op.run(A, B, T);
            if (q == 3u) {
                Q4Q_UNROLL for (ushort i = 0; i < C.get_capacity(); ++i) {
                    if (C.is_valid_element(i)) C[i] += T[i] * sc[(b & 1u) * NAX_R + C.get_multidimensional_index(i)[0]];
                    T[i] = 0.0f;
                }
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
    threadgroup half* tile = st + ti * (2u * NAX_R * NAX_KC);
    threadgroup float* sc = (threadgroup float*)(st + nt * (2u * NAX_R * NAX_KC)) + ti * (2u * NAX_R);
    uint tr0 = (tgp.x * nt + ti) * NAX_R, tok0 = (tgp.y * SGT + si) * NAX_M;
#define NAX_CALL(Q) q4q_nax_tile_body<Q>(w, xh, o, p, g, tile, sc, tr0, tok0, si * 32u + lane)
    NAX_SWITCH_QT(NAX_CALL)
#undef NAX_CALL
}

#else  // LOOPY_NAX_REG

// Lane l holds, in every 16 x 16 tile (kt, nt) of the right operand (K x N, transposed), slots
// 4 g .. 4 g + 3 of rows y and y + 8, with g = (l & 1) + 2 ((l >> 3) & 1) and
// y = ((l >> 1) & 3) + 4 (l >> 4), rows first in element order. In the destination it holds, for
// m = y and y + 8, rows 4 g .. 4 g + 3.
// Grid (ceil(rows / (16 * simdgroups)), ceil(n_tok / 16)).
#define NAX_R 16u

template <uint QT>
inline void q4q_nax_reg_body(
    device const uchar* w, device half* xh, device float* o, constant Q4qNaxParams& p, Q4qHGrid grid,
    uint row0, uint tok0, uint lane)
{
    constexpr auto desc = matmul2d_descriptor(
        NAX_M, NAX_R, NAX_KC, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    typedef extents<int, NAX_KC, NAX_M> EA;
    typedef tensor<device half, EA, tensor_inline> TA;
    const array<int, 2> sa = {1, int(p.x_stride)};
    auto B = op.template get_right_input_cooperative_tensor<half, half, float>();
    typedef remove_addrspace_t<decltype(B)> TB;
    auto D = op.template get_destination_cooperative_tensor<TA, TB, float>();

    const uint bb = q4q_bbs<QT>();
    const uint g = (lane & 1u) + 2u * ((lane >> 3) & 1u), y = ((lane >> 1) & 3u) + 4u * (lane >> 4);
    device const uchar* rp[2];
    Q4Q_UNROLL for (uint r = 0u; r < 2u; ++r) rp[r] = q4q_rowp(w, min(row0 + y + 8u * r, p.rows - 1u), p.row_bytes);
    device const uchar* rs[4];
    Q4Q_UNROLL for (uint r = 0u; r < 4u; ++r) rs[r] = q4q_rowp(w, min(row0 + 4u * g + r, p.rows - 1u), p.row_bytes);

    float4 C[2] = {float4(0.0f), float4(0.0f)};
    for (uint b = 0u; b < (p.cols >> 8); ++b) {
        float4 T[2] = {float4(0.0f), float4(0.0f)};
        Q4Q_UNROLL for (uint q = 0u; q < 4u; ++q) {
            Q4Q_UNROLL for (uint r = 0u; r < 2u; ++r) {
                half4 v[4];
                q4q_nax_decode<QT>(q4q_blk_ptr<QT>(rp[r], b), 4u * q + g, grid, v);
                Q4Q_UNROLL for (uint kt = 0u; kt < 4u; ++kt) {
                    Q4Q_UNROLL for (uint j = 0u; j < 4u; ++j) B[(2u * kt + r) * 4u + j] = v[kt][j];
                }
            }
            TA A(xh + tok0 * p.x_stride + b * 256u + q * NAX_KC, EA(), sa);
            op.run(A, B, D);
            Q4Q_UNROLL for (uint m = 0u; m < 2u; ++m) {
                T[m] += float4(D[4u * m], D[4u * m + 1u], D[4u * m + 2u], D[4u * m + 3u]);
            }
        }
        float4 sc = 1.0f;
        if (q4q_hq_defer<QT>()) {
            if (FC_ILV_PAIR) {
                // Two consecutive 4-row blocks share one 16-byte header: [d_even_r0, d_odd_r0, ...].
                uint4 u = *(device const uint4*)(rs[0] + (b >> 1) * (8u * q4q_bb<QT>()));
                sc = float4(as_type<half4>(ushort4((u >> ((b & 1u) << 4)) & 0xFFFFu))) * q4q_hq_mul<QT>();
            } else if (FC_ILV) {
                // The four scales are the low halves of one 16-byte word.
                uint4 u = *(device const uint4*)(rs[0] + b * bb);
                sc = float4(as_type<half4>(ushort4(u & 0xFFFFu))) * q4q_hq_mul<QT>();
            } else {
                Q4Q_UNROLL for (uint r = 0u; r < 4u; ++r) sc[r] = q4q_hq_scale<QT>(rs[r] + b * bb);
            }
        }
        C[0] += T[0] * sc;
        C[1] += T[1] * sc;
    }
    Q4Q_UNROLL for (uint m = 0u; m < 2u; ++m) {
        uint tok = tok0 + y + 8u * m, row = row0 + 4u * g;
        if (tok >= p.n_tok) continue;
        Q4Q_UNROLL for (uint r = 0u; r < 4u; ++r) {
            if (row + r < p.rows) o[tok * p.out_stride + row + r] = C[m][r];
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
    uint row0 = (tgp.x * nsg + sgid) * NAX_R, tok0 = tgp.y * NAX_M;
#define NAX_CALL(Q) q4q_nax_reg_body<Q>(w, xh, o, p, g, row0, tok0, lane)
    NAX_SWITCH_QT(NAX_CALL)
#undef NAX_CALL
}

#endif  // LOOPY_NAX_REG
