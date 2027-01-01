// Metal 4.0 Neural Accelerator (Apple10+: M5/M6, A19 Pro) matmul2d kernels for EXL3 procedural
// trellis (`mul1` codebook, K1.5..K6 -> k2 in {3, 4, 5, 6, 7, 8, 9, 10, 12}).
// Compiled as:
//   #define LOOPY_EXL3_DECODE_ONLY 1
//   common.metal + exl3_trellis.metal + this file (-std=metal4.0)
//
// Two variants (mirroring shaders/q4q_nax.metal):
//   - exl3_nax_tile (iOS/macOS 26.0+): decodes 16x64 K64 quarters into per-simdgroup threadgroup
//     memory (padded stride 72 halfs), runs `mpp::tensor_ops::matmul2d` on `execution_simdgroup`,
//     accumulates with per-256-K `x_pow2`, and applies fused output `fwht128_4x32 + sv`. Portable
//     across all Apple10+ cooperative tensor layouts.
//   - exl3_nax_reg (iOS/macOS 26.2+, #define LOOPY_EXL3_NAX_REG 1): decodes EXL3 weights directly
//     into the right-operand cooperative tensor registers `B` (ZERO weight staging in TG memory!),
//     runs `matmul2d` directly, and applies fused output `fwht128_4x32 + sv`. Also provides fused
//     `exl3_nax_reg_gate_up_swiglu`. Verified against CPU reference at startup (`Exl3Nax::detect`).

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

#define EXL3_NAX_R 16u       // output rows per simdgroup (1 strip = 16 rows; 8 SGs = 128 rows = 1 rb)
#define EXL3_NAX_KC 64u      // K columns per NAX matmul2d step (1 K64 quarter = 4 EXL3 tiles)
#define EXL3_NAX_TILE_LD 72u // padded stride (halfs) in TG tile: 144B breaks 8-way bank conflicts

#ifndef LOOPY_EXL3_NAX_REG

// ---------------------------------------------------------------------------
// Portable Metal 4.0 NAX Tile Kernel (iOS/macOS 26.0+)
// ---------------------------------------------------------------------------

template <uint K2, uint M_TILE>
inline void exl3_nax_tile_body(
    device const uint* wire,
    device const half* sv,
    device half* x_rot_h,
    device const float* x_pow2,
    device float* out,
    constant Exl3LinearParams& p,
    threadgroup half* st,
    uint rb,
    uint tok0,
    uint sgid,
    uint lane)
{
    constexpr auto desc = matmul2d_descriptor(
        M_TILE, EXL3_NAX_R, EXL3_NAX_KC, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    typedef extents<int, EXL3_NAX_KC, M_TILE> EA;
    typedef extents<int, EXL3_NAX_KC, EXL3_NAX_R> EB;
    typedef tensor<device half, EA, tensor_inline> TA;
    typedef tensor<threadgroup half, EB, tensor_inline> TB;
    const array<int, 2> sa = {1, int(p.x_stride)};
    const array<int, 2> sb = {1, int(EXL3_NAX_TILE_LD)};

    auto C = op.template get_destination_cooperative_tensor<TA, TB, float>();
    auto T = op.template get_destination_cooperative_tensor<TA, TB, float>();
    EXL3_UNROLL for (ushort i = 0; i < C.get_capacity(); ++i) {
        C[i] = 0.0f;
        T[i] = 0.0f;
    }

    constexpr uint CHUNK_WORDS = 512u * K2;
    constexpr uint TILE_WORDS = 4u * K2;
    constexpr uint STRIP_WORDS = 64u * K2;
    const uint g = lane >> 2;
    const uint q = lane & 3u;
    const Exl3LaneMap lm = exl3_make_lane_map<K2>(lane);
    threadgroup half* tile = st + sgid * (EXL3_NAX_R * EXL3_NAX_TILE_LD);

    for (uint kb = 0u; kb < p.n_kb; ++kb) {
        device const uint* strip_ptr =
            wire + (ulong(rb) * ulong(p.n_kb) + ulong(kb)) * ulong(CHUNK_WORDS) + ulong(sgid) * ulong(STRIP_WORDS);

        EXL3_UNROLL for (uint qk = 0u; qk < 4u; ++qk) {
            device const uint* qtr_ptr = strip_ptr + qk * 4u * TILE_WORDS;
            EXL3_UNROLL for (uint ks_in = 0u; ks_in < 4u; ++ks_in) {
                half2 v[4];
                exl3_decode_k16_direct<K2>(qtr_ptr + ks_in * TILE_WORDS, lm, v);
                uint c_base = ks_in * 16u + 2u * q;
                *(threadgroup half2*)(tile + g * EXL3_NAX_TILE_LD + c_base) = v[0];
                *(threadgroup half2*)(tile + g * EXL3_NAX_TILE_LD + c_base + 8u) = v[1];
                *(threadgroup half2*)(tile + (g + 8u) * EXL3_NAX_TILE_LD + c_base) = v[2];
                *(threadgroup half2*)(tile + (g + 8u) * EXL3_NAX_TILE_LD + c_base + 8u) = v[3];
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);
            TA A(x_rot_h + tok0 * p.x_stride + kb * 256u + qk * EXL3_NAX_KC, EA(), sa);
            TB B(tile, EB(), sb);
            op.run(A, B, T);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        EXL3_UNROLL for (ushort i = 0; i < C.get_capacity(); ++i) {
            if (C.is_valid_element(i)) {
                auto ix = C.get_multidimensional_index(i);
                float pw = x_pow2[(tok0 + uint(ix[1])) * p.n_kb + kb];
                C[i] = fma(T[i], pw, C[i]);
            }
            T[i] = 0.0f;
        }
    }

    // Wait until all 8 simdgroups finish reading `st`, then alias `y_tg` onto the same TG buffer
    // (total TG memory = max(18432, M_TILE * 128 * 4) = 18432 B <= 32 KB even for M_TILE = 32!).
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* y_tg = (threadgroup float*)st;

    // Scatter C into y_tg[M_TILE][128], then all 8 simdgroups run FWHT128 + sv in parallel.
    EXL3_UNROLL for (ushort i = 0; i < C.get_capacity(); ++i) {
        if (!C.is_valid_element(i)) continue;
        auto ix = C.get_multidimensional_index(i);
        uint r_loc = uint(ix[0]);
        uint t_loc = uint(ix[1]);
        y_tg[t_loc * 128u + sgid * 16u + r_loc] = C[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint live = min(M_TILE, p.n_tok - tok0);
    for (uint t_base = 0u; t_base < live; t_base += 8u) {
        uint tl = t_base + sgid;
        if (tl < live) {
            exl3_epilogue_had128_sv_store(
                y_tg + tl * 128u, sv, out + (tok0 + tl) * p.out_stride, rb * 128u, p.rows, lane);
        }
    }
}

// Grid: [padded_rows / 128, ceil(n_tok / M_TILE), 1], Threads: [256, 1, 1].
// Threadgroup(0): 8 * 16 * 72 * 2 = 18432 bytes (st during K loop, aliased as y_tg[M_TILE][128] in epilogue).
kernel void exl3_nax_tile(
    device const uint* wire [[buffer(0)]],
    device const half* sv [[buffer(1)]],
    device half* x_rot_h [[buffer(2)]],
    device const float* x_pow2 [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant Exl3LinearParams& p [[buffer(5)]],
    threadgroup half* st [[threadgroup(0)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint m_span = (FC_N_TOK == 8u) ? 8u : ((FC_N_TOK == 32u) ? 32u : 16u);
    uint rb = tgp.x;
    uint tok0 = tgp.y * m_span;
    if (rb * 128u >= p.padded_rows || tok0 >= p.n_tok) return;

#define EXL3_NAX_TILE_CALL(K2)                                                                                \
    if (FC_N_TOK == 8u) exl3_nax_tile_body<K2, 8u>(wire, sv, x_rot_h, x_pow2, out, p, st, rb, tok0, sgid, lane);   \
    else if (FC_N_TOK == 32u) exl3_nax_tile_body<K2, 32u>(wire, sv, x_rot_h, x_pow2, out, p, st, rb, tok0, sgid, lane); \
    else exl3_nax_tile_body<K2, 16u>(wire, sv, x_rot_h, x_pow2, out, p, st, rb, tok0, sgid, lane);
    EXL3_SWITCH_K2(EXL3_NAX_TILE_CALL)
#undef EXL3_NAX_TILE_CALL
}

#else  // LOOPY_EXL3_NAX_REG

// ---------------------------------------------------------------------------
// Direct Register-Decode Metal 4.0 NAX Kernel (iOS/macOS 26.2+)
// ---------------------------------------------------------------------------
// Right-operand lane layout (same as q4q_nax_reg, verified at startup by Exl3Nax::detect):
//   g_nax = (lane & 1) + 2 * ((lane >> 3) & 1)   in 0..3 (columns 4*g_nax .. 4*g_nax + 3)
//   y_nax = ((lane >> 1) & 3) + 4 * (lane >> 4)  in 0..7 (rows y_nax and y_nax + 8)
// For each 16x16 tile kt in 0..3 (which equals EXL3 ks_in = kt since x_rot_h is unpermuted!):
//   B[(2*kt + 0)*4 + 0..3] = row y_nax,     cols 16*kt + 4*g_nax + 0..3
//   B[(2*kt + 1)*4 + 0..3] = row y_nax + 8, cols 16*kt + 4*g_nax + 0..3
// In EXL3 tile kt, those exact 8 weights come from e0 = (y_nax << 2) | ((g_nax & 1) << 1)
// and e1 = e0 + 1, with t_col = g_nax >> 1! ZERO weight staging in threadgroup memory!

template <uint K2, uint M_TILE>
inline void exl3_nax_reg_accum(
    device const uint* wire,
    device half* x_rot_h,
    device const float* x_pow2,
    uint rb,
    uint n_kb,
    uint x_stride,
    uint tok0,
    uint strip,
    uint lane,
    thread float4 (&C)[M_TILE / 8u])
{
    // For M_TILE == 64 (prefill tile), reuse the SAME decoded weight cooperative tensor `B`
    // across two 32x16x64 matmul2d passes (2x fewer DRAM weight reads & trellis decodes vs M=32,
    // 4x fewer vs M=16!), avoiding M=64 descriptor register spills on Apple10+.
    constexpr uint SUB_M = (M_TILE == 64u) ? 32u : M_TILE;
    constexpr uint N_SUB = M_TILE / SUB_M;
    constexpr uint SUB_NM = SUB_M >> 3;
    constexpr uint NM = M_TILE >> 3;

    constexpr auto desc = matmul2d_descriptor(
        SUB_M, EXL3_NAX_R, EXL3_NAX_KC, false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    typedef extents<int, EXL3_NAX_KC, SUB_M> EA;
    typedef tensor<device half, EA, tensor_inline> TA;
    const array<int, 2> sa = {1, int(x_stride)};
    auto B = op.template get_right_input_cooperative_tensor<half, half, float>();
    typedef remove_addrspace_t<decltype(B)> TB;
    auto D = op.template get_destination_cooperative_tensor<TA, TB, float>();

    constexpr uint CHUNK_WORDS = 512u * K2;
    constexpr uint TILE_WORDS = 4u * K2;
    constexpr uint STRIP_WORDS = 64u * K2;
    const uint g_nax = (lane & 1u) + 2u * ((lane >> 3) & 1u);
    const uint y_nax = ((lane >> 1) & 3u) + 4u * (lane >> 4);
    const uint t_col = g_nax >> 1;
    const uint e0 = (y_nax << 2) | ((g_nax & 1u) << 1);
    const Exl3LaneMap lm0 = exl3_make_lane_map_col<K2>(e0, t_col);
    const Exl3LaneMap lm1 = exl3_make_lane_map_col<K2>(e0 + 1u, t_col);

    EXL3_UNROLL for (uint m = 0u; m < NM; ++m) C[m] = float4(0.0f);

    device const uint* strip_ptr =
        wire + ulong(rb) * ulong(n_kb) * ulong(CHUNK_WORDS) + ulong(strip) * ulong(STRIP_WORDS);

    for (uint kb = 0u; kb < n_kb; ++kb) {
        float4 T[NM];
        EXL3_UNROLL for (uint m = 0u; m < NM; ++m) T[m] = float4(0.0f);

        // Mirror `q4q_nax.metal`: unroll `qk` only for M_TILE <= 16; disable unroll for M=32/64
        // so Apple10 NAX keeps high simdgroup occupancy with zero register spills!
        if (M_TILE <= 16u) {
            EXL3_UNROLL for (uint qk = 0u; qk < 4u; ++qk) {
                device const uint* qtr_ptr = strip_ptr + qk * 4u * TILE_WORDS;
                EXL3_UNROLL for (uint kt = 0u; kt < 4u; ++kt) {
                    device const uint* tp = qtr_ptr + kt * TILE_WORDS;
                    half2 v0, v2, v1, v3;
                    exl3_decode_k16_colpair_direct<K2>(tp, lm0, v0, v2);
                    exl3_decode_k16_colpair_direct<K2>(tp, lm1, v1, v3);
                    B[(2u * kt + 0u) * 4u + 0u] = v0.x;
                    B[(2u * kt + 0u) * 4u + 1u] = v0.y;
                    B[(2u * kt + 0u) * 4u + 2u] = v1.x;
                    B[(2u * kt + 0u) * 4u + 3u] = v1.y;
                    B[(2u * kt + 1u) * 4u + 0u] = v2.x;
                    B[(2u * kt + 1u) * 4u + 1u] = v2.y;
                    B[(2u * kt + 1u) * 4u + 2u] = v3.x;
                    B[(2u * kt + 1u) * 4u + 3u] = v3.y;
                }
                TA A(x_rot_h + tok0 * x_stride + kb * 256u + qk * EXL3_NAX_KC, EA(), sa);
                op.run(A, B, D);
                EXL3_UNROLL for (uint m = 0u; m < SUB_NM; ++m) {
                    T[m] += float4(D[4u * m], D[4u * m + 1u], D[4u * m + 2u], D[4u * m + 3u]);
                }
            }
        } else {
            _Pragma("clang loop unroll(disable)") for (uint qk = 0u; qk < 4u; ++qk) {
                device const uint* qtr_ptr = strip_ptr + qk * 4u * TILE_WORDS;
                EXL3_UNROLL for (uint kt = 0u; kt < 4u; ++kt) {
                    device const uint* tp = qtr_ptr + kt * TILE_WORDS;
                    half2 v0, v2, v1, v3;
                    exl3_decode_k16_colpair_direct<K2>(tp, lm0, v0, v2);
                    exl3_decode_k16_colpair_direct<K2>(tp, lm1, v1, v3);
                    B[(2u * kt + 0u) * 4u + 0u] = v0.x;
                    B[(2u * kt + 0u) * 4u + 1u] = v0.y;
                    B[(2u * kt + 0u) * 4u + 2u] = v1.x;
                    B[(2u * kt + 0u) * 4u + 3u] = v1.y;
                    B[(2u * kt + 1u) * 4u + 0u] = v2.x;
                    B[(2u * kt + 1u) * 4u + 1u] = v2.y;
                    B[(2u * kt + 1u) * 4u + 2u] = v3.x;
                    B[(2u * kt + 1u) * 4u + 3u] = v3.y;
                }
                EXL3_UNROLL for (uint sb = 0u; sb < N_SUB; ++sb) {
                    TA A(x_rot_h + (tok0 + sb * SUB_M) * x_stride + kb * 256u + qk * EXL3_NAX_KC, EA(), sa);
                    op.run(A, B, D);
                    EXL3_UNROLL for (uint m = 0u; m < SUB_NM; ++m) {
                        T[sb * SUB_NM + m] += float4(D[4u * m], D[4u * m + 1u], D[4u * m + 2u], D[4u * m + 3u]);
                    }
                }
            }
        }

        EXL3_UNROLL for (uint m = 0u; m < NM; ++m) {
            float pw = x_pow2[(tok0 + y_nax + 8u * m) * n_kb + kb];
            C[m] = fma(T[m], pw, C[m]);
        }
        strip_ptr += CHUNK_WORDS;
    }
}

template <uint K2, uint M_TILE>
inline void exl3_nax_reg_body(
    device const uint* wire,
    device const half* sv,
    device half* x_rot_h,
    device const float* x_pow2,
    device float* out,
    constant Exl3LinearParams& p,
    threadgroup float* y_tg,
    uint rb,
    uint tok0,
    uint sgid,
    uint lane)
{
    constexpr uint NM = M_TILE >> 3;
    constexpr uint SLICE_M = (M_TILE > 32u) ? 32u : M_TILE;
    constexpr uint SLICE_NM = SLICE_M >> 3;
    constexpr uint N_SLICES = M_TILE / SLICE_M;
    const uint g_nax = (lane & 1u) + 2u * ((lane >> 3) & 1u);
    const uint y_nax = ((lane >> 1) & 3u) + 4u * (lane >> 4);
    float4 C[NM];
    exl3_nax_reg_accum<K2, M_TILE>(wire, x_rot_h, x_pow2, rb, p.n_kb, p.x_stride, tok0, sgid, lane, C);

    // Scatter C in slices of <= 32 tokens into y_tg[SLICE_M][128] (<= 16 KB TG even at M=64!),
    // then run FWHT128 + sv across all 8 simdgroups in parallel.
    EXL3_UNROLL for (uint s = 0u; s < N_SLICES; ++s) {
        uint s_tok0 = tok0 + s * SLICE_M;
        if (s_tok0 >= p.n_tok) break;
        if (s > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        EXL3_UNROLL for (uint m = 0u; m < SLICE_NM; ++m) {
            uint t_loc = y_nax + 8u * m;
            *(threadgroup float4*)(y_tg + t_loc * 128u + sgid * 16u + 4u * g_nax) = C[s * SLICE_NM + m];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint live = min(SLICE_M, p.n_tok - s_tok0);
        for (uint t_base = 0u; t_base < live; t_base += 8u) {
            uint tl = t_base + sgid;
            if (tl < live) {
                exl3_epilogue_had128_sv_store(
                    y_tg + tl * 128u, sv, out + (s_tok0 + tl) * p.out_stride, rb * 128u, p.rows, lane);
            }
        }
    }
}

// Grid: [padded_rows / 128, ceil(n_tok / M_TILE), 1], Threads: [256, 1, 1].
// Threadgroup(0): min(M_TILE, 32) * 128 * 4 bytes (4 KB for M=8, 8 KB for M=16, 16 KB for M=32/64).
kernel void exl3_nax_reg(
    device const uint* wire [[buffer(0)]],
    device const half* sv [[buffer(1)]],
    device half* x_rot_h [[buffer(2)]],
    device const float* x_pow2 [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant Exl3LinearParams& p [[buffer(5)]],
    threadgroup float* y_tg [[threadgroup(0)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint m_span = (FC_N_TOK == 8u) ? 8u : ((FC_N_TOK == 32u) ? 32u : ((FC_N_TOK == 64u) ? 64u : 16u));
    uint rb = tgp.x;
    uint tok0 = tgp.y * m_span;
    if (rb * 128u >= p.padded_rows || tok0 >= p.n_tok) return;

#define EXL3_NAX_REG_CALL(K2)                                                                                \
    if (FC_N_TOK == 8u) exl3_nax_reg_body<K2, 8u>(wire, sv, x_rot_h, x_pow2, out, p, y_tg, rb, tok0, sgid, lane);   \
    else if (FC_N_TOK == 32u) exl3_nax_reg_body<K2, 32u>(wire, sv, x_rot_h, x_pow2, out, p, y_tg, rb, tok0, sgid, lane); \
    else if (FC_N_TOK == 64u) exl3_nax_reg_body<K2, 64u>(wire, sv, x_rot_h, x_pow2, out, p, y_tg, rb, tok0, sgid, lane); \
    else exl3_nax_reg_body<K2, 16u>(wire, sv, x_rot_h, x_pow2, out, p, y_tg, rb, tok0, sgid, lane);
    EXL3_SWITCH_K2(EXL3_NAX_REG_CALL)
#undef EXL3_NAX_REG_CALL
}

// Fused Gate + Up + SwiGLU on Metal 4 NAX Reg (independent rates & independent x_rot_gate / x_rot_up).
// Keeps total TG memory <= 24 KB for ALL M_TILE in {8, 16, 32, 64} by slicing `work_tg` to
// SLICE_M <= 16 (<= 8 KB) and storing post-FWHT `silu(gv)` in full FP32 (`<= 16 KB`) for
// M_TILE <= 32 (exact FP32 parity with T=1 GEMV for all verify batches!) and `half` (`16 KB`)
// for M_TILE == 64 (prefill).
template <uint M_TILE>
inline void exl3_nax_reg_gate_up_swiglu_body(
    device const uint* w_gate,
    device const half* sv_gate,
    device half* x_rot_gate_h,
    device const float* x_pow2_gate,
    device const uint* w_up,
    device const half* sv_up,
    device half* x_rot_up_h,
    device const float* x_pow2_up,
    device float* out,
    constant Exl3GateUpParams& p,
    threadgroup half* yg_h_tg,
    threadgroup float* work_tg,
    uint rb,
    uint tok0,
    uint sgid,
    uint lane)
{
    constexpr uint NM = M_TILE >> 3;
    constexpr uint SLICE_M = (M_TILE > 16u) ? 16u : M_TILE;
    constexpr uint SLICE_NM = SLICE_M >> 3;
    constexpr uint N_SLICES = M_TILE / SLICE_M;
    constexpr bool YG_FP32 = (M_TILE <= 32u);
    threadgroup float* yg_f_tg = (threadgroup float*)yg_h_tg;
    const uint g_nax = (lane & 1u) + 2u * ((lane >> 3) & 1u);
    const uint y_nax = ((lane >> 1) & 3u) + 4u * (lane >> 4);
    const uint row0 = rb * 128u;
    const uint c = 4u * lane;
    const uint r = row0 + c;
    float4 acc[NM];

#define EXL3_NAX_GU_GATE(K2) \
    exl3_nax_reg_accum<K2, M_TILE>(w_gate, x_rot_gate_h, x_pow2_gate, rb, p.n_kb, p.x_stride, tok0, sgid, lane, acc);
    EXL3_SWITCH_K2(EXL3_NAX_GU_GATE)
#undef EXL3_NAX_GU_GATE

    // Phase 1: FP32 FWHT128 + sv_gate + silu(gv) -> store float4 (M<=32) or half4 (M=64) into yg_tg (<= 16 KB).
    const float4 svg = float4(*(device const half4*)(sv_gate + row0 + c));
    EXL3_UNROLL for (uint s = 0u; s < N_SLICES; ++s) {
        uint s_tok0 = tok0 + s * SLICE_M;
        if (s_tok0 >= p.n_tok) break;
        if (s > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        EXL3_UNROLL for (uint m = 0u; m < SLICE_NM; ++m) {
            uint t_loc = y_nax + 8u * m;
            *(threadgroup float4*)(work_tg + t_loc * 128u + sgid * 16u + 4u * g_nax) = acc[s * SLICE_NM + m];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint live = min(SLICE_M, p.n_tok - s_tok0);
        for (uint t_base = 0u; t_base < live; t_base += 8u) {
            uint tl = t_base + sgid;
            if (tl < live) {
                threadgroup const float* pg = work_tg + tl * 128u + c;
                float vg[4] = { pg[0], pg[1], pg[2], pg[3] };
                bool sdg = fwht128_4x32_ex(vg, lane, false);
                float4 gv = float4(vg[0] * svg.x, vg[1] * svg.y, vg[2] * svg.z, vg[3] * svg.w) * (sdg ? 1024.0f : 1.0f);
                float4 sg = gv / (1.0f + exp(-gv));
                uint yg_off = (s * SLICE_M + tl) * 128u + c;
                if (YG_FP32) {
                    *(threadgroup float4*)(yg_f_tg + yg_off) = sg;
                } else {
                    *(threadgroup half4*)(yg_h_tg + yg_off) = half4(sg);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#define EXL3_NAX_GU_UP(K2) \
    exl3_nax_reg_accum<K2, M_TILE>(w_up, x_rot_up_h, x_pow2_up, rb, p.n_kb, p.x_stride, tok0, sgid, lane, acc);
    EXL3_SWITCH_K2_OF(FC_QUANT_TYPE_2, EXL3_NAX_GU_UP)
#undef EXL3_NAX_GU_UP

    // Phase 2: FP32 FWHT128 + sv_up, fuse multiply with silu(gv) from yg_tg, store float4.
    const float4 svu = float4(*(device const half4*)(sv_up + row0 + c));
    EXL3_UNROLL for (uint s = 0u; s < N_SLICES; ++s) {
        uint s_tok0 = tok0 + s * SLICE_M;
        if (s_tok0 >= p.n_tok) break;
        if (s > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        EXL3_UNROLL for (uint m = 0u; m < SLICE_NM; ++m) {
            uint t_loc = y_nax + 8u * m;
            *(threadgroup float4*)(work_tg + t_loc * 128u + sgid * 16u + 4u * g_nax) = acc[s * SLICE_NM + m];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint live = min(SLICE_M, p.n_tok - s_tok0);
        for (uint t_base = 0u; t_base < live; t_base += 8u) {
            uint tl = t_base + sgid;
            if (tl < live) {
                threadgroup const float* pu = work_tg + tl * 128u + c;
                float vu[4] = { pu[0], pu[1], pu[2], pu[3] };
                bool sdu = fwht128_4x32_ex(vu, lane, false);
                float4 uv = float4(vu[0] * svu.x, vu[1] * svu.y, vu[2] * svu.z, vu[3] * svu.w) * (sdu ? 1024.0f : 1.0f);
                uint yg_off = (s * SLICE_M + tl) * 128u + c;
                float4 sg = YG_FP32
                    ? *(threadgroup const float4*)(yg_f_tg + yg_off)
                    : float4(*(threadgroup const half4*)(yg_h_tg + yg_off));
                float4 ov = sg * uv;
                device float* dst = out + (s_tok0 + tl) * p.out_stride;
                if (r + 4u <= p.rows) {
                    *(device float4*)(dst + r) = ov;
                } else {
                    if (r < p.rows) dst[r] = ov.x;
                    if (r + 1u < p.rows) dst[r + 1u] = ov.y;
                    if (r + 2u < p.rows) dst[r + 2u] = ov.z;
                    if (r + 3u < p.rows) dst[r + 3u] = ov.w;
                }
            }
        }
    }
}

// Grid: [padded_rows / 128, ceil(n_tok / M_TILE), 1], Threads: [256, 1, 1].
// Threadgroup(0): 4 / 8 / 16 / 16 KB (FP32 yg_tg for M=8/16/32, FP16 yg_h_tg for M=64).
// Threadgroup(1): min(M_TILE, 16) * 128 * 4 bytes (work_tg: 4 / 8 / 8 / 8 KB -> total <= 24 KB!).
kernel void exl3_nax_reg_gate_up_swiglu(
    device const uint* w_gate [[buffer(0)]],
    device const half* sv_gate [[buffer(1)]],
    device half* x_rot_gate_h [[buffer(2)]],
    device const float* x_pow2_gate [[buffer(3)]],
    device const uint* w_up [[buffer(4)]],
    device const half* sv_up [[buffer(5)]],
    device half* x_rot_up_h [[buffer(6)]],
    device const float* x_pow2_up [[buffer(7)]],
    device float* out [[buffer(8)]],
    constant Exl3GateUpParams& p [[buffer(9)]],
    threadgroup half* yg_h_tg [[threadgroup(0)]],
    threadgroup float* work_tg [[threadgroup(1)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint m_span = (FC_N_TOK == 8u) ? 8u : ((FC_N_TOK == 32u) ? 32u : ((FC_N_TOK == 64u) ? 64u : 16u));
    uint rb = tgp.x;
    uint tok0 = tgp.y * m_span;
    if (rb * 128u >= p.padded_rows || tok0 >= p.n_tok) return;

    if (FC_N_TOK == 8u) {
        exl3_nax_reg_gate_up_swiglu_body<8u>(
            w_gate, sv_gate, x_rot_gate_h, x_pow2_gate,
            w_up, sv_up, x_rot_up_h, x_pow2_up,
            out, p, yg_h_tg, work_tg, rb, tok0, sgid, lane);
    } else if (FC_N_TOK == 32u) {
        exl3_nax_reg_gate_up_swiglu_body<32u>(
            w_gate, sv_gate, x_rot_gate_h, x_pow2_gate,
            w_up, sv_up, x_rot_up_h, x_pow2_up,
            out, p, yg_h_tg, work_tg, rb, tok0, sgid, lane);
    } else if (FC_N_TOK == 64u) {
        exl3_nax_reg_gate_up_swiglu_body<64u>(
            w_gate, sv_gate, x_rot_gate_h, x_pow2_gate,
            w_up, sv_up, x_rot_up_h, x_pow2_up,
            out, p, yg_h_tg, work_tg, rb, tok0, sgid, lane);
    } else {
        exl3_nax_reg_gate_up_swiglu_body<16u>(
            w_gate, sv_gate, x_rot_gate_h, x_pow2_gate,
            w_up, sv_up, x_rot_up_h, x_pow2_up,
            out, p, yg_h_tg, work_tg, rb, tok0, sgid, lane);
    }
}

#endif  // LOOPY_EXL3_NAX_REG
