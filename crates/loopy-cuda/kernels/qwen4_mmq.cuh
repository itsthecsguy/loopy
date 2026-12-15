// Qwen4 fused dequant + tensor-core GEMM for prefill (n_tok > 16).
//
// Replaces "dequantize the whole matrix to FP16 in global memory, then cuBLAS" with one kernel that
// dequantizes a 64-row x 256-col weight tile straight into shared memory and runs mma.m16n8k16 on it.
// The MoE variants read the expert-sorted plan on the device, so no host sync is needed per layer.
//
// Included from qwen4_quant.cu (same translation unit: shares Qwen4MoePlan, Half2U32 and the
// Q4_K / Q6_K / Q8_0 / Q4_0 unpack helpers).

#pragma once

namespace qwen4_mmq {

constexpr uint32_t BM = 64;          // weight rows per CTA
constexpr uint32_t BK = 256;         // K elements per step (one Q4_K / Q6_K super-block)
constexpr uint32_t LDS = BK + 8;     // padded smem row stride in halfs (528 B -> conflict-free ldmatrix)
constexpr uint32_t THREADS = 128;

enum Mode : int {
    MODE_DENSE = 0,   // out[t * n_rows + r] (f32)
    MODE_MOE_GU = 1,  // inter_f16[p * moe_ff + r] = silu(gate) * up
    MODE_MOE_DOWN = 2 // slot_out[pair_slot_idx[p] * d + r] (f32)
};

struct WDesc {
    int qtype;
    const void* p0;
    const void* p1;
    const void* p2;
    const void* p3;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async_16(void* smem_dst, const void* gmem_src, bool valid) {
    const uint32_t s = smem_u32(smem_dst);
    const int src_bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(gmem_src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_all;\n" ::);
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}

// Dequantize 16 consecutive "lanes" worth of one 256-element K chunk of weight row `row_g`
// (row index counted across experts, so expert e row r is e * rows + r) into `dst` (a padded smem row).
// Each call handles one lane16 in 0..15; 16 calls cover the full chunk. Output element positions
// mirror the global dequant kernels above, so numerics match the cuBLAS prefill path exactly.
__device__ __forceinline__ void dequant_chunk_lane(
    const WDesc& w, size_t row_g, uint32_t n_cols, uint32_t kb, uint32_t lane16, __half* dst
) {
    if (w.qtype == LOOPY_QTYPE_Q4_K) {
        const size_t nb = n_cols / 256u;
        const size_t blk = row_g * nb + kb;
        const uint32_t g = lane16 >> 2;
        const uint32_t c = lane16 & 3u;
        const uint4 scdm = __ldg(&reinterpret_cast<const uint4*>(w.p1)[blk]);
        const uint2 qpair = __ldg(&reinterpret_cast<const uint2*>(reinterpret_cast<const uint4*>(w.p0) + blk * 8u)[lane16]);
        Half2U32 dm;
        dm.u32 = scdm.w;
        float d1, min1, d2, min2;
        qwen4_unpack_q4_k_group_scales(
            scdm.x, scdm.y, scdm.z, g, dm.h2, d1, min1, d2, min2
        );
        const __half2 d1_h2 = __floats2half2_rn(d1, d1);
        const __half2 nm1_h2 = __floats2half2_rn(-min1, -min1);
        const __half2 d2_h2 = __floats2half2_rn(d2, d2);
        const __half2 nm2_h2 = __floats2half2_rn(-min2, -min2);
        const uint2 lo0 = qwen4_pack_u4x4_f16(qpair.x & 0x0F0F0F0Fu, d1_h2, nm1_h2);
        const uint2 lo1 = qwen4_pack_u4x4_f16(qpair.y & 0x0F0F0F0Fu, d1_h2, nm1_h2);
        const uint2 hi0 = qwen4_pack_u4x4_f16((qpair.x >> 4) & 0x0F0F0F0Fu, d2_h2, nm2_h2);
        const uint2 hi1 = qwen4_pack_u4x4_f16((qpair.y >> 4) & 0x0F0F0F0Fu, d2_h2, nm2_h2);
        const uint32_t e0 = g * 64u + c * 8u;
        *reinterpret_cast<uint4*>(dst + e0) = make_uint4(lo0.x, lo0.y, lo1.x, lo1.y);
        *reinterpret_cast<uint4*>(dst + e0 + 32u) = make_uint4(hi0.x, hi0.y, hi1.x, hi1.y);
    } else if (w.qtype == LOOPY_QTYPE_Q6_K) {
        const size_t nb = n_cols / 256u;
        const size_t blk = row_g * nb + kb;
        const uint32_t half_idx = lane16 >> 3;
        const uint32_t k = lane16 & 7u;
        __half2 wh[8];
        float s0, s2, s4, s6;
        unpack_q6_k_halfwarp_h2(
            reinterpret_cast<const uint8_t*>(w.p0) + blk * 128u,
            reinterpret_cast<const uint8_t*>(w.p1) + blk * 64u,
            reinterpret_cast<const int8_t*>(w.p2) + blk * 16u,
            lane16, wh, s0, s2, s4, s6
        );
        const float d = __half2float(__ldg(&reinterpret_cast<const __half*>(w.p3)[blk]));
        const __half2 ds0 = __floats2half2_rn(d * s0, d * s0);
        const __half2 ds2 = __floats2half2_rn(d * s2, d * s2);
        const __half2 ds4 = __floats2half2_rn(d * s4, d * s4);
        const __half2 ds6 = __floats2half2_rn(d * s6, d * s6);
        const uint32_t e0 = half_idx * 128u + k * 4u;
        Half2U32 a, b;
        a.h2 = __hmul2(wh[0], ds0); b.h2 = __hmul2(wh[1], ds0); *reinterpret_cast<uint2*>(dst + e0)       = make_uint2(a.u32, b.u32);
        a.h2 = __hmul2(wh[2], ds2); b.h2 = __hmul2(wh[3], ds2); *reinterpret_cast<uint2*>(dst + e0 + 32u) = make_uint2(a.u32, b.u32);
        a.h2 = __hmul2(wh[4], ds4); b.h2 = __hmul2(wh[5], ds4); *reinterpret_cast<uint2*>(dst + e0 + 64u) = make_uint2(a.u32, b.u32);
        a.h2 = __hmul2(wh[6], ds6); b.h2 = __hmul2(wh[7], ds6); *reinterpret_cast<uint2*>(dst + e0 + 96u) = make_uint2(a.u32, b.u32);
    } else if (w.qtype == LOOPY_QTYPE_Q8_0) {
        const size_t u4_per_row = n_cols / 16u;
        const size_t src_u4 = row_g * u4_per_row + static_cast<size_t>(kb) * 16u + lane16;
        const __half2 d2 = __half2half2(__ldg(&reinterpret_cast<const __half*>(w.p1)[src_u4 >> 1]));
        const uint4 q = __ldg(&reinterpret_cast<const uint4*>(w.p0)[src_u4]);
        const uint2 a = qwen4_s8x4_to_h2u2_scaled(q.x, d2);
        const uint2 b = qwen4_s8x4_to_h2u2_scaled(q.y, d2);
        const uint2 cv = qwen4_s8x4_to_h2u2_scaled(q.z, d2);
        const uint2 e = qwen4_s8x4_to_h2u2_scaled(q.w, d2);
        const uint32_t e0 = lane16 * 16u;
        *reinterpret_cast<uint4*>(dst + e0)      = make_uint4(a.x, a.y, b.x, b.y);
        *reinterpret_cast<uint4*>(dst + e0 + 8u) = make_uint4(cv.x, cv.y, e.x, e.y);
    } else if (w.qtype == LOOPY_QTYPE_Q4_0) {
        const size_t words_per_row = n_cols / 8u;
#pragma unroll
        for (uint32_t j = 0; j < 2u; ++j) {
            const uint32_t wl = lane16 * 2u + j;
            const size_t src_word = row_g * words_per_row + static_cast<size_t>(kb) * 32u + wl;
            const uint32_t word = __ldg(&reinterpret_cast<const uint32_t*>(w.p0)[src_word]);
            const __half2 d2 = __half2half2(__ldg(&reinterpret_cast<const __half*>(w.p1)[src_word >> 2]));
            Half2U32 h0, h1, h2, h3;
            h0.h2 = __hmul2(lop3_unpack_q4_pair_bias(word), d2);
            h1.h2 = __hmul2(lop3_unpack_q4_pair_bias(word >> 4), d2);
            h2.h2 = __hmul2(lop3_unpack_q4_pair_bias(word >> 8), d2);
            h3.h2 = __hmul2(lop3_unpack_q4_pair_bias(word >> 12), d2);
            *reinterpret_cast<uint4*>(dst + wl * 8u) = make_uint4(h0.u32, h1.u32, h2.u32, h3.u32);
        }
    }
}

// Q4_K / Q6_K chunk split into a raw global load and a dequant-to-smem step, so the K loop can
// prefetch the next chunk's bytes into registers while tensor cores work on the current one.
// raw_store reproduces dequant_chunk_lane's math exactly for both types.
// Q4_K: v0,v1 = quants, v2..v4 = packed scales, v5 = d/dmin half2.
// Q6_K: v0,v1 = ql words, v2 = qh word, v3,v4 = scale words, v5 = d (low 16 bits).
struct WRaw {
    uint32_t v[6];
};

template <int QT>
__device__ __forceinline__ void raw_load(
    const WDesc& w, size_t row_g, uint32_t n_cols, uint32_t kb, uint32_t lane16, WRaw& r
) {
    const size_t nb = n_cols / 256u;
    const size_t blk = row_g * nb + kb;
    if constexpr (QT == LOOPY_QTYPE_Q4_K) {
        const uint4 scdm = __ldg(&reinterpret_cast<const uint4*>(w.p1)[blk]);
        const uint2 q = __ldg(&reinterpret_cast<const uint2*>(reinterpret_cast<const uint4*>(w.p0) + blk * 8u)[lane16]);
        r.v[0] = q.x;
        r.v[1] = q.y;
        r.v[2] = scdm.x;
        r.v[3] = scdm.y;
        r.v[4] = scdm.z;
        r.v[5] = scdm.w;
    } else {
        const uint32_t half_idx = lane16 >> 3;
        const uint32_t k = lane16 & 7u;
        const uint32_t* ql_p = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(w.p0) + blk * 128u + half_idx * 64u);
        const uint32_t* qh_p = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(w.p1) + blk * 64u + half_idx * 32u);
        const uint32_t* sc_p = reinterpret_cast<const uint32_t*>(reinterpret_cast<const int8_t*>(w.p2) + blk * 16u + half_idx * 8u);
        r.v[0] = __ldg(&ql_p[k]);
        r.v[1] = __ldg(&ql_p[k + 8u]);
        r.v[2] = __ldg(&qh_p[k]);
        r.v[3] = __ldg(&sc_p[0]);
        r.v[4] = __ldg(&sc_p[1]);
        r.v[5] = __ldg(&reinterpret_cast<const unsigned short*>(w.p3)[blk]);
    }
}

template <int QT>
__device__ __forceinline__ void raw_store(const WRaw& r, uint32_t lane16, __half* dst) {
    if constexpr (QT == LOOPY_QTYPE_Q4_K) {
        const uint32_t g = lane16 >> 2;
        const uint32_t c = lane16 & 3u;
        Half2U32 dm;
        dm.u32 = r.v[5];
        float d1, min1, d2, min2;
        qwen4_unpack_q4_k_group_scales(r.v[2], r.v[3], r.v[4], g, dm.h2, d1, min1, d2, min2);
        const __half2 d1_h2 = __floats2half2_rn(d1, d1);
        const __half2 nm1_h2 = __floats2half2_rn(-min1, -min1);
        const __half2 d2_h2 = __floats2half2_rn(d2, d2);
        const __half2 nm2_h2 = __floats2half2_rn(-min2, -min2);
        const uint2 lo0 = qwen4_pack_u4x4_f16(r.v[0] & 0x0F0F0F0Fu, d1_h2, nm1_h2);
        const uint2 lo1 = qwen4_pack_u4x4_f16(r.v[1] & 0x0F0F0F0Fu, d1_h2, nm1_h2);
        const uint2 hi0 = qwen4_pack_u4x4_f16((r.v[0] >> 4) & 0x0F0F0F0Fu, d2_h2, nm2_h2);
        const uint2 hi1 = qwen4_pack_u4x4_f16((r.v[1] >> 4) & 0x0F0F0F0Fu, d2_h2, nm2_h2);
        const uint32_t e0 = g * 64u + c * 8u;
        *reinterpret_cast<uint4*>(dst + e0) = make_uint4(lo0.x, lo0.y, lo1.x, lo1.y);
        *reinterpret_cast<uint4*>(dst + e0 + 32u) = make_uint4(hi0.x, hi0.y, hi1.x, hi1.y);
    } else {
        // Same steps as unpack_q6_k_halfwarp_u4 + unpack_q6_k_halfwarp_h2 + dequant_chunk_lane.
        const uint32_t half_idx = lane16 >> 3;
        const uint32_t k = lane16 & 7u;
        const uint32_t sh = (k >> 2) * 8u;
        const uint32_t lo0 = r.v[0], lo1 = r.v[1], h = r.v[2];
        const float s0 = static_cast<float>(static_cast<int8_t>((r.v[3] >> sh) & 0xFFu));
        const float s2 = static_cast<float>(static_cast<int8_t>((r.v[3] >> (16u + sh)) & 0xFFu));
        const float s4 = static_cast<float>(static_cast<int8_t>((r.v[4] >> sh) & 0xFFu));
        const float s6 = static_cast<float>(static_cast<int8_t>((r.v[4] >> (16u + sh)) & 0xFFu));
        const uint32_t u1 = (lo0 & 0x0F0F0F0Fu) | ((h & 0x03030303u) << 4);
        const uint32_t u2 = (lo1 & 0x0F0F0F0Fu) | (((h >> 2) & 0x03030303u) << 4);
        const uint32_t u3 = ((lo0 >> 4) & 0x0F0F0F0Fu) | (((h >> 4) & 0x03030303u) << 4);
        const uint32_t u4 = ((lo1 >> 4) & 0x0F0F0F0Fu) | (((h >> 6) & 0x03030303u) << 4);
        __half2 wh[8];
        q6_u4_to_h2_pair(u1, wh[0], wh[1]);
        q6_u4_to_h2_pair(u2, wh[2], wh[3]);
        q6_u4_to_h2_pair(u3, wh[4], wh[5]);
        q6_u4_to_h2_pair(u4, wh[6], wh[7]);
        __half_raw dr;
        dr.x = static_cast<unsigned short>(r.v[5] & 0xFFFFu);
        const float d = __half2float(__half(dr));
        const __half2 ds0 = __floats2half2_rn(d * s0, d * s0);
        const __half2 ds2 = __floats2half2_rn(d * s2, d * s2);
        const __half2 ds4 = __floats2half2_rn(d * s4, d * s4);
        const __half2 ds6 = __floats2half2_rn(d * s6, d * s6);
        const uint32_t e0 = half_idx * 128u + k * 4u;
        Half2U32 a, b;
        a.h2 = __hmul2(wh[0], ds0); b.h2 = __hmul2(wh[1], ds0); *reinterpret_cast<uint2*>(dst + e0)       = make_uint2(a.u32, b.u32);
        a.h2 = __hmul2(wh[2], ds2); b.h2 = __hmul2(wh[3], ds2); *reinterpret_cast<uint2*>(dst + e0 + 32u) = make_uint2(a.u32, b.u32);
        a.h2 = __hmul2(wh[4], ds4); b.h2 = __hmul2(wh[5], ds4); *reinterpret_cast<uint2*>(dst + e0 + 64u) = make_uint2(a.u32, b.u32);
        a.h2 = __hmul2(wh[6], ds6); b.h2 = __hmul2(wh[7], ds6); *reinterpret_cast<uint2*>(dst + e0 + 96u) = make_uint2(a.u32, b.u32);
    }
}

__device__ __forceinline__ bool qtype_supported(int qt) {
    return qt == LOOPY_QTYPE_Q4_K || qt == LOOPY_QTYPE_Q6_K || qt == LOOPY_QTYPE_Q8_0 || qt == LOOPY_QTYPE_Q4_0;
}

// Map a flat token-tile index onto (active expert slot, tile within that expert) using warp 0.
// Returns false when the tile index is past the real tile count (grid is sized by an upper bound).
__device__ __forceinline__ bool moe_locate_tile(
    const Qwen4MoePlan* __restrict__ plan, uint32_t tile_y, uint32_t bn,
    int32_t* s_info /* [3]: expert slot, pair begin, pair end */
) {
    if (threadIdx.x < 32u) {
        const uint32_t lane = threadIdx.x;
        const int32_t n_act = plan->n_active_experts;
        // Each lane owns 8 consecutive active-expert slots.
        int32_t local_tiles[8];
        int32_t lsum = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int32_t a = static_cast<int32_t>(lane) * 8 + i;
            int32_t t = 0;
            if (a < n_act) {
                const int32_t cnt = plan->expert_offsets[a + 1] - plan->expert_offsets[a];
                t = (cnt + static_cast<int32_t>(bn) - 1) / static_cast<int32_t>(bn);
            }
            local_tiles[i] = t;
            lsum += t;
        }
        int32_t incl = lsum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int32_t v = __shfl_up_sync(0xFFFFFFFFu, incl, off);
            if (static_cast<int32_t>(lane) >= off) incl += v;
        }
        const int32_t excl = incl - lsum;
        const int32_t ty = static_cast<int32_t>(tile_y);
        if (lane == 0u) s_info[0] = -1;
        __syncwarp();
        if (ty >= excl && ty < incl) {
            int32_t run = excl;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (ty < run + local_tiles[i]) {
                    const int32_t a = static_cast<int32_t>(lane) * 8 + i;
                    const int32_t tile_in_e = ty - run;
                    const int32_t pb = plan->expert_offsets[a] + tile_in_e * static_cast<int32_t>(bn);
                    const int32_t pe_full = plan->expert_offsets[a + 1];
                    s_info[0] = a;
                    s_info[1] = pb;
                    s_info[2] = min(pe_full, pb + static_cast<int32_t>(bn));
                    break;
                }
                run += local_tiles[i];
            }
        }
    }
    __syncthreads();
    return s_info[0] >= 0;
}

// BN: tokens (or pairs) per CTA. WARPS_M x WARPS_N = 4 warps.
// PF_QT: weight type whose raw bytes are prefetched one K chunk ahead in registers
// (LOOPY_QTYPE_Q4_K or LOOPY_QTYPE_Q6_K), or -1 for the plain dequant loop. The weights
// must have that type (gate and up both, for MODE_MOE_GU); the launcher checks it.
// PF_QT_UP: for MODE_MOE_GU, the type of the up half (rows BM/2..BM of the tile) when it differs
// from the gate type (e.g. Q4_K gate + Q6_K up); defaults to PF_QT.
// KH: K-chunk split. KH = 2 stages each 256-element chunk as two 128-element halves (dequant lanes
// 0..7 cover elements 0..127 and lanes 8..15 cover 128..255 for every supported type), which halves
// shared memory so two CTAs fit per SM. The MMA order over k16 steps is unchanged, so the results
// are bit-identical to KH = 1.
template <int MODE, uint32_t BN, uint32_t WARPS_M, int PF_QT, int PF_QT_UP = PF_QT, uint32_t KH = 1>
__global__ void __launch_bounds__(THREADS) qwen4_mmq_kernel(
    WDesc w0,                       // dense weight, MoE gate, or MoE down
    WDesc w1,                       // MoE up (MODE_MOE_GU only)
    uint32_t n_rows,                // rows of one matrix (per expert for MoE)
    uint32_t n_cols,                // K
    const __half* __restrict__ x,   // dense: [n_tok, K]; GU: [n_tok, K] gathered by token; DOWN: [pairs, K]
    uint32_t n_tok,                 // dense only
    uint32_t ldo,                   // dense only: output row stride (>= n_rows)
    const Qwen4MoePlan* __restrict__ plan,
    float* __restrict__ out_f32,    // dense out or slot_out
    __half* __restrict__ out_f16,   // GU inter
    const uint2* moe_tiles = nullptr
) {
    constexpr uint32_t WARPS_N = 4u / WARPS_M;
    constexpr uint32_t WTM = BM / WARPS_M;      // warp tile rows
    constexpr uint32_t WTN = BN / WARPS_N;      // warp tile tokens
    constexpr uint32_t MT = WTM / 16u;          // m16 tiles per warp
    constexpr uint32_t NT16 = WTN / 16u;        // 16-token groups per warp (2 n8 tiles each)
    static_assert(MT >= 1 && NT16 >= 1, "bad warp tiling");

    constexpr uint32_t BKE = BK / KH;          // K elements staged per step
    constexpr uint32_t LDSE = BKE + 8u;        // padded smem row stride (halfs)
    constexpr uint32_t LPR = 16u / KH;         // dequant lanes per row per step
    static_assert(KH == 1u || KH == 2u, "KH must be 1 or 2");
    extern __shared__ __align__(16) unsigned char mmq_smem_raw[];
    __half* Ws = reinterpret_cast<__half*>(mmq_smem_raw);             // [BM][LDSE]
    __half* Xs = Ws + BM * LDSE;                                       // [BN][LDSE]
    __shared__ int32_t s_info[3];
    __shared__ int32_t s_row_src[BN];                                  // x row index per local token

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wm = warp % WARPS_M;
    const uint32_t wn = warp / WARPS_M;

    // ---- Resolve the token tile ----
    int32_t expert = 0;
    int32_t p_begin = 0;
    uint32_t tc = 0;  // valid tokens in this tile
    if (MODE == MODE_DENSE) {
        const uint32_t t0 = blockIdx.y * BN;
        if (t0 >= n_tok) return;
        tc = min(BN, n_tok - t0);
        p_begin = static_cast<int32_t>(t0);
        for (uint32_t i = threadIdx.x; i < BN; i += THREADS) s_row_src[i] = static_cast<int32_t>(t0 + i);
    } else if (moe_tiles != nullptr) {
        const uint32_t n_tiles = loopy_ld_act(&moe_tiles[0]).x;
        if (blockIdx.y >= n_tiles) return;
        const uint2 td = loopy_ld_act(&moe_tiles[1u + blockIdx.y]);
        expert = static_cast<int32_t>(td.x);
        p_begin = static_cast<int32_t>(td.y & 0xFFFFFu);
        tc = td.y >> 20;
        for (uint32_t i = threadIdx.x; i < BN; i += THREADS) {
            const int32_t p = p_begin + static_cast<int32_t>(i);
            s_row_src[i] = (i < tc) ? ((MODE == MODE_MOE_GU) ? plan->pair_token_idx[p] : p) : 0;
        }
    } else {
        if (!moe_locate_tile(plan, blockIdx.y, BN, s_info)) return;
        expert = plan->active_expert_ids[s_info[0]];
        p_begin = s_info[1];
        tc = static_cast<uint32_t>(s_info[2] - s_info[1]);
        for (uint32_t i = threadIdx.x; i < BN; i += THREADS) {
            const int32_t p = p_begin + static_cast<int32_t>(i);
            s_row_src[i] = (i < tc) ? ((MODE == MODE_MOE_GU) ? plan->pair_token_idx[p] : p) : 0;
        }
    }
    __syncthreads();

    // ---- Resolve the weight rows ----
    // GU: local rows 0..31 come from gate rows r0..r0+31, rows 32..63 from up rows r0..r0+31.
    const uint32_t r0 = (MODE == MODE_MOE_GU) ? blockIdx.x * (BM / 2u) : blockIdx.x * BM;
    const size_t expert_row_base = static_cast<size_t>(expert) * n_rows;

    float acc[MT][NT16 * 2][4];
#pragma unroll
    for (uint32_t i = 0; i < MT; ++i)
#pragma unroll
        for (uint32_t j = 0; j < NT16 * 2; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

    const uint32_t n_kb = n_cols / BK;
    // Q4_K / Q6_K weights: prefetch the next K chunk into registers during the current MMAs.
    constexpr uint32_t TASKS = BM * LPR / THREADS;
    constexpr bool pipe = PF_QT >= 0;
    WRaw raw[TASKS];
    bool raw_ok[TASKS];
    auto load_raw = [&](uint32_t kb_next, uint32_t h_next) {
#pragma unroll
        for (uint32_t t = 0; t < TASKS; ++t) {
            const uint32_t task = threadIdx.x + t * THREADS;
            const uint32_t lr = task / LPR;
            const uint32_t l16 = h_next * LPR + task % LPR;
            const WDesc& wd = (MODE == MODE_MOE_GU && lr >= BM / 2u) ? w1 : w0;
            const uint32_t r = (MODE == MODE_MOE_GU) ? (r0 + (lr & (BM / 2u - 1u))) : (r0 + lr);
            raw_ok[t] = r < n_rows;
            if (raw_ok[t]) {
                // t < TASKS / 2 <=> local row < BM / 2 (gate half for MODE_MOE_GU): known at compile time.
                if constexpr (PF_QT_UP != PF_QT) {
                    if (t >= TASKS / 2u) raw_load<PF_QT_UP>(wd, expert_row_base + r, n_cols, kb_next, l16, raw[t]);
                    else raw_load<PF_QT>(wd, expert_row_base + r, n_cols, kb_next, l16, raw[t]);
                } else {
                    raw_load<PF_QT>(wd, expert_row_base + r, n_cols, kb_next, l16, raw[t]);
                }
            }
        }
    };
    if constexpr (pipe) { if (n_kb > 0u) load_raw(0u, 0u); }
    for (uint32_t step = 0; step < n_kb * KH; ++step) {
        const uint32_t kb = step / KH;
        const uint32_t h = step % KH;
        // X tile: BN rows x BKE/8 uint4, async copy (zero-fill past tc).
        for (uint32_t idx = threadIdx.x; idx < BN * (BKE / 8u); idx += THREADS) {
            const uint32_t t = idx / (BKE / 8u);
            const uint32_t c = idx % (BKE / 8u);
            const bool valid = t < tc;
            const __half* src = x + static_cast<size_t>(valid ? s_row_src[t] : 0) * n_cols + kb * BK + h * BKE + c * 8u;
            cp_async_16(Xs + t * LDSE + c * 8u, src, valid);
        }
        // W tile: 64 rows x LPR lanes of dequant work. Row pointers are shifted by -h * BKE so the
        // lanes of half h (which write chunk positions h * BKE .. h * BKE + BKE - 1) land at 0..BKE-1.
        if constexpr (pipe) {
#pragma unroll
            for (uint32_t t = 0; t < TASKS; ++t) {
                const uint32_t task = threadIdx.x + t * THREADS;
                __half* dst = Ws + (task / LPR) * LDSE - h * BKE;
                const uint32_t l16 = h * LPR + task % LPR;
                if (raw_ok[t]) {
                    if constexpr (PF_QT_UP != PF_QT) {
                        if (t >= TASKS / 2u) raw_store<PF_QT_UP>(raw[t], l16, dst);
                        else raw_store<PF_QT>(raw[t], l16, dst);
                    } else {
                        raw_store<PF_QT>(raw[t], l16, dst);
                    }
                } else {
                    *reinterpret_cast<uint4*>(dst + l16 * 16u) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(dst + l16 * 16u + 8u) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
#pragma unroll 1
            for (uint32_t task = threadIdx.x; task < BM * LPR; task += THREADS) {
                const uint32_t lr = task / LPR;
                const uint32_t l16 = h * LPR + task % LPR;
                __half* dst = Ws + lr * LDSE - h * BKE;
                const WDesc& wd = (MODE == MODE_MOE_GU && lr >= BM / 2u) ? w1 : w0;
                const uint32_t r = (MODE == MODE_MOE_GU) ? (r0 + (lr & (BM / 2u - 1u))) : (r0 + lr);
                if (r < n_rows) {
                    dequant_chunk_lane(wd, expert_row_base + r, n_cols, kb, l16, dst);
                } else {
                    *reinterpret_cast<uint4*>(dst + l16 * 16u) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(dst + l16 * 16u + 8u) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        // Keep the unroll pragma and fallback loop inside the braced else.
        // Otherwise nvcc 12.9 can omit the wait in the prefetched specialization.
        cp_async_wait_all();
        __syncthreads();
        if constexpr (pipe) { if (step + 1u < n_kb * KH) load_raw((step + 1u) / KH, (step + 1u) % KH); }

#pragma unroll
        for (uint32_t k16 = 0; k16 < BKE / 16u; ++k16) {
            uint32_t a[MT][4];
#pragma unroll
            for (uint32_t i = 0; i < MT; ++i) {
                const uint32_t row = wm * WTM + i * 16u + (lane & 7u) + ((lane >> 3) & 1u) * 8u;
                const uint32_t col = k16 * 16u + (lane >> 4) * 8u;
                ldmatrix_x4(a[i][0], a[i][1], a[i][2], a[i][3], Ws + row * LDSE + col);
            }
#pragma unroll
            for (uint32_t j = 0; j < NT16; ++j) {
                if (wn * WTN + j * 16u < tc) {
                    uint32_t b0, b1, b2, b3;
                    const uint32_t n = wn * WTN + j * 16u + (lane & 7u) + (lane >> 4) * 8u;
                    const uint32_t col = k16 * 16u + ((lane >> 3) & 1u) * 8u;
                    ldmatrix_x4(b0, b1, b2, b3, Xs + n * LDSE + col);
#pragma unroll
                    for (uint32_t i = 0; i < MT; ++i) {
                        qwen4_mma_m16n8k16_f32(
                            acc[i][2 * j][0], acc[i][2 * j][1], acc[i][2 * j][2], acc[i][2 * j][3],
                            a[i][0], a[i][1], a[i][2], a[i][3], b0, b1,
                            acc[i][2 * j][0], acc[i][2 * j][1], acc[i][2 * j][2], acc[i][2 * j][3]);
                        qwen4_mma_m16n8k16_f32(
                            acc[i][2 * j + 1][0], acc[i][2 * j + 1][1], acc[i][2 * j + 1][2], acc[i][2 * j + 1][3],
                            a[i][0], a[i][1], a[i][2], a[i][3], b2, b3,
                            acc[i][2 * j + 1][0], acc[i][2 * j + 1][1], acc[i][2 * j + 1][2], acc[i][2 * j + 1][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    // ---- Epilogue: stage C in smem as [BM][BN + 1] floats (aliases Ws) ----
    constexpr uint32_t LDC = BN + 1u;
    float* Cs = reinterpret_cast<float*>(mmq_smem_raw);
    const uint32_t gid = lane >> 2;
    const uint32_t tig = lane & 3u;
#pragma unroll
    for (uint32_t i = 0; i < MT; ++i) {
#pragma unroll
        for (uint32_t j = 0; j < NT16 * 2; ++j) {
            const uint32_t row = wm * WTM + i * 16u + gid;
            const uint32_t col = wn * WTN + j * 8u + tig * 2u;
            Cs[row * LDC + col] = acc[i][j][0];
            Cs[row * LDC + col + 1u] = acc[i][j][1];
            Cs[(row + 8u) * LDC + col] = acc[i][j][2];
            Cs[(row + 8u) * LDC + col + 1u] = acc[i][j][3];
        }
    }
    __syncthreads();

    if (MODE == MODE_DENSE) {
        for (uint32_t idx = threadIdx.x; idx < BM * BN; idx += THREADS) {
            const uint32_t r = idx % BM;
            const uint32_t t = idx / BM;
            const uint32_t gr = r0 + r;
            if (t < tc && gr < n_rows) {
                out_f32[static_cast<size_t>(p_begin + t) * ldo + gr] = Cs[r * LDC + t];
            }
        }
    } else if (MODE == MODE_MOE_GU) {
        constexpr uint32_t HR = BM / 2u;
        for (uint32_t idx = threadIdx.x; idx < HR * BN; idx += THREADS) {
            const uint32_t r = idx % HR;
            const uint32_t t = idx / HR;
            const uint32_t gr = r0 + r;
            if (t < tc && gr < n_rows) {
                const float g = Cs[r * LDC + t];
                const float u = Cs[(r + HR) * LDC + t];
                out_f16[static_cast<size_t>(p_begin + t) * n_rows + gr] = __float2half_rn(qwen4_silu_f32(g) * u);
            }
        }
    } else {
        for (uint32_t idx = threadIdx.x; idx < BM * BN; idx += THREADS) {
            const uint32_t r = idx % BM;
            const uint32_t t = idx / BM;
            const uint32_t gr = r0 + r;
            if (t < tc && gr < n_rows) {
                const int32_t slot = plan->pair_slot_idx[p_begin + static_cast<int32_t>(t)];
                out_f32[static_cast<size_t>(slot) * n_rows + gr] = Cs[r * LDC + t];
            }
        }
    }
}

template <int MODE, uint32_t BN, uint32_t WARPS_M, uint32_t KH = 1>
inline size_t smem_bytes() {
    const size_t main = static_cast<size_t>(BM + BN) * (BK / KH + 8u) * sizeof(__half);
    const size_t epi = static_cast<size_t>(BM) * (BN + 1u) * sizeof(float);
    return main > epi ? main : epi;
}

template <int MODE, uint32_t BN, uint32_t WARPS_M, uint32_t KH>
inline bool launch_kh(
    cudaStream_t stream, dim3 grid, const WDesc& w0, const WDesc& w1,
    uint32_t n_rows, uint32_t n_cols, const __half* x, uint32_t n_tok, uint32_t ldo,
    const Qwen4MoePlan* plan, float* out_f32, __half* out_f16, const uint2* moe_tiles = nullptr
) {
    const size_t smem = smem_bytes<MODE, BN, WARPS_M, KH>();
    // LOOPY_QWEN4_MMQ_PREFETCH=0 selects the variant without Q4_K / Q6_K register prefetch.
    static const bool prefetch = getenv("LOOPY_QWEN4_MMQ_PREFETCH") == nullptr
        || getenv("LOOPY_QWEN4_MMQ_PREFETCH")[0] != '0';
    static const bool prefetch_q6 = getenv("LOOPY_QWEN4_MMQ_PREFETCH_Q6") == nullptr
        || getenv("LOOPY_QWEN4_MMQ_PREFETCH_Q6")[0] != '0';
    static bool configured[kQwen4MaxDevices] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < kQwen4MaxDevices && !configured[dev]) {
        const int s = static_cast<int>(smem);
        constexpr auto attr = cudaFuncAttributeMaxDynamicSharedMemorySize;
        if (cudaFuncSetAttribute(qwen4_mmq_kernel<MODE, BN, WARPS_M, -1, -1, KH>, attr, s) != cudaSuccess
            || cudaFuncSetAttribute(qwen4_mmq_kernel<MODE, BN, WARPS_M, LOOPY_QTYPE_Q4_K, LOOPY_QTYPE_Q4_K, KH>, attr, s) != cudaSuccess
            || cudaFuncSetAttribute(qwen4_mmq_kernel<MODE, BN, WARPS_M, LOOPY_QTYPE_Q6_K, LOOPY_QTYPE_Q6_K, KH>, attr, s) != cudaSuccess
            || (MODE == MODE_MOE_GU
                && (cudaFuncSetAttribute(qwen4_mmq_kernel<MODE, BN, WARPS_M, LOOPY_QTYPE_Q4_K, LOOPY_QTYPE_Q6_K, KH>, attr, s) != cudaSuccess
                    || cudaFuncSetAttribute(qwen4_mmq_kernel<MODE, BN, WARPS_M, LOOPY_QTYPE_Q6_K, LOOPY_QTYPE_Q4_K, KH>, attr, s) != cudaSuccess))) {
            return false;
        }
        configured[dev] = true;
    }
    // LOOPY_QWEN4_MMQ_PREFETCH_MIXED=0 sends mixed Q4_K / Q6_K gate+up pairs to the plain loop.
    static const bool prefetch_mixed = getenv("LOOPY_QWEN4_MMQ_PREFETCH_MIXED") == nullptr
        || getenv("LOOPY_QWEN4_MMQ_PREFETCH_MIXED")[0] != '0';
    const bool same = MODE != MODE_MOE_GU || w1.qtype == w0.qtype;
    const int pf = (prefetch && same) ? w0.qtype : -1;
    if constexpr (MODE == MODE_MOE_GU) {
        if (prefetch && prefetch_mixed && prefetch_q6 && !same) {
            if (w0.qtype == LOOPY_QTYPE_Q4_K && w1.qtype == LOOPY_QTYPE_Q6_K) {
                qwen4_mmq_kernel<MODE, BN, WARPS_M, LOOPY_QTYPE_Q4_K, LOOPY_QTYPE_Q6_K, KH><<<grid, THREADS, smem, stream>>>(
                    w0, w1, n_rows, n_cols, x, n_tok, ldo, plan, out_f32, out_f16, moe_tiles);
                return cudaPeekAtLastError() == cudaSuccess;
            }
            if (w0.qtype == LOOPY_QTYPE_Q6_K && w1.qtype == LOOPY_QTYPE_Q4_K) {
                qwen4_mmq_kernel<MODE, BN, WARPS_M, LOOPY_QTYPE_Q6_K, LOOPY_QTYPE_Q4_K, KH><<<grid, THREADS, smem, stream>>>(
                    w0, w1, n_rows, n_cols, x, n_tok, ldo, plan, out_f32, out_f16, moe_tiles);
                return cudaPeekAtLastError() == cudaSuccess;
            }
        }
    }
    if (pf == LOOPY_QTYPE_Q4_K) {
        qwen4_mmq_kernel<MODE, BN, WARPS_M, LOOPY_QTYPE_Q4_K, LOOPY_QTYPE_Q4_K, KH><<<grid, THREADS, smem, stream>>>(
            w0, w1, n_rows, n_cols, x, n_tok, ldo, plan, out_f32, out_f16, moe_tiles);
    } else if (pf == LOOPY_QTYPE_Q6_K && prefetch_q6) {
        qwen4_mmq_kernel<MODE, BN, WARPS_M, LOOPY_QTYPE_Q6_K, LOOPY_QTYPE_Q6_K, KH><<<grid, THREADS, smem, stream>>>(
            w0, w1, n_rows, n_cols, x, n_tok, ldo, plan, out_f32, out_f16, moe_tiles);
    } else {
        qwen4_mmq_kernel<MODE, BN, WARPS_M, -1, -1, KH><<<grid, THREADS, smem, stream>>>(
            w0, w1, n_rows, n_cols, x, n_tok, ldo, plan, out_f32, out_f16, moe_tiles);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

// LOOPY_QWEN4_MMQ_KH=1 stages whole 256-element K chunks (more smem, one CTA per SM at BN = 64);
// the default 2 stages 128-element halves. Results are bit-identical either way.
template <int MODE, uint32_t BN, uint32_t WARPS_M>
inline bool launch(
    cudaStream_t stream, dim3 grid, const WDesc& w0, const WDesc& w1,
    uint32_t n_rows, uint32_t n_cols, const __half* x, uint32_t n_tok, uint32_t ldo,
    const Qwen4MoePlan* plan, float* out_f32, __half* out_f16, const uint2* moe_tiles = nullptr
) {
    static const int kh = getenv("LOOPY_QWEN4_MMQ_KH") ? atoi(getenv("LOOPY_QWEN4_MMQ_KH")) : 2;
    if (kh == 1) {
        return launch_kh<MODE, BN, WARPS_M, 1>(stream, grid, w0, w1, n_rows, n_cols, x, n_tok, ldo, plan, out_f32, out_f16, moe_tiles);
    }
    return launch_kh<MODE, BN, WARPS_M, 2>(stream, grid, w0, w1, n_rows, n_cols, x, n_tok, ldo, plan, out_f32, out_f16, moe_tiles);
}

inline bool host_qtype_supported(int qt) {
    return qt == LOOPY_QTYPE_Q4_K || qt == LOOPY_QTYPE_Q6_K || qt == LOOPY_QTYPE_Q8_0 || qt == LOOPY_QTYPE_Q4_0;
}

// out[t, r] = W[r, :] . x_f16[t, :] for quantized W. Returns false if this shape/type is unsupported.
inline bool dense(
    cudaStream_t stream, const WDesc& w, uint32_t n_rows, uint32_t n_cols,
    const __half* x_f16, uint32_t n_tok, float* out, uint32_t ldo = 0u
) {
    if (ldo == 0u) ldo = n_rows;
    if (!host_qtype_supported(w.qtype) || (n_cols % BK) != 0u || n_rows == 0u || n_tok == 0u) return false;
    const uint32_t gx = (n_rows + BM - 1u) / BM;
    if (n_tok >= 64u) {
        return launch<MODE_DENSE, 64, 2>(stream, dim3(gx, (n_tok + 63u) / 64u), w, w,
                                         n_rows, n_cols, x_f16, n_tok, ldo, nullptr, out, nullptr);
    }
    return launch<MODE_DENSE, 32, 2>(stream, dim3(gx, (n_tok + 31u) / 32u), w, w,
                                     n_rows, n_cols, x_f16, n_tok, ldo, nullptr, out, nullptr);
}

// Build flat MoE tile table `(expert_id, p_begin | (tc << 20))` in one block for O(1) lookup.
__global__ void qwen4_moe_build_tiles_kernel(
    const Qwen4MoePlan* __restrict__ plan,
    uint32_t bn,
    uint2* __restrict__ tiles_out
) {
    __shared__ int32_t s_off[QWEN4_MOE_MAX_EXPERTS + 1];
    __shared__ int32_t s_warp[8];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const int32_t n_act = plan->n_active_experts;
    const int32_t c = (tid < static_cast<uint32_t>(n_act))
        ? ((plan->expert_offsets[tid + 1] - plan->expert_offsets[tid] + static_cast<int32_t>(bn) - 1) / static_cast<int32_t>(bn))
        : 0;
    int32_t v = c;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int32_t u = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (static_cast<int32_t>(lane) >= off) v += u;
    }
    if (lane == 31u) s_warp[warp] = v;
    __syncthreads();
    if (warp == 0u) {
        int32_t wv = (lane < 8u) ? s_warp[lane] : 0;
        int32_t ws = wv;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int32_t u = __shfl_up_sync(0xFFFFFFFFu, ws, off);
            if (static_cast<int32_t>(lane) >= off) ws += u;
        }
        if (lane < 8u) s_warp[lane] = ws - wv;
    }
    __syncthreads();
    const int32_t excl = (v - c) + s_warp[warp];
    s_off[tid] = excl;
    if (tid == 255u) {
        const int32_t tot = excl + c;
        s_off[QWEN4_MOE_MAX_EXPERTS] = tot;
        tiles_out[0] = make_uint2(static_cast<uint32_t>(tot), 0u);
    }
    __syncthreads();
    const int32_t total_tiles = s_off[QWEN4_MOE_MAX_EXPERTS];
    for (int32_t ti = static_cast<int32_t>(tid); ti < total_tiles; ti += 256) {
        int32_t lo = 0;
        int32_t hi = n_act;
        while (lo + 1 < hi) {
            const int32_t mid = (lo + hi) >> 1;
            if (s_off[mid] <= ti) lo = mid;
            else hi = mid;
        }
        const int32_t tile_in_e = ti - s_off[lo];
        const int32_t pb = plan->expert_offsets[lo] + tile_in_e * static_cast<int32_t>(bn);
        const int32_t pe = plan->expert_offsets[lo + 1];
        const uint32_t tc = static_cast<uint32_t>(min(pe, pb + static_cast<int32_t>(bn)) - pb);
        const uint32_t expert_id = static_cast<uint32_t>(plan->active_expert_ids[lo]);
        tiles_out[1 + ti] = make_uint2(expert_id, static_cast<uint32_t>(pb) | (tc << 20));
    }
}

inline uint32_t moe_choose_bn(uint32_t n_pairs_upper, uint32_t n_experts) {
    const uint32_t max_act = (n_experts < n_pairs_upper) ? n_experts : n_pairs_upper;
    const uint32_t avg = (max_act > 0u) ? (n_pairs_upper / max_act) : 0u;
    if (avg <= 24u) return 16u;
    if (avg <= 48u) return 32u;
    static const bool use_bn96 = getenv("LOOPY_QWEN4_MMQ_BN96") != nullptr
        && getenv("LOOPY_QWEN4_MMQ_BN96")[0] == '1';
    return use_bn96 ? 96u : 64u;
}

// Build 3 adaptive-BN tile tables (`BN=64`, `BN=32`, `BN=16`) in one 256-thread CTA.
// Buffer layout: `tiles64 [1+max64]`, `tiles32 [1+max32]`, `tiles16 [1+max16]`.
// mode == 1 (Split B): rem >= 33 -> BN64, 17..32 -> BN32, 1..16 -> BN16.
// mode == 2 (Split A): rem >= 49 -> BN64, 33..48 -> BN32 + BN16, 17..32 -> BN32, 1..16 -> BN16.
__global__ void qwen4_moe_build_bucket_tiles_kernel(
    const Qwen4MoePlan* __restrict__ plan,
    uint32_t max64,
    uint32_t max32,
    uint32_t max16,
    int mode,
    uint2* __restrict__ buf
) {
    __shared__ int32_t s_off64[QWEN4_MOE_MAX_EXPERTS + 1];
    __shared__ int32_t s_off32[QWEN4_MOE_MAX_EXPERTS + 1];
    __shared__ int32_t s_off16[QWEN4_MOE_MAX_EXPERTS + 1];
    __shared__ int32_t s_warp[3][8];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const int32_t n_act = plan->n_active_experts;
    const int32_t cnt = (tid < static_cast<uint32_t>(n_act))
        ? (plan->expert_offsets[tid + 1] - plan->expert_offsets[tid])
        : 0;
    const int32_t full64 = cnt >> 6;
    const int32_t rem = cnt & 63;
    int32_t c64 = full64;
    int32_t c32 = 0;
    int32_t c16 = 0;
    if (cnt > 0) {
        if (mode == 2) {
            if (rem >= 49) c64 += 1;
            else if (rem >= 33) { c32 = 1; c16 = 1; }
            else if (rem >= 17) { c32 = 1; }
            else if (rem >= 1)  { c16 = 1; }
        } else {
            if (rem >= 33) c64 += 1;
            else if (rem >= 17) { c32 = 1; }
            else if (rem >= 1)  { c16 = 1; }
        }
    }

    auto excl_scan_256 = [&](int32_t val, int k, int32_t* s_off, uint2* out_tiles, uint32_t cap) {
        int32_t v = val;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int32_t u = __shfl_up_sync(0xFFFFFFFFu, v, off);
            if (static_cast<int32_t>(lane) >= off) v += u;
        }
        if (lane == 31u) s_warp[k][warp] = v;
        __syncthreads();
        if (warp == 0u) {
            const int32_t wv = (lane < 8u) ? s_warp[k][lane] : 0;
            int32_t ws = wv;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const int32_t u = __shfl_up_sync(0xFFFFFFFFu, ws, off);
                if (static_cast<int32_t>(lane) >= off) ws += u;
            }
            if (lane < 8u) s_warp[k][lane] = ws - wv;
        }
        __syncthreads();
        const int32_t excl = (v - val) + s_warp[k][warp];
        s_off[tid] = excl;
        if (tid == 255u) {
            const int32_t tot = min(excl + val, static_cast<int32_t>(cap));
            s_off[QWEN4_MOE_MAX_EXPERTS] = tot;
            out_tiles[0] = make_uint2(static_cast<uint32_t>(tot), 0u);
        }
        __syncthreads();
        return excl;
    };

    uint2* tiles64 = buf;
    uint2* tiles32 = buf + (1u + max64);
    uint2* tiles16 = buf + (2u + max64 + max32);

    excl_scan_256(c64, 0, s_off64, tiles64, max64);
    const int32_t excl32 = excl_scan_256(c32, 1, s_off32, tiles32, max32);
    const int32_t excl16 = excl_scan_256(c16, 2, s_off16, tiles16, max16);

    if (tid < static_cast<uint32_t>(n_act)) {
        const uint32_t expert_id = static_cast<uint32_t>(plan->active_expert_ids[tid]);
        const int32_t pb0 = plan->expert_offsets[tid] + full64 * 64;
        const int32_t pe = plan->expert_offsets[tid + 1];
        if (c32 != 0 && static_cast<uint32_t>(excl32) < max32) {
            const uint32_t tc = static_cast<uint32_t>(min(32, pe - pb0));
            tiles32[1 + excl32] = make_uint2(expert_id, static_cast<uint32_t>(pb0) | (tc << 20));
        }
        if (c16 != 0 && static_cast<uint32_t>(excl16) < max16) {
            const int32_t pb16 = (mode == 2 && rem >= 33) ? (pb0 + 32) : pb0;
            const uint32_t tc = static_cast<uint32_t>(pe - pb16);
            tiles16[1 + excl16] = make_uint2(expert_id, static_cast<uint32_t>(pb16) | (tc << 20));
        }
    }

    const int32_t tot64 = s_off64[QWEN4_MOE_MAX_EXPERTS];
    for (int32_t ti = static_cast<int32_t>(tid); ti < tot64; ti += 256) {
        int32_t lo = 0;
        int32_t hi = n_act;
        while (lo + 1 < hi) {
            const int32_t mid = (lo + hi) >> 1;
            if (s_off64[mid] <= ti) lo = mid;
            else hi = mid;
        }
        const int32_t tile_in_e = ti - s_off64[lo];
        const int32_t pb = plan->expert_offsets[lo] + tile_in_e * 64;
        const int32_t pe = plan->expert_offsets[lo + 1];
        const uint32_t tc = static_cast<uint32_t>(min(pe, pb + 64) - pb);
        const uint32_t expert_id = static_cast<uint32_t>(plan->active_expert_ids[lo]);
        tiles64[1 + ti] = make_uint2(expert_id, static_cast<uint32_t>(pb) | (tc << 20));
    }
}

inline int moe_bucket_mode() {
    static const int mode = getenv("LOOPY_QWEN4_MMQ_BUCKET") ? atoi(getenv("LOOPY_QWEN4_MMQ_BUCKET")) : 1;
    return mode;
}

inline void moe_bucket_caps(
    uint32_t n_pairs_upper, uint32_t n_experts, int mode,
    uint32_t& max64, uint32_t& max32, uint32_t& max16
) {
    const uint32_t max_act = (n_experts < n_pairs_upper) ? n_experts : n_pairs_upper;
    max64 = (n_pairs_upper / ((mode == 2) ? 49u : 33u)) + 1u;
    max32 = max_act;
    max16 = max_act;
}

inline size_t moe_tiles_bytes(uint32_t n_pairs_upper, uint32_t n_experts) {
    const uint32_t max_act = (n_experts < n_pairs_upper) ? n_experts : n_pairs_upper;
    const uint32_t avg = (max_act > 0u) ? (n_pairs_upper / max_act) : 0u;
    const int bmode = moe_bucket_mode();
    if (bmode != 0 && avg > 24u && n_pairs_upper >= 64u) {
        uint32_t max64 = 0u, max32 = 0u, max16 = 0u;
        moe_bucket_caps(n_pairs_upper, n_experts, bmode, max64, max32, max16);
        return qwen4_align256(static_cast<size_t>(3u + max64 + max32 + max16) * sizeof(uint2));
    }
    const uint32_t bn = moe_choose_bn(n_pairs_upper, n_experts);
    const uint32_t max_tiles = 1u + (n_pairs_upper + bn - 1u) / bn + max_act;
    return qwen4_align256(static_cast<size_t>(max_tiles) * sizeof(uint2));
}

// Grouped MoE: gate/up + SwiGLU into inter_f16 [pairs, moe_ff], then down into slot_out.
// `x_f16` is the layer input [n_tok, d] cast to FP16. The plan must already be built on `stream`.
inline bool moe(
    cudaStream_t stream, const Qwen4MoePlan* plan, uint32_t n_pairs_upper, uint32_t n_experts,
    uint32_t d, uint32_t moe_ff, const __half* x_f16,
    const WDesc& gate, const WDesc& up, const WDesc& down,
    __half* inter_f16, float* slot_out, uint2* moe_tiles = nullptr
) {
    if (!host_qtype_supported(gate.qtype) || !host_qtype_supported(up.qtype) || !host_qtype_supported(down.qtype)) return false;
    if ((d % BK) != 0u || (moe_ff % BK) != 0u || (moe_ff % (BM / 2u)) != 0u || (d % BM) != 0u) return false;
    const uint32_t max_act = (n_experts < n_pairs_upper) ? n_experts : n_pairs_upper;
    const uint32_t avg = (max_act > 0u) ? (n_pairs_upper / max_act) : 0u;
    const uint32_t gx_gu = moe_ff / (BM / 2u);
    const uint32_t gx_dn = d / BM;

    const int bmode = moe_bucket_mode();
    static const bool build_tiles = getenv("LOOPY_QWEN4_MMQ_TILES") == nullptr
        || getenv("LOOPY_QWEN4_MMQ_TILES")[0] != '0';
    if (moe_tiles != nullptr && build_tiles && bmode != 0 && avg > 24u && n_pairs_upper >= 64u) {
        uint32_t max64 = 0u, max32 = 0u, max16 = 0u;
        moe_bucket_caps(n_pairs_upper, n_experts, bmode, max64, max32, max16);
        qwen4_moe_build_bucket_tiles_kernel<<<1, 256, 0, stream>>>(
            plan, max64, max32, max16, bmode, moe_tiles
        );
        const uint2* t64 = moe_tiles;
        const uint2* t32 = moe_tiles + (1u + max64);
        const uint2* t16 = moe_tiles + (2u + max64 + max32);
        if (max64 > 0u && !launch<MODE_MOE_GU, 64, 2>(stream, dim3(gx_gu, max64), gate, up, moe_ff, d, x_f16, 0, 0, plan, nullptr, inter_f16, t64)) return false;
        if (max32 > 0u && !launch<MODE_MOE_GU, 32, 2>(stream, dim3(gx_gu, max32), gate, up, moe_ff, d, x_f16, 0, 0, plan, nullptr, inter_f16, t32)) return false;
        if (max16 > 0u && !launch<MODE_MOE_GU, 16, 4>(stream, dim3(gx_gu, max16), gate, up, moe_ff, d, x_f16, 0, 0, plan, nullptr, inter_f16, t16)) return false;
        if (max64 > 0u && !launch<MODE_MOE_DOWN, 64, 2>(stream, dim3(gx_dn, max64), down, down, d, moe_ff, inter_f16, 0, 0, plan, slot_out, nullptr, t64)) return false;
        if (max32 > 0u && !launch<MODE_MOE_DOWN, 32, 2>(stream, dim3(gx_dn, max32), down, down, d, moe_ff, inter_f16, 0, 0, plan, slot_out, nullptr, t32)) return false;
        if (max16 > 0u && !launch<MODE_MOE_DOWN, 16, 4>(stream, dim3(gx_dn, max16), down, down, d, moe_ff, inter_f16, 0, 0, plan, slot_out, nullptr, t16)) return false;
        return true;
    }

    const uint32_t bn = moe_choose_bn(n_pairs_upper, n_experts);
    if (moe_tiles != nullptr) {
        if (build_tiles) {
            qwen4_moe_build_tiles_kernel<<<1, 256, 0, stream>>>(plan, bn, moe_tiles);
        } else {
            moe_tiles = nullptr;
        }
    }
    const uint32_t gy = (n_pairs_upper + bn - 1u) / bn + max_act;
    const dim3 g_gu(gx_gu, gy);
    const dim3 g_dn(gx_dn, gy);
    if (bn == 16u) {
        return launch<MODE_MOE_GU, 16, 4>(stream, g_gu, gate, up, moe_ff, d, x_f16, 0, 0, plan, nullptr, inter_f16, moe_tiles)
            && launch<MODE_MOE_DOWN, 16, 4>(stream, g_dn, down, down, d, moe_ff, inter_f16, 0, 0, plan, slot_out, nullptr, moe_tiles);
    }
    if (bn == 32u) {
        return launch<MODE_MOE_GU, 32, 2>(stream, g_gu, gate, up, moe_ff, d, x_f16, 0, 0, plan, nullptr, inter_f16, moe_tiles)
            && launch<MODE_MOE_DOWN, 32, 2>(stream, g_dn, down, down, d, moe_ff, inter_f16, 0, 0, plan, slot_out, nullptr, moe_tiles);
    }
    if (bn == 96u) {
        return launch<MODE_MOE_GU, 96, 2>(stream, g_gu, gate, up, moe_ff, d, x_f16, 0, 0, plan, nullptr, inter_f16, moe_tiles)
            && launch<MODE_MOE_DOWN, 96, 2>(stream, g_dn, down, down, d, moe_ff, inter_f16, 0, 0, plan, slot_out, nullptr, moe_tiles);
    }
    return launch<MODE_MOE_GU, 64, 2>(stream, g_gu, gate, up, moe_ff, d, x_f16, 0, 0, plan, nullptr, inter_f16, moe_tiles)
        && launch<MODE_MOE_DOWN, 64, 2>(stream, g_dn, down, down, d, moe_ff, inter_f16, 0, 0, plan, slot_out, nullptr, moe_tiles);
}

// LOOPY_QWEN4_MMQ: a bitmask (1 = dense, 2 = MoE, 4 = shared expert). When unset, all three
// prefill GEMM families run through MMQ; Q8_0 dense and shared-expert GEMMs take the x16 kernel
// (int16 activations, exact int32 block sums, f32 scale), which is about 10x closer to an exact
// GEMM than dequant + cuBLAS fp16 and faster. LOOPY_QWEN4_DENSE_CUBLAS=1 sends dense and shared
// expert prefill through dequant + cuBLAS instead (mask 2), the ref agent's choice before x16.
#ifndef QWEN4_DENSE_CUBLAS_DEFAULT
#define QWEN4_DENSE_CUBLAS_DEFAULT 0
#endif
inline bool enabled(int bit) {
    static int cached = -1;
    if (cached < 0) {
        const char* v = getenv("LOOPY_QWEN4_MMQ");
        const char* dc = getenv("LOOPY_QWEN4_DENSE_CUBLAS");
        const bool cublas = (dc != nullptr && dc[0] != '\0') ? (dc[0] != '0') : (QWEN4_DENSE_CUBLAS_DEFAULT != 0);
        cached = (v != nullptr && v[0] != '\0') ? atoi(v) : (cublas ? 2 : 7);
    }
    return (cached & bit) != 0;
}

} // namespace qwen4_mmq
