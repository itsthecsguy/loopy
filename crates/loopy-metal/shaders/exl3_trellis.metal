// Apple Silicon Metal 3.2 compute kernels for EXL3 procedural trellis (`mul1` codebook,
// rates K1.5, K2, K2.5, K3, K3.5, K4 -> k2 in {3, 4, 5, 6, 7, 8}) and HAD128_IQ2_XXS
// embeddings. Compiled as COMMON + this file.
//
// Wire layout (exact parity with ora-vllm strip-major exact_wire, 0% bloat):
//   wire: uint32[N/128][K/256][strip=0..7][ks=0..15][word=0..4*k2-1]
//     - N = padded_rows (multiple of 128), K = cols (multiple of 256)
//     - Each (strip, ks) 16x16 tile holds 4*k2 unrotated MSB-first uint32 ring words
//       (16*k2 bytes = 48..128 bytes, always 16-byte aligned).
//     - Each K64 quarter (4 consecutive ks tiles) holds 16*k2 contiguous uint32 words.
//   su:   half[K] (arbitrary finite FP16 input scales/signs)
//   sv:   half[N] (arbitrary finite FP16 output scales/signs)
//
// Linear transform:
//   x_rot = H_128(x * su)           (orthonormal Sylvester 128-pt FWHT, scale 1/sqrt(128))
//   y_rot = x_rot @ hatW^T          (exact-wire 16x16 procedural trellis decode on the fly)
//   y     = H_128(y_rot) * sv       (clamped to row < logical_rows on store)
//
// Define LOOPY_EXL3_DECODE_ONLY to expose only the shared decode/FWHT primitives and structs
// (included by shaders/exl3_nax.metal for Metal 4.0 Neural Accelerator matmul2d kernels).

#ifndef LOOPY_EXL3_TRELLIS_METAL_INCLUDED
#define LOOPY_EXL3_TRELLIS_METAL_INCLUDED

#define EXL3_UNROLL _Pragma("clang loop unroll(full)")

// Function constant 0 (FC_QUANT_TYPE) carries k2 = 2 * rate in {3, 4, 5, 6, 7, 8, 9, 10, 12}.
// Function constant 5 (FC_QUANT_TYPE_2) carries k2 for the second matrix in fused gate+up.
// Function constant 4 (FC_N_TOK) carries token tile / unroll factor.
// Function constant 7 (FC_USE_SOFTCAP) enables logit softcapping in lm_head kernels.

#define EXL3_SWITCH_K2_OF(K2_VAR, MACRO)    \
    switch (K2_VAR) {                       \
        case 3u: { MACRO(3u); } break;      \
        case 4u: { MACRO(4u); } break;      \
        case 5u: { MACRO(5u); } break;      \
        case 6u: { MACRO(6u); } break;      \
        case 7u: { MACRO(7u); } break;      \
        case 8u: { MACRO(8u); } break;      \
        case 9u: { MACRO(9u); } break;      \
        case 10u: { MACRO(10u); } break;    \
        case 12u: { MACRO(12u); } break;    \
        default: break;                     \
    }

#define EXL3_SWITCH_K2(MACRO) EXL3_SWITCH_K2_OF(FC_QUANT_TYPE, MACRO)

// ---------------------------------------------------------------------------
// Parameter structs mirrored in crates/loopy-metal/src/exl3_trellis.rs
// ---------------------------------------------------------------------------

struct Exl3HadInParams {
    uint cols;          // padded K (multiple of 256)
    uint n_tok;         // logical token count
    uint n_tok_pad;     // padded token count (multiple of 32 for f16 staging)
    uint x_stride;      // stride of input x in floats
    uint out_stride;    // stride of x_rot in elements (multiple of 256)
    uint n_kb;          // cols / 256
    uint logical_cols;  // unpadded logical K (0 => == cols; columns >= logical_cols zero-padded)
    uint _pad1;
};

struct Exl3LinearParams {
    uint rows;          // logical unpadded output rows (e.g. 202048 for lm_head)
    uint padded_rows;   // wire row count (multiple of 128, e.g. 202112)
    uint cols;          // K (multiple of 256)
    uint n_tok;         // logical token count
    uint x_stride;      // stride of x_rot in elements
    uint out_stride;    // stride of output y in floats
    uint n_kb;          // cols / 256
    uint k_split;       // split-K factor (1 for single-pass)
};

struct Exl3GateUpParams {
    uint rows;          // logical unpadded output rows (multiple of 128)
    uint padded_rows;   // wire row count (multiple of 128)
    uint cols;          // K (multiple of 256)
    uint n_tok;         // logical token count
    uint x_stride;      // stride of x_rot_gate and x_rot_up in elements
    uint out_stride;    // stride of output y in floats
    uint n_kb;          // cols / 256
    uint _pad0;
};

struct Exl3LmHeadParams {
    uint logical_vocab; // 202048
    uint padded_vocab;  // 202112 (multiple of 128)
    uint cols;          // 6656 (multiple of 256)
    uint n_tok;         // token count
    uint x_stride;      // stride of x_rot in elements
    uint n_cand;        // shortlist candidates per token (or n_rb for argmax s2)
    uint top_k;         // top-k to select (<= 16)
    uint n_kb;          // cols / 256
    float logit_scale;  // 0.0 => skip multiply
    float softcap;      // <= 0.0 => skip softcap
    uint _pad0;
    uint _pad1;
};

struct Exl3EmbedParams {
    uint vocab_size;    // 202048
    uint hidden_size;   // 6656 (multiple of 256)
    uint row_bytes;     // (hidden_size / 256) * 66
    uint n_tok;         // number of token IDs
    uint out_stride;    // stride of out in floats
    uint n_blocks;      // hidden_size / 256
    uint _pad0;
    uint _pad1;
};

// ---------------------------------------------------------------------------
// Bit-exact `mul1` procedural codebook & zero-shuffle hoisted ring extraction
// ---------------------------------------------------------------------------

// Bit-exact 4-state `mul1` procedural decode (`s0, s1, s2, s3` -> `half4`).
// In Metal 3.2 GEMV (`-fno-fast-math`), folding the horizontal 16-bit byte-pair reduction and
// FP16 1024.0 exponent bias into one 32-bit IMAD (`p * 0x00010001u + 0x64000000u >> 16`) is
// fastest; in Metal 4.0 NAX (`LOOPY_EXL3_DECODE_ONLY`), keeping the pure add avoids competing
// with NAX integer/address pipes. Both are bit-exact across all 65,536 states.
inline half4 exl3_mul1_decode4(ushort4 s) {
    uint4 x = uint4(s) * 0x83DCD12Du;
    uint4 p = (x & 0x00FF00FFu) + ((x >> 8u) & 0x00FF00FFu);
#ifdef LOOPY_EXL3_DECODE_ONLY
    ushort4 sum = ushort4(0x6400u) + ushort4(p) + ushort4(p >> 16u);
#else
    ushort4 sum = ushort4((p * 0x00010001u + 0x64000000u) >> 16u);
#endif
    half4 h = as_type<half4>(sum);
    const half4 k_inv = half4(as_type<half>(ushort(0x1EEEu)));
    const half4 k_bias = half4(as_type<half>(ushort(0xC931u)));
    return fma(h, k_inv, k_bias);
}

// UB-free funnelshift left: top 32 bits of (((ulong)hi << 32) | lo) << (sh & 31).
// Safe when (sh & 31) == 0 (which occurs e.g. for k2=3, lane=1, t=1).
inline uint exl3_funnelshift_l(uint lo, uint hi, uint sh) {
    uint s = sh & 31u;
    return (s == 0u) ? hi : ((hi << s) | (lo >> (32u - s)));
}

// Loop-invariant per-lane tile address descriptor (hoisted ONCE outside the K loop!).
// Every 16x16 EXL3 tile is 48..128 bytes (1 L1 cache line on Apple Silicon), so direct L1 reads
// eliminate ALL cross-lane `simd_shuffle` traffic and keep register pressure minimal.
// Note: for full-tile decode (`t_col` not folded), `off0` is mathematically guaranteed non-zero
// for all 6 rates `K2 in {3..8}` (`first = 4*lane*K2 + (K2>>1) + 128*K2 - 16`).
struct Exl3LaneMap {
    uint w0;
    uint w1;
    uint w2;      // only used when K2 == 7 (K3.5)
    uint off0;    // bit offset in 0..31 within w0
    uint rsh;     // (32 - off0) & 31
    uint lo_mask; // 0 if off0 == 0 else 0xFFFFFFFF (used by NAX col-folded map)
};

template <uint K2>
inline Exl3LaneMap exl3_make_lane_map(uint exl3_lane) {
    constexpr uint TILE_WORDS = 4u * K2;
    constexpr uint RING_BITS = 128u * K2;
    constexpr uint A_OFF = K2 >> 1;
    uint raw_first = 4u * exl3_lane * K2 + A_OFF + RING_BITS - 16u;
    uint first = (raw_first >= RING_BITS) ? (raw_first - RING_BITS) : raw_first;
    uint w0 = first >> 5;
    uint w1 = w0 + 1u;
    if (w1 >= TILE_WORDS) w1 -= TILE_WORDS;
    uint w2 = w0 + 2u;
    if (w2 >= TILE_WORDS) w2 -= TILE_WORDS;
    uint off0 = first & 31u;
    return Exl3LaneMap{ w0, w1, w2, off0, (32u - off0) & 31u, (off0 == 0u) ? 0u : 0xFFFFFFFFu };
}

// Column-folded lane map for NAX register decode (`t_col in {0, 1}` folded into `first` once
// outside the K loop, eliminating all runtime variable bit-shifts inside the inner loop!).
template <uint K2>
inline Exl3LaneMap exl3_make_lane_map_col(uint exl3_lane, uint t_col) {
    constexpr uint TILE_WORDS = 4u * K2;
    constexpr uint RING_BITS = 128u * K2;
    constexpr uint A_OFF = K2 >> 1;
    uint raw_first = 4u * exl3_lane * K2 + t_col * K2 + A_OFF + RING_BITS - 16u;
    uint first = (raw_first >= RING_BITS) ? (raw_first - RING_BITS) : raw_first;
    uint w0 = first >> 5;
    uint w1 = w0 + 1u;
    if (w1 >= TILE_WORDS) w1 -= TILE_WORDS;
    uint w2 = w0 + 2u;
    if (w2 >= TILE_WORDS) w2 -= TILE_WORDS;
    uint off0 = first & 31u;
    return Exl3LaneMap{ w0, w1, w2, off0, (32u - off0) & 31u, (off0 == 0u) ? 0u : 0xFFFFFFFFu };
}

// Load the lane's contiguous MSB-aligned 64-bit window from a 16x16 tile (`4*K2` uint32s).
// Used for K2 >= 5 (K2.5..K6) where the 8-state span (34..58 bits) exceeds 32 bits but always
// fits in a single `ulong`. Rates K3.5 (7), K4.5 (9), K5 (10), K6 (12) can cross a 3rd word
// boundary and use UB-safe 3-word funnelshift (safe even when `lm.off0 == 0` for K4.5).
template <uint K2>
inline ulong exl3_load_lane_bits(device const uint* tile, Exl3LaneMap lm) {
    uint a0 = tile[lm.w0];
    uint a1 = tile[lm.w1];
    if (K2 == 8u) {
        return ((ulong(a0) << 32) | ulong(a1)) << 20u;
    } else if (K2 < 7u) {
        return ((ulong(a0) << 32) | ulong(a1)) << lm.off0;
    } else {
        uint a2 = tile[lm.w2];
        uint hi = exl3_funnelshift_l(a1, a0, lm.off0);
        uint lo = exl3_funnelshift_l(a2, a1, lm.off0);
        return (ulong(hi) << 32) | ulong(lo);
    }
}

// Decode one 16x16 tile for `lm` (all 8 shifts are compile-time constants!).
// For K2 in {3, 4} (K1.5 / K2), all 8 states fit inside a SINGLE 32-bit `uint` (`span <= 30`,
// `off0` guaranteed non-zero), eliminating ALL 64-bit `ulong` shifts and `& 0xFFFFu` masks!
//   out[0] = (row = g,     col = 2*q,     2*q + 1)
//   out[1] = (row = g,     col = 2*q + 8, 2*q + 9)
//   out[2] = (row = g + 8, col = 2*q,     2*q + 1)
//   out[3] = (row = g + 8, col = 2*q + 8, 2*q + 9)
template <uint K2>
inline void exl3_decode_k16_direct(device const uint* tile, Exl3LaneMap lm, thread half2 (&out)[4]) {
    constexpr uint STEP = (K2 + 1u) >> 1;
    half4 r0, r1;
    if (K2 <= 4u) {
        uint a0 = tile[lm.w0];
        uint a1 = tile[lm.w1];
        uint u = (a0 << lm.off0) | (a1 >> lm.rsh);
        r0 = exl3_mul1_decode4(ushort4(
            u >> 16u,
            u >> ((16u - STEP) & 31u),
            u >> ((16u - K2) & 31u),
            u >> ((16u - K2 - STEP) & 31u)));
        r1 = exl3_mul1_decode4(ushort4(
            u >> ((16u - 2u * K2) & 31u),
            u >> ((16u - 2u * K2 - STEP) & 31u),
            u >> ((16u - 3u * K2) & 31u),
            u >> ((16u - 3u * K2 - STEP) & 31u)));
    } else {
        ulong b = exl3_load_lane_bits<K2>(tile, lm);
        r0 = exl3_mul1_decode4(ushort4(
            uint(b >> 48u),
            uint(b >> (48u - STEP)),
            uint(b >> (48u - K2)),
            uint(b >> (48u - K2 - STEP))));
        r1 = exl3_mul1_decode4(ushort4(
            uint(b >> (48u - 2u * K2)),
            uint(b >> (48u - 2u * K2 - STEP)),
            uint(b >> (48u - 3u * K2)),
            uint(b >> (48u - 3u * K2 - STEP))));
    }
    out[0] = r0.xy;
    out[1] = r0.zw;
    out[2] = r1.xy;
    out[3] = r1.zw;
}

// Decode only the 2 pairs (`t = t_col` and `t = t_col + 2`) for NAX register mapping using
// a column-folded `Exl3LaneMap` (`exl3_make_lane_map_col<K2>(e, t_col)`).
// ZERO runtime bit-shift variables; for K2 <= 6 (K1.5..K3), all 4 states fit in one 32-bit `uint`!
template <uint K2>
inline void exl3_decode_k16_colpair_direct(
    device const uint* tile, Exl3LaneMap lm, thread half2& v_lo, thread half2& v_hi)
{
    constexpr uint STEP = (K2 + 1u) >> 1;
    half4 r;
    if (K2 <= 6u) {
        uint a0 = tile[lm.w0];
        uint a1 = tile[lm.w1];
        uint u = (a0 << lm.off0) | ((a1 >> lm.rsh) & lm.lo_mask);
        r = exl3_mul1_decode4(ushort4(
            u >> 16u,
            u >> ((16u - STEP) & 31u),
            u >> ((16u - 2u * K2) & 31u),
            u >> ((16u - 2u * K2 - STEP) & 31u)));
    } else {
        uint a0 = tile[lm.w0];
        uint a1 = tile[lm.w1];
        ulong b;
        if (K2 == 8u) {
            b = ((ulong(a0) << 32) | ulong(a1)) << lm.off0;
        } else {
            uint a2 = tile[lm.w2];
            uint hi = (a0 << lm.off0) | ((a1 >> lm.rsh) & lm.lo_mask);
            uint lo = (a1 << lm.off0) | ((a2 >> lm.rsh) & lm.lo_mask);
            b = (ulong(hi) << 32) | ulong(lo);
        }
        r = exl3_mul1_decode4(ushort4(
            uint(b >> 48u),
            uint(b >> (48u - STEP)),
            uint(b >> (48u - 2u * K2)),
            uint(b >> (48u - 2u * K2 - STEP))));
    }
    v_lo = r.xy;
    v_hi = r.zw;
}

// ---------------------------------------------------------------------------
// Orthonormal 128-point Sylvester Walsh-Hadamard Transform (`fwht128_4x32`)
// ---------------------------------------------------------------------------

// In-register 128-pt orthonormal FWHT across 32 simdgroup lanes (4 floats/lane = 128 floats).
// Returns true iff extreme inputs (> 1e35) triggered an internal 2^-10 pre-scale that was NOT yet
// restored (callers can multiply by 1024.0f after applying sv to avoid overflow).
inline bool fwht128_4x32_ex(thread float (&v)[4], uint lane, bool pre_scaled = false) {
    const float kInvSqrt128 = as_type<float>(0x3DB504F3u);
    bool scale_down = pre_scaled;
    if (!pre_scaled) {
        float bmax = max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3])));
        bmax = simd_max(bmax);
        scale_down = (bmax > 1e35f) && isfinite(bmax);
        if (scale_down) {
            constexpr float kDown = 9.765625e-4f;  // exact 2^-10
            v[0] *= kDown;
            v[1] *= kDown;
            v[2] *= kDown;
            v[3] *= kDown;
        }
    }

    // Stages 0..1 (strides 1, 2 in registers)
    float s0 = v[0] + v[1];
    float d0 = v[0] - v[1];
    float s1 = v[2] + v[3];
    float d1 = v[2] - v[3];
    v[0] = s0 + s1;
    v[1] = d0 + d1;
    v[2] = s0 - s1;
    v[3] = d0 - d1;

    // Stages 2..6 (strides 4, 8, 16, 32, 64 via simd_shuffle_xor)
    EXL3_UNROLL for (uint mask = 1u; mask < 32u; mask <<= 1) {
        bool hi = (lane & mask) != 0u;
        EXL3_UNROLL for (uint i = 0u; i < 4u; ++i) {
            float o = simd_shuffle_xor(v[i], ushort(mask));
            v[i] = hi ? (o - v[i]) : (v[i] + o);
        }
    }
    v[0] *= kInvSqrt128;
    v[1] *= kInvSqrt128;
    v[2] *= kInvSqrt128;
    v[3] *= kInvSqrt128;
    return scale_down;
}

inline void fwht128_4x32(thread float (&v)[4], uint lane) {
    bool sd = fwht128_4x32_ex(v, lane, false);
    if (sd) {
        v[0] *= 1024.0f;
        v[1] *= 1024.0f;
        v[2] *= 1024.0f;
        v[3] *= 1024.0f;
    }
}

// Output-side FWHT128 + sv multiplication + clamped float store for 128 rows in `y_tg[0..127]`.
inline void exl3_epilogue_had128_sv_store(
    threadgroup const float* y_tg,
    device const half* sv,
    device float* out_row_base,
    uint row0,
    uint logical_rows,
    uint lane)
{
    uint c = 4u * lane;
    float v[4] = { y_tg[c], y_tg[c + 1u], y_tg[c + 2u], y_tg[c + 3u] };
    bool sd = fwht128_4x32_ex(v, lane, false);
    half4 sv_h = *(device const half4*)(sv + row0 + c);
    float4 sv_f = float4(sv_h);
    float scale = sd ? 1024.0f : 1.0f;
    float4 yv = float4(v[0] * sv_f.x, v[1] * sv_f.y, v[2] * sv_f.z, v[3] * sv_f.w) * scale;
    uint r = row0 + c;
    if (r + 4u <= logical_rows) {
        *(device float4*)(out_row_base + r) = yv;
    } else {
        if (r < logical_rows) out_row_base[r] = yv.x;
        if (r + 1u < logical_rows) out_row_base[r + 1u] = yv.y;
        if (r + 2u < logical_rows) out_row_base[r + 2u] = yv.z;
        if (r + 3u < logical_rows) out_row_base[r + 3u] = yv.w;
    }
}

// Compute an exact power-of-2 scale (2^e) mapping max finite `bmax` into [16.0, 32.0) for FP16
// staging with zero mantissa rounding, zero subnormal loss, and zero overflow.
inline void exl3_pow2_guard(float bmax, thread float& to_f16, thread float& inv_pow2) {
    if (bmax <= 0.0f || !isfinite(bmax)) {
        to_f16 = 1.0f;
        inv_pow2 = 1.0f;
        return;
    }
    int exp_unbiased = int((as_type<uint>(bmax) >> 23) & 0xFFu) - 127;
    // Target exponent +4 (values in [16.0, 32.0)). Clamp exponent shift to [-120, 120] so
    // both 2^e and 2^-e are normal IEEE-754 floats.
    int e = clamp(4 - exp_unbiased, -120, 120);
    to_f16 = as_type<float>(uint(e + 127) << 23);
    inv_pow2 = as_type<float>(uint(-e + 127) << 23);
}

#ifndef LOOPY_EXL3_DECODE_ONLY

// ===========================================================================
// 1. Input Hadamard-128 Transform Kernels (`x_rot = H_128(x * su)`)
// ===========================================================================

inline float4 exl3_load_x4_clamped(device const float* x_row, uint col0, uint log_cols) {
    if (col0 + 4u <= log_cols) {
        return *(device const float4*)(x_row + col0);
    }
    return float4(
        (col0 < log_cols) ? x_row[col0] : 0.0f,
        (col0 + 1u < log_cols) ? x_row[col0 + 1u] : 0.0f,
        (col0 + 2u < log_cols) ? x_row[col0 + 2u] : 0.0f,
        (col0 + 3u < log_cols) ? x_row[col0 + 3u] : 0.0f);
}

// FP32 output (used by GEMV & shortlist).
// Grid: [ceil((cols/128) / 4), n_tok, 1], Threads: [128, 1, 1] (4 simdgroups = 4 x 128-blocks).
kernel void exl3_had128_in_f32(
    device const float* x [[buffer(0)]],
    device const half* su [[buffer(1)]],
    device float* x_rot [[buffer(2)]],
    constant Exl3HadInParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint tok = tgp.y;
    uint blk128 = tgp.x * 4u + sgid;
    uint n_blk128 = p.cols >> 7;
    if (tok >= p.n_tok || blk128 >= n_blk128) return;

    uint col0 = blk128 * 128u + 4u * lane;
    uint log_cols = (p.logical_cols == 0u) ? p.cols : p.logical_cols;
    float4 xv = exl3_load_x4_clamped(x + tok * p.x_stride, col0, log_cols);
    float4 sv = float4(*(device const half4*)(su + col0));
    float xmax = simd_max(max(max(fabs(xv.x), fabs(xv.y)), max(fabs(xv.z), fabs(xv.w))));
    float smax = simd_max(max(max(fabs(sv.x), fabs(sv.y)), max(fabs(sv.z), fabs(sv.w))));
    bool pre_down = isfinite(xmax) && isfinite(smax) && ((xmax > 1e33f) || (xmax * smax > 1e35f));
    if (pre_down) xv *= 9.765625e-4f;
    float v[4] = { xv.x * sv.x, xv.y * sv.y, xv.z * sv.z, xv.w * sv.w };
    bool sd = fwht128_4x32_ex(v, lane, pre_down);
    float restore = sd ? 1024.0f : 1.0f;
    *(device float4*)(x_rot + tok * p.out_stride + col0) = float4(v[0], v[1], v[2], v[3]) * restore;
}

// FP16 staged output with exact per-256-K power-of-2 guard scale `x_pow2[tok, kb]`.
// Zero-pads tokens in [n_tok, n_tok_pad) so MMA and NAX can read full M-tiles safely.
// Grid: [ceil(n_kb / 4), n_tok_pad, 1], Threads: [128, 1, 1] (1 simdgroup = 1 kb = 256 cols).
kernel void exl3_had128_in_f16(
    device const float* x [[buffer(0)]],
    device const half* su [[buffer(1)]],
    device half* x_rot_h [[buffer(2)]],
    device float* x_pow2 [[buffer(3)]],
    constant Exl3HadInParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint tok = tgp.y;
    uint kb = tgp.x * 4u + sgid;
    if (tok >= p.n_tok_pad || kb >= p.n_kb) return;

    uint base_col = kb * 256u;
    if (tok >= p.n_tok) {
        *(device half4*)(x_rot_h + tok * p.out_stride + base_col + 4u * lane) = half4(0.0h);
        *(device half4*)(x_rot_h + tok * p.out_stride + base_col + 128u + 4u * lane) = half4(0.0h);
        if (lane == 0u) x_pow2[tok * p.n_kb + kb] = 0.0f;
        return;
    }

    uint c0 = base_col + 4u * lane;
    uint c1 = base_col + 128u + 4u * lane;
    uint log_cols = (p.logical_cols == 0u) ? p.cols : p.logical_cols;
    device const float* x_row = x + tok * p.x_stride;
    float4 x0 = exl3_load_x4_clamped(x_row, c0, log_cols);
    float4 x1 = exl3_load_x4_clamped(x_row, c1, log_cols);
    float4 s0 = float4(*(device const half4*)(su + c0));
    float4 s1 = float4(*(device const half4*)(su + c1));

    float xm0 = max(max(fabs(x0.x), fabs(x0.y)), max(fabs(x0.z), fabs(x0.w)));
    float xm1 = max(max(fabs(x1.x), fabs(x1.y)), max(fabs(x1.z), fabs(x1.w)));
    float sm0 = max(max(fabs(s0.x), fabs(s0.y)), max(fabs(s0.z), fabs(s0.w)));
    float sm1 = max(max(fabs(s1.x), fabs(s1.y)), max(fabs(s1.z), fabs(s1.w)));
    float xmax = simd_max(max(xm0, xm1));
    float smax = simd_max(max(sm0, sm1));
    bool pre_down = isfinite(xmax) && isfinite(smax) && ((xmax > 1e33f) || (xmax * smax > 1e35f));
    if (pre_down) {
        constexpr float kDown = 9.765625e-4f;
        x0 *= kDown;
        x1 *= kDown;
    }

    float v0[4] = { x0.x * s0.x, x0.y * s0.y, x0.z * s0.z, x0.w * s0.w };
    float v1[4] = { x1.x * s1.x, x1.y * s1.y, x1.z * s1.z, x1.w * s1.w };
    bool sd0 = fwht128_4x32_ex(v0, lane, pre_down);
    bool sd1 = fwht128_4x32_ex(v1, lane, pre_down);
    // Align both halves if only one triggered scale_down.
    bool sd = sd0 || sd1;
    if (sd && !sd0) {
        EXL3_UNROLL for (uint i = 0u; i < 4u; ++i) v0[i] *= 9.765625e-4f;
    }
    if (sd && !sd1) {
        EXL3_UNROLL for (uint i = 0u; i < 4u; ++i) v1[i] *= 9.765625e-4f;
    }

    float bm0 = max(max(fabs(v0[0]), fabs(v0[1])), max(fabs(v0[2]), fabs(v0[3])));
    float bm1 = max(max(fabs(v1[0]), fabs(v1[1])), max(fabs(v1[2]), fabs(v1[3])));
    float bmax = simd_max(max(bm0, bm1));

    float to_f16, inv_pow2;
    exl3_pow2_guard(bmax, to_f16, inv_pow2);
    *(device half4*)(x_rot_h + tok * p.out_stride + c0) =
        half4(v0[0] * to_f16, v0[1] * to_f16, v0[2] * to_f16, v0[3] * to_f16);
    *(device half4*)(x_rot_h + tok * p.out_stride + c1) =
        half4(v1[0] * to_f16, v1[1] * to_f16, v1[2] * to_f16, v1[3] * to_f16);
    if (lane == 0u) {
        x_pow2[tok * p.n_kb + kb] = sd ? (inv_pow2 * 1024.0f) : inv_pow2;
    }
}

// ===========================================================================
// 2. Exact-Wire EXL3 GEMV (`T=1`, `T=2`, `T=4`) with Fused Output FWHT128 + sv
// ===========================================================================

template <uint K2, uint NT>
inline void exl3_gemv_strip_accum(
    device const uint* wire,
    device const float* x_rot,
    uint rb,
    uint n_kb,
    uint kb_begin,
    uint kb_end,
    uint x_stride,
    uint tok0,
    uint live_nt,
    uint strip,
    uint lane,
    thread float (&acc0)[NT],
    thread float (&acc1)[NT])
{
    constexpr uint CHUNK_WORDS = 512u * K2;
    constexpr uint TILE_WORDS = 4u * K2;
    constexpr uint STRIP_WORDS = 64u * K2;
    const uint q = lane & 3u;
    const Exl3LaneMap lm = exl3_make_lane_map<K2>(lane);

    float2 a0[NT];
    float2 a1[NT];
    EXL3_UNROLL for (uint t = 0u; t < NT; ++t) {
        a0[t] = float2(0.0f);
        a1[t] = float2(0.0f);
    }

    device const uint* strip_ptr =
        wire + (ulong(rb) * ulong(n_kb) + ulong(kb_begin)) * ulong(CHUNK_WORDS) + ulong(strip) * ulong(STRIP_WORDS);

    for (uint kb = kb_begin; kb < kb_end; ++kb) {
        uint col_kb = kb * 256u + 2u * q;

        EXL3_UNROLL for (uint ks = 0u; ks < 16u; ++ks) {
            half2 v[4];
            exl3_decode_k16_direct<K2>(strip_ptr + ks * TILE_WORDS, lm, v);
            float2 f0 = float2(v[0]);
            float2 f1 = float2(v[1]);
            float2 f2 = float2(v[2]);
            float2 f3 = float2(v[3]);
            uint c_lo = col_kb + ks * 16u;
            EXL3_UNROLL for (uint t = 0u; t < NT; ++t) {
                uint tidx = (t < live_nt) ? (tok0 + t) : tok0;
                device const float* xp = x_rot + tidx * x_stride + c_lo;
                float2 xl = *(device const float2*)(xp);
                float2 xh = *(device const float2*)(xp + 8u);
                a0[t] = fma(f0, xl, a0[t]);
                a0[t] = fma(f1, xh, a0[t]);
                a1[t] = fma(f2, xl, a1[t]);
                a1[t] = fma(f3, xh, a1[t]);
            }
        }
        strip_ptr += CHUNK_WORDS;
    }

    // Reduce across the 4 lanes `q = 0..3` sharing each row `g` and `g + 8`.
    EXL3_UNROLL for (uint t = 0u; t < NT; ++t) {
        float s0 = a0[t].x + a0[t].y;
        float s1 = a1[t].x + a1[t].y;
        s0 += simd_shuffle_xor(s0, ushort(1));
        s0 += simd_shuffle_xor(s0, ushort(2));
        s1 += simd_shuffle_xor(s1, ushort(1));
        s1 += simd_shuffle_xor(s1, ushort(2));
        acc0[t] = s0;
        acc1[t] = s1;
    }
}

template <uint K2, uint NT>
inline void exl3_gemv_body(
    device const uint* wire,
    device const half* sv,
    device const float* x_rot,
    device float* out,
    constant Exl3LinearParams& p,
    threadgroup float* y_tg,
    uint rb,
    uint tok0,
    uint sgid,
    uint lane)
{
    uint live_nt = min(NT, p.n_tok - tok0);
    float acc0[NT];
    float acc1[NT];
    exl3_gemv_strip_accum<K2, NT>(
        wire, x_rot, rb, p.n_kb, 0u, p.n_kb, p.x_stride, tok0, live_nt, sgid, lane, acc0, acc1);

    uint g = lane >> 2;
    uint q = lane & 3u;
    if (q == 0u) {
        EXL3_UNROLL for (uint t = 0u; t < NT; ++t) {
            y_tg[t * 128u + sgid * 16u + g] = acc0[t];
            y_tg[t * 128u + sgid * 16u + g + 8u] = acc1[t];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each simdgroup sgid < live_nt transforms one token's 128 rows in parallel.
    if (sgid < live_nt) {
        uint tok = tok0 + sgid;
        exl3_epilogue_had128_sv_store(
            y_tg + sgid * 128u, sv, out + tok * p.out_stride, rb * 128u, p.rows, lane);
    }
}

// Single-pass fused GEMV + FWHT128 + sv.
// Grid: [padded_rows / 128, ceil(n_tok / NT), 1], Threads: [256, 1, 1] (8 simdgroups = 128 rows).
kernel void exl3_gemv(
    device const uint* wire [[buffer(0)]],
    device const half* sv [[buffer(1)]],
    device const float* x_rot [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Exl3LinearParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float y_tg[4u * 128u];
    uint rb = tgp.x;
    uint nt = (FC_N_TOK == 4u) ? 4u : ((FC_N_TOK == 2u) ? 2u : 1u);
    uint tok0 = tgp.y * nt;
    if (rb * 128u >= p.padded_rows || tok0 >= p.n_tok) return;

#define EXL3_RUN_GEMV(K2)                                                                     \
    if (FC_N_TOK == 4u) exl3_gemv_body<K2, 4u>(wire, sv, x_rot, out, p, y_tg, rb, tok0, sgid, lane); \
    else if (FC_N_TOK == 2u) exl3_gemv_body<K2, 2u>(wire, sv, x_rot, out, p, y_tg, rb, tok0, sgid, lane); \
    else exl3_gemv_body<K2, 1u>(wire, sv, x_rot, out, p, y_tg, rb, tok0, sgid, lane);
    EXL3_SWITCH_K2(EXL3_RUN_GEMV)
#undef EXL3_RUN_GEMV
}

// ===========================================================================
// 3. Split-K GEMV (`T=1`, small-row matrices like k_proj / v_proj / q_proj / o_proj)
// ===========================================================================

// Stage 1: Grid [padded_rows / 128, k_split, 1], Threads [256, 1, 1].
// Writes raw `y_rot` partials to `partials[ks * padded_rows + row]`.
kernel void exl3_gemv_splitk(
    device const uint* wire [[buffer(0)]],
    device const float* x_rot [[buffer(1)]],
    device float* partials [[buffer(2)]],
    constant Exl3LinearParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint rb = tgp.x;
    uint ks = tgp.y;
    if (rb * 128u >= p.padded_rows || ks >= p.k_split) return;

    uint kb_begin = (p.n_kb * ks) / p.k_split;
    uint kb_end = (p.n_kb * (ks + 1u)) / p.k_split;
    float acc0[1];
    float acc1[1];
#define EXL3_RUN_SK(K2) \
    exl3_gemv_strip_accum<K2, 1u>(wire, x_rot, rb, p.n_kb, kb_begin, kb_end, p.x_stride, 0u, 1u, sgid, lane, acc0, acc1);
    EXL3_SWITCH_K2(EXL3_RUN_SK)
#undef EXL3_RUN_SK

    uint g = lane >> 2;
    uint q = lane & 3u;
    if (q == 0u) {
        uint row_base = rb * 128u + sgid * 16u;
        device float* dst = partials + ks * p.padded_rows + row_base;
        dst[g] = acc0[0];
        dst[g + 8u] = acc1[0];
    }
}

// Stage 2: Sum `k_split` partials, apply `fwht128_4x32` + `* sv`, store clamped `out`.
// Grid: [ceil((padded_rows / 128) / 4), 1, 1], Threads: [128, 1, 1] (4 simdgroups = 4 rb blocks).
kernel void exl3_splitk_reduce_had128_out(
    device const float* partials [[buffer(0)]],
    device const half* sv [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant Exl3LinearParams& p [[buffer(3)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint rb = tgp * 4u + sgid;
    uint row0 = rb * 128u;
    if (row0 >= p.padded_rows) return;

    uint c = 4u * lane;
    float4 sum = float4(0.0f);
    for (uint ks = 0u; ks < p.k_split; ++ks) {
        sum += *(device const float4*)(partials + ks * p.padded_rows + row0 + c);
    }
    float v[4] = { sum.x, sum.y, sum.z, sum.w };
    bool sd = fwht128_4x32_ex(v, lane, false);
    float4 sv_f = float4(*(device const half4*)(sv + row0 + c));
    float scale = sd ? 1024.0f : 1.0f;
    float4 yv = float4(v[0] * sv_f.x, v[1] * sv_f.y, v[2] * sv_f.z, v[3] * sv_f.w) * scale;
    uint r = row0 + c;
    if (r + 4u <= p.rows) {
        *(device float4*)(out + r) = yv;
    } else {
        if (r < p.rows) out[r] = yv.x;
        if (r + 1u < p.rows) out[r + 1u] = yv.y;
        if (r + 2u < p.rows) out[r + 2u] = yv.z;
        if (r + 3u < p.rows) out[r + 3u] = yv.w;
    }
}

// ===========================================================================
// 4. Metal 3.2 Batched GEMM (`simdgroup_half8x8`, `T=4..64+`)
// ===========================================================================

// Each TG has 8 simdgroups = 128 output rows (1 rb block) and computes TM tokens (8, 16, or 32).
// Inside the K loop, each simdgroup decodes its own 16x16 weight tile into its own private
// threadgroup half[16][24] slice (padded stride 24 breaks bank conflicts) using warp-local
// simdgroup_barrier only (ZERO threadgroup_barrier inside the K loop!).
#define EXL3_MMA_W_LD 24u

// Clean MSL 3.2 batched GEMM: keeps C in per-simdgroup threadgroup float[TM][128] (4 KB for TM=8,
// 8 KB for TM=16, 16 KB for TM=32 across all 8 simdgroups) so `C += Tacc * x_pow2[tok, kb]` is a
// simple coalesced float4 FMA once per 256 K-cols, with zero threadgroup_barrier inside the K loop!
template <uint K2, uint TM>
inline void exl3_gemm_mma_body(
    device const uint* wire,
    device const half* sv,
    device const half* x_rot_h,
    device const float* x_pow2,
    device float* out,
    constant Exl3LinearParams& p,
    threadgroup half* w_all,
    threadgroup float* y_all,
    uint rb,
    uint tok0,
    uint sgid,
    uint lane)
{
    constexpr uint MT = TM / 8u;
    constexpr uint CHUNK_WORDS = 512u * K2;
    constexpr uint TILE_WORDS = 4u * K2;
    constexpr uint STRIP_WORDS = 64u * K2;
    const uint g = lane >> 2;
    const uint q = lane & 3u;
    const Exl3LaneMap lm = exl3_make_lane_map<K2>(lane);
    threadgroup half* w_sg = w_all + sgid * (16u * EXL3_MMA_W_LD);
    EXL3_UNROLL for (uint m = 0u; m < MT; ++m) {
        uint tr = m * 8u + g;
        *(threadgroup float4*)(y_all + tr * 128u + sgid * 16u + q * 4u) = float4(0.0f);
    }
    threadgroup float* t_sg = (threadgroup float*)w_sg;

    for (uint kb = 0u; kb < p.n_kb; ++kb) {
        device const uint* strip_ptr =
            wire + (ulong(rb) * ulong(p.n_kb) + ulong(kb)) * ulong(CHUNK_WORDS) + ulong(sgid) * ulong(STRIP_WORDS);
        simdgroup_float8x8 Tacc[MT][2];
        EXL3_UNROLL for (uint m = 0u; m < MT; ++m) {
            Tacc[m][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            Tacc[m][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        EXL3_UNROLL for (uint ks = 0u; ks < 16u; ++ks) {
            half2 v[4];
            exl3_decode_k16_direct<K2>(strip_ptr + ks * TILE_WORDS, lm, v);
            *(threadgroup half2*)(w_sg + g * EXL3_MMA_W_LD + 2u * q) = v[0];
            *(threadgroup half2*)(w_sg + g * EXL3_MMA_W_LD + 2u * q + 8u) = v[1];
            *(threadgroup half2*)(w_sg + (g + 8u) * EXL3_MMA_W_LD + 2u * q) = v[2];
            *(threadgroup half2*)(w_sg + (g + 8u) * EXL3_MMA_W_LD + 2u * q + 8u) = v[3];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint col_t = kb * 256u + ks * 16u;
            EXL3_UNROLL for (uint k0 = 0u; k0 < 16u; k0 += 8u) {
                simdgroup_half8x8 W0, W1;
                simdgroup_load(W0, w_sg + k0, EXL3_MMA_W_LD, ulong2(0, 0), true);
                simdgroup_load(W1, w_sg + 8u * EXL3_MMA_W_LD + k0, EXL3_MMA_W_LD, ulong2(0, 0), true);
                EXL3_UNROLL for (uint m = 0u; m < MT; ++m) {
                    simdgroup_half8x8 A;
                    simdgroup_load(A, x_rot_h + (tok0 + m * 8u) * p.x_stride + col_t + k0, p.x_stride);
                    simdgroup_multiply_accumulate(Tacc[m][0], A, W0, Tacc[m][0]);
                    simdgroup_multiply_accumulate(Tacc[m][1], A, W1, Tacc[m][1]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Fold scaled 256-K chunk totals into y_all[tok_local][sgid*16 .. +15].
        EXL3_UNROLL for (uint m = 0u; m < MT; ++m) {
            simdgroup_store(Tacc[m][0], t_sg, 16u);
            simdgroup_store(Tacc[m][1], t_sg + 8u, 16u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint tr = m * 8u + g;
            float pw = x_pow2[(tok0 + tr) * p.n_kb + kb];
            float4 tv = *(threadgroup float4*)(t_sg + g * 16u + q * 4u);
            threadgroup float4* dst = (threadgroup float4*)(y_all + tr * 128u + sgid * 16u + q * 4u);
            *dst = fma(tv, pw, *dst);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // One barrier across the 8 simdgroups, then all 8 simdgroups apply FWHT128 + sv in parallel!
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint live = min(TM, p.n_tok - tok0);
    for (uint t_base = 0u; t_base < live; t_base += 8u) {
        uint tl = t_base + sgid;
        if (tl < live) {
            exl3_epilogue_had128_sv_store(
                y_all + tl * 128u, sv, out + (tok0 + tl) * p.out_stride, rb * 128u, p.rows, lane);
        }
    }
}

// Grid: [padded_rows / 128, ceil(n_tok / TM), 1], Threads: [256, 1, 1].
// Threadgroup(0): 8 * 16 * 24 * 2 = 6144 bytes (w_all).
// Threadgroup(1): TM * 128 * 4 bytes (4096 B for TM=8, 8192 B for TM=16, 16384 B for TM=32).
kernel void exl3_gemm_mma(
    device const uint* wire [[buffer(0)]],
    device const half* sv [[buffer(1)]],
    device const half* x_rot_h [[buffer(2)]],
    device const float* x_pow2 [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant Exl3LinearParams& p [[buffer(5)]],
    threadgroup half* w_all [[threadgroup(0)]],
    threadgroup float* y_all [[threadgroup(1)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint tm = (FC_N_TOK == 32u) ? 32u : ((FC_N_TOK == 16u) ? 16u : 8u);
    uint rb = tgp.x;
    uint tok0 = tgp.y * tm;
    if (rb * 128u >= p.padded_rows || tok0 >= p.n_tok) return;

#define EXL3_RUN_MMA(K2)                                                                                \
    if (FC_N_TOK == 32u) exl3_gemm_mma_body<K2, 32u>(wire, sv, x_rot_h, x_pow2, out, p, w_all, y_all, rb, tok0, sgid, lane); \
    else if (FC_N_TOK == 16u) exl3_gemm_mma_body<K2, 16u>(wire, sv, x_rot_h, x_pow2, out, p, w_all, y_all, rb, tok0, sgid, lane); \
    else exl3_gemm_mma_body<K2, 8u>(wire, sv, x_rot_h, x_pow2, out, p, w_all, y_all, rb, tok0, sgid, lane);
    EXL3_SWITCH_K2(EXL3_RUN_MMA)
#undef EXL3_RUN_MMA
}

// ===========================================================================
// 5. Fused Gate + Up + SwiGLU (`silu(gate @ x) * (up @ x)` with independent su & rates!)
// ===========================================================================

template <uint NT>
inline void exl3_gate_up_swiglu_gemv_body(
    device const uint* w_gate,
    device const half* sv_gate,
    device const float* x_rot_gate,
    device const uint* w_up,
    device const half* sv_up,
    device const float* x_rot_up,
    device float* out,
    constant Exl3GateUpParams& p,
    threadgroup float* yg_tg,
    threadgroup float* yu_tg,
    uint rb,
    uint tok0,
    uint sgid,
    uint lane)
{
    uint live_nt = min(NT, p.n_tok - tok0);
    uint g = lane >> 2;
    uint q = lane & 3u;
    float a0[NT], a1[NT];

#define EXL3_GU_GATE(K2) \
    exl3_gemv_strip_accum<K2, NT>(w_gate, x_rot_gate, rb, p.n_kb, 0u, p.n_kb, p.x_stride, tok0, live_nt, sgid, lane, a0, a1);
    EXL3_SWITCH_K2(EXL3_GU_GATE)
#undef EXL3_GU_GATE

    if (q == 0u) {
        EXL3_UNROLL for (uint t = 0u; t < NT; ++t) {
            yg_tg[t * 128u + sgid * 16u + g] = a0[t];
            yg_tg[t * 128u + sgid * 16u + g + 8u] = a1[t];
        }
    }

#define EXL3_GU_UP(K2) \
    exl3_gemv_strip_accum<K2, NT>(w_up, x_rot_up, rb, p.n_kb, 0u, p.n_kb, p.x_stride, tok0, live_nt, sgid, lane, a0, a1);
    EXL3_SWITCH_K2_OF(FC_QUANT_TYPE_2, EXL3_GU_UP)
#undef EXL3_GU_UP

    if (q == 0u) {
        EXL3_UNROLL for (uint t = 0u; t < NT; ++t) {
            yu_tg[t * 128u + sgid * 16u + g] = a0[t];
            yu_tg[t * 128u + sgid * 16u + g + 8u] = a1[t];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid < live_nt) {
        uint tok = tok0 + sgid;
        uint row0 = rb * 128u;
        uint c = 4u * lane;
        float vg[4] = { yg_tg[sgid * 128u + c], yg_tg[sgid * 128u + c + 1u], yg_tg[sgid * 128u + c + 2u], yg_tg[sgid * 128u + c + 3u] };
        float vu[4] = { yu_tg[sgid * 128u + c], yu_tg[sgid * 128u + c + 1u], yu_tg[sgid * 128u + c + 2u], yu_tg[sgid * 128u + c + 3u] };
        bool sdg = fwht128_4x32_ex(vg, lane, false);
        bool sdu = fwht128_4x32_ex(vu, lane, false);
        float4 svg = float4(*(device const half4*)(sv_gate + row0 + c));
        float4 svu = float4(*(device const half4*)(sv_up + row0 + c));
        float4 gv = float4(vg[0] * svg.x, vg[1] * svg.y, vg[2] * svg.z, vg[3] * svg.w) * (sdg ? 1024.0f : 1.0f);
        float4 uv = float4(vu[0] * svu.x, vu[1] * svu.y, vu[2] * svu.z, vu[3] * svu.w) * (sdu ? 1024.0f : 1.0f);
        float4 ov = (gv / (1.0f + exp(-gv))) * uv;
        uint r = row0 + c;
        device float* dst = out + tok * p.out_stride;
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

kernel void exl3_gate_up_swiglu_gemv(
    device const uint* w_gate [[buffer(0)]],
    device const half* sv_gate [[buffer(1)]],
    device const float* x_rot_gate [[buffer(2)]],
    device const uint* w_up [[buffer(3)]],
    device const half* sv_up [[buffer(4)]],
    device const float* x_rot_up [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant Exl3GateUpParams& p [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float yg_tg[4u * 128u];
    threadgroup float yu_tg[4u * 128u];
    uint rb = tgp.x;
    uint nt = (FC_N_TOK == 4u) ? 4u : ((FC_N_TOK == 2u) ? 2u : 1u);
    uint tok0 = tgp.y * nt;
    if (rb * 128u >= p.padded_rows || tok0 >= p.n_tok) return;

    if (FC_N_TOK == 4u) {
        exl3_gate_up_swiglu_gemv_body<4u>(w_gate, sv_gate, x_rot_gate, w_up, sv_up, x_rot_up, out, p, yg_tg, yu_tg, rb, tok0, sgid, lane);
    } else if (FC_N_TOK == 2u) {
        exl3_gate_up_swiglu_gemv_body<2u>(w_gate, sv_gate, x_rot_gate, w_up, sv_up, x_rot_up, out, p, yg_tg, yu_tg, rb, tok0, sgid, lane);
    } else {
        exl3_gate_up_swiglu_gemv_body<1u>(w_gate, sv_gate, x_rot_gate, w_up, sv_up, x_rot_up, out, p, yg_tg, yu_tg, rb, tok0, sgid, lane);
    }
}

// ===========================================================================
// 6. EXL3 K2 LM Head: Fused Argmax, Direct Shortlist, and Top-K Selection
// ===========================================================================

inline bool exl3_better(float av, uint ai, float bv, uint bi) {
    return (av > bv) || (av == bv && ai < bi);
}

inline float exl3_apply_logit_post(float v, float scale, float softcap) {
    if (scale != 0.0f) v *= scale;
    if (softcap > 0.0f) v = softcap * tanh(v / softcap);
    return v;
}

// Stage 1: Fused EXL3 lm_head matvec + FWHT128 + sv + logit_scale/softcap + per-128-row argmax.
// Grid: [padded_vocab / 128, n_tok, 1], Threads: [256, 1, 1].
// Writes `part_val[tok * n_rb + rb]` and `part_idx[tok * n_rb + rb]`.
kernel void exl3_lm_head_argmax_s1(
    device const uint* wire [[buffer(0)]],
    device const half* sv [[buffer(1)]],
    device const float* x_rot [[buffer(2)]],
    device float* part_val [[buffer(3)]],
    device uint* part_idx [[buffer(4)]],
    constant Exl3LmHeadParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float y_tg[128u];
    uint rb = tgp.x;
    uint tok = tgp.y;
    uint n_rb = p.padded_vocab >> 7;
    if (rb >= n_rb || tok >= p.n_tok) return;

    float acc0[1], acc1[1];
#define EXL3_LM_S1(K2) \
    exl3_gemv_strip_accum<K2, 1u>(wire, x_rot, rb, p.n_kb, 0u, p.n_kb, p.x_stride, tok, 1u, sgid, lane, acc0, acc1);
    EXL3_SWITCH_K2(EXL3_LM_S1)
#undef EXL3_LM_S1

    uint g = lane >> 2;
    uint q = lane & 3u;
    if (q == 0u) {
        y_tg[sgid * 16u + g] = acc0[0];
        y_tg[sgid * 16u + g + 8u] = acc1[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        uint row0 = rb * 128u;
        uint c = 4u * lane;
        float v[4] = { y_tg[c], y_tg[c + 1u], y_tg[c + 2u], y_tg[c + 3u] };
        bool sd = fwht128_4x32_ex(v, lane, false);
        float4 sv_f = float4(*(device const half4*)(sv + row0 + c));
        float scale = sd ? 1024.0f : 1.0f;
        float yv[4] = {
            v[0] * sv_f.x * scale,
            v[1] * sv_f.y * scale,
            v[2] * sv_f.z * scale,
            v[3] * sv_f.w * scale
        };

        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        EXL3_UNROLL for (uint j = 0u; j < 4u; ++j) {
            uint r = row0 + c + j;
            if (r < p.logical_vocab) {
                float lv = exl3_apply_logit_post(yv[j], p.logit_scale, p.softcap);
                if (exl3_better(lv, r, bv, bi)) { bv = lv; bi = r; }
            }
        }
        EXL3_UNROLL for (uint off = 16u; off >= 1u; off >>= 1) {
            float ov = simd_shuffle_xor(bv, ushort(off));
            uint oi = simd_shuffle_xor(bi, ushort(off));
            if (exl3_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) {
            part_val[tok * n_rb + rb] = bv;
            part_idx[tok * n_rb + rb] = bi;
        }
    }
}

// Stage 2: Final argmax reduction over `n_rb` partials per token.
// Grid: [n_tok, 1, 1], Threads: [256, 1, 1].
kernel void exl3_lm_head_argmax_s2(
    device const float* part_val [[buffer(0)]],
    device const uint* part_idx [[buffer(1)]],
    device uint* out_tok [[buffer(2)]],
    device float* out_val [[buffer(3)]],
    constant Exl3LmHeadParams& p [[buffer(4)]],
    uint tok [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tok >= p.n_tok) return;
    uint n_rb = p.padded_vocab >> 7;
    uint base = tok * n_rb;
    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint i = tid; i < n_rb; i += 256u) {
        float v = part_val[base + i];
        uint idx = part_idx[base + i];
        if (exl3_better(v, idx, bv, bi)) { bv = v; bi = idx; }
    }
    EXL3_UNROLL for (uint off = 16u; off >= 1u; off >>= 1) {
        float ov = simd_shuffle_xor(bv, ushort(off));
        uint oi = simd_shuffle_xor(bi, ushort(off));
        if (exl3_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    if (lane == 0u) { sg_v[sgid] = bv; sg_i[sgid] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv = sg_v[0];
        uint fi = sg_i[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (exl3_better(sg_v[s], sg_i[s], fv, fi)) { fv = sg_v[s]; fi = sg_i[s]; }
        }
        out_tok[tok] = fi;
        out_val[tok] = fv;
    }
}

// Shortlist exact logit refinement for GPU-resident `cand_ids[n_tok][n_cand]`.
// Evaluates the 128-row EXL3 block containing each candidate ID, runs FWHT128 + sv, and writes
// exact raw logit `out_logits[tok * n_cand + cid_idx]`.
// Grid: [n_cand, n_tok, 1], Threads: [256, 1, 1].
kernel void exl3_lm_head_shortlist(
    device const uint* wire [[buffer(0)]],
    device const half* sv [[buffer(1)]],
    device const float* x_rot [[buffer(2)]],
    device const uint* cand_ids [[buffer(3)]],
    device float* out_logits [[buffer(4)]],
    constant Exl3LmHeadParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float y_tg[128u];
    uint ci = tgp.x;
    uint tok = tgp.y;
    if (ci >= p.n_cand || tok >= p.n_tok) return;

    uint row = cand_ids[tok * p.n_cand + ci];
    if (row >= p.logical_vocab) {
        if (sgid == 0u && lane == 0u) {
            out_logits[tok * p.n_cand + ci] = -INFINITY;
        }
        return;
    }
    uint rb = row >> 7;
    uint r_in = row & 127u;

    float acc0[1], acc1[1];
#define EXL3_LM_SL(K2) \
    exl3_gemv_strip_accum<K2, 1u>(wire, x_rot, rb, p.n_kb, 0u, p.n_kb, p.x_stride, tok, 1u, sgid, lane, acc0, acc1);
    EXL3_SWITCH_K2(EXL3_LM_SL)
#undef EXL3_LM_SL

    uint g = lane >> 2;
    uint q = lane & 3u;
    if (q == 0u) {
        y_tg[sgid * 16u + g] = acc0[0];
        y_tg[sgid * 16u + g + 8u] = acc1[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        uint row0 = rb * 128u;
        uint c = 4u * lane;
        float v[4] = { y_tg[c], y_tg[c + 1u], y_tg[c + 2u], y_tg[c + 3u] };
        bool sd = fwht128_4x32_ex(v, lane, false);
        uint target_lane = r_in >> 2;
        if (lane == target_lane) {
            uint j = r_in & 3u;
            float sv_val = float(sv[row0 + r_in]);
            float scale = sd ? 1024.0f : 1.0f;
            out_logits[tok * p.n_cand + ci] = v[j] * sv_val * scale;
        }
    }
}

// 1-TG per token GPU top_m (<= 256) coarse shortlist filter + 128-row block (`rb = row >> 7`)
// deduplicator. Eliminates the 1024-candidate EXL3 shortlist blowup (207-247 MiB -> <= 60 MiB):
//   1. Selects the global top `top_m` (`p.top_k`, typically 64) coarse candidates from
//      `cand_ids[tok][0..p.n_cand]` by coarse score `cand_vals[tok][0..p.n_cand]`.
//   2. Deduplicates their 128-row EXL3 blocks `rb = id >> 7` into `unique_rbs[tok][0..top_m]`
//      (padded with `0xFFFFFFFFu` for unused slots so `exl3_lm_head_shortlist_dedup` exits
//      immediately with zero DRAM reads for duplicates).
// Grid: [n_tok, 1, 1], Threads: [256, 1, 1].
kernel void exl3_shortlist_filter_dedup(
    device const uint* cand_ids [[buffer(0)]],
    device const float* cand_vals [[buffer(1)]],
    device uint* filt_ids [[buffer(2)]],
    device uint* unique_rbs [[buffer(3)]],
    device float* out_logits [[buffer(4)]],
    constant Exl3LmHeadParams& p [[buffer(5)]],
    uint tok [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tok >= p.n_tok) return;
    uint m_cand = p.n_cand;
    uint top_m = min(p.top_k, 256u);
    uint src_base = tok * m_cand;
    uint dst_base = tok * top_m;

    // Cache up to 4 candidates/thread in registers (covers m_cand <= 1024 with 256 threads).
    float r_val[4];
    uint r_id[4];
    EXL3_UNROLL for (uint j = 0u; j < 4u; ++j) {
        uint idx = tid + j * 256u;
        if (idx < m_cand) {
            uint row = cand_ids[src_base + idx];
            r_id[j] = row;
            r_val[j] = (row < p.logical_vocab) ? cand_vals[src_base + idx] : -INFINITY;
        } else {
            r_id[j] = 0xFFFFFFFFu;
            r_val[j] = -INFINITY;
        }
    }

    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    threadgroup uint sg_pos[8];
    threadgroup uint f_ids[256];
    threadgroup uint u_rbs[256];

    for (uint k = 0u; k < top_m; ++k) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        uint bp = 0xFFFFFFFFu;
        // Fast path for m_cand <= 1024 (common case: 1024); fallback scan for larger m_cand.
        EXL3_UNROLL for (uint j = 0u; j < 4u; ++j) {
            if (exl3_better(r_val[j], r_id[j], bv, bi)) {
                bv = r_val[j];
                bi = r_id[j];
                bp = tid + j * 256u;
            }
        }
        if (m_cand > 1024u) {
            for (uint idx = tid + 1024u; idx < m_cand; idx += 256u) {
                uint row = cand_ids[src_base + idx];
                if (row >= p.logical_vocab) continue;
                bool used = false;
                for (uint prev = 0u; prev < k; ++prev) {
                    if (f_ids[prev] == row) { used = true; break; }
                }
                if (used) continue;
                float v = cand_vals[src_base + idx];
                if (exl3_better(v, row, bv, bi)) {
                    bv = v;
                    bi = row;
                    bp = idx;
                }
            }
        }

        EXL3_UNROLL for (uint off = 16u; off >= 1u; off >>= 1) {
            float ov = simd_shuffle_xor(bv, ushort(off));
            uint oi = simd_shuffle_xor(bi, ushort(off));
            uint op = simd_shuffle_xor(bp, ushort(off));
            if (exl3_better(ov, oi, bv, bi)) { bv = ov; bi = oi; bp = op; }
        }
        if (lane == 0u) {
            sg_v[sgid] = bv;
            sg_i[sgid] = bi;
            sg_pos[sgid] = bp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float fv = sg_v[0];
            uint fi = sg_i[0];
            uint fp = sg_pos[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (exl3_better(sg_v[s], sg_i[s], fv, fi)) {
                    fv = sg_v[s];
                    fi = sg_i[s];
                    fp = sg_pos[s];
                }
            }
            f_ids[k] = fi;
            sg_i[0] = fi;
            sg_pos[0] = fp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint picked_id = sg_i[0];
        uint picked_pos = sg_pos[0];
        // Mask out both the picked slot and any duplicate coarse entries with the same token ID.
        EXL3_UNROLL for (uint j = 0u; j < 4u; ++j) {
            uint idx = tid + j * 256u;
            if (idx == picked_pos || r_id[j] == picked_id) {
                r_val[j] = -INFINITY;
                r_id[j] = 0xFFFFFFFFu;
            }
        }
    }

    // Deduplicate 128-row blocks `rb = id >> 7` on thread 0 (top_m <= 256, typically 64).
    if (tid == 0u) {
        uint n_uniq = 0u;
        for (uint k = 0u; k < top_m; ++k) {
            uint row = f_ids[k];
            if (row >= p.logical_vocab) continue;
            uint rb = row >> 7;
            bool seen = false;
            for (uint u = 0u; u < n_uniq; ++u) {
                if (u_rbs[u] == rb) { seen = true; break; }
            }
            if (!seen) {
                u_rbs[n_uniq++] = rb;
            }
        }
        for (uint u = n_uniq; u < top_m; ++u) {
            u_rbs[u] = 0xFFFFFFFFu;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < top_m) {
        uint row = f_ids[tid];
        filt_ids[dst_base + tid] = row;
        unique_rbs[dst_base + tid] = u_rbs[tid];
        out_logits[dst_base + tid] = -INFINITY;
    }
}

// Deduplicated EXL3 shortlist exact refinement: decodes each unique 128-row block `rb` ONCE,
// runs FWHT128 + sv, and writes exact raw logits for ALL filtered candidates falling in `rb`.
// Grid: [top_m, n_tok, 1], Threads: [256, 1, 1].
kernel void exl3_lm_head_shortlist_dedup(
    device const uint* wire [[buffer(0)]],
    device const half* sv [[buffer(1)]],
    device const float* x_rot [[buffer(2)]],
    device const uint* filt_ids [[buffer(3)]],
    device const uint* unique_rbs [[buffer(4)]],
    device float* out_logits [[buffer(5)]],
    constant Exl3LmHeadParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float y_tg[128u];
    uint ui = tgp.x;
    uint tok = tgp.y;
    uint top_m = p.n_cand;
    if (ui >= top_m || tok >= p.n_tok) return;

    uint rb = unique_rbs[tok * top_m + ui];
    if (rb == 0xFFFFFFFFu) return;

    float acc0[1], acc1[1];
#define EXL3_LM_SLD(K2) \
    exl3_gemv_strip_accum<K2, 1u>(wire, x_rot, rb, p.n_kb, 0u, p.n_kb, p.x_stride, tok, 1u, sgid, lane, acc0, acc1);
    EXL3_SWITCH_K2(EXL3_LM_SLD)
#undef EXL3_LM_SLD

    uint g = lane >> 2;
    uint q = lane & 3u;
    if (q == 0u) {
        y_tg[sgid * 16u + g] = acc0[0];
        y_tg[sgid * 16u + g + 8u] = acc1[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        uint row0 = rb * 128u;
        uint c = 4u * lane;
        float v[4] = { y_tg[c], y_tg[c + 1u], y_tg[c + 2u], y_tg[c + 3u] };
        bool sd = fwht128_4x32_ex(v, lane, false);
        float4 sv4 = float4(*(device const half4*)(sv + row0 + c));
        float scale = sd ? 1024.0f : 1.0f;
        y_tg[c]      = v[0] * sv4.x * scale;
        y_tg[c + 1u] = v[1] * sv4.y * scale;
        y_tg[c + 2u] = v[2] * sv4.z * scale;
        y_tg[c + 3u] = v[3] * sv4.w * scale;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint base = tok * top_m;
        for (uint j = lane; j < top_m; j += 32u) {
            uint row = filt_ids[base + j];
            if (row < p.logical_vocab && (row >> 7) == rb) {
                out_logits[base + j] = y_tg[row & 127u];
            }
        }
    }
}

// Top-K selection over `(cand_ids[n_tok][n_cand], cand_logits[n_tok][n_cand])` with optional
// `logit_scale` + `softcap`, matching `q4q_head_select_topk` (`top_k <= 16`).
// Grid: [n_tok, 1, 1], Threads: [128, 1, 1].
kernel void exl3_topk_candidates(
    device const uint* cand_ids [[buffer(0)]],
    device const float* cand_logits [[buffer(1)]],
    device uint* out_tok [[buffer(2)]],
    device float* out_val [[buffer(3)]],
    constant Exl3LmHeadParams& p [[buffer(4)]],
    uint tok [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tok >= p.n_tok) return;
    uint base = tok * p.n_cand;
    uint k_want = min(p.top_k, 16u);
    uint picked[16];
    threadgroup float sg_v[4];
    threadgroup uint sg_i[4];

    for (uint k = 0u; k < k_want; ++k) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        for (uint idx = tid; idx < p.n_cand; idx += 128u) {
            uint row = cand_ids[base + idx];
            if (row >= p.logical_vocab) continue;
            bool used = false;
            for (uint j = 0u; j < k; ++j) {
                if (picked[j] == row) { used = true; break; }
            }
            if (used) continue;
            float v = exl3_apply_logit_post(cand_logits[base + idx], p.logit_scale, p.softcap);
            if (exl3_better(v, row, bv, bi)) { bv = v; bi = row; }
        }
        EXL3_UNROLL for (uint off = 16u; off >= 1u; off >>= 1) {
            float ov = simd_shuffle_xor(bv, ushort(off));
            uint oi = simd_shuffle_xor(bi, ushort(off));
            if (exl3_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { sg_v[sgid] = bv; sg_i[sgid] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float fv = sg_v[0];
            uint fi = sg_i[0];
            for (uint s = 1u; s < 4u; ++s) {
                if (exl3_better(sg_v[s], sg_i[s], fv, fi)) { fv = sg_v[s]; fi = sg_i[s]; }
            }
            sg_v[0] = fv;
            sg_i[0] = fi;
            out_tok[tok * k_want + k] = fi;
            out_val[tok * k_want + k] = fv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        picked[k] = sg_i[0];
    }
}

// ===========================================================================
// 7. HAD128_IQ2_XXS Token Embedding Lookup (`H_128(dequant_iq2_xxs(row)) * had128_su`)
// ===========================================================================

// GGML IQ2_XXS grid (256 x 64-bit entries as 512 uint32 low/high words, MIT license).
constant uint exl3_iq2xxs_grid[512] __attribute__((aligned(16))) = {
    0x08080808u, 0x08080808u, 0x0808082bu, 0x08080808u, 0x08081919u, 0x08080808u, 0x08082b08u, 0x08080808u,
    0x08082b2bu, 0x08080808u, 0x08190819u, 0x08080808u, 0x08191908u, 0x08080808u, 0x082b0808u, 0x08080808u,
    0x082b082bu, 0x08080808u, 0x082b2b08u, 0x08080808u, 0x082b2b2bu, 0x08080808u, 0x19080819u, 0x08080808u,
    0x19081908u, 0x08080808u, 0x19190808u, 0x08080808u, 0x19192b08u, 0x08080808u, 0x192b0819u, 0x08080808u,
    0x192b1908u, 0x08080808u, 0x2b080808u, 0x08080808u, 0x2b08082bu, 0x08080808u, 0x2b082b2bu, 0x08080808u,
    0x2b2b082bu, 0x08080808u, 0x08080819u, 0x08080819u, 0x08081908u, 0x08080819u, 0x08190808u, 0x08080819u,
    0x08191919u, 0x08080819u, 0x19080808u, 0x08080819u, 0x2b081908u, 0x08080819u, 0x2b192b08u, 0x08080819u,
    0x08080808u, 0x0808082bu, 0x0808082bu, 0x0808082bu, 0x082b082bu, 0x0808082bu, 0x2b08082bu, 0x0808082bu,
    0x08080819u, 0x08081908u, 0x08081908u, 0x08081908u, 0x08190808u, 0x08081908u, 0x082b0819u, 0x08081908u,
    0x082b1908u, 0x08081908u, 0x19080808u, 0x08081908u, 0x1908082bu, 0x08081908u, 0x19082b08u, 0x08081908u,
    0x192b0808u, 0x08081908u, 0x2b080819u, 0x08081908u, 0x2b081908u, 0x08081908u, 0x2b190808u, 0x08081908u,
    0x2b2b1908u, 0x08081908u, 0x08080808u, 0x08081919u, 0x0808082bu, 0x08081919u, 0x08082b08u, 0x08081919u,
    0x082b0808u, 0x08081919u, 0x1908192bu, 0x08081919u, 0x192b2b19u, 0x08081919u, 0x2b080808u, 0x08081919u,
    0x2b190819u, 0x08081919u, 0x08082b19u, 0x0808192bu, 0x08190808u, 0x0808192bu, 0x19080808u, 0x0808192bu,
    0x2b081908u, 0x0808192bu, 0x2b2b1908u, 0x0808192bu, 0x08080808u, 0x08082b08u, 0x08081919u, 0x08082b08u,
    0x08082b08u, 0x08082b08u, 0x08191908u, 0x08082b08u, 0x082b2b08u, 0x08082b08u, 0x19080819u, 0x08082b08u,
    0x19081908u, 0x08082b08u, 0x19190808u, 0x08082b08u, 0x1919082bu, 0x08082b08u, 0x2b082b08u, 0x08082b08u,
    0x08081908u, 0x08082b19u, 0x19080808u, 0x08082b19u, 0x0808082bu, 0x08082b2bu, 0x08191908u, 0x08082b2bu,
    0x08080819u, 0x08190808u, 0x08081908u, 0x08190808u, 0x08190808u, 0x08190808u, 0x082b0819u, 0x08190808u,
    0x19080808u, 0x08190808u, 0x192b0808u, 0x08190808u, 0x2b081908u, 0x08190808u, 0x2b190808u, 0x08190808u,
    0x2b191919u, 0x08190808u, 0x08080808u, 0x08190819u, 0x08082b08u, 0x08190819u, 0x082b0808u, 0x08190819u,
    0x19190808u, 0x08190819u, 0x19192b2bu, 0x08190819u, 0x2b080808u, 0x08190819u, 0x082b1908u, 0x0819082bu,
    0x19081919u, 0x0819082bu, 0x08080808u, 0x08191908u, 0x08082b08u, 0x08191908u, 0x082b0808u, 0x08191908u,
    0x082b1919u, 0x08191908u, 0x19082b19u, 0x08191908u, 0x2b080808u, 0x08191908u, 0x08192b08u, 0x08191919u,
    0x192b082bu, 0x08191919u, 0x08080808u, 0x0819192bu, 0x0819192bu, 0x0819192bu, 0x08080819u, 0x08192b08u,
    0x08081908u, 0x08192b08u, 0x08190808u, 0x08192b08u, 0x19080808u, 0x08192b08u, 0x2b080819u, 0x08192b08u,
    0x08080808u, 0x08192b19u, 0x08081919u, 0x08192b19u, 0x2b2b0808u, 0x08192b19u, 0x19190819u, 0x08192b2bu,
    0x08080808u, 0x082b0808u, 0x0808082bu, 0x082b0808u, 0x08082b2bu, 0x082b0808u, 0x19081908u, 0x082b0808u,
    0x192b0819u, 0x082b0808u, 0x2b080808u, 0x082b0808u, 0x2b08082bu, 0x082b0808u, 0x082b2b19u, 0x082b0819u,
    0x19082b08u, 0x082b0819u, 0x08080808u, 0x082b082bu, 0x0808082bu, 0x082b082bu, 0x08080819u, 0x082b1908u,
    0x08081908u, 0x082b1908u, 0x08190808u, 0x082b1908u, 0x19080808u, 0x082b1908u, 0x1919192bu, 0x082b1908u,
    0x08080808u, 0x082b1919u, 0x19080819u, 0x082b1919u, 0x192b1908u, 0x082b1919u, 0x2b190808u, 0x082b192bu,
    0x08082b08u, 0x082b2b08u, 0x082b0808u, 0x082b2b08u, 0x2b191908u, 0x082b2b08u, 0x19081908u, 0x082b2b2bu,
    0x08080819u, 0x19080808u, 0x08081908u, 0x19080808u, 0x08190808u, 0x19080808u, 0x08192b08u, 0x19080808u,
    0x082b0819u, 0x19080808u, 0x082b1908u, 0x19080808u, 0x19080808u, 0x19080808u, 0x19082b08u, 0x19080808u,
    0x1919192bu, 0x19080808u, 0x192b0808u, 0x19080808u, 0x2b080819u, 0x19080808u, 0x2b081908u, 0x19080808u,
    0x2b190808u, 0x19080808u, 0x08080808u, 0x19080819u, 0x082b0808u, 0x19080819u, 0x192b0819u, 0x19080819u,
    0x2b080808u, 0x19080819u, 0x2b081919u, 0x19080819u, 0x08080819u, 0x1908082bu, 0x08190808u, 0x1908082bu,
    0x19082b08u, 0x1908082bu, 0x1919192bu, 0x1908082bu, 0x192b2b08u, 0x1908082bu, 0x08080808u, 0x19081908u,
    0x08082b08u, 0x19081908u, 0x082b0808u, 0x19081908u, 0x2b080808u, 0x19081908u, 0x2b192b19u, 0x19081908u,
    0x0819082bu, 0x19081919u, 0x082b1908u, 0x19081919u, 0x08080808u, 0x1908192bu, 0x08080819u, 0x19082b08u,
    0x08081908u, 0x19082b08u, 0x08190808u, 0x19082b08u, 0x19080808u, 0x19082b08u, 0x19081919u, 0x19082b08u,
    0x08080808u, 0x19082b19u, 0x19192b08u, 0x19082b19u, 0x192b0819u, 0x19082b19u, 0x2b08082bu, 0x19082b19u,
    0x19081919u, 0x19082b2bu, 0x2b190808u, 0x19082b2bu, 0x08080808u, 0x19190808u, 0x08082b08u, 0x19190808u,
    0x08190819u, 0x19190808u, 0x08192b19u, 0x19190808u, 0x082b0808u, 0x19190808u, 0x2b080808u, 0x19190808u,
    0x2b082b08u, 0x19190808u, 0x08081908u, 0x19190819u, 0x1908082bu, 0x19190819u, 0x2b2b1908u, 0x19190819u,
    0x2b190819u, 0x1919082bu, 0x2b190808u, 0x19191908u, 0x2b19082bu, 0x19191908u, 0x08082b2bu, 0x19191919u,
    0x08080819u, 0x1919192bu, 0x19191908u, 0x1919192bu, 0x08080808u, 0x19192b08u, 0x08190819u, 0x19192b08u,
    0x08192b19u, 0x19192b08u, 0x192b1908u, 0x19192b08u, 0x19080808u, 0x19192b19u, 0x08082b08u, 0x19192b2bu,
    0x08081908u, 0x192b0808u, 0x08190808u, 0x192b0808u, 0x19080808u, 0x192b0808u, 0x192b2b08u, 0x192b0808u,
    0x08080808u, 0x192b0819u, 0x19191919u, 0x192b0819u, 0x08192b08u, 0x192b082bu, 0x192b0808u, 0x192b082bu,
    0x08080808u, 0x192b1908u, 0x08081919u, 0x192b1908u, 0x08190808u, 0x192b1919u, 0x0819082bu, 0x192b1919u,
    0x2b081908u, 0x192b1919u, 0x1908082bu, 0x192b2b08u, 0x08080808u, 0x2b080808u, 0x0808082bu, 0x2b080808u,
    0x08082b2bu, 0x2b080808u, 0x19080819u, 0x2b080808u, 0x2b08082bu, 0x2b080808u, 0x08081908u, 0x2b080819u,
    0x08192b08u, 0x2b080819u, 0x19080808u, 0x2b080819u, 0x08190819u, 0x2b08082bu, 0x08080819u, 0x2b081908u,
    0x08081908u, 0x2b081908u, 0x08190808u, 0x2b081908u, 0x08191919u, 0x2b081908u, 0x19080808u, 0x2b081908u,
    0x192b0808u, 0x2b081908u, 0x08080808u, 0x2b081919u, 0x1908192bu, 0x2b081919u, 0x2b191908u, 0x2b081919u,
    0x08082b19u, 0x2b08192bu, 0x19080808u, 0x2b08192bu, 0x192b0808u, 0x2b08192bu, 0x0808082bu, 0x2b082b08u,
    0x08081908u, 0x2b082b19u, 0x08190819u, 0x2b082b2bu, 0x08081908u, 0x2b190808u, 0x08190808u, 0x2b190808u,
    0x082b1908u, 0x2b190808u, 0x19080808u, 0x2b190808u, 0x2b2b0819u, 0x2b190808u, 0x0819192bu, 0x2b190819u,
    0x2b080808u, 0x2b190819u, 0x19081919u, 0x2b19082bu, 0x08080808u, 0x2b191908u, 0x082b082bu, 0x2b191908u,
    0x19081908u, 0x2b191908u, 0x19190819u, 0x2b191919u, 0x2b080819u, 0x2b192b08u, 0x082b0808u, 0x2b192b19u,
    0x0808082bu, 0x2b2b0808u, 0x19190808u, 0x2b2b0808u, 0x2b081919u, 0x2b2b0808u, 0x08082b19u, 0x2b2b0819u,
    0x08080808u, 0x2b2b082bu, 0x08192b08u, 0x2b2b1908u, 0x19190808u, 0x2b2b2b08u, 0x08081908u, 0x2b2b2b19u,
};

// Grid: [n_blocks (hidden_size / 256), n_tok, 1], Threads: [64, 1, 1] (2 simdgroups = 2 x 128).
// Order: v = dequant_iq2_xxs(row) -> v_rot = H_128(v) -> out = v_rot * had128_su.
kernel void exl3_embed_had128_iq2xxs(
    device const uchar* table [[buffer(0)]],
    device const half* had128_su [[buffer(1)]],
    device const uint* token_ids [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Exl3EmbedParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint blk_idx = tgp.x;
    uint tok = tgp.y;
    if (blk_idx >= p.n_blocks || tok >= p.n_tok) return;

    uint tid_val = token_ids[tok];
    uint col0 = blk_idx * 256u + sgid * 128u + 4u * lane;
    if (tid_val >= p.vocab_size) {
        *(device float4*)(out + tok * p.out_stride + col0) = float4(0.0f);
        return;
    }

    device const uchar* blk = table + ulong(tid_val) * ulong(p.row_bytes) + ulong(blk_idx) * 66ul;
    // Block header `d` is a little-endian f16 at offset 0 (always 2-byte aligned since row_bytes % 2 == 0).
    float d = float(*(device const half*)blk);
    device const uchar* qs = blk + 2u;

    // Simdgroup 0 owns ib32 = 0..3 (elements 0..127), simdgroup 1 owns ib32 = 4..7 (elements 128..255).
    uint ib32 = sgid * 4u + (lane >> 3);
    uint l = (lane >> 1) & 3u;
    uint half8 = lane & 1u;

    device const uchar* sub = qs + ib32 * 8u;
    uint aux1 = uint(sub[4]) | (uint(sub[5]) << 8) | (uint(sub[6]) << 16) | (uint(sub[7]) << 24);
    float db = d * (0.5f + float(aux1 >> 28)) * 0.25f;

    uint gidx = uint(sub[l]);
    uint gw = exl3_iq2xxs_grid[gidx * 2u + half8];
    uint s7 = (aux1 >> (7u * l)) & 127u;
    uint signs = s7 | ((popcount(s7) & 1u) << 7);
    uint s4 = (signs >> (4u * half8)) & 0xFu;

    float v[4];
    EXL3_UNROLL for (uint j = 0u; j < 4u; ++j) {
        float mag = db * float((gw >> (8u * j)) & 0xFFu);
        v[j] = ((s4 & (1u << j)) != 0u) ? -mag : mag;
    }

    fwht128_4x32(v, lane);
    float4 su_f = float4(*(device const half4*)(had128_su + col0));
    *(device float4*)(out + tok * p.out_stride + col0) =
        float4(v[0] * su_f.x, v[1] * su_f.y, v[2] * su_f.z, v[3] * su_f.w);
}

#endif  // !LOOPY_EXL3_DECODE_ONLY
#endif  // LOOPY_EXL3_TRELLIS_METAL_INCLUDED
