// Inkling 2 fast prefill kernels: a whole prompt chunk per launch.
//
// What carries over from the Qwen4 prefill work:
//   * Matmuls against quantized weights run on the tensor cores (inkling2_prefill_mm.cuh). The
//     default `int` tier quantizes activations per 32-element block to 16 bits, split into a
//     signed high byte plane and an unsigned low byte plane. The weight integers go into the MMA
//     unchanged, so every block sum is an exact int32 and one f32 multiply-add applies weight
//     scale times activation scale. Q8_0 uses one m16n8k32 pair per 32 elements. NVFP4 has a
//     scale per 16 elements, so it uses one m16n8k16 pair per 16-element sub-block.
//   * The `nvfp4` and `nvfp4x2` tiers run the NVFP4 experts on the Blackwell block-scaled FP4
//     MMA with FP4 activations (sm_120a builds only).
//   * The router and the loop controllers run on BF16 tensor cores with the activation split
//     into two bf16 parts.
//   * MoE runs as per-expert GEMMs over tokens grouped by expert. The plan (pairs sorted by
//     expert, tiles of 16 to 128 pairs) is built on the device, so a layer needs no host round
//     trip. The gate/up GEMM applies SiTU in its epilogue and writes the down GEMM's input.
//   * These kernels read the same packed weight buffers as the decode kernels in inkling2.cu.
//     Nothing is copied or converted at load time.
//
// The results differ from the exact window path in low bits (quantized activations, different
// summation order). The state they leave behind has the layout the decode path expects: f16 K
// and V rows at position % kv_cap, and the raw short-conv inputs of the last positions in the
// history ring.
//
// No kernel here uses programmatic dependent launch. Nothing here has run on a GPU yet.
#include "inkling2_prefill_api.h"
#include "common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <utility>

#define PF_NEG_INF (-3.402823466e+38f)

// The Rust mirror in src/inkling2_prefill.rs asserts the same sizes.
static_assert(sizeof(Ink2PfMat) == 40 && sizeof(Ink2PfEmbedArgs) == 72, "ABI drift");
static_assert(sizeof(Ink2PfMixCol) == 104 && sizeof(Ink2PfMixArgs) == 848, "ABI drift");
static_assert(sizeof(Ink2PfAct) == 48 && sizeof(Ink2PfPrepArgs) == 168 && sizeof(Ink2PfPrepMultiArgs) == 512, "ABI drift");
static_assert(sizeof(Ink2PfSeg) == 56 && sizeof(Ink2PfMmArgs) == 608, "ABI drift");
static_assert(sizeof(Ink2PfPlan) == 64 && sizeof(Ink2PfBgemmArgs) == 176, "ABI drift");
static_assert(sizeof(Ink2PfRouteArgs) == 80 && sizeof(Ink2PfCombineArgs) == 48, "ABI drift");
static_assert(sizeof(Ink2PfConvArgs) == 72 && sizeof(Ink2PfHistArgs) == 96, "ABI drift");
static_assert(sizeof(Ink2PfAttnArgs) == 248, "ABI drift");
static_assert(sizeof(Ink2PfCtrlBatchArgs) == 512 && sizeof(Ink2PfCombineConvArgs) == 104, "ABI drift");
#define PF_BAD static_cast<int32_t>(cudaErrorInvalidValue)

template <typename T>
__host__ __device__ __forceinline__ T* pf_p(uint64_t v) {
    return reinterpret_cast<T*>(static_cast<uintptr_t>(v));
}

template <typename T>
__device__ __forceinline__ T pf_ldw(const T* p) {
    return __ldg(p);
}

__device__ __forceinline__ float pf_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    return v;
}

// Sum of one partial per thread over the CTA. Every thread returns the same value. s_w needs
// one float per warp. Two barriers.
__device__ __forceinline__ float pf_cta_sum(float part, float* s_w) {
    part = pf_warp_sum(part);
    if ((threadIdx.x & 31u) == 0u) {
        s_w[threadIdx.x >> 5] = part;
    }
    __syncthreads();
    float tot = s_w[0];
    for (uint32_t w = 1u; w < (blockDim.x >> 5); ++w) {
        tot += s_w[w];
    }
    __syncthreads();
    return tot;
}

// 1 / sqrt(ss / n + eps), the RMS norm scale llama.cpp uses.
__device__ __forceinline__ float pf_rms_inv(float ss, uint32_t n, float eps) {
    return 1.0f / sqrtf(ss / static_cast<float>(n) + eps);
}

__device__ __forceinline__ float pf_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Half the value of an unsigned E4M3 scale byte, as ggml_ue4m3_to_fp32 returns it.
__device__ __forceinline__ float pf_ue4m3_half(uint32_t x) {
    const uint32_t e = (x >> 3) & 0xFu;
    const uint32_t m = x & 7u;
    const float sub = static_cast<float>(m) * 9.765625e-4f;
    const float nrm = __uint_as_float(((e + 119u) << 23) | (m << 20));
    const float v = e == 0u ? sub : nrm;
    return (x == 0u || x == 0x7Fu) ? 0.0f : v;
}

// Four NVFP4 nibbles, one in the low 4 bits of each byte, to four int8 values in
// {0, 1, 2, 3, 4, 6, 8, 12} with bit 3 as the sign. No carries cross a byte.
__device__ __forceinline__ uint32_t pf_fp4x4_to_s8(uint32_t n) {
    const uint32_t m = n & 0x07070707u;
    const uint32_t sgn = (n >> 3) & 0x01010101u;
    const uint32_t b = m & 0x01010101u;
    const uint32_t e_lo = (m >> 1) & 0x01010101u;
    const uint32_t e_hi = (m >> 2) & 0x01010101u;
    // e == 0: b. e >= 1: (2 + b) << (e - 1).
    uint32_t t = b | ((e_lo | e_hi) << 1);
    const uint32_t s0 = e_hi & ~e_lo;  // e == 2: times 2
    const uint32_t s1 = e_hi & e_lo;   // e == 3: times 4
    t += t & (s0 * 255u);
    t += 3u * (t & (s1 * 255u));
    // Per-byte two's complement where the sign bit is set.
    const uint32_t x = t ^ (sgn * 255u);
    return ((x & 0x7F7F7F7Fu) + sgn) ^ (x & 0x80808080u);
}

static inline cudaStream_t pf_stream(uint64_t s) {
    return reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(s));
}

static inline bool pf_pdl_enabled() {
    static int enabled = -1;
    if (enabled < 0) {
        const char* v = getenv("LOOPY_INKLING2_PREFILL_PDL");
        enabled = (v != nullptr && v[0] == '1') ? 1 : 0;
    }
    return enabled != 0;
}

static inline bool pf_batch_pdl_enabled() {
    static int enabled = -1;
    if (enabled < 0) {
        const char* v = getenv("LOOPY_INKLING2_BATCH_PDL");
        enabled = (v != nullptr && v[0] == '1') ? 1 : 0;
    }
    return enabled != 0;
}

static inline bool pf_pdl_for(uint32_t n_tok) {
    return n_tok <= 32u ? pf_batch_pdl_enabled() : pf_pdl_enabled();
}

static inline bool pf_k128_enabled() {
    static int enabled = -1;
    if (enabled < 0) {
        const char* v = getenv("LOOPY_INKLING2_PF_K128");
        enabled = (v == nullptr || v[0] == '\0' || v[0] != '0') ? 1 : 0;
    }
    return enabled != 0;
}

static inline uint32_t pf_batch_splitk_mult() {
    static uint32_t mult = 0u;
    if (mult == 0u) {
        const char* v = getenv("LOOPY_INKLING2_PF_SPLITK_MULT");
        mult = (v != nullptr && v[0] >= '1' && v[0] <= '4') ? static_cast<uint32_t>(v[0] - '0') : 2u;
    }
    return mult;
}

template <typename... KArgs, typename... Args>
static inline int32_t pf_launch_pdl(
    bool use_pdl, void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, uint64_t stream, Args&&... args
) {
    cudaLaunchAttribute attr[1] = {};
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = pf_stream(stream);
    if (use_pdl) {
        cfg.attrs = attr;
        cfg.numAttrs = 1;
    }
    return static_cast<int32_t>(cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...));
}

// ---------------------------------------------------------------------------
// Embedding lookup with token_embd_norm. Grid (tokens).
// ---------------------------------------------------------------------------

__device__ __forceinline__ float pf_embed_val(const Ink2PfEmbedArgs& a, uint32_t tok, uint32_t i) {
    const uint32_t n = a.embd.n_cols;
    if (a.embd.fmt == INK2PF_FMT_Q8_0) {
        const __half* sc = pf_p<const __half>(a.embd.scales);
        const signed char* q = pf_p<const signed char>(a.embd.qs);
        const float d = __half2float(pf_ldw(&sc[static_cast<size_t>(tok) * (n / 32u) + (i >> 5)]));
        return d * static_cast<float>(pf_ldw(&q[static_cast<size_t>(tok) * n + i]));
    }
    if (a.embd.fmt == INK2PF_FMT_BF16) {
        const unsigned short* q = pf_p<const unsigned short>(a.embd.qs);
        return __uint_as_float(static_cast<uint32_t>(pf_ldw(&q[static_cast<size_t>(tok) * n + i])) << 16);
    }
    return pf_ldw(&pf_p<const float>(a.embd.qs)[static_cast<size_t>(tok) * n + i]);
}

__global__ void __launch_bounds__(256) pf_embed_kernel(Ink2PfEmbedArgs a) {
    LOOPY_PDL_ENTRY();
    extern __shared__ float pf_embed_smem[];
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t d = a.embd.n_cols;
    uint32_t tok = loopy_ld_act(&pf_p<const uint32_t>(a.tokens)[t]);
    if (tok >= a.embd.n_rows) tok = a.embd.n_rows - 1u;

    float part = 0.0f;
    for (uint32_t i = tid; i < d; i += blockDim.x) {
        const float v = pf_embed_val(a, tok, i);
        part = fmaf(v, v, part);
    }
    const float inv = pf_rms_inv(pf_cta_sum(part, pf_embed_smem), d, a.eps);
    const float* gamma = pf_p<const float>(a.gamma);
    float* out = pf_p<float>(a.out) + static_cast<size_t>(t) * d;
    for (uint32_t i = tid; i < d; i += blockDim.x) {
        out[i] = pf_embed_val(a, tok, i) * inv * pf_ldw(&gamma[i]);
    }
}

// ---------------------------------------------------------------------------
// Residual mix over depth. Grid (columns, tokens), one output vector per CTA.
// ---------------------------------------------------------------------------

__device__ __forceinline__ float pf_mix_state(
    const Ink2PfMixCol& c, uint32_t s, uint32_t t, uint32_t d, uint32_t i, const float* cur, float inv
) {
    if (s < c.n_states) {
        return loopy_ld_act(&pf_p<const float>(c.states[s])[static_cast<size_t>(t) * d + i]);
    }
    return cur[i] * inv;
}

__global__ void __launch_bounds__(256) pf_mix_kernel(Ink2PfMixArgs a) {
    LOOPY_PDL_ENTRY();
    extern __shared__ float pf_mix_smem[];
    const Ink2PfMixCol c = a.col[blockIdx.x];
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t d = a.d;
    const float* cur = pf_p<const float>(c.cur) + static_cast<size_t>(t) * d;
    float* out = pf_p<float>(c.out) + static_cast<size_t>(t) * d;

    if ((d & 3u) == 0u && static_cast<size_t>(d) * sizeof(float) <= 40u * 1024u) {
        const uint32_t d4 = d >> 2;
        float* s_cur = pf_mix_smem;
        float* red = s_cur + d;
        float4* s_cur4 = reinterpret_cast<float4*>(s_cur);
        const float4* cur4 = reinterpret_cast<const float4*>(cur);
        float part = 0.0f;
        for (uint32_t i = tid; i < d4; i += blockDim.x) {
            const float4 v = loopy_ld_act(&cur4[i]);
            s_cur4[i] = v;
            part = fmaf(v.x, v.x, part);
            part = fmaf(v.y, v.y, part);
            part = fmaf(v.z, v.z, part);
            part = fmaf(v.w, v.w, part);
        }
        const float inv = pf_rms_inv(pf_cta_sum(part, red), d, 1e-6f);
        if (c.push != 0u) {
            float4* push4 = reinterpret_cast<float4*>(pf_p<float>(c.push) + static_cast<size_t>(t) * d);
            for (uint32_t i = tid; i < d4; i += blockDim.x) {
                const float4 v = s_cur4[i];
                push4[i] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
            }
        }
        if (c.query == 0u) {
            float4* out4 = reinterpret_cast<float4*>(out);
            for (uint32_t i = tid; i < d4; i += blockDim.x) {
                out4[i] = s_cur4[i];
            }
            return;
        }
        const float4* query4 = reinterpret_cast<const float4*>(pf_p<const float>(c.query));
        const float4* st4[INK2PF_MAX_STATES];
        for (uint32_t s = 0u; s < c.n_states; ++s) {
            st4[s] = reinterpret_cast<const float4*>(pf_p<const float>(c.states[s]) + static_cast<size_t>(t) * d);
        }
        float dp[INK2PF_MAX_STATES + 1u];
        for (uint32_t s = 0u; s <= c.n_states; ++s) dp[s] = 0.0f;
        for (uint32_t i = tid; i < d4; i += blockDim.x) {
            const float4 qv = pf_ldw(&query4[i]);
            for (uint32_t s = 0u; s < c.n_states; ++s) {
                const float4 sv = loopy_ld_act(&st4[s][i]);
                dp[s] = fmaf(sv.x, qv.x, dp[s]);
                dp[s] = fmaf(sv.y, qv.y, dp[s]);
                dp[s] = fmaf(sv.z, qv.z, dp[s]);
                dp[s] = fmaf(sv.w, qv.w, dp[s]);
            }
            const float4 cv = s_cur4[i];
            const float4 nv = make_float4(cv.x * inv, cv.y * inv, cv.z * inv, cv.w * inv);
            dp[c.n_states] = fmaf(nv.x, qv.x, dp[c.n_states]);
            dp[c.n_states] = fmaf(nv.y, qv.y, dp[c.n_states]);
            dp[c.n_states] = fmaf(nv.z, qv.z, dp[c.n_states]);
            dp[c.n_states] = fmaf(nv.w, qv.w, dp[c.n_states]);
        }
        const uint32_t lane = tid & 31u;
        const uint32_t warp = tid >> 5;
        for (uint32_t s = 0u; s <= c.n_states; ++s) {
            const float ws = pf_warp_sum(dp[s]);
            if (lane == 0u) red[s * 8u + warp] = ws;
        }
        __syncthreads();
        const float inv_sqrt_d = 1.0f / sqrtf(static_cast<float>(d));
        float p[INK2PF_MAX_STATES + 1u];
        for (uint32_t s = 0u; s <= c.n_states; ++s) {
            float tot = 0.0f;
            for (uint32_t w = 0u; w < (blockDim.x >> 5); ++w) tot += red[s * 8u + w];
            p[s] = tot * inv_sqrt_d;
        }
        float m = p[0];
        for (uint32_t s = 1u; s <= c.n_states; ++s) m = fmaxf(m, p[s]);
        float sum = 0.0f;
        for (uint32_t s = 0u; s <= c.n_states; ++s) {
            p[s] = expf(p[s] - m);
            sum += p[s];
        }
        for (uint32_t s = 0u; s <= c.n_states; ++s) p[s] /= sum;
        float4* out4 = reinterpret_cast<float4*>(out);
        for (uint32_t i = tid; i < d4; i += blockDim.x) {
            const float4 cv = s_cur4[i];
            float ox = p[c.n_states] * (cv.x * inv);
            float oy = p[c.n_states] * (cv.y * inv);
            float oz = p[c.n_states] * (cv.z * inv);
            float ow = p[c.n_states] * (cv.w * inv);
            for (uint32_t s = 0u; s < c.n_states; ++s) {
                const float4 sv = loopy_ld_act(&st4[s][i]);
                ox = fmaf(p[s], sv.x, ox);
                oy = fmaf(p[s], sv.y, oy);
                oz = fmaf(p[s], sv.z, oz);
                ow = fmaf(p[s], sv.w, ow);
            }
            out4[i] = make_float4(ox, oy, oz, ow);
        }
        return;
    }

    float part = 0.0f;
    for (uint32_t i = tid; i < d; i += blockDim.x) {
        const float cv = loopy_ld_act(&cur[i]);
        part = fmaf(cv, cv, part);
    }
    const float inv = pf_rms_inv(pf_cta_sum(part, pf_mix_smem), d, 1e-6f);

    if (c.push != 0u) {
        float* push = pf_p<float>(c.push) + static_cast<size_t>(t) * d;
        for (uint32_t i = tid; i < d; i += blockDim.x) {
            push[i] = loopy_ld_act(&cur[i]) * inv;
        }
    }
    if (c.query == 0u) {
        for (uint32_t i = tid; i < d; i += blockDim.x) {
            out[i] = loopy_ld_act(&cur[i]);
        }
        return;
    }

    const float* query = pf_p<const float>(c.query);
    const float inv_sqrt_d = 1.0f / sqrtf(static_cast<float>(d));
    float p[INK2PF_MAX_STATES + 1u];
    for (uint32_t s = 0u; s <= c.n_states; ++s) {
        float dp = 0.0f;
        for (uint32_t i = tid; i < d; i += blockDim.x) {
            dp = fmaf(pf_mix_state(c, s, t, d, i, cur, inv), pf_ldw(&query[i]), dp);
        }
        p[s] = pf_cta_sum(dp, pf_mix_smem) * inv_sqrt_d;
    }
    float m = p[0];
    for (uint32_t s = 1u; s <= c.n_states; ++s) {
        m = fmaxf(m, p[s]);
    }
    float sum = 0.0f;
    for (uint32_t s = 0u; s <= c.n_states; ++s) {
        p[s] = expf(p[s] - m);
        sum += p[s];
    }
    for (uint32_t s = 0u; s <= c.n_states; ++s) {
        p[s] /= sum;
    }
    for (uint32_t i = tid; i < d; i += blockDim.x) {
        float o = p[0] * pf_mix_state(c, 0u, t, d, i, cur, inv);
        for (uint32_t s = 1u; s <= c.n_states; ++s) {
            o = fmaf(p[s], pf_mix_state(c, s, t, d, i, cur, inv), o);
        }
        out[i] = o;
    }
}

// ---------------------------------------------------------------------------
// 16-bit and 8-bit activation planes. One thread per 4 elements, 8 lanes cover one 32-element block.
// ---------------------------------------------------------------------------

template <bool INT8_ONLY>
__device__ __forceinline__ void pf_quant4(
    const float v[4], bool valid, size_t i, uint32_t* xh, uint32_t* xl, float* xd
) {
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    if (!valid) return;
    constexpr float qmax = INT8_ONLY ? 127.0f : 32767.0f;
    constexpr int qimax = INT8_ONLY ? 127 : 32767;
    const float d = amax / qmax;
    const float id = (amax > 0.0f) ? qmax / amax : 0.0f;
    uint32_t hi = 0u;
    uint32_t lo = 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int q = min(qimax, max(-qimax, __float2int_rn(v[k] * id)));
        if constexpr (INT8_ONLY) {
            hi |= (static_cast<uint32_t>(q) & 0xFFu) << (8 * k);
        } else {
            hi |= (static_cast<uint32_t>(q >> 8) & 0xFFu) << (8 * k);
            lo |= (static_cast<uint32_t>(q) & 0xFFu) << (8 * k);
        }
    }
    xh[i] = hi;
    if constexpr (!INT8_ONLY) xl[i] = lo;
    if ((i & 7u) == 0u) xd[i >> 3] = d;
}

template <bool INT8_ONLY>
__global__ void __launch_bounds__(256) pf_quantize_kernel(
    const float* x, size_t n_vec4, uint32_t* xh, uint32_t* xl, float* xd
) {
    LOOPY_PDL_ENTRY();
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool valid = i < n_vec4;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (valid) {
        const float4 f = loopy_ld_act(&reinterpret_cast<const float4*>(x)[i]);
        v[0] = f.x;
        v[1] = f.y;
        v[2] = f.z;
        v[3] = f.w;
    }
    pf_quant4<INT8_ONLY>(v, valid, i, xh, xl, xd);
}

// ---------------------------------------------------------------------------
// Tensor-core GEMMs and the encoders they share with the prep kernel.
// ---------------------------------------------------------------------------

#include "inkling2_prefill_mm.cuh"

__device__ __forceinline__ float pf_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

// ---------------------------------------------------------------------------
// Input preparation. Grid (tokens), 256 threads. The prepared row (see Ink2PfPrepArgs) goes
// to shared memory, then out to every requested encoding.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void pf_prep_body(const Ink2PfPrepArgs& a, uint32_t t, float* pf_prep_smem) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t d = a.d;
    const uint32_t n_in = a.x2 != 0u ? 2u : 1u;
    const uint32_t w = d * n_in;
    float* row = pf_prep_smem;
    float* red = row + w;
    const float* gamma = pf_p<const float>(a.gamma);
    const bool vec4 = (d & 3u) == 0u;

    for (uint32_t s = 0u; s < n_in; ++s) {
        const float* x = pf_p<const float>(s == 0u ? a.x : a.x2) + static_cast<size_t>(t) * d;
        float inv = 1.0f;
        if (a.norm != 0u) {
            float part = 0.0f;
            if (vec4) {
                const float4* x4 = reinterpret_cast<const float4*>(x);
                float4* r4 = reinterpret_cast<float4*>(row + s * d);
                for (uint32_t i = tid; i < (d >> 2); i += blockDim.x) {
                    const float4 v = loopy_ld_act(&x4[i]);
                    part = fmaf(v.x, v.x, part);
                    part = fmaf(v.y, v.y, part);
                    part = fmaf(v.z, v.z, part);
                    part = fmaf(v.w, v.w, part);
                    r4[i] = v;
                }
            } else {
                for (uint32_t i = tid; i < d; i += blockDim.x) {
                    const float xv = loopy_ld_act(&x[i]);
                    part = fmaf(xv, xv, part);
                    row[s * d + i] = xv;
                }
            }
            inv = pf_rms_inv(pf_cta_sum(part, red), d, a.eps);
        }
        if (vec4) {
            const float4* x4 = reinterpret_cast<const float4*>(x);
            const float4* g4 = reinterpret_cast<const float4*>(gamma);
            float4* r4 = reinterpret_cast<float4*>(row + s * d);
            for (uint32_t i = tid; i < (d >> 2); i += blockDim.x) {
                float4 v = (a.norm != 0u) ? r4[i] : loopy_ld_act(&x4[i]);
                if (a.norm != 0u) {
                    v.x *= inv;
                    v.y *= inv;
                    v.z *= inv;
                    v.w *= inv;
                }
                if (gamma != nullptr) {
                    const float4 gv = pf_ldw(&g4[i]);
                    v.x *= gv.x;
                    v.y *= gv.y;
                    v.z *= gv.z;
                    v.w *= gv.w;
                }
                r4[i] = v;
            }
        } else {
            for (uint32_t i = tid; i < d; i += blockDim.x) {
                float v = (a.norm != 0u) ? row[s * d + i] : loopy_ld_act(&x[i]);
                if (a.norm != 0u) v = v * inv;
                if (gamma != nullptr) v = v * pf_ldw(&gamma[i]);
                row[s * d + i] = v;
            }
        }
    }
    __syncthreads();

    const size_t base = static_cast<size_t>(t) * w;
    if ((a.flags & INK2PF_PREP_F32) != 0u) {
        if ((w & 3u) == 0u) {
            float4* o4 = reinterpret_cast<float4*>(pf_p<float>(a.out_f32) + base);
            const float4* r4 = reinterpret_cast<const float4*>(row);
            for (uint32_t i = tid; i < (w >> 2); i += blockDim.x) o4[i] = r4[i];
        } else {
            float* o = pf_p<float>(a.out_f32) + base;
            for (uint32_t i = tid; i < w; i += blockDim.x) o[i] = row[i];
        }
    }
    if ((a.flags & INK2PF_PREP_BF16) != 0u) {
        __nv_bfloat16* hi = pf_p<__nv_bfloat16>(a.bf_hi) + base;
        __nv_bfloat16* lo = a.bf_lo != 0u ? (pf_p<__nv_bfloat16>(a.bf_lo) + base) : nullptr;
        if ((w & 1u) == 0u) {
            __nv_bfloat162* hi2 = reinterpret_cast<__nv_bfloat162*>(hi);
            __nv_bfloat162* lo2 = lo != nullptr ? reinterpret_cast<__nv_bfloat162*>(lo) : nullptr;
            const float2* r2 = reinterpret_cast<const float2*>(row);
            for (uint32_t i = tid; i < (w >> 1); i += blockDim.x) {
                const float2 v = r2[i];
                if (lo2 != nullptr) {
                    __nv_bfloat16 h0, h1, l0, l1;
                    pfb::split_bf16(v.x, h0, l0);
                    pfb::split_bf16(v.y, h1, l1);
                    hi2[i] = __halves2bfloat162(h0, h1);
                    lo2[i] = __halves2bfloat162(l0, l1);
                } else {
                    hi2[i] = __float22bfloat162_rn(v);
                }
            }
        } else if (lo != nullptr) {
            for (uint32_t i = tid; i < w; i += blockDim.x) pfb::split_bf16(row[i], hi[i], lo[i]);
        } else {
            for (uint32_t i = tid; i < w; i += blockDim.x) hi[i] = __float2bfloat16_rn(row[i]);
        }
    }
    if ((a.flags & (INK2PF_PREP_INT16 | INK2PF_PREP_INT8)) != 0u) {
        const bool int8_only = (a.flags & INK2PF_PREP_INT16) == 0u || a.a_int.kind == INK2PF_ACT_INT8;
        const float qmax = int8_only ? 127.0f : 32767.0f;
        const int qimax = int8_only ? 127 : 32767;
        const uint32_t nb = w / 32u;
        int8_t* qh = pf_p<int8_t>(a.a_int.q) + base;
        uint8_t* ql = int8_only ? nullptr : pf_p<uint8_t>(a.a_int.q2) + base;
        float* qs = pf_p<float>(a.a_int.scale) + static_cast<size_t>(t) * nb;
        for (uint32_t b = warp; b < nb; b += n_warps) {
            const float v = row[b * 32u + lane];
            const float amax = pf_warp_max(fabsf(v));
            const float dsc = amax / qmax;
            const float id = amax > 0.0f ? qmax / amax : 0.0f;
            const int q = min(qimax, max(-qimax, __float2int_rn(__fmul_rn(v, id))));
            if (int8_only) {
                qh[b * 32u + lane] = static_cast<int8_t>(q);
            } else {
                qh[b * 32u + lane] = static_cast<int8_t>(q >> 8);
                ql[b * 32u + lane] = static_cast<uint8_t>(q & 0xFF);
            }
            if (lane == 0u) qs[b] = dsc;
        }
    }
    if ((a.flags & INK2PF_PREP_FP4) != 0u) {
        float m = 0.0f;
        for (uint32_t i = tid; i < w; i += blockDim.x) m = fmaxf(m, fabsf(row[i]));
        m = pf_warp_max(m);
        __syncthreads();
        if (lane == 0u) red[warp] = m;
        __syncthreads();
        float rmax = red[0];
        for (uint32_t i = 1u; i < n_warps; ++i) rmax = fmaxf(rmax, red[i]);
        const float G = rmax > 0.0f ? rmax / 2688.0f : 1.0f;
        const float g6 = G * 6.0f;
        if (tid == 0u && a.a_fp4.gscale != 0u) pf_p<float>(a.a_fp4.gscale)[t] = G;
        const bool two = a.a_fp4.kind == INK2PF_ACT_FP4X2;
        const uint32_t nb = w / 16u;
        for (uint32_t bp = warp; bp < (nb + 1u) / 2u; bp += n_warps) {
            const uint32_t b = 2u * bp + (lane >> 4);
            const uint32_t l = lane & 15u;
            const bool ok = b < nb;
            float v = ok ? row[b * 16u + l] : 0.0f;
            for (uint32_t term = 0u; term < (two ? 2u : 1u); ++term) {
                float amax = fabsf(v);
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                const uint32_t sc = pf_ue4m3_up(__fdiv_rn(amax, g6));
                const float S = __fmul_rn(pf_ue4m3_val(sc), G);
                const float inv_S = S > 0.0f ? __fdiv_rn(1.0f, S) : 0.0f;
                const float vs = __fmul_rn(v, inv_S);
                const float vs_hi = __shfl_xor_sync(0xffffffffu, vs, 1);
                uint32_t b8 = 0u;
                if ((l & 1u) == 0u) b8 = S > 0.0f ? pf_e2m1x2_code(vs, vs_hi) : 0u;
                b8 = __shfl_sync(0xffffffffu, b8, lane & ~1u);
                const uint32_t c = (b8 >> (4u * (l & 1u))) & 0xFu;
                uint8_t* q = pf_p<uint8_t>(term == 0u ? a.a_fp4.q : a.a_fp4.q2) + static_cast<size_t>(t) * (w / 2u);
                uint8_t* sp = pf_p<uint8_t>(term == 0u ? a.a_fp4.scale : a.a_fp4.scale2) + static_cast<size_t>(t) * nb;
                if (ok && (l & 1u) == 0u) q[b * 8u + l / 2u] = static_cast<uint8_t>(b8);
                if (ok && l == 0u) sp[b] = static_cast<uint8_t>(sc);
                v = __fsub_rn(v, __fmul_rn(pf_e2m1_val(c), S));
            }
        }
    }
}

__global__ void __launch_bounds__(256) pf_prep_kernel(Ink2PfPrepArgs a) {
    LOOPY_PDL_ENTRY();
    extern __shared__ float pf_prep_smem[];
    pf_prep_body(a, blockIdx.x, pf_prep_smem);
}

__global__ void __launch_bounds__(256) pf_prep_multi_kernel(Ink2PfPrepMultiArgs m) {
    LOOPY_PDL_ENTRY();
    extern __shared__ float pf_prep_smem[];
    const uint32_t idx = blockIdx.y;
    if (idx >= m.n_items) return;
    const Ink2PfPrepArgs& a = m.item[idx];
    if (blockIdx.x >= a.n_tok) return;
    pf_prep_body(a, blockIdx.x, pf_prep_smem);
}

__global__ void __launch_bounds__(256) pf_prep_batch_kernel(Ink2PfCtrlBatchArgs b) {
    LOOPY_PDL_ENTRY();
    extern __shared__ float pf_prepb_smem[];
    const uint32_t t = blockIdx.x;
    const uint32_t c = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t d = b.d;
    const uint32_t w = 2u * d;
    const bool cache_x = (d & 3u) == 0u && (static_cast<size_t>(d) + 8u) * sizeof(float) <= 48u * 1024u;
    float* sx = cache_x ? pf_prepb_smem : nullptr;
    float* red = cache_x ? (pf_prepb_smem + d) : pf_prepb_smem;
    const size_t base = (static_cast<size_t>(c) * b.n_tok + t) * w;
    __nv_bfloat16* hi = pf_p<__nv_bfloat16>(b.bf_ctrl_hi) + base;
    __nv_bfloat16* lo = b.bf_ctrl_lo != 0u ? (pf_p<__nv_bfloat16>(b.bf_ctrl_lo) + base) : nullptr;
    for (uint32_t s = 0u; s < 2u; ++s) {
        const float* x = pf_p<const float>(s == 0u ? b.cur[c] : b.msg[c]) + static_cast<size_t>(t) * d;
        float part = 0.0f;
        if ((d & 3u) == 0u) {
            const float4* x4 = reinterpret_cast<const float4*>(x);
            float4* sx4 = cache_x ? reinterpret_cast<float4*>(sx) : nullptr;
            for (uint32_t i = tid; i < (d >> 2); i += blockDim.x) {
                const float4 v = loopy_ld_act(&x4[i]);
                part = fmaf(v.x, v.x, part);
                part = fmaf(v.y, v.y, part);
                part = fmaf(v.z, v.z, part);
                part = fmaf(v.w, v.w, part);
                if (sx4 != nullptr) sx4[i] = v;
            }
        } else {
            for (uint32_t i = tid; i < d; i += blockDim.x) {
                const float xv = loopy_ld_act(&x[i]);
                part = fmaf(xv, xv, part);
            }
        }
        const float inv = pf_rms_inv(pf_cta_sum(part, red), d, b.eps);
        __nv_bfloat16* hs = hi + s * d;
        __nv_bfloat16* ls = lo != nullptr ? (lo + s * d) : nullptr;
        if ((d & 1u) == 0u) {
            const float2* x2 = reinterpret_cast<const float2*>(x);
            const float2* sx2 = cache_x ? reinterpret_cast<const float2*>(sx) : nullptr;
            __nv_bfloat162* hs2 = reinterpret_cast<__nv_bfloat162*>(hs);
            __nv_bfloat162* ls2 = ls != nullptr ? reinterpret_cast<__nv_bfloat162*>(ls) : nullptr;
            for (uint32_t i = tid; i < (d >> 1); i += blockDim.x) {
                float2 v = sx2 != nullptr ? sx2[i] : loopy_ld_act(&x2[i]);
                v.x *= inv;
                v.y *= inv;
                if (ls2 != nullptr) {
                    __nv_bfloat16 h0, h1, l0, l1;
                    pfb::split_bf16(v.x, h0, l0);
                    pfb::split_bf16(v.y, h1, l1);
                    hs2[i] = __halves2bfloat162(h0, h1);
                    ls2[i] = __halves2bfloat162(l0, l1);
                } else {
                    hs2[i] = __float22bfloat162_rn(v);
                }
            }
        } else {
            for (uint32_t i = tid; i < d; i += blockDim.x) {
                const float v = loopy_ld_act(&x[i]) * inv;
                if (ls != nullptr) pfb::split_bf16(v, hs[i], ls[i]);
                else hs[i] = __float2bfloat16_rn(v);
            }
        }
        if (cache_x && s == 0u) __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// MoE routing: top-k with router weights (grid tokens), then the expert-sorted plan (one CTA).
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) pf_topk_kernel(Ink2PfRouteArgs a) {
    LOOPY_PDL_ENTRY();
    extern __shared__ float pf_topk_smem[];
    float* s_sel = pf_topk_smem;
    float* s_prob = s_sel + INK2PF_MAX_EXPERTS;
    float* s_wr = s_prob + INK2PF_MAX_EXPERTS;
    uint32_t* s_ids = reinterpret_cast<uint32_t*>(s_wr + INK2PF_MAX_TOPK);
    const uint32_t tid = threadIdx.x;
    const uint32_t t = blockIdx.x;
    const float* logits = pf_p<const float>(a.logits) + static_cast<size_t>(t) * a.n_exp;
    const float* sel_bias = pf_p<const float>(a.sel_bias);

    for (uint32_t e = tid; e < a.n_exp; e += blockDim.x) {
        const float p = pf_sigmoid(loopy_ld_act(&logits[e]));
        s_prob[e] = p;
        s_sel[e] = sel_bias != nullptr ? p + pf_ldw(&sel_bias[e]) : p;
    }
    if (tid < a.topk) {
        s_ids[tid] = tid;
        s_wr[tid] = 0.0f;
    }
    __syncthreads();
    // Rank by selection score, ties to the lower expert id.
    for (uint32_t e = tid; e < a.n_exp; e += blockDim.x) {
        const float se = s_sel[e];
        uint32_t rank = 0u;
        for (uint32_t j = 0u; j < a.n_exp; ++j) {
            const float sj = s_sel[j];
            rank += (sj > se || (sj == se && j < e)) ? 1u : 0u;
        }
        if (rank < a.topk) {
            s_ids[rank] = e;
            s_wr[rank] = s_prob[e];
        }
    }
    __syncthreads();
    if (tid < a.topk) {
        float sum = 0.0f;
        for (uint32_t k = 0u; k < a.topk; ++k) {
            sum += s_wr[k];
        }
        // Weights come from the unbiased probabilities.
        float w = s_wr[tid] / (sum + 1e-20f);
        if (a.w_scale != 0.0f && a.w_scale != 1.0f) {
            w *= a.w_scale;
        }
        pf_p<uint32_t>(a.sel)[static_cast<size_t>(t) * a.topk + tid] = s_ids[tid];
        pf_p<float>(a.weight)[static_cast<size_t>(t) * a.topk + tid] = w;
    }
}

// Tile slots per class (16, 32, 64 and 128 pairs) that n pairs over n_exp experts can need.
// An expert with c pairs adds c / 128 full tiles of class 3 and, when r = c % 128 > 0, one rest
// tile of the smallest class that holds r. A rest of more than 64 pairs needs more than 64
// pairs, so at most n / 65 experts have one, and so on down. The host mirror is
// `moe_plan_caps` in src/inkling2_prefill_host.rs.
__host__ __device__ inline void pf_plan_caps(uint32_t n, uint32_t n_exp, uint32_t cap[INK2PF_N_CLASSES]) {
    cap[0] = n_exp < n ? n_exp : n;
    cap[1] = n_exp < n / 17u ? n_exp : n / 17u;
    cap[2] = n_exp < n / 33u ? n_exp : n / 33u;
    cap[3] = n / 128u + (n_exp < n / 65u ? n_exp : n / 65u);
}

__host__ __device__ inline uint32_t pf_rest_class(uint32_t r) {
    return r <= 16u ? 0u : r <= 32u ? 1u : r <= 64u ? 2u : 3u;
}

__host__ __device__ inline uint32_t pf_plan_uniform_cap(uint32_t n_pairs, uint32_t n_exp, uint32_t bn) {
    if (n_pairs == 0u || n_exp == 0u || bn == 0u) return 0u;
    const uint32_t act = n_exp < n_pairs ? n_exp : n_pairs;
    return act + (n_pairs - act) / bn;
}

// Exclusive prefix sum over N = 256 elements in shared memory, returning the total sum. Requires blockDim.x >= 256.
__device__ __forceinline__ uint32_t pf_scan256_excl(uint32_t* arr, uint32_t* wsums, uint32_t tid) {
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    uint32_t x = tid < INK2PF_MAX_EXPERTS ? arr[tid] : 0u;
    uint32_t sum = x;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, sum, off);
        if (lane >= static_cast<uint32_t>(off)) sum += up;
    }
    if (tid < INK2PF_MAX_EXPERTS && lane == 31u) wsums[warp] = sum;
    __syncthreads();
    if (tid < 8u) {
        uint32_t ws = wsums[tid];
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xFFu, ws, off);
            if (tid >= static_cast<uint32_t>(off)) ws += up;
        }
        wsums[tid] = ws;
    }
    __syncthreads();
    // The CTA has 32 warps, but wsums covers only the eight participating ones.
    if (tid < INK2PF_MAX_EXPERTS) {
        const uint32_t base = (warp > 0u) ? wsums[warp - 1u] : 0u;
        arr[tid] = base + sum - x;
    }
    return wsums[7];
}

// Counting sort of the (token, slot) pairs by expert, then parallel tile scan and scatter.
__global__ void __launch_bounds__(1024) pf_plan_kernel(Ink2PfRouteArgs a) {
    LOOPY_PDL_ENTRY();
    extern __shared__ uint32_t pf_plan_smem[];
    uint32_t* cnt = pf_plan_smem;
    uint32_t* off = cnt + INK2PF_MAX_EXPERTS;
    uint32_t* cur = off + INK2PF_MAX_EXPERTS;
    uint32_t* toff = cur + INK2PF_MAX_EXPERTS;
    uint32_t* wsums = toff + INK2PF_MAX_EXPERTS;
    const uint32_t tid = threadIdx.x;
    const uint32_t n_pairs = a.n_tok * a.topk;
    const uint32_t* sel = pf_p<const uint32_t>(a.sel);
    Ink2PfPlan* pl = pf_p<Ink2PfPlan>(a.plan);

    for (uint32_t e = tid; e < INK2PF_MAX_EXPERTS; e += blockDim.x) {
        cnt[e] = 0u;
        cur[e] = 0u;
        off[e] = 0u;
        toff[e] = 0u;
    }
    __syncthreads();
    for (uint32_t i = tid; i < n_pairs; i += blockDim.x) {
        atomicAdd(&cnt[loopy_ld_act(&sel[i])], 1u);
    }
    __syncthreads();
    const uint32_t n_e = tid < a.n_exp ? cnt[tid] : 0u;
    if (tid < INK2PF_MAX_EXPERTS) off[tid] = n_e;
    pf_scan256_excl(off, wsums, tid);
    __syncthreads();

    if (a.bn_uniform != 0u) {
        const uint32_t bn = a.bn_uniform;
        const uint32_t te = tid < a.n_exp ? (n_e + bn - 1u) / bn : 0u;
        if (tid < INK2PF_MAX_EXPERTS) toff[tid] = te;
        const uint32_t nt = pf_scan256_excl(toff, wsums, tid);
        const uint32_t total = a.max_tiles;
        if (tid == 0u) {
            pl->n_tiles[0] = nt < total ? nt : total;
            pl->cap[0] = total;
            pl->off[0] = 0u;
            for (uint32_t c = 1u; c < INK2PF_N_CLASSES; ++c) {
                pl->n_tiles[c] = 0u;
                pl->cap[c] = 0u;
                pl->off[c] = 0u;
            }
            pl->n_pairs = n_pairs;
            pl->total = total;
            pl->cursor[0] = 0u;
            pl->cursor[1] = 0u;
        }
        __syncthreads();
        uint32_t* tile_exp = reinterpret_cast<uint32_t*>(pl + 1);
        uint32_t* tile_p0 = tile_exp + total;
        uint32_t* tile_n = tile_p0 + total;
        if (tid < a.n_exp && te > 0u) {
            const uint32_t o = off[tid];
            const uint32_t base_t = toff[tid];
            for (uint32_t k = 0u; k < te; ++k) {
                const uint32_t idx = base_t + k;
                if (idx < total) {
                    const uint32_t rem = n_e - k * bn;
                    tile_exp[idx] = tid;
                    tile_p0[idx] = o + k * bn;
                    tile_n[idx] = rem < bn ? rem : bn;
                }
            }
        }
    } else {
        if (tid == 0u) {
            uint32_t cap[INK2PF_N_CLASSES];
            pf_plan_caps(n_pairs, a.n_exp, cap);
            uint32_t coff[INK2PF_N_CLASSES];
            uint32_t nt[INK2PF_N_CLASSES];
            uint32_t total = 0u;
            for (uint32_t c = 0u; c < INK2PF_N_CLASSES; ++c) {
                coff[c] = total;
                nt[c] = 0u;
                total += cap[c];
            }
            uint32_t* tile_exp = reinterpret_cast<uint32_t*>(pl + 1);
            uint32_t* tile_p0 = tile_exp + total;
            uint32_t* tile_n = tile_p0 + total;
            for (uint32_t e = 0u; e < a.n_exp; ++e) {
                const uint32_t o = off[e];
                const uint32_t n = cnt[e];
                for (uint32_t i = 0u; i + 128u <= n; i += 128u) {
                    if (nt[3] < cap[3]) {
                        const uint32_t idx = coff[3] + nt[3]++;
                        tile_exp[idx] = e;
                        tile_p0[idx] = o + i;
                        tile_n[idx] = 128u;
                    }
                }
                const uint32_t r = n % 128u;
                if (r != 0u) {
                    const uint32_t c = pf_rest_class(r);
                    if (nt[c] < cap[c]) {
                        const uint32_t idx = coff[c] + nt[c]++;
                        tile_exp[idx] = e;
                        tile_p0[idx] = o + n - r;
                        tile_n[idx] = r;
                    }
                }
            }
            for (uint32_t c = 0u; c < INK2PF_N_CLASSES; ++c) {
                pl->n_tiles[c] = nt[c];
                pl->cap[c] = cap[c];
                pl->off[c] = coff[c];
            }
            pl->n_pairs = n_pairs;
            pl->total = total;
            pl->cursor[0] = 0u;
            pl->cursor[1] = 0u;
        }
        __syncthreads();
    }
    uint32_t* pair_tok = pf_p<uint32_t>(a.pair_tok);
    uint32_t* slot_pos = pf_p<uint32_t>(a.slot_pos);
    for (uint32_t i = tid; i < n_pairs; i += blockDim.x) {
        const uint32_t e = loopy_ld_act(&sel[i]);
        const uint32_t pos = off[e] + atomicAdd(&cur[e], 1u);
        pair_tok[pos] = i / a.topk;
        slot_pos[i] = pos;
    }
}

// out[t][c] = sum_k weight[t][k] * y[slot_pos[t * topk + k]][c], added in selection order.
__global__ void __launch_bounds__(256) pf_moe_combine_kernel(Ink2PfCombineArgs a) {
    LOOPY_PDL_ENTRY();
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(a.n_tok) * a.d;
    if (idx >= total) return;
    const uint32_t t = static_cast<uint32_t>(idx / a.d);
    const uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(t) * a.d);
    const uint32_t* slot_pos = pf_p<const uint32_t>(a.slot_pos) + static_cast<size_t>(t) * a.topk;
    const float* weight = pf_p<const float>(a.weight) + static_cast<size_t>(t) * a.topk;
    const float* y = pf_p<const float>(a.y);
    float total_v = 0.0f;
    for (uint32_t k = 0u; k < a.topk; ++k) {
        const uint32_t pos = loopy_ld_act(&slot_pos[k]);
        total_v = fmaf(loopy_ld_act(&weight[k]), loopy_ld_act(&y[static_cast<size_t>(pos) * a.d + c]), total_v);
    }
    pf_p<float>(a.out)[idx] = total_v;
}

constexpr uint32_t PF_COMBINE_TSLICE = 32u;

// Fused MoE weighted combine + FFN post short conv + residual.
// One CTA covers 128 contiguous channels across up to 32 chunk tokens in time order, keeping
// prior conv taps in a register ring. Only the tail min(n_tok, hist_rows) rows of moe_out are
// written to memory so pf_hist_commit updates slot.hist without racing against lag reads here.
__global__ void __launch_bounds__(128) pf_moe_combine_conv_kernel(Ink2PfCombineConvArgs a) {
    LOOPY_PDL_ENTRY();
    const uint32_t c = blockIdx.x * 128u + threadIdx.x;
    if (c >= a.d) return;
    const uint32_t t0 = blockIdx.y * PF_COMBINE_TSLICE;
    if (t0 >= a.n_tok) return;
    const uint32_t t1 = min(a.n_tok, t0 + PF_COMBINE_TSLICE);
    const uint32_t* slot_pos = pf_p<const uint32_t>(a.slot_pos);
    const float* weight = pf_p<const float>(a.weight);
    const float* y = pf_p<const float>(a.y);
    const float* hist = pf_p<const float>(a.hist);
    const float* resid = pf_p<const float>(a.resid);
    float* out = pf_p<float>(a.out);
    float* moe_out = pf_p<float>(a.moe_out);
    const float* cw_ptr = pf_p<const float>(a.conv_w) + static_cast<size_t>(c) * a.conv_k;

    float cw[INK2PF_MAX_CONV];
    for (uint32_t j = 0u; j < a.conv_k; ++j) cw[j] = pf_ldw(&cw_ptr[j]);

    auto calc_moe = [&](uint32_t tok) -> float {
        const uint32_t* sp = slot_pos + static_cast<size_t>(tok) * a.topk;
        const float* wp = weight + static_cast<size_t>(tok) * a.topk;
        float tot = 0.0f;
        for (uint32_t k = 0u; k < a.topk; ++k) {
            const uint32_t pos = loopy_ld_act(&sp[k]);
            tot = fmaf(loopy_ld_act(&wp[k]), loopy_ld_act(&y[static_cast<size_t>(pos) * a.d + c]), tot);
        }
        return tot;
    };

    float ring[INK2PF_MAX_CONV];
    for (uint32_t j = 0u; j + 1u < a.conv_k; ++j) {
        const uint32_t lag = a.conv_k - 1u - j;
        const int64_t pt = static_cast<int64_t>(t0) - static_cast<int64_t>(lag);
        if (pt >= 0) {
            ring[j] = calc_moe(static_cast<uint32_t>(pt));
        } else {
            const int64_t p = static_cast<int64_t>(a.pos0) + pt;
            ring[j] = p >= 0
                ? loopy_ld_act(&hist[static_cast<size_t>(p % a.hist_rows) * a.hist_stride + a.hist_off + c])
                : 0.0f;
        }
    }

    const uint32_t tail_start = a.n_tok > a.hist_rows ? (a.n_tok - a.hist_rows) : 0u;
    for (uint32_t t = t0; t < t1; ++t) {
        const float m = calc_moe(t);
        const size_t idx = static_cast<size_t>(t) * a.d + c;
        if (moe_out != nullptr && t >= tail_start) moe_out[idx] = m;
        float sacc = 0.0f;
        for (uint32_t j = 0u; j + 1u < a.conv_k; ++j) {
            sacc = fmaf(cw[j], ring[j], sacc);
        }
        sacc = fmaf(cw[a.conv_k - 1u], m, sacc);
        float o = (m + sacc) * a.scale;
        if (resid != nullptr) o += loopy_ld_act(&resid[idx]);
        out[idx] = o;
        for (uint32_t j = 0u; j + 2u < a.conv_k; ++j) ring[j] = ring[j + 1u];
        if (a.conv_k >= 2u) ring[a.conv_k - 2u] = m;
    }
}

__global__ void __launch_bounds__(64) pf_moe_combine_conv_vec4_kernel(Ink2PfCombineConvArgs a, uint32_t tslice) {
    LOOPY_PDL_ENTRY();
    const uint32_t d4 = a.d >> 2;
    const uint32_t c4 = blockIdx.x * 64u + threadIdx.x;
    if (c4 >= d4) return;
    const uint32_t t0 = blockIdx.y * tslice;
    if (t0 >= a.n_tok) return;
    const uint32_t t1 = min(a.n_tok, t0 + tslice);
    const uint32_t* slot_pos = pf_p<const uint32_t>(a.slot_pos);
    const float* weight = pf_p<const float>(a.weight);
    const float4* y4 = pf_p<const float4>(a.y);
    const float4* hist4 = pf_p<const float4>(a.hist);
    const float4* resid4 = pf_p<const float4>(a.resid);
    float4* out4 = pf_p<float4>(a.out);
    float4* moe_out4 = pf_p<float4>(a.moe_out);
    const float* conv_w = pf_p<const float>(a.conv_w);
    const uint32_t c0 = c4 << 2;
    const uint32_t hs4 = a.hist_stride >> 2;
    const uint32_t ho4 = a.hist_off >> 2;

    float cw0[INK2PF_MAX_CONV], cw1[INK2PF_MAX_CONV], cw2[INK2PF_MAX_CONV], cw3[INK2PF_MAX_CONV];
    for (uint32_t j = 0u; j < a.conv_k; ++j) {
        cw0[j] = pf_ldw(&conv_w[static_cast<size_t>(c0) * a.conv_k + j]);
        cw1[j] = pf_ldw(&conv_w[static_cast<size_t>(c0 + 1u) * a.conv_k + j]);
        cw2[j] = pf_ldw(&conv_w[static_cast<size_t>(c0 + 2u) * a.conv_k + j]);
        cw3[j] = pf_ldw(&conv_w[static_cast<size_t>(c0 + 3u) * a.conv_k + j]);
    }

    auto calc_moe4 = [&](uint32_t tok) -> float4 {
        const uint32_t* sp = slot_pos + static_cast<size_t>(tok) * a.topk;
        const float* wp = weight + static_cast<size_t>(tok) * a.topk;
        float tx = 0.0f, ty = 0.0f, tz = 0.0f, tw = 0.0f;
        for (uint32_t k = 0u; k < a.topk; ++k) {
            const uint32_t pos = loopy_ld_act(&sp[k]);
            const float w = loopy_ld_act(&wp[k]);
            const float4 yv = loopy_ld_act(&y4[static_cast<size_t>(pos) * d4 + c4]);
            tx = fmaf(w, yv.x, tx);
            ty = fmaf(w, yv.y, ty);
            tz = fmaf(w, yv.z, tz);
            tw = fmaf(w, yv.w, tw);
        }
        return make_float4(tx, ty, tz, tw);
    };

    float4 ring[INK2PF_MAX_CONV];
    for (uint32_t j = 0u; j + 1u < a.conv_k; ++j) {
        const uint32_t lag = a.conv_k - 1u - j;
        const int64_t pt = static_cast<int64_t>(t0) - static_cast<int64_t>(lag);
        if (pt >= 0) {
            ring[j] = calc_moe4(static_cast<uint32_t>(pt));
        } else {
            const int64_t p = static_cast<int64_t>(a.pos0) + pt;
            ring[j] = p >= 0
                ? loopy_ld_act(&hist4[static_cast<size_t>(p % a.hist_rows) * hs4 + ho4 + c4])
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    const uint32_t tail_start = a.n_tok > a.hist_rows ? (a.n_tok - a.hist_rows) : 0u;
    for (uint32_t t = t0; t < t1; ++t) {
        const float4 m = calc_moe4(t);
        const size_t idx4 = static_cast<size_t>(t) * d4 + c4;
        if (moe_out4 != nullptr && t >= tail_start) moe_out4[idx4] = m;
        float sx = 0.0f, sy = 0.0f, sz = 0.0f, sw = 0.0f;
        for (uint32_t j = 0u; j + 1u < a.conv_k; ++j) {
            const float4 rj = ring[j];
            sx = fmaf(cw0[j], rj.x, sx);
            sy = fmaf(cw1[j], rj.y, sy);
            sz = fmaf(cw2[j], rj.z, sz);
            sw = fmaf(cw3[j], rj.w, sw);
        }
        const uint32_t jlast = a.conv_k - 1u;
        sx = fmaf(cw0[jlast], m.x, sx);
        sy = fmaf(cw1[jlast], m.y, sy);
        sz = fmaf(cw2[jlast], m.z, sz);
        sw = fmaf(cw3[jlast], m.w, sw);
        float ox = __fmul_rn(__fadd_rn(m.x, sx), a.scale);
        float oy = __fmul_rn(__fadd_rn(m.y, sy), a.scale);
        float oz = __fmul_rn(__fadd_rn(m.z, sz), a.scale);
        float ow = __fmul_rn(__fadd_rn(m.w, sw), a.scale);
        if (resid4 != nullptr) {
            const float4 rv = loopy_ld_act(&resid4[idx4]);
            ox = __fadd_rn(ox, rv.x);
            oy = __fadd_rn(oy, rv.y);
            oz = __fadd_rn(oz, rv.z);
            ow = __fadd_rn(ow, rv.w);
        }
        out4[idx4] = make_float4(ox, oy, oz, ow);
        for (uint32_t j = 0u; j + 2u < a.conv_k; ++j) ring[j] = ring[j + 1u];
        if (a.conv_k >= 2u) ring[a.conv_k - 2u] = m;
    }
}

// ---------------------------------------------------------------------------
// Short conv over time, history ring commit
// ---------------------------------------------------------------------------

__device__ __forceinline__ float pf_conv_in(
    const float* y, uint32_t stride, uint32_t c, const float* hist, uint32_t hist_rows, uint32_t hist_stride,
    uint32_t hist_ch, uint32_t pos0, uint32_t t, uint32_t lag
) {
    if (t >= lag) {
        return loopy_ld_act(&y[static_cast<size_t>(t - lag) * stride + c]);
    }
    const int64_t p = static_cast<int64_t>(pos0) + t - lag;
    if (p < 0) return 0.0f;
    return loopy_ld_act(&hist[static_cast<size_t>(p % hist_rows) * hist_stride + hist_ch]);
}

__global__ void __launch_bounds__(256) pf_conv_resid_kernel(Ink2PfConvArgs a) {
    LOOPY_PDL_ENTRY();
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(a.n_tok) * a.n;
    if (idx >= total) return;
    const uint32_t t = static_cast<uint32_t>(idx / a.n);
    const uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(t) * a.n);
    const float* y = pf_p<const float>(a.y);
    const float* hist = pf_p<const float>(a.hist);
    const float* cw = pf_p<const float>(a.conv_w) + static_cast<size_t>(c) * a.conv_k;
    float sacc = 0.0f;
    for (uint32_t j = 0u; j < a.conv_k; ++j) {
        const uint32_t lag = a.conv_k - 1u - j;
        const float xv = pf_conv_in(y, a.n, c, hist, a.hist_rows, a.hist_stride, a.hist_off + c, a.pos0, t, lag);
        sacc = fmaf(pf_ldw(&cw[j]), xv, sacc);
    }
    float o = (loopy_ld_act(&y[idx]) + sacc) * a.scale;
    if (a.resid != 0u) {
        o += loopy_ld_act(&pf_p<const float>(a.resid)[idx]);
    }
    pf_p<float>(a.out)[idx] = o;
}

__global__ void __launch_bounds__(256) pf_conv_resid_vec4_kernel(Ink2PfConvArgs a) {
    LOOPY_PDL_ENTRY();
    const uint32_t n4 = a.n >> 2;
    const size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total4 = static_cast<size_t>(a.n_tok) * n4;
    if (idx4 >= total4) return;
    const uint32_t t = static_cast<uint32_t>(idx4 / n4);
    const uint32_t c4 = static_cast<uint32_t>(idx4 - static_cast<size_t>(t) * n4);
    const uint32_t c0 = c4 << 2;
    const uint32_t hs4 = a.hist_stride >> 2;
    const uint32_t ho4 = a.hist_off >> 2;
    const float4* y4 = pf_p<const float4>(a.y);
    const float4* hist4 = pf_p<const float4>(a.hist);
    const float* conv_w = pf_p<const float>(a.conv_w);
    float sx = 0.0f, sy = 0.0f, sz = 0.0f, sw = 0.0f;
    for (uint32_t j = 0u; j < a.conv_k; ++j) {
        const uint32_t lag = a.conv_k - 1u - j;
        float4 xv;
        if (t >= lag) {
            xv = loopy_ld_act(&y4[static_cast<size_t>(t - lag) * n4 + c4]);
        } else {
            const int64_t p = static_cast<int64_t>(a.pos0) + t - lag;
            xv = p >= 0
                ? loopy_ld_act(&hist4[static_cast<size_t>(p % a.hist_rows) * hs4 + ho4 + c4])
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        sx = fmaf(pf_ldw(&conv_w[static_cast<size_t>(c0) * a.conv_k + j]), xv.x, sx);
        sy = fmaf(pf_ldw(&conv_w[static_cast<size_t>(c0 + 1u) * a.conv_k + j]), xv.y, sy);
        sz = fmaf(pf_ldw(&conv_w[static_cast<size_t>(c0 + 2u) * a.conv_k + j]), xv.z, sz);
        sw = fmaf(pf_ldw(&conv_w[static_cast<size_t>(c0 + 3u) * a.conv_k + j]), xv.w, sw);
    }
    const float4 yv = loopy_ld_act(&y4[idx4]);
    float ox = __fmul_rn(__fadd_rn(yv.x, sx), a.scale);
    float oy = __fmul_rn(__fadd_rn(yv.y, sy), a.scale);
    float oz = __fmul_rn(__fadd_rn(yv.z, sz), a.scale);
    float ow = __fmul_rn(__fadd_rn(yv.w, sw), a.scale);
    if (a.resid != 0u) {
        const float4 rv = loopy_ld_act(&pf_p<const float4>(a.resid)[idx4]);
        ox = __fadd_rn(ox, rv.x);
        oy = __fadd_rn(oy, rv.y);
        oz = __fadd_rn(oz, rv.z);
        ow = __fadd_rn(ow, rv.w);
    }
    pf_p<float4>(a.out)[idx4] = make_float4(ox, oy, oz, ow);
}

__global__ void __launch_bounds__(256) pf_hist_commit_kernel(Ink2PfHistArgs a, uint32_t rows, uint32_t total_n) {
    LOOPY_PDL_ENTRY();
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(rows) * total_n) return;
    const uint32_t r = static_cast<uint32_t>(idx / total_n);
    uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(r) * total_n);
    uint32_t seg = 0u;
    while (seg + 1u < a.n_seg && c >= a.n[seg]) {
        c -= a.n[seg];
        ++seg;
    }
    const uint32_t t = a.n_tok - rows + r;
    const uint32_t pos = a.pos0 + t;
    const float v = loopy_ld_act(&pf_p<const float>(a.src[seg])[static_cast<size_t>(t) * a.n[seg] + c]);
    pf_p<float>(a.hist)[static_cast<size_t>(pos % a.hist_rows) * a.hist_stride + a.off[seg] + c] = v;
}

// ---------------------------------------------------------------------------
// Attention
// ---------------------------------------------------------------------------

// Short conv of one K or V channel for chunk token t, with the optional dynamic taps of full
// attention layers. Matches the decode kernel: tap conv_k - 1 of the static weight and dynamic
// tap 0 both multiply the current input.
__device__ __forceinline__ float pf_attn_conv(
    const Ink2PfAttnArgs& a, const float* raw, uint32_t raw_stride, const float* conv_w, const float* taps,
    uint32_t off, uint32_t t, uint32_t c, uint32_t hk
) {
    const float* hist = pf_p<const float>(a.hist);
    const uint32_t K = a.conv_k;
    float xin[INK2PF_MAX_CONV];
    for (uint32_t lag = 0u; lag < K; ++lag) {
        xin[lag] = pf_conv_in(raw, raw_stride, c, hist, a.hist_rows, a.hist_stride, off + c, a.pos0, t, lag);
    }
    float sacc = 0.0f;
    for (uint32_t j = 0u; j < K; ++j) {
        sacc = fmaf(pf_ldw(&conv_w[static_cast<size_t>(c) * K + j]), xin[K - 1u - j], sacc);
    }
    if (taps != nullptr) {
        const uint32_t tap_stride = K * a.n_kv_heads;
        for (uint32_t lag = 0u; lag < K; ++lag) {
            sacc = fmaf(xin[lag], loopy_ld_act(&taps[static_cast<size_t>(t) * tap_stride + lag + K * hk]), sacc);
        }
    }
    return (xin[0] + sacc) * a.conv_scale;
}

// Grid (KV heads, tokens), 256 threads, one channel per thread (head_dim <= 256).
// K: conv, then L2 clip per head. V: conv, then weightless RMS norm per head. Both rounded to
// f16 into the chunk buffers, the same values the cache rows get.
__global__ void __launch_bounds__(256) pf_kv_prep_kernel(Ink2PfAttnArgs a) {
    LOOPY_PDL_ENTRY();
    extern __shared__ float pf_kvp_smem[];
    const uint32_t hk = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t hd = a.head_dim;
    const uint32_t kv_dim = a.n_kv_heads * hd;
    const uint32_t c = hk * hd + tid;
    float kv = 0.0f;
    float vv = 0.0f;
    if (tid < hd) {
        kv = pf_attn_conv(a, pf_p<const float>(a.k_raw), kv_dim, pf_p<const float>(a.k_conv_w), pf_p<const float>(a.k_taps), a.k_off, t, c, hk);
        vv = pf_attn_conv(a, pf_p<const float>(a.v_raw), kv_dim, pf_p<const float>(a.v_conv_w), pf_p<const float>(a.v_taps), a.v_off, t, c, hk);
    }
    const float ssk = pf_cta_sum(kv * kv, pf_kvp_smem);
    const float ssv = pf_cta_sum(vv * vv, pf_kvp_smem);
    if (tid >= hd) return;
    const float kden = fmaxf(sqrtf(ssk), a.qk_clip);
    const float vinv = pf_rms_inv(ssv, hd, a.eps);
    pf_p<__half>(a.kc)[static_cast<size_t>(t) * kv_dim + c] = __float2half_rn(kv / kden * a.qk_clip);
    pf_p<__half>(a.vc)[static_cast<size_t>(t) * kv_dim + c] = __float2half_rn(vv * vinv);
}

// Grid (KV heads, tokens), 256 threads. One CTA handles the query heads that share a KV head
// for one token. Warp w walks the keys at distance w, w + 8, ... once, with an online softmax,
// so no logits are stored. Lane l owns channels l, l + 32, ... of the head. The sink is one
// more key with logit zero and no value. Warp 0 starts with it.
__global__ void __launch_bounds__(256) pf_attn_kernel(Ink2PfAttnArgs a) {
    extern __shared__ float pf_attn_smem[];
    const uint32_t hk = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t hd = a.head_dim;
    const uint32_t G = a.n_heads / a.n_kv_heads;
    const uint32_t rel = a.rel_dim;
    const uint32_t kv_dim = a.n_kv_heads * hd;
    const uint32_t q_dim = a.n_heads * hd;
    const uint32_t pos = a.pos0 + t;

    float* qf = pf_attn_smem;                      // [G][hd]
    float* rf = qf + G * hd;                       // [G][rel]
    float* red = rf + G * rel;                     // 8 floats
    float* s_sink = red + 8;                       // [MAX_GQA]
    float* s_m = s_sink + INK2PF_MAX_GQA;          // [8 warps][MAX_GQA]
    float* s_s = s_m + 8u * INK2PF_MAX_GQA;        // [8 warps][MAX_GQA]
    float* accs = s_s + 8u * INK2PF_MAX_GQA;       // [8 warps][G][hd]

    const float tau_s = a.is_full != 0u
        ? 1.0f + a.log_alpha * logf(fmaxf(1.0f, static_cast<float>(pos + 1u) * a.inv_log_floor))
        : 1.0f;
    const float* q_raw = pf_p<const float>(a.q_raw) + static_cast<size_t>(t) * q_dim;
    const float* q_clip = pf_p<const float>(a.q_clip);
    for (uint32_t g = 0u; g < G; ++g) {
        const uint32_t h = hk * G + g;
        for (uint32_t i = tid; i < hd; i += blockDim.x) {
            qf[g * hd + i] = q_raw[h * hd + i] * q_clip[h * hd + i];
        }
    }
    __syncthreads();
    if (tid < G) {
        const uint32_t g = tid;
        const uint32_t h = hk * G + g;
        float ss = 0.0f;
        for (uint32_t i = 0u; i < hd; ++i) {
            ss = fmaf(qf[g * hd + i], qf[g * hd + i], ss);
        }
        red[g] = ss;
        const float* r_raw = pf_p<const float>(a.r_raw) + static_cast<size_t>(t) * a.n_heads * rel + h * rel;
        const float* r_clip = pf_p<const float>(a.rel_clip) + h * rel;
        float ssr = 0.0f;
        for (uint32_t j = 0u; j < rel; ++j) {
            const float v = r_raw[j] * r_clip[j];
            rf[g * rel + j] = v;
            ssr = fmaf(v, v, ssr);
        }
        const float rden = fmaxf(sqrtf(ssr), a.rel_clip_t);
        for (uint32_t j = 0u; j < rel; ++j) {
            rf[g * rel + j] = rf[g * rel + j] / rden * a.rel_clip_t * tau_s;
        }
        s_sink[g] = pf_p<const float>(a.sink)[static_cast<size_t>(t) * a.n_heads + h];
    }
    __syncthreads();

    // This lane's query channels, relative features and sink logits, in registers.
    const uint32_t n_own = lane < hd ? (hd - lane + 31u) / 32u : 0u;
    float q[INK2PF_MAX_GQA][8];
    float rfl[INK2PF_MAX_GQA];
    float sink[INK2PF_MAX_GQA];
    float m[INK2PF_MAX_GQA];
    float s[INK2PF_MAX_GQA];
    float acc[INK2PF_MAX_GQA][8];
#pragma unroll
    for (uint32_t g = 0u; g < INK2PF_MAX_GQA; ++g) {
        const float qden = g < G ? fmaxf(sqrtf(red[g]), a.qk_clip) : 1.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            q[g][i] = (g < G && i < n_own) ? qf[g * hd + lane + 32u * i] / qden * a.qk_clip * tau_s : 0.0f;
            acc[g][i] = 0.0f;
        }
        rfl[g] = (g < G && lane < rel) ? rf[g * rel + lane] : 0.0f;
        sink[g] = g < G ? s_sink[g] : 0.0f;
        m[g] = warp == 0u ? 0.0f : PF_NEG_INF;
        s[g] = warp == 0u ? 1.0f : 0.0f;
    }

    const uint32_t n_keys = a.window != 0u ? min(pos + 1u, a.window) : pos + 1u;
    const __half* kv_k = pf_p<const __half>(a.kv_k);
    const __half* kv_v = pf_p<const __half>(a.kv_v);
    const __half* kc = pf_p<const __half>(a.kc);
    const __half* vc = pf_p<const __half>(a.vc);
    const float* rel_bias = pf_p<const float>(a.rel_bias);
    for (uint32_t dist = warp; dist < n_keys; dist += 8u) {
        const uint32_t kp = pos - dist;
        const bool in_chunk = kp >= a.pos0;
        const size_t row = in_chunk
            ? static_cast<size_t>(kp - a.pos0) * kv_dim + hk * hd
            : static_cast<size_t>(kp % a.kv_cap) * kv_dim + hk * hd;
        const __half* kr = (in_chunk ? kc : kv_k) + row;
        const __half* vr = (in_chunk ? vc : kv_v) + row;
        float part[INK2PF_MAX_GQA] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            if (i < n_own) {
                const float kf = __half2float(kr[lane + 32u * i]);
#pragma unroll
                for (uint32_t g = 0u; g < INK2PF_MAX_GQA; ++g) {
                    part[g] = fmaf(kf, q[g][i], part[g]);
                }
            }
        }
        const float rb = (dist < a.extent && lane < rel) ? rel_bias[static_cast<size_t>(dist) * rel + lane] : 0.0f;
        float pw[INK2PF_MAX_GQA];
#pragma unroll
        for (uint32_t g = 0u; g < INK2PF_MAX_GQA; ++g) {
            pw[g] = 0.0f;
            if (g < G) {
                // Distances past the extent get zero bias. The sink is still subtracted.
                const float l = pf_warp_sum(fmaf(rb, rfl[g], part[g] * a.kq_scale)) - sink[g];
                if (l > m[g]) {
                    const float f = expf(m[g] - l);
                    s[g] *= f;
#pragma unroll
                    for (uint32_t i = 0u; i < 8u; ++i) acc[g][i] *= f;
                    m[g] = l;
                }
                pw[g] = expf(l - m[g]);
                s[g] += pw[g];
            }
        }
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            if (i < n_own) {
                const float vf = __half2float(vr[lane + 32u * i]);
#pragma unroll
                for (uint32_t g = 0u; g < INK2PF_MAX_GQA; ++g) {
                    acc[g][i] = fmaf(pw[g], vf, acc[g][i]);
                }
            }
        }
    }

    // Merge the eight warps.
    for (uint32_t g = 0u; g < G; ++g) {
        if (lane == 0u) {
            s_m[warp * INK2PF_MAX_GQA + g] = m[g];
            s_s[warp * INK2PF_MAX_GQA + g] = s[g];
        }
        for (uint32_t i = 0u; i < n_own; ++i) {
            accs[(warp * G + g) * hd + lane + 32u * i] = acc[g][i];
        }
    }
    __syncthreads();
    if (tid >= hd) return;
    const float* gate_raw = pf_p<const float>(a.gate_raw) + static_cast<size_t>(t) * q_dim;
    float* out = pf_p<float>(a.out) + static_cast<size_t>(t) * q_dim;
    for (uint32_t g = 0u; g < G; ++g) {
        const uint32_t h = hk * G + g;
        float mx = s_m[g];
        for (uint32_t w = 1u; w < 8u; ++w) {
            mx = fmaxf(mx, s_m[w * INK2PF_MAX_GQA + g]);
        }
        float tot = 0.0f;
        float den = 0.0f;
        for (uint32_t w = 0u; w < 8u; ++w) {
            const float f = expf(s_m[w * INK2PF_MAX_GQA + g] - mx);
            den = fmaf(s_s[w * INK2PF_MAX_GQA + g], f, den);
            tot = fmaf(accs[(w * G + g) * hd + tid], f, tot);
        }
        out[h * hd + tid] = tot / den * pf_sigmoid(gate_raw[h * hd + tid]);
    }
}

// Copies the last `rows` chunk rows of kc and vc into the cache, 8 halfs per thread.
__global__ void __launch_bounds__(256) pf_kv_commit_kernel(Ink2PfAttnArgs a, uint32_t rows) {
    LOOPY_PDL_ENTRY();
    const uint32_t kv_dim = a.n_kv_heads * a.head_dim;
    const uint32_t n8 = kv_dim / 8u;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(rows) * n8) return;
    const uint32_t r = static_cast<uint32_t>(idx / n8);
    const uint32_t u = static_cast<uint32_t>(idx - static_cast<size_t>(r) * n8);
    const uint32_t t = a.n_tok - rows + r;
    const uint32_t pos = a.pos0 + t;
    const size_t src = static_cast<size_t>(t) * n8 + u;
    const size_t dst = static_cast<size_t>(pos % a.kv_cap) * n8 + u;
    pf_p<uint4>(a.kv_k)[dst] = loopy_ld_act(&pf_p<const uint4>(a.kc)[src]);
    pf_p<uint4>(a.kv_v)[dst] = loopy_ld_act(&pf_p<const uint4>(a.vc)[src]);
}

// ---------------------------------------------------------------------------
// Launchers
// ---------------------------------------------------------------------------

static inline uint32_t pf_blocks(size_t n, uint32_t per) {
    return static_cast<uint32_t>((n + per - 1u) / per);
}

static inline int32_t pf_set_smem_attr(const void* fn, size_t smem, bool& attr_done) {
    if (!attr_done) {
        const cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
        if (e != cudaSuccess) return static_cast<int32_t>(e);
        attr_done = true;
    }
    return 0;
}

extern "C" int32_t loopy_cuda_ink2pf_embed(uint64_t stream, const Ink2PfEmbedArgs* args) {
    const Ink2PfEmbedArgs a = *args;
    if (a.n_tok == 0u) return PF_BAD;
    if (a.embd.fmt != INK2PF_FMT_Q8_0 && a.embd.fmt != INK2PF_FMT_BF16 && a.embd.fmt != INK2PF_FMT_F32) return PF_BAD;
    return pf_launch_pdl(pf_pdl_for(a.n_tok), pf_embed_kernel, dim3(a.n_tok), dim3(256), 8u * sizeof(float), stream, a);
}

struct Ink2PfMixGroup {
    uint64_t cur;
    uint64_t push;
    uint64_t states[INK2PF_MAX_STATES];
    uint64_t query[4];
    uint64_t out[4];
    uint32_t n_states;
    uint32_t n_cols;
};

struct Ink2PfMixGroupedArgs {
    Ink2PfMixGroup grp[INK2PF_MAX_COLS];
    uint32_t n_grp;
    uint32_t n_tok;
    uint32_t d;
    uint32_t pad;
};

template <uint32_t MAX_GC>
__global__ void __launch_bounds__(256) pf_mix_grouped_kernel(Ink2PfMixGroupedArgs a) {
    LOOPY_PDL_ENTRY();
    extern __shared__ float pf_mix_smem[];
    const Ink2PfMixGroup& g = a.grp[blockIdx.x];
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t d = a.d;
    const uint32_t d4 = d >> 2;
    const size_t tok_off = static_cast<size_t>(t) * d;
    float* s_cur = pf_mix_smem;
    float* red = s_cur + d;
    float* s_p = red + MAX_GC * (INK2PF_MAX_STATES + 1u) * 8u;
    float4* s_cur4 = reinterpret_cast<float4*>(s_cur);
    const float4* cur4 = reinterpret_cast<const float4*>(pf_p<const float>(g.cur) + tok_off);
    float part = 0.0f;
    for (uint32_t i = tid; i < d4; i += blockDim.x) {
        const float4 v = loopy_ld_act(&cur4[i]);
        s_cur4[i] = v;
        part = fmaf(v.x, v.x, part);
        part = fmaf(v.y, v.y, part);
        part = fmaf(v.z, v.z, part);
        part = fmaf(v.w, v.w, part);
    }
    const float inv = pf_rms_inv(pf_cta_sum(part, red), d, 1e-6f);
    if (g.push != 0u) {
        float4* push4 = reinterpret_cast<float4*>(pf_p<float>(g.push) + tok_off);
        for (uint32_t i = tid; i < d4; i += blockDim.x) {
            const float4 v = s_cur4[i];
            push4[i] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
        }
    }
    bool any_q = false;
#pragma unroll
    for (uint32_t gc = 0u; gc < MAX_GC; ++gc) {
        if (gc < g.n_cols) {
            if (g.query[gc] == 0u) {
                float4* out4_c = reinterpret_cast<float4*>(pf_p<float>(g.out[gc]) + tok_off);
                for (uint32_t i = tid; i < d4; i += blockDim.x) out4_c[i] = s_cur4[i];
            } else {
                any_q = true;
            }
        }
    }
    if (!any_q) return;

    float dp[MAX_GC][INK2PF_MAX_STATES + 1u];
#pragma unroll
    for (uint32_t gc = 0u; gc < MAX_GC; ++gc) {
#pragma unroll
        for (uint32_t s = 0u; s <= INK2PF_MAX_STATES; ++s) dp[gc][s] = 0.0f;
    }
    for (uint32_t i = tid; i < d4; i += blockDim.x) {
        float4 qv[MAX_GC];
#pragma unroll
        for (uint32_t gc = 0u; gc < MAX_GC; ++gc) {
            qv[gc] = (gc < g.n_cols && g.query[gc] != 0u)
                ? pf_ldw(reinterpret_cast<const float4*>(pf_p<const float>(g.query[gc])) + i)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (uint32_t s = 0u; s < INK2PF_MAX_STATES; ++s) {
            if (s < g.n_states) {
                const float4 sv = loopy_ld_act(reinterpret_cast<const float4*>(pf_p<const float>(g.states[s]) + tok_off) + i);
#pragma unroll
                for (uint32_t gc = 0u; gc < MAX_GC; ++gc) {
                    if (gc < g.n_cols && g.query[gc] != 0u) {
                        dp[gc][s] = fmaf(sv.x, qv[gc].x, dp[gc][s]);
                        dp[gc][s] = fmaf(sv.y, qv[gc].y, dp[gc][s]);
                        dp[gc][s] = fmaf(sv.z, qv[gc].z, dp[gc][s]);
                        dp[gc][s] = fmaf(sv.w, qv[gc].w, dp[gc][s]);
                    }
                }
            }
        }
        const float4 cv = s_cur4[i];
        const float4 nv = make_float4(cv.x * inv, cv.y * inv, cv.z * inv, cv.w * inv);
#pragma unroll
        for (uint32_t gc = 0u; gc < MAX_GC; ++gc) {
            if (gc < g.n_cols && g.query[gc] != 0u) {
                dp[gc][INK2PF_MAX_STATES] = fmaf(nv.x, qv[gc].x, dp[gc][INK2PF_MAX_STATES]);
                dp[gc][INK2PF_MAX_STATES] = fmaf(nv.y, qv[gc].y, dp[gc][INK2PF_MAX_STATES]);
                dp[gc][INK2PF_MAX_STATES] = fmaf(nv.z, qv[gc].z, dp[gc][INK2PF_MAX_STATES]);
                dp[gc][INK2PF_MAX_STATES] = fmaf(nv.w, qv[gc].w, dp[gc][INK2PF_MAX_STATES]);
            }
        }
    }
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t n_terms = g.n_states + 1u;
#pragma unroll
    for (uint32_t gc = 0u; gc < MAX_GC; ++gc) {
        if (gc < g.n_cols && g.query[gc] != 0u) {
#pragma unroll
            for (uint32_t s = 0u; s < INK2PF_MAX_STATES; ++s) {
                if (s < g.n_states) {
                    const float ws = pf_warp_sum(dp[gc][s]);
                    if (lane == 0u) red[(gc * n_terms + s) * 8u + warp] = ws;
                }
            }
            const float wsn = pf_warp_sum(dp[gc][INK2PF_MAX_STATES]);
            if (lane == 0u) red[(gc * n_terms + g.n_states) * 8u + warp] = wsn;
        }
    }
    __syncthreads();
    if (tid < MAX_GC && tid < g.n_cols && g.query[tid] != 0u) {
        const uint32_t gc = tid;
        const float inv_sqrt_d = 1.0f / sqrtf(static_cast<float>(d));
        float* sp = s_p + gc * (INK2PF_MAX_STATES + 1u);
        for (uint32_t s = 0u; s < n_terms; ++s) {
            float tot = 0.0f;
            for (uint32_t w = 0u; w < (blockDim.x >> 5); ++w) tot += red[(gc * n_terms + s) * 8u + w];
            sp[s] = tot * inv_sqrt_d;
        }
        float m = sp[0];
        for (uint32_t s = 1u; s < n_terms; ++s) m = fmaxf(m, sp[s]);
        float sum = 0.0f;
        for (uint32_t s = 0u; s < n_terms; ++s) {
            sp[s] = expf(sp[s] - m);
            sum += sp[s];
        }
        const float last = sp[g.n_states] / sum;
        for (uint32_t s = 0u; s < g.n_states; ++s) {
            sp[s] = sp[s] / sum;
        }
        sp[INK2PF_MAX_STATES] = last;
    }
    __syncthreads();
    for (uint32_t i = tid; i < d4; i += blockDim.x) {
        const float4 cv = s_cur4[i];
        const float4 nv = make_float4(cv.x * inv, cv.y * inv, cv.z * inv, cv.w * inv);
        float ox[MAX_GC], oy[MAX_GC], oz[MAX_GC], ow[MAX_GC];
#pragma unroll
        for (uint32_t gc = 0u; gc < MAX_GC; ++gc) {
            if (gc < g.n_cols && g.query[gc] != 0u) {
                const float pn = s_p[gc * (INK2PF_MAX_STATES + 1u) + INK2PF_MAX_STATES];
                ox[gc] = pn * nv.x;
                oy[gc] = pn * nv.y;
                oz[gc] = pn * nv.z;
                ow[gc] = pn * nv.w;
            } else {
                ox[gc] = 0.0f;
                oy[gc] = 0.0f;
                oz[gc] = 0.0f;
                ow[gc] = 0.0f;
            }
        }
#pragma unroll
        for (uint32_t s = 0u; s < INK2PF_MAX_STATES; ++s) {
            if (s < g.n_states) {
                const float4 sv = loopy_ld_act(reinterpret_cast<const float4*>(pf_p<const float>(g.states[s]) + tok_off) + i);
#pragma unroll
                for (uint32_t gc = 0u; gc < MAX_GC; ++gc) {
                    if (gc < g.n_cols && g.query[gc] != 0u) {
                        const float ps = s_p[gc * (INK2PF_MAX_STATES + 1u) + s];
                        ox[gc] = fmaf(ps, sv.x, ox[gc]);
                        oy[gc] = fmaf(ps, sv.y, oy[gc]);
                        oz[gc] = fmaf(ps, sv.z, oz[gc]);
                        ow[gc] = fmaf(ps, sv.w, ow[gc]);
                    }
                }
            }
        }
#pragma unroll
        for (uint32_t gc = 0u; gc < MAX_GC; ++gc) {
            if (gc < g.n_cols && g.query[gc] != 0u) {
                reinterpret_cast<float4*>(pf_p<float>(g.out[gc]) + tok_off)[i] = make_float4(ox[gc], oy[gc], oz[gc], ow[gc]);
            }
        }
    }
}

extern "C" int32_t loopy_cuda_ink2pf_mix(uint64_t stream, const Ink2PfMixArgs* args) {
    const Ink2PfMixArgs a = *args;
    if (a.n_tok == 0u || a.n_col == 0u || a.n_col > INK2PF_MAX_COLS) return PF_BAD;
    for (uint32_t c = 0u; c < a.n_col; ++c) {
        if (a.col[c].n_states > INK2PF_MAX_STATES) return PF_BAD;
    }
    if ((a.d & 3u) == 0u && static_cast<size_t>(a.d) * sizeof(float) <= 40u * 1024u) {
        Ink2PfMixGroupedArgs ga = {};
        ga.n_tok = a.n_tok;
        ga.d = a.d;
        uint32_t max_gc = 1u;
        for (uint32_t c = 0u; c < a.n_col; ++c) {
            const Ink2PfMixCol& col = a.col[c];
            int found = -1;
            for (uint32_t gi = 0u; gi < ga.n_grp; ++gi) {
                Ink2PfMixGroup& g = ga.grp[gi];
                if (g.n_cols >= 4u || g.cur != col.cur || g.n_states != col.n_states) continue;
                if (g.push != 0u && col.push != 0u) continue;
                bool same_st = true;
                for (uint32_t s = 0u; s < g.n_states; ++s) {
                    if (g.states[s] != col.states[s]) {
                        same_st = false;
                        break;
                    }
                }
                if (same_st) {
                    found = static_cast<int>(gi);
                    break;
                }
            }
            if (found >= 0) {
                Ink2PfMixGroup& g = ga.grp[found];
                if (col.push != 0u) g.push = col.push;
                g.query[g.n_cols] = col.query;
                g.out[g.n_cols] = col.out;
                ++g.n_cols;
                if (g.n_cols > max_gc) max_gc = g.n_cols;
            } else {
                Ink2PfMixGroup& g = ga.grp[ga.n_grp++];
                g.cur = col.cur;
                g.push = col.push;
                g.n_states = col.n_states;
                for (uint32_t s = 0u; s < col.n_states; ++s) g.states[s] = col.states[s];
                g.query[0] = col.query;
                g.out[0] = col.out;
                g.n_cols = 1u;
            }
        }
        const uint32_t cap_gc = max_gc == 1u ? 1u : 4u;
        const size_t smem = (static_cast<size_t>(a.d) + cap_gc * (INK2PF_MAX_STATES + 1u) * 9u) * sizeof(float);
        if (smem <= 48u * 1024u) {
            const bool use_pdl = pf_pdl_for(a.n_tok);
            if (cap_gc == 1u) {
                return pf_launch_pdl(use_pdl, pf_mix_grouped_kernel<1u>, dim3(ga.n_grp, a.n_tok), dim3(256), smem, stream, ga);
            }
            return pf_launch_pdl(use_pdl, pf_mix_grouped_kernel<4u>, dim3(ga.n_grp, a.n_tok), dim3(256), smem, stream, ga);
        }
    }
    const size_t smem = ((a.d & 3u) == 0u && static_cast<size_t>(a.d) * sizeof(float) <= 40u * 1024u)
        ? (static_cast<size_t>(a.d) + 8u * (INK2PF_MAX_STATES + 1u)) * sizeof(float)
        : 8u * sizeof(float);
    return pf_launch_pdl(pf_pdl_for(a.n_tok), pf_mix_kernel, dim3(a.n_col, a.n_tok), dim3(256), smem, stream, a);
}

static inline bool pf_prep_smem_for(const Ink2PfPrepArgs& a, size_t& smem) {
    if (a.n_tok == 0u || a.d == 0u || (a.d % 32u) != 0u || a.flags == 0u) return false;
    if (a.x2 != 0u && (a.gamma != 0u || a.norm == 0u)) return false;
    if ((a.flags & INK2PF_PREP_FP4) != 0u && a.a_fp4.kind != INK2PF_ACT_FP4 && a.a_fp4.kind != INK2PF_ACT_FP4X2) return false;
    if ((a.flags & INK2PF_PREP_INT16) != 0u && a.a_int.kind != INK2PF_ACT_INT16) return false;
    if ((a.flags & INK2PF_PREP_INT8) != 0u && a.a_int.kind != INK2PF_ACT_INT8) return false;
    const size_t w = static_cast<size_t>(a.d) * (a.x2 != 0u ? 2u : 1u);
    smem = (w + 8u) * sizeof(float);
    return smem <= 48u * 1024u;
}

extern "C" int32_t loopy_cuda_ink2pf_prep(uint64_t stream, const Ink2PfPrepArgs* args) {
    const Ink2PfPrepArgs a = *args;
    size_t smem = 0u;
    if (!pf_prep_smem_for(a, smem)) return PF_BAD;
    return pf_launch_pdl(pf_pdl_for(a.n_tok), pf_prep_kernel, dim3(a.n_tok), dim3(256), smem, stream, a);
}

extern "C" int32_t loopy_cuda_ink2pf_prep_multi(uint64_t stream, const Ink2PfPrepMultiArgs* args) {
    if (args == nullptr) return PF_BAD;
    const Ink2PfPrepMultiArgs m = *args;
    if (m.n_items == 0u || m.n_items > 3u) return PF_BAD;
    uint32_t max_ntok = 0u;
    size_t max_smem = 0u;
    for (uint32_t i = 0u; i < m.n_items; ++i) {
        size_t sm = 0u;
        if (!pf_prep_smem_for(m.item[i], sm)) return PF_BAD;
        if (m.item[i].n_tok > max_ntok) max_ntok = m.item[i].n_tok;
        if (sm > max_smem) max_smem = sm;
    }
    return pf_launch_pdl(
        pf_pdl_for(max_ntok), pf_prep_multi_kernel, dim3(max_ntok, m.n_items), dim3(256), max_smem, stream, m
    );
}

extern "C" int32_t loopy_cuda_ink2pf_quantize(uint64_t stream, uint64_t x, uint32_t n, uint32_t k, const Ink2PfAct* act) {
    if (n == 0u || k == 0u || (k % 32u) != 0u) return PF_BAD;
    if (act->kind != INK2PF_ACT_INT16 && act->kind != INK2PF_ACT_INT8) return PF_BAD;
    const size_t n_vec4 = static_cast<size_t>(n) * k / 4u;
    const bool use_pdl = pf_pdl_for(n);
    if (act->kind == INK2PF_ACT_INT8) {
        return pf_launch_pdl(
            use_pdl,
            pf_quantize_kernel<true>, dim3(pf_blocks(n_vec4, 256u)), dim3(256), 0u, stream,
            pf_p<const float>(x), n_vec4, pf_p<uint32_t>(act->q), nullptr, pf_p<float>(act->scale)
        );
    }
    return pf_launch_pdl(
        use_pdl,
        pf_quantize_kernel<false>, dim3(pf_blocks(n_vec4, 256u)), dim3(256), 0u, stream,
        pf_p<const float>(x), n_vec4, pf_p<uint32_t>(act->q), pf_p<uint32_t>(act->q2), pf_p<float>(act->scale)
    );
}

// Writes 1 when this kernel was built with the sm_120a features (block-scaled FP4 MMA).
__global__ void pf_fp4_probe_kernel(int32_t* out) {
#if PF_HAS_FP4_MMA
    *out = 1;
#else
    *out = 0;
#endif
}

static int32_t pf_fp4_state = -1;

extern "C" int32_t loopy_cuda_ink2pf_fp4_available(void) {
    if (pf_fp4_state < 0) {
        int32_t* d = nullptr;
        int32_t h = 0;
        if (cudaMalloc(&d, sizeof(int32_t)) == cudaSuccess) {
            pf_fp4_probe_kernel<<<1, 1>>>(d);
            if (cudaMemcpy(&h, d, sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) h = 0;
            cudaFree(d);
        }
        cudaGetLastError();
        pf_fp4_state = h == 1 ? 1 : 0;
    }
    return pf_fp4_state;
}

extern "C" int32_t loopy_cuda_ink2pf_mem_info(uint64_t* free_bytes, uint64_t* total_bytes) {
    size_t f = 0u;
    size_t t = 0u;
    const cudaError_t e = cudaMemGetInfo(&f, &t);
    *free_bytes = f;
    *total_bytes = t;
    return static_cast<int32_t>(e);
}

extern "C" int32_t loopy_cuda_ink2pf_gemm_supported(uint32_t fmt, uint32_t n_cols, uint32_t is_moe) {
    if (n_cols == 0u) return 0;
    if (fmt == INK2PF_FMT_Q8_0 || fmt == INK2PF_FMT_NVFP4) return (n_cols % 64u) == 0u ? 1 : 0;
    if (fmt == INK2PF_FMT_BF16) return (n_cols % 32u) == 0u ? 1 : 0;
    if (fmt == INK2PF_FMT_F32) return (is_moe == 0u && (n_cols % 32u) == 0u) ? 1 : 0;
    return 0;
}

extern "C" uint32_t loopy_cuda_ink2pf_plan_slots_ex(uint32_t n_pairs, uint32_t n_exp, uint32_t bn_uniform, uint32_t* cap4) {
    if (bn_uniform != 0u) {
        const uint32_t total = pf_plan_uniform_cap(n_pairs, n_exp, bn_uniform);
        if (cap4 != nullptr) {
            cap4[0] = total;
            cap4[1] = 0u;
            cap4[2] = 0u;
            cap4[3] = 0u;
        }
        return total;
    }
    uint32_t cap[INK2PF_N_CLASSES];
    pf_plan_caps(n_pairs, n_exp, cap);
    uint32_t total = 0u;
    for (uint32_t c = 0u; c < INK2PF_N_CLASSES; ++c) {
        if (cap4 != nullptr) cap4[c] = cap[c];
        total += cap[c];
    }
    return total;
}

extern "C" uint32_t loopy_cuda_ink2pf_plan_slots(uint32_t n_pairs, uint32_t n_exp, uint32_t* cap4) {
    return loopy_cuda_ink2pf_plan_slots_ex(n_pairs, n_exp, 0u, cap4);
}

static int pf_mm_mode(uint32_t fmt, uint32_t kind) {
    if (fmt == INK2PF_FMT_Q8_0) {
        if (kind == INK2PF_ACT_INT16) return pfx::M_Q8;
        if (kind == INK2PF_ACT_INT8) return pfx::M_Q8I8;
        return -1;
    }
    if (fmt == INK2PF_FMT_NVFP4) {
        if (kind == INK2PF_ACT_INT16) return pfx::M_F4I;
        if (kind == INK2PF_ACT_FP4) return pfx::M_F4F;
        if (kind == INK2PF_ACT_FP4X2) return pfx::M_F4F2;
    }
    return -1;
}

template <uint32_t BN, int MODE, int EPI, bool PERSIST>
static int32_t pf_mm_ensure_attr(int* max_blocks_out = nullptr) {
    constexpr size_t smem = pfx::smem_bytes<BN, MODE, EPI>();
    static bool attr_done = false;
    static int max_blocks = 0;
    const int32_t ae = pf_set_smem_attr(reinterpret_cast<const void*>(pfx::mm_kernel<BN, MODE, EPI, PERSIST>), smem, attr_done);
    if (ae != 0) return ae;
    if (max_blocks_out != nullptr) {
        if (max_blocks == 0) {
            int mb = 1;
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb, pfx::mm_kernel<BN, MODE, EPI, PERSIST>, static_cast<int>(pfx::threads_for<BN>()), smem);
            max_blocks = mb > 0 ? mb : 1;
        }
        *max_blocks_out = max_blocks;
    }
    return 0;
}

// Opt-in shared memory is set once per instance, before its first launch.
template <uint32_t BN, int MODE, int EPI, bool PERSIST = false>
static int32_t pf_mm_go(bool use_pdl, dim3 grid, uint64_t stream, const Ink2PfMmArgs& a) {
    constexpr size_t smem = pfx::smem_bytes<BN, MODE, EPI>();
    const int32_t ae = pf_mm_ensure_attr<BN, MODE, EPI, PERSIST>();
    if (ae != 0) return ae;
    return pf_launch_pdl(use_pdl, pfx::mm_kernel<BN, MODE, EPI, PERSIST>, grid, dim3(pfx::threads_for<BN>()), smem, stream, a);
}

template <uint32_t BN, int EPI, bool PERSIST>
static int32_t pf_mm_k128_ensure_attr(int* max_blocks_out = nullptr) {
    constexpr size_t smem = pfx::smem_bytes_f4_k128<BN, EPI>();
    static bool attr_done = false;
    static int max_blocks = 0;
    const int32_t ae = pf_set_smem_attr(reinterpret_cast<const void*>(pfx::mm_kernel_f4f_k128<BN, EPI, PERSIST>), smem, attr_done);
    if (ae != 0) return ae;
    if (max_blocks_out != nullptr) {
        if (max_blocks == 0) {
            int mb = 1;
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb, pfx::mm_kernel_f4f_k128<BN, EPI, PERSIST>, static_cast<int>(pfx::threads_for<BN>()), smem);
            max_blocks = mb > 0 ? mb : 1;
        }
        *max_blocks_out = max_blocks;
    }
    return 0;
}

template <uint32_t BN, int EPI, bool PERSIST = false>
static int32_t pf_mm_k128_go(bool use_pdl, dim3 grid, uint64_t stream, const Ink2PfMmArgs& a) {
    constexpr size_t smem = pfx::smem_bytes_f4_k128<BN, EPI>();
    const int32_t ae = pf_mm_k128_ensure_attr<BN, EPI, PERSIST>();
    if (ae != 0) return ae;
    return pf_launch_pdl(use_pdl, pfx::mm_kernel_f4f_k128<BN, EPI, PERSIST>, grid, dim3(pfx::threads_for<BN>()), smem, stream, a);
}

template <uint32_t BN, int EPI, bool PERSIST, bool SPLIT_X>
static int32_t pf_mm_bf16_ensure_attr(int* max_blocks_out = nullptr) {
    constexpr size_t smem = pfx::smem_bytes_bf16<BN, EPI, SPLIT_X>();
    static bool attr_done = false;
    static int max_blocks = 0;
    const int32_t ae = pf_set_smem_attr(reinterpret_cast<const void*>(pfx::mm_kernel_bf16<BN, EPI, PERSIST, SPLIT_X>), smem, attr_done);
    if (ae != 0) return ae;
    if (max_blocks_out != nullptr) {
        if (max_blocks == 0) {
            int mb = 1;
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb, pfx::mm_kernel_bf16<BN, EPI, PERSIST, SPLIT_X>, static_cast<int>(pfx::threads_for<BN>()), smem);
            max_blocks = mb > 0 ? mb : 1;
        }
        *max_blocks_out = max_blocks;
    }
    return 0;
}

template <uint32_t BN, int EPI, bool PERSIST = false, bool SPLIT_X = true>
static int32_t pf_mm_bf16_go(bool use_pdl, dim3 grid, uint64_t stream, const Ink2PfMmArgs& a) {
    constexpr size_t smem = pfx::smem_bytes_bf16<BN, EPI, SPLIT_X>();
    const int32_t ae = pf_mm_bf16_ensure_attr<BN, EPI, PERSIST, SPLIT_X>();
    if (ae != 0) return ae;
    return pf_launch_pdl(use_pdl, pfx::mm_kernel_bf16<BN, EPI, PERSIST, SPLIT_X>, grid, dim3(pfx::threads_for<BN>()), smem, stream, a);
}

template <uint32_t BN, int EPI, bool SPLIT_X>
static int32_t pf_mm_bf16_persist_go(bool use_pdl, uint32_t max_tasks, uint32_t sm_count, uint64_t stream, const Ink2PfMmArgs& a) {
    int mb = 1;
    const int32_t ae = pf_mm_bf16_ensure_attr<BN, EPI, true, SPLIT_X>(&mb);
    if (ae != 0) return ae;
    const uint32_t sms = sm_count > 0u ? sm_count : 170u;
    const uint32_t cap = sms * static_cast<uint32_t>(mb);
    const uint32_t ncta = max_tasks < cap ? max_tasks : cap;
    const dim3 grid(ncta > 0u ? ncta : 1u, 1u, 1u);
    return pf_mm_bf16_go<BN, EPI, true, SPLIT_X>(use_pdl, grid, stream, a);
}

template <int EPI, bool SPLIT_X>
static int32_t pf_mm_bf16_bn_go(bool use_pdl, uint32_t bn, dim3 grid, uint64_t stream, const Ink2PfMmArgs& a) {
    switch (bn) {
    case 16u: return pf_mm_bf16_go<16u, EPI, false, SPLIT_X>(use_pdl, grid, stream, a);
    case 32u: return pf_mm_bf16_go<32u, EPI, false, SPLIT_X>(use_pdl, grid, stream, a);
    case 64u: return pf_mm_bf16_go<64u, EPI, false, SPLIT_X>(use_pdl, grid, stream, a);
    case 128u: return pf_mm_bf16_go<128u, EPI, false, SPLIT_X>(use_pdl, grid, stream, a);
    default: return PF_BAD;
    }
}

template <int EPI>
static int32_t pf_mm_bf16_dispatch_persist(bool use_pdl, bool split_x, uint32_t bn, uint32_t max_tasks, uint32_t sm_count, uint64_t stream, const Ink2PfMmArgs& a) {
    if (split_x) {
        if (bn == 128u) return pf_mm_bf16_persist_go<128u, EPI, true>(use_pdl, max_tasks, sm_count, stream, a);
        if (bn == 64u) return pf_mm_bf16_persist_go<64u, EPI, true>(use_pdl, max_tasks, sm_count, stream, a);
        if (bn == 16u) return pf_mm_bf16_persist_go<16u, EPI, true>(use_pdl, max_tasks, sm_count, stream, a);
        return pf_mm_bf16_persist_go<32u, EPI, true>(use_pdl, max_tasks, sm_count, stream, a);
    }
    if (bn == 128u) return pf_mm_bf16_persist_go<128u, EPI, false>(use_pdl, max_tasks, sm_count, stream, a);
    if (bn == 64u) return pf_mm_bf16_persist_go<64u, EPI, false>(use_pdl, max_tasks, sm_count, stream, a);
    if (bn == 16u) return pf_mm_bf16_persist_go<16u, EPI, false>(use_pdl, max_tasks, sm_count, stream, a);
    return pf_mm_bf16_persist_go<32u, EPI, false>(use_pdl, max_tasks, sm_count, stream, a);
}

template <int EPI>
static int32_t pf_mm_bf16_dispatch_bn(bool use_pdl, bool split_x, uint32_t bn, dim3 grid, uint64_t stream, const Ink2PfMmArgs& a) {
    return split_x ? pf_mm_bf16_bn_go<EPI, true>(use_pdl, bn, grid, stream, a)
                   : pf_mm_bf16_bn_go<EPI, false>(use_pdl, bn, grid, stream, a);
}

template <uint32_t BN, int EPI>
static int32_t pf_mm_k128_persist_go(bool use_pdl, uint32_t max_tasks, uint32_t sm_count, uint64_t stream, const Ink2PfMmArgs& a) {
    int mb = 1;
    const int32_t ae = pf_mm_k128_ensure_attr<BN, EPI, true>(&mb);
    if (ae != 0) return ae;
    const uint32_t sms = sm_count > 0u ? sm_count : 170u;
    const uint32_t cap = sms * static_cast<uint32_t>(mb);
    const uint32_t ncta = max_tasks < cap ? max_tasks : cap;
    const dim3 grid(ncta > 0u ? ncta : 1u, 1u, 1u);
    return pf_mm_k128_go<BN, EPI, true>(use_pdl, grid, stream, a);
}

template <int EPI>
static int32_t pf_mm_k128_bn_go(bool use_pdl, uint32_t bn, dim3 grid, uint64_t stream, const Ink2PfMmArgs& a) {
    switch (bn) {
    case 16u: return pf_mm_k128_go<16u, EPI>(use_pdl, grid, stream, a);
    case 32u: return pf_mm_k128_go<32u, EPI>(use_pdl, grid, stream, a);
    case 64u: return pf_mm_k128_go<64u, EPI>(use_pdl, grid, stream, a);
    case 128u: return pf_mm_k128_go<128u, EPI>(use_pdl, grid, stream, a);
    default: return PF_BAD;
    }
}

template <uint32_t BN, int EPI>
static int32_t pf_mm_persist_mode_go(bool use_pdl, int mode, uint32_t max_tasks, uint32_t sm_count, uint64_t stream, const Ink2PfMmArgs& a) {
    int mb = 1;
    int32_t ae = 0;
    switch (mode) {
    case pfx::M_Q8: ae = pf_mm_ensure_attr<BN, pfx::M_Q8, EPI, true>(&mb); break;
    case pfx::M_Q8I8: ae = pf_mm_ensure_attr<BN, pfx::M_Q8I8, EPI, true>(&mb); break;
    case pfx::M_F4I: ae = pf_mm_ensure_attr<BN, pfx::M_F4I, EPI, true>(&mb); break;
    case pfx::M_F4F: ae = pf_mm_ensure_attr<BN, pfx::M_F4F, EPI, true>(&mb); break;
    case pfx::M_F4F2: ae = pf_mm_ensure_attr<BN, pfx::M_F4F2, EPI, true>(&mb); break;
    default: return PF_BAD;
    }
    if (ae != 0) return ae;
    const uint32_t sms = sm_count > 0u ? sm_count : 170u;
    const uint32_t cap = sms * static_cast<uint32_t>(mb);
    const uint32_t ncta = max_tasks < cap ? max_tasks : cap;
    const dim3 grid(ncta > 0u ? ncta : 1u, 1u, 1u);
    switch (mode) {
    case pfx::M_Q8: return pf_mm_go<BN, pfx::M_Q8, EPI, true>(use_pdl, grid, stream, a);
    case pfx::M_Q8I8: return pf_mm_go<BN, pfx::M_Q8I8, EPI, true>(use_pdl, grid, stream, a);
    case pfx::M_F4I: return pf_mm_go<BN, pfx::M_F4I, EPI, true>(use_pdl, grid, stream, a);
    case pfx::M_F4F: return pf_mm_go<BN, pfx::M_F4F, EPI, true>(use_pdl, grid, stream, a);
    case pfx::M_F4F2: return pf_mm_go<BN, pfx::M_F4F2, EPI, true>(use_pdl, grid, stream, a);
    default: return PF_BAD;
    }
}

template <uint32_t BN, int EPI>
static int32_t pf_mm_mode_go(bool use_pdl, int mode, dim3 grid, uint64_t stream, const Ink2PfMmArgs& a) {
    switch (mode) {
    case pfx::M_Q8: return pf_mm_go<BN, pfx::M_Q8, EPI>(use_pdl, grid, stream, a);
    case pfx::M_Q8I8: return pf_mm_go<BN, pfx::M_Q8I8, EPI>(use_pdl, grid, stream, a);
    case pfx::M_F4I: return pf_mm_go<BN, pfx::M_F4I, EPI>(use_pdl, grid, stream, a);
    case pfx::M_F4F: return pf_mm_go<BN, pfx::M_F4F, EPI>(use_pdl, grid, stream, a);
    case pfx::M_F4F2: return pf_mm_go<BN, pfx::M_F4F2, EPI>(use_pdl, grid, stream, a);
    default: return PF_BAD;
    }
}

template <int EPI>
static int32_t pf_mm_bn_go(bool use_pdl, uint32_t bn, int mode, dim3 grid, uint64_t stream, const Ink2PfMmArgs& a) {
    switch (bn) {
    case 16u: return pf_mm_mode_go<16u, EPI>(use_pdl, mode, grid, stream, a);
    case 32u: return pf_mm_mode_go<32u, EPI>(use_pdl, mode, grid, stream, a);
    case 64u: return pf_mm_mode_go<64u, EPI>(use_pdl, mode, grid, stream, a);
    case 128u: return pf_mm_mode_go<128u, EPI>(use_pdl, mode, grid, stream, a);
    default: return PF_BAD;
    }
}

// Dense: BN by token count, split-K when the grid would leave SMs idle. MoE: either one
// persistent launch (when INK2PF_MM_PERSIST is set) or one launch per tile class.
extern "C" int32_t loopy_cuda_ink2pf_mm(uint64_t stream, const Ink2PfMmArgs* args) {
    const Ink2PfMmArgs a = *args;
    const bool moe = a.plan != 0u;
    const bool situ = a.epi == INK2PF_EPI_SITU;
    const bool argmax = a.epi == INK2PF_EPI_ARGMAX;
    if (a.n_tok == 0u || a.epi > INK2PF_EPI_ARGMAX) return PF_BAD;
    if (moe ? (a.n_seg != 1u || argmax)
            : (a.n_seg == 0u || a.n_seg > INK2PF_MAX_SEGS || situ || (argmax && (a.n_seg != 1u || a.act_out.q == 0u)))) {
        return PF_BAD;
    }
    const Ink2PfMat w0 = a.seg[0].w;
    const bool is_bf16 = w0.fmt == INK2PF_FMT_BF16;
    const bool bf_split_x = is_bf16 && a.act.kind == INK2PF_ACT_BF16_SPLIT;
    int mode = -1;
    if (is_bf16) {
        if (a.act.q == 0u) return PF_BAD;
        if (a.act.kind != INK2PF_ACT_BF16 && !(a.act.kind == INK2PF_ACT_BF16_SPLIT && a.act.q2 != 0u)) return PF_BAD;
        if (w0.n_cols == 0u || (w0.n_cols % pfx::BK_BF16) != 0u) return PF_BAD;
    } else {
        mode = pf_mm_mode(w0.fmt, a.act.kind);
        if (mode < 0 || w0.n_cols == 0u || (w0.n_cols % pfx::BK) != 0u) return PF_BAD;
        if ((mode == pfx::M_F4F || mode == pfx::M_F4F2) && loopy_cuda_ink2pf_fp4_available() != 1) {
            return static_cast<int32_t>(cudaErrorNotSupported);
        }
    }
    uint32_t r_tot = 0u;
    uint32_t blocks = 0u;
    bool k128_ok = !is_bf16 && pf_k128_enabled() && mode == pfx::M_F4F && (w0.n_cols % pfx::BK128) == 0u && ((a.act.scale & 7u) == 0u);
    for (uint32_t s = 0u; s < a.n_seg; ++s) {
        const Ink2PfMat& w = a.seg[s].w;
        if (w.fmt != w0.fmt || w.n_cols != w0.n_cols || w.n_rows == 0u) return PF_BAD;
        if (!situ && a.seg[s].ldo == 0u) return PF_BAD;
        if ((w.scales & 7u) != 0u) k128_ok = false;
        r_tot += w.n_rows;
        blocks += (w.n_rows + pfx::BM - 1u) / pfx::BM;
    }
    if (situ) {
        const Ink2PfAct& o = a.act_out;
        if (o.kind > INK2PF_ACT_BF16_SPLIT || a.situ_beta == 0.0f) return PF_BAD;
        if (o.q == 0u) return PF_BAD;
        if (o.kind == INK2PF_ACT_BF16_SPLIT && o.q2 == 0u) return PF_BAD;
        if ((o.kind == INK2PF_ACT_FP4 || o.kind == INK2PF_ACT_FP4X2) && !(o.gconst > 0.0f)) return PF_BAD;
    }
    const bool use_pdl = moe ? (a.n_tok <= 256u ? pf_batch_pdl_enabled() : pf_pdl_enabled()) : pf_pdl_for(a.n_tok);
    if (moe) {
        if (a.rows_per_expert == 0u || (w0.n_rows % a.rows_per_expert) != 0u) return PF_BAD;
        if (situ && (a.rows_per_expert % (2u * INK2PF_SITU_ROWS)) != 0u) return PF_BAD;
        const uint32_t n_exp = w0.n_rows / a.rows_per_expert;
        const uint32_t rblocks = situ ? (a.rows_per_expert / 2u) / INK2PF_SITU_ROWS
                                      : (a.rows_per_expert + pfx::BM - 1u) / pfx::BM;
        if ((a.fp4_flags & INK2PF_MM_PERSIST) != 0u) {
            const uint32_t bn = (a.fp4_flags & INK2PF_MM_BN128) != 0u
                ? 128u
                : ((a.fp4_flags & INK2PF_MM_BN64) != 0u
                    ? 64u
                    : ((a.fp4_flags & INK2PF_MM_BN16) != 0u ? 16u : 32u));
            const uint32_t max_tiles = pf_plan_uniform_cap(a.n_tok, n_exp, bn);
            const uint32_t max_tasks = max_tiles * rblocks;
            if (is_bf16) {
                return situ
                    ? pf_mm_bf16_dispatch_persist<static_cast<int>(INK2PF_EPI_SITU)>(use_pdl, bf_split_x, bn, max_tasks, a.sm_count, stream, a)
                    : pf_mm_bf16_dispatch_persist<static_cast<int>(INK2PF_EPI_STORE)>(use_pdl, bf_split_x, bn, max_tasks, a.sm_count, stream, a);
            }
            if (k128_ok) {
                if (bn == 128u) {
                    return situ
                        ? pf_mm_k128_persist_go<128u, static_cast<int>(INK2PF_EPI_SITU)>(use_pdl, max_tasks, a.sm_count, stream, a)
                        : pf_mm_k128_persist_go<128u, static_cast<int>(INK2PF_EPI_STORE)>(use_pdl, max_tasks, a.sm_count, stream, a);
                }
                if (bn == 64u) {
                    return situ
                        ? pf_mm_k128_persist_go<64u, static_cast<int>(INK2PF_EPI_SITU)>(use_pdl, max_tasks, a.sm_count, stream, a)
                        : pf_mm_k128_persist_go<64u, static_cast<int>(INK2PF_EPI_STORE)>(use_pdl, max_tasks, a.sm_count, stream, a);
                }
                if (bn == 16u) {
                    return situ
                        ? pf_mm_k128_persist_go<16u, static_cast<int>(INK2PF_EPI_SITU)>(use_pdl, max_tasks, a.sm_count, stream, a)
                        : pf_mm_k128_persist_go<16u, static_cast<int>(INK2PF_EPI_STORE)>(use_pdl, max_tasks, a.sm_count, stream, a);
                }
                return situ
                    ? pf_mm_k128_persist_go<32u, static_cast<int>(INK2PF_EPI_SITU)>(use_pdl, max_tasks, a.sm_count, stream, a)
                    : pf_mm_k128_persist_go<32u, static_cast<int>(INK2PF_EPI_STORE)>(use_pdl, max_tasks, a.sm_count, stream, a);
            }
            if (bn == 128u) {
                return situ
                    ? pf_mm_persist_mode_go<128u, static_cast<int>(INK2PF_EPI_SITU)>(use_pdl, mode, max_tasks, a.sm_count, stream, a)
                    : pf_mm_persist_mode_go<128u, static_cast<int>(INK2PF_EPI_STORE)>(use_pdl, mode, max_tasks, a.sm_count, stream, a);
            }
            if (bn == 64u) {
                return situ
                    ? pf_mm_persist_mode_go<64u, static_cast<int>(INK2PF_EPI_SITU)>(use_pdl, mode, max_tasks, a.sm_count, stream, a)
                    : pf_mm_persist_mode_go<64u, static_cast<int>(INK2PF_EPI_STORE)>(use_pdl, mode, max_tasks, a.sm_count, stream, a);
            }
            if (bn == 16u) {
                return situ
                    ? pf_mm_persist_mode_go<16u, static_cast<int>(INK2PF_EPI_SITU)>(use_pdl, mode, max_tasks, a.sm_count, stream, a)
                    : pf_mm_persist_mode_go<16u, static_cast<int>(INK2PF_EPI_STORE)>(use_pdl, mode, max_tasks, a.sm_count, stream, a);
            }
            return situ
                ? pf_mm_persist_mode_go<32u, static_cast<int>(INK2PF_EPI_SITU)>(use_pdl, mode, max_tasks, a.sm_count, stream, a)
                : pf_mm_persist_mode_go<32u, static_cast<int>(INK2PF_EPI_STORE)>(use_pdl, mode, max_tasks, a.sm_count, stream, a);
        }
        uint32_t cap[INK2PF_N_CLASSES];
        pf_plan_caps(a.n_tok, n_exp, cap);
        for (uint32_t c = 0u; c < INK2PF_N_CLASSES; ++c) {
            if (cap[c] == 0u) continue;
            const dim3 grid(rblocks, cap[c]);
            const int32_t e = is_bf16
                ? (situ ? pf_mm_bf16_dispatch_bn<static_cast<int>(INK2PF_EPI_SITU)>(use_pdl, bf_split_x, 16u << c, grid, stream, a)
                        : pf_mm_bf16_dispatch_bn<static_cast<int>(INK2PF_EPI_STORE)>(use_pdl, bf_split_x, 16u << c, grid, stream, a))
                : (k128_ok
                    ? (situ ? pf_mm_k128_bn_go<static_cast<int>(INK2PF_EPI_SITU)>(use_pdl, 16u << c, grid, stream, a)
                            : pf_mm_k128_bn_go<static_cast<int>(INK2PF_EPI_STORE)>(use_pdl, 16u << c, grid, stream, a))
                    : (situ ? pf_mm_bn_go<static_cast<int>(INK2PF_EPI_SITU)>(use_pdl, 16u << c, mode, grid, stream, a)
                            : pf_mm_bn_go<static_cast<int>(INK2PF_EPI_STORE)>(use_pdl, 16u << c, mode, grid, stream, a)));
            if (e != 0) return e;
        }
        return 0;
    }
    const uint32_t bn = a.n_tok <= 16u ? 16u : a.n_tok <= 32u ? 32u : a.n_tok <= 64u ? 64u : 128u;
    const uint32_t cols = (a.n_tok + bn - 1u) / bn;
    if (argmax) {
        if (is_bf16) {
            return pf_mm_bf16_dispatch_bn<static_cast<int>(INK2PF_EPI_ARGMAX)>(use_pdl, bf_split_x, bn, dim3(blocks, cols, 1u), stream, a);
        }
        return k128_ok
            ? pf_mm_k128_bn_go<static_cast<int>(INK2PF_EPI_ARGMAX)>(use_pdl, bn, dim3(blocks, cols, 1u), stream, a)
            : pf_mm_bn_go<static_cast<int>(INK2PF_EPI_ARGMAX)>(use_pdl, bn, mode, dim3(blocks, cols, 1u), stream, a);
    }
    uint32_t splits = 1u;
    if (a.part != 0u && a.part_cap > 0u && a.sm_count > 0u) {
        const uint32_t ctas = blocks * cols;
        const uint32_t mult = a.n_tok <= 32u ? pf_batch_splitk_mult() : 1u;
        const uint32_t target = a.sm_count * mult;
        if (ctas < target) {
            uint32_t s = (target + ctas - 1u) / ctas;
            const uint32_t max_splits = a.n_tok <= 32u ? 16u : 8u;
            s = s < max_splits ? s : max_splits;
            const uint32_t k_step = is_bf16 ? pfx::BK_BF16 : (k128_ok ? pfx::BK128 : pfx::BK);
            const uint32_t min_tiles = a.n_tok <= 32u ? 2u : 4u;
            const uint32_t kmax = (w0.n_cols / k_step) / min_tiles;
            s = s < kmax ? s : kmax;
            while (s > 1u && static_cast<uint64_t>(s) * a.n_tok * r_tot > a.part_cap) --s;
            splits = s > 1u ? s : 1u;
        }
    }
    const int32_t e = is_bf16
        ? pf_mm_bf16_dispatch_bn<static_cast<int>(INK2PF_EPI_STORE)>(use_pdl, bf_split_x, bn, dim3(blocks, cols, splits), stream, a)
        : (k128_ok
            ? pf_mm_k128_bn_go<static_cast<int>(INK2PF_EPI_STORE)>(use_pdl, bn, dim3(blocks, cols, splits), stream, a)
            : pf_mm_bn_go<static_cast<int>(INK2PF_EPI_STORE)>(use_pdl, bn, mode, dim3(blocks, cols, splits), stream, a));
    if (e != 0 || splits == 1u) return e;
    const size_t total = static_cast<size_t>(a.n_tok) * r_tot;
    return pf_launch_pdl(use_pdl, pfx::splitk_reduce_kernel, dim3(pf_blocks(total, 256u)), dim3(256), 0u, stream, a, splits, r_tot);
}

template <bool TRANS, bool F32W, uint32_t EPI, bool SPLIT_X, uint32_t BN_T>
static int32_t pf_bg_go(bool use_pdl, dim3 grid, uint64_t stream, const Ink2PfBgemmArgs& a) {
    constexpr size_t smem = sizeof(pfb::Smem<EPI == INK2PF_BEPI_CTRL, F32W, SPLIT_X, BN_T>);
    static bool attr_done = false;
    const int32_t ae = pf_set_smem_attr(reinterpret_cast<const void*>(pfb::bgemm_kernel<TRANS, F32W, EPI, SPLIT_X, BN_T>), smem, attr_done);
    if (ae != 0) return ae;
    return pf_launch_pdl(use_pdl, pfb::bgemm_kernel<TRANS, F32W, EPI, SPLIT_X, BN_T>, grid, dim3(pfb::THREADS), smem, stream, a);
}

template <bool TRANS, bool F32W, bool SPLIT_X, uint32_t BN_T>
static int32_t pf_bg_epi_go(bool use_pdl, uint32_t epi, dim3 grid, uint64_t stream, const Ink2PfBgemmArgs& a) {
    switch (epi) {
    case INK2PF_BEPI_STORE: return pf_bg_go<TRANS, F32W, INK2PF_BEPI_STORE, SPLIT_X, BN_T>(use_pdl, grid, stream, a);
    case INK2PF_BEPI_SPLIT:
        if constexpr (TRANS) {
            return PF_BAD;
        } else {
            return pf_bg_go<TRANS, F32W, INK2PF_BEPI_SPLIT, SPLIT_X, BN_T>(use_pdl, grid, stream, a);
        }
    case INK2PF_BEPI_CTRL: return pf_bg_go<TRANS, F32W, INK2PF_BEPI_CTRL, SPLIT_X, BN_T>(use_pdl, grid, stream, a);
    default: return PF_BAD;
    }
}

template <bool TRANS, bool F32W, bool SPLIT_X>
static int32_t pf_bg_bn_go(bool use_pdl, uint32_t bn, uint32_t epi, dim3 grid, uint64_t stream, const Ink2PfBgemmArgs& a) {
    switch (bn) {
    case 16u: return pf_bg_epi_go<TRANS, F32W, SPLIT_X, 16u>(use_pdl, epi, grid, stream, a);
    case 32u: return pf_bg_epi_go<TRANS, F32W, SPLIT_X, 32u>(use_pdl, epi, grid, stream, a);
    case 64u: return pf_bg_epi_go<TRANS, F32W, SPLIT_X, 64u>(use_pdl, epi, grid, stream, a);
    default: return PF_BAD;
    }
}

extern "C" int32_t loopy_cuda_ink2pf_bgemm(uint64_t stream, const Ink2PfBgemmArgs* args) {
    const Ink2PfBgemmArgs a = *args;
    if (a.m == 0u || a.k == 0u || a.n_tok == 0u || a.epi > INK2PF_BEPI_CTRL) return PF_BAD;
    const uint32_t ldx = a.ldx != 0u ? a.ldx : a.k;
    if (ldx < a.k || (ldx % pfb::BK) != 0u || (a.trans == 0u && (a.k % 8u) != 0u)) return PF_BAD;
    const uint32_t fmt = a.w.fmt;
    if (fmt != INK2PF_FMT_BF16 && fmt != INK2PF_FMT_F32) return PF_BAD;
    const bool trans = a.trans != 0u;
    const uint32_t rows = trans ? a.k : a.m;
    const uint32_t cols = trans ? a.m : a.k;
    if (a.w.n_rows != rows || a.w.n_cols != cols) return PF_BAD;
    if (trans && (a.m % 8u) != 0u) return PF_BAD;
    if (a.epi == INK2PF_BEPI_CTRL) {
        if (a.w2.fmt != fmt || a.w2.n_rows != rows || a.w2.n_cols != cols || a.cur == 0u || a.msg == 0u) return PF_BAD;
    }
    if ((a.epi == INK2PF_BEPI_STORE || a.epi == INK2PF_BEPI_SPLIT) && a.ldo < a.m) return PF_BAD;
    const uint32_t bn = a.n_tok <= 16u ? 16u : (a.n_tok <= 32u ? 32u : 64u);
    const uint32_t gx = (a.m + pfb::BM - 1u) / pfb::BM;
    const uint32_t gy = (a.n_tok + bn - 1u) / bn;
    uint32_t splits = 1u;
    if (a.epi != INK2PF_BEPI_CTRL && a.part != 0u && a.part_cap > 0u && a.sm_count > 0u && gx * gy < a.sm_count) {
        uint32_t s = (a.sm_count + gx * gy - 1u) / (gx * gy);
        s = s < 8u ? s : 8u;
        const uint32_t kmax = ((a.k + pfb::BK - 1u) / pfb::BK) / 4u;
        s = s < kmax ? s : kmax;
        while (s > 1u && static_cast<uint64_t>(s) * a.n_tok * a.m > a.part_cap) --s;
        splits = s > 1u ? s : 1u;
    }
    const dim3 grid(gx, gy, splits);
    const bool f32w = fmt == INK2PF_FMT_F32;
    const bool split_x = a.x_lo != 0u;
    const bool use_pdl = pf_pdl_for(a.n_tok);
    int32_t e;
    if (trans) {
        if (split_x) {
            e = f32w ? pf_bg_bn_go<true, true, true>(use_pdl, bn, a.epi, grid, stream, a) : pf_bg_bn_go<true, false, true>(use_pdl, bn, a.epi, grid, stream, a);
        } else {
            e = f32w ? pf_bg_bn_go<true, true, false>(use_pdl, bn, a.epi, grid, stream, a) : pf_bg_bn_go<true, false, false>(use_pdl, bn, a.epi, grid, stream, a);
        }
    } else {
        if (split_x) {
            e = f32w ? pf_bg_bn_go<false, true, true>(use_pdl, bn, a.epi, grid, stream, a) : pf_bg_bn_go<false, false, true>(use_pdl, bn, a.epi, grid, stream, a);
        } else {
            e = f32w ? pf_bg_bn_go<false, true, false>(use_pdl, bn, a.epi, grid, stream, a) : pf_bg_bn_go<false, false, false>(use_pdl, bn, a.epi, grid, stream, a);
        }
    }
    if (e != 0 || splits == 1u) return e;
    const size_t total = static_cast<size_t>(a.n_tok) * a.m;
    return pf_launch_pdl(use_pdl, pfb::bgemm_reduce_kernel, dim3(pf_blocks(total, 256u)), dim3(256), 0u, stream, a, splits);
}

template <bool F32W, bool SPLIT_X, uint32_t BN_T>
static int32_t pf_ctrl_batch_run(bool use_pdl, uint64_t stream, const Ink2PfCtrlBatchArgs& b, uint32_t gx_d, uint32_t gy, uint32_t splits) {
    constexpr size_t smem_down = sizeof(pfb::Smem<false, F32W, SPLIT_X, BN_T>);
    constexpr size_t smem_apply = sizeof(pfb::Smem<true, F32W, SPLIT_X, BN_T>);
    static bool attr_down = false;
    static bool attr_apply = false;
    int32_t e = pf_set_smem_attr(reinterpret_cast<const void*>(pfb::bgemm_batch_down_kernel<F32W, SPLIT_X, BN_T>), smem_down, attr_down);
    if (e != 0) return e;
    e = pf_set_smem_attr(reinterpret_cast<const void*>(pfb::bgemm_batch_apply_kernel<F32W, SPLIT_X, BN_T>), smem_apply, attr_apply);
    if (e != 0) return e;
    e = pf_launch_pdl(
        use_pdl,
        pfb::bgemm_batch_down_kernel<F32W, SPLIT_X, BN_T>,
        dim3(gx_d, gy, splits * b.n_ctrl),
        dim3(pfb::THREADS),
        smem_down,
        stream,
        b,
        splits
    );
    if (e != 0) return e;
    if (splits > 1u) {
        const size_t total = static_cast<size_t>(b.n_tok) * b.m_rank;
        e = pf_launch_pdl(
            use_pdl,
            pfb::bgemm_batch_down_reduce_kernel,
            dim3(pf_blocks(total, 256u), b.n_ctrl),
            dim3(256),
            0u,
            stream,
            b,
            splits
        );
        if (e != 0) return e;
    }
    const uint32_t gx_a = (b.d + pfb::BM - 1u) / pfb::BM;
    return pf_launch_pdl(
        use_pdl,
        pfb::bgemm_batch_apply_kernel<F32W, SPLIT_X, BN_T>,
        dim3(gx_a, gy, b.n_ctrl),
        dim3(pfb::THREADS),
        smem_apply,
        stream,
        b
    );
}

template <bool F32W, bool SPLIT_X>
static int32_t pf_ctrl_batch_bn_go(bool use_pdl, uint32_t bn, uint64_t stream, const Ink2PfCtrlBatchArgs& b, uint32_t gx_d, uint32_t gy, uint32_t splits) {
    switch (bn) {
    case 16u: return pf_ctrl_batch_run<F32W, SPLIT_X, 16u>(use_pdl, stream, b, gx_d, gy, splits);
    case 32u: return pf_ctrl_batch_run<F32W, SPLIT_X, 32u>(use_pdl, stream, b, gx_d, gy, splits);
    case 64u: return pf_ctrl_batch_run<F32W, SPLIT_X, 64u>(use_pdl, stream, b, gx_d, gy, splits);
    default: return PF_BAD;
    }
}

extern "C" int32_t loopy_cuda_ink2pf_ctrl_batch(uint64_t stream, const Ink2PfCtrlBatchArgs* args) {
    const Ink2PfCtrlBatchArgs b = *args;
    if (b.n_ctrl == 0u || b.n_ctrl > 3u || b.n_tok == 0u || b.d == 0u || b.m_rank == 0u) return PF_BAD;
    if ((b.d % 32u) != 0u || b.ldx < b.m_rank || (b.ldx % pfb::BK) != 0u) return PF_BAD;
    const uint32_t fmt = b.down[0].fmt;
    if (fmt != INK2PF_FMT_BF16 && fmt != INK2PF_FMT_F32) return PF_BAD;
    for (uint32_t c = 0u; c < b.n_ctrl; ++c) {
        if (b.down[c].fmt != fmt || b.down[c].n_rows != b.m_rank || b.down[c].n_cols != 2u * b.d) return PF_BAD;
        if (b.gain_t[c].fmt != fmt || b.gain_t[c].n_rows != b.m_rank || b.gain_t[c].n_cols != b.d) return PF_BAD;
        if (b.forget_t[c].fmt != fmt || b.forget_t[c].n_rows != b.m_rank || b.forget_t[c].n_cols != b.d) return PF_BAD;
    }
    const bool use_pdl = pf_pdl_for(b.n_tok);
    const size_t prep_smem = ((b.d & 3u) == 0u && (static_cast<size_t>(b.d) + 8u) * sizeof(float) <= 48u * 1024u)
        ? (static_cast<size_t>(b.d) + 8u) * sizeof(float)
        : 8u * sizeof(float);
    const int32_t pe = pf_launch_pdl(use_pdl, pf_prep_batch_kernel, dim3(b.n_tok, b.n_ctrl), dim3(256), prep_smem, stream, b);
    if (pe != 0) return pe;
    const uint32_t bn = b.n_tok <= 16u ? 16u : (b.n_tok <= 32u ? 32u : 64u);
    const uint32_t gx_d = (b.m_rank + pfb::BM - 1u) / pfb::BM;
    const uint32_t gy = (b.n_tok + bn - 1u) / bn;
    uint32_t splits = 1u;
    const uint32_t ctas = gx_d * gy * b.n_ctrl;
    if (b.part != 0u && b.part_cap > 0u && b.sm_count > 0u && ctas < b.sm_count) {
        uint32_t s = (b.sm_count + ctas - 1u) / ctas;
        s = s < 8u ? s : 8u;
        const uint32_t kmax = ((2u * b.d + pfb::BK - 1u) / pfb::BK) / 4u;
        s = s < kmax ? s : kmax;
        while (s > 1u && static_cast<uint64_t>(b.n_ctrl) * s * b.n_tok * b.m_rank > b.part_cap) --s;
        splits = s > 1u ? s : 1u;
    }
    const bool f32w = fmt == INK2PF_FMT_F32;
    const bool split_x = b.bf_ctrl_lo != 0u;
    if (f32w) {
        return split_x ? pf_ctrl_batch_bn_go<true, true>(use_pdl, bn, stream, b, gx_d, gy, splits)
                       : pf_ctrl_batch_bn_go<true, false>(use_pdl, bn, stream, b, gx_d, gy, splits);
    }
    return split_x ? pf_ctrl_batch_bn_go<false, true>(use_pdl, bn, stream, b, gx_d, gy, splits)
                   : pf_ctrl_batch_bn_go<false, false>(use_pdl, bn, stream, b, gx_d, gy, splits);
}

extern "C" int32_t loopy_cuda_ink2pf_route(uint64_t stream, const Ink2PfRouteArgs* args) {
    const Ink2PfRouteArgs a = *args;
    if (a.n_tok == 0u || a.n_exp == 0u || a.n_exp > INK2PF_MAX_EXPERTS) return PF_BAD;
    if (a.topk == 0u || a.topk > INK2PF_MAX_TOPK || a.topk > a.n_exp) return PF_BAD;
    if (a.bn_uniform != 0u && a.bn_uniform != 16u && a.bn_uniform != 32u && a.bn_uniform != 64u && a.bn_uniform != 128u) return PF_BAD;
    if (a.max_tiles < loopy_cuda_ink2pf_plan_slots_ex(a.n_tok * a.topk, a.n_exp, a.bn_uniform, nullptr)) return PF_BAD;
    const bool use_pdl = pf_pdl_for(a.n_tok);
    const size_t topk_smem = (2u * INK2PF_MAX_EXPERTS + 2u * INK2PF_MAX_TOPK) * sizeof(float);
    const int32_t e = pf_launch_pdl(use_pdl, pf_topk_kernel, dim3(a.n_tok), dim3(256), topk_smem, stream, a);
    if (e != 0) return e;
    const size_t plan_smem = (4u * INK2PF_MAX_EXPERTS + 8u) * sizeof(uint32_t);
    return pf_launch_pdl(use_pdl, pf_plan_kernel, dim3(1), dim3(1024), plan_smem, stream, a);
}

extern "C" int32_t loopy_cuda_ink2pf_moe_combine(uint64_t stream, const Ink2PfCombineArgs* args) {
    const Ink2PfCombineArgs a = *args;
    if (a.n_tok == 0u || a.d == 0u || a.topk == 0u) return PF_BAD;
    const size_t total = static_cast<size_t>(a.n_tok) * a.d;
    return pf_launch_pdl(pf_pdl_for(a.n_tok), pf_moe_combine_kernel, dim3(pf_blocks(total, 256u)), dim3(256), 0u, stream, a);
}

extern "C" int32_t loopy_cuda_ink2pf_moe_combine_conv(uint64_t stream, const Ink2PfCombineConvArgs* args) {
    const Ink2PfCombineConvArgs a = *args;
    if (a.n_tok == 0u || a.d == 0u || a.topk == 0u || a.conv_k == 0u || a.conv_k > INK2PF_MAX_CONV || a.hist_rows == 0u) {
        return PF_BAD;
    }
    const bool use_pdl = pf_pdl_for(a.n_tok);
    const bool vec4_ok = (a.d & 3u) == 0u
        && (a.hist_stride & 3u) == 0u
        && (a.hist_off & 3u) == 0u
        && ((a.y | a.hist | a.out | a.resid | a.moe_out) & 15u) == 0u;
    if (vec4_ok) {
        const uint32_t d4 = a.d >> 2;
        const uint32_t tslice = a.n_tok <= 128u ? 8u : (a.n_tok <= 512u ? 16u : 32u);
        const dim3 grid(pf_blocks(d4, 64u), pf_blocks(a.n_tok, tslice));
        return pf_launch_pdl(use_pdl, pf_moe_combine_conv_vec4_kernel, grid, dim3(64), 0u, stream, a, tslice);
    }
    const dim3 grid(pf_blocks(a.d, 128u), pf_blocks(a.n_tok, PF_COMBINE_TSLICE));
    return pf_launch_pdl(use_pdl, pf_moe_combine_conv_kernel, grid, dim3(128), 0u, stream, a);
}

template <uint32_t BN, int EPI>
static void pf_prepare_mm_bn(int max_optin, bool has_fp4) {
    auto reg = [&](int m, bool persist) {
        if (!has_fp4 && (m == pfx::M_F4F || m == pfx::M_F4F2)) return;
        if (!persist) {
            if (m == pfx::M_Q8 && pfx::smem_bytes<BN, pfx::M_Q8, EPI>() <= static_cast<size_t>(max_optin)) pf_mm_ensure_attr<BN, pfx::M_Q8, EPI, false>();
            if (m == pfx::M_Q8I8 && pfx::smem_bytes<BN, pfx::M_Q8I8, EPI>() <= static_cast<size_t>(max_optin)) pf_mm_ensure_attr<BN, pfx::M_Q8I8, EPI, false>();
            if (m == pfx::M_F4I && pfx::smem_bytes<BN, pfx::M_F4I, EPI>() <= static_cast<size_t>(max_optin)) pf_mm_ensure_attr<BN, pfx::M_F4I, EPI, false>();
            if (m == pfx::M_F4F && pfx::smem_bytes<BN, pfx::M_F4F, EPI>() <= static_cast<size_t>(max_optin)) pf_mm_ensure_attr<BN, pfx::M_F4F, EPI, false>();
            if (m == pfx::M_F4F2 && pfx::smem_bytes<BN, pfx::M_F4F2, EPI>() <= static_cast<size_t>(max_optin)) pf_mm_ensure_attr<BN, pfx::M_F4F2, EPI, false>();
        } else if constexpr (EPI != static_cast<int>(INK2PF_EPI_ARGMAX) && (BN == 16u || BN == 32u || BN == 64u || BN == 128u)) {
            int dummy = 0;
            if (m == pfx::M_Q8 && pfx::smem_bytes<BN, pfx::M_Q8, EPI>() <= static_cast<size_t>(max_optin)) pf_mm_ensure_attr<BN, pfx::M_Q8, EPI, true>(&dummy);
            if (m == pfx::M_Q8I8 && pfx::smem_bytes<BN, pfx::M_Q8I8, EPI>() <= static_cast<size_t>(max_optin)) pf_mm_ensure_attr<BN, pfx::M_Q8I8, EPI, true>(&dummy);
            if (m == pfx::M_F4I && pfx::smem_bytes<BN, pfx::M_F4I, EPI>() <= static_cast<size_t>(max_optin)) pf_mm_ensure_attr<BN, pfx::M_F4I, EPI, true>(&dummy);
            if (m == pfx::M_F4F && pfx::smem_bytes<BN, pfx::M_F4F, EPI>() <= static_cast<size_t>(max_optin)) pf_mm_ensure_attr<BN, pfx::M_F4F, EPI, true>(&dummy);
            if (m == pfx::M_F4F2 && pfx::smem_bytes<BN, pfx::M_F4F2, EPI>() <= static_cast<size_t>(max_optin)) pf_mm_ensure_attr<BN, pfx::M_F4F2, EPI, true>(&dummy);
        }
    };
    for (int m : {pfx::M_Q8, pfx::M_Q8I8, pfx::M_F4I, pfx::M_F4F, pfx::M_F4F2}) {
        reg(m, false);
        reg(m, true);
    }
    if (has_fp4 && pfx::smem_bytes_f4_k128<BN, EPI>() <= static_cast<size_t>(max_optin)) {
        pf_mm_k128_ensure_attr<BN, EPI, false>();
        if constexpr (EPI != static_cast<int>(INK2PF_EPI_ARGMAX) && (BN == 16u || BN == 32u || BN == 64u || BN == 128u)) {
            int dummy = 0;
            pf_mm_k128_ensure_attr<BN, EPI, true>(&dummy);
        }
    }
    auto reg_bf16 = [&](auto sx_tag) {
        constexpr bool SX = decltype(sx_tag)::value;
        if (pfx::smem_bytes_bf16<BN, EPI, SX>() <= static_cast<size_t>(max_optin)) {
            pf_mm_bf16_ensure_attr<BN, EPI, false, SX>();
            if constexpr (EPI != static_cast<int>(INK2PF_EPI_ARGMAX) && (BN == 16u || BN == 32u || BN == 64u || BN == 128u)) {
                int dummy = 0;
                pf_mm_bf16_ensure_attr<BN, EPI, true, SX>(&dummy);
            }
        }
    };
    reg_bf16(std::false_type{});
    reg_bf16(std::true_type{});
}

template <bool TRANS, bool F32W, uint32_t EPI, bool SPLIT_X, uint32_t BN_T>
static void pf_prepare_bg_one(int max_optin) {
    constexpr size_t sm = sizeof(pfb::Smem<EPI == INK2PF_BEPI_CTRL, F32W, SPLIT_X, BN_T>);
    if (sm <= static_cast<size_t>(max_optin)) {
        static bool attr_done = false;
        pf_set_smem_attr(reinterpret_cast<const void*>(pfb::bgemm_kernel<TRANS, F32W, EPI, SPLIT_X, BN_T>), sm, attr_done);
    }
}

template <uint32_t BN_T>
static void pf_prepare_bg_bn(int max_optin) {
    pf_prepare_bg_one<false, false, INK2PF_BEPI_STORE, true, BN_T>(max_optin);
    pf_prepare_bg_one<false, false, INK2PF_BEPI_STORE, false, BN_T>(max_optin);
    pf_prepare_bg_one<false, true, INK2PF_BEPI_STORE, true, BN_T>(max_optin);
    pf_prepare_bg_one<false, true, INK2PF_BEPI_STORE, false, BN_T>(max_optin);
    pf_prepare_bg_one<false, false, INK2PF_BEPI_SPLIT, true, BN_T>(max_optin);
    pf_prepare_bg_one<false, false, INK2PF_BEPI_SPLIT, false, BN_T>(max_optin);
    pf_prepare_bg_one<false, true, INK2PF_BEPI_SPLIT, true, BN_T>(max_optin);
    pf_prepare_bg_one<false, true, INK2PF_BEPI_SPLIT, false, BN_T>(max_optin);
    pf_prepare_bg_one<true, false, INK2PF_BEPI_CTRL, true, BN_T>(max_optin);
    pf_prepare_bg_one<true, false, INK2PF_BEPI_CTRL, false, BN_T>(max_optin);
    pf_prepare_bg_one<true, true, INK2PF_BEPI_CTRL, true, BN_T>(max_optin);
    pf_prepare_bg_one<true, true, INK2PF_BEPI_CTRL, false, BN_T>(max_optin);
    auto prep_batch = [&](auto f32_tag, auto sx_tag) {
        constexpr bool FW = decltype(f32_tag)::value;
        constexpr bool SX = decltype(sx_tag)::value;
        constexpr size_t sd = sizeof(pfb::Smem<false, FW, SX, BN_T>);
        constexpr size_t sa = sizeof(pfb::Smem<true, FW, SX, BN_T>);
        if (sd <= static_cast<size_t>(max_optin)) {
            static bool d = false;
            pf_set_smem_attr(reinterpret_cast<const void*>(pfb::bgemm_batch_down_kernel<FW, SX, BN_T>), sd, d);
        }
        if (sa <= static_cast<size_t>(max_optin)) {
            static bool a = false;
            pf_set_smem_attr(reinterpret_cast<const void*>(pfb::bgemm_batch_apply_kernel<FW, SX, BN_T>), sa, a);
        }
    };
    prep_batch(std::false_type{}, std::false_type{});
    prep_batch(std::false_type{}, std::true_type{});
    prep_batch(std::true_type{}, std::false_type{});
    prep_batch(std::true_type{}, std::true_type{});
}

extern "C" int32_t loopy_cuda_ink2pf_prepare_attrs(void) {
    static bool prepared = false;
    if (prepared) return 0;
    int dev = 0;
    int max_optin = 48 * 1024;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    const bool has_fp4 = loopy_cuda_ink2pf_fp4_available() == 1;
    pf_prepare_mm_bn<16u, INK2PF_EPI_STORE>(max_optin, has_fp4);
    pf_prepare_mm_bn<32u, INK2PF_EPI_STORE>(max_optin, has_fp4);
    pf_prepare_mm_bn<64u, INK2PF_EPI_STORE>(max_optin, has_fp4);
    pf_prepare_mm_bn<128u, INK2PF_EPI_STORE>(max_optin, has_fp4);
    pf_prepare_mm_bn<16u, INK2PF_EPI_SITU>(max_optin, has_fp4);
    pf_prepare_mm_bn<32u, INK2PF_EPI_SITU>(max_optin, has_fp4);
    pf_prepare_mm_bn<64u, INK2PF_EPI_SITU>(max_optin, has_fp4);
    pf_prepare_mm_bn<128u, INK2PF_EPI_SITU>(max_optin, has_fp4);
    pf_prepare_mm_bn<16u, INK2PF_EPI_ARGMAX>(max_optin, has_fp4);
    pf_prepare_mm_bn<32u, INK2PF_EPI_ARGMAX>(max_optin, has_fp4);
    pf_prepare_mm_bn<64u, INK2PF_EPI_ARGMAX>(max_optin, has_fp4);
    pf_prepare_mm_bn<128u, INK2PF_EPI_ARGMAX>(max_optin, has_fp4);
    pf_prepare_bg_bn<16u>(max_optin);
    pf_prepare_bg_bn<32u>(max_optin);
    pf_prepare_bg_bn<64u>(max_optin);
    prepared = true;
    return 0;
}

extern "C" int32_t loopy_cuda_ink2pf_conv_resid(uint64_t stream, const Ink2PfConvArgs* args) {
    const Ink2PfConvArgs a = *args;
    if (a.n_tok == 0u || a.n == 0u || a.conv_k == 0u || a.conv_k > INK2PF_MAX_CONV || a.hist_rows == 0u) return PF_BAD;
    const bool use_pdl = pf_pdl_for(a.n_tok);
    const bool vec4_ok = (a.n & 3u) == 0u
        && (a.hist_stride & 3u) == 0u
        && (a.hist_off & 3u) == 0u
        && ((a.y | a.hist | a.out | a.resid) & 15u) == 0u;
    if (vec4_ok) {
        const size_t total4 = static_cast<size_t>(a.n_tok) * (a.n >> 2);
        return pf_launch_pdl(use_pdl, pf_conv_resid_vec4_kernel, dim3(pf_blocks(total4, 256u)), dim3(256), 0u, stream, a);
    }
    const size_t total = static_cast<size_t>(a.n_tok) * a.n;
    return pf_launch_pdl(use_pdl, pf_conv_resid_kernel, dim3(pf_blocks(total, 256u)), dim3(256), 0u, stream, a);
}

extern "C" int32_t loopy_cuda_ink2pf_hist_commit(uint64_t stream, const Ink2PfHistArgs* args) {
    const Ink2PfHistArgs a = *args;
    if (a.n_tok == 0u || a.n_seg == 0u || a.n_seg > INK2PF_MAX_HIST_SEGS || a.hist_rows == 0u) return PF_BAD;
    uint32_t total_n = 0u;
    for (uint32_t i = 0u; i < a.n_seg; ++i) {
        total_n += a.n[i];
    }
    if (total_n == 0u) return PF_BAD;
    const uint32_t rows = a.n_tok < a.hist_rows ? a.n_tok : a.hist_rows;
    const size_t total = static_cast<size_t>(rows) * total_n;
    return pf_launch_pdl(pf_pdl_for(a.n_tok), pf_hist_commit_kernel, dim3(pf_blocks(total, 256u)), dim3(256), 0u, stream, a, rows, total_n);
}

static inline bool pf_attn_args_ok(const Ink2PfAttnArgs& a) {
    if (a.n_tok == 0u || a.n_heads == 0u || a.n_kv_heads == 0u || (a.n_heads % a.n_kv_heads) != 0u) return false;
    if (a.n_heads / a.n_kv_heads > INK2PF_MAX_GQA) return false;
    if (a.head_dim == 0u || a.head_dim > 256u || ((a.n_kv_heads * a.head_dim) % 8u) != 0u) return false;
    if (a.rel_dim == 0u || a.rel_dim > 32u) return false;
    if (a.conv_k == 0u || a.conv_k > INK2PF_MAX_CONV) return false;
    if (a.kv_cap == 0u || a.hist_rows == 0u) return false;
    return true;
}

extern "C" int32_t loopy_cuda_ink2pf_kv_prep(uint64_t stream, const Ink2PfAttnArgs* args) {
    const Ink2PfAttnArgs a = *args;
    if (!pf_attn_args_ok(a)) return PF_BAD;
    const uint32_t threads = a.head_dim <= 64u ? 64u : (a.head_dim <= 128u ? 128u : 256u);
    return pf_launch_pdl(pf_pdl_for(a.n_tok), pf_kv_prep_kernel, dim3(a.n_kv_heads, a.n_tok), dim3(threads), 8u * sizeof(float), stream, a);
}

extern "C" int32_t loopy_cuda_ink2pf_attn(uint64_t stream, const Ink2PfAttnArgs* args) {
    const Ink2PfAttnArgs a = *args;
    if (!pf_attn_args_ok(a)) return PF_BAD;
    const uint32_t G = a.n_heads / a.n_kv_heads;
    const size_t floats = static_cast<size_t>(G) * a.head_dim + static_cast<size_t>(G) * a.rel_dim + 8u
        + INK2PF_MAX_GQA + 16u * INK2PF_MAX_GQA + 8u * static_cast<size_t>(G) * a.head_dim;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(a.n_kv_heads, a.n_tok);
    cfg.blockDim = dim3(256);
    cfg.dynamicSmemBytes = floats * sizeof(float);
    cfg.stream = pf_stream(stream);
    return static_cast<int32_t>(cudaLaunchKernelEx(&cfg, pf_attn_kernel, a));
}

extern "C" int32_t loopy_cuda_ink2pf_kv_commit(uint64_t stream, const Ink2PfAttnArgs* args) {
    const Ink2PfAttnArgs a = *args;
    if (!pf_attn_args_ok(a)) return PF_BAD;
    const uint32_t rows = a.n_tok < a.kv_cap ? a.n_tok : a.kv_cap;
    const size_t total = static_cast<size_t>(rows) * (a.n_kv_heads * a.head_dim / 8u);
    return pf_launch_pdl(pf_pdl_for(a.n_tok), pf_kv_commit_kernel, dim3(pf_blocks(total, 256u)), dim3(256), 0u, stream, a, rows);
}
