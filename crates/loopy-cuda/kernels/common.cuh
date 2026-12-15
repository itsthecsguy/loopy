#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <utility>

// Programmatic dependent launch (PDL). Decode-path kernels start with LOOPY_PDL_ENTRY(), which
// lets the next kernel begin launching and then waits for the previous kernel in the stream to
// finish (and its writes to be visible). Only read-only weights may be loaded before the entry;
// activations and state are touched after it. Kernels started through
// loopy_launch_pdl() may therefore be scheduled while their predecessor is still running, which
// hides launch latency between the ~1000 small kernels of a decode step. Arithmetic is unchanged.
// LOOPY_QWEN4_PDL=0 launches the same kernels without the attribute (plain stream order); the
// wait and trigger instructions are no-ops then.
__device__ __forceinline__ void loopy_pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void loopy_pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
// The trigger goes before the wait: the next kernel may launch as soon as every CTA of this one
// is resident, so a GEMV after a short kernel starts its weight prefetch during the tail of the
// kernel before that. Dependents still wait for this kernel's completion before touching memory.
#ifndef LOOPY_PDL_TRIGGER_LATE
#define LOOPY_PDL_ENTRY() do { loopy_pdl_trigger(); loopy_pdl_wait(); } while (0)
#else
#define LOOPY_PDL_ENTRY() do { loopy_pdl_wait(); loopy_pdl_trigger(); } while (0)
#endif

// PDL load rule. Every kernel that runs LOOPY_PDL_ENTRY (all kernels launched through
// loopy_launch_pdl*, and the n_tok kernels behind LOOPY_QWEN4_NTOK_PDL) follows it:
//   1. Before the entry, load only weights and other buffers no kernel ever writes (model
//      tensors, the PLE table and hash params, constant tables). Nothing an earlier kernel
//      produces: no activations, norms, router ids or weights, KV cache, GDN or conv state,
//      batch slots or positions, DeviceStepState.
//   2. After the entry, read everything an earlier kernel may have written with loopy_ld_act().
//      Never use __ldg for it, and never a `const T* __restrict__` deref, which the compiler
//      may turn into ld.global.nc on its own.
//   3. Weights keep __ldg (ld.global.nc) and may be prefetched before the entry.
// Why: with trigger-first PDL a dependent kernel is resident while earlier kernels still run.
// They can pull old lines of a buffer into the shared L1 before the producer rewrites it on
// another SM. griddepcontrol.wait makes the producer's writes visible to ordinary loads, but not
// to the non-coherent ld.global.nc path, so an __ldg after the wait can return the old line.
// Stage B saw it in the unfused MTP head router: a stale x moved MTP acceptance on code_refactor
// from 1.7500 to 1.7746. LOOPY_PDL_TRIGGER_LATE (wait before trigger) also avoids it, at about
// 5% of Off decode.
// loopy_ld_act is __ldca (ld.global.ca, SASS LDG.E...STRONG.SM): it may hit L1 and is coherent
// after the wait. Build options, all bit-identical in tokens and MTP acceptance:
//   LOOPY_PDL_ACT_WEAK  plain weak ld.global (SASS LDG.E). Same speed as the default.
//   LOOPY_PDL_ACT_CG    __ldcg (ld.global.cg, L2 only). About 4% slower MTP decode and 13%
//                       slower batch decode, because many CTAs and warps re-read the same x.
// The PDL coherence sweep in NOTES_int.md has the numbers. A plain C++ deref through a laundered
// pointer was also tried. It compiles to LDG.E but cost about 0.5% of decode.
// In SASS the rule reads: after ACQBULK, LDG...CONSTANT only on weights and immutable tables.
// scripts/pdl_sass_scan.py checks it per kernel. Its --suspects mode lists post-wait CONSTANT
// loads and pre-wait loads that do not name a weight, and exits 1 if there are any.
// Data written by other CTAs of the same kernel (the fused router's last-CTA pattern) still
// needs __ldcg after a fence.
// loopy_ld_weak is asm volatile like the CUDA __ldca and __ldcg intrinsics, so it stays after the
// griddepcontrol.wait asm.
template <typename T>
__device__ __forceinline__ T loopy_ld_weak(const T* p) {
    static_assert(sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) == 8 || sizeof(T) == 16, "size");
    T v;
    if constexpr (sizeof(T) == 16) {
        uint32_t w[4];
        asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]) : "l"(p));
        __builtin_memcpy(&v, w, 16);
    } else if constexpr (sizeof(T) == 8) {
        uint64_t w;
        asm volatile("ld.global.b64 %0, [%1];" : "=l"(w) : "l"(p));
        __builtin_memcpy(&v, &w, 8);
    } else if constexpr (sizeof(T) == 4) {
        uint32_t w;
        asm volatile("ld.global.b32 %0, [%1];" : "=r"(w) : "l"(p));
        __builtin_memcpy(&v, &w, 4);
    } else {
        uint16_t w;
        asm volatile("ld.global.b16 %0, [%1];" : "=h"(w) : "l"(p));
        __builtin_memcpy(&v, &w, 2);
    }
    return v;
}

template <typename T>
__device__ __forceinline__ T loopy_ld_act(const T* p) {
#if defined(LOOPY_PDL_ACT_CG)
    return __ldcg(p);
#elif defined(LOOPY_PDL_ACT_WEAK)
    return loopy_ld_weak(p);
#else
    return __ldca(p);
#endif
}

static inline bool loopy_pdl_enabled() {
    static const bool on = [] {
        const char* e = getenv("LOOPY_QWEN4_PDL");
        if (e != nullptr && e[0] == '0') {
            return false;
        }
        int dev = 0;
        int cc_major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess
            || cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            return false;
        }
        // Programmatic dependent launch requires Hopper (sm_90) or newer.
        return cc_major >= 9;
    }();
    return on;
}

// Launches with the PDL attribute when `pdl` is set and LOOPY_QWEN4_PDL is not 0, else in plain
// stream order. The kernel must start with LOOPY_PDL_ENTRY() (before touching activations).
template <typename... KArgs, typename... Args>
static inline cudaError_t loopy_launch_pdl_if(
    bool pdl, void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
    Args&&... args
) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    if (pdl && loopy_pdl_enabled()) {
        cfg.attrs = attr;
        cfg.numAttrs = 1;
    }
    return cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
}

template <typename... KArgs, typename... Args>
static inline cudaError_t loopy_launch_pdl(
    void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Args&&... args
) {
    return loopy_launch_pdl_if(true, kernel, grid, block, smem, stream, std::forward<Args>(args)...);
}

// Prompt-sized launches without the PDL instructions. A kernel that runs
// griddepcontrol.launch_dependents and griddepcontrol.wait (SASS PREEXIT and ACQBULK) pays a cost
// per CTA even when it is launched without the PDL attribute; the SASS is otherwise identical.
// For a decode step that is noise, but at pp2048 the memory-bound kernels with thousands of small
// CTAs ran 50% slower (gdn_sigmoid_gated_rmsnorm 40 -> 62 us with 65536 CTAs, hc_silu_scale_split
// 2.8 -> 4.4 us with 4096 CTAs), with LOOPY_QWEN4_PDL=0 too. Below about 1000 tokens the PDL
// overlap between launches is worth more (plain instances from 65 tokens up cost pp128 4% and
// pp512 1%), so only launches over LOOPY_QWEN4_PREFILL_PLAIN_MIN tokens (default 1024) take the
// <false> instance of the kernels written with LOOPY_PDL_ENTRY_IF(kPdl), through a plain launch.
// The arithmetic is the same in both instances.
// LOOPY_QWEN4_PREFILL_PLAIN is a bit mask (default 3): 1 = plain instances for those launches,
// 2 = their post-combine + RMSNorm run as two kernels instead of the fused one (same bits; the
// fused kernel writes the residual and the normed copy together, which pushes the normed copy out
// of L2 before the x16 quantize reads it: 49 us against 33 us per quantize at pp2048).
// 0 restores the stage A launches.
#define LOOPY_PDL_ENTRY_IF(kPdl) do { if constexpr (kPdl) { LOOPY_PDL_ENTRY(); } } while (0)

// LOOPY_QWEN4_PREFILL_PLAIN_MIN: launches with more tokens than this count as prompt-sized.
static inline uint32_t loopy_prefill_plain_min_tok() {
    static const uint32_t m = [] {
        const char* e = getenv("LOOPY_QWEN4_PREFILL_PLAIN_MIN");
        return (e != nullptr && e[0] != '\0') ? static_cast<uint32_t>(strtoul(e, nullptr, 10)) : 1024u;
    }();
    return m;
}

static inline int loopy_prefill_plain_mask() {
    static const int m = [] {
        const char* e = getenv("LOOPY_QWEN4_PREFILL_PLAIN");
        return (e != nullptr && e[0] != '\0') ? atoi(e) : 3;
    }();
    return m;
}

static inline bool loopy_prefill_plain(uint32_t n_tok) {
    return (loopy_prefill_plain_mask() & 1) != 0 && n_tok > loopy_prefill_plain_min_tok();
}

static inline bool loopy_prefill_split_postnorm(uint32_t n_tok) {
    return (loopy_prefill_plain_mask() & 2) != 0 && n_tok > loopy_prefill_plain_min_tok();
}

// Launches `pdl_kernel` through loopy_launch_pdl, or `plain_kernel` (the <false> instance of the
// same template) without the attribute when `plain` is set.
template <typename... KArgs, typename... Args>
static inline cudaError_t loopy_launch_pdl_or_plain(
    bool plain, void (*pdl_kernel)(KArgs...), void (*plain_kernel)(KArgs...), dim3 grid, dim3 block,
    size_t smem, cudaStream_t stream, Args&&... args
) {
    if (plain) {
        return loopy_launch_pdl_if(false, plain_kernel, grid, block, smem, stream, std::forward<Args>(args)...);
    }
    return loopy_launch_pdl(pdl_kernel, grid, block, smem, stream, std::forward<Args>(args)...);
}

#define LOOPY_MOE_RENORM_EPS 6.1035156e-5f
#define LOOPY_SQRT_2_OVER_PI 0.7978846f
#define LOOPY_GELU_COEF 0.044715f
#define LOOPY_MOE_MAX_EXPERTS 128
#define LOOPY_MOE_MAX_TOP_K 8
#define LOOPY_MAX_VERIFY_TOKENS 16
#define LOOPY_MAX_BATCH_SEQS 32
#define LOOPY_MAX_ATTN_SPLITS 16
#define LOOPY_MOE_PREFILL_MAX_PAIRS 16384

// Quantization IDs shared with Rust CudaQuantType.
#define LOOPY_QTYPE_F32 0
#define LOOPY_QTYPE_F16 1
#define LOOPY_QTYPE_Q4_0 2
#define LOOPY_QTYPE_Q8_0 3
#define LOOPY_QTYPE_Q4_K 4
#define LOOPY_QTYPE_Q6_K 5
#define LOOPY_QTYPE_Q2_K 6
#define LOOPY_QTYPE_Q3_K 7
#define LOOPY_QTYPE_BF16 8

// Packed Q4_0 matrix view in device memory.
struct CudaPackedQ4ViewD {
    const uint4* qs;       // [n_rows, n_blocks]
    const __half* scales;  // [n_rows, n_blocks]
    uint32_t n_rows;
    uint32_t n_cols;
};

// Packed Q6_K SOA matrix view in device memory.
struct CudaPackedQ6KViewD {
    const uint8_t* ql;     // [n_rows, n_blocks, 128]
    const uint8_t* qh;     // [n_rows, n_blocks, 64]
    const int8_t* scales;  // [n_rows, n_blocks, 16]
    const __half* d;       // [n_rows, n_blocks]
    uint32_t n_rows;
    uint32_t n_cols;
};

// Persistent device-side step state for CUDA Graph invariance across decode tokens.
struct DeviceStepState {
    uint32_t cur_tok;
    uint32_t cur_pos;
    uint32_t out_tok;
    uint32_t chain_len;
    uint32_t chain_tokens[64];
};

// GPU-built expert grouping plan for multi-token verify, batch, and prefill.
struct MoeVerifyPlan {
    int32_t n_active_experts;
    int32_t total_pairs;
    int32_t active_expert_ids[LOOPY_MOE_MAX_EXPERTS];
    int32_t expert_offsets[LOOPY_MOE_MAX_EXPERTS + 1];
    int32_t pair_token_idx[LOOPY_MOE_PREFILL_MAX_PAIRS];
    int32_t pair_slot_idx[LOOPY_MOE_PREFILL_MAX_PAIRS];
    float pair_weights[LOOPY_MOE_PREFILL_MAX_PAIRS];
};

union Half2U32 {
    __half2 h2;
    uint32_t u32;
};

// Swizzled Q8_1 activation block matching CudaPackedQ4_0 nibble layout for zero-permute __dp4a.
// For each 8-element group g in [0..3] (base = g*8):
//   qs[2*g + 0] = pack4_s8(q[base+0], q[base+4], q[base+1], q[base+5])
//   qs[2*g + 1] = pack4_s8(q[base+2], q[base+6], q[base+3], q[base+7])
// Matches CudaPackedQ4_0 word w[g]:
//   (w[g] & 0x0F0F0F0F)        = {e0, e4, e1, e5}
//   ((w[g] >> 4) & 0x0F0F0F0F) = {e2, e6, e3, e7}
// Exact integer bias subtraction: d_w * d_x * (sumi - 8 * sum_q) with zero FP16 overflow risk.
struct alignas(8) BlockQ8_1 {
    int32_t qs[8];
    float d;
    int32_t sum_q;
};
static_assert(sizeof(BlockQ8_1) == 40, "BlockQ8_1 must be 40 bytes");

// Natural linear-order Q8_1 block for vectorized Q6_K __dp4a dot products.
// qs[k] packs 4 consecutive int8_t values {q[4k+0], q[4k+1], q[4k+2], q[4k+3]}.
struct alignas(4) BlockQ8_1Linear {
    int32_t qs[8];
    float d;
};
static_assert(sizeof(BlockQ8_1Linear) == 36, "BlockQ8_1Linear must be 36 bytes");

__device__ __forceinline__ void quantize_f32_vec4_to_q8_1_lane8(
    float4 v,
    uint32_t sub_lane,
    bool valid,
    BlockQ8_1* __restrict__ dst_blk
) {
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    const float d = amax * (1.0f / 127.0f);
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    const int32_t q0 = __float2int_rn(v.x * id);
    const int32_t q1 = __float2int_rn(v.y * id);
    const int32_t q2 = __float2int_rn(v.z * id);
    const int32_t q3 = __float2int_rn(v.w * id);

    int32_t sq = q0 + q1 + q2 + q3;
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);

    const uint32_t is_odd = sub_lane & 1u;
    const uint32_t sh = is_odd ? 8u : 0u;
    const uint32_t b0 = static_cast<uint32_t>(q0) & 0xFFu;
    const uint32_t b1 = static_cast<uint32_t>(q1) & 0xFFu;
    const uint32_t b2 = static_cast<uint32_t>(q2) & 0xFFu;
    const uint32_t b3 = static_cast<uint32_t>(q3) & 0xFFu;

    const uint32_t my_lo = (b0 << sh) | (b1 << (16u + sh));
    const uint32_t my_hi = (b2 << sh) | (b3 << (16u + sh));
    const uint32_t keep_val = is_odd ? my_hi : my_lo;
    const uint32_t send_val = is_odd ? my_lo : my_hi;
    const uint32_t recv_val = __shfl_xor_sync(0xFFFFFFFFu, send_val, 1);

    if (valid) {
        dst_blk->qs[sub_lane] = static_cast<int32_t>(keep_val | recv_val);
        if (sub_lane == 0) {
            dst_blk->d = d;
            dst_blk->sum_q = sq;
        }
    }
}

// CTA-cooperative quantization of n_blocks*32 floats into swizzled BlockQ8_1 in SMEM.
// Requires blockDim.x % 32 == 0 and 16-byte aligned x. Caller must __syncthreads() after.
__device__ __forceinline__ void quantize_f32_to_q8_1_cta(
    const float* __restrict__ x,
    uint32_t n_blocks,
    BlockQ8_1* __restrict__ smem_q8
) {
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const uint32_t sub_lane = threadIdx.x & 7u;
    const uint32_t blk_tid = threadIdx.x >> 3;
    const uint32_t blks_per_iter = blockDim.x >> 3;

    for (uint32_t b_base = 0; b_base < n_blocks; b_base += blks_per_iter) {
        const uint32_t b = b_base + blk_tid;
        const bool valid = (b < n_blocks);
        const float4 v = valid
            ? __ldg(&x4[static_cast<size_t>(b) * 8 + sub_lane])
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        quantize_f32_vec4_to_q8_1_lane8(v, sub_lane, valid, valid ? &smem_q8[b] : nullptr);
    }
}

// CTA-cooperative RMSNorm + quantization directly into swizzled BlockQ8_1 in SMEM.
// Caller must __syncthreads() after.
__device__ __forceinline__ void quantize_rmsnorm_f32_to_q8_1_cta(
    const float* __restrict__ inp_l,
    const float* __restrict__ norm_w,
    float inv_rms,
    uint32_t n_blocks,
    BlockQ8_1* __restrict__ smem_q8
) {
    const float4* inp4 = reinterpret_cast<const float4*>(inp_l);
    const float4* w4 = (norm_w != nullptr) ? reinterpret_cast<const float4*>(norm_w) : nullptr;
    const uint32_t sub_lane = threadIdx.x & 7u;
    const uint32_t blk_tid = threadIdx.x >> 3;
    const uint32_t blks_per_iter = blockDim.x >> 3;

    for (uint32_t b_base = 0; b_base < n_blocks; b_base += blks_per_iter) {
        const uint32_t b = b_base + blk_tid;
        const bool valid = (b < n_blocks);
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (valid) {
            const size_t idx = static_cast<size_t>(b) * 8 + sub_lane;
            const float4 x = __ldg(&inp4[idx]);
            const float4 w = (w4 != nullptr) ? __ldg(&w4[idx]) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            v.x = x.x * inv_rms * w.x;
            v.y = x.y * inv_rms * w.y;
            v.z = x.z * inv_rms * w.z;
            v.w = x.w * inv_rms * w.w;
        }
        quantize_f32_vec4_to_q8_1_lane8(v, sub_lane, valid, valid ? &smem_q8[b] : nullptr);
    }
}

// Single-warp cooperative quantization of n_blocks*32 floats into swizzled BlockQ8_1.
__device__ __forceinline__ void quantize_f32_to_q8_1_warp(
    const float* __restrict__ x,
    uint32_t n_blocks,
    BlockQ8_1* __restrict__ dst_q8
) {
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t sub_lane = lane & 7u;
    const uint32_t blk_lane = lane >> 3;

    for (uint32_t b_base = 0; b_base < n_blocks; b_base += 4u) {
        const uint32_t b = b_base + blk_lane;
        const bool valid = (b < n_blocks);
        const float4 v = valid
            ? __ldg(&x4[static_cast<size_t>(b) * 8 + sub_lane])
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        quantize_f32_vec4_to_q8_1_lane8(v, sub_lane, valid, valid ? &dst_q8[b] : nullptr);
    }
}

// Unpack CudaPackedQ4_0 uint4 into 8 int32_t packed nibble words (for multi-token reuse).
__device__ __forceinline__ void unpack_cuda_q4_nibbles_8(uint4 qv, int32_t w[8]) {
    w[0] = static_cast<int32_t>(qv.x & 0x0F0F0F0Fu);
    w[1] = static_cast<int32_t>((qv.x >> 4) & 0x0F0F0F0Fu);
    w[2] = static_cast<int32_t>(qv.y & 0x0F0F0F0Fu);
    w[3] = static_cast<int32_t>((qv.y >> 4) & 0x0F0F0F0Fu);
    w[4] = static_cast<int32_t>(qv.z & 0x0F0F0F0Fu);
    w[5] = static_cast<int32_t>((qv.z >> 4) & 0x0F0F0F0Fu);
    w[6] = static_cast<int32_t>(qv.w & 0x0F0F0F0Fu);
    w[7] = static_cast<int32_t>((qv.w >> 4) & 0x0F0F0F0Fu);
}

// Dot product of pre-unpacked CudaPackedQ4_0 nibbles against swizzled BlockQ8_1 via 8 __dp4a ops.
__device__ __forceinline__ float dot_cuda_q4_unpacked_q8_1_dp4a(
    const int32_t w[8],
    float d_w,
    const BlockQ8_1& xq
) {
    const int2* qp = reinterpret_cast<const int2*>(xq.qs);
    const int2 q01 = qp[0];
    const int2 q23 = qp[1];
    const int2 q45 = qp[2];
    const int2 q67 = qp[3];
    int32_t sumi = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    sumi = __dp4a(w[0], q01.x, sumi);
    sumi = __dp4a(w[1], q01.y, sumi);
    sumi = __dp4a(w[2], q23.x, sumi);
    sumi = __dp4a(w[3], q23.y, sumi);
    sumi = __dp4a(w[4], q45.x, sumi);
    sumi = __dp4a(w[5], q45.y, sumi);
    sumi = __dp4a(w[6], q67.x, sumi);
    sumi = __dp4a(w[7], q67.y, sumi);
#else
    const int32_t qv_arr[8] = {q01.x, q01.y, q23.x, q23.y, q45.x, q45.y, q67.x, q67.y};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            sumi += static_cast<int32_t>((static_cast<uint32_t>(w[i]) >> (8 * k)) & 0xFFu)
                  * static_cast<int32_t>(static_cast<int8_t>((qv_arr[i] >> (8 * k)) & 0xFF));
        }
    }
#endif
    return (d_w * xq.d) * static_cast<float>(sumi - 8 * xq.sum_q);
}

// Hardware __dp4a dot product of one CudaPackedQ4_0 block against one swizzled BlockQ8_1.
__device__ __forceinline__ float dot_cuda_q4_0_q8_1_dp4a(
    uint4 qv,
    __half d_w,
    const BlockQ8_1& xq
) {
    int32_t w[8];
    unpack_cuda_q4_nibbles_8(qv, w);
    return dot_cuda_q4_unpacked_q8_1_dp4a(w, __half2float(d_w), xq);
}

// CTA-cooperative quantization of n_blocks*32 floats into linear-order BlockQ8_1Linear in SMEM.
// Caller must __syncthreads() after.
__device__ __forceinline__ void quantize_f32_to_q8_1_linear_cta(
    const float* __restrict__ x,
    uint32_t n_blocks,
    BlockQ8_1Linear* __restrict__ smem_q8
) {
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const uint32_t sub_lane = threadIdx.x & 7u;
    const uint32_t blk_tid = threadIdx.x >> 3;
    const uint32_t blks_per_iter = blockDim.x >> 3;

    for (uint32_t b_base = 0; b_base < n_blocks; b_base += blks_per_iter) {
        const uint32_t b = b_base + blk_tid;
        const bool valid = (b < n_blocks);
        const float4 v = valid
            ? __ldg(&x4[static_cast<size_t>(b) * 8 + sub_lane])
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

        const float d = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

        const uint32_t b0 = static_cast<uint32_t>(__float2int_rn(v.x * id)) & 0xFFu;
        const uint32_t b1 = static_cast<uint32_t>(__float2int_rn(v.y * id)) & 0xFFu;
        const uint32_t b2 = static_cast<uint32_t>(__float2int_rn(v.z * id)) & 0xFFu;
        const uint32_t b3 = static_cast<uint32_t>(__float2int_rn(v.w * id)) & 0xFFu;
        const uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);

        if (valid) {
            smem_q8[b].qs[sub_lane] = static_cast<int32_t>(packed);
            if (sub_lane == 0) {
                smem_q8[b].d = d;
            }
        }
    }
}

// Convert 4 packed unsigned 6-bit bytes (each in [0..63]) to 4 packed signed int8_t bytes ([-32..31]).
__device__ __forceinline__ int32_t q6_u8x4_to_s8x4(uint32_t u) {
    return static_cast<int32_t>(((u | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
}

// Unpack 16 weights (4x int8x4) and 4 int8 scales for one lane (sub_lane in 0..15) of a Q6_K block.
__device__ __forceinline__ void unpack_q6_k_halfwarp(
    const uint8_t* __restrict__ ql,
    const uint8_t* __restrict__ qh,
    const int8_t* __restrict__ sc,
    uint32_t sub_lane,
    int32_t& q1,
    int32_t& q2,
    int32_t& q3,
    int32_t& q4,
    int32_t& s0,
    int32_t& s2,
    int32_t& s4,
    int32_t& s6
) {
    const uint32_t half_idx = sub_lane >> 3;
    const uint32_t k = sub_lane & 7u;
    const uint32_t is = k >> 2;

    const uint32_t* ql_p = reinterpret_cast<const uint32_t*>(ql + half_idx * 64u);
    const uint32_t* qh_p = reinterpret_cast<const uint32_t*>(qh + half_idx * 32u);
    const uint32_t* sc_p = reinterpret_cast<const uint32_t*>(sc + half_idx * 8u);

    const uint32_t lo0 = __ldg(&ql_p[k]);
    const uint32_t lo1 = __ldg(&ql_p[k + 8u]);
    const uint32_t h   = __ldg(&qh_p[k]);

    const uint32_t sc_lo = __ldg(&sc_p[0]);
    const uint32_t sc_hi = __ldg(&sc_p[1]);
    const uint32_t sh = is * 8u;
    s0 = static_cast<int32_t>(static_cast<int8_t>((sc_lo >> sh) & 0xFFu));
    s2 = static_cast<int32_t>(static_cast<int8_t>((sc_lo >> (16u + sh)) & 0xFFu));
    s4 = static_cast<int32_t>(static_cast<int8_t>((sc_hi >> sh) & 0xFFu));
    s6 = static_cast<int32_t>(static_cast<int8_t>((sc_hi >> (16u + sh)) & 0xFFu));

    q1 = q6_u8x4_to_s8x4((lo0 & 0x0F0F0F0Fu) | ((h & 0x03030303u) << 4));
    q2 = q6_u8x4_to_s8x4((lo1 & 0x0F0F0F0Fu) | (((h >> 2) & 0x03030303u) << 4));
    q3 = q6_u8x4_to_s8x4(((lo0 >> 4) & 0x0F0F0F0Fu) | (((h >> 4) & 0x03030303u) << 4));
    q4 = q6_u8x4_to_s8x4(((lo1 >> 4) & 0x0F0F0F0Fu) | (((h >> 6) & 0x03030303u) << 4));
}

// Portable fallback for __dp4a on host pass or pre-sm_61 targets.
__device__ __forceinline__ int32_t dp4a_s8x4_fallback(int32_t a, int32_t b, int32_t c) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        c += static_cast<int32_t>(static_cast<int8_t>((a >> (8 * i)) & 0xFF))
           * static_cast<int32_t>(static_cast<int8_t>((b >> (8 * i)) & 0xFF));
    }
    return c;
}

// Dot product of 16 unpacked Q6_K weights against 4 linear BlockQ8_1Linear entries via 4 __dp4a ops.
__device__ __forceinline__ float dot_q6_k_unpacked_q8_1_dp4a(
    int32_t q1, int32_t q2, int32_t q3, int32_t q4,
    int32_t s0, int32_t s2, int32_t s4, int32_t s6,
    const BlockQ8_1Linear* __restrict__ xq_half4,
    uint32_t k
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    const int32_t dp1 = __dp4a(q1, xq_half4[0].qs[k], 0);
    const int32_t dp2 = __dp4a(q2, xq_half4[1].qs[k], 0);
    const int32_t dp3 = __dp4a(q3, xq_half4[2].qs[k], 0);
    const int32_t dp4 = __dp4a(q4, xq_half4[3].qs[k], 0);
#else
    const int32_t dp1 = dp4a_s8x4_fallback(q1, xq_half4[0].qs[k], 0);
    const int32_t dp2 = dp4a_s8x4_fallback(q2, xq_half4[1].qs[k], 0);
    const int32_t dp3 = dp4a_s8x4_fallback(q3, xq_half4[2].qs[k], 0);
    const int32_t dp4 = dp4a_s8x4_fallback(q4, xq_half4[3].qs[k], 0);
#endif
    return fmaf(static_cast<float>(s0 * dp1), xq_half4[0].d,
           fmaf(static_cast<float>(s2 * dp2), xq_half4[1].d,
           fmaf(static_cast<float>(s4 * dp3), xq_half4[2].d,
                static_cast<float>(s6 * dp4) * xq_half4[3].d)));
}

// Single-token Q6_K block partial dot for half-warp lane sub_lane in 0..15.
__device__ __forceinline__ float dot_q6_k_q8_1_dp4a(
    const uint8_t* __restrict__ ql,
    const uint8_t* __restrict__ qh,
    const int8_t* __restrict__ sc,
    __half d_h,
    const BlockQ8_1Linear* __restrict__ xq_blk8,
    uint32_t sub_lane
) {
    int32_t q1, q2, q3, q4, s0, s2, s4, s6;
    unpack_q6_k_halfwarp(ql, qh, sc, sub_lane, q1, q2, q3, q4, s0, s2, s4, s6);
    const uint32_t half_idx = sub_lane >> 3;
    const uint32_t k = sub_lane & 7u;
    const float sum = dot_q6_k_unpacked_q8_1_dp4a(
        q1, q2, q3, q4, s0, s2, s4, s6, xq_blk8 + half_idx * 4u, k
    );
    return __half2float(d_h) * sum;
}

// Exact FP32 dot of 4 packed signed int8_t weights against float4 activation.
__device__ __forceinline__ float dot_s8x4_f4(int32_t q, float4 x) {
    const float w0 = static_cast<float>(static_cast<int8_t>(q & 0xFF));
    const float w1 = static_cast<float>(static_cast<int8_t>((q >> 8) & 0xFF));
    const float w2 = static_cast<float>(static_cast<int8_t>((q >> 16) & 0xFF));
    const float w3 = static_cast<float>(static_cast<int8_t>((q >> 24) & 0xFF));
    return fmaf(w0, x.x, fmaf(w1, x.y, fmaf(w2, x.z, w3 * x.w)));
}

// Exact FP32 dot of 16 unpacked Q6_K weights against float4 SMEM (zero activation quant error).
__device__ __forceinline__ float dot_q6_k_unpacked_f32(
    int32_t q1, int32_t q2, int32_t q3, int32_t q4,
    int32_t s0, int32_t s2, int32_t s4, int32_t s6,
    const float4* __restrict__ xh4,
    uint32_t k
) {
    return fmaf(static_cast<float>(s0), dot_s8x4_f4(q1, xh4[k]),
           fmaf(static_cast<float>(s2), dot_s8x4_f4(q2, xh4[8u + k]),
           fmaf(static_cast<float>(s4), dot_s8x4_f4(q3, xh4[16u + k]),
                static_cast<float>(s6) * dot_s8x4_f4(q4, xh4[24u + k]))));
}

// Unpack 4 packed unsigned 6-bit Q6_K words (each 4 bytes in [0..63]) + 4 int8 scales
// for one half-warp lane sub_lane in 0..15.
__device__ __forceinline__ void unpack_q6_k_halfwarp_u4(
    const uint8_t* __restrict__ ql,
    const uint8_t* __restrict__ qh,
    const int8_t* __restrict__ sc,
    uint32_t sub_lane,
    uint32_t& u1,
    uint32_t& u2,
    uint32_t& u3,
    uint32_t& u4,
    int32_t& s0,
    int32_t& s2,
    int32_t& s4,
    int32_t& s6
) {
    const uint32_t half_idx = sub_lane >> 3;
    const uint32_t k = sub_lane & 7u;
    const uint32_t is = k >> 2;

    const uint32_t* ql_p = reinterpret_cast<const uint32_t*>(ql + half_idx * 64u);
    const uint32_t* qh_p = reinterpret_cast<const uint32_t*>(qh + half_idx * 32u);
    const uint32_t* sc_p = reinterpret_cast<const uint32_t*>(sc + half_idx * 8u);

    const uint32_t lo0 = __ldg(&ql_p[k]);
    const uint32_t lo1 = __ldg(&ql_p[k + 8u]);
    const uint32_t h   = __ldg(&qh_p[k]);

    const uint32_t sc_lo = __ldg(&sc_p[0]);
    const uint32_t sc_hi = __ldg(&sc_p[1]);
    const uint32_t sh = is * 8u;
    s0 = static_cast<int32_t>(static_cast<int8_t>((sc_lo >> sh) & 0xFFu));
    s2 = static_cast<int32_t>(static_cast<int8_t>((sc_lo >> (16u + sh)) & 0xFFu));
    s4 = static_cast<int32_t>(static_cast<int8_t>((sc_hi >> sh) & 0xFFu));
    s6 = static_cast<int32_t>(static_cast<int8_t>((sc_hi >> (16u + sh)) & 0xFFu));

    u1 = (lo0 & 0x0F0F0F0Fu) | ((h & 0x03030303u) << 4);
    u2 = (lo1 & 0x0F0F0F0Fu) | (((h >> 2) & 0x03030303u) << 4);
    u3 = ((lo0 >> 4) & 0x0F0F0F0Fu) | (((h >> 4) & 0x03030303u) << 4);
    u4 = ((lo1 >> 4) & 0x0F0F0F0Fu) | (((h >> 6) & 0x03030303u) << 4);
}

// Convert 4 packed unsigned 6-bit weights u (each byte in [0..63]) into two exact signed __half2s
// ([-32..31]) using single-instruction __byte_perm + __hsub2 (zero I2F conversions).
__device__ __forceinline__ void q6_u4_to_h2_pair(uint32_t u, __half2& d0, __half2& d1) {
    const __half2 bias = __floats2half2_rn(1056.0f, 1056.0f);
    Half2U32 w0, w1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    w0.u32 = __byte_perm(u, 0x64646464u, 0x4140u);
    w1.u32 = __byte_perm(u, 0x64646464u, 0x4342u);
#else
    w0.u32 = (u & 0x0000003Fu) | ((u & 0x00003F00u) << 8) | 0x64006400u;
    w1.u32 = ((u >> 16) & 0x0000003Fu) | (((u >> 16) & 0x00003F00u) << 8) | 0x64006400u;
#endif
    d0 = __hsub2(w0.h2, bias);
    d1 = __hsub2(w1.h2, bias);
}

__device__ __forceinline__ float dot_h2_pair_u2(__half2 d0, __half2 d1, uint2 xv) {
    Half2U32 x0, x1;
    x0.u32 = xv.x;
    x1.u32 = xv.y;
    const __half2 p = __hfma2(d1, x1.h2, __hmul2(d0, x0.h2));
    const float2 pf = __half22float2(p);
    return pf.x + pf.y;
}

// Unpack 16 Q6_K weights directly into 8 signed __half2s + 4 FP32 scales for multi-token reuse.
__device__ __forceinline__ void unpack_q6_k_halfwarp_h2(
    const uint8_t* __restrict__ ql,
    const uint8_t* __restrict__ qh,
    const int8_t* __restrict__ sc,
    uint32_t sub_lane,
    __half2 w[8],
    float& s0,
    float& s2,
    float& s4,
    float& s6
) {
    uint32_t u1, u2, u3, u4;
    int32_t i0, i2, i4, i6;
    unpack_q6_k_halfwarp_u4(ql, qh, sc, sub_lane, u1, u2, u3, u4, i0, i2, i4, i6);
    q6_u4_to_h2_pair(u1, w[0], w[1]);
    q6_u4_to_h2_pair(u2, w[2], w[3]);
    q6_u4_to_h2_pair(u3, w[4], w[5]);
    q6_u4_to_h2_pair(u4, w[6], w[7]);
    s0 = static_cast<float>(i0);
    s2 = static_cast<float>(i2);
    s4 = static_cast<float>(i4);
    s6 = static_cast<float>(i6);
}

// Fast FP16-SMEM + FP32-accum dot of 16 unpacked Q6_K weights against 4 uint2 (16 halfs) in SMEM.
__device__ __forceinline__ float dot_q6_k_unpacked_h2(
    const __half2 w[8],
    float s0, float s2, float s4, float s6,
    const uint2* __restrict__ xh2,
    uint32_t k
) {
    return fmaf(s0, dot_h2_pair_u2(w[0], w[1], xh2[k]),
           fmaf(s2, dot_h2_pair_u2(w[2], w[3], xh2[8u + k]),
           fmaf(s4, dot_h2_pair_u2(w[4], w[5], xh2[16u + k]),
                s6 * dot_h2_pair_u2(w[6], w[7], xh2[24u + k]))));
}

// Single-token fast FP16-SMEM + FP32-accum Q6_K block partial dot for half-warp lane sub_lane.
__device__ __forceinline__ float dot_q6_k_h2_halfwarp(
    const uint8_t* __restrict__ ql,
    const uint8_t* __restrict__ qh,
    const int8_t* __restrict__ sc,
    __half d_h,
    const uint2* __restrict__ x_blk64,
    uint32_t sub_lane
) {
    __half2 w[8];
    float s0, s2, s4, s6;
    unpack_q6_k_halfwarp_h2(ql, qh, sc, sub_lane, w, s0, s2, s4, s6);
    const uint32_t half_idx = sub_lane >> 3;
    const uint32_t k = sub_lane & 7u;
    const float sum = dot_q6_k_unpacked_h2(w, s0, s2, s4, s6, x_blk64 + half_idx * 32u, k);
    return __half2float(d_h) * sum;
}

// Single-token exact FP32 Q6_K block partial dot for half-warp lane sub_lane in 0..15.
__device__ __forceinline__ float dot_q6_k_f32_halfwarp(
    const uint8_t* __restrict__ ql,
    const uint8_t* __restrict__ qh,
    const int8_t* __restrict__ sc,
    __half d_h,
    const float4* __restrict__ x_blk64,
    uint32_t sub_lane
) {
    int32_t q1, q2, q3, q4, s0, s2, s4, s6;
    unpack_q6_k_halfwarp(ql, qh, sc, sub_lane, q1, q2, q3, q4, s0, s2, s4, s6);
    const uint32_t half_idx = sub_lane >> 3;
    const uint32_t k = sub_lane & 7u;
    const float sum = dot_q6_k_unpacked_f32(
        q1, q2, q3, q4, s0, s2, s4, s6, x_blk64 + half_idx * 32u, k
    );
    return __half2float(d_h) * sum;
}

__device__ __forceinline__ __half2 lop3_unpack_q4_pair_bias(uint32_t w_shifted) {
    uint32_t r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    const uint32_t mask = 0x000F000Fu;
    const uint32_t base = 0x64006400u;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(w_shifted), "r"(mask), "r"(base));
#else
    r = (w_shifted & 0x000F000Fu) | 0x64006400u;
#endif
    Half2U32 hu;
    hu.u32 = r;
    const __half2 bias = __floats2half2_rn(1032.0f, 1032.0f);
    return __hsub2(hu.h2, bias);
}

__device__ __forceinline__ void unpack_cuda_q4_to_h2_16(uint4 qv, __half2 wh[16]) {
    const uint32_t ws[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t w = ws[g];
        wh[g * 4 + 0] = lop3_unpack_q4_pair_bias(w);
        wh[g * 4 + 1] = lop3_unpack_q4_pair_bias(w >> 4);
        wh[g * 4 + 2] = lop3_unpack_q4_pair_bias(w >> 8);
        wh[g * 4 + 3] = lop3_unpack_q4_pair_bias(w >> 12);
    }
}

__device__ __forceinline__ float dot_cuda_q4_unpacked_h2_f32(
    const __half2 wh[16],
    float d_w,
    const float* x_blk
) {
    const float4* x4 = reinterpret_cast<const float4*>(x_blk);
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const float4 v0 = x4[g * 2];
        const float4 v1 = x4[g * 2 + 1];
        const float2 p0 = __half22float2(wh[g * 4 + 0]);
        const float2 p1 = __half22float2(wh[g * 4 + 1]);
        const float2 p2 = __half22float2(wh[g * 4 + 2]);
        const float2 p3 = __half22float2(wh[g * 4 + 3]);
        acc0 = fmaf(p0.x, v0.x, acc0);
        acc1 = fmaf(p0.y, v0.y, acc1);
        acc2 = fmaf(p1.x, v0.z, acc2);
        acc3 = fmaf(p1.y, v0.w, acc3);
        acc0 = fmaf(p2.x, v1.x, acc0);
        acc1 = fmaf(p2.y, v1.y, acc1);
        acc2 = fmaf(p3.x, v1.z, acc2);
        acc3 = fmaf(p3.y, v1.w, acc3);
    }
    return d_w * ((acc0 + acc1) + (acc2 + acc3));
}

__device__ __forceinline__ float dot_cuda_q4_unpacked_h2_h2(
    const __half2 wh[16],
    float d_w,
    const __half2* x_h2_blk
) {
    const uint4* x8 = reinterpret_cast<const uint4*>(x_h2_blk);
    float acc = 0.0f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint4 xv = x8[g];
        Half2U32 h0, h1, h2, h3;
        h0.u32 = xv.x;
        h1.u32 = xv.y;
        h2.u32 = xv.z;
        h3.u32 = xv.w;
        const __half2 p0 = __hfma2(wh[g * 4 + 2], h2.h2, __hmul2(wh[g * 4 + 0], h0.h2));
        const __half2 p1 = __hfma2(wh[g * 4 + 3], h3.h2, __hmul2(wh[g * 4 + 1], h1.h2));
        const float2 f0 = __half22float2(p0);
        const float2 f1 = __half22float2(p1);
        acc += (f0.x + f0.y) + (f1.x + f1.y);
    }
    return d_w * acc;
}

__device__ __forceinline__ float dot_cuda_q4_block_smem_f32(
    uint4 qv,
    __half d_h,
    const float* x_blk
) {
    const float4* x4 = reinterpret_cast<const float4*>(x_blk);
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    const uint32_t ws[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t w = ws[g];
        const float4 v0 = x4[g * 2];
        const float4 v1 = x4[g * 2 + 1];
        const float2 p0 = __half22float2(lop3_unpack_q4_pair_bias(w));
        const float2 p1 = __half22float2(lop3_unpack_q4_pair_bias(w >> 4));
        const float2 p2 = __half22float2(lop3_unpack_q4_pair_bias(w >> 8));
        const float2 p3 = __half22float2(lop3_unpack_q4_pair_bias(w >> 12));
        acc0 = fmaf(p0.x, v0.x, acc0);
        acc1 = fmaf(p0.y, v0.y, acc1);
        acc2 = fmaf(p1.x, v0.z, acc2);
        acc3 = fmaf(p1.y, v0.w, acc3);
        acc0 = fmaf(p2.x, v1.x, acc0);
        acc1 = fmaf(p2.y, v1.y, acc1);
        acc2 = fmaf(p3.x, v1.z, acc2);
        acc3 = fmaf(p3.y, v1.w, acc3);
    }
    return __half2float(d_h) * ((acc0 + acc1) + (acc2 + acc3));
}

__device__ __forceinline__ float dot_cuda_q4_block_smem_h2(
    uint4 qv,
    __half d_h,
    const __half2* x_h2_blk
) {
    const uint4* x8 = reinterpret_cast<const uint4*>(x_h2_blk);
    float acc = 0.0f;
    const uint32_t ws[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t w = ws[g];
        const uint4 xv = x8[g];
        Half2U32 h0, h1, h2, h3;
        h0.u32 = xv.x;
        h1.u32 = xv.y;
        h2.u32 = xv.z;
        h3.u32 = xv.w;
        const __half2 p0 = __hfma2(
            lop3_unpack_q4_pair_bias(w >> 8), h2.h2,
            __hmul2(lop3_unpack_q4_pair_bias(w), h0.h2)
        );
        const __half2 p1 = __hfma2(
            lop3_unpack_q4_pair_bias(w >> 12), h3.h2,
            __hmul2(lop3_unpack_q4_pair_bias(w >> 4), h1.h2)
        );
        const float2 f0 = __half22float2(p0);
        const float2 f1 = __half22float2(p1);
        acc += (f0.x + f0.y) + (f1.x + f1.y);
    }
    return __half2float(d_h) * acc;
}

// Dual gate+up Q4_0 dot sharing a single 4x uint4 (64B) SMEM load of x_h2_blk
// with per-group 2-term __hfma2 -> FP32 accumulation (4x lower FP16 accumulation depth).
__device__ __forceinline__ void dot_cuda_q4_block_smem_h2_dual(
    uint4 qv_g,
    __half d_g,
    uint4 qv_u,
    __half d_u,
    const __half2* x_h2_blk,
    float& out_g,
    float& out_u
) {
    const uint4* x8 = reinterpret_cast<const uint4*>(x_h2_blk);
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    const uint32_t wg[4] = {qv_g.x, qv_g.y, qv_g.z, qv_g.w};
    const uint32_t wu[4] = {qv_u.x, qv_u.y, qv_u.z, qv_u.w};
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint4 xv = x8[g];
        Half2U32 h0, h1, h2, h3;
        h0.u32 = xv.x;
        h1.u32 = xv.y;
        h2.u32 = xv.z;
        h3.u32 = xv.w;
        const uint32_t g_w = wg[g];
        const __half2 pg0 = __hfma2(
            lop3_unpack_q4_pair_bias(g_w >> 8), h2.h2,
            __hmul2(lop3_unpack_q4_pair_bias(g_w), h0.h2)
        );
        const __half2 pg1 = __hfma2(
            lop3_unpack_q4_pair_bias(g_w >> 12), h3.h2,
            __hmul2(lop3_unpack_q4_pair_bias(g_w >> 4), h1.h2)
        );
        const float2 fg0 = __half22float2(pg0);
        const float2 fg1 = __half22float2(pg1);
        acc_g += (fg0.x + fg0.y) + (fg1.x + fg1.y);

        const uint32_t u_w = wu[g];
        const __half2 pu0 = __hfma2(
            lop3_unpack_q4_pair_bias(u_w >> 8), h2.h2,
            __hmul2(lop3_unpack_q4_pair_bias(u_w), h0.h2)
        );
        const __half2 pu1 = __hfma2(
            lop3_unpack_q4_pair_bias(u_w >> 12), h3.h2,
            __hmul2(lop3_unpack_q4_pair_bias(u_w >> 4), h1.h2)
        );
        const float2 fu0 = __half22float2(pu0);
        const float2 fu1 = __half22float2(pu1);
        acc_u += (fu0.x + fu0.y) + (fu1.x + fu1.y);
    }
    out_g += __half2float(d_g) * acc_g;
    out_u += __half2float(d_u) * acc_u;
}

__device__ __forceinline__ float dot_cuda_q4_block_ldg_h2(
    uint4 qv,
    __half d_h,
    const float* x_blk
) {
    const float4* x4 = reinterpret_cast<const float4*>(x_blk);
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    const uint32_t ws[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t w = ws[g];
        const float4 v0 = __ldg(&x4[g * 2]);
        const float4 v1 = __ldg(&x4[g * 2 + 1]);
        const float2 p0 = __half22float2(lop3_unpack_q4_pair_bias(w));
        const float2 p1 = __half22float2(lop3_unpack_q4_pair_bias(w >> 4));
        const float2 p2 = __half22float2(lop3_unpack_q4_pair_bias(w >> 8));
        const float2 p3 = __half22float2(lop3_unpack_q4_pair_bias(w >> 12));
        acc0 = fmaf(p0.x, v0.x, acc0);
        acc1 = fmaf(p0.y, v0.y, acc1);
        acc2 = fmaf(p1.x, v0.z, acc2);
        acc3 = fmaf(p1.y, v0.w, acc3);
        acc0 = fmaf(p2.x, v1.x, acc0);
        acc1 = fmaf(p2.y, v1.y, acc1);
        acc2 = fmaf(p3.x, v1.z, acc2);
        acc3 = fmaf(p3.y, v1.w, acc3);
    }
    return __half2float(d_h) * ((acc0 + acc1) + (acc2 + acc3));
}

__device__ __forceinline__ float gelu_tanh_f32(float x) {
    const float inner = LOOPY_SQRT_2_OVER_PI * (x + LOOPY_GELU_COEF * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

// Invalid softmax rows have inv_sum == 0, but NaN * 0 is still NaN.
// Map them to a zero-weight tie so argmax picks real expert indices
// instead of leaving its UINT32_MAX sentinel as a shared-memory offset.
__device__ __forceinline__ float loopy_router_prob(float ev, float inv_sum) {
    return fmaxf(ev * inv_sum, 0.0f);
}

__device__ __forceinline__ void warp_argmax(float& val, uint32_t& idx) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other_val = __shfl_xor_sync(0xFFFFFFFFu, val, offset);
        uint32_t other_idx = __shfl_xor_sync(0xFFFFFFFFu, idx, offset);
        if (other_val > val || (other_val == val && other_idx < idx)) {
            val = other_val;
            idx = other_idx;
        }
    }
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem_warp) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int n_warps = (blockDim.x + 31) >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) {
        smem_warp[warp] = val;
    }
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        total = (lane < n_warps) ? smem_warp[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) {
            smem_warp[0] = total;
        }
    }
    __syncthreads();
    const float res = smem_warp[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float block_reduce_max(float val, float* smem_warp) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int n_warps = (blockDim.x + 31) >> 5;
    val = warp_reduce_max(val);
    if (lane == 0) {
        smem_warp[warp] = val;
    }
    __syncthreads();
    float best = -INFINITY;
    if (warp == 0) {
        best = (lane < n_warps) ? smem_warp[lane] : -INFINITY;
        best = warp_reduce_max(best);
        if (lane == 0) {
            smem_warp[0] = best;
        }
    }
    __syncthreads();
    const float res = smem_warp[0];
    __syncthreads();
    return res;
}

// Raw GGML block dot helper matching crates/loopy-gguf/src/quant.rs exactly.
__device__ __forceinline__ float dot_raw_quant_row_thread(
    int qtype,
    const uint8_t* row_ptr,
    const float* x,
    uint32_t cols,
    uint32_t lane
) {
    float acc = 0.0f;
    if (qtype == LOOPY_QTYPE_F32) {
        const float* w = reinterpret_cast<const float*>(row_ptr);
        for (uint32_t i = lane; i < cols; i += 32) {
            acc = fmaf(w[i], x[i], acc);
        }
    } else if (qtype == LOOPY_QTYPE_F16) {
        const __half* w = reinterpret_cast<const __half*>(row_ptr);
        for (uint32_t i = lane; i < cols; i += 32) {
            acc = fmaf(__half2float(w[i]), x[i], acc);
        }
    } else if (qtype == LOOPY_QTYPE_BF16) {
        const uint16_t* w = reinterpret_cast<const uint16_t*>(row_ptr);
        for (uint32_t i = lane; i < cols; i += 32) {
            uint32_t bits = static_cast<uint32_t>(w[i]) << 16;
            float wf;
            memcpy(&wf, &bits, sizeof(float));
            acc = fmaf(wf, x[i], acc);
        }
    } else if (qtype == LOOPY_QTYPE_Q4_0) {
        const uint32_t nb = cols / 32;
        for (uint32_t b = lane; b < nb; b += 32) {
            const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 18;
            __half d_h;
            memcpy(&d_h, blk, 2);
            const float d = __half2float(d_h);
            const float* xv = x + b * 32;
            float sq = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                uint8_t byte = blk[2 + j];
                float q0 = static_cast<float>(static_cast<int>(byte & 0x0F) - 8);
                float q1 = static_cast<float>(static_cast<int>(byte >> 4) - 8);
                sq = fmaf(q0, xv[j], sq);
                sq = fmaf(q1, xv[j + 16], sq);
            }
            acc = fmaf(d, sq, acc);
        }
    } else if (qtype == LOOPY_QTYPE_Q8_0) {
        const uint32_t nb = cols / 32;
        for (uint32_t b = lane; b < nb; b += 32) {
            const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 34;
            __half d_h;
            memcpy(&d_h, blk, 2);
            const float d = __half2float(d_h);
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
            const float* xv = x + b * 32;
            float sq = 0.0f;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                sq = fmaf(static_cast<float>(qs[j]), xv[j], sq);
            }
            acc = fmaf(d, sq, acc);
        }
    } else if (qtype == LOOPY_QTYPE_Q4_K) {
        const uint32_t nb = cols / 256;
        for (uint32_t b = lane; b < nb; b += 32) {
            const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 144;
            __half dh, dmh;
            memcpy(&dh, blk, 2);
            memcpy(&dmh, blk + 2, 2);
            const float d = __half2float(dh);
            const float dmin = __half2float(dmh);
            const uint8_t* scales = blk + 4;
            const uint8_t* qs = blk + 16;
            const float* xv = x + b * 256;
            for (int g = 0; g < 4; ++g) {
                int is0 = g * 2;
                int is1 = g * 2 + 1;
                uint8_t sc0 = (is0 < 4) ? (scales[is0] & 63) : ((scales[is0 + 4] & 0x0F) | ((scales[is0 - 4] >> 6) << 4));
                uint8_t m0  = (is0 < 4) ? (scales[is0 + 4] & 63) : ((scales[is0 + 4] >> 4) | ((scales[is0] >> 6) << 4));
                uint8_t sc1 = (is1 < 4) ? (scales[is1] & 63) : ((scales[is1 + 4] & 0x0F) | ((scales[is1 - 4] >> 6) << 4));
                uint8_t m1  = (is1 < 4) ? (scales[is1 + 4] & 63) : ((scales[is1 + 4] >> 4) | ((scales[is1] >> 6) << 4));
                float d1 = d * sc0, min1 = dmin * m0;
                float d2 = d * sc1, min2 = dmin * m1;
                const uint8_t* qg = qs + g * 32;
                const float* yg = xv + g * 64;
                for (int l = 0; l < 32; ++l) {
                    uint8_t byte = qg[l];
                    acc = fmaf(d1 * static_cast<float>(byte & 0x0F) - min1, yg[l], acc);
                    acc = fmaf(d2 * static_cast<float>(byte >> 4) - min2, yg[32 + l], acc);
                }
            }
        }
    } else if (qtype == LOOPY_QTYPE_Q6_K) {
        const uint32_t nb = cols / 256;
        // Warp processes 1 block cooperatively across all 32 lanes (coalesced).
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 210;
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
            __half d_h;
            memcpy(&d_h, blk + 208, 2);
            const float d = __half2float(d_h);
            const float* xv = x + b * 256;
            const int is = lane >> 4;
#pragma unroll
            for (int half_idx = 0; half_idx < 2; ++half_idx) {
                const int n = half_idx * 128;
                const uint8_t* ql_p = ql + half_idx * 64;
                const uint8_t* qh_p = qh + half_idx * 32;
                const int8_t* sc_p = sc + half_idx * 8;
                uint8_t h = qh_p[lane];
                uint8_t lo0 = ql_p[lane];
                uint8_t lo1 = ql_p[lane + 32];
                int q1 = static_cast<int>((lo0 & 0x0F) | ((h & 0x03) << 4)) - 32;
                int q2 = static_cast<int>((lo1 & 0x0F) | (((h >> 2) & 0x03) << 4)) - 32;
                int q3 = static_cast<int>((lo0 >> 4) | (((h >> 4) & 0x03) << 4)) - 32;
                int q4 = static_cast<int>((lo1 >> 4) | (((h >> 6) & 0x03) << 4)) - 32;
                acc = fmaf(d * static_cast<float>(sc_p[is])     * static_cast<float>(q1), xv[n + lane], acc);
                acc = fmaf(d * static_cast<float>(sc_p[is + 2]) * static_cast<float>(q2), xv[n + lane + 32], acc);
                acc = fmaf(d * static_cast<float>(sc_p[is + 4]) * static_cast<float>(q3), xv[n + lane + 64], acc);
                acc = fmaf(d * static_cast<float>(sc_p[is + 6]) * static_cast<float>(q4), xv[n + lane + 96], acc);
            }
        }
    } else if (qtype == LOOPY_QTYPE_Q2_K) {
        const uint32_t nb = cols / 256;
        for (uint32_t b = lane; b < nb; b += 32) {
            const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 84;
            const uint8_t* scales = blk;
            const uint8_t* qs = blk + 16;
            __half dh, dmh;
            memcpy(&dh, blk + 80, 2);
            memcpy(&dmh, blk + 82, 2);
            const float d = __half2float(dh);
            const float dmin = __half2float(dmh);
            const float* xv = x + b * 256;
            for (int half_idx = 0; half_idx < 2; ++half_idx) {
                const uint8_t* q = qs + half_idx * 32;
                const float* yh = xv + half_idx * 128;
                int is = half_idx * 8;
                for (int g = 0; g < 4; ++g) {
                    int shift = g * 2;
                    const float* yg = yh + g * 32;
                    uint8_t sc0 = scales[is++];
                    float dl0 = d * static_cast<float>(sc0 & 0x0F);
                    float ml0 = dmin * static_cast<float>(sc0 >> 4);
                    for (int l = 0; l < 16; ++l) {
                        acc = fmaf(dl0 * static_cast<float>((q[l] >> shift) & 3) - ml0, yg[l], acc);
                    }
                    uint8_t sc1 = scales[is++];
                    float dl1 = d * static_cast<float>(sc1 & 0x0F);
                    float ml1 = dmin * static_cast<float>(sc1 >> 4);
                    for (int l = 0; l < 16; ++l) {
                        acc = fmaf(dl1 * static_cast<float>((q[16 + l] >> shift) & 3) - ml1, yg[16 + l], acc);
                    }
                }
            }
        }
    } else if (qtype == LOOPY_QTYPE_Q3_K) {
        const uint32_t nb = cols / 256;
        for (uint32_t b = lane; b < nb; b += 32) {
            const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 110;
            const uint8_t* hmask = blk;
            const uint8_t* qs = blk + 32;
            const uint8_t* sr = blk + 96;
            uint32_t a0, a1, tmp;
            memcpy(&a0, sr, 4);
            memcpy(&a1, sr + 4, 4);
            memcpy(&tmp, sr + 8, 4);
            uint32_t words[4] = {
                (a0 & 0x0F0F0F0Fu) | ((tmp & 0x03030303u) << 4),
                (a1 & 0x0F0F0F0Fu) | (((tmp >> 2) & 0x03030303u) << 4),
                ((a0 >> 4) & 0x0F0F0F0Fu) | (((tmp >> 4) & 0x03030303u) << 4),
                ((a1 >> 4) & 0x0F0F0F0Fu) | (((tmp >> 6) & 0x03030303u) << 4),
            };
            int8_t sc[16];
            for (int wi = 0; wi < 4; ++wi) {
                for (int bi = 0; bi < 4; ++bi) {
                    uint8_t byte = static_cast<uint8_t>((words[wi] >> (8 * bi)) & 0xFFu);
                    sc[wi * 4 + bi] = static_cast<int8_t>(byte);
                }
            }
            __half dh;
            memcpy(&dh, blk + 108, 2);
            const float d_all = __half2float(dh);
            const float* xv = x + b * 256;
            for (int half_idx = 0; half_idx < 2; ++half_idx) {
                const uint8_t* q = qs + half_idx * 32;
                const float* yh = xv + half_idx * 128;
                int is = half_idx * 8;
                for (int g = 0; g < 4; ++g) {
                    int shift = g * 2;
                    uint8_t m = static_cast<uint8_t>(1u << (half_idx * 4 + g));
                    const float* yg = yh + g * 32;
                    float dl0 = d_all * static_cast<float>(static_cast<int>(sc[is++]) - 32);
                    for (int l = 0; l < 16; ++l) {
                        int v = static_cast<int>((q[l] >> shift) & 3) - ((hmask[l] & m) ? 0 : 4);
                        acc = fmaf(dl0 * static_cast<float>(v), yg[l], acc);
                    }
                    float dl1 = d_all * static_cast<float>(static_cast<int>(sc[is++]) - 32);
                    for (int l = 0; l < 16; ++l) {
                        int v = static_cast<int>((q[16 + l] >> shift) & 3) - ((hmask[16 + l] & m) ? 0 : 4);
                        acc = fmaf(dl1 * static_cast<float>(v), yg[16 + l], acc);
                    }
                }
            }
        }
    }
    return acc;
}

__device__ __forceinline__ size_t raw_quant_row_bytes(int qtype, uint32_t cols) {
    switch (qtype) {
        case LOOPY_QTYPE_F32: return static_cast<size_t>(cols) * 4;
        case LOOPY_QTYPE_F16:
        case LOOPY_QTYPE_BF16: return static_cast<size_t>(cols) * 2;
        case LOOPY_QTYPE_Q4_0: return static_cast<size_t>(cols / 32) * 18;
        case LOOPY_QTYPE_Q8_0: return static_cast<size_t>(cols / 32) * 34;
        case LOOPY_QTYPE_Q4_K: return static_cast<size_t>(cols / 256) * 144;
        case LOOPY_QTYPE_Q6_K: return static_cast<size_t>(cols / 256) * 210;
        case LOOPY_QTYPE_Q2_K: return static_cast<size_t>(cols / 256) * 84;
        case LOOPY_QTYPE_Q3_K: return static_cast<size_t>(cols / 256) * 110;
        default: return 0;
    }
}

// Exact FP32 dot of 8 BF16s (packed in uint4) against two float4s.
__device__ __forceinline__ float qwen4_dot_bf16x8_f4(uint4 w, float4 x0, float4 x1) {
    float acc0 = fmaf(__uint_as_float(w.x << 16),          x0.x, 0.0f);
    float acc1 = fmaf(__uint_as_float(w.x & 0xFFFF0000u),  x0.y, 0.0f);
    acc0       = fmaf(__uint_as_float(w.y << 16),          x0.z, acc0);
    acc1       = fmaf(__uint_as_float(w.y & 0xFFFF0000u),  x0.w, acc1);
    acc0       = fmaf(__uint_as_float(w.z << 16),          x1.x, acc0);
    acc1       = fmaf(__uint_as_float(w.z & 0xFFFF0000u),  x1.y, acc1);
    acc0       = fmaf(__uint_as_float(w.w << 16),          x1.z, acc0);
    acc1       = fmaf(__uint_as_float(w.w & 0xFFFF0000u),  x1.w, acc1);
    return acc0 + acc1;
}

// 256-bit (32-byte) global cached weight load for sm_100+/sm_120 on CUDA 12.9+ / PTX 8.8+
// (emits LDG.E.256) and in-place 4x4 uint2 transpose across each 4-lane quad (sub = lane & 3u).
struct __align__(32) Qwen4U32x8 {
    uint2 u[4];
};

__device__ __forceinline__ Qwen4U32x8 qwen4_ldg256_u2x4(const void* ptr) {
    Qwen4U32x8 r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9))
    asm volatile(
        "ld.global.nc.v8.u32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(r.u[0].x), "=r"(r.u[0].y), "=r"(r.u[1].x), "=r"(r.u[1].y),
          "=r"(r.u[2].x), "=r"(r.u[2].y), "=r"(r.u[3].x), "=r"(r.u[3].y)
        : "l"(ptr)
    );
#else
    const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
    const uint4 a = __ldg(p4);
    const uint4 b = __ldg(p4 + 1);
    r.u[0] = make_uint2(a.x, a.y);
    r.u[1] = make_uint2(a.z, a.w);
    r.u[2] = make_uint2(b.x, b.y);
    r.u[3] = make_uint2(b.z, b.w);
#endif
    return r;
}

__device__ __forceinline__ uint2 qwen4_shfl_xor_u2(uint2 v, uint32_t lane_mask) {
    uint2 out;
    out.x = __shfl_xor_sync(0xffffffffu, v.x, lane_mask);
    out.y = __shfl_xor_sync(0xffffffffu, v.y, lane_mask);
    return out;
}

__device__ __forceinline__ void qwen4_xpose_quad_u2(Qwen4U32x8& r, uint32_t sub) {
    const bool odd1 = (sub & 1u) != 0u;
    const uint2 s0 = qwen4_shfl_xor_u2(odd1 ? r.u[0] : r.u[1], 1u);
    const uint2 s1 = qwen4_shfl_xor_u2(odd1 ? r.u[2] : r.u[3], 1u);
    if (odd1) {
        r.u[0] = s0;
        r.u[2] = s1;
    } else {
        r.u[1] = s0;
        r.u[3] = s1;
    }

    const bool hi2 = (sub & 2u) != 0u;
    const uint2 s2 = qwen4_shfl_xor_u2(hi2 ? r.u[0] : r.u[2], 2u);
    const uint2 s3 = qwen4_shfl_xor_u2(hi2 ? r.u[1] : r.u[3], 2u);
    if (hi2) {
        r.u[0] = s2;
        r.u[1] = s3;
    } else {
        r.u[2] = s2;
        r.u[3] = s3;
    }
}
