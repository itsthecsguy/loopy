// Inkling 2 340-CTA persistent single-token greedy decode megakernel.
//
// Runs embed -> all layer visits -> output mix -> LM head + argmax + step advance in one
// persistent kernel launch synchronized with a monotonic GPU-scoped epoch barrier, removing
// per-kernel launch overhead and keeping activations hot across CTAs via __ldcg reads.
// Compiled without --fmad=false (see crates/loopy-cuda/build.rs).
#include "inkling2_mega_api.h"
#include "inkling2_attn_api.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#define INK2M_THREADS 256u
#define INK2M_WARPS (INK2M_THREADS / 32u)
#define INK2M_NEG_INF (__int_as_float(0xff800000))
#define INK2M_MIX_SW (INK2M_WARPS * (INK2_MAX_STATES + 1u))
#define INK2M_TOPK_SCRATCH (2u * INK2_MAX_EXPERTS + 3u * INK2_MAX_TOPK)
#define INK2M_DOWN_ROWS 8u
#define INK2M_CTRL_FFN 3u
#define INK2M_BAD static_cast<int32_t>(cudaErrorInvalidValue)

static_assert(sizeof(Ink2MegaVisit) == 1368, "Ink2MegaVisit layout");
static_assert(sizeof(Ink2MegaArgs) == 608, "Ink2MegaArgs layout");

template <typename T>
static __host__ __device__ __forceinline__ T* mega_p(uint64_t v) {
    return reinterpret_cast<T*>(static_cast<uintptr_t>(v));
}

// Immutable weights and visit tables load via ld.global.nc (__ldg).
template <typename T>
static __device__ __forceinline__ T mega_ldw(const T* w_qs) {
    return __ldg(w_qs);
}

static __device__ __forceinline__ Ink2Mat mega_load_mat(const Ink2Mat* mp) {
    Ink2Mat m;
    m.qs = mega_ldw(&mp->qs);
    m.scales = mega_ldw(&mp->scales);
    m.row_scale = mega_ldw(&mp->row_scale);
    m.fmt = mega_ldw(&mp->fmt);
    m.n_rows = mega_ldw(&mp->n_rows);
    m.n_cols = mega_ldw(&mp->n_cols);
    m.pad = 0u;
    return m;
}

static __device__ __forceinline__ uint64_t mega_a_mixed(const Ink2MegaArgs& a, uint32_t i) {
    switch (i) {
        case 0u: return a.mixed[0];
        case 1u: return a.mixed[1];
        default: return a.mixed[2];
    }
}

static __device__ __forceinline__ uint64_t mega_a_u_in(const Ink2MegaArgs& a, uint32_t i) {
    switch (i) {
        case 0u: return a.u_in[0];
        case 1u: return a.u_in[1];
        default: return a.u_in[2];
    }
}

static __device__ __forceinline__ uint64_t mega_a_msg(const Ink2MegaArgs& a, uint32_t i) {
    switch (i) {
        case 0u: return a.msg[0];
        case 1u: return a.msg[1];
        case 2u: return a.msg[2];
        default: return a.msg[3];
    }
}

static __device__ __forceinline__ uint64_t mega_a_ctrl_g(const Ink2MegaArgs& a, uint32_t i) {
    switch (i) {
        case 0u: return a.ctrl_g[0];
        case 1u: return a.ctrl_g[1];
        case 2u: return a.ctrl_g[2];
        default: return a.ctrl_g[3];
    }
}

static __device__ __forceinline__ uint64_t mega_a_final_state(const Ink2MegaArgs& a, uint32_t i) {
    switch (i) {
        case 0u: return a.final_states[0];
        case 1u: return a.final_states[1];
        case 2u: return a.final_states[2];
        case 3u: return a.final_states[3];
        case 4u: return a.final_states[4];
        case 5u: return a.final_states[5];
        case 6u: return a.final_states[6];
        default: return a.final_states[7];
    }
}

// Cross-CTA activations/state written earlier in this launch or earlier steps load via __ldcg
// so per-SM L1 never serves stale lines across CTAs.
template <typename T>
static __device__ __forceinline__ T mega_ld_act(const T* p) {
    return __ldcg(p);
}

static __device__ __forceinline__ uint32_t mega_ld_acq_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.acquire.gpu.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

static __device__ __forceinline__ void mega_st_rel_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.global.release.gpu.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

// Grid-wide monotonic epoch barrier across resident CTAs. bar[0] is arrival count (0 at rest);
// bar[1] holds the monotonic generation epoch and is never reset inside the kernel.
static __device__ __forceinline__ void mega_barrier(uint32_t* bar, uint32_t& epoch) {
    __syncthreads();
    if (threadIdx.x == 0u) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        const uint32_t target = epoch + 1u;
        const uint32_t prev = atomicAdd(&bar[0], 1u);
        if (prev + 1u == gridDim.x) {
            bar[0] = 0u;
            mega_st_rel_u32(&bar[1], target);
        } else {
            while (static_cast<int32_t>(mega_ld_acq_u32(&bar[1]) - target) < 0) {
            }
        }
    }
    __syncthreads();
    epoch += 1u;
}

static __device__ __forceinline__ float mega_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

static __device__ __forceinline__ float mega_cta_sum(float part, float* s_w) {
    part = mega_warp_sum(part);
    if ((threadIdx.x & 31u) == 0u) s_w[threadIdx.x >> 5] = part;
    __syncthreads();
    float tot = s_w[0];
#pragma unroll
    for (uint32_t w = 1u; w < INK2M_WARPS; ++w) {
        tot = __fadd_rn(tot, s_w[w]);
    }
    __syncthreads();
    return tot;
}

static __device__ __forceinline__ float mega_group_sum(float v, uint32_t lpr) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t mask = (lpr >= 32u) ? 0xffffffffu : (((1u << lpr) - 1u) << (lane & ~(lpr - 1u)));
    for (uint32_t o = lpr >> 1; o > 0u; o >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(mask, v, o));
    }
    return v;
}

static __device__ __forceinline__ float mega_rms_inv(float ss, uint32_t n, float eps) {
    return __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(ss, static_cast<float>(n)), eps)));
}

static __device__ __forceinline__ float mega_sigmoid(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

static __device__ __forceinline__ float mega_ue4m3(uint32_t x) {
    const uint32_t e = (x >> 3) & 0xFu;
    const uint32_t m = x & 7u;
    const float sub = __fmul_rn(static_cast<float>(m), 1.953125e-3f);
    const float nrm = __uint_as_float(((e + 120u) << 23) | (m << 20));
    return e == 0u ? sub : nrm;
}

static __device__ __forceinline__ void mega_h8(uint4 r, float* w) {
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t u = k == 0u ? r.x : k == 1u ? r.y : k == 2u ? r.z : r.w;
        __half2 h2;
        memcpy(&h2, &u, 4u);
        const float2 f = __half22float2(h2);
        w[2u * k] = f.x;
        w[2u * k + 1u] = f.y;
    }
}

static __device__ __forceinline__ void mega_e2m1x8(uint32_t q, float* w) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        uint32_t h;
        asm("{\n\t.reg .b8 b;\n\tcvt.u8.u32 b, %1;\n\tcvt.rn.f16x2.e2m1x2 %0, b;\n\t}"
            : "=r"(h) : "r"(q >> (8u * k)));
        __half2 h2;
        memcpy(&h2, &h, 4u);
        const float2 f = __half22float2(h2);
        w[2u * k] = f.x;
        w[2u * k + 1u] = f.y;
    }
#else
    const uint32_t lo = q & 0x07070707u;
    const uint32_t hi = (q >> 4) & 0x07070707u;
    const uint32_t ylo = lo | (lo >> 4);
    const uint32_t yhi = hi | (hi >> 4);
    const uint32_t sel_lo = (ylo & 0xFFu) | ((ylo >> 8) & 0xFF00u);
    const uint32_t sel_hi = (yhi & 0xFFu) | ((yhi >> 8) & 0xFF00u);
    const uint32_t m_lo = __byte_perm(0x3E3C3800u, 0x46444240u, sel_lo) | ((q << 4) & 0x80808080u);
    const uint32_t m_hi = __byte_perm(0x3E3C3800u, 0x46444240u, sel_hi) | (q & 0x80808080u);
    const uint32_t h[4] = {
        __byte_perm(m_lo, m_hi, 0x4000u) & 0xFF00FF00u,
        __byte_perm(m_lo, m_hi, 0x5010u) & 0xFF00FF00u,
        __byte_perm(m_lo, m_hi, 0x6020u) & 0xFF00FF00u,
        __byte_perm(m_lo, m_hi, 0x7030u) & 0xFF00FF00u,
    };
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        __half2 h2;
        memcpy(&h2, &h[k], 4u);
        const float2 f = __half22float2(h2);
        w[2u * k] = f.x;
        w[2u * k + 1u] = f.y;
    }
#endif
}

static __device__ __forceinline__ float mega_dot8(const float* w, float4 x0, float4 x1) {
    float a = __fmul_rn(w[0], x0.x);
    float b = __fmul_rn(w[1], x0.y);
    a = fmaf(w[2], x0.z, a);
    b = fmaf(w[3], x0.w, b);
    a = fmaf(w[4], x1.x, a);
    b = fmaf(w[5], x1.y, b);
    a = fmaf(w[6], x1.z, a);
    b = fmaf(w[7], x1.w, b);
    return __fadd_rn(a, b);
}

#define MEGA_S8(u, sel) (__uint_as_float(__byte_perm((u), 0x4B000000u, (sel))) - 8388736.0f)

static __host__ __device__ __forceinline__ uint32_t mega_fmt_epu(uint32_t fmt) {
    return fmt == INK2_FMT_NVFP4 ? 32u : (fmt == INK2_FMT_Q8_0 ? 16u : 8u);
}

static __host__ __device__ __forceinline__ size_t mega_row_q_bytes(uint32_t fmt, uint32_t n_cols) {
    return fmt == INK2_FMT_F32 ? static_cast<size_t>(n_cols) * 4u
        : (fmt == INK2_FMT_BF16 ? static_cast<size_t>(n_cols) * 2u
        : (fmt == INK2_FMT_Q8_0 ? static_cast<size_t>(n_cols) : static_cast<size_t>(n_cols) / 2u));
}

static __host__ __device__ __forceinline__ size_t mega_row_s_bytes(uint32_t fmt, uint32_t n_cols) {
    return fmt == INK2_FMT_Q8_0 ? (static_cast<size_t>(n_cols) / 32u) * 2u
        : (fmt == INK2_FMT_NVFP4 ? static_cast<size_t>(n_cols) / 16u : 0u);
}

static __device__ __forceinline__ void mega_ldg256_u4x2(const void* w_qs, uint4& q0, uint4& q1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && \
    ((__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9))
    asm("ld.global.nc.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(q0.x), "=r"(q0.y), "=r"(q0.z), "=r"(q0.w),
          "=r"(q1.x), "=r"(q1.y), "=r"(q1.z), "=r"(q1.w)
        : "l"(w_qs));
#else
    const uint4* p4 = reinterpret_cast<const uint4*>(w_qs);
    q0 = __ldg(p4);
    q1 = __ldg(p4 + 1);
#endif
}

static __device__ __forceinline__ uint32_t mega_lpr_val(uint32_t fmt, uint32_t n_units, bool prefer_down16) {
    if (prefer_down16 && fmt == INK2_FMT_NVFP4 && n_units >= 16u) {
        return n_units <= 64u ? 8u : 16u;
    }
    for (uint32_t l = 32u; l >= 4u; l >>= 1) {
        if (n_units % l == 0u) return l;
    }
    return 32u;
}

static __device__ __forceinline__ float mega_nvfp4_unit(
    const uint4& q, uint32_t s, const float4* xp, float acc
) {
    float w0[8], w1[8], w2[8], w3[8];
    mega_e2m1x8(q.x, w0);
    mega_e2m1x8(q.y, w1);
    mega_e2m1x8(q.z, w2);
    mega_e2m1x8(q.w, w3);
    const float d0 = mega_ue4m3(s & 0xFFu);
    const float d1 = mega_ue4m3((s >> 8) & 0xFFu);
    const float p0 = __fadd_rn(mega_dot8(w0, xp[0], xp[1]), mega_dot8(w1, xp[2], xp[3]));
    acc = fmaf(d0, p0, acc);
    const float p1 = __fadd_rn(mega_dot8(w2, xp[4], xp[5]), mega_dot8(w3, xp[6], xp[7]));
    return fmaf(d1, p1, acc);
}

static __device__ __forceinline__ float mega_q8_unit(
    const uint4& q, uint32_t sh, const float4* xp, float acc
) {
    const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(sh)));
    const uint32_t u0 = q.x ^ 0x80808080u;
    const uint32_t u1 = q.y ^ 0x80808080u;
    const uint32_t u2 = q.z ^ 0x80808080u;
    const uint32_t u3 = q.w ^ 0x80808080u;
    float w0[8] = {
        MEGA_S8(u0, 0x7540u), MEGA_S8(u0, 0x7541u), MEGA_S8(u0, 0x7542u), MEGA_S8(u0, 0x7543u),
        MEGA_S8(u1, 0x7540u), MEGA_S8(u1, 0x7541u), MEGA_S8(u1, 0x7542u), MEGA_S8(u1, 0x7543u),
    };
    float w1[8] = {
        MEGA_S8(u2, 0x7540u), MEGA_S8(u2, 0x7541u), MEGA_S8(u2, 0x7542u), MEGA_S8(u2, 0x7543u),
        MEGA_S8(u3, 0x7540u), MEGA_S8(u3, 0x7541u), MEGA_S8(u3, 0x7542u), MEGA_S8(u3, 0x7543u),
    };
    const float p = __fadd_rn(mega_dot8(w0, xp[0], xp[1]), mega_dot8(w1, xp[2], xp[3]));
    return fmaf(d, p, acc);
}

// Dot product of one weight row [0..n_cols) with f32 activation vector xs[] staged in SMEM.
// xs holds elements [4*k..4*k+3] in xs[k].
static __device__ __forceinline__ float mega_row_dot_smem(
    const Ink2Mat& m, size_t row, const float4* xs, uint32_t sl, uint32_t lpr
) {
    const uint32_t epu = mega_fmt_epu(m.fmt);
    const uint32_t n_units = m.n_cols / epu;
    const size_t qb = mega_row_q_bytes(m.fmt, m.n_cols);
    const size_t sb = mega_row_s_bytes(m.fmt, m.n_cols);
    const uint8_t* rq = mega_p<const uint8_t>(m.qs) + row * qb;
    const uint8_t* rs = mega_p<const uint8_t>(m.scales) + row * sb;
    const bool aligned32 = (reinterpret_cast<uintptr_t>(rq) & 31u) == 0u && (n_units & 1u) == 0u;
    float acc = 0.0f;

    if (m.fmt == INK2_FMT_NVFP4) {
        const uint32_t n_pairs = n_units >> 1;
        if (aligned32 && (reinterpret_cast<uintptr_t>(rs) & 3u) == 0u) {
            const uint32_t* rs32 = reinterpret_cast<const uint32_t*>(rs);
            uint32_t p = sl;
            for (; p + lpr < n_pairs; p += 2u * lpr) {
                uint4 q0a, q0b, q1a, q1b;
                mega_ldg256_u4x2(rq + static_cast<size_t>(p) * 32u, q0a, q0b);
                const uint32_t s0 = mega_ldw(rs32 + p);
                mega_ldg256_u4x2(rq + static_cast<size_t>(p + lpr) * 32u, q1a, q1b);
                const uint32_t s1 = mega_ldw(rs32 + p + lpr);
                acc = mega_nvfp4_unit(q0a, s0 & 0xFFFFu, xs + p * 16u, acc);
                acc = mega_nvfp4_unit(q0b, s0 >> 16, xs + p * 16u + 8u, acc);
                acc = mega_nvfp4_unit(q1a, s1 & 0xFFFFu, xs + (p + lpr) * 16u, acc);
                acc = mega_nvfp4_unit(q1b, s1 >> 16, xs + (p + lpr) * 16u + 8u, acc);
            }
            if (p < n_pairs) {
                uint4 qa, qb_v;
                mega_ldg256_u4x2(rq + static_cast<size_t>(p) * 32u, qa, qb_v);
                const uint32_t s = mega_ldw(rs32 + p);
                acc = mega_nvfp4_unit(qa, s & 0xFFFFu, xs + p * 16u, acc);
                acc = mega_nvfp4_unit(qb_v, s >> 16, xs + p * 16u + 8u, acc);
            }
        } else {
            const uint4* rq4 = reinterpret_cast<const uint4*>(rq);
            const uint16_t* rs16 = reinterpret_cast<const uint16_t*>(rs);
            uint32_t u = sl;
            for (; u + lpr < n_units; u += 2u * lpr) {
                const uint4 q0 = mega_ldw(rq4 + u);
                const uint32_t s0 = mega_ldw(rs16 + u);
                const uint4 q1 = mega_ldw(rq4 + u + lpr);
                const uint32_t s1 = mega_ldw(rs16 + u + lpr);
                acc = mega_nvfp4_unit(q0, s0, xs + u * 8u, acc);
                acc = mega_nvfp4_unit(q1, s1, xs + (u + lpr) * 8u, acc);
            }
            if (u < n_units) {
                const uint4 q = mega_ldw(rq4 + u);
                const uint32_t s = mega_ldw(rs16 + u);
                acc = mega_nvfp4_unit(q, s, xs + u * 8u, acc);
            }
        }
    } else if (m.fmt == INK2_FMT_Q8_0) {
        const uint16_t* rs16 = reinterpret_cast<const uint16_t*>(rs);
        const uint32_t n_pairs = n_units >> 1;
        if (aligned32) {
            uint32_t p = sl;
            for (; p + lpr < n_pairs; p += 2u * lpr) {
                uint4 q0a, q0b, q1a, q1b;
                mega_ldg256_u4x2(rq + static_cast<size_t>(p) * 32u, q0a, q0b);
                const uint32_t s0 = mega_ldw(rs16 + p);
                mega_ldg256_u4x2(rq + static_cast<size_t>(p + lpr) * 32u, q1a, q1b);
                const uint32_t s1 = mega_ldw(rs16 + p + lpr);
                acc = mega_q8_unit(q0a, s0, xs + p * 8u, acc);
                acc = mega_q8_unit(q0b, s0, xs + p * 8u + 4u, acc);
                acc = mega_q8_unit(q1a, s1, xs + (p + lpr) * 8u, acc);
                acc = mega_q8_unit(q1b, s1, xs + (p + lpr) * 8u + 4u, acc);
            }
            if (p < n_pairs) {
                uint4 qa, qb_v;
                mega_ldg256_u4x2(rq + static_cast<size_t>(p) * 32u, qa, qb_v);
                const uint32_t s = mega_ldw(rs16 + p);
                acc = mega_q8_unit(qa, s, xs + p * 8u, acc);
                acc = mega_q8_unit(qb_v, s, xs + p * 8u + 4u, acc);
            }
        } else {
            const uint4* rq4 = reinterpret_cast<const uint4*>(rq);
            uint32_t u = sl;
            for (; u + lpr < n_units; u += 2u * lpr) {
                const uint4 q0 = mega_ldw(rq4 + u);
                const uint32_t s0 = mega_ldw(rs16 + (u >> 1));
                const uint4 q1 = mega_ldw(rq4 + u + lpr);
                const uint32_t s1 = mega_ldw(rs16 + ((u + lpr) >> 1));
                acc = mega_q8_unit(q0, s0, xs + u * 4u, acc);
                acc = mega_q8_unit(q1, s1, xs + (u + lpr) * 4u, acc);
            }
            if (u < n_units) {
                const uint4 q = mega_ldw(rq4 + u);
                const uint32_t s = mega_ldw(rs16 + (u >> 1));
                acc = mega_q8_unit(q, s, xs + u * 4u, acc);
            }
        }
    } else if (m.fmt == INK2_FMT_BF16) {
        if (aligned32) {
            const uint32_t n_pairs = n_units >> 1;
            auto bf16_acc = [](const uint4& q, const float4* xp, float a) {
                const float w[8] = {
                    __uint_as_float(q.x << 16), __uint_as_float(q.x & 0xFFFF0000u),
                    __uint_as_float(q.y << 16), __uint_as_float(q.y & 0xFFFF0000u),
                    __uint_as_float(q.z << 16), __uint_as_float(q.z & 0xFFFF0000u),
                    __uint_as_float(q.w << 16), __uint_as_float(q.w & 0xFFFF0000u),
                };
                return __fadd_rn(a, mega_dot8(w, xp[0], xp[1]));
            };
            uint32_t p = sl;
            for (; p + lpr < n_pairs; p += 2u * lpr) {
                uint4 q0a, q0b, q1a, q1b;
                mega_ldg256_u4x2(rq + static_cast<size_t>(p) * 32u, q0a, q0b);
                mega_ldg256_u4x2(rq + static_cast<size_t>(p + lpr) * 32u, q1a, q1b);
                acc = bf16_acc(q0a, xs + p * 4u, acc);
                acc = bf16_acc(q0b, xs + p * 4u + 2u, acc);
                acc = bf16_acc(q1a, xs + (p + lpr) * 4u, acc);
                acc = bf16_acc(q1b, xs + (p + lpr) * 4u + 2u, acc);
            }
            if (p < n_pairs) {
                uint4 qa, qb_v;
                mega_ldg256_u4x2(rq + static_cast<size_t>(p) * 32u, qa, qb_v);
                acc = bf16_acc(qa, xs + p * 4u, acc);
                acc = bf16_acc(qb_v, xs + p * 4u + 2u, acc);
            }
        } else {
            for (uint32_t u = sl; u < n_units; u += lpr) {
                const uint4 q = mega_ldw(reinterpret_cast<const uint4*>(rq) + u);
                const float w[8] = {
                    __uint_as_float(q.x << 16), __uint_as_float(q.x & 0xFFFF0000u),
                    __uint_as_float(q.y << 16), __uint_as_float(q.y & 0xFFFF0000u),
                    __uint_as_float(q.z << 16), __uint_as_float(q.z & 0xFFFF0000u),
                    __uint_as_float(q.w << 16), __uint_as_float(q.w & 0xFFFF0000u),
                };
                const float4* xp = xs + u * 2u;
                acc = __fadd_rn(acc, mega_dot8(w, xp[0], xp[1]));
            }
        }
    } else {
        const bool f32_aligned32 = (reinterpret_cast<uintptr_t>(rq) & 31u) == 0u;
        for (uint32_t u = sl; u < n_units; u += lpr) {
            const uint8_t* rp = rq + static_cast<size_t>(u) * 32u;
            uint4 ua, ub;
            if (f32_aligned32) {
                mega_ldg256_u4x2(rp, ua, ub);
            } else {
                const uint4* fq = reinterpret_cast<const uint4*>(rp);
                ua = mega_ldw(fq);
                ub = mega_ldw(fq + 1u);
            }
            const float w[8] = {
                __uint_as_float(ua.x), __uint_as_float(ua.y), __uint_as_float(ua.z), __uint_as_float(ua.w),
                __uint_as_float(ub.x), __uint_as_float(ub.y), __uint_as_float(ub.z), __uint_as_float(ub.w),
            };
            const float4* xp = xs + u * 2u;
            acc = __fadd_rn(acc, mega_dot8(w, xp[0], xp[1]));
        }
    }
    const float sum = mega_group_sum(acc, lpr);
    if (m.row_scale != 0u) {
        return __fmul_rn(sum, mega_ldw(mega_p<const float>(m.row_scale) + row));
    }
    return sum;
}

static __device__ __forceinline__ void mega_row_dot_pair_smem(
    const Ink2Mat& m, size_t row_a, size_t row_b, const float4* xs, uint32_t sl, uint32_t lpr,
    float& out_a, float& out_b
) {
    if (m.fmt != INK2_FMT_NVFP4 && m.fmt != INK2_FMT_Q8_0) {
        out_a = mega_row_dot_smem(m, row_a, xs, sl, lpr);
        out_b = mega_row_dot_smem(m, row_b, xs, sl, lpr);
        return;
    }
    const uint32_t epu = mega_fmt_epu(m.fmt);
    const uint32_t n_units = m.n_cols / epu;
    const size_t qb = mega_row_q_bytes(m.fmt, m.n_cols);
    const size_t sb = mega_row_s_bytes(m.fmt, m.n_cols);
    const uint8_t* rqa_b = mega_p<const uint8_t>(m.qs) + row_a * qb;
    const uint8_t* rsa_b = mega_p<const uint8_t>(m.scales) + row_a * sb;
    const uint8_t* rqb_b = mega_p<const uint8_t>(m.qs) + row_b * qb;
    const uint8_t* rsb_b = mega_p<const uint8_t>(m.scales) + row_b * sb;
    const bool aligned32 = ((reinterpret_cast<uintptr_t>(rqa_b) | reinterpret_cast<uintptr_t>(rqb_b)) & 31u) == 0u
        && (n_units & 1u) == 0u;
    float acc_a = 0.0f;
    float acc_b = 0.0f;
    if (m.fmt == INK2_FMT_NVFP4) {
        const uint32_t n_pairs = n_units >> 1;
        if (aligned32 && ((reinterpret_cast<uintptr_t>(rsa_b) | reinterpret_cast<uintptr_t>(rsb_b)) & 3u) == 0u) {
            const uint32_t* rsa32 = reinterpret_cast<const uint32_t*>(rsa_b);
            const uint32_t* rsb32 = reinterpret_cast<const uint32_t*>(rsb_b);
            uint32_t p = sl;
            for (; p + lpr < n_pairs; p += 2u * lpr) {
                uint4 q0aa, q0ab, q0ba, q0bb, q1aa, q1ab, q1ba, q1bb;
                mega_ldg256_u4x2(rqa_b + static_cast<size_t>(p) * 32u, q0aa, q0ab);
                mega_ldg256_u4x2(rqb_b + static_cast<size_t>(p) * 32u, q0ba, q0bb);
                const uint32_t s0a = mega_ldw(rsa32 + p);
                const uint32_t s0b = mega_ldw(rsb32 + p);
                mega_ldg256_u4x2(rqa_b + static_cast<size_t>(p + lpr) * 32u, q1aa, q1ab);
                mega_ldg256_u4x2(rqb_b + static_cast<size_t>(p + lpr) * 32u, q1ba, q1bb);
                const uint32_t s1a = mega_ldw(rsa32 + p + lpr);
                const uint32_t s1b = mega_ldw(rsb32 + p + lpr);
                const float4* xp0 = xs + p * 16u;
                acc_a = mega_nvfp4_unit(q0aa, s0a & 0xFFFFu, xp0, acc_a);
                acc_b = mega_nvfp4_unit(q0ba, s0b & 0xFFFFu, xp0, acc_b);
                acc_a = mega_nvfp4_unit(q0ab, s0a >> 16, xp0 + 8u, acc_a);
                acc_b = mega_nvfp4_unit(q0bb, s0b >> 16, xp0 + 8u, acc_b);
                const float4* xp1 = xs + (p + lpr) * 16u;
                acc_a = mega_nvfp4_unit(q1aa, s1a & 0xFFFFu, xp1, acc_a);
                acc_b = mega_nvfp4_unit(q1ba, s1b & 0xFFFFu, xp1, acc_b);
                acc_a = mega_nvfp4_unit(q1ab, s1a >> 16, xp1 + 8u, acc_a);
                acc_b = mega_nvfp4_unit(q1bb, s1b >> 16, xp1 + 8u, acc_b);
            }
            if (p < n_pairs) {
                uint4 qaa, qab, qba, qbb;
                mega_ldg256_u4x2(rqa_b + static_cast<size_t>(p) * 32u, qaa, qab);
                mega_ldg256_u4x2(rqb_b + static_cast<size_t>(p) * 32u, qba, qbb);
                const uint32_t sa = mega_ldw(rsa32 + p);
                const uint32_t sb_v = mega_ldw(rsb32 + p);
                const float4* xp = xs + p * 16u;
                acc_a = mega_nvfp4_unit(qaa, sa & 0xFFFFu, xp, acc_a);
                acc_b = mega_nvfp4_unit(qba, sb_v & 0xFFFFu, xp, acc_b);
                acc_a = mega_nvfp4_unit(qab, sa >> 16, xp + 8u, acc_a);
                acc_b = mega_nvfp4_unit(qbb, sb_v >> 16, xp + 8u, acc_b);
            }
        } else {
            const uint4* rqa = reinterpret_cast<const uint4*>(rqa_b);
            const uint16_t* rsa = reinterpret_cast<const uint16_t*>(rsa_b);
            const uint4* rqb = reinterpret_cast<const uint4*>(rqb_b);
            const uint16_t* rsb = reinterpret_cast<const uint16_t*>(rsb_b);
            for (uint32_t u = sl; u < n_units; u += lpr) {
                const uint4 qa = mega_ldw(rqa + u);
                const uint32_t sa = mega_ldw(rsa + u);
                const uint4 qb_v = mega_ldw(rqb + u);
                const uint32_t sb_v = mega_ldw(rsb + u);
                const float4* xp = xs + u * 8u;
                acc_a = mega_nvfp4_unit(qa, sa, xp, acc_a);
                acc_b = mega_nvfp4_unit(qb_v, sb_v, xp, acc_b);
            }
        }
    } else {
        const uint16_t* rsa = reinterpret_cast<const uint16_t*>(rsa_b);
        const uint16_t* rsb = reinterpret_cast<const uint16_t*>(rsb_b);
        const uint32_t n_pairs = n_units >> 1;
        if (aligned32) {
            uint32_t p = sl;
            for (; p + lpr < n_pairs; p += 2u * lpr) {
                uint4 q0aa, q0ab, q0ba, q0bb, q1aa, q1ab, q1ba, q1bb;
                mega_ldg256_u4x2(rqa_b + static_cast<size_t>(p) * 32u, q0aa, q0ab);
                mega_ldg256_u4x2(rqb_b + static_cast<size_t>(p) * 32u, q0ba, q0bb);
                const uint32_t s0a = mega_ldw(rsa + p);
                const uint32_t s0b = mega_ldw(rsb + p);
                mega_ldg256_u4x2(rqa_b + static_cast<size_t>(p + lpr) * 32u, q1aa, q1ab);
                mega_ldg256_u4x2(rqb_b + static_cast<size_t>(p + lpr) * 32u, q1ba, q1bb);
                const uint32_t s1a = mega_ldw(rsa + p + lpr);
                const uint32_t s1b = mega_ldw(rsb + p + lpr);
                const float4* xp0 = xs + p * 8u;
                acc_a = mega_q8_unit(q0aa, s0a, xp0, acc_a);
                acc_b = mega_q8_unit(q0ba, s0b, xp0, acc_b);
                acc_a = mega_q8_unit(q0ab, s0a, xp0 + 4u, acc_a);
                acc_b = mega_q8_unit(q0bb, s0b, xp0 + 4u, acc_b);
                const float4* xp1 = xs + (p + lpr) * 8u;
                acc_a = mega_q8_unit(q1aa, s1a, xp1, acc_a);
                acc_b = mega_q8_unit(q1ba, s1b, xp1, acc_b);
                acc_a = mega_q8_unit(q1ab, s1a, xp1 + 4u, acc_a);
                acc_b = mega_q8_unit(q1bb, s1b, xp1 + 4u, acc_b);
            }
            if (p < n_pairs) {
                uint4 qaa, qab, qba, qbb;
                mega_ldg256_u4x2(rqa_b + static_cast<size_t>(p) * 32u, qaa, qab);
                mega_ldg256_u4x2(rqb_b + static_cast<size_t>(p) * 32u, qba, qbb);
                const uint32_t sa = mega_ldw(rsa + p);
                const uint32_t sb_v = mega_ldw(rsb + p);
                const float4* xp = xs + p * 8u;
                acc_a = mega_q8_unit(qaa, sa, xp, acc_a);
                acc_b = mega_q8_unit(qba, sb_v, xp, acc_b);
                acc_a = mega_q8_unit(qab, sa, xp + 4u, acc_a);
                acc_b = mega_q8_unit(qbb, sb_v, xp + 4u, acc_b);
            }
        } else {
            const uint4* rqa = reinterpret_cast<const uint4*>(rqa_b);
            const uint4* rqb = reinterpret_cast<const uint4*>(rqb_b);
            for (uint32_t u = sl; u < n_units; u += lpr) {
                const uint4 qa = mega_ldw(rqa + u);
                const uint32_t sa = mega_ldw(rsa + (u >> 1));
                const uint4 qb_v = mega_ldw(rqb + u);
                const uint32_t sb_v = mega_ldw(rsb + (u >> 1));
                const float4* xp = xs + u * 4u;
                acc_a = mega_q8_unit(qa, sa, xp, acc_a);
                acc_b = mega_q8_unit(qb_v, sb_v, xp, acc_b);
            }
        }
    }
    const float sum_a = mega_group_sum(acc_a, lpr);
    const float sum_b = mega_group_sum(acc_b, lpr);
    if (m.row_scale != 0u) {
        const float* rsc = mega_p<const float>(m.row_scale);
        out_a = __fmul_rn(sum_a, mega_ldw(rsc + row_a));
        out_b = __fmul_rn(sum_b, mega_ldw(rsc + row_b));
    } else {
        out_a = sum_a;
        out_b = sum_b;
    }
}

// Loads x[0..d) with optional RMS norm + gamma into float4* xs in SMEM and returns inv.
static __device__ __forceinline__ float mega_stage_norm(
    uint64_t x_ptr, uint64_t gamma_ptr, uint32_t d, float eps, float* s_w, float4* xs
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t n4 = d / 4u;
    const float4* xp = mega_p<const float4>(x_ptr);
    float inv = 1.0f;
    if (gamma_ptr != 0u) {
        float ss = 0.0f;
        for (uint32_t i = tid; i < n4; i += INK2M_THREADS) {
            const float4 v = mega_ld_act(xp + i);
            ss = fmaf(v.x, v.x, ss);
            ss = fmaf(v.y, v.y, ss);
            ss = fmaf(v.z, v.z, ss);
            ss = fmaf(v.w, v.w, ss);
            xs[i] = v;
        }
        inv = mega_rms_inv(mega_cta_sum(ss, s_w), d, eps);
        const float4* gp = mega_p<const float4>(gamma_ptr);
        for (uint32_t i = tid; i < n4; i += INK2M_THREADS) {
            float4 v = xs[i];
            const float4 g = mega_ldw(gp + i);
            v.x = __fmul_rn(__fmul_rn(v.x, inv), g.x);
            v.y = __fmul_rn(__fmul_rn(v.y, inv), g.y);
            v.z = __fmul_rn(__fmul_rn(v.z, inv), g.z);
            v.w = __fmul_rn(__fmul_rn(v.w, inv), g.w);
            xs[i] = v;
        }
    } else {
        for (uint32_t i = tid; i < n4; i += INK2M_THREADS) {
            xs[i] = mega_ld_act(xp + i);
        }
    }
    __syncthreads();
    return inv;
}

static __device__ __forceinline__ float4 mega_mix_load_val4(
    const uint64_t* s_states, uint32_t n_states, const float4* cur4, float inv, uint32_t i, const float* s_p
) {
    const float4 cv = mega_ld_act(cur4 + i);
    const float wc = s_p[n_states];
    float ox = __fmul_rn(wc, __fmul_rn(cv.x, inv));
    float oy = __fmul_rn(wc, __fmul_rn(cv.y, inv));
    float oz = __fmul_rn(wc, __fmul_rn(cv.z, inv));
    float ow = __fmul_rn(wc, __fmul_rn(cv.w, inv));
#pragma unroll
    for (uint32_t s = 0u; s < INK2_MAX_STATES; ++s) {
        if (s < n_states) {
            const float ws = s_p[s];
            const float4 sv = mega_ld_act(mega_p<const float4>(s_states[s]) + i);
            ox = fmaf(ws, sv.x, ox);
            oy = fmaf(ws, sv.y, oy);
            oz = fmaf(ws, sv.z, oz);
            ow = fmaf(ws, sv.w, ow);
        }
    }
    return make_float4(ox, oy, oz, ow);
}

static __device__ __forceinline__ void mega_stage_ctrl_in(
    uint64_t cur_ptr, uint64_t msg_ptr, uint32_t d, float* s_w, float4* xs
) {
    const uint32_t tid = threadIdx.x;
    const float4* cp = mega_p<const float4>(cur_ptr);
    const float4* mp = mega_p<const float4>(msg_ptr);
    const uint32_t n4 = d / 4u;
    float pc = 0.0f;
    float pm = 0.0f;
    for (uint32_t i = tid; i < n4; i += INK2M_THREADS) {
        const float4 vc = mega_ld_act(cp + i);
        const float4 vm = mega_ld_act(mp + i);
        pc = fmaf(vc.x, vc.x, fmaf(vc.y, vc.y, fmaf(vc.z, vc.z, fmaf(vc.w, vc.w, pc))));
        pm = fmaf(vm.x, vm.x, fmaf(vm.y, vm.y, fmaf(vm.z, vm.z, fmaf(vm.w, vm.w, pm))));
        xs[i] = vc;
        xs[n4 + i] = vm;
    }
    const float inv_c = mega_rms_inv(mega_cta_sum(pc, s_w), d, 1e-6f);
    const float inv_m = mega_rms_inv(mega_cta_sum(pm, s_w), d, 1e-6f);
    for (uint32_t i = tid; i < n4; i += INK2M_THREADS) {
        float4 vc = xs[i];
        vc.x = __fmul_rn(vc.x, inv_c); vc.y = __fmul_rn(vc.y, inv_c);
        vc.z = __fmul_rn(vc.z, inv_c); vc.w = __fmul_rn(vc.w, inv_c);
        xs[i] = vc;
        float4 vm = xs[n4 + i];
        vm.x = __fmul_rn(vm.x, inv_m); vm.y = __fmul_rn(vm.y, inv_m);
        vm.z = __fmul_rn(vm.z, inv_m); vm.w = __fmul_rn(vm.w, inv_m);
        xs[n4 + i] = vm;
    }
    __syncthreads();
}

static __device__ __noinline__ void mega_run_mix(
    const uint64_t* s_states, uint32_t n_states, uint64_t cur_ptr, uint64_t query_ptr,
    uint64_t out_ptr, uint64_t push_ptr, uint64_t gamma_ptr, uint32_t d, float eps_post,
    float* s_w, float* s_p
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t n4 = d / 4u;
    const float4* cur4 = mega_p<const float4>(cur_ptr);
    float ss = 0.0f;
    for (uint32_t i = tid; i < n4; i += INK2M_THREADS) {
        const float4 v = mega_ld_act(cur4 + i);
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
    const float ss_cur = mega_cta_sum(ss, s_w);
    const float inv = mega_rms_inv(ss_cur, d, 1e-6f);
    if (push_ptr != 0u) {
        float4* push4 = mega_p<float4>(push_ptr);
        for (uint32_t i = tid; i < n4; i += INK2M_THREADS) {
            const float4 v = mega_ld_act(cur4 + i);
            push4[i] = make_float4(__fmul_rn(v.x, inv), __fmul_rn(v.y, inv), __fmul_rn(v.z, inv), __fmul_rn(v.w, inv));
        }
    }
    float4* out4 = mega_p<float4>(out_ptr);
    const float4* gamma4 = mega_p<const float4>(gamma_ptr);
    if (query_ptr == 0u) {
        const float inv_post = mega_rms_inv(ss_cur, d, eps_post);
        for (uint32_t i = tid; i < n4; i += INK2M_THREADS) {
            const float4 v = mega_ld_act(cur4 + i);
            if (gamma4 != nullptr) {
                const float4 g = mega_ldw(gamma4 + i);
                out4[i] = make_float4(
                    __fmul_rn(__fmul_rn(v.x, inv_post), g.x),
                    __fmul_rn(__fmul_rn(v.y, inv_post), g.y),
                    __fmul_rn(__fmul_rn(v.z, inv_post), g.z),
                    __fmul_rn(__fmul_rn(v.w, inv_post), g.w)
                );
            } else {
                out4[i] = v;
            }
        }
        return;
    }

    const float4* query4 = mega_p<const float4>(query_ptr);
    float dp[INK2_MAX_STATES + 1u];
#pragma unroll
    for (uint32_t s = 0u; s <= INK2_MAX_STATES; ++s) dp[s] = 0.0f;
    for (uint32_t i = tid; i < n4; i += INK2M_THREADS) {
        const float4 cv = mega_ld_act(cur4 + i);
        const float4 q = mega_ldw(query4 + i);
        const float xc_x = __fmul_rn(cv.x, inv);
        const float xc_y = __fmul_rn(cv.y, inv);
        const float xc_z = __fmul_rn(cv.z, inv);
        const float xc_w = __fmul_rn(cv.w, inv);
#pragma unroll
        for (uint32_t s = 0u; s <= INK2_MAX_STATES; ++s) {
            if (s < n_states) {
                const float4 sv = mega_ld_act(mega_p<const float4>(s_states[s]) + i);
                dp[s] = fmaf(sv.x, q.x, fmaf(sv.y, q.y, fmaf(sv.z, q.z, fmaf(sv.w, q.w, dp[s]))));
            } else if (s == n_states) {
                dp[s] = fmaf(xc_x, q.x, fmaf(xc_y, q.y, fmaf(xc_z, q.z, fmaf(xc_w, q.w, dp[s]))));
            }
        }
    }
#pragma unroll
    for (uint32_t s = 0u; s <= INK2_MAX_STATES; ++s) {
        if (s <= n_states) {
            const float r = mega_warp_sum(dp[s]);
            if (lane == 0u) s_w[s * INK2M_WARPS + warp] = r;
        }
    }
    __syncthreads();
    const float inv_sqrt_d = __fdiv_rn(1.0f, sqrtf(static_cast<float>(d)));
    if (tid == 0u) {
        float m = INK2M_NEG_INF;
        for (uint32_t s = 0u; s <= n_states; ++s) {
            float tot = s_w[s * INK2M_WARPS];
            for (uint32_t w = 1u; w < INK2M_WARPS; ++w) tot = __fadd_rn(tot, s_w[s * INK2M_WARPS + w]);
            const float val = __fmul_rn(tot, inv_sqrt_d);
            s_p[s] = val;
            m = fmaxf(m, val);
        }
        float sum = 0.0f;
        for (uint32_t s = 0u; s <= n_states; ++s) {
            const float ev = expf(__fsub_rn(s_p[s], m));
            s_p[s] = ev;
            sum = __fadd_rn(sum, ev);
        }
        const float inv_sum = __fdiv_rn(1.0f, sum);
        for (uint32_t s = 0u; s <= n_states; ++s) s_p[s] = __fmul_rn(s_p[s], inv_sum);
    }
    __syncthreads();
    if (gamma4 == nullptr) {
        for (uint32_t i = tid; i < n4; i += INK2M_THREADS) {
            out4[i] = mega_mix_load_val4(s_states, n_states, cur4, inv, i, s_p);
        }
    } else {
        float part2 = 0.0f;
        for (uint32_t i = tid; i < n4; i += INK2M_THREADS) {
            const float4 v = mega_mix_load_val4(s_states, n_states, cur4, inv, i, s_p);
            out4[i] = v;
            part2 = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, part2))));
        }
        const float inv2 = mega_rms_inv(mega_cta_sum(part2, s_w), d, eps_post);
        for (uint32_t i = tid; i < n4; i += INK2M_THREADS) {
            const float4 v = out4[i];
            const float4 g = mega_ldw(gamma4 + i);
            out4[i] = make_float4(
                __fmul_rn(__fmul_rn(v.x, inv2), g.x),
                __fmul_rn(__fmul_rn(v.y, inv2), g.y),
                __fmul_rn(__fmul_rn(v.z, inv2), g.z),
                __fmul_rn(__fmul_rn(v.w, inv2), g.w)
            );
        }
    }
}

static __device__ __forceinline__ float mega_ctrl_w(const Ink2Mat& m, uint32_t r, uint32_t c) {
    const size_t i = static_cast<size_t>(r) * m.n_cols + c;
    if (m.fmt == INK2_FMT_BF16) {
        return __uint_as_float(static_cast<uint32_t>(mega_ldw(mega_p<const unsigned short>(m.qs) + i)) << 16);
    }
    return mega_ldw(mega_p<const float>(m.qs) + i);
}

static __device__ __forceinline__ float mega_conv_read(
    const float* hist, uint32_t pos0, int tau, uint32_t hist_rows, uint32_t hist_stride, uint32_t ch
) {
    const int64_t p = static_cast<int64_t>(pos0) + tau;
    if (p < 0) return 0.0f;
    const uint32_t r = static_cast<uint32_t>(p) % hist_rows;
    return mega_ld_act(hist + static_cast<size_t>(r) * hist_stride + ch);
}

static __device__ __forceinline__ float mega_embed_val(const Ink2Mat& embd, uint32_t tok, uint32_t i) {
    const uint32_t n = embd.n_cols;
    if (embd.fmt == INK2_FMT_Q8_0) {
        const unsigned short* sc = mega_p<const unsigned short>(embd.scales);
        const signed char* q = mega_p<const signed char>(embd.qs);
        const float d = __half2float(__ushort_as_half(mega_ldw(sc + static_cast<size_t>(tok) * (n / 32u) + (i >> 5))));
        return __fmul_rn(d, static_cast<float>(mega_ldw(q + static_cast<size_t>(tok) * n + i)));
    }
    if (embd.fmt == INK2_FMT_BF16) {
        return __uint_as_float(static_cast<uint32_t>(mega_ldw(mega_p<const unsigned short>(embd.qs) + static_cast<size_t>(tok) * n + i)) << 16);
    }
    return mega_ldw(mega_p<const float>(embd.qs) + static_cast<size_t>(tok) * n + i);
}

struct MegaAttnState {
    float m;
    float l;
    float acc[8];
};

static __device__ __forceinline__ float mega_exp2f(float x) {
#if defined(__CUDA_ARCH__)
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#else
    return exp2f(x);
#endif
}

static __device__ __forceinline__ void mega_attn_merge(MegaAttnState& lo, const MegaAttnState& hi) {
    const float m = fmaxf(lo.m, hi.m);
    if (m == INK2M_NEG_INF) return;
    const float fl = lo.m == INK2M_NEG_INF ? 0.0f : mega_exp2f(__fsub_rn(lo.m, m));
    const float fh = hi.m == INK2M_NEG_INF ? 0.0f : mega_exp2f(__fsub_rn(hi.m, m));
    lo.l = __fadd_rn(__fmul_rn(lo.l, fl), __fmul_rn(hi.l, fh));
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        lo.acc[i] = __fadd_rn(__fmul_rn(lo.acc[i], fl), __fmul_rn(hi.acc[i], fh));
    }
    lo.m = m;
}

static __device__ __forceinline__ uint32_t mega_block_size(uint32_t n_keys, uint32_t n_splits, uint32_t pos) {
    // With just one CTA per KV head, both ends of a sliding window must
    // fall in block zero. Absolute block boundaries can cut through it.
    if (n_splits <= 1u) return pos + 1u;
    if (n_keys < 256u) return n_keys > INK2A_MIN_BLOCK ? n_keys : INK2A_MIN_BLOCK;
    const uint32_t per = (n_keys + n_splits - 2u) / (n_splits - 1u);
    const uint32_t b = ((per + INK2A_MIN_BLOCK - 1u) / INK2A_MIN_BLOCK) * INK2A_MIN_BLOCK;
    return b > INK2A_MIN_BLOCK ? b : INK2A_MIN_BLOCK;
}

static size_t mega_smem_bytes(const Ink2MegaArgs& a) {
    const uint32_t g = a.n_kv_heads > 0u ? (a.n_heads / a.n_kv_heads) : 1u;
    const size_t ctrl_apply = (static_cast<size_t>((a.rank + 31u) & ~31u) + static_cast<size_t>(INK2M_WARPS * 32u * 2u)) * sizeof(float);
    size_t s_ctrl = static_cast<size_t>(2u) * a.d * sizeof(float);
    if (ctrl_apply > s_ctrl) s_ctrl = ctrl_apply;
    const size_t s_down = static_cast<size_t>(a.topk) * a.ff * sizeof(float) + static_cast<size_t>(a.topk) * INK2M_DOWN_ROWS * sizeof(float);
    const size_t s_attn = (static_cast<size_t>(2u * a.head_dim) + static_cast<size_t>(g * a.head_dim)
        + static_cast<size_t>(g * 16u) + static_cast<size_t>(a.head_dim)
        + static_cast<size_t>(INK2M_WARPS * g * (a.head_dim + 2u))) * sizeof(float);
    const size_t s_topk = static_cast<size_t>(a.d) * sizeof(float) + INK2M_TOPK_SCRATCH * sizeof(float);
    size_t m = s_ctrl;
    if (s_down > m) m = s_down;
    if (s_attn > m) m = s_attn;
    if (s_topk > m) m = s_topk;
    if (m < 4096u) m = 4096u;
    return (m + 255u) & ~static_cast<size_t>(255u);
}

template <uint32_t GQ>
static __device__ __noinline__ void mega_attn_phase_c(
    const Ink2MegaVisit* vp,
    uint32_t hk, uint32_t s, uint32_t n_act, uint32_t B, uint32_t blk, uint32_t k_lo, uint32_t k_hi, uint32_t pos0,
    uint32_t hd, uint32_t kv_dim, uint32_t rel_dim, uint32_t conv_k, uint32_t hist_rows, uint32_t hist_stride,
    float eps, float qk_clip, float rel_clip_t, float kq_scale, float conv_sc, float tau_s, bool dyn,
    uint64_t q_raw_ptr, uint64_t gate_raw_ptr, uint64_t k_raw_ptr, uint64_t v_raw_ptr, uint64_t r_raw_ptr,
    uint64_t sink_ptr, uint64_t k_taps_ptr, uint64_t v_taps_ptr, uint64_t attn_out_ptr, uint64_t attn_part_ptr,
    uint8_t* dyn_smem
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t kv_cap = mega_ldw(&vp->kv_cap);
    const uint32_t rel_extent = mega_ldw(&vp->rel_extent);
    const uint64_t kv_k_ptr = mega_ldw(&vp->kv_k);
    const uint64_t kv_v_ptr = mega_ldw(&vp->kv_v);
    const uint64_t hist_ptr = mega_ldw(&vp->hist);
    float* kconv = reinterpret_cast<float*>(dyn_smem);
    float* vconv = kconv + hd;
    float* qf = vconv + hd;
    float* rf = qf + GQ * hd;
    __half* kwin = reinterpret_cast<__half*>(rf + GQ * 16u);
    __half* vwin = kwin + hd;

    if (k_hi >= pos0) {
        const float* kraw = mega_p<const float>(k_raw_ptr);
        const float* vraw = mega_p<const float>(v_raw_ptr);
        const float* hist = mega_p<const float>(hist_ptr);
        const float* kcw = mega_p<const float>(mega_ldw(&vp->k_conv_w));
        const float* vcw = mega_p<const float>(mega_ldw(&vp->v_conv_w));
        const float* kt = dyn ? mega_p<const float>(k_taps_ptr) : nullptr;
        const float* vt = dyn ? mega_p<const float>(v_taps_ptr) : nullptr;
        for (uint32_t idx = tid; idx < 2u * hd; idx += INK2M_THREADS) {
            const bool is_v = idx >= hd;
            const uint32_t i = is_v ? (idx - hd) : idx;
            const uint32_t c = hk * hd + i;
            const uint32_t hoff = is_v ? kv_dim : 0u;
            float xin[INK2_MAX_CONV];
#pragma unroll
            for (uint32_t lag = 0u; lag < INK2_MAX_CONV; ++lag) {
                xin[lag] = 0.0f;
                if (lag < conv_k) {
                    xin[lag] = lag == 0u
                        ? mega_ld_act((is_v ? vraw : kraw) + c)
                        : mega_conv_read(hist, pos0, -static_cast<int>(lag), hist_rows, hist_stride, hoff + c);
                }
            }
            float sacc = 0.0f;
            const float* cw = (is_v ? vcw : kcw) + static_cast<size_t>(c) * conv_k;
#pragma unroll
            for (int lag = static_cast<int>(INK2_MAX_CONV) - 1; lag >= 0; --lag) {
                if (static_cast<uint32_t>(lag) < conv_k) {
                    const uint32_t j = conv_k - 1u - static_cast<uint32_t>(lag);
                    sacc = fmaf(mega_ldw(cw + j), xin[lag], sacc);
                }
            }
            const float* tr = is_v ? vt : kt;
            if (tr != nullptr) {
                tr += static_cast<size_t>(hk) * conv_k;
#pragma unroll
                for (uint32_t lag = 0u; lag < INK2_MAX_CONV; ++lag) {
                    if (lag < conv_k) sacc = fmaf(xin[lag], mega_ld_act(tr + lag), sacc);
                }
            }
            (is_v ? vconv : kconv)[i] = __fmul_rn(__fadd_rn(xin[0], sacc), conv_sc);
        }
        __syncthreads();
        if (warp < 2u) {
            const bool do_v = warp == 1u;
            const float* src = do_v ? vconv : kconv;
            float xx[4];
            float ss = 0.0f;
#pragma unroll
            for (uint32_t m = 0u; m < 4u; ++m) {
                const uint32_t i = lane + 32u * m;
                xx[m] = i < hd ? src[i] : 0.0f;
                ss = fmaf(xx[m], xx[m], ss);
            }
            ss = mega_warp_sum(ss);
            const float kden = do_v ? 0.0f : fmaxf(sqrtf(ss), qk_clip);
            const float vinv = do_v ? mega_rms_inv(ss, hd, eps) : 0.0f;
            __half* win = do_v ? vwin : kwin;
            __half* cache = mega_p<__half>(do_v ? kv_v_ptr : kv_k_ptr);
            const float* raw = do_v ? vraw : kraw;
            const uint32_t hoff = do_v ? kv_dim : 0u;
            float* hist_w = mega_p<float>(hist_ptr) + static_cast<size_t>(pos0 % hist_rows) * hist_stride;
#pragma unroll
            for (uint32_t m = 0u; m < 4u; ++m) {
                const uint32_t i = lane + 32u * m;
                if (i < hd) {
                    const uint32_t c = hk * hd + i;
                    const __half h = do_v ? __float2half_rn(__fmul_rn(xx[m], vinv))
                                          : __float2half_rn(__fmul_rn(__fdiv_rn(xx[m], kden), qk_clip));
                    win[i] = h;
                    cache[static_cast<size_t>(pos0 % kv_cap) * kv_dim + c] = h;
                    hist_w[hoff + c] = mega_ld_act(raw + c);
                }
            }
        }
    }
    if (warp >= 2u && warp < 2u + GQ) {
        const uint32_t g = warp - 2u;
        const uint32_t h = hk * GQ + g;
        const float* qr = mega_p<const float>(q_raw_ptr) + h * hd;
        const float* qc = mega_p<const float>(mega_ldw(&vp->q_clip)) + h * hd;
        float qv[4];
        float ss = 0.0f;
#pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
            const uint32_t i = lane + 32u * m;
            qv[m] = i < hd ? __fmul_rn(mega_ld_act(qr + i), mega_ldw(qc + i)) : 0.0f;
            ss = fmaf(qv[m], qv[m], ss);
        }
        ss = mega_warp_sum(ss);
        const float qden = fmaxf(sqrtf(ss), qk_clip);
#pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
            const uint32_t i = lane + 32u * m;
            if (i < hd) qf[g * hd + i] = __fmul_rn(__fmul_rn(__fdiv_rn(qv[m], qden), qk_clip), tau_s);
        }
        const float* rr = mega_p<const float>(r_raw_ptr) + h * rel_dim;
        const float* rc = mega_p<const float>(mega_ldw(&vp->rel_clip)) + h * rel_dim;
        const float rv = lane < rel_dim ? __fmul_rn(mega_ld_act(rr + lane), mega_ldw(rc + lane)) : 0.0f;
        const float ssr = mega_warp_sum(__fmul_rn(rv, rv));
        const float rden = fmaxf(sqrtf(ssr), rel_clip_t);
        constexpr float M_LOG2E_F = 1.4426950408889634f;
        if (lane < 16u) {
            rf[g * 16u + lane] = lane < rel_dim
                ? __fmul_rn(__fmul_rn(__fmul_rn(__fdiv_rn(rv, rden), rel_clip_t), tau_s), M_LOG2E_F)
                : 0.0f;
        }
    }
    __syncthreads();

    constexpr float M_LOG2E_F = 1.4426950408889634f;
    const float kq_scale_l2 = __fmul_rn(kq_scale, M_LOG2E_F);
    const uint32_t lpk = hd / 8u;
    const uint32_t sub = lane % lpk;
    const uint32_t sub_mask = (lpk >= 32u) ? 0xffffffffu : (((1u << lpk) - 1u) << (lane - sub));
    const uint32_t n_slot_w = 32u / lpk;
    const uint32_t slot = warp * n_slot_w + lane / lpk;
    const uint32_t n_slots = INK2M_WARPS * n_slot_w;
    MegaAttnState stt[GQ];
    float sink_g_l2[GQ];
#pragma unroll
    for (uint32_t g = 0u; g < GQ; ++g) {
        sink_g_l2[g] = __fmul_rn(mega_ld_act(mega_p<const float>(sink_ptr) + hk * GQ + g), M_LOG2E_F);
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            stt[g].acc[i] = 0.0f;
        }
        stt[g].m = INK2M_NEG_INF;
        stt[g].l = 0.0f;
    }
    const __half* kv_kc = mega_p<const __half>(kv_k_ptr);
    const __half* kv_vc = mega_p<const __half>(kv_v_ptr);
    const float* rel_bias = mega_p<const float>(mega_ldw(&vp->rel_bias));
    for (uint32_t r = slot; r < B; r += n_slots) {
        const uint32_t kp = blk * B + r;
        if (kp < k_lo || kp > k_hi) continue;
        uint4 kr, vr;
        if (kp == pos0) {
            kr = reinterpret_cast<const uint4*>(kwin)[sub];
            vr = reinterpret_cast<const uint4*>(vwin)[sub];
        } else {
            const size_t row = static_cast<size_t>(kp % kv_cap) * kv_dim + hk * hd;
            kr = mega_ldw(reinterpret_cast<const uint4*>(kv_kc + row) + sub);
            vr = mega_ldw(reinterpret_cast<const uint4*>(kv_vc + row) + sub);
        }
        float kw[8], vw[8];
        mega_h8(kr, kw);
        mega_h8(vr, vw);
        const uint32_t dist = pos0 - kp;
#pragma unroll
        for (uint32_t g = 0u; g < GQ; ++g) {
            const float4* qfp = reinterpret_cast<const float4*>(qf + g * hd + 8u * sub);
            const float4 q0 = qfp[0];
            const float4 q1 = qfp[1];
            float dot = fmaf(kw[0], q0.x, 0.0f);
            dot = fmaf(kw[1], q0.y, dot);
            dot = fmaf(kw[2], q0.z, dot);
            dot = fmaf(kw[3], q0.w, dot);
            dot = fmaf(kw[4], q1.x, dot);
            dot = fmaf(kw[5], q1.y, dot);
            dot = fmaf(kw[6], q1.z, dot);
            dot = fmaf(kw[7], q1.w, dot);
            float bias = 0.0f;
            if (dist < rel_extent) {
                const float* rb = rel_bias + static_cast<size_t>(dist) * rel_dim;
                for (uint32_t j = sub; j < rel_dim; j += lpk) {
                    bias = fmaf(mega_ldw(rb + j), rf[g * 16u + j], bias);
                }
            }
            for (uint32_t o = lpk >> 1; o > 0u; o >>= 1) {
                dot = __fadd_rn(dot, __shfl_xor_sync(sub_mask, dot, o));
                bias = __fadd_rn(bias, __shfl_xor_sync(sub_mask, bias, o));
            }
            const float sc_val = __fadd_rn(__fmul_rn(dot, kq_scale_l2), __fsub_rn(bias, sink_g_l2[g]));
            const float mn = fmaxf(stt[g].m, sc_val);
            const float fl = stt[g].m == INK2M_NEG_INF ? 0.0f : mega_exp2f(__fsub_rn(stt[g].m, mn));
            const float p = mega_exp2f(__fsub_rn(sc_val, mn));
            stt[g].l = fmaf(stt[g].l, fl, p);
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) stt[g].acc[i] = fmaf(p, vw[i], __fmul_rn(stt[g].acc[i], fl));
            stt[g].m = mn;
        }
    }

    for (uint32_t o = lpk; o < 32u; o <<= 1) {
#pragma unroll
        for (uint32_t g = 0u; g < GQ; ++g) {
            MegaAttnState hi;
            hi.m = __shfl_xor_sync(0xffffffffu, stt[g].m, o);
            hi.l = __shfl_xor_sync(0xffffffffu, stt[g].l, o);
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) hi.acc[i] = __shfl_xor_sync(0xffffffffu, stt[g].acc[i], o);
            if ((lane & o) == 0u) mega_attn_merge(stt[g], hi);
        }
    }
    const uint32_t ws_stride = hd + 2u;
    float* ws = reinterpret_cast<float*>(vwin + hd);
    if (lane < lpk) {
#pragma unroll
        for (uint32_t g = 0u; g < GQ; ++g) {
            float* rowp = ws + (warp * GQ + g) * ws_stride;
            if (lane == 0u) {
                rowp[0] = stt[g].m;
                rowp[1] = stt[g].l;
            }
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) rowp[2u + 8u * lane + i] = stt[g].acc[i];
        }
    }
    __syncthreads();
    if (warp == 0u && lane < lpk) {
        float* part = mega_p<float>(attn_part_ptr);
#pragma unroll
        for (uint32_t g = 0u; g < GQ; ++g) {
            MegaAttnState st_tot;
            const float* r0 = ws + g * ws_stride;
            st_tot.m = r0[0];
            st_tot.l = r0[1];
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) st_tot.acc[i] = r0[2u + 8u * lane + i];
            for (uint32_t w = 1u; w < INK2M_WARPS; ++w) {
                const float* rw = ws + (w * GQ + g) * ws_stride;
                MegaAttnState hi;
                hi.m = rw[0];
                hi.l = rw[1];
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) hi.acc[i] = rw[2u + 8u * lane + i];
                mega_attn_merge(st_tot, hi);
            }
            const uint32_t h = hk * GQ + g;
            if (n_act == 1u) {
                const float mx = fmaxf(st_tot.m, 0.0f);
                const float sc = st_tot.m == INK2M_NEG_INF ? 0.0f : mega_exp2f(__fsub_rn(st_tot.m, mx));
                const float denom = __fadd_rn(__fmul_rn(st_tot.l, sc), mega_exp2f(-mx));
                const float scale = __fdiv_rn(sc, denom);
                const float* gr = mega_p<const float>(gate_raw_ptr) + h * hd + 8u * lane;
                float* out = mega_p<float>(attn_out_ptr) + h * hd + 8u * lane;
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const float gv = mega_sigmoid(mega_ld_act(gr + i));
                    out[i] = __fmul_rn(__fmul_rn(st_tot.acc[i], scale), gv);
                }
            } else {
                float* dst = part + (static_cast<size_t>(h) * INK2A_MAX_SPLITS + s) * ws_stride;
                if (lane == 0u) {
                    dst[0] = st_tot.m;
                    dst[1] = st_tot.l;
                }
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) dst[2u + 8u * lane + i] = st_tot.acc[i];
            }
        }
    }
    __syncthreads();
}

__global__ void __launch_bounds__(INK2M_THREADS, 2) ink2_mega_decode_kernel(const Ink2MegaArgs a) {
    extern __shared__ __align__(16) uint8_t mega_dyn_smem[];
    __shared__ uint32_t s_epoch;
    __shared__ uint32_t s_pos0;
    __shared__ uint32_t s_tok0;
    __shared__ uint64_t s_states[INK2_MAX_STATES];
    __shared__ float s_w[INK2M_MIX_SW];
    __shared__ float s_p[INK2_MAX_STATES + 1u];
    __shared__ uint32_t s_tk_ids[INK2_MAX_TOPK];
    __shared__ float s_tk_w[INK2_MAX_TOPK];
    __shared__ float s_av[INK2M_WARPS];
    __shared__ uint32_t s_ai[INK2M_WARPS];
    __shared__ uint64_t s_qkv_xp[3];
    __shared__ uint64_t s_qkv_gp[3];
    __shared__ uint32_t s_qkv_ngroups;
    __shared__ uint32_t s_qkv_gid[8];
    __shared__ uint32_t s_qkv_lpr[8];
    __shared__ uint32_t s_qkv_rcta[8];
    __shared__ uint32_t s_qkv_ngrp[8];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t cta = blockIdx.x;
    const uint32_t n_cta = gridDim.x;
    uint32_t* bar = mega_p<uint32_t>(a.bar);
    Ink2Step* st = mega_p<Ink2Step>(a.st);

    if (tid == 0u) {
        s_epoch = mega_ld_acq_u32(&bar[1]);
        s_pos0 = mega_ld_act(&st->pos0);
        s_tok0 = mega_ld_act(&st->tok[0]);
    }
    __syncthreads();
    uint32_t epoch = s_epoch;
    const uint32_t pos0 = s_pos0;
    const uint32_t tok0 = s_tok0;
    const uint32_t d = a.d;
    const uint32_t hd = a.head_dim;
    const uint32_t kv_dim = a.n_kv_heads * hd;
    const uint32_t q_dim = a.n_heads * hd;
    const uint32_t rel_dim = a.rel_dim;
    const uint32_t G = a.n_heads / a.n_kv_heads;
    float4* xs = reinterpret_cast<float4*>(mega_dyn_smem);

    // 1. Embedding lookup + RMS norm -> xs0.
    if (cta == 0u) {
        float* out0 = mega_p<float>(a.xs0);
        const float* gn = mega_p<const float>(a.token_norm);
        float ss = 0.0f;
        for (uint32_t i = tid; i < d; i += INK2M_THREADS) {
            const float x = mega_embed_val(a.token_embd, tok0, i);
            out0[i] = x;
            ss = fmaf(x, x, ss);
        }
        const float inv = mega_rms_inv(mega_cta_sum(ss, s_w), d, a.eps);
        for (uint32_t i = tid; i < d; i += INK2M_THREADS) {
            out0[i] = __fmul_rn(__fmul_rn(out0[i], inv), mega_ldw(gn + i));
        }
    }
    mega_barrier(bar, epoch);

    const Ink2MegaVisit* visits = mega_p<const Ink2MegaVisit>(a.visits);

    for (uint32_t vi = 0u; vi < a.n_visits; ++vi) {
        const Ink2MegaVisit* vp = visits + vi;
        const uint32_t n_attn_queries = mega_ldw(&vp->n_attn_queries);
        const uint32_t has_ctrl = mega_ldw(&vp->has_ctrl);
        const uint64_t x_in_ptr = mega_ldw(&vp->x_in);
        const bool dyn = mega_ldw(&vp->k_conv_proj.qs) != 0u;

        // 2. Attention mix (+ optional loop message mix columns).
        const uint32_t n_qcols = n_attn_queries > 0u ? n_attn_queries : 1u;
        const uint32_t n_mix = n_qcols + (has_ctrl != 0u ? INK2_MAX_CTRL : 0u);
        for (uint32_t m_idx = cta; m_idx < n_mix; m_idx += n_cta) {
            const bool is_msg = m_idx >= n_qcols;
            const uint32_t mi = is_msg ? (m_idx - n_qcols) : m_idx;
            const uint32_t ns = is_msg ? mega_ldw(&vp->n_bank) : mega_ldw(&vp->n_attn_states);
            if (tid < ns) {
                s_states[tid] = mega_ldw((is_msg ? vp->bank : vp->attn_states) + tid);
            }
            __syncthreads();
            const uint64_t cur = is_msg ? mega_ldw(&vp->bank_out) : x_in_ptr;
            const uint64_t qry = is_msg ? (mega_ldw(&vp->msg_query) + static_cast<size_t>(mi) * d * 4u)
                                        : (n_attn_queries > 0u ? (mega_ldw(&vp->attn_res_query) + static_cast<size_t>(mi) * d * 4u) : 0u);
            const uint64_t out = is_msg ? mega_a_msg(a, mi) : mega_a_mixed(a, mi);
            const uint64_t push = (!is_msg && mi == 0u) ? mega_ldw(&vp->push) : 0u;
            mega_run_mix(s_states, ns, cur, qry, out, push, 0u, d, a.eps, s_w, s_p);
            __syncthreads();
        }
        mega_barrier(bar, epoch);

        // 3. Optional attention loop controllers (down + apply).
        uint64_t inp0 = a.mixed[0];
        uint64_t inp1 = n_attn_queries == 3u ? a.mixed[1] : a.mixed[0];
        uint64_t inp2 = n_attn_queries == 3u ? a.mixed[2] : a.mixed[0];
        if (has_ctrl != 0u) {
            const uint32_t n_rblk = (a.rank + INK2M_WARPS - 1u) / INK2M_WARPS;
            for (uint32_t task = cta; task < 3u * n_rblk; task += n_cta) {
                const uint32_t ci = task / n_rblk;
                const uint32_t rblk = task % n_rblk;
                const uint64_t cur_p = ci == 0u ? inp0 : (ci == 1u ? inp1 : inp2);
                mega_stage_ctrl_in(cur_p, mega_a_msg(a, ci), d, s_w, xs);
                const Ink2Mat ctrl_dn = mega_load_mat(&vp->ctrl_down[ci]);
                float* gp = mega_p<float>(mega_a_ctrl_g(a, ci));
                const uint32_t r = rblk * INK2M_WARPS + warp;
                if (r < a.rank) {
                    const float y = mega_row_dot_smem(ctrl_dn, r, xs, lane, 32u);
                    if (lane == 0u) gp[r] = y;
                }
                __syncthreads();
            }
            mega_barrier(bar, epoch);
            const uint32_t n_tiles = (d + 31u) / 32u;
            float* s_gp = reinterpret_cast<float*>(mega_dyn_smem);
            float* s_red = s_gp + ((a.rank + 31u) & ~31u);
            uint32_t cached_ci = 0xFFFFFFFFu;
            for (uint32_t t = cta; t < 3u * n_tiles; t += n_cta) {
                const uint32_t ci = t / n_tiles;
                if (ci != cached_ci) {
                    const float* gp = mega_p<const float>(mega_a_ctrl_g(a, ci));
                    for (uint32_t r = tid; r < a.rank; r += INK2M_THREADS) {
                        s_gp[r] = mega_ld_act(gp + r);
                    }
                    __syncthreads();
                    cached_ci = ci;
                }
                const uint32_t c = (t % n_tiles) * 32u + lane;
                float ag = 0.0f;
                float af = 0.0f;
                if (c < d) {
                    const Ink2Mat cg = mega_load_mat(&vp->ctrl_gain[ci]);
                    const Ink2Mat cf = mega_load_mat(&vp->ctrl_forget[ci]);
                    for (uint32_t r = warp; r < a.rank; r += INK2M_WARPS) {
                        const float gv = s_gp[r];
                        ag = fmaf(mega_ctrl_w(cg, r, c), gv, ag);
                        af = fmaf(mega_ctrl_w(cf, r, c), gv, af);
                    }
                }
                const uint32_t sidx = (warp * 32u + lane) * 2u;
                s_red[sidx] = ag;
                s_red[sidx + 1u] = af;
                __syncthreads();
                if (warp == 0u && c < d) {
                    float ag_tot = s_red[lane * 2u];
                    float af_tot = s_red[lane * 2u + 1u];
#pragma unroll
                    for (uint32_t w = 1u; w < INK2M_WARPS; ++w) {
                        const uint32_t idx = (w * 32u + lane) * 2u;
                        ag_tot = __fadd_rn(ag_tot, s_red[idx]);
                        af_tot = __fadd_rn(af_tot, s_red[idx + 1u]);
                    }
                    const float cur_v = mega_ld_act(mega_p<const float>(ci == 0u ? inp0 : (ci == 1u ? inp1 : inp2)) + c);
                    const float msg_v = mega_ld_act(mega_p<const float>(mega_a_msg(a, ci)) + c);
                    const float fg = __fmul_rn(tanhf(af_tot), cur_v);
                    const float gn = __fmul_rn(tanhf(ag_tot), msg_v);
                    mega_p<float>(mega_a_u_in(a, ci))[c] = __fadd_rn(__fsub_rn(cur_v, fg), gn);
                }
                if (t + n_cta < 3u * n_tiles) __syncthreads();
            }
            mega_barrier(bar, epoch);
            inp0 = a.u_in[0];
            inp1 = a.u_in[1];
            inp2 = a.u_in[2];
        }

        // 4. QKV + gate + rel + sink (+ dynamic conv taps) GEMV across all CTAs.
        {
            const uint64_t gn0 = mega_ldw(&vp->inp_norm[0]);
            const uint64_t gn1 = mega_ldw(&vp->inp_norm[1]);
            const uint64_t gn2 = mega_ldw(&vp->inp_norm[2]);
            if (tid == 0u) {
                uint32_t ng_cnt = 0u;
                auto init_seg = [&](uint32_t s, const Ink2Mat* mp, uint64_t x_p, uint64_t g_p, bool enabled) {
                    const Ink2Mat w = enabled ? mega_load_mat(mp) : Ink2Mat{};
                    if (w.qs == 0u || w.n_rows == 0u) {
                        s_qkv_ngrp[s] = 0u;
                        return;
                    }
                    uint32_t gid = 0u;
                    while (gid < ng_cnt && (s_qkv_xp[gid] != x_p || s_qkv_gp[gid] != g_p)) ++gid;
                    if (gid == ng_cnt) {
                        s_qkv_xp[gid] = x_p;
                        s_qkv_gp[gid] = g_p;
                        ++ng_cnt;
                    }
                    const uint32_t lpr = mega_lpr_val(w.fmt, w.n_cols / mega_fmt_epu(w.fmt), false);
                    const uint32_t r_cta = INK2M_WARPS * (32u / lpr);
                    s_qkv_gid[s] = gid;
                    s_qkv_lpr[s] = lpr;
                    s_qkv_rcta[s] = r_cta;
                    s_qkv_ngrp[s] = (w.n_rows + r_cta - 1u) / r_cta;
                };
                init_seg(0u, &vp->wq,          inp0, gn0, true);
                init_seg(1u, &vp->gate,        inp0, gn0, true);
                init_seg(2u, &vp->rel,         inp0, gn0, true);
                init_seg(3u, &vp->sink,        inp0, gn0, true);
                init_seg(4u, &vp->wk,          inp1, gn1, true);
                init_seg(5u, &vp->k_conv_proj, inp1, gn1, dyn);
                init_seg(6u, &vp->wv,          inp2, gn2, true);
                init_seg(7u, &vp->v_conv_proj, inp2, gn2, dyn);
                s_qkv_ngroups = ng_cnt;
            }
            __syncthreads();
            const uint32_t n_groups = s_qkv_ngroups;
            for (uint32_t gi = 0u; gi < n_groups; ++gi) {
                if (gi > 0u) __syncthreads();
                mega_stage_norm(s_qkv_xp[gi], s_qkv_gp[gi], d, a.eps, s_w, xs);
                uint32_t total_g = 0u;
                for (uint32_t s = 0u; s < 8u; ++s) {
                    if (s_qkv_ngrp[s] != 0u && s_qkv_gid[s] == gi) total_g += s_qkv_ngrp[s];
                }
                for (uint32_t gidx = cta; gidx < total_g; gidx += n_cta) {
                    uint32_t rem = gidx;
                    uint32_t picked = 0u;
                    for (uint32_t s = 0u; s < 8u; ++s) {
                        const uint32_t cnt = s_qkv_ngrp[s];
                        if (cnt != 0u && s_qkv_gid[s] == gi) {
                            if (rem < cnt) {
                                picked = s;
                                break;
                            }
                            rem -= cnt;
                        }
                    }
                    Ink2Mat w{};
                    uint64_t out_ptr = 0u;
                    switch (picked) {
                        case 0u: w = mega_load_mat(&vp->wq);          out_ptr = a.q_raw;    break;
                        case 1u: w = mega_load_mat(&vp->gate);        out_ptr = a.gate_raw; break;
                        case 2u: w = mega_load_mat(&vp->rel);         out_ptr = a.r_raw;    break;
                        case 3u: w = mega_load_mat(&vp->sink);        out_ptr = a.sink;     break;
                        case 4u: w = mega_load_mat(&vp->wk);          out_ptr = a.k_raw;    break;
                        case 5u: w = mega_load_mat(&vp->k_conv_proj); out_ptr = a.k_taps;   break;
                        case 6u: w = mega_load_mat(&vp->wv);          out_ptr = a.v_raw;    break;
                        default: w = mega_load_mat(&vp->v_conv_proj); out_ptr = a.v_taps;   break;
                    }
                    const uint32_t lpr = s_qkv_lpr[picked];
                    const uint32_t rpg = 32u / lpr;
                    const uint32_t sl = lane & (lpr - 1u);
                    const uint32_t row = rem * s_qkv_rcta[picked] + warp * rpg + (lane / lpr);
                    if (row < w.n_rows) {
                        const float y = mega_row_dot_smem(w, row, xs, sl, lpr);
                        if (sl == 0u) mega_p<float>(out_ptr)[row] = y;
                    }
                }
            }
        }
        mega_barrier(bar, epoch);

        // 5. Split-K Attention (exact K/V conv, clip/norm, cache append, Q/R clip, tau_s, rel bias, sink, online softmax).
        {
            const uint32_t win_sz = mega_ldw(&vp->window);
            const uint32_t is_full = mega_ldw(&vp->is_full);
            const uint32_t n_keys = win_sz != 0u ? min(pos0 + 1u, win_sz) : (pos0 + 1u);
            const uint32_t lo = pos0 + 1u - n_keys;
            const uint32_t S_cap = min(INK2A_MAX_SPLITS, max(1u, n_cta / a.n_kv_heads));
            const uint32_t B = mega_block_size(n_keys, S_cap, pos0);
            const uint32_t b_first = lo / B;
            const uint32_t b_last = pos0 / B;
            const uint32_t n_act = b_last - b_first + 1u;
            const float conv_sc = dyn ? a.conv_scale_dyn : a.conv_scale_static;
            const float tau_s = is_full != 0u
                ? __fadd_rn(1.0f, __fmul_rn(a.log_alpha, logf(fmaxf(1.0f, __fmul_rn(static_cast<float>(pos0 + 1u), a.inv_log_floor)))))
                : 1.0f;

            const uint32_t total_splits = S_cap * a.n_kv_heads;
            for (uint32_t sp = cta; sp < total_splits; sp += n_cta) {
                const uint32_t hk = sp / S_cap;
                const uint32_t s = sp % S_cap;
                if (s < n_act) {
                    const uint32_t blk = b_first + s;
                    const uint32_t k_lo = max(lo, blk * B);
                    const uint32_t k_hi = min(pos0, blk * B + B - 1u);
                    switch (G) {
                        case 1u:
                            mega_attn_phase_c<1u>(vp, hk, s, n_act, B, blk, k_lo, k_hi, pos0, hd, kv_dim, rel_dim, a.conv_k, a.hist_rows, a.hist_stride, a.eps, a.qk_clip, a.rel_clip_t, a.kq_scale, conv_sc, tau_s, dyn, a.q_raw, a.gate_raw, a.k_raw, a.v_raw, a.r_raw, a.sink, a.k_taps, a.v_taps, a.attn_out, a.attn_part, mega_dyn_smem);
                            break;
                        case 2u:
                            mega_attn_phase_c<2u>(vp, hk, s, n_act, B, blk, k_lo, k_hi, pos0, hd, kv_dim, rel_dim, a.conv_k, a.hist_rows, a.hist_stride, a.eps, a.qk_clip, a.rel_clip_t, a.kq_scale, conv_sc, tau_s, dyn, a.q_raw, a.gate_raw, a.k_raw, a.v_raw, a.r_raw, a.sink, a.k_taps, a.v_taps, a.attn_out, a.attn_part, mega_dyn_smem);
                            break;
                        case 3u:
                            mega_attn_phase_c<3u>(vp, hk, s, n_act, B, blk, k_lo, k_hi, pos0, hd, kv_dim, rel_dim, a.conv_k, a.hist_rows, a.hist_stride, a.eps, a.qk_clip, a.rel_clip_t, a.kq_scale, conv_sc, tau_s, dyn, a.q_raw, a.gate_raw, a.k_raw, a.v_raw, a.r_raw, a.sink, a.k_taps, a.v_taps, a.attn_out, a.attn_part, mega_dyn_smem);
                            break;
                        default:
                            mega_attn_phase_c<4u>(vp, hk, s, n_act, B, blk, k_lo, k_hi, pos0, hd, kv_dim, rel_dim, a.conv_k, a.hist_rows, a.hist_stride, a.eps, a.qk_clip, a.rel_clip_t, a.kq_scale, conv_sc, tau_s, dyn, a.q_raw, a.gate_raw, a.k_raw, a.v_raw, a.r_raw, a.sink, a.k_taps, a.v_taps, a.attn_out, a.attn_part, mega_dyn_smem);
                            break;
                    }
                }
            }
            if (n_act > 1u) {
                mega_barrier(bar, epoch);
                for (uint32_t hk = cta; hk < a.n_kv_heads; hk += n_cta) {
                    const uint32_t lpk = hd / 8u;
                    const uint32_t ws_stride = hd + 2u;
                    if (warp < G && lane < lpk) {
                        const uint32_t g = warp;
                        const uint32_t h = hk * G + g;
                        const float* part = mega_p<const float>(a.attn_part) + static_cast<size_t>(h) * INK2A_MAX_SPLITS * ws_stride;
                        MegaAttnState acc_st;
                        acc_st.m = mega_ld_act(part);
                        acc_st.l = mega_ld_act(part + 1);
#pragma unroll
                        for (uint32_t i = 0u; i < 8u; ++i) acc_st.acc[i] = mega_ld_act(part + 2u + 8u * lane + i);
                        for (uint32_t s = 1u; s < n_act; ++s) {
                            const float* ps = part + s * ws_stride;
                            MegaAttnState hi;
                            hi.m = mega_ld_act(ps);
                            hi.l = mega_ld_act(ps + 1);
#pragma unroll
                            for (uint32_t i = 0u; i < 8u; ++i) hi.acc[i] = mega_ld_act(ps + 2u + 8u * lane + i);
                            mega_attn_merge(acc_st, hi);
                        }
                        // Extra zero sink logit (also 0 in log2 space).
                        const float mx = fmaxf(acc_st.m, 0.0f);
                        const float sc = acc_st.m == INK2M_NEG_INF ? 0.0f : mega_exp2f(__fsub_rn(acc_st.m, mx));
                        const float denom = __fadd_rn(__fmul_rn(acc_st.l, sc), mega_exp2f(-mx));
                        const float scale = __fdiv_rn(sc, denom);
                        const float* gr = mega_p<const float>(a.gate_raw) + h * hd + 8u * lane;
                        float* out = mega_p<float>(a.attn_out) + h * hd + 8u * lane;
#pragma unroll
                        for (uint32_t i = 0u; i < 8u; ++i) {
                            const float gv = mega_sigmoid(mega_ld_act(gr + i));
                            out[i] = __fmul_rn(__fmul_rn(acc_st.acc[i], scale), gv);
                        }
                    }
                }
            }
            mega_barrier(bar, epoch);
        }

        const uint64_t hist_ptr = mega_ldw(&vp->hist);

        // 6. Attention output GEMV + post conv + optional residual -> x_mid.
        {
            mega_stage_norm(a.attn_out, 0u, q_dim, a.eps, s_w, xs);
            const Ink2Mat wo = mega_load_mat(&vp->wo);
            const uint32_t lpr = mega_lpr_val(wo.fmt, q_dim / mega_fmt_epu(wo.fmt), false);
            const uint32_t rpg = 32u / lpr;
            const uint32_t r_cta = INK2M_WARPS * rpg;
            const uint32_t n_grp = (d + r_cta - 1u) / r_cta;
            const uint32_t sl = lane & (lpr - 1u);
            const uint32_t slot = lane / lpr;
            const float* hist = mega_p<const float>(hist_ptr);
            float* hist_w = mega_p<float>(hist_ptr) + static_cast<size_t>(pos0 % a.hist_rows) * a.hist_stride;
            const uint32_t hist_off = 2u * kv_dim;
            const float* resid = mega_ldw(&vp->starts_block) == 0u ? mega_p<const float>(x_in_ptr) : nullptr;
            const uint64_t attn_post_conv = mega_ldw(&vp->attn_post_conv);
            float* xmid = mega_p<float>(a.x_mid);
            for (uint32_t grp = cta; grp < n_grp; grp += n_cta) {
                const uint32_t c = grp * r_cta + warp * rpg + slot;
                if (c < d) {
                    const float y = mega_row_dot_smem(wo, c, xs, sl, lpr);
                    if (sl == 0u) {
                        const float* cw = mega_p<const float>(attn_post_conv) + static_cast<size_t>(c) * a.conv_k;
                        float sacc = 0.0f;
                        for (uint32_t j = 0u; j < a.conv_k; ++j) {
                            const int tau = static_cast<int>(j) - static_cast<int>(a.conv_k - 1u);
                            const float xv = tau >= 0 ? y : mega_conv_read(hist, pos0, tau, a.hist_rows, a.hist_stride, hist_off + c);
                            sacc = fmaf(mega_ldw(cw + j), xv, sacc);
                        }
                        float o = __fmul_rn(__fadd_rn(y, sacc), a.conv_scale_static);
                        if (resid != nullptr) o = __fadd_rn(mega_ld_act(resid + c), o);
                        xmid[c] = o;
                        hist_w[hist_off + c] = y;
                    }
                }
            }
        }
        mega_barrier(bar, epoch);

        // 7. FFN residual mix (+ optional FFN loop controller).
        if (cta == 0u) {
            const uint32_t n_ffn_states = mega_ldw(&vp->n_ffn_states);
            if (tid < n_ffn_states) {
                s_states[tid] = mega_ldw(vp->ffn_states + tid);
            }
            __syncthreads();
            mega_run_mix(s_states, n_ffn_states, a.x_mid, mega_ldw(&vp->ffn_res_query), a.ffn_mixed, 0u, 0u, d, a.eps, s_w, s_p);
        }
        mega_barrier(bar, epoch);
        uint64_t ffn_in = a.ffn_mixed;
        if (has_ctrl != 0u) {
            const uint32_t ci = INK2M_CTRL_FFN;
            const uint32_t n_rblk = (a.rank + INK2M_WARPS - 1u) / INK2M_WARPS;
            for (uint32_t rblk = cta; rblk < n_rblk; rblk += n_cta) {
                mega_stage_ctrl_in(a.ffn_mixed, mega_a_msg(a, ci), d, s_w, xs);
                const Ink2Mat ctrl_dn = mega_load_mat(&vp->ctrl_down[ci]);
                float* gp = mega_p<float>(mega_a_ctrl_g(a, ci));
                const uint32_t r = rblk * INK2M_WARPS + warp;
                if (r < a.rank) {
                    const float y = mega_row_dot_smem(ctrl_dn, r, xs, lane, 32u);
                    if (lane == 0u) gp[r] = y;
                }
                __syncthreads();
            }
            mega_barrier(bar, epoch);
            const uint32_t n_tiles = (d + 31u) / 32u;
            if (cta < n_tiles) {
                const Ink2Mat cg = mega_load_mat(&vp->ctrl_gain[ci]);
                const Ink2Mat cf = mega_load_mat(&vp->ctrl_forget[ci]);
                float* s_gp = reinterpret_cast<float*>(mega_dyn_smem);
                float* s_red = s_gp + ((a.rank + 31u) & ~31u);
                const float* gp = mega_p<const float>(mega_a_ctrl_g(a, ci));
                for (uint32_t r = tid; r < a.rank; r += INK2M_THREADS) {
                    s_gp[r] = mega_ld_act(gp + r);
                }
                __syncthreads();
                for (uint32_t t = cta; t < n_tiles; t += n_cta) {
                    const uint32_t c = t * 32u + lane;
                    float ag = 0.0f, af = 0.0f;
                    if (c < d) {
                        for (uint32_t r = warp; r < a.rank; r += INK2M_WARPS) {
                            const float gv = s_gp[r];
                            ag = fmaf(mega_ctrl_w(cg, r, c), gv, ag);
                            af = fmaf(mega_ctrl_w(cf, r, c), gv, af);
                        }
                    }
                    const uint32_t sidx = (warp * 32u + lane) * 2u;
                    s_red[sidx] = ag;
                    s_red[sidx + 1u] = af;
                    __syncthreads();
                    if (warp == 0u && c < d) {
                        float ag_tot = s_red[lane * 2u];
                        float af_tot = s_red[lane * 2u + 1u];
#pragma unroll
                        for (uint32_t w = 1u; w < INK2M_WARPS; ++w) {
                            const uint32_t idx = (w * 32u + lane) * 2u;
                            ag_tot = __fadd_rn(ag_tot, s_red[idx]);
                            af_tot = __fadd_rn(af_tot, s_red[idx + 1u]);
                        }
                        const float cur_v = mega_ld_act(mega_p<const float>(a.ffn_mixed) + c);
                        const float msg_v = mega_ld_act(mega_p<const float>(mega_a_msg(a, ci)) + c);
                        mega_p<float>(a.u_ffn)[c] = __fadd_rn(__fsub_rn(cur_v, __fmul_rn(tanhf(af_tot), cur_v)), __fmul_rn(tanhf(ag_tot), msg_v));
                    }
                    if (t + n_cta < n_tiles) __syncthreads();
                }
            }
            mega_barrier(bar, epoch);
            ffn_in = a.u_ffn;
        }

        // 8. Router GEMV (using normed x_smem, reused for topk & gate_up!).
        {
            const float inv = mega_stage_norm(ffn_in, mega_ldw(&vp->ffn_norm), d, a.eps, s_w, xs);
            if (cta == 0u && tid == 0u) *mega_p<float>(a.router_inv) = inv;
            const Ink2Mat router = mega_load_mat(&vp->router);
            const uint32_t lpr = mega_lpr_val(router.fmt, d / mega_fmt_epu(router.fmt), false);
            const uint32_t rpg = 32u / lpr;
            const uint32_t r_cta = INK2M_WARPS * rpg;
            const uint32_t n_grp = (a.n_exp + r_cta - 1u) / r_cta;
            const uint32_t sl = lane & (lpr - 1u);
            const uint32_t slot = lane / lpr;
            float* rlog = mega_p<float>(a.router_logits);
            for (uint32_t grp = cta; grp < n_grp; grp += n_cta) {
                const uint32_t r = grp * r_cta + warp * rpg + slot;
                if (r < a.n_exp) {
                    const float y = mega_row_dot_smem(router, r, xs, sl, lpr);
                    if (sl == 0u) rlog[r] = y;
                }
            }
            mega_barrier(bar, epoch);

            // 9. Top-K expert selection computed locally in every CTA (eliminates one grid barrier per visit).
            // xs[0..d/4) remains untouched so Step 10 reuses the staged normed ffn_in directly.
            {
                float* tk_scr = reinterpret_cast<float*>(xs + d / 4u);
                float* s_sel = tk_scr;
                float* s_prob = s_sel + INK2_MAX_EXPERTS;
                uint32_t* s_ids = reinterpret_cast<uint32_t*>(s_prob + INK2_MAX_EXPERTS);
                float* s_wr = reinterpret_cast<float*>(s_ids + INK2_MAX_TOPK);
                const float* rl = mega_p<const float>(a.router_logits);
                const float* sb = mega_p<const float>(mega_ldw(&vp->sel_bias));
                for (uint32_t e = tid; e < a.n_exp; e += INK2M_THREADS) {
                    const float p = mega_sigmoid(mega_ld_act(rl + e));
                    s_prob[e] = p;
                    s_sel[e] = sb != nullptr ? __fadd_rn(p, mega_ldw(sb + e)) : p;
                }
                if (tid < a.topk) {
                    s_ids[tid] = tid;
                    s_wr[tid] = 0.0f;
                }
                __syncthreads();
                for (uint32_t e = tid; e < a.n_exp; e += INK2M_THREADS) {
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
                    for (uint32_t k = 0u; k < a.topk; ++k) sum = __fadd_rn(sum, s_wr[k]);
                    float w = __fdiv_rn(s_wr[tid], __fadd_rn(sum, 1e-20f));
                    if (a.exp_w_scale != 0.0f && a.exp_w_scale != 1.0f) w = __fmul_rn(w, a.exp_w_scale);
                    s_tk_ids[tid] = s_ids[tid];
                    s_tk_w[tid] = w;
                    if (cta == 0u) {
                        mega_p<uint32_t>(a.topk_ids)[tid] = s_ids[tid];
                        mega_p<float>(a.topk_w)[tid] = w;
                    }
                }
                __syncthreads();
            }

            // 10. MoE gate_up + SiTU -> moe_act[topk][ff].
            {
                const Ink2Mat gate_up = mega_load_mat(&vp->gate_up);
                const uint32_t lpr_gu = mega_lpr_val(gate_up.fmt, d / mega_fmt_epu(gate_up.fmt), false);
                const uint32_t rpg_gu = 32u / lpr_gu;
                const uint32_t r_cta_gu = INK2M_WARPS * rpg_gu;
                const uint32_t sl_gu = lane & (lpr_gu - 1u);
                const uint32_t slot_gu = lane / lpr_gu;
                const uint32_t items_gu = a.topk * a.ff;
                const uint32_t n_grp_gu = (items_gu + r_cta_gu - 1u) / r_cta_gu;
                const float inv_beta = __fdiv_rn(1.0f, a.situ_beta);
                const float inv_lb = a.situ_linear_beta > 0.0f ? __fdiv_rn(1.0f, a.situ_linear_beta) : 0.0f;
                float* act_out = mega_p<float>(a.moe_act);
                for (uint32_t grp = cta; grp < n_grp_gu; grp += n_cta) {
                    const uint32_t q = grp * r_cta_gu + warp * rpg_gu + slot_gu;
                    if (q < items_gu) {
                        const uint32_t k = q / a.ff;
                        const uint32_t p = q - k * a.ff;
                        const size_t row_g = static_cast<size_t>(s_tk_ids[k]) * (2u * a.ff) + p;
                        float gv = 0.0f, uv = 0.0f;
                        mega_row_dot_pair_smem(gate_up, row_g, row_g + a.ff, xs, sl_gu, lpr_gu, gv, uv);
                        if (sl_gu == 0u) {
                            float av = __fmul_rn(__fmul_rn(tanhf(__fmul_rn(gv, inv_beta)), a.situ_beta), mega_sigmoid(gv));
                            const float lv = a.situ_linear_beta > 0.0f
                                ? __fmul_rn(tanhf(__fmul_rn(uv, inv_lb)), a.situ_linear_beta)
                                : uv;
                            act_out[q] = __fmul_rn(av, lv);
                        }
                    }
                }
            }
        }
        mega_barrier(bar, epoch);

        // 11. MoE down + combine + ffn_post_conv + residual -> x_out (zero intermediate global buffers).
        {
            const float4* act_in = mega_p<const float4>(a.moe_act);
            const uint32_t ff4 = a.ff / 4u;
            for (uint32_t i = tid; i < a.topk * ff4; i += INK2M_THREADS) {
                xs[i] = mega_ld_act(act_in + i);
            }
            __syncthreads();
            float* ys = reinterpret_cast<float*>(xs + a.topk * ff4);
            const Ink2Mat down = mega_load_mat(&vp->down);
            const uint32_t lpr_dn = mega_lpr_val(down.fmt, a.ff / mega_fmt_epu(down.fmt), true);
            const uint32_t rpg_dn = 32u / lpr_dn;
            const uint32_t sl_dn = lane & (lpr_dn - 1u);
            const uint32_t slot_dn = lane / lpr_dn;
            const uint32_t R = INK2M_DOWN_ROWS;
            const uint32_t n_grp = (d + R - 1u) / R;
            const uint32_t items = a.topk * R;
            const uint32_t rows_step = INK2M_WARPS * rpg_dn;
            const uint32_t hist_off = 2u * kv_dim + d;
            const float* hist = mega_p<const float>(hist_ptr);
            float* hist_w = mega_p<float>(hist_ptr) + static_cast<size_t>(pos0 % a.hist_rows) * a.hist_stride;
            const uint64_t ffn_post_conv = mega_ldw(&vp->ffn_post_conv);
            const float* resid = mega_p<const float>(a.x_mid);
            float* out = mega_p<float>(mega_ldw(&vp->x_out));
            for (uint32_t grp = cta; grp < n_grp; grp += n_cta) {
                const uint32_t r0 = grp * R;
                for (uint32_t q0 = 0u; q0 < items; q0 += rows_step) {
                    const uint32_t q = q0 + warp * rpg_dn + slot_dn;
                    const uint32_t k = q / R;
                    const uint32_t cl = q - k * R;
                    const uint32_t c = r0 + cl;
                    if (q < items && c < d) {
                        const size_t row = static_cast<size_t>(s_tk_ids[k]) * d + c;
                        const float y = mega_row_dot_smem(down, row, xs + k * ff4, sl_dn, lpr_dn);
                        if (sl_dn == 0u) ys[k * R + cl] = y;
                    }
                }
                __syncthreads();
                for (uint32_t idx = tid; idx < R && r0 + idx < d; idx += INK2M_THREADS) {
                    const uint32_t c = r0 + idx;
                    float total = 0.0f;
                    for (uint32_t k = 0u; k < a.topk; ++k) total = fmaf(s_tk_w[k], ys[k * R + idx], total);
                    const float* cw = mega_p<const float>(ffn_post_conv) + static_cast<size_t>(c) * a.conv_k;
                    float sacc = 0.0f;
                    for (uint32_t j = 0u; j < a.conv_k; ++j) {
                        const int tau = static_cast<int>(j) - static_cast<int>(a.conv_k - 1u);
                        const float xv = tau >= 0 ? total : mega_conv_read(hist, pos0, tau, a.hist_rows, a.hist_stride, hist_off + c);
                        sacc = fmaf(mega_ldw(cw + j), xv, sacc);
                    }
                    const float yv = __fmul_rn(__fadd_rn(total, sacc), a.conv_scale_static);
                    out[c] = __fadd_rn(mega_ld_act(resid + c), yv);
                    hist_w[hist_off + c] = total;
                }
                if (grp + n_cta < n_grp) __syncthreads();
            }
        }
        mega_barrier(bar, epoch);
    }

    // 12. Output residual mix + output_norm -> h_final.
    if (cta == 0u) {
        if (tid < a.n_final_states) {
            s_states[tid] = mega_a_final_state(a, tid);
        }
        __syncthreads();
        mega_run_mix(s_states, a.n_final_states, a.final_x, a.output_res_query, a.h_final, 0u, a.output_norm, d, a.eps, s_w, s_p);
    }
    mega_barrier(bar, epoch);

    // 13. LM head GEMV + per-CTA argmax -> part_val, part_idx.
    {
        mega_stage_norm(a.h_final, 0u, d, a.eps, s_w, xs);
        const uint32_t lpr = mega_lpr_val(a.output.fmt, d / mega_fmt_epu(a.output.fmt), false);
        const uint32_t rpg = 32u / lpr;
        const uint32_t r_cta = INK2M_WARPS * rpg;
        const uint32_t n_grp = (a.n_final_out + r_cta - 1u) / r_cta;
        const uint32_t sl = lane & (lpr - 1u);
        const uint32_t slot = lane / lpr;
        const float inv_cap = a.softcap != 0.0f ? __fdiv_rn(1.0f, a.softcap) : 0.0f;
        float bv = INK2M_NEG_INF;
        uint32_t bi = 0u;
        float braw = INK2M_NEG_INF;
        for (uint32_t grp = cta; grp < n_grp; grp += n_cta) {
            const uint32_t row = grp * r_cta + warp * rpg + slot;
            if (row < a.n_final_out) {
                const float y = mega_row_dot_smem(a.output, row, xs, sl, lpr);
                if (sl == 0u && y >= braw) {
                    const float cv = a.softcap != 0.0f ? __fmul_rn(tanhf(__fmul_rn(y, inv_cap)), a.softcap) : y;
                    if (cv > bv || (cv == bv && row < bi)) {
                        bv = cv;
                        bi = row;
                        braw = y;
                    }
                }
            }
        }
        for (uint32_t o = lpr; o < 32u; o <<= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            s_av[warp] = bv;
            s_ai[warp] = bi;
        }
        __syncthreads();
        if (tid == 0u) {
            float v = s_av[0];
            uint32_t ix = s_ai[0];
            for (uint32_t w = 1u; w < INK2M_WARPS; ++w) {
                const float ov = s_av[w];
                const uint32_t oi = s_ai[w];
                if (ov > v || (ov == v && oi < ix)) {
                    v = ov;
                    ix = oi;
                }
            }
            mega_p<float>(a.part_val)[cta] = v;
            mega_p<uint32_t>(a.part_idx)[cta] = ix;
        }
    }
    mega_barrier(bar, epoch);

    // 14. Final argmax across CTA partials and advance Ink2Step in-place on device.
    if (cta == 0u && tid == 0u) {
        const float* pv = mega_p<const float>(a.part_val);
        const uint32_t* pi = mega_p<const uint32_t>(a.part_idx);
        float bv = mega_ld_act(pv);
        uint32_t bi = mega_ld_act(pi);
        for (uint32_t c = 1u; c < n_cta; ++c) {
            const float ov = mega_ld_act(pv + c);
            const uint32_t oi = mega_ld_act(pi + c);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        st->out_tok[0] = bi;
        st->out_val[0] = bv;
        if (a.advance != 0u) {
            st->tok[0] = bi;
            st->pos0 = pos0 + 1u;
        }
    }
}

static bool mega_args_ok(const Ink2MegaArgs& a) {
    if (a.st == 0u || a.bar == 0u || a.visits == 0u || a.n_visits == 0u || a.d == 0u || (a.d % 32u) != 0u) return false;
    if (a.n_kv_heads == 0u || a.n_heads == 0u || (a.n_heads % a.n_kv_heads) != 0u) return false;
    if ((a.n_heads / a.n_kv_heads) > INK2_MAX_GQA) return false;
    if (a.head_dim == 0u || a.head_dim > 128u || (a.head_dim % 8u) != 0u || a.rel_dim > 16u) return false;
    const uint32_t lpk = a.head_dim / 8u;
    if (lpk == 0u || lpk > 16u || (lpk & (lpk - 1u)) != 0u) return false;
    if (a.conv_k == 0u || a.conv_k > INK2_MAX_CONV || a.n_exp == 0u || a.n_exp > INK2_MAX_EXPERTS) return false;
    if (a.topk == 0u || a.topk > INK2_MAX_TOPK || a.ff == 0u || (a.ff % 32u) != 0u || a.n_final_out == 0u) return false;
    if (a.n_final_states > INK2_MAX_STATES) return false;
    return true;
}

extern "C" int32_t loopy_cuda_ink2_mega_max_ctas(const Ink2MegaArgs* args, uint32_t* out_ctas) {
    if (args == nullptr || out_ctas == nullptr || !mega_args_ok(*args)) return INK2M_BAD;
    const size_t smem = mega_smem_bytes(*args);
    int dev = 0;
    int sm_count = 170;
    int optin_smem = 48 * 1024;
    if (cudaGetDevice(&dev) != cudaSuccess) return INK2M_BAD;
    (void)cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
    (void)cudaDeviceGetAttribute(&optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    if (smem > static_cast<size_t>(optin_smem)) return static_cast<int32_t>(cudaErrorInvalidConfiguration);
    if (smem > 48u * 1024u) {
        const cudaError_t ae = cudaFuncSetAttribute(
            ink2_mega_decode_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)
        );
        if (ae != cudaSuccess) return static_cast<int32_t>(ae);
    }
    int per_sm = 0;
    const cudaError_t oe = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &per_sm, ink2_mega_decode_kernel, static_cast<int>(INK2M_THREADS), smem
    );
    if (oe != cudaSuccess) return static_cast<int32_t>(oe);
    if (per_sm < 2) {
        (void)cudaFuncSetAttribute(
            ink2_mega_decode_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared
        );
        (void)cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &per_sm, ink2_mega_decode_kernel, static_cast<int>(INK2M_THREADS), smem
        );
    }
    if (per_sm <= 0) return static_cast<int32_t>(cudaErrorInvalidConfiguration);
    const uint32_t cap = static_cast<uint32_t>(per_sm) * static_cast<uint32_t>(sm_count);
    *out_ctas = cap;
    return 0;
}

extern "C" int32_t loopy_cuda_ink2_mega_decode(uint64_t stream, const Ink2MegaArgs* args) {
    if (args == nullptr || !mega_args_ok(*args)) return INK2M_BAD;
    const Ink2MegaArgs a = *args;
    const size_t smem = mega_smem_bytes(a);
    uint32_t grid_x = a.max_ctas;
    if (grid_x == 0u) {
        const int32_t me = loopy_cuda_ink2_mega_max_ctas(&a, &grid_x);
        if (me != 0) return me;
    }
    if (grid_x > a.part_stride) grid_x = a.part_stride;
    if (grid_x == 0u) return static_cast<int32_t>(cudaErrorInvalidConfiguration);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    Ink2MegaArgs arg_copy = a;
    void* kargs[1] = { &arg_copy };
    return static_cast<int32_t>(cudaLaunchCooperativeKernel(
        reinterpret_cast<const void*>(ink2_mega_decode_kernel),
        dim3(grid_x), dim3(INK2M_THREADS), kargs, smem, s
    ));
}
