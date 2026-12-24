// Qwen4 f64 reference kernels for `loopy reference --device gpu`.
//
// Each kernel mirrors one step of crates/loopy-core/src/qwen4_cpu_ref.rs running in the
// high-precision mode (`set_ref_compute(_, true)`). The file shares no code with the production
// kernels in this directory and includes none of their headers. Dequantization of every GGML type
// is written again here from the GGML block layouts, with the same f32 expressions as
// crates/loopy-gguf/src/quant.rs.
//
// Precision contract, the same as the CPU reference:
// - weights are dequantized to f32 with the CPU's expression order;
// - matvec dot products, RMSNorm sums of squares and the two other f64 dots (PLE gate, shared
//   expert gate) accumulate in f64 in the CPU's order: lane l of 8 sums columns l, l+8, l+16, ...
//   in sequence, then ((a0+a1)+(a2+a3))+((a4+a5)+(a6+a7)) plus the tail. Products of two f32
//   values are exact in f64, so these sums equal the CPU's bit for bit, and an explicit f64 FMA
//   (one rounding) gives the same result as the CPU's multiply-then-add;
// - everything else (activations between ops, KV cache, attention dots and softmax, the Gated
//   DeltaNet state and recurrence, convolutions, MoE weights) is f32 and summed sequentially in
//   the CPU's order.
// The file is compiled with --fmad=false so nvcc never contracts a*b+c into an FMA (Rust never
// does). rf_expf is a port of expf from Arm Optimized Routines, which glibc also uses, with the fused
// multiply-adds of the FMA build that x86-64 glibc selects at run time. It matches the CPU's
// f32::exp on every input (see tests/qwen4_ref_gpu.rs). rf_log1pf is correctly rounded like glibc's.
// RoPE cos/sin come from a host table computed with Rust's powf and sin_cos.
//
// All kernels run on the legacy default stream. Speed is not a goal: kernels are small and naive.

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

typedef unsigned long long rf_ptr;

enum {
  RF_F32 = 0,
  RF_F16 = 1,
  RF_Q5_0 = 6,
  RF_Q8_0 = 8,
  RF_Q4_K = 12,
  RF_Q6_K = 14,
  RF_BF16 = 30,
};

#define RF_MAX_TOPK 64
#define RF_MAX_EXPERTS 1024

// ---------------------------------------------------------------------------------------------
// Scalar math
// ---------------------------------------------------------------------------------------------

// __exp2f_data.tab of Arm Optimized Routines (math/exp2f_data.c): tab[i] = bits(2^(i/32)) - (i << 47).
__constant__ unsigned long long rf_exp2_tab[32] = {
    0x3ff0000000000000ull, 0x3fefd9b0d3158574ull, 0x3fefb5586cf9890full, 0x3fef9301d0125b51ull,
    0x3fef72b83c7d517bull, 0x3fef54873168b9aaull, 0x3fef387a6e756238ull, 0x3fef1e9df51fdee1ull,
    0x3fef06fe0a31b715ull, 0x3feef1a7373aa9cbull, 0x3feedea64c123422ull, 0x3feece086061892dull,
    0x3feebfdad5362a27ull, 0x3feeb42b569d4f82ull, 0x3feeab07dd485429ull, 0x3feea47eb03a5585ull,
    0x3feea09e667f3bcdull, 0x3fee9f75e8ec5f74ull, 0x3feea11473eb0187ull, 0x3feea589994cce13ull,
    0x3feeace5422aa0dbull, 0x3feeb737b0cdc5e5ull, 0x3feec49182a3f090ull, 0x3feed503b23e255dull,
    0x3feee89f995ad3adull, 0x3feeff76f2fb5e47ull, 0x3fef199bdd85529cull, 0x3fef3720dcef9069ull,
    0x3fef5818dcfba487ull, 0x3fef7c97337b9b5full, 0x3fefa4afa2a490daull, 0x3fefd0765b6e4540ull,
};

// Port of math/expf.c from Arm Optimized Routines, Copyright (c) 2017-2019, Arm Limited, used under
// the MIT license (see THIRD_PARTY_NOTICES.md). As in the x86-64 FMA build of glibc's copy, the
// k/r split and the polynomial both use fused multiply-adds.
__device__ float rf_expf(float x) {
  const double inv_ln2_n = 0x1.71547652b82fep+5;  // 32 / ln 2
  const double shift = 0x1.8p+52;
  const double c0 = 0x1.c6af84b912394p-20;  // poly_scaled
  const double c1 = 0x1.ebfce50fac4f3p-13;
  const double c2 = 0x1.62e42ff0c52d6p-6;
  uint32_t ux = __float_as_uint(x);
  uint32_t abstop = (ux >> 20) & 0x7ff;
  if (abstop >= 0x42b) {  // |x| >= 88 or x is inf/nan
    if (ux == 0xff800000u) return 0.0f;
    if (abstop >= 0x7f8) return x + x;
    if (x > 0x1.62e42ep6f) return __uint_as_float(0x7f800000u);
    if (x < -0x1.9fe368p6f) return 0.0f;
  }
  double xd = (double)x;
  double kd = __fma_rn(inv_ln2_n, xd, shift);
  unsigned long long ki = (unsigned long long)__double_as_longlong(kd);
  kd = kd - shift;
  double r = __fma_rn(inv_ln2_n, xd, -kd);
  unsigned long long t = rf_exp2_tab[ki & 31];
  t += ki << 47;
  double s = __longlong_as_double((long long)t);
  double z = __fma_rn(c0, r, c1);
  double r2 = r * r;
  double y = __fma_rn(c2, r, 1.0);
  y = __fma_rn(z, r2, y);
  y = y * s;
  return (float)y;
}

// log1pf, correctly rounded like glibc 2.41's log1pf (which the CPU's f32::ln_1p calls). Rounding
// a double log1p is correct except where the exact result lies within about 1e-10 ulp of an f32
// midpoint. The exhaustive test found exactly 7 such inputs in (-1, 5e8], the range softplus
// uses (its argument is exp(x) with x <= 20); for those the table holds the correctly rounded
// value (checked against a 60-digit ln(1 + x)).
__device__ float rf_log1pf(float x) {
  uint32_t u = __float_as_uint(x);
  switch (u) {
    case 0x35400003u: return __uint_as_float(0x353fffffu);
    case 0x3710001bu: return __uint_as_float(0x370ffff3u);
    case 0x3efd81adu: return __uint_as_float(0x3ecdeee1u);
    case 0x41078febu: return __uint_as_float(0x400fe5e7u);
    case 0xb53ffffdu: return __uint_as_float(0xb5400001u);
    case 0xb70fffe5u: return __uint_as_float(0xb710000du);
    case 0xbb0ec8c4u: return __uint_as_float(0xbb0ef0a5u);
    default: return (float)log1p((double)x);
  }
}

__device__ __forceinline__ float rf_sigmoid(float x) { return 1.0f / (1.0f + rf_expf(-x)); }
__device__ __forceinline__ float rf_silu(float x) { return x * rf_sigmoid(x); }
__device__ __forceinline__ float rf_softplus(float x) {
  return x > 20.0f ? x : rf_log1pf(rf_expf(x));
}

// ---------------------------------------------------------------------------------------------
// Dequantization (GGML block layouts; the f32 expressions follow loopy-gguf quant.rs)
// ---------------------------------------------------------------------------------------------

__device__ __forceinline__ uint32_t rf_u16(const uint8_t* p) {
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8);
}

// IEEE binary16 to binary32, exact. NaN gets the quiet bit like the `half` crate.
__device__ float rf_f16(uint32_t h) {
  uint32_t sign = (h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t man = h & 0x3ffu;
  if (exp == 0) {
    float v = (float)man * 5.9604644775390625e-8f;  // man * 2^-24, exact
    return sign ? -v : v;
  }
  if (exp == 31) {
    return __uint_as_float(sign | 0x7f800000u | (man ? (0x00400000u | (man << 13)) : 0u));
  }
  return __uint_as_float(sign | ((exp + 112u) << 23) | (man << 13));
}

template <int T>
__device__ float rf_deq(const uint8_t* row, long long i);

template <>
__device__ float rf_deq<RF_F32>(const uint8_t* row, long long i) {
  const uint8_t* p = row + i * 4;
  uint32_t u = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
               ((uint32_t)p[3] << 24);
  return __uint_as_float(u);
}

template <>
__device__ float rf_deq<RF_F16>(const uint8_t* row, long long i) {
  return rf_f16(rf_u16(row + i * 2));
}

template <>
__device__ float rf_deq<RF_BF16>(const uint8_t* row, long long i) {
  return __uint_as_float(rf_u16(row + i * 2) << 16);
}

// Q8_0: 34 bytes per 32 values: f16 d, i8 qs[32]. y = q * d.
template <>
__device__ float rf_deq<RF_Q8_0>(const uint8_t* row, long long i) {
  const uint8_t* blk = row + (i >> 5) * 34;
  float d = rf_f16(rf_u16(blk));
  int q = (int)(int8_t)blk[2 + (i & 31)];
  return (float)q * d;
}

// Q5_0: 22 bytes per 32 values: f16 d, u32 qh, u8 qs[16]. Value j < 16 is the low nibble of
// qs[j] with bit 4 from qh bit j; value j + 16 is the high nibble with bit 4 from qh bit j + 16.
template <>
__device__ float rf_deq<RF_Q5_0>(const uint8_t* row, long long i) {
  const uint8_t* blk = row + (i >> 5) * 22;
  float d = rf_f16(rf_u16(blk));
  uint32_t qh = (uint32_t)blk[2] | ((uint32_t)blk[3] << 8) | ((uint32_t)blk[4] << 16) |
                ((uint32_t)blk[5] << 24);
  int j = (int)(i & 31);
  int x;
  if (j < 16) {
    uint32_t byte = blk[6 + j];
    uint32_t xh = ((qh >> j) << 4) & 0x10u;
    x = (int)((byte & 0x0fu) | xh) - 16;
  } else {
    int jj = j - 16;
    uint32_t byte = blk[6 + jj];
    uint32_t xh = (qh >> (jj + 12)) & 0x10u;
    x = (int)((byte >> 4) | xh) - 16;
  }
  return (float)x * d;
}

// Q4_K: 144 bytes per 256 values: f16 d, f16 dmin, u8 scales[12] (8 packed 6-bit scale/min
// pairs), u8 qs[128]. Group g of 64 values uses qs[32g..32g+32]: low nibbles for the first 32
// with pair 2g, high nibbles for the next 32 with pair 2g+1. y = (d * sc) * q - dmin * m.
template <>
__device__ float rf_deq<RF_Q4_K>(const uint8_t* row, long long i) {
  const uint8_t* blk = row + (i >> 8) * 144;
  float d = rf_f16(rf_u16(blk));
  float dmin = rf_f16(rf_u16(blk + 2));
  const uint8_t* sc = blk + 4;
  const uint8_t* qs = blk + 16;
  int e = (int)(i & 255);
  int g = e >> 6;
  int hi = (e >> 5) & 1;
  int l = e & 31;
  int j = 2 * g + hi;
  uint32_t s, m;
  if (j < 4) {
    s = sc[j] & 63u;
    m = sc[j + 4] & 63u;
  } else {
    s = (sc[j + 4] & 0x0fu) | ((uint32_t)(sc[j - 4] >> 6) << 4);
    m = (sc[j + 4] >> 4) | ((uint32_t)(sc[j] >> 6) << 4);
  }
  uint32_t byte = qs[g * 32 + l];
  uint32_t q = hi ? (byte >> 4) : (byte & 0x0fu);
  float d1 = d * (float)s;
  float min1 = dmin * (float)m;
  return d1 * (float)q - min1;
}

// Q6_K: 210 bytes per 256 values: u8 ql[128], u8 qh[64], i8 scales[16], f16 d. Each half of 128
// values uses ql[64h..], qh[32h..], scales[8h..]; quarter k of a half takes nibble (k & 2 ? high :
// low) of ql[l + 32 * (k & 1)] and bits 2k..2k+1 of qh[l], minus 32. y = (d * scale) * q.
template <>
__device__ float rf_deq<RF_Q6_K>(const uint8_t* row, long long i) {
  const uint8_t* blk = row + (i >> 8) * 210;
  const uint8_t* ql = blk;
  const uint8_t* qh = blk + 128;
  const uint8_t* sc = blk + 192;
  float d = rf_f16(rf_u16(blk + 208));
  int e = (int)(i & 255);
  int half = e >> 7;
  int n = e & 127;
  int quarter = n >> 5;
  int l = n & 31;
  const uint8_t* ql_p = ql + half * 64;
  const uint8_t* qh_p = qh + half * 32;
  const uint8_t* sc_p = sc + half * 8;
  int is = l >> 4;
  uint32_t h = qh_p[l];
  uint32_t lo = ql_p[l + ((quarter & 1) ? 32 : 0)];
  uint32_t nib = (quarter & 2) ? (lo >> 4) : (lo & 0x0fu);
  uint32_t hb = (h >> (2 * quarter)) & 3u;
  int q = (int)(nib | (hb << 4)) - 32;
  float scale = (float)(int8_t)sc_p[is + 2 * quarter];
  return d * scale * (float)q;
}

// ---------------------------------------------------------------------------------------------
// f64 dot products in the CPU's order
// ---------------------------------------------------------------------------------------------

// ((a0+a1)+(a2+a3))+((a4+a5)+(a6+a7)) over the 8 lanes of the group that holds `acc`, using lanes
// base..base+7 of the warp. Every lane of the warp must call it.
__device__ __forceinline__ double rf_combine8(double acc, int base) {
  double v0 = __shfl_sync(0xffffffffu, acc, base + 0);
  double v1 = __shfl_sync(0xffffffffu, acc, base + 1);
  double v2 = __shfl_sync(0xffffffffu, acc, base + 2);
  double v3 = __shfl_sync(0xffffffffu, acc, base + 3);
  double v4 = __shfl_sync(0xffffffffu, acc, base + 4);
  double v5 = __shfl_sync(0xffffffffu, acc, base + 5);
  double v6 = __shfl_sync(0xffffffffu, acc, base + 6);
  double v7 = __shfl_sync(0xffffffffu, acc, base + 7);
  return ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
}

// The serial sums below load RF_U values into registers before folding them in, so a thread has
// RF_U loads in flight instead of one. The fold order is unchanged.
#define RF_U 16

// dot_f32_f64acc(a, b) for one full warp; every lane gets the result.
__device__ double rf_dot8_warp(const float* a, const float* b, int n) {
  int lane = threadIdx.x & 31;
  int chunks = n / 8;
  double acc = 0.0;
  if (lane < 8) {
    int c = 0;
    for (; c + RF_U <= chunks; c += RF_U) {
      float av[RF_U], bv[RF_U];
#pragma unroll
      for (int u = 0; u < RF_U; ++u) {
        av[u] = a[(c + u) * 8 + lane];
        bv[u] = b[(c + u) * 8 + lane];
      }
#pragma unroll
      for (int u = 0; u < RF_U; ++u) acc = __fma_rn((double)av[u], (double)bv[u], acc);
    }
    for (; c < chunks; ++c) {
      int e = c * 8 + lane;
      acc = __fma_rn((double)a[e], (double)b[e], acc);
    }
  }
  double tail = 0.0;
  for (int e = chunks * 8; e < n; ++e) tail = __fma_rn((double)a[e], (double)b[e], tail);
  double s = rf_combine8(acc, 0);
  return s + tail;
}

// Largest x (in floats) staged in shared memory by the matvec kernel.
#define RF_XS_MAX 12288

// out[b][row] = sum_c W_b[row][c] * x_b[c] for rows < rows, with W_b at w + ids[b] * mat_stride
// (or b * mat_stride without ids). 8 threads per row, 32 rows per 256-thread block. x_b is first
// copied to shared memory when it fits.
template <int T>
__global__ void rf_matvec_k(const uint8_t* __restrict__ w, unsigned long long row_bytes, int rows,
                            int cols, const float* __restrict__ x, float* __restrict__ out,
                            const int* __restrict__ ids, unsigned long long mat_stride,
                            int x_stride, int out_stride) {
  extern __shared__ float xs[];
  int b = blockIdx.y;
  long long mat = ids ? (long long)ids[b] : (long long)b;
  const uint8_t* wb = w + (unsigned long long)mat * mat_stride;
  const float* xb = x + (long long)b * x_stride;
  float* ob = out + (long long)b * out_stride;
  const float* xv = xb;
  if (cols <= RF_XS_MAX) {
    for (int i = threadIdx.x; i < cols; i += blockDim.x) xs[i] = xb[i];
    __syncthreads();
    xv = xs;
  }
  int row = blockIdx.x * 32 + (threadIdx.x >> 3);
  int l = threadIdx.x & 7;
  bool valid = row < rows;
  const uint8_t* rp = wb + (unsigned long long)(valid ? row : 0) * row_bytes;
  int chunks = cols / 8;
  double acc = 0.0;
  if (valid) {
    int c = 0;
    for (; c + RF_U <= chunks; c += RF_U) {
      float wv[RF_U], xx[RF_U];
#pragma unroll
      for (int u = 0; u < RF_U; ++u) {
        int e = (c + u) * 8 + l;
        wv[u] = rf_deq<T>(rp, e);
        xx[u] = xv[e];
      }
#pragma unroll
      for (int u = 0; u < RF_U; ++u) acc = __fma_rn((double)wv[u], (double)xx[u], acc);
    }
    for (; c < chunks; ++c) {
      int e = c * 8 + l;
      acc = __fma_rn((double)rf_deq<T>(rp, e), (double)xv[e], acc);
    }
  }
  double s = rf_combine8(acc, (threadIdx.x & 31) & ~7);
  if (valid && l == 0) {
    double tail = 0.0;
    for (int e = chunks * 8; e < cols; ++e)
      tail = __fma_rn((double)rf_deq<T>(rp, e), (double)xv[e], tail);
    ob[row] = (float)(s + tail);
  }
}

template <int T>
__global__ void rf_dequant_k(const uint8_t* __restrict__ src, long long n, float* __restrict__ dst) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = rf_deq<T>(src, i);
}

// ---------------------------------------------------------------------------------------------
// Element-wise and small kernels
// ---------------------------------------------------------------------------------------------

// RMSNorm of n_groups rows of `len`: out = x * inv_rms * w, inv_rms = (f32)(1 / sqrt(sum_sq / len +
// eps)) in f64. One warp per row. In place is fine (each lane rewrites only what it reads last).
__global__ void rf_rmsnorm_k(const float* x, const float* w, int w_group_stride, int len, float eps,
                             float* out) {
  const float* xg = x + (long long)blockIdx.x * len;
  float* og = out + (long long)blockIdx.x * len;
  const float* wg = w ? w + (long long)blockIdx.x * w_group_stride : nullptr;
  double ss = rf_dot8_warp(xg, xg, len);
  float inv = (float)(1.0 / sqrt(ss / (double)len + (double)eps));
  __syncwarp();
  for (int i = threadIdx.x; i < len; i += 32) {
    float v = xg[i] * inv;
    if (wg) v = v * wg[i];
    og[i] = v;
  }
}

__global__ void rf_replicate_k(const float* src, int d, int hc, float* dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < d * hc) dst[i] = src[i % d];
}

__global__ void rf_scale_k(float* x, int n, const float* s) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = x[i] * s[0];
}

// HC pre-mix tail of the down projection: lo = silu(inv_hc * v), inject = inv_hc * v.
__global__ void rf_hc_lo_k(const float* lo_src, int n_lo, const float* inj_src, int n_inj,
                           float inv_hc, float* lo, float* inj) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n_lo) lo[i] = rf_silu(inv_hc * lo_src[i]);
  if (inj && i < n_inj) inj[i] = inv_hc * inj_src[i];
}

// cur[j] = inv_hc * sum_s xn[s][j] * sigmoid(gate[s][j]), s in order.
__global__ void rf_hc_collapse_k(const float* xn, const float* gate, int hc, int d, float inv_hc,
                                 float* cur) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= d) return;
  float sum = 0.0f;
  for (int s = 0; s < hc; ++s) {
    int idx = s * d + j;
    sum += xn[idx] * rf_sigmoid(gate[idx]);
  }
  cur[j] = inv_hc * sum;
}

// res[s][j] += (2 * sigmoid(inject[s])) * out[j].
__global__ void rf_hc_post_k(float* res, const float* out, const float* inj, int hc, int d) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= hc * d) return;
  int s = i / d;
  int j = i - s * d;
  float w = 2.0f * rf_sigmoid(inj[s]);
  res[i] += w * out[j];
}

// PLE gate: one warp per stream s. dot = (f32)dot8(key_s, query_s) * inv_sqrt_d;
// gate = sigmoid(sign(dot) * sqrt(max(|dot|, eps))); gated[s][i] = value[i] * gate.
__global__ void rf_ple_gate_k(const float* key, const float* query, const float* value, int d,
                              float inv_sqrt_d, float gate_eps, float* gated) {
  int s = blockIdx.x;
  float dot = (float)rf_dot8_warp(key + (long long)s * d, query + (long long)s * d, d);
  dot = dot * inv_sqrt_d;
  float sgn = dot > 0.0f ? 1.0f : (dot < 0.0f ? -1.0f : 0.0f);
  float gate = rf_sigmoid(sgn * sqrtf(fmaxf(fabsf(dot), gate_eps)));
  for (int i = threadIdx.x; i < d; i += 32) gated[(long long)s * d + i] = value[i] * gate;
}

// PLE dilated causal conv over the normed gated signal, history shift, and residual add:
// res[c] = (res[c] + gated[c]) + silu(sum_k w[c][k] * x_k).
__global__ void rf_ple_conv_k(float* res, const float* gated, const float* normed,
                              const float* conv_w, float* state, int hc_dim, int kern, int dil,
                              int hist) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= hc_dim) return;
  float acc = 0.0f;
  for (int k = 0; k < kern; ++k) {
    int tap = k * dil;
    float xv = tap < hist ? state[(long long)tap * hc_dim + c] : normed[c];
    acc += conv_w[(long long)c * kern + k] * xv;
  }
  float conv_out = rf_silu(acc);
  if (hist > 0) {
    for (int t = 0; t + 1 < hist; ++t)
      state[(long long)t * hc_dim + c] = state[(long long)(t + 1) * hc_dim + c];
    state[(long long)(hist - 1) * hc_dim + c] = normed[c];
  }
  res[c] = res[c] + gated[c] + conv_out;
}

// beta = sigmoid(beta_raw), g = softplus(alpha_raw + dt_bias) * ssm_a.
__global__ void rf_gdn_gates_k(const float* beta_raw, const float* alpha_raw, const float* dt_bias,
                               const float* ssm_a, int h_v, float* beta, float* g) {
  int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= h_v) return;
  beta[h] = rf_sigmoid(beta_raw[h]);
  g[h] = rf_softplus(alpha_raw[h] + dt_bias[h]) * ssm_a[h];
}

// Depthwise causal conv1d + SiLU over `channels`, then the history shift.
__global__ void rf_gdn_conv_k(const float* qkv, const float* conv_w, float* state, int channels,
                              int d_conv, int hist, float* out) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) return;
  long long wb = (long long)c * d_conv;
  float acc = 0.0f;
  for (int k = 0; k < hist; ++k) acc += conv_w[wb + k] * state[(long long)k * channels + c];
  acc += conv_w[wb + hist] * qkv[c];
  out[c] = rf_silu(acc);
  if (hist > 0) {
    for (int t = 0; t + 1 < hist; ++t)
      state[(long long)t * channels + c] = state[(long long)(t + 1) * channels + c];
    state[(long long)(hist - 1) * channels + c] = qkv[c];
  }
}

// In-place L2 norm of n_heads contiguous heads (f32 sequential sum of squares).
__global__ void rf_l2norm_k(float* x, int n_heads, int head_dim, float eps) {
  int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= n_heads) return;
  float* p = x + (long long)h * head_dim;
  float sq = 0.0f;
  for (int i = 0; i < head_dim; ++i) sq += p[i] * p[i];
  float inv = 1.0f / sqrtf(sq + eps);
  for (int i = 0; i < head_dim; ++i) p[i] = p[i] * inv;
}

// Gated DeltaNet recurrence, one thread per (hv, j). state[hv][j][i] = S_hv[i, j].
__global__ void rf_gdn_recur_k(const float* q, const float* k, const float* v, const float* g,
                               const float* beta, float* state, int h_v, int h_k, int head_dim,
                               float scale, float* out) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= h_v * head_dim) return;
  int hv = t / head_dim;
  int j = t - hv * head_dim;
  int hk = hv % h_k;
  float decay = rf_expf(g[hv]);
  float beta_h = beta[hv];
  const float* qv = q + (long long)hk * head_dim;
  const float* kv_ = k + (long long)hk * head_dim;
  float* rowp = state + ((long long)hv * head_dim + j) * head_dim;
  float kv = 0.0f;
  int i = 0;
  for (; i + RF_U <= head_dim; i += RF_U) {
    float r[RF_U], kk[RF_U];
#pragma unroll
    for (int u = 0; u < RF_U; ++u) {
      r[u] = rowp[i + u];
      kk[u] = kv_[i + u];
    }
#pragma unroll
    for (int u = 0; u < RF_U; ++u) {
      float decayed = r[u] * decay;
      rowp[i + u] = decayed;
      kv += decayed * kk[u];
    }
  }
  for (; i < head_dim; ++i) {
    float decayed = rowp[i] * decay;
    rowp[i] = decayed;
    kv += decayed * kv_[i];
  }
  float delta = (v[(long long)hv * head_dim + j] - kv) * beta_h;
  float acc = 0.0f;
  i = 0;
  for (; i + RF_U <= head_dim; i += RF_U) {
    float r[RF_U], kk[RF_U], qq[RF_U];
#pragma unroll
    for (int u = 0; u < RF_U; ++u) {
      r[u] = rowp[i + u];
      kk[u] = kv_[i + u];
      qq[u] = qv[i + u];
    }
#pragma unroll
    for (int u = 0; u < RF_U; ++u) {
      float updated = r[u] + kk[u] * delta;
      rowp[i + u] = updated;
      acc += updated * qq[u];
    }
  }
  for (; i < head_dim; ++i) {
    float updated = rowp[i] + kv_[i] * delta;
    rowp[i] = updated;
    acc += updated * qv[i];
  }
  out[t] = scale * acc;
}

__global__ void rf_mul_sigmoid_k(const float* a, const float* z, int n, float* out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = a[i] * rf_sigmoid(z[i]);
}

// Split the per-head interleaved [q | gate] projection.
__global__ void rf_qsa_split_k(const float* qfull, int n_heads, int hd, float* q, float* gate) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_heads * hd) return;
  int h = i / hd;
  int j = i - h * hd;
  q[i] = qfull[(long long)h * 2 * hd + j];
  gate[i] = qfull[(long long)h * 2 * hd + hd + j];
}

// NeoX split-half RoPE on the first 2 * half dims of each head with host-made cos/sin.
__global__ void rf_rope_k(float* x, int n_heads, int head_stride, int half, const float* cosv,
                          const float* sinv) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n_heads * half) return;
  int h = t / half;
  int i = t - h * half;
  float* p = x + (long long)h * head_stride;
  float c = cosv[i];
  float s = sinv[i];
  float x0 = p[i];
  float x1 = p[i + half];
  p[i] = x0 * c - x1 * s;
  p[i + half] = x0 * s + x1 * c;
}

// Mean of kpool consecutive raw indexer keys: sum in order, then multiply by inv.
__global__ void rf_pool_mean_k(const float* raw, int kpool, int dim, float inv, float* mean) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim) return;
  float m = 0.0f;
  for (int r = 0; r < kpool; ++r) m += raw[(long long)r * dim + i];
  mean[i] = m * inv;
}

// Lightning Indexer block score: sum over heads of relu(q_h . k_pool[b]) times idx_scale.
__global__ void rf_index_scores_k(const float* q, int nh, int hd, const float* pool, int n_blocks,
                                  float idx_scale, float* scores) {
  int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= n_blocks) return;
  const float* kp = pool + (long long)b * hd;
  float sum = 0.0f;
  for (int h = 0; h < nh; ++h) {
    const float* qh = q + (long long)h * hd;
    float dot = 0.0f;
    for (int i = 0; i < hd; ++i) dot += qh[i] * kp[i];
    if (dot > 0.0f) sum += dot;
  }
  scores[b] = sum * idx_scale;
}

// scores[h][si] = (q_h . K[idx[si]][kv_h]) * kq_scale. kc is [pos][n_kv * hd].
__global__ void rf_attn_scores_k(const float* q, const float* kc, const int* idx, int L, int n_heads,
                                 int n_kv, int hd, float kq_scale, float* scores) {
  long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (long long)n_heads * L) return;
  int h = (int)(t / L);
  int si = (int)(t - (long long)h * L);
  int kv_h = h / (n_heads / n_kv);
  int c = idx ? idx[si] : si;
  const float* qh = q + (long long)h * hd;
  const float* kh = kc + ((long long)c * n_kv + kv_h) * hd;
  float dot = 0.0f;
  int j = 0;
  for (; j + RF_U <= hd; j += RF_U) {
    float qq[RF_U], kk[RF_U];
#pragma unroll
    for (int u = 0; u < RF_U; ++u) {
      qq[u] = qh[j + u];
      kk[u] = kh[j + u];
    }
#pragma unroll
    for (int u = 0; u < RF_U; ++u) dot += qq[u] * kk[u];
  }
  for (; j < hd; ++j) dot += qh[j] * kh[j];
  scores[t] = dot * kq_scale;
}

// softmax_inplace on each of n_rows rows: max, exp(v - max), sequential sum, multiply by 1/sum.
__global__ void rf_softmax_rows_k(float* s, int L) {
  __shared__ float red[256];
  __shared__ float total;
  float* r = s + (long long)blockIdx.x * L;
  int tid = threadIdx.x;
  float m = -INFINITY;
  for (int i = tid; i < L; i += 256) m = fmaxf(m, r[i]);
  red[tid] = m;
  __syncthreads();
  for (int w = 128; w > 0; w >>= 1) {
    if (tid < w) red[tid] = fmaxf(red[tid], red[tid + w]);
    __syncthreads();
  }
  float max_v = red[0];
  for (int i = tid; i < L; i += 256) r[i] = rf_expf(r[i] - max_v);
  __syncthreads();
  if (tid == 0) {
    float sum = 0.0f;
    for (int i = 0; i < L; ++i) sum += r[i];
    total = sum;
  }
  __syncthreads();
  float sum = total;
  if (sum > 0.0f) {
    float inv = 1.0f / sum;
    for (int i = tid; i < L; i += 256) r[i] = r[i] * inv;
  }
}

// out[h][j] = (sum_si p[h][si] * V[idx[si]][kv_h][j]) * sigmoid(gate[h][j]).
__global__ void rf_attn_out_k(const float* p, const float* vc, const int* idx, int L, int n_heads,
                              int n_kv, int vd, const float* gate, float* out) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n_heads * vd) return;
  int h = t / vd;
  int j = t - h * vd;
  int kv_h = h / (n_heads / n_kv);
  const float* ph = p + (long long)h * L;
  float acc = 0.0f;
  int si = 0;
  for (; si + RF_U <= L; si += RF_U) {
    float pp[RF_U], vv[RF_U];
#pragma unroll
    for (int u = 0; u < RF_U; ++u) {
      int c = idx ? idx[si + u] : si + u;
      pp[u] = ph[si + u];
      vv[u] = vc[((long long)c * n_kv + kv_h) * vd + j];
    }
#pragma unroll
    for (int u = 0; u < RF_U; ++u) acc += pp[u] * vv[u];
  }
  for (; si < L; ++si) {
    int c = idx ? idx[si] : si;
    acc += ph[si] * vc[((long long)c * n_kv + kv_h) * vd + j];
  }
  out[t] = acc * rf_sigmoid(gate[t]);
}

// Router top-k on softmaxed probs: highest prob first, ties to the lower expert id; weights are
// prob / max(sum of the top-k probs in rank order, eps). One 256-thread block: each pass picks
// the best untaken expert with a tree reduction (a selection, so the order does not matter), and
// thread 0 sums the k probs in rank order.
__global__ void rf_moe_topk_k(const float* probs, int n_exp, int top_k, float eps, int* ids,
                              float* w) {
  __shared__ unsigned char taken[RF_MAX_EXPERTS];
  __shared__ float bp[256];
  __shared__ int bi[256];
  __shared__ int sel[RF_MAX_TOPK];
  int tid = threadIdx.x;
  for (int e = tid; e < n_exp; e += 256) taken[e] = 0;
  __syncthreads();
  for (int k = 0; k < top_k; ++k) {
    int best = -1;
    for (int e = tid; e < n_exp; e += 256) {
      if (taken[e]) continue;
      if (best < 0 || probs[e] > probs[best]) best = e;  // e increases: ties keep the lower id
    }
    bi[tid] = best;
    bp[tid] = best >= 0 ? probs[best] : 0.0f;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
      if (tid < s) {
        int a = bi[tid], b = bi[tid + s];
        if (b >= 0 && (a < 0 || bp[tid + s] > bp[tid] || (bp[tid + s] == bp[tid] && b < a))) {
          bi[tid] = b;
          bp[tid] = bp[tid + s];
        }
      }
      __syncthreads();
    }
    if (tid == 0) {
      sel[k] = bi[0];
      taken[bi[0]] = 1;
    }
    __syncthreads();
  }
  if (tid == 0) {
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) sum += probs[sel[k]];
    float denom = fmaxf(sum, eps);
    for (int k = 0; k < top_k; ++k) {
      ids[k] = sel[k];
      w[k] = probs[sel[k]] / denom;
    }
  }
}

__global__ void rf_swiglu_k(const float* g, const float* u, int n, float* out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = rf_silu(g[i]) * u[i];
}

// out[0] = sigmoid((f32)dot8(a, b)). One warp.
__global__ void rf_dot_sigmoid_k(const float* a, const float* b, int n, float* out) {
  double dot = rf_dot8_warp(a, b, n);
  if (threadIdx.x == 0) out[0] = rf_sigmoid((float)dot);
}

// out[j] = sum_k w[k] * down[k][j] (rank order) + sh_gate * sh_out[j].
__global__ void rf_moe_combine_k(const float* down, const float* w, int top_k, int d,
                                 const float* sh_out, const float* sh_gate, float* out) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= d) return;
  float acc = 0.0f;
  for (int k = 0; k < top_k; ++k) acc += w[k] * down[(long long)k * d + j];
  acc += sh_gate[0] * sh_out[j];
  out[j] = acc;
}

// Test hook: out[i] = f(float_from_bits(start + i)), f = 0 expf, 1 log1pf.
__global__ void rf_test_math_k(int fn, unsigned int start, int n, float* out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float x = __uint_as_float(start + (unsigned int)i);
  out[i] = fn == 0 ? rf_expf(x) : rf_log1pf(x);
}

// ---------------------------------------------------------------------------------------------
// C ABI
// ---------------------------------------------------------------------------------------------

#define RF_P(T, p) reinterpret_cast<T>(static_cast<uintptr_t>(p))

static inline int rf_blocks(long long n, int t) { return (int)((n + t - 1) / t); }
static inline int rf_err() { return (int)cudaGetLastError(); }

extern "C" {

int lref_malloc(rf_ptr* out, unsigned long long bytes) {
  void* p = nullptr;
  cudaError_t e = cudaMalloc(&p, bytes);
  *out = (rf_ptr)(uintptr_t)p;
  return (int)e;
}
int lref_free(rf_ptr p) { return (int)cudaFree(RF_P(void*, p)); }
int lref_memset0(rf_ptr p, unsigned long long bytes) {
  return (int)cudaMemset(RF_P(void*, p), 0, bytes);
}
int lref_h2d(rf_ptr dst, const void* src, unsigned long long bytes) {
  return (int)cudaMemcpy(RF_P(void*, dst), src, bytes, cudaMemcpyHostToDevice);
}
int lref_d2h(void* dst, rf_ptr src, unsigned long long bytes) {
  return (int)cudaMemcpy(dst, RF_P(const void*, src), bytes, cudaMemcpyDeviceToHost);
}
int lref_d2d(rf_ptr dst, rf_ptr src, unsigned long long bytes) {
  return (int)cudaMemcpy(RF_P(void*, dst), RF_P(const void*, src), bytes, cudaMemcpyDeviceToDevice);
}
int lref_sync(void) { return (int)cudaDeviceSynchronize(); }
const char* lref_error_string(int code) { return cudaGetErrorString((cudaError_t)code); }
int lref_mem_info(unsigned long long* free_b, unsigned long long* total_b) {
  size_t f = 0, t = 0;
  cudaError_t e = cudaMemGetInfo(&f, &t);
  *free_b = f;
  *total_b = t;
  return (int)e;
}

// Returns -1 for an unsupported type.
int lref_dequant(int type, rf_ptr src, long long n, rf_ptr dst) {
  const uint8_t* s = RF_P(const uint8_t*, src);
  float* d = RF_P(float*, dst);
  int nb = rf_blocks(n, 256);
  if (n <= 0) return 0;
  switch (type) {
    case RF_F32: rf_dequant_k<RF_F32><<<nb, 256>>>(s, n, d); break;
    case RF_F16: rf_dequant_k<RF_F16><<<nb, 256>>>(s, n, d); break;
    case RF_BF16: rf_dequant_k<RF_BF16><<<nb, 256>>>(s, n, d); break;
    case RF_Q8_0: rf_dequant_k<RF_Q8_0><<<nb, 256>>>(s, n, d); break;
    case RF_Q5_0: rf_dequant_k<RF_Q5_0><<<nb, 256>>>(s, n, d); break;
    case RF_Q4_K: rf_dequant_k<RF_Q4_K><<<nb, 256>>>(s, n, d); break;
    case RF_Q6_K: rf_dequant_k<RF_Q6_K><<<nb, 256>>>(s, n, d); break;
    default: return -1;
  }
  return rf_err();
}

int lref_matvec(int type, rf_ptr w, unsigned long long row_bytes, int rows, int cols, rf_ptr x,
                rf_ptr out, int batch, rf_ptr ids, unsigned long long mat_stride, int x_stride,
                int out_stride) {
  if (rows <= 0 || batch <= 0) return 0;
  dim3 grid((unsigned)rf_blocks(rows, 32), (unsigned)batch);
  const uint8_t* wp = RF_P(const uint8_t*, w);
  const float* xp = RF_P(const float*, x);
  float* op = RF_P(float*, out);
  const int* ip = RF_P(const int*, ids);
  size_t smem = cols <= RF_XS_MAX ? (size_t)cols * sizeof(float) : 0;
#define RF_MV(T) rf_matvec_k<T><<<grid, 256, smem>>>(wp, row_bytes, rows, cols, xp, op, ip, mat_stride, x_stride, out_stride)
  switch (type) {
    case RF_F32: RF_MV(RF_F32); break;
    case RF_F16: RF_MV(RF_F16); break;
    case RF_BF16: RF_MV(RF_BF16); break;
    case RF_Q8_0: RF_MV(RF_Q8_0); break;
    case RF_Q5_0: RF_MV(RF_Q5_0); break;
    case RF_Q4_K: RF_MV(RF_Q4_K); break;
    case RF_Q6_K: RF_MV(RF_Q6_K); break;
    default: return -1;
  }
#undef RF_MV
  return rf_err();
}

int lref_rmsnorm(rf_ptr x, rf_ptr w, int w_group_stride, int n_groups, int len, float eps,
                 rf_ptr out) {
  rf_rmsnorm_k<<<n_groups, 32>>>(RF_P(const float*, x), RF_P(const float*, w), w_group_stride,
                                  len, eps, RF_P(float*, out));
  return rf_err();
}

int lref_replicate(rf_ptr src, int d, int hc, rf_ptr dst) {
  rf_replicate_k<<<rf_blocks((long long)d * hc, 256), 256>>>(RF_P(const float*, src), d, hc,
                                                               RF_P(float*, dst));
  return rf_err();
}

int lref_scale(rf_ptr x, int n, rf_ptr s) {
  rf_scale_k<<<rf_blocks(n, 256), 256>>>(RF_P(float*, x), n, RF_P(const float*, s));
  return rf_err();
}

int lref_hc_lo(rf_ptr lo_src, int n_lo, rf_ptr inj_src, int n_inj, float inv_hc, rf_ptr lo,
               rf_ptr inj) {
  int n = n_lo > n_inj ? n_lo : n_inj;
  rf_hc_lo_k<<<rf_blocks(n, 256), 256>>>(RF_P(const float*, lo_src), n_lo,
                                          RF_P(const float*, inj_src), n_inj, inv_hc,
                                          RF_P(float*, lo), RF_P(float*, inj));
  return rf_err();
}

int lref_hc_collapse(rf_ptr xn, rf_ptr gate, int hc, int d, float inv_hc, rf_ptr cur) {
  rf_hc_collapse_k<<<rf_blocks(d, 256), 256>>>(RF_P(const float*, xn), RF_P(const float*, gate),
                                                hc, d, inv_hc, RF_P(float*, cur));
  return rf_err();
}

int lref_hc_post(rf_ptr res, rf_ptr out, rf_ptr inj, int hc, int d) {
  rf_hc_post_k<<<rf_blocks((long long)hc * d, 256), 256>>>(
      RF_P(float*, res), RF_P(const float*, out), RF_P(const float*, inj), hc, d);
  return rf_err();
}

int lref_ple_gate(rf_ptr key, rf_ptr query, rf_ptr value, int hc, int d, float inv_sqrt_d,
                  float gate_eps, rf_ptr gated) {
  rf_ple_gate_k<<<hc, 32>>>(RF_P(const float*, key), RF_P(const float*, query),
                             RF_P(const float*, value), d, inv_sqrt_d, gate_eps,
                             RF_P(float*, gated));
  return rf_err();
}

int lref_ple_conv(rf_ptr res, rf_ptr gated, rf_ptr normed, rf_ptr conv_w, rf_ptr state, int hc_dim,
                  int kern, int dil, int hist) {
  rf_ple_conv_k<<<rf_blocks(hc_dim, 256), 256>>>(
      RF_P(float*, res), RF_P(const float*, gated), RF_P(const float*, normed),
      RF_P(const float*, conv_w), RF_P(float*, state), hc_dim, kern, dil, hist);
  return rf_err();
}

int lref_gdn_gates(rf_ptr beta_raw, rf_ptr alpha_raw, rf_ptr dt_bias, rf_ptr ssm_a, int h_v,
                   rf_ptr beta, rf_ptr g) {
  rf_gdn_gates_k<<<rf_blocks(h_v, 64), 64>>>(
      RF_P(const float*, beta_raw), RF_P(const float*, alpha_raw), RF_P(const float*, dt_bias),
      RF_P(const float*, ssm_a), h_v, RF_P(float*, beta), RF_P(float*, g));
  return rf_err();
}

int lref_gdn_conv(rf_ptr qkv, rf_ptr conv_w, rf_ptr state, int channels, int d_conv, int hist,
                  rf_ptr out) {
  rf_gdn_conv_k<<<rf_blocks(channels, 256), 256>>>(RF_P(const float*, qkv),
                                                    RF_P(const float*, conv_w),
                                                    RF_P(float*, state), channels, d_conv, hist,
                                                    RF_P(float*, out));
  return rf_err();
}

int lref_l2norm(rf_ptr x, int n_heads, int head_dim, float eps) {
  rf_l2norm_k<<<rf_blocks(n_heads, 64), 64>>>(RF_P(float*, x), n_heads, head_dim, eps);
  return rf_err();
}

int lref_gdn_recur(rf_ptr q, rf_ptr k, rf_ptr v, rf_ptr g, rf_ptr beta, rf_ptr state, int h_v,
                   int h_k, int head_dim, float scale, rf_ptr out) {
  rf_gdn_recur_k<<<rf_blocks((long long)h_v * head_dim, 128), 128>>>(
      RF_P(const float*, q), RF_P(const float*, k), RF_P(const float*, v), RF_P(const float*, g),
      RF_P(const float*, beta), RF_P(float*, state), h_v, h_k, head_dim, scale,
      RF_P(float*, out));
  return rf_err();
}

int lref_mul_sigmoid(rf_ptr a, rf_ptr z, int n, rf_ptr out) {
  rf_mul_sigmoid_k<<<rf_blocks(n, 256), 256>>>(RF_P(const float*, a), RF_P(const float*, z), n,
                                                RF_P(float*, out));
  return rf_err();
}

int lref_qsa_split(rf_ptr qfull, int n_heads, int hd, rf_ptr q, rf_ptr gate) {
  rf_qsa_split_k<<<rf_blocks((long long)n_heads * hd, 256), 256>>>(
      RF_P(const float*, qfull), n_heads, hd, RF_P(float*, q), RF_P(float*, gate));
  return rf_err();
}

int lref_rope(rf_ptr x, int n_heads, int head_stride, int half, rf_ptr cosv, rf_ptr sinv) {
  rf_rope_k<<<rf_blocks((long long)n_heads * half, 128), 128>>>(
      RF_P(float*, x), n_heads, head_stride, half, RF_P(const float*, cosv),
      RF_P(const float*, sinv));
  return rf_err();
}

int lref_pool_mean(rf_ptr raw, int kpool, int dim, float inv, rf_ptr mean) {
  rf_pool_mean_k<<<rf_blocks(dim, 128), 128>>>(RF_P(const float*, raw), kpool, dim, inv,
                                                RF_P(float*, mean));
  return rf_err();
}

int lref_index_scores(rf_ptr q, int nh, int hd, rf_ptr pool, int n_blocks, float idx_scale,
                      rf_ptr scores) {
  if (n_blocks <= 0) return 0;
  rf_index_scores_k<<<rf_blocks(n_blocks, 128), 128>>>(RF_P(const float*, q), nh, hd,
                                                        RF_P(const float*, pool), n_blocks,
                                                        idx_scale, RF_P(float*, scores));
  return rf_err();
}

int lref_attn_scores(rf_ptr q, rf_ptr kc, rf_ptr idx, int L, int n_heads, int n_kv, int hd,
                     float kq_scale, rf_ptr scores) {
  rf_attn_scores_k<<<rf_blocks((long long)n_heads * L, 128), 128>>>(
      RF_P(const float*, q), RF_P(const float*, kc), RF_P(const int*, idx), L, n_heads, n_kv, hd,
      kq_scale, RF_P(float*, scores));
  return rf_err();
}

int lref_softmax_rows(rf_ptr s, int n_rows, int L) {
  rf_softmax_rows_k<<<n_rows, 256>>>(RF_P(float*, s), L);
  return rf_err();
}

int lref_attn_out(rf_ptr p, rf_ptr vc, rf_ptr idx, int L, int n_heads, int n_kv, int vd,
                  rf_ptr gate, rf_ptr out) {
  rf_attn_out_k<<<rf_blocks((long long)n_heads * vd, 128), 128>>>(
      RF_P(const float*, p), RF_P(const float*, vc), RF_P(const int*, idx), L, n_heads, n_kv, vd,
      RF_P(const float*, gate), RF_P(float*, out));
  return rf_err();
}

int lref_moe_topk(rf_ptr probs, int n_exp, int top_k, float eps, rf_ptr ids, rf_ptr w) {
  if (n_exp > RF_MAX_EXPERTS || top_k > RF_MAX_TOPK || top_k > n_exp) return -1;
  rf_moe_topk_k<<<1, 256>>>(RF_P(const float*, probs), n_exp, top_k, eps, RF_P(int*, ids),
                          RF_P(float*, w));
  return rf_err();
}

int lref_swiglu(rf_ptr g, rf_ptr u, int n, rf_ptr out) {
  rf_swiglu_k<<<rf_blocks(n, 256), 256>>>(RF_P(const float*, g), RF_P(const float*, u), n,
                                           RF_P(float*, out));
  return rf_err();
}

int lref_dot_sigmoid(rf_ptr a, rf_ptr b, int n, rf_ptr out) {
  rf_dot_sigmoid_k<<<1, 32>>>(RF_P(const float*, a), RF_P(const float*, b), n, RF_P(float*, out));
  return rf_err();
}

int lref_moe_combine(rf_ptr down, rf_ptr w, int top_k, int d, rf_ptr sh_out, rf_ptr sh_gate,
                     rf_ptr out) {
  rf_moe_combine_k<<<rf_blocks(d, 256), 256>>>(RF_P(const float*, down), RF_P(const float*, w),
                                                top_k, d, RF_P(const float*, sh_out),
                                                RF_P(const float*, sh_gate), RF_P(float*, out));
  return rf_err();
}

int lref_test_math(int fn, unsigned int start, int n, rf_ptr out) {
  rf_test_math_k<<<rf_blocks(n, 256), 256>>>(fn, start, n, RF_P(float*, out));
  return rf_err();
}

}  // extern "C"
