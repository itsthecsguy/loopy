// C ABI of the Inkling 2 fast prefill kernels (inkling2_prefill.cu).
// Mirrored in crates/loopy-cuda/src/inkling2_prefill.rs.
//
// Every pointer is a device address passed as uint64_t. Argument structs are copied by value
// into the kernel launch. All functions return a cudaError_t cast to int32_t (0 = success).
// Activation buffers are row major [n_tok][width]. Nothing here has run on a GPU yet.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define INK2PF_MAX_STATES 8u   // block states per residual mix (the current stream is one more)
#define INK2PF_MAX_COLS 8u     // output columns per residual mix launch
#define INK2PF_MAX_TOPK 16u
#define INK2PF_MAX_EXPERTS 256u
#define INK2PF_MAX_CONV 8u
#define INK2PF_MAX_GQA 4u
#define INK2PF_MAX_HIST_SEGS 4u
#define INK2PF_MAX_SEGS 8u     // weight matrices that share one activation in a dense GEMM
#define INK2PF_N_CLASSES 4u    // MoE tile classes of 16, 32, 64 and 128 pairs
#define INK2PF_BM 128u         // weight rows per GEMM tile
#define INK2PF_SITU_ROWS 64u   // expert channels per gate/up tile (64 gate rows + 64 up rows)

// Weight layouts, the same as the decode path (inkling2_api.h, NVFP4 layout v2):
//   F32    rows of n_cols floats.
//   Q8_0   qs: n_cols int8 per row. scales: n_cols / 32 f16 per row.
//   NVFP4  qs: n_cols / 2 bytes per row. Each 16-element sub-block is 8 bytes, byte k holds
//          element 2k in the low nibble and element 2k + 1 in the high nibble (e2m1x2 order).
//          scales: n_cols / 16 sanitized UE4M3 bytes per row. The value of an element is
//          e2m1(code) * ue4m3(scale), which equals GGML's doubled table times GGML's half scale.
//   BF16   rows of n_cols bf16.
#define INK2PF_FMT_F32 0u
#define INK2PF_FMT_Q8_0 1u
#define INK2PF_FMT_NVFP4 2u
#define INK2PF_FMT_BF16 3u

// Activation encodings for the quantized GEMMs.
//   INT16  q: s8 high byte plane [n][k], q2: u8 low byte plane [n][k], scale: f32 [n][k / 32].
//          value = (256 * hi + lo) * scale, symmetric per 32-element block.
//   INT8   q: s8 byte plane [n][k], scale: f32 [n][k / 32], symmetric per 32-element block.
//   FP4    q: e2m1x2 [n][k / 2] in the NVFP4 v2 nibble order, scale: UE4M3 [n][k / 16].
//          value = e2m1(code) * ue4m3(scale) * G, with G = gscale[row] or gconst.
//   FP4X2      FP4 plus a second term (q2, scale2) that encodes the residual of the first with
//              the same G. value = term 1 + term 2.
//   BF16       q: bf16 [n][k].
//   BF16_SPLIT q: bf16 hi [n][k], q2: bf16 lo [n][k]. value = hi + lo.
#define INK2PF_ACT_INT16 0u
#define INK2PF_ACT_FP4 1u
#define INK2PF_ACT_FP4X2 2u
#define INK2PF_ACT_INT8 3u
#define INK2PF_ACT_BF16 4u
#define INK2PF_ACT_BF16_SPLIT 5u

// Field for field the same as Ink2Mat.
typedef struct {
    uint64_t qs;
    uint64_t scales;
    uint64_t row_scale; // optional f32 per row, multiplies the row result (0 = none)
    uint32_t fmt;
    uint32_t n_rows;
    uint32_t n_cols;
    uint32_t pad;
} Ink2PfMat;

typedef struct {
    uint64_t q;
    uint64_t q2;
    uint64_t scale;
    uint64_t scale2;
    uint64_t gscale; // FP4: optional f32 [n] global scale per row
    uint32_t kind;   // INK2PF_ACT_*
    float gconst;    // FP4: global scale of every row when gscale is 0
} Ink2PfAct;

typedef struct {
    Ink2PfMat embd;   // Q8_0 or F32, n_cols = d
    uint64_t tokens;  // u32 [n_tok]
    uint64_t gamma;   // token_embd_norm weights [d]
    uint64_t out;     // [n_tok][d]
    uint32_t n_tok;
    float eps;
} Ink2PfEmbedArgs;

// One output column of the residual mix. Same meaning as Ink2MixCol.
typedef struct {
    uint64_t states[INK2PF_MAX_STATES]; // normalized block vectors, newest first, each [n_tok][d]
    uint64_t cur;                       // [n_tok][d] raw
    uint64_t query;                     // [d] weight, 0 = pass `cur` through unchanged
    uint64_t out;                       // [n_tok][d]
    uint64_t push;                      // optional [n_tok][d], receives rms(cur) with eps 1e-6
    uint32_t n_states;
    uint32_t pad;
} Ink2PfMixCol;

typedef struct {
    Ink2PfMixCol col[INK2PF_MAX_COLS];
    uint32_t n_col;
    uint32_t n_tok;
    uint32_t d;
    uint32_t pad;
} Ink2PfMixArgs;

// Per-token input preparation for the GEMMs. The prepared row is norm(x) (one input) or
// [norm(x); norm(x2)] (two inputs, the loop controller down projection). norm is the RMS norm
// with `eps` times gamma when gamma is set, or the identity when `norm` is 0. The row is then
// written in every requested encoding.
#define INK2PF_PREP_INT16 1u // a_int, kind INT16
#define INK2PF_PREP_FP4 2u   // a_fp4, kind FP4 or FP4X2, G = amax(row) / (6 * 448) per row
#define INK2PF_PREP_BF16 4u  // bf_hi and optional bf_lo (0 = single plane): x = hi (+ lo)
#define INK2PF_PREP_F32 8u   // out_f32
#define INK2PF_PREP_INT8 16u // a_int, kind INT8
typedef struct {
    uint64_t x;       // f32 [n][d]
    uint64_t x2;      // optional second input [n][d]
    uint64_t gamma;   // optional weights [d], single input only
    uint64_t out_f32; // f32 [n][w], w = d or 2 d
    uint64_t bf_hi;   // bf16 [n][w]
    uint64_t bf_lo;
    Ink2PfAct a_int;
    Ink2PfAct a_fp4;
    uint32_t n_tok;
    uint32_t d;
    uint32_t norm;
    uint32_t flags;
    float eps;
    uint32_t pad;
} Ink2PfPrepArgs;

typedef struct {
    Ink2PfPrepArgs item[3];
    uint32_t n_items;
    uint32_t pad;
} Ink2PfPrepMultiArgs;

// One weight matrix of a dense GEMM: out[col * ldo + r] = W[r, :] . x[col, :].
typedef struct {
    Ink2PfMat w;
    uint64_t out;  // f32
    uint32_t ldo;  // output row stride in floats
    uint32_t pad;
} Ink2PfSeg;

#define INK2PF_EPI_STORE 0u  // f32 out
#define INK2PF_EPI_SITU 1u   // gate/up: SiTU, then the down GEMM's activation (act_out)
#define INK2PF_EPI_ARGMAX 2u // dense single-seg: per-(row_block, token) max val (seg[0].out) & idx (act_out.q)

// Flags for Ink2PfMmArgs::fp4_flags.
#define INK2PF_MM_SF_SWAP 1u // swap scale lanes in native FP4 MMA
#define INK2PF_MM_PERSIST 2u // MoE persistent uniform-BN dispatch using plan->cursor
#define INK2PF_MM_CURSOR1 4u // advance plan->cursor[1] instead of plan->cursor[0]
#define INK2PF_MM_BN64 8u    // uniform persistent tile width BN=64 (default 32 when unset)
#define INK2PF_MM_BN16 16u   // uniform persistent tile width BN=16
#define INK2PF_MM_BN128 32u  // uniform persistent tile width BN=128

// Quantized GEMM on the tensor cores (Q8_0 and NVFP4 weights).
// Dense: seg[0 .. n_seg) share the activation `act`, columns are tokens 0 .. n_tok.
// MoE: seg[0] holds the expert stack, columns are the sorted pairs of the plan, the row block
// comes from the tile's expert and `gather` maps a pair to its activation row. n_tok holds the
// pair count. EPI_SITU tiles take 64 gate rows and the matching 64 up rows of one expert and
// write SiTU(gate, up) encoded as act_out, in pair order.
typedef struct {
    Ink2PfSeg seg[INK2PF_MAX_SEGS];
    Ink2PfAct act;
    Ink2PfAct act_out;
    uint64_t plan;       // MoE: Ink2PfPlan address, 0 = dense
    uint64_t gather;     // MoE: u32 [n_pairs] pair to activation row, 0 = identity
    uint64_t part;       // dense split-K partials, f32
    uint64_t part_cap;   // floats in part, 0 = no split-K
    uint32_t n_seg;
    uint32_t n_tok;
    uint32_t rows_per_expert;
    uint32_t epi;
    uint32_t sm_count;   // split-K targets this many CTAs
    uint32_t fp4_flags;  // bit 0: swap the two lanes that supply the weight scales (see .cu)
    float situ_beta;
    float situ_lb;
} Ink2PfMmArgs;

// MoE plan on the device. The plan buffer holds this header, then tile_exp, tile_p0 and tile_n
// as three u32 arrays of `total` entries. Class c (16 << c pairs per tile) owns the slots
// off[c] .. off[c] + cap[c]. Per expert with n pairs: n / 128 full tiles of class 3, and a rest
// of r = n % 128 pairs in the smallest class that holds it (r <= 16, 32, 64, else 128).
typedef struct {
    uint32_t n_tiles[INK2PF_N_CLASSES];
    uint32_t cap[INK2PF_N_CLASSES];
    uint32_t off[INK2PF_N_CLASSES];
    uint32_t n_pairs;
    uint32_t total;
    uint32_t cursor[2]; // device atomic cursors for persistent MoE (0 = gate_up, 1 = down)
} Ink2PfPlan;

typedef struct {
    uint64_t logits;    // router logits [n_tok][n_exp]
    uint64_t sel_bias;  // optional [n_exp] selection bias
    uint64_t sel;       // out u32 [n_tok][topk] expert ids, best first
    uint64_t weight;    // out f32 [n_tok][topk] normalized weights
    uint64_t plan;      // out Ink2PfPlan + tile arrays
    uint64_t pair_tok;  // out u32 [n_tok * topk] token of each sorted pair
    uint64_t slot_pos;  // out u32 [n_tok * topk] sorted position of slot t * topk + k
    uint32_t n_tok;
    uint32_t n_exp;
    uint32_t topk;
    uint32_t max_tiles; // tile slots in the plan buffer, at least loopy_cuda_ink2pf_plan_slots
    float w_scale;      // expert_weights_scale (0 or 1 = none)
    uint32_t bn_uniform;// 0 = legacy 4 classes, 16/32/64/128 = uniform tiles in class 0
} Ink2PfRouteArgs;

// BF16 tensor-core GEMM for the router and the loop controllers. Activations come as two bf16
// planes with x = hi + lo. BF16 weights take two MMAs (W hi, W lo), F32 weights are split the
// same way at load and take three (Wh xh, Wh xl, Wl xh). Accumulation is f32.
//   trans 0: W[m][k] at m * k_dim + k (n_rows = m, n_cols = k).
//   trans 1: W stored [k][m] (n_rows = k, n_cols = m), the controller gain and forget layout.
// x rows have stride ldx (0 = k), a multiple of 32 with columns k .. ldx zero. k needs no
// alignment with trans 1. With trans 0 it must be a multiple of 8.
#define INK2PF_BEPI_STORE 0u // out[n * ldo + m] = acc * row_scale
#define INK2PF_BEPI_SPLIT 1u // out and out_lo: bf16 hi and lo of acc at n * ldo + m (trans 0)
#define INK2PF_BEPI_CTRL 2u  // out[n][m] = (cur - tanh(w2 acc) * cur) + tanh(w acc) * msg
typedef struct {
    Ink2PfMat w;
    Ink2PfMat w2;     // CTRL: the forget matrix, same shape and format as w
    uint64_t x_hi;    // bf16 [n][k]
    uint64_t x_lo;
    uint64_t out;
    uint64_t out_lo;
    uint64_t cur;     // CTRL: f32 [n][m]
    uint64_t msg;
    uint64_t part;    // split-K partials (STORE and SPLIT), f32
    uint64_t part_cap;
    uint32_t trans;
    uint32_t m;
    uint32_t k;
    uint32_t n_tok;
    uint32_t ldo;
    uint32_t epi;
    uint32_t sm_count;
    uint32_t ldx;      // x row stride in elements, 0 = k
} Ink2PfBgemmArgs;

typedef struct {
    uint64_t y;        // f32 [n_pairs][d] expert outputs in sorted pair order
    uint64_t slot_pos; // u32 [n_tok * topk]
    uint64_t weight;   // f32 [n_tok][topk]
    uint64_t out;      // f32 [n_tok][d]
    uint32_t n_tok;
    uint32_t topk;
    uint32_t d;
    uint32_t pad;
} Ink2PfCombineArgs;

// Batched loop controllers (up to 3 controllers in one prep + down + apply sequence).
typedef struct {
    Ink2PfMat down[3];
    Ink2PfMat gain_t[3];
    Ink2PfMat forget_t[3];
    uint64_t cur[3];
    uint64_t msg[3];
    uint64_t out[3];
    uint64_t bf_ctrl_hi; // bf16 [n_ctrl][n_tok][2 * d]
    uint64_t bf_ctrl_lo; // optional bf16 [n_ctrl][n_tok][2 * d], 0 = single-plane
    uint64_t bf_g_hi;    // bf16 [n_ctrl][n_tok][ldx]
    uint64_t bf_g_lo;    // optional bf16 [n_ctrl][n_tok][ldx], 0 = single-plane
    uint64_t part;
    uint64_t part_cap;
    uint32_t n_ctrl;     // 1..=3
    uint32_t m_rank;
    uint32_t d;
    uint32_t n_tok;
    uint32_t ldx;
    uint32_t sm_count;
    float eps;
    uint32_t pad;
} Ink2PfCtrlBatchArgs;

// Fused weighted MoE combine + FFN short conv + residual.
// Writes the last min(n_tok, hist_rows) weighted MoE rows to moe_out (if non-zero) for
// pf_hist_commit without writing slot.hist concurrently while CTAs read prior chunks.
typedef struct {
    uint64_t y;
    uint64_t slot_pos;
    uint64_t weight;
    uint64_t conv_w;
    uint64_t hist;
    uint64_t resid;
    uint64_t out;
    uint64_t moe_out;
    uint32_t n_tok;
    uint32_t topk;
    uint32_t d;
    uint32_t conv_k;
    uint32_t hist_rows;
    uint32_t hist_stride;
    uint32_t hist_off;
    uint32_t pos0;
    float scale;
    uint32_t pad;
} Ink2PfCombineConvArgs;

// Static short conv over time with a residual: out = (y[t] + sum_j w[c][j] y[t - (k-1) + j]) *
// scale + resid. Inputs before the chunk come from the history ring.
typedef struct {
    uint64_t y;       // f32 [n_tok][n]
    uint64_t conv_w;  // f32 [n][conv_k], tap conv_k - 1 is the current token
    uint64_t hist;    // f32 [hist_rows][hist_stride], row = position % hist_rows
    uint64_t resid;   // optional f32 [n_tok][n]
    uint64_t out;     // f32 [n_tok][n]
    uint32_t n_tok;
    uint32_t n;
    uint32_t conv_k;
    uint32_t hist_rows;
    uint32_t hist_stride;
    uint32_t hist_off;
    uint32_t pos0;
    float scale;
} Ink2PfConvArgs;

// Copies the conv inputs of the last min(n_tok, hist_rows) chunk positions into the ring.
typedef struct {
    uint64_t src[INK2PF_MAX_HIST_SEGS]; // f32 [n_tok][n[i]]
    uint32_t n[INK2PF_MAX_HIST_SEGS];
    uint32_t off[INK2PF_MAX_HIST_SEGS];
    uint64_t hist;
    uint32_t n_seg;
    uint32_t n_tok;
    uint32_t hist_rows;
    uint32_t hist_stride;
    uint32_t pos0;
    uint32_t pad;
} Ink2PfHistArgs;

typedef struct {
    // Activations, [n_tok][...].
    uint64_t q_raw;     // [n_heads * head_dim]
    uint64_t k_raw;     // [n_kv_heads * head_dim]
    uint64_t v_raw;
    uint64_t r_raw;     // [n_heads * rel_dim]
    uint64_t sink;      // [n_heads]
    uint64_t gate_raw;  // [n_heads * head_dim]
    uint64_t k_taps;    // optional [conv_k * n_kv_heads] dynamic conv taps (full layers)
    uint64_t v_taps;
    // Weights.
    uint64_t q_clip;    // [n_heads][head_dim]
    uint64_t rel_clip;  // [n_heads][rel_dim]
    uint64_t k_conv_w;  // [kv_dim][conv_k]
    uint64_t v_conv_w;
    uint64_t rel_bias;  // [extent][rel_dim]
    // State.
    uint64_t kv_k;      // f16 [kv_cap][kv_dim], row = position % kv_cap
    uint64_t kv_v;
    uint64_t hist;      // f32 [hist_rows][hist_stride]
    // Chunk buffers.
    uint64_t kc;        // f16 [n_tok][kv_dim] processed keys of the chunk
    uint64_t vc;        // f16 [n_tok][kv_dim] processed values of the chunk
    uint64_t out;       // f32 [n_tok][n_heads * head_dim]
    uint32_t n_tok;
    uint32_t pos0;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t rel_dim;
    uint32_t extent;    // distances >= extent get zero bias
    uint32_t window;    // 0 = full attention, else keys at distance < window
    uint32_t kv_cap;
    uint32_t hist_rows;
    uint32_t hist_stride;
    uint32_t k_off;
    uint32_t v_off;
    uint32_t conv_k;
    uint32_t is_full;   // 1 = scale q and r by tau(position)
    uint32_t pad;
    float qk_clip;
    float rel_clip_t;
    float eps;          // V rms eps
    float kq_scale;     // 1 / sqrt(head_dim)
    float conv_scale;
    float inv_log_floor;
    float log_alpha;
    float pad2;
} Ink2PfAttnArgs;

int32_t loopy_cuda_ink2pf_embed(uint64_t stream, const Ink2PfEmbedArgs* args);
int32_t loopy_cuda_ink2pf_mix(uint64_t stream, const Ink2PfMixArgs* args);
int32_t loopy_cuda_ink2pf_prep(uint64_t stream, const Ink2PfPrepArgs* args);
int32_t loopy_cuda_ink2pf_prep_multi(uint64_t stream, const Ink2PfPrepMultiArgs* args);
// INT16 planes of x [n][k] without a norm (the attention output). k must be a multiple of 32.
int32_t loopy_cuda_ink2pf_quantize(uint64_t stream, uint64_t x, uint32_t n, uint32_t k, const Ink2PfAct* act);
int32_t loopy_cuda_ink2pf_mm(uint64_t stream, const Ink2PfMmArgs* args);
int32_t loopy_cuda_ink2pf_bgemm(uint64_t stream, const Ink2PfBgemmArgs* args);
int32_t loopy_cuda_ink2pf_ctrl_batch(uint64_t stream, const Ink2PfCtrlBatchArgs* args);
// Top-k, router weights and the expert-sorted plan with tile classes.
int32_t loopy_cuda_ink2pf_route(uint64_t stream, const Ink2PfRouteArgs* args);
// Tile slots a plan of n_pairs pairs over n_exp experts can need, and per class caps.
uint32_t loopy_cuda_ink2pf_plan_slots(uint32_t n_pairs, uint32_t n_exp, uint32_t* cap4);
uint32_t loopy_cuda_ink2pf_plan_slots_ex(uint32_t n_pairs, uint32_t n_exp, uint32_t bn_uniform, uint32_t* cap4);
int32_t loopy_cuda_ink2pf_moe_combine(uint64_t stream, const Ink2PfCombineArgs* args);
int32_t loopy_cuda_ink2pf_moe_combine_conv(uint64_t stream, const Ink2PfCombineConvArgs* args);
int32_t loopy_cuda_ink2pf_prepare_attrs(void);
int32_t loopy_cuda_ink2pf_conv_resid(uint64_t stream, const Ink2PfConvArgs* args);
int32_t loopy_cuda_ink2pf_hist_commit(uint64_t stream, const Ink2PfHistArgs* args);
// K and V short convs, K clip, V norm. Writes the chunk buffers kc and vc.
int32_t loopy_cuda_ink2pf_kv_prep(uint64_t stream, const Ink2PfAttnArgs* args);
// Attention of every chunk token. Reads earlier keys from the cache, chunk keys from kc and vc.
int32_t loopy_cuda_ink2pf_attn(uint64_t stream, const Ink2PfAttnArgs* args);
// Copies the last min(n_tok, kv_cap) rows of kc and vc into the cache.
int32_t loopy_cuda_ink2pf_kv_commit(uint64_t stream, const Ink2PfAttnArgs* args);
// 1 when the GEMMs take this weight shape (format, row length) as a dense or expert matrix.
int32_t loopy_cuda_ink2pf_gemm_supported(uint32_t fmt, uint32_t n_cols, uint32_t is_moe);
// 1 when this build runs the native NVFP4 MMA (sm_120a SASS) on the current device.
int32_t loopy_cuda_ink2pf_fp4_available(void);
int32_t loopy_cuda_ink2pf_mem_info(uint64_t* free_bytes, uint64_t* total_bytes);

#ifdef __cplusplus
}
#endif
