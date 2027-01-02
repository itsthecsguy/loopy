#![cfg(any(target_os = "macos", target_os = "ios"))]
//! Microbenchmark suite for Muse Glimmer 1.5 30B + DFlash-2 Metal kernels across
//! exact model shapes, quant types, and token windows (T=1, T=8, T=16, T=64).
//! Run with:
//!   cargo test -p loopy-metal --release --test glimmer_kernel_profile -- --ignored --nocapture

use std::sync::Arc;

use loopy_gguf::{pack_q4q_ilv4_groups, q4q_ilv4_words, GgmlType};
use loopy_metal::glimmer_dflash2::{DflBlockAttnParams, DflConvParams, GlimmerDFlash2Ops};
use loopy_metal::glimmer_ops::{
    GlimmerOps, GlmAttnParams, GlmPostNormResParams, GlmRmsParams, GlmSwigluParams,
};
use loopy_metal::qwen4_quant::{Q4Epilogue, Q4Mat, Qwen4QuantKernels};
use loopy_metal::{CommandBatch, MetalDevice, PipelineCache, QuantType};

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03)
    }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn fill(&mut self, buf: &mut [u8]) {
        for c in buf.chunks_mut(8) {
            let v = self.next().to_le_bytes();
            c.copy_from_slice(&v[..c.len()]);
        }
    }
}

fn quant_to_ggml(ty: QuantType) -> GgmlType {
    match ty {
        QuantType::IQ1S => GgmlType::IQ1_S,
        QuantType::IQ2XXS => GgmlType::IQ2_XXS,
        QuantType::IQ2XS => GgmlType::IQ2_XS,
        QuantType::IQ2S => GgmlType::IQ2_S,
        QuantType::IQ3XXS => GgmlType::IQ3_XXS,
        QuantType::IQ3S => GgmlType::IQ3_S,
        QuantType::IQ4XS => GgmlType::IQ4_XS,
        QuantType::Q4_0 => GgmlType::Q4_0,
        QuantType::Q8_0 => GgmlType::Q8_0,
        QuantType::Q3K => GgmlType::Q3_K,
        QuantType::Q4K => GgmlType::Q4_K,
        QuantType::Q5K => GgmlType::Q5_K,
        QuantType::Q6K => GgmlType::Q6_K,
        _ => panic!("unsupported {ty:?}"),
    }
}

fn make_weight_buf(
    dev: &MetalDevice,
    rng: &mut Rng,
    ty: QuantType,
    rows: usize,
    cols: usize,
    ilv: bool,
) -> (Arc<loopy_metal::MetalBuffer>, usize) {
    let gty = quant_to_ggml(ty);
    let rb = gty.row_byte_size(cols as u64).unwrap();
    let mut raw = vec![0u8; rows * rb];
    rng.fill(&mut raw);
    // Keep f16 block scales valid and small (0.01f = 0x211F) so no NaNs/Infs occur
    let bb = gty.type_size();
    let n_blocks = cols / 256;
    for r in 0..rows {
        for b in 0..n_blocks {
            let off = r * rb + b * bb;
            raw[off] = 0x1f;
            raw[off + 1] = 0x21;
            if matches!(ty, QuantType::Q4K | QuantType::Q5K) {
                raw[off + 2] = 0x1f;
                raw[off + 3] = 0x21;
            }
        }
    }
    if ilv {
        if let Some(words) = q4q_ilv4_words(gty) {
            let mut packed = vec![0u8; (rows / 4) * n_blocks * words * 16];
            pack_q4q_ilv4_groups(&raw, bb, n_blocks, words, rows / 4, &mut packed);
            let nbytes = packed.len();
            return (dev.alloc_shared_init(&packed, None).unwrap(), nbytes);
        }
    }
    let nbytes = raw.len();
    (dev.alloc_shared_init(&raw, None).unwrap(), nbytes)
}

fn median_gpu_ms(iters: usize, mut f: impl FnMut() -> f64) -> f64 {
    let _ = f();
    let _ = f();
    let mut ts = Vec::with_capacity(iters);
    for _ in 0..iters {
        ts.push(f());
    }
    ts.sort_by(f64::total_cmp);
    ts[ts.len() / 2]
}

fn batched_gpu_ms(dev: &MetalDevice, reps: usize, mut encode: impl FnMut(&CommandBatch<'_>)) -> f64 {
    // Warm up pipeline + ramp GPU clocks to P0
    let w = CommandBatch::begin(dev, None, None).unwrap();
    encode(&w);
    w.commit_and_wait().unwrap();
    median_gpu_ms(5, || {
        let cmd = CommandBatch::begin(dev, None, None).unwrap();
        for r in 0..reps {
            if r > 0 {
                cmd.memory_barrier_buffers();
            }
            encode(&cmd);
        }
        cmd.commit_and_wait().unwrap().0.gpu_ms / (reps as f64)
    })
}

#[test]
#[ignore]
fn profile_glimmer_dense_kernels() {
    let dev = MetalDevice::system_default().expect("Metal device");
    let cache = Arc::new(PipelineCache::new(dev.clone()));
    let q4q = Qwen4QuantKernels::new(cache);
    let mut rng = Rng::new(0xBEEF_CAFE);

    // Exact Glimmer 30B FFN Down shape (6656 x 19968) and FFN Gate/Up shape (19968 x 6656)
    let max_dim = 19968usize;
    let x_data: Vec<f32> = (0..64 * max_dim).map(|i| ((i % 97) as f32 - 48.0) * 0.01).collect();
    let x_buf = dev.alloc_shared_init(&x_data, None).unwrap();
    let xh_buf = dev
        .alloc_private(Qwen4QuantKernels::mmh_halves(max_dim as u32, 64) * 2, None)
        .unwrap();
    let out_buf = dev.alloc_private(64 * max_dim * 4, None).unwrap();

    let types = [
        (QuantType::IQ1S, true, "IQ1_S  ilv"),
        (QuantType::IQ2XXS, true, "IQ2_XXS ilv"),
        (QuantType::IQ2XS, true, "IQ2_XS ilv"),
        (QuantType::IQ2S, true, "IQ2_S  ilv"),
        (QuantType::IQ3XXS, true, "IQ3_XXS ilv"),
        (QuantType::IQ3S, true, "IQ3_S  ilv"),
        (QuantType::Q4K, false, "Q4_K   raw"),
    ];

    println!("\n=== FFN Gate/Up Single Matrix [19968 x 6656] (ms / GB/s) ===");
    println!(
        "{:<12} {:>6} | {:>10} {:>10} | {:>10} {:>10} {:>10} | {:>10} {:>10} {:>10} | {:>10} {:>10}",
        "Quant", "MB", "T1 w4", "T1 w8", "T8 m4/4", "T8 m2/4", "T8 mmh8", "T16 m4/4", "T16 m2/4", "T16 mmh16", "T64 mmh141", "T64 mmh241"
    );

    let rows = 19968u32;
    let cols = 6656u32;
    for &(ty, ilv, label) in &types {
        let (w_buf, nbytes) = make_weight_buf(&dev, &mut rng, ty, rows as usize, cols as usize, ilv);
        let mat = Q4Mat {
            w: w_buf.full_view(),
            ty,
            rows,
            cols,
            out: out_buf.full_view(),
            out_stride: rows,
            ilv: ilv && loopy_metal::qwen4_quant::ilv_words(ty).is_some(),
        };
        let mb = nbytes as f64 / 1e6;

        let t1_w4 = batched_gpu_ms(&dev, 6, |cmd| {
            q4q.gemv_wide(cmd, std::slice::from_ref(&mat), &x_buf.full_view(), cols, 4).unwrap();
        });
        let t1_w8 = batched_gpu_ms(&dev, 6, |cmd| {
            q4q.gemv_wide(cmd, std::slice::from_ref(&mat), &x_buf.full_view(), cols, 8).unwrap();
        });
        let t8_m44 = batched_gpu_ms(&dev, 6, |cmd| {
            q4q.mma_multi_tiled(cmd, std::slice::from_ref(&mat), &x_buf.full_view(), cols, 8, 4, 1, 4, true).unwrap();
        });
        let t8_m24 = batched_gpu_ms(&dev, 6, |cmd| {
            q4q.mma_multi_tiled(cmd, std::slice::from_ref(&mat), &x_buf.full_view(), cols, 8, 2, 1, 4, true).unwrap();
        });
        let t8_mmh = batched_gpu_ms(&dev, 6, |cmd| {
            q4q.to_half(cmd, &x_buf.full_view(), &xh_buf.full_view(), cols, 8).unwrap();
            cmd.memory_barrier_buffers();
            q4q.mmh_small_multi(cmd, std::slice::from_ref(&mat), &xh_buf.full_view(), cols, 8, 8).unwrap();
        });
        let t16_m44 = batched_gpu_ms(&dev, 4, |cmd| {
            q4q.mma_multi_tiled(cmd, std::slice::from_ref(&mat), &x_buf.full_view(), cols, 16, 4, 2, 4, true).unwrap();
        });
        let t16_m24 = batched_gpu_ms(&dev, 4, |cmd| {
            q4q.mma_multi_tiled(cmd, std::slice::from_ref(&mat), &x_buf.full_view(), cols, 16, 2, 2, 4, true).unwrap();
        });
        let t16_mmh = batched_gpu_ms(&dev, 4, |cmd| {
            q4q.to_half(cmd, &x_buf.full_view(), &xh_buf.full_view(), cols, 16).unwrap();
            cmd.memory_barrier_buffers();
            q4q.mmh_small_multi(cmd, std::slice::from_ref(&mat), &xh_buf.full_view(), cols, 16, 16).unwrap();
        });
        let t64_141 = batched_gpu_ms(&dev, 2, |cmd| {
            q4q.to_half(cmd, &x_buf.full_view(), &xh_buf.full_view(), cols, 64).unwrap();
            cmd.memory_barrier_buffers();
            q4q.mmh_multi(cmd, std::slice::from_ref(&mat), &xh_buf.full_view(), cols, 64, 1, 4, 1, None).unwrap();
        });
        let t64_241 = batched_gpu_ms(&dev, 2, |cmd| {
            q4q.to_half(cmd, &x_buf.full_view(), &xh_buf.full_view(), cols, 64).unwrap();
            cmd.memory_barrier_buffers();
            q4q.mmh_multi(cmd, std::slice::from_ref(&mat), &xh_buf.full_view(), cols, 64, 2, 4, 1, None).unwrap();
        });

        println!(
            "{:<12} {:>6.1} | {:>4.3}/{:>4.0} {:>4.3}/{:>4.0} | {:>4.3}/{:>4.0} {:>4.3}/{:>4.0} {:>4.3}/{:>4.0} | {:>4.3}/{:>4.0} {:>4.3}/{:>4.0} {:>4.3}/{:>4.0} | {:>4.3}/{:>4.0} {:>4.3}/{:>4.0}",
            label, mb,
            t1_w4, mb / t1_w4, t1_w8, mb / t1_w8,
            t8_m44, mb / t8_m44, t8_m24, mb / t8_m24, t8_mmh, mb / t8_mmh,
            t16_m44, mb / t16_m44, t16_m24, mb / t16_m24, t16_mmh, mb / t16_mmh,
            t64_141, mb / t64_141, t64_241, mb / t64_241,
        );
    }

    // FFN Down [6656 x 19968]
    println!("\n=== FFN Down Matrix [6656 x 19968] (ms / GB/s) ===");
    let rows = 6656u32;
    let cols = 19968u32;
    for &(ty, ilv, label) in &[
        (QuantType::IQ2XXS, true, "IQ2_XXS ilv"),
        (QuantType::IQ2XS, true, "IQ2_XS ilv"),
        (QuantType::IQ3XXS, true, "IQ3_XXS ilv"),
        (QuantType::IQ3S, true, "IQ3_S  ilv"),
    ] {
        let (w_buf, nbytes) = make_weight_buf(&dev, &mut rng, ty, rows as usize, cols as usize, ilv);
        let mat = Q4Mat {
            w: w_buf.full_view(),
            ty,
            rows,
            cols,
            out: out_buf.full_view(),
            out_stride: rows,
            ilv,
        };
        let mb = nbytes as f64 / 1e6;
        let t1_w4 = batched_gpu_ms(&dev, 6, |cmd| {
            q4q.gemv_wide(cmd, std::slice::from_ref(&mat), &x_buf.full_view(), cols, 4).unwrap();
        });
        let t1_w8 = batched_gpu_ms(&dev, 6, |cmd| {
            q4q.gemv_wide(cmd, std::slice::from_ref(&mat), &x_buf.full_view(), cols, 8).unwrap();
        });
        let t8_m44 = batched_gpu_ms(&dev, 6, |cmd| {
            q4q.mma_multi_tiled(cmd, std::slice::from_ref(&mat), &x_buf.full_view(), cols, 8, 4, 1, 4, true).unwrap();
        });
        let t8_mmh = batched_gpu_ms(&dev, 6, |cmd| {
            q4q.to_half(cmd, &x_buf.full_view(), &xh_buf.full_view(), cols, 8).unwrap();
            cmd.memory_barrier_buffers();
            q4q.mmh_small_multi(cmd, std::slice::from_ref(&mat), &xh_buf.full_view(), cols, 8, 8).unwrap();
        });
        let t16_m44 = batched_gpu_ms(&dev, 4, |cmd| {
            q4q.mma_multi_tiled(cmd, std::slice::from_ref(&mat), &x_buf.full_view(), cols, 16, 4, 2, 4, true).unwrap();
        });
        let t16_mmh = batched_gpu_ms(&dev, 4, |cmd| {
            q4q.to_half(cmd, &x_buf.full_view(), &xh_buf.full_view(), cols, 16).unwrap();
            cmd.memory_barrier_buffers();
            q4q.mmh_small_multi(cmd, std::slice::from_ref(&mat), &xh_buf.full_view(), cols, 16, 16).unwrap();
        });
        let t64_141 = batched_gpu_ms(&dev, 2, |cmd| {
            q4q.to_half(cmd, &x_buf.full_view(), &xh_buf.full_view(), cols, 64).unwrap();
            cmd.memory_barrier_buffers();
            q4q.mmh_multi(cmd, std::slice::from_ref(&mat), &xh_buf.full_view(), cols, 64, 1, 4, 1, None).unwrap();
        });
        println!(
            "{:<12} {:>6.1} | T1w4 {:>5.3} ({:>4.0}) T1w8 {:>5.3} ({:>4.0}) | T8m44 {:>5.3} T8mmh {:>5.3} | T16m44 {:>5.3} T16mmh {:>5.3} | T64mmh {:>5.3}",
            label, mb, t1_w4, mb / t1_w4, t1_w8, mb / t1_w8, t8_m44, t8_mmh, t16_m44, t16_mmh, t64_141
        );
    }
}

#[test]
#[ignore]
fn profile_glimmer_attn_and_misc() {
    let dev = MetalDevice::system_default().expect("Metal device");
    let cache = Arc::new(PipelineCache::new(dev.clone()));
    let gops = GlimmerOps::new(cache.clone());
    let dops = GlimmerDFlash2Ops::new(cache.clone());
    let q4q = Qwen4QuantKernels::new(cache);

    // 1. Target GQA-16 FlashAttention (f16 vs q8) at kv_len = 512 and 2048
    let n_heads = 32u32;
    let n_kv_heads = 2u32;
    let hd = 128u32;
    let q_dim = n_heads * hd;
    let kv_dim = n_kv_heads * hd;
    let cap = 2048u32;

    let q_buf = dev.alloc_private(64 * q_dim as usize * 4, None).unwrap();
    let gate_buf = dev.alloc_private(64 * q_dim as usize * 4, None).unwrap();
    let out_buf = dev.alloc_private(64 * q_dim as usize * 4, None).unwrap();
    let part_buf = dev.alloc_private(GlimmerOps::attn_partial_floats(64, 32, 128) * 4, None).unwrap();
    let kv_k_f16 = dev.alloc_private(cap as usize * kv_dim as usize * 2, None).unwrap();
    let kv_v_f16 = dev.alloc_private(cap as usize * kv_dim as usize * 2, None).unwrap();
    let kv_k_q8 = dev.alloc_private(cap as usize * kv_dim as usize, None).unwrap();
    let kv_v_q8 = dev.alloc_private(cap as usize * kv_dim as usize, None).unwrap();
    let kv_ks = dev.alloc_private(cap as usize * n_kv_heads as usize * 2, None).unwrap();
    let kv_vs = dev.alloc_private(cap as usize * n_kv_heads as usize * 2, None).unwrap();
    let node_k_f16 = dev.alloc_private(32 * kv_dim as usize * 2, None).unwrap();
    let node_v_f16 = dev.alloc_private(32 * kv_dim as usize * 2, None).unwrap();
    let node_k_q8 = dev.alloc_private(32 * kv_dim as usize, None).unwrap();
    let node_v_q8 = dev.alloc_private(32 * kv_dim as usize, None).unwrap();
    let node_ks = dev.alloc_private(32 * n_kv_heads as usize * 2, None).unwrap();
    let node_vs = dev.alloc_private(32 * n_kv_heads as usize * 2, None).unwrap();
    let meta = dev.alloc_shared_zeroed((64 + 64 * 32) * 4, None).unwrap();

    println!("\n=== Target Attention GQA-16 (1 layer, ms; x52 for full pass) ===");
    for &kv_len in &[512u32, 2048u32] {
        for &n_tok in &[1u32, 8u32, 16u32, 64u32] {
            let n_splits = GlimmerOps::choose_splits_gqa(kv_len + n_tok, n_tok, n_heads, n_kv_heads, hd, 0);
            let p = GlmAttnParams {
                n_tok,
                n_heads,
                n_kv_heads,
                hd,
                q_stride: q_dim,
                gate_stride: q_dim,
                out_stride: q_dim,
                kv_dim,
                kv_slot_stride: cap * kv_dim,
                pos0: kv_len - n_tok,
                slot0: 0,
                sliding_window: 0,
                is_swa: 0,
                mode: 0,
                n_splits,
                scale: 1.0 / (hd as f32).sqrt(),
            };
            let ms_f16 = batched_gpu_ms(&dev, 8, |cmd| {
                gops.attn_gated(
                    cmd, &q_buf.full_view(), &kv_k_f16.full_view(), &kv_v_f16.full_view(),
                    &node_k_f16.full_view(), &node_v_f16.full_view(), &meta.full_view(),
                    &part_buf.full_view(), &gate_buf.full_view(), &out_buf.full_view(), p,
                ).unwrap();
            });
            let ms_q8 = batched_gpu_ms(&dev, 8, |cmd| {
                gops.attn_gated_q8(
                    cmd, &q_buf.full_view(), &kv_k_q8.full_view(), &kv_v_q8.full_view(),
                    &kv_ks.full_view(), &kv_vs.full_view(),
                    &node_k_q8.full_view(), &node_v_q8.full_view(),
                    &node_ks.full_view(), &node_vs.full_view(),
                    &meta.full_view(), &part_buf.full_view(), &gate_buf.full_view(), &out_buf.full_view(), p,
                ).unwrap();
            });
            println!(
                "kv={kv_len:4} T={n_tok:2} (splits={n_splits:2}): f16={ms_f16:.3}ms (52L={:.1}ms)  q8={ms_q8:.3}ms (52L={:.1}ms)",
                ms_f16 * 52.0, ms_q8 * 52.0
            );
        }
    }

    // 2. DFlash-2 Block Attention (n_heads=32, n_kv_heads=8, gqa=4) & Conv
    let d_kv_dim = 8 * 128u32;
    let d_ctx_k = dev.alloc_private(cap as usize * d_kv_dim as usize * 2, None).unwrap();
    let d_ctx_v = dev.alloc_private(cap as usize * d_kv_dim as usize * 2, None).unwrap();
    let d_blk_k = dev.alloc_private(16 * d_kv_dim as usize * 4, None).unwrap();
    let d_blk_v = dev.alloc_private(16 * d_kv_dim as usize * 4, None).unwrap();
    println!("\n=== DFlash-2 Block Attn (1 layer, ms; x5 for full draft) ===");
    for &n_ctx in &[512u32, 2048u32] {
        for &n_block in &[8u32, 16u32] {
            let p = DflBlockAttnParams {
                n_ctx,
                n_block,
                n_heads: 32,
                n_kv_heads: 8,
                hd: 128,
                kv_dim: d_kv_dim,
                sliding_window: 0,
                is_swa: 0,
                n_splits: 1,
                scale: 1.0 / (128.0f32).sqrt(),
                ctx_cap: cap,
                _pad1: 0,
            };
            let ms = median_gpu_ms(9, || {
                let cmd = CommandBatch::begin(&dev, None, None).unwrap();
                dops.block_attn(
                    &cmd, &q_buf.full_view(), &d_ctx_k.full_view(), &d_ctx_v.full_view(),
                    &d_blk_k.full_view(), &d_blk_v.full_view(), &part_buf.full_view(), &out_buf.full_view(), p,
                ).unwrap();
                cmd.commit_and_wait().unwrap().0.gpu_ms
            });
            println!("dfl n_ctx={n_ctx:4} n_block={n_block:2}: {ms:.3}ms (5L={:.2}ms)", ms * 5.0);
        }
    }

    // 3. 1-bit Coarse LM Head [202048 x 6656]
    let vocab = 202048u32;
    let cols = 6656u32;
    let vocab_pad = vocab.next_multiple_of(128);
    let w_bits = dev.alloc_private((cols / 64) as usize * vocab_pad as usize * 8, None).unwrap();
    let rnorm = dev.alloc_private(vocab as usize * 4, None).unwrap();
    let x_h = dev.alloc_private(16 * cols as usize * 4, None).unwrap();
    let cand_ids = dev.alloc_private(16 * 1024 * 4, None).unwrap();
    let cand_vals = dev.alloc_private(16 * 1024 * 4, None).unwrap();
    println!("\n=== 1-bit Coarse LM Head [202048 x 6656] ===");
    for &n_tok in &[1u32, 8u32, 16u32] {
        let ms = batched_gpu_ms(&dev, 4, |cmd| {
            q4q.head_coarse_1b(
                cmd, vocab, cols, &w_bits.full_view(), &rnorm.full_view(), &x_h.full_view(),
                &cand_ids.full_view(), &cand_vals.full_view(), n_tok, cols, 128, 8,
            ).unwrap();
        });
        let mb = (cols / 64) as f64 * vocab_pad as f64 * 8.0 / 1e6;
        println!("head_coarse_1b T={n_tok:2}: {ms:.3}ms ({:.1} GB/s over {mb:.1} MB)", mb / ms);
    }

    // 4. Elementwise kernels (x52 layers)
    let d = 6656u32;
    let ff = 19968u32;
    let bx = dev.alloc_private(64 * ff as usize * 4, None).unwrap();
    let by = dev.alloc_private(64 * ff as usize * 4, None).unwrap();
    let bo = dev.alloc_private(64 * ff as usize * 4, None).unwrap();
    let bw = dev.alloc_private(d as usize * 4, None).unwrap();
    let bd = dev.alloc_private(16 * 1664 * 4, None).unwrap();
    let bb = dev.alloc_private(4 * d as usize * 4, None).unwrap();
    println!("\n=== Elementwise (1 layer ms / 52L ms) ===");
    for &n_tok in &[1u32, 8u32, 16u32, 64u32] {
        let ms_norm = median_gpu_ms(9, || {
            let cmd = CommandBatch::begin(&dev, None, None).unwrap();
            gops.post_norm_res_pre_norm(
                &cmd, &bx.full_view(), &by.full_view(), &bw.full_view(), &bw.full_view(), &bo.full_view(),
                GlmPostNormResParams { n_tok, d, x_stride: d, y_stride: d, eps: 1e-6, pre_eps: 1e-6, out_stride: d, act_quant: 0 },
            ).unwrap();
            cmd.commit_and_wait().unwrap().0.gpu_ms
        });
        let ms_swi = median_gpu_ms(9, || {
            let cmd = CommandBatch::begin(&dev, None, None).unwrap();
            gops.swiglu(
                &cmd, &bx.full_view(), &by.full_view(), &bo.full_view(),
                GlmSwigluParams { n_tok, ff, gate_stride: ff, up_stride: ff, out_stride: ff, act_quant: 0, ..Default::default() },
            ).unwrap();
            cmd.commit_and_wait().unwrap().0.gpu_ms
        });
        let ms_rms = median_gpu_ms(9, || {
            let cmd = CommandBatch::begin(&dev, None, None).unwrap();
            gops.rms_norm(
                &cmd, &bx.full_view(), &bw.full_view(), &bo.full_view(),
                GlmRmsParams { n_tok, d, x_stride: d, out_stride: d, act_quant: 0, eps: 1e-6, ..Default::default() },
            ).unwrap();
            cmd.commit_and_wait().unwrap().0.gpu_ms
        });
        let ms_conv = if n_tok <= 16 {
            median_gpu_ms(9, || {
                let cmd = CommandBatch::begin(&dev, None, None).unwrap();
                dops.conv_side(
                    &cmd, &bx.full_view(), &bd.full_view(), &bb.full_view(), &by.full_view(), &bo.full_view(),
                    DflConvParams { n_block: n_tok, d, kernel_sz: 2, groups: 416, group_size: 16, side: 0, add_res: 0, _pad0: 0 },
                ).unwrap();
                cmd.commit_and_wait().unwrap().0.gpu_ms
            })
        } else {
            0.0
        };
        println!(
            "T={n_tok:2}: post+pre_norm={ms_norm:.3}ms ({:.1}ms x104)  swiglu={ms_swi:.3}ms ({:.1}ms x52)  rms={ms_rms:.3}ms  dfl_conv={ms_conv:.3}ms",
            ms_norm * 104.0, ms_swi * 52.0
        );
    }
    let _ = Q4Epilogue::None;
}

#[test]
#[ignore]
fn profile_ilv4_vs_ilv4_pair() {
    use loopy_metal::qwen4_quant::{ilv4_bytes, ilv_pair_bytes, pack_q4q_ilv4_pair_groups};
    let dev = MetalDevice::system_default().expect("Metal device");
    let cache = Arc::new(PipelineCache::new(dev.clone()));
    let q4q = Qwen4QuantKernels::new(cache);
    let mut rng = Rng::new(0x1122_3344);

    let rows = 19968usize;
    let cols = 6656usize;
    let n_blocks = cols / 256;
    let x_data: Vec<f32> = (0..64 * cols).map(|i| ((i % 97) as f32 - 48.0) * 0.01).collect();
    let x_buf = dev.alloc_shared_init(&x_data, None).unwrap();
    let xh_buf = dev
        .alloc_private(Qwen4QuantKernels::mmh_halves(cols as u32, 64) * 2, None)
        .unwrap();
    let out_buf = dev.alloc_private(64 * rows * 4, None).unwrap();

    println!("\n=== Q4qIlv4 vs Q4qIlv4Pair (0-pad) [19968 x 6656] ===");
    println!(
        "{:<10} {:>6} {:>6} {:>6} | {:>13} | {:>13} | {:>13} | {:>13} | {:>13}",
        "Quant", "IlvMB", "PrMB", "Save%", "T1 w4 (i/p)", "T1 w8 (i/p)", "T8 m44 (i/p)", "T16 m44 (i/p)", "T64 mmh (i/p)"
    );

    for &(ty, gty, label) in &[
        (QuantType::IQ1S, GgmlType::IQ1_S, "IQ1_S"),
        (QuantType::IQ2XXS, GgmlType::IQ2_XXS, "IQ2_XXS"),
        (QuantType::IQ2XS, GgmlType::IQ2_XS, "IQ2_XS"),
        (QuantType::IQ2S, GgmlType::IQ2_S, "IQ2_S"),
        (QuantType::IQ3XXS, GgmlType::IQ3_XXS, "IQ3_XXS"),
        (QuantType::IQ3S, GgmlType::IQ3_S, "IQ3_S"),
    ] {
        let bb = gty.type_size();
        let mut raw = vec![0u8; rows * n_blocks * bb];
        rng.fill(&mut raw);
        for r in 0..rows {
            for b in 0..n_blocks {
                let off = (r * n_blocks + b) * bb;
                raw[off] = 0x1f;
                raw[off + 1] = 0x21;
            }
        }
        let ib = ilv4_bytes(ty, rows as u32, cols as u32).unwrap();
        let pb = ilv_pair_bytes(ty, rows as u32, cols as u32).unwrap();
        let words = q4q_ilv4_words(gty).unwrap();
        let mut ilv4_data = vec![0u8; ib];
        pack_q4q_ilv4_groups(&raw, bb, n_blocks, words, rows / 4, &mut ilv4_data);
        let mut pair_data = vec![0u8; pb];
        pack_q4q_ilv4_pair_groups(&raw, bb, n_blocks, rows / 4, &mut pair_data);

        let w_ilv = dev.alloc_shared_init(&ilv4_data, None).unwrap();
        let w_pair = dev.alloc_shared_init(&pair_data, None).unwrap();
        let mat_i = Q4Mat {
            w: w_ilv.full_view().slice(0, ib),
            ty,
            rows: rows as u32,
            cols: cols as u32,
            out: out_buf.full_view(),
            out_stride: rows as u32,
            ilv: true,
        };
        let mat_p = Q4Mat {
            w: w_pair.full_view().slice(0, pb),
            ty,
            rows: rows as u32,
            cols: cols as u32,
            out: out_buf.full_view(),
            out_stride: rows as u32,
            ilv: true,
        };

        let w4_i = batched_gpu_ms(&dev, 6, |c| q4q.gemv_wide(c, std::slice::from_ref(&mat_i), &x_buf.full_view(), cols as u32, 4).unwrap());
        let w4_p = batched_gpu_ms(&dev, 6, |c| q4q.gemv_wide(c, std::slice::from_ref(&mat_p), &x_buf.full_view(), cols as u32, 4).unwrap());
        let w8_i = batched_gpu_ms(&dev, 6, |c| q4q.gemv_wide(c, std::slice::from_ref(&mat_i), &x_buf.full_view(), cols as u32, 8).unwrap());
        let w8_p = batched_gpu_ms(&dev, 6, |c| q4q.gemv_wide(c, std::slice::from_ref(&mat_p), &x_buf.full_view(), cols as u32, 8).unwrap());
        let t8_i = batched_gpu_ms(&dev, 6, |c| q4q.mma_multi_tiled(c, std::slice::from_ref(&mat_i), &x_buf.full_view(), cols as u32, 8, 4, 1, 4, true).unwrap());
        let t8_p = batched_gpu_ms(&dev, 6, |c| q4q.mma_multi_tiled(c, std::slice::from_ref(&mat_p), &x_buf.full_view(), cols as u32, 8, 4, 1, 4, true).unwrap());
        let t16_i = batched_gpu_ms(&dev, 4, |c| q4q.mma_multi_tiled(c, std::slice::from_ref(&mat_i), &x_buf.full_view(), cols as u32, 16, 4, 2, 4, true).unwrap());
        let t16_p = batched_gpu_ms(&dev, 4, |c| q4q.mma_multi_tiled(c, std::slice::from_ref(&mat_p), &x_buf.full_view(), cols as u32, 16, 4, 2, 4, true).unwrap());
        let t64_i = batched_gpu_ms(&dev, 2, |c| {
            q4q.to_half(c, &x_buf.full_view(), &xh_buf.full_view(), cols as u32, 64).unwrap();
            c.memory_barrier_buffers();
            q4q.mmh_multi(c, std::slice::from_ref(&mat_i), &xh_buf.full_view(), cols as u32, 64, 1, 4, 1, None).unwrap();
        });
        let t64_p = batched_gpu_ms(&dev, 2, |c| {
            q4q.to_half(c, &x_buf.full_view(), &xh_buf.full_view(), cols as u32, 64).unwrap();
            c.memory_barrier_buffers();
            q4q.mmh_multi(c, std::slice::from_ref(&mat_p), &xh_buf.full_view(), cols as u32, 64, 1, 4, 1, None).unwrap();
        });

        let save_pct = 100.0 * (1.0 - (pb as f64 / ib as f64));
        println!(
            "{:<10} {:>6.1} {:>6.1} {:>5.2}% | {:>5.3}/{:>5.3} | {:>5.3}/{:>5.3} | {:>5.3}/{:>5.3} | {:>5.3}/{:>5.3} | {:>5.3}/{:>5.3}",
            label, ib as f64 / 1e6, pb as f64 / 1e6, save_pct,
            w4_i, w4_p, w8_i, w8_p, t8_i, t8_p, t16_i, t16_p, t64_i, t64_p
        );
    }
}

#[test]
#[ignore]
fn profile_nax_vs_usual() {
    use loopy_metal::q4q_nax::NaxQuant;
    use loopy_metal::qwen4_quant::{ilv_pair_bytes, pack_q4q_ilv4_pair_groups};

    let dev = MetalDevice::system_default().expect("Metal device");
    let cache = Arc::new(PipelineCache::new(dev.clone()));
    let q4q = Qwen4QuantKernels::new(cache.clone());
    let mut rng = Rng::new(0xCAFE_BABE);

    let all_types = [
        (QuantType::IQ1S, true),
        (QuantType::IQ2XXS, true),
        (QuantType::IQ2XS, true),
        (QuantType::IQ2S, true),
        (QuantType::IQ3XXS, true),
        (QuantType::IQ3S, true),
        (QuantType::IQ4XS, false),
        (QuantType::Q3K, false),
        (QuantType::Q4_0, false),
        (QuantType::Q4K, false),
        (QuantType::Q5K, false),
        (QuantType::Q6K, false),
        (QuantType::Q8_0, false),
    ];
    let nax = NaxQuant::detect(cache, &all_types, false)
        .expect("NAX must be available on Apple10+")
        .with_short_windows();
    let nax_tile_only = nax.without_reg();
    println!("NAX detected: tile/reg = {:?}", nax.n_types());

    let max_dim = 19968usize;
    let x_data: Vec<f32> = (0..64 * max_dim).map(|i| ((i % 97) as f32 - 48.0) * 0.01).collect();
    let x_buf = dev.alloc_shared_init(&x_data, None).unwrap();
    let xh_buf = dev
        .alloc_private(
            NaxQuant::x_halves(max_dim as u32, 64)
                .max(Qwen4QuantKernels::mmh_halves(max_dim as u32, 64))
                * 2,
            None,
        )
        .unwrap();
    let out_buf = dev.alloc_private(64 * max_dim * 4, None).unwrap();

    for &(shape_name, rows, cols) in &[
        ("FFN Gate/Up [19968 x 6656]", 19968usize, 6656usize),
        ("FFN Down    [ 6656 x 19968]", 6656usize, 19968usize),
        ("Attn Q/Gate [ 4096 x 6656]", 4096usize, 6656usize),
    ] {
        println!("\n=== NAX vs Usual: {shape_name} (ms; Q4qIlv4Pair for IQ1..IQ3S) ===");
        println!(
            "{:<11} {:>5} | {:>6} | {:>7} {:>7} {:>7} | {:>7} {:>7} {:>7} | {:>7} {:>7} | {:>7} {:>7}",
            "Quant", "MB", "T1 w4", "T8 m4", "T8 naxR", "T8 naxT", "T16 m4", "T16nxR", "T16nxT", "T32mmh", "T32nax", "T64mmh", "T64nax"
        );
        let n_blocks = cols / 256;
        for &(ty, ilv) in &all_types {
            let gty = quant_to_ggml(ty);
            let be = ty.block_elems();
            let bb = gty.type_size();
            let row_blks = cols / be;
            let mut raw = vec![0u8; rows * row_blks * bb];
            rng.fill(&mut raw);
            for r in 0..rows {
                for b in 0..row_blks {
                    let off = (r * row_blks + b) * bb;
                    match ty {
                        QuantType::Q3K => {
                            raw[off + 108] = 0x1f;
                            raw[off + 109] = 0x21;
                        }
                        QuantType::Q6K => {
                            raw[off + 208] = 0x1f;
                            raw[off + 209] = 0x21;
                        }
                        QuantType::Q4K | QuantType::Q5K => {
                            raw[off] = 0x1f;
                            raw[off + 1] = 0x21;
                            raw[off + 2] = 0x1f;
                            raw[off + 3] = 0x21;
                        }
                        _ => {
                            raw[off] = 0x1f;
                            raw[off + 1] = 0x21;
                        }
                    }
                }
            }
            let (w_buf, nbytes, use_ilv) = if ilv {
                let pb = ilv_pair_bytes(ty, rows as u32, cols as u32).unwrap();
                let mut pair = vec![0u8; pb];
                pack_q4q_ilv4_pair_groups(&raw, bb, n_blocks, rows / 4, &mut pair);
                (dev.alloc_shared_init(&pair, None).unwrap(), pb, true)
            } else {
                let nb = raw.len();
                (dev.alloc_shared_init(&raw, None).unwrap(), nb, false)
            };
            let mat = Q4Mat {
                w: w_buf.full_view().slice(0, nbytes),
                ty,
                rows: rows as u32,
                cols: cols as u32,
                out: out_buf.full_view(),
                out_stride: rows as u32,
                ilv: use_ilv,
            };
            let mb = nbytes as f64 / 1e6;
            let c32 = cols as u32;

            let t1_w4 = if Qwen4QuantKernels::supports(ty) {
                batched_gpu_ms(&dev, 6, |c| {
                    q4q.gemv_wide(c, std::slice::from_ref(&mat), &x_buf.full_view(), c32, 4).unwrap();
                })
            } else {
                f64::NAN
            };
            let t8_m4 = if Qwen4QuantKernels::supports(ty) {
                batched_gpu_ms(&dev, 6, |c| {
                    q4q.mma_multi_tiled(c, std::slice::from_ref(&mat), &x_buf.full_view(), c32, 8, 4, 1, 4, true).unwrap();
                })
            } else {
                f64::NAN
            };
            let t8_nax_r = batched_gpu_ms(&dev, 6, |c| {
                nax.stage(c, &x_buf.full_view(), &xh_buf.full_view(), c32, 8).unwrap();
                c.memory_barrier_buffers();
                nax.mats(c, std::slice::from_ref(&mat), &xh_buf.full_view(), c32, 8).unwrap();
            });
            let t8_nax_t = batched_gpu_ms(&dev, 6, |c| {
                nax_tile_only.stage(c, &x_buf.full_view(), &xh_buf.full_view(), c32, 8).unwrap();
                c.memory_barrier_buffers();
                nax_tile_only.mats(c, std::slice::from_ref(&mat), &xh_buf.full_view(), c32, 8).unwrap();
            });
            let t16_m4 = if Qwen4QuantKernels::supports(ty) {
                batched_gpu_ms(&dev, 6, |c| {
                    q4q.mma_multi_tiled(c, std::slice::from_ref(&mat), &x_buf.full_view(), c32, 16, 4, 2, 4, true).unwrap();
                })
            } else {
                f64::NAN
            };
            let t16_nax_r = batched_gpu_ms(&dev, 6, |c| {
                nax.stage(c, &x_buf.full_view(), &xh_buf.full_view(), c32, 16).unwrap();
                c.memory_barrier_buffers();
                nax.mats(c, std::slice::from_ref(&mat), &xh_buf.full_view(), c32, 16).unwrap();
            });
            let t16_nax_t = batched_gpu_ms(&dev, 6, |c| {
                nax_tile_only.stage(c, &x_buf.full_view(), &xh_buf.full_view(), c32, 16).unwrap();
                c.memory_barrier_buffers();
                nax_tile_only.mats(c, std::slice::from_ref(&mat), &xh_buf.full_view(), c32, 16).unwrap();
            });
            let t32_mmh = if Qwen4QuantKernels::mmh_supports(ty) {
                batched_gpu_ms(&dev, 4, |c| {
                    q4q.to_half(c, &x_buf.full_view(), &xh_buf.full_view(), c32, 32).unwrap();
                    c.memory_barrier_buffers();
                    q4q.mmh_small_multi(c, std::slice::from_ref(&mat), &xh_buf.full_view(), c32, 32, 32).unwrap();
                })
            } else {
                batched_gpu_ms(&dev, 4, |c| {
                    q4q.mma_multi_tiled(c, std::slice::from_ref(&mat), &x_buf.full_view(), c32, 32, 4, 4, 4, true).unwrap();
                })
            };
            let t32_nax = batched_gpu_ms(&dev, 4, |c| {
                nax.stage(c, &x_buf.full_view(), &xh_buf.full_view(), c32, 32).unwrap();
                c.memory_barrier_buffers();
                nax.mats(c, std::slice::from_ref(&mat), &xh_buf.full_view(), c32, 32).unwrap();
            });
            let t64_mmh = if Qwen4QuantKernels::mmh_supports(ty) {
                batched_gpu_ms(&dev, 2, |c| {
                    q4q.to_half(c, &x_buf.full_view(), &xh_buf.full_view(), c32, 64).unwrap();
                    c.memory_barrier_buffers();
                    q4q.mmh_multi(c, std::slice::from_ref(&mat), &xh_buf.full_view(), c32, 64, 1, 4, 1, None).unwrap();
                })
            } else {
                f64::NAN
            };
            let t64_nax = batched_gpu_ms(&dev, 2, |c| {
                nax.stage(c, &x_buf.full_view(), &xh_buf.full_view(), c32, 64).unwrap();
                c.memory_barrier_buffers();
                nax.mats(c, std::slice::from_ref(&mat), &xh_buf.full_view(), c32, 64).unwrap();
            });
            println!(
                "{:<11} {:>5.1} | {:>6.3} | {:>7.3} {:>7.3} {:>7.3} | {:>7.3} {:>7.3} {:>7.3} | {:>7.3} {:>7.3} | {:>7.3} {:>7.3}",
                format!("{ty:?}"), mb, t1_w4, t8_m4, t8_nax_r, t8_nax_t, t16_m4, t16_nax_r, t16_nax_t, t32_mmh, t32_nax, t64_mmh, t64_nax
            );
        }
    }
}

#[test]
#[ignore]
fn profile_nax_turbo() {
    use loopy_metal::q4q_nax::NaxQuant;
    use loopy_metal::qwen4_quant::{ilv_pair_bytes, pack_q4q_ilv4_pair_groups};

    let dev = MetalDevice::system_default().expect("Metal device");
    let cache = Arc::new(PipelineCache::new(dev.clone()));
    let gops = GlimmerOps::new(cache.clone());
    let mut rng = Rng::new(0x1357_9BDF);

    let types = [
        (QuantType::IQ1S, true),
        (QuantType::IQ2XXS, true),
        (QuantType::IQ2XS, true),
        (QuantType::IQ2S, true),
        (QuantType::IQ3XXS, true),
        (QuantType::IQ3S, true),
        (QuantType::Q3K, false),
        (QuantType::Q4K, false),
    ];
    let nax = NaxQuant::detect(cache, &types, false).expect("NAX").with_short_windows();

    let max_dim = 19968usize;
    let x_data: Vec<f32> = (0..64 * max_dim).map(|i| ((i % 97) as f32 - 48.0) * 0.01).collect();
    let x_buf = dev.alloc_shared_init(&x_data, None).unwrap();
    let xh_buf = dev.alloc_private(NaxQuant::x_halves(max_dim as u32, 64) * 2, None).unwrap();
    let xh2_buf = dev.alloc_private(NaxQuant::x_halves(max_dim as u32, 64) * 2, None).unwrap();
    let out0 = dev.alloc_private(64 * max_dim * 4, None).unwrap();
    let out1 = dev.alloc_private(64 * max_dim * 4, None).unwrap();
    let out2 = dev.alloc_private(64 * max_dim * 4, None).unwrap();
    let out3 = dev.alloc_private(64 * max_dim * 4, None).unwrap();

    let mk_mat = |rng: &mut Rng, ty: QuantType, ilv: bool, rows: usize, cols: usize, out: &Arc<loopy_metal::MetalBuffer>| -> (Arc<loopy_metal::MetalBuffer>, Q4Mat, usize) {
        let gty = quant_to_ggml(ty);
        let be = ty.block_elems();
        let bb = gty.type_size();
        let row_blks = cols / be;
        let mut raw = vec![0u8; rows * row_blks * bb];
        rng.fill(&mut raw);
        for r in 0..rows {
            for b in 0..row_blks {
                let off = (r * row_blks + b) * bb;
                match ty {
                    QuantType::Q3K => { raw[off + 108] = 0x1f; raw[off + 109] = 0x21; }
                    QuantType::Q4K => { raw[off] = 0x1f; raw[off + 1] = 0x21; raw[off + 2] = 0x1f; raw[off + 3] = 0x21; }
                    _ => { raw[off] = 0x1f; raw[off + 1] = 0x21; }
                }
            }
        }
        let (buf, nb, use_ilv) = if ilv {
            let pb = ilv_pair_bytes(ty, rows as u32, cols as u32).unwrap();
            let mut pair = vec![0u8; pb];
            pack_q4q_ilv4_pair_groups(&raw, bb, cols / 256, rows / 4, &mut pair);
            (dev.alloc_shared_init(&pair, None).unwrap(), pb, true)
        } else {
            let nb = raw.len();
            (dev.alloc_shared_init(&raw, None).unwrap(), nb, false)
        };
        let mat = Q4Mat {
            w: buf.full_view().slice(0, nb),
            ty,
            rows: rows as u32,
            cols: cols as u32,
            out: out.full_view(),
            out_stride: rows as u32,
            ilv: use_ilv,
        };
        (buf, mat, nb)
    };

    for &(label, rows, cols) in &[
        ("FFN Gate/Up [19968 x 6656]", 19968usize, 6656usize),
        ("FFN Down    [ 6656 x 19968]", 6656usize, 19968usize),
    ] {
        println!("\n=== NAX Turbo: {label} (ms / GB/s, no stage) ===");
        println!("{:<10} {:>5} | {:>12} | {:>12} | {:>12} | {:>12}", "Quant", "MB", "T8", "T16", "T32", "T64");
        let c32 = cols as u32;
        let cmd = CommandBatch::begin(&dev, None, None).unwrap();
        nax.stage(&cmd, &x_buf.full_view(), &xh_buf.full_view(), c32, 64).unwrap();
        cmd.commit_and_wait().unwrap();
        for &(ty, ilv) in &types {
            let (_wb, mat, nb) = mk_mat(&mut rng, ty, ilv, rows, cols, &out0);
            let mb = nb as f64 / 1e6;
            let t8 = batched_gpu_ms(&dev, 6, |c| nax.mats(c, std::slice::from_ref(&mat), &xh_buf.full_view(), c32, 8).unwrap());
            let t16 = batched_gpu_ms(&dev, 6, |c| nax.mats(c, std::slice::from_ref(&mat), &xh_buf.full_view(), c32, 16).unwrap());
            let t32 = batched_gpu_ms(&dev, 6, |c| nax.mats(c, std::slice::from_ref(&mat), &xh_buf.full_view(), c32, 32).unwrap());
            let t64 = batched_gpu_ms(&dev, 3, |c| nax.mats(c, std::slice::from_ref(&mat), &xh_buf.full_view(), c32, 64).unwrap());
            println!(
                "{:<10} {:>5.1} | {:>5.3}/{:>5.1} | {:>5.3}/{:>5.1} | {:>5.3}/{:>5.1} | {:>5.3}/{:>5.1}",
                format!("{ty:?}"), mb, t8, mb / t8, t16, mb / t16, t32, mb / t32, t64, mb / t64
            );
        }
    }

    // Fused Gate+Up+SwiGLU+stage vs separate Gate + Up + SwiGLU + stage
    println!("\n=== Fused Gate+Up+SwiGLU+xh vs Separate [19968 x 6656 x2] ===");
    let cmd = CommandBatch::begin(&dev, None, None).unwrap();
    nax.stage(&cmd, &x_buf.full_view(), &xh_buf.full_view(), 6656, 32).unwrap();
    cmd.commit_and_wait().unwrap();
    for &(ty, ilv) in &[(QuantType::IQ2XS, true), (QuantType::IQ2S, true), (QuantType::IQ3S, true)] {
        let (_wg, mg, nbg) = mk_mat(&mut rng, ty, ilv, 19968, 6656, &out0);
        let (_wu, mu, nbu) = mk_mat(&mut rng, ty, ilv, 19968, 6656, &out1);
        let mb = (nbg + nbu) as f64 / 1e6;
        for &nt in &[16u32, 32u32] {
            let sep = batched_gpu_ms(&dev, 4, |c| {
                nax.mats(c, std::slice::from_ref(&mg), &xh_buf.full_view(), 6656, nt).unwrap();
                nax.mats(c, std::slice::from_ref(&mu), &xh_buf.full_view(), 6656, nt).unwrap();
                c.memory_barrier_buffers();
                gops.swiglu(c, &out0.full_view(), &out1.full_view(), &out2.full_view(),
                    GlmSwigluParams { n_tok: nt, ff: 19968, gate_stride: 19968, up_stride: 19968, out_stride: 19968, act_quant: 0, ..Default::default() }).unwrap();
                c.memory_barrier_buffers();
                nax.stage(c, &out2.full_view(), &xh2_buf.full_view(), 19968, nt).unwrap();
            });
            let fused = batched_gpu_ms(&dev, 4, |c| {
                nax.gate_up_swiglu(c, &mg, &mu, &xh_buf.full_view(), 6656, &xh2_buf.full_view(), 19968, true, nt).unwrap();
            });
            println!(
                "{:<8} T={nt:2} ({mb:.1}MB): sep={sep:.3}ms ({:.1} GB/s)  fused_xh={fused:.3}ms ({:.1} GB/s)  gain={:.2}x (52L save {:.1}ms)",
                format!("{ty:?}"), mb / sep, mb / fused, sep / fused, (sep - fused) * 52.0
            );
        }
    }

    // 1-bit Coarse LM Head [202048 x 6656] at T=8, T=16, T=32 (single-read M4R)
    println!("\n=== 1-bit Coarse LM Head [202048 x 6656] ===");
    let q4q = Qwen4QuantKernels::new(Arc::new(PipelineCache::new(dev.clone())));
    let vocab = 202048u32;
    let vocab_pad = vocab.next_multiple_of(128);
    let w_bits = dev.alloc_private((6656 / 64) * vocab_pad as usize * 8, None).unwrap();
    let rnorm = dev.alloc_private(vocab as usize * 4, None).unwrap();
    let x_h = dev.alloc_private(32 * 6656 * 4, None).unwrap();
    let cand_ids = dev.alloc_private(32 * 1024 * 4, None).unwrap();
    let cand_vals = dev.alloc_private(32 * 1024 * 4, None).unwrap();
    let mb_h1b = (6656 / 64) as f64 * vocab_pad as f64 * 8.0 / 1e6;
    for &nt in &[1u32, 8u32, 16u32, 32u32] {
        let ms = batched_gpu_ms(&dev, 4, |c| {
            q4q.head_coarse_1b(c, vocab, 6656, &w_bits.full_view(), &rnorm.full_view(), &x_h.full_view(), &cand_ids.full_view(), &cand_vals.full_view(), nt, 6656, 128, 8).unwrap();
        });
        println!("head_coarse_1b T={nt:2} ({mb_h1b:.1}MB): {ms:.3}ms ({:.1} GB/s)", mb_h1b / ms);
    }
    let _ = out3;
}
