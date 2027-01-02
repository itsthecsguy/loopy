#![cfg(any(target_os = "macos", target_os = "ios"))]
//! GPU verification tests for iPhone 17/18 Pro features:
//! - IQ2_XXS raw + Q4qIlv4 interleaved GEMV, gemv_wide(8), simdgroup_half8x8 MMA, and MMH prefill
//! - Disk-backed compact Stage-2 LM head refine bitwise parity vs full in-RAM head_2stage_1b
//! - Per-head INT8 KV cache (`glm_qk_norm_rope_kv_q8`, `glm_attn_split_q8`, `glm_attn_gqa16_flash_q8`,
//!   `glm_tree_commit_q8`) vs FP16 reference
//! - Hardware `MTLIOCommandQueue` + `MTLSharedEvent` async DMA into Metal staging buffers

use std::collections::HashMap;
use std::io::Write;
use std::sync::Arc;

use half::f16;
use loopy_gguf::{dequantize_row, pack_q4q_ilv4_groups, q4q_ilv4_words, GgmlType};
use loopy_metal::glimmer_ops::{
    GlimmerOps, GlmAttnParams, GlmQkRopeKvParams, GlmTreeCommitParams,
};
use loopy_metal::qwen4_quant::{Q4Epilogue, Q4Mat, Qwen4QuantKernels};
use loopy_metal::{
    CommandBatch, MetalDevice, MetalIoFileHandle, MetalIoQueue, MetalSharedEvent, PipelineCache,
    QuantType,
};

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03)
    }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn sym(&mut self, scale: f32) -> f32 {
        let u = ((self.next() >> 40) as f32) / ((1u64 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.sym(scale)).collect()
    }
    fn fill(&mut self, buf: &mut [u8]) {
        for c in buf.chunks_mut(8) {
            let v = self.next().to_le_bytes();
            c.copy_from_slice(&v[..c.len()]);
        }
    }
}

fn make_random_iq2xxs(rng: &mut Rng, rows: usize, cols: usize) -> Vec<u8> {
    assert!(cols.is_multiple_of(256));
    let n_blocks = cols / 256;
    let mut raw = vec![0u8; rows * n_blocks * 66];
    rng.fill(&mut raw);
    for r in 0..rows {
        for b in 0..n_blocks {
            let off = (r * n_blocks + b) * 66;
            let d = f16::from_f32(rng.sym(0.05) + 0.02);
            raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
        }
    }
    raw
}

fn cpu_gemm_f64(raw: &[u8], ty: GgmlType, rows: usize, cols: usize, x: &[f32], n_tok: usize) -> Vec<f32> {
    let row_bytes = ty.row_byte_size(cols as u64).unwrap();
    let mut wrow = vec![0.0f32; cols];
    let mut out = vec![0.0f32; n_tok * rows];
    for r in 0..rows {
        dequantize_row(ty, &raw[r * row_bytes..(r + 1) * row_bytes], &mut wrow).unwrap();
        for t in 0..n_tok {
            let xt = &x[t * cols..(t + 1) * cols];
            let mut acc = 0.0f64;
            for c in 0..cols {
                acc += (wrow[c] as f64) * (xt[c] as f64);
            }
            out[t * rows + r] = acc as f32;
        }
    }
    out
}

#[test]
fn iq2xxs_raw_and_ilv4_gemv_mma_mmh_and_head_compact() {
    let dev = MetalDevice::system_default().expect("Metal device");
    let cache = Arc::new(PipelineCache::new(dev.clone()));
    let q4q = Qwen4QuantKernels::new(cache);
    let mut rng = Rng::new(0x1022_5517);

    let rows = 64usize;
    let cols = 512usize;
    let n_blocks = cols / 256;
    let words = q4q_ilv4_words(GgmlType::IQ2_XXS).expect("IQ2_XXS ilv words");
    assert_eq!(words, 17);

    let raw = make_random_iq2xxs(&mut rng, rows, cols);
    let mut packed = vec![0u8; (rows / 4) * n_blocks * words * 16];
    pack_q4q_ilv4_groups(&raw, 66, n_blocks, words, rows / 4, &mut packed);

    let w_raw_buf = dev.alloc_shared_init(&raw, Some("iq2xxs_raw")).unwrap();
    let w_ilv_buf = dev.alloc_shared_init(&packed, Some("iq2xxs_ilv")).unwrap();

    // 1. T=1: gemv_multi (raw), gemv_multi (ilv), gemv_wide(8, ilv)
    let x1 = rng.vec(cols, 1.0);
    let ref1 = cpu_gemm_f64(&raw, GgmlType::IQ2_XXS, rows, cols, &x1, 1);
    let x1_buf = dev.alloc_shared_init(&x1, None).unwrap();

    let run_one = |ilv: bool, wide: bool| -> Vec<f32> {
        let out_buf = dev.alloc_shared_zeroed(rows * 4, None).unwrap();
        let mat = Q4Mat {
            w: if ilv { w_ilv_buf.full_view() } else { w_raw_buf.full_view() },
            ty: QuantType::IQ2XXS,
            rows: rows as u32,
            cols: cols as u32,
            out: out_buf.full_view(),
            out_stride: rows as u32,
            ilv,
        };
        let cmd = CommandBatch::begin(&dev, None, Some("iq2xxs_t1")).unwrap();
        if wide {
            q4q.gemv_wide(&cmd, &[mat], &x1_buf.full_view(), cols as u32, 8).unwrap();
        } else {
            q4q.gemv_multi(&cmd, &[mat], &x1_buf.full_view(), cols as u32, 1, &Q4Epilogue::None).unwrap();
        }
        cmd.commit_and_wait().unwrap();
        out_buf.read_vec::<f32>(rows)
    };

    let y_raw = run_one(false, false);
    let y_ilv = run_one(true, false);
    let y_wide = run_one(true, true);
    for r in 0..rows {
        assert!((y_raw[r] - ref1[r]).abs() < 1e-3, "raw mismatch at {r}: {} vs {}", y_raw[r], ref1[r]);
        assert_eq!(y_raw[r].to_bits(), y_ilv[r].to_bits(), "ilv not bit-exact with raw at {r}");
        assert!((y_wide[r] - ref1[r]).abs() < 1e-3, "wide mismatch at {r}: {} vs {}", y_wide[r], ref1[r]);
    }

    // 2. T=8: mma_multi_tiled (ilv)
    let n_tok_mma = 8usize;
    let x8 = rng.vec(n_tok_mma * cols, 1.0);
    let ref8 = cpu_gemm_f64(&raw, GgmlType::IQ2_XXS, rows, cols, &x8, n_tok_mma);
    let x8_buf = dev.alloc_shared_init(&x8, None).unwrap();
    let out8_buf = dev.alloc_shared_zeroed(n_tok_mma * rows * 4, None).unwrap();
    let mat8 = Q4Mat {
        w: w_ilv_buf.full_view(),
        ty: QuantType::IQ2XXS,
        rows: rows as u32,
        cols: cols as u32,
        out: out8_buf.full_view(),
        out_stride: rows as u32,
        ilv: true,
    };
    let cmd = CommandBatch::begin(&dev, None, Some("iq2xxs_mma")).unwrap();
    q4q.mma_multi_tiled(&cmd, &[mat8], &x8_buf.full_view(), cols as u32, n_tok_mma as u32, 4, 1, 4, true).unwrap();
    cmd.commit_and_wait().unwrap();
    let y8 = out8_buf.read_vec::<f32>(n_tok_mma * rows);
    for i in 0..y8.len() {
        assert!((y8[i] - ref8[i]).abs() < 5e-2, "mma mismatch at {i}: {} vs {}", y8[i], ref8[i]);
    }

    // 3. T=32: mmh_multi (ilv)
    let n_tok_mmh = 32usize;
    let x32 = rng.vec(n_tok_mmh * cols, 1.0);
    let ref32 = cpu_gemm_f64(&raw, GgmlType::IQ2_XXS, rows, cols, &x32, n_tok_mmh);
    let x32_buf = dev.alloc_shared_init(&x32, None).unwrap();
    let xh_buf = dev
        .alloc_private(Qwen4QuantKernels::mmh_halves(cols as u32, n_tok_mmh as u32) * 2, None)
        .unwrap();
    let out32_buf = dev.alloc_shared_zeroed(n_tok_mmh * rows * 4, None).unwrap();
    let mat32 = Q4Mat {
        w: w_ilv_buf.full_view(),
        ty: QuantType::IQ2XXS,
        rows: rows as u32,
        cols: cols as u32,
        out: out32_buf.full_view(),
        out_stride: rows as u32,
        ilv: true,
    };
    let cmd = CommandBatch::begin(&dev, None, Some("iq2xxs_mmh")).unwrap();
    q4q.to_half(&cmd, &x32_buf.full_view(), &xh_buf.full_view(), cols as u32, n_tok_mmh as u32).unwrap();
    cmd.memory_barrier_buffers();
    q4q.mmh_multi(&cmd, &[mat32], &xh_buf.full_view(), cols as u32, n_tok_mmh as u32, 1, 4, 1, None).unwrap();
    cmd.commit_and_wait().unwrap();
    let y32 = out32_buf.read_vec::<f32>(n_tok_mmh * rows);
    for i in 0..y32.len() {
        assert!((y32[i] - ref32[i]).abs() < 5e-2, "mmh mismatch at {i}: {} vs {}", y32[i], ref32[i]);
    }

    // 4. Bit-exact parity: head_coarse_1b + head_refine_compact_and_select == head_2stage_1b
    let vocab = 256usize;
    let raw_head = make_random_iq2xxs(&mut rng, vocab, cols);
    let row_bytes = GgmlType::IQ2_XXS.row_byte_size(cols as u64).unwrap();
    let mut rnorm = vec![0.0f32; vocab];
    let n_steps = cols / 64;
    let vocab_pad = vocab.next_multiple_of(128);
    let mut w_bits = vec![0u32; n_steps * vocab_pad * 2];
    let mut tmp = vec![0.0f32; cols];
    for r in 0..vocab {
        dequantize_row(GgmlType::IQ2_XXS, &raw_head[r * row_bytes..(r + 1) * row_bytes], &mut tmp).unwrap();
        let abs_sum: f32 = tmp.iter().map(|v| v.abs()).sum();
        rnorm[r] = abs_sum / (cols as f32);
        for g in 0..n_steps {
            let mut b0 = 0u32;
            let mut b1 = 0u32;
            for bit in 0..32 {
                if tmp[g * 64 + bit] >= 0.0 { b0 |= 1u32 << bit; }
                if tmp[g * 64 + 32 + bit] >= 0.0 { b1 |= 1u32 << bit; }
            }
            w_bits[g * vocab_pad * 2 + r * 2] = b0;
            w_bits[g * vocab_pad * 2 + r * 2 + 1] = b1;
        }
    }
    let w_head_buf = dev.alloc_shared_init(&raw_head, None).unwrap();
    let wb_buf = dev.alloc_shared_init(&w_bits, None).unwrap();
    let rn_buf = dev.alloc_shared_init(&rnorm, None).unwrap();
    let n_tok = 4usize;
    let xh4 = rng.vec(n_tok * cols, 1.0);
    let xh4_buf = dev.alloc_shared_init(&xh4, None).unwrap();
    let n_tg = 4u32;
    let k_tg = 8u32;
    let m_cand = (n_tg * k_tg) as usize;

    // Reference in-RAM 2-stage
    let cand_ids_ref = dev.alloc_shared_zeroed(n_tok * m_cand * 4, None).unwrap();
    let cand_log_ref = dev.alloc_shared_zeroed(n_tok * m_cand * 4, None).unwrap();
    let out_tok_ref = dev.alloc_shared_zeroed(n_tok * 4, None).unwrap();
    let out_val_ref = dev.alloc_shared_zeroed(n_tok * 4, None).unwrap();
    let dummy_logits = dev.alloc_shared_zeroed(16, None).unwrap();
    let w_mat = Q4Mat {
        w: w_head_buf.full_view(),
        ty: QuantType::IQ2XXS,
        rows: vocab as u32,
        cols: cols as u32,
        out: dummy_logits.full_view(),
        out_stride: vocab as u32,
        ilv: false,
    };
    let cmd = CommandBatch::begin(&dev, None, Some("head_ref")).unwrap();
    q4q.head_2stage_1b(
        &cmd, &w_mat, &wb_buf.full_view(), &rn_buf.full_view(), &xh4_buf.full_view(),
        &dummy_logits.full_view(), &cand_ids_ref.full_view(), &cand_log_ref.full_view(),
        &out_tok_ref.full_view(), &out_val_ref.full_view(), n_tok as u32, cols as u32,
        n_tg, k_tg, 1, 0.35, 20.0,
    ).unwrap();
    cmd.commit_and_wait().unwrap();

    // Compact disk-refine path
    let cand_ids_c = dev.alloc_shared_zeroed(n_tok * m_cand * 4, None).unwrap();
    let cand_log_c = dev.alloc_shared_zeroed(n_tok * m_cand * 4, None).unwrap();
    let cmd = CommandBatch::begin(&dev, None, Some("head_s1")).unwrap();
    q4q.head_coarse_1b(
        &cmd, vocab as u32, cols as u32, &wb_buf.full_view(), &rn_buf.full_view(),
        &xh4_buf.full_view(), &cand_ids_c.full_view(), &cand_log_c.full_view(), n_tok as u32, cols as u32, n_tg, k_tg,
    ).unwrap();
    cmd.commit_and_wait().unwrap();

    let cids = cand_ids_c.read_vec::<u32>(n_tok * m_cand);
    let mut uniq: Vec<u32> = cids.iter().copied().filter(|&r| (r as usize) < vocab).collect();
    uniq.sort_unstable();
    uniq.dedup();
    let mut map = HashMap::new();
    let mut stage_bytes = vec![0u8; uniq.len() * row_bytes];
    for (slot, &r) in uniq.iter().enumerate() {
        map.insert(r, slot as u32);
        let ru = r as usize;
        stage_bytes[slot * row_bytes..(slot + 1) * row_bytes]
            .copy_from_slice(&raw_head[ru * row_bytes..(ru + 1) * row_bytes]);
    }
    let compact: Vec<u32> = cids.iter().map(|r| map.get(r).copied().unwrap_or(u32::MAX)).collect();
    let stage_buf = dev.alloc_shared_init(&stage_bytes, None).unwrap();
    let compact_buf = dev.alloc_shared_init(&compact, None).unwrap();
    let out_tok_c = dev.alloc_shared_zeroed(n_tok * 4, None).unwrap();
    let out_val_c = dev.alloc_shared_zeroed(n_tok * 4, None).unwrap();

    let cmd = CommandBatch::begin(&dev, None, Some("head_s2")).unwrap();
    q4q.head_refine_compact_and_select(
        &cmd, QuantType::IQ2XXS, vocab as u32, cols as u32, row_bytes as u32,
        &stage_buf.full_view(), &xh4_buf.full_view(), &cand_ids_c.full_view(),
        &compact_buf.full_view(), &cand_log_c.full_view(), &out_tok_c.full_view(),
        &out_val_c.full_view(), n_tok as u32, cols as u32, n_tg, k_tg, 1, 0.35, 20.0,
    ).unwrap();
    cmd.commit_and_wait().unwrap();

    assert_eq!(out_tok_ref.read_vec::<u32>(n_tok), out_tok_c.read_vec::<u32>(n_tok));
    let vr = out_val_ref.read_vec::<f32>(n_tok);
    let vc = out_val_c.read_vec::<f32>(n_tok);
    for t in 0..n_tok {
        assert_eq!(vr[t].to_bits(), vc[t].to_bits(), "head compact logit mismatch at tok {t}");
    }
}

#[test]
fn kv_q8_matches_fp16_gqa16_flash_and_tree_commit() {
    let dev = MetalDevice::system_default().expect("Metal device");
    let cache = Arc::new(PipelineCache::new(dev.clone()));
    let ops = GlimmerOps::new(cache);
    let mut rng = Rng::new(0xA1B2_C3D4);

    // Exact Muse Glimmer 1.5 GQA-16 geometry (triggers glm_attn_gqa16_flash & glm_attn_gqa16_flash_q8!)
    let n_heads = 32usize;
    let n_kv_heads = 2usize;
    let hd = 128usize;
    let q_dim = n_heads * hd;
    let kv_dim = n_kv_heads * hd;
    let ctx_len = 64usize;
    let n_tok = 16usize;

    let q_init = rng.vec(n_tok * q_dim, 1.0);
    let k_init = rng.vec(n_tok * kv_dim, 1.0);
    let v_init = rng.vec(n_tok * kv_dim, 1.0);
    let gate_init = rng.vec(n_tok * q_dim, 1.0);
    let q_norm: Vec<f32> = (0..hd).map(|i| 0.8 + 0.003 * (i as f32)).collect();
    let k_norm: Vec<f32> = (0..hd).map(|i| 0.9 + 0.002 * (i as f32)).collect();
    let rope_freq: Vec<f32> = (0..hd / 2).map(|i| (500_000.0f64).powf(-2.0 * (i as f64) / (hd as f64)) as f32).collect();

    let q_norm_b = dev.alloc_shared_init(&q_norm, None).unwrap();
    let k_norm_b = dev.alloc_shared_init(&k_norm, None).unwrap();
    let rope_b = dev.alloc_shared_init(&rope_freq, None).unwrap();
    let gate_b = dev.alloc_shared_init(&gate_init, None).unwrap();
    let meta_b = dev.alloc_shared_zeroed(4096, None).unwrap();
    let part_b = dev
        .alloc_private(GlimmerOps::attn_partial_floats(n_tok, n_heads, hd) * 4, None)
        .unwrap();

    // FP16 path
    let q_f16 = dev.alloc_shared_init(&q_init, None).unwrap();
    let k_f16 = dev.alloc_shared_init(&k_init, None).unwrap();
    let v_f16 = dev.alloc_shared_init(&v_init, None).unwrap();
    let kv_k_f16 = dev.alloc_private(ctx_len * kv_dim * 2, None).unwrap();
    let kv_v_f16 = dev.alloc_private(ctx_len * kv_dim * 2, None).unwrap();
    let node_k_f16 = dev.alloc_private(32 * kv_dim * 2, None).unwrap();
    let node_v_f16 = dev.alloc_private(32 * kv_dim * 2, None).unwrap();
    let out_f16 = dev.alloc_shared_zeroed(n_tok * q_dim * 4, None).unwrap();

    let qk_p = GlmQkRopeKvParams {
        n_tok: n_tok as u32,
        n_heads: n_heads as u32,
        n_kv_heads: n_kv_heads as u32,
        hd: hd as u32,
        rope_dim: hd as u32,
        q_stride: q_dim as u32,
        k_stride: kv_dim as u32,
        v_stride: kv_dim as u32,
        kv_dim: kv_dim as u32,
        kv_slot_stride: (ctx_len * kv_dim) as u32,
        pos0: 0,
        slot0: 0,
        mode: 0,
        is_swa: 1,
        eps: 1e-5,
        _pad0: 0,
    };
    let attn_p = GlmAttnParams {
        n_tok: n_tok as u32,
        n_heads: n_heads as u32,
        n_kv_heads: n_kv_heads as u32,
        hd: hd as u32,
        q_stride: q_dim as u32,
        gate_stride: q_dim as u32,
        out_stride: q_dim as u32,
        kv_dim: kv_dim as u32,
        kv_slot_stride: (ctx_len * kv_dim) as u32,
        pos0: 0,
        slot0: 0,
        sliding_window: 2048,
        is_swa: 1,
        mode: 0,
        n_splits: 1,
        scale: 1.0 / (hd as f32).sqrt(),
    };

    let cmd = CommandBatch::begin(&dev, None, Some("kv_f16")).unwrap();
    ops.qk_norm_rope_kv(
        &cmd, &q_f16.full_view(), &k_f16.full_view(), &v_f16.full_view(),
        &q_norm_b.full_view(), &k_norm_b.full_view(), &rope_b.full_view(),
        &kv_k_f16.full_view(), &kv_v_f16.full_view(), &node_k_f16.full_view(),
        &node_v_f16.full_view(), &meta_b.full_view(), qk_p,
    ).unwrap();
    cmd.memory_barrier_buffers();
    ops.attn_gated(
        &cmd, &q_f16.full_view(), &kv_k_f16.full_view(), &kv_v_f16.full_view(),
        &node_k_f16.full_view(), &node_v_f16.full_view(), &meta_b.full_view(),
        &part_b.full_view(), &gate_b.full_view(), &out_f16.full_view(), attn_p,
    ).unwrap();
    cmd.commit_and_wait().unwrap();

    // INT8 KV path
    let q_q8 = dev.alloc_shared_init(&q_init, None).unwrap();
    let k_q8 = dev.alloc_shared_init(&k_init, None).unwrap();
    let v_q8 = dev.alloc_shared_init(&v_init, None).unwrap();
    let kv_k_q8 = dev.alloc_private(ctx_len * kv_dim, None).unwrap();
    let kv_v_q8 = dev.alloc_private(ctx_len * kv_dim, None).unwrap();
    let kv_ks_q8 = dev.alloc_private(ctx_len * n_kv_heads * 2, None).unwrap();
    let kv_vs_q8 = dev.alloc_private(ctx_len * n_kv_heads * 2, None).unwrap();
    let node_k_q8 = dev.alloc_private(32 * kv_dim, None).unwrap();
    let node_v_q8 = dev.alloc_private(32 * kv_dim, None).unwrap();
    let node_ks_q8 = dev.alloc_private(32 * n_kv_heads * 2, None).unwrap();
    let node_vs_q8 = dev.alloc_private(32 * n_kv_heads * 2, None).unwrap();
    let out_q8 = dev.alloc_shared_zeroed(n_tok * q_dim * 4, None).unwrap();

    let cmd = CommandBatch::begin(&dev, None, Some("kv_q8")).unwrap();
    ops.qk_norm_rope_kv_q8(
        &cmd, &q_q8.full_view(), &k_q8.full_view(), &v_q8.full_view(),
        &q_norm_b.full_view(), &k_norm_b.full_view(), &rope_b.full_view(),
        &kv_k_q8.full_view(), &kv_v_q8.full_view(), &kv_ks_q8.full_view(), &kv_vs_q8.full_view(),
        &node_k_q8.full_view(), &node_v_q8.full_view(), &node_ks_q8.full_view(), &node_vs_q8.full_view(),
        &meta_b.full_view(), qk_p,
    ).unwrap();
    cmd.memory_barrier_buffers();
    ops.attn_gated_q8(
        &cmd, &q_q8.full_view(), &kv_k_q8.full_view(), &kv_v_q8.full_view(),
        &kv_ks_q8.full_view(), &kv_vs_q8.full_view(),
        &node_k_q8.full_view(), &node_v_q8.full_view(), &node_ks_q8.full_view(), &node_vs_q8.full_view(),
        &meta_b.full_view(), &part_b.full_view(), &gate_b.full_view(), &out_q8.full_view(), attn_p,
    ).unwrap();
    // Also exercise tree_commit_q8 kernel compilation & execution
    let keep_b = dev.alloc_shared_init(&[0u32, 1u32], None).unwrap();
    ops.tree_commit_q8(
        &cmd,
        &node_k_q8.full_view(), &node_v_q8.full_view(), &node_ks_q8.full_view(), &node_vs_q8.full_view(),
        &kv_k_q8.full_view(), &kv_v_q8.full_view(), &kv_ks_q8.full_view(), &kv_vs_q8.full_view(),
        &keep_b.full_view(), n_kv_heads as u32,
        GlmTreeCommitParams { n_keep: 2, kv_dim: kv_dim as u32, pos0: n_tok as u32, ..Default::default() },
    ).unwrap();
    cmd.commit_and_wait().unwrap();

    let yf = out_f16.read_vec::<f32>(n_tok * q_dim);
    let yq = out_q8.read_vec::<f32>(n_tok * q_dim);
    let mut dot = 0.0f64;
    let mut nf = 0.0f64;
    let mut nq = 0.0f64;
    let mut max_err = 0.0f32;
    for i in 0..yf.len() {
        dot += (yf[i] as f64) * (yq[i] as f64);
        nf += (yf[i] as f64) * (yf[i] as f64);
        nq += (yq[i] as f64) * (yq[i] as f64);
        max_err = max_err.max((yf[i] - yq[i]).abs());
    }
    let cos = dot / (nf.sqrt() * nq.sqrt());
    assert!(cos > 0.9995, "INT8 KV GQA-16 FlashAttention cosine {cos:.6} too low (max_err={max_err})");
    assert!(max_err < 2e-2, "INT8 KV max_err {max_err} too large");
}

#[test]
fn mtlio_async_load_with_shared_event() {
    let dev = MetalDevice::system_default().expect("Metal device");
    let Ok(io_q) = MetalIoQueue::new(&dev, Some("test_io")) else {
        eprintln!("MTLIOCommandQueue unavailable on this GPU; skipping HW IO test");
        return;
    };
    let ev = MetalSharedEvent::new(&dev, Some("test_ev")).expect("shared event");

    let tmp_path = std::env::temp_dir().join(format!("loopy_mtlio_test_{}.bin", std::process::id()));
    let payload: Vec<u8> = (0..(256 * 1024)).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
    {
        let mut f = std::fs::File::create(&tmp_path).unwrap();
        f.write_all(&payload).unwrap();
        f.sync_all().unwrap();
    }

    let handle = MetalIoFileHandle::open(&dev, &tmp_path).expect("io file handle");
    let dst = dev.alloc_shared_zeroed(payload.len(), Some("io_dst")).unwrap();

    let batch = io_q.begin_batch();
    batch.load_buffer(&dst, 0, payload.len(), &handle, 0);
    batch.signal_event(&ev, 1);
    batch.commit();

    let mut cmd = CommandBatch::begin(&dev, None, Some("wait_io")).unwrap();
    cmd.encode_wait_event(&ev, 1).unwrap();
    cmd.commit_and_wait().unwrap();

    let got = dst.read_vec::<u8>(payload.len());
    let _ = std::fs::remove_file(&tmp_path);
    assert_eq!(got, payload, "MTLIOCommandQueue async DMA payload mismatch");
}

#[test]
fn iq1s_raw_and_ilv4_gemv_mma_mmh() {
    let dev = MetalDevice::system_default().expect("Metal device");
    let cache = Arc::new(PipelineCache::new(dev.clone()));
    let q4q = Qwen4QuantKernels::new(cache);
    let mut rng = Rng::new(0x1015_9911);

    let rows = 64usize;
    let cols = 512usize;
    let n_blocks = cols / 256;
    let words = q4q_ilv4_words(GgmlType::IQ1_S).expect("IQ1_S ilv words");
    assert_eq!(words, 13);

    let mut raw = vec![0u8; rows * n_blocks * 50];
    rng.fill(&mut raw);
    for r in 0..rows {
        for b in 0..n_blocks {
            let off = (r * n_blocks + b) * 50;
            let d = f16::from_f32(rng.sym(0.05) + 0.02);
            raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
        }
    }
    let mut packed = vec![0u8; (rows / 4) * n_blocks * words * 16];
    pack_q4q_ilv4_groups(&raw, 50, n_blocks, words, rows / 4, &mut packed);

    let w_raw_buf = dev.alloc_shared_init(&raw, Some("iq1s_raw")).unwrap();
    let w_ilv_buf = dev.alloc_shared_init(&packed, Some("iq1s_ilv")).unwrap();

    // 1. T=1: gemv_multi (raw & ilv) and gemv_wide(8, ilv)
    let x1 = rng.vec(cols, 1.0);
    let ref1 = cpu_gemm_f64(&raw, GgmlType::IQ1_S, rows, cols, &x1, 1);
    let x1_buf = dev.alloc_shared_init(&x1, None).unwrap();

    let run_one = |ilv: bool, wide: bool| -> Vec<f32> {
        let out_buf = dev.alloc_shared_zeroed(rows * 4, None).unwrap();
        let mat = Q4Mat {
            w: if ilv { w_ilv_buf.full_view() } else { w_raw_buf.full_view() },
            ty: QuantType::IQ1S,
            rows: rows as u32,
            cols: cols as u32,
            out: out_buf.full_view(),
            out_stride: rows as u32,
            ilv,
        };
        let cmd = CommandBatch::begin(&dev, None, Some("iq1s_t1")).unwrap();
        if wide {
            q4q.gemv_wide(&cmd, &[mat], &x1_buf.full_view(), cols as u32, 8).unwrap();
        } else {
            q4q.gemv_multi(&cmd, &[mat], &x1_buf.full_view(), cols as u32, 1, &Q4Epilogue::None).unwrap();
        }
        cmd.commit_and_wait().unwrap();
        out_buf.read_vec::<f32>(rows)
    };

    let y_raw = run_one(false, false);
    let y_ilv = run_one(true, false);
    let y_wide = run_one(true, true);
    for r in 0..rows {
        assert!((y_raw[r] - ref1[r]).abs() < 1e-3, "iq1s raw mismatch at {r}: {} vs {}", y_raw[r], ref1[r]);
        assert_eq!(y_raw[r].to_bits(), y_ilv[r].to_bits(), "iq1s ilv not bit-exact with raw at {r}");
        assert!((y_wide[r] - ref1[r]).abs() < 1e-3, "iq1s wide mismatch at {r}: {} vs {}", y_wide[r], ref1[r]);
    }

    // 2. T=8: mma_multi_tiled (ilv)
    let x8 = rng.vec(8 * cols, 1.0);
    let ref8 = cpu_gemm_f64(&raw, GgmlType::IQ1_S, rows, cols, &x8, 8);
    let x8_buf = dev.alloc_shared_init(&x8, None).unwrap();
    let out8_buf = dev.alloc_shared_zeroed(8 * rows * 4, None).unwrap();
    let mat8 = Q4Mat {
        w: w_ilv_buf.full_view(),
        ty: QuantType::IQ1S,
        rows: rows as u32,
        cols: cols as u32,
        out: out8_buf.full_view(),
        out_stride: rows as u32,
        ilv: true,
    };
    let cmd = CommandBatch::begin(&dev, None, Some("iq1s_mma8")).unwrap();
    q4q.mma_multi_tiled(&cmd, &[mat8], &x8_buf.full_view(), cols as u32, 8, 4, 1, 4, true).unwrap();
    cmd.commit_and_wait().unwrap();
    let y8 = out8_buf.read_vec::<f32>(8 * rows);
    for i in 0..y8.len() {
        assert!((y8[i] - ref8[i]).abs() < 5e-3, "iq1s mma8 mismatch at {i}: {} vs {}", y8[i], ref8[i]);
    }

    // 3. T=32: mmh_multi prefill (ilv)
    let x32 = rng.vec(32 * cols, 1.0);
    let ref32 = cpu_gemm_f64(&raw, GgmlType::IQ1_S, rows, cols, &x32, 32);
    let x32_buf = dev.alloc_shared_init(&x32, None).unwrap();
    let xh32_buf = dev.alloc_private(Qwen4QuantKernels::mmh_halves(cols as u32, 32) * 2, None).unwrap();
    let out32_buf = dev.alloc_shared_zeroed(32 * rows * 4, None).unwrap();
    let mat32 = Q4Mat {
        w: w_ilv_buf.full_view(),
        ty: QuantType::IQ1S,
        rows: rows as u32,
        cols: cols as u32,
        out: out32_buf.full_view(),
        out_stride: rows as u32,
        ilv: true,
    };
    let cmd = CommandBatch::begin(&dev, None, Some("iq1s_mmh32")).unwrap();
    q4q.to_half(&cmd, &x32_buf.full_view(), &xh32_buf.full_view(), cols as u32, 32).unwrap();
    cmd.memory_barrier_buffers();
    q4q.mmh_multi(&cmd, &[mat32], &xh32_buf.full_view(), cols as u32, 32, 1, 4, 1, None).unwrap();
    cmd.commit_and_wait().unwrap();
    let y32 = out32_buf.read_vec::<f32>(32 * rows);
    for i in 0..y32.len() {
        assert!((y32[i] - ref32[i]).abs() < 1e-2, "iq1s mmh32 mismatch at {i}: {} vs {}", y32[i], ref32[i]);
    }
}

#[test]
fn q4q_ilv4_pair_matches_raw_and_ilv4_bit_exact_all_types() {
    use loopy_metal::qwen4_quant::{
        ilv4_bytes, ilv_pair_bytes, pack_q4q_ilv4_pair_groups, unpack_q4q_ilv4_pair_row,
    };
    let dev = MetalDevice::system_default().expect("Metal device");
    let cache = Arc::new(PipelineCache::new(dev.clone()));
    let q4q = Qwen4QuantKernels::new(cache);
    let mut rng = Rng::new(0x5A17_9C23);

    let rows = 64usize;
    let cols = 1024usize; // 4 blocks (2 pairs)
    let n_blocks = cols / 256;
    let x1 = rng.vec(cols, 1.0);
    let x16 = rng.vec(16 * cols, 1.0);
    let x32 = rng.vec(32 * cols, 1.0);
    let x1_buf = dev.alloc_shared_init(&x1, None).unwrap();
    let x16_buf = dev.alloc_shared_init(&x16, None).unwrap();
    let x32_buf = dev.alloc_shared_init(&x32, None).unwrap();
    let xh32_buf = dev.alloc_private(Qwen4QuantKernels::mmh_halves(cols as u32, 32) * 2, None).unwrap();

    let types = [
        (QuantType::IQ1S, GgmlType::IQ1_S, 50usize),
        (QuantType::IQ2XXS, GgmlType::IQ2_XXS, 66usize),
        (QuantType::IQ2XS, GgmlType::IQ2_XS, 74usize),
        (QuantType::IQ2S, GgmlType::IQ2_S, 82usize),
        (QuantType::IQ3XXS, GgmlType::IQ3_XXS, 98usize),
        (QuantType::IQ3S, GgmlType::IQ3_S, 110usize),
    ];

    for &(ty, gty, bb) in &types {
        let mut raw = vec![0u8; rows * n_blocks * bb];
        rng.fill(&mut raw);
        for r in 0..rows {
            for b in 0..n_blocks {
                let off = (r * n_blocks + b) * bb;
                let d = f16::from_f32(rng.sym(0.05) + 0.02);
                raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
            }
        }

        // Verify zero-pad size and lossless CPU roundtrip
        let pbytes = ilv_pair_bytes(ty, rows as u32, cols as u32).unwrap();
        let ibytes = ilv4_bytes(ty, rows as u32, cols as u32).unwrap();
        assert_eq!(pbytes, raw.len(), "{ty:?} Q4qIlv4Pair must have 0 bytes padding");
        assert!(pbytes < ibytes, "{ty:?} Q4qIlv4Pair must be strictly smaller than Q4qIlv4");

        let mut pair_packed = vec![0u8; pbytes];
        pack_q4q_ilv4_pair_groups(&raw, bb, n_blocks, rows / 4, &mut pair_packed);
        let mut unpacked = vec![0u8; n_blocks * bb];
        for r in 0..rows {
            unpack_q4q_ilv4_pair_row(&pair_packed, bb, n_blocks, r, &mut unpacked);
            assert_eq!(
                &unpacked[..],
                &raw[r * n_blocks * bb..(r + 1) * n_blocks * bb],
                "{ty:?} unpack mismatch at row {r}"
            );
        }

        let words = q4q_ilv4_words(gty).unwrap();
        let mut ilv4_packed = vec![0u8; ibytes];
        pack_q4q_ilv4_groups(&raw, bb, n_blocks, words, rows / 4, &mut ilv4_packed);

        let w_raw = dev.alloc_shared_init(&raw, None).unwrap();
        let w_ilv = dev.alloc_shared_init(&ilv4_packed, None).unwrap();
        let w_pair = dev.alloc_shared_init(&pair_packed, None).unwrap();
        let view_pair = w_pair.full_view().slice(0, pbytes);
        let view_ilv = w_ilv.full_view().slice(0, ibytes);
        let view_raw = w_raw.full_view().slice(0, raw.len());

        // Helper to run and compare bit-exact across raw, Q4qIlv4, and Q4qIlv4Pair
        let run_case = |w: loopy_metal::BufferView, ilv: bool, kind: u32| -> Vec<f32> {
            let n_tok = match kind {
                0..=2 => 1usize,
                3 | 5 => 8usize,
                4 | 6 => 16usize,
                _ => 32usize,
            };
            let out_buf = dev.alloc_shared_zeroed(n_tok * rows * 4, None).unwrap();
            let mat = Q4Mat {
                w,
                ty,
                rows: rows as u32,
                cols: cols as u32,
                out: out_buf.full_view(),
                out_stride: rows as u32,
                ilv,
            };
            let cmd = CommandBatch::begin(&dev, None, None).unwrap();
            match kind {
                0 => q4q.gemv_multi(&cmd, &[mat], &x1_buf.full_view(), cols as u32, 1, &Q4Epilogue::None).unwrap(),
                1 => q4q.gemv_wide(&cmd, &[mat], &x1_buf.full_view(), cols as u32, 4).unwrap(),
                2 => q4q.gemv_wide(&cmd, &[mat], &x1_buf.full_view(), cols as u32, 8).unwrap(),
                3 => q4q.mma_multi_tiled(&cmd, &[mat], &x16_buf.full_view(), cols as u32, 8, 4, 1, 4, true).unwrap(),
                4 => q4q.mma_multi_tiled(&cmd, &[mat], &x16_buf.full_view(), cols as u32, 16, 4, 2, 4, true).unwrap(),
                5 => {
                    q4q.to_half(&cmd, &x16_buf.full_view(), &xh32_buf.full_view(), cols as u32, 8).unwrap();
                    cmd.memory_barrier_buffers();
                    q4q.mmh_small_multi(&cmd, &[mat], &xh32_buf.full_view(), cols as u32, 8, 8).unwrap();
                }
                6 => {
                    q4q.to_half(&cmd, &x16_buf.full_view(), &xh32_buf.full_view(), cols as u32, 16).unwrap();
                    cmd.memory_barrier_buffers();
                    q4q.mmh_small_multi(&cmd, &[mat], &xh32_buf.full_view(), cols as u32, 16, 16).unwrap();
                }
                _ => {
                    q4q.to_half(&cmd, &x32_buf.full_view(), &xh32_buf.full_view(), cols as u32, 32).unwrap();
                    cmd.memory_barrier_buffers();
                    q4q.mmh_multi(&cmd, &[mat], &xh32_buf.full_view(), cols as u32, 32, 1, 4, 1, None).unwrap();
                }
            }
            cmd.commit_and_wait().unwrap();
            out_buf.read_vec::<f32>(n_tok * rows)
        };

        for kind in 0..=7u32 {
            let y_raw = run_case(view_raw.clone(), false, kind);
            let y_ilv = run_case(view_ilv.clone(), true, kind);
            let y_pair = run_case(view_pair.clone(), true, kind);
            for i in 0..y_raw.len() {
                assert_eq!(
                    y_raw[i].to_bits(),
                    y_pair[i].to_bits(),
                    "{ty:?} kind={kind} pair != raw at {i}: {} vs {}",
                    y_pair[i],
                    y_raw[i]
                );
                assert_eq!(
                    y_ilv[i].to_bits(),
                    y_pair[i].to_bits(),
                    "{ty:?} kind={kind} pair != ilv4 at {i}: {} vs {}",
                    y_pair[i],
                    y_ilv[i]
                );
            }
        }
    }
}

#[test]
fn gqa16_flash_4t_and_dflash2_flash_match_cpu_reference() {
    use loopy_metal::glimmer_dflash2::{DflBlockAttnParams, GlimmerDFlash2Ops};

    let dev = MetalDevice::system_default().expect("Metal device");
    let cache = Arc::new(PipelineCache::new(dev.clone()));
    let ops = GlimmerOps::new(cache.clone());
    let dops = GlimmerDFlash2Ops::new(cache);
    let mut rng = Rng::new(0xF1A5_4032);

    // 1. GQA-16 FlashAttention 4-token/TG kernel (n_tok=32, pos0=288 -> total 320 keys, n_splits > 1)
    let n_heads = 32usize;
    let n_kv_heads = 2usize;
    let hd = 128usize;
    let q_dim = n_heads * hd;
    let kv_dim = n_kv_heads * hd;
    let pos0 = 288usize;
    let n_tok = 32usize;
    let ctx_len = pos0 + n_tok;
    let scale = 1.0 / (hd as f32).sqrt();

    let q_host = rng.vec(n_tok * q_dim, 0.5);
    let gate_host = rng.vec(n_tok * q_dim, 0.8);
    let k_f32 = rng.vec(ctx_len * kv_dim, 0.5);
    let v_f32 = rng.vec(ctx_len * kv_dim, 0.5);
    let k_h: Vec<f16> = k_f32.iter().map(|&v| f16::from_f32(v)).collect();
    let v_h: Vec<f16> = v_f32.iter().map(|&v| f16::from_f32(v)).collect();

    // Per-head INT8 quantization of K and V
    let quant_q8 = |src: &[f32]| -> (Vec<i8>, Vec<f16>) {
        let mut q = vec![0i8; src.len()];
        let mut s = vec![f16::ZERO; ctx_len * n_kv_heads];
        for pos in 0..ctx_len {
            for kvh in 0..n_kv_heads {
                let off = pos * kv_dim + kvh * hd;
                let amax = src[off..off + hd].iter().fold(0.0f32, |a, &x| a.max(x.abs()));
                let sc = if amax > 0.0 { amax / 127.0 } else { 1.0 };
                let inv = 1.0 / sc;
                s[pos * n_kv_heads + kvh] = f16::from_f32(sc);
                for d in 0..hd {
                    q[off + d] = (src[off + d] * inv).round().clamp(-127.0, 127.0) as i8;
                }
            }
        }
        (q, s)
    };
    let (k_q8, ks_q8) = quant_q8(&k_f32);
    let (v_q8, vs_q8) = quant_q8(&v_f32);

    // Exact CPU f64 reference for causal gated attention on tokens pos0..pos0+n_tok
    let mut cpu_gqa = vec![0.0f32; n_tok * q_dim];
    for t in 0..n_tok {
        let n_keys = pos0 + t + 1;
        for h in 0..n_heads {
            let kvh = h / (n_heads / n_kv_heads);
            let qv = &q_host[t * q_dim + h * hd..t * q_dim + (h + 1) * hd];
            let gv = &gate_host[t * q_dim + h * hd..t * q_dim + (h + 1) * hd];
            let mut scores = vec![0.0f64; n_keys];
            let mut mx = f64::NEG_INFINITY;
            for k in 0..n_keys {
                let kv = &k_h[k * kv_dim + kvh * hd..k * kv_dim + (kvh + 1) * hd];
                let mut dot = 0.0f64;
                for d in 0..hd {
                    dot += (qv[d] as f64) * (kv[d].to_f32() as f64);
                }
                let s = dot * (scale as f64);
                scores[k] = s;
                if s > mx {
                    mx = s;
                }
            }
            let mut sum = 0.0f64;
            for s in &mut scores {
                *s = (*s - mx).exp();
                sum += *s;
            }
            let inv = 1.0 / sum;
            for d in 0..hd {
                let mut acc = 0.0f64;
                for k in 0..n_keys {
                    let vv = v_h[k * kv_dim + kvh * hd + d].to_f32() as f64;
                    acc += scores[k] * inv * vv;
                }
                let g = gv[d] as f64;
                let sig = 1.0 / (1.0 + (-g).exp());
                cpu_gqa[t * q_dim + h * hd + d] = (acc * sig) as f32;
            }
        }
    }

    let q_b = dev.alloc_shared_init(&q_host, None).unwrap();
    let gate_b = dev.alloc_shared_init(&gate_host, None).unwrap();
    let kv_k_b = dev.alloc_shared_init(&k_h, None).unwrap();
    let kv_v_b = dev.alloc_shared_init(&v_h, None).unwrap();
    let kv_kq8_b = dev.alloc_shared_init(&k_q8, None).unwrap();
    let kv_vq8_b = dev.alloc_shared_init(&v_q8, None).unwrap();
    let kv_ks_b = dev.alloc_shared_init(&ks_q8, None).unwrap();
    let kv_vs_b = dev.alloc_shared_init(&vs_q8, None).unwrap();
    let dummy_b = dev.alloc_shared_zeroed(4096, None).unwrap();
    let part_b = dev
        .alloc_private(GlimmerOps::attn_partial_floats(n_tok, n_heads, hd) * 4, None)
        .unwrap();
    let out_f16 = dev.alloc_shared_zeroed(n_tok * q_dim * 4, None).unwrap();
    let out_q8 = dev.alloc_shared_zeroed(n_tok * q_dim * 4, None).unwrap();

    let ap = GlmAttnParams {
        n_tok: n_tok as u32,
        n_heads: n_heads as u32,
        n_kv_heads: n_kv_heads as u32,
        hd: hd as u32,
        q_stride: q_dim as u32,
        gate_stride: q_dim as u32,
        out_stride: q_dim as u32,
        kv_dim: kv_dim as u32,
        kv_slot_stride: (ctx_len * kv_dim) as u32,
        pos0: pos0 as u32,
        slot0: 0,
        sliding_window: 2048,
        is_swa: 0,
        mode: 0,
        n_splits: 1,
        scale,
    };
    let cmd = CommandBatch::begin(&dev, None, Some("gqa16_4t")).unwrap();
    ops.attn_gated(
        &cmd, &q_b.full_view(), &kv_k_b.full_view(), &kv_v_b.full_view(),
        &dummy_b.full_view(), &dummy_b.full_view(), &dummy_b.full_view(),
        &part_b.full_view(), &gate_b.full_view(), &out_f16.full_view(), ap,
    ).unwrap();
    cmd.memory_barrier_buffers();
    ops.attn_gated_q8(
        &cmd, &q_b.full_view(), &kv_kq8_b.full_view(), &kv_vq8_b.full_view(),
        &kv_ks_b.full_view(), &kv_vs_b.full_view(),
        &dummy_b.full_view(), &dummy_b.full_view(), &dummy_b.full_view(), &dummy_b.full_view(),
        &dummy_b.full_view(), &part_b.full_view(), &gate_b.full_view(), &out_q8.full_view(), ap,
    ).unwrap();
    cmd.commit_and_wait().unwrap();

    let yf = out_f16.read_vec::<f32>(n_tok * q_dim);
    let yq = out_q8.read_vec::<f32>(n_tok * q_dim);
    let max_f16 = yf.iter().zip(&cpu_gqa).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let max_q8 = yq.iter().zip(&cpu_gqa).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_f16 < 2e-3, "GQA-16 flash_4t FP16 max_err={max_f16} too large");
    assert!(max_q8 < 1.5e-2, "GQA-16 flash_4t Q8 max_err={max_q8} too large");

    // 2. DFlash-2 FlashAttention at n_block=24 (gqa=4, n_ctx=288 -> n_splits > 1, tests n_block > 16)
    let d_heads = 32usize;
    let d_kv_heads = 8usize;
    let d_q_dim = d_heads * hd;
    let d_kv_dim = d_kv_heads * hd;
    let d_ctx = 288usize;
    let d_blk = 24usize;

    let dq = rng.vec(d_blk * d_q_dim, 0.5);
    let dck_f = rng.vec(d_ctx * d_kv_dim, 0.5);
    let dcv_f = rng.vec(d_ctx * d_kv_dim, 0.5);
    let dck_h: Vec<f16> = dck_f.iter().map(|&v| f16::from_f32(v)).collect();
    let dcv_h: Vec<f16> = dcv_f.iter().map(|&v| f16::from_f32(v)).collect();
    let dbk = rng.vec(d_blk * d_kv_dim, 0.5);
    let dbv = rng.vec(d_blk * d_kv_dim, 0.5);

    let quant_dfl_q8 = |src: &[f32]| -> (Vec<i8>, Vec<f16>) {
        let mut q = vec![0i8; src.len()];
        let mut s = vec![f16::ZERO; d_ctx * d_kv_heads];
        for pos in 0..d_ctx {
            for kvh in 0..d_kv_heads {
                let off = pos * d_kv_dim + kvh * hd;
                let amax = src[off..off + hd].iter().fold(0.0f32, |a, &x| a.max(x.abs()));
                let sc = if amax > 0.0 { amax / 127.0 } else { 1.0 };
                let inv = 1.0 / sc;
                s[pos * d_kv_heads + kvh] = f16::from_f32(sc);
                for d in 0..hd {
                    q[off + d] = (src[off + d] * inv).round().clamp(-127.0, 127.0) as i8;
                }
            }
        }
        (q, s)
    };
    let (dck_q8, dcks_q8) = quant_dfl_q8(&dck_f);
    let (dcv_q8, dcvs_q8) = quant_dfl_q8(&dcv_f);

    let mut cpu_dfl = vec![0.0f32; d_blk * d_q_dim];
    let total_k = d_ctx + d_blk;
    for t in 0..d_blk {
        for h in 0..d_heads {
            let kvh = h / (d_heads / d_kv_heads);
            let qv = &dq[t * d_q_dim + h * hd..t * d_q_dim + (h + 1) * hd];
            let mut scores = vec![0.0f64; total_k];
            let mut mx = f64::NEG_INFINITY;
            for k in 0..total_k {
                let mut dot = 0.0f64;
                if k < d_ctx {
                    let kv = &dck_h[k * d_kv_dim + kvh * hd..k * d_kv_dim + (kvh + 1) * hd];
                    for d in 0..hd {
                        dot += (qv[d] as f64) * (kv[d].to_f32() as f64);
                    }
                } else {
                    let b = k - d_ctx;
                    let kv = &dbk[b * d_kv_dim + kvh * hd..b * d_kv_dim + (kvh + 1) * hd];
                    for d in 0..hd {
                        dot += (qv[d] as f64) * (kv[d] as f64);
                    }
                }
                let s = dot * (scale as f64);
                scores[k] = s;
                if s > mx {
                    mx = s;
                }
            }
            let mut sum = 0.0f64;
            for s in &mut scores {
                *s = (*s - mx).exp();
                sum += *s;
            }
            let inv = 1.0 / sum;
            for d in 0..hd {
                let mut acc = 0.0f64;
                for k in 0..total_k {
                    let vv = if k < d_ctx {
                        dcv_h[k * d_kv_dim + kvh * hd + d].to_f32() as f64
                    } else {
                        dbv[(k - d_ctx) * d_kv_dim + kvh * hd + d] as f64
                    };
                    acc += scores[k] * inv * vv;
                }
                cpu_dfl[t * d_q_dim + h * hd + d] = acc as f32;
            }
        }
    }

    let dq_b = dev.alloc_shared_init(&dq, None).unwrap();
    let dck_b = dev.alloc_shared_init(&dck_h, None).unwrap();
    let dcv_b = dev.alloc_shared_init(&dcv_h, None).unwrap();
    let dckq_b = dev.alloc_shared_init(&dck_q8, None).unwrap();
    let dcvq_b = dev.alloc_shared_init(&dcv_q8, None).unwrap();
    let dcks_b = dev.alloc_shared_init(&dcks_q8, None).unwrap();
    let dcvs_b = dev.alloc_shared_init(&dcvs_q8, None).unwrap();
    let dbk_b = dev.alloc_shared_init(&dbk, None).unwrap();
    let dbv_b = dev.alloc_shared_init(&dbv, None).unwrap();
    let dpart_b = dev
        .alloc_private(GlimmerOps::attn_partial_floats(d_blk, d_heads, hd) * 4, None)
        .unwrap();
    let dout_f16 = dev.alloc_shared_zeroed(d_blk * d_q_dim * 4, None).unwrap();
    let dout_q8 = dev.alloc_shared_zeroed(d_blk * d_q_dim * 4, None).unwrap();

    let dp = DflBlockAttnParams {
        n_block: d_blk as u32,
        n_ctx: d_ctx as u32,
        n_heads: d_heads as u32,
        n_kv_heads: d_kv_heads as u32,
        hd: hd as u32,
        kv_dim: d_kv_dim as u32,
        n_splits: 1,
        scale,
        sliding_window: 0,
        is_swa: 0,
        ctx_cap: d_ctx as u32,
        _pad1: 0,
    };
    let cmd = CommandBatch::begin(&dev, None, Some("dfl_flash_24")).unwrap();
    dops.block_attn(
        &cmd, &dq_b.full_view(), &dck_b.full_view(), &dcv_b.full_view(),
        &dbk_b.full_view(), &dbv_b.full_view(), &dpart_b.full_view(), &dout_f16.full_view(), dp,
    ).unwrap();
    cmd.memory_barrier_buffers();
    dops.block_attn_q8(
        &cmd, &dq_b.full_view(), &dckq_b.full_view(), &dcvq_b.full_view(),
        &dcks_b.full_view(), &dcvs_b.full_view(),
        &dbk_b.full_view(), &dbv_b.full_view(), &dpart_b.full_view(), &dout_q8.full_view(), dp,
    ).unwrap();
    cmd.commit_and_wait().unwrap();

    let dyf = dout_f16.read_vec::<f32>(d_blk * d_q_dim);
    let dyq = dout_q8.read_vec::<f32>(d_blk * d_q_dim);
    let dmax_f16 = dyf.iter().zip(&cpu_dfl).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let dmax_q8 = dyq.iter().zip(&cpu_dfl).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(dmax_f16 < 2e-3, "DFlash-2 flash n_block=24 FP16 max_err={dmax_f16} too large");
    assert!(dmax_q8 < 1.5e-2, "DFlash-2 flash n_block=24 Q8 max_err={dmax_q8} too large");
}
