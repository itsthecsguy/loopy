#![cfg(any(target_os = "macos", target_os = "ios"))]
//! Comprehensive GPU verification & Apple Silicon M6 throughput benchmark for EXL3 procedural
//! trellis (`mul1`, K1.5..K4) and `HAD128_IQ2_XXS` Metal 3.2 + Metal 4 NAX kernels.
//!
//! Run unit tests:
//!   cargo test -p loopy-metal --test exl3_trellis_test
//! Run M6 throughput microbenchmark:
//!   cargo test -p loopy-metal --release --test exl3_trellis_test bench_m6_muse30b -- --ignored --nocapture

use std::sync::Arc;

use half::f16;
use loopy_gguf::{dequantize_row, GgmlType};
use loopy_metal::exl3_trellis::{
    cpu_exl3_gemm_f64, cpu_exl3_mul1_decode_f16, cpu_fwht128_inplace_f64, Exl3Backend,
    Exl3Kernels, Exl3Mat, Exl3Nax, Exl3Rate, EXL3_ROWS,
};
use loopy_metal::{CommandBatch, MetalDevice, PipelineCache};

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
    fn sym(&mut self, scale: f32) -> f32 {
        let u = ((self.next() >> 40) as f32) / ((1u64 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.sym(scale)).collect()
    }
    fn fill_bytes(&mut self, buf: &mut [u8]) {
        for c in buf.chunks_mut(8) {
            let b = self.next().to_le_bytes();
            c.copy_from_slice(&b[..c.len()]);
        }
    }
    fn make_su(&mut self, n: usize) -> Vec<f16> {
        // Realistic non-±1 checkpoint scale distribution (su ~ ±0.004..0.009)
        (0..n)
            .map(|_| {
                let sgn = if self.next() & 1 == 0 { 1.0f32 } else { -1.0f32 };
                f16::from_f32(sgn * (0.004 + ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 0.006))
            })
            .collect()
    }
    fn make_sv(&mut self, n: usize) -> Vec<f16> {
        // Realistic non-±1 checkpoint scale distribution (sv ~ ±0.8..2.75)
        (0..n)
            .map(|_| {
                let sgn = if self.next() & 1 == 0 { 1.0f32 } else { -1.0f32 };
                f16::from_f32(sgn * (0.8 + ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 1.95))
            })
            .collect()
    }
    fn make_wire(&mut self, rate: Exl3Rate, padded_rows: u32, cols: u32) -> Vec<u32> {
        let words = rate.wire_bytes(padded_rows, cols) / 4;
        (0..words).map(|_| self.next() as u32).collect()
    }
}

fn err_stats(got: &[f32], want: &[f64]) -> (f64, f64) {
    assert_eq!(got.len(), want.len());
    let mut max_abs = 0.0f64;
    let mut e2 = 0.0f64;
    let mut s2 = 0.0f64;
    for (&g, &w) in got.iter().zip(want.iter()) {
        assert!(g.is_finite(), "non-finite GPU output {g}");
        let d = (g as f64 - w).abs();
        if d > max_abs {
            max_abs = d;
        }
        e2 += d * d;
        s2 += w * w;
    }
    let rel_rms = if s2 > 0.0 { (e2 / s2).sqrt() } else { e2.sqrt() };
    (max_abs, rel_rms)
}

#[test]
fn mul1_codebook_bit_exact_all_65536_states() {
    // Verify f16 FMA matches f64->f16 bit-for-bit for every single 16-bit state.
    let k_inv = f16::from_bits(0x1EEE);
    let k_bias = f16::from_bits(0xC931);
    for s in 0u32..65536 {
        let ref_val = cpu_exl3_mul1_decode_f16(s as u16);
        let x = s.wrapping_mul(0x83DC_D12D);
        let bs = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + (x >> 24);
        let h = f16::from_bits((0x6400u32 + bs) as u16);
        let f32_fma = f16::from_f32(h.to_f32().mul_add(k_inv.to_f32(), k_bias.to_f32()));
        assert_eq!(
            ref_val.to_bits(),
            f32_fma.to_bits(),
            "mul1 mismatch at state {s}: f64={:#06x} vs f32_fma={:#06x}",
            ref_val.to_bits(),
            f32_fma.to_bits()
        );
    }
}

#[test]
fn exl3_all_9_rates_gemv_splitk_mma_and_nax_accuracy() {
    let dev = MetalDevice::system_default().expect("Metal device");
    let cache = Arc::new(PipelineCache::new(dev.clone()));
    let mut kernels = Exl3Kernels::new(cache.clone());
    let nax_res = kernels.detect_and_attach_nax(false);
    eprintln!("Exl3Nax detect result: {nax_res:?}");
    if Exl3Nax::blocked(&dev).is_none() {
        let (n_tile, n_reg) = nax_res.expect("Apple10+ device should pass Exl3Nax::detect");
        assert_eq!(n_tile, 9, "all 9 rates (K1.5..K6) must pass exl3_nax_tile");
        if objc2::available!(macos = 26.2, ios = 26.2) {
            assert_eq!(n_reg, 9, "all 9 rates (K1.5..K6) must pass exl3_nax_reg");
        }
    }

    let mut rng = Rng::new(0x0E13_2026);
    const ROWS: u32 = 256;
    const COLS: u32 = 512;
    const MAX_T: u32 = 64;

    let x = rng.vec((MAX_T * COLS) as usize, 1.5);
    let x_buf = dev.alloc_shared_init(&x, Some("exl3_x")).unwrap();
    let scratch = dev
        .alloc_private(Exl3Kernels::x_rot_scratch_bytes(COLS, MAX_T), Some("exl3_scratch"))
        .unwrap();
    let out_buf = dev
        .alloc_shared_zeroed((MAX_T * ROWS) as usize * 4, Some("exl3_out"))
        .unwrap();

    for rate in Exl3Rate::ALL {
        let wire = rng.make_wire(rate, ROWS, COLS);
        let su = rng.make_su(COLS as usize);
        let sv = rng.make_sv(ROWS as usize);
        let want64 = cpu_exl3_gemm_f64(&wire, &su, &sv, rate, ROWS as usize, COLS as usize, &x, MAX_T as usize);

        let w_buf = dev.alloc_shared_init(&wire, None).unwrap();
        let su_buf = dev.alloc_shared_init(&su, None).unwrap();
        let sv_buf = dev.alloc_shared_init(&sv, None).unwrap();
        let mat = Exl3Mat::new(
            w_buf.full_view(),
            su_buf.full_view(),
            sv_buf.full_view(),
            rate,
            ROWS,
            COLS,
            out_buf.full_view(),
            ROWS,
        );

        let mut cases: Vec<(u32, Exl3Backend, f64)> = vec![
            (1, Exl3Backend::Gemv, 1e-4),
            (1, Exl3Backend::GemvSplitK, 1e-4),
            (2, Exl3Backend::Gemv, 1e-4),
            (4, Exl3Backend::Gemv, 1e-4),
            (8, Exl3Backend::Mma, 1e-3),
            (16, Exl3Backend::Mma, 1e-3),
            (7, Exl3Backend::Mma, 1e-3), // non-multiple-of-8 remainder check
            (13, Exl3Backend::Mma, 1e-3),
        ];
        if let Some(ref nax) = kernels.nax {
            if nax.supports_tile(rate) {
                cases.push((8, Exl3Backend::NaxTile, 1e-3));
                cases.push((16, Exl3Backend::NaxTile, 1e-3));
                cases.push((32, Exl3Backend::NaxTile, 1e-3));
                cases.push((11, Exl3Backend::NaxTile, 1e-3));
            }
            if nax.supports_reg(rate) {
                cases.push((8, Exl3Backend::NaxReg, 1e-3));
                cases.push((16, Exl3Backend::NaxReg, 1e-3));
                cases.push((32, Exl3Backend::NaxReg, 1e-3));
                cases.push((64, Exl3Backend::NaxReg, 1e-3));
                cases.push((45, Exl3Backend::NaxReg, 1e-3)); // non-multiple-of-32 remainder on M=64
            }
        }

        for (nt, backend, tol) in cases {
            out_buf.zero();
            let cmd = CommandBatch::begin(&dev, None, Some("exl3_test")).unwrap();
            kernels
                .linear_explicit(&cmd, &mat, &x_buf.full_view(), &scratch.full_view(), COLS, nt, backend)
                .unwrap();
            cmd.commit_and_wait().unwrap();

            let n_out = (nt * ROWS) as usize;
            let got = out_buf.read_vec::<f32>(n_out);
            let (max_abs, rel_rms) = err_stats(&got, &want64[..n_out]);
            assert!(
                rel_rms < tol && max_abs < tol * 4.0,
                "rate={} T={} backend={:?}: rel_rms={:.3e} max_abs={:.3e} (tol={:.1e})",
                rate.label(),
                nt,
                backend,
                rel_rms,
                max_abs,
                tol
            );
        }
    }
}

#[test]
fn exl3_linear_multi_4_planes_and_gate_up_swiglu_m32_m64() {
    let dev = MetalDevice::system_default().expect("Metal device");
    let cache = Arc::new(PipelineCache::new(dev.clone()));
    let mut kernels = Exl3Kernels::new(cache);
    let _ = kernels.detect_and_attach_nax(false);

    let mut rng = Rng::new(0x6A7E_0B01);
    const ROWS: u32 = 256;
    const COLS: u32 = 512;
    const MAX_T: u32 = 64;

    let x = rng.vec((MAX_T * COLS) as usize, 1.0);
    let x_buf = dev.alloc_shared_init(&x, None).unwrap();
    let scratch = dev
        .alloc_private(Exl3Kernels::x_rot_scratch_bytes(COLS, MAX_T), None)
        .unwrap();

    // 4 independent matrices with distinct su vectors & mixed rates (K3.5, K4.5, K5, K6)
    // to verify 4-plane concurrent `linear_multi` AND M=32/M=64 fused `gate_up_swiglu`!
    let rates = [Exl3Rate::K3_5, Exl3Rate::K5, Exl3Rate::K6, Exl3Rate::K4_5];
    let mut refs = Vec::new();
    let mut mats = Vec::new();
    let mut outs = Vec::new();
    let mut _keep_bufs = Vec::new();
    for &rate in &rates {
        let w = rng.make_wire(rate, ROWS, COLS);
        let su = rng.make_su(COLS as usize);
        let sv = rng.make_sv(ROWS as usize);
        refs.push(cpu_exl3_gemm_f64(&w, &su, &sv, rate, ROWS as usize, COLS as usize, &x, MAX_T as usize));
        let wb = dev.alloc_shared_init(&w, None).unwrap();
        let sub = dev.alloc_shared_init(&su, None).unwrap();
        let svb = dev.alloc_shared_init(&sv, None).unwrap();
        let ob = dev.alloc_shared_zeroed((MAX_T * ROWS) as usize * 4, None).unwrap();
        mats.push(Exl3Mat::new(wb.full_view(), sub.full_view(), svb.full_view(), rate, ROWS, COLS, ob.full_view(), ROWS));
        outs.push(ob);
        _keep_bufs.push((wb, sub, svb));
    }

    let ref_swi: Vec<f64> = refs[0]
        .iter()
        .zip(refs[1].iter())
        .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
        .collect();
    let out_swi = dev.alloc_shared_zeroed((MAX_T * ROWS) as usize * 4, None).unwrap();

    for nt in [1u32, 4, 8, 16, 32, 47, 64] {
        for o in &outs {
            o.zero();
        }
        out_swi.zero();
        let cmd = CommandBatch::begin(&dev, None, Some("exl3_multi_gu")).unwrap();
        kernels
            .linear_multi(&cmd, &mats, &x_buf.full_view(), &scratch.full_view(), COLS, nt)
            .unwrap();
        cmd.memory_barrier_buffers();
        kernels
            .gate_up_swiglu(&cmd, &mats[0], &mats[1], &x_buf.full_view(), &scratch.full_view(), COLS, &out_swi.full_view(), ROWS, nt)
            .unwrap();
        cmd.commit_and_wait().unwrap();

        let n_out = (nt * ROWS) as usize;
        for (mi, o) in outs.iter().enumerate() {
            let (_, rm) = err_stats(&o.read_vec::<f32>(n_out), &refs[mi][..n_out]);
            assert!(rm < 1e-3, "T={nt} mat[{mi}] ({}): rel_rms={rm:.3e}", rates[mi].label());
        }
        let (_, rs) = err_stats(&out_swi.read_vec::<f32>(n_out), &ref_swi[..n_out]);
        assert!(rs < 2e-3, "T={nt} gate_up_swiglu (K3.5/K5): rel_rms={rs:.3e}");
    }
}

#[test]
fn exl3_shortlist_filter_dedup_exact_parity() {
    let dev = MetalDevice::system_default().expect("Metal device");
    let cache = Arc::new(PipelineCache::new(dev.clone()));
    let kernels = Exl3Kernels::new(cache);

    let mut rng = Rng::new(0x5A07_F117);
    const LOGICAL_VOCAB: u32 = 2048 - 64;
    const PADDED_VOCAB: u32 = 2048;
    const COLS: u32 = 512;
    const N_TOK: u32 = 4;
    const M_CAND: u32 = 1024;
    const TOP_M: u32 = 64;
    const TOP_K: u32 = 8;

    let wire = rng.make_wire(Exl3Rate::K4, PADDED_VOCAB, COLS);
    let su = rng.make_su(COLS as usize);
    let sv = rng.make_sv(PADDED_VOCAB as usize);
    let x = rng.vec((N_TOK * COLS) as usize, 1.5);
    let ref_padded = cpu_exl3_gemm_f64(&wire, &su, &sv, Exl3Rate::K4, PADDED_VOCAB as usize, COLS as usize, &x, N_TOK as usize);

    let w_buf = dev.alloc_shared_init(&wire, None).unwrap();
    let su_buf = dev.alloc_shared_init(&su, None).unwrap();
    let sv_buf = dev.alloc_shared_init(&sv, None).unwrap();
    let x_buf = dev.alloc_shared_init(&x, None).unwrap();
    let scratch = dev.alloc_private(Exl3Kernels::x_rot_scratch_bytes(COLS, N_TOK), None).unwrap();
    let filter_scratch = dev
        .alloc_private(Exl3Kernels::shortlist_filter_scratch_bytes(N_TOK, TOP_M), None)
        .unwrap();
    let logits_dummy = dev.alloc_private(16, None).unwrap();
    let head = Exl3Mat::new(
        w_buf.full_view(),
        su_buf.full_view(),
        sv_buf.full_view(),
        Exl3Rate::K4,
        LOGICAL_VOCAB,
        COLS,
        logits_dummy.full_view(),
        LOGICAL_VOCAB,
    );

    // Build synthetic coarse candidates with intentional duplicate IDs AND same-rb neighbors.
    let mut cand_ids = vec![0u32; (N_TOK * M_CAND) as usize];
    let mut cand_vals = vec![0.0f32; (N_TOK * M_CAND) as usize];
    let mut expected_top64: Vec<Vec<u32>> = Vec::new();
    for t in 0..N_TOK as usize {
        let mut pairs: Vec<(u32, f32)> = Vec::new();
        for c in 0..M_CAND as usize {
            let id = (rng.next() as u32) % LOGICAL_VOCAB;
            let score = rng.sym(10.0);
            cand_ids[t * M_CAND as usize + c] = id;
            cand_vals[t * M_CAND as usize + c] = score;
            pairs.push((id, score));
        }
        // Select global top TOP_M unique token IDs by coarse score (tie-break smaller ID).
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut uniq = Vec::with_capacity(TOP_M as usize);
        for (id, _) in pairs {
            if !uniq.contains(&id) {
                uniq.push(id);
                if uniq.len() == TOP_M as usize {
                    break;
                }
            }
        }
        expected_top64.push(uniq);
    }

    let cid_buf = dev.alloc_shared_init(&cand_ids, None).unwrap();
    let cval_buf = dev.alloc_shared_init(&cand_vals, None).unwrap();
    let out_tok = dev.alloc_shared_zeroed((N_TOK * TOP_K) as usize * 4, None).unwrap();
    let out_val = dev.alloc_shared_zeroed((N_TOK * TOP_K) as usize * 4, None).unwrap();

    let cmd = CommandBatch::begin(&dev, None, Some("exl3_shortlist_filt")).unwrap();
    kernels
        .lm_head_shortlist_filtered_topk(
            &cmd,
            &head,
            &x_buf.full_view(),
            &scratch.full_view(),
            &filter_scratch.full_view(),
            COLS,
            &cid_buf.full_view(),
            &cval_buf.full_view(),
            &out_tok.full_view(),
            &out_val.full_view(),
            M_CAND,
            TOP_M,
            TOP_K,
            N_TOK,
            0.0,
            0.0,
        )
        .unwrap();
    cmd.commit_and_wait().unwrap();

    let got_ids = out_tok.read_vec::<u32>((N_TOK * TOP_K) as usize);
    let got_vals = out_val.read_vec::<f32>((N_TOK * TOP_K) as usize);
    for t in 0..N_TOK as usize {
        let mut ref_top: Vec<(u32, f64)> = expected_top64[t]
            .iter()
            .map(|&id| (id, ref_padded[t * PADDED_VOCAB as usize + id as usize]))
            .collect();
        ref_top.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for k in 0..TOP_K as usize {
            let (exp_id, exp_v) = ref_top[k];
            let got_id = got_ids[t * TOP_K as usize + k];
            let got_v = got_vals[t * TOP_K as usize + k];
            assert_eq!(got_id, exp_id, "tok {t} topk[{k}] id mismatch");
            assert!((got_v as f64 - exp_v).abs() < 1e-3, "tok {t} topk[{k}] val {got_v} vs {exp_v}");
        }
    }
}

#[test]
fn exl3_lm_head_padded_vocab_argmax_shortlist_and_topk() {
    let dev = MetalDevice::system_default().expect("Metal device");
    let cache = Arc::new(PipelineCache::new(dev.clone()));
    let mut kernels = Exl3Kernels::new(cache);
    let _ = kernels.detect_and_attach_nax(false);

    let mut rng = Rng::new(0x1337_C0DE);
    // Exact padding pattern of Muse-30B (logical = multiple*128 + 64, padded = +64 rows)
    const LOGICAL_VOCAB: u32 = 2048 - 64; // 1984
    const PADDED_VOCAB: u32 = 2048;       // 16 * 128
    const COLS: u32 = 512;
    const N_TOK: u32 = 4;
    const N_CAND: u32 = 64;
    const TOP_K: u32 = 8;
    const LOGIT_SCALE: f32 = 0.19611614;
    const SOFTCAP: f32 = 20.0;

    let wire = rng.make_wire(Exl3Rate::K2, PADDED_VOCAB, COLS);
    let su = rng.make_su(COLS as usize);
    let sv = rng.make_sv(PADDED_VOCAB as usize);
    let x = rng.vec((N_TOK * COLS) as usize, 2.0);

    let ref_padded = cpu_exl3_gemm_f64(&wire, &su, &sv, Exl3Rate::K2, PADDED_VOCAB as usize, COLS as usize, &x, N_TOK as usize);

    let w_buf = dev.alloc_shared_init(&wire, None).unwrap();
    let su_buf = dev.alloc_shared_init(&su, None).unwrap();
    let sv_buf = dev.alloc_shared_init(&sv, None).unwrap();
    let x_buf = dev.alloc_shared_init(&x, None).unwrap();
    let scratch = dev
        .alloc_private(Exl3Kernels::x_rot_scratch_bytes(COLS, N_TOK), None)
        .unwrap();

    // Sentinel-filled logits buffer of stride LOGICAL_VOCAB (verifies zero out-of-bounds writes
    // for rows 1984..2048!).
    let logits_buf = dev
        .alloc_shared_init(&vec![-999.0f32; (N_TOK * LOGICAL_VOCAB) as usize + 128], None)
        .unwrap();
    let head = Exl3Mat::new(
        w_buf.full_view(),
        su_buf.full_view(),
        sv_buf.full_view(),
        Exl3Rate::K2,
        LOGICAL_VOCAB,
        COLS,
        logits_buf.full_view(),
        LOGICAL_VOCAB,
    );
    assert_eq!(head.padded_rows, PADDED_VOCAB);

    // 1. Full lm_head_full (with logical_vocab clamping)
    let cmd = CommandBatch::begin(&dev, None, Some("exl3_lm_full")).unwrap();
    kernels.lm_head_full(&cmd, &head, &x_buf.full_view(), &scratch.full_view(), COLS, N_TOK).unwrap();
    cmd.commit_and_wait().unwrap();

    let got_full = logits_buf.read_vec::<f32>((N_TOK * LOGICAL_VOCAB) as usize + 128);
    assert!(
        got_full[(N_TOK * LOGICAL_VOCAB) as usize..].iter().all(|&v| v == -999.0),
        "lm_head_full overwrote past logical_vocab!"
    );
    for t in 0..N_TOK as usize {
        let got_t = &got_full[t * LOGICAL_VOCAB as usize..(t + 1) * LOGICAL_VOCAB as usize];
        let want_t = &ref_padded[t * PADDED_VOCAB as usize..t * PADDED_VOCAB as usize + LOGICAL_VOCAB as usize];
        let (ma, rr) = err_stats(got_t, want_t);
        assert!(rr < 1e-4 && ma < 5e-4, "lm_head_full tok {t}: rr={rr:.3e} ma={ma:.3e}");
    }

    // 2. Fused lm_head_argmax
    let am_scratch = dev
        .alloc_private(Exl3Kernels::lm_head_argmax_scratch_bytes(PADDED_VOCAB, N_TOK), None)
        .unwrap();
    let out_tok = dev.alloc_shared_zeroed(N_TOK as usize * 4, None).unwrap();
    let out_val = dev.alloc_shared_zeroed(N_TOK as usize * 4, None).unwrap();

    let cmd = CommandBatch::begin(&dev, None, Some("exl3_lm_argmax")).unwrap();
    kernels
        .lm_head_argmax(
            &cmd,
            &head,
            &x_buf.full_view(),
            &scratch.full_view(),
            &am_scratch.full_view(),
            &out_tok.full_view(),
            &out_val.full_view(),
            COLS,
            N_TOK,
            LOGIT_SCALE,
            SOFTCAP,
        )
        .unwrap();
    cmd.commit_and_wait().unwrap();

    let got_tok = out_tok.read_vec::<u32>(N_TOK as usize);
    let got_val = out_val.read_vec::<f32>(N_TOK as usize);
    for t in 0..N_TOK as usize {
        let want_t = &ref_padded[t * PADDED_VOCAB as usize..t * PADDED_VOCAB as usize + LOGICAL_VOCAB as usize];
        let (best_i, best_v) = want_t
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let s = (SOFTCAP as f64) * ((v * LOGIT_SCALE as f64) / SOFTCAP as f64).tanh();
                (i as u32, s)
            })
            .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
            .unwrap();
        assert_eq!(got_tok[t], best_i, "lm_head_argmax tok {t} id mismatch");
        assert!((got_val[t] as f64 - best_v).abs() < 1e-3, "lm_head_argmax tok {t} val mismatch");
    }

    // 3. lm_head_shortlist + topk_candidates
    let mut cand_ids = vec![0u32; (N_TOK * N_CAND) as usize];
    for t in 0..N_TOK as usize {
        // Guarantee true argmax is included in shortlist + random candidates across blocks
        cand_ids[t * N_CAND as usize] = got_tok[t];
        for c in 1..N_CAND as usize {
            cand_ids[t * N_CAND as usize + c] = (rng.next() as u32) % LOGICAL_VOCAB;
        }
    }
    let cid_buf = dev.alloc_shared_init(&cand_ids, None).unwrap();
    let clog_buf = dev.alloc_shared_zeroed((N_TOK * N_CAND) as usize * 4, None).unwrap();
    let tk_ids = dev.alloc_shared_zeroed((N_TOK * TOP_K) as usize * 4, None).unwrap();
    let tk_vals = dev.alloc_shared_zeroed((N_TOK * TOP_K) as usize * 4, None).unwrap();

    let cmd = CommandBatch::begin(&dev, None, Some("exl3_lm_shortlist")).unwrap();
    kernels
        .lm_head_shortlist(
            &cmd,
            &head,
            &x_buf.full_view(),
            &scratch.full_view(),
            COLS,
            &cid_buf.full_view(),
            &clog_buf.full_view(),
            N_CAND,
            N_TOK,
        )
        .unwrap();
    cmd.memory_barrier_buffers();
    kernels
        .topk_candidates(
            &cmd,
            &cid_buf.full_view(),
            &clog_buf.full_view(),
            &tk_ids.full_view(),
            &tk_vals.full_view(),
            LOGICAL_VOCAB,
            N_TOK,
            N_CAND,
            TOP_K,
            LOGIT_SCALE,
            SOFTCAP,
        )
        .unwrap();
    cmd.commit_and_wait().unwrap();

    let got_sl = clog_buf.read_vec::<f32>((N_TOK * N_CAND) as usize);
    let got_tk_ids = tk_ids.read_vec::<u32>((N_TOK * TOP_K) as usize);
    for t in 0..N_TOK as usize {
        for c in 0..N_CAND as usize {
            let cid = cand_ids[t * N_CAND as usize + c] as usize;
            let want = ref_padded[t * PADDED_VOCAB as usize + cid];
            let got = got_sl[t * N_CAND as usize + c] as f64;
            assert!(
                (got - want).abs() < 5e-4,
                "shortlist tok {t} cand {c} (row {cid}): got={got} want={want}"
            );
        }
        assert_eq!(got_tk_ids[t * TOP_K as usize], got_tok[t], "topk[0] must equal global argmax");
    }
}

#[test]
fn exl3_padded_cols_clamped_input_matches_cpu_reference() {
    let dev = MetalDevice::system_default().expect("Metal device");
    let cache = Arc::new(PipelineCache::new(dev.clone()));
    let mut kernels = Exl3Kernels::new(cache);
    let _ = kernels.detect_and_attach_nax(false);

    let mut rng = Rng::new(0xC1A0_0320);
    const ROWS: u32 = 256;
    const LOGICAL_COLS: u32 = 320; // Not a multiple of 256!
    const PADDED_COLS: u32 = 512;
    const X_STRIDE: u32 = 512;
    const MAX_T: u32 = 16;

    // Put loud non-zero garbage in x[320..512] to prove clamping zeros columns >= logical_cols!
    let mut x_raw = rng.vec((MAX_T * X_STRIDE) as usize, 1.0);
    let mut x_zeroed = vec![0.0f32; (MAX_T * PADDED_COLS) as usize];
    for t in 0..MAX_T as usize {
        for c in 0..PADDED_COLS as usize {
            if c < LOGICAL_COLS as usize {
                x_zeroed[t * PADDED_COLS as usize + c] = x_raw[t * X_STRIDE as usize + c];
            } else {
                x_raw[t * X_STRIDE as usize + c] = 999.0;
            }
        }
    }

    let x_buf = dev.alloc_shared_init(&x_raw, None).unwrap();
    let scratch = dev
        .alloc_private(Exl3Kernels::x_rot_scratch_bytes(PADDED_COLS, MAX_T), None)
        .unwrap();
    let out_buf = dev.alloc_shared_zeroed((MAX_T * ROWS) as usize * 4, None).unwrap();

    for &rate in &[Exl3Rate::K1_5, Exl3Rate::K2, Exl3Rate::K4] {
        let wire = rng.make_wire(rate, ROWS, PADDED_COLS);
        let su = rng.make_su(PADDED_COLS as usize);
        let sv = rng.make_sv(ROWS as usize);
        let want = cpu_exl3_gemm_f64(
            &wire,
            &su,
            &sv,
            rate,
            ROWS as usize,
            PADDED_COLS as usize,
            &x_zeroed,
            MAX_T as usize,
        );

        let w_buf = dev.alloc_shared_init(&wire, None).unwrap();
        let su_buf = dev.alloc_shared_init(&su, None).unwrap();
        let sv_buf = dev.alloc_shared_init(&sv, None).unwrap();
        let mut mat = Exl3Mat::new(
            w_buf.full_view(),
            su_buf.full_view(),
            sv_buf.full_view(),
            rate,
            ROWS,
            PADDED_COLS,
            out_buf.full_view(),
            ROWS,
        );
        mat.logical_cols = LOGICAL_COLS;

        let mut cases = vec![
            (1u32, Exl3Backend::Gemv, 1e-4f64),
            (1, Exl3Backend::GemvSplitK, 1e-4),
            (4, Exl3Backend::Gemv, 1e-4),
            (8, Exl3Backend::Mma, 1e-3),
            (16, Exl3Backend::Mma, 1e-3),
        ];
        if let Some(ref nax) = kernels.nax {
            if nax.supports_reg(rate) {
                cases.push((8, Exl3Backend::NaxReg, 1e-3));
                cases.push((16, Exl3Backend::NaxReg, 1e-3));
            }
        }
        for (nt, backend, tol) in cases {
            out_buf.zero();
            let cmd = CommandBatch::begin(&dev, None, Some("exl3_pad_cols")).unwrap();
            kernels
                .linear_explicit(&cmd, &mat, &x_buf.full_view(), &scratch.full_view(), X_STRIDE, nt, backend)
                .unwrap();
            cmd.commit_and_wait().unwrap();
            let n_out = (nt * ROWS) as usize;
            let got = out_buf.read_vec::<f32>(n_out);
            let (max_abs, rel_rms) = err_stats(&got, &want[..n_out]);
            assert!(
                rel_rms < tol && max_abs < tol * 4.0,
                "padded logical_cols={LOGICAL_COLS}/{PADDED_COLS} rate={} T={nt} backend={backend:?}: rel_rms={rel_rms:.3e} max_abs={max_abs:.3e}",
                rate.label()
            );
        }
    }
}

#[test]
fn had128_iq2_xxs_embedding_matches_cpu_reference() {
    let dev = MetalDevice::system_default().expect("Metal device");
    let cache = Arc::new(PipelineCache::new(dev.clone()));
    let kernels = Exl3Kernels::new(cache);

    let mut rng = Rng::new(0x0E3B_0128);
    const VOCAB: usize = 512;
    const HIDDEN: usize = 6656; // Exact Muse-30B hidden_size!
    const N_BLOCKS: usize = HIDDEN / 256;
    const ROW_BYTES: usize = N_BLOCKS * 66; // 1716 bytes/row!

    let mut table = vec![0u8; VOCAB * ROW_BYTES];
    rng.fill_bytes(&mut table);
    for r in 0..VOCAB {
        for b in 0..N_BLOCKS {
            let off = r * ROW_BYTES + b * 66;
            let d = f16::from_f32(rng.sym(0.05) + 0.02);
            table[off..off + 2].copy_from_slice(&d.to_le_bytes());
        }
    }
    let had128_su: Vec<f16> = (0..HIDDEN)
        .map(|_| f16::from_f32(if rng.next() & 1 == 0 { 1.0 } else { -1.0 }))
        .collect();
    let token_ids: Vec<u32> = vec![0, 1, 17, 128, 255, 511, 42, 333];
    let n_tok = token_ids.len();

    // CPU reference: dequantize_row(IQ2_XXS) -> H_128 -> * had128_su
    let mut want = vec![0.0f64; n_tok * HIDDEN];
    let mut row_f32 = vec![0.0f32; HIDDEN];
    for (ti, &tid) in token_ids.iter().enumerate() {
        let raw = &table[tid as usize * ROW_BYTES..(tid as usize + 1) * ROW_BYTES];
        dequantize_row(GgmlType::IQ2_XXS, raw, &mut row_f32).unwrap();
        let mut v64: Vec<f64> = row_f32.iter().map(|&x| x as f64).collect();
        cpu_fwht128_inplace_f64(&mut v64);
        for c in 0..HIDDEN {
            want[ti * HIDDEN + c] = v64[c] * had128_su[c].to_f64();
        }
    }

    let tbl_buf = dev.alloc_shared_init(&table, None).unwrap();
    let su_buf = dev.alloc_shared_init(&had128_su, None).unwrap();
    let tid_buf = dev.alloc_shared_init(&token_ids, None).unwrap();
    let out_buf = dev.alloc_shared_zeroed(n_tok * HIDDEN * 4, None).unwrap();

    let cmd = CommandBatch::begin(&dev, None, Some("had128_iq2xxs_embed")).unwrap();
    kernels
        .embed_had128_iq2xxs(
            &cmd,
            &tbl_buf.full_view(),
            &su_buf.full_view(),
            &tid_buf.full_view(),
            &out_buf.full_view(),
            VOCAB as u32,
            HIDDEN as u32,
            HIDDEN as u32,
            n_tok as u32,
        )
        .unwrap();
    cmd.commit_and_wait().unwrap();

    let got = out_buf.read_vec::<f32>(n_tok * HIDDEN);
    let (max_abs, rel_rms) = err_stats(&got, &want);
    assert!(
        rel_rms < 1e-5 && max_abs < 1e-4,
        "HAD128_IQ2_XXS embed mismatch: rel_rms={rel_rms:.3e} max_abs={max_abs:.3e}"
    );
}

#[test]
fn exl3_shaders_compile_strict_metal32_and_metal4() {
    use objc2_foundation::NSString;
    use objc2_metal::{MTLCompileOptions, MTLDevice, MTLLanguageVersion, MTLMathFloatingPointFunctions, MTLMathMode};

    let dev = MetalDevice::system_default().expect("Metal device");
    let common = include_str!("../shaders/common.metal");
    let trellis = include_str!("../shaders/exl3_trellis.metal");
    let nax = include_str!("../shaders/exl3_nax.metal");

    // 1. Strict Metal 3.2 (iOS 18+ target language level, -fno-fast-math)
    let src_m32 = format!("{common}\n{trellis}");
    let opts32 = MTLCompileOptions::new();
    opts32.setLanguageVersion(MTLLanguageVersion::Version3_2);
    opts32.setMathMode(MTLMathMode::Safe);
    opts32.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
    dev.raw()
        .newLibraryWithSource_options_error(&NSString::from_str(&src_m32), Some(&opts32))
        .expect("exl3_trellis.metal must compile cleanly under strict Metal 3.2");

    let glimmer_ops = include_str!("../shaders/glimmer_ops.metal");
    let src_glm32 = format!("{common}\n{glimmer_ops}");
    dev.raw()
        .newLibraryWithSource_options_error(&NSString::from_str(&src_glm32), Some(&opts32))
        .expect("glimmer_ops.metal (incl. v5 Q4 KV, 3-bucket indirect, AttnRes/Diag-R64, Q8 LoRA) must compile cleanly under strict Metal 3.2");

    // 2. Metal 4.0 NAX tile & reg (Apple10+, iOS/macOS 26.0 / 26.2)
    if Exl3Nax::blocked(&dev).is_none() {
        let opts40 = MTLCompileOptions::new();
        opts40.setLanguageVersion(MTLLanguageVersion(4 << 16));
        opts40.setMathMode(MTLMathMode::Fast);
        opts40.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Fast);
        let src_tile = format!("#define LOOPY_EXL3_DECODE_ONLY 1\n{common}\n{trellis}\n{nax}");
        dev.raw()
            .newLibraryWithSource_options_error(&NSString::from_str(&src_tile), Some(&opts40))
            .expect("exl3_nax_tile must compile cleanly under Metal 4.0");
        let src_reg = format!("#define LOOPY_EXL3_DECODE_ONLY 1\n#define LOOPY_EXL3_NAX_REG 1\n{common}\n{trellis}\n{nax}");
        dev.raw()
            .newLibraryWithSource_options_error(&NSString::from_str(&src_reg), Some(&opts40))
            .expect("exl3_nax_reg must compile cleanly under Metal 4.0");
    }
}

fn median_ms(iters: usize, mut f: impl FnMut() -> f64) -> f64 {
    let _ = f();
    let _ = f();
    let mut ts = Vec::with_capacity(iters);
    for _ in 0..iters {
        ts.push(f());
    }
    ts.sort_by(f64::total_cmp);
    ts[ts.len() / 2]
}

fn bench_gpu_ms(dev: &MetalDevice, reps: usize, mut encode: impl FnMut(&CommandBatch<'_>)) -> f64 {
    let w = CommandBatch::begin(dev, None, None).unwrap();
    encode(&w);
    w.commit_and_wait().unwrap();
    median_ms(5, || {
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

/// M6 throughput microbenchmark across exact Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR shapes
/// (`6656 -> 19968`, `19968 -> 6656`, `6656 -> 6656`, `6656 -> 202112`).
#[test]
#[ignore]
fn bench_m6_muse30b() {
    let dev = MetalDevice::system_default().expect("Metal device");
    let cache = Arc::new(PipelineCache::new(dev.clone()));
    let mut kernels = Exl3Kernels::new(cache);
    let nax_status = kernels.detect_and_attach_nax(false);
    println!("\n=== EXL3 Metal Microbenchmark on {} (NAX={nax_status:?}) ===", dev.name());

    let mut rng = Rng::new(0xBEEF_0030);
    let max_dim = 19968u32;
    let x_buf = dev.alloc_shared_init(&rng.vec(64 * max_dim as usize, 1.0), None).unwrap();
    let scratch = dev
        .alloc_private(Exl3Kernels::x_rot_scratch_bytes(max_dim, 64), None)
        .unwrap();
    let out_buf = dev.alloc_private(64 * max_dim as usize * 4, None).unwrap();

    for &(name, rows, cols) in &[
        ("FFN gate/up [19968 x 6656]", 19968u32, 6656u32),
        ("FFN down    [6656 x 19968]", 6656u32, 19968u32),
        ("Square      [6656 x 6656] ", 6656u32, 6656u32),
    ] {
        println!("\n--- {name} ---");
        println!(
            "{:<5} {:>6} | {:>13} | {:>13} | {:>13} | {:>13} | {:>13}",
            "Rate", "MB", "T1 Auto", "T8 MMA", "T8 NAX-Reg", "T16 MMA", "T16 NAX-Reg"
        );
        for rate in Exl3Rate::ALL {
            let wire_bytes = rate.wire_bytes(rows, cols);
            let w_buf = dev.alloc_shared_init(&rng.make_wire(rate, rows, cols), None).unwrap();
            let su_buf = dev.alloc_shared_init(&rng.make_su(cols as usize), None).unwrap();
            let sv_buf = dev.alloc_shared_init(&rng.make_sv(rows as usize), None).unwrap();
            let mat = Exl3Mat::new(
                w_buf.full_view(),
                su_buf.full_view(),
                sv_buf.full_view(),
                rate,
                rows,
                cols,
                out_buf.full_view(),
                rows,
            );
            let mb = wire_bytes as f64 / (1024.0 * 1024.0);
            let fmt_cell = |ms: f64| -> String {
                let gbps = (wire_bytes as f64 / 1e9) / (ms / 1e3);
                format!("{ms:5.2}ms/{gbps:5.0}G")
            };
            let t1 = bench_gpu_ms(&dev, 8, |cmd| {
                kernels.linear(cmd, &mat, &x_buf.full_view(), &scratch.full_view(), cols, 1).unwrap();
            });
            let t8_mma = bench_gpu_ms(&dev, 8, |cmd| {
                kernels.linear_explicit(cmd, &mat, &x_buf.full_view(), &scratch.full_view(), cols, 8, Exl3Backend::Mma).unwrap();
            });
            let t16_mma = bench_gpu_ms(&dev, 8, |cmd| {
                kernels.linear_explicit(cmd, &mat, &x_buf.full_view(), &scratch.full_view(), cols, 16, Exl3Backend::Mma).unwrap();
            });
            let (t8_nax, t16_nax) = if kernels.nax.as_ref().is_some_and(|n| n.supports_reg(rate)) {
                let a = bench_gpu_ms(&dev, 8, |cmd| {
                    kernels.linear_explicit(cmd, &mat, &x_buf.full_view(), &scratch.full_view(), cols, 8, Exl3Backend::NaxReg).unwrap();
                });
                let b = bench_gpu_ms(&dev, 8, |cmd| {
                    kernels.linear_explicit(cmd, &mat, &x_buf.full_view(), &scratch.full_view(), cols, 16, Exl3Backend::NaxReg).unwrap();
                });
                (fmt_cell(a), fmt_cell(b))
            } else {
                ("     n/a     ".into(), "     n/a     ".into())
            };
            println!(
                "{:<5} {:>6.1} | {:>13} | {:>13} | {:>13} | {:>13} | {:>13}",
                rate.label(),
                mb,
                fmt_cell(t1),
                fmt_cell(t8_mma),
                t8_nax,
                fmt_cell(t16_mma),
                t16_nax
            );
        }
    }

    // Estimate 1 full Muse-30B Ora-1.9bpw layer (avg ~1.8bpw: q/gate=K1.5, k=K1.5, v=K3, o=K2, ffn gate/up/down=K1.5/K2)
    let layer_specs = [
        ("q_proj", 4096u32, 6656u32, Exl3Rate::K1_5),
        ("k_proj", 256u32, 6656u32, Exl3Rate::K1_5),
        ("v_proj", 256u32, 6656u32, Exl3Rate::K3),
        ("attn_gate", 4096u32, 6656u32, Exl3Rate::K1_5),
        ("o_proj", 6656u32, 4096u32, Exl3Rate::K2),
        ("mlp_gate", 19968u32, 6656u32, Exl3Rate::K1_5),
        ("mlp_up", 19968u32, 6656u32, Exl3Rate::K1_5),
        ("mlp_down", 6656u32, 19968u32, Exl3Rate::K2),
    ];
    let mut layer_bytes = 0usize;
    let mut mats = Vec::new();
    for &(_name, r, c, rate) in &layer_specs {
        layer_bytes += rate.wire_bytes(r, c);
        let w = dev.alloc_shared_init(&rng.make_wire(rate, r, c), None).unwrap();
        let su = dev.alloc_shared_init(&rng.make_su(c as usize), None).unwrap();
        let sv = dev.alloc_shared_init(&rng.make_sv(r as usize), None).unwrap();
        mats.push((r, c, rate, w, su, sv));
    }
    let layer_t1 = bench_gpu_ms(&dev, 4, |cmd| {
        for &(r, c, rate, ref w, ref su, ref sv) in &mats {
            let m = Exl3Mat::new(w.full_view(), su.full_view(), sv.full_view(), rate, r, c, out_buf.full_view(), r);
            kernels.linear(cmd, &m, &x_buf.full_view(), &scratch.full_view(), c, 1).unwrap();
            cmd.memory_barrier_buffers();
        }
    });
    let layer_t8 = bench_gpu_ms(&dev, 4, |cmd| {
        for &(r, c, rate, ref w, ref su, ref sv) in &mats {
            let m = Exl3Mat::new(w.full_view(), su.full_view(), sv.full_view(), rate, r, c, out_buf.full_view(), r);
            kernels.linear(cmd, &m, &x_buf.full_view(), &scratch.full_view(), c, 8).unwrap();
            cmd.memory_barrier_buffers();
        }
    });
    let layer_t16 = bench_gpu_ms(&dev, 4, |cmd| {
        for &(r, c, rate, ref w, ref su, ref sv) in &mats {
            let m = Exl3Mat::new(w.full_view(), su.full_view(), sv.full_view(), rate, r, c, out_buf.full_view(), r);
            kernels.linear(cmd, &m, &x_buf.full_view(), &scratch.full_view(), c, 16).unwrap();
            cmd.memory_barrier_buffers();
        }
    });
    let l_mb = layer_bytes as f64 / (1024.0 * 1024.0);
    println!(
        "\n--- Muse-30B 1-Layer Linear Total ({l_mb:.1} MB, 52 layers = {:.2} GB) ---",
        l_mb * 52.0 / 1024.0
    );
    println!(
        "  T=1 : {layer_t1:.3} ms/layer ({:.1} GB/s) -> 52 layers = {:.1} ms ({:.1} tok/s linear ceiling)",
        (layer_bytes as f64 / 1e9) / (layer_t1 / 1e3),
        layer_t1 * 52.0,
        1000.0 / (layer_t1 * 52.0)
    );
    println!(
        "  T=8 : {layer_t8:.3} ms/layer ({:.1} GB/s) -> 52 layers = {:.1} ms ({:.1} tok/s @ 8-tok batch)",
        (layer_bytes as f64 / 1e9) / (layer_t8 / 1e3),
        layer_t8 * 52.0,
        8000.0 / (layer_t8 * 52.0)
    );
    println!(
        "  T=16: {layer_t16:.3} ms/layer ({:.1} GB/s) -> 52 layers = {:.1} ms ({:.1} tok/s @ 16-tok batch)",
        (layer_bytes as f64 / 1e9) / (layer_t16 / 1e3),
        layer_t16 * 52.0,
        16000.0 / (layer_t16 * 52.0)
    );

    // LM Head K2 [202048 -> 202112 x 6656]
    let lh_rows = 202048u32;
    let lh_pad = lh_rows.next_multiple_of(EXL3_ROWS);
    let lh_cols = 6656u32;
    let lh_bytes = Exl3Rate::K2.wire_bytes(lh_pad, lh_cols);
    let lh_w = dev.alloc_shared_init(&rng.make_wire(Exl3Rate::K2, lh_pad, lh_cols), None).unwrap();
    let lh_su = dev.alloc_shared_init(&rng.make_su(lh_cols as usize), None).unwrap();
    let lh_sv = dev.alloc_shared_init(&rng.make_sv(lh_pad as usize), None).unwrap();
    let lh_out = dev.alloc_private(lh_rows as usize * 4, None).unwrap();
    let am_scr = dev
        .alloc_private(Exl3Kernels::lm_head_argmax_scratch_bytes(lh_pad, 1), None)
        .unwrap();
    let am_tok = dev.alloc_shared_zeroed(4, None).unwrap();
    let am_val = dev.alloc_shared_zeroed(4, None).unwrap();
    let lh_mat = Exl3Mat::new(
        lh_w.full_view(),
        lh_su.full_view(),
        lh_sv.full_view(),
        Exl3Rate::K2,
        lh_rows,
        lh_cols,
        lh_out.full_view(),
        lh_rows,
    );
    let lh_ms = bench_gpu_ms(&dev, 4, |cmd| {
        kernels
            .lm_head_argmax(
                cmd,
                &lh_mat,
                &x_buf.full_view(),
                &scratch.full_view(),
                &am_scr.full_view(),
                &am_tok.full_view(),
                &am_val.full_view(),
                lh_cols,
                1,
                0.19611614,
                20.0,
            )
            .unwrap();
    });
    let sl_ids = dev.alloc_shared_init(&(0u32..64).map(|i| i * 3100).collect::<Vec<_>>(), None).unwrap();
    let sl_out = dev.alloc_shared_zeroed(64 * 4, None).unwrap();
    let sl_ms = bench_gpu_ms(&dev, 8, |cmd| {
        kernels
            .lm_head_shortlist(
                cmd,
                &lh_mat,
                &x_buf.full_view(),
                &scratch.full_view(),
                lh_cols,
                &sl_ids.full_view(),
                &sl_out.full_view(),
                64,
                1,
            )
            .unwrap();
    });
    println!(
        "\n--- LM Head K2 [202048 -> 202112 x 6656] ({:.1} MB) ---",
        lh_bytes as f64 / (1024.0 * 1024.0)
    );
    println!(
        "  Full fused argmax (T=1) : {lh_ms:.3} ms ({:.1} GB/s)",
        (lh_bytes as f64 / 1e9) / (lh_ms / 1e3)
    );
    println!("  Shortlist 64 cands (T=1): {sl_ms:.3} ms ({:.1}x faster)", lh_ms / sl_ms);
}
