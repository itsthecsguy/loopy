#![cfg(target_os = "macos")]

use std::sync::Arc;

use half::f16;
use loopy_core::{gelu_tanh, matvec_quant, rms_norm, rope_neox_inplace, softmax_inplace};
use loopy_gguf::{dequantize_row, quantize_row, GgmlType};
use loopy_metal::{
    align_up, AssistantQNormRopeParams, AttnParams, BatchedAttnParams, BatchedQkNormRopeParams,
    CommandBatch, LoopyKernels, MetalDevice, MmapWeightBacking, MoePlan, MoePrefillPlan,
    PackedMoeQ4_0View, PackedQ4_0View, PackedQ6KView, PipelineCache, PipelineKey,
    PrefillGemmParams, QkNormRopeParams, QuantGemvParams, QuantType, ShaderSuite,
    LM_ARGMAX_ROWS_PER_TG, LM_PACKED_ROWS_PER_TG, MOE_PLAN_MAX_TOKENS,
};

fn lcg_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((s >> 33) as f32) / (u32::MAX as f32);
        out.push((u - 0.5) * 2.0 * scale);
    }
    out
}

fn quantize_matrix(ty: QuantType, data: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    let gg = to_ggml(ty);
    let row_bytes = ty.row_bytes(cols);
    let mut out = Vec::with_capacity(rows * row_bytes);
    for r in 0..rows {
        let src = &data[r * cols..(r + 1) * cols];
        out.extend_from_slice(&quantize_row(gg, src).unwrap());
    }
    out
}

fn to_ggml(ty: QuantType) -> GgmlType {
    match ty {
        QuantType::F32 => GgmlType::F32,
        QuantType::F16 => GgmlType::F16,
        QuantType::BF16 => GgmlType::BF16,
        QuantType::Q4_0 => GgmlType::Q4_0,
        QuantType::Q8_0 => GgmlType::Q8_0,
        QuantType::Q4K => GgmlType::Q4_K,
        QuantType::Q5K => GgmlType::Q5_K,
        QuantType::Q6K => GgmlType::Q6_K,
        QuantType::IQ2XXS => GgmlType::IQ2_XXS,
        QuantType::IQ2XS => GgmlType::IQ2_XS,
        QuantType::IQ3XXS => GgmlType::IQ3_XXS,
        QuantType::IQ4NL => GgmlType::IQ4_NL,
        QuantType::IQ2S => GgmlType::IQ2_S,
        QuantType::IQ3S => GgmlType::IQ3_S,
        QuantType::IQ4XS => GgmlType::IQ4_XS,
        QuantType::NVFP4 => GgmlType::NVFP4,
        QuantType::Q2K => GgmlType::Q2_K,
        QuantType::Q3K => GgmlType::Q3_K,
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn setup() -> (MetalDevice, Arc<PipelineCache>, LoopyKernels) {
    let dev = MetalDevice::system_default().expect("Metal device available");
    let cache = Arc::new(PipelineCache::new(dev.clone()));
    let kernels = LoopyKernels::new(Arc::clone(&cache), false);
    (dev, cache, kernels)
}

#[test]
fn shared_buffer_bounds_are_checked_before_access() {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    let dev = MetalDevice::system_default().unwrap();
    let buf = dev.alloc_shared_init(&[1u32, 2], None).unwrap();
    assert!(catch_unwind(AssertUnwindSafe(|| buf.read_vec::<u32>(usize::MAX))).is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| buf.write_slice(usize::MAX, &[0u8]))).is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| buf.view(usize::MAX, 1))).is_err());
    assert_eq!(buf.read_vec::<u32>(2), [1, 2]);
}

#[test]
fn test_mmap_nocopy_and_residency_set() {
    let (dev, _cache, kernels) = setup();
    let mmap = memmap2::MmapOptions::new()
        .len(64 * 1024)
        .map_anon()
        .expect("anon mmap");
    let mut mmap_mut = mmap;
    let payload: Vec<f32> = (0..1024).map(|i| (i as f32) * 0.25).collect();
    let byte_slice: &[u8] =
        unsafe { std::slice::from_raw_parts(payload.as_ptr().cast::<u8>(), payload.len() * 4) };
    let offset = 16384 + 32; // unaligned to page, aligned to GGUF 32-byte alignment
    mmap_mut[offset..offset + byte_slice.len()].copy_from_slice(byte_slice);
    let ro_mmap = Arc::new(mmap_mut.make_read_only().expect("make_read_only"));

    // SAFETY: the retained owner holds this page-aligned read-only mapping.
    let mut backing = unsafe {
        MmapWeightBacking::new(
            dev.clone(),
            ro_mmap.as_ptr(),
            ro_mmap.len(),
            Arc::clone(&ro_mmap) as Arc<dyn std::any::Any + Send + Sync>,
            Some("test_weights"),
        )
    }
    .expect("MmapWeightBacking::new");
    let view = backing
        .view_range(offset, byte_slice.len())
        .expect("view_range");
    let write = std::panic::AssertUnwindSafe(|| view.buffer.write_slice(offset, &[0u8]));
    assert!(std::panic::catch_unwind(write).is_err());

    let rs = dev.new_residency_set_or_null(8, Some("test_rs"));
    for buf in backing.buffers() {
        rs.add_buffer(&buf);
    }
    rs.commit_and_pin();
    dev.attach_residency_set(&rs);

    let out = dev.alloc_shared_zeroed(payload.len() * 4, Some("out")).unwrap();
    let cmd = CommandBatch::begin(&dev, Some(&rs), Some("test_nocopy")).unwrap();
    kernels
        .quant_dequant_rows(&cmd, QuantType::F32, &view, &out, 4, 256)
        .unwrap();
    cmd.commit_and_wait().unwrap();

    let got = out.read_vec::<f32>(payload.len());
    assert!(max_abs_diff(&got, &payload) < 1e-6);
    dev.detach_residency_set(&rs);
    rs.end_residency();
}

#[test]
fn test_quant_dequant_all_types() {
    let (dev, _cache, kernels) = setup();
    let rows = 19usize;
    let cols = 512usize;
    let src_f32 = lcg_vec(1, rows * cols, 2.0);

    for qtype in [
        QuantType::F32,
        QuantType::F16,
        QuantType::BF16,
        QuantType::Q4_0,
        QuantType::Q8_0,
        QuantType::Q4K,
        QuantType::Q6K,
    ] {
        let q_bytes = quantize_matrix(qtype, &src_f32, rows, cols);
        let w_buf = dev.alloc_shared_init(&q_bytes, Some("w")).unwrap();
        let out_buf = dev.alloc_shared_zeroed(rows * cols * 4, Some("out")).unwrap();

        let cmd = CommandBatch::begin(&dev, None, None).unwrap();
        kernels
            .quant_dequant_rows(&cmd, qtype, &w_buf.full_view(), &out_buf, rows as u32, cols as u32)
            .unwrap();
        cmd.commit_and_wait().unwrap();

        let got = out_buf.read_vec::<f32>(rows * cols);
        let mut expected = vec![0.0f32; rows * cols];
        let row_bytes = qtype.row_bytes(cols);
        for r in 0..rows {
            dequantize_row(
                to_ggml(qtype),
                &q_bytes[r * row_bytes..(r + 1) * row_bytes],
                &mut expected[r * cols..(r + 1) * cols],
            )
            .unwrap();
        }
        let err = max_abs_diff(&got, &expected);
        assert!(err < 1e-5, "{qtype:?} dequant max_abs_err={err}");
    }
}

#[test]
fn test_quant_gemv_and_linear_all_types() {
    let (dev, _cache, kernels) = setup();
    let rows = 97usize;
    let cols = 512usize;
    let w_f32 = lcg_vec(42, rows * cols, 0.25);

    for qtype in [
        QuantType::F32,
        QuantType::F16,
        QuantType::BF16,
        QuantType::Q4_0,
        QuantType::Q8_0,
        QuantType::Q4K,
        QuantType::Q6K,
    ] {
        let q_bytes = quantize_matrix(qtype, &w_f32, rows, cols);
        let w_buf = dev.alloc_shared_init(&q_bytes, None).unwrap();

        for n_tok in [1usize, 2, 4, 8, 35] {
            let x_f32 = lcg_vec(100 + n_tok as u64, n_tok * cols, 0.5);
            let x_buf = dev.alloc_shared_init(&x_f32, None).unwrap();
            let y_buf = dev.alloc_shared_zeroed(n_tok * rows * 4, None).unwrap();

            let cmd = CommandBatch::begin(&dev, None, None).unwrap();
            kernels
                .linear_forward(
                    &cmd,
                    qtype,
                    &w_buf.full_view(),
                    &x_buf.full_view(),
                    &y_buf.full_view(),
                    rows as u32,
                    cols as u32,
                    n_tok as u32,
                )
                .unwrap();
            cmd.commit_and_wait().unwrap();

            let got = y_buf.read_vec::<f32>(n_tok * rows);
            let mut expected = vec![0.0f32; n_tok * rows];
            for t in 0..n_tok {
                matvec_quant(
                    to_ggml(qtype),
                    &q_bytes,
                    rows,
                    cols,
                    &x_f32[t * cols..(t + 1) * cols],
                    &mut expected[t * rows..(t + 1) * rows],
                )
                .unwrap();
            }
            let err = max_abs_diff(&got, &expected);
            let tol = if n_tok >= 3 { 8e-3 } else { 1e-3 };
            assert!(
                err < tol,
                "{qtype:?} n_tok={n_tok} linear_forward max_abs_err={err} >= {tol}"
            );
        }
    }
}

#[test]
fn test_embed_lookup_scale_and_rmsnorms() {
    let (dev, _cache, kernels) = setup();
    let vocab = 64usize;
    let hidden = 512usize;
    let emb_f32 = lcg_vec(7, vocab * hidden, 0.5);

    for qtype in [QuantType::Q6K, QuantType::Q4_0, QuantType::Q8_0, QuantType::F16, QuantType::F32] {
        let q_bytes = quantize_matrix(qtype, &emb_f32, vocab, hidden);
        let tok_ids = [3u32, 17, 61];
        let scale = (hidden as f32).sqrt();

        let emb_buf = dev.alloc_shared_init(&q_bytes, None).unwrap();
        let ids_buf = dev.alloc_shared_init(&tok_ids, None).unwrap();
        let out_buf = dev.alloc_shared_zeroed(tok_ids.len() * hidden * 4, None).unwrap();

        let cmd = CommandBatch::begin(&dev, None, None).unwrap();
        kernels
            .embed_lookup_scale(
                &cmd,
                qtype,
                &emb_buf.full_view(),
                &ids_buf,
                &out_buf.full_view(),
                hidden as u32,
                tok_ids.len() as u32,
                scale,
            )
            .unwrap();
        cmd.commit_and_wait().unwrap();

        let got = out_buf.read_vec::<f32>(tok_ids.len() * hidden);
        let row_bytes = qtype.row_bytes(hidden);
        let mut expected = vec![0.0f32; tok_ids.len() * hidden];
        for (ti, &tok) in tok_ids.iter().enumerate() {
            let mut row = vec![0.0f32; hidden];
            dequantize_row(
                to_ggml(qtype),
                &q_bytes[tok as usize * row_bytes..(tok as usize + 1) * row_bytes],
                &mut row,
            )
            .unwrap();
            for j in 0..hidden {
                expected[ti * hidden + j] = row[j] * scale;
            }
        }
        assert!(max_abs_diff(&got, &expected) < 1e-4);
    }

    // rmsnorm_simple, rmsnorm_add_residual, combine_ffn_residual_scale
    let n_tok = 4usize;
    let x = lcg_vec(11, n_tok * hidden, 1.5);
    let x2 = lcg_vec(12, n_tok * hidden, 1.5);
    let res = lcg_vec(13, n_tok * hidden, 1.5);
    let nw = lcg_vec(14, hidden, 1.2);
    let eps = 1e-6f32;
    let out_scale = 0.75f32;

    let x_buf = dev.alloc_shared_init(&x, None).unwrap();
    let x2_buf = dev.alloc_shared_init(&x2, None).unwrap();
    let res_buf = dev.alloc_shared_init(&res, None).unwrap();
    let nw_buf = dev.alloc_shared_init(&nw, None).unwrap();
    let out1 = dev.alloc_shared_zeroed(n_tok * hidden * 4, None).unwrap();
    let out2 = dev.alloc_shared_zeroed(n_tok * hidden * 4, None).unwrap();
    let out3 = dev.alloc_shared_zeroed(n_tok * hidden * 4, None).unwrap();

    let cmd = CommandBatch::begin(&dev, None, None).unwrap();
    kernels
        .rmsnorm_simple(&cmd, &x_buf.full_view(), Some(&nw_buf.full_view()), &out1.full_view(), hidden as u32, n_tok as u32, eps)
        .unwrap();
    kernels
        .rmsnorm_add_residual(&cmd, &x_buf.full_view(), &nw_buf.full_view(), &res_buf.full_view(), &out2.full_view(), hidden as u32, n_tok as u32, eps)
        .unwrap();
    kernels
        .combine_ffn_residual_scale(
            &cmd,
            &x_buf.full_view(),
            &x2_buf.full_view(),
            &nw_buf.full_view(),
            &res_buf.full_view(),
            &out3.full_view(),
            hidden as u32,
            n_tok as u32,
            eps,
            out_scale,
        )
        .unwrap();
    cmd.commit_and_wait().unwrap();

    let got1 = out1.read_vec::<f32>(n_tok * hidden);
    let got2 = out2.read_vec::<f32>(n_tok * hidden);
    let got3 = out3.read_vec::<f32>(n_tok * hidden);

    for t in 0..n_tok {
        let xs = &x[t * hidden..(t + 1) * hidden];
        let x2s = &x2[t * hidden..(t + 1) * hidden];
        let rs = &res[t * hidden..(t + 1) * hidden];
        let mut ref1 = vec![0.0f32; hidden];
        rms_norm(xs, Some(&nw), eps, &mut ref1);
        assert!(max_abs_diff(&got1[t * hidden..(t + 1) * hidden], &ref1) < 1e-4);

        let ref2: Vec<f32> = ref1.iter().zip(rs.iter()).map(|(a, b)| a + b).collect();
        assert!(max_abs_diff(&got2[t * hidden..(t + 1) * hidden], &ref2) < 1e-4);

        let sum_ab: Vec<f32> = xs.iter().zip(x2s.iter()).map(|(a, b)| a + b).collect();
        let mut n_ab = vec![0.0f32; hidden];
        rms_norm(&sum_ab, Some(&nw), eps, &mut n_ab);
        let ref3: Vec<f32> = n_ab.iter().zip(rs.iter()).map(|(a, b)| (a + b) * out_scale).collect();
        assert!(max_abs_diff(&got3[t * hidden..(t + 1) * hidden], &ref3) < 1e-4);
    }
}

#[test]
fn test_rmsnorm_qkv_and_qk_v_norm_rope_kv_write() {
    let (dev, _cache, kernels) = setup();
    let hidden = 256usize;
    let q_dim = 512usize;
    let k_dim = 256usize;
    let v_dim = 256usize;
    let n_tok = 3usize;
    let eps = 1e-6f32;

    let inp = lcg_vec(21, n_tok * hidden, 0.8);
    let nw = lcg_vec(22, hidden, 1.1);
    let wq_f = lcg_vec(23, q_dim * hidden, 0.25);
    let wk_f = lcg_vec(24, k_dim * hidden, 0.25);
    let wv_f = lcg_vec(25, v_dim * hidden, 0.25);

    for (qtype, k_eq_v) in [(QuantType::F32, false), (QuantType::Q4_0, true), (QuantType::Q8_0, false)] {
        let wq = quantize_matrix(qtype, &wq_f, q_dim, hidden);
        let wk = quantize_matrix(qtype, &wk_f, k_dim, hidden);
        let wv = quantize_matrix(qtype, &wv_f, v_dim, hidden);

        let inp_b = dev.alloc_shared_init(&inp, None).unwrap();
        let nw_b = dev.alloc_shared_init(&nw, None).unwrap();
        let wq_b = dev.alloc_shared_init(&wq, None).unwrap();
        let wk_b = dev.alloc_shared_init(&wk, None).unwrap();
        let wv_b = dev.alloc_shared_init(&wv, None).unwrap();
        let q_out = dev.alloc_shared_zeroed(n_tok * q_dim * 4, None).unwrap();
        let k_out = dev.alloc_shared_zeroed(n_tok * k_dim * 4, None).unwrap();
        let v_out = dev.alloc_shared_zeroed(n_tok * v_dim * 4, None).unwrap();

        let wv_view = wv_b.full_view();
        let cmd = CommandBatch::begin(&dev, None, None).unwrap();
        kernels
            .rmsnorm_qkv(
                &cmd,
                qtype,
                k_eq_v,
                &inp_b.full_view(),
                &nw_b.full_view(),
                &wq_b.full_view(),
                &wk_b.full_view(),
                if k_eq_v { None } else { Some(&wv_view) },
                &q_out.full_view(),
                &k_out.full_view(),
                &v_out.full_view(),
                hidden as u32,
                q_dim as u32,
                k_dim as u32,
                v_dim as u32,
                n_tok as u32,
                eps,
            )
            .unwrap();
        cmd.commit_and_wait().unwrap();

        let got_q = q_out.read_vec::<f32>(n_tok * q_dim);
        let got_k = k_out.read_vec::<f32>(n_tok * k_dim);
        let got_v = v_out.read_vec::<f32>(n_tok * v_dim);

        for t in 0..n_tok {
            let mut normed = vec![0.0f32; hidden];
            rms_norm(&inp[t * hidden..(t + 1) * hidden], Some(&nw), eps, &mut normed);
            let mut rq = vec![0.0f32; q_dim];
            let mut rk = vec![0.0f32; k_dim];
            matvec_quant(to_ggml(qtype), &wq, q_dim, hidden, &normed, &mut rq).unwrap();
            matvec_quant(to_ggml(qtype), &wk, k_dim, hidden, &normed, &mut rk).unwrap();
            let tol = if qtype == QuantType::F32 { 1e-3 } else { 5e-3 };
            assert!(max_abs_diff(&got_q[t * q_dim..(t + 1) * q_dim], &rq) < tol);
            assert!(max_abs_diff(&got_k[t * k_dim..(t + 1) * k_dim], &rk) < tol);
            if !k_eq_v {
                let mut rv = vec![0.0f32; v_dim];
                matvec_quant(to_ggml(qtype), &wv, v_dim, hidden, &normed, &mut rv).unwrap();
                assert!(max_abs_diff(&got_v[t * v_dim..(t + 1) * v_dim], &rv) < tol);
            }
        }
    }

    // Test qk_v_norm_rope_kv_write for both SWA (ring wrap) and Full (k_eq_v + rope_freqs)
    for (is_swa, k_eq_v, n_q_heads, n_kv_heads, head_dim, start_pos, kv_cap, theta) in [
        (true, false, 4u32, 2u32, 256u32, 14u32, 16u32, 10000.0f32),
        (false, true, 4u32, 1u32, 512u32, 10u32, 32u32, 1_000_000.0f32),
    ] {
        let q_len = (n_tok as u32 * n_q_heads * head_dim) as usize;
        let kv_len = (n_tok as u32 * n_kv_heads * head_dim) as usize;
        let q_init = lcg_vec(31, q_len, 1.0);
        let k_init = lcg_vec(32, kv_len, 1.0);
        let v_init = lcg_vec(33, kv_len, 1.0);
        let qnw = lcg_vec(34, head_dim as usize, 1.2);
        let knw = lcg_vec(35, head_dim as usize, 1.2);

        let half_d = (head_dim / 2) as usize;
        let mut rope_freqs = vec![1.0e38f32; half_d];
        for (i, slot) in rope_freqs.iter_mut().enumerate().take(half_d / 4) {
            *slot = 1.0 + (i as f32) * 0.05;
        }
        rope_freqs[half_d / 4] = f32::INFINITY;

        let q_b = dev.alloc_shared_init(&q_init, None).unwrap();
        let k_b = dev.alloc_shared_init(&k_init, None).unwrap();
        let v_b = dev.alloc_shared_init(&v_init, None).unwrap();
        let qnw_b = dev.alloc_shared_init(&qnw, None).unwrap();
        let knw_b = dev.alloc_shared_init(&knw, None).unwrap();
        let rf_b = dev.alloc_shared_init(&rope_freqs, None).unwrap();

        let cache_elems = (kv_cap * n_kv_heads * head_dim) as usize;
        let k_cache = dev.alloc_shared_zeroed(cache_elems * 2, None).unwrap();
        let v_cache = dev.alloc_shared_zeroed(cache_elems * 2, None).unwrap();

        let params = QkNormRopeParams {
            n_tok: n_tok as u32,
            n_q_heads,
            n_kv_heads,
            head_dim,
            start_pos,
            kv_capacity: kv_cap,
            rope_n_dims: head_dim,
            has_rope_freqs: if !is_swa { 1 } else { 0 },
            rope_theta: theta,
            eps,
            _pad0: 0,
            _pad1: 0,
        };

        let rf_view = rf_b.full_view();
        let cmd = CommandBatch::begin(&dev, None, None).unwrap();
        kernels
            .qk_v_norm_rope_kv_write(
                &cmd,
                is_swa,
                k_eq_v,
                &q_b.full_view(),
                &k_b.full_view(),
                &v_b.full_view(),
                &qnw_b.full_view(),
                &knw_b.full_view(),
                if !is_swa { Some(&rf_view) } else { None },
                &k_cache.full_view(),
                &v_cache.full_view(),
                params,
            )
            .unwrap();
        cmd.commit_and_wait().unwrap();

        let got_q = q_b.read_vec::<f32>(q_len);
        let got_kc: Vec<f32> = k_cache.read_vec::<f16>(cache_elems).into_iter().map(f16::to_f32).collect();
        let got_vc: Vec<f32> = v_cache.read_vec::<f16>(cache_elems).into_iter().map(f16::to_f32).collect();

        let hd = head_dim as usize;
        let rf_opt = if !is_swa { Some(rope_freqs.as_slice()) } else { None };
        for t in 0..n_tok {
            let pos = start_pos as usize + t;
            let slot = if is_swa { pos % kv_cap as usize } else { pos };
            for h in 0..n_q_heads as usize {
                let off = (t * n_q_heads as usize + h) * hd;
                let mut ref_qh = vec![0.0f32; hd];
                rms_norm(&q_init[off..off + hd], Some(&qnw), eps, &mut ref_qh);
                rope_neox_inplace(&mut ref_qh, pos, theta, hd, rf_opt);
                assert!(max_abs_diff(&got_q[off..off + hd], &ref_qh) < 1e-4);
            }
            for h in 0..n_kv_heads as usize {
                let off = (t * n_kv_heads as usize + h) * hd;
                let mut ref_kh = vec![0.0f32; hd];
                rms_norm(&k_init[off..off + hd], Some(&knw), eps, &mut ref_kh);
                rope_neox_inplace(&mut ref_kh, pos, theta, hd, rf_opt);

                let v_src = if k_eq_v { &k_init[off..off + hd] } else { &v_init[off..off + hd] };
                let mut ref_vh = vec![0.0f32; hd];
                rms_norm(v_src, None, eps, &mut ref_vh);

                let c_off = (slot * n_kv_heads as usize + h) * hd;
                assert!(max_abs_diff(&got_kc[c_off..c_off + hd], &ref_kh) < 2e-3);
                assert!(max_abs_diff(&got_vc[c_off..c_off + hd], &ref_vh) < 2e-3);
            }
        }
    }

    // Partial-RoPE regression: rope_n_dims < head_dim (with has_rope_freqs=0) and rope_n_dims=0 (full)
    for (n_q_h, n_kv_h, hd, rope_dims) in [(4u32, 2u32, 256u32, 128u32), (4u32, 1u32, 512u32, 0u32)] {
        let q_len = (n_tok as u32 * n_q_h * hd) as usize;
        let kv_len = (n_tok as u32 * n_kv_h * hd) as usize;
        let q_init = lcg_vec(41 + rope_dims as u64, q_len, 1.0);
        let k_init = lcg_vec(42 + rope_dims as u64, kv_len, 1.0);
        let v_init = lcg_vec(43 + rope_dims as u64, kv_len, 1.0);
        let qnw = lcg_vec(44, hd as usize, 1.2);
        let knw = lcg_vec(45, hd as usize, 1.2);
        let q_b = dev.alloc_shared_init(&q_init, None).unwrap();
        let k_b = dev.alloc_shared_init(&k_init, None).unwrap();
        let v_b = dev.alloc_shared_init(&v_init, None).unwrap();
        let qnw_b = dev.alloc_shared_init(&qnw, None).unwrap();
        let knw_b = dev.alloc_shared_init(&knw, None).unwrap();
        let cap = 32u32;
        let kc = dev.alloc_shared_zeroed((cap * n_kv_h * hd) as usize * 2, None).unwrap();
        let vc = dev.alloc_shared_zeroed((cap * n_kv_h * hd) as usize * 2, None).unwrap();
        let eff_rope = if rope_dims > 0 && rope_dims < hd { rope_dims } else { hd } as usize;

        let cmd = CommandBatch::begin(&dev, None, None).unwrap();
        kernels
            .qk_v_norm_rope_kv_write(
                &cmd,
                true,
                false,
                &q_b.full_view(),
                &k_b.full_view(),
                &v_b.full_view(),
                &qnw_b.full_view(),
                &knw_b.full_view(),
                None,
                &kc.full_view(),
                &vc.full_view(),
                QkNormRopeParams {
                    n_tok: n_tok as u32,
                    n_q_heads: n_q_h,
                    n_kv_heads: n_kv_h,
                    head_dim: hd,
                    start_pos: 5,
                    kv_capacity: cap,
                    rope_n_dims: rope_dims,
                    has_rope_freqs: 0,
                    rope_theta: 10000.0,
                    eps,
                    _pad0: 0,
                    _pad1: 0,
                },
            )
            .unwrap();
        cmd.commit_and_wait().unwrap();

        let got_q = q_b.read_vec::<f32>(q_len);
        let got_kc: Vec<f32> = kc.read_vec::<f16>((cap * n_kv_h * hd) as usize).into_iter().map(f16::to_f32).collect();
        for t in 0..n_tok {
            let pos = 5 + t;
            for h in 0..n_q_h as usize {
                let off = (t * n_q_h as usize + h) * hd as usize;
                let mut ref_q = vec![0.0f32; hd as usize];
                rms_norm(&q_init[off..off + hd as usize], Some(&qnw), eps, &mut ref_q);
                rope_neox_inplace(&mut ref_q, pos, 10000.0, eff_rope, None);
                assert!(max_abs_diff(&got_q[off..off + hd as usize], &ref_q) < 1e-4, "partial rope Q hd={hd} r={rope_dims}");
            }
            for h in 0..n_kv_h as usize {
                let off = (t * n_kv_h as usize + h) * hd as usize;
                let mut ref_k = vec![0.0f32; hd as usize];
                rms_norm(&k_init[off..off + hd as usize], Some(&knw), eps, &mut ref_k);
                rope_neox_inplace(&mut ref_k, pos, 10000.0, eff_rope, None);
                let c_off = (pos % cap as usize * n_kv_h as usize + h) * hd as usize;
                assert!(max_abs_diff(&got_kc[c_off..c_off + hd as usize], &ref_k) < 2e-3, "partial rope K hd={hd} r={rope_dims}");
            }
        }
    }

    // Assistant partial-RoPE regression (head_dim=256, rope_n_dims=128, barrier safety)
    {
        let n_qh = 4u32;
        let hd = 256u32;
        let q_init = lcg_vec(47, (n_qh * hd) as usize, 1.0);
        let qnw = lcg_vec(48, hd as usize, 1.2);
        let q_b = dev.alloc_shared_init(&q_init, None).unwrap();
        let qnw_b = dev.alloc_shared_init(&qnw, None).unwrap();
        let cmd = CommandBatch::begin(&dev, None, None).unwrap();
        kernels
            .assistant_q_norm_rope(
                &cmd,
                true,
                &q_b.full_view(),
                &qnw_b.full_view(),
                None,
                AssistantQNormRopeParams {
                    n_q_heads: n_qh,
                    head_dim: hd,
                    pos: 9,
                    rope_n_dims: 128,
                    has_rope_freqs: 0,
                    rope_theta: 10000.0,
                    eps,
                    _pad: 0,
                },
            )
            .unwrap();
        cmd.commit_and_wait().unwrap();
        let got_q = q_b.read_vec::<f32>((n_qh * hd) as usize);
        for h in 0..n_qh as usize {
            let off = h * hd as usize;
            let mut ref_q = vec![0.0f32; hd as usize];
            rms_norm(&q_init[off..off + hd as usize], Some(&qnw), eps, &mut ref_q);
            rope_neox_inplace(&mut ref_q, 9, 10000.0, 128, None);
            assert!(max_abs_diff(&got_q[off..off + hd as usize], &ref_q) < 1e-4, "assistant partial rope h={h}");
        }
    }
}

#[test]
fn test_attention_decode_split_and_prefill_flash() {
    let (dev, _cache, kernels) = setup();

    // Cases covering: SWA split=1, SWA split=4 with ring wrap, Full 16:2 split=8, verify n_tok=4, prefill n_tok=25
    let cases = [
        (true, 16u32, 8u32, 256u32, 1u32, 12u32, 16u32, 8u32, 1u32, 0u32),
        (true, 16u32, 8u32, 256u32, 1u32, 18u32, 24u32, 8u32, 4u32, 0u32),
        (false, 16u32, 2u32, 512u32, 4u32, 40u32, 64u32, 1024u32, 8u32, 0u32),
        (false, 16u32, 2u32, 512u32, 1u32, 1024u32, 1536u32, 1024u32, 16u32, 0u32),
        (false, 16u32, 2u32, 512u32, 3u32, 20u32, 64u32, 1024u32, 4u32, 15u32), // kv_valid_len (assistant)
        (true, 16u32, 8u32, 256u32, 25u32, 4u32, 64u32, 8u32, 1u32, 0u32),     // prefill FlashAttention MMA 256 SWA
        (true, 16u32, 8u32, 256u32, 45u32, 128u32, 128u32, 32u32, 1u32, 0u32), // prefill FlashAttention MMA 256 SWA wrapped + multi-K tile
        (false, 16u32, 2u32, 512u32, 41u32, 8u32, 96u32, 1024u32, 1u32, 0u32), // prefill FlashAttention MMA 512 Full
    ];

    for (is_swa, n_q, n_kv, hd, n_tok, start_pos, kv_cap, win, n_splits, kv_valid_len) in cases {
        let q_elems = (n_tok * n_q * hd) as usize;
        let kv_elems = (kv_cap * n_kv * hd) as usize;
        let q_f = lcg_vec(51 + start_pos as u64, q_elems, 0.4);
        let k_f = lcg_vec(52 + start_pos as u64, kv_elems, 0.4);
        let v_f = lcg_vec(53 + start_pos as u64, kv_elems, 0.4);
        let k_h: Vec<f16> = k_f.iter().map(|&v| f16::from_f32(v)).collect();
        let v_h: Vec<f16> = v_f.iter().map(|&v| f16::from_f32(v)).collect();
        let k_f16_rt: Vec<f32> = k_h.iter().map(|&v| v.to_f32()).collect();
        let v_f16_rt: Vec<f32> = v_h.iter().map(|&v| v.to_f32()).collect();

        let q_b = dev.alloc_shared_init(&q_f, None).unwrap();
        let kc_b = dev.alloc_shared_init(&k_h, None).unwrap();
        let vc_b = dev.alloc_shared_init(&v_h, None).unwrap();
        let out_b = dev.alloc_shared_zeroed(q_elems * 4, None).unwrap();
        let part_o = dev
            .alloc_shared_zeroed((n_tok * n_q * n_splits.max(1) * hd) as usize * 4, None)
            .unwrap();
        let part_ml = dev
            .alloc_shared_zeroed((n_tok * n_q * n_splits.max(1) * 2) as usize * 4, None)
            .unwrap();

        let params = AttnParams {
            n_tok,
            n_q_heads: n_q,
            n_kv_heads: n_kv,
            head_dim: hd,
            start_pos,
            kv_capacity: kv_cap,
            window_size: win,
            n_splits,
            scale: 1.0,
            kv_valid_len,
            _pad1: 0,
            _pad2: 0,
        };

        let cmd = CommandBatch::begin(&dev, None, None).unwrap();
        kernels
            .attention_forward(
                &cmd,
                is_swa,
                &q_b.full_view(),
                &kc_b.full_view(),
                &vc_b.full_view(),
                &out_b.full_view(),
                &part_o,
                &part_ml,
                params,
            )
            .unwrap();
        cmd.commit_and_wait().unwrap();

        let got = out_b.read_vec::<f32>(q_elems);
        let mut expected = vec![0.0f32; q_elems];
        let gqa = (n_q / n_kv) as usize;

        for t in 0..n_tok as usize {
            let q_pos = start_pos as usize + t;
            let k_end = if kv_valid_len > 0 {
                (q_pos + 1).min(kv_valid_len as usize)
            } else {
                q_pos + 1
            };
            let k_start = if is_swa && q_pos >= win as usize {
                q_pos - win as usize + 1
            } else {
                0
            };
            for h in 0..n_q as usize {
                let kv_h = h / gqa;
                let qh = &q_f[(t * n_q as usize + h) * hd as usize..][..hd as usize];
                let mut scores = Vec::with_capacity(k_end - k_start);
                for pos in k_start..k_end {
                    let slot = if is_swa { pos % kv_cap as usize } else { pos };
                    let kh = &k_f16_rt[(slot * n_kv as usize + kv_h) * hd as usize..][..hd as usize];
                    let dot: f32 = qh.iter().zip(kh.iter()).map(|(a, b)| a * b).sum();
                    scores.push(dot);
                }
                softmax_inplace(&mut scores);
                let out_h = &mut expected[(t * n_q as usize + h) * hd as usize..][..hd as usize];
                for (si, pos) in (k_start..k_end).enumerate() {
                    let slot = if is_swa { pos % kv_cap as usize } else { pos };
                    let vh = &v_f16_rt[(slot * n_kv as usize + kv_h) * hd as usize..][..hd as usize];
                    for d in 0..hd as usize {
                        out_h[d] += scores[si] * vh[d];
                    }
                }
            }
        }
        let err = max_abs_diff(&got, &expected);
        assert!(err < 1e-3, "attn case is_swa={is_swa} n_tok={n_tok} n_splits={n_splits} err={err}");
    }
}

/// CPU reference for prefill attention. Q is scaled and rounded to half first, as the kernels do.
#[allow(clippy::too_many_arguments)]
fn attn_prefill_reference(
    is_swa: bool,
    p: &AttnParams,
    q_f: &[f32],
    k_rt: &[f32],
    v_rt: &[f32],
) -> Vec<f32> {
    let (n_q, n_kv, hd) = (p.n_q_heads as usize, p.n_kv_heads as usize, p.head_dim as usize);
    let gqa = n_q / n_kv;
    let mut expected = vec![0.0f32; p.n_tok as usize * n_q * hd];
    for t in 0..p.n_tok as usize {
        let q_pos = p.start_pos as usize + t;
        let k_end = if p.kv_valid_len > 0 { (q_pos + 1).min(p.kv_valid_len as usize) } else { q_pos + 1 };
        let k_start = if is_swa && q_pos >= p.window_size as usize { q_pos - p.window_size as usize + 1 } else { 0 };
        for h in 0..n_q {
            let kv_h = h / gqa;
            let qh: Vec<f64> = q_f[(t * n_q + h) * hd..][..hd]
                .iter()
                .map(|&v| f16::from_f32(v * p.scale).to_f32() as f64)
                .collect();
            let slot_of = |pos: usize| if is_swa { pos % p.kv_capacity as usize } else { pos };
            let scores: Vec<f64> = (k_start..k_end)
                .map(|pos| {
                    let kh = &k_rt[(slot_of(pos) * n_kv + kv_h) * hd..][..hd];
                    qh.iter().zip(kh).map(|(a, &b)| a * b as f64).sum()
                })
                .collect();
            let m = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let w: Vec<f64> = scores.iter().map(|s| (s - m).exp()).collect();
            let l: f64 = w.iter().sum();
            let out_h = &mut expected[(t * n_q + h) * hd..][..hd];
            let mut acc = vec![0.0f64; hd];
            for (si, pos) in (k_start..k_end).enumerate() {
                let vh = &v_rt[(slot_of(pos) * n_kv + kv_h) * hd..][..hd];
                for d in 0..hd {
                    acc[d] += w[si] * vh[d] as f64;
                }
            }
            for d in 0..hd {
                out_h[d] = if l > 0.0 { (acc[d] / l) as f32 } else { 0.0 };
            }
        }
    }
    expected
}

/// The wide prefill kernels against the CPU reference: ring wrap, a window shorter and
/// longer than a key block, a ragged last threadgroup, kv_valid_len, and a score scale large
/// enough that the running reference moves and the output rescale runs.
#[test]
fn test_attention_prefill_wide() {
    let (dev, _cache, kernels) = setup();
    // (is_swa, n_q, n_kv, hd, n_tok, start_pos, kv_cap, window, kv_valid_len, scale)
    let cases = [
        (true, 16u32, 8u32, 256u32, 75u32, 128u32, 128u32, 32u32, 0u32, 1.0f32),
        (true, 16, 8, 256, 70, 0, 201, 96, 0, 1.0),
        (true, 16, 8, 256, 93, 301, 203, 150, 0, 14.0),
        (true, 16, 8, 256, 150, 3, 264, 40, 0, 14.0),
        (true, 16, 8, 256, 80, 20, 104, 48, 37, 14.0),
        (false, 16, 2, 512, 66, 0, 96, 1024, 0, 1.0),
        (false, 16, 2, 512, 131, 77, 209, 1024, 0, 9.0),
        (false, 16, 2, 512, 70, 20, 96, 1024, 37, 9.0),
    ];
    for (is_swa, n_q, n_kv, hd, n_tok, start_pos, kv_cap, win, kv_valid_len, scale) in cases {
        let q_elems = (n_tok * n_q * hd) as usize;
        let kv_elems = (kv_cap * n_kv * hd) as usize;
        let q_f = lcg_vec(151 + start_pos as u64, q_elems, 0.4);
        let k_h: Vec<f16> = lcg_vec(152 + start_pos as u64, kv_elems, 0.4).iter().map(|&v| f16::from_f32(v)).collect();
        let v_h: Vec<f16> = lcg_vec(153 + start_pos as u64, kv_elems, 0.4).iter().map(|&v| f16::from_f32(v)).collect();
        let k_rt: Vec<f32> = k_h.iter().map(|&v| v.to_f32()).collect();
        let v_rt: Vec<f32> = v_h.iter().map(|&v| v.to_f32()).collect();
        let q_b = dev.alloc_shared_init(&q_f, None).unwrap();
        let kc_b = dev.alloc_shared_init(&k_h, None).unwrap();
        let vc_b = dev.alloc_shared_init(&v_h, None).unwrap();
        let out_b = dev.alloc_shared_zeroed(q_elems * 4, None).unwrap();
        let part_o = dev.alloc_shared_zeroed(q_elems * 4, None).unwrap();
        let part_ml = dev.alloc_shared_zeroed((n_tok * n_q * 2) as usize * 4, None).unwrap();
        let params = AttnParams {
            n_tok,
            n_q_heads: n_q,
            n_kv_heads: n_kv,
            head_dim: hd,
            start_pos,
            kv_capacity: kv_cap,
            window_size: win,
            n_splits: 1,
            scale,
            kv_valid_len,
            _pad1: 0,
            _pad2: 0,
        };
        let cmd = CommandBatch::begin(&dev, None, None).unwrap();
        kernels
            .attention_forward(&cmd, is_swa, &q_b.full_view(), &kc_b.full_view(), &vc_b.full_view(), &out_b.full_view(), &part_o, &part_ml, params)
            .unwrap();
        cmd.commit_and_wait().unwrap();
        let got = out_b.read_vec::<f32>(q_elems);
        let expected = attn_prefill_reference(is_swa, &params, &q_f, &k_rt, &v_rt);
        let err = max_abs_diff(&got, &expected);
        assert!(err < 1e-3, "wide attn swa={is_swa} hd={hd} n_tok={n_tok} start={start_pos} scale={scale} err={err}");
    }
}

/// Prefill attention at the Gemma 4 26B-A4B shapes, one 512-token window deep in a 2048-token
/// prompt (LOOPY_G26_BENCH=1). Prints time and TFLOPS over the keys each row attends to.
#[test]
fn bench_attn_prefill_26b() {
    if std::env::var("LOOPY_G26_BENCH").is_err() {
        eprintln!("set LOOPY_G26_BENCH=1 to run");
        return;
    }
    let (dev, _cache, kernels) = setup();
    let cases = [
        ("swa 16:8 hd256 win1024", true, 16u32, 8u32, 256u32, 1536u32, 1536u32, 1024u32),
        ("full 16:2 hd512", false, 16, 2, 512, 1536, 2304, 1024),
        ("swa first window", true, 16, 8, 256, 0, 1536, 1024),
        ("full first window", false, 16, 2, 512, 0, 2304, 1024),
    ];
    for (name, is_swa, n_q, n_kv, hd, start_pos, kv_cap, win) in cases {
        let n_tok = 512u32;
        let q_elems = (n_tok * n_q * hd) as usize;
        let kv_elems = (kv_cap * n_kv * hd) as usize;
        let q_f = lcg_vec(7, q_elems, 0.4);
        let k_h: Vec<f16> = lcg_vec(8, kv_elems, 0.4).iter().map(|&v| f16::from_f32(v)).collect();
        let v_h: Vec<f16> = lcg_vec(9, kv_elems, 0.4).iter().map(|&v| f16::from_f32(v)).collect();
        let q_b = dev.alloc_shared_init(&q_f, None).unwrap();
        let kc_b = dev.alloc_shared_init(&k_h, None).unwrap();
        let vc_b = dev.alloc_shared_init(&v_h, None).unwrap();
        let part_o = dev.alloc_shared_zeroed(q_elems * 4, None).unwrap();
        let part_ml = dev.alloc_shared_zeroed((n_tok * n_q * 2) as usize * 4, None).unwrap();
        let mut keys = 0u64;
        for t in 0..n_tok {
            let q_pos = start_pos + t;
            let k_start = if is_swa && q_pos >= win { q_pos - win + 1 } else { 0 };
            keys += (q_pos + 1 - k_start) as u64;
        }
        let flops = 4.0 * keys as f64 * n_q as f64 * hd as f64;
        let mut base: Option<Vec<f32>> = None;
        for wide in ["0", "1"] {
            std::env::set_var("LOOPY_ATTN_WIDE", wide);
            let out_b = dev.alloc_shared_zeroed(q_elems * 4, None).unwrap();
            let params = AttnParams {
                n_tok,
                n_q_heads: n_q,
                n_kv_heads: n_kv,
                head_dim: hd,
                start_pos,
                kv_capacity: kv_cap,
                window_size: win,
                n_splits: 1,
                scale: 6.0,
                kv_valid_len: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let mut best = f64::MAX;
            for _ in 0..4 {
                let iters = 5;
                let cmd = CommandBatch::begin(&dev, None, None).unwrap();
                for _ in 0..iters {
                    kernels
                        .attention_forward(&cmd, is_swa, &q_b.full_view(), &kc_b.full_view(), &vc_b.full_view(), &out_b.full_view(), &part_o, &part_ml, params)
                        .unwrap();
                    cmd.memory_barrier_buffers();
                }
                let t0 = std::time::Instant::now();
                cmd.commit_and_wait().unwrap();
                best = best.min(t0.elapsed().as_secs_f64() * 1e3 / iters as f64);
            }
            let got = out_b.read_vec::<f32>(q_elems);
            let diff = base.as_ref().map(|b| max_abs_diff(b, &got)).unwrap_or(0.0);
            if base.is_none() {
                base = Some(got);
            }
            eprintln!("{name:<26} wide={wide} {best:8.3} ms  {:6.2} TFLOPS  diff_vs_narrow {diff:.2e}", flops / best / 1e9);
        }
    }
    std::env::remove_var("LOOPY_ATTN_WIDE");
}

#[test]
fn test_attn_out_and_dense_mlp_fused() {
    let (dev, _cache, kernels) = setup();
    let hidden = 256usize;
    let q_dim = 512usize;
    let ff_size = 384usize;
    let n_tok = 2usize;
    let eps = 1e-6f32;

    let attn_res = lcg_vec(61, n_tok * q_dim, 0.5);
    let inp_l = lcg_vec(62, n_tok * hidden, 0.5);
    let post_attn_norm = lcg_vec(63, hidden, 1.1);
    let ffn_norm = lcg_vec(64, hidden, 1.1);
    let post_ffw_norm_1 = lcg_vec(65, hidden, 1.1);

    let wo_f = lcg_vec(66, hidden * q_dim, 0.2);
    let wg_f = lcg_vec(67, ff_size * hidden, 0.2);
    let wu_f = lcg_vec(68, ff_size * hidden, 0.2);
    let wd_f = lcg_vec(69, hidden * ff_size, 0.2);

    let wo = quantize_matrix(QuantType::Q4_0, &wo_f, hidden, q_dim);
    let wg = quantize_matrix(QuantType::Q4_0, &wg_f, ff_size, hidden);
    let wu = quantize_matrix(QuantType::Q4_0, &wu_f, ff_size, hidden);
    let wd = quantize_matrix(QuantType::Q4_0, &wd_f, hidden, ff_size);

    let attn_res_b = dev.alloc_shared_init(&attn_res, None).unwrap();
    let inp_l_b = dev.alloc_shared_init(&inp_l, None).unwrap();
    let pan_b = dev.alloc_shared_init(&post_attn_norm, None).unwrap();
    let fn_b = dev.alloc_shared_init(&ffn_norm, None).unwrap();
    let pfn1_b = dev.alloc_shared_init(&post_ffw_norm_1, None).unwrap();
    let wo_b = dev.alloc_shared_init(&wo, None).unwrap();
    let wg_b = dev.alloc_shared_init(&wg, None).unwrap();
    let wu_b = dev.alloc_shared_init(&wu, None).unwrap();
    let wd_b = dev.alloc_shared_init(&wd, None).unwrap();

    let tmp_o = dev.alloc_shared_zeroed(n_tok * hidden * 4, None).unwrap();
    let attn_out = dev.alloc_shared_zeroed(n_tok * hidden * 4, None).unwrap();
    let inter = dev.alloc_shared_zeroed(n_tok * ff_size * 4, None).unwrap();
    let tmp_mlp = dev.alloc_shared_zeroed(n_tok * hidden * 4, None).unwrap();
    let h_mlp = dev.alloc_shared_zeroed(n_tok * hidden * 4, None).unwrap();

    let cmd = CommandBatch::begin(&dev, None, None).unwrap();
    kernels
        .attn_out_postnorm_res(
            &cmd,
            QuantType::Q4_0,
            &wo_b.full_view(),
            &attn_res_b.full_view(),
            &tmp_o.full_view(),
            &pan_b.full_view(),
            &inp_l_b.full_view(),
            &attn_out.full_view(),
            hidden as u32,
            q_dim as u32,
            n_tok as u32,
            eps,
        )
        .unwrap();
    kernels
        .dense_mlp_gate_up(
            &cmd,
            QuantType::Q4_0,
            &attn_out.full_view(),
            &fn_b.full_view(),
            &wg_b.full_view(),
            &wu_b.full_view(),
            &inter.full_view(),
            hidden as u32,
            ff_size as u32,
            n_tok as u32,
            eps,
        )
        .unwrap();
    kernels
        .dense_mlp_down_norm(
            &cmd,
            QuantType::Q4_0,
            &wd_b.full_view(),
            &inter.full_view(),
            &tmp_mlp.full_view(),
            &pfn1_b.full_view(),
            &h_mlp.full_view(),
            hidden as u32,
            ff_size as u32,
            n_tok as u32,
            eps,
        )
        .unwrap();
    cmd.commit_and_wait().unwrap();

    let got_ao = attn_out.read_vec::<f32>(n_tok * hidden);
    let got_mlp = h_mlp.read_vec::<f32>(n_tok * hidden);

    for t in 0..n_tok {
        let mut o_proj = vec![0.0f32; hidden];
        matvec_quant(GgmlType::Q4_0, &wo, hidden, q_dim, &attn_res[t * q_dim..(t + 1) * q_dim], &mut o_proj).unwrap();
        let mut ao_ref = vec![0.0f32; hidden];
        rms_norm(&o_proj, Some(&post_attn_norm), eps, &mut ao_ref);
        for i in 0..hidden {
            ao_ref[i] += inp_l[t * hidden + i];
        }
        assert!(max_abs_diff(&got_ao[t * hidden..(t + 1) * hidden], &ao_ref) < 2e-3);

        let mut x_ffn = vec![0.0f32; hidden];
        rms_norm(&ao_ref, Some(&ffn_norm), eps, &mut x_ffn);
        let mut g = vec![0.0f32; ff_size];
        let mut u = vec![0.0f32; ff_size];
        matvec_quant(GgmlType::Q4_0, &wg, ff_size, hidden, &x_ffn, &mut g).unwrap();
        matvec_quant(GgmlType::Q4_0, &wu, ff_size, hidden, &x_ffn, &mut u).unwrap();
        let inter_ref: Vec<f32> = g.iter().zip(u.iter()).map(|(&gv, &uv)| gelu_tanh(gv) * uv).collect();
        let mut down_ref = vec![0.0f32; hidden];
        matvec_quant(GgmlType::Q4_0, &wd, hidden, ff_size, &inter_ref, &mut down_ref).unwrap();
        let mut h_mlp_ref = vec![0.0f32; hidden];
        rms_norm(&down_ref, Some(&post_ffw_norm_1), eps, &mut h_mlp_ref);
        assert!(max_abs_diff(&got_mlp[t * hidden..(t + 1) * hidden], &h_mlp_ref) < 5e-3);
    }
}

#[test]
fn test_moe_router_grouped_and_prefill() {
    let (dev, _cache, kernels) = setup();
    let hidden = 128usize;
    let moe_ff = 64usize;
    let n_experts = 16usize;
    let top_k = 4usize;
    let eps = 1e-6f32;

    let gate_inp_w = lcg_vec(71, n_experts * hidden, 0.4);
    let gate_inp_scale = lcg_vec(72, hidden, 1.0);
    let down_exps_scale = lcg_vec(73, n_experts, 1.0).into_iter().map(|x| x.abs() + 0.1).collect::<Vec<_>>();
    let pre_norm_2 = lcg_vec(74, hidden, 1.1);
    let post_norm_2 = lcg_vec(75, hidden, 1.1);

    let gu_f32 = lcg_vec(76, n_experts * 2 * moe_ff * hidden, 0.25);
    let down_f32 = lcg_vec(77, n_experts * hidden * moe_ff, 0.25);

    let gu_q4 = quantize_matrix(QuantType::Q4_0, &gu_f32, n_experts * 2 * moe_ff, hidden);
    let down_q4 = quantize_matrix(QuantType::Q4_0, &down_f32, n_experts * hidden, moe_ff);

    // Also build separate gate + up tensors for testing separate_gu = true
    let mut gate_sep_f32 = Vec::with_capacity(n_experts * moe_ff * hidden);
    let mut up_sep_f32 = Vec::with_capacity(n_experts * moe_ff * hidden);
    for e in 0..n_experts {
        let base = e * 2 * moe_ff * hidden;
        gate_sep_f32.extend_from_slice(&gu_f32[base..base + moe_ff * hidden]);
        up_sep_f32.extend_from_slice(&gu_f32[base + moe_ff * hidden..base + 2 * moe_ff * hidden]);
    }
    let gate_sep_q4 = quantize_matrix(QuantType::Q4_0, &gate_sep_f32, n_experts * moe_ff, hidden);
    let up_sep_q4 = quantize_matrix(QuantType::Q4_0, &up_sep_f32, n_experts * moe_ff, hidden);

    let giw_b = dev.alloc_shared_init(&gate_inp_w, None).unwrap();
    let gis_b = dev.alloc_shared_init(&gate_inp_scale, None).unwrap();
    let des_b = dev.alloc_shared_init(&down_exps_scale, None).unwrap();
    let pre_b = dev.alloc_shared_init(&pre_norm_2, None).unwrap();
    let post_b = dev.alloc_shared_init(&post_norm_2, None).unwrap();
    let gu_b = dev.alloc_shared_init(&gu_q4, None).unwrap();
    let gs_b = dev.alloc_shared_init(&gate_sep_q4, None).unwrap();
    let us_b = dev.alloc_shared_init(&up_sep_q4, None).unwrap();
    let down_b = dev.alloc_shared_init(&down_q4, None).unwrap();

    // Decode/verify (n_tok = 1 and n_tok = 5, both fused and separate gate/up)
    for (n_tok, sep_gu) in [(1usize, false), (5usize, false), (4usize, true)] {
        let attn_out = lcg_vec(80 + n_tok as u64, n_tok * hidden, 0.8);
        let ao_b = dev.alloc_shared_init(&attn_out, None).unwrap();
        let x_moe_b = dev.alloc_shared_zeroed(n_tok * hidden * 4, None).unwrap();
        let plan_b = dev.alloc_shared_zeroed(std::mem::size_of::<MoePlan>(), None).unwrap();
        let inter_b = dev.alloc_shared_zeroed(n_tok * top_k * moe_ff * 4, None).unwrap();
        let partial_b = dev.alloc_shared_zeroed(n_tok * top_k * hidden * 4, None).unwrap();
        let h_moe_b = dev.alloc_shared_zeroed(n_tok * hidden * 4, None).unwrap();

        let cmd = CommandBatch::begin(&dev, None, None).unwrap();
        kernels
            .rmsnorm_simple(&cmd, &ao_b.full_view(), Some(&pre_b.full_view()), &x_moe_b.full_view(), hidden as u32, n_tok as u32, eps)
            .unwrap();
        kernels
            .moe_router_and_plan(
                &cmd,
                QuantType::F32,
                &ao_b.full_view(),
                &giw_b.full_view(),
                &gis_b.full_view(),
                &des_b.full_view(),
                &plan_b,
                hidden as u32,
                n_experts as u32,
                top_k as u32,
                n_tok as u32,
                moe_ff as u32,
                eps,
            )
            .unwrap();
        let gs_view = gs_b.full_view();
        let gu_view = gu_b.full_view();
        let us_view = us_b.full_view();
        kernels
            .moe_gu_grouped(
                &cmd,
                QuantType::Q4_0,
                sep_gu,
                &x_moe_b.full_view(),
                if sep_gu { &gs_view } else { &gu_view },
                if sep_gu { Some(&us_view) } else { None },
                &plan_b,
                &inter_b,
                hidden as u32,
                moe_ff as u32,
                top_k as u32,
                n_tok as u32,
            )
            .unwrap();
        kernels
            .moe_down_grouped(
                &cmd,
                QuantType::Q4_0,
                &inter_b,
                &down_b.full_view(),
                &plan_b,
                &partial_b,
                hidden as u32,
                moe_ff as u32,
                top_k as u32,
                n_tok as u32,
            )
            .unwrap();
        kernels
            .moe_sum_and_norm(
                &cmd,
                &partial_b,
                &post_b.full_view(),
                &h_moe_b.full_view(),
                hidden as u32,
                top_k as u32,
                n_tok as u32,
                eps,
            )
            .unwrap();
        cmd.commit_and_wait().unwrap();

        let got = h_moe_b.read_vec::<f32>(n_tok * hidden);
        let expected = cpu_moe_ref(
            &attn_out,
            &gate_inp_w,
            &gate_inp_scale,
            &down_exps_scale,
            &pre_norm_2,
            &post_norm_2,
            &gu_q4,
            &down_q4,
            hidden,
            moe_ff,
            n_experts,
            top_k,
            n_tok,
            eps,
        );
        let err = max_abs_diff(&got, &expected);
        assert!(err < 3e-3, "moe decode n_tok={n_tok} sep_gu={sep_gu} err={err}");
    }

    // Grouped MoE prefill (n_tok = 37 and 96 to cover m_cnt 1..8, BM=16, BM=32, BM=64)
    for n_tok in [37usize, 96usize] {
    let attn_out = lcg_vec(99, n_tok * hidden, 0.8);
    let ao_b = dev.alloc_shared_init(&attn_out, None).unwrap();
    let x_moe_b = dev.alloc_shared_zeroed(n_tok * hidden * 4, None).unwrap();
    let topk_e_b = dev.alloc_shared_zeroed(n_tok * top_k * 4, None).unwrap();
    let topk_w_b = dev.alloc_shared_zeroed(n_tok * top_k * 4, None).unwrap();
    let pplan_b = dev.alloc_shared_zeroed(std::mem::size_of::<MoePrefillPlan>(), None).unwrap();
    let inter_b = dev.alloc_shared_zeroed(n_tok * top_k * moe_ff * 4, None).unwrap();
    let partial_b = dev.alloc_shared_zeroed(n_tok * top_k * hidden * 4, None).unwrap();
    let h_moe_b = dev.alloc_shared_zeroed(n_tok * hidden * 4, None).unwrap();

    let cmd = CommandBatch::begin(&dev, None, None).unwrap();
    kernels
        .rmsnorm_simple(&cmd, &ao_b.full_view(), Some(&pre_b.full_view()), &x_moe_b.full_view(), hidden as u32, n_tok as u32, eps)
        .unwrap();
    kernels
        .moe_prefill_forward(
            &cmd,
            QuantType::F32,
            QuantType::Q4_0,
            QuantType::Q4_0,
            false,
            &ao_b.full_view(),
            &x_moe_b.full_view(),
            &giw_b.full_view(),
            &gis_b.full_view(),
            &des_b.full_view(),
            &gu_b.full_view(),
            None,
            &down_b.full_view(),
            &topk_e_b,
            &topk_w_b,
            &pplan_b,
            &inter_b,
            &partial_b,
            hidden as u32,
            moe_ff as u32,
            n_experts as u32,
            top_k as u32,
            n_tok as u32,
            eps,
        )
        .unwrap();
    kernels
        .moe_sum_and_norm(
            &cmd,
            &partial_b,
            &post_b.full_view(),
            &h_moe_b.full_view(),
            hidden as u32,
            top_k as u32,
            n_tok as u32,
            eps,
        )
        .unwrap();
    cmd.commit_and_wait().unwrap();

    let got = h_moe_b.read_vec::<f32>(n_tok * hidden);
    let expected = cpu_moe_ref(
        &attn_out,
        &gate_inp_w,
        &gate_inp_scale,
        &down_exps_scale,
        &pre_norm_2,
        &post_norm_2,
        &gu_q4,
        &down_q4,
        hidden,
        moe_ff,
        n_experts,
        top_k,
        n_tok,
        eps,
    );
    let err = max_abs_diff(&got, &expected);
    assert!(err < 5e-3, "moe prefill n_tok={n_tok} err={err}");
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_moe_ref(
    attn_out: &[f32],
    gate_inp_w: &[f32],
    gate_inp_scale: &[f32],
    down_exps_scale: &[f32],
    pre_norm_2: &[f32],
    post_norm_2: &[f32],
    gu_q4: &[u8],
    down_q4: &[u8],
    hidden: usize,
    moe_ff: usize,
    n_experts: usize,
    top_k: usize,
    n_tok: usize,
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; n_tok * hidden];
    let gu_rb = QuantType::Q4_0.row_bytes(hidden);
    let down_rb = QuantType::Q4_0.row_bytes(moe_ff);
    let inv_sqrt_d = 1.0 / (hidden as f32).sqrt();

    for t in 0..n_tok {
        let ao = &attn_out[t * hidden..(t + 1) * hidden];
        let mut tmp = vec![0.0f32; hidden];
        rms_norm(ao, None, eps, &mut tmp);
        for i in 0..hidden {
            tmp[i] *= inv_sqrt_d * gate_inp_scale[i];
        }
        let mut logits = vec![0.0f32; n_experts];
        for e in 0..n_experts {
            logits[e] = gate_inp_w[e * hidden..(e + 1) * hidden]
                .iter()
                .zip(tmp.iter())
                .map(|(a, b)| a * b)
                .sum();
        }
        softmax_inplace(&mut logits);
        let mut ranked: Vec<(usize, f32)> = logits.into_iter().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let sum_top: f32 = ranked[..top_k].iter().map(|&(_, p)| p).sum();
        let denom = sum_top.max(f32::from_bits(0x3880_0000)); // 2^-14 = 6.103515625e-5

        let mut x_moe = vec![0.0f32; hidden];
        rms_norm(ao, Some(pre_norm_2), eps, &mut x_moe);
        let mut acc = vec![0.0f32; hidden];
        for &(e, p) in &ranked[..top_k] {
            let w = (p / denom) * down_exps_scale[e];
            let exp_gu = &gu_q4[e * 2 * moe_ff * gu_rb..(e + 1) * 2 * moe_ff * gu_rb];
            let mut g = vec![0.0f32; moe_ff];
            let mut u = vec![0.0f32; moe_ff];
            matvec_quant(GgmlType::Q4_0, &exp_gu[..moe_ff * gu_rb], moe_ff, hidden, &x_moe, &mut g).unwrap();
            matvec_quant(GgmlType::Q4_0, &exp_gu[moe_ff * gu_rb..], moe_ff, hidden, &x_moe, &mut u).unwrap();
            let inter: Vec<f32> = g.iter().zip(u.iter()).map(|(&gv, &uv)| gelu_tanh(gv) * uv).collect();
            let exp_d = &down_q4[e * hidden * down_rb..(e + 1) * hidden * down_rb];
            let mut d_out = vec![0.0f32; hidden];
            matvec_quant(GgmlType::Q4_0, exp_d, hidden, moe_ff, &inter, &mut d_out).unwrap();
            for i in 0..hidden {
                acc[i] += w * d_out[i];
            }
        }
        rms_norm(&acc, Some(post_norm_2), eps, &mut out[t * hidden..(t + 1) * hidden]);
    }
    out
}

#[test]
fn test_lm_head_and_gpu_argmax() {
    let (dev, _cache, kernels) = setup();
    let vocab = 2113usize; // odd size to test tail handling
    let hidden = 512usize;
    let softcap = 30.0f32;

    let w_f32 = lcg_vec(121, vocab * hidden, 0.3);
    for qtype in [QuantType::Q6K, QuantType::Q8_0, QuantType::Q4_0] {
        let w_q = quantize_matrix(qtype, &w_f32, vocab, hidden);
        let w_b = dev.alloc_shared_init(&w_q, None).unwrap();

        for (n_tok, use_softcap) in [(1usize, true), (4usize, true), (3usize, false)] {
            let h_f32 = lcg_vec(122 + n_tok as u64, n_tok * hidden, 1.0);
            let h_b = dev.alloc_shared_init(&h_f32, None).unwrap();
            let logits_b = dev.alloc_shared_zeroed(n_tok * vocab * 4, None).unwrap();

            let n_groups = (vocab as u32).div_ceil(LM_ARGMAX_ROWS_PER_TG) as usize;
            let p_vals = dev.alloc_shared_zeroed(n_tok * n_groups * 4, None).unwrap();
            let p_idxs = dev.alloc_shared_zeroed(n_tok * n_groups * 4, None).unwrap();
            let out_toks = dev.alloc_shared_zeroed(n_tok * 4, None).unwrap();
            let out_toks2 = dev.alloc_shared_zeroed(n_tok * 4, None).unwrap();
            let lp_vals = dev.alloc_shared_zeroed(n_tok * vocab.div_ceil(1024) * 4, None).unwrap();
            let lp_idxs = dev.alloc_shared_zeroed(n_tok * vocab.div_ceil(1024) * 4, None).unwrap();

            let cmd = CommandBatch::begin(&dev, None, None).unwrap();
            kernels
                .lm_head_logits(
                    &cmd,
                    qtype,
                    use_softcap,
                    &w_b.full_view(),
                    &h_b.full_view(),
                    &logits_b,
                    vocab as u32,
                    hidden as u32,
                    n_tok as u32,
                    softcap,
                )
                .unwrap();
            kernels
                .lm_head_argmax(
                    &cmd,
                    qtype,
                    &w_b.full_view(),
                    &h_b.full_view(),
                    &p_vals,
                    &p_idxs,
                    &out_toks,
                    vocab as u32,
                    hidden as u32,
                    n_tok as u32,
                )
                .unwrap();
            kernels
                .logits_argmax(
                    &cmd,
                    &logits_b,
                    &lp_vals,
                    &lp_idxs,
                    &out_toks2,
                    vocab as u32,
                    n_tok as u32,
                )
                .unwrap();
            cmd.commit_and_wait().unwrap();

            let got_logits = logits_b.read_vec::<f32>(n_tok * vocab);
            let got_toks = out_toks.read_vec::<u32>(n_tok);
            let got_toks2 = out_toks2.read_vec::<u32>(n_tok);

            for t in 0..n_tok {
                let mut raw = vec![0.0f32; vocab];
                matvec_quant(to_ggml(qtype), &w_q, vocab, hidden, &h_f32[t * hidden..(t + 1) * hidden], &mut raw).unwrap();
                let mut ref_logits = raw.clone();
                if use_softcap {
                    for v in &mut ref_logits {
                        *v = softcap * (*v / softcap).tanh();
                    }
                }
                let err = max_abs_diff(&got_logits[t * vocab..(t + 1) * vocab], &ref_logits);
                assert!(err < 3e-3, "{qtype:?} lm_head n_tok={n_tok} err={err}");

                let cpu_argmax = raw
                    .iter()
                    .enumerate()
                    .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
                    .unwrap()
                    .0 as u32;
                assert_eq!(got_toks[t], cpu_argmax, "fused argmax mismatch");
                assert_eq!(got_toks2[t], cpu_argmax, "logits argmax mismatch");
            }
        }
    }
}

#[test]
fn test_assistant_kernels() {
    let (dev, _cache, kernels) = setup();
    let d_main = 256usize;
    let d_draft = 64usize;
    let vocab = 32usize;
    let tok_id = 11u32;
    let embed_scale = (d_main as f32).sqrt();

    let emb_f32 = lcg_vec(201, vocab * d_main, 0.5);
    let emb_q6 = quantize_matrix(QuantType::Q6K, &emb_f32, vocab, d_main);
    let h_nextn = lcg_vec(202, d_main, 1.0);

    let emb_b = dev.alloc_shared_init(&emb_q6, None).unwrap();
    let hn_b = dev.alloc_shared_init(&h_nextn, None).unwrap();
    let xh_b = dev.alloc_shared_zeroed(2 * d_main * 4, None).unwrap();

    // Test assistant_q_norm_rope + rmsnorm_add_res_scale + copy_f32_slice
    let n_q = 4u32;
    let hd = 64u32;
    let q_init = lcg_vec(203, (n_q * hd) as usize, 1.0);
    let qnw = lcg_vec(204, hd as usize, 1.2);
    let mut rf = vec![1.0e38f32; (hd / 2) as usize];
    for (i, slot) in rf.iter_mut().enumerate().take(8) {
        *slot = 1.0 + i as f32 * 0.1;
    }
    let q_b = dev.alloc_shared_init(&q_init, None).unwrap();
    let qnw_b = dev.alloc_shared_init(&qnw, None).unwrap();
    let rf_b = dev.alloc_shared_init(&rf, None).unwrap();

    let x = lcg_vec(205, d_draft, 0.8);
    let nw = lcg_vec(206, d_draft, 1.1);
    let res = lcg_vec(207, d_draft, 0.8);
    let layer_scale = 0.5f32;
    let x_b = dev.alloc_shared_init(&x, None).unwrap();
    let nw_b = dev.alloc_shared_init(&nw, None).unwrap();
    let res_b = dev.alloc_shared_init(&res, None).unwrap();
    let out_b = dev.alloc_shared_zeroed(d_draft * 4, None).unwrap();
    let copy_dst = dev.alloc_shared_zeroed(d_draft * 4, None).unwrap();

    let cmd = CommandBatch::begin(&dev, None, None).unwrap();
    kernels
        .assistant_build_xh(
            &cmd,
            QuantType::Q6K,
            &emb_b.full_view(),
            &hn_b.full_view(),
            &xh_b.full_view(),
            d_main as u32,
            d_draft as u32,
            tok_id,
            embed_scale,
        )
        .unwrap();
    kernels
        .assistant_q_norm_rope(
            &cmd,
            false,
            &q_b.full_view(),
            &qnw_b.full_view(),
            Some(&rf_b.full_view()),
            AssistantQNormRopeParams {
                n_q_heads: n_q,
                head_dim: hd,
                pos: 7,
                rope_n_dims: hd,
                has_rope_freqs: 1,
                rope_theta: 1_000_000.0,
                eps: 1e-6,
                _pad: 0,
            },
        )
        .unwrap();
    kernels
        .rmsnorm_add_res_scale(
            &cmd,
            &x_b.full_view(),
            &nw_b.full_view(),
            &res_b.full_view(),
            &out_b.full_view(),
            d_draft as u32,
            1,
            1e-6,
            layer_scale,
        )
        .unwrap();
    kernels
        .copy_f32_slice(
            &cmd,
            &out_b.full_view(),
            &copy_dst.full_view(),
            16,
            0,
            32,
        )
        .unwrap();
    cmd.commit_and_wait().unwrap();

    let got_xh = xh_b.read_vec::<f32>(2 * d_main);
    let rb = QuantType::Q6K.row_bytes(d_main);
    let mut ref_emb = vec![0.0f32; d_main];
    dequantize_row(GgmlType::Q6_K, &emb_q6[tok_id as usize * rb..(tok_id as usize + 1) * rb], &mut ref_emb).unwrap();
    for v in &mut ref_emb {
        *v *= embed_scale;
    }
    assert!(max_abs_diff(&got_xh[..d_main], &ref_emb) < 1e-4);
    assert!(max_abs_diff(&got_xh[d_main..], &h_nextn) < 1e-6);

    let got_q = q_b.read_vec::<f32>((n_q * hd) as usize);
    for h in 0..n_q as usize {
        let off = h * hd as usize;
        let mut rqh = vec![0.0f32; hd as usize];
        rms_norm(&q_init[off..off + hd as usize], Some(&qnw), 1e-6, &mut rqh);
        rope_neox_inplace(&mut rqh, 7, 1_000_000.0, hd as usize, Some(&rf));
        assert!(max_abs_diff(&got_q[off..off + hd as usize], &rqh) < 1e-4);
    }

    let got_out = out_b.read_vec::<f32>(d_draft);
    let mut ref_n = vec![0.0f32; d_draft];
    rms_norm(&x, Some(&nw), 1e-6, &mut ref_n);
    let ref_out: Vec<f32> = ref_n.iter().zip(res.iter()).map(|(a, b)| (a + b) * layer_scale).collect();
    assert!(max_abs_diff(&got_out, &ref_out) < 1e-4);
    let got_copy = copy_dst.read_vec::<f32>(32);
    assert!(max_abs_diff(&got_copy, &ref_out[16..48]) < 1e-6);

    // Also test zero-CPU-sync assistant_build_xh_from_buf + lm_head_argmax_view + profiled CommandBatch
    let lm_vocab = 64usize;
    let lm_w_f = lcg_vec(210, lm_vocab * d_draft, 0.2);
    let lm_w_q8 = quantize_matrix(QuantType::Q8_0, &lm_w_f, lm_vocab, d_draft);
    let lm_w_b = dev.alloc_shared_init(&lm_w_q8, None).unwrap();
    let cur_f = lcg_vec(211, d_draft, 0.5);
    let cur_b = dev.alloc_shared_init(&cur_f, None).unwrap();
    let draft_toks = dev.alloc_shared_zeroed(16, None).unwrap();
    let p_vals = dev.alloc_shared_zeroed((lm_vocab as u32).div_ceil(LM_ARGMAX_ROWS_PER_TG) as usize * 4, None).unwrap();
    let p_idxs = dev.alloc_shared_zeroed((lm_vocab as u32).div_ceil(LM_ARGMAX_ROWS_PER_TG) as usize * 4, None).unwrap();
    let xh2_b = dev.alloc_shared_zeroed(2 * d_main * 4, None).unwrap();

    let mut cmd = CommandBatch::begin_profiled(&dev, None, Some("mtp_profile")).unwrap();
    kernels
        .lm_head_argmax_view(
            &cmd,
            QuantType::Q8_0,
            &lm_w_b.full_view(),
            &cur_b.full_view(),
            &p_vals,
            &p_idxs,
            &draft_toks.view(4, 4),
            lm_vocab as u32,
            d_draft as u32,
            1,
        )
        .unwrap();
    cmd.end_stage("draft_lm_head").unwrap();
    kernels
        .assistant_build_xh_from_buf(
            &cmd,
            QuantType::Q6K,
            &emb_b.full_view(),
            &hn_b.full_view(),
            &draft_toks.full_view(),
            1,
            &xh2_b.full_view(),
            d_main as u32,
            d_draft as u32,
            embed_scale,
        )
        .unwrap();
    cmd.end_stage("build_xh_from_buf").unwrap();
    let (_timing, prof) = cmd.commit_and_wait().unwrap();
    assert_eq!(prof.stages["draft_lm_head"].calls, 1);
    assert_eq!(prof.stages["build_xh_from_buf"].calls, 1);

    let mut lm_logits = vec![0.0f32; lm_vocab];
    matvec_quant(GgmlType::Q8_0, &lm_w_q8, lm_vocab, d_draft, &cur_f, &mut lm_logits).unwrap();
    let expected_tok = lm_logits
        .iter()
        .enumerate()
        .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
        .unwrap()
        .0 as u32;
    let got_drafts = draft_toks.read_vec::<u32>(4);
    assert_eq!(got_drafts[1], expected_tok);

    let mut ref_emb2 = vec![0.0f32; d_main];
    dequantize_row(
        GgmlType::Q6_K,
        &emb_q6[expected_tok as usize * rb..(expected_tok as usize + 1) * rb],
        &mut ref_emb2,
    )
    .unwrap();
    for v in &mut ref_emb2 {
        *v *= embed_scale;
    }
    let got_xh2 = xh2_b.read_vec::<f32>(2 * d_main);
    assert!(max_abs_diff(&got_xh2[..d_main], &ref_emb2) < 1e-4);
    assert!(max_abs_diff(&got_xh2[d_main..], &h_nextn) < 1e-6);
}

#[test]
fn test_odd_rows_barrier_safety_and_chunked_mmap() {
    let (dev, cache, kernels) = setup();

    // 1. Multi-chunk MmapWeightBacking simulating file > maxBufferLength
    let mut mmap_mut = memmap2::MmapOptions::new().len(96 * 1024).map_anon().unwrap();
    let p0: Vec<f32> = (0..256).map(|i| i as f32).collect();
    let p1: Vec<f32> = (0..256).map(|i| (i as f32) + 1000.0).collect();
    let b0: &[u8] = unsafe { std::slice::from_raw_parts(p0.as_ptr().cast::<u8>(), p0.len() * 4) };
    let b1: &[u8] = unsafe { std::slice::from_raw_parts(p1.as_ptr().cast::<u8>(), p1.len() * 4) };
    let off0 = 1024usize;
    let off1 = 49152 + 64; // in second 32 KiB chunk
    mmap_mut[off0..off0 + b0.len()].copy_from_slice(b0);
    mmap_mut[off1..off1 + b1.len()].copy_from_slice(b1);
    let ro = Arc::new(mmap_mut.make_read_only().unwrap());
    // SAFETY: the retained owner holds this page-aligned read-only mapping.
    let mut backing = unsafe {
        MmapWeightBacking::new_with_max_buf(
            dev.clone(),
            ro.as_ptr(),
            ro.len(),
            32 * 1024,
            Arc::clone(&ro) as Arc<dyn std::any::Any + Send + Sync>,
            Some("chunked"),
        )
    }
    .unwrap();
    let v0 = backing.view_range(off0, b0.len()).unwrap();
    let v1 = backing.view_range(off1, b1.len()).unwrap();
    assert!(backing.buffers().len() >= 2);
    let out = dev.alloc_shared_zeroed(1024, None).unwrap();
    let cmd = CommandBatch::begin(&dev, None, None).unwrap();
    kernels.quant_dequant_rows(&cmd, QuantType::F32, &v1, &out, 1, 256).unwrap();
    cmd.commit_and_wait().unwrap();
    assert!(max_abs_diff(&out.read_vec::<f32>(256), &p1) < 1e-6);
    let _ = v0;

    // 2. Odd row counts for rmsnorm_qkv (257 % 4 == 1), dense_mlp_gate_up (ff=131), moe_gu/down (moe_ff=65), fp16_acc=true
    let kernels_fp16 = LoopyKernels::new(cache, true);
    let hidden = 128usize;
    let q_dim = 129usize;
    let k_dim = 64usize;
    let v_dim = 64usize; // total_rows = 257 -> sgid 1 on last TG has has_r0=false!
    let ff_size = 131usize; // odd -> sgid 1 on last TG has has_r=false!
    let eps = 1e-6f32;

    let inp = lcg_vec(301, hidden, 0.7);
    let nw = lcg_vec(302, hidden, 1.1);
    let wq = lcg_vec(303, q_dim * hidden, 0.25);
    let wk = lcg_vec(304, k_dim * hidden, 0.25);
    let wv = lcg_vec(305, v_dim * hidden, 0.25);
    let wg = lcg_vec(306, ff_size * hidden, 0.25);
    let wu = lcg_vec(307, ff_size * hidden, 0.25);

    let inp_b = dev.alloc_shared_init(&inp, None).unwrap();
    let nw_b = dev.alloc_shared_init(&nw, None).unwrap();
    let norm_b = dev.alloc_shared_zeroed(hidden * 4, None).unwrap();
    let wq_b = dev.alloc_shared_init(&wq, None).unwrap();
    let wk_b = dev.alloc_shared_init(&wk, None).unwrap();
    let wv_b = dev.alloc_shared_init(&wv, None).unwrap();
    let wg_b = dev.alloc_shared_init(&wg, None).unwrap();
    let wu_b = dev.alloc_shared_init(&wu, None).unwrap();
    let q_o = dev.alloc_shared_zeroed(q_dim * 4, None).unwrap();
    let k_o = dev.alloc_shared_zeroed(k_dim * 4, None).unwrap();
    let v_o = dev.alloc_shared_zeroed(v_dim * 4, None).unwrap();
    let q_o2 = dev.alloc_shared_zeroed(q_dim * 4, None).unwrap();
    let k_o2 = dev.alloc_shared_zeroed(k_dim * 4, None).unwrap();
    let v_o2 = dev.alloc_shared_zeroed(v_dim * 4, None).unwrap();
    let inter_o = dev.alloc_shared_zeroed(ff_size * 4, None).unwrap();
    let inter_o2 = dev.alloc_shared_zeroed(ff_size * 4, None).unwrap();

    let wv_v = wv_b.full_view();
    let cmd = CommandBatch::begin(&dev, None, None).unwrap();
    kernels_fp16
        .rmsnorm_qkv(
            &cmd,
            QuantType::F32,
            false,
            &inp_b.full_view(),
            &nw_b.full_view(),
            &wq_b.full_view(),
            &wk_b.full_view(),
            Some(&wv_v),
            &q_o.full_view(),
            &k_o.full_view(),
            &v_o.full_view(),
            hidden as u32,
            q_dim as u32,
            k_dim as u32,
            v_dim as u32,
            1,
            eps,
        )
        .unwrap();
    kernels_fp16
        .rmsnorm_simple(&cmd, &inp_b.full_view(), Some(&nw_b.full_view()), &norm_b.full_view(), hidden as u32, 1, eps)
        .unwrap();
    kernels_fp16
        .qkv_proj_from_norm(
            &cmd,
            QuantType::F32,
            false,
            &norm_b.full_view(),
            &wq_b.full_view(),
            &wk_b.full_view(),
            Some(&wv_v),
            &q_o2.full_view(),
            &k_o2.full_view(),
            &v_o2.full_view(),
            hidden as u32,
            q_dim as u32,
            k_dim as u32,
            v_dim as u32,
            1,
            eps,
        )
        .unwrap();
    kernels_fp16
        .dense_mlp_gate_up(
            &cmd,
            QuantType::F32,
            &inp_b.full_view(),
            &nw_b.full_view(),
            &wg_b.full_view(),
            &wu_b.full_view(),
            &inter_o.full_view(),
            hidden as u32,
            ff_size as u32,
            1,
            eps,
        )
        .unwrap();
    kernels_fp16
        .dense_mlp_gate_up_from_norm(
            &cmd,
            QuantType::F32,
            &norm_b.full_view(),
            &wg_b.full_view(),
            &wu_b.full_view(),
            &inter_o2.full_view(),
            hidden as u32,
            ff_size as u32,
            1,
        )
        .unwrap();
    cmd.commit_and_wait().unwrap();

    let mut normed = vec![0.0f32; hidden];
    rms_norm(&inp, Some(&nw), eps, &mut normed);
    let mut rq = vec![0.0f32; q_dim];
    let mut rk = vec![0.0f32; k_dim];
    let mut rv = vec![0.0f32; v_dim];
    for r in 0..q_dim { rq[r] = wq[r * hidden..(r + 1) * hidden].iter().zip(normed.iter()).map(|(a, b)| a * b).sum(); }
    for r in 0..k_dim { rk[r] = wk[r * hidden..(r + 1) * hidden].iter().zip(normed.iter()).map(|(a, b)| a * b).sum(); }
    for r in 0..v_dim { rv[r] = wv[r * hidden..(r + 1) * hidden].iter().zip(normed.iter()).map(|(a, b)| a * b).sum(); }
    assert!(max_abs_diff(&q_o.read_vec::<f32>(q_dim), &rq) < 1e-4);
    assert!(max_abs_diff(&q_o2.read_vec::<f32>(q_dim), &rq) < 1e-4);
    assert!(max_abs_diff(&k_o.read_vec::<f32>(k_dim), &rk) < 1e-4);
    assert!(max_abs_diff(&v_o.read_vec::<f32>(v_dim), &rv) < 1e-4);
    assert!(max_abs_diff(&v_o2.read_vec::<f32>(v_dim), &rv) < 1e-4);

    let mut rinter = vec![0.0f32; ff_size];
    for r in 0..ff_size {
        let g: f32 = wg[r * hidden..(r + 1) * hidden].iter().zip(normed.iter()).map(|(a, b)| a * b).sum();
        let u: f32 = wu[r * hidden..(r + 1) * hidden].iter().zip(normed.iter()).map(|(a, b)| a * b).sum();
        rinter[r] = gelu_tanh(g) * u;
    }
    assert!(max_abs_diff(&inter_o.read_vec::<f32>(ff_size), &rinter) < 1e-4);
    assert!(max_abs_diff(&inter_o2.read_vec::<f32>(ff_size), &rinter) < 1e-4);

    // 3. Validate n_tok > 8 guard returns Err cleanly instead of overflowing
    let cmd_err = CommandBatch::begin(&dev, None, None).unwrap();
    let err = kernels_fp16.lm_head_argmax(
        &cmd_err,
        QuantType::F32,
        &wq_b.full_view(),
        &inp_b.full_view(),
        &q_o,
        &k_o,
        &v_o,
        q_dim as u32,
        hidden as u32,
        9,
    );
    assert!(err.is_err());
    let _ = cmd_err.commit_and_wait();
}

#[test]
fn test_ntok_verify_and_large_moe_optimizations() {
    let (dev, _cache, kernels) = setup();

    // 1. linear_forward across n_tok = 2, 3, 4, 8 and Q4_0 / Q8_0 / Q6K / F32 (including odd rows & F32 tail cols)
    for (qtype, n_rows, n_cols, tol) in [
        (QuantType::Q4_0, 131usize, 256usize, 4e-3f32),
        (QuantType::Q8_0, 131, 256, 1e-3),
        (QuantType::Q6K, 131, 256, 2e-3),
        (QuantType::F32, 131, 99, 1e-4),
    ] {
        let w_f32 = lcg_vec(501, n_rows * n_cols, 0.35);
        let w_raw = quantize_matrix(qtype, &w_f32, n_rows, n_cols);
        let w_b = dev.alloc_shared_init(&w_raw, None).unwrap();
        for n_tok in [2usize, 3, 4, 8] {
            let x = lcg_vec(510 + n_tok as u64, n_tok * n_cols, 0.7);
            let x_b = dev.alloc_shared_init(&x, None).unwrap();
            let y_b = dev.alloc_shared_zeroed(n_tok * n_rows * 4, None).unwrap();

            let cmd = CommandBatch::begin(&dev, None, None).unwrap();
            kernels
                .linear_forward(
                    &cmd,
                    qtype,
                    &w_b.full_view(),
                    &x_b.full_view(),
                    &y_b.full_view(),
                    n_rows as u32,
                    n_cols as u32,
                    n_tok as u32,
                )
                .unwrap();
            cmd.commit_and_wait().unwrap();

            let got = y_b.read_vec::<f32>(n_tok * n_rows);
            let mut expected = vec![0.0f32; n_tok * n_rows];
            for t in 0..n_tok {
                matvec_quant(
                    to_ggml(qtype),
                    &w_raw,
                    n_rows,
                    n_cols,
                    &x[t * n_cols..(t + 1) * n_cols],
                    &mut expected[t * n_rows..(t + 1) * n_rows],
                )
                .unwrap();
            }
            let err = max_abs_diff(&got, &expected);
            assert!(err < tol, "linear_forward {qtype:?} n_tok={n_tok} n_cols={n_cols} err={err}");
        }
    }

    // 2. qkv_proj_from_norm and dense_mlp_gate_up_from_norm across n_tok = 2, 3, 4, 8
    {
        let hidden = 256usize;
        let q_dim = 129usize;
        let k_dim = 64usize;
        let v_dim = 64usize;
        let ff_size = 131usize;
        for (qtype, k_eq_v, tol) in [(QuantType::Q4_0, false, 4e-3f32), (QuantType::Q8_0, true, 1e-3)] {
            let wq_raw = quantize_matrix(qtype, &lcg_vec(601, q_dim * hidden, 0.3), q_dim, hidden);
            let wk_raw = quantize_matrix(qtype, &lcg_vec(602, k_dim * hidden, 0.3), k_dim, hidden);
            let wv_raw = quantize_matrix(qtype, &lcg_vec(603, v_dim * hidden, 0.3), v_dim, hidden);
            let wg_raw = quantize_matrix(qtype, &lcg_vec(604, ff_size * hidden, 0.3), ff_size, hidden);
            let wu_raw = quantize_matrix(qtype, &lcg_vec(605, ff_size * hidden, 0.3), ff_size, hidden);

            let wq_b = dev.alloc_shared_init(&wq_raw, None).unwrap();
            let wk_b = dev.alloc_shared_init(&wk_raw, None).unwrap();
            let wv_b = dev.alloc_shared_init(&wv_raw, None).unwrap();
            let wg_b = dev.alloc_shared_init(&wg_raw, None).unwrap();
            let wu_b = dev.alloc_shared_init(&wu_raw, None).unwrap();
            let wv_view = wv_b.full_view();

            for n_tok in [2usize, 3, 4, 8] {
                let x = lcg_vec(610 + n_tok as u64, n_tok * hidden, 0.6);
                let x_b = dev.alloc_shared_init(&x, None).unwrap();
                let q_o = dev.alloc_shared_zeroed(n_tok * q_dim * 4, None).unwrap();
                let k_o = dev.alloc_shared_zeroed(n_tok * k_dim * 4, None).unwrap();
                let v_o = dev.alloc_shared_zeroed(n_tok * v_dim * 4, None).unwrap();
                let mlp_o = dev.alloc_shared_zeroed(n_tok * ff_size * 4, None).unwrap();

                let cmd = CommandBatch::begin(&dev, None, None).unwrap();
                kernels
                    .qkv_proj_from_norm(
                        &cmd,
                        qtype,
                        k_eq_v,
                        &x_b.full_view(),
                        &wq_b.full_view(),
                        &wk_b.full_view(),
                        if k_eq_v { None } else { Some(&wv_view) },
                        &q_o.full_view(),
                        &k_o.full_view(),
                        &v_o.full_view(),
                        hidden as u32,
                        q_dim as u32,
                        k_dim as u32,
                        v_dim as u32,
                        n_tok as u32,
                        1e-6,
                    )
                    .unwrap();
                kernels
                    .dense_mlp_gate_up_from_norm(
                        &cmd,
                        qtype,
                        &x_b.full_view(),
                        &wg_b.full_view(),
                        &wu_b.full_view(),
                        &mlp_o.full_view(),
                        hidden as u32,
                        ff_size as u32,
                        n_tok as u32,
                    )
                    .unwrap();
                cmd.commit_and_wait().unwrap();

                for t in 0..n_tok {
                    let xt = &x[t * hidden..(t + 1) * hidden];
                    let mut rq = vec![0.0f32; q_dim];
                    let mut rk = vec![0.0f32; k_dim];
                    matvec_quant(to_ggml(qtype), &wq_raw, q_dim, hidden, xt, &mut rq).unwrap();
                    matvec_quant(to_ggml(qtype), &wk_raw, k_dim, hidden, xt, &mut rk).unwrap();
                    let gq = &q_o.read_vec::<f32>(n_tok * q_dim)[t * q_dim..(t + 1) * q_dim];
                    let gk = &k_o.read_vec::<f32>(n_tok * k_dim)[t * k_dim..(t + 1) * k_dim];
                    assert!(max_abs_diff(gq, &rq) < tol);
                    assert!(max_abs_diff(gk, &rk) < tol);
                    if !k_eq_v {
                        let mut rv = vec![0.0f32; v_dim];
                        matvec_quant(to_ggml(qtype), &wv_raw, v_dim, hidden, xt, &mut rv).unwrap();
                        let gv = &v_o.read_vec::<f32>(n_tok * v_dim)[t * v_dim..(t + 1) * v_dim];
                        assert!(max_abs_diff(gv, &rv) < tol);
                    }
                    let mut rg = vec![0.0f32; ff_size];
                    let mut ru = vec![0.0f32; ff_size];
                    matvec_quant(to_ggml(qtype), &wg_raw, ff_size, hidden, xt, &mut rg).unwrap();
                    matvec_quant(to_ggml(qtype), &wu_raw, ff_size, hidden, xt, &mut ru).unwrap();
                    let rmlp: Vec<f32> = rg.iter().zip(ru.iter()).map(|(&g, &u)| gelu_tanh(g) * u).collect();
                    let gmlp = &mlp_o.read_vec::<f32>(n_tok * ff_size)[t * ff_size..(t + 1) * ff_size];
                    let gmlp_err = max_abs_diff(gmlp, &rmlp);
                    assert!(gmlp_err < tol, "gmlp {qtype:?} n_tok={n_tok} t={t} err={gmlp_err}");
                }
            }
        }
    }

    // 3. lm_head_logits + lm_head_argmax across Q6K / Q8_0 / Q4_0 and n_tok = 1, 2, 4, 8
    {
        let vocab = 515usize;
        let hidden = 256usize;
        for (qtype, tol) in [(QuantType::Q6K, 3e-3f32), (QuantType::Q8_0, 1e-3), (QuantType::Q4_0, 5e-3)] {
            let embd_raw = quantize_matrix(qtype, &lcg_vec(701, vocab * hidden, 0.4), vocab, hidden);
            let embd_b = dev.alloc_shared_init(&embd_raw, None).unwrap();
            let n_groups = (vocab as u32).div_ceil(LM_ARGMAX_ROWS_PER_TG) as usize;
            for n_tok in [1usize, 2, 4, 8] {
                let h = lcg_vec(710 + n_tok as u64, n_tok * hidden, 0.8);
                let h_b = dev.alloc_shared_init(&h, None).unwrap();
                let logits_b = dev.alloc_shared_zeroed(n_tok * vocab * 4, None).unwrap();
                let p_vals = dev.alloc_shared_zeroed(n_tok * n_groups * 4, None).unwrap();
                let p_idxs = dev.alloc_shared_zeroed(n_tok * n_groups * 4, None).unwrap();
                let out_toks = dev.alloc_shared_zeroed(n_tok * 4, None).unwrap();

                let cmd = CommandBatch::begin(&dev, None, None).unwrap();
                kernels
                    .lm_head_logits(
                        &cmd,
                        qtype,
                        true,
                        &embd_b.full_view(),
                        &h_b.full_view(),
                        &logits_b,
                        vocab as u32,
                        hidden as u32,
                        n_tok as u32,
                        30.0,
                    )
                    .unwrap();
                kernels
                    .lm_head_argmax(
                        &cmd,
                        qtype,
                        &embd_b.full_view(),
                        &h_b.full_view(),
                        &p_vals,
                        &p_idxs,
                        &out_toks,
                        vocab as u32,
                        hidden as u32,
                        n_tok as u32,
                    )
                    .unwrap();
                cmd.commit_and_wait().unwrap();

                let got_logits = logits_b.read_vec::<f32>(n_tok * vocab);
                let got_toks = out_toks.read_vec::<u32>(n_tok);
                for t in 0..n_tok {
                    let mut ref_l = vec![0.0f32; vocab];
                    matvec_quant(
                        to_ggml(qtype),
                        &embd_raw,
                        vocab,
                        hidden,
                        &h[t * hidden..(t + 1) * hidden],
                        &mut ref_l,
                    )
                    .unwrap();
                    let best_idx = ref_l
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                        .unwrap()
                        .0 as u32;
                    for v in &mut ref_l {
                        *v = 30.0 * (*v / 30.0).tanh();
                    }
                    let err = max_abs_diff(&got_logits[t * vocab..(t + 1) * vocab], &ref_l);
                    assert!(err < tol, "lm_head {qtype:?} n_tok={n_tok} err={err}");
                    assert_eq!(got_toks[t], best_idx, "argmax {qtype:?} n_tok={n_tok} tok={t}");
                }
            }
        }
    }

    // 4. Gemma 4 26B shape 3-stage router + MoE decode (hidden=2816, n_experts=128, top_k=8, n_tok=4)
    // and MoE prefill for both small buckets (m_cnt <= 8) and large buckets (m_cnt > 8).
    {
        let hidden = 2816usize;
        let moe_ff = 64usize;
        let n_experts = 128usize;
        let top_k = 8usize;
        let eps = 1e-6f32;

        let giw = lcg_vec(801, n_experts * hidden, 0.25);
        let gis = lcg_vec(802, hidden, 1.0);
        let des: Vec<f32> = lcg_vec(803, n_experts, 0.5).into_iter().map(|v| v.abs() + 0.1).collect();
        let pre_w = lcg_vec(804, hidden, 1.0);
        let post_w = lcg_vec(805, hidden, 1.0);
        let gu_q4 = quantize_matrix(QuantType::Q4_0, &lcg_vec(806, n_experts * 2 * moe_ff * hidden, 0.15), n_experts * 2 * moe_ff, hidden);
        let dn_q4 = quantize_matrix(QuantType::Q4_0, &lcg_vec(807, n_experts * hidden * moe_ff, 0.15), n_experts * hidden, moe_ff);

        let giw_b = dev.alloc_shared_init(&giw, None).unwrap();
        let gis_b = dev.alloc_shared_init(&gis, None).unwrap();
        let des_b = dev.alloc_shared_init(&des, None).unwrap();
        let pre_b = dev.alloc_shared_init(&pre_w, None).unwrap();
        let post_b = dev.alloc_shared_init(&post_w, None).unwrap();
        let gu_b = dev.alloc_shared_init(&gu_q4, None).unwrap();
        let dn_b = dev.alloc_shared_init(&dn_q4, None).unwrap();

        // 4a. Decode verify n_tok = 4
        let n_tok = 4usize;
        let ao = lcg_vec(808, n_tok * hidden, 0.7);
        let ao_b = dev.alloc_shared_init(&ao, None).unwrap();
        let xm_b = dev.alloc_shared_zeroed(n_tok * hidden * 4, None).unwrap();
        let plan_b = dev.alloc_shared_zeroed(std::mem::size_of::<MoePlan>(), None).unwrap();
        let inter_b = dev.alloc_shared_zeroed(n_tok * top_k * moe_ff * 4, None).unwrap();
        let part_b = dev.alloc_shared_zeroed(n_tok * top_k * hidden * 4, None).unwrap();
        let out_b = dev.alloc_shared_zeroed(n_tok * hidden * 4, None).unwrap();

        let cmd = CommandBatch::begin(&dev, None, None).unwrap();
        kernels.rmsnorm_simple(&cmd, &ao_b.full_view(), Some(&pre_b.full_view()), &xm_b.full_view(), hidden as u32, n_tok as u32, eps).unwrap();
        kernels.moe_router_and_plan(&cmd, QuantType::F32, &ao_b.full_view(), &giw_b.full_view(), &gis_b.full_view(), &des_b.full_view(), &plan_b, hidden as u32, n_experts as u32, top_k as u32, n_tok as u32, moe_ff as u32, eps).unwrap();
        kernels.moe_gu_grouped(&cmd, QuantType::Q4_0, false, &xm_b.full_view(), &gu_b.full_view(), None, &plan_b, &inter_b, hidden as u32, moe_ff as u32, top_k as u32, n_tok as u32).unwrap();
        kernels.moe_down_grouped(&cmd, QuantType::Q4_0, &inter_b, &dn_b.full_view(), &plan_b, &part_b, hidden as u32, moe_ff as u32, top_k as u32, n_tok as u32).unwrap();
        kernels.moe_sum_and_norm(&cmd, &part_b, &post_b.full_view(), &out_b.full_view(), hidden as u32, top_k as u32, n_tok as u32, eps).unwrap();
        cmd.commit_and_wait().unwrap();

        let expected = cpu_moe_ref(&ao, &giw, &gis, &des, &pre_w, &post_w, &gu_q4, &dn_q4, hidden, moe_ff, n_experts, top_k, n_tok, eps);
        let err = max_abs_diff(&out_b.read_vec::<f32>(n_tok * hidden), &expected);
        assert!(err < 4e-3, "large 128-expert MoE decode err={err}");

        // 4b. Prefill n_tok = 40, 24, 51 (determinism across runs + m_cnt <= 8 AND >8 fast/MMA split)
        for (pf_experts, pf_topk, pf_tok) in [(128usize, 8usize, 40usize), (2, 2, 24), (2, 2, 51)] {
            let ao = lcg_vec(820 + pf_experts as u64 + pf_tok as u64, pf_tok * hidden, 0.7);
            let ao_b = dev.alloc_shared_init(&ao, None).unwrap();
            let xm_b = dev.alloc_shared_zeroed(pf_tok * hidden * 4, None).unwrap();
            let te_b = dev.alloc_shared_zeroed(pf_tok * pf_topk * 4, None).unwrap();
            let tw_b = dev.alloc_shared_zeroed(pf_tok * pf_topk * 4, None).unwrap();
            let pp_b = dev.alloc_shared_zeroed(std::mem::size_of::<MoePrefillPlan>(), None).unwrap();
            let ib_b = dev.alloc_shared_zeroed(pf_tok * pf_topk * moe_ff * 4, None).unwrap();
            let pt_b = dev.alloc_shared_zeroed(pf_tok * pf_topk * hidden * 4, None).unwrap();
            let ho_b = dev.alloc_shared_zeroed(pf_tok * hidden * 4, None).unwrap();

            let mut first_bits: Option<Vec<u32>> = None;
            for run in 0..4 {
                let cmd = CommandBatch::begin(&dev, None, None).unwrap();
                kernels.rmsnorm_simple(&cmd, &ao_b.full_view(), Some(&pre_b.full_view()), &xm_b.full_view(), hidden as u32, pf_tok as u32, eps).unwrap();
                kernels
                    .moe_prefill_forward(
                        &cmd,
                        QuantType::F32,
                        QuantType::Q4_0,
                        QuantType::Q4_0,
                        false,
                        &ao_b.full_view(),
                        &xm_b.full_view(),
                        &giw_b.full_view(),
                        &gis_b.full_view(),
                        &des_b.full_view(),
                        &gu_b.full_view(),
                        None,
                        &dn_b.full_view(),
                        &te_b,
                        &tw_b,
                        &pp_b,
                        &ib_b,
                        &pt_b,
                        hidden as u32,
                        moe_ff as u32,
                        pf_experts as u32,
                        pf_topk as u32,
                        pf_tok as u32,
                        eps,
                    )
                    .unwrap();
                kernels.moe_sum_and_norm(&cmd, &pt_b, &post_b.full_view(), &ho_b.full_view(), hidden as u32, pf_topk as u32, pf_tok as u32, eps).unwrap();
                cmd.commit_and_wait().unwrap();

                let bits: Vec<u32> = ho_b.read_vec::<f32>(pf_tok * hidden).into_iter().map(f32::to_bits).collect();
                if let Some(ref prev) = first_bits {
                    assert_eq!(&bits, prev, "moe prefill non-deterministic on run {run} experts={pf_experts} n_tok={pf_tok}");
                } else {
                    first_bits = Some(bits);
                }
            }

            let pf_giw = &giw[..pf_experts * hidden];
            let pf_des = &des[..pf_experts];
            let gu_exp_bytes = 2 * moe_ff * QuantType::Q4_0.row_bytes(hidden);
            let dn_exp_bytes = hidden * QuantType::Q4_0.row_bytes(moe_ff);
            let expected = cpu_moe_ref(
                &ao,
                pf_giw,
                &gis,
                pf_des,
                &pre_w,
                &post_w,
                &gu_q4[..pf_experts * gu_exp_bytes],
                &dn_q4[..pf_experts * dn_exp_bytes],
                hidden,
                moe_ff,
                pf_experts,
                pf_topk,
                pf_tok,
                eps,
            );
            let err = max_abs_diff(&ho_b.read_vec::<f32>(pf_tok * hidden), &expected);
            assert!(err < 5e-3, "moe prefill experts={pf_experts} n_tok={pf_tok} err={err}");
        }
    }

    // 5. Prefill & split-K attention for Gemma 4 head_dim=256 (SWA wrapped) and head_dim=512 (Full)
    for (is_swa, head_dim, n_qh, n_kvh, window, kv_cap, start_pos, n_tok) in [
        (true, 256usize, 4usize, 2usize, 12usize, 24usize, 18usize, 10usize),
        (false, 512usize, 4, 1, 0, 32, 0, 10),
        // Long enough for the MMA kernels, with a last tile that is partly empty.
        (true, 256, 4, 2, 40, 128, 30, 70),
        (false, 256, 4, 2, 0, 128, 5, 70),
        (false, 512, 8, 1, 0, 128, 3, 70),
    ] {
        let total_kv_len = start_pos + n_tok;
        let k_all: Vec<f16> = lcg_vec(901 + head_dim as u64, total_kv_len * n_kvh * head_dim, 0.5)
            .into_iter()
            .map(f16::from_f32)
            .collect();
        let v_all: Vec<f16> = lcg_vec(902 + head_dim as u64, total_kv_len * n_kvh * head_dim, 0.5)
            .into_iter()
            .map(f16::from_f32)
            .collect();
        let mut k_ring = vec![f16::from_f32(0.0); kv_cap * n_kvh * head_dim];
        let mut v_ring = vec![f16::from_f32(0.0); kv_cap * n_kvh * head_dim];
        for pos in 0..total_kv_len {
            let slot = if is_swa { pos % kv_cap } else { pos };
            let src_off = pos * n_kvh * head_dim;
            let dst_off = slot * n_kvh * head_dim;
            k_ring[dst_off..dst_off + n_kvh * head_dim].copy_from_slice(&k_all[src_off..src_off + n_kvh * head_dim]);
            v_ring[dst_off..dst_off + n_kvh * head_dim].copy_from_slice(&v_all[src_off..src_off + n_kvh * head_dim]);
        }

        let q = lcg_vec(903 + head_dim as u64, n_tok * n_qh * head_dim, 0.4);
        let q_b = dev.alloc_shared_init(&q, None).unwrap();
        let kc_b = dev.alloc_shared_init(&k_ring, None).unwrap();
        let vc_b = dev.alloc_shared_init(&v_ring, None).unwrap();
        let out_b = dev.alloc_shared_zeroed(n_tok * n_qh * head_dim * 4, None).unwrap();
        let part_o = dev.alloc_shared_zeroed(4, None).unwrap();
        let part_ml = dev.alloc_shared_zeroed(4, None).unwrap();

        let cmd = CommandBatch::begin(&dev, None, None).unwrap();
        kernels
            .attention_forward(
                &cmd,
                is_swa,
                &q_b.full_view(),
                &kc_b.full_view(),
                &vc_b.full_view(),
                &out_b.full_view(),
                &part_o,
                &part_ml,
                AttnParams {
                    n_tok: n_tok as u32,
                    n_q_heads: n_qh as u32,
                    n_kv_heads: n_kvh as u32,
                    head_dim: head_dim as u32,
                    start_pos: start_pos as u32,
                    kv_capacity: kv_cap as u32,
                    window_size: window as u32,
                    n_splits: 1,
                    scale: 1.0,
                    kv_valid_len: 0,
                    _pad1: 0,
                    _pad2: 0,
                },
            )
            .unwrap();
        cmd.commit_and_wait().unwrap();

        let got = out_b.read_vec::<f32>(n_tok * n_qh * head_dim);
        let gqa = n_qh / n_kvh;
        let mut expected = vec![0.0f32; n_tok * n_qh * head_dim];
        for t in 0..n_tok {
            let qp_idx = start_pos + t;
            let ks = if is_swa && qp_idx >= window { qp_idx - window + 1 } else { 0 };
            for qh in 0..n_qh {
                let kvh = qh / gqa;
                let qv = &q[(t * n_qh + qh) * head_dim..(t * n_qh + qh + 1) * head_dim];
                let mut scores: Vec<f32> = (ks..=qp_idx)
                    .map(|p| {
                        let ko = (p * n_kvh + kvh) * head_dim;
                        (0..head_dim).map(|d| qv[d] * k_all[ko + d].to_f32()).sum::<f32>()
                    })
                    .collect();
                softmax_inplace(&mut scores);
                let out_sl = &mut expected[(t * n_qh + qh) * head_dim..(t * n_qh + qh + 1) * head_dim];
                for (si, p) in (ks..=qp_idx).enumerate() {
                    let vo = (p * n_kvh + kvh) * head_dim;
                    for d in 0..head_dim {
                        out_sl[d] += scores[si] * v_all[vo + d].to_f32();
                    }
                }
            }
        }
        let err = max_abs_diff(&got, &expected);
        assert!(err < 1e-3, "attn_prefill head_dim={head_dim} is_swa={is_swa} err={err}");
    }

    // 6. Decode attn_decode_split_1q for Full Attention (head_dim=512, gqa=8) across n_splits=1 and n_splits=16
    {
        let hd = 512usize;
        let n_qh = 16usize;
        let n_kvh = 2usize;
        let k_len = 73usize;
        let kv_cap = 128usize;
        let k_all: Vec<f16> = lcg_vec(951, k_len * n_kvh * hd, 0.5).into_iter().map(f16::from_f32).collect();
        let v_all: Vec<f16> = lcg_vec(952, k_len * n_kvh * hd, 0.5).into_iter().map(f16::from_f32).collect();
        let kc_b = dev.alloc_shared_init(&k_all, None).unwrap();
        let vc_b = dev.alloc_shared_init(&v_all, None).unwrap();

        for (n_tok, n_splits) in [(1usize, 1u32), (1, 16), (4, 4)] {
            let start_pos = k_len - n_tok;
            let q = lcg_vec(953 + n_tok as u64, n_tok * n_qh * hd, 0.4);
            let q_b = dev.alloc_shared_init(&q, None).unwrap();
            let out_b = dev.alloc_shared_zeroed(n_tok * n_qh * hd * 4, None).unwrap();
            let part_o = dev.alloc_shared_zeroed(n_tok * n_qh * (n_splits as usize) * hd * 4, None).unwrap();
            let part_ml = dev.alloc_shared_zeroed(n_tok * n_qh * (n_splits as usize) * 8, None).unwrap();

            let cmd = CommandBatch::begin(&dev, None, None).unwrap();
            kernels
                .attention_forward(
                    &cmd,
                    false,
                    &q_b.full_view(),
                    &kc_b.full_view(),
                    &vc_b.full_view(),
                    &out_b.full_view(),
                    &part_o,
                    &part_ml,
                    AttnParams {
                        n_tok: n_tok as u32,
                        n_q_heads: n_qh as u32,
                        n_kv_heads: n_kvh as u32,
                        head_dim: hd as u32,
                        start_pos: start_pos as u32,
                        kv_capacity: kv_cap as u32,
                        window_size: 0,
                        n_splits,
                        scale: 1.0,
                        kv_valid_len: 0,
                        _pad1: 0,
                        _pad2: 0,
                    },
                )
                .unwrap();
            cmd.commit_and_wait().unwrap();

            let got = out_b.read_vec::<f32>(n_tok * n_qh * hd);
            let gqa = n_qh / n_kvh;
            let mut expected = vec![0.0f32; n_tok * n_qh * hd];
            for t in 0..n_tok {
                let qp_idx = start_pos + t;
                for qh in 0..n_qh {
                    let kvh = qh / gqa;
                    let qv = &q[(t * n_qh + qh) * hd..(t * n_qh + qh + 1) * hd];
                    let mut scores: Vec<f32> = (0..=qp_idx)
                        .map(|p| {
                            let ko = (p * n_kvh + kvh) * hd;
                            (0..hd).map(|d| qv[d] * k_all[ko + d].to_f32()).sum::<f32>()
                        })
                        .collect();
                    softmax_inplace(&mut scores);
                    let out_sl = &mut expected[(t * n_qh + qh) * hd..(t * n_qh + qh + 1) * hd];
                    for (p, &prob) in scores.iter().enumerate().take(qp_idx + 1) {
                        let vo = (p * n_kvh + kvh) * hd;
                        for (d, dst) in out_sl.iter_mut().enumerate() {
                            *dst += prob * v_all[vo + d].to_f32();
                        }
                    }
                }
            }
            let err = max_abs_diff(&got, &expected);
            assert!(err < 1e-3, "attn_decode_1q full n_tok={n_tok} n_splits={n_splits} err={err}");
        }
    }
}

#[test]
fn test_concurrent_post_attn_prep_and_moe_fused_epilogue() {
    let (dev, _cache, kernels) = setup();
    let hidden = 256usize;
    let ff_size = 384usize;
    let moe_ff = 128usize;
    let n_experts = 16usize;
    let top_k = 4usize;
    let eps = 1e-6f32;
    let output_scale = 0.75f32;

    // 1. Test CommandBatch serial vs concurrent flags and memory_barrier_buffers safety
    {
        let serial_cmd = CommandBatch::begin(&dev, None, Some("serial")).unwrap();
        assert!(!serial_cmd.is_concurrent());
        serial_cmd.memory_barrier_buffers();
        serial_cmd.commit_and_wait().unwrap();

        let conc_cmd = CommandBatch::begin_concurrent(&dev, None, Some("conc")).unwrap();
        assert!(conc_cmd.is_concurrent());
        conc_cmd.memory_barrier_buffers();
        conc_cmd.commit_and_wait().unwrap();
    }

    // 2. Direct FP32 unit test for post_attn_prep_all (both n_tok <= 8 None and n_tok > 8 None/Some)
    for (n_tok, with_rt_buf) in [(1usize, false), (4, true), (10, false), (10, true)] {
        let tmp_o = lcg_vec(1001 + n_tok as u64, n_tok * hidden, 0.7);
        let inp_l = lcg_vec(1002 + n_tok as u64, n_tok * hidden, 0.7);
        let post_attn_norm = lcg_vec(1003, hidden, 1.1);
        let ffn_norm = lcg_vec(1004, hidden, 1.1);
        let pre_norm_2 = lcg_vec(1005, hidden, 1.1);
        let gate_inp_scale = lcg_vec(1006, hidden, 1.0);

        let tmp_o_b = dev.alloc_shared_init(&tmp_o, None).unwrap();
        let inp_l_b = dev.alloc_shared_init(&inp_l, None).unwrap();
        let pan_b = dev.alloc_shared_init(&post_attn_norm, None).unwrap();
        let fn_b = dev.alloc_shared_init(&ffn_norm, None).unwrap();
        let pre2_b = dev.alloc_shared_init(&pre_norm_2, None).unwrap();
        let gis_b = dev.alloc_shared_init(&gate_inp_scale, None).unwrap();

        let ao_b = dev.alloc_shared_zeroed(n_tok * hidden * 4, None).unwrap();
        let x_mlp_b = dev.alloc_shared_zeroed(n_tok * hidden * 4, None).unwrap();
        let x_moe_b = dev.alloc_shared_zeroed(n_tok * hidden * 4, None).unwrap();
        let rt_b = dev.alloc_shared_zeroed(n_tok * hidden * 4, None).unwrap();
        let rt_view = rt_b.full_view();

        let cmd = CommandBatch::begin(&dev, None, None).unwrap();
        kernels
            .post_attn_prep_all(
                &cmd,
                &tmp_o_b.full_view(),
                &pan_b.full_view(),
                &inp_l_b.full_view(),
                &fn_b.full_view(),
                &pre2_b.full_view(),
                &gis_b.full_view(),
                &ao_b.full_view(),
                &x_mlp_b.full_view(),
                &x_moe_b.full_view(),
                if with_rt_buf { Some(&rt_view) } else { None },
                hidden as u32,
                n_tok as u32,
                eps,
            )
            .unwrap();
        cmd.commit_and_wait().unwrap();

        let got_ao = ao_b.read_vec::<f32>(n_tok * hidden);
        let got_xmlp = x_mlp_b.read_vec::<f32>(n_tok * hidden);
        let got_xmoe = x_moe_b.read_vec::<f32>(n_tok * hidden);
        let got_rt = rt_b.read_vec::<f32>(n_tok * hidden);

        let inv_sqrt_d = 1.0 / (hidden as f32).sqrt();
        for t in 0..n_tok {
            let sl = t * hidden..(t + 1) * hidden;
            let mut ao_ref = vec![0.0f32; hidden];
            rms_norm(&tmp_o[sl.clone()], Some(&post_attn_norm), eps, &mut ao_ref);
            for i in 0..hidden {
                ao_ref[i] += inp_l[t * hidden + i];
            }
            let mut xmlp_ref = vec![0.0f32; hidden];
            let mut xmoe_ref = vec![0.0f32; hidden];
            let mut rt_ref = vec![0.0f32; hidden];
            rms_norm(&ao_ref, Some(&ffn_norm), eps, &mut xmlp_ref);
            rms_norm(&ao_ref, Some(&pre_norm_2), eps, &mut xmoe_ref);
            rms_norm(&ao_ref, None, eps, &mut rt_ref);
            for i in 0..hidden {
                rt_ref[i] *= inv_sqrt_d * gate_inp_scale[i];
            }
            assert!(max_abs_diff(&got_ao[sl.clone()], &ao_ref) < 1e-4);
            assert!(max_abs_diff(&got_xmlp[sl.clone()], &xmlp_ref) < 1e-4);
            assert!(max_abs_diff(&got_xmoe[sl.clone()], &xmoe_ref) < 1e-4);
            if with_rt_buf {
                assert!(max_abs_diff(&got_rt[sl], &rt_ref) < 1e-4);
            } else if n_tok > 8 {
                assert!(got_rt[sl].iter().all(|&v| v == 0.0));
            }
        }
    }

    // 3. Direct FP32 test for moe_sum_norm_combine_scale_fused (with and without next_attn_norm)
    for (n_tok, has_next) in [(1usize, false), (4usize, true)] {
        let partial = lcg_vec(1020 + n_tok as u64, n_tok * top_k * hidden, 0.5);
        let tmp_mlp = lcg_vec(1021 + n_tok as u64, n_tok * hidden, 0.6);
        let attn_out = lcg_vec(1022 + n_tok as u64, n_tok * hidden, 0.6);
        let post_norm_2 = lcg_vec(1023, hidden, 1.1);
        let post_ffw_1 = lcg_vec(1024, hidden, 1.1);
        let post_norm = lcg_vec(1025, hidden, 1.1);
        let next_attn_norm = lcg_vec(1026, hidden, 1.1);

        let partial_b = dev.alloc_shared_init(&partial, None).unwrap();
        let tmp_mlp_b = dev.alloc_shared_init(&tmp_mlp, None).unwrap();
        let ao_b = dev.alloc_shared_init(&attn_out, None).unwrap();
        let pn2_b = dev.alloc_shared_init(&post_norm_2, None).unwrap();
        let pfn1_b = dev.alloc_shared_init(&post_ffw_1, None).unwrap();
        let pn_b = dev.alloc_shared_init(&post_norm, None).unwrap();
        let nan_b = dev.alloc_shared_init(&next_attn_norm, None).unwrap();
        let out_b = dev.alloc_shared_zeroed(n_tok * hidden * 4, None).unwrap();
        let next_out_b = dev.alloc_shared_zeroed(n_tok * hidden * 4, None).unwrap();

        let nan_v = nan_b.full_view();
        let no_v = next_out_b.full_view();
        let cmd = CommandBatch::begin(&dev, None, None).unwrap();
        kernels
            .moe_sum_norm_combine_scale_fused(
                &cmd,
                &partial_b,
                &pn2_b.full_view(),
                &tmp_mlp_b.full_view(),
                &pfn1_b.full_view(),
                &pn_b.full_view(),
                &ao_b.full_view(),
                &out_b.full_view(),
                if has_next { Some(&nan_v) } else { None },
                if has_next { Some(&no_v) } else { None },
                hidden as u32,
                top_k as u32,
                n_tok as u32,
                eps,
                output_scale,
            )
            .unwrap();
        cmd.commit_and_wait().unwrap();

        let got_out = out_b.read_vec::<f32>(n_tok * hidden);
        let got_next = next_out_b.read_vec::<f32>(n_tok * hidden);
        for t in 0..n_tok {
            let mut sum_moe = vec![0.0f32; hidden];
            for k in 0..top_k {
                for i in 0..hidden {
                    sum_moe[i] += partial[(t * top_k + k) * hidden + i];
                }
            }
            let mut h_moe = vec![0.0f32; hidden];
            let mut h_mlp = vec![0.0f32; hidden];
            rms_norm(&sum_moe, Some(&post_norm_2), eps, &mut h_moe);
            rms_norm(&tmp_mlp[t * hidden..(t + 1) * hidden], Some(&post_ffw_1), eps, &mut h_mlp);
            let comb: Vec<f32> = h_mlp.iter().zip(h_moe.iter()).map(|(a, b)| a + b).collect();
            let mut norm_c = vec![0.0f32; hidden];
            rms_norm(&comb, Some(&post_norm), eps, &mut norm_c);
            let mut out_ref = vec![0.0f32; hidden];
            for i in 0..hidden {
                out_ref[i] = (norm_c[i] + attn_out[t * hidden + i]) * output_scale;
            }
            assert!(max_abs_diff(&got_out[t * hidden..(t + 1) * hidden], &out_ref) < 1e-4);
            if has_next {
                let mut next_ref = vec![0.0f32; hidden];
                rms_norm(&out_ref, Some(&next_attn_norm), eps, &mut next_ref);
                assert!(max_abs_diff(&got_next[t * hidden..(t + 1) * hidden], &next_ref) < 1e-4);
            }
        }
    }

    // 4. End-to-end concurrent layer pipeline (post_attn_prep_all + concurrent MLP/MoE routing +
    //    grouped MoE + fused epilogue) + 4-run bit-exact determinism + explicit vs scratch logits parity.
    let n_tok = 4usize;
    let tmp_o = lcg_vec(1101, n_tok * hidden, 0.7);
    let inp_l = lcg_vec(1102, n_tok * hidden, 0.7);
    let post_attn_norm = lcg_vec(1103, hidden, 1.1);
    let ffn_norm = lcg_vec(1104, hidden, 1.1);
    let post_ffw_1 = lcg_vec(1105, hidden, 1.1);
    let pre_norm_2 = lcg_vec(1106, hidden, 1.1);
    let post_norm_2 = lcg_vec(1107, hidden, 1.1);
    let post_norm = lcg_vec(1108, hidden, 1.1);
    let next_attn_norm = lcg_vec(1109, hidden, 1.1);
    let gate_inp_scale = lcg_vec(1110, hidden, 1.0);
    let gate_inp_w = lcg_vec(1111, n_experts * hidden, 0.4);
    let down_exps_scale: Vec<f32> = lcg_vec(1112, n_experts, 1.0).into_iter().map(|x| x.abs() + 0.1).collect();

    let wg_q4 = quantize_matrix(QuantType::Q4_0, &lcg_vec(1113, ff_size * hidden, 0.25), ff_size, hidden);
    let wu_q4 = quantize_matrix(QuantType::Q4_0, &lcg_vec(1114, ff_size * hidden, 0.25), ff_size, hidden);
    let wd_q4 = quantize_matrix(QuantType::Q4_0, &lcg_vec(1115, hidden * ff_size, 0.25), hidden, ff_size);
    let gu_q4 = quantize_matrix(QuantType::Q4_0, &lcg_vec(1116, n_experts * 2 * moe_ff * hidden, 0.25), n_experts * 2 * moe_ff, hidden);
    let down_q4 = quantize_matrix(QuantType::Q4_0, &lcg_vec(1117, n_experts * hidden * moe_ff, 0.25), n_experts * hidden, moe_ff);

    let tmp_o_b = dev.alloc_shared_init(&tmp_o, None).unwrap();
    let inp_l_b = dev.alloc_shared_init(&inp_l, None).unwrap();
    let pan_b = dev.alloc_shared_init(&post_attn_norm, None).unwrap();
    let fn_b = dev.alloc_shared_init(&ffn_norm, None).unwrap();
    let pfn1_b = dev.alloc_shared_init(&post_ffw_1, None).unwrap();
    let pre2_b = dev.alloc_shared_init(&pre_norm_2, None).unwrap();
    let pn2_b = dev.alloc_shared_init(&post_norm_2, None).unwrap();
    let pn_b = dev.alloc_shared_init(&post_norm, None).unwrap();
    let nan_b = dev.alloc_shared_init(&next_attn_norm, None).unwrap();
    let gis_b = dev.alloc_shared_init(&gate_inp_scale, None).unwrap();
    let giw_b = dev.alloc_shared_init(&gate_inp_w, None).unwrap();
    let des_b = dev.alloc_shared_init(&down_exps_scale, None).unwrap();
    let wg_b = dev.alloc_shared_init(&wg_q4, None).unwrap();
    let wu_b = dev.alloc_shared_init(&wu_q4, None).unwrap();
    let wd_b = dev.alloc_shared_init(&wd_q4, None).unwrap();
    let gu_b = dev.alloc_shared_init(&gu_q4, None).unwrap();
    let down_b = dev.alloc_shared_init(&down_q4, None).unwrap();

    let ao_b = dev.alloc_shared_zeroed(n_tok * hidden * 4, None).unwrap();
    let x_mlp_b = dev.alloc_shared_zeroed(n_tok * hidden * 4, None).unwrap();
    let x_moe_b = dev.alloc_shared_zeroed(n_tok * hidden * 4, None).unwrap();
    let inter_mlp_b = dev.alloc_shared_zeroed(n_tok * ff_size * 4, None).unwrap();
    let tmp_mlp_b = dev.alloc_shared_zeroed(n_tok * hidden * 4, None).unwrap();
    let plan_b = dev.alloc_shared_zeroed(std::mem::size_of::<MoePlan>(), None).unwrap();
    let inter_moe_b = dev.alloc_shared_zeroed(n_tok * top_k * moe_ff * 4, None).unwrap();
    let partial_b = dev.alloc_shared_zeroed(n_tok * top_k * hidden * 4, None).unwrap();
    let out_b = dev.alloc_shared_zeroed(n_tok * hidden * 4, None).unwrap();
    let next_x_b = dev.alloc_shared_zeroed(n_tok * hidden * 4, None).unwrap();

    let mut baseline_out = Vec::new();
    let mut baseline_next = Vec::new();
    for run in 0..4usize {
        let cmd = CommandBatch::begin_concurrent(&dev, None, Some("conc_layer")).unwrap();
        kernels
            .post_attn_prep_all(
                &cmd,
                &tmp_o_b.full_view(),
                &pan_b.full_view(),
                &inp_l_b.full_view(),
                &fn_b.full_view(),
                &pre2_b.full_view(),
                &gis_b.full_view(),
                &ao_b.full_view(),
                &x_mlp_b.full_view(),
                &x_moe_b.full_view(),
                None,
                hidden as u32,
                n_tok as u32,
                eps,
            )
            .unwrap();
        cmd.memory_barrier_buffers();

        kernels
            .dense_mlp_gate_up_from_norm(
                &cmd,
                QuantType::Q4_0,
                &x_mlp_b.full_view(),
                &wg_b.full_view(),
                &wu_b.full_view(),
                &inter_mlp_b.full_view(),
                hidden as u32,
                ff_size as u32,
                n_tok as u32,
            )
            .unwrap();
        kernels
            .moe_router_logits(
                &cmd,
                QuantType::F32,
                &giw_b.full_view(),
                None,
                None,
                hidden as u32,
                n_experts as u32,
                top_k as u32,
                n_tok as u32,
                moe_ff as u32,
                eps,
            )
            .unwrap();
        cmd.memory_barrier_buffers();

        kernels
            .linear_forward(
                &cmd,
                QuantType::Q4_0,
                &wd_b.full_view(),
                &inter_mlp_b.full_view(),
                &tmp_mlp_b.full_view(),
                hidden as u32,
                ff_size as u32,
                n_tok as u32,
            )
            .unwrap();
        kernels
            .moe_build_plan_from_logits(
                &cmd,
                None,
                &des_b.full_view(),
                &plan_b,
                hidden as u32,
                n_experts as u32,
                top_k as u32,
                n_tok as u32,
                moe_ff as u32,
                eps,
            )
            .unwrap();
        cmd.memory_barrier_buffers();

        kernels
            .moe_gu_grouped(
                &cmd,
                QuantType::Q4_0,
                false,
                &x_moe_b.full_view(),
                &gu_b.full_view(),
                None,
                &plan_b,
                &inter_moe_b,
                hidden as u32,
                moe_ff as u32,
                top_k as u32,
                n_tok as u32,
            )
            .unwrap();
        cmd.memory_barrier_buffers();

        kernels
            .moe_down_grouped(
                &cmd,
                QuantType::Q4_0,
                &inter_moe_b,
                &down_b.full_view(),
                &plan_b,
                &partial_b,
                hidden as u32,
                moe_ff as u32,
                top_k as u32,
                n_tok as u32,
            )
            .unwrap();
        cmd.memory_barrier_buffers();

        let nan_v = nan_b.full_view();
        let nx_v = next_x_b.full_view();
        kernels
            .moe_sum_norm_combine_scale_fused(
                &cmd,
                &partial_b,
                &pn2_b.full_view(),
                &tmp_mlp_b.full_view(),
                &pfn1_b.full_view(),
                &pn_b.full_view(),
                &ao_b.full_view(),
                &out_b.full_view(),
                Some(&nan_v),
                Some(&nx_v),
                hidden as u32,
                top_k as u32,
                n_tok as u32,
                eps,
                output_scale,
            )
            .unwrap();
        cmd.commit_and_wait().unwrap();

        let got_out = out_b.read_vec::<f32>(n_tok * hidden);
        let got_next = next_x_b.read_vec::<f32>(n_tok * hidden);
        if run == 0 {
            baseline_out = got_out;
            baseline_next = got_next;
        } else {
            assert_eq!(got_out, baseline_out, "concurrent layer output drifted on run {run}");
            assert_eq!(got_next, baseline_next, "concurrent next_norm_out drifted on run {run}");
        }
    }

    // Verify end-to-end concurrent output against CPU reference
    let mut cpu_attn_out = vec![0.0f32; n_tok * hidden];
    for t in 0..n_tok {
        rms_norm(&tmp_o[t * hidden..(t + 1) * hidden], Some(&post_attn_norm), eps, &mut cpu_attn_out[t * hidden..(t + 1) * hidden]);
        for i in 0..hidden {
            cpu_attn_out[t * hidden + i] += inp_l[t * hidden + i];
        }
    }
    let cpu_moe = cpu_moe_ref(
        &cpu_attn_out,
        &gate_inp_w,
        &gate_inp_scale,
        &down_exps_scale,
        &pre_norm_2,
        &post_norm_2,
        &gu_q4,
        &down_q4,
        hidden,
        moe_ff,
        n_experts,
        top_k,
        n_tok,
        eps,
    );
    let mut expected_out = vec![0.0f32; n_tok * hidden];
    let mut expected_next = vec![0.0f32; n_tok * hidden];
    for t in 0..n_tok {
        let mut x_mlp = vec![0.0f32; hidden];
        rms_norm(&cpu_attn_out[t * hidden..(t + 1) * hidden], Some(&ffn_norm), eps, &mut x_mlp);
        let mut g = vec![0.0f32; ff_size];
        let mut u = vec![0.0f32; ff_size];
        matvec_quant(GgmlType::Q4_0, &wg_q4, ff_size, hidden, &x_mlp, &mut g).unwrap();
        matvec_quant(GgmlType::Q4_0, &wu_q4, ff_size, hidden, &x_mlp, &mut u).unwrap();
        let inter: Vec<f32> = g.iter().zip(u.iter()).map(|(&gv, &uv)| gelu_tanh(gv) * uv).collect();
        let mut tmp_mlp = vec![0.0f32; hidden];
        matvec_quant(GgmlType::Q4_0, &wd_q4, hidden, ff_size, &inter, &mut tmp_mlp).unwrap();
        let mut h_mlp = vec![0.0f32; hidden];
        rms_norm(&tmp_mlp, Some(&post_ffw_1), eps, &mut h_mlp);
        let comb: Vec<f32> = (0..hidden).map(|i| h_mlp[i] + cpu_moe[t * hidden + i]).collect();
        let mut norm_c = vec![0.0f32; hidden];
        rms_norm(&comb, Some(&post_norm), eps, &mut norm_c);
        for i in 0..hidden {
            expected_out[t * hidden + i] = (norm_c[i] + cpu_attn_out[t * hidden + i]) * output_scale;
        }
        rms_norm(&expected_out[t * hidden..(t + 1) * hidden], Some(&next_attn_norm), eps, &mut expected_next[t * hidden..(t + 1) * hidden]);
    }
    assert!(max_abs_diff(&baseline_out, &expected_out) < 5e-3);
    assert!(max_abs_diff(&baseline_next, &expected_next) < 5e-3);

    // Explicit router_tmp_out / router_tmp_in / logits_out / logits_in path matches scratch path
    let rt_exp = dev.alloc_shared_zeroed(n_tok * hidden * 4, None).unwrap();
    let logits_exp = dev.alloc_shared_zeroed(n_tok * n_experts * 4, None).unwrap();
    let plan_exp = dev.alloc_shared_zeroed(std::mem::size_of::<MoePlan>(), None).unwrap();
    let ao_tmp = dev.alloc_shared_zeroed(n_tok * hidden * 4, None).unwrap();
    let xm_tmp = dev.alloc_shared_zeroed(n_tok * hidden * 4, None).unwrap();
    let xmoe_tmp = dev.alloc_shared_zeroed(n_tok * hidden * 4, None).unwrap();
    let rt_v = rt_exp.full_view();
    let lg_v = logits_exp.full_view();
    let cmd = CommandBatch::begin(&dev, None, None).unwrap();
    kernels
        .post_attn_prep_all(
            &cmd,
            &tmp_o_b.full_view(),
            &pan_b.full_view(),
            &inp_l_b.full_view(),
            &fn_b.full_view(),
            &pre2_b.full_view(),
            &gis_b.full_view(),
            &ao_tmp.full_view(),
            &xm_tmp.full_view(),
            &xmoe_tmp.full_view(),
            Some(&rt_v),
            hidden as u32,
            n_tok as u32,
            eps,
        )
        .unwrap();
    kernels
        .moe_router_logits(
            &cmd,
            QuantType::F32,
            &giw_b.full_view(),
            Some(&rt_v),
            Some(&lg_v),
            hidden as u32,
            n_experts as u32,
            top_k as u32,
            n_tok as u32,
            moe_ff as u32,
            eps,
        )
        .unwrap();
    kernels
        .moe_build_plan_from_logits(
            &cmd,
            Some(&lg_v),
            &des_b.full_view(),
            &plan_exp,
            hidden as u32,
            n_experts as u32,
            top_k as u32,
            n_tok as u32,
            moe_ff as u32,
            eps,
        )
        .unwrap();
    cmd.commit_and_wait().unwrap();

    assert_eq!(plan_exp.read_vec::<u32>(std::mem::size_of::<MoePlan>() / 4), plan_b.read_vec::<u32>(std::mem::size_of::<MoePlan>() / 4));
}

fn synth_quant_blocks(seed: u64, qtype: QuantType, rows: usize, cols: usize) -> Vec<u8> {
    let bb = qtype.block_bytes();
    let n_blocks = cols / qtype.block_elems();
    let mut s = seed.wrapping_add(0xD1B5_4A32_D192_ED03);
    let mut out = vec![0u8; rows * n_blocks * bb];
    for chunk in out.chunks_exact_mut(bb) {
        for b in chunk.iter_mut() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (s >> 56) as u8;
        }
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        let d_val = (((s >> 48) as i16) as f32 / 32768.0) * 0.008;
        let d_bytes = f16::from_f32(d_val).to_le_bytes();
        match qtype {
            QuantType::Q2K => {
                chunk[80..82].copy_from_slice(&d_bytes);
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                let dm_val = (((s >> 48) as i16) as f32 / 32768.0) * 0.006;
                chunk[82..84].copy_from_slice(&f16::from_f32(dm_val).to_le_bytes());
            }
            QuantType::Q3K => {
                chunk[108..110].copy_from_slice(&d_bytes);
            }
            _ => panic!("synth_quant_blocks supports Q2K/Q3K"),
        }
    }
    out
}

fn dequant_matrix(qtype: QuantType, raw: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let rb = qtype.row_bytes(cols);
    let gg = to_ggml(qtype);
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        dequantize_row(gg, &raw[r * rb..(r + 1) * rb], &mut out[r * cols..(r + 1) * cols]).unwrap();
    }
    out
}

fn pack_test_q4_0(raw: &[u8], n_rows: usize, n_cols: usize) -> (Vec<u8>, Vec<u8>) {
    let n_blocks = n_cols / 32;
    let row_tiles = n_rows.div_ceil(4);
    let row_bytes = n_blocks * 18;
    let mut qs = vec![0u8; row_tiles * n_blocks * 64];
    let mut scales = vec![0u8; row_tiles * n_blocks * 8];
    for tile_r in 0..row_tiles {
        for blk in 0..n_blocks {
            let qs_base = (tile_r * n_blocks + blk) * 64;
            let sc_base = (tile_r * n_blocks + blk) * 8;
            for sub in 0..4 {
                let row = tile_r * 4 + sub;
                if row < n_rows {
                    let src = row * row_bytes + blk * 18;
                    scales[sc_base + sub * 2] = raw[src];
                    scales[sc_base + sub * 2 + 1] = raw[src + 1];
                    qs[qs_base + sub * 16..qs_base + (sub + 1) * 16]
                        .copy_from_slice(&raw[src + 2..src + 18]);
                }
            }
        }
    }
    (qs, scales)
}

fn pack_test_q6_k(raw: &[u8], n_rows: usize, n_cols: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let n_blocks = n_cols / 256;
    let row_tiles = n_rows.div_ceil(4);
    let row_bytes = n_blocks * 210;
    let mut ql = vec![0u8; row_tiles * n_blocks * 4 * 128];
    let mut qh = vec![0u8; row_tiles * n_blocks * 4 * 64];
    let mut scales = vec![0u8; row_tiles * n_blocks * 4 * 16];
    let mut d = vec![0u8; row_tiles * n_blocks * 8];
    for tile_r in 0..row_tiles {
        for blk in 0..n_blocks {
            let tb = tile_r * n_blocks + blk;
            for sub in 0..4 {
                let row = tile_r * 4 + sub;
                if row < n_rows {
                    let src = row * row_bytes + blk * 210;
                    ql[(tb * 4 + sub) * 128..(tb * 4 + sub + 1) * 128]
                        .copy_from_slice(&raw[src..src + 128]);
                    qh[(tb * 4 + sub) * 64..(tb * 4 + sub + 1) * 64]
                        .copy_from_slice(&raw[src + 128..src + 192]);
                    scales[(tb * 4 + sub) * 16..(tb * 4 + sub + 1) * 16]
                        .copy_from_slice(&raw[src + 192..src + 208]);
                    d[tb * 8 + sub * 2] = raw[src + 208];
                    d[tb * 8 + sub * 2 + 1] = raw[src + 209];
                }
            }
        }
    }
    (ql, qh, scales, d)
}

fn pack_test_moe_q4_0(
    gu_raw: &[u8],
    down_raw: &[u8],
    n_experts: usize,
    hidden: usize,
    moe_ff: usize,
) -> (Vec<u8>, usize, usize, usize, usize, usize, usize, usize) {
    let g_rt = moe_ff.div_ceil(4);
    let g_nb = hidden / 32;
    let d_rt = hidden.div_ceil(4);
    let d_nb = moe_ff / 32;
    let g_qs_bytes = g_rt * g_nb * 64;
    let d_qs_bytes = d_rt * d_nb * 64;
    let g_sc_bytes = g_rt * g_nb * 8;
    let d_sc_bytes = d_rt * d_nb * 8;

    let gate_qs_off = 0usize;
    let up_qs_off = align_up(gate_qs_off + g_qs_bytes, 16);
    let down_qs_off = align_up(up_qs_off + g_qs_bytes, 16);
    let gate_scales_off = align_up(down_qs_off + d_qs_bytes, 16);
    let up_scales_off = align_up(gate_scales_off + g_sc_bytes, 16);
    let down_scales_off = align_up(up_scales_off + g_sc_bytes, 16);
    let slab_stride = align_up(down_scales_off + d_sc_bytes, 64);

    let g_exp_bytes = moe_ff * g_nb * 18;
    let gu_exp_bytes = 2 * g_exp_bytes;
    let dn_exp_bytes = hidden * d_nb * 18;
    let mut slab = vec![0u8; n_experts * slab_stride];
    for e in 0..n_experts {
        let base = e * slab_stride;
        let g_src = &gu_raw[e * gu_exp_bytes..e * gu_exp_bytes + g_exp_bytes];
        let u_src = &gu_raw[e * gu_exp_bytes + g_exp_bytes..(e + 1) * gu_exp_bytes];
        let d_src = &down_raw[e * dn_exp_bytes..(e + 1) * dn_exp_bytes];
        let (gq, gs) = pack_test_q4_0(g_src, moe_ff, hidden);
        let (uq, us) = pack_test_q4_0(u_src, moe_ff, hidden);
        let (dq, ds) = pack_test_q4_0(d_src, hidden, moe_ff);
        slab[base + gate_qs_off..base + gate_qs_off + g_qs_bytes].copy_from_slice(&gq);
        slab[base + up_qs_off..base + up_qs_off + g_qs_bytes].copy_from_slice(&uq);
        slab[base + down_qs_off..base + down_qs_off + d_qs_bytes].copy_from_slice(&dq);
        slab[base + gate_scales_off..base + gate_scales_off + g_sc_bytes].copy_from_slice(&gs);
        slab[base + up_scales_off..base + up_scales_off + g_sc_bytes].copy_from_slice(&us);
        slab[base + down_scales_off..base + down_scales_off + d_sc_bytes].copy_from_slice(&ds);
    }
    (
        slab,
        slab_stride,
        gate_qs_off,
        up_qs_off,
        down_qs_off,
        gate_scales_off,
        up_scales_off,
        down_scales_off,
    )
}

#[test]
fn test_commit_async_and_indirect_decode_chain() {
    let (dev, _cache, kernels) = setup();
    let hidden = 64usize;
    let vocab = 128usize;
    let n_q = 4u32;
    let n_kv = 2u32;
    let hd = 64u32;
    let kv_cap = 32u32;
    let eps = 1e-6f32;
    let base_pos = 5u32;
    let seed_tok = 17u32;

    let emb_f32 = lcg_vec(710, vocab * hidden, 0.4);
    let emb_q6 = quantize_matrix(QuantType::Q6K, &lcg_vec(711, vocab * 256, 0.4), vocab, 256);
    let emb_q6_b = dev.alloc_shared_init(&emb_q6, None).unwrap();
    let hidden_q6 = 256u32;
    let h_out_ind = dev.alloc_shared_zeroed((hidden_q6 as usize) * 4, None).unwrap();
    let h_out_ref = dev.alloc_shared_zeroed((hidden_q6 as usize) * 4, None).unwrap();

    let next_tok_buf = dev.alloc_shared_init(&[seed_tok, 31u32], None).unwrap();
    let step_pos_buf = dev.alloc_shared_init(&[base_pos], None).unwrap();
    let hist_buf = dev.alloc_shared_zeroed(16 * 4, None).unwrap();

    let q_init = lcg_vec(712, (n_q * hd) as usize, 0.6);
    let k_init = lcg_vec(713, (n_kv * hd) as usize, 0.6);
    let qnw = lcg_vec(714, hd as usize, 1.1);
    let knw = lcg_vec(715, hd as usize, 1.1);
    let q_ind = dev.alloc_shared_init(&q_init, None).unwrap();
    let k_ind = dev.alloc_shared_init(&k_init, None).unwrap();
    let v_ind = dev.alloc_shared_zeroed((n_kv * hd * 4) as usize, None).unwrap();
    let q_ref = dev.alloc_shared_init(&q_init, None).unwrap();
    let k_ref = dev.alloc_shared_init(&k_init, None).unwrap();
    let v_ref = dev.alloc_shared_zeroed((n_kv * hd * 4) as usize, None).unwrap();
    let qnw_b = dev.alloc_shared_init(&qnw, None).unwrap();
    let knw_b = dev.alloc_shared_init(&knw, None).unwrap();

    let kc_init: Vec<f16> = lcg_vec(716, (kv_cap * n_kv * hd) as usize, 0.5)
        .into_iter()
        .map(f16::from_f32)
        .collect();
    let vc_init: Vec<f16> = lcg_vec(717, (kv_cap * n_kv * hd) as usize, 0.5)
        .into_iter()
        .map(f16::from_f32)
        .collect();
    let kc_ind = dev.alloc_shared_init(&kc_init, None).unwrap();
    let vc_ind = dev.alloc_shared_init(&vc_init, None).unwrap();
    let kc_ref = dev.alloc_shared_init(&kc_init, None).unwrap();
    let vc_ref = dev.alloc_shared_init(&vc_init, None).unwrap();

    let out_ind = dev.alloc_shared_zeroed((n_q * hd * 4) as usize, None).unwrap();
    let out_ref = dev.alloc_shared_zeroed((n_q * hd * 4) as usize, None).unwrap();
    let part_o = dev.alloc_shared_zeroed(64 * (hd as usize) * 4, None).unwrap();
    let part_ml = dev.alloc_shared_zeroed(128 * 4, None).unwrap();

    let rope_p = QkNormRopeParams {
        n_tok: 1,
        n_q_heads: n_q,
        n_kv_heads: n_kv,
        head_dim: hd,
        start_pos: base_pos,
        kv_capacity: kv_cap,
        rope_n_dims: hd,
        has_rope_freqs: 0,
        rope_theta: 10000.0,
        eps,
        _pad0: 0,
        _pad1: 0,
    };
    let attn_p = AttnParams {
        n_tok: 1,
        n_q_heads: n_q,
        n_kv_heads: n_kv,
        head_dim: hd,
        start_pos: base_pos,
        kv_capacity: kv_cap,
        window_size: 1024,
        n_splits: 2,
        scale: 1.0,
        kv_valid_len: 0,
        _pad1: 0,
        _pad2: 0,
    };

    let cmd = CommandBatch::begin(&dev, None, None).unwrap();
    kernels
        .embed_lookup_indirect(
            &cmd,
            QuantType::Q6K,
            &emb_q6_b.full_view(),
            &next_tok_buf,
            &step_pos_buf,
            &h_out_ind.full_view(),
            hidden_q6,
            0,
            false,
            (hidden_q6 as f32).sqrt(),
        )
        .unwrap();
    kernels
        .embed_lookup_scale(
            &cmd,
            QuantType::Q6K,
            &emb_q6_b.full_view(),
            &next_tok_buf,
            &h_out_ref.full_view(),
            hidden_q6,
            1,
            (hidden_q6 as f32).sqrt(),
        )
        .unwrap();
    kernels
        .qk_v_norm_rope_kv_write_indirect_pos(
            &cmd,
            true,
            true,
            &q_ind.full_view(),
            &k_ind.full_view(),
            &v_ind.full_view(),
            &qnw_b.full_view(),
            &knw_b.full_view(),
            None,
            &kc_ind.full_view(),
            &vc_ind.full_view(),
            &step_pos_buf,
            rope_p,
        )
        .unwrap();
    kernels
        .qk_v_norm_rope_kv_write(
            &cmd,
            true,
            true,
            &q_ref.full_view(),
            &k_ref.full_view(),
            &v_ref.full_view(),
            &qnw_b.full_view(),
            &knw_b.full_view(),
            None,
            &kc_ref.full_view(),
            &vc_ref.full_view(),
            rope_p,
        )
        .unwrap();
    cmd.memory_barrier_buffers();
    kernels
        .attn_decode_indirect_pos(
            &cmd,
            true,
            &q_ind.full_view(),
            &kc_ind.full_view(),
            &vc_ind.full_view(),
            &out_ind.full_view(),
            &part_o,
            &part_ml,
            &step_pos_buf,
            attn_p,
        )
        .unwrap();
    kernels
        .attention_forward(
            &cmd,
            true,
            &q_ref.full_view(),
            &kc_ref.full_view(),
            &vc_ref.full_view(),
            &out_ref.full_view(),
            &part_o,
            &part_ml,
            attn_p,
        )
        .unwrap();
    let pending = cmd.commit_async().unwrap();
    let (_timing, _) = pending.wait().unwrap();

    assert!(max_abs_diff(&h_out_ind.read_vec::<f32>(256), &h_out_ref.read_vec::<f32>(256)) < 1e-6);
    assert!(max_abs_diff(&out_ind.read_vec::<f32>((n_q * hd) as usize), &out_ref.read_vec::<f32>((n_q * hd) as usize)) < 1e-6);

    let emb_f32_b = dev.alloc_shared_init(&emb_f32, None).unwrap();
    let n_groups = (vocab as u32).div_ceil(LM_ARGMAX_ROWS_PER_TG) as usize;
    let pv = dev.alloc_shared_zeroed(2 * n_groups * 4, None).unwrap();
    let pi = dev.alloc_shared_zeroed(2 * n_groups * 4, None).unwrap();
    let h_vecs = lcg_vec(718, 3 * hidden, 0.8);
    let h_b = dev.alloc_shared_init(&h_vecs, None).unwrap();

    let cmd2 = CommandBatch::begin(&dev, None, None).unwrap();
    kernels
        .lm_head_argmax_append(
            &cmd2,
            QuantType::F32,
            &emb_f32_b.full_view(),
            &h_b.view(0, hidden * 4),
            &pv,
            &pi,
            &hist_buf,
            &next_tok_buf,
            &step_pos_buf,
            vocab as u32,
            hidden as u32,
            1,
            base_pos,
            true,
        )
        .unwrap();
    cmd2.memory_barrier_buffers();
    kernels
        .lm_head_argmax_append(
            &cmd2,
            QuantType::F32,
            &emb_f32_b.full_view(),
            &h_b.view(hidden * 4, 2 * hidden * 4),
            &pv,
            &pi,
            &hist_buf,
            &next_tok_buf,
            &step_pos_buf,
            vocab as u32,
            hidden as u32,
            2,
            base_pos,
            true,
        )
        .unwrap();
    let pending2 = cmd2.commit_async().unwrap();
    let _ = pending2.wait().unwrap();

    assert_eq!(step_pos_buf.read_vec::<u32>(1)[0], base_pos + 3);
    let hist = hist_buf.read_vec::<u32>(3);
    let next_toks = next_tok_buf.read_vec::<u32>(2);
    let mut cpu_best = Vec::new();
    for t in 0..3 {
        let mut best_v = f32::NEG_INFINITY;
        let mut best_i = 0u32;
        for r in 0..vocab {
            let dot: f32 = (0..hidden)
                .map(|c| emb_f32[r * hidden + c] * h_vecs[t * hidden + c])
                .sum();
            if dot > best_v {
                best_v = dot;
                best_i = r as u32;
            }
        }
        cpu_best.push(best_i);
    }
    assert_eq!(hist, cpu_best);
    assert_eq!(next_toks[0], cpu_best[1]);
    assert_eq!(next_toks[1], cpu_best[2]);
}

#[test]
fn test_multi_token_shared_kv_and_batched_attention() {
    let (dev, _cache, kernels) = setup();

    for (n_tok, n_q, n_kv, hd, is_swa, win) in [
        (4u32, 16u32, 8u32, 256u32, true, 1024u32),
        (2u32, 4u32, 2u32, 512u32, false, 0u32),
    ] {
        let start_pos = 40u32;
        let kv_cap = 96u32;
        let q = lcg_vec(720 + hd as u64, (n_tok * n_q * hd) as usize, 0.5);
        let kc: Vec<f32> = lcg_vec(721 + hd as u64, (kv_cap * n_kv * hd) as usize, 0.5);
        let vc: Vec<f32> = lcg_vec(722 + hd as u64, (kv_cap * n_kv * hd) as usize, 0.5);
        let kc_h: Vec<f16> = kc.iter().copied().map(f16::from_f32).collect();
        let vc_h: Vec<f16> = vc.iter().copied().map(f16::from_f32).collect();

        let q_b = dev.alloc_shared_init(&q, None).unwrap();
        let kc_b = dev.alloc_shared_init(&kc_h, None).unwrap();
        let vc_b = dev.alloc_shared_init(&vc_h, None).unwrap();
        let out_b = dev.alloc_shared_zeroed((n_tok * n_q * hd * 4) as usize, None).unwrap();
        let n_splits = LoopyKernels::recommend_decode_splits(n_kv, n_q, hd, n_tok, start_pos + n_tok, 8);
        let part_o = dev.alloc_shared_zeroed((n_tok * n_q * n_splits * hd * 4) as usize, None).unwrap();
        let part_ml = dev.alloc_shared_zeroed((n_tok * n_q * n_splits * 2 * 4) as usize, None).unwrap();

        let cmd = CommandBatch::begin(&dev, None, None).unwrap();
        kernels
            .attention_forward(
                &cmd,
                is_swa,
                &q_b.full_view(),
                &kc_b.full_view(),
                &vc_b.full_view(),
                &out_b.full_view(),
                &part_o,
                &part_ml,
                AttnParams {
                    n_tok,
                    n_q_heads: n_q,
                    n_kv_heads: n_kv,
                    head_dim: hd,
                    start_pos,
                    kv_capacity: kv_cap,
                    window_size: win,
                    n_splits,
                    scale: 1.0,
                    kv_valid_len: 0,
                    _pad1: 0,
                    _pad2: 0,
                },
            )
            .unwrap();
        cmd.commit_and_wait().unwrap();

        let gqa = n_q / n_kv;
        let mut cpu_out = vec![0.0f32; (n_tok * n_q * hd) as usize];
        for t in 0..n_tok {
            let max_p = start_pos + t;
            let min_p = if is_swa && win > 0 {
                max_p.saturating_sub(win - 1)
            } else {
                0
            };
            for hq in 0..n_q {
                let hkv = hq / gqa;
                let mut scores = Vec::new();
                for kp in min_p..=max_p {
                    let kslot = kp % kv_cap;
                    let mut s = 0.0f32;
                    for d_i in 0..hd {
                        let qv = q[((t * n_q + hq) * hd + d_i) as usize];
                        let kv = kc_h[((kslot * n_kv + hkv) * hd + d_i) as usize].to_f32();
                        s += qv * kv;
                    }
                    scores.push(s);
                }
                softmax_inplace(&mut scores);
                for d_i in 0..hd {
                    let mut acc = 0.0f32;
                    for (idx, kp) in (min_p..=max_p).enumerate() {
                        let kslot = kp % kv_cap;
                        acc += scores[idx] * vc_h[((kslot * n_kv + hkv) * hd + d_i) as usize].to_f32();
                    }
                    cpu_out[((t * n_q + hq) * hd + d_i) as usize] = acc;
                }
            }
        }
        assert!(max_abs_diff(&out_b.read_vec::<f32>(cpu_out.len()), &cpu_out) < 2e-3);
    }

    for (n_q, n_kv, hd, is_swa, win) in [
        (8u32, 4u32, 256u32, true, 16u32),
        (8u32, 2u32, 512u32, false, 0u32),
    ] {
        let b_sz = 4usize;
        let kv_cap = 32u32;
        let slot_bases = [0u32, 32u32, 64u32, 96u32];
        let seq_pos = [3u32, 18u32, 0u32, 25u32];
        let eps = 1e-6f32;
        let theta = if is_swa { 10_000.0 } else { 1_000_000.0 };

        let q_init = lcg_vec(730 + hd as u64, b_sz * (n_q * hd) as usize, 0.5);
        let k_init = lcg_vec(731 + hd as u64, b_sz * (n_kv * hd) as usize, 0.5);
        let v_init = lcg_vec(732 + hd as u64, b_sz * (n_kv * hd) as usize, 0.5);
        let qnw = lcg_vec(733, hd as usize, 1.1);
        let knw = lcg_vec(734, hd as usize, 1.1);
        let kc_init: Vec<f16> = lcg_vec(735, (4 * kv_cap * n_kv * hd) as usize, 0.4)
            .into_iter()
            .map(f16::from_f32)
            .collect();
        let vc_init: Vec<f16> = lcg_vec(736, (4 * kv_cap * n_kv * hd) as usize, 0.4)
            .into_iter()
            .map(f16::from_f32)
            .collect();

        let q_b = dev.alloc_shared_init(&q_init, None).unwrap();
        let k_b = dev.alloc_shared_init(&k_init, None).unwrap();
        let v_b = dev.alloc_shared_init(&v_init, None).unwrap();
        let qnw_b = dev.alloc_shared_init(&qnw, None).unwrap();
        let knw_b = dev.alloc_shared_init(&knw, None).unwrap();
        let kc_b = dev.alloc_shared_init(&kc_init, None).unwrap();
        let vc_b = dev.alloc_shared_init(&vc_init, None).unwrap();
        let sb_b = dev.alloc_shared_init(&slot_bases, None).unwrap();
        let sp_b = dev.alloc_shared_init(&seq_pos, None).unwrap();
        let out_b = dev.alloc_shared_zeroed(b_sz * (n_q * hd * 4) as usize, None).unwrap();
        let part_o = dev.alloc_shared_zeroed(b_sz * (n_q * 4 * hd * 4) as usize, None).unwrap();
        let part_ml = dev.alloc_shared_zeroed(b_sz * (n_q * 4 * 2 * 4) as usize, None).unwrap();

        let cmd = CommandBatch::begin(&dev, None, None).unwrap();
        kernels
            .qk_v_norm_rope_kv_write_batched(
                &cmd,
                is_swa,
                true,
                &q_b.full_view(),
                &k_b.full_view(),
                &v_b.full_view(),
                &qnw_b.full_view(),
                &knw_b.full_view(),
                None,
                &kc_b.full_view(),
                &vc_b.full_view(),
                &sb_b,
                &sp_b,
                BatchedQkNormRopeParams {
                    batch_size: b_sz as u32,
                    n_q_heads: n_q,
                    n_kv_heads: n_kv,
                    head_dim: hd,
                    kv_capacity: kv_cap,
                    rope_n_dims: hd,
                    has_rope_freqs: 0,
                    rope_theta: theta,
                    eps,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                },
            )
            .unwrap();
        cmd.memory_barrier_buffers();
        kernels
            .attn_decode_batched(
                &cmd,
                is_swa,
                &q_b.full_view(),
                &kc_b.full_view(),
                &vc_b.full_view(),
                &out_b.full_view(),
                &part_o,
                &part_ml,
                &sb_b,
                &sp_b,
                BatchedAttnParams {
                    batch_size: b_sz as u32,
                    n_q_heads: n_q,
                    n_kv_heads: n_kv,
                    head_dim: hd,
                    kv_capacity: kv_cap,
                    window_size: win,
                    n_splits: 2,
                    scale: 1.0,
                },
            )
            .unwrap();
        cmd.commit_and_wait().unwrap();

        let ones = vec![1.0f32; hd as usize];
        let mut kc_ref = kc_init.clone();
        let mut vc_ref = vc_init.clone();
        let gqa = n_q / n_kv;
        let gpu_out = out_b.read_vec::<f32>(b_sz * (n_q * hd) as usize);
        for b in 0..b_sz {
            let pos = seq_pos[b];
            let write_slot = (slot_bases[b] + (pos % kv_cap)) as usize;
            let mut qb = q_init[b * (n_q * hd) as usize..(b + 1) * (n_q * hd) as usize].to_vec();
            let kb = &k_init[b * (n_kv * hd) as usize..(b + 1) * (n_kv * hd) as usize];
            for hq in 0..n_q as usize {
                let s = hq * hd as usize;
                let mut tmp = vec![0.0f32; hd as usize];
                rms_norm(&qb[s..s + hd as usize], Some(&qnw), eps, &mut tmp);
                rope_neox_inplace(&mut tmp, pos as usize, theta, hd as usize, None);
                qb[s..s + hd as usize].copy_from_slice(&tmp);
            }
            for hkv in 0..n_kv as usize {
                let s = hkv * hd as usize;
                let raw_k = &kb[s..s + hd as usize];
                let mut vnorm = vec![0.0f32; hd as usize];
                rms_norm(raw_k, Some(&ones), eps, &mut vnorm);
                let mut knorm = vec![0.0f32; hd as usize];
                rms_norm(raw_k, Some(&knw), eps, &mut knorm);
                rope_neox_inplace(&mut knorm, pos as usize, theta, hd as usize, None);
                let cache_off = (write_slot * n_kv as usize + hkv) * hd as usize;
                for d_i in 0..hd as usize {
                    kc_ref[cache_off + d_i] = f16::from_f32(knorm[d_i]);
                    vc_ref[cache_off + d_i] = f16::from_f32(vnorm[d_i]);
                }
            }
            let min_p = if is_swa && win > 0 { pos.saturating_sub(win - 1) } else { 0 };
            for hq in 0..n_q {
                let hkv = hq / gqa;
                let mut scores = Vec::new();
                for kp in min_p..=pos {
                    let kslot = (slot_bases[b] + (kp % kv_cap)) as usize;
                    let mut sc = 0.0f32;
                    for d_i in 0..hd as usize {
                        let qv = qb[(hq as usize) * (hd as usize) + d_i];
                        let kv = kc_ref[(kslot * n_kv as usize + hkv as usize) * hd as usize + d_i].to_f32();
                        sc += qv * kv;
                    }
                    scores.push(sc);
                }
                softmax_inplace(&mut scores);
                for d_i in 0..hd as usize {
                    let mut acc = 0.0f32;
                    for (idx, kp) in (min_p..=pos).enumerate() {
                        let kslot = (slot_bases[b] + (kp % kv_cap)) as usize;
                        acc += scores[idx]
                            * vc_ref[(kslot * n_kv as usize + hkv as usize) * hd as usize + d_i].to_f32();
                    }
                    let got = gpu_out[(b * (n_q * hd) as usize) + (hq as usize) * (hd as usize) + d_i];
                    assert!(
                        (got - acc).abs() < 2e-3,
                        "batched attn mismatch hd={hd} b={b} hq={hq} d={d_i}: got={got} cpu={acc}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_assistant_shortlist_lm_head_argmax() {
    let (dev, _cache, kernels) = setup();
    let v_full = 512usize;
    let v_short = 113usize;
    let d_draft = 256usize;
    let shortlist: Vec<u32> = (0..v_short)
        .map(|i| ((i * 19 + 7) % v_full) as u32)
        .collect();
    let shortlist_b = dev.alloc_shared_init(&shortlist, None).unwrap();
    let h_draft = lcg_vec(740, d_draft, 0.8);
    let h_b = dev.alloc_shared_init(&h_draft, None).unwrap();
    let out_tok_b = dev.alloc_shared_zeroed(4, None).unwrap();
    let out_prob_b = dev.alloc_shared_zeroed(4, None).unwrap();

    for qtype in [QuantType::Q8_0, QuantType::F16, QuantType::Q6K] {
        let w_f32 = lcg_vec(741 + qtype as u64, v_full * d_draft, 0.45);
        let w_q = quantize_matrix(qtype, &w_f32, v_full, d_draft);
        let w_deq = dequant_matrix(qtype, &w_q, v_full, d_draft);
        let w_b = dev.alloc_shared_init(&w_q, None).unwrap();

        for softcap in [0.0f32, 30.0f32] {
            let cmd = CommandBatch::begin(&dev, None, None).unwrap();
            kernels
                .assistant_shortlist_lm_head_argmax(
                    &cmd,
                    qtype,
                    &w_b.full_view(),
                    &shortlist_b.full_view(),
                    &h_b.full_view(),
                    &out_tok_b.full_view(),
                    &out_prob_b.full_view(),
                    v_short as u32,
                    d_draft as u32,
                    softcap,
                )
                .unwrap();
            cmd.commit_and_wait().unwrap();

            let got_tok = out_tok_b.read_vec::<u32>(1)[0];
            let got_prob = out_prob_b.read_vec::<f32>(1)[0];

            let mut logits = Vec::with_capacity(v_short);
            let mut max_l = f32::NEG_INFINITY;
            let mut best_id = u32::MAX;
            for &id in &shortlist {
                let r = id as usize;
                let mut dot: f32 = (0..d_draft).map(|c| w_deq[r * d_draft + c] * h_draft[c]).sum();
                if softcap > 0.0 {
                    dot = softcap * (dot / softcap).clamp(-15.0, 15.0).tanh();
                }
                if dot > max_l || (dot == max_l && id < best_id) {
                    max_l = dot;
                    best_id = id;
                }
                logits.push(dot);
            }
            let sum_e: f32 = logits.iter().map(|&v| (v - max_l).exp()).sum();
            let cpu_prob = 1.0 / sum_e;
            assert_eq!(got_tok, best_id, "shortlist tok mismatch qtype={qtype:?} softcap={softcap}");
            assert!(
                (got_prob - cpu_prob).abs() < 1e-3,
                "shortlist prob mismatch qtype={qtype:?} softcap={softcap}: got={got_prob} cpu={cpu_prob}"
            );
        }
    }
}

#[test]
fn test_q2_k_and_q3_k_all_kernels() {
    let (dev, _cache, kernels) = setup();
    let hidden = 512usize;
    let q_dim = 256usize;
    let ff = 256usize;
    let n_exp = 8usize;
    let top_k = 2usize;
    let vocab = 65usize;

    for (seed_base, qtype) in [(750u64, QuantType::Q2K), (770u64, QuantType::Q3K)] {
        let w_raw = synth_quant_blocks(seed_base, qtype, ff, hidden);
        let w_ref = dequant_matrix(qtype, &w_raw, ff, hidden);
        let w_b = dev.alloc_shared_init(&w_raw, None).unwrap();

        let deq_out = dev.alloc_shared_zeroed(ff * hidden * 4, None).unwrap();
        let cmd = CommandBatch::begin(&dev, None, None).unwrap();
        kernels.quant_dequant_rows(&cmd, qtype, &w_b.full_view(), &deq_out, ff as u32, hidden as u32).unwrap();
        cmd.commit_and_wait().unwrap();
        assert!(max_abs_diff(&deq_out.read_vec::<f32>(ff * hidden), &w_ref) < 1e-5);

        for nt in [1u32, 4u32, 24u32] {
            let x = lcg_vec(seed_base + nt as u64, (nt as usize) * hidden, 0.7);
            let x_b = dev.alloc_shared_init(&x, None).unwrap();
            let y_b = dev.alloc_shared_zeroed((nt as usize) * ff * 4, None).unwrap();
            let cmd = CommandBatch::begin(&dev, None, None).unwrap();
            kernels
                .linear_forward(&cmd, qtype, &w_b.full_view(), &x_b.full_view(), &y_b.full_view(), ff as u32, hidden as u32, nt)
                .unwrap();
            cmd.commit_and_wait().unwrap();
            let got = y_b.read_vec::<f32>((nt as usize) * ff);
            let mut cpu = vec![0.0f32; (nt as usize) * ff];
            for t in 0..nt as usize {
                for r in 0..ff {
                    cpu[t * ff + r] = (0..hidden).map(|c| w_ref[r * hidden + c] * x[t * hidden + c]).sum();
                }
            }
            let err = max_abs_diff(&got, &cpu);
            assert!(err < 5e-3, "{qtype:?} linear nt={nt} err={err} >= 5e-3");
        }

        let moe_ff = 256usize;
        let w_gu_raw = synth_quant_blocks(seed_base + 10, qtype, n_exp * 2 * moe_ff, hidden);
        let w_dn_raw = synth_quant_blocks(seed_base + 11, qtype, n_exp * hidden, moe_ff);
        let w_gu_ref = dequant_matrix(qtype, &w_gu_raw, n_exp * 2 * moe_ff, hidden);
        let w_dn_ref = dequant_matrix(qtype, &w_dn_raw, n_exp * hidden, moe_ff);
        let w_gu_b = dev.alloc_shared_init(&w_gu_raw, None).unwrap();
        let w_dn_b = dev.alloc_shared_init(&w_dn_raw, None).unwrap();
        let router_w = lcg_vec(seed_base + 12, n_exp * hidden, 0.5);
        let ginp_s = lcg_vec(seed_base + 13, hidden, 1.0);
        let dexp_s = lcg_vec(seed_base + 14, n_exp, 1.0);
        let router_b = dev.alloc_shared_init(&router_w, None).unwrap();
        let ginp_s_b = dev.alloc_shared_init(&ginp_s, None).unwrap();
        let dexp_s_b = dev.alloc_shared_init(&dexp_s, None).unwrap();

        let x_moe = lcg_vec(seed_base + 15, 4 * hidden, 0.6);
        let x_moe_b = dev.alloc_shared_init(&x_moe, None).unwrap();
        let plan_b = dev.alloc_shared_zeroed(std::mem::size_of::<MoePlan>(), None).unwrap();
        let inter_b = dev.alloc_shared_zeroed(4 * top_k * moe_ff * 4, None).unwrap();
        let part_b = dev.alloc_shared_zeroed(4 * top_k * hidden * 4, None).unwrap();

        let cmd = CommandBatch::begin(&dev, None, None).unwrap();
        kernels
            .moe_router_and_plan(
                &cmd, QuantType::F32, &x_moe_b.full_view(), &router_b.full_view(),
                &ginp_s_b.full_view(), &dexp_s_b.full_view(), &plan_b,
                hidden as u32, n_exp as u32, top_k as u32, 4, moe_ff as u32, 1e-6,
            )
            .unwrap();
        cmd.memory_barrier_buffers();
        kernels
            .moe_gu_grouped(
                &cmd, qtype, false, &x_moe_b.full_view(), &w_gu_b.full_view(), None,
                &plan_b, &inter_b, hidden as u32, moe_ff as u32, top_k as u32, 4,
            )
            .unwrap();
        cmd.memory_barrier_buffers();
        kernels
            .moe_down_grouped(
                &cmd, qtype, &inter_b, &w_dn_b.full_view(), &plan_b, &part_b,
                hidden as u32, moe_ff as u32, top_k as u32, 4,
            )
            .unwrap();
        cmd.commit_and_wait().unwrap();

        let plan_cpu = plan_b.read_vec::<MoePlan>(1)[0];
        let got_part = part_b.read_vec::<f32>(4 * top_k * hidden);
        for a in 0..plan_cpu.num_active as usize {
            let e = plan_cpu.active_expert_ids[a] as usize;
            let cnt = plan_cpu.expert_tok_counts[a] as usize;
            for j in 0..cnt {
                let idx = a * MOE_PLAN_MAX_TOKENS + j;
                let t = plan_cpu.expert_tok_indices[idx] as usize;
                let ks = plan_cpu.expert_tok_kslot[idx] as usize;
                let w = plan_cpu.expert_tok_weights[idx];
                let slot = t * top_k + ks;
                let mut inter = vec![0.0f32; moe_ff];
                for (r, slot_inter) in inter.iter_mut().enumerate() {
                    let g_off = (e * 2 * moe_ff + r) * hidden;
                    let u_off = (e * 2 * moe_ff + moe_ff + r) * hidden;
                    let gv: f32 = (0..hidden).map(|c| w_gu_ref[g_off + c] * x_moe[t * hidden + c]).sum();
                    let uv: f32 = (0..hidden).map(|c| w_gu_ref[u_off + c] * x_moe[t * hidden + c]).sum();
                    *slot_inter = gelu_tanh(gv) * uv;
                }
                for r in 0..hidden {
                    let d_off = (e * hidden + r) * moe_ff;
                    let dv: f32 = (0..moe_ff).map(|c| w_dn_ref[d_off + c] * inter[c]).sum();
                    let got = got_part[slot * hidden + r];
                    assert!((got - dv * w).abs() < 2e-3, "{qtype:?} moe part slot={slot} r={r}");
                }
            }
        }

        let lm_raw = synth_quant_blocks(seed_base + 20, qtype, vocab, hidden);
        let lm_ref = dequant_matrix(qtype, &lm_raw, vocab, hidden);
        let lm_b = dev.alloc_shared_init(&lm_raw, None).unwrap();
        let n_groups = (vocab as u32).div_ceil(LM_ARGMAX_ROWS_PER_TG) as usize;
        let pv = dev.alloc_shared_zeroed(4 * n_groups * 4, None).unwrap();
        let pi = dev.alloc_shared_zeroed(4 * n_groups * 4, None).unwrap();
        let out_t = dev.alloc_shared_zeroed(4 * 4, None).unwrap();
        let qkv_o = dev.alloc_shared_zeroed(q_dim * 4 * 4, None).unwrap();
        let k_o = dev.alloc_shared_zeroed(q_dim * 4 * 4, None).unwrap();
        let v_o = dev.alloc_shared_zeroed(q_dim * 4 * 4, None).unwrap();
        let cmd = CommandBatch::begin(&dev, None, None).unwrap();
        kernels
            .lm_head_argmax(&cmd, qtype, &lm_b.full_view(), &x_moe_b.full_view(), &pv, &pi, &out_t, vocab as u32, hidden as u32, 4)
            .unwrap();
        kernels
            .qkv_proj_from_norm(
                &cmd, qtype, true, &x_moe_b.full_view(), &w_b.full_view(), &w_b.full_view(), None,
                &qkv_o.full_view(), &k_o.full_view(), &v_o.full_view(),
                hidden as u32, q_dim as u32, q_dim as u32, q_dim as u32, 4, 1e-6,
            )
            .unwrap();
        cmd.commit_and_wait().unwrap();
        let got_toks = out_t.read_vec::<u32>(4);
        for t in 0..4 {
            let mut bv = f32::NEG_INFINITY;
            let mut bi = 0u32;
            for r in 0..vocab {
                let d: f32 = (0..hidden).map(|c| lm_ref[r * hidden + c] * x_moe[t * hidden + c]).sum();
                if d > bv { bv = d; bi = r as u32; }
            }
            assert_eq!(got_toks[t], bi, "{qtype:?} lm_head t={t}");
        }
    }
}

#[test]
fn test_loopy_pack_kernels_vs_cpu_fp32() {
    let (dev, cache, kernels) = setup();
    let hidden = 256usize;
    let n_rows = 131usize;
    let k_rows = 67usize;
    let v_rows = 67usize;

    let w_f32 = lcg_vec(801, n_rows * hidden, 0.15);
    let wk_f32 = lcg_vec(802, k_rows * hidden, 0.15);
    let wv_f32 = lcg_vec(803, v_rows * hidden, 0.15);
    let wu_f32 = lcg_vec(804, n_rows * hidden, 0.15);

    let w_raw = quantize_matrix(QuantType::Q4_0, &w_f32, n_rows, hidden);
    let wk_raw = quantize_matrix(QuantType::Q4_0, &wk_f32, k_rows, hidden);
    let wv_raw = quantize_matrix(QuantType::Q4_0, &wv_f32, v_rows, hidden);
    let wu_raw = quantize_matrix(QuantType::Q4_0, &wu_f32, n_rows, hidden);

    let w_deq = dequant_matrix(QuantType::Q4_0, &w_raw, n_rows, hidden);
    let wk_deq = dequant_matrix(QuantType::Q4_0, &wk_raw, k_rows, hidden);
    let wv_deq = dequant_matrix(QuantType::Q4_0, &wv_raw, v_rows, hidden);
    let wu_deq = dequant_matrix(QuantType::Q4_0, &wu_raw, n_rows, hidden);

    let (w_qs, w_sc) = pack_test_q4_0(&w_raw, n_rows, hidden);
    let (wk_qs, wk_sc) = pack_test_q4_0(&wk_raw, k_rows, hidden);
    let (wv_qs, wv_sc) = pack_test_q4_0(&wv_raw, v_rows, hidden);
    let (wu_qs, wu_sc) = pack_test_q4_0(&wu_raw, n_rows, hidden);

    let w_qs_b = dev.alloc_shared_init(&w_qs, None).unwrap();
    let w_sc_b = dev.alloc_shared_init(&w_sc, None).unwrap();
    let wk_qs_b = dev.alloc_shared_init(&wk_qs, None).unwrap();
    let wk_sc_b = dev.alloc_shared_init(&wk_sc, None).unwrap();
    let wv_qs_b = dev.alloc_shared_init(&wv_qs, None).unwrap();
    let wv_sc_b = dev.alloc_shared_init(&wv_sc, None).unwrap();
    let wu_qs_b = dev.alloc_shared_init(&wu_qs, None).unwrap();
    let wu_sc_b = dev.alloc_shared_init(&wu_sc, None).unwrap();

    let pv_q = PackedQ4_0View { qs: &w_qs_b.full_view(), scales: &w_sc_b.full_view(), n_rows: n_rows as u32, n_cols: hidden as u32 };
    let pv_k = PackedQ4_0View { qs: &wk_qs_b.full_view(), scales: &wk_sc_b.full_view(), n_rows: k_rows as u32, n_cols: hidden as u32 };
    let pv_v = PackedQ4_0View { qs: &wv_qs_b.full_view(), scales: &wv_sc_b.full_view(), n_rows: v_rows as u32, n_cols: hidden as u32 };
    let pv_u = PackedQ4_0View { qs: &wu_qs_b.full_view(), scales: &wu_sc_b.full_view(), n_rows: n_rows as u32, n_cols: hidden as u32 };

    let kernels_hsx = LoopyKernels::new(cache.clone(), true);
    for n_tok in [1u32, 2u32, 3u32, 4u32, 8u32, 12u32, 16u32, 73u32, 512u32] {
        let nt = n_tok as usize;
        let x = lcg_vec(810 + n_tok as u64, nt * hidden, 0.35);
        let x_b = dev.alloc_shared_init(&x, None).unwrap();
        let y_b = dev.alloc_shared_zeroed(nt * n_rows * 4, None).unwrap();
        let y_hsx_b = dev.alloc_shared_zeroed(nt * n_rows * 4, None).unwrap();
        let y_fsx_b = dev.alloc_shared_zeroed(nt * n_rows * 4, None).unwrap();
        let q_o = dev.alloc_shared_zeroed(nt * n_rows * 4, None).unwrap();
        let k_o = dev.alloc_shared_zeroed(nt * k_rows * 4, None).unwrap();
        let v_o = dev.alloc_shared_zeroed(nt * v_rows * 4, None).unwrap();
        let q_fp16_o = dev.alloc_shared_zeroed(nt * n_rows * 4, None).unwrap();
        let k_fp16_o = dev.alloc_shared_zeroed(nt * k_rows * 4, None).unwrap();
        let v_fp16_o = dev.alloc_shared_zeroed(nt * v_rows * 4, None).unwrap();
        let y_mma_b = dev.alloc_shared_zeroed(nt * n_rows * 4, None).unwrap();
        let inter_b = dev.alloc_shared_zeroed(nt * n_rows * 4, None).unwrap();
        let inter_fp16_b = dev.alloc_shared_zeroed(nt * n_rows * 4, None).unwrap();

        let cmd = CommandBatch::begin(&dev, None, None).unwrap();
        kernels.linear_packed_q4_0(&cmd, pv_q, &x_b.full_view(), &y_b.full_view(), n_tok).unwrap();
        kernels
            .quant_packed_qkv_q4_0(
                &cmd, false, &x_b.full_view(), pv_q, pv_k, Some(pv_v),
                &q_o.full_view(), &k_o.full_view(), &v_o.full_view(), n_tok,
            )
            .unwrap();
        kernels
            .dense_mlp_gate_up_packed_q4_0(&cmd, &x_b.full_view(), pv_q, pv_u, &inter_b.full_view(), n_tok)
            .unwrap();
        if n_tok == 4 || n_tok == 8 || n_tok == 16 {
            kernels.quant_packed_gemv_ntok_q4_0(&cmd, pv_q, &x_b.full_view(), &y_hsx_b.full_view(), n_tok, true).unwrap();
            kernels.quant_packed_mma_q4_0(&cmd, pv_q, &x_b.full_view(), &y_mma_b.full_view(), n_tok).unwrap();
            if n_tok <= 8 {
                kernels.quant_packed_gemv_ntok_q4_0(&cmd, pv_q, &x_b.full_view(), &y_fsx_b.full_view(), n_tok, false).unwrap();
            }
            kernels_hsx
                .dense_mlp_gate_up_packed_q4_0(&cmd, &x_b.full_view(), pv_q, pv_u, &inter_fp16_b.full_view(), n_tok)
                .unwrap();
            kernels_hsx
                .quant_packed_qkv_q4_0(
                    &cmd, false, &x_b.full_view(), pv_q, pv_k, Some(pv_v),
                    &q_fp16_o.full_view(), &k_fp16_o.full_view(), &v_fp16_o.full_view(), n_tok,
                )
                .unwrap();
        }
        cmd.commit_and_wait().unwrap();

        let got_y = y_b.read_vec::<f32>(nt * n_rows);
        let got_q = q_o.read_vec::<f32>(nt * n_rows);
        let got_k = k_o.read_vec::<f32>(nt * k_rows);
        let got_v = v_o.read_vec::<f32>(nt * v_rows);
        let got_inter = inter_b.read_vec::<f32>(nt * n_rows);
        let check_modes = n_tok == 4 || n_tok == 8 || n_tok == 16;
        let got_y_hsx = if check_modes { y_hsx_b.read_vec::<f32>(nt * n_rows) } else { vec![] };
        let got_y_mma = if check_modes { y_mma_b.read_vec::<f32>(nt * n_rows) } else { vec![] };
        let got_y_fsx = if n_tok == 4 || n_tok == 8 { y_fsx_b.read_vec::<f32>(nt * n_rows) } else { vec![] };
        let got_inter_fp16 = if check_modes { inter_fp16_b.read_vec::<f32>(nt * n_rows) } else { vec![] };
        let got_q_fp16 = if check_modes { q_fp16_o.read_vec::<f32>(nt * n_rows) } else { vec![] };
        let got_k_fp16 = if check_modes { k_fp16_o.read_vec::<f32>(nt * k_rows) } else { vec![] };
        let got_v_fp16 = if check_modes { v_fp16_o.read_vec::<f32>(nt * v_rows) } else { vec![] };

        for t in 0..nt {
            for r in 0..n_rows {
                let ref_v: f32 = (0..hidden).map(|c| w_deq[r * hidden + c] * x[t * hidden + c]).sum();
                let uv: f32 = (0..hidden).map(|c| wu_deq[r * hidden + c] * x[t * hidden + c]).sum();
                let ref_gu = gelu_tanh(ref_v) * uv;
                assert!((got_y[t * n_rows + r] - ref_v).abs() < 5e-3, "packed linear nt={n_tok} t={t} r={r}");
                assert!((got_q[t * n_rows + r] - ref_v).abs() < 5e-3, "packed qkv Q nt={n_tok} t={t} r={r}");
                let gu_diff = (got_inter[t * n_rows + r] - ref_gu).abs();
                assert!(
                    gu_diff < 5e-3,
                    "packed gu nt={n_tok} t={t} r={r}: got={} cpu={} diff={gu_diff}",
                    got_inter[t * n_rows + r],
                    ref_gu
                );
                if check_modes {
                    assert!((got_y_hsx[t * n_rows + r] - ref_v).abs() < 8e-3, "packed hsx nt={n_tok} t={t} r={r}");
                    assert!((got_y_mma[t * n_rows + r] - ref_v).abs() < 8e-3, "packed mma nt={n_tok} t={t} r={r}");
                    assert!((got_inter_fp16[t * n_rows + r] - ref_gu).abs() < 8e-3, "packed gu fp16 nt={n_tok} t={t} r={r}");
                    assert!((got_q_fp16[t * n_rows + r] - ref_v).abs() < 8e-3, "packed qkv fp16 Q nt={n_tok} t={t} r={r}");
                }
                if n_tok == 4 || n_tok == 8 {
                    assert!((got_y_fsx[t * n_rows + r] - ref_v).abs() < 5e-3, "packed fsx nt={n_tok} t={t} r={r}");
                }
            }
            for r in 0..k_rows {
                let ref_k: f32 = (0..hidden).map(|c| wk_deq[r * hidden + c] * x[t * hidden + c]).sum();
                let ref_v: f32 = (0..hidden).map(|c| wv_deq[r * hidden + c] * x[t * hidden + c]).sum();
                assert!((got_k[t * k_rows + r] - ref_k).abs() < 5e-3);
                assert!((got_v[t * v_rows + r] - ref_v).abs() < 5e-3);
                if check_modes {
                    assert!((got_k_fp16[t * k_rows + r] - ref_k).abs() < 8e-3);
                    assert!((got_v_fp16[t * v_rows + r] - ref_v).abs() < 8e-3);
                }
            }
        }
    }

    let n_exp = 8usize;
    let top_k = 2usize;
    let moe_ff = 160usize; // non-128-multiple (5 blocks) exercising BK=128 remainder path!
    let gu_f32 = lcg_vec(820, n_exp * 2 * moe_ff * hidden, 0.08);
    let dn_f32 = lcg_vec(821, n_exp * hidden * moe_ff, 0.08);
    let gu_raw = quantize_matrix(QuantType::Q4_0, &gu_f32, n_exp * 2 * moe_ff, hidden);
    let dn_raw = quantize_matrix(QuantType::Q4_0, &dn_f32, n_exp * hidden, moe_ff);
    let gu_deq = dequant_matrix(QuantType::Q4_0, &gu_raw, n_exp * 2 * moe_ff, hidden);
    let dn_deq = dequant_matrix(QuantType::Q4_0, &dn_raw, n_exp * hidden, moe_ff);

    let (slab, stride, g_qo, u_qo, d_qo, g_so, u_so, d_so) =
        pack_test_moe_q4_0(&gu_raw, &dn_raw, n_exp, hidden, moe_ff);
    let slab_b = dev.alloc_shared_init(&slab, None).unwrap();
    let moe_view = PackedMoeQ4_0View {
        slab: &slab_b.full_view(),
        n_experts: n_exp as u32,
        hidden_size: hidden as u32,
        moe_ff: moe_ff as u32,
        expert_slab_stride: stride as u32,
        gate_qs_off: g_qo as u32,
        up_qs_off: u_qo as u32,
        down_qs_off: d_qo as u32,
        gate_scales_off: g_so as u32,
        up_scales_off: u_so as u32,
        down_scales_off: d_so as u32,
    };

    let router_f32 = lcg_vec(822, n_exp * hidden, 0.4);
    let router_f16 = quantize_matrix(QuantType::F16, &router_f32, n_exp, hidden);
    let router_b = dev.alloc_shared_init(&router_f16, None).unwrap();
    let ginp_s_b = dev.alloc_shared_init(&lcg_vec(823, hidden, 1.0), None).unwrap();
    let dexp_s_b = dev.alloc_shared_init(&lcg_vec(824, n_exp, 1.0), None).unwrap();
    let plan_b = dev.alloc_shared_zeroed(std::mem::size_of::<MoePlan>(), None).unwrap();

    for n_tok in [1u32, 4u32, 8u32, 16u32] {
        let nt = n_tok as usize;
        let x_moe = lcg_vec(830 + n_tok as u64, nt * hidden, 0.6);
        let x_moe_b = dev.alloc_shared_init(&x_moe, None).unwrap();
        let inter_b = dev.alloc_shared_zeroed(nt * top_k * moe_ff * 4, None).unwrap();
        let part_b = dev.alloc_shared_zeroed(nt * top_k * hidden * 4, None).unwrap();

        let cmd = CommandBatch::begin(&dev, None, None).unwrap();
        kernels
            .moe_router_and_plan_packed(
                &cmd, QuantType::F16, &x_moe_b.full_view(), &router_b.full_view(),
                &ginp_s_b.full_view(), &dexp_s_b.full_view(), &plan_b,
                hidden as u32, n_exp as u32, top_k as u32, n_tok, moe_ff as u32, 1e-6,
            )
            .unwrap();
        cmd.memory_barrier_buffers();
        kernels
            .moe_gu_grouped_packed(&cmd, &x_moe_b.full_view(), moe_view, &plan_b, &inter_b, top_k as u32, n_tok)
            .unwrap();
        cmd.memory_barrier_buffers();
        kernels
            .moe_down_grouped_packed(&cmd, &inter_b.full_view(), moe_view, &plan_b, &part_b, top_k as u32, n_tok)
            .unwrap();
        cmd.commit_and_wait().unwrap();

        let plan_cpu = plan_b.read_vec::<MoePlan>(1)[0];
        let got_part = part_b.read_vec::<f32>(nt * top_k * hidden);
        for a in 0..plan_cpu.num_active as usize {
            let e = plan_cpu.active_expert_ids[a] as usize;
            let cnt = plan_cpu.expert_tok_counts[a] as usize;
            for j in 0..cnt {
                let idx = a * MOE_PLAN_MAX_TOKENS + j;
                let t = plan_cpu.expert_tok_indices[idx] as usize;
                let ks = plan_cpu.expert_tok_kslot[idx] as usize;
                let w = plan_cpu.expert_tok_weights[idx];
                let slot = t * top_k + ks;
                let mut inter = vec![0.0f32; moe_ff];
                for (r, slot_inter) in inter.iter_mut().enumerate() {
                    let g_off = (e * 2 * moe_ff + r) * hidden;
                    let u_off = (e * 2 * moe_ff + moe_ff + r) * hidden;
                    let gv: f32 = (0..hidden).map(|c| gu_deq[g_off + c] * x_moe[t * hidden + c]).sum();
                    let uv: f32 = (0..hidden).map(|c| gu_deq[u_off + c] * x_moe[t * hidden + c]).sum();
                    *slot_inter = gelu_tanh(gv) * uv;
                }
                for r in 0..hidden {
                    let d_off = (e * hidden + r) * moe_ff;
                    let dv: f32 = (0..moe_ff).map(|c| dn_deq[d_off + c] * inter[c]).sum();
                    assert!((got_part[slot * hidden + r] - dv * w).abs() < 5e-3, "packed moe nt={n_tok} slot={slot} r={r}");
                }
            }
        }
    }

    let nt_pf = 84usize;
    let x_pf = lcg_vec(840, nt_pf * hidden, 0.5);
    let ao_pf = lcg_vec(841, nt_pf * hidden, 0.5);
    let x_pf_b = dev.alloc_shared_init(&x_pf, None).unwrap();
    let ao_pf_b = dev.alloc_shared_init(&ao_pf, None).unwrap();
    let te_b = dev.alloc_shared_zeroed(nt_pf * top_k * 4, None).unwrap();
    let tw_b = dev.alloc_shared_zeroed(nt_pf * top_k * 4, None).unwrap();
    let pp_b = dev.alloc_shared_zeroed(std::mem::size_of::<MoePrefillPlan>(), None).unwrap();
    let ib_b = dev.alloc_shared_zeroed(nt_pf * top_k * moe_ff * 4, None).unwrap();
    let pt_packed_b = dev.alloc_shared_zeroed(nt_pf * top_k * hidden * 4, None).unwrap();
    let pt_raw_b = dev.alloc_shared_zeroed(nt_pf * top_k * hidden * 4, None).unwrap();
    let gu_raw_b = dev.alloc_shared_init(&gu_raw, None).unwrap();
    let dn_raw_b = dev.alloc_shared_init(&dn_raw, None).unwrap();

    let cmd = CommandBatch::begin(&dev, None, None).unwrap();
    kernels
        .moe_prefill_forward_packed(
            &cmd, QuantType::F16, &ao_pf_b.full_view(), &x_pf_b.full_view(), &router_b.full_view(),
            &ginp_s_b.full_view(), &dexp_s_b.full_view(), moe_view, &te_b, &tw_b, &pp_b, &ib_b, &pt_packed_b,
            nt_pf as u32, top_k as u32, 1e-6,
        )
        .unwrap();
    cmd.memory_barrier_buffers();
    kernels
        .moe_prefill_forward(
            &cmd, QuantType::F16, QuantType::Q4_0, QuantType::Q4_0, false,
            &ao_pf_b.full_view(), &x_pf_b.full_view(), &router_b.full_view(),
            &ginp_s_b.full_view(), &dexp_s_b.full_view(), &gu_raw_b.full_view(), None, &dn_raw_b.full_view(),
            &te_b, &tw_b, &pp_b, &ib_b, &pt_raw_b, hidden as u32, moe_ff as u32, n_exp as u32, top_k as u32, nt_pf as u32, 1e-6,
        )
        .unwrap();
    cmd.commit_and_wait().unwrap();
    let got_pf0 = pt_packed_b.read_vec::<f32>(nt_pf * top_k * hidden);
    let got_raw0 = pt_raw_b.read_vec::<f32>(nt_pf * top_k * hidden);
    let diff0 = max_abs_diff(&got_pf0, &got_raw0);
    assert!(
        diff0 < 5e-3,
        "moe_prefill_forward_packed mismatch max_diff={diff0}, first={:?} vs {:?}",
        &got_pf0[..8],
        &got_raw0[..8]
    );

    // Force exact m_cnt buckets (1, 5, 13, 25, 40) across moe_prefill_gu_packed + moe_prefill_down_packed
    let mut forced_exp = vec![0u32; nt_pf * top_k];
    let mut forced_w = vec![0.5f32; nt_pf * top_k];
    let mut cur = 0usize;
    for &(exp, cnt) in &[(0u32, 40usize), (1, 25), (2, 13), (3, 5), (4, 1), (5, 32), (6, 32), (7, 20)] {
        for j in 0..cnt {
            forced_exp[cur] = exp;
            forced_w[cur] = 0.25 + ((j % 4) as f32) * 0.1;
            cur += 1;
        }
    }
    assert_eq!(cur, nt_pf * top_k);
    te_b.write_slice(0, &forced_exp);
    tw_b.write_slice(0, &forced_w);
    let rp_pf = loopy_metal::MoePrefillRouterParams {
        hidden_size: hidden as u32,
        n_experts: n_exp as u32,
        top_k: top_k as u32,
        n_tok: nt_pf as u32,
        moe_ff: moe_ff as u32,
        eps: 1e-6,
        _pad0: 0,
        _pad1: 0,
    };
    let gp_pf = loopy_metal::PackedMoeGroupedParams {
        hidden_size: hidden as u32,
        moe_ff: moe_ff as u32,
        top_k: top_k as u32,
        n_tok: nt_pf as u32,
        expert_slab_stride: stride as u32,
        gate_qs_off: g_qo as u32,
        up_qs_off: u_qo as u32,
        down_qs_off: d_qo as u32,
        gate_scales_off: g_so as u32,
        up_scales_off: u_so as u32,
        down_scales_off: d_so as u32,
        _pad: 0,
    };
    let p_build = cache.get_pipeline(PipelineKey::simple(ShaderSuite::Prefill, "moe_prefill_build_tiles")).unwrap();
    let p_gu_pk = cache.get_pipeline(PipelineKey::simple(ShaderSuite::Prefill, "moe_prefill_gu_packed")).unwrap();
    let p_dn_pk = cache.get_pipeline(PipelineKey::simple(ShaderSuite::Prefill, "moe_prefill_down_packed")).unwrap();
    let cmd = CommandBatch::begin(&dev, None, None).unwrap();
    cmd.set_pipeline(&p_build);
    cmd.set_buffer(0, &te_b, 0);
    cmd.set_buffer(1, &tw_b, 0);
    cmd.set_buffer(2, &pp_b, 0);
    cmd.set_bytes(3, &rp_pf);
    cmd.dispatch_threadgroups([1, 1, 1], [256, 1, 1]);
    cmd.memory_barrier_buffers();
    cmd.set_pipeline(&p_gu_pk);
    cmd.set_view(0, &x_pf_b.full_view());
    cmd.set_view(1, &slab_b.full_view());
    cmd.set_buffer(2, &pp_b, 0);
    cmd.set_buffer(3, &ib_b, 0);
    cmd.set_bytes(4, &gp_pf);
    cmd.dispatch_indirect(&pp_b, 0, [256, 1, 1]);
    cmd.memory_barrier_buffers();
    cmd.set_pipeline(&p_dn_pk);
    cmd.set_buffer(0, &ib_b, 0);
    cmd.set_view(1, &slab_b.full_view());
    cmd.set_buffer(2, &pp_b, 0);
    cmd.set_buffer(3, &pt_packed_b, 0);
    cmd.set_bytes(4, &gp_pf);
    cmd.dispatch_indirect(&pp_b, 16, [256, 1, 1]);
    cmd.commit_and_wait().unwrap();

    let got_pf = pt_packed_b.read_vec::<f32>(nt_pf * top_k * hidden);
    for idx in 0..nt_pf * top_k {
        let e = forced_exp[idx] as usize;
        let w = forced_w[idx];
        let t = idx / top_k;
        let mut inter = vec![0.0f32; moe_ff];
        for (r, slot_inter) in inter.iter_mut().enumerate() {
            let g_off = (e * 2 * moe_ff + r) * hidden;
            let u_off = (e * 2 * moe_ff + moe_ff + r) * hidden;
            let gv: f32 = (0..hidden).map(|c| gu_deq[g_off + c] * x_pf[t * hidden + c]).sum();
            let uv: f32 = (0..hidden).map(|c| gu_deq[u_off + c] * x_pf[t * hidden + c]).sum();
            *slot_inter = gelu_tanh(gv) * uv;
        }
        for r in 0..hidden {
            let d_off = (e * hidden + r) * moe_ff;
            let dv: f32 = (0..moe_ff).map(|c| dn_deq[d_off + c] * inter[c]).sum();
            assert!((got_pf[idx * hidden + r] - dv * w).abs() < 5e-3, "forced bucket prefill idx={idx} r={r}");
        }
    }

    // Forced grouped MoE packed cnt=1, 2, 3, 4, 8, 16 coverage (with moe_ff=160 remainder)
    {
        let f_nt = 16usize;
        let f_topk = 4usize;
        let x_f = lcg_vec(845, f_nt * hidden, 0.5);
        let x_fb = dev.alloc_shared_init(&x_f, None).unwrap();
        let inter_fb = dev.alloc_shared_zeroed(f_nt * f_topk * moe_ff * 4, None).unwrap();
        let part_fb = dev.alloc_shared_zeroed(f_nt * f_topk * hidden * 4, None).unwrap();
        let mut f_plan = unsafe { std::mem::zeroed::<MoePlan>() };
        let counts = [1usize, 2, 3, 4, 8, 16];
        f_plan.num_active = counts.len() as u32;
        f_plan.n_tok = f_nt as u32;
        f_plan.top_k = f_topk as u32;
        f_plan.gu_dispatch.threadgroups_x = (moe_ff as u32).div_ceil(32);
        f_plan.gu_dispatch.threadgroups_y = f_plan.num_active;
        f_plan.gu_dispatch.threadgroups_z = 1;
        f_plan.down_dispatch.threadgroups_x = (hidden as u32).div_ceil(32);
        f_plan.down_dispatch.threadgroups_y = f_plan.num_active;
        f_plan.down_dispatch.threadgroups_z = 1;
        let mut flat_slot = 0usize;
        for (a, &cnt) in counts.iter().enumerate() {
            f_plan.active_expert_ids[a] = (a % n_exp) as u32;
            f_plan.expert_tok_counts[a] = cnt as u32;
            for j in 0..cnt {
                let idx = a * MOE_PLAN_MAX_TOKENS + j;
                f_plan.expert_tok_indices[idx] = (flat_slot / f_topk) as u32;
                f_plan.expert_tok_kslot[idx] = (flat_slot % f_topk) as u32;
                f_plan.expert_tok_weights[idx] = 0.25 + (j as f32) * 0.02;
                flat_slot += 1;
            }
        }
        plan_b.write_slice(0, &[f_plan]);
        let cmd = CommandBatch::begin(&dev, None, None).unwrap();
        kernels.moe_gu_grouped_packed(&cmd, &x_fb.full_view(), moe_view, &plan_b, &inter_fb, f_topk as u32, f_nt as u32).unwrap();
        cmd.memory_barrier_buffers();
        kernels.moe_down_grouped_packed(&cmd, &inter_fb.full_view(), moe_view, &plan_b, &part_fb, f_topk as u32, f_nt as u32).unwrap();
        cmd.commit_and_wait().unwrap();
        let got_fpart = part_fb.read_vec::<f32>(f_nt * f_topk * hidden);
        for (a, &cnt) in counts.iter().enumerate() {
            let e = f_plan.active_expert_ids[a] as usize;
            for j in 0..cnt {
                let idx = a * MOE_PLAN_MAX_TOKENS + j;
                let t = f_plan.expert_tok_indices[idx] as usize;
                let ks = f_plan.expert_tok_kslot[idx] as usize;
                let w = f_plan.expert_tok_weights[idx];
                let slot = t * f_topk + ks;
                let mut inter = vec![0.0f32; moe_ff];
                for (r, slot_inter) in inter.iter_mut().enumerate() {
                    let g_off = (e * 2 * moe_ff + r) * hidden;
                    let u_off = (e * 2 * moe_ff + moe_ff + r) * hidden;
                    let gv: f32 = (0..hidden).map(|c| gu_deq[g_off + c] * x_f[t * hidden + c]).sum();
                    let uv: f32 = (0..hidden).map(|c| gu_deq[u_off + c] * x_f[t * hidden + c]).sum();
                    *slot_inter = gelu_tanh(gv) * uv;
                }
                for r in 0..hidden {
                    let d_off = (e * hidden + r) * moe_ff;
                    let dv: f32 = (0..moe_ff).map(|c| dn_deq[d_off + c] * inter[c]).sum();
                    let got = got_fpart[slot * hidden + r];
                    assert!((got - dv * w).abs() < 5e-3, "forced cnt={cnt} j={j} r={r} got={got} ref={}", dv * w);
                }
            }
        }
    }

    // 512-token MoE prefill parity + multi-tile m_cnt >= 64 buckets (64 + remainder)
    {
        let nt_512 = 512usize;
        let x512 = lcg_vec(846, nt_512 * hidden, 0.45);
        let x512_b = dev.alloc_shared_init(&x512, None).unwrap();
        let te512 = dev.alloc_shared_zeroed(nt_512 * 4, None).unwrap();
        let tw512 = dev.alloc_shared_zeroed(nt_512 * 4, None).unwrap();
        let ib512 = dev.alloc_shared_zeroed(nt_512 * moe_ff * 4, None).unwrap();
        let pt512 = dev.alloc_shared_zeroed(nt_512 * hidden * 4, None).unwrap();
        let mut f_exp = vec![0u32; nt_512];
        let mut f_w = vec![0.3f32; nt_512];
        let mut cur = 0usize;
        for &(exp, cnt) in &[(0u32, 80usize), (1, 84), (2, 64), (3, 72), (4, 65), (5, 90), (6, 44), (7, 13)] {
            for j in 0..cnt {
                f_exp[cur] = exp;
                f_w[cur] = 0.25 + ((j % 5) as f32) * 0.08;
                cur += 1;
            }
        }
        assert_eq!(cur, nt_512);
        te512.write_slice(0, &f_exp);
        tw512.write_slice(0, &f_w);
        let rp512 = loopy_metal::MoePrefillRouterParams {
            hidden_size: hidden as u32, n_experts: n_exp as u32, top_k: 1,
            n_tok: nt_512 as u32, moe_ff: moe_ff as u32, eps: 1e-6, _pad0: 0, _pad1: 0,
        };
        let gp512 = loopy_metal::PackedMoeGroupedParams {
            hidden_size: hidden as u32, moe_ff: moe_ff as u32, top_k: 1, n_tok: nt_512 as u32,
            expert_slab_stride: stride as u32, gate_qs_off: g_qo as u32, up_qs_off: u_qo as u32,
            down_qs_off: d_qo as u32, gate_scales_off: g_so as u32, up_scales_off: u_so as u32,
            down_scales_off: d_so as u32, _pad: 0,
        };
        let cmd = CommandBatch::begin(&dev, None, None).unwrap();
        cmd.set_pipeline(&p_build);
        cmd.set_buffer(0, &te512, 0);
        cmd.set_buffer(1, &tw512, 0);
        cmd.set_buffer(2, &pp_b, 0);
        cmd.set_bytes(3, &rp512);
        cmd.dispatch_threadgroups([1, 1, 1], [256, 1, 1]);
        cmd.memory_barrier_buffers();
        cmd.set_pipeline(&p_gu_pk);
        cmd.set_view(0, &x512_b.full_view());
        cmd.set_view(1, &slab_b.full_view());
        cmd.set_buffer(2, &pp_b, 0);
        cmd.set_buffer(3, &ib512, 0);
        cmd.set_bytes(4, &gp512);
        cmd.dispatch_indirect(&pp_b, 0, [256, 1, 1]);
        cmd.memory_barrier_buffers();
        cmd.set_pipeline(&p_dn_pk);
        cmd.set_buffer(0, &ib512, 0);
        cmd.set_view(1, &slab_b.full_view());
        cmd.set_buffer(2, &pp_b, 0);
        cmd.set_buffer(3, &pt512, 0);
        cmd.set_bytes(4, &gp512);
        cmd.dispatch_indirect(&pp_b, 16, [256, 1, 1]);
        cmd.commit_and_wait().unwrap();
        let got512 = pt512.read_vec::<f32>(nt_512 * hidden);
        for t in 0..nt_512 {
            let e = f_exp[t] as usize;
            let w = f_w[t];
            let mut inter = vec![0.0f32; moe_ff];
            for (r, slot_inter) in inter.iter_mut().enumerate() {
                let g_off = (e * 2 * moe_ff + r) * hidden;
                let u_off = (e * 2 * moe_ff + moe_ff + r) * hidden;
                let gv: f32 = (0..hidden).map(|c| gu_deq[g_off + c] * x512[t * hidden + c]).sum();
                let uv: f32 = (0..hidden).map(|c| gu_deq[u_off + c] * x512[t * hidden + c]).sum();
                *slot_inter = gelu_tanh(gv) * uv;
            }
            for r in 0..hidden {
                let d_off = (e * hidden + r) * moe_ff;
                let dv: f32 = (0..moe_ff).map(|c| dn_deq[d_off + c] * inter[c]).sum();
                assert!((got512[t * hidden + r] - dv * w).abs() < 5e-3, "512 multi-tile t={t} r={r}");
            }
        }
    }

    let vocab_q6 = 131usize;
    let h_q6 = 512usize;
    let q6_raw = quantize_matrix(QuantType::Q6K, &lcg_vec(850, vocab_q6 * h_q6, 0.45), vocab_q6, h_q6);
    let q6_deq = dequant_matrix(QuantType::Q6K, &q6_raw, vocab_q6, h_q6);
    let (ql, qh, q6_sc, q6_d) = pack_test_q6_k(&q6_raw, vocab_q6, h_q6);
    let ql_b = dev.alloc_shared_init(&ql, None).unwrap();
    let qh_b = dev.alloc_shared_init(&qh, None).unwrap();
    let q6_sc_b = dev.alloc_shared_init(&q6_sc, None).unwrap();
    let q6_d_b = dev.alloc_shared_init(&q6_d, None).unwrap();
    let pk6 = PackedQ6KView {
        ql: &ql_b.full_view(),
        qh: &qh_b.full_view(),
        scales: &q6_sc_b.full_view(),
        d: &q6_d_b.full_view(),
        n_rows: vocab_q6 as u32,
        n_cols: h_q6 as u32,
    };

    let n_groups = (vocab_q6 as u32).div_ceil(LM_PACKED_ROWS_PER_TG) as usize;
    for nt in [1u32, 2u32, 3u32, 4u32, 8u32, 12u32, 16u32] {
        let h_in = lcg_vec(860 + nt as u64, (nt as usize) * h_q6, 0.8);
        let h_in_b = dev.alloc_shared_init(&h_in, None).unwrap();
        let pv = dev.alloc_shared_zeroed((nt as usize) * n_groups * 4, None).unwrap();
        let pi = dev.alloc_shared_zeroed((nt as usize) * n_groups * 4, None).unwrap();
        let out_t = dev.alloc_shared_zeroed((nt as usize) * 4, None).unwrap();
        let hist = dev.alloc_shared_zeroed((nt as usize) * 4, None).unwrap();
        let next_t = dev.alloc_shared_zeroed((nt as usize) * 4, None).unwrap();
        let step_p = dev.alloc_shared_init(&[7u32], None).unwrap();

        let cmd = CommandBatch::begin(&dev, None, None).unwrap();
        kernels.lm_head_argmax_packed_q6_k(&cmd, pk6, &h_in_b.full_view(), &pv, &pi, &out_t, nt).unwrap();
        cmd.memory_barrier_buffers();
        kernels
            .lm_head_argmax_packed_q6_k_append(&cmd, pk6, &h_in_b.full_view(), &pv, &pi, &hist, &next_t, &step_p, nt, 7, true)
            .unwrap();
        cmd.commit_and_wait().unwrap();

        let got_t = out_t.read_vec::<u32>(nt as usize);
        let got_h = hist.read_vec::<u32>(nt as usize);
        assert_eq!(step_p.read_vec::<u32>(1)[0], 7 + nt);
        for t in 0..nt as usize {
            let mut bv = f32::NEG_INFINITY;
            let mut bi = 0u32;
            for r in 0..vocab_q6 {
                let dv: f32 = (0..h_q6).map(|c| q6_deq[r * h_q6 + c] * h_in[t * h_q6 + c]).sum();
                if dv > bv { bv = dv; bi = r as u32; }
            }
            assert_eq!(got_t[t], bi, "packed q6k nt={nt} t={t}");
            assert_eq!(got_h[t], bi, "packed q6k append nt={nt} t={t}");
        }
    }

    // Exercise multi-chunk stage1 (chunk_cap=2048/1024) and stage1_mma (nt=12, 16) at Gemma 4 hidden=2816.
    let vocab_big = 67usize;
    let h_big = 2816usize;
    let q6b_raw = quantize_matrix(QuantType::Q6K, &lcg_vec(870, vocab_big * h_big, 0.35), vocab_big, h_big);
    let q6b_deq = dequant_matrix(QuantType::Q6K, &q6b_raw, vocab_big, h_big);
    let (qlb, qhb, scb, db) = pack_test_q6_k(&q6b_raw, vocab_big, h_big);
    let qlb_b = dev.alloc_shared_init(&qlb, None).unwrap();
    let qhb_b = dev.alloc_shared_init(&qhb, None).unwrap();
    let scb_b = dev.alloc_shared_init(&scb, None).unwrap();
    let db_b = dev.alloc_shared_init(&db, None).unwrap();
    let pk6_big = PackedQ6KView {
        ql: &qlb_b.full_view(),
        qh: &qhb_b.full_view(),
        scales: &scb_b.full_view(),
        d: &db_b.full_view(),
        n_rows: vocab_big as u32,
        n_cols: h_big as u32,
    };
    let n_groups_big = (vocab_big as u32).div_ceil(LM_PACKED_ROWS_PER_TG) as usize;
    for nt in [1u32, 2u32, 4u32, 8u32, 16u32] {
        let h_in = lcg_vec(880 + nt as u64, (nt as usize) * h_big, 0.6);
        let h_in_b = dev.alloc_shared_init(&h_in, None).unwrap();
        let pv = dev.alloc_shared_zeroed((nt as usize) * n_groups_big * 4, None).unwrap();
        let pi = dev.alloc_shared_zeroed((nt as usize) * n_groups_big * 4, None).unwrap();
        let out_t = dev.alloc_shared_zeroed((nt as usize) * 4, None).unwrap();
        let cmd = CommandBatch::begin(&dev, None, None).unwrap();
        kernels.lm_head_argmax_packed_q6_k(&cmd, pk6_big, &h_in_b.full_view(), &pv, &pi, &out_t, nt).unwrap();
        cmd.commit_and_wait().unwrap();
        let got_t = out_t.read_vec::<u32>(nt as usize);
        for t in 0..nt as usize {
            let mut bv = f32::NEG_INFINITY;
            let mut bi = 0u32;
            for r in 0..vocab_big {
                let dv: f32 = (0..h_big).map(|c| q6b_deq[r * h_big + c] * h_in[t * h_big + c]).sum();
                if dv > bv { bv = dv; bi = r as u32; }
            }
            assert_eq!(got_t[t], bi, "packed q6k h=2816 nt={nt} t={t}");
        }
    }
}

#[test]
#[ignore = "bandwidth microbenchmark; run with cargo test -p loopy-metal --release -- --ignored --nocapture bench_bw"]
fn bench_bw() {
    let (dev, cache, kernels) = setup();
    cache.precompile_all().unwrap();
    println!("Device: {} | maxBufferLength: {} | recommendedMaxWorkingSet: {}",
        dev.name(), dev.max_buffer_length(), dev.recommended_max_working_set_size());

    // 1. Q4_0 GEMV on 415 MB matrix ([2816, 262144])
    {
        let cols = 2816usize;
        let rows = 262144usize;
        let row_bytes = QuantType::Q4_0.row_bytes(cols);
        let bytes = rows * row_bytes;
        let w = dev.alloc_shared(bytes, Some("q4_w")).unwrap();
        unsafe { std::ptr::write_bytes(w.contents_ptr(), 0x55, bytes); }
        let x = dev.alloc_shared_init(&vec![0.1f32; cols], Some("q4_x")).unwrap();
        let y = dev.alloc_shared_zeroed(rows * 4, Some("q4_y")).unwrap();

        let rs = dev.new_residency_set(4, Some("bench_rs")).unwrap();
        rs.add_buffers([&*w, &*x, &*y]);
        rs.commit_and_pin();

        let mut best_ms = f64::MAX;
        for it in 0..8 {
            let cmd = CommandBatch::begin(&dev, Some(&rs), None).unwrap();
            kernels
                .linear_forward(&cmd, QuantType::Q4_0, &w.full_view(), &x.full_view(), &y.full_view(), rows as u32, cols as u32, 1)
                .unwrap();
            let (timing, _) = cmd.commit_and_wait().unwrap();
            if it >= 2 {
                best_ms = best_ms.min(timing.gpu_ms);
            }
        }
        let gbs = (bytes as f64) / (best_ms * 1e-3) / 1e9;
        println!("Q4_0 GEMV ({:.1} MB): best_gpu_ms={best_ms:.3} -> {gbs:.1} GB/s", bytes as f64 / 1e6);

        let x4 = dev.alloc_shared_init(&vec![0.1f32; 4 * cols], Some("q4_x4")).unwrap();
        let y4 = dev.alloc_shared_zeroed(4 * rows * 4, Some("q4_y4")).unwrap();
        rs.add_buffers([&*x4, &*y4]);
        rs.commit_and_pin();
        let mut best_4_ms = f64::MAX;
        for it in 0..8 {
            let cmd = CommandBatch::begin(&dev, Some(&rs), None).unwrap();
            kernels
                .linear_forward(&cmd, QuantType::Q4_0, &w.full_view(), &x4.full_view(), &y4.full_view(), rows as u32, cols as u32, 4)
                .unwrap();
            let (timing, _) = cmd.commit_and_wait().unwrap();
            if it >= 2 {
                best_4_ms = best_4_ms.min(timing.gpu_ms);
            }
        }
        let gbs4 = (bytes as f64) / (best_4_ms * 1e-3) / 1e9;
        println!("Q4_0 GEMV n_tok=4 ({:.1} MB weights): best_gpu_ms={best_4_ms:.3} -> {gbs4:.1} GB/s", bytes as f64 / 1e6);

        let mut best_pf4_ms = f64::MAX;
        for it in 0..8 {
            let cmd = CommandBatch::begin(&dev, Some(&rs), None).unwrap();
            kernels
                .prefill_gemm(&cmd, QuantType::Q4_0, &w.full_view(), &x4.full_view(), &y4.full_view(), rows as u32, cols as u32, 4)
                .unwrap();
            let (timing, _) = cmd.commit_and_wait().unwrap();
            if it >= 2 {
                best_pf4_ms = best_pf4_ms.min(timing.gpu_ms);
            }
        }
        let gbspf4 = (bytes as f64) / (best_pf4_ms * 1e-3) / 1e9;
        println!("Q4_0 prefill_gemm n_tok=4 ({:.1} MB weights): best_gpu_ms={best_pf4_ms:.3} -> {gbspf4:.1} GB/s", bytes as f64 / 1e6);

        let pso_vgemm = cache.get_pipeline(PipelineKey { suite: ShaderSuite::Prefill, fn_name: "verify_gemm_ntok8", quant_type: QuantType::Q4_0, ..Default::default() }).unwrap();
        let gp = PrefillGemmParams { n_tok: 4, n_rows: rows as u32, n_cols: cols as u32, _pad: 0 };
        let mut best_vg4_ms = f64::MAX;
        for it in 0..8 {
            let cmd = CommandBatch::begin(&dev, Some(&rs), None).unwrap();
            cmd.set_pipeline(&pso_vgemm);
            cmd.set_view(0, &w.full_view());
            cmd.set_view(1, &x4.full_view());
            cmd.set_view(2, &y4.full_view());
            cmd.set_bytes(3, &gp);
            cmd.dispatch_threadgroups([(rows as u32).div_ceil(32), 1, 1], [128, 1, 1]);
            let (timing, _) = cmd.commit_and_wait().unwrap();
            if it >= 2 { best_vg4_ms = best_vg4_ms.min(timing.gpu_ms); }
        }
        println!("Q4_0 verify_gemm_ntok8 n_tok=4: best_gpu_ms={best_vg4_ms:.3} -> {:.1} GB/s", (bytes as f64) / (best_vg4_ms * 1e-3) / 1e9);

        let pso_hsx = cache.get_pipeline(PipelineKey { suite: ShaderSuite::Quant, fn_name: "quant_gemv_ntok_hsx", quant_type: QuantType::Q4_0, n_tok: 4, ..Default::default() }).unwrap();
        let qgp = QuantGemvParams { n_rows: rows as u32, n_cols: cols as u32, n_tok: 4, _pad: 0 };
        let mut best_hsx4_ms = f64::MAX;
        for it in 0..8 {
            let cmd = CommandBatch::begin(&dev, Some(&rs), None).unwrap();
            cmd.set_pipeline(&pso_hsx);
            cmd.set_view(0, &w.full_view());
            cmd.set_view(1, &x4.full_view());
            cmd.set_view(2, &y4.full_view());
            cmd.set_bytes(3, &qgp);
            cmd.set_threadgroup_memory(0, 4 * 2048 * 2);
            cmd.dispatch_threadgroups([(rows as u32).div_ceil(16), 1, 1], [256, 1, 1]);
            let (timing, _) = cmd.commit_and_wait().unwrap();
            if it >= 2 { best_hsx4_ms = best_hsx4_ms.min(timing.gpu_ms); }
        }
        println!("Q4_0 quant_gemv_ntok_hsx n_tok=4: best_gpu_ms={best_hsx4_ms:.3} -> {:.1} GB/s", (bytes as f64) / (best_hsx4_ms * 1e-3) / 1e9);

        let nb = cols / 32;
        let rt = rows.div_ceil(4);
        let pk_qs = dev.alloc_shared(rt * nb * 64, Some("pk_qs")).unwrap();
        let pk_sc = dev.alloc_shared(rt * nb * 8, Some("pk_sc")).unwrap();
        unsafe {
            std::ptr::write_bytes(pk_qs.contents_ptr(), 0x55, pk_qs.len());
            std::ptr::write_bytes(pk_sc.contents_ptr(), 0x3C, pk_sc.len());
        }
        let pk_bytes = (pk_qs.len() + pk_sc.len()) as f64;
        let pk_v = PackedQ4_0View { qs: &pk_qs.full_view(), scales: &pk_sc.full_view(), n_rows: rows as u32, n_cols: cols as u32 };
        let x8 = dev.alloc_shared_init(&vec![0.1f32; 8 * cols], Some("pk_x8")).unwrap();
        let y8 = dev.alloc_shared_zeroed(8 * rows * 4, Some("pk_y8")).unwrap();
        rs.add_buffers([&*pk_qs, &*pk_sc, &*x8, &*y8]);
        rs.commit_and_pin();
        for (nt, xb, yb) in [(1u32, &x, &y), (4u32, &x4, &y4), (8u32, &x8, &y8)] {
            let mut best_pk = f64::MAX;
            for it in 0..8 {
                let cmd = CommandBatch::begin(&dev, Some(&rs), None).unwrap();
                kernels.linear_packed_q4_0(&cmd, pk_v, &xb.full_view(), &yb.full_view(), nt).unwrap();
                let (timing, _) = cmd.commit_and_wait().unwrap();
                if it >= 2 { best_pk = best_pk.min(timing.gpu_ms); }
            }
            println!("LoopyQ4_0 packed n_tok={nt} ({:.1} MB): best_gpu_ms={best_pk:.3} -> {:.1} GB/s", pk_bytes / 1e6, pk_bytes / (best_pk * 1e-3) / 1e9);
        }
        for (label, fp16_sx) in [("LoopyQ4_0 ntok_hsx n_tok=4", true), ("LoopyQ4_0 ntok_fsx n_tok=4", false)] {
            let mut best_ms = f64::MAX;
            for it in 0..8 {
                let cmd = CommandBatch::begin(&dev, Some(&rs), None).unwrap();
                kernels.quant_packed_gemv_ntok_q4_0(&cmd, pk_v, &x4.full_view(), &y4.full_view(), 4, fp16_sx).unwrap();
                let (timing, _) = cmd.commit_and_wait().unwrap();
                if it >= 2 { best_ms = best_ms.min(timing.gpu_ms); }
            }
            println!("{label}: best_gpu_ms={best_ms:.3} -> {:.1} GB/s", pk_bytes / (best_ms * 1e-3) / 1e9);
        }

        let q2_bytes = rows * QuantType::Q2K.row_bytes(cols);
        let w_q2 = dev.alloc_shared(q2_bytes, Some("q2_w")).unwrap();
        unsafe { std::ptr::write_bytes(w_q2.contents_ptr(), 0x33, q2_bytes); }
        rs.add_buffer(&w_q2);
        rs.commit_and_pin();
        for (nt, xb, yb) in [(1u32, &x, &y), (4u32, &x4, &y4)] {
            let mut best_q2 = f64::MAX;
            for it in 0..8 {
                let cmd = CommandBatch::begin(&dev, Some(&rs), None).unwrap();
                kernels.linear_forward(&cmd, QuantType::Q2K, &w_q2.full_view(), &xb.full_view(), &yb.full_view(), rows as u32, cols as u32, nt).unwrap();
                let (timing, _) = cmd.commit_and_wait().unwrap();
                if it >= 2 { best_q2 = best_q2.min(timing.gpu_ms); }
            }
            println!("Q2_K GEMV n_tok={nt} ({:.1} MB): best_gpu_ms={best_q2:.3} -> {:.1} GB/s", q2_bytes as f64 / 1e6, (q2_bytes as f64) / (best_q2 * 1e-3) / 1e9);
        }
    }

    // 2. Q4_0 Grouped MoE across 8 distinct active experts (simulate 128-expert bank >= 48MB SLC)
    {
        let hidden = 2816usize;
        let moe_ff = 704usize;
        let n_experts = 128usize;
        let top_k = 8usize;
        let gu_rb = QuantType::Q4_0.row_bytes(hidden);
        let dn_rb = QuantType::Q4_0.row_bytes(moe_ff);
        let gu_bytes = n_experts * 2 * moe_ff * gu_rb;
        let dn_bytes = n_experts * hidden * dn_rb;

        let gu_w = dev.alloc_shared(gu_bytes, Some("moe_gu")).unwrap();
        let dn_w = dev.alloc_shared(dn_bytes, Some("moe_dn")).unwrap();
        unsafe {
            std::ptr::write_bytes(gu_w.contents_ptr(), 0x55, gu_bytes);
            std::ptr::write_bytes(dn_w.contents_ptr(), 0x55, dn_bytes);
        }
        let x_moe = dev.alloc_shared_init(&vec![0.1f32; hidden], None).unwrap();
        let inter = dev.alloc_shared_zeroed(top_k * moe_ff * 4, None).unwrap();
        let partial = dev.alloc_shared_zeroed(top_k * hidden * 4, None).unwrap();
        let plan_buf = dev.alloc_shared_zeroed(std::mem::size_of::<MoePlan>(), None).unwrap();

        let rs = dev.new_residency_set(8, Some("moe_rs")).unwrap();
        rs.add_buffers([&*gu_w, &*dn_w, &*x_moe, &*inter, &*partial, &*plan_buf]);
        rs.commit_and_pin();

        let active_bytes = 8 * (2 * moe_ff * gu_rb + hidden * dn_rb);
        let mut best_ms = f64::MAX;
        for it in 0..20 {
            // Rotate 8 active experts across the 128-expert pool each iteration to defeat SLC caching
            let mut plan = unsafe { std::mem::zeroed::<MoePlan>() };
            plan.num_active = 8;
            plan.n_tok = 1;
            plan.top_k = 8;
            plan.gu_dispatch.threadgroups_x = (moe_ff as u32).div_ceil(4);
            plan.gu_dispatch.threadgroups_y = 8;
            plan.gu_dispatch.threadgroups_z = 1;
            plan.down_dispatch.threadgroups_x = (hidden as u32).div_ceil(8);
            plan.down_dispatch.threadgroups_y = 8;
            plan.down_dispatch.threadgroups_z = 1;
            for a in 0..8 {
                plan.active_expert_ids[a] = ((it * 8 + a) % n_experts) as u32;
                plan.expert_tok_counts[a] = 1;
                plan.expert_tok_indices[a * MOE_PLAN_MAX_TOKENS] = 0;
                plan.expert_tok_kslot[a * MOE_PLAN_MAX_TOKENS] = a as u32;
                plan.expert_tok_weights[a * MOE_PLAN_MAX_TOKENS] = 0.125;
            }
            plan_buf.write_slice(0, &[plan]);

            let cmd = CommandBatch::begin(&dev, Some(&rs), None).unwrap();
            kernels
                .moe_gu_grouped(&cmd, QuantType::Q4_0, false, &x_moe.full_view(), &gu_w.full_view(), None, &plan_buf, &inter, hidden as u32, moe_ff as u32, 8, 1)
                .unwrap();
            kernels
                .moe_down_grouped(&cmd, QuantType::Q4_0, &inter, &dn_w.full_view(), &plan_buf, &partial, hidden as u32, moe_ff as u32, 8, 1)
                .unwrap();
            let (timing, _) = cmd.commit_and_wait().unwrap();
            if it >= 4 {
                best_ms = best_ms.min(timing.gpu_ms);
            }
        }
        let gbs = (active_bytes as f64) / (best_ms * 1e-3) / 1e9;
        println!("Q4_0 Grouped MoE 1-layer (8 active experts, {:.1} MB): best_gpu_ms={best_ms:.3} -> {gbs:.1} GB/s", active_bytes as f64 / 1e6);

        // 30-layer back-to-back MoE pass (matches full Gemma 4 26B decode inside 1 CommandBuffer)
        let plans_30: Vec<Arc<loopy_metal::MetalBuffer>> = (0..30)
            .map(|l| {
                let b = dev.alloc_shared_zeroed(std::mem::size_of::<MoePlan>(), None).unwrap();
                let mut plan = unsafe { std::mem::zeroed::<MoePlan>() };
                plan.num_active = 8;
                plan.n_tok = 1;
                plan.top_k = 8;
                plan.gu_dispatch.threadgroups_x = (moe_ff as u32).div_ceil(4);
                plan.gu_dispatch.threadgroups_y = 8;
                plan.gu_dispatch.threadgroups_z = 1;
                plan.down_dispatch.threadgroups_x = (hidden as u32).div_ceil(8);
                plan.down_dispatch.threadgroups_y = 8;
                plan.down_dispatch.threadgroups_z = 1;
                for a in 0..8 {
                    plan.active_expert_ids[a] = ((l * 13 + a * 5) % n_experts) as u32;
                    plan.expert_tok_counts[a] = 1;
                    plan.expert_tok_indices[a * MOE_PLAN_MAX_TOKENS] = 0;
                    plan.expert_tok_kslot[a * MOE_PLAN_MAX_TOKENS] = a as u32;
                    plan.expert_tok_weights[a * MOE_PLAN_MAX_TOKENS] = 0.125;
                }
                b.write_slice(0, &[plan]);
                rs.add_buffer(&b);
                b
            })
            .collect();
        rs.commit_and_pin();

        let mut best_30_ms = f64::MAX;
        for it in 0..6 {
            let cmd = CommandBatch::begin(&dev, Some(&rs), None).unwrap();
            for pb in &plans_30 {
                kernels
                    .moe_gu_grouped(&cmd, QuantType::Q4_0, false, &x_moe.full_view(), &gu_w.full_view(), None, pb, &inter, hidden as u32, moe_ff as u32, 8, 1)
                    .unwrap();
                kernels
                    .moe_down_grouped(&cmd, QuantType::Q4_0, &inter, &dn_w.full_view(), pb, &partial, hidden as u32, moe_ff as u32, 8, 1)
                    .unwrap();
            }
            let (timing, _) = cmd.commit_and_wait().unwrap();
            if it >= 2 {
                best_30_ms = best_30_ms.min(timing.gpu_ms);
            }
        }
        let total_30_bytes = 30 * active_bytes;
        let gbs_30 = (total_30_bytes as f64) / (best_30_ms * 1e-3) / 1e9;
        println!("Q4_0 Grouped MoE 30-layer ({:.1} MB): best_gpu_ms={best_30_ms:.3} -> {gbs_30:.1} GB/s", total_30_bytes as f64 / 1e6);

        let x_moe4 = dev.alloc_shared_init(&vec![0.1f32; 4 * hidden], None).unwrap();
        let inter4 = dev.alloc_shared_zeroed(4 * top_k * moe_ff * 4, None).unwrap();
        let partial4 = dev.alloc_shared_zeroed(4 * top_k * hidden * 4, None).unwrap();
        rs.add_buffers([&*x_moe4, &*inter4, &*partial4]);
        let plans_30_ntok4: Vec<Arc<loopy_metal::MetalBuffer>> = (0..30)
            .map(|l| {
                let b = dev.alloc_shared_zeroed(std::mem::size_of::<MoePlan>(), None).unwrap();
                let mut plan = unsafe { std::mem::zeroed::<MoePlan>() };
                plan.num_active = 20;
                plan.n_tok = 4;
                plan.top_k = 8;
                plan.gu_dispatch.threadgroups_x = (moe_ff as u32).div_ceil(4);
                plan.gu_dispatch.threadgroups_y = 20;
                plan.gu_dispatch.threadgroups_z = 1;
                plan.down_dispatch.threadgroups_x = (hidden as u32).div_ceil(8);
                plan.down_dispatch.threadgroups_y = 20;
                plan.down_dispatch.threadgroups_z = 1;
                for a in 0..20 {
                    plan.active_expert_ids[a] = ((l * 17 + a * 5) % n_experts) as u32;
                    let cnt = if a < 12 { 1 } else if a < 17 { 2 } else { 3 };
                    plan.expert_tok_counts[a] = cnt as u32;
                    for j in 0..cnt {
                        plan.expert_tok_indices[a * MOE_PLAN_MAX_TOKENS + j] = (j % 4) as u32;
                        plan.expert_tok_kslot[a * MOE_PLAN_MAX_TOKENS + j] = ((a + j) % 8) as u32;
                        plan.expert_tok_weights[a * MOE_PLAN_MAX_TOKENS + j] = 0.125;
                    }
                }
                b.write_slice(0, &[plan]);
                rs.add_buffer(&b);
                b
            })
            .collect();
        rs.commit_and_pin();
        let mut best_30_4_ms = f64::MAX;
        for it in 0..6 {
            let cmd = CommandBatch::begin(&dev, Some(&rs), None).unwrap();
            for pb in &plans_30_ntok4 {
                kernels
                    .moe_gu_grouped(&cmd, QuantType::Q4_0, false, &x_moe4.full_view(), &gu_w.full_view(), None, pb, &inter4, hidden as u32, moe_ff as u32, 8, 4)
                    .unwrap();
                kernels
                    .moe_down_grouped(&cmd, QuantType::Q4_0, &inter4, &dn_w.full_view(), pb, &partial4, hidden as u32, moe_ff as u32, 8, 4)
                    .unwrap();
            }
            let (timing, _) = cmd.commit_and_wait().unwrap();
            if it >= 2 {
                best_30_4_ms = best_30_4_ms.min(timing.gpu_ms);
            }
        }
        let active4_bytes = 30 * 20 * (2 * moe_ff * gu_rb + hidden * dn_rb);
        let gbs_30_4 = (active4_bytes as f64) / (best_30_4_ms * 1e-3) / 1e9;
        println!("Q4_0 Grouped MoE 30-layer n_tok=4 ({:.1} MB weights): best_gpu_ms={best_30_4_ms:.3} -> {gbs_30_4:.1} GB/s", active4_bytes as f64 / 1e6);
    }

    // 3. Q6_K LM-head [2816, 262144] (605 MB)
    {
        let cols = 2816usize;
        let rows = 262144usize;
        let row_bytes = QuantType::Q6K.row_bytes(cols);
        let bytes = rows * row_bytes;
        let w = dev.alloc_shared(bytes, Some("q6_lm")).unwrap();
        unsafe { std::ptr::write_bytes(w.contents_ptr(), 0x55, bytes); }
        let h = dev.alloc_shared_init(&vec![0.1f32; cols], None).unwrap();
        let logits = dev.alloc_shared_zeroed(rows * 4, None).unwrap();
        let n_groups = (rows as u32).div_ceil(LM_ARGMAX_ROWS_PER_TG) as usize;
        let p_vals = dev.alloc_shared_zeroed(n_groups * 4, None).unwrap();
        let p_idxs = dev.alloc_shared_zeroed(n_groups * 4, None).unwrap();
        let out_tok = dev.alloc_shared_zeroed(4, None).unwrap();

        let rs = dev.new_residency_set(8, Some("lm_rs")).unwrap();
        rs.add_buffers([&*w, &*h, &*logits, &*p_vals, &*p_idxs, &*out_tok]);
        rs.commit_and_pin();

        let mut best_logits_ms = f64::MAX;
        for it in 0..8 {
            let cmd = CommandBatch::begin(&dev, Some(&rs), None).unwrap();
            kernels
                .lm_head_logits(&cmd, QuantType::Q6K, true, &w.full_view(), &h.full_view(), &logits, rows as u32, cols as u32, 1, 30.0)
                .unwrap();
            let (timing, _) = cmd.commit_and_wait().unwrap();
            if it >= 2 {
                best_logits_ms = best_logits_ms.min(timing.gpu_ms);
            }
        }
        let gbs_logits = (bytes as f64) / (best_logits_ms * 1e-3) / 1e9;
        println!("Q6_K LM-head logits ({:.1} MB): best_gpu_ms={best_logits_ms:.3} -> {gbs_logits:.1} GB/s", bytes as f64 / 1e6);

        let mut best_argmax_ms = f64::MAX;
        for it in 0..8 {
            let cmd = CommandBatch::begin(&dev, Some(&rs), None).unwrap();
            kernels
                .lm_head_argmax(&cmd, QuantType::Q6K, &w.full_view(), &h.full_view(), &p_vals, &p_idxs, &out_tok, rows as u32, cols as u32, 1)
                .unwrap();
            let (timing, _) = cmd.commit_and_wait().unwrap();
            if it >= 2 {
                best_argmax_ms = best_argmax_ms.min(timing.gpu_ms);
            }
        }
        let gbs_argmax = (bytes as f64) / (best_argmax_ms * 1e-3) / 1e9;
        println!("Q6_K LM-head fused argmax ({:.1} MB): best_gpu_ms={best_argmax_ms:.3} -> {gbs_argmax:.1} GB/s", bytes as f64 / 1e6);

        let h4 = dev.alloc_shared_init(&vec![0.1f32; 4 * cols], None).unwrap();
        let p_vals4 = dev.alloc_shared_zeroed(4 * n_groups * 4, None).unwrap();
        let p_idxs4 = dev.alloc_shared_zeroed(4 * n_groups * 4, None).unwrap();
        let out_tok4 = dev.alloc_shared_zeroed(4 * 4, None).unwrap();
        rs.add_buffers([&*h4, &*p_vals4, &*p_idxs4, &*out_tok4]);
        rs.commit_and_pin();
        let mut best_argmax4_ms = f64::MAX;
        for it in 0..8 {
            let cmd = CommandBatch::begin(&dev, Some(&rs), None).unwrap();
            kernels
                .lm_head_argmax(&cmd, QuantType::Q6K, &w.full_view(), &h4.full_view(), &p_vals4, &p_idxs4, &out_tok4, rows as u32, cols as u32, 4)
                .unwrap();
            let (timing, _) = cmd.commit_and_wait().unwrap();
            if it >= 2 {
                best_argmax4_ms = best_argmax4_ms.min(timing.gpu_ms);
            }
        }
        let gbs_argmax4 = (bytes as f64) / (best_argmax4_ms * 1e-3) / 1e9;
        println!("Q6_K LM-head fused argmax n_tok=4 ({:.1} MB): best_gpu_ms={best_argmax4_ms:.3} -> {gbs_argmax4:.1} GB/s", bytes as f64 / 1e6);

        let logits4 = dev.alloc_shared_zeroed(4 * rows * 4, None).unwrap();
        rs.add_buffer(&logits4);
        rs.commit_and_pin();
        let pso_q6_vgemm = cache.get_pipeline(PipelineKey { suite: ShaderSuite::Prefill, fn_name: "verify_gemm_ntok8", quant_type: QuantType::Q6K, ..Default::default() }).unwrap();
        let gp6 = PrefillGemmParams { n_tok: 4, n_rows: rows as u32, n_cols: cols as u32, _pad: 0 };
        let mut best_q6_vg = f64::MAX;
        for it in 0..8 {
            let cmd = CommandBatch::begin(&dev, Some(&rs), None).unwrap();
            cmd.set_pipeline(&pso_q6_vgemm);
            cmd.set_view(0, &w.full_view());
            cmd.set_view(1, &h4.full_view());
            cmd.set_view(2, &logits4.full_view());
            cmd.set_bytes(3, &gp6);
            cmd.dispatch_threadgroups([(rows as u32).div_ceil(32), 1, 1], [128, 1, 1]);
            let (timing, _) = cmd.commit_and_wait().unwrap();
            if it >= 2 { best_q6_vg = best_q6_vg.min(timing.gpu_ms); }
        }
        println!("Q6_K verify_gemm_ntok8 n_tok=4 ({:.1} MB): best_gpu_ms={best_q6_vg:.3} -> {:.1} GB/s", bytes as f64 / 1e6, (bytes as f64) / (best_q6_vg * 1e-3) / 1e9);

        let pso_q6_hsx = cache.get_pipeline(PipelineKey { suite: ShaderSuite::Quant, fn_name: "quant_gemv_1r_ntok_hsx", quant_type: QuantType::Q6K, n_tok: 4, ..Default::default() }).unwrap();
        let qgp6 = QuantGemvParams { n_rows: rows as u32, n_cols: cols as u32, n_tok: 4, _pad: 0 };
        let mut best_q6_hsx = f64::MAX;
        for it in 0..8 {
            let cmd = CommandBatch::begin(&dev, Some(&rs), None).unwrap();
            cmd.set_pipeline(&pso_q6_hsx);
            cmd.set_view(0, &w.full_view());
            cmd.set_view(1, &h4.full_view());
            cmd.set_view(2, &logits4.full_view());
            cmd.set_bytes(3, &qgp6);
            cmd.set_threadgroup_memory(0, 4 * 2048 * 2);
            cmd.dispatch_threadgroups([(rows as u32).div_ceil(8), 1, 1], [256, 1, 1]);
            let (timing, _) = cmd.commit_and_wait().unwrap();
            if it >= 2 { best_q6_hsx = best_q6_hsx.min(timing.gpu_ms); }
        }
        println!("Q6_K quant_gemv_ntok_hsx n_tok=4 ({:.1} MB): best_gpu_ms={best_q6_hsx:.3} -> {:.1} GB/s", bytes as f64 / 1e6, (bytes as f64) / (best_q6_hsx * 1e-3) / 1e9);

        let nb6 = cols / 256;
        let rt6 = rows.div_ceil(4);
        let pk_ql = dev.alloc_shared(rt6 * nb6 * 4 * 128, Some("pk6_ql")).unwrap();
        let pk_qh = dev.alloc_shared(rt6 * nb6 * 4 * 64, Some("pk6_qh")).unwrap();
        let pk_sc = dev.alloc_shared(rt6 * nb6 * 4 * 16, Some("pk6_sc")).unwrap();
        let pk_d = dev.alloc_shared(rt6 * nb6 * 8, Some("pk6_d")).unwrap();
        let h2 = dev.alloc_shared_init(&vec![0.1f32; 2 * cols], None).unwrap();
        let h3 = dev.alloc_shared_init(&vec![0.1f32; 3 * cols], None).unwrap();
        let h8 = dev.alloc_shared_init(&vec![0.1f32; 8 * cols], None).unwrap();
        let h16 = dev.alloc_shared_init(&vec![0.1f32; 16 * cols], None).unwrap();
        let ng_pk = (rows as u32).div_ceil(LM_PACKED_ROWS_PER_TG) as usize;
        let pv_pk = dev.alloc_shared_zeroed(16 * ng_pk * 4, None).unwrap();
        let pi_pk = dev.alloc_shared_zeroed(16 * ng_pk * 4, None).unwrap();
        let ot_pk = dev.alloc_shared_zeroed(16 * 4, None).unwrap();
        rs.add_buffers([&*pk_ql, &*pk_qh, &*pk_sc, &*pk_d, &*h2, &*h3, &*h8, &*h16, &*pv_pk, &*pi_pk, &*ot_pk]);
        rs.commit_and_pin();
        let pk6_v = PackedQ6KView {
            ql: &pk_ql.full_view(),
            qh: &pk_qh.full_view(),
            scales: &pk_sc.full_view(),
            d: &pk_d.full_view(),
            n_rows: rows as u32,
            n_cols: cols as u32,
        };
        let pk6_bytes = (pk_ql.len() + pk_qh.len() + pk_sc.len() + pk_d.len()) as f64;
        for (nt, hb) in [(1u32, &h), (2u32, &h2), (3u32, &h3), (4u32, &h4), (8u32, &h8), (16u32, &h16)] {
            let mut best_pk6 = f64::MAX;
            for it in 0..8 {
                let cmd = CommandBatch::begin(&dev, Some(&rs), None).unwrap();
                kernels.lm_head_argmax_packed_q6_k(&cmd, pk6_v, &hb.full_view(), &pv_pk, &pi_pk, &ot_pk, nt).unwrap();
                let (timing, _) = cmd.commit_and_wait().unwrap();
                if it >= 2 { best_pk6 = best_pk6.min(timing.gpu_ms); }
            }
            println!("LoopyQ6_K packed LM-head n_tok={nt} ({:.1} MB): best_gpu_ms={best_pk6:.3} -> {:.1} GB/s", pk6_bytes / 1e6, pk6_bytes / (best_pk6 * 1e-3) / 1e9);
        }
    }

    // 4. Full 30-layer Gemma 4 26B shape 1-CommandBatch breakdown (n_tok=1 and n_tok=4)
    {
        let d = 2816usize;
        let q_dim = 4096usize;
        let k_dim = 2048usize;
        let ff = 2112usize;
        let moe_ff = 704usize;
        let n_exp = 128usize;
        let top_k = 8usize;
        let n_layers = 30usize;
        let eps = 1e-6f32;

        // Allocate weight banks exceeding 48 MB SLC so weights aren't cache-resident across iterations
        let w_qkv_pool = dev.alloc_shared(8 * (q_dim + k_dim) * QuantType::Q4_0.row_bytes(d), None).unwrap();
        let w_o_pool = dev.alloc_shared(8 * d * QuantType::Q4_0.row_bytes(q_dim), None).unwrap();
        let w_mlp_pool = dev.alloc_shared(8 * 3 * ff * QuantType::Q4_0.row_bytes(d), None).unwrap();
        let w_router = dev.alloc_shared(n_exp * d * 4, None).unwrap();
        let w_moe_gu = dev.alloc_shared(n_exp * 2 * moe_ff * QuantType::Q4_0.row_bytes(d), None).unwrap();
        let w_moe_dn = dev.alloc_shared(n_exp * d * QuantType::Q4_0.row_bytes(moe_ff), None).unwrap();
        for b in [&w_qkv_pool, &w_o_pool, &w_mlp_pool, &w_router, &w_moe_gu, &w_moe_dn] {
            unsafe { std::ptr::write_bytes(b.contents_ptr(), 0x55, b.len()); }
        }
        let f_d = dev.alloc_shared_init(&vec![1.0f32; d], None).unwrap();
        let f_exp = dev.alloc_shared_init(&vec![1.0f32; n_exp], None).unwrap();
        let f_qn = dev.alloc_shared_init(&vec![1.0f32; 256], None).unwrap();
        let inp = dev.alloc_shared_init(&vec![0.1f32; 16 * d], None).unwrap();
        let norm = dev.alloc_shared_zeroed(16 * d * 4, None).unwrap();
        let q = dev.alloc_shared_zeroed(16 * (16 * 512) * 4, None).unwrap();
        let k = dev.alloc_shared_zeroed(16 * k_dim * 4, None).unwrap();
        let v = dev.alloc_shared_zeroed(16 * k_dim * 4, None).unwrap();
        let attn_res = dev.alloc_shared_zeroed(16 * (16 * 512) * 4, None).unwrap();
        let tmp_o = dev.alloc_shared_zeroed(16 * d * 4, None).unwrap();
        let attn_out = dev.alloc_shared_zeroed(16 * d * 4, None).unwrap();
        let mlp_inter = dev.alloc_shared_zeroed(16 * ff * 4, None).unwrap();
        let tmp_mlp = dev.alloc_shared_zeroed(16 * d * 4, None).unwrap();
        let h_mlp = dev.alloc_shared_zeroed(16 * d * 4, None).unwrap();
        let kc = dev.alloc_shared_zeroed(1536 * 8 * 256 * 2, None).unwrap();
        let vc = dev.alloc_shared_zeroed(1536 * 8 * 256 * 2, None).unwrap();
        let part_o = dev.alloc_shared_zeroed(16 * 16 * 8 * 512 * 4, None).unwrap();
        let part_ml = dev.alloc_shared_zeroed(16 * 16 * 8 * 2 * 4, None).unwrap();
        let plan_b = dev.alloc_shared_zeroed(std::mem::size_of::<MoePlan>(), None).unwrap();
        let moe_inter = dev.alloc_shared_zeroed(16 * top_k * moe_ff * 4, None).unwrap();
        let moe_partial = dev.alloc_shared_zeroed(16 * top_k * d * 4, None).unwrap();

        let rs = dev.new_residency_set(32, Some("g4_26b_rs")).unwrap();
        rs.add_buffers([
            &*w_qkv_pool, &*w_o_pool, &*w_mlp_pool, &*w_router, &*w_moe_gu, &*w_moe_dn,
            &*f_d, &*f_exp, &*f_qn, &*inp, &*norm, &*q, &*k, &*v, &*attn_res,
            &*tmp_o, &*attn_out, &*mlp_inter, &*tmp_mlp, &*h_mlp, &*kc, &*vc,
            &*part_o, &*part_ml, &*plan_b, &*moe_inter, &*moe_partial,
        ]);
        rs.commit_and_pin();

        let qkv_rb = QuantType::Q4_0.row_bytes(d);
        let o_rb = QuantType::Q4_0.row_bytes(q_dim);
        let q_bytes = q_dim * qkv_rb;
        let k_bytes = k_dim * qkv_rb;
        let o_bytes = d * o_rb;
        let ff_bytes = ff * qkv_rb;
        let dn_bytes = d * QuantType::Q4_0.row_bytes(ff);

        for n_tok in [1u32, 4u32, 8u32] {
            let nt = n_tok as usize;
            let measure_stage = |label: &str, encode_fn: &dyn Fn(&CommandBatch<'_>, usize)| {
                let mut best_gpu = f64::MAX;
                let mut best_wall = f64::MAX;
                for it in 0..5 {
                    let t0 = std::time::Instant::now();
                    let cmd = CommandBatch::begin(&dev, Some(&rs), None).unwrap();
                    for l in 0..n_layers {
                        encode_fn(&cmd, l);
                    }
                    let (timing, _) = cmd.commit_and_wait().unwrap();
                    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    if it >= 1 {
                        best_gpu = best_gpu.min(timing.gpu_ms);
                        best_wall = best_wall.min(wall_ms);
                    }
                }
                println!("  [n_tok={n_tok}] {label:24} gpu={best_gpu:6.3} ms  wall={best_wall:6.3} ms");
                best_gpu
            };

            println!("--- 30-layer 26B 1-CB Stage Breakdown (n_tok={n_tok}) ---");
            let mut sum = 0.0;
            sum += measure_stage("rmsnorm_simple x90", &|cmd, _| {
                for _ in 0..3 {
                    kernels.rmsnorm_simple(cmd, &inp.view(0, nt * d * 4), Some(&f_d.full_view()), &norm.view(0, nt * d * 4), d as u32, n_tok, eps).unwrap();
                }
            });
            sum += measure_stage("qkv_proj_from_norm", &|cmd, l| {
                let b = (l % 8) * (q_bytes + k_bytes);
                kernels.qkv_proj_from_norm(
                    cmd, QuantType::Q4_0, true, &norm.view(0, nt * d * 4),
                    &w_qkv_pool.view(b, q_bytes), &w_qkv_pool.view(b + q_bytes, k_bytes), None,
                    &q.view(0, nt * q_dim * 4), &k.view(0, nt * k_dim * 4), &v.view(0, nt * k_dim * 4),
                    d as u32, q_dim as u32, k_dim as u32, k_dim as u32, n_tok, eps,
                ).unwrap();
            });
            sum += measure_stage("qk_v_norm_rope_kv", &|cmd, _| {
                kernels.qk_v_norm_rope_kv_write(
                    cmd, true, true, &q.view(0, nt * q_dim * 4), &k.view(0, nt * k_dim * 4), &v.view(0, nt * k_dim * 4),
                    &f_qn.full_view(), &f_qn.full_view(), None, &kc.full_view(), &vc.full_view(),
                    QkNormRopeParams { n_tok, n_q_heads: 16, n_kv_heads: 8, head_dim: 256, start_pos: 100, kv_capacity: 1536, rope_n_dims: 256, has_rope_freqs: 0, rope_theta: 10000.0, eps, _pad0: 0, _pad1: 0 },
                ).unwrap();
            });
            sum += measure_stage("attn(25SWA+5Full k100)", &|cmd, l| {
                let is_swa = (l % 6) != 5;
                let (n_kvh, hd, win, cap) = if is_swa { (8u32, 256u32, 1024u32, 1536u32) } else { (2u32, 512u32, 0u32, 1536u32) };
                let sp = LoopyKernels::recommend_decode_splits(n_kvh, 16, hd, n_tok, 101, 16);
                kernels.attention_forward(
                    cmd, is_swa, &q.view(0, nt * (16 * hd as usize) * 4), &kc.full_view(), &vc.full_view(),
                    &attn_res.view(0, nt * (16 * hd as usize) * 4), &part_o, &part_ml,
                    AttnParams { n_tok, n_q_heads: 16, n_kv_heads: n_kvh, head_dim: hd, start_pos: 100, kv_capacity: cap, window_size: win, n_splits: sp, scale: 1.0, kv_valid_len: 0, _pad1: 0, _pad2: 0 },
                ).unwrap();
            });
            let _ = measure_stage("attn(25SWA+5Full k1024)", &|cmd, l| {
                let is_swa = (l % 6) != 5;
                let (n_kvh, hd, win, cap) = if is_swa { (8u32, 256u32, 1024u32, 1536u32) } else { (2u32, 512u32, 0u32, 1536u32) };
                let sp = LoopyKernels::recommend_decode_splits(n_kvh, 16, hd, n_tok, 1025, 16);
                kernels.attention_forward(
                    cmd, is_swa, &q.view(0, nt * (16 * hd as usize) * 4), &kc.full_view(), &vc.full_view(),
                    &attn_res.view(0, nt * (16 * hd as usize) * 4), &part_o, &part_ml,
                    AttnParams { n_tok, n_q_heads: 16, n_kv_heads: n_kvh, head_dim: hd, start_pos: 1024, kv_capacity: cap, window_size: win, n_splits: sp, scale: 1.0, kv_valid_len: 0, _pad1: 0, _pad2: 0 },
                ).unwrap();
            });
            sum += measure_stage("attn_out_postnorm_res", &|cmd, l| {
                let b = (l % 8) * o_bytes;
                kernels.attn_out_postnorm_res(
                    cmd, QuantType::Q4_0, &w_o_pool.view(b, o_bytes), &attn_res.view(0, nt * q_dim * 4),
                    &tmp_o.view(0, nt * d * 4), &f_d.full_view(), &inp.view(0, nt * d * 4), &attn_out.view(0, nt * d * 4),
                    d as u32, q_dim as u32, n_tok, eps,
                ).unwrap();
            });
            sum += measure_stage("shared_mlp (gu+down)", &|cmd, l| {
                let b = (l % 8) * (2 * ff_bytes + dn_bytes);
                kernels.dense_mlp_gate_up_from_norm(
                    cmd, QuantType::Q4_0, &norm.view(0, nt * d * 4),
                    &w_mlp_pool.view(b, ff_bytes), &w_mlp_pool.view(b + ff_bytes, ff_bytes),
                    &mlp_inter.view(0, nt * ff * 4), d as u32, ff as u32, n_tok,
                ).unwrap();
                kernels.dense_mlp_down_norm(
                    cmd, QuantType::Q4_0, &w_mlp_pool.view(b + 2 * ff_bytes, dn_bytes),
                    &mlp_inter.view(0, nt * ff * 4), &tmp_mlp.view(0, nt * d * 4), &f_d.full_view(),
                    &h_mlp.view(0, nt * d * 4), d as u32, ff as u32, n_tok, eps,
                ).unwrap();
            });
            sum += measure_stage("moe_router_and_plan", &|cmd, _| {
                kernels.moe_router_and_plan(
                    cmd, QuantType::F32, &attn_out.view(0, nt * d * 4),
                    &w_router.full_view(), &f_d.full_view(), &f_exp.full_view(),
                    &plan_b, d as u32, n_exp as u32, top_k as u32, n_tok, moe_ff as u32, eps,
                ).unwrap();
            });
            // Pre-populate a valid plan for moe_gu/down
            let mut p0 = unsafe { std::mem::zeroed::<MoePlan>() };
            let n_act = if n_tok == 1 { 8 } else { 20 };
            p0.num_active = n_act as u32;
            p0.n_tok = n_tok;
            p0.top_k = 8;
            p0.gu_dispatch.threadgroups_x = (moe_ff as u32).div_ceil(4);
            p0.gu_dispatch.threadgroups_y = n_act as u32;
            p0.gu_dispatch.threadgroups_z = 1;
            p0.down_dispatch.threadgroups_x = (d as u32).div_ceil(8);
            p0.down_dispatch.threadgroups_y = n_act as u32;
            p0.down_dispatch.threadgroups_z = 1;
            for a in 0..n_act {
                p0.active_expert_ids[a] = ((a * 7) % n_exp) as u32;
                let cnt = if n_tok == 1 || a < 12 { 1 } else if a < 17 { 2 } else { 3 };
                p0.expert_tok_counts[a] = cnt as u32;
                for j in 0..cnt {
                    p0.expert_tok_indices[a * MOE_PLAN_MAX_TOKENS + j] = (j % nt) as u32;
                    p0.expert_tok_kslot[a * MOE_PLAN_MAX_TOKENS + j] = ((a + j) % 8) as u32;
                    p0.expert_tok_weights[a * MOE_PLAN_MAX_TOKENS + j] = 0.125;
                }
            }
            plan_b.write_slice(0, &[p0]);
            sum += measure_stage("moe_gu + moe_down", &|cmd, _| {
                kernels.moe_gu_grouped(cmd, QuantType::Q4_0, false, &norm.view(0, nt * d * 4), &w_moe_gu.full_view(), None, &plan_b, &moe_inter, d as u32, moe_ff as u32, top_k as u32, n_tok).unwrap();
                kernels.moe_down_grouped(cmd, QuantType::Q4_0, &moe_inter, &w_moe_dn.full_view(), &plan_b, &moe_partial, d as u32, moe_ff as u32, top_k as u32, n_tok).unwrap();
            });
            sum += measure_stage("moe_sum_norm_comb_scale", &|cmd, _| {
                kernels.moe_sum_norm_combine_scale(cmd, &moe_partial, &f_d.full_view(), &h_mlp.view(0, nt * d * 4), &f_d.full_view(), &attn_out.view(0, nt * d * 4), &inp.view(0, nt * d * 4), d as u32, top_k as u32, n_tok, eps, 1.0).unwrap();
            });
            println!("  [n_tok={n_tok}] SUM_30_LAYERS (excl LM Head) = {sum:.3} ms");
        }

        // 5. 30-layer 26B Prefill pp512 Stage Breakdown
        {
            let nt = 512usize;
            let p_inp = dev.alloc_shared_init(&vec![0.1f32; nt * d], None).unwrap();
            let p_norm = dev.alloc_shared_zeroed(nt * d * 4, None).unwrap();
            let p_q = dev.alloc_shared_zeroed(nt * (16 * 512) * 4, None).unwrap();
            let p_k = dev.alloc_shared_zeroed(nt * k_dim * 4, None).unwrap();
            let p_v = dev.alloc_shared_zeroed(nt * k_dim * 4, None).unwrap();
            let p_ar = dev.alloc_shared_zeroed(nt * (16 * 512) * 4, None).unwrap();
            let p_to = dev.alloc_shared_zeroed(nt * d * 4, None).unwrap();
            let p_ao = dev.alloc_shared_init(&vec![0.1f32; nt * d], None).unwrap();
            let p_mi = dev.alloc_shared_zeroed(nt * ff * 4, None).unwrap();
            let p_te = dev.alloc_shared_zeroed(nt * top_k * 4, None).unwrap();
            let p_tw = dev.alloc_shared_zeroed(nt * top_k * 4, None).unwrap();
            let p_pp = dev.alloc_shared_zeroed(std::mem::size_of::<MoePrefillPlan>(), None).unwrap();
            let p_ib = dev.alloc_shared_zeroed(nt * top_k * moe_ff * 4, None).unwrap();
            let p_pt = dev.alloc_shared_zeroed(nt * top_k * d * 4, None).unwrap();
            rs.add_buffers([&*p_inp, &*p_norm, &*p_q, &*p_k, &*p_v, &*p_ar, &*p_to, &*p_ao, &*p_mi, &*p_te, &*p_tw, &*p_pp, &*p_ib, &*p_pt]);
            rs.commit_and_pin();

            let measure_pf = |label: &str, f: &dyn Fn(&CommandBatch<'_>, usize)| {
                let mut best_gpu = f64::MAX;
                for it in 0..3 {
                    let cmd = CommandBatch::begin(&dev, Some(&rs), None).unwrap();
                    for l in 0..n_layers { f(&cmd, l); }
                    let (timing, _) = cmd.commit_and_wait().unwrap();
                    if it >= 1 { best_gpu = best_gpu.min(timing.gpu_ms); }
                }
                println!("  [pp512] {label:26} gpu={best_gpu:7.2} ms");
                best_gpu
            };
            println!("--- 30-layer 26B Prefill pp512 Stage Breakdown ---");
            let mut psum = 0.0;
            psum += measure_pf("qkv+o+shared_mlp gemm", &|cmd, l| {
                let bq = (l % 8) * (q_bytes + k_bytes);
                let bo = (l % 8) * o_bytes;
                let bm = (l % 8) * (2 * ff_bytes + dn_bytes);
                kernels.qkv_proj_from_norm(cmd, QuantType::Q4_0, true, &p_norm.full_view(), &w_qkv_pool.view(bq, q_bytes), &w_qkv_pool.view(bq + q_bytes, k_bytes), None, &p_q.view(0, nt * q_dim * 4), &p_k.full_view(), &p_v.full_view(), d as u32, q_dim as u32, k_dim as u32, k_dim as u32, nt as u32, eps).unwrap();
                kernels.attn_out_postnorm_res(cmd, QuantType::Q4_0, &w_o_pool.view(bo, o_bytes), &p_ar.view(0, nt * q_dim * 4), &p_to.full_view(), &f_d.full_view(), &p_inp.full_view(), &p_ao.full_view(), d as u32, q_dim as u32, nt as u32, eps).unwrap();
                kernels.dense_mlp_gate_up_from_norm(cmd, QuantType::Q4_0, &p_norm.full_view(), &w_mlp_pool.view(bm, ff_bytes), &w_mlp_pool.view(bm + ff_bytes, ff_bytes), &p_mi.full_view(), d as u32, ff as u32, nt as u32).unwrap();
                kernels.dense_mlp_down_norm(cmd, QuantType::Q4_0, &w_mlp_pool.view(bm + 2 * ff_bytes, dn_bytes), &p_mi.full_view(), &p_to.full_view(), &f_d.full_view(), &p_norm.full_view(), d as u32, ff as u32, nt as u32, eps).unwrap();
            });
            psum += measure_pf("attn_prefill (25SWA+5Full)", &|cmd, l| {
                let is_swa = (l % 6) != 5;
                let (n_kvh, hd, win) = if is_swa { (8u32, 256u32, 1024u32) } else { (2u32, 512u32, 0u32) };
                kernels.attention_forward(cmd, is_swa, &p_q.view(0, nt * 16 * hd as usize * 4), &kc.full_view(), &vc.full_view(), &p_ar.view(0, nt * 16 * hd as usize * 4), &part_o, &part_ml, AttnParams { n_tok: nt as u32, n_q_heads: 16, n_kv_heads: n_kvh, head_dim: hd, start_pos: 0, kv_capacity: 1536, window_size: win, n_splits: 1, scale: 1.0, kv_valid_len: 0, _pad1: 0, _pad2: 0 }).unwrap();
            });
            psum += measure_pf("moe_prefill_forward", &|cmd, _| {
                kernels.moe_prefill_forward(cmd, QuantType::F32, QuantType::Q4_0, QuantType::Q4_0, false, &p_ao.full_view(), &p_norm.full_view(), &w_router.full_view(), &f_d.full_view(), &f_exp.full_view(), &w_moe_gu.full_view(), None, &w_moe_dn.full_view(), &p_te, &p_tw, &p_pp, &p_ib, &p_pt, d as u32, moe_ff as u32, n_exp as u32, top_k as u32, nt as u32, eps).unwrap();
                kernels.moe_sum_norm_combine_scale(cmd, &p_pt, &f_d.full_view(), &p_norm.full_view(), &f_d.full_view(), &p_ao.full_view(), &p_inp.full_view(), d as u32, top_k as u32, nt as u32, eps, 1.0).unwrap();
            });
            println!("  [pp512] SUM_30_LAYERS = {psum:.2} ms ({:.1} tok/s)", 512.0 / (psum * 1e-3));

            // 6. .loopy-pack 30-layer 26B Decode (n_tok=1, 4, 8) + Prefill pp512 Stage Breakdown
            let pk_qkv_q4 = |rows: usize, cols: usize| {
                let qs = dev.alloc_shared(rows.div_ceil(4) * (cols / 32) * 64, None).unwrap();
                let sc = dev.alloc_shared(rows.div_ceil(4) * (cols / 32) * 8, None).unwrap();
                unsafe {
                    std::ptr::write_bytes(qs.contents_ptr(), 0x55, qs.len());
                    std::ptr::write_bytes(sc.contents_ptr(), 0x3C, sc.len());
                }
                (qs, sc)
            };
            let (pq_qs, pq_sc) = pk_qkv_q4(8 * q_dim, d);
            let (pk_qs, pk_sc) = pk_qkv_q4(8 * k_dim, d);
            let (po_qs, po_sc) = pk_qkv_q4(8 * d, q_dim);
            let (pg_qs, pg_sc) = pk_qkv_q4(8 * ff, d);
            let (pu_qs, pu_sc) = pk_qkv_q4(8 * ff, d);
            let (pd_qs, pd_sc) = pk_qkv_q4(8 * d, ff);
            let w_router_f16 = dev.alloc_shared(n_exp * d * 2, None).unwrap();
            unsafe { std::ptr::write_bytes(w_router_f16.contents_ptr(), 0x30, w_router_f16.len()); }

            let g_qs_b = moe_ff.div_ceil(4) * (d / 32) * 64;
            let d_qs_b = d.div_ceil(4) * (moe_ff / 32) * 64;
            let g_sc_b = moe_ff.div_ceil(4) * (d / 32) * 8;
            let d_sc_b = d.div_ceil(4) * (moe_ff / 32) * 8;
            let g_qo = 0usize;
            let u_qo = align_up(g_qo + g_qs_b, 16);
            let d_qo = align_up(u_qo + g_qs_b, 16);
            let g_so = align_up(d_qo + d_qs_b, 16);
            let u_so = align_up(g_so + g_sc_b, 16);
            let d_so = align_up(u_so + g_sc_b, 16);
            let slab_stride = align_up(d_so + d_sc_b, 64);
            let moe_slab = dev.alloc_shared(n_exp * slab_stride, None).unwrap();
            unsafe { std::ptr::write_bytes(moe_slab.contents_ptr(), 0x55, moe_slab.len()); }

            rs.add_buffers([
                &*pq_qs, &*pq_sc, &*pk_qs, &*pk_sc, &*po_qs, &*po_sc,
                &*pg_qs, &*pg_sc, &*pu_qs, &*pu_sc, &*pd_qs, &*pd_sc,
                &*w_router_f16, &*moe_slab,
            ]);
            rs.commit_and_pin();

            let q_qs_one = q_dim.div_ceil(4) * (d / 32) * 64;
            let q_sc_one = q_dim.div_ceil(4) * (d / 32) * 8;
            let k_qs_one = k_dim.div_ceil(4) * (d / 32) * 64;
            let k_sc_one = k_dim.div_ceil(4) * (d / 32) * 8;
            let o_qs_one = d.div_ceil(4) * (q_dim / 32) * 64;
            let o_sc_one = d.div_ceil(4) * (q_dim / 32) * 8;
            let f_qs_one = ff.div_ceil(4) * (d / 32) * 64;
            let f_sc_one = ff.div_ceil(4) * (d / 32) * 8;
            let dn_qs_one = d.div_ceil(4) * (ff / 32) * 64;
            let dn_sc_one = d.div_ceil(4) * (ff / 32) * 8;

            let moe_pk = PackedMoeQ4_0View {
                slab: &moe_slab.full_view(),
                n_experts: n_exp as u32,
                hidden_size: d as u32,
                moe_ff: moe_ff as u32,
                expert_slab_stride: slab_stride as u32,
                gate_qs_off: g_qo as u32,
                up_qs_off: u_qo as u32,
                down_qs_off: d_qo as u32,
                gate_scales_off: g_so as u32,
                up_scales_off: u_so as u32,
                down_scales_off: d_so as u32,
            };

            for n_tok in [1u32, 4u32, 8u32, 16u32] {
                let nt_d = n_tok as usize;
                let measure_pk = |label: &str, encode_fn: &dyn Fn(&CommandBatch<'_>, usize)| {
                    let mut best_gpu = f64::MAX;
                    for it in 0..5 {
                        let cmd = CommandBatch::begin(&dev, Some(&rs), None).unwrap();
                        for l in 0..n_layers { encode_fn(&cmd, l); }
                        let (timing, _) = cmd.commit_and_wait().unwrap();
                        if it >= 1 { best_gpu = best_gpu.min(timing.gpu_ms); }
                    }
                    println!("  [.loopy-pack n_tok={n_tok}] {label:24} gpu={best_gpu:6.3} ms");
                    best_gpu
                };
                println!("--- .loopy-pack 30-layer 26B Stage Breakdown (n_tok={n_tok}) ---");
                let mut pksum = 0.0;
                pksum += measure_pk("packed_qkv + o + mlp", &|cmd, l| {
                    let bank = l % 8;
                    let wq = PackedQ4_0View { qs: &pq_qs.view(bank * q_qs_one, q_qs_one), scales: &pq_sc.view(bank * q_sc_one, q_sc_one), n_rows: q_dim as u32, n_cols: d as u32 };
                    let wk = PackedQ4_0View { qs: &pk_qs.view(bank * k_qs_one, k_qs_one), scales: &pk_sc.view(bank * k_sc_one, k_sc_one), n_rows: k_dim as u32, n_cols: d as u32 };
                    let wo = PackedQ4_0View { qs: &po_qs.view(bank * o_qs_one, o_qs_one), scales: &po_sc.view(bank * o_sc_one, o_sc_one), n_rows: d as u32, n_cols: q_dim as u32 };
                    let wg = PackedQ4_0View { qs: &pg_qs.view(bank * f_qs_one, f_qs_one), scales: &pg_sc.view(bank * f_sc_one, f_sc_one), n_rows: ff as u32, n_cols: d as u32 };
                    let wu = PackedQ4_0View { qs: &pu_qs.view(bank * f_qs_one, f_qs_one), scales: &pu_sc.view(bank * f_sc_one, f_sc_one), n_rows: ff as u32, n_cols: d as u32 };
                    let wd = PackedQ4_0View { qs: &pd_qs.view(bank * dn_qs_one, dn_qs_one), scales: &pd_sc.view(bank * dn_sc_one, dn_sc_one), n_rows: d as u32, n_cols: ff as u32 };
                    kernels.quant_packed_qkv_q4_0(cmd, true, &norm.view(0, nt_d * d * 4), wq, wk, None, &q.view(0, nt_d * q_dim * 4), &k.view(0, nt_d * k_dim * 4), &v.view(0, nt_d * k_dim * 4), n_tok).unwrap();
                    kernels.linear_packed_q4_0(cmd, wo, &attn_res.view(0, nt_d * q_dim * 4), &tmp_o.view(0, nt_d * d * 4), n_tok).unwrap();
                    kernels.dense_mlp_gate_up_packed_q4_0(cmd, &norm.view(0, nt_d * d * 4), wg, wu, &mlp_inter.view(0, nt_d * ff * 4), n_tok).unwrap();
                    kernels.linear_packed_q4_0(cmd, wd, &mlp_inter.view(0, nt_d * ff * 4), &h_mlp.view(0, nt_d * d * 4), n_tok).unwrap();
                });
                pksum += measure_pk("moe_router_packed(F16)", &|cmd, _| {
                    kernels.moe_router_and_plan_packed(cmd, QuantType::F16, &attn_out.view(0, nt_d * d * 4), &w_router_f16.full_view(), &f_d.full_view(), &f_exp.full_view(), &plan_b, d as u32, n_exp as u32, top_k as u32, n_tok, moe_ff as u32, eps).unwrap();
                });
                let mut p0 = unsafe { std::mem::zeroed::<MoePlan>() };
                let n_act = if n_tok == 1 { 8 } else if n_tok <= 4 { 20 } else if n_tok <= 8 { 36 } else { 56 };
                p0.num_active = n_act as u32;
                p0.n_tok = n_tok;
                p0.top_k = 8;
                p0.gu_dispatch.threadgroups_x = (moe_ff as u32).div_ceil(if n_tok == 1 { 8 } else { 32 });
                p0.gu_dispatch.threadgroups_y = n_act as u32;
                p0.gu_dispatch.threadgroups_z = 1;
                p0.down_dispatch.threadgroups_x = (d as u32).div_ceil(if n_tok == 1 { 8 } else { 32 });
                p0.down_dispatch.threadgroups_y = n_act as u32;
                p0.down_dispatch.threadgroups_z = 1;
                for a in 0..n_act {
                    p0.active_expert_ids[a] = ((a * 7) % n_exp) as u32;
                    let cnt = if n_tok == 1 || a < 12 { 1 } else if a < 17 { 2 } else { 3 };
                    p0.expert_tok_counts[a] = cnt as u32;
                    for j in 0..cnt {
                        p0.expert_tok_indices[a * MOE_PLAN_MAX_TOKENS + j] = (j % nt_d) as u32;
                        p0.expert_tok_kslot[a * MOE_PLAN_MAX_TOKENS + j] = ((a + j) % 8) as u32;
                        p0.expert_tok_weights[a * MOE_PLAN_MAX_TOKENS + j] = 0.125;
                    }
                }
                plan_b.write_slice(0, &[p0]);
                pksum += measure_pk("moe_gu+dn_packed", &|cmd, _| {
                    kernels.moe_gu_grouped_packed(cmd, &norm.view(0, nt_d * d * 4), moe_pk, &plan_b, &moe_inter, top_k as u32, n_tok).unwrap();
                    kernels.moe_down_grouped_packed(cmd, &moe_inter.full_view(), moe_pk, &plan_b, &moe_partial, top_k as u32, n_tok).unwrap();
                });
                println!("  [.loopy-pack n_tok={n_tok}] LINEAR+MOE_SUM_30_LAYERS = {pksum:.3} ms");
            }

            // #100 A/B Benchmarks: (a) Batch8/Batch16 shared-expert MoE (raw vs packed), (b) n_tok=1 [64] vs [128],
            // (c) n_tok=2..=16 dense per-shape 26B matrices (QKV 6144x2816, O 2816x4096, GU 704x2816, Dn 2816x704)
            println!("--- #100 Batch8/16 Shared-Expert MoE (30 layers) ---");
            for (label, n_tok, n_act, cnt, use_raw) in [
                ("Batch8 raw  8x8", 8u32, 8usize, 8usize, true),
                ("Batch8 pack 8x8", 8u32, 8usize, 8usize, false),
                ("Batch16 pk 8x16", 16u32, 8usize, 16usize, false),
                ("Batch16 pk 16x8", 16u32, 16usize, 8usize, false),
            ] {
                let mut pm = unsafe { std::mem::zeroed::<MoePlan>() };
                pm.num_active = n_act as u32;
                pm.n_tok = n_tok;
                pm.top_k = 8;
                pm.gu_dispatch.threadgroups_x = (moe_ff as u32).div_ceil(if use_raw { 4 } else { 32 });
                pm.gu_dispatch.threadgroups_y = n_act as u32;
                pm.gu_dispatch.threadgroups_z = 1;
                pm.down_dispatch.threadgroups_x = (d as u32).div_ceil(if use_raw { 8 } else { 32 });
                pm.down_dispatch.threadgroups_y = n_act as u32;
                pm.down_dispatch.threadgroups_z = 1;
                let nt_d = n_tok as usize;
                for a in 0..n_act {
                    pm.active_expert_ids[a] = ((a * 11) % n_exp) as u32;
                    pm.expert_tok_counts[a] = cnt as u32;
                    for j in 0..cnt {
                        let idx = a * MOE_PLAN_MAX_TOKENS + j;
                        pm.expert_tok_indices[idx] = (j % nt_d) as u32;
                        pm.expert_tok_kslot[idx] = (a % 8) as u32;
                        pm.expert_tok_weights[idx] = 0.125;
                    }
                }
                plan_b.write_slice(0, &[pm]);
                let mut gu_ms = f64::MAX;
                let mut dn_ms = f64::MAX;
                for it in 0..5 {
                    let c_gu = CommandBatch::begin(&dev, Some(&rs), None).unwrap();
                    for _ in 0..n_layers {
                        if use_raw {
                            kernels.moe_gu_grouped(&c_gu, QuantType::Q4_0, false, &norm.view(0, nt_d * d * 4), &w_moe_gu.full_view(), None, &plan_b, &moe_inter, d as u32, moe_ff as u32, 8, n_tok).unwrap();
                        } else {
                            kernels.moe_gu_grouped_packed(&c_gu, &norm.view(0, nt_d * d * 4), moe_pk, &plan_b, &moe_inter, 8, n_tok).unwrap();
                        }
                    }
                    let (t_gu, _) = c_gu.commit_and_wait().unwrap();
                    let c_dn = CommandBatch::begin(&dev, Some(&rs), None).unwrap();
                    for _ in 0..n_layers {
                        if use_raw {
                            kernels.moe_down_grouped(&c_dn, QuantType::Q4_0, &moe_inter, &w_moe_dn.full_view(), &plan_b, &moe_partial, d as u32, moe_ff as u32, 8, n_tok).unwrap();
                        } else {
                            kernels.moe_down_grouped_packed(&c_dn, &moe_inter.full_view(), moe_pk, &plan_b, &moe_partial, 8, n_tok).unwrap();
                        }
                    }
                    let (t_dn, _) = c_dn.commit_and_wait().unwrap();
                    if it >= 1 {
                        gu_ms = gu_ms.min(t_gu.gpu_ms);
                        dn_ms = dn_ms.min(t_dn.gpu_ms);
                    }
                }
                println!("  [{label:16}] moe_gu={gu_ms:6.2} ms  moe_down={dn_ms:6.2} ms  sum={:.2} ms", gu_ms + dn_ms);
            }

            println!("--- #100 Production Dense 26B Dispatch (30 layers, n_tok=1..=16) ---");
            let sh_ff = ff;
            let sh_qs_one = sh_ff.div_ceil(4) * (d / 32) * 64;
            let sh_sc_one = sh_ff.div_ceil(4) * (d / 32) * 8;
            let sh_dn_qs_one = d.div_ceil(4) * (sh_ff / 32) * 64;
            let sh_dn_sc_one = d.div_ceil(4) * (sh_ff / 32) * 8;
            let sh_b = (2 * sh_ff * d + d * sh_ff) * 9 / 16 * 30;
            let o_b_bytes = d * q_dim * 9 / 16 * 30;
            let qkv_b_bytes = (q_dim + k_dim) * d * 9 / 16 * 30;
            let run30 = |enc: &dyn Fn(&CommandBatch<'_>, usize)| -> f64 {
                let mut best = f64::MAX;
                for it in 0..5 {
                    let cmd = CommandBatch::begin(&dev, Some(&rs), None).unwrap();
                    for l in 0..n_layers { enc(&cmd, l); }
                    let (t, _) = cmd.commit_and_wait().unwrap();
                    if it >= 1 { best = best.min(t.gpu_ms); }
                }
                best
            };
            for nt_v in [1u32, 2u32, 3u32, 4u32, 5u32, 8u32, 16u32] {
                let nt_d = nt_v as usize;
                let qkv_ms = run30(&|cmd, l| {
                    let bank = l % 8;
                    let wq = PackedQ4_0View { qs: &pq_qs.view(bank * q_qs_one, q_qs_one), scales: &pq_sc.view(bank * q_sc_one, q_sc_one), n_rows: q_dim as u32, n_cols: d as u32 };
                    let wk = PackedQ4_0View { qs: &pk_qs.view(bank * k_qs_one, k_qs_one), scales: &pk_sc.view(bank * k_sc_one, k_sc_one), n_rows: k_dim as u32, n_cols: d as u32 };
                    kernels.quant_packed_qkv_q4_0(cmd, true, &norm.view(0, nt_d * d * 4), wq, wk, None, &q.view(0, nt_d * q_dim * 4), &k.view(0, nt_d * k_dim * 4), &v.view(0, nt_d * k_dim * 4), nt_v).unwrap();
                });
                let o_ms = run30(&|cmd, l| {
                    let bank = l % 8;
                    let wo = PackedQ4_0View { qs: &po_qs.view(bank * o_qs_one, o_qs_one), scales: &po_sc.view(bank * o_sc_one, o_sc_one), n_rows: d as u32, n_cols: q_dim as u32 };
                    kernels.linear_packed_q4_0(cmd, wo, &attn_res.view(0, nt_d * q_dim * 4), &tmp_o.view(0, nt_d * d * 4), nt_v).unwrap();
                });
                let sh_ms = run30(&|cmd, l| {
                    let bank = l % 8;
                    let wg = PackedQ4_0View { qs: &pg_qs.view(bank * f_qs_one, sh_qs_one), scales: &pg_sc.view(bank * f_sc_one, sh_sc_one), n_rows: sh_ff as u32, n_cols: d as u32 };
                    let wu = PackedQ4_0View { qs: &pu_qs.view(bank * f_qs_one, sh_qs_one), scales: &pu_sc.view(bank * f_sc_one, sh_sc_one), n_rows: sh_ff as u32, n_cols: d as u32 };
                    let wd = PackedQ4_0View { qs: &pd_qs.view(bank * dn_qs_one, sh_dn_qs_one), scales: &pd_sc.view(bank * dn_sc_one, sh_dn_sc_one), n_rows: d as u32, n_cols: sh_ff as u32 };
                    kernels.dense_mlp_gate_up_packed_q4_0(cmd, &norm.view(0, nt_d * d * 4), wg, wu, &mlp_inter.view(0, nt_d * sh_ff * 4), nt_v).unwrap();
                    kernels.linear_packed_q4_0(cmd, wd, &mlp_inter.view(0, nt_d * sh_ff * 4), &h_mlp.view(0, nt_d * d * 4), nt_v).unwrap();
                });
                println!(
                    "  [n_tok={nt_v:2} prod ] QKV={qkv_ms:5.2}ms({:5.1}GB/s) O={o_ms:5.2}ms({:5.1}GB/s) ShMLP={sh_ms:5.2}ms({:5.1}GB/s) tot={:5.2}ms",
                    qkv_b_bytes as f64 / (qkv_ms * 1e-3) / 1e9,
                    o_b_bytes as f64 / (o_ms * 1e-3) / 1e9,
                    sh_b as f64 / (sh_ms * 1e-3) / 1e9,
                    qkv_ms + o_ms + sh_ms
                );
            }

            let mut psum_pk = 0.0;
            psum_pk += measure_pf(".loopy-pack linear pp512", &|cmd, l| {
                let bank = l % 8;
                let wq = PackedQ4_0View { qs: &pq_qs.view(bank * q_qs_one, q_qs_one), scales: &pq_sc.view(bank * q_sc_one, q_sc_one), n_rows: q_dim as u32, n_cols: d as u32 };
                let wk = PackedQ4_0View { qs: &pk_qs.view(bank * k_qs_one, k_qs_one), scales: &pk_sc.view(bank * k_sc_one, k_sc_one), n_rows: k_dim as u32, n_cols: d as u32 };
                let wo = PackedQ4_0View { qs: &po_qs.view(bank * o_qs_one, o_qs_one), scales: &po_sc.view(bank * o_sc_one, o_sc_one), n_rows: d as u32, n_cols: q_dim as u32 };
                let wg = PackedQ4_0View { qs: &pg_qs.view(bank * f_qs_one, f_qs_one), scales: &pg_sc.view(bank * f_sc_one, f_sc_one), n_rows: ff as u32, n_cols: d as u32 };
                let wu = PackedQ4_0View { qs: &pu_qs.view(bank * f_qs_one, f_qs_one), scales: &pu_sc.view(bank * f_sc_one, f_sc_one), n_rows: ff as u32, n_cols: d as u32 };
                let wd = PackedQ4_0View { qs: &pd_qs.view(bank * dn_qs_one, dn_qs_one), scales: &pd_sc.view(bank * dn_sc_one, dn_sc_one), n_rows: d as u32, n_cols: ff as u32 };
                kernels.quant_packed_qkv_q4_0(cmd, true, &p_norm.full_view(), wq, wk, None, &p_q.view(0, nt * q_dim * 4), &p_k.full_view(), &p_v.full_view(), nt as u32).unwrap();
                kernels.prefill_packed_gemm_q4_0_64x64(cmd, wo, &p_ar.view(0, nt * q_dim * 4), &p_to.full_view(), nt as u32).unwrap();
                kernels.prefill_packed_gu_gelu_mul_q4_0_64x64(cmd, wg, wu, &p_norm.full_view(), &p_mi.full_view(), nt as u32).unwrap();
                kernels.prefill_packed_gemm_q4_0_64x64(cmd, wd, &p_mi.full_view(), &p_norm.full_view(), nt as u32).unwrap();
            });
            psum_pk += measure_pf(".loopy-pack moe pp512", &|cmd, _| {
                kernels.moe_prefill_forward_packed(cmd, QuantType::F16, &p_ao.full_view(), &p_norm.full_view(), &w_router_f16.full_view(), &f_d.full_view(), &f_exp.full_view(), moe_pk, &p_te, &p_tw, &p_pp, &p_ib, &p_pt, nt as u32, top_k as u32, eps).unwrap();
                kernels.moe_sum_norm_combine_scale(cmd, &p_pt, &f_d.full_view(), &p_norm.full_view(), &f_d.full_view(), &p_ao.full_view(), &p_inp.full_view(), d as u32, top_k as u32, nt as u32, eps, 1.0).unwrap();
            });
            println!("  [.loopy-pack pp512] LINEAR+MOE_SUM = {psum_pk:.2} ms");
        }
    }
}

#[test]
fn test_moe_prefill_packed_vs_raw_26b_parity_and_parallel_router() {
    let (dev, cache, kernels) = setup();
    let d = 2816usize;
    let moe_ff = 704usize;
    let n_exp = 128usize;
    let top_k = 8usize;
    let eps = 1e-6f32;

    // Part 1: 26B-scale MoE prefill parity (raw vs packed) across full n_tok=256/512 & m_cnt=1..=64 buckets.
    let gen_q4_0 = |seed: u64, rows: usize, cols: usize| -> Vec<u8> {
        let nb = rows * (cols / 32);
        let mut out = vec![0u8; nb * 18];
        let mut s = seed ^ 0x9e3779b97f4a7c15u64;
        for b in 0..nb {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let exp = 0x2400u16 + (((s >> 58) as u16 & 3u16) << 10);
            let mant = ((s >> 48) as u16) & 0x03FFu16;
            let sign = if ((s >> 63) & 1) != 0 { 0x8000u16 } else { 0u16 };
            let d_bits = sign | exp | mant;
            let off = b * 18;
            out[off..off + 2].copy_from_slice(&d_bits.to_le_bytes());
            for j in 0..16 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                out[off + 2 + j] = (s >> 32) as u8;
            }
        }
        out
    };
    let gu_raw = gen_q4_0(910, n_exp * 2 * moe_ff, d);
    let dn_raw = gen_q4_0(911, n_exp * d, moe_ff);
    let (slab, stride, g_qo, u_qo, d_qo, g_so, u_so, d_so) =
        pack_test_moe_q4_0(&gu_raw, &dn_raw, n_exp, d, moe_ff);
    let gu_raw_b = dev.alloc_shared_init(&gu_raw, None).unwrap();
    let dn_raw_b = dev.alloc_shared_init(&dn_raw, None).unwrap();
    let slab_b = dev.alloc_shared_init(&slab, None).unwrap();
    let moe_pk = PackedMoeQ4_0View {
        slab: &slab_b.full_view(),
        n_experts: n_exp as u32,
        hidden_size: d as u32,
        moe_ff: moe_ff as u32,
        expert_slab_stride: stride as u32,
        gate_qs_off: g_qo as u32,
        up_qs_off: u_qo as u32,
        down_qs_off: d_qo as u32,
        gate_scales_off: g_so as u32,
        up_scales_off: u_so as u32,
        down_scales_off: d_so as u32,
    };
    let rw_bytes = quantize_matrix(QuantType::F16, &lcg_vec(912, n_exp * d, 0.2), n_exp, d);
    let rw_b = dev.alloc_shared_init(&rw_bytes, None).unwrap();
    let gs_b = dev.alloc_shared_init(&vec![1.0f32; d], None).unwrap();
    let ds_b = dev.alloc_shared_init(&vec![1.0f32; n_exp], None).unwrap();
    let pp_b = dev.alloc_shared_zeroed(std::mem::size_of::<MoePrefillPlan>(), None).unwrap();
    let p_build = cache.get_pipeline(PipelineKey::simple(ShaderSuite::Prefill, "moe_prefill_build_tiles")).unwrap();
    let p_gu_pk = cache.get_pipeline(PipelineKey::simple(ShaderSuite::Prefill, "moe_prefill_gu_packed")).unwrap();
    let p_dn_pk = cache.get_pipeline(PipelineKey::simple(ShaderSuite::Prefill, "moe_prefill_down_packed")).unwrap();
    let p_gu_rw = cache.get_pipeline(PipelineKey { suite: ShaderSuite::Prefill, fn_name: "moe_prefill_gu", quant_type: QuantType::Q4_0, ..Default::default() }).unwrap();
    let p_dn_rw = cache.get_pipeline(PipelineKey { suite: ShaderSuite::Prefill, fn_name: "moe_prefill_down", quant_type: QuantType::Q4_0, ..Default::default() }).unwrap();

    for nt in [256usize, 512usize] {
        let ao = lcg_vec(920 + nt as u64, nt * d, 0.5);
        let xm = lcg_vec(930 + nt as u64, nt * d, 0.5);
        let ao_b = dev.alloc_shared_init(&ao, None).unwrap();
        let xm_b = dev.alloc_shared_init(&xm, None).unwrap();
        let te_b = dev.alloc_shared_zeroed(nt * top_k * 4, None).unwrap();
        let tw_b = dev.alloc_shared_zeroed(nt * top_k * 4, None).unwrap();
        let ib_pk = dev.alloc_shared_zeroed(nt * top_k * moe_ff * 4, None).unwrap();
        let ib_rw = dev.alloc_shared_zeroed(nt * top_k * moe_ff * 4, None).unwrap();
        let pt_pk = dev.alloc_shared_zeroed(nt * top_k * d * 4, None).unwrap();
        let pt_rw = dev.alloc_shared_zeroed(nt * top_k * d * 4, None).unwrap();
        let cmd = CommandBatch::begin(&dev, None, None).unwrap();
        kernels.moe_prefill_forward_packed(
            &cmd, QuantType::F16, &ao_b.full_view(), &xm_b.full_view(), &rw_b.full_view(),
            &gs_b.full_view(), &ds_b.full_view(), moe_pk, &te_b, &tw_b, &pp_b, &ib_pk, &pt_pk,
            nt as u32, top_k as u32, eps,
        ).unwrap();
        cmd.memory_barrier_buffers();
        kernels.moe_prefill_forward(
            &cmd, QuantType::F16, QuantType::Q4_0, QuantType::Q4_0, false,
            &ao_b.full_view(), &xm_b.full_view(), &rw_b.full_view(),
            &gs_b.full_view(), &ds_b.full_view(), &gu_raw_b.full_view(), None, &dn_raw_b.full_view(),
            &te_b, &tw_b, &pp_b, &ib_rw, &pt_rw,
            d as u32, moe_ff as u32, n_exp as u32, top_k as u32, nt as u32, eps,
        ).unwrap();
        cmd.commit_and_wait().unwrap();
        let ib_pk_v = ib_pk.read_vec::<f32>(nt * top_k * moe_ff);
        let ib_rw_v = ib_rw.read_vec::<f32>(nt * top_k * moe_ff);
        let pt_pk_v = pt_pk.read_vec::<f32>(nt * top_k * d);
        let pt_rw_v = pt_rw.read_vec::<f32>(nt * top_k * d);
        let pp_cpu = pp_b.read_vec::<MoePrefillPlan>(1)[0];
        let mut exact_ib_d = 0.0f32;
        let mut exact_pt_d = 0.0f32;
        for ti in 0..pp_cpu.num_tiles as usize {
            let tile = pp_cpu.tiles[ti];
            if tile.m_count == 1 || tile.m_count >= 5 {
                let b0 = tile.bucket_offset as usize;
                let mc = tile.m_count as usize;
                let ib_s = b0 * moe_ff..(b0 + mc) * moe_ff;
                exact_ib_d = exact_ib_d.max(max_abs_diff(&ib_pk_v[ib_s.clone()], &ib_rw_v[ib_s]));
                for j in 0..mc {
                    let bp = b0 + j;
                    let slot = (pp_cpu.bucket_toks[bp] as usize) * top_k + (pp_cpu.bucket_kslots[bp] as usize);
                    let pt_s = slot * d..(slot + 1) * d;
                    exact_pt_d = exact_pt_d.max(max_abs_diff(&pt_pk_v[pt_s.clone()], &pt_rw_v[pt_s]));
                }
            }
        }
        assert!(exact_ib_d < 1e-3, "26B MoE prefill m_count=1|5..64 GU diff nt={nt}: {exact_ib_d}");
        assert!(exact_pt_d < 1e-3, "26B MoE prefill m_count=1|5..64 Down diff nt={nt}: {exact_pt_d}");
    }

    let gu0_deq = dequant_matrix(QuantType::Q4_0, &gu_raw[..2 * moe_ff * (d / 32) * 18], 2 * moe_ff, d);
    for &mc in &[1usize, 2usize, 3usize, 4usize, 5usize, 8usize, 16usize, 17usize, 24usize, 32usize, 33usize, 48usize, 64usize] {
        let xm_m = lcg_vec(950 + mc as u64, mc * d, 0.35);
        let xm_mb = dev.alloc_shared_init(&xm_m, None).unwrap();
        let te_m = dev.alloc_shared_init(&vec![0u32; mc], None).unwrap();
        let fw_m: Vec<f32> = (0..mc).map(|i| 0.1 + ((i % 7) as f32) * 0.05).collect();
        let tw_m = dev.alloc_shared_init(&fw_m, None).unwrap();
        let ib_pk = dev.alloc_shared_zeroed(mc * moe_ff * 4, None).unwrap();
        let ib_rw = dev.alloc_shared_zeroed(mc * moe_ff * 4, None).unwrap();
        let pt_pk = dev.alloc_shared_zeroed(mc * d * 4, None).unwrap();
        let pt_rw = dev.alloc_shared_zeroed(mc * d * 4, None).unwrap();
        let rp_m = loopy_metal::MoePrefillRouterParams { hidden_size: d as u32, n_experts: n_exp as u32, top_k: 1, n_tok: mc as u32, moe_ff: moe_ff as u32, eps, _pad0: 0, _pad1: 0 };
        let gp_pk = loopy_metal::PackedMoeGroupedParams {
            hidden_size: d as u32, moe_ff: moe_ff as u32, top_k: 1, n_tok: mc as u32,
            expert_slab_stride: stride as u32, gate_qs_off: g_qo as u32, up_qs_off: u_qo as u32,
            down_qs_off: d_qo as u32, gate_scales_off: g_so as u32, up_scales_off: u_so as u32,
            down_scales_off: d_so as u32, _pad: 0,
        };
        let gp_rw = loopy_metal::MoeGroupedParams { hidden_size: d as u32, moe_ff: moe_ff as u32, top_k: 1, n_tok: mc as u32 };
        let cmd = CommandBatch::begin(&dev, None, None).unwrap();
        cmd.set_pipeline(&p_build);
        cmd.set_buffer(0, &te_m, 0);
        cmd.set_buffer(1, &tw_m, 0);
        cmd.set_buffer(2, &pp_b, 0);
        cmd.set_bytes(3, &rp_m);
        cmd.dispatch_threadgroups([1, 1, 1], [256, 1, 1]);
        cmd.memory_barrier_buffers();
        cmd.set_pipeline(&p_gu_pk);
        cmd.set_view(0, &xm_mb.full_view());
        cmd.set_view(1, &slab_b.full_view());
        cmd.set_buffer(2, &pp_b, 0);
        cmd.set_buffer(3, &ib_pk, 0);
        cmd.set_bytes(4, &gp_pk);
        cmd.dispatch_indirect(&pp_b, 0, [256, 1, 1]);
        cmd.memory_barrier_buffers();
        cmd.set_pipeline(&p_dn_pk);
        cmd.set_buffer(0, &ib_pk, 0);
        cmd.set_view(1, &slab_b.full_view());
        cmd.set_buffer(2, &pp_b, 0);
        cmd.set_buffer(3, &pt_pk, 0);
        cmd.set_bytes(4, &gp_pk);
        cmd.dispatch_indirect(&pp_b, 16, [256, 1, 1]);
        cmd.memory_barrier_buffers();
        cmd.set_pipeline(&p_gu_rw);
        cmd.set_view(0, &xm_mb.full_view());
        cmd.set_view(1, &gu_raw_b.full_view());
        cmd.set_view(2, &gu_raw_b.full_view());
        cmd.set_buffer(3, &pp_b, 0);
        cmd.set_buffer(4, &ib_rw, 0);
        cmd.set_bytes(5, &gp_rw);
        cmd.dispatch_indirect(&pp_b, 0, [256, 1, 1]);
        cmd.memory_barrier_buffers();
        cmd.set_pipeline(&p_dn_rw);
        cmd.set_buffer(0, &ib_rw, 0);
        cmd.set_view(1, &dn_raw_b.full_view());
        cmd.set_buffer(2, &pp_b, 0);
        cmd.set_buffer(3, &pt_rw, 0);
        cmd.set_bytes(4, &gp_rw);
        cmd.dispatch_indirect(&pp_b, 16, [256, 1, 1]);
        cmd.commit_and_wait().unwrap();

        let ib_pk_v = ib_pk.read_vec::<f32>(mc * moe_ff);
        let ib_rw_v = ib_rw.read_vec::<f32>(mc * moe_ff);
        let pt_pk_v = pt_pk.read_vec::<f32>(mc * d);
        let pt_rw_v = pt_rw.read_vec::<f32>(mc * d);
        let ib_d = max_abs_diff(&ib_pk_v, &ib_rw_v);
        let pt_d = max_abs_diff(&pt_pk_v, &pt_rw_v);
        if mc == 1 || mc >= 5 {
            assert!(ib_d < 1e-3, "m_cnt={mc} packed vs raw GU diff={ib_d}");
            assert!(pt_d < 1e-3, "m_cnt={mc} packed vs raw Down diff={pt_d}");
        } else {
            let mut ib_cpu_h = vec![0.0f32; mc * moe_ff];
            let xm_h: Vec<f32> = xm_m.iter().map(|&v| f16::from_f32(v).to_f32()).collect();
            for t in 0..mc {
                for r in 0..moe_ff {
                    let g: f32 = (0..d).map(|c| f16::from_f32(gu0_deq[r * d + c]).to_f32() * xm_h[t * d + c]).sum();
                    let u: f32 = (0..d).map(|c| f16::from_f32(gu0_deq[(moe_ff + r) * d + c]).to_f32() * xm_h[t * d + c]).sum();
                    ib_cpu_h[t * moe_ff + r] = gelu_tanh(g) * u;
                }
            }
            let cpu_hd = max_abs_diff(&ib_pk_v, &ib_cpu_h);
            assert!(cpu_hd < 1e-2, "m_cnt={mc} packed GU vs FP16-MMA ref diff={cpu_hd}");
        }
    }

    // Part 2: Parallel atomic moe_build_plan_from_logits across n_exp=128 and n_exp=200 (two_chunks=true).
    let inv_sqrt_d = 1.0f32 / (d as f32).sqrt();
    for &ne in &[128usize, 200usize] {
        let rw_f32 = lcg_vec(970 + ne as u64, ne * d, 0.25);
        let rw_f16 = quantize_matrix(QuantType::F16, &rw_f32, ne, d);
        let rw_deq = dequant_matrix(QuantType::F16, &rw_f16, ne, d);
        let gs: Vec<f32> = (0..d).map(|i| 0.8 + ((i % 13) as f32) * 0.03).collect();
        let ds: Vec<f32> = (0..ne).map(|e| 0.5 + ((e % 17) as f32) * 0.04).collect();
        let rw_eb = dev.alloc_shared_init(&rw_f16, None).unwrap();
        let gs_eb = dev.alloc_shared_init(&gs, None).unwrap();
        let ds_eb = dev.alloc_shared_init(&ds, None).unwrap();
        let plan_b = dev.alloc_shared_zeroed(std::mem::size_of::<MoePlan>(), None).unwrap();

        for &nt in &[1usize, 4usize, 8usize, 16usize] {
            let ao = lcg_vec(980 + ne as u64 + nt as u64, nt * d, 0.4);
            let ao_b = dev.alloc_shared_init(&ao, None).unwrap();
            let cmd = CommandBatch::begin(&dev, None, None).unwrap();
            kernels.moe_router_and_plan_packed(
                &cmd, QuantType::F16, &ao_b.full_view(), &rw_eb.full_view(),
                &gs_eb.full_view(), &ds_eb.full_view(), &plan_b,
                d as u32, ne as u32, top_k as u32, nt as u32, moe_ff as u32, eps,
            ).unwrap();
            cmd.commit_and_wait().unwrap();

            let mut cpu_top8: Vec<Vec<(usize, f32)>> = Vec::with_capacity(nt);
            let mut active_set = std::collections::BTreeSet::new();
            for t in 0..nt {
                let mut tmp = vec![0.0f32; d];
                rms_norm(&ao[t * d..(t + 1) * d], None, eps, &mut tmp);
                for i in 0..d { tmp[i] *= inv_sqrt_d * gs[i]; }
                let mut logits: Vec<f32> = (0..ne)
                    .map(|e| rw_deq[e * d..(e + 1) * d].iter().zip(tmp.iter()).map(|(a, b)| a * b).sum())
                    .collect();
                softmax_inplace(&mut logits);
                let mut ranked: Vec<(usize, f32)> = logits.into_iter().enumerate().collect();
                ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let denom = ranked[..top_k].iter().map(|&(_, p)| p).sum::<f32>().max(f32::from_bits(0x3880_0000));
                let chosen: Vec<(usize, f32)> = ranked[..top_k]
                    .iter()
                    .map(|&(e, p)| {
                        active_set.insert(e as u32);
                        (e, (p / denom) * ds[e])
                    })
                    .collect();
                cpu_top8.push(chosen);
            }

            let plan = plan_b.read_vec::<MoePlan>(1)[0];
            assert_eq!(plan.n_tok as usize, nt);
            assert_eq!(plan.top_k as usize, top_k);
            assert_eq!(plan.num_active as usize, active_set.len(), "n_exp={ne} nt={nt} num_active mismatch");
            let tile_rows = if nt == 1 { 8u32 } else { 32u32 };
            assert_eq!(plan.gu_dispatch.threadgroups_x, (moe_ff as u32).div_ceil(tile_rows));
            assert_eq!(plan.gu_dispatch.threadgroups_y, plan.num_active);
            assert_eq!(plan.down_dispatch.threadgroups_x, (d as u32).div_ceil(tile_rows));
            assert_eq!(plan.down_dispatch.threadgroups_y, plan.num_active);

            let mut seen_experts = std::collections::BTreeSet::new();
            let mut visited = vec![vec![false; top_k]; nt];
            for s in 0..plan.num_active as usize {
                let eid = plan.active_expert_ids[s];
                assert!(seen_experts.insert(eid), "duplicate active expert {eid}");
                assert!(active_set.contains(&eid), "unexpected active expert {eid}");
                let cnt = plan.expert_tok_counts[s] as usize;
                assert!(cnt > 0 && cnt <= nt);
                for j in 0..cnt {
                    let idx = s * MOE_PLAN_MAX_TOKENS + j;
                    let tok = plan.expert_tok_indices[idx] as usize;
                    let kslot = plan.expert_tok_kslot[idx] as usize;
                    let w = plan.expert_tok_weights[idx];
                    assert!(tok < nt && kslot < top_k);
                    assert!(!visited[tok][kslot], "duplicate slot tok={tok} kslot={kslot}");
                    visited[tok][kslot] = true;
                    let (exp_e, exp_w) = cpu_top8[tok][kslot];
                    assert_eq!(eid as usize, exp_e, "n_exp={ne} nt={nt} tok={tok} kslot={kslot} expert mismatch");
                    assert!((w - exp_w).abs() < 5e-4, "n_exp={ne} nt={nt} tok={tok} kslot={kslot} w={w} vs {exp_w}");
                }
            }
            for (t, slots) in visited.iter().enumerate() {
                assert!(slots.iter().all(|&v| v), "missing slot in tok={t}");
            }
        }
    }

    // Part 3: Verify quant_packed_qkv_mma64_q4_0 (total_rows >= 4096, n_tok=12..=16) and dense ff=2112 (n_tok=2..=16) vs CPU FP32.
    let q_rows = 4096usize;
    let k_rows = 1024usize;
    let v_rows = 1024usize;
    let kcols = 256usize;
    let wq_raw = gen_q4_0(991, q_rows, kcols);
    let wk_raw = gen_q4_0(992, k_rows, kcols);
    let wv_raw = gen_q4_0(993, v_rows, kcols);
    let (pq_q, pq_s) = pack_test_q4_0(&wq_raw, q_rows, kcols);
    let (pk_q, pk_s) = pack_test_q4_0(&wk_raw, k_rows, kcols);
    let (pv_q, pv_s) = pack_test_q4_0(&wv_raw, v_rows, kcols);
    let pq_qb = dev.alloc_shared_init(&pq_q, None).unwrap();
    let pq_sb = dev.alloc_shared_init(&pq_s, None).unwrap();
    let pk_qb = dev.alloc_shared_init(&pk_q, None).unwrap();
    let pk_sb = dev.alloc_shared_init(&pk_s, None).unwrap();
    let pv_qb = dev.alloc_shared_init(&pv_q, None).unwrap();
    let pv_sb = dev.alloc_shared_init(&pv_s, None).unwrap();
    let wq_deq = dequant_matrix(QuantType::Q4_0, &wq_raw, q_rows, kcols);
    let wk_deq = dequant_matrix(QuantType::Q4_0, &wk_raw, k_rows, kcols);
    let wv_deq = dequant_matrix(QuantType::Q4_0, &wv_raw, v_rows, kcols);
    let x16 = lcg_vec(994, 16 * kcols, 0.5);
    let x16_b = dev.alloc_shared_init(&x16, None).unwrap();
    for &(nt, k_eq_v) in &[(12u32, false), (16u32, true), (16u32, false)] {
        let qo = dev.alloc_shared_zeroed((nt as usize) * q_rows * 4, None).unwrap();
        let ko = dev.alloc_shared_zeroed((nt as usize) * k_rows * 4, None).unwrap();
        let vo = dev.alloc_shared_zeroed((nt as usize) * v_rows * 4, None).unwrap();
        let wqv = PackedQ4_0View { qs: &pq_qb.full_view(), scales: &pq_sb.full_view(), n_rows: q_rows as u32, n_cols: kcols as u32 };
        let wkv = PackedQ4_0View { qs: &pk_qb.full_view(), scales: &pk_sb.full_view(), n_rows: k_rows as u32, n_cols: kcols as u32 };
        let wvv = PackedQ4_0View { qs: &pv_qb.full_view(), scales: &pv_sb.full_view(), n_rows: v_rows as u32, n_cols: kcols as u32 };
        let cmd = CommandBatch::begin(&dev, None, None).unwrap();
        kernels.quant_packed_qkv_q4_0(&cmd, k_eq_v, &x16_b.view(0, (nt as usize) * kcols * 4), wqv, wkv, (!k_eq_v).then_some(wvv), &qo.full_view(), &ko.full_view(), &vo.full_view(), nt).unwrap();
        cmd.commit_and_wait().unwrap();
        let cpu_mm = |w_deq: &[f32], nr: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; (nt as usize) * nr];
            for t in 0..nt as usize {
                for r in 0..nr {
                    out[t * nr + r] = w_deq[r * kcols..(r + 1) * kcols].iter().zip(x16[t * kcols..(t + 1) * kcols].iter()).map(|(a, b)| a * b).sum();
                }
            }
            out
        };
        assert!(max_abs_diff(&qo.read_vec::<f32>((nt as usize) * q_rows), &cpu_mm(&wq_deq, q_rows)) < 5e-3);
        assert!(max_abs_diff(&ko.read_vec::<f32>((nt as usize) * k_rows), &cpu_mm(&wk_deq, k_rows)) < 5e-3);
        if !k_eq_v {
            assert!(max_abs_diff(&vo.read_vec::<f32>((nt as usize) * v_rows), &cpu_mm(&wv_deq, v_rows)) < 5e-3);
        }
    }

    let ff2112 = 2112usize;
    let wg_f32 = lcg_vec(995, ff2112 * kcols, 0.08);
    let wu_f32 = lcg_vec(996, ff2112 * kcols, 0.08);
    let wg_raw = quantize_matrix(QuantType::Q4_0, &wg_f32, ff2112, kcols);
    let wu_raw = quantize_matrix(QuantType::Q4_0, &wu_f32, ff2112, kcols);
    let (pg_q, pg_s) = pack_test_q4_0(&wg_raw, ff2112, kcols);
    let (pu_q, pu_s) = pack_test_q4_0(&wu_raw, ff2112, kcols);
    let pg_qb = dev.alloc_shared_init(&pg_q, None).unwrap();
    let pg_sb = dev.alloc_shared_init(&pg_s, None).unwrap();
    let pu_qb = dev.alloc_shared_init(&pu_q, None).unwrap();
    let pu_sb = dev.alloc_shared_init(&pu_s, None).unwrap();
    let wg_deq = dequant_matrix(QuantType::Q4_0, &wg_raw, ff2112, kcols);
    let wu_deq = dequant_matrix(QuantType::Q4_0, &wu_raw, ff2112, kcols);
    let wgv = PackedQ4_0View { qs: &pg_qb.full_view(), scales: &pg_sb.full_view(), n_rows: ff2112 as u32, n_cols: kcols as u32 };
    let wuv = PackedQ4_0View { qs: &pu_qb.full_view(), scales: &pu_sb.full_view(), n_rows: ff2112 as u32, n_cols: kcols as u32 };
    for &nt in &[2u32, 3u32, 4u32, 8u32, 12u32, 16u32] {
        let io = dev.alloc_shared_zeroed((nt as usize) * ff2112 * 4, None).unwrap();
        let cmd = CommandBatch::begin(&dev, None, None).unwrap();
        kernels.dense_mlp_gate_up_packed_q4_0(&cmd, &x16_b.view(0, (nt as usize) * kcols * 4), wgv, wuv, &io.full_view(), nt).unwrap();
        cmd.commit_and_wait().unwrap();
        let got = io.read_vec::<f32>((nt as usize) * ff2112);
        let mut cpu_gu = vec![0.0f32; (nt as usize) * ff2112];
        for t in 0..nt as usize {
            for r in 0..ff2112 {
                let g: f32 = wg_deq[r * kcols..(r + 1) * kcols].iter().zip(x16[t * kcols..(t + 1) * kcols].iter()).map(|(a, b)| a * b).sum();
                let u: f32 = wu_deq[r * kcols..(r + 1) * kcols].iter().zip(x16[t * kcols..(t + 1) * kcols].iter()).map(|(a, b)| a * b).sum();
                cpu_gu[t * ff2112 + r] = gelu_tanh(g) * u;
            }
        }
        let d_gu = max_abs_diff(&got, &cpu_gu);
        assert!(d_gu < 5e-3, "ff=2112 GU nt={nt} diff={d_gu}");
    }
}
