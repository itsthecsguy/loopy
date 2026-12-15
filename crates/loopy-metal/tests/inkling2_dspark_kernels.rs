#![cfg(target_os = "macos")]
//! Unit parity tests for `loopy_metal::inkling2_dspark` (`ShaderSuite::Inkling2DSpark`).

use std::sync::Arc;

use half::{bf16, f16};
use loopy_core::ops::{rms_norm, rope_neox_inplace};
use loopy_gguf::{dequantize_row, quantize_row_q4_0, quantize_row_q8_0, GgmlType};
use loopy_metal::inkling2_dspark::*;
use loopy_metal::inkling2_quant::{Ink2Mat, Ink2ScaleView, Inkling2QuantKernels};
use loopy_metal::{BufferView, CommandBatch, MetalDevice, MetalError, PipelineCache, QuantType};

struct Ctx {
    dev: MetalDevice,
    q: Inkling2QuantKernels,
    ds: Inkling2DSparkKernels,
}

fn ctx() -> Ctx {
    let dev = MetalDevice::system_default().expect("Metal device");
    let cache = Arc::new(PipelineCache::new(dev.clone()));
    let q = Inkling2QuantKernels::new(cache.clone()).expect("Inkling2QuantKernels");
    let ds = Inkling2DSparkKernels::new(cache).expect("Inkling2DSparkKernels");
    Ctx { dev, q, ds }
}

impl Ctx {
    fn upload<T: zerocopy::IntoBytes + zerocopy::Immutable>(&self, data: &[T]) -> BufferView {
        if data.is_empty() {
            self.dev.alloc_shared_zeroed(16, None).unwrap().full_view()
        } else {
            self.dev.alloc_shared_init(data, None).unwrap().full_view()
        }
    }

    fn zeros(&self, bytes: usize) -> BufferView {
        self.dev.alloc_shared_zeroed(bytes.max(16), None).unwrap().full_view()
    }

    fn run(&self, f: impl FnOnce(&CommandBatch<'_>) -> Result<(), MetalError>) {
        let cmd = CommandBatch::begin_concurrent(&self.dev, None, Some("dspark_ktest")).unwrap();
        f(&cmd).unwrap();
        cmd.commit_and_wait().unwrap();
    }
}

fn read<T: Copy>(v: &BufferView, n: usize) -> Vec<T> {
    assert!(n * std::mem::size_of::<T>() <= v.len);
    unsafe {
        std::slice::from_raw_parts(v.buffer.contents_ptr().add(v.offset).cast::<T>(), n).to_vec()
    }
}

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
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn quantize_mat(ty: QuantType, rows: usize, cols: usize, seed: u64) -> (Vec<u8>, Vec<f32>) {
    let mut rng = Rng::new(seed);
    let src = rng.vec(rows * cols, 0.5);
    let gty = match ty {
        QuantType::F32 => GgmlType::F32,
        QuantType::F16 => GgmlType::F16,
        QuantType::BF16 => GgmlType::BF16,
        QuantType::Q8_0 => GgmlType::Q8_0,
        QuantType::Q4_0 => GgmlType::Q4_0,
        other => panic!("unexpected type {other:?}"),
    };
    let rb = gty.row_byte_size(cols as u64).unwrap();
    let mut bytes = Vec::with_capacity(rows * rb);
    for r in 0..rows {
        let row = &src[r * cols..(r + 1) * cols];
        match ty {
            QuantType::F32 => {
                for &v in row {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            QuantType::F16 => {
                for &v in row {
                    bytes.extend_from_slice(&f16::from_f32(v).to_bits().to_le_bytes());
                }
            }
            QuantType::BF16 => {
                for &v in row {
                    bytes.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
                }
            }
            QuantType::Q8_0 => bytes.extend_from_slice(&quantize_row_q8_0(row).unwrap()),
            QuantType::Q4_0 => bytes.extend_from_slice(&quantize_row_q4_0(row).unwrap()),
            _ => unreachable!(),
        }
    }
    let mut ref_w = vec![0.0f32; rows * cols];
    for r in 0..rows {
        dequantize_row(
            gty,
            &bytes[r * rb..(r + 1) * rb],
            &mut ref_w[r * cols..(r + 1) * cols],
        )
        .unwrap();
    }
    (bytes, ref_w)
}

#[test]
fn ctx_mix_norm_linear_and_ring_matches_cpu() {
    let c = ctx();
    let mut rng = Rng::new(11);
    for (d, n_tok, tok_off, ring_cap, pos0) in [
        (64usize, 5usize, 1usize, 0usize, 0usize),
        (2304, 4, 2, 16, 14),
    ] {
        let n_feats = 4;
        let cap_tok = 8;
        let tap_feat_stride = cap_tok * d;
        let taps = rng.vec(n_feats * tap_feat_stride, 1.0);
        let mix = rng.vec(n_feats, 0.8);
        let norm: Vec<f32> = rng.vec(d, 0.5).into_iter().map(|v| v + 1.0).collect();
        let eps = 1e-6f32;

        let out_rows = if ring_cap > 0 { ring_cap } else { n_tok };
        let g_taps = c.upload(&taps);
        let g_mix = c.upload(&mix);
        let g_norm = c.upload(&norm);
        let g_out = c.zeros(out_rows * d * 4);

        c.run(|cmd| {
            c.ds.ctx_mix_norm(
                cmd,
                &g_taps,
                &g_mix,
                &g_norm,
                &g_out,
                n_tok as u32,
                d as u32,
                n_feats as u32,
                tap_feat_stride as u32,
                tok_off as u32,
                d as u32,
                pos0 as u32,
                ring_cap as u32,
                eps,
            )
        });
        let got = read::<f32>(&g_out, out_rows * d);
        for t in 0..n_tok {
            let mut acc = vec![0.0f32; d];
            for f in 0..n_feats {
                let row = &taps[f * tap_feat_stride + (tok_off + t) * d..][..d];
                for j in 0..d {
                    acc[j] += mix[f] * row[j];
                }
            }
            let mut want = vec![0.0f32; d];
            rms_norm(&acc, Some(&norm), eps, &mut want);
            let dst_row = if ring_cap > 0 { (pos0 + t) % ring_cap } else { t };
            let diff = max_abs_diff(&got[dst_row * d..(dst_row + 1) * d], &want);
            assert!(diff < 1e-5, "d={d} t={t} max_abs_diff {diff}");
        }
    }
}

#[test]
fn head_norm_rope_f32_and_f16_kv_matches_cpu() {
    let c = ctx();
    let mut rng = Rng::new(22);

    // 1. In-place F32 (block Q/K), partial rope_dim < hd.
    {
        let (n_tok, n_heads, hd, rope_dim, pos0) = (4, 6, 32, 16, 7);
        let mut x = rng.vec(n_tok * n_heads * hd, 1.0);
        let w: Vec<f32> = rng.vec(hd, 0.3).into_iter().map(|v| v + 1.0).collect();
        let (theta, eps) = (1.0e6f32, 1e-6f32);

        let gx = c.upload(&x);
        let gw = c.upload(&w);
        c.run(|cmd| {
            c.ds.head_norm_rope(
                cmd,
                &gx,
                None,
                &gw,
                &gx,
                None,
                n_tok as u32,
                n_heads as u32,
                hd as u32,
                rope_dim as u32,
                pos0 as u32,
                (n_heads * hd) as u32,
                0,
                (n_heads * hd) as u32,
                0,
                false,
                theta,
                eps,
            )
        });
        let got = read::<f32>(&gx, x.len());
        let mut tmp = vec![0.0f32; hd];
        for t in 0..n_tok {
            for h in 0..n_heads {
                let head = &mut x[(t * n_heads + h) * hd..][..hd];
                rms_norm(head, Some(&w), eps, &mut tmp);
                rope_neox_inplace(&mut tmp, pos0 + t, theta, rope_dim, None);
                head.copy_from_slice(&tmp);
            }
        }
        let diff = max_abs_diff(&got, &x);
        assert!(diff < 1e-5, "F32 head_norm_rope diff {diff}");
    }

    // 2. Ring-buffered F16 K + V copy (ctx_k / ctx_v injection).
    {
        let (n_tok, n_heads, hd, rope_dim, pos0, kv_cap) = (5, 8, 128, 128, 6, 8);
        let k_src = rng.vec(n_tok * n_heads * hd, 1.0);
        let v_src = rng.vec(n_tok * n_heads * hd, 1.0);
        let w: Vec<f32> = rng.vec(hd, 0.3).into_iter().map(|v| v + 1.0).collect();
        let (theta, eps) = (1.0e6f32, 1e-6f32);

        let gk_src = c.upload(&k_src);
        let gv_src = c.upload(&v_src);
        let gw = c.upload(&w);
        let kv_dim = n_heads * hd;
        let gk_dst = c.zeros(kv_cap * kv_dim * 2);
        let gv_dst = c.zeros(kv_cap * kv_dim * 2);

        c.run(|cmd| {
            c.ds.head_norm_rope(
                cmd,
                &gk_src,
                Some(&gv_src),
                &gw,
                &gk_dst,
                Some(&gv_dst),
                n_tok as u32,
                n_heads as u32,
                hd as u32,
                rope_dim as u32,
                pos0 as u32,
                kv_dim as u32,
                kv_dim as u32,
                0,
                kv_cap as u32,
                true,
                theta,
                eps,
            )
        });
        let got_k = read::<f16>(&gk_dst, kv_cap * kv_dim);
        let got_v = read::<f16>(&gv_dst, kv_cap * kv_dim);

        let mut tmp = vec![0.0f32; hd];
        for t in 0..n_tok {
            let row = (pos0 + t) % kv_cap;
            for h in 0..n_heads {
                let s = (t * n_heads + h) * hd;
                let dst = row * kv_dim + h * hd;
                rms_norm(&k_src[s..s + hd], Some(&w), eps, &mut tmp);
                rope_neox_inplace(&mut tmp, pos0 + t, theta, rope_dim, None);
                for ch in 0..hd {
                    let want_k = f16::from_f32(tmp[ch]).to_f32();
                    let gk = got_k[dst + ch].to_f32();
                    assert!((gk - want_k).abs() < 2e-3, "K diff at t={t} h={h} ch={ch}");
                    let want_v = f16::from_f32(v_src[s + ch]).to_f32();
                    let gv = got_v[dst + ch].to_f32();
                    assert!((gv - want_v).abs() < 2e-3, "V diff at t={t} h={h} ch={ch}");
                }
            }
        }
    }
}

#[test]
fn block_attn_matches_cpu_including_swa_and_split_k() {
    let c = ctx();
    let mut rng = Rng::new(33);

    for (n_ctx, len, nh, nkv, hd, swa_win, is_swa) in [
        // Exact sliding window boundary: n_ctx=9, swa=6 hides keys 0..=3, keeps 4..=8.
        (9usize, 8usize, 4usize, 2usize, 16usize, 6usize, true),
        // Same shapes, full attention.
        (9, 8, 4, 2, 16, 6, false),
        // Multi-split (> DSPARK_SPLIT_KEYS=128) with real head geometry (24/8, hd=128).
        (310, 8, 24, 8, 128, 1025, true),
    ] {
        let kv_cap = n_ctx + 16;
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let q = rng.vec(len * q_dim, 0.7);
        let ctx_k_f32: Vec<f32> = rng.vec(n_ctx * kv_dim, 0.7);
        let ctx_v_f32: Vec<f32> = rng.vec(n_ctx * kv_dim, 0.7);
        let mut ctx_k_f16 = vec![f16::ZERO; kv_cap * kv_dim];
        let mut ctx_v_f16 = vec![f16::ZERO; kv_cap * kv_dim];
        for p in 0..n_ctx {
            let rp = p % kv_cap;
            for j in 0..kv_dim {
                ctx_k_f16[rp * kv_dim + j] = f16::from_f32(ctx_k_f32[p * kv_dim + j]);
                ctx_v_f16[rp * kv_dim + j] = f16::from_f32(ctx_v_f32[p * kv_dim + j]);
            }
        }
        let blk_k = rng.vec(len * kv_dim, 0.7);
        let blk_v = rng.vec(len * kv_dim, 0.7);
        let scale = 1.0f32 / (hd as f32).sqrt();

        let g_q = c.upload(&q);
        let g_ck = c.upload(&ctx_k_f16);
        let g_cv = c.upload(&ctx_v_f16);
        let g_bk = c.upload(&blk_k);
        let g_bv = c.upload(&blk_v);
        let max_splits = (n_ctx + len).div_ceil(DSPARK_SPLIT_KEYS as usize).max(1);
        let g_part = c.zeros(dspark_attn_partial_floats(len, max_splits, nh, hd) * 4);
        let g_out = c.zeros(len * q_dim * 4);

        c.run(|cmd| {
            c.ds.block_attn(
                cmd,
                &g_q,
                &g_ck,
                &g_cv,
                &g_bk,
                &g_bv,
                &g_part,
                &g_out,
                n_ctx as u32,
                len as u32,
                nh as u32,
                nkv as u32,
                hd as u32,
                swa_win as u32,
                is_swa,
                kv_cap as u32,
                scale,
            )
        });
        let got = read::<f32>(&g_out, len * q_dim);

        let group = nh / nkv;
        let vis: Vec<usize> = (0..n_ctx)
            .filter(|&p| !(is_swa && swa_win > 0 && n_ctx >= swa_win && n_ctx - p >= swa_win))
            .collect();
        let mut want = vec![0.0f32; len * q_dim];
        for t in 0..len {
            for h in 0..nh {
                let hk = h / group;
                let qh = &q[t * q_dim + h * hd..][..hd];
                let mut scores = Vec::with_capacity(vis.len() + len);
                for &p in &vis {
                    let rp = p % kv_cap;
                    let mut d = 0.0f32;
                    for c_i in 0..hd {
                        d += qh[c_i] * ctx_k_f16[rp * kv_dim + hk * hd + c_i].to_f32();
                    }
                    scores.push(d * scale);
                }
                for bi in 0..len {
                    let mut d = 0.0f32;
                    for c_i in 0..hd {
                        d += qh[c_i] * blk_k[bi * kv_dim + hk * hd + c_i];
                    }
                    scores.push(d * scale);
                }
                let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for (ki, &e) in exps.iter().enumerate() {
                    let w = e / sum;
                    for c_i in 0..hd {
                        let v_val = if ki < vis.len() {
                            let rp = vis[ki] % kv_cap;
                            ctx_v_f16[rp * kv_dim + hk * hd + c_i].to_f32()
                        } else {
                            blk_v[(ki - vis.len()) * kv_dim + hk * hd + c_i]
                        };
                        want[t * q_dim + h * hd + c_i] += w * v_val;
                    }
                }
            }
        }
        let diff = max_abs_diff(&got, &want);
        assert!(
            diff < 1e-4,
            "block_attn n_ctx={n_ctx} is_swa={is_swa} max_diff {diff}"
        );
    }
}

#[test]
fn elementwise_fill_add_norm_silu_match_cpu() {
    let c = ctx();
    let mut rng = Rng::new(44);
    let (len, d, ff) = (5usize, 64usize, 128usize);

    let anchor_emb = rng.vec(d, 0.8);
    let mask_embd = rng.vec((len - 1) * d, 0.8);
    let mut x = vec![0.0f32; len * d];
    x[..d].copy_from_slice(&anchor_emb);
    let g_x = c.upload(&x);
    let g_mask = c.upload(&mask_embd);
    let emb_scale = 2.0f32;
    c.run(|cmd| {
        c.ds.fill_mask_scale(cmd, &g_mask, &g_x, len as u32, d as u32, emb_scale)
    });
    let got_x = read::<f32>(&g_x, len * d);
    let mut want_x = vec![0.0f32; len * d];
    want_x[..d].copy_from_slice(&anchor_emb);
    want_x[d..].copy_from_slice(&mask_embd);
    for v in &mut want_x {
        *v *= emb_scale;
    }
    assert!(max_abs_diff(&got_x, &want_x) < 1e-6);

    let add_in = rng.vec(len * d, 0.5);
    let norm_w: Vec<f32> = rng.vec(d, 0.2).into_iter().map(|v| v + 1.0).collect();
    let g_add = c.upload(&add_in);
    let g_nw = c.upload(&norm_w);
    let g_normed = c.zeros(len * d * 4);
    c.run(|cmd| {
        c.ds.add_rms_norm(
            cmd,
            &g_x,
            &g_add,
            &g_nw,
            &g_normed,
            len as u32,
            d as u32,
            d as u32,
            d as u32,
            d as u32,
            1e-6,
        )
    });
    let got_x2 = read::<f32>(&g_x, len * d);
    let got_n = read::<f32>(&g_normed, len * d);
    for t in 0..len {
        let mut row_want = vec![0.0f32; d];
        for i in 0..d {
            row_want[i] = want_x[t * d + i] + add_in[t * d + i];
        }
        assert!(max_abs_diff(&got_x2[t * d..(t + 1) * d], &row_want) < 1e-6);
        let mut norm_want = vec![0.0f32; d];
        rms_norm(&row_want, Some(&norm_w), 1e-6, &mut norm_want);
        assert!(max_abs_diff(&got_n[t * d..(t + 1) * d], &norm_want) < 1e-5);
    }

    let gate = rng.vec(len * ff, 1.0);
    let up = rng.vec(len * ff, 1.0);
    let g_gate = c.upload(&gate);
    let g_up = c.upload(&up);
    let g_silu = c.zeros(len * ff * 4);
    c.run(|cmd| {
        c.ds.silu_mul(cmd, &g_gate, &g_up, &g_silu, (len * ff) as u32)
    });
    let got_silu = read::<f32>(&g_silu, len * ff);
    let want_silu: Vec<f32> = gate
        .iter()
        .zip(&up)
        .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
        .collect();
    assert!(max_abs_diff(&got_silu, &want_silu) < 1e-6);
}

#[test]
fn markov_chain_matches_cpu_across_quants() {
    let c = ctx();
    let mut rng = Rng::new(55);

    for (r, d, vocab, k, w1_ty, w2_ty, softcap, has_bias, seed) in [
        // Mini-DSpark shape (tail-safe r=8 < 16, joint_dim=144 < mult of 64)
        (8usize, 64usize, 300usize, 4usize, QuantType::BF16, QuantType::BF16, 30.0f32, true, 100u64),
        // Real-style vectorized rank r=256 with BF16, Q8_0, Q4_0 and odd vocab not % 16
        (256, 128, 523, 3, QuantType::BF16, QuantType::BF16, 30.0, true, 200),
        (256, 128, 523, 3, QuantType::BF16, QuantType::Q8_0, 30.0, false, 300),
        (256, 128, 523, 3, QuantType::Q8_0, QuantType::Q4_0, 0.0, true, 400),
    ] {
        let joint_dim = 2 * r + 2 * d;
        let (w1_bytes, w1_ref) = quantize_mat(w1_ty, vocab, r, seed + 1);
        let (w2_bytes, w2_ref) = quantize_mat(w2_ty, vocab, r, seed + 2);
        let (jp_bytes, jp_ref) = quantize_mat(QuantType::BF16, 3 * r, joint_dim, seed + 3);
        let w2_b = if has_bias { rng.vec(vocab, 0.4) } else { Vec::new() };
        let joint_b = rng.vec(3 * r, 0.25);
        let hid = rng.vec((k + 1) * d, 0.4);
        let f_rnn_rows = 8usize;
        let f_rnn_row = 5usize;
        let f_rnn = rng.vec(f_rnn_rows * d, 0.4);
        let base_logits = rng.vec(k * vocab, 1.5);
        let anchor = (seed as u32) % (vocab as u32);

        let g_w1 = c.upload(&w1_bytes);
        let g_w2 = c.upload(&w2_bytes);
        let g_w2_b = has_bias.then(|| c.upload(&w2_b));
        let g_jp = c.upload(&jp_bytes);
        let g_jb = c.upload(&joint_b);
        let g_hid = c.upload(&hid);
        let g_frnn = c.upload(&f_rnn);
        let g_base = c.upload(&base_logits);

        let g_s = c.zeros(r * 4);
        let g_joint = c.zeros(joint_dim * 4);
        let g_jraw = c.zeros(3 * r * 4);
        let g_m = c.zeros(r * 4);
        let n_tg = vocab.div_ceil(DSPARK_VOCAB_ROWS_PER_TG as usize);
        let g_part = c.zeros(n_tg * 3 * 4);
        let g_prev = c.zeros(4);
        let g_toks = c.zeros(k * 4);
        let g_conf = c.zeros(k * 4);
        let g_dbg = c.zeros(k * vocab * 4);

        c.run(|cmd| {
            c.ds.markov_init(cmd, &g_s, &g_prev, r as u32, anchor)?;
            cmd.memory_barrier_buffers();
            for j in 0..k {
                c.ds.markov_joint_prep(
                    cmd,
                    w1_ty,
                    &g_s,
                    &g_w1,
                    &g_prev,
                    &g_hid,
                    &g_frnn,
                    &g_joint,
                    r as u32,
                    d as u32,
                    j as u32,
                    f_rnn_row as u32,
                )?;
                cmd.memory_barrier_buffers();
                c.q.gemv_multi(
                    cmd,
                    &[Ink2Mat {
                        w: g_jp.clone(),
                        ty: QuantType::BF16,
                        rows: (3 * r) as u32,
                        cols: joint_dim as u32,
                        out: g_jraw.clone(),
                        out_stride: (3 * r) as u32,
                        scale: Ink2ScaleView::none(),
                    }],
                    &g_joint,
                    joint_dim as u32,
                    1,
                )?;
                cmd.memory_barrier_buffers();
                c.ds.markov_gru_step(cmd, &g_s, &g_jraw, &g_jb, &g_m, r as u32)?;
                cmd.memory_barrier_buffers();
                c.ds.markov_vocab_step(
                    cmd,
                    w2_ty,
                    &g_w2,
                    g_w2_b.as_ref(),
                    &g_base,
                    &g_m,
                    &g_part,
                    Some(&g_dbg),
                    &g_toks,
                    &g_conf,
                    &g_prev,
                    r as u32,
                    vocab as u32,
                    j as u32,
                    softcap,
                )?;
                cmd.memory_barrier_buffers();
            }
            Ok(())
        });

        let got_toks = read::<u32>(&g_toks, k);
        let got_conf = read::<f32>(&g_conf, k);
        let got_dbg = read::<f32>(&g_dbg, k * vocab);

        let mut s = vec![0.0f32; r];
        let mut prev = anchor;
        let fr_row = &f_rnn[f_rnn_row * d..(f_rnn_row + 1) * d];
        for j in 0..k {
            let mut joint = Vec::with_capacity(joint_dim);
            joint.extend_from_slice(&s);
            joint.extend_from_slice(&w1_ref[prev as usize * r..][..r]);
            joint.extend_from_slice(&hid[(j + 1) * d..][..d]);
            joint.extend_from_slice(fr_row);
            let mut j_raw = vec![0.0f32; 3 * r];
            for row in 0..(3 * r) {
                let mut acc = 0.0f32;
                for col in 0..joint_dim {
                    acc += jp_ref[row * joint_dim + col] * joint[col];
                }
                j_raw[row] = acc + joint_b[row];
            }
            for i in 0..r {
                let g = 1.0f32 / (1.0f32 + (-j_raw[i]).exp());
                let cand = j_raw[r + i].tanh();
                s[i] = cand + g * (s[i] - cand);
            }
            let m: Vec<f32> = j_raw[2 * r..].iter().map(|v| v.tanh()).collect();
            let mut col = vec![0.0f32; vocab];
            for row in 0..vocab {
                let mut acc = 0.0f32;
                for ci in 0..r {
                    acc += w2_ref[row * r + ci] * m[ci];
                }
                let mut v = base_logits[j * vocab + row] + acc + if has_bias { w2_b[row] } else { 0.0 };
                if softcap > 0.0 {
                    v = (v / softcap).tanh() * softcap;
                }
                col[row] = v;
            }
            let ldiff = max_abs_diff(&got_dbg[j * vocab..(j + 1) * vocab], &col);
            assert!(
                ldiff < 1e-4,
                "w1={w1_ty:?} w2={w2_ty:?} j={j} logits diff {ldiff}"
            );
            let mut best = 0usize;
            for (i, &v) in col.iter().enumerate() {
                if v > col[best] {
                    best = i;
                }
            }
            assert_eq!(got_toks[j], best as u32, "token mismatch at step {j}");
            let sum: f64 = col.iter().map(|&v| ((v - col[best]) as f64).exp()).sum();
            let want_c = (1.0 / sum) as f32;
            assert!(
                (got_conf[j] - want_c).abs() < 1e-5,
                "conf diff {} vs {}",
                got_conf[j],
                want_c
            );
            prev = got_toks[j];
        }
    }

    // Exact tie-break verification: lower token ID must win.
    let (r, vocab) = (16usize, 40usize);
    let g_w2 = c.zeros(vocab * r * 4);
    let mut base = vec![-1.0f32; vocab];
    base[7] = 3.5;
    base[16] = 3.5;
    base[39] = 3.5;
    let g_base = c.upload(&base);
    let g_m = c.zeros(r * 4);
    let g_part = c.zeros(vocab.div_ceil(16) * 3 * 4);
    let g_prev = c.zeros(4);
    let g_toks = c.zeros(4);
    let g_conf = c.zeros(4);
    c.run(|cmd| {
        c.ds.markov_vocab_step(
            cmd,
            QuantType::F32,
            &g_w2,
            None,
            &g_base,
            &g_m,
            &g_part,
            None,
            &g_toks,
            &g_conf,
            &g_prev,
            r as u32,
            vocab as u32,
            0,
            0.0,
        )
    });
    assert_eq!(read::<u32>(&g_toks, 1)[0], 7);
}
