//! Tests for the GPU f64 reference (`loopy reference --device gpu`, kernels/qwen4_ref_f64.cu).
//!
//! The GPU reference repeats the CPU reference's arithmetic, so these tests compare bit
//! patterns, not tolerances:
//! - `gpu_ref_dequant_and_matvec_match_cpu_synthetic`: every supported GGML type, random blocks.
//! - `gpu_ref_forward_matches_cpu_ref_synthetic`: the whole forward pass on the synthetic
//!   mini Qwen4 (dense and Lightning Indexer QSA, GDN, PLE, MoE), plus snapshot and restore.
//! - `gpu_ref_dequant_matches_cpu_real_model` (ignored, needs `LOOPY_QWEN4_MODEL`): dequant and
//!   matvec on real tensors of every type in the GGUF.
//! - The ignored exhaustive math tests check every relevant f32 against the CPU reference
//!   and, on Linux with glibc, against the original system math implementation.
//!
//! Run the ignored ones with
//! `cargo test --release -p loopy-cuda --features cuda --test qwen4_ref_gpu -- --ignored --nocapture`.
#![cfg(all(feature = "cuda", not(target_os = "macos")))]

use std::sync::Arc;

use loopy_core::{matvec_quant, qwen4_ref_math, set_ref_compute, CpuQwen4Model, CpuQwen4State};
use loopy_cuda::{gpu_ref_dequant, gpu_ref_math, gpu_ref_matvec, GpuQwen4Ref};
use loopy_gguf::{
    build_mini_qwen4_gguf, dequantize_row, quantize_row, GgmlType, GgufFile, MiniQwen4Spec,
};

const TYPES: [GgmlType; 7] = [
    GgmlType::F32,
    GgmlType::F16,
    GgmlType::BF16,
    GgmlType::Q8_0,
    GgmlType::Q5_0,
    GgmlType::Q4_K,
    GgmlType::Q6_K,
];

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn f32(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    /// A random finite f16 bit pattern (including subnormals and both signs).
    fn finite_f16(&mut self) -> [u8; 2] {
        let v = (self.next() & 0xffff) as u16;
        let v = if (v >> 10) & 0x1f == 0x1f { v & !0x4000 } else { v };
        v.to_le_bytes()
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn cpu_dequant(ty: GgmlType, raw: &[u8], n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n];
    dequantize_row(ty, raw, &mut out).expect("cpu dequant");
    out
}

/// Random raw blocks: every byte random except the f16 block scales, which are made finite.
fn random_raw(ty: GgmlType, n: usize, rng: &mut Rng) -> Vec<u8> {
    let bytes = ty.row_byte_size(n as u64).unwrap();
    let mut raw: Vec<u8> = (0..bytes).map(|_| rng.next() as u8).collect();
    let (block, f16_offsets): (usize, &[usize]) = match ty {
        GgmlType::Q8_0 => (34, &[0]),
        GgmlType::Q5_0 => (22, &[0]),
        GgmlType::Q4_K => (144, &[0, 2]),
        GgmlType::Q6_K => (210, &[208]),
        GgmlType::F16 => (2, &[0]),
        GgmlType::BF16 => {
            // Keep values finite: exponent byte below 0xff.
            for c in raw.chunks_mut(2) {
                if c[1] & 0x7f == 0x7f && c[0] & 0x80 != 0 {
                    c[1] &= 0xbf;
                }
            }
            return raw;
        }
        GgmlType::F32 => {
            for c in raw.chunks_mut(4) {
                c.copy_from_slice(&rng.f32().to_le_bytes());
            }
            return raw;
        }
        _ => unreachable!(),
    };
    for blk in raw.chunks_mut(block) {
        for &o in f16_offsets {
            let h = rng.finite_f16();
            blk[o..o + 2].copy_from_slice(&h);
        }
    }
    raw
}

#[test]
fn gpu_ref_dequant_and_matvec_match_cpu_synthetic() {
    set_ref_compute(1, true);
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for ty in TYPES {
        let cols = 1024usize;
        let rows = 37usize;
        for variant in 0..2 {
            let raw: Vec<u8> = if variant == 0 {
                let vals: Vec<f32> = (0..rows * cols).map(|_| rng.f32() * 3.0).collect();
                let mut r = Vec::new();
                for row in vals.chunks(cols) {
                    r.extend(quantize_row(ty, row).expect("quantize"));
                }
                r
            } else {
                random_raw(ty, rows * cols, &mut rng)
            };
            let n = rows * cols;
            let gpu = gpu_ref_dequant(ty, &raw, n).expect("gpu dequant");
            let cpu = cpu_dequant(ty, &raw, n);
            assert_eq!(bits(&gpu), bits(&cpu), "{ty:?} dequant (variant {variant})");

            let x: Vec<f32> = (0..cols).map(|_| rng.f32()).collect();
            let mut cpu_out = vec![0.0f32; rows];
            matvec_quant(ty, &raw, rows, cols, &x, &mut cpu_out).expect("cpu matvec");
            let gpu_out = gpu_ref_matvec(ty, &raw, rows, cols, &x).expect("gpu matvec");
            assert_eq!(bits(&gpu_out), bits(&cpu_out), "{ty:?} matvec (variant {variant})");
        }
    }
    // A row length that is not a multiple of 8 exercises the tail of the f64 dot product.
    let raw = random_raw(GgmlType::F32, 3 * 13, &mut rng);
    let x: Vec<f32> = (0..13).map(|_| rng.f32()).collect();
    let mut cpu_out = vec![0.0f32; 3];
    matvec_quant(GgmlType::F32, &raw, 3, 13, &x, &mut cpu_out).unwrap();
    let gpu_out = gpu_ref_matvec(GgmlType::F32, &raw, 3, 13, &x).unwrap();
    assert_eq!(bits(&gpu_out), bits(&cpu_out), "F32 matvec with tail");
}

#[test]
fn gpu_ref_forward_matches_cpu_ref_synthetic() {
    set_ref_compute(1, true);
    let spec = MiniQwen4Spec::default();
    let gguf = Arc::new(GgufFile::from_bytes(build_mini_qwen4_gguf(&spec)).expect("gguf"));
    let cpu = CpuQwen4Model::from_gguf(Arc::clone(&gguf)).expect("cpu model");
    let n_tok = 40usize;
    let mut gpu = GpuQwen4Ref::new(Arc::clone(&gguf), n_tok + 8, false).expect("gpu model");

    // 40 tokens cross indexer_top_k + kpool = 12, so QSA runs dense first, then sparse.
    let toks: Vec<u32> = (0..n_tok)
        .map(|i| ((i * 37 + 11) % (spec.vocab_size - 8)) as u32)
        .collect();
    let mut st = CpuQwen4State::new(cpu.config());
    let mut snap_cpu = None;
    for (pos, &t) in toks.iter().enumerate() {
        if pos == 20 {
            snap_cpu = Some(st.snapshot());
            gpu.snapshot().unwrap();
        }
        let want = pos % 3 != 1;
        let c = if want {
            cpu.forward_token(t, pos, &mut st).unwrap().logits
        } else {
            cpu.forward_token_no_logits(t, pos, &mut st).unwrap();
            Vec::new()
        };
        let g = gpu.forward(t, want).unwrap();
        assert_eq!(bits(&g), bits(&c), "logits differ at pos {pos}");
    }

    // Restore to pos 20 and run a different continuation on both.
    st.restore(snap_cpu.as_ref().unwrap());
    gpu.restore().unwrap();
    for pos in 20..n_tok {
        let t = ((pos * 13 + 5) % (spec.vocab_size - 8)) as u32;
        let c = cpu.forward_token(t, pos, &mut st).unwrap().logits;
        let g = gpu.forward(t, true).unwrap();
        assert_eq!(bits(&g), bits(&c), "logits differ after restore at pos {pos}");
    }

    // reset starts a fresh sequence.
    gpu.reset().unwrap();
    let mut st = CpuQwen4State::new(cpu.config());
    let c = cpu.forward_token(toks[0], 0, &mut st).unwrap().logits;
    let g = gpu.forward(toks[0], true).unwrap();
    assert_eq!(bits(&g), bits(&c), "logits differ after reset");
}

#[test]
#[ignore = "needs LOOPY_QWEN4_MODEL (Qwen4-35B-A3B GGUF) and a CUDA GPU"]
fn gpu_ref_dequant_matches_cpu_real_model() {
    set_ref_compute(1, true);
    let path = std::env::var("LOOPY_QWEN4_MODEL").expect("set LOOPY_QWEN4_MODEL");
    let gguf = GgufFile::open(&path).expect("open gguf");
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let mut seen: std::collections::BTreeMap<String, usize> = Default::default();
    for t in gguf.tensors() {
        if !TYPES.contains(&t.ggml_type) {
            println!("skip {} ({:?})", t.name, t.ggml_type);
            continue;
        }
        let key = format!("{:?}", t.ggml_type);
        let count = seen.entry(key).or_insert(0);
        let is_big = t.name.contains("token_embd") || t.name == "output.weight";
        // Up to 6 tensors per type, plus the embedding/LM-head/PLE tables.
        if *count >= 6 && !is_big {
            continue;
        }
        *count += 1;
        let data = gguf.tensor_data(t);
        let ne0 = t.dims[0] as usize;
        let rb = t.ggml_type.row_byte_size(t.dims[0]).unwrap();
        let n_rows = data.len() / rb;
        // Whole tensor when small, otherwise 64 random rows plus the first and last.
        let rows: Vec<usize> = if data.len() <= 8 << 20 {
            (0..n_rows).collect()
        } else {
            let mut r: Vec<usize> = (0..64).map(|_| (rng.next() as usize) % n_rows).collect();
            r.push(0);
            r.push(n_rows - 1);
            r
        };
        let mut raw = Vec::with_capacity(rows.len() * rb);
        for &r in &rows {
            raw.extend_from_slice(&data[r * rb..(r + 1) * rb]);
        }
        let n = rows.len() * ne0;
        let gpu = gpu_ref_dequant(t.ggml_type, &raw, n).expect("gpu dequant");
        let cpu = cpu_dequant(t.ggml_type, &raw, n);
        let bad = bits(&gpu).iter().zip(bits(&cpu)).filter(|(a, b)| *a != b).count();
        assert_eq!(bad, 0, "{} ({:?}): {bad} of {n} values differ", t.name, t.ggml_type);

        // Matvec on up to 64 of those rows with a random activation.
        let mrows = rows.len().min(64);
        let x: Vec<f32> = (0..ne0).map(|_| rng.f32()).collect();
        let mut cpu_out = vec![0.0f32; mrows];
        matvec_quant(t.ggml_type, &raw[..mrows * rb], mrows, ne0, &x, &mut cpu_out).unwrap();
        let gpu_out = gpu_ref_matvec(t.ggml_type, &raw[..mrows * rb], mrows, ne0, &x).unwrap();
        assert_eq!(bits(&gpu_out), bits(&cpu_out), "{} matvec", t.name);
        println!(
            "ok {} {:?} dims {:?}: {} rows dequantized, {mrows} rows matvec",
            t.name,
            t.ggml_type,
            t.dims_slice(),
            rows.len()
        );
    }
    println!("tensors checked per type: {seen:?}");
}

#[test]
fn gpu_ref_math_matches_cpu_sampled() {
    for base in [0x3d80_0000, 0x3efd_8000, 0x4107_8000, 0xbe00_0000] {
        let exp = gpu_ref_math(0, base, 65536).expect("gpu expf");
        let log = gpu_ref_math(1, base, 65536).expect("gpu log1pf");
        for (i, (e, l)) in exp.into_iter().zip(log).enumerate() {
            let x = f32::from_bits(base + i as u32);
            assert_eq!(e.to_bits(), qwen4_ref_math::exp(x).to_bits(), "exp({x})");
            assert_eq!(l.to_bits(), qwen4_ref_math::ln_1p(x).to_bits(), "ln_1p({x})");
        }
    }
}

#[test]
#[ignore = "exhaustive over 2^32 inputs, needs a CUDA GPU"]
fn gpu_ref_math_matches_cpu_exhaustive() {
    check_math(qwen4_ref_math::exp, qwen4_ref_math::ln_1p);
}

// The GPU polynomial targets the glibc FMA implementation specifically. Keep
// this independent comparison where glibc is the native C library.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[test]
#[ignore = "exhaustive over 2^32 inputs, needs a CUDA GPU and glibc with FMA"]
fn gpu_ref_math_matches_libm_exhaustive() {
    check_math(f32::exp, f32::ln_1p);
}

fn check_math(exp: impl Fn(f32) -> f32, ln_1p: impl Fn(f32) -> f32) {
    let chunk = 1usize << 24;
    let mut exp_bad = 0u64;
    let mut log_bad = 0u64;
    let mut start: u64 = 0;
    while start < 1u64 << 32 {
        let s = start as u32;
        let g = gpu_ref_math(0, s, chunk).expect("gpu expf");
        for (i, gv) in g.iter().enumerate() {
            let x = f32::from_bits(s.wrapping_add(i as u32));
            if x.is_nan() {
                continue;
            }
            let c = exp(x);
            if gv.to_bits() != c.to_bits() {
                if exp_bad < 10 {
                    println!("expf mismatch x={x:e} ({:#010x}) gpu={gv:e} cpu={c:e}", x.to_bits());
                }
                exp_bad += 1;
            }
        }
        // log1pf is only used on exp() outputs (softplus with x <= 20): check (-1, 5e8].
        let lo = f32::from_bits(s);
        let hi = f32::from_bits(s.wrapping_add(chunk as u32 - 1));
        let relevant = |v: f32| v > -1.0 && v <= 5.0e8;
        if relevant(lo) || relevant(hi) {
            let g = gpu_ref_math(1, s, chunk).expect("gpu log1pf");
            for (i, gv) in g.iter().enumerate() {
                let x = f32::from_bits(s.wrapping_add(i as u32));
                if !relevant(x) {
                    continue;
                }
                let c = ln_1p(x);
                if gv.to_bits() != c.to_bits() {
                    if log_bad < 50 {
                        println!("log1pf mismatch x={x:e} ({:#010x}) gpu={gv:e} cpu={c:e}", x.to_bits());
                    }
                    log_bad += 1;
                }
            }
        }
        start += chunk as u64;
    }
    println!("expf mismatches: {exp_bad}, log1pf mismatches: {log_bad}");
    assert_eq!(exp_bad, 0, "expf differs from the CPU reference");
    assert_eq!(log_bad, 0, "log1pf differs from the CPU reference");
}
