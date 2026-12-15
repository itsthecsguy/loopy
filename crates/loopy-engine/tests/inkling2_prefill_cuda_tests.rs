#![cfg(not(target_os = "macos"))]
//! Inkling 2 fast prefill tests. They need a CUDA device, so they only run on the GPU box.
//!
//! Two layers of tests:
//! * Kernel tests run one GEMM launch against an f64 host reference built from the same
//!   encoded weights and activations (`loopy_cuda::inkling2_prefill_host` mirrors the device
//!   encoders bit for bit). They cover every weight format, activation tier and MoE tile class,
//!   so a wrong fragment layout shows up here as an O(1) error with a name on it.
//! * Engine tests compare the fast path with the exact window path on the synthetic model and
//!   on the real model under a per-tier tolerance, not bit for bit.
//!
//! Every test prints the differences it measured. Tighten the tolerances once real numbers
//! from the box are in.
//!
//! The real-model test is ignored by default. Point `LOOPY_INKLING2_GGUF` at the file and run
//! `cargo test -p loopy-engine --test inkling2_prefill_cuda_tests -- --ignored --nocapture`.

use std::sync::Arc;

use loopy_core::greedy_argmax;
use loopy_cuda::inkling2::Ink2Mat;
use loopy_cuda::inkling2_attn::{
    self as ka, Ink2PfFaArgs, INK2PF_FA_GQA3, INK2PF_FA_SINGLE_F16,
};
use loopy_cuda::inkling2_prefill::{
    self as pf, Ink2PfAct, Ink2PfAttnArgs, Ink2PfBgemmArgs, Ink2PfCombineArgs, Ink2PfCombineConvArgs,
    Ink2PfConvArgs, Ink2PfCtrlBatchArgs, Ink2PfMmArgs, Ink2PfPlan, Ink2PfPrepArgs, Ink2PfRouteArgs,
    Ink2PfSeg, INK2PF_ACT_BF16, INK2PF_ACT_BF16_SPLIT, INK2PF_ACT_FP4, INK2PF_ACT_FP4X2,
    INK2PF_ACT_INT16, INK2PF_ACT_INT8, INK2PF_BEPI_CTRL, INK2PF_BEPI_SPLIT, INK2PF_BEPI_STORE,
    INK2PF_BM, INK2PF_EPI_ARGMAX, INK2PF_EPI_SITU, INK2PF_EPI_STORE, INK2PF_FMT_BF16,
    INK2PF_FMT_F32, INK2PF_FMT_NVFP4, INK2PF_FMT_Q8_0, INK2PF_MM_BN128, INK2PF_MM_BN64,
    INK2PF_MM_CURSOR1, INK2PF_MM_PERSIST, INK2PF_PREP_BF16, INK2PF_PREP_FP4, INK2PF_PREP_INT16,
    INK2PF_PREP_INT8,
};
use loopy_cuda::inkling2_prefill_host::{self as host, Fp4Tier};
use loopy_cuda::{CudaBuffer, CudaStream};
use loopy_engine::{CudaInkling2Engine, Device, EngineConfig, Inkling2Weights, SamplingMode};
use loopy_gguf::{build_mini_inkling2_gguf, GgufFile, MiniInkling2Spec};

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

/// Tolerances of one activation tier: logits and state as `max |a - b| / max(1, max |a|)`, and
/// the exact-path logit gap under which two different greedy tokens count as a tie.
#[derive(Clone, Copy, Debug)]
struct Tol {
    logits: f32,
    state: f32,
    tie: f32,
}

/// Relative to the exact path. The FP4 tiers round activations to one or two E2M1 terms, and
/// on the 64-wide synthetic model with every expert selected that compounds over 16 visits.
/// Worst cases over every synthetic case on the RTX 5090: `int` 9.5e-4 in logits and 1.8e-3
/// in KV and history rows, `nvfp4x2` 9.5e-2 and 1.8e-1, `nvfp4` 0.82 and 1.09. The `nvfp4x2`
/// bounds keep about 1.4 times that, which still catches a wrong scale or nibble order. On
/// this model one FP4 term is as far from exact as noise, so the `nvfp4` bounds only check
/// that the output is finite and the greedy tokens stay within the tie margin. The FP4 GEMMs
/// themselves match their host models to 1e-7 in `test_kernel_moe_gemms_against_host`, and
/// on the real model `nvfp4` stays within 0.11 in logits of the exact path.
fn tol(tier: Fp4Tier) -> Tol {
    match tier {
        Fp4Tier::Int => Tol { logits: 5e-2, state: 5e-2, tie: 0.1 },
        Fp4Tier::Nvfp4x2 => Tol { logits: 0.15, state: 0.32, tie: 0.3 },
        Fp4Tier::Nvfp4 => Tol { logits: 1.5, state: 1.5, tie: 1.0 },
    }
}

fn rel_diff(want: &[f32], got: &[f32]) -> f32 {
    assert_eq!(want.len(), got.len());
    let scale = want.iter().fold(1.0f32, |m, x| m.max(x.abs()));
    let diff = want
        .iter()
        .zip(got.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(diff.is_finite(), "non-finite difference");
    diff / scale
}

/// True when the fast path picked the same greedy token, or one the exact path scored within
/// `margin` of its best.
fn same_or_tied(exact_logits: &[f32], fast_tok: u32, margin: f32) -> bool {
    let best = greedy_argmax(exact_logits);
    best == fast_tok || exact_logits[best as usize] - exact_logits[fast_tok as usize] <= margin
}

fn synthetic(spec: &MiniInkling2Spec, cfg: EngineConfig) -> CudaInkling2Engine {
    let gguf = Arc::new(GgufFile::from_bytes(build_mini_inkling2_gguf(spec)).expect("parse synthetic gguf"));
    let device = Device::system_default().expect("cuda device");
    let weights = Arc::new(Inkling2Weights::load_from_gguf_file(device, gguf).expect("load weights"));
    CudaInkling2Engine::new(weights, cfg).expect("engine")
}

fn test_tokens(n: usize, seed: usize, vocab: usize) -> Vec<u32> {
    (0..n).map(|i| ((i * 7 + 3 + seed * 13) % (vocab - 8)) as u32).collect()
}

/// Tiers this build and device run. `int` always, the FP4 tiers on sm_120a builds.
fn tiers(engine: &mut CudaInkling2Engine) -> Vec<Fp4Tier> {
    let mut out = vec![Fp4Tier::Int];
    for t in [Fp4Tier::Nvfp4x2, Fp4Tier::Nvfp4] {
        if engine.fast_prefill.set_tier(t) {
            out.push(t);
        }
    }
    engine.fast_prefill.set_tier(Fp4Tier::Int);
    if out.len() == 1 {
        eprintln!("FP4 tiers unavailable on this build or device, testing int only");
    }
    out
}

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 11
    }
    fn unit(&mut self) -> f64 {
        self.next() as f64 / (1u64 << 53) as f64
    }
    fn gauss(&mut self) -> f32 {
        let u1 = self.unit().max(1e-300);
        let u2 = self.unit();
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
    fn byte(&mut self) -> u8 {
        (self.next() & 0xFF) as u8
    }
}

// ---------------------------------------------------------------------------
// Kernel tests
// ---------------------------------------------------------------------------

/// Device buffers for one kernel test, freed with it.
struct Gpu {
    dev: Device,
    stream: CudaStream,
    bufs: Vec<Arc<CudaBuffer>>,
}

impl Gpu {
    fn new() -> Self {
        Self {
            dev: Device::system_default().expect("cuda device"),
            stream: CudaStream::new().expect("stream"),
            bufs: Vec::new(),
        }
    }

    fn zeros(&mut self, bytes: usize) -> u64 {
        let b = self.dev.alloc_zeroed(bytes.max(16) + 64, Some("pftest")).expect("alloc");
        let p = b.dev_ptr();
        self.bufs.push(b);
        p
    }

    fn up<T: zerocopy::IntoBytes + zerocopy::Immutable>(&mut self, data: &[T]) -> u64 {
        let p = self.zeros(std::mem::size_of_val(data));
        let b = self.bufs.last().unwrap();
        b.upload_pod_async(&self.stream, data).expect("upload");
        self.stream.synchronize().expect("sync");
        p
    }

    fn get_bytes(&self, ptr: u64, n: usize) -> Vec<u8> {
        self.stream.synchronize().expect("sync");
        let b = self.bufs.iter().find(|b| b.dev_ptr() == ptr).expect("unknown buffer");
        let mut out = vec![0u8; n];
        b.download_sync(&self.stream, &mut out).expect("download");
        out
    }

    fn get_f32(&self, ptr: u64, n: usize) -> Vec<f32> {
        self.get_bytes(ptr, n * 4)
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn get_u32(&self, ptr: u64, n: usize) -> Vec<u32> {
        self.get_bytes(ptr, n * 4)
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn sm_count(&self) -> u32 {
        self.dev.info().sm_count.max(1) as u32
    }
}

/// A weight matrix on the device and its exact values on the host (row scale included).
struct HostMat {
    mat: Ink2Mat,
    w: Vec<f64>,
}

fn make_mat(gpu: &mut Gpu, rng: &mut Lcg, fmt: u32, rows: usize, cols: usize, with_row_scale: bool) -> HostMat {
    let row_scale: Vec<f32> = (0..rows).map(|_| 0.5 + rng.unit() as f32).collect();
    let rs = |r: usize| if with_row_scale { row_scale[r] as f64 } else { 1.0 };
    let mut w = vec![0.0f64; rows * cols];
    let mut mat = Ink2Mat {
        fmt,
        n_rows: rows as u32,
        n_cols: cols as u32,
        ..Ink2Mat::default()
    };
    match fmt {
        INK2PF_FMT_Q8_0 => {
            let qs: Vec<i8> = (0..rows * cols).map(|_| ((rng.next() % 255) as i32 - 127) as i8).collect();
            let sc: Vec<u16> = (0..rows * cols / 32)
                .map(|_| half::f16::from_f32((0.5 + rng.unit() as f32) / 1270.0).to_bits())
                .collect();
            for r in 0..rows {
                for c in 0..cols {
                    let s = half::f16::from_bits(sc[r * cols / 32 + c / 32]).to_f32() as f64;
                    w[r * cols + c] = qs[r * cols + c] as f64 * s * rs(r);
                }
            }
            mat.qs = gpu.up(&qs);
            mat.scales = gpu.up(&sc);
        }
        INK2PF_FMT_NVFP4 => {
            let qs: Vec<u8> = (0..rows * cols / 2).map(|_| rng.byte()).collect();
            // Sanitized UE4M3 scales between 2^-5 and 1.75 (bit 7 clear, never 0x7F).
            let sc: Vec<u8> = (0..rows * cols / 16).map(|_| 0x10 + (rng.next() % 0x28) as u8).collect();
            for r in 0..rows {
                for c in 0..cols {
                    let byte = qs[r * cols / 2 + c / 2];
                    let code = (byte >> (4 * (c & 1))) & 0xF;
                    let v = host::e2m1_val(code) as f64 * host::ue4m3_val(sc[r * cols / 16 + c / 16]) as f64;
                    w[r * cols + c] = v / 16.0 * rs(r);
                }
            }
            // The 1/16 above keeps magnitudes like Q8_0's. Fold it into the row scale.
            let rsv: Vec<f32> = (0..rows).map(|r| rs(r) as f32 / 16.0).collect();
            mat.qs = gpu.up(&qs);
            mat.scales = gpu.up(&sc);
            mat.row_scale = gpu.up(&rsv);
            return HostMat { mat, w };
        }
        INK2PF_FMT_BF16 => {
            let bits: Vec<u16> = (0..rows * cols).map(|_| host::bf16_rn(rng.gauss() * 0.05)).collect();
            for r in 0..rows {
                for c in 0..cols {
                    w[r * cols + c] = host::bf16_val(bits[r * cols + c]) as f64 * rs(r);
                }
            }
            mat.qs = gpu.up(&bits);
        }
        INK2PF_FMT_F32 => {
            let v: Vec<f32> = (0..rows * cols).map(|_| rng.gauss() * 0.05).collect();
            for r in 0..rows {
                for c in 0..cols {
                    w[r * cols + c] = v[r * cols + c] as f64 * rs(r);
                }
            }
            mat.qs = gpu.up(&v);
        }
        _ => panic!("format {fmt}"),
    }
    if with_row_scale {
        mat.row_scale = gpu.up(&row_scale);
    }
    HostMat { mat, w }
}

/// Activation `x [n][k]` encoded on the device by the prep kernel (no norm), and the values the
/// GEMMs see, decoded on the host from the host mirror of the same encoder.
struct HostAct {
    act: Ink2PfAct,
    bf: (u64, u64),
    xq: Vec<f64>,
}

fn make_act(gpu: &mut Gpu, x: &[f32], n: usize, k: usize, kind: u32) -> HostAct {
    let xp = gpu.up(x);
    let mut prep = Ink2PfPrepArgs {
        x: xp,
        n_tok: n as u32,
        d: k as u32,
        eps: 1e-6,
        ..Ink2PfPrepArgs::default()
    };
    let mut act = Ink2PfAct { kind, ..Ink2PfAct::default() };
    let mut bf = (0u64, 0u64);
    let xq: Vec<f64> = match kind {
        INK2PF_ACT_INT8 => {
            act.q = gpu.zeros(n * k);
            act.scale = gpu.zeros(n * k / 32 * 4);
            prep.a_int = act;
            prep.flags = INK2PF_PREP_INT8;
            let mut out = Vec::with_capacity(n * k);
            for b in x.chunks_exact(32) {
                let (q, d) = host::quantize_int8_block(b);
                out.extend((0..32).map(|i| host::int8_val(q[i], d) as f64));
            }
            out
        }
        INK2PF_ACT_INT16 => {
            act.q = gpu.zeros(n * k);
            act.q2 = gpu.zeros(n * k);
            act.scale = gpu.zeros(n * k / 32 * 4);
            prep.a_int = act;
            prep.flags = INK2PF_PREP_INT16;
            let mut out = Vec::with_capacity(n * k);
            for b in x.chunks_exact(32) {
                let (hi, lo, d) = host::quantize_int16_block(b);
                out.extend((0..32).map(|i| host::int16_val(hi[i], lo[i], d) as f64));
            }
            out
        }
        INK2PF_ACT_FP4 | INK2PF_ACT_FP4X2 => {
            let terms = if kind == INK2PF_ACT_FP4X2 { 2 } else { 1 };
            act.q = gpu.zeros(n * k / 2);
            act.scale = gpu.zeros(n * k / 16);
            if terms == 2 {
                act.q2 = gpu.zeros(n * k / 2);
                act.scale2 = gpu.zeros(n * k / 16);
            }
            act.gscale = gpu.zeros(n * 4);
            prep.a_fp4 = act;
            prep.flags = INK2PF_PREP_FP4;
            host::dequant_fp4_rows(&host::quantize_fp4_rows(x, k, terms, None))
                .into_iter()
                .map(|v| v as f64)
                .collect()
        }
        INK2PF_ACT_BF16 => {
            bf = (gpu.zeros(n * k * 2), 0);
            act.q = bf.0;
            prep.bf_hi = bf.0;
            prep.flags = INK2PF_PREP_BF16;
            x.iter()
                .map(|&v| host::bf16_val(host::bf16_rn(v)) as f64)
                .collect()
        }
        INK2PF_ACT_BF16_SPLIT => {
            // bf16 pair for the BF16 tensor-core GEMM.
            bf = (gpu.zeros(n * k * 2), gpu.zeros(n * k * 2));
            act.q = bf.0;
            act.q2 = bf.1;
            prep.bf_hi = bf.0;
            prep.bf_lo = bf.1;
            prep.flags = INK2PF_PREP_BF16;
            x.iter()
                .map(|&v| {
                    let (h, l) = host::split_bf16(v);
                    host::bf16_val(h) as f64 + host::bf16_val(l) as f64
                })
                .collect()
        }
        _ => panic!("unsupported prefill activation kind {kind}"),
    };
    pf::prep(&gpu.stream, &prep).expect("prep");
    // The device encoding must equal the host mirror bit for bit.
    match kind {
        INK2PF_ACT_BF16 => {
            let want_hi: Vec<u8> = x
                .iter()
                .flat_map(|&v| host::bf16_rn(v).to_le_bytes())
                .collect();
            assert_eq!(gpu.get_bytes(bf.0, n * k * 2), want_hi, "BF16 plane differs from the host mirror");
        }
        INK2PF_ACT_BF16_SPLIT => {
            let mut want_hi = Vec::with_capacity(n * k * 2);
            let mut want_lo = Vec::with_capacity(n * k * 2);
            for &v in x {
                let (h, l) = host::split_bf16(v);
                want_hi.extend_from_slice(&h.to_le_bytes());
                want_lo.extend_from_slice(&l.to_le_bytes());
            }
            assert_eq!(gpu.get_bytes(bf.0, n * k * 2), want_hi, "BF16 high plane differs");
            assert_eq!(gpu.get_bytes(bf.1, n * k * 2), want_lo, "BF16 low plane differs");
        }
        INK2PF_ACT_INT8 => {
            let mut want_q = Vec::new();
            let mut want_sc = Vec::new();
            for b in x.chunks_exact(32) {
                let (q, d) = host::quantize_int8_block(b);
                want_q.extend(q.iter().map(|&v| v as u8));
                want_sc.push(d);
            }
            assert_eq!(gpu.get_bytes(act.q, n * k), want_q, "INT8 plane differs from the host mirror");
            assert_eq!(gpu.get_f32(act.scale, n * k / 32), want_sc, "INT8 scales differ from the host mirror");
        }
        INK2PF_ACT_INT16 => {
            let mut want_hi = Vec::new();
            let mut want_sc = Vec::new();
            for b in x.chunks_exact(32) {
                let (hi, _, d) = host::quantize_int16_block(b);
                want_hi.extend(hi.iter().map(|&v| v as u8));
                want_sc.push(d);
            }
            assert_eq!(gpu.get_bytes(act.q, n * k), want_hi, "INT16 high plane differs from the host mirror");
            assert_eq!(gpu.get_f32(act.scale, n * k / 32), want_sc, "INT16 scales differ from the host mirror");
        }
        INK2PF_ACT_FP4 | INK2PF_ACT_FP4X2 => {
            let terms = if kind == INK2PF_ACT_FP4X2 { 2 } else { 1 };
            let want = host::quantize_fp4_rows(x, k, terms, None);
            assert_eq!(gpu.get_f32(act.gscale, n), want.g, "FP4 row scales differ from the host mirror");
            assert_eq!(gpu.get_bytes(act.scale, n * k / 16), want.sc, "FP4 block scales differ");
            assert_eq!(gpu.get_bytes(act.q, n * k / 2), want.q, "FP4 codes differ");
            if terms == 2 {
                assert_eq!(gpu.get_bytes(act.scale2, n * k / 16), want.sc2, "FP4 second-term scales differ");
                assert_eq!(gpu.get_bytes(act.q2, n * k / 2), want.q2, "FP4 second-term codes differ");
            }
        }
        _ => {}
    }
    HostAct { act, bf, xq }
}

fn rand_x(rng: &mut Lcg, n: usize, k: usize, scale: f32) -> Vec<f32> {
    // A few large values per row, like hidden states.
    (0..n * k)
        .map(|i| rng.gauss() * scale * if i % 61 == 7 { 8.0 } else { 1.0 })
        .collect()
}

/// `max |got - want| / max |want|`.
fn rel_err(want: &[f64], got: &[f32]) -> f64 {
    assert_eq!(want.len(), got.len());
    let scale = want.iter().fold(1e-30f64, |m, x| m.max(x.abs()));
    let diff = want
        .iter()
        .zip(got)
        .map(|(a, &b)| (a - b as f64).abs())
        .fold(0.0f64, f64::max);
    assert!(diff.is_finite(), "non-finite output");
    diff / scale
}

fn act_kind(tier: Fp4Tier) -> u32 {
    match tier {
        Fp4Tier::Int => INK2PF_ACT_INT16,
        Fp4Tier::Nvfp4 => INK2PF_ACT_FP4,
        Fp4Tier::Nvfp4x2 => INK2PF_ACT_FP4X2,
    }
}

/// Dense multi-segment GEMMs: Q8_0 with INT16 activations (every BN class, split-K on small
/// grids) and NVFP4 with each tier.
#[test]
fn test_kernel_dense_gemm_against_host() {
    let mut gpu = Gpu::new();
    let mut rng = Lcg(17);
    let k = 256usize;
    let rows = [300usize, 64, 17];
    let part = gpu.zeros(host::SPLITK_PART_BYTES);
    let fp4 = pf::fp4_available();
    for fmt in [INK2PF_FMT_Q8_0, INK2PF_FMT_NVFP4] {
        let mats: Vec<HostMat> = rows.iter().map(|&r| make_mat(&mut gpu, &mut rng, fmt, r, k, true)).collect();
        let mut kinds = vec![INK2PF_ACT_INT16];
        if fmt == INK2PF_FMT_Q8_0 {
            kinds.push(INK2PF_ACT_INT8);
        }
        if fmt == INK2PF_FMT_NVFP4 && fp4 {
            kinds.extend([INK2PF_ACT_FP4, INK2PF_ACT_FP4X2]);
        }
        for &n in &[1usize, 17, 32, 33, 64, 65, 200, 300] {
            let x = rand_x(&mut rng, n, k, 0.1);
            for &kind in &kinds {
                let a = make_act(&mut gpu, &x, n, k, kind);
                for split in [false, true] {
                    let mut args = Ink2PfMmArgs {
                        act: a.act,
                        n_tok: n as u32,
                        epi: INK2PF_EPI_STORE,
                        part: if split { part } else { 0 },
                        part_cap: if split { (host::SPLITK_PART_BYTES / 4) as u64 } else { 0 },
                        sm_count: gpu.sm_count(),
                        ..Ink2PfMmArgs::default()
                    };
                    let mut outs = Vec::new();
                    for (i, m) in mats.iter().enumerate() {
                        // Padded output rows check that ldo is honored.
                        let ldo = m.mat.n_rows as usize + 3;
                        let out = gpu.zeros(n * ldo * 4);
                        args.seg[i] = Ink2PfSeg { w: m.mat, out, ldo: ldo as u32, pad: 0 };
                        outs.push((out, ldo));
                    }
                    args.n_seg = mats.len() as u32;
                    pf::mm(&gpu.stream, &args).expect("mm");
                    let mut worst = 0.0f64;
                    for (m, &(out, ldo)) in mats.iter().zip(&outs) {
                        let r = m.mat.n_rows as usize;
                        let got = gpu.get_f32(out, n * ldo);
                        let mut want = Vec::new();
                        let mut have = Vec::new();
                        for t in 0..n {
                            for j in 0..r {
                                want.push((0..k).map(|c| m.w[j * k + c] * a.xq[t * k + c]).sum::<f64>());
                                have.push(got[t * ldo + j]);
                            }
                        }
                        worst = worst.max(rel_err(&want, &have));
                    }
                    eprintln!("dense fmt {fmt} act {kind} n {n:3} split {split}: rel err {worst:.2e}");
                    assert!(worst < 1e-4, "dense fmt {fmt} act {kind} n {n} split {split}: rel err {worst}");
                }
            }
        }
    }
}

/// Router and dense BF16 `pf::mm` (including `INK2PF_EPI_ARGMAX`) plus controller GEMMs on the
/// BF16 tensor cores, F32 and BF16 weights, ranks that are and are not multiples of 32.
#[test]
fn test_kernel_bf16_mm_dense_and_argmax() {
    let mut gpu = Gpu::new();
    let mut rng = Lcg(29);
    let k = 256usize;
    let rows = [300usize, 64, 17];
    let part = gpu.zeros(host::SPLITK_PART_BYTES);
    let part_cap = (host::SPLITK_PART_BYTES / 4) as u64;
    let mats: Vec<HostMat> = rows.iter().map(|&r| make_mat(&mut gpu, &mut rng, INK2PF_FMT_BF16, r, k, true)).collect();
    for &kind in &[INK2PF_ACT_BF16, INK2PF_ACT_BF16_SPLIT] {
        for &n in &[1usize, 17, 32, 33, 64, 65, 200, 300] {
            let x = rand_x(&mut rng, n, k, 0.2);
            let a = make_act(&mut gpu, &x, n, k, kind);
            for split in [false, true] {
                let mut args = Ink2PfMmArgs {
                    act: a.act,
                    n_tok: n as u32,
                    epi: INK2PF_EPI_STORE,
                    part: if split { part } else { 0 },
                    part_cap: if split { part_cap } else { 0 },
                    sm_count: gpu.sm_count(),
                    ..Ink2PfMmArgs::default()
                };
                let mut outs = Vec::new();
                for (i, m) in mats.iter().enumerate() {
                    let ldo = m.mat.n_rows as usize + 3;
                    let out = gpu.zeros(n * ldo * 4);
                    args.seg[i] = Ink2PfSeg { w: m.mat, out, ldo: ldo as u32, pad: 0 };
                    outs.push((out, ldo));
                }
                args.n_seg = mats.len() as u32;
                pf::mm(&gpu.stream, &args).expect("bf16 dense mm");
                let mut worst = 0.0f64;
                for (m, &(out, ldo)) in mats.iter().zip(&outs) {
                    let r = m.mat.n_rows as usize;
                    let got = gpu.get_f32(out, n * ldo);
                    let mut want = Vec::new();
                    let mut have = Vec::new();
                    for t in 0..n {
                        for j in 0..r {
                            want.push((0..k).map(|c| m.w[j * k + c] * a.xq[t * k + c]).sum::<f64>());
                            have.push(got[t * ldo + j]);
                        }
                    }
                    worst = worst.max(rel_err(&want, &have));
                }
                eprintln!("dense BF16 act {kind} n {n:3} split {split}: rel err {worst:.2e}");
                assert!(worst < 1e-4, "dense BF16 act {kind} n {n} split {split}: rel err {worst}");
            }
        }
    }

    let arg_rows = 300usize;
    let n_part = arg_rows.div_ceil(INK2PF_BM);
    let arg_w = make_mat(&mut gpu, &mut rng, INK2PF_FMT_BF16, arg_rows, k, true);
    for &kind in &[INK2PF_ACT_BF16, INK2PF_ACT_BF16_SPLIT] {
        for &n in &[1usize, 17, 65, 200] {
            let x = rand_x(&mut rng, n, k, 0.3);
            let a = make_act(&mut gpu, &x, n, k, kind);
            for &softcap in &[0.0f32, 30.0f32] {
                let out_val = gpu.zeros(n * n_part * 4);
                let out_idx = gpu.zeros(n * n_part * 4);
                let mut args = Ink2PfMmArgs {
                    act: a.act,
                    act_out: Ink2PfAct { q: out_idx, ..Ink2PfAct::default() },
                    part,
                    part_cap,
                    n_seg: 1,
                    n_tok: n as u32,
                    epi: INK2PF_EPI_ARGMAX,
                    sm_count: gpu.sm_count(),
                    situ_beta: softcap,
                    ..Ink2PfMmArgs::default()
                };
                args.seg[0] = Ink2PfSeg { w: arg_w.mat, out: out_val, ldo: n_part as u32, pad: 0 };
                pf::mm(&gpu.stream, &args).expect("bf16 argmax mm");
                let vals = gpu.get_f32(out_val, n * n_part);
                let idxs = gpu.get_u32(out_idx, n * n_part);
                for t in 0..n {
                    let mut row_scores = Vec::with_capacity(arg_rows);
                    for j in 0..arg_rows {
                        let mut v = (0..k).map(|c| arg_w.w[j * k + c] * a.xq[t * k + c]).sum::<f64>();
                        if softcap > 0.0 {
                            let sc = softcap as f64;
                            v = sc * (v / sc).tanh();
                        }
                        row_scores.push(v);
                    }
                    let want_idx = row_scores
                        .iter()
                        .enumerate()
                        .max_by(|(i0, v0), (i1, v1)| v0.total_cmp(v1).then_with(|| i1.cmp(i0)))
                        .unwrap()
                        .0;
                    let want_val = row_scores[want_idx];
                    let mut best_v = f32::NEG_INFINITY;
                    let mut best_i = u32::MAX;
                    for b in 0..n_part {
                        let v = vals[t * n_part + b];
                        let idx = idxs[t * n_part + b];
                        if v > best_v || (v == best_v && idx < best_i) {
                            best_v = v;
                            best_i = idx;
                        }
                    }
                    let diff = (want_val - best_v as f64).abs() / want_val.abs().max(1.0);
                    assert!(diff < 1e-4, "bf16 argmax act {kind} n {n} cap {softcap} tok {t}: max rel diff {diff}");
                    if best_i as usize != want_idx {
                        let got_at_best = row_scores[best_i as usize];
                        assert!(
                            (want_val - got_at_best).abs() < 1e-4 * want_val.abs().max(1.0),
                            "bf16 argmax mismatch act {kind} n {n} cap {softcap} tok {t}: got {best_i} ({got_at_best}) vs want {want_idx} ({want_val})"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn test_kernel_bf16_gemms_against_host() {
    let mut gpu = Gpu::new();
    let mut rng = Lcg(23);
    let d = 256usize;
    let part = gpu.zeros(host::SPLITK_PART_BYTES);
    let part_cap = (host::SPLITK_PART_BYTES / 4) as u64;
    for fmt in [INK2PF_FMT_BF16, INK2PF_FMT_F32] {
        // Router: STORE with split-K.
        let router = make_mat(&mut gpu, &mut rng, fmt, 128, d, false);
        for &n in &[1usize, 40, 300] {
            let x = rand_x(&mut rng, n, d, 1.0);
            let a = make_act(&mut gpu, &x, n, d, INK2PF_ACT_BF16_SPLIT);
            let out = gpu.zeros(n * 128 * 4);
            let args = Ink2PfBgemmArgs {
                w: router.mat,
                x_hi: a.bf.0,
                x_lo: a.bf.1,
                out,
                part,
                part_cap,
                m: 128,
                k: d as u32,
                n_tok: n as u32,
                ldo: 128,
                epi: INK2PF_BEPI_STORE,
                sm_count: gpu.sm_count(),
                ..Ink2PfBgemmArgs::default()
            };
            pf::bgemm(&gpu.stream, &args).expect("router bgemm");
            let want: Vec<f64> = (0..n)
                .flat_map(|t| (0..128).map(move |j| (t, j)))
                .map(|(t, j)| (0..d).map(|c| router.w[j * d + c] * x[t * d + c] as f64).sum())
                .collect();
            let err = rel_err(&want, &gpu.get_f32(out, n * 128));
            eprintln!("router fmt {fmt} n {n}: rel err {err:.2e}");
            assert!(err < 3e-5, "router fmt {fmt} n {n}: {err}");
        }

        // Controllers.
        for rank in [4usize, 64] {
            let rank_pad = rank.next_multiple_of(32);
            let down = make_mat(&mut gpu, &mut rng, fmt, rank, 2 * d, false);
            let gain_t = make_mat(&mut gpu, &mut rng, fmt, rank, d, false);
            let forget_t = make_mat(&mut gpu, &mut rng, fmt, rank, d, false);
            for &n in &[1usize, 40, 300] {
                let cur = rand_x(&mut rng, n, d, 1.0);
                let msg = rand_x(&mut rng, n, d, 1.0);
                let (cp, mp) = (gpu.up(&cur), gpu.up(&msg));
                let bf_in = (gpu.zeros(n * 2 * d * 2), gpu.zeros(n * 2 * d * 2));
                let g = (gpu.zeros(n * rank_pad * 2), gpu.zeros(n * rank_pad * 2));
                let out = gpu.zeros(n * d * 4);
                let prep = Ink2PfPrepArgs {
                    x: cp,
                    x2: mp,
                    bf_hi: bf_in.0,
                    bf_lo: bf_in.1,
                    n_tok: n as u32,
                    d: d as u32,
                    norm: 1,
                    flags: INK2PF_PREP_BF16,
                    eps: 1e-6,
                    ..Ink2PfPrepArgs::default()
                };
                pf::prep(&gpu.stream, &prep).expect("ctrl prep");
                let split = Ink2PfBgemmArgs {
                    w: down.mat,
                    x_hi: bf_in.0,
                    x_lo: bf_in.1,
                    out: g.0,
                    out_lo: g.1,
                    part,
                    part_cap,
                    m: rank as u32,
                    k: 2 * d as u32,
                    n_tok: n as u32,
                    ldo: rank_pad as u32,
                    epi: INK2PF_BEPI_SPLIT,
                    sm_count: gpu.sm_count(),
                    ..Ink2PfBgemmArgs::default()
                };
                pf::bgemm(&gpu.stream, &split).expect("ctrl down");
                let apply = Ink2PfBgemmArgs {
                    w: gain_t.mat,
                    w2: forget_t.mat,
                    x_hi: g.0,
                    x_lo: g.1,
                    out,
                    cur: cp,
                    msg: mp,
                    trans: 1,
                    m: d as u32,
                    k: rank as u32,
                    n_tok: n as u32,
                    ldo: d as u32,
                    epi: INK2PF_BEPI_CTRL,
                    sm_count: gpu.sm_count(),
                    ldx: rank_pad as u32,
                    ..Ink2PfBgemmArgs::default()
                };
                pf::bgemm(&gpu.stream, &apply).expect("ctrl apply");
                let mut want = Vec::with_capacity(n * d);
                for t in 0..n {
                    let rms = |v: &[f32]| {
                        let ss: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
                        1.0 / (ss / v.len() as f64 + 1e-6).sqrt()
                    };
                    let (c, m) = (&cur[t * d..(t + 1) * d], &msg[t * d..(t + 1) * d]);
                    let (ic, im) = (rms(c), rms(m));
                    let gin: Vec<f64> = c.iter().map(|&v| v as f64 * ic).chain(m.iter().map(|&v| v as f64 * im)).collect();
                    let gv: Vec<f64> = (0..rank).map(|r| (0..2 * d).map(|i| down.w[r * 2 * d + i] * gin[i]).sum()).collect();
                    for j in 0..d {
                        let ga: f64 = (0..rank).map(|r| gain_t.w[r * d + j] * gv[r]).sum();
                        let fo: f64 = (0..rank).map(|r| forget_t.w[r * d + j] * gv[r]).sum();
                        let cv = c[j] as f64;
                        want.push((cv - fo.tanh() * cv) + ga.tanh() * m[j] as f64);
                    }
                }
                let err = rel_err(&want, &gpu.get_f32(out, n * d));
                eprintln!("controller fmt {fmt} rank {rank} n {n}: rel err {err:.2e}");
                assert!(err < 1e-4, "controller fmt {fmt} rank {rank} n {n}: {err}");
            }
        }
    }
}

/// Routes `n_tok` tokens so expert `e` gets exactly `counts[e]` pairs (top 2), then checks the
/// plan's tile classes against the host mirror.
struct Routed {
    plan: u64,
    pair_tok: u64,
    slot_pos: Vec<u32>,
    sel: Vec<u32>,
    n_tok: usize,
}

fn route_counts(gpu: &mut Gpu, counts: &[usize]) -> Routed {
    route_counts_bn(gpu, counts, 0)
}

fn route_counts_bn(gpu: &mut Gpu, counts: &[usize], bn_uniform: u32) -> Routed {
    let n_exp = counts.len();
    let topk = 2usize;
    let n_pairs: usize = counts.iter().sum();
    assert!(n_pairs.is_multiple_of(2));
    let n_tok = n_pairs / 2;
    assert!(counts.iter().all(|&c| c <= n_tok), "an expert cannot take a token twice");
    // Expert list sorted by expert. Token t takes entries t and t + n_tok, which differ because
    // no expert run is longer than n_tok.
    let list: Vec<usize> = counts.iter().enumerate().flat_map(|(e, &c)| std::iter::repeat_n(e, c)).collect();
    let mut logits = vec![0.0f32; n_tok * n_exp];
    for t in 0..n_tok {
        logits[t * n_exp + list[t]] = 5.0;
        logits[t * n_exp + list[t + n_tok]] = 4.0;
    }
    let (slots, _) = pf::plan_slots_ex(n_pairs as u32, n_exp as u32, bn_uniform);
    let r = Ink2PfRouteArgs {
        logits: gpu.up(&logits),
        sel: gpu.zeros(n_pairs * 4),
        weight: gpu.zeros(n_pairs * 4),
        plan: gpu.zeros(std::mem::size_of::<Ink2PfPlan>() + 3 * slots as usize * 4),
        pair_tok: gpu.zeros(n_pairs * 4),
        slot_pos: gpu.zeros(n_pairs * 4),
        n_tok: n_tok as u32,
        n_exp: n_exp as u32,
        topk: topk as u32,
        max_tiles: slots,
        w_scale: 1.0,
        bn_uniform,
        ..Ink2PfRouteArgs::default()
    };
    pf::route(&gpu.stream, &r).expect("route");
    let hdr = gpu.get_u32(r.plan, 16);
    if bn_uniform == 0 {
        let tiles = host::moe_plan_tiles(counts);
        for (c, &got_tiles) in hdr.iter().enumerate().take(4) {
            let want = tiles.iter().filter(|t| t.class == c).count() as u32;
            assert_eq!(got_tiles, want, "plan class {c}: {got_tiles} tiles, host mirror {want}");
        }
    } else {
        assert!(hdr[0] > 0 && hdr[0] <= slots, "uniform plan tiles {} out of 1..={slots}", hdr[0]);
    }
    Routed {
        plan: r.plan,
        pair_tok: r.pair_tok,
        slot_pos: gpu.get_u32(r.slot_pos, n_pairs),
        sel: gpu.get_u32(r.sel, n_pairs),
        n_tok,
    }
}

fn situ_f64(g: f64, u: f64, beta: f64, lb: f64) -> f64 {
    let a = (g / beta).tanh() * beta / (1.0 + (-g).exp());
    let u = if lb > 0.0 { (u / lb).tanh() * lb } else { u };
    a * u
}

#[test]
fn plan_size_matches_native_layout() {
    for tokens in 1..=8192 {
        let pairs = tokens * 8;
        let bytes = host::moe_plan_bytes(pairs, 128);
        for bn in [0, 16, 32, 64, 128] {
            let slots = pf::plan_slots_ex(pairs as u32, 128, bn).0 as usize;
            assert!(size_of::<Ink2PfPlan>() + 12 * slots <= bytes, "tokens={tokens}, bn={bn}");
        }
    }
}

#[test]
fn test_route_bn16_fills_the_last_slot_of_a_mini_prefill_plan() {
    // Mini's 2048 tokens pick eight of 128 experts. Give every expert one
    // partial tile to attain the capacity bound, including the final slot.
    let mut gpu = Gpu::new();
    let (tokens, experts, topk) = (2048usize, 128usize, 8usize);
    let pairs = tokens * topk;
    let counts: Vec<usize> = (0..experts)
        .map(|e| if e < 120 { 129 } else { 113 })
        .collect();
    let mut logits = vec![0.0f32; tokens * experts];
    let mut pair = 0;
    for (expert, &count) in counts.iter().enumerate() {
        for _ in 0..count {
            logits[(pair % tokens) * experts + expert] = 4.0;
            pair += 1;
        }
    }
    assert_eq!(pair, pairs);
    let slots = pf::plan_slots_ex(pairs as u32, experts as u32, 16).0 as usize;
    let words = host::moe_plan_bytes(pairs, experts) / size_of::<u32>();
    let header = size_of::<Ink2PfPlan>() / size_of::<u32>();
    assert_eq!(slots, 1144);
    assert_eq!(words, header + 3 * slots);
    let guard = 0x5a5a_a5a5u32;
    let args = Ink2PfRouteArgs {
        logits: gpu.up(&logits),
        sel: gpu.zeros(pairs * 4),
        weight: gpu.zeros(pairs * 4),
        plan: gpu.up(&vec![guard; words + 16]),
        pair_tok: gpu.zeros(pairs * 4),
        slot_pos: gpu.zeros(pairs * 4),
        n_tok: tokens as u32,
        n_exp: experts as u32,
        topk: topk as u32,
        max_tiles: slots as u32,
        w_scale: 1.0,
        bn_uniform: 16,
        ..Default::default()
    };
    pf::route(&gpu.stream, &args).unwrap();
    let plan = gpu.get_u32(args.plan, words + 16);
    assert_eq!(plan[0] as usize, slots);
    assert_eq!(&plan[words..], &[guard; 16]);
    let mut tile = 0;
    let mut start = 0;
    for (expert, &count) in counts.iter().enumerate() {
        for offset in (0..count).step_by(16) {
            assert_eq!(plan[header + tile] as usize, expert);
            assert_eq!(plan[header + slots + tile] as usize, start + offset);
            assert_eq!(
                plan[header + 2 * slots + tile] as usize,
                (count - offset).min(16)
            );
            tile += 1;
        }
        start += count;
    }
    assert_eq!(tile, slots);
}

/// MoE GEMMs over every tile class: gate/up with the STORE epilogue, then gate/up with SiTU and
/// the down activation encoding, then down. Q8_0 experts with INT16, NVFP4 experts with each
/// tier. `LOOPY_INKLING2_FP4_SF_SWAP` mirrors the engine switch.
#[test]
fn test_kernel_moe_gemms_against_host() {
    let mut gpu = Gpu::new();
    let mut rng = Lcg(31);
    let (d, ff) = (256usize, 128usize);
    // Class 0 (3), class 1 (20), class 2 (40, 64), class 3 rests (100), full tiles (128) and
    // full tiles with rests of each class (129, 250, 300), one idle expert.
    let counts = [3usize, 20, 40, 64, 100, 128, 129, 250, 0, 300, 2];
    let n_exp = counts.len();
    let routed = route_counts(&mut gpu, &counts);
    let n_tok = routed.n_tok;
    let n_pairs = 2 * n_tok;
    let (beta, lb) = (4.0f32, 25.0f32);
    let fp4_flags = u32::from(std::env::var("LOOPY_INKLING2_FP4_SF_SWAP").is_ok_and(|v| v.trim() == "1"));
    // Expert and token of every sorted pair.
    let mut pair_exp = vec![0usize; n_pairs];
    let mut pair_tok = vec![0usize; n_pairs];
    for t in 0..n_tok {
        for k in 0..2 {
            let p = routed.slot_pos[t * 2 + k] as usize;
            pair_exp[p] = routed.sel[t * 2 + k] as usize;
            pair_tok[p] = t;
        }
    }
    assert_eq!(gpu.get_u32(routed.pair_tok, n_pairs), pair_tok.iter().map(|&t| t as u32).collect::<Vec<_>>());

    for fmt in [INK2PF_FMT_Q8_0, INK2PF_FMT_NVFP4] {
        let gate_up = make_mat(&mut gpu, &mut rng, fmt, n_exp * 2 * ff, d, true);
        let down = make_mat(&mut gpu, &mut rng, fmt, n_exp * d, ff, true);
        let mut tier_list = vec![Fp4Tier::Int];
        if fmt == INK2PF_FMT_NVFP4 && pf::fp4_available() {
            tier_list.extend([Fp4Tier::Nvfp4, Fp4Tier::Nvfp4x2]);
        }
        let x = rand_x(&mut rng, n_tok, d, 0.3);
        for tier in tier_list {
            let a = make_act(&mut gpu, &x, n_tok, d, act_kind(tier));
            // Host gate and up rows of every pair.
            let gu_all: Vec<f64> = (0..n_pairs)
                .flat_map(|p| (0..2 * ff).map(move |j| (p, j)))
                .map(|(p, j)| {
                    let row = pair_exp[p] * 2 * ff + j;
                    (0..d).map(|c| gate_up.w[row * d + c] * a.xq[pair_tok[p] * d + c]).sum()
                })
                .collect();
            let gu_ref = |p: usize, j: usize| gu_all[p * 2 * ff + j];

            // 1. STORE epilogue over all 2 ff rows.
            let y_gu = gpu.zeros(n_pairs * 2 * ff * 4);
            let mut args = Ink2PfMmArgs {
                act: a.act,
                plan: routed.plan,
                gather: routed.pair_tok,
                n_seg: 1,
                n_tok: n_pairs as u32,
                rows_per_expert: (2 * ff) as u32,
                epi: INK2PF_EPI_STORE,
                sm_count: gpu.sm_count(),
                fp4_flags,
                ..Ink2PfMmArgs::default()
            };
            args.seg[0] = Ink2PfSeg { w: gate_up.mat, out: y_gu, ldo: (2 * ff) as u32, pad: 0 };
            pf::mm(&gpu.stream, &args).expect("moe gate/up store");
            let got = gpu.get_f32(y_gu, n_pairs * 2 * ff);
            let err = rel_err(&gu_all, &got);
            // Per tile class, for the report.
            let mut by_class = [0.0f64; 4];
            for (e, &c) in counts.iter().enumerate() {
                if c == 0 {
                    continue;
                }
                let cls = if c % 128 == 0 { 3 } else { host::moe_rest_class(c % 128) };
                let ps: Vec<usize> = (0..n_pairs).filter(|&p| pair_exp[p] == e).collect();
                let w: Vec<f64> = ps.iter().flat_map(|&p| (0..2 * ff).map(move |j| (p, j))).map(|(p, j)| gu_ref(p, j)).collect();
                let g: Vec<f32> = ps.iter().flat_map(|&p| (0..2 * ff).map(move |j| (p, j))).map(|(p, j)| got[p * 2 * ff + j]).collect();
                by_class[cls] = by_class[cls].max(rel_err(&w, &g));
            }
            let by_class: Vec<String> = by_class.iter().map(|e| format!("{e:.2e}")).collect();
            eprintln!("moe fmt {fmt} tier {}: gate/up rel err {err:.2e}, by tile class {by_class:?}", tier.name());
            assert!(err < 1e-4, "moe fmt {fmt} tier {}: gate/up rel err {err}", tier.name());

            // 2. SiTU epilogue writing the down input, then down.
            let terms = if fmt == INK2PF_FMT_NVFP4 { tier.terms() } else { 0 };
            let mut mid = Ink2PfAct { kind: INK2PF_ACT_INT16, ..Ink2PfAct::default() };
            if terms == 0 {
                mid.q = gpu.zeros(n_pairs * ff);
                mid.q2 = gpu.zeros(n_pairs * ff);
                mid.scale = gpu.zeros(n_pairs * ff / 32 * 4);
            } else {
                mid.kind = if terms == 2 { INK2PF_ACT_FP4X2 } else { INK2PF_ACT_FP4 };
                mid.q = gpu.zeros(n_pairs * ff / 2);
                mid.scale = gpu.zeros(n_pairs * ff / 16);
                if terms == 2 {
                    mid.q2 = gpu.zeros(n_pairs * ff / 2);
                    mid.scale2 = gpu.zeros(n_pairs * ff / 16);
                }
                mid.gconst = host::fp4_situ_scale(beta, lb).unwrap();
            }
            let mut args = Ink2PfMmArgs {
                act: a.act,
                act_out: mid,
                plan: routed.plan,
                gather: routed.pair_tok,
                n_seg: 1,
                n_tok: n_pairs as u32,
                rows_per_expert: (2 * ff) as u32,
                epi: INK2PF_EPI_SITU,
                sm_count: gpu.sm_count(),
                fp4_flags,
                situ_beta: beta,
                situ_lb: lb,
                ..Ink2PfMmArgs::default()
            };
            args.seg[0] = Ink2PfSeg { w: gate_up.mat, ..Ink2PfSeg::default() };
            pf::mm(&gpu.stream, &args).expect("moe gate/up situ");
            // Decode the device encoding of the down input.
            let act_dev: Vec<f64> = if terms == 0 {
                let hi = gpu.get_bytes(mid.q, n_pairs * ff);
                let lo = gpu.get_bytes(mid.q2, n_pairs * ff);
                let sc = gpu.get_f32(mid.scale, n_pairs * ff / 32);
                (0..n_pairs * ff).map(|i| host::int16_val(hi[i] as i8, lo[i], sc[i / 32]) as f64).collect()
            } else {
                let e = host::Fp4Rows {
                    q: gpu.get_bytes(mid.q, n_pairs * ff / 2),
                    sc: gpu.get_bytes(mid.scale, n_pairs * ff / 16),
                    q2: if terms == 2 { gpu.get_bytes(mid.q2, n_pairs * ff / 2) } else { Vec::new() },
                    sc2: if terms == 2 { gpu.get_bytes(mid.scale2, n_pairs * ff / 16) } else { Vec::new() },
                    g: vec![mid.gconst; n_pairs],
                    width: ff,
                    terms,
                };
                host::dequant_fp4_rows(&e).into_iter().map(|v| v as f64).collect()
            };
            let situ_want: Vec<f64> = (0..n_pairs)
                .flat_map(|p| (0..ff).map(move |j| (p, j)))
                .map(|(p, j)| situ_f64(gu_ref(p, j), gu_ref(p, ff + j), beta as f64, lb as f64))
                .collect();
            let situ_got: Vec<f32> = act_dev.iter().map(|&v| v as f32).collect();
            let situ_err = rel_err(&situ_want, &situ_got);
            let situ_tol = match terms {
                0 => 1e-3,
                2 => 0.05,
                _ => 0.35,
            };
            eprintln!("moe fmt {fmt} tier {}: situ encoding rel err {situ_err:.2e}", tier.name());
            assert!(situ_err < situ_tol, "moe fmt {fmt} tier {}: situ rel err {situ_err}", tier.name());

            let y = gpu.zeros(n_pairs * d * 4);
            let mut args = Ink2PfMmArgs {
                act: mid,
                plan: routed.plan,
                n_seg: 1,
                n_tok: n_pairs as u32,
                rows_per_expert: d as u32,
                epi: INK2PF_EPI_STORE,
                sm_count: gpu.sm_count(),
                fp4_flags,
                ..Ink2PfMmArgs::default()
            };
            args.seg[0] = Ink2PfSeg { w: down.mat, out: y, ldo: d as u32, pad: 0 };
            pf::mm(&gpu.stream, &args).expect("moe down");
            let want: Vec<f64> = (0..n_pairs)
                .flat_map(|p| (0..d).map(move |j| (p, j)))
                .map(|(p, j)| {
                    let row = pair_exp[p] * d + j;
                    (0..ff).map(|c| down.w[row * ff + c] * act_dev[p * ff + c]).sum()
                })
                .collect();
            let err = rel_err(&want, &gpu.get_f32(y, n_pairs * d));
            eprintln!("moe fmt {fmt} tier {}: down rel err {err:.2e}", tier.name());
            assert!(err < 1e-4, "moe fmt {fmt} tier {}: down rel err {err}", tier.name());
        }
    }
}

/// Native BF16 MoE GEMMs (`INK2PF_FMT_BF16`) with `INK2PF_ACT_BF16` and `INK2PF_ACT_BF16_SPLIT`:
/// covers non-persistent tiled classes (`bn_uniform=0`) and persistent uniform tiles (`BN=32, 64, 128`),
/// exercising `INK2PF_EPI_STORE`, 2-pass 64-col `INK2PF_EPI_SITU`, and `down`.
#[test]
fn test_kernel_bf16_moe_against_host() {
    let mut gpu = Gpu::new();
    let mut rng = Lcg(37);
    let (d, ff) = (256usize, 128usize);
    let (beta, lb) = (4.0f32, 25.0f32);
    let counts = [3usize, 20, 40, 64, 100, 128, 129, 250, 0, 300, 2];
    let n_exp = counts.len();
    let gate_up = make_mat(&mut gpu, &mut rng, INK2PF_FMT_BF16, n_exp * 2 * ff, d, true);
    let down = make_mat(&mut gpu, &mut rng, INK2PF_FMT_BF16, n_exp * d, ff, true);

    for &bn_uniform in &[0u32, 32, 64, 128] {
        let map_pairs = |r: &Routed| -> (Vec<usize>, Vec<usize>) {
            let n_pairs = 2 * r.n_tok;
            let mut pe = vec![0usize; n_pairs];
            let mut pt = vec![0usize; n_pairs];
            for t in 0..r.n_tok {
                for k in 0..2 {
                    let p = r.slot_pos[t * 2 + k] as usize;
                    pe[p] = r.sel[t * 2 + k] as usize;
                    pt[p] = t;
                }
            }
            (pe, pt)
        };
        let routed_base = route_counts_bn(&mut gpu, &counts, bn_uniform);
        let n_tok = routed_base.n_tok;
        let n_pairs = 2 * n_tok;
        let persist_flags = match bn_uniform {
            0 => 0,
            32 => INK2PF_MM_PERSIST,
            64 => INK2PF_MM_PERSIST | INK2PF_MM_BN64,
            128 => INK2PF_MM_PERSIST | INK2PF_MM_BN128,
            _ => unreachable!(),
        };
        let x = rand_x(&mut rng, n_tok, d, 0.3);
        for &act_kind_bf in &[INK2PF_ACT_BF16, INK2PF_ACT_BF16_SPLIT] {
            let split_x = act_kind_bf == INK2PF_ACT_BF16_SPLIT;
            let a = make_act(&mut gpu, &x, n_tok, d, act_kind_bf);

            // Persistent plans consume cursor[0] on each launch, and pf_plan_kernel assigns
            // within-expert slot_pos via atomics, so build gu_all from the exact Routed used.
            let routed_store = if bn_uniform != 0 {
                Some(route_counts_bn(&mut gpu, &counts, bn_uniform))
            } else {
                None
            };
            let rs = routed_store.as_ref().unwrap_or(&routed_base);
            let (s_exp, s_tok) = map_pairs(rs);
            let gu_store_want: Vec<f64> = (0..n_pairs)
                .flat_map(|p| (0..2 * ff).map(move |j| (p, j)))
                .map(|(p, j)| {
                    let row = s_exp[p] * 2 * ff + j;
                    (0..d).map(|c| gate_up.w[row * d + c] * a.xq[s_tok[p] * d + c]).sum()
                })
                .collect();

            let y_gu = gpu.zeros(n_pairs * 2 * ff * 4);
            let mut args = Ink2PfMmArgs {
                act: a.act,
                plan: rs.plan,
                gather: rs.pair_tok,
                n_seg: 1,
                n_tok: n_pairs as u32,
                rows_per_expert: (2 * ff) as u32,
                epi: INK2PF_EPI_STORE,
                sm_count: gpu.sm_count(),
                fp4_flags: persist_flags,
                ..Ink2PfMmArgs::default()
            };
            args.seg[0] = Ink2PfSeg { w: gate_up.mat, out: y_gu, ldo: (2 * ff) as u32, pad: 0 };
            pf::mm(&gpu.stream, &args).expect("bf16 moe gate/up store");
            let err = rel_err(&gu_store_want, &gpu.get_f32(y_gu, n_pairs * 2 * ff));
            eprintln!("moe BF16 bn {bn_uniform:3} split_x {split_x}: gate/up store rel err {err:.2e}");
            assert!(err < 1e-4, "moe BF16 bn {bn_uniform} split_x {split_x}: gate/up store rel err {err}");

            let routed_situ = if bn_uniform != 0 && split_x {
                Some(route_counts_bn(&mut gpu, &counts, bn_uniform))
            } else {
                None
            };
            let rm = routed_situ.as_ref().unwrap_or(&routed_base);
            let (pair_exp, pair_tok) = map_pairs(rm);
            let gu_all: Vec<f64> = (0..n_pairs)
                .flat_map(|p| (0..2 * ff).map(move |j| (p, j)))
                .map(|(p, j)| {
                    let row = pair_exp[p] * 2 * ff + j;
                    (0..d).map(|c| gate_up.w[row * d + c] * a.xq[pair_tok[p] * d + c]).sum()
                })
                .collect();
            let gu_ref = |p: usize, j: usize| gu_all[p * 2 * ff + j];

            let mid = Ink2PfAct {
                kind: act_kind_bf,
                q: gpu.zeros(n_pairs * ff * 2),
                q2: if split_x { gpu.zeros(n_pairs * ff * 2) } else { 0 },
                ..Ink2PfAct::default()
            };
            let mut args = Ink2PfMmArgs {
                act: a.act,
                act_out: mid,
                plan: rm.plan,
                gather: rm.pair_tok,
                n_seg: 1,
                n_tok: n_pairs as u32,
                rows_per_expert: (2 * ff) as u32,
                epi: INK2PF_EPI_SITU,
                sm_count: gpu.sm_count(),
                fp4_flags: persist_flags,
                situ_beta: beta,
                situ_lb: lb,
                ..Ink2PfMmArgs::default()
            };
            args.seg[0] = Ink2PfSeg { w: gate_up.mat, ..Ink2PfSeg::default() };
            pf::mm(&gpu.stream, &args).expect("bf16 moe gate/up situ");

            let hi_bytes = gpu.get_bytes(mid.q, n_pairs * ff * 2);
            let lo_bytes = if split_x { gpu.get_bytes(mid.q2, n_pairs * ff * 2) } else { Vec::new() };
            let act_dev: Vec<f64> = (0..n_pairs * ff)
                .map(|i| {
                    let h = u16::from_le_bytes([hi_bytes[2 * i], hi_bytes[2 * i + 1]]);
                    let v = host::bf16_val(h) as f64;
                    if split_x {
                        let l = u16::from_le_bytes([lo_bytes[2 * i], lo_bytes[2 * i + 1]]);
                        v + host::bf16_val(l) as f64
                    } else {
                        v
                    }
                })
                .collect();
            let situ_want: Vec<f64> = (0..n_pairs)
                .flat_map(|p| (0..ff).map(move |j| (p, j)))
                .map(|(p, j)| situ_f64(gu_ref(p, j), gu_ref(p, ff + j), beta as f64, lb as f64))
                .collect();
            let situ_got: Vec<f32> = act_dev.iter().map(|&v| v as f32).collect();
            let situ_err = rel_err(&situ_want, &situ_got);
            let situ_tol = if split_x { 1e-3 } else { 1e-2 };
            eprintln!("moe BF16 bn {bn_uniform:3} split_x {split_x}: situ rel err {situ_err:.2e}");
            assert!(situ_err < situ_tol, "moe BF16 bn {bn_uniform} split_x {split_x}: situ rel err {situ_err}");

            let y = gpu.zeros(n_pairs * d * 4);
            let mut args = Ink2PfMmArgs {
                act: mid,
                plan: rm.plan,
                n_seg: 1,
                n_tok: n_pairs as u32,
                rows_per_expert: d as u32,
                epi: INK2PF_EPI_STORE,
                sm_count: gpu.sm_count(),
                fp4_flags: persist_flags | if bn_uniform != 0 { INK2PF_MM_CURSOR1 } else { 0 },
                ..Ink2PfMmArgs::default()
            };
            args.seg[0] = Ink2PfSeg { w: down.mat, out: y, ldo: d as u32, pad: 0 };
            pf::mm(&gpu.stream, &args).expect("bf16 moe down");
            let want: Vec<f64> = (0..n_pairs)
                .flat_map(|p| (0..d).map(move |j| (p, j)))
                .map(|(p, j)| {
                    let row = pair_exp[p] * d + j;
                    (0..ff).map(|c| down.w[row * ff + c] * act_dev[p * ff + c]).sum()
                })
                .collect();
            let err = rel_err(&want, &gpu.get_f32(y, n_pairs * d));
            eprintln!("moe BF16 bn {bn_uniform:3} split_x {split_x}: down rel err {err:.2e}");
            assert!(err < 1e-4, "moe BF16 bn {bn_uniform} split_x {split_x}: down rel err {err}");
        }
    }
}

// ---------------------------------------------------------------------------
// Engine tests on the synthetic model
// ---------------------------------------------------------------------------

/// What decode continues from after a prefill.
struct Snapshot {
    next: u32,
    logits: Vec<f32>,
    /// Per slot: K rows then V rows of every position the slot still needs, in position order.
    kv: Vec<Vec<f32>>,
    /// Per slot: history rows of the last positions, in position order.
    hist: Vec<Vec<f32>>,
    fast_tokens: usize,
}

fn snapshot(engine: &mut CudaInkling2Engine, prompt: &[u32], fast: bool, chunk: usize) -> Snapshot {
    engine.fast_prefill.set_enabled(fast);
    engine.fast_prefill.set_chunk(chunk);
    let out = engine.prefill(prompt, SamplingMode::Logits).expect("prefill");
    assert_eq!(engine.seq_len(), prompt.len());
    let cfg = engine.model_config().clone();
    let kv_dim = cfg.kv_dim();
    let channels = cfg.conv_channels();
    let len = prompt.len();
    let fp = &engine.fast_prefill;
    let mut kv = Vec::new();
    let mut hist = Vec::new();
    for slot in 0..fp.slot_count() {
        let (k, v) = fp.read_kv(slot).expect("read kv");
        let first = if fp.slot_is_swa(slot).unwrap() { len.saturating_sub(cfg.sliding_window) } else { 0 };
        let mut rows = Vec::with_capacity(2 * (len - first) * kv_dim);
        for src in [&k, &v] {
            for pos in first..len {
                let r = fp.kv_row_of(slot, pos).unwrap();
                rows.extend_from_slice(&src[r * kv_dim..(r + 1) * kv_dim]);
            }
        }
        kv.push(rows);

        let ring = fp.read_hist(slot).expect("read hist");
        let hist_rows = fp.hist_rows();
        let mut rows = Vec::new();
        for pos in len.saturating_sub(hist_rows)..len {
            let r = pos % hist_rows;
            rows.extend_from_slice(&ring[r * channels..(r + 1) * channels]);
        }
        hist.push(rows);
    }
    Snapshot {
        next: out.next_token_id,
        logits: out.logits.expect("prefill logits"),
        kv,
        hist,
        fast_tokens: fp.last_fast_tokens(),
    }
}

/// Fast against exact prefill on one engine: last-token logits and greedy token, K and V rows,
/// and the conv history ring.
fn compare_case(engine: &mut CudaInkling2Engine, len: usize, chunk: usize, seed: usize, tier: Fp4Tier) {
    let t = tol(tier);
    let vocab = engine.model_config().vocab_size_unpadded;
    let prompt = test_tokens(len, seed, vocab);
    let exact = snapshot(engine, &prompt, false, chunk);
    assert_eq!(exact.fast_tokens, 0, "len {len}: the exact run used the fast path");
    assert!(engine.fast_prefill.set_tier(tier));
    let fast = snapshot(engine, &prompt, true, chunk);
    engine.fast_prefill.set_tier(Fp4Tier::Int);
    assert_eq!(fast.fast_tokens, len, "len {len} chunk {chunk}: fast path did not run");

    let dl = rel_diff(&exact.logits, &fast.logits);
    let mut dkv = 0.0f32;
    for slot in 0..exact.kv.len() {
        dkv = dkv.max(rel_diff(&exact.kv[slot], &fast.kv[slot]));
    }
    let mut dh = 0.0f32;
    for slot in 0..exact.hist.len() {
        dh = dh.max(rel_diff(&exact.hist[slot], &fast.hist[slot]));
    }
    let name = tier.name();
    eprintln!("{name:7} len {len:3} chunk {chunk:4}: logits {dl:.3e}, kv {dkv:.3e}, hist {dh:.3e}");
    assert!(dl <= t.logits, "{name} len {len} chunk {chunk}: logits differ by {dl}");
    assert!(dkv <= t.state, "{name} len {len} chunk {chunk}: KV rows differ by {dkv}");
    assert!(dh <= t.state, "{name} len {len} chunk {chunk}: conv history differs by {dh}");
    assert!(
        same_or_tied(&exact.logits, fast.next, t.tie),
        "{name} len {len} chunk {chunk}: greedy token {} vs {}",
        fast.next,
        exact.next
    );
}

/// The fast path is about 1e-4 away from the exact one, and with random weights and top 2 of 8
/// experts many router decisions sit closer than that: a 65-token prompt had a top-2 margin
/// of 1.4e-4 at one of its 1,040 visits. Either path can then pick the other expert, and the
/// exact-against-fast comparisons fail for no fault of either. These comparisons select every
/// expert, so routing has no discontinuity. Partial routing is checked by
/// `test_kernel_moe_gemms_against_host` and the real-model test.
fn all_experts(spec: MiniInkling2Spec) -> MiniInkling2Spec {
    MiniInkling2Spec {
        n_experts_used: spec.n_experts,
        ..spec
    }
}

/// The synthetic model has 8 experts, so long prompts reach the 128-pair tile class.
fn long_spec() -> MiniInkling2Spec {
    all_experts(MiniInkling2Spec {
        context_length: 1024,
        ..MiniInkling2Spec::default()
    })
}

/// The synthetic model has a sliding window of 8 tokens, sliding caches of 40 rows, a
/// relative extent of 10, a 32-row history ring and 8 experts with top 2. The cases cross each
/// of those, the chunk size and the 16-token threshold, and reach every MoE tile class.
#[test]
fn test_fast_prefill_matches_exact_synthetic_loop() {
    let mut engine = synthetic(&long_spec(), EngineConfig::default());
    for tier in tiers(&mut engine) {
        for (len, chunk) in [
            (17usize, 2048usize), // just past the threshold, one chunk
            (18, 16),             // a tail chunk of two tokens
            (24, 8),              // chunks of exactly one window
            (33, 32),             // a tail of one token
            (65, 64),
            (97, 96),             // one chunk longer than the sliding caches
            (100, 32),            // three full chunks and a tail of 4
            (130, 17),            // odd chunks across the window and the extent
            (200, 48),            // chunks longer than a sliding cache, several of them
            (70, 3),              // conv taps reach across a chunk edge at every lag
            (600, 256),           // 150 pairs per expert on average: full 128-pair tiles
            (600, 2048),
        ] {
            compare_case(&mut engine, len, chunk, len, tier);
        }
    }
}

#[test]
fn test_fast_prefill_matches_exact_synthetic_no_loop() {
    let mut engine = synthetic(&all_experts(MiniInkling2Spec::no_loop()), EngineConfig::default());
    for tier in tiers(&mut engine) {
        for (len, chunk) in [(17usize, 2048usize), (65, 512), (150, 64), (120, 40)] {
            compare_case(&mut engine, len, chunk, len, tier);
        }
    }
}

/// Prompts of 16 tokens or fewer never take the fast path, so they stay bit exact. 17 does.
#[test]
fn test_fast_prefill_threshold_keeps_short_prompts_exact() {
    let mut engine = synthetic(&MiniInkling2Spec::default(), EngineConfig::default());
    let vocab = engine.model_config().vocab_size_unpadded;
    for len in [1usize, 2, 15, 16] {
        let prompt = test_tokens(len, 5, vocab);
        let exact = snapshot(&mut engine, &prompt, false, 512);
        let fast = snapshot(&mut engine, &prompt, true, 512);
        assert_eq!(fast.fast_tokens, 0, "len {len} took the fast path");
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        assert_eq!(bits(&exact.logits), bits(&fast.logits), "len {len}: logits changed");
    }
    let prompt = test_tokens(17, 5, vocab);
    let fast = snapshot(&mut engine, &prompt, true, 512);
    assert_eq!(fast.fast_tokens, 17);
    assert!(engine.fast_prefill.unsupported_reason().is_none());
}

/// Greedy prefill takes the argmax on the device. It must pick the token the logits pick.
#[test]
fn test_fast_prefill_greedy_matches_its_logits() {
    let mut engine = synthetic(&MiniInkling2Spec::default(), EngineConfig::default());
    let vocab = engine.model_config().vocab_size_unpadded;
    engine.fast_prefill.set_chunk(64);
    for len in [17usize, 100, 200] {
        let prompt = test_tokens(len, 9, vocab);
        let with_logits = engine.prefill(&prompt, SamplingMode::Logits).expect("prefill");
        let greedy = engine.prefill(&prompt, SamplingMode::Greedy).expect("prefill");
        assert_eq!(engine.fast_prefill.last_fast_tokens(), len);
        assert_eq!(greedy.next_token_id, greedy_argmax(&with_logits.logits.unwrap()), "len {len}");
    }
}

/// Decode after a fast prefill against decode after an exact prefill. Both runs feed the exact
/// run's greedy tokens, so one near-tie cannot send the two sequences down different paths.
#[test]
fn test_decode_after_fast_prefill_matches_exact() {
    let mut engine = synthetic(&all_experts(MiniInkling2Spec::default()), EngineConfig::default());
    let vocab = engine.model_config().vocab_size_unpadded;
    let n_steps = 24;
    for tier in tiers(&mut engine) {
        let t = tol(tier);
        for (len, chunk) in [(150usize, 64usize), (17, 2048), (40, 16)] {
            let prompt = test_tokens(len, 11, vocab);
            engine.fast_prefill.set_enabled(false);
            let pf = engine.prefill(&prompt, SamplingMode::Logits).expect("exact prefill");
            let exact_first = pf.logits.expect("logits");
            let mut fed = vec![pf.next_token_id];
            let mut exact_logits = Vec::new();
            for i in 0..n_steps {
                let out = engine.forward_window(&[fed[i]], SamplingMode::Logits).expect("exact step");
                exact_logits.push(out.logits.expect("logits"));
                fed.push(out.token_ids[0]);
            }

            engine.fast_prefill.set_enabled(true);
            engine.fast_prefill.set_chunk(chunk);
            assert!(engine.fast_prefill.set_tier(tier));
            let pf = engine.prefill(&prompt, SamplingMode::Logits).expect("fast prefill");
            engine.fast_prefill.set_tier(Fp4Tier::Int);
            assert_eq!(engine.fast_prefill.last_fast_tokens(), prompt.len());
            assert!(same_or_tied(&exact_first, pf.next_token_id, t.tie), "first greedy token differs");
            let mut same = 0usize;
            let mut worst = 0.0f32;
            for i in 0..n_steps {
                let out = engine.forward_window(&[fed[i]], SamplingMode::Logits).expect("fast step");
                let logits = out.logits.expect("logits");
                worst = worst.max(rel_diff(&exact_logits[i], &logits));
                assert!(
                    same_or_tied(&exact_logits[i], out.token_ids[0], t.tie),
                    "{} len {len} decode step {i}: greedy token {} vs {}",
                    tier.name(),
                    out.token_ids[0],
                    fed[i + 1]
                );
                same += usize::from(out.token_ids[0] == fed[i + 1]);
            }
            eprintln!(
                "{} len {len}: decode after fast prefill {same}/{n_steps} greedy tokens equal, worst logits diff {worst:.3e}",
                tier.name()
            );
            assert!(worst <= t.logits, "{} len {len}: decode logits differ by {worst}", tier.name());
        }
    }
}

/// The full-attention caches start at 32 rows here and grow before the fast path runs. It must
/// write into the grown buffers.
#[test]
fn test_fast_prefill_across_full_cache_growth() {
    let spec = MiniInkling2Spec::default();
    let mut reference = synthetic(&spec, EngineConfig::default());
    let vocab = reference.model_config().vocab_size_unpadded;
    let prompt = test_tokens(180, 3, vocab);
    let want = snapshot(&mut reference, &prompt, false, 64);
    let t = tol(Fp4Tier::Int);

    let small_cfg = EngineConfig {
        initial_full_kv_capacity: 32,
        ..EngineConfig::default()
    };
    let mut small = synthetic(&spec, small_cfg);
    small.fast_prefill.set_tier(Fp4Tier::Int);
    let got = snapshot(&mut small, &prompt, true, 64);
    assert_eq!(got.fast_tokens, prompt.len());
    let dl = rel_diff(&want.logits, &got.logits);
    eprintln!("growth: logits {dl:.3e}");
    assert!(dl <= t.logits, "logits differ by {dl} after cache growth");
    assert!(same_or_tied(&want.logits, got.next, t.tie));

    // A second, longer prompt on the same engine grows again and reuses the scratch.
    let prompt = test_tokens(230, 4, vocab);
    let want = snapshot(&mut reference, &prompt, false, 64);
    let got = snapshot(&mut small, &prompt, true, 64);
    let dl = rel_diff(&want.logits, &got.logits);
    eprintln!("growth, second prompt: logits {dl:.3e}");
    assert!(dl <= t.logits, "logits differ by {dl} on the second prompt");
}

// ---------------------------------------------------------------------------
// Real model
// ---------------------------------------------------------------------------

/// Real model: prefill speed at 128, 512 and 2048 prompt tokens per tier, agreement with the
/// exact path on the last-token logits, and teacher-forced greedy agreement over the tokens
/// that follow.
#[test]
#[ignore]
fn test_real_inkling2_mini_fast_prefill() {
    let Ok(path) = std::env::var("LOOPY_INKLING2_GGUF") else {
        eprintln!("LOOPY_INKLING2_GGUF is not set, skipping");
        return;
    };
    let gguf = Arc::new(GgufFile::open(&path).expect("open gguf"));
    let device = Device::system_default().expect("cuda device");
    let weights = Arc::new(Inkling2Weights::load_from_gguf_file(device, gguf).expect("load weights"));
    let mut engine = CudaInkling2Engine::new(Arc::clone(&weights), EngineConfig::default()).expect("engine");
    let vocab = weights.config().vocab_size_unpadded;
    let n_follow = 32;
    eprintln!("default chunk {}", engine.fast_prefill.chunk());

    // First run: build the plan and allocate the scratch outside the timed runs.
    engine.fast_prefill.set_enabled(true);
    engine
        .prefill(&test_tokens(128, 1, vocab), SamplingMode::Greedy)
        .expect("warm-up prefill");
    if let Some(reason) = engine.fast_prefill.unsupported_reason() {
        panic!("fast prefill refused the model: {reason}");
    }
    let tier_list = tiers(&mut engine);

    for pp in [128usize, 512, 2048] {
        let prompt = test_tokens(pp, 20 + pp, vocab);

        // Exact path: timing, logits, and the greedy continuation every run will be fed.
        engine.fast_prefill.set_enabled(false);
        let exact = engine.prefill(&prompt, SamplingMode::Logits).expect("exact prefill");
        let exact_tok_s = pp as f64 / (exact.wall_ms / 1000.0);
        let exact_logits = exact.logits.expect("logits");
        let mut fed = vec![exact.next_token_id];
        let mut follow_logits = Vec::new();
        for i in 0..n_follow {
            let out = engine.forward_window(&[fed[i]], SamplingMode::Logits).expect("exact step");
            follow_logits.push(out.logits.expect("logits"));
            fed.push(out.token_ids[0]);
        }
        eprintln!("pp{pp}: exact {exact_tok_s:.0} tok/s");

        for &tier in &tier_list {
            let t = tol(tier);
            let name = tier.name();
            engine.fast_prefill.set_enabled(true);
            assert!(engine.fast_prefill.set_tier(tier));
            // Best of three timed runs (the first also allocates a new tier's scratch).
            let mut best_ms = f64::INFINITY;
            let mut fast_logits = Vec::new();
            let mut fast_next = 0u32;
            for _ in 0..4 {
                let out = engine.prefill(&prompt, SamplingMode::Logits).expect("fast prefill");
                assert_eq!(engine.fast_prefill.last_fast_tokens(), pp);
                best_ms = best_ms.min(out.wall_ms);
                fast_next = out.next_token_id;
                fast_logits = out.logits.expect("logits");
            }
            let fast_tok_s = pp as f64 / (best_ms / 1000.0);
            let dl = rel_diff(&exact_logits, &fast_logits);
            let mut same = 0usize;
            let mut tied = 0usize;
            let mut worst = 0.0f32;
            for i in 0..n_follow {
                let out = engine.forward_window(&[fed[i]], SamplingMode::Logits).expect("fast step");
                worst = worst.max(rel_diff(&follow_logits[i], &out.logits.expect("logits")));
                same += usize::from(out.token_ids[0] == fed[i + 1]);
                tied += usize::from(same_or_tied(&follow_logits[i], out.token_ids[0], t.tie));
            }
            eprintln!(
                "pp{pp} {name}: fast {fast_tok_s:.0} tok/s ({:.1}x exact), chunk {}, scratch {:.0} MB",
                fast_tok_s / exact_tok_s,
                engine.fast_prefill.chunk(),
                engine.fast_prefill.scratch_bytes() as f64 / 1e6
            );
            eprintln!(
                "pp{pp} {name}: last-token logits diff {dl:.3e}, greedy {} vs {}, follow-up {same}/{n_follow} equal ({tied} with ties), worst logits diff {worst:.3e}",
                fast_next, exact.next_token_id
            );
            assert!(dl <= t.logits, "pp{pp} {name}: logits differ by {dl}");
            assert!(same_or_tied(&exact_logits, fast_next, t.tie), "pp{pp} {name}: greedy token differs");
            assert!(tied * 10 >= n_follow * 9, "pp{pp} {name}: only {tied}/{n_follow} follow-up tokens agree");
        }
        engine.fast_prefill.set_tier(Fp4Tier::Int);
    }

    // Chunk size sweep at 2048 tokens, int tier.
    let prompt = test_tokens(2048, 77, vocab);
    let default_chunk = engine.fast_prefill.chunk();
    for chunk in [256usize, 512, 1024, 2048] {
        engine.fast_prefill.set_chunk(chunk);
        let mut best_ms = f64::INFINITY;
        for _ in 0..3 {
            let out = engine.prefill(&prompt, SamplingMode::Greedy).expect("fast prefill");
            best_ms = best_ms.min(out.wall_ms);
        }
        eprintln!(
            "pp2048 chunk {chunk}: {:.0} tok/s, scratch {:.0} MB",
            2048.0 / (best_ms / 1000.0),
            engine.fast_prefill.scratch_bytes() as f64 / 1e6
        );
    }

    // Where the time goes at 2048 tokens, one synced stage at a time.
    engine.fast_prefill.set_chunk(default_chunk);
    for &tier in &tier_list {
        engine.fast_prefill.set_tier(tier);
        engine.fast_prefill.set_profile(true);
        engine.fast_prefill.reset_profile();
        engine
            .prefill(&test_tokens(2048, 78, vocab), SamplingMode::Greedy)
            .expect("profiled prefill");
        eprintln!("profile {}:\n{}", tier.name(), engine.fast_prefill.profile_table());
        engine.fast_prefill.set_profile(false);
    }
    engine.fast_prefill.set_tier(Fp4Tier::Int);
}

#[test]
fn test_kernel_track1_persistent_ctrl_batch_combine_conv_and_fa_v2() {
    let mut gpu = Gpu::new();
    let mut rng = Lcg(99);
    let n = 48usize;
    let d = 256usize;
    let part = gpu.zeros(host::SPLITK_PART_BYTES);
    let part_cap = (host::SPLITK_PART_BYTES / 4) as u64;

    // 1. Batched single-plane BF16 controllers (`ctrl_batch` with `n_ctrl = 3`).
    let rank = 64usize;
    let down0 = make_mat(&mut gpu, &mut rng, INK2PF_FMT_BF16, rank, 2 * d, false);
    let down1 = make_mat(&mut gpu, &mut rng, INK2PF_FMT_BF16, rank, 2 * d, false);
    let down2 = make_mat(&mut gpu, &mut rng, INK2PF_FMT_BF16, rank, 2 * d, false);
    let gain0 = make_mat(&mut gpu, &mut rng, INK2PF_FMT_BF16, rank, d, false);
    let gain1 = make_mat(&mut gpu, &mut rng, INK2PF_FMT_BF16, rank, d, false);
    let gain2 = make_mat(&mut gpu, &mut rng, INK2PF_FMT_BF16, rank, d, false);
    let forg0 = make_mat(&mut gpu, &mut rng, INK2PF_FMT_BF16, rank, d, false);
    let forg1 = make_mat(&mut gpu, &mut rng, INK2PF_FMT_BF16, rank, d, false);
    let forg2 = make_mat(&mut gpu, &mut rng, INK2PF_FMT_BF16, rank, d, false);
    let curs: Vec<Vec<f32>> = (0..3).map(|_| rand_x(&mut rng, n, d, 0.5)).collect();
    let msgs: Vec<Vec<f32>> = (0..3).map(|_| rand_x(&mut rng, n, d, 0.5)).collect();
    let cur_p = [gpu.up(&curs[0]), gpu.up(&curs[1]), gpu.up(&curs[2])];
    let msg_p = [gpu.up(&msgs[0]), gpu.up(&msgs[1]), gpu.up(&msgs[2])];
    let out_p = [gpu.zeros(n * d * 4), gpu.zeros(n * d * 4), gpu.zeros(n * d * 4)];
    let bf_ctrl_hi = gpu.zeros(3 * n * 2 * d * 2);
    let bf_g_hi = gpu.zeros(3 * n * rank * 2);
    let cb = Ink2PfCtrlBatchArgs {
        down: [down0.mat, down1.mat, down2.mat],
        gain_t: [gain0.mat, gain1.mat, gain2.mat],
        forget_t: [forg0.mat, forg1.mat, forg2.mat],
        cur: cur_p,
        msg: msg_p,
        out: out_p,
        bf_ctrl_hi,
        bf_ctrl_lo: 0,
        bf_g_hi,
        bf_g_lo: 0,
        part,
        part_cap,
        n_ctrl: 3,
        m_rank: rank as u32,
        d: d as u32,
        n_tok: n as u32,
        ldx: rank as u32,
        sm_count: gpu.sm_count(),
        eps: 1e-6,
        pad: 0,
    };
    pf::ctrl_batch(&gpu.stream, &cb).expect("ctrl_batch");
    let dw = [&down0.w, &down1.w, &down2.w];
    let gw = [&gain0.w, &gain1.w, &gain2.w];
    let fw = [&forg0.w, &forg1.w, &forg2.w];
    for c in 0..3 {
        let mut want = vec![0.0f64; n * d];
        for t in 0..n {
            let mut z = vec![0.0f64; 2 * d];
            let rms = |s: &[f32]| -> f64 {
                let ss: f64 = s.iter().map(|&v| (v as f64) * (v as f64)).sum();
                1.0 / (ss / d as f64 + 1e-6).sqrt()
            };
            let ic = rms(&curs[c][t * d..(t + 1) * d]);
            let im = rms(&msgs[c][t * d..(t + 1) * d]);
            for i in 0..d {
                z[i] = curs[c][t * d + i] as f64 * ic;
                z[d + i] = msgs[c][t * d + i] as f64 * im;
            }
            let mut g_vec = vec![0.0f64; rank];
            for (r, dst_r) in g_vec.iter_mut().enumerate() {
                *dst_r = (0..2 * d).map(|k| dw[c][r * 2 * d + k] * z[k]).sum();
            }
            for i in 0..d {
                let ag: f64 = (0..rank).map(|r| gw[c][r * d + i] * g_vec[r]).sum();
                let af: f64 = (0..rank).map(|r| fw[c][r * d + i] * g_vec[r]).sum();
                let cv = curs[c][t * d + i] as f64;
                let mv = msgs[c][t * d + i] as f64;
                want[t * d + i] = (cv - af.tanh() * cv) + ag.tanh() * mv;
            }
        }
        let err = rel_err(&want, &gpu.get_f32(out_p[c], n * d));
        assert!(err < 1e-2, "ctrl_batch[{c}] rel err {err}");
    }

    // 2. Every persistent uniform-BN MoE width + fused combine_conv.
    let n_exp = 8usize;
    let topk = 2usize;
    let ff = 128usize;
    let n_pairs = n * topk;
    let conv_k = 4usize;
    let hist_rows = 4usize;
    for (bn, width_flag) in [
        (16, pf::INK2PF_MM_BN16),
        (32, 0),
        (64, INK2PF_MM_BN64),
        (128, INK2PF_MM_BN128),
    ] {
        let logits = gpu.up(&rand_x(&mut rng, n, n_exp, 1.0));
        let sel = gpu.zeros(n_pairs * 4);
        let weight = gpu.zeros(n_pairs * 4);
        let slots = pf::plan_slots_ex(n_pairs as u32, n_exp as u32, bn).0;
        let plan = gpu.zeros(std::mem::size_of::<Ink2PfPlan>() + 3 * slots as usize * 4);
        let pair_tok = gpu.zeros(n_pairs * 4);
        let slot_pos = gpu.zeros(n_pairs * 4);
        pf::route(&gpu.stream, &Ink2PfRouteArgs {
            logits,
            sel_bias: 0,
            sel,
            weight,
            plan,
            pair_tok,
            slot_pos,
            n_tok: n as u32,
            n_exp: n_exp as u32,
            topk: topk as u32,
            max_tiles: slots,
            w_scale: 1.0,
            bn_uniform: bn,
        }).expect("uniform route");
        let gu_m = make_mat(&mut gpu, &mut rng, INK2PF_FMT_Q8_0, n_exp * 2 * ff, d, true);
        let dn_m = make_mat(&mut gpu, &mut rng, INK2PF_FMT_Q8_0, n_exp * d, ff, true);
        let x = rand_x(&mut rng, n, d, 0.3);
        let ha = make_act(&mut gpu, &x, n, d, INK2PF_ACT_INT8);
        let mid = Ink2PfAct {
            q: gpu.zeros(n_pairs * ff),
            scale: gpu.zeros(n_pairs * ff / 32 * 4),
            kind: INK2PF_ACT_INT8,
            ..Ink2PfAct::default()
        };
        let pflag = INK2PF_MM_PERSIST | width_flag;
        let mut gu_args = Ink2PfMmArgs {
            act: ha.act,
            act_out: mid,
            plan,
            gather: pair_tok,
            n_seg: 1,
            n_tok: n_pairs as u32,
            rows_per_expert: (2 * ff) as u32,
            epi: INK2PF_EPI_SITU,
            sm_count: gpu.sm_count(),
            fp4_flags: pflag,
            situ_beta: 2.0,
            situ_lb: 4.0,
            ..Ink2PfMmArgs::default()
        };
        gu_args.seg[0] = Ink2PfSeg { w: gu_m.mat, ..Ink2PfSeg::default() };
        pf::mm(&gpu.stream, &gu_args).expect("persist situ");
        let y = gpu.zeros(n_pairs * d * 4);
        let mut dn_args = Ink2PfMmArgs {
            act: mid,
            plan,
            n_seg: 1,
            n_tok: n_pairs as u32,
            rows_per_expert: d as u32,
            epi: INK2PF_EPI_STORE,
            sm_count: gpu.sm_count(),
            fp4_flags: pflag | INK2PF_MM_CURSOR1,
            ..Ink2PfMmArgs::default()
        };
        dn_args.seg[0] = Ink2PfSeg { w: dn_m.mat, out: y, ldo: d as u32, pad: 0 };
        pf::mm(&gpu.stream, &dn_args).expect("persist down");

        let conv_w = gpu.up(&rand_x(&mut rng, d, conv_k, 0.2));
        let hist = gpu.up(&rand_x(&mut rng, hist_rows, d, 0.2));
        let resid = gpu.up(&rand_x(&mut rng, n, d, 0.2));
        let moe_ref = gpu.zeros(n * d * 4);
        let out_ref = gpu.zeros(n * d * 4);
        let out_fused = gpu.zeros(n * d * 4);
        let tail_moe = gpu.zeros(n * d * 4);
        pf::moe_combine(&gpu.stream, &Ink2PfCombineArgs {
            y,
            slot_pos,
            weight,
            out: moe_ref,
            n_tok: n as u32,
            topk: topk as u32,
            d: d as u32,
            pad: 0,
        }).expect("combine");
        pf::conv_resid(&gpu.stream, &Ink2PfConvArgs {
            y: moe_ref,
            conv_w,
            hist,
            resid,
            out: out_ref,
            n_tok: n as u32,
            n: d as u32,
            conv_k: conv_k as u32,
            hist_rows: hist_rows as u32,
            hist_stride: d as u32,
            hist_off: 0,
            pos0: 16,
            scale: 0.5,
        }).expect("conv");
        pf::moe_combine_conv(&gpu.stream, &Ink2PfCombineConvArgs {
            y,
            slot_pos,
            weight,
            conv_w,
            hist,
            resid,
            out: out_fused,
            moe_out: tail_moe,
            n_tok: n as u32,
            topk: topk as u32,
            d: d as u32,
            conv_k: conv_k as u32,
            hist_rows: hist_rows as u32,
            hist_stride: d as u32,
            hist_off: 0,
            pos0: 16,
            scale: 0.5,
            pad: 0,
        }).expect("combine_conv");
        let r_out = gpu.get_f32(out_ref, n * d);
        let f_out = gpu.get_f32(out_fused, n * d);
        assert!(rel_diff(&r_out, &f_out) < 1e-6, "bn={bn} combine_conv differs");
        let r_moe = gpu.get_f32(moe_ref, n * d);
        let t_moe = gpu.get_f32(tail_moe, n * d);
        assert_eq!(r_moe[(n - hist_rows) * d..], t_moe[(n - hist_rows) * d..], "tail moe_out mismatch");
    }

    // 3. FA v2 (`GQA3 + SINGLE_F16` + fused INT8 quantize) vs FA v1.
    let n_tok = 96usize;
    let n_kv = 2usize;
    let n_heads = 6usize;
    let hd = 128usize;
    let rel_dim = 16usize;
    let extent = 128usize;
    let kv_cap = 256usize;
    let q_dim = n_heads * hd;
    let kv_dim = n_kv * hd;
    let q_raw = gpu.up(&rand_x(&mut rng, n_tok, q_dim, 0.3));
    let gate_raw = gpu.up(&rand_x(&mut rng, n_tok, q_dim, 0.5));
    let r_raw = gpu.up(&rand_x(&mut rng, n_tok, n_heads * rel_dim, 0.3));
    let sink = gpu.up(&rand_x(&mut rng, n_tok, n_heads, 0.2));
    let q_clip = gpu.up(&vec![1.0f32; q_dim]);
    let rel_clip = gpu.up(&vec![1.0f32; n_heads * rel_dim]);
    let rel_bias = gpu.up(&rand_x(&mut rng, extent, rel_dim, 0.2));
    let kc_f16: Vec<u16> = rand_x(&mut rng, n_tok, kv_dim, 0.3)
        .into_iter()
        .map(half_bits_from_f32)
        .collect();
    let kc = gpu.up(&kc_f16);
    let vc = gpu.up(&kc_f16);
    let out_v1 = gpu.zeros(n_tok * q_dim * 4);
    let base_attn = Ink2PfAttnArgs {
        q_raw,
        k_raw: 0,
        v_raw: 0,
        r_raw,
        sink,
        gate_raw,
        k_taps: 0,
        v_taps: 0,
        q_clip,
        rel_clip,
        k_conv_w: 0,
        v_conv_w: 0,
        rel_bias,
        kv_k: kc,
        kv_v: vc,
        hist: 0,
        kc,
        vc,
        out: out_v1,
        n_tok: n_tok as u32,
        pos0: 0,
        n_heads: n_heads as u32,
        n_kv_heads: n_kv as u32,
        head_dim: hd as u32,
        rel_dim: rel_dim as u32,
        extent: extent as u32,
        window: 0,
        kv_cap: kv_cap as u32,
        hist_rows: 4,
        hist_stride: kv_dim as u32,
        k_off: 0,
        v_off: kv_dim as u32,
        conv_k: 4,
        is_full: 1,
        pad: 0,
        qk_clip: 64.0,
        rel_clip_t: 16.0,
        eps: 1e-6,
        kq_scale: 1.0 / (hd as f32).sqrt(),
        conv_scale: 0.5,
        inv_log_floor: 1.0 / 512.0,
        log_alpha: 0.1,
        pad2: 0.0,
    };
    ka::pf_fa(&gpu.stream, &base_attn).expect("fa v1");
    let v1_out = gpu.get_f32(out_v1, n_tok * q_dim);

    let out_v2_f32 = gpu.zeros(n_tok * q_dim * 4);
    ka::pf_fa_v2(&gpu.stream, &Ink2PfFaArgs {
        base: Ink2PfAttnArgs { out: out_v2_f32, ..base_attn },
        act_out: Ink2PfAct::default(),
        fuse_quant: 0,
        fa_flags: INK2PF_FA_SINGLE_F16 | INK2PF_FA_GQA3,
    }).expect("fa_v2 gqa3 f32");
    assert!(rel_diff(&v1_out, &gpu.get_f32(out_v2_f32, n_tok * q_dim)) < 1e-2);

    let act_q8 = Ink2PfAct {
        q: gpu.zeros(n_tok * q_dim),
        scale: gpu.zeros(n_tok * q_dim / 32 * 4),
        kind: INK2PF_ACT_INT8,
        ..Ink2PfAct::default()
    };
    ka::pf_fa_v2(&gpu.stream, &Ink2PfFaArgs {
        base: base_attn,
        act_out: act_q8,
        fuse_quant: 1,
        fa_flags: INK2PF_FA_SINGLE_F16 | INK2PF_FA_GQA3,
    }).expect("fa_v2 gqa3 int8");
    let qb = gpu.get_bytes(act_q8.q, n_tok * q_dim);
    let qsc = gpu.get_f32(act_q8.scale, n_tok * q_dim / 32);
    let decoded: Vec<f32> = (0..n_tok * q_dim)
        .map(|i| host::int8_val(qb[i] as i8, qsc[i / 32]))
        .collect();
    assert!(rel_diff(&v1_out, &decoded) < 2e-2);
}

fn half_bits_from_f32(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32 - 127 + 15;
    let man = (b >> 13) & 0x3FF;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7C00
    } else {
        sign | ((exp as u16) << 10) | (man as u16)
    }
}

