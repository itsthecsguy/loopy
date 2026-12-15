#![cfg(target_os = "macos")]
//! Tests for the Qwen4 OPS kernels (`loopy_metal::qwen4_ops`) against CPU math that mirrors
//! `loopy_core::qwen4_cpu_ref` line by line (f32), plus f64 versions for accuracy bounds.
//! Real-weight variants run when `LOOPY_QWEN4_GGUF` points at the model file.
//! Speed: `cargo test -p loopy-metal --release --test qwen4_ops_test -- --ignored --nocapture`.

use std::sync::Arc;

use half::f16;
use loopy_core::{rms_norm, rope_neox_inplace, softmax_inplace, PleHasher, Qwen4Config};
use loopy_gguf::{dequantize_row, GgmlType, GgufFile};
use loopy_metal::qwen4_ops::*;
use loopy_metal::{BufferView, CommandBatch, MetalDevice, MetalError, PipelineCache};

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

struct Ctx {
    dev: MetalDevice,
    ops: Qwen4OpsKernels,
}

fn ctx() -> Ctx {
    let dev = MetalDevice::system_default().expect("Metal device");
    let cache = Arc::new(PipelineCache::new(dev.clone()));
    let ops = Qwen4OpsKernels::new(cache);
    Ctx { dev, ops }
}

impl Ctx {
    fn up<T: zerocopy::IntoBytes + zerocopy::Immutable>(&self, data: &[T]) -> BufferView {
        let b = if data.is_empty() {
            self.dev.alloc_shared_zeroed(16, None).unwrap()
        } else {
            self.dev.alloc_shared_init(data, None).unwrap()
        };
        b.full_view()
    }

    fn zeros(&self, bytes: usize) -> BufferView {
        self.dev.alloc_shared_zeroed(bytes.max(16), None).unwrap().full_view()
    }

    fn run(&self, f: impl FnOnce(&CommandBatch<'_>) -> Result<(), MetalError>) {
        let cmd = CommandBatch::begin(&self.dev, None, None).unwrap();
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

fn write<T: zerocopy::IntoBytes + zerocopy::Immutable>(v: &BufferView, data: &[T]) {
    v.buffer.write_slice(v.offset, data);
}

struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(12345))
    }
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn unif(&mut self, lo: f32, hi: f32) -> f32 {
        let u = self.next_u32() as f32 / (1u64 << 31) as f32;
        lo + (hi - lo) * u
    }
    fn vec(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n).map(|_| self.unif(lo, hi)).collect()
    }
    /// Roughly normal (sum of 4 uniforms), scaled.
    fn gauss(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| (0..4).map(|_| self.unif(-1.0, 1.0)).sum::<f32>() * 0.866 * scale)
            .collect()
    }
}

fn bits_eq(name: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len(), "{name}: length");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(x.to_bits() == y.to_bits(), "{name}: not bitwise equal at {i}: {x:e} vs {y:e}");
    }
}

/// Max |a - b| over max |b|.
fn rel_err(a: &[f32], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-30);
    a.iter().zip(b).fold(0.0f64, |m, (x, y)| m.max((*x as f64 - y).abs())) / scale
}

/// Accuracy rule for ops that end in reductions: the GPU must be about as close to the f64
/// reference as the f32 CPU reference is (factor 4, floor `floor`).
fn check_vs_f64(name: &str, gpu: &[f32], cpu32: &[f32], f64r: &[f64], floor: f64) {
    let eg = rel_err(gpu, f64r);
    let ec = rel_err(cpu32, f64r);
    println!("{name}: gpu rel err {eg:.3e}, cpu f32 rel err {ec:.3e}");
    assert!(eg <= (4.0 * ec).max(floor), "{name}: gpu rel err {eg:.3e} vs cpu f32 {ec:.3e}");
}

/// Element-wise check against the f32 CPU formula: `ulps` ulps of the larger magnitude, plus
/// `atol` for values that cancel to near zero.
fn check_ulps(name: &str, gpu: &[f32], cpu: &[f32], ulps: f32, atol: f32) {
    assert_eq!(gpu.len(), cpu.len(), "{name}: length");
    let mut worst = 0.0f32;
    for (i, (g, c)) in gpu.iter().zip(cpu).enumerate() {
        let tol = ulps * f32::EPSILON * g.abs().max(c.abs()) + atol;
        let d = (g - c).abs();
        assert!(d <= tol, "{name}: element {i}: gpu {g:e} cpu {c:e} diff {d:e} > {tol:e}");
        worst = worst.max(d / tol.max(f32::MIN_POSITIVE));
    }
    println!("{name}: worst diff {worst:.3} of tolerance");
}

fn model() -> Option<Arc<GgufFile>> {
    let path = std::env::var("LOOPY_QWEN4_GGUF").ok()?;
    Some(Arc::new(GgufFile::open(path).expect("open LOOPY_QWEN4_GGUF")))
}

fn tensor_f32(g: &GgufFile, name: &str) -> Vec<f32> {
    g.dequantize_tensor(name).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn tensor_u16(g: &GgufFile, name: &str) -> Vec<u16> {
    let info = g.require_tensor(name).unwrap();
    assert_eq!(info.ggml_type, GgmlType::BF16, "{name}");
    g.tensor_data(info).as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

fn bf16_to_f32(v: u16) -> f32 {
    f32::from_bits((v as u32) << 16)
}

// ---------------------------------------------------------------------------
// CPU references (f32 mirrors of qwen4_cpu_ref.rs, and f64 versions)
// ---------------------------------------------------------------------------

fn sigmoid(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-x).exp())
}
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}
fn sigmoid64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}
fn silu64(x: f64) -> f64 {
    x * sigmoid64(x)
}
fn softplus64(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

fn rms64(x: &[f64], w: Option<&[f64]>, eps: f64) -> Vec<f64> {
    let ss: f64 = x.iter().map(|v| v * v).sum();
    let inv = 1.0 / (ss / x.len() as f64 + eps).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, v)| v * inv * w.map_or(1.0, |w| w[i]))
        .collect()
}

fn to64(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| x as f64).collect()
}

const EPS: f32 = 1e-6;
const D: usize = 2048;
const HCD: usize = 8192;
const THETA: f32 = 1.0e7;

// --- PLE fusion ---

struct PleW {
    nk: Vec<f32>,
    nq: Vec<f32>,
    nc: Vec<f32>,
    conv_bf16: Vec<u16>,
    conv: Vec<f32>,
}

fn ple_weights(rng: &mut Lcg) -> PleW {
    if let Some(g) = model() {
        let conv_bf16 = tensor_u16(&g, "blk.1.ple_conv1d.weight");
        return PleW {
            nk: tensor_f32(&g, "blk.1.ple_norm_key.weight"),
            nq: tensor_f32(&g, "blk.1.ple_norm_query.weight"),
            nc: tensor_f32(&g, "blk.1.ple_norm_conv.weight"),
            conv: conv_bf16.iter().map(|&v| bf16_to_f32(v)).collect(),
            conv_bf16,
        };
    }
    let conv: Vec<f32> = rng.vec(HCD * 4, -0.8, 0.8);
    let conv_bf16: Vec<u16> = conv.iter().map(|&v| (v.to_bits() >> 16) as u16).collect();
    PleW {
        nk: rng.vec(HCD, 0.5, 1.5),
        nq: rng.vec(HCD, 0.5, 1.5),
        nc: rng.vec(HCD, 0.5, 1.5),
        conv: conv_bf16.iter().map(|&v| bf16_to_f32(v)).collect(),
        conv_bf16,
    }
}

/// CPU `run_ple_fusion` after the projections, one token. Returns `normed`.
fn cpu_ple_step(key_raw: &[f32], value: &[f32], res: &mut [f32], w: &PleW, state: &mut [f32]) -> Vec<f32> {
    let mut key = vec![0.0f32; HCD];
    let mut query = vec![0.0f32; HCD];
    for s in 0..4 {
        let r = s * D..(s + 1) * D;
        rms_norm(&key_raw[r.clone()], Some(&w.nk[r.clone()]), EPS, &mut key[r.clone()]);
        rms_norm(&res[r.clone()], Some(&w.nq[r.clone()]), EPS, &mut query[r]);
    }
    let inv_sqrt_d = 1.0f32 / (D as f32).sqrt();
    let mut gated = vec![0.0f32; HCD];
    for s in 0..4 {
        let lo = s * D;
        let mut dot = 0.0f32;
        for i in 0..D {
            dot += key[lo + i] * query[lo + i];
        }
        dot *= inv_sqrt_d;
        let sgn = if dot > 0.0 {
            1.0f32
        } else if dot < 0.0 {
            -1.0
        } else {
            0.0
        };
        let gate = sigmoid(sgn * dot.abs().max(1e-6).sqrt());
        for i in 0..D {
            gated[lo + i] = value[i] * gate;
        }
    }
    let mut normed = vec![0.0f32; HCD];
    for s in 0..4 {
        let r = s * D..(s + 1) * D;
        rms_norm(&gated[r.clone()], Some(&w.nc[r.clone()]), EPS, &mut normed[r]);
    }
    for c in 0..HCD {
        let mut acc = 0.0f32;
        for k in 0..4 {
            let tap = k * 3;
            let x = if tap < 9 { state[tap * HCD + c] } else { normed[c] };
            acc += w.conv[c * 4 + k] * x;
        }
        res[c] = res[c] + gated[c] + silu(acc);
    }
    state.copy_within(HCD..9 * HCD, 0);
    state[8 * HCD..].copy_from_slice(&normed);
    normed
}

fn cpu_ple_step64(key_raw: &[f64], value: &[f64], res: &mut [f64], w: &PleW, state: &mut [f64]) {
    let mut key = vec![0.0; HCD];
    let mut query = vec![0.0; HCD];
    let (nk, nq, nc) = (to64(&w.nk), to64(&w.nq), to64(&w.nc));
    for s in 0..4 {
        let r = s * D..(s + 1) * D;
        key[r.clone()].copy_from_slice(&rms64(&key_raw[r.clone()], Some(&nk[r.clone()]), EPS as f64));
        query[r.clone()].copy_from_slice(&rms64(&res[r.clone()], Some(&nq[r.clone()]), EPS as f64));
    }
    let mut gated = vec![0.0; HCD];
    for s in 0..4 {
        let lo = s * D;
        let dot: f64 = (0..D).map(|i| key[lo + i] * query[lo + i]).sum::<f64>() / (D as f64).sqrt();
        let gate = sigmoid64(dot.signum() * dot.abs().max(1e-6).sqrt() * if dot == 0.0 { 0.0 } else { 1.0 });
        for i in 0..D {
            gated[lo + i] = value[i] * gate;
        }
    }
    let mut normed = vec![0.0; HCD];
    for s in 0..4 {
        let r = s * D..(s + 1) * D;
        normed[r.clone()].copy_from_slice(&rms64(&gated[r.clone()], Some(&nc[r.clone()]), EPS as f64));
    }
    for c in 0..HCD {
        let mut acc = 0.0;
        for k in 0..4 {
            let tap = k * 3;
            let x = if tap < 9 { state[tap * HCD + c] } else { normed[c] };
            acc += w.conv[c * 4 + k] as f64 * x;
        }
        res[c] = res[c] + gated[c] + silu64(acc);
    }
    state.copy_within(HCD..9 * HCD, 0);
    state[8 * HCD..].copy_from_slice(&normed);
}

// --- Gated DeltaNet ---

const GHD: usize = 128;
const HK: usize = 16;
const HV: usize = 32;
const CONV_CH: usize = 8192;
const QKVZ: usize = 12288;
const VDIM: usize = 4096;
const SSM_LEN: usize = HV * GHD * GHD;

struct GdnW {
    conv: Vec<f32>,
    dt_bias: Vec<f32>,
    ssm_a: Vec<f32>,
    norm: Vec<f32>,
}

fn gdn_weights(rng: &mut Lcg) -> GdnW {
    if let Some(g) = model() {
        return GdnW {
            conv: tensor_f32(&g, "blk.0.ssm_conv1d.weight"),
            dt_bias: tensor_f32(&g, "blk.0.ssm_dt.bias"),
            ssm_a: tensor_f32(&g, "blk.0.ssm_a"),
            norm: tensor_f32(&g, "blk.0.ssm_norm.weight"),
        };
    }
    GdnW {
        conv: rng.vec(CONV_CH * 4, -0.6, 0.6),
        dt_bias: rng.vec(HV, -1.0, 1.0),
        ssm_a: rng.vec(HV, -1.0, 2.0).iter().map(|v| -v.exp()).collect(),
        norm: rng.vec(GHD, 0.5, 1.5),
    }
}

/// CPU `run_gdn` after the projections (f32 mirror), one token.
fn cpu_gdn_step(qkvz: &[f32], ba: &[f32], w: &GdnW, conv: &mut [f32], ssm: &mut [f32]) -> Vec<f32> {
    let qkv = &qkvz[..CONV_CH];
    let z = &qkvz[CONV_CH..];
    let mut beta = [0.0f32; HV];
    let mut g = [0.0f32; HV];
    for h in 0..HV {
        beta[h] = sigmoid(ba[h]);
        g[h] = softplus(ba[HV + h] + w.dt_bias[h]) * w.ssm_a[h];
    }
    let mut co = vec![0.0f32; CONV_CH];
    for c in 0..CONV_CH {
        let mut acc = 0.0f32;
        for k in 0..3 {
            acc += w.conv[c * 4 + k] * conv[k * CONV_CH + c];
        }
        acc += w.conv[c * 4 + 3] * qkv[c];
        co[c] = silu(acc);
    }
    conv.copy_within(CONV_CH..3 * CONV_CH, 0);
    conv[2 * CONV_CH..].copy_from_slice(qkv);
    let (q, rest) = co.split_at_mut(HK * GHD);
    let (k, v) = rest.split_at_mut(HK * GHD);
    for hk in 0..HK {
        for vec in [&mut q[hk * GHD..(hk + 1) * GHD], &mut k[hk * GHD..(hk + 1) * GHD]] {
            let ss: f32 = vec.iter().map(|&x| x * x).sum();
            let inv = 1.0f32 / (ss + EPS).sqrt();
            for x in vec.iter_mut() {
                *x *= inv;
            }
        }
    }
    let scale = 1.0f32 / (GHD as f32).sqrt();
    let mut out = vec![0.0f32; VDIM];
    for hv in 0..HV {
        let hk = hv % HK;
        let decay = g[hv].exp();
        let (qv, kv_, vv) = (&q[hk * GHD..(hk + 1) * GHD], &k[hk * GHD..(hk + 1) * GHD], &v[hv * GHD..(hv + 1) * GHD]);
        let s = &mut ssm[hv * GHD * GHD..(hv + 1) * GHD * GHD];
        for j in 0..GHD {
            let row = &mut s[j * GHD..(j + 1) * GHD];
            let mut kv = 0.0f32;
            for i in 0..GHD {
                let d = row[i] * decay;
                row[i] = d;
                kv += d * kv_[i];
            }
            let delta = (vv[j] - kv) * beta[hv];
            let mut o = 0.0f32;
            for i in 0..GHD {
                let u = row[i] + kv_[i] * delta;
                row[i] = u;
                o += u * qv[i];
            }
            out[hv * GHD + j] = scale * o;
        }
    }
    let mut res = vec![0.0f32; VDIM];
    let mut tmp = vec![0.0f32; GHD];
    for hv in 0..HV {
        let r = hv * GHD..(hv + 1) * GHD;
        rms_norm(&out[r.clone()], Some(&w.norm), EPS, &mut tmp);
        for j in 0..GHD {
            res[hv * GHD + j] = tmp[j] * sigmoid(z[hv * GHD + j]);
        }
    }
    res
}

fn cpu_gdn_step64(qkvz: &[f32], ba: &[f32], w: &GdnW, conv: &mut [f64], ssm: &mut [f64]) -> Vec<f64> {
    let qkv = to64(&qkvz[..CONV_CH]);
    let z = &qkvz[CONV_CH..];
    let mut co = vec![0.0f64; CONV_CH];
    for c in 0..CONV_CH {
        let mut acc = 0.0;
        for k in 0..3 {
            acc += w.conv[c * 4 + k] as f64 * conv[k * CONV_CH + c];
        }
        acc += w.conv[c * 4 + 3] as f64 * qkv[c];
        co[c] = silu64(acc);
    }
    conv.copy_within(CONV_CH..3 * CONV_CH, 0);
    conv[2 * CONV_CH..].copy_from_slice(&qkv);
    for hk in 0..2 * HK {
        let vec = &mut co[hk * GHD..(hk + 1) * GHD];
        let inv = 1.0 / (vec.iter().map(|x| x * x).sum::<f64>() + EPS as f64).sqrt();
        vec.iter_mut().for_each(|x| *x *= inv);
    }
    let scale = 1.0 / (GHD as f64).sqrt();
    let mut res = vec![0.0f64; VDIM];
    for hv in 0..HV {
        let hk = hv % HK;
        let beta = sigmoid64(ba[hv] as f64);
        let decay = (softplus64(ba[HV + hv] as f64 + w.dt_bias[hv] as f64) * w.ssm_a[hv] as f64).exp();
        let q = &co[hk * GHD..(hk + 1) * GHD];
        let k = &co[HK * GHD + hk * GHD..HK * GHD + (hk + 1) * GHD];
        let v = &co[2 * HK * GHD + hv * GHD..2 * HK * GHD + (hv + 1) * GHD];
        let s = &mut ssm[hv * GHD * GHD..(hv + 1) * GHD * GHD];
        let mut out = vec![0.0f64; GHD];
        for j in 0..GHD {
            let row = &mut s[j * GHD..(j + 1) * GHD];
            row.iter_mut().for_each(|x| *x *= decay);
            let kv: f64 = (0..GHD).map(|i| row[i] * k[i]).sum();
            let delta = (v[j] - kv) * beta;
            (0..GHD).for_each(|i| row[i] += k[i] * delta);
            out[j] = scale * (0..GHD).map(|i| row[i] * q[i]).sum::<f64>();
        }
        let y = rms64(&out, Some(&to64(&w.norm)), EPS as f64);
        for j in 0..GHD {
            res[hv * GHD + j] = y[j] * sigmoid64(z[hv * GHD + j] as f64);
        }
    }
    res
}

// --- QSA ---

fn inv_freq() -> Vec<f32> {
    qwen4_rope_inv_freq(64, THETA)
}

fn qsa_shape(cap: u32) -> QsaShape {
    QsaShape {
        n_heads: 16,
        n_kv: 2,
        rope_half: 32,
        kpool: 4,
        idx_heads: 4,
        top_blocks: 512,
        cap,
        eps: EPS,
    }
}

/// CPU q/k prep for one head: RMSNorm then partial NeoX RoPE (dims 0..64).
fn cpu_norm_rope(x: &[f32], w: &[f32], pos: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; x.len()];
    rms_norm(x, Some(w), EPS, &mut y);
    rope_neox_inplace(&mut y, pos, THETA, 64, None);
    y
}

/// CPU `QsaLayerCache::push` pooling for block b from 4 raw rows.
fn cpu_pool(rows: &[&[f32]], w: &[f32], block_pos: usize) -> Vec<f32> {
    let mut mean = vec![0.0f32; 128];
    for r in rows {
        for i in 0..128 {
            mean[i] += r[i];
        }
    }
    let inv = 1.0f32 / rows.len() as f32;
    mean.iter_mut().for_each(|v| *v *= inv);
    cpu_norm_rope(&mean, w, block_pos)
}

/// CPU attention (mirror of run_qsa step 5) for one token over `keys` positions, f32 and f64.
fn cpu_attn(q: &[f32], gate: &[f32], kc: &[f32], vc: &[f32], cap: usize, keys: &[usize]) -> (Vec<f32>, Vec<f64>) {
    let mut out = vec![0.0f32; 16 * 256];
    let mut out64 = vec![0.0f64; 16 * 256];
    for h in 0..16 {
        let g = h / 8;
        let qh = &q[h * 256..(h + 1) * 256];
        let mut sc: Vec<f32> = keys
            .iter()
            .map(|&p| {
                let kh = &kc[(g * cap + p) * 256..(g * cap + p + 1) * 256];
                let mut d = 0.0f32;
                for j in 0..256 {
                    d += qh[j] * kh[j];
                }
                d * (1.0 / 16.0)
            })
            .collect();
        softmax_inplace(&mut sc);
        let s64: Vec<f64> = keys
            .iter()
            .map(|&p| {
                let kh = &kc[(g * cap + p) * 256..(g * cap + p + 1) * 256];
                (0..256).map(|j| qh[j] as f64 * kh[j] as f64).sum::<f64>() / 16.0
            })
            .collect();
        let mx = s64.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = s64.iter().map(|s| (s - mx).exp()).collect();
        let sum: f64 = e.iter().sum();
        for (si, &p) in keys.iter().enumerate() {
            let vh = &vc[(g * cap + p) * 256..(g * cap + p + 1) * 256];
            for j in 0..256 {
                out[h * 256 + j] += sc[si] * vh[j];
                out64[h * 256 + j] += e[si] / sum * vh[j] as f64;
            }
        }
        for j in 0..256 {
            out[h * 256 + j] *= sigmoid(gate[h * 256 + j]);
            out64[h * 256 + j] *= sigmoid64(gate[h * 256 + j] as f64);
        }
    }
    (out, out64)
}

// ---------------------------------------------------------------------------
// Norms and hyper-connection pieces
// ---------------------------------------------------------------------------

#[test]
fn norm_rows_rms_grouped_and_l2() {
    let c = ctx();
    let mut rng = Lcg::new(1);
    let t = 3usize;
    let x = rng.gauss(t * HCD, 2.0);
    let w = rng.vec(HCD, 0.5, 1.5);
    let (xb, wb, ob) = (c.up(&x), c.up(&w), c.zeros(t * HCD * 4));
    c.run(|cmd| {
        c.ops.norm_rows(cmd, &xb, Some(&wb), &ob, Q4oNormParams {
            dim: D as u32,
            n_rows: (4 * t) as u32,
            x_stride: D as u32,
            out_stride: D as u32,
            w_rows: 4,
            mode: 0,
            eps: EPS,
            _pad: 0,
        })
    });
    let gpu: Vec<f32> = read(&ob, t * HCD);
    let mut cpu = vec![0.0f32; t * HCD];
    let mut c64 = vec![0.0f64; t * HCD];
    for r in 0..4 * t {
        let s = r % 4;
        rms_norm(&x[r * D..(r + 1) * D], Some(&w[s * D..(s + 1) * D]), EPS, &mut cpu[r * D..(r + 1) * D]);
        c64[r * D..(r + 1) * D].copy_from_slice(&rms64(&to64(&x[r * D..(r + 1) * D]), Some(&to64(&w[s * D..(s + 1) * D])), EPS as f64));
    }
    check_vs_f64("grouped rmsnorm", &gpu, &cpu, &c64, 1e-6);

    // L2 norm of 128-wide rows.
    let n = 10usize;
    let x = rng.gauss(n * 128, 1.0);
    let (xb, ob) = (c.up(&x), c.zeros(n * 128 * 4));
    c.run(|cmd| {
        c.ops.norm_rows(cmd, &xb, None, &ob, Q4oNormParams {
            dim: 128,
            n_rows: n as u32,
            x_stride: 128,
            out_stride: 128,
            w_rows: 0,
            mode: 1,
            eps: EPS,
            _pad: 0,
        })
    });
    let gpu: Vec<f32> = read(&ob, n * 128);
    let mut cpu = x.clone();
    let mut c64 = to64(&x);
    for r in 0..n {
        let v = &mut cpu[r * 128..(r + 1) * 128];
        let ss: f32 = v.iter().map(|x| x * x).sum();
        let inv = 1.0f32 / (ss + EPS).sqrt();
        v.iter_mut().for_each(|x| *x *= inv);
        let v = &mut c64[r * 128..(r + 1) * 128];
        let inv = 1.0 / (v.iter().map(|x| x * x).sum::<f64>() + EPS as f64).sqrt();
        v.iter_mut().for_each(|x| *x *= inv);
    }
    check_vs_f64("l2 norm", &gpu, &cpu, &c64, 1e-6);
}

#[test]
fn hc_scale_silu_collapse_combine() {
    let c = ctx();
    let mut rng = Lcg::new(2);
    let t = 5usize;
    // scale + silu
    let raw = rng.gauss(t * 260, 3.0);
    let (rb, lib, lob) = (c.up(&raw), c.zeros(t * 260 * 4), c.zeros(t * 256 * 4));
    c.run(|cmd| {
        c.ops.hc_scale_silu(cmd, &rb, &lib, Some(&lob), Q4oHcScaleSiluParams {
            n_tok: t as u32,
            n_cols: 260,
            n_lo: 256,
            in_stride: 260,
            li_stride: 260,
            lo_stride: 256,
            scale: 0.25,
            write_lo: 1,
        })
    });
    let li: Vec<f32> = read(&lib, t * 260);
    let lo: Vec<f32> = read(&lob, t * 256);
    let li_cpu: Vec<f32> = raw.iter().map(|v| 0.25f32 * v).collect();
    bits_eq("hc li", &li, &li_cpu);
    let lo_cpu: Vec<f32> = (0..t * 256).map(|i| silu(0.25f32 * raw[(i / 256) * 260 + i % 256])).collect();
    check_ulps("hc lo silu", &lo, &lo_cpu, 4.0, 0.0);

    // collapse
    let xn = rng.gauss(t * HCD, 1.0);
    let gate = rng.gauss(t * HCD, 2.0);
    let (xb, gb, cb) = (c.up(&xn), c.up(&gate), c.zeros(t * D * 4));
    c.run(|cmd| {
        c.ops.hc_collapse(cmd, &xb, &gb, &cb, Q4oHcCollapseParams {
            n_tok: t as u32,
            d: D as u32,
            n_streams: 4,
            xn_stride: HCD as u32,
            gate_stride: HCD as u32,
            cur_stride: D as u32,
            inv_hc: 0.25,
            _pad: 0,
        })
    });
    let cur: Vec<f32> = read(&cb, t * D);
    let mut cur_cpu = vec![0.0f32; t * D];
    for tt in 0..t {
        for j in 0..D {
            let mut sum = 0.0f32;
            for s in 0..4 {
                let idx = tt * HCD + s * D + j;
                sum += xn[idx] * sigmoid(gate[idx]);
            }
            cur_cpu[tt * D + j] = 0.25f32 * sum;
        }
    }
    check_ulps("hc collapse", &cur, &cur_cpu, 8.0, 1e-6);

    // combine
    let res = rng.gauss(t * HCD, 1.0);
    let y = rng.gauss(t * D, 1.0);
    let (resb, yb) = (c.up(&res), c.up(&y));
    c.run(|cmd| {
        c.ops.hc_combine(cmd, &resb, &yb, &lib, Q4oHcCombineParams {
            n_tok: t as u32,
            d: D as u32,
            n_streams: 4,
            res_stride: HCD as u32,
            y_stride: D as u32,
            li_stride: 260,
            inject_off: 256,
            _pad: 0,
        })
    });
    let res_gpu: Vec<f32> = read(&resb, t * HCD);
    let mut res_cpu = res.clone();
    for tt in 0..t {
        for s in 0..4 {
            let w = 2.0f32 * sigmoid(li_cpu[tt * 260 + 256 + s]);
            for j in 0..D {
                res_cpu[tt * HCD + s * D + j] += w * y[tt * D + j];
            }
        }
    }
    check_ulps("hc combine", &res_gpu, &res_cpu, 4.0, 1e-6);
}

// ---------------------------------------------------------------------------
// Embedding, MTP prep, router
// ---------------------------------------------------------------------------

/// Random Q4_0 rows (finite f16 scale), or real token_embd rows when the model is available.
fn q4_0_table(rng: &mut Lcg, n_rows: usize) -> (Vec<u8>, Vec<u32>) {
    let row_bytes = D / 32 * 18;
    if let Some(g) = model() {
        let info = g.require_tensor("token_embd.weight").unwrap();
        assert_eq!(info.ggml_type, GgmlType::Q4_0);
        let data = g.tensor_data(info);
        let n_vocab = (data.len() / row_bytes) as u32;
        let base = [0u32, 1, 2, 248044, 248045, 248046, 9707, 151643];
        let ids: Vec<u32> = (0..n_rows).map(|i| (base[i % 8] + (i / 8) as u32 * 997) % n_vocab).collect();
        let mut table = Vec::with_capacity(n_rows * row_bytes);
        for &id in &ids {
            table.extend_from_slice(&data[id as usize * row_bytes..(id as usize + 1) * row_bytes]);
        }
        return (table, ids);
    }
    let mut table = vec![0u8; n_rows * row_bytes];
    for blk in table.as_chunks_mut::<18>().0 {
        let d = f16::from_f32(rng.unif(-0.05, 0.05));
        blk[0..2].copy_from_slice(&d.to_le_bytes());
        for b in &mut blk[2..] {
            *b = rng.next_u32() as u8;
        }
    }
    (table, (0..n_rows as u32).collect())
}

#[test]
fn embed_q4_0_rows_bit_exact() {
    let c = ctx();
    let mut rng = Lcg::new(3);
    let vocab = 24usize;
    let (table, _) = q4_0_table(&mut rng, vocab);
    let toks: Vec<u32> = vec![5, 0, 23, 7, 7, 11];
    let t = toks.len();
    let (tb, ib, ob) = (c.up(&table), c.up(&toks), c.zeros(t * HCD * 4));
    c.run(|cmd| c.ops.embed(cmd, &tb, &ib, &ob, t as u32, D as u32, 4, vocab as u32));
    let gpu: Vec<f32> = read(&ob, t * HCD);
    let row_bytes = D / 32 * 18;
    for (tt, &tok) in toks.iter().enumerate() {
        let mut row = vec![0.0f32; D];
        dequantize_row(GgmlType::Q4_0, &table[tok as usize * row_bytes..(tok as usize + 1) * row_bytes], &mut row).unwrap();
        for s in 0..4 {
            bits_eq("embed", &gpu[tt * HCD + s * D..tt * HCD + (s + 1) * D], &row);
        }
    }
}

#[test]
fn mtp_prep_matches_cpu() {
    let c = ctx();
    let mut rng = Lcg::new(4);
    let vocab = 16usize;
    let (table, _) = q4_0_table(&mut rng, vocab);
    let (enorm, hnorm) = match model() {
        Some(g) if g.tensor("blk.40.nextn.enorm.weight").is_some() => {
            (tensor_f32(&g, "blk.40.nextn.enorm.weight"), tensor_f32(&g, "blk.40.nextn.hnorm.weight"))
        }
        _ => (rng.vec(D, 0.5, 1.5), rng.vec(HCD, 0.5, 1.5)),
    };
    let toks: Vec<u32> = vec![3, 9, 15];
    let t = toks.len();
    let h = rng.gauss(t * HCD, 4.0);
    let (tb, ib, eb, hnb, hb, ob) = (c.up(&table), c.up(&toks), c.up(&enorm), c.up(&hnorm), c.up(&h), c.zeros(t * 4 * 4096 * 4));
    c.run(|cmd| c.ops.mtp_prep(cmd, &tb, &ib, &eb, &hnb, &hb, &ob, t as u32, D as u32, 4, vocab as u32, EPS));
    let gpu: Vec<f32> = read(&ob, t * 4 * 4096);
    let row_bytes = D / 32 * 18;
    let (mut cpu, mut c64) = (vec![0.0f32; t * 4 * 4096], vec![0.0f64; t * 4 * 4096]);
    for (tt, &tok) in toks.iter().enumerate() {
        let mut emb = vec![0.0f32; D];
        dequantize_row(GgmlType::Q4_0, &table[tok as usize * row_bytes..(tok as usize + 1) * row_bytes], &mut emb).unwrap();
        let mut en = vec![0.0f32; D];
        rms_norm(&emb, Some(&enorm), EPS, &mut en);
        let en64 = rms64(&to64(&emb), Some(&to64(&enorm)), EPS as f64);
        for s in 0..4 {
            let base = (tt * 4 + s) * 4096;
            cpu[base..base + D].copy_from_slice(&en);
            c64[base..base + D].copy_from_slice(&en64);
            let hs = &h[tt * HCD + s * D..tt * HCD + (s + 1) * D];
            rms_norm(hs, Some(&hnorm[s * D..(s + 1) * D]), EPS, &mut cpu[base + D..base + 2 * D]);
            c64[base + D..base + 2 * D].copy_from_slice(&rms64(&to64(hs), Some(&to64(&hnorm[s * D..(s + 1) * D])), EPS as f64));
        }
    }
    check_vs_f64("mtp prep", &gpu, &cpu, &c64, 1e-6);
}

fn cpu_router(logits: &[f32], k: usize) -> (Vec<u32>, Vec<f32>) {
    let mut p = logits.to_vec();
    softmax_inplace(&mut p);
    let mut ranked: Vec<(usize, f32)> = p.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let sum: f32 = ranked[..k].iter().map(|&(_, p)| p).sum();
    let denom = sum.max(6.103_515_6e-5);
    (ranked[..k].iter().map(|&(i, _)| i as u32).collect(), ranked[..k].iter().map(|&(_, p)| p / denom).collect())
}

#[test]
fn router_softmax_topk() {
    let c = ctx();
    let mut rng = Lcg::new(5);
    let t = 6usize;
    let mut logits = rng.gauss(t * 256, 2.0);
    // Token 4: exact ties (ids 10, 20, 30 share the top logit); token 5: all equal.
    for &e in &[10usize, 20, 30] {
        logits[4 * 256 + e] = 9.0;
    }
    for e in 0..256 {
        logits[5 * 256 + e] = 0.5;
    }
    let (lb, ib, wb) = (c.up(&logits), c.zeros(t * 8 * 4), c.zeros(t * 8 * 4));
    c.run(|cmd| {
        c.ops.router_topk(cmd, &lb, &ib, &wb, Q4oRouterParams {
            n_tok: t as u32,
            n_exp: 256,
            top_k: 8,
            logit_stride: 256,
            out_stride: 8,
            renorm_eps: 6.103_515_6e-5,
            _pad: [0; 2],
        })
    });
    let ids: Vec<u32> = read(&ib, t * 8);
    let ws: Vec<f32> = read(&wb, t * 8);
    for tt in 0..t {
        let (cid, cw) = cpu_router(&logits[tt * 256..(tt + 1) * 256], 8);
        assert_eq!(&ids[tt * 8..(tt + 1) * 8], &cid[..], "router ids token {tt}");
        check_ulps("router weights", &ws[tt * 8..(tt + 1) * 8], &cw, 16.0, 0.0);
    }
}

// ---------------------------------------------------------------------------
// PLE fusion
// ---------------------------------------------------------------------------

struct PleBufs {
    key: BufferView,
    val: BufferView,
    res: BufferView,
    nk: BufferView,
    nq: BufferView,
    nc: BufferView,
    conv: BufferView,
    normed: BufferView,
}

fn ple_call(c: &Ctx, b: &PleBufs, cin: &BufferView, cout: &BufferView, t: usize, replay: bool) {
    c.run(|cmd| {
        c.ops.ple_fusion(cmd, &PleFusionBufs {
            ple_key: &b.key,
            ple_val: &b.val,
            res_hc: &b.res,
            norm_key: &b.nk,
            norm_query: &b.nq,
            norm_conv: &b.nc,
            conv1d_bf16: &b.conv,
            conv_in: cin,
            conv_out: cout,
            normed_save: &b.normed,
        }, t as u32, EPS, replay)
    });
}

#[test]
fn ple_fusion_matches_cpu_and_is_token_invariant() {
    let c = ctx();
    let mut rng = Lcg::new(6);
    let w = ple_weights(&mut rng);
    let t = 5usize;
    let key = rng.gauss(t * HCD, 1.0);
    let val = rng.gauss(t * D, 0.5);
    let res0 = rng.gauss(t * HCD, 1.0);
    let state0 = rng.gauss(9 * HCD, 0.5);

    // CPU reference, token by token.
    let mut res_cpu = res0.clone();
    let mut st_cpu = state0.clone();
    let mut res64 = to64(&res0);
    let mut st64 = to64(&state0);
    let mut normed_cpu = Vec::new();
    for tt in 0..t {
        normed_cpu.push(cpu_ple_step(&key[tt * HCD..(tt + 1) * HCD], &val[tt * D..(tt + 1) * D], &mut res_cpu[tt * HCD..(tt + 1) * HCD], &w, &mut st_cpu));
        cpu_ple_step64(&to64(&key[tt * HCD..(tt + 1) * HCD]), &to64(&val[tt * D..(tt + 1) * D]), &mut res64[tt * HCD..(tt + 1) * HCD], &w, &mut st64);
    }

    let mk = |res: &[f32]| PleBufs {
        key: c.up(&key),
        val: c.up(&val),
        res: c.up(res),
        nk: c.up(&w.nk),
        nq: c.up(&w.nq),
        nc: c.up(&w.nc),
        conv: c.up(&w.conv_bf16),
        normed: c.zeros(t * HCD * 4),
    };
    // T = 5 in one call.
    let b = mk(&res0);
    let (sa, sb) = (c.up(&state0), c.zeros(9 * HCD * 4));
    ple_call(&c, &b, &sa, &sb, t, false);
    let res_n: Vec<f32> = read(&b.res, t * HCD);
    let st_n: Vec<f32> = read(&sb, 9 * HCD);
    check_vs_f64("ple res_hc", &res_n, &res_cpu, &res64, 1e-6);
    check_vs_f64("ple conv state", &st_n, &st_cpu, &st64, 1e-6);

    // T = 1 five times with A/B states: bitwise equal to the T = 5 call.
    let mut st = state0.clone();
    for tt in 0..t {
        let b1 = PleBufs {
            key: c.up(&key[tt * HCD..(tt + 1) * HCD]),
            val: c.up(&val[tt * D..(tt + 1) * D]),
            res: c.up(&res0[tt * HCD..(tt + 1) * HCD]),
            nk: c.up(&w.nk),
            nq: c.up(&w.nq),
            nc: c.up(&w.nc),
            conv: c.up(&w.conv_bf16),
            normed: c.zeros(HCD * 4),
        };
        let (sa, sb) = (c.up(&st), c.zeros(9 * HCD * 4));
        ple_call(&c, &b1, &sa, &sb, 1, false);
        bits_eq("ple T=1 vs T=5 res", &read::<f32>(&b1.res, HCD), &res_n[tt * HCD..(tt + 1) * HCD]);
        st = read(&sb, 9 * HCD);
        if tt == 1 {
            // Replay of the first 2 saved normed rows from state0 gives the state after 2 steps.
            let (ra, rb) = (c.up(&state0), c.zeros(9 * HCD * 4));
            ple_call(&c, &b, &ra, &rb, 2, true);
            bits_eq("ple replay(2) state", &read::<f32>(&rb, 9 * HCD), &st);
        }
    }
    bits_eq("ple T=1 x5 state", &st, &st_n);
    let normed_gpu: Vec<f32> = read(&b.normed, t * HCD);
    let normed_cpu: Vec<f32> = normed_cpu.concat();
    let err = rel_err(&normed_gpu, &to64(&normed_cpu));
    println!("ple normed vs cpu f32: {err:.3e}");
    assert!(err < 1e-5);
}

// ---------------------------------------------------------------------------
// Gated DeltaNet
// ---------------------------------------------------------------------------

struct GdnFixture {
    w: GdnW,
    wb: [BufferView; 4],
}

impl GdnFixture {
    fn new(c: &Ctx, rng: &mut Lcg) -> Self {
        let w = gdn_weights(rng);
        let wb = [c.up(&w.conv), c.up(&w.dt_bias), c.up(&w.ssm_a), c.up(&w.norm)];
        Self { w, wb }
    }

    /// One `gdn` call; returns (out, conv_state, ssm_state).
    #[allow(clippy::too_many_arguments)]
    fn call(&self, c: &Ctx, qkvz: &[f32], ba: &[f32], conv: &[f32], ssm: &[f32], t: usize, replay: bool) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let (qb, bb) = (c.up(&qkvz[..t * QKVZ]), c.up(&ba[..t * 64]));
        let (ci, co) = (c.up(conv), c.zeros(3 * CONV_CH * 4));
        let (si, so) = (c.up(ssm), c.zeros(SSM_LEN * 4));
        let out = c.zeros(t * VDIM * 4);
        c.run(|cmd| {
            c.ops.gdn(cmd, &GdnBufs {
                qkvz: &qb,
                ba: &bb,
                conv_w: &self.wb[0],
                dt_bias: &self.wb[1],
                ssm_a: &self.wb[2],
                ssm_norm: &self.wb[3],
                conv_in: &ci,
                conv_out: &co,
                ssm_in: &si,
                ssm_out: &so,
                gdn_out: &out,
            }, t as u32, HK as u32, HV as u32, EPS, replay)
        });
        (read(&out, t * VDIM), read(&co, 3 * CONV_CH), read(&so, SSM_LEN))
    }
}

fn gdn_inputs(rng: &mut Lcg, t: usize) -> (Vec<f32>, Vec<f32>) {
    let qkvz = rng.gauss(t * QKVZ, 1.0);
    let mut ba = Vec::with_capacity(t * 64);
    for _ in 0..t {
        ba.extend(rng.vec(32, -3.0, 3.0));
        ba.extend(rng.vec(32, -4.0, 2.0));
    }
    (qkvz, ba)
}

#[test]
fn gdn_matches_cpu_reference() {
    let c = ctx();
    let mut rng = Lcg::new(7);
    let fx = GdnFixture::new(&c, &mut rng);
    for &t in &[1usize, 2, 5, 16, 37] {
        let (qkvz, ba) = gdn_inputs(&mut rng, t);
        let conv0 = rng.gauss(3 * CONV_CH, 1.0);
        let ssm0 = rng.gauss(SSM_LEN, 0.05);
        let (out, conv, ssm) = fx.call(&c, &qkvz, &ba, &conv0, &ssm0, t, false);

        let (mut cc, mut cs) = (conv0.clone(), ssm0.clone());
        let (mut cc64, mut cs64) = (to64(&conv0), to64(&ssm0));
        let (mut cout, mut cout64) = (Vec::new(), Vec::new());
        for tt in 0..t {
            let q = &qkvz[tt * QKVZ..(tt + 1) * QKVZ];
            let b = &ba[tt * 64..(tt + 1) * 64];
            cout.extend(cpu_gdn_step(q, b, &fx.w, &mut cc, &mut cs));
            cout64.extend(cpu_gdn_step64(q, b, &fx.w, &mut cc64, &mut cs64));
        }
        check_vs_f64(&format!("gdn out T={t}"), &out, &cout, &cout64, 2e-6);
        check_vs_f64(&format!("gdn ssm T={t}"), &ssm, &cs, &cs64, 2e-6);
        bits_eq(&format!("gdn conv state T={t}"), &conv, &cc);
    }
}

#[test]
fn gdn_chunk_matches_seq_and_cpu() {
    let c = ctx();
    let mut rng = Lcg::new(71);
    let fx = GdnFixture::new(&c, &mut rng);
    for &(t, cap_chunks, replay) in &[(64usize, 4usize, false), (65, 4, false), (128, 4, false), (256, 8, false), (512, 8, false), (130, 1, false), (128, 2, true)] {
        let (qkvz, ba) = gdn_inputs(&mut rng, t);
        let conv0 = rng.gauss(3 * CONV_CH, 1.0);
        let ssm0 = rng.gauss(SSM_LEN, 0.05);

        let (qb, bb) = (c.up(&qkvz), c.up(&ba));
        let (ci, co) = (c.up(&conv0), c.zeros(3 * CONV_CH * 4));
        let (si, so) = (c.up(&ssm0), c.zeros(SSM_LEN * 4));
        let out_b = c.zeros(t * VDIM * 4);
        // Allocate enough ys for cap_chunks + spare temp state if cap_chunks forces sub-slicing.
        let ys_floats = cap_chunks * HV * (16384 + 2 * 64 * 128 + 64) + SSM_LEN + 3 * CONV_CH;
        let moe_floats = cap_chunks * 2 * HK * 64 * 128;
        let ys = c.zeros(ys_floats * 4);
        let moe_inter = c.zeros(moe_floats * 4);
        c.run(|cmd| {
            c.ops.gdn_chunk(
                cmd,
                &GdnBufs {
                    qkvz: &qb,
                    ba: &bb,
                    conv_w: &fx.wb[0],
                    dt_bias: &fx.wb[1],
                    ssm_a: &fx.wb[2],
                    ssm_norm: &fx.wb[3],
                    conv_in: &ci,
                    conv_out: &co,
                    ssm_in: &si,
                    ssm_out: &so,
                    gdn_out: &out_b,
                },
                &GdnChunkScratch { ys: &ys, moe_inter: &moe_inter },
                t as u32,
                HK as u32,
                HV as u32,
                EPS,
                replay,
            ).map(|_| ())
        });
        let out: Vec<f32> = read(&out_b, t * VDIM);
        let conv: Vec<f32> = read(&co, 3 * CONV_CH);
        let ssm: Vec<f32> = read(&so, SSM_LEN);

        let (seq_out, seq_conv, seq_ssm) = fx.call(&c, &qkvz, &ba, &conv0, &ssm0, t, replay);
        let (mut cc64, mut cs64) = (to64(&conv0), to64(&ssm0));
        let mut cout64 = Vec::new();
        for tt in 0..t {
            let q = &qkvz[tt * QKVZ..(tt + 1) * QKVZ];
            let b = &ba[tt * 64..(tt + 1) * 64];
            cout64.extend(cpu_gdn_step64(q, b, &fx.w, &mut cc64, &mut cs64));
        }
        let cssm32: Vec<f32> = cs64.iter().map(|&v| v as f32).collect();
        check_vs_f64(&format!("gdn_chunk ssm T={t} mc={cap_chunks} r={replay}"), &ssm, &seq_ssm, &cs64, 5e-5);
        check_vs_f64(&format!("gdn_chunk seq_ssm ref T={t}"), &seq_ssm, &cssm32, &cs64, 5e-5);
        bits_eq(&format!("gdn_chunk conv T={t} mc={cap_chunks} r={replay}"), &conv, &seq_conv);
        if !replay {
            check_vs_f64(&format!("gdn_chunk out T={t} mc={cap_chunks}"), &out, &seq_out, &cout64, 5e-5);
        }
    }
}

#[test]
fn gdn_token_invariance_and_verify_replay() {
    let c = ctx();
    let mut rng = Lcg::new(8);
    let fx = GdnFixture::new(&c, &mut rng);
    let n = 16usize;
    let (qkvz, ba) = gdn_inputs(&mut rng, n);
    let conv0 = rng.gauss(3 * CONV_CH, 1.0);
    let ssm0 = rng.gauss(SSM_LEN, 0.05);

    // Decode: one token per call, A/B states.
    let (mut conv, mut ssm) = (conv0.clone(), ssm0.clone());
    let mut outs = Vec::new();
    let mut states = Vec::new();
    for t in 0..n {
        let (o, cv, s) = fx.call(&c, &qkvz[t * QKVZ..], &ba[t * 64..], &conv, &ssm, 1, false);
        outs.push(o);
        conv = cv;
        ssm = s;
        states.push((conv.clone(), ssm.clone()));
    }

    // (a) T-token calls equal the 1-token calls bit for bit.
    for &t in &[2usize, 5, 16] {
        let (o, cv, s) = fx.call(&c, &qkvz, &ba, &conv0, &ssm0, t, false);
        for tt in 0..t {
            bits_eq(&format!("gdn T={t} token {tt}"), &o[tt * VDIM..(tt + 1) * VDIM], &outs[tt]);
        }
        bits_eq(&format!("gdn T={t} conv"), &cv, &states[t - 1].0);
        bits_eq(&format!("gdn T={t} ssm"), &s, &states[t - 1].1);
    }

    // (b) verify 4, commit(n_keep = 2) by replay, then decode t2, t3: same states and outputs.
    let (_vo, _vc, _vs) = fx.call(&c, &qkvz, &ba, &conv0, &ssm0, 4, false);
    let (ro, rc, rs) = fx.call(&c, &qkvz, &ba, &conv0, &ssm0, 2, true);
    assert!(ro.iter().all(|&v| v == 0.0), "replay must not write gdn_out");
    bits_eq("gdn replay(2) conv", &rc, &states[1].0);
    bits_eq("gdn replay(2) ssm", &rs, &states[1].1);
    let (o2, c2, s2) = fx.call(&c, &qkvz[2 * QKVZ..], &ba[2 * 64..], &rc, &rs, 1, false);
    let (o3, c3, s3) = fx.call(&c, &qkvz[3 * QKVZ..], &ba[3 * 64..], &c2, &s2, 1, false);
    bits_eq("gdn after replay t2", &o2, &outs[2]);
    bits_eq("gdn after replay t3", &o3, &outs[3]);
    bits_eq("gdn after replay conv", &c3, &states[3].0);
    bits_eq("gdn after replay ssm", &s3, &states[3].1);
}

// ---------------------------------------------------------------------------
// QSA prep, attention, indexer
// ---------------------------------------------------------------------------

struct QsaNorms {
    q: Vec<f32>,
    k: Vec<f32>,
    idx_k: Vec<f32>,
    idx_q: Vec<f32>,
}

fn qsa_norms(rng: &mut Lcg) -> QsaNorms {
    if let Some(g) = model() {
        return QsaNorms {
            q: tensor_f32(&g, "blk.3.attn_q_norm.weight"),
            k: tensor_f32(&g, "blk.3.attn_k_norm.weight"),
            idx_k: tensor_f32(&g, "blk.3.indexer.k_norm.weight"),
            idx_q: tensor_f32(&g, "blk.3.indexer.q_norm.weight"),
        };
    }
    QsaNorms {
        q: rng.vec(256, 0.5, 1.5),
        k: rng.vec(256, 0.5, 1.5),
        idx_k: rng.vec(128, 0.5, 1.5),
        idx_q: rng.vec(128, 0.5, 1.5),
    }
}

struct QsaState {
    kc: BufferView,
    vc: BufferView,
    k_raw: BufferView,
    k_pool: BufferView,
}

impl QsaState {
    fn new(c: &Ctx, cap: usize) -> Self {
        Self {
            kc: c.zeros(2 * cap * 256 * 2),
            vc: c.zeros(2 * cap * 256 * 2),
            k_raw: c.zeros(cap * 128 * 4),
            k_pool: c.zeros(cap / 4 * 128 * 4),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn qsa_prep_call(c: &Ctx, st: &QsaState, nb: &[BufferView; 4], invf: &BufferView, qg: &[f32], k: &[f32], v: &[f32], ik: &[f32], start: usize, t: usize, cap: usize) -> Vec<f32> {
    let (qgb, kb, vb, ikb) = (c.up(qg), c.up(k), c.up(v), c.up(ik));
    let qout = c.zeros(t * 16 * 256 * 4);
    c.run(|cmd| {
        c.ops.qsa_prep(cmd, &QsaPrepBufs {
            qsa_qg: &qgb,
            qsa_k: &kb,
            qsa_v: &vb,
            idx_k: &ikb,
            q_norm: &nb[0],
            k_norm: &nb[1],
            idx_k_norm: &nb[2],
            inv_freq: invf,
            k_cache: &st.kc,
            v_cache: &st.vc,
            k_raw: &st.k_raw,
            k_pool: &st.k_pool,
            qsa_q: &qout,
        }, &qsa_shape(cap as u32), start as u32, t as u32, true)
    });
    read(&qout, t * 16 * 256)
}

#[test]
fn qsa_prep_matches_cpu_and_is_token_invariant() {
    let c = ctx();
    let mut rng = Lcg::new(9);
    let nw = qsa_norms(&mut rng);
    let nb = [c.up(&nw.q), c.up(&nw.k), c.up(&nw.idx_k), c.up(&nw.idx_q)];
    let invf = c.up(&inv_freq());
    let cap = 64usize;
    let n = 23usize; // positions 0..23, blocks 0..5 complete
    let qg = rng.gauss(n * 8192, 1.5);
    let k = rng.gauss(n * 512, 1.5);
    let v = rng.gauss(n * 512, 1.5);
    let ik = rng.gauss(n * 128, 1.0);

    // Windows: 1 + 2 + 5 + 7 + 8 tokens.
    let st = QsaState::new(&c, cap);
    let mut q_all = Vec::new();
    let mut start = 0usize;
    for &t in &[1usize, 2, 5, 7, 8] {
        q_all.extend(qsa_prep_call(&c, &st, &nb, &invf, &qg[start * 8192..(start + t) * 8192], &k[start * 512..(start + t) * 512], &v[start * 512..(start + t) * 512], &ik[start * 128..(start + t) * 128], start, t, cap));
        start += t;
    }
    // Same positions one token at a time.
    let st1 = QsaState::new(&c, cap);
    let mut q_one = Vec::new();
    for p in 0..n {
        q_one.extend(qsa_prep_call(&c, &st1, &nb, &invf, &qg[p * 8192..(p + 1) * 8192], &k[p * 512..(p + 1) * 512], &v[p * 512..(p + 1) * 512], &ik[p * 128..(p + 1) * 128], p, 1, cap));
    }
    bits_eq("qsa_q windows vs single", &q_all, &q_one);
    let kc: Vec<u16> = read(&st.kc, 2 * cap * 256);
    let kc1: Vec<u16> = read(&st1.kc, 2 * cap * 256);
    assert_eq!(kc, kc1, "k cache windows vs single");
    let kp: Vec<f32> = read(&st.k_pool, cap / 4 * 128);
    bits_eq("k_pool windows vs single", &kp, &read::<f32>(&st1.k_pool, cap / 4 * 128));

    // `k_raw` as a ring of 12 rows (the widest window is 8, plus a block): positions wrap
    // around it twice, and the pooled keys must not change.
    let ring = QsaState { k_raw: c.zeros(12 * 128 * 4), ..QsaState::new(&c, cap) };
    let mut start = 0usize;
    for &t in &[1usize, 2, 5, 7, 8] {
        qsa_prep_call(&c, &ring, &nb, &invf, &qg[start * 8192..(start + t) * 8192], &k[start * 512..(start + t) * 512], &v[start * 512..(start + t) * 512], &ik[start * 128..(start + t) * 128], start, t, cap);
        start += t;
    }
    bits_eq("k_pool with a k_raw ring", &kp, &read::<f32>(&ring.k_pool, cap / 4 * 128));

    // Against the CPU.
    let vc: Vec<u16> = read(&st.vc, 2 * cap * 256);
    let kr: Vec<f32> = read(&st.k_raw, cap * 128);
    let mut q_cpu = Vec::new();
    for p in 0..n {
        for h in 0..16 {
            q_cpu.extend(cpu_norm_rope(&qg[p * 8192 + h * 512..p * 8192 + h * 512 + 256], &nw.q, p));
        }
        for g in 0..2 {
            let kk = cpu_norm_rope(&k[p * 512 + g * 256..p * 512 + (g + 1) * 256], &nw.k, p);
            let gpu_k: Vec<f32> = kc[(g * cap + p) * 256..(g * cap + p + 1) * 256].iter().map(|&b| f16::from_bits(b).to_f32()).collect();
            let cpu_k: Vec<f32> = kk.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
            // One f16 ulp: the f32 value can differ by an ulp next to a rounding boundary.
            check_ulps("k cache f16", &gpu_k, &cpu_k, 8400.0, 1e-7);
            let gpu_v: Vec<u16> = vc[(g * cap + p) * 256..(g * cap + p + 1) * 256].to_vec();
            let cpu_v: Vec<u16> = v[p * 512 + g * 256..p * 512 + (g + 1) * 256].iter().map(|&x| f16::from_f32(x).to_bits()).collect();
            assert_eq!(gpu_v, cpu_v, "v cache f16 (round to nearest even)");
        }
    }
    check_ulps("qsa_q", &q_all, &q_cpu, 16.0, 2e-6);
    bits_eq("k_raw", &kr[..n * 128], &ik);
    for b in 0..n / 4 {
        let rows: Vec<&[f32]> = (0..4).map(|m| &ik[(4 * b + m) * 128..(4 * b + m + 1) * 128]).collect();
        let cpu = cpu_pool(&rows, &nw.idx_k, 4 * b);
        check_ulps(&format!("k_pool block {b}"), &kp[b * 128..(b + 1) * 128], &cpu, 16.0, 2e-6);
    }
}

/// Fills a K/V cache with random f16 rows and returns the f32 copies.
fn random_kv(c: &Ctx, rng: &mut Lcg, cap: usize, n: usize) -> (QsaState, Vec<f32>, Vec<f32>) {
    let st = QsaState::new(c, cap);
    let mut kc = vec![0.0f32; 2 * cap * 256];
    let mut vc = vec![0.0f32; 2 * cap * 256];
    let mut kh = vec![0u16; 2 * cap * 256];
    let mut vh = vec![0u16; 2 * cap * 256];
    for g in 0..2 {
        for p in 0..n {
            for j in 0..256 {
                let i = (g * cap + p) * 256 + j;
                let kv = f16::from_f32(rng.unif(-2.5, 2.5));
                let vv = f16::from_f32(rng.unif(-2.0, 2.0));
                kh[i] = kv.to_bits();
                vh[i] = vv.to_bits();
                kc[i] = kv.to_f32();
                vc[i] = vv.to_f32();
            }
        }
    }
    write(&st.kc, &kh);
    write(&st.vc, &vh);
    (st, kc, vc)
}

#[allow(clippy::too_many_arguments)]
fn attn_call(c: &Ctx, st: &QsaState, q: &[f32], qg: &[f32], sel: &[u32], start: usize, t: usize, cap: usize, use_sel: bool, split: u32) -> Vec<f32> {
    let shape = qsa_shape(cap as u32);
    let max_splits = q4o_attn_max_splits(start as u32, t as u32, split) as usize;
    let (qb, qgb, sb) = (c.up(q), c.up(qg), c.up(sel));
    let part = c.zeros(q4o_attn_partial_floats(t, max_splits, 16) * 4);
    let out = c.zeros(t * 4096 * 4);
    c.run(|cmd| {
        c.ops.qsa_attn(cmd, &QsaAttnBufs {
            qsa_q: &qb,
            qsa_qg: &qgb,
            k_cache: &st.kc,
            v_cache: &st.vc,
            sel: &sb,
            part: &part,
            attn_out: &out,
        }, &shape, start as u32, t as u32, use_sel, split)
    });
    read(&out, t * 4096)
}

#[allow(clippy::too_many_arguments)]
fn attn_prefill_call(c: &Ctx, st: &QsaState, q: &[f32], qg: &[f32], sel: &[u32], start: usize, t: usize, cap: usize, use_sel: bool) -> Vec<f32> {
    let shape = qsa_shape(cap as u32);
    let (qb, qgb, sb) = (c.up(q), c.up(qg), c.up(sel));
    let part = c.zeros(16);
    let out = c.zeros(t * 4096 * 4);
    c.run(|cmd| {
        c.ops.qsa_attn_prefill(cmd, &QsaAttnBufs {
            qsa_q: &qb,
            qsa_qg: &qgb,
            k_cache: &st.kc,
            v_cache: &st.vc,
            sel: &sb,
            part: &part,
            attn_out: &out,
        }, &shape, start as u32, t as u32, use_sel)
    });
    read(&out, t * 4096)
}

fn gate_of(qg: &[f32], t: usize) -> Vec<f32> {
    let mut g = Vec::with_capacity(4096);
    for h in 0..16 {
        g.extend_from_slice(&qg[t * 8192 + h * 512 + 256..t * 8192 + h * 512 + 512]);
    }
    g
}

#[test]
fn qsa_attn_prefill_mma_matches_cpu() {
    let c = ctx();
    let mut rng = Lcg::new(141);
    let cap = 2304usize;
    let (st, kc, vc) = random_kv(&c, &mut rng, cap, cap);
    let shape = qsa_shape(cap as u32);
    let stride = shape.sel_stride();
    let mut ops_scalar = Qwen4OpsKernels::new(c.ops.cache().clone());
    ops_scalar.attn_pf_mma = false;
    let mut ops_mma = Qwen4OpsKernels::new(c.ops.cache().clone());
    ops_mma.attn_pf_mma = true;

    for &(start, t, use_sel) in &[(0usize, 4usize, false), (37, 13, false), (0, 40, false), (64, 128, false), (128, 512, false), (2040, 23, true)] {
        let q = rng.gauss(t * 4096, 0.6);
        let qg = rng.gauss(t * 8192, 2.0);
        let mut sel = vec![0u32; t * stride];
        let mut key_sets = Vec::new();
        for tt in 0..t {
            let l = start + tt + 1;
            if !use_sel || l < shape.sparse_min_len() as usize {
                key_sets.push((0..l).collect::<Vec<usize>>());
                continue;
            }
            let nb = l / 4;
            let mut blocks: Vec<u32> = (0..nb as u32).collect();
            for i in (1..blocks.len()).rev() {
                let j = rng.next_u32() as usize % (i + 1);
                blocks.swap(i, j);
            }
            blocks.truncate(512);
            blocks.sort_unstable();
            let row = &mut sel[tt * stride..(tt + 1) * stride];
            row[0] = 512;
            row[1] = (nb * 4) as u32;
            row[2] = (l - nb * 4) as u32;
            row[4..4 + 512].copy_from_slice(&blocks);
            let mut keys: Vec<usize> = blocks.iter().flat_map(|&b| (0..4).map(move |m| b as usize * 4 + m)).collect();
            keys.extend(nb * 4..l);
            key_sets.push(keys);
        }
        let (qb, qgb, sb) = (c.up(&q), c.up(&qg), c.up(&sel));
        let part = c.zeros(16);
        let out_m = c.zeros(t * 4096 * 4);
        let out_s = c.zeros(t * 4096 * 4);
        c.run(|cmd| {
            ops_mma.qsa_attn_prefill(cmd, &QsaAttnBufs {
                qsa_q: &qb, qsa_qg: &qgb, k_cache: &st.kc, v_cache: &st.vc, sel: &sb, part: &part, attn_out: &out_m,
            }, &shape, start as u32, t as u32, use_sel)
        });
        c.run(|cmd| {
            ops_scalar.qsa_attn_prefill(cmd, &QsaAttnBufs {
                qsa_q: &qb, qsa_qg: &qgb, k_cache: &st.kc, v_cache: &st.vc, sel: &sb, part: &part, attn_out: &out_s,
            }, &shape, start as u32, t as u32, use_sel)
        });
        let gm: Vec<f32> = read(&out_m, t * 4096);
        let gs: Vec<f32> = read(&out_s, t * 4096);
        for tt in [0usize, t / 2, t - 1] {
            let (cpu, c64) = cpu_attn(&q[tt * 4096..(tt + 1) * 4096], &gate_of(&qg, tt), &kc, &vc, cap, &key_sets[tt]);
            check_vs_f64(&format!("prefill_mma T={t} L={}", start + tt + 1), &gm[tt * 4096..(tt + 1) * 4096], &cpu, &c64, 2e-6);
            check_vs_f64(&format!("prefill_scalar T={t} L={}", start + tt + 1), &gs[tt * 4096..(tt + 1) * 4096], &cpu, &c64, 2e-6);
        }
    }
}

#[test]
fn qsa_attn_prefill_dense_and_mixed() {
    let c = ctx();
    let mut rng = Lcg::new(14);
    let cap = 2304usize;
    let (st, kc, vc) = random_kv(&c, &mut rng, cap, cap);
    let shape = qsa_shape(cap as u32);
    let stride = shape.sel_stride();
    // Dense windows (odd sizes exercise partial 4-token tiles), then a window crossing L = 2052
    // where the later tokens use a selection.
    for &(start, t, use_sel) in &[(0usize, 70usize, false), (37, 13, false), (2040, 23, true)] {
        let q = rng.gauss(t * 4096, 0.6);
        let qg = rng.gauss(t * 8192, 2.0);
        let mut sel = vec![0u32; t * stride];
        let mut key_sets = Vec::new();
        for tt in 0..t {
            let l = start + tt + 1;
            if !use_sel || l < shape.sparse_min_len() as usize {
                key_sets.push((0..l).collect::<Vec<usize>>());
                continue;
            }
            let nb = l / 4;
            let mut blocks: Vec<u32> = (0..nb as u32).collect();
            for i in (1..blocks.len()).rev() {
                let j = rng.next_u32() as usize % (i + 1);
                blocks.swap(i, j);
            }
            blocks.truncate(512);
            blocks.sort_unstable();
            let row = &mut sel[tt * stride..(tt + 1) * stride];
            row[0] = 512;
            row[1] = (nb * 4) as u32;
            row[2] = (l - nb * 4) as u32;
            row[4..4 + 512].copy_from_slice(&blocks);
            let mut keys: Vec<usize> = blocks.iter().flat_map(|&b| (0..4).map(move |m| b as usize * 4 + m)).collect();
            keys.extend(nb * 4..l);
            key_sets.push(keys);
        }
        let out = attn_prefill_call(&c, &st, &q, &qg, &sel, start, t, cap, use_sel);
        for tt in 0..t {
            let (cpu, c64) = cpu_attn(&q[tt * 4096..(tt + 1) * 4096], &gate_of(&qg, tt), &kc, &vc, cap, &key_sets[tt]);
            check_vs_f64(&format!("prefill attn L={}", start + tt + 1), &out[tt * 4096..(tt + 1) * 4096], &cpu, &c64, 2e-6);
        }
    }
}

#[test]
fn qsa_attn_dense_matches_cpu_and_is_token_invariant() {
    let c = ctx();
    let mut rng = Lcg::new(10);
    let cap = 1024usize;
    let (st, kc, vc) = random_kv(&c, &mut rng, cap, cap);
    let sel = vec![0u32; 16];
    for &(start, t) in &[(0usize, 1usize), (36, 1), (127, 1), (128, 1), (300, 5), (690, 16)] {
        let q = rng.gauss(t * 4096, 0.6);
        let qg = rng.gauss(t * 8192, 2.0);
        let out = attn_call(&c, &st, &q, &qg, &sel, start, t, cap, false, Q4O_ATTN_SPLIT_KEYS);
        let prefill = attn_call(&c, &st, &q, &qg, &sel, start, t, cap, false, Q4O_ATTN_SPLIT_ALL);
        for tt in 0..t {
            let keys: Vec<usize> = (0..=start + tt).collect();
            let (cpu, c64) = cpu_attn(&q[tt * 4096..(tt + 1) * 4096], &gate_of(&qg, tt), &kc, &vc, cap, &keys);
            let o = &out[tt * 4096..(tt + 1) * 4096];
            check_vs_f64(&format!("attn L={}", start + tt + 1), o, &cpu, &c64, 2e-6);
            check_vs_f64(&format!("attn prefill form L={}", start + tt + 1), &prefill[tt * 4096..(tt + 1) * 4096], &cpu, &c64, 2e-6);
            if t > 1 {
                let one = attn_call(&c, &st, &q[tt * 4096..(tt + 1) * 4096], &qg[tt * 8192..(tt + 1) * 8192], &sel, start + tt, 1, cap, false, Q4O_ATTN_SPLIT_KEYS);
                bits_eq("attn window vs single", o, &one);
            }
        }
    }
}

/// The decode attention with 4 or 8 keys per load step has the bits of the 1-key form, dense and
/// sparse, for key counts that are and are not multiples of the step.
#[test]
fn qsa_attn_unroll_same_bits() {
    let mut c = ctx();
    let mut rng = Lcg::new(12);
    let cap = 2304usize;
    let (st, _, _) = random_kv(&c, &mut rng, cap, cap);
    let shape = qsa_shape(cap as u32);
    let stride = shape.sel_stride();
    let dense = vec![0u32; 16 * stride];
    c.ops.attn_lpk = false;
    for &(start, t) in &[(0usize, 1usize), (5, 2), (36, 1), (127, 1), (128, 2), (300, 5), (690, 16), (2051, 2)] {
        let q = rng.gauss(t * 4096, 0.6);
        let qg = rng.gauss(t * 8192, 2.0);
        for &(b, vars) in ATTN_SAME_BITS {
            c.ops.attn_unroll = b;
            let base = attn_call(&c, &st, &q, &qg, &dense, start, t, cap, false, Q4O_ATTN_SPLIT_KEYS);
            for &u in vars {
                c.ops.attn_unroll = u;
                let o = attn_call(&c, &st, &q, &qg, &dense, start, t, cap, false, Q4O_ATTN_SPLIT_KEYS);
                bits_eq(&format!("attn U={u} start={start} t={t}"), &o, &base);
            }
        }
    }
    // Sparse: 510 selected blocks plus a tail of 3 keys.
    let (start, t) = (2200usize, 2usize);
    let mut sel = vec![0u32; t * stride];
    for tt in 0..t {
        let l = start + tt + 1;
        let nb = l / 4;
        let row = &mut sel[tt * stride..(tt + 1) * stride];
        row[0] = 510;
        row[1] = (nb * 4) as u32;
        row[2] = (l - nb * 4) as u32;
        for i in 0..510 {
            row[4 + i] = (i * nb / 510) as u32;
        }
    }
    let q = rng.gauss(t * 4096, 0.6);
    let qg = rng.gauss(t * 8192, 2.0);
    for &(b, vars) in ATTN_SAME_BITS {
        c.ops.attn_unroll = b;
        let base = attn_call(&c, &st, &q, &qg, &sel, start, t, cap, true, Q4O_ATTN_SPLIT_KEYS);
        for &u in vars {
            c.ops.attn_unroll = u;
            let o = attn_call(&c, &st, &q, &qg, &sel, start, t, cap, true, Q4O_ATTN_SPLIT_KEYS);
            bits_eq(&format!("sparse attn U={u}"), &o, &base);
        }
    }
    c.ops.attn_unroll = 4;
    c.ops.attn_lpk = true;
}

/// Attention kernel selections (`attn_unroll`) that must give the same bits as the first of
/// each pair.
const ATTN_SAME_BITS: &[(u32, &[u32])] = &[(1, &[4])];

#[test]
fn qsa_attn_sparse_selection() {
    let c = ctx();
    let mut rng = Lcg::new(11);
    let cap = 2304usize;
    let (st, kc, vc) = random_kv(&c, &mut rng, cap, cap);
    let shape = qsa_shape(cap as u32);
    let stride = shape.sel_stride();
    let start = 2200usize;
    let t = 3usize;
    let mut sel = vec![0u32; t * stride];
    let mut key_sets = Vec::new();
    for tt in 0..t {
        let l = start + tt + 1;
        let nb = l / 4;
        let mut blocks: Vec<u32> = (0..nb as u32).collect();
        // Deterministic shuffle, keep 512, sort ascending.
        for i in (1..blocks.len()).rev() {
            let j = rng.next_u32() as usize % (i + 1);
            blocks.swap(i, j);
        }
        blocks.truncate(512);
        blocks.sort_unstable();
        let row = &mut sel[tt * stride..(tt + 1) * stride];
        row[0] = 512;
        row[1] = (nb * 4) as u32;
        row[2] = (l - nb * 4) as u32;
        row[4..4 + 512].copy_from_slice(&blocks);
        let mut keys: Vec<usize> = blocks.iter().flat_map(|&b| (0..4).map(move |m| b as usize * 4 + m)).collect();
        keys.extend(nb * 4..l);
        key_sets.push(keys);
    }
    let q = rng.gauss(t * 4096, 0.6);
    let qg = rng.gauss(t * 8192, 2.0);
    let out = attn_call(&c, &st, &q, &qg, &sel, start, t, cap, true, Q4O_ATTN_SPLIT_KEYS);
    for tt in 0..t {
        let (cpu, c64) = cpu_attn(&q[tt * 4096..(tt + 1) * 4096], &gate_of(&qg, tt), &kc, &vc, cap, &key_sets[tt]);
        check_vs_f64("sparse attn", &out[tt * 4096..(tt + 1) * 4096], &cpu, &c64, 2e-6);
        let one = attn_call(&c, &st, &q[tt * 4096..(tt + 1) * 4096], &qg[tt * 8192..(tt + 1) * 8192], &sel[tt * stride..(tt + 1) * stride], start + tt, 1, cap, true, Q4O_ATTN_SPLIT_KEYS);
        bits_eq("sparse attn window vs single", &out[tt * 4096..(tt + 1) * 4096], &one);
    }
}

#[allow(clippy::too_many_arguments)]
fn indexer_call(c: &Ctx, iq: &[f32], qn: &BufferView, invf: &BufferView, kp: &BufferView, start: usize, t: usize, cap: usize) -> (bool, Vec<f32>, Vec<u32>, usize) {
    let shape = qsa_shape(cap as u32);
    let score_stride = ((start + t) / 4).next_multiple_of(4);
    let (iqb, scores, sel) = (c.up(iq), c.zeros(t * score_stride * 4), c.zeros(t * shape.sel_stride() * 4));
    let mut used = false;
    c.run(|cmd| {
        used = c.ops.indexer_select(cmd, &IndexerBufs {
            idx_q: &iqb,
            q_norm: qn,
            inv_freq: invf,
            k_pool: kp,
            scores: &scores,
            sel: &sel,
        }, &shape, start as u32, t as u32)?;
        Ok(())
    });
    (used, read(&scores, t * score_stride), read(&sel, t * shape.sel_stride()), score_stride)
}

#[test]
fn indexer_scores_and_topk() {
    let c = ctx();
    let mut rng = Lcg::new(12);
    let nw = qsa_norms(&mut rng);
    let invf = c.up(&inv_freq());
    let qn = c.up(&nw.idx_q);
    let cap = 4096usize;
    let nbmax = cap / 4;
    let mut kpool = rng.gauss(nbmax * 128, 1.0);
    // Exact ties: blocks 100..140 share one row, so their scores are equal.
    for b in 101..140 {
        let (src, dst) = kpool.split_at_mut(b * 128);
        dst[..128].copy_from_slice(&src[100 * 128..101 * 128]);
    }
    let kpb = c.up(&kpool);
    let shape = qsa_shape(cap as u32);
    let stride = shape.sel_stride();

    // Below the sparse range nothing is encoded.
    let (used, _, _, _) = indexer_call(&c, &rng.gauss(512, 1.0), &qn, &invf, &kpb, 100, 4, cap);
    assert!(!used);

    for &(start, t) in &[(2051usize, 1usize), (2050, 5), (3000, 16), (4090, 6)] {
        let iq = rng.gauss(t * 512, 1.0);
        let (used, scores, sel, ss) = indexer_call(&c, &iq, &qn, &invf, &kpb, start, t, cap);
        assert!(used);
        for tt in 0..t {
            let pos = start + tt;
            let l = pos + 1;
            let row = &sel[tt * stride..(tt + 1) * stride];
            if l < 2052 {
                continue;
            }
            let nb = l / 4;
            // CPU scores (q normed + roped on the CPU).
            let mut q = Vec::new();
            for h in 0..4 {
                q.extend(cpu_norm_rope(&iq[tt * 512 + h * 128..tt * 512 + (h + 1) * 128], &nw.idx_q, pos));
            }
            let mut cpu_scores = Vec::with_capacity(nb);
            for b in 0..nb {
                let mut sum = 0.0f32;
                for h in 0..4 {
                    let mut dot = 0.0f32;
                    for i in 0..128 {
                        dot += q[h * 128 + i] * kpool[b * 128 + i];
                    }
                    if dot > 0.0 {
                        sum += dot;
                    }
                }
                cpu_scores.push(sum * (1.0f32 / (128.0f32).sqrt()));
            }
            let gpu_scores = &scores[tt * ss..tt * ss + nb];
            let scale = cpu_scores.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            for b in 0..nb {
                assert!((gpu_scores[b] - cpu_scores[b]).abs() <= 1e-5 * scale, "score {b}: {} vs {}", gpu_scores[b], cpu_scores[b]);
            }
            // Selection must be exactly the CPU rule applied to the GPU scores.
            let mut ranked: Vec<(usize, f32)> = gpu_scores.iter().copied().enumerate().collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let mut top: Vec<u32> = ranked[..512].iter().map(|&(b, _)| b as u32).collect();
            top.sort_unstable();
            assert_eq!(row[0], 512, "n_blocks");
            assert_eq!(row[1] as usize, nb * 4, "tail_start");
            assert_eq!(row[2] as usize, l - nb * 4, "tail_len");
            assert_eq!(&row[4..4 + 512], &top[..], "selected blocks at L={l}");
            // And the CPU rule on the CPU scores picks the same set unless a score sits on the cut.
            let mut cr: Vec<(usize, f32)> = cpu_scores.iter().copied().enumerate().collect();
            cr.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let mut ctop: Vec<u32> = cr[..512].iter().map(|&(b, _)| b as u32).collect();
            ctop.sort_unstable();
            let cut_gap = (cr[511].1 - cr[512].1).abs();
            if cut_gap > 1e-5 * scale {
                assert_eq!(top, ctop, "cpu selection at L={l}");
            }
        }
    }
}

#[test]
fn qsa_prep_attn_against_cpu_cache_semantics() {
    // prep + dense attention for windows, compared with a CPU QSA step that uses the f16-rounded
    // K/V (LOOPY_REF_KV_F16 semantics).
    let c = ctx();
    let mut rng = Lcg::new(13);
    let nw = qsa_norms(&mut rng);
    let nb = [c.up(&nw.q), c.up(&nw.k), c.up(&nw.idx_k), c.up(&nw.idx_q)];
    let invf = c.up(&inv_freq());
    let cap = 256usize;
    let st = QsaState::new(&c, cap);
    let n = 150usize;
    let qg = rng.gauss(n * 8192, 1.5);
    let k = rng.gauss(n * 512, 1.5);
    let v = rng.gauss(n * 512, 1.5);
    let ik = rng.gauss(n * 128, 1.0);
    let mut kc = vec![0.0f32; 2 * cap * 256];
    let mut vc = vec![0.0f32; 2 * cap * 256];
    let mut start = 0usize;
    let sel = vec![0u32; 16];
    for &t in &[100usize, 1, 16, 33] {
        let r = start..start + t;
        let q = qsa_prep_call(&c, &st, &nb, &invf, &qg[r.start * 8192..r.end * 8192], &k[r.start * 512..r.end * 512], &v[r.start * 512..r.end * 512], &ik[r.start * 128..r.end * 128], start, t, cap);
        let qgw = &qg[r.start * 8192..r.end * 8192];
        let out = if t > 16 {
            attn_prefill_call(&c, &st, &q, qgw, &sel, start, t, cap, false)
        } else {
            attn_call(&c, &st, &q, qgw, &sel, start, t, cap, false, Q4O_ATTN_SPLIT_KEYS)
        };
        for tt in 0..t {
            let p = start + tt;
            for g in 0..2 {
                let kk = cpu_norm_rope(&k[p * 512 + g * 256..p * 512 + (g + 1) * 256], &nw.k, p);
                for j in 0..256 {
                    kc[(g * cap + p) * 256 + j] = f16::from_f32(kk[j]).to_f32();
                    vc[(g * cap + p) * 256 + j] = f16::from_f32(v[p * 512 + g * 256 + j]).to_f32();
                }
            }
        }
        for tt in (0..t).step_by(7) {
            let p = start + tt;
            let mut qc = Vec::new();
            for h in 0..16 {
                qc.extend(cpu_norm_rope(&qg[p * 8192 + h * 512..p * 8192 + h * 512 + 256], &nw.q, p));
            }
            let keys: Vec<usize> = (0..=p).collect();
            let (cpu, c64) = cpu_attn(&qc, &gate_of(&qg, p), &kc, &vc, cap, &keys);
            let eg = rel_err(&out[tt * 4096..(tt + 1) * 4096], &c64);
            let ec = rel_err(&cpu, &c64);
            println!("prep+attn pos {p}: gpu {eg:.3e} cpu {ec:.3e}");
            // K may round to a neighbouring f16 value when q/k differ by an ulp, so allow more.
            assert!(eg < 1e-3, "prep+attn pos {p}: {eg:e}");
        }
        start += t;
    }
}

/// Fused QSA decode (`qsa_prep_kv` + `qsa_attn_fused` with `fuse_prep` / `fuse_merge`) must match
/// unfused `qsa_prep` + `qsa_attn` + `merge` bit for bit across single-split, split-boundary, and
/// multi-split positions, `n_tok = 1, 2`, with and without indexer K.
#[test]
fn qsa_fused_matches_unfused_bits() {
    let mut c = ctx();
    c.ops.attn_lpk = true;
    let mut rng = Lcg::new(29);
    let cap = 512usize;
    let shape = qsa_shape(cap as u32);
    let nw = qsa_norms(&mut rng);
    let nb = [c.up(&nw.q), c.up(&nw.k), c.up(&nw.idx_k), c.up(&nw.idx_q)];
    let invf = c.up(&inv_freq());
    let (init_st, _kc_init, _vc_init) = random_kv(&c, &mut rng, cap, cap);
    let k_raw_init = rng.gauss(cap * 128, 1.0);
    let k_pool_init = rng.gauss((cap / 4) * 128, 1.0);
    let sel_buf = c.zeros(16 * shape.sel_stride() * 4);
    let qg_all = rng.gauss(2 * 8192, 1.5);
    let k_all = rng.gauss(2 * 512, 1.5);
    let v_all = rng.gauss(2 * 512, 1.5);
    let ik_all = rng.gauss(2 * 128, 1.0);
    let kc_init_read = read::<u16>(&init_st.kc, 2 * cap * 256);
    let vc_init_read = read::<u16>(&init_st.vc, 2 * cap * 256);

    for &has_indexer in &[false, true] {
        for &(start_pos, n_tok) in &[(0usize, 1usize), (0, 2), (126, 2), (127, 1), (127, 2), (128, 1), (128, 2), (300, 1), (300, 2)] {
            let qgb = c.up(&qg_all[..n_tok * 8192]);
            let kb = c.up(&k_all[..n_tok * 512]);
            let vb = c.up(&v_all[..n_tok * 512]);
            let ikb = c.up(&ik_all[..n_tok * 128]);
            let max_splits = q4o_attn_max_splits(start_pos as u32, n_tok as u32, Q4O_ATTN_SPLIT_KEYS) as usize;
            let part = c.zeros(q4o_attn_partial_floats(n_tok, max_splits, 16) * 4);

            type QsaFuseOut = (Vec<f32>, Vec<u16>, Vec<u16>, Vec<f32>, Vec<f32>, Vec<u32>);
            let run_mode = |fuse_prep: bool, fuse_merge: bool| -> QsaFuseOut {
                let kc = c.up(&kc_init_read);
                let vc = c.up(&vc_init_read);
                let k_raw = c.up(&k_raw_init);
                let k_pool = c.up(&k_pool_init);
                let qsa_q = c.zeros(n_tok * 4096 * 4);
                let out = c.zeros(n_tok * 4096 * 4);
                let sync = c.zeros(256 * 4);
                c.run(|cmd| {
                    let pb = QsaPrepBufs {
                        qsa_qg: &qgb,
                        qsa_k: &kb,
                        qsa_v: &vb,
                        idx_k: &ikb,
                        q_norm: &nb[0],
                        k_norm: &nb[1],
                        idx_k_norm: &nb[2],
                        inv_freq: &invf,
                        k_cache: &kc,
                        v_cache: &vc,
                        k_raw: &k_raw,
                        k_pool: &k_pool,
                        qsa_q: &qsa_q,
                    };
                    if fuse_prep {
                        c.ops.qsa_prep_kv(cmd, &pb, &shape, start_pos as u32, n_tok as u32, has_indexer)?;
                    } else {
                        c.ops.qsa_prep(cmd, &pb, &shape, start_pos as u32, n_tok as u32, has_indexer)?;
                    }
                    cmd.memory_barrier_buffers();
                    let ab = QsaAttnFusedBufs {
                        a: QsaAttnBufs {
                            qsa_q: &qsa_q,
                            qsa_qg: &qgb,
                            k_cache: &kc,
                            v_cache: &vc,
                            sel: &sel_buf,
                            part: &part,
                            attn_out: &out,
                        },
                        q_norm: &nb[0],
                        inv_freq: &invf,
                        sync: &sync,
                    };
                    c.ops.qsa_attn_fused(cmd, &ab, &shape, start_pos as u32, n_tok as u32, false, Q4O_ATTN_SPLIT_KEYS, 16, fuse_prep, fuse_merge)?;
                    Ok(())
                });
                (
                    read::<f32>(&out, n_tok * 4096),
                    read::<u16>(&kc, 2 * cap * 256),
                    read::<u16>(&vc, 2 * cap * 256),
                    read::<f32>(&k_raw, cap * 128),
                    read::<f32>(&k_pool, (cap / 4) * 128),
                    read::<u32>(&sync, 256),
                )
            };

            let (out0, kc0, vc0, kr0, kp0, _) = run_mode(false, false);
            for &(fp, fm) in &[(false, true), (true, false), (true, true)] {
                let (out1, kc1, vc1, kr1, kp1, sync1) = run_mode(fp, fm);
                let tag = format!("qsa_fused(fp={fp},fm={fm},idx={has_indexer},pos={start_pos},t={n_tok})");
                bits_eq(&format!("{tag} out"), &out1, &out0);
                assert_eq!(kc1, kc0, "{tag} k_cache");
                assert_eq!(vc1, vc0, "{tag} v_cache");
                if has_indexer {
                    bits_eq(&format!("{tag} k_raw"), &kr1, &kr0);
                    bits_eq(&format!("{tag} k_pool"), &kp1, &kp0);
                }
                assert!(sync1.iter().all(|&z| z == 0), "{tag} sync must reset to 0");
            }
        }
    }
}

/// A sparse call dispatches at most the splits a token's keys can fill. The splits it no longer
/// dispatches had no keys, so the output keeps its bits.
#[test]
fn qsa_attn_split_cap_keeps_bits() {
    let mut c = ctx();
    let mut rng = Lcg::new(41);
    let cap = 4096usize;
    let shape = qsa_shape(cap as u32);
    let (start, n_tok) = (3001usize, 3usize);
    let (st, _, _) = random_kv(&c, &mut rng, cap, start + n_tok);
    let stride = shape.sel_stride();
    let mut sel = vec![0u32; n_tok * stride];
    for t in 0..n_tok {
        let l = start + t + 1;
        let blocks = l / 4;
        // 512 of the complete blocks, ascending, leaving out every fourth.
        let mut ids: Vec<u32> = (0..blocks as u32).filter(|b| b % 4 != (t as u32) % 4).collect();
        ids.truncate(512);
        assert_eq!(ids.len(), 512);
        let row = &mut sel[t * stride..(t + 1) * stride];
        row[0] = 512;
        row[1] = (blocks * 4) as u32;
        row[2] = (l - blocks * 4) as u32;
        row[4..4 + 512].copy_from_slice(&ids);
    }
    let selb = c.up(&sel);
    let q = c.up(&rng.gauss(n_tok * 4096, 1.0));
    let qg = c.up(&rng.gauss(n_tok * 8192, 1.5));
    let mut outs = Vec::new();
    for cap_on in [false, true] {
        c.ops.attn_split_cap = cap_on;
        let splits = c.ops.attn_call_splits(&shape, start as u32, n_tok as u32, true, Q4O_ATTN_SPLIT_KEYS) as usize;
        assert_eq!(splits, if cap_on { 17 } else { 24 });
        let part = c.zeros(q4o_attn_partial_floats(n_tok, splits, 16) * 4);
        let out = c.zeros(n_tok * 4096 * 4);
        c.run(|cmd| {
            c.ops.qsa_attn(cmd, &QsaAttnBufs { qsa_q: &q, qsa_qg: &qg, k_cache: &st.kc, v_cache: &st.vc, sel: &selb, part: &part, attn_out: &out }, &shape, start as u32, n_tok as u32, true, Q4O_ATTN_SPLIT_KEYS)
        });
        outs.push(read::<f32>(&out, n_tok * 4096));
    }
    assert!(outs[0].iter().any(|x| *x != 0.0));
    bits_eq("split cap on vs off", &outs[1], &outs[0]);
}

// ---------------------------------------------------------------------------
// Host PLE gather (CPU only, real model)
// ---------------------------------------------------------------------------

#[test]
fn ple_gather_matches_hasher() {
    let Some(g) = model() else {
        println!("LOOPY_QWEN4_GGUF not set, skipping");
        return;
    };
    let cfg = Qwen4Config::from_gguf(&g).unwrap();
    let gather = Qwen4PleGather::new(Arc::clone(&g), &cfg).unwrap();
    let hasher = PleHasher::from_config(&cfg).unwrap();
    let hist: Vec<u32> = vec![248045, 846, 198, 3838, 374, 279, 6722, 315, 9625, 30, 248044, 151, 77, 248046, 2];
    let (start, n) = (3usize, 12usize);
    let mut a = vec![0.0f32; n * 2048];
    let mut b = vec![0.0f32; n * 2048];
    gather.gather(&hist, start, n, &mut a).unwrap();
    hasher.gather_ple_rows_f32(&g, &hist, start, n, &mut b).unwrap();
    bits_eq("ple gather", &a, &b);
    let c = ctx();
    let dst = c.zeros(n * 2048 * 4);
    gather.gather_into(&hist, start, n, &dst).unwrap();
    bits_eq("ple gather_into", &read::<f32>(&dst, n * 2048), &b);
}

// ---------------------------------------------------------------------------
// Speed at real shapes (run with --ignored --nocapture)
// ---------------------------------------------------------------------------

fn time_reps(c: &Ctx, reps: usize, f: &dyn Fn(&CommandBatch<'_>) -> Result<(), MetalError>) -> f64 {
    // Warm-up.
    {
        let cmd = CommandBatch::begin_concurrent(&c.dev, None, None).unwrap();
        f(&cmd).unwrap();
        cmd.commit_and_wait().unwrap();
    }
    let mut best = f64::MAX;
    for _ in 0..3 {
        let cmd = CommandBatch::begin_concurrent(&c.dev, None, None).unwrap();
        for _ in 0..reps {
            f(&cmd).unwrap();
            cmd.memory_barrier_buffers();
        }
        let (timing, _) = cmd.commit_and_wait().unwrap();
        best = best.min(timing.gpu_ms * 1000.0 / reps as f64);
    }
    best
}

#[test]
#[ignore]
fn bench_qwen4_ops_real_shapes() {
    let c = ctx();
    let mut rng = Lcg::new(99);
    let reps = 200;

    // GDN decode / verify / prefill chunk.
    let fx = GdnFixture::new(&c, &mut rng);
    for &t in &[1usize, 4, 16, 512] {
        let (qkvz, ba) = gdn_inputs(&mut rng, t);
        let (qb, bb) = (c.up(&qkvz), c.up(&ba));
        let (ci, co) = (c.up(&rng.gauss(3 * CONV_CH, 1.0)), c.zeros(3 * CONV_CH * 4));
        let (si, so) = (c.up(&rng.gauss(SSM_LEN, 0.05)), c.zeros(SSM_LEN * 4));
        let out = c.zeros(t * VDIM * 4);
        let bufs = GdnBufs {
            qkvz: &qb,
            ba: &bb,
            conv_w: &fx.wb[0],
            dt_bias: &fx.wb[1],
            ssm_a: &fx.wb[2],
            ssm_norm: &fx.wb[3],
            conv_in: &ci,
            conv_out: &co,
            ssm_in: &si,
            ssm_out: &so,
            gdn_out: &out,
        };
        let us = time_reps(&c, if t > 16 { 10 } else { reps }, &|cmd| c.ops.gdn(cmd, &bufs, t as u32, 16, 32, EPS, false));
        let bytes = 2.0 * (SSM_LEN * 4) as f64 + (t * (QKVZ + 64 + VDIM) * 4) as f64 + 6.0 * (CONV_CH * 4) as f64;
        println!("BENCH gdn T={t}: {us:.1} us/dispatch, {:.1} GB/s ({:.2} us/token)", bytes / us / 1e3, us / t as f64);
    }

    // PLE fusion.
    {
        let w = ple_weights(&mut rng);
        let t = 1usize;
        let b = PleBufs {
            key: c.up(&rng.gauss(t * HCD, 1.0)),
            val: c.up(&rng.gauss(t * D, 1.0)),
            res: c.up(&rng.gauss(t * HCD, 1.0)),
            nk: c.up(&w.nk),
            nq: c.up(&w.nq),
            nc: c.up(&w.nc),
            conv: c.up(&w.conv_bf16),
            normed: c.zeros(t * HCD * 4),
        };
        let (sa, sb) = (c.up(&rng.gauss(9 * HCD, 0.5)), c.zeros(9 * HCD * 4));
        let pb = PleFusionBufs {
            ple_key: &b.key,
            ple_val: &b.val,
            res_hc: &b.res,
            norm_key: &b.nk,
            norm_query: &b.nq,
            norm_conv: &b.nc,
            conv1d_bf16: &b.conv,
            conv_in: &sa,
            conv_out: &sb,
            normed_save: &b.normed,
        };
        let us = time_reps(&c, reps, &|cmd| c.ops.ple_fusion(cmd, &pb, 1, EPS, false));
        println!("BENCH ple_fusion T=1: {us:.1} us/dispatch");
    }

    // QSA prep and attention at several context lengths.
    let cap = 8192usize;
    let (st, _, _) = random_kv(&c, &mut rng, cap, cap);
    let nw = qsa_norms(&mut rng);
    let nb = [c.up(&nw.q), c.up(&nw.k), c.up(&nw.idx_k), c.up(&nw.idx_q)];
    let invf = c.up(&inv_freq());
    let shape = qsa_shape(cap as u32);
    {
        let t = 1usize;
        let (qgb, kb, vb, ikb) = (c.up(&rng.gauss(t * 8192, 1.0)), c.up(&rng.gauss(t * 512, 1.0)), c.up(&rng.gauss(t * 512, 1.0)), c.up(&rng.gauss(t * 128, 1.0)));
        let qout = c.zeros(t * 4096 * 4);
        let pb = QsaPrepBufs {
            qsa_qg: &qgb,
            qsa_k: &kb,
            qsa_v: &vb,
            idx_k: &ikb,
            q_norm: &nb[0],
            k_norm: &nb[1],
            idx_k_norm: &nb[2],
            inv_freq: &invf,
            k_cache: &st.kc,
            v_cache: &st.vc,
            k_raw: &st.k_raw,
            k_pool: &st.k_pool,
            qsa_q: &qout,
        };
        let us = time_reps(&c, reps, &|cmd| c.ops.qsa_prep(cmd, &pb, &shape, 4095, 1, true));
        println!("BENCH qsa_prep T=1: {us:.1} us/dispatch");
    }
    let sel = c.zeros(16 * shape.sel_stride() * 4);
    for &(l, t) in &[(128usize, 1usize), (512, 1), (2048, 1), (2048, 4), (8000, 1)] {
        let start = l - 1;
        let (qb, qgb) = (c.up(&rng.gauss(t * 4096, 0.6)), c.up(&rng.gauss(t * 8192, 1.0)));
        let max_splits = q4o_attn_max_splits(start as u32, t as u32, Q4O_ATTN_SPLIT_KEYS) as usize;
        let part = c.zeros(q4o_attn_partial_floats(t, max_splits, 16) * 4);
        let out = c.zeros(t * 4096 * 4);
        let ab = QsaAttnBufs {
            qsa_q: &qb,
            qsa_qg: &qgb,
            k_cache: &st.kc,
            v_cache: &st.vc,
            sel: &sel,
            part: &part,
            attn_out: &out,
        };
        let us = time_reps(&c, 50, &|cmd| c.ops.qsa_attn(cmd, &ab, &shape, start as u32, t as u32, false, Q4O_ATTN_SPLIT_KEYS));
        let kv_bytes = (2 * 2 * (l + t) * 256 * 2) as f64;
        println!("BENCH qsa_attn L={l} T={t}: {us:.1} us (split+merge), K/V {:.1} GB/s", kv_bytes / us / 1e3);
    }

    // Prefill form: 512 query tokens ending at position 2047, one split per token.
    {
        let (t, start) = (512usize, 1536usize);
        let (qb, qgb) = (c.up(&rng.gauss(t * 4096, 0.6)), c.up(&rng.gauss(t * 8192, 1.0)));
        let (part, out) = (c.zeros(16), c.zeros(t * 4096 * 4));
        let ab = QsaAttnBufs {
            qsa_q: &qb,
            qsa_qg: &qgb,
            k_cache: &st.kc,
            v_cache: &st.vc,
            sel: &sel,
            part: &part,
            attn_out: &out,
        };
        let us = time_reps(&c, 3, &|cmd| c.ops.qsa_attn(cmd, &ab, &shape, start as u32, t as u32, false, Q4O_ATTN_SPLIT_ALL));
        println!("BENCH qsa_attn one-split form T={t} positions {start}..{}: {:.2} ms ({:.1} us/token)", start + t, us / 1e3, us / t as f64);
        let us = time_reps(&c, 3, &|cmd| c.ops.qsa_attn_prefill(cmd, &ab, &shape, start as u32, t as u32, false));
        println!("BENCH qsa_attn_prefill tiled T={t} positions {start}..{}: {:.2} ms ({:.1} us/token)", start + t, us / 1e3, us / t as f64);
    }

    // Indexer at 8K context.
    {
        let t = 1usize;
        let start = 7999usize;
        let iq = c.up(&rng.gauss(t * 512, 1.0));
        let qn = c.up(&nw.idx_q);
        let kp = c.up(&rng.gauss(cap / 4 * 128, 1.0));
        let score_stride = ((start + t) / 4).next_multiple_of(4);
        let (scores, selb) = (c.zeros(t * score_stride * 4), c.zeros(t * shape.sel_stride() * 4));
        let ib = IndexerBufs {
            idx_q: &iq,
            q_norm: &qn,
            inv_freq: &invf,
            k_pool: &kp,
            scores: &scores,
            sel: &selb,
        };
        let us = time_reps(&c, 50, &|cmd| c.ops.indexer_select(cmd, &ib, &shape, start as u32, 1).map(|_| ()));
        println!("BENCH indexer_select L=8000 T=1: {us:.1} us (score+select)");
    }

    // Small per-token kernels.
    {
        let (table, _) = q4_0_table(&mut rng, 64);
        let (tb, ib, ob) = (c.up(&table), c.up(&[7u32]), c.zeros(HCD * 4));
        let us = time_reps(&c, reps, &|cmd| c.ops.embed(cmd, &tb, &ib, &ob, 1, 2048, 4, 64));
        println!("BENCH embed T=1: {us:.1} us");
        let lb = c.up(&rng.gauss(256, 2.0));
        let (idb, wb) = (c.zeros(32), c.zeros(32));
        let p = Q4oRouterParams { n_tok: 1, n_exp: 256, top_k: 8, logit_stride: 256, out_stride: 8, renorm_eps: 6.103_515_6e-5, _pad: [0; 2] };
        let us = time_reps(&c, reps, &|cmd| c.ops.router_topk(cmd, &lb, &idb, &wb, p));
        println!("BENCH router_topk T=1: {us:.1} us");
    }
}
