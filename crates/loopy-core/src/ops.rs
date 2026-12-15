use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use loopy_gguf::{dequantize_row, dot_row_f32, GgmlType};

use crate::error::Result;

/// Worker threads used by `matvec_quant` (and the Qwen4 CPU reference MoE) for large products.
/// Defaults to 1 so unit tests and the synthetic CUDA parity tests keep their exact behaviour.
static REF_THREADS: AtomicUsize = AtomicUsize::new(1);
/// When set, `matvec_quant` dequantizes each weight row exactly to f32 and accumulates the dot
/// product in f64 (the high-precision reference mode). Off by default.
static REF_F64_ACCUM: AtomicBool = AtomicBool::new(false);

/// Minimum `rows * cols` before `matvec_quant` splits rows across threads.
const PAR_MIN_WORK: usize = 1 << 21;

/// Configures the CPU reference compute mode: thread count for large matvecs and f64 dot-product
/// accumulation. Affects every CPU reference model in the process.
pub fn set_ref_compute(threads: usize, f64_accum: bool) {
    REF_THREADS.store(threads.max(1), Ordering::Relaxed);
    REF_F64_ACCUM.store(f64_accum, Ordering::Relaxed);
}

pub fn ref_threads() -> usize {
    REF_THREADS.load(Ordering::Relaxed)
}

pub fn ref_f64_accum() -> bool {
    REF_F64_ACCUM.load(Ordering::Relaxed)
}

/// f64 dot product with 8 independent accumulators (order-insensitive at f64 precision).
#[inline]
pub fn dot_f32_f64acc(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0.0f64; 8];
    let chunks = a.len() / 8;
    for c in 0..chunks {
        let o = c * 8;
        for l in 0..8 {
            acc[l] += (a[o + l] as f64) * (b[o + l] as f64);
        }
    }
    let mut tail = 0.0f64;
    for i in chunks * 8..a.len() {
        tail += (a[i] as f64) * (b[i] as f64);
    }
    ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7])) + tail
}

/// RMSNorm where GGUF weights already include +1.0 (`x * rsqrt(mean(x^2) + eps) * w`).
/// When `weight` is `None`, applies parameterless RMSNorm.
#[inline]
pub fn rms_norm(x: &[f32], weight: Option<&[f32]>, eps: f32, out: &mut [f32]) {
    debug_assert_eq!(x.len(), out.len());
    let n = x.len() as f32;
    let inv_rms = if ref_f64_accum() {
        let sum_sq = dot_f32_f64acc(x, x);
        (1.0f64 / ((sum_sq / x.len() as f64) + eps as f64).sqrt()) as f32
    } else {
        let sum_sq: f32 = x.iter().map(|&v| v * v).sum();
        1.0f32 / ((sum_sq / n) + eps).sqrt()
    };
    match weight {
        Some(w) => {
            debug_assert_eq!(w.len(), x.len());
            for i in 0..x.len() {
                out[i] = x[i] * inv_rms * w[i];
            }
        }
        None => {
            for i in 0..x.len() {
                out[i] = x[i] * inv_rms;
            }
        }
    }
}

/// PyTorch `gelu(approximate="tanh")`:
/// `0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))`.
#[inline]
pub fn gelu_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    let inner = SQRT_2_OVER_PI * (x + 0.044715 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

#[inline]
pub fn softmax_inplace(logits: &mut [f32]) {
    softmax_with_exp(logits, f32::exp);
}

#[inline]
pub(crate) fn softmax_with_exp(logits: &mut [f32], exp: impl Fn(f32) -> f32) {
    if logits.is_empty() {
        return;
    }
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in logits.iter_mut() {
        let e = exp(*v - max_v);
        *v = e;
        sum += e;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for v in logits.iter_mut() {
            *v *= inv;
        }
    }
}

/// NEOX split-half RoPE pairing `(x[i], x[i + rope_dim/2])`.
/// If `rope_freqs` is provided, divides `inv_freq` by `rope_freqs[i]`; huge/non-finite entries yield angle 0.
#[inline]
pub fn rope_neox_inplace(
    head: &mut [f32],
    pos: usize,
    theta: f32,
    rope_dim: usize,
    rope_freqs: Option<&[f32]>,
) {
    let half = rope_dim / 2;
    debug_assert!(head.len() >= rope_dim);
    let pos_f = pos as f32;
    let rope_dim_f = rope_dim as f32;

    for i in 0..half {
        let inv_freq = 1.0f32 / theta.powf(2.0 * (i as f32) / rope_dim_f);
        let freq = match rope_freqs {
            Some(rf) => {
                let f = rf[i];
                if f.is_finite() && f > 0.0 && f < 1.0e10 {
                    inv_freq / f
                } else {
                    0.0
                }
            }
            None => inv_freq,
        };
        if freq == 0.0 {
            continue;
        }
        let angle = pos_f * freq;
        let (sin, cos) = angle.sin_cos();
        let x0 = head[i];
        let x1 = head[i + half];
        head[i] = x0 * cos - x1 * sin;
        head[i + half] = x0 * sin + x1 * cos;
    }
}

/// Matrix-vector product `out = W @ x`, where `W` has GGML shape `[cols, rows]` (`ne0 = cols`, `ne1 = rows`).
/// See `set_ref_compute` for the threaded / f64-accumulation reference mode.
pub fn matvec_quant(
    ty: GgmlType,
    data: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    debug_assert_eq!(x.len(), cols);
    debug_assert_eq!(out.len(), rows);
    let row_bytes = ty.row_byte_size(cols as u64)?;
    debug_assert_eq!(data.len(), rows * row_bytes);
    let f64_accum = ref_f64_accum();
    let threads = ref_threads();
    if threads > 1 && rows >= 2 * threads && rows * cols >= PAR_MIN_WORK {
        let chunk = rows.div_ceil(threads);
        let results: Vec<Result<()>> = std::thread::scope(|s| {
            let handles: Vec<_> = out
                .chunks_mut(chunk)
                .enumerate()
                .map(|(ci, oc)| {
                    s.spawn(move || {
                        matvec_rows(ty, data, row_bytes, cols, x, ci * chunk, oc, f64_accum)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("matvec worker")).collect()
        });
        for r in results {
            r?;
        }
        return Ok(());
    }
    matvec_rows(ty, data, row_bytes, cols, x, 0, out, f64_accum)
}

#[allow(clippy::too_many_arguments)]
fn matvec_rows(
    ty: GgmlType,
    data: &[u8],
    row_bytes: usize,
    cols: usize,
    x: &[f32],
    row0: usize,
    out: &mut [f32],
    f64_accum: bool,
) -> Result<()> {
    if f64_accum {
        let mut w = vec![0.0f32; cols];
        for (i, o) in out.iter_mut().enumerate() {
            let r = row0 + i;
            dequantize_row(ty, &data[r * row_bytes..(r + 1) * row_bytes], &mut w)?;
            *o = dot_f32_f64acc(&w, x) as f32;
        }
    } else {
        for (i, o) in out.iter_mut().enumerate() {
            let r = row0 + i;
            *o = dot_row_f32(ty, &data[r * row_bytes..(r + 1) * row_bytes], x)?;
        }
    }
    Ok(())
}
