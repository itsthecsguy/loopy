//! Fast CPU quantized row dot-product and selector scoring routines for Muse Glimmer's
//! disk-backed LM head refinement and DFlash-2 pairwise selector lattice.

use std::sync::OnceLock;

use half::f16;
use loopy_gguf::iq_grids::{IQ3XXS_GRID, KSIGNS_IQ2XS};
use loopy_gguf::{dot_row_f32, GgmlType};

use crate::error::{EngineError, Result};

fn use_cpu_neon() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("LOOPY_GLIMMER_CPU_NEON").ok().as_deref().map(str::trim),
            Some("0" | "false" | "FALSE" | "off")
        )
    })
}

#[cfg(target_arch = "aarch64")]
fn iq3xxs_grid_f32() -> &'static [[f32; 4]; 256] {
    static TABLE: OnceLock<[[f32; 4]; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [[0.0f32; 4]; 256];
        for (i, &word) in IQ3XXS_GRID.iter().enumerate() {
            let b = word.to_le_bytes();
            t[i] = [b[0] as f32, b[1] as f32, b[2] as f32, b[3] as f32];
        }
        t
    })
}

#[cfg(target_arch = "aarch64")]
const SIGN_MASKS_4: [[u32; 4]; 16] = {
    let mut table = [[0u32; 4]; 16];
    let mut i = 0usize;
    while i < 16 {
        table[i] = [
            if (i & 1) != 0 { 0x8000_0000 } else { 0 },
            if (i & 2) != 0 { 0x8000_0000 } else { 0 },
            if (i & 4) != 0 { 0x8000_0000 } else { 0 },
            if (i & 8) != 0 { 0x8000_0000 } else { 0 },
        ];
        i += 1;
    }
    table
};

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_row_iq3_xxs_neon(weight_row: &[u8], x: &[f32]) -> f32 {
    use std::arch::aarch64::*;

    let nb = x.len() / 256;
    let grid = iq3xxs_grid_f32();
    let mut total = 0.0f32;

    for b in 0..nb {
        let blk = weight_row.as_ptr().add(b * 98);
        let xb = x.as_ptr().add(b * 256);
        let d = f16::from_le_bytes([*blk, *blk.add(1)]).to_f32();
        let qs = blk.add(2);
        let ss = blk.add(66);
        let mut block_acc = 0.0f32;

        for ib32 in 0..8usize {
            let sp = ss.add(4 * ib32);
            let aux = u32::from_le_bytes([*sp, *sp.add(1), *sp.add(2), *sp.add(3)]);
            let db = d * (0.5f32 + (aux >> 28) as f32) * 0.5f32;
            let x32 = xb.add(ib32 * 32);
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            let q32 = qs.add(8 * ib32);

            for l in 0..4usize {
                let signs = *KSIGNS_IQ2XS.get_unchecked(((aux >> (7 * l)) & 127) as usize);
                let g1 = vld1q_f32(grid.get_unchecked(*q32.add(2 * l) as usize).as_ptr());
                let g2 = vld1q_f32(grid.get_unchecked(*q32.add(2 * l + 1) as usize).as_ptr());
                let m1 = vld1q_u32(SIGN_MASKS_4.get_unchecked((signs & 0x0F) as usize).as_ptr());
                let m2 = vld1q_u32(SIGN_MASKS_4.get_unchecked((signs >> 4) as usize).as_ptr());
                let w1 = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(g1), m1));
                let w2 = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(g2), m2));
                let xl = x32.add(l * 8);
                acc0 = vfmaq_f32(acc0, w1, vld1q_f32(xl));
                acc1 = vfmaq_f32(acc1, w2, vld1q_f32(xl.add(4)));
            }
            let sum_v = vaddq_f32(acc0, acc1);
            block_acc += db * vaddvq_f32(sum_v);
        }
        total += block_acc;
    }
    total
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_row_q8_0_neon(weight_row: &[u8], x: &[f32]) -> f32 {
    use std::arch::aarch64::*;

    let nb = x.len() / 32;
    let mut total = 0.0f32;

    for b in 0..nb {
        let blk = weight_row.as_ptr().add(b * 34);
        let d = f16::from_le_bytes([*blk, *blk.add(1)]).to_f32();
        let qp = blk.add(2) as *const i8;
        let xp = x.as_ptr().add(b * 32);

        let q0 = vld1q_s8(qp);
        let q1 = vld1q_s8(qp.add(16));

        let q0_lo = vmovl_s8(vget_low_s8(q0));
        let q0_hi = vmovl_s8(vget_high_s8(q0));
        let q1_lo = vmovl_s8(vget_low_s8(q1));
        let q1_hi = vmovl_s8(vget_high_s8(q1));

        let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0_lo)));
        let f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0_lo)));
        let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0_hi)));
        let f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0_hi)));
        let f4 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1_lo)));
        let f5 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1_lo)));
        let f6 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1_hi)));
        let f7 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1_hi)));

        let mut acc0 = vmulq_f32(f0, vld1q_f32(xp));
        let mut acc1 = vmulq_f32(f1, vld1q_f32(xp.add(4)));
        let mut acc2 = vmulq_f32(f2, vld1q_f32(xp.add(8)));
        let mut acc3 = vmulq_f32(f3, vld1q_f32(xp.add(12)));
        acc0 = vfmaq_f32(acc0, f4, vld1q_f32(xp.add(16)));
        acc1 = vfmaq_f32(acc1, f5, vld1q_f32(xp.add(20)));
        acc2 = vfmaq_f32(acc2, f6, vld1q_f32(xp.add(24)));
        acc3 = vfmaq_f32(acc3, f7, vld1q_f32(xp.add(28)));

        let sum_v = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
        total += d * vaddvq_f32(sum_v);
    }
    total
}

/// Computes the FP32 dot product between one quantized weight row and `x`, using branchless
/// NEON SIMD on Apple Silicon for hot disk-head formats (`IQ3_XXS`, `Q8_0`) and delegating
/// other formats to `loopy_gguf::dot_row_f32`.
#[inline]
pub(crate) fn dot_row_f32_fast(ty: GgmlType, weight_row: &[u8], x: &[f32]) -> Result<f32> {
    #[cfg(target_arch = "aarch64")]
    if use_cpu_neon() {
        match ty {
            GgmlType::IQ3_XXS
                if x.len().is_multiple_of(256) && weight_row.len() == (x.len() / 256) * 98 =>
            {
                // Safety: lengths are checked against exact block sizes (98 B per 256 elems).
                return Ok(unsafe { dot_row_iq3_xxs_neon(weight_row, x) });
            }
            GgmlType::Q8_0
                if x.len().is_multiple_of(32) && weight_row.len() == (x.len() / 32) * 34 =>
            {
                // Safety: lengths are checked against exact block sizes (34 B per 32 elems).
                return Ok(unsafe { dot_row_q8_0_neon(weight_row, x) });
            }
            _ => {}
        }
    }
    dot_row_f32(ty, weight_row, x).map_err(EngineError::from)
}

/// Fast FP32 dot product for selector scoring (`rank = 256` on Muse Glimmer DFlash-2).
#[inline]
pub(crate) fn dot_f32_fast(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    if use_cpu_neon() && a.len() >= 16 {
        use std::arch::aarch64::*;
        unsafe {
            let n = a.len();
            let pa = a.as_ptr();
            let pb = b.as_ptr();
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            let mut acc2 = vdupq_n_f32(0.0);
            let mut acc3 = vdupq_n_f32(0.0);
            let mut i = 0usize;
            while i + 16 <= n {
                acc0 = vfmaq_f32(acc0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
                acc1 = vfmaq_f32(acc1, vld1q_f32(pa.add(i + 4)), vld1q_f32(pb.add(i + 4)));
                acc2 = vfmaq_f32(acc2, vld1q_f32(pa.add(i + 8)), vld1q_f32(pb.add(i + 8)));
                acc3 = vfmaq_f32(acc3, vld1q_f32(pa.add(i + 12)), vld1q_f32(pb.add(i + 12)));
                i += 16;
            }
            let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
            while i < n {
                sum += *pa.add(i) * *pb.add(i);
                i += 1;
            }
            return sum;
        }
    }
    let mut sum = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

/// Fast elementwise product `dst[i] = src[i] * gate[i]` for selector predecessor gating.
#[inline]
pub(crate) fn mul_f32_fast(src: &[f32], gate: &[f32], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), gate.len());
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "aarch64")]
    if use_cpu_neon() && src.len() >= 16 {
        use std::arch::aarch64::*;
        unsafe {
            let n = src.len();
            let ps = src.as_ptr();
            let pg = gate.as_ptr();
            let pd = dst.as_mut_ptr();
            let mut i = 0usize;
            while i + 16 <= n {
                vst1q_f32(pd.add(i), vmulq_f32(vld1q_f32(ps.add(i)), vld1q_f32(pg.add(i))));
                vst1q_f32(
                    pd.add(i + 4),
                    vmulq_f32(vld1q_f32(ps.add(i + 4)), vld1q_f32(pg.add(i + 4))),
                );
                vst1q_f32(
                    pd.add(i + 8),
                    vmulq_f32(vld1q_f32(ps.add(i + 8)), vld1q_f32(pg.add(i + 8))),
                );
                vst1q_f32(
                    pd.add(i + 12),
                    vmulq_f32(vld1q_f32(ps.add(i + 12)), vld1q_f32(pg.add(i + 12))),
                );
                i += 16;
            }
            while i < n {
                *pd.add(i) = *ps.add(i) * *pg.add(i);
                i += 1;
            }
            return;
        }
    }
    for i in 0..src.len() {
        dst[i] = src[i] * gate[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use loopy_gguf::quantize_row_q8_0;

    fn pseudo_rand_f32(len: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let v = ((s >> 33) as i32) as f32 / (i32::MAX as f32);
                v * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn dot_row_iq3_xxs_fast_matches_scalar() {
        let d = 6656usize;
        let nb = d / 256;
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut raw = vec![0u8; nb * 98];
        for b in 0..nb {
            let blk = &mut raw[b * 98..(b + 1) * 98];
            let scale = f16::from_f32(0.015 + (b as f32) * 0.001).to_le_bytes();
            blk[0] = scale[0];
            blk[1] = scale[1];
            for byte in &mut blk[2..] {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                *byte = (s >> 56) as u8;
            }
        }
        let x = pseudo_rand_f32(d, 0xfeed_face);
        let expected = dot_row_f32(GgmlType::IQ3_XXS, &raw, &x).unwrap();
        let got = dot_row_f32_fast(GgmlType::IQ3_XXS, &raw, &x).unwrap();
        let diff = (got - expected).abs();
        assert!(
            diff <= 1e-4 * expected.abs().max(1.0),
            "IQ3_XXS dot mismatch: got={got} expected={expected} diff={diff}"
        );
    }

    #[test]
    fn dot_row_q8_0_fast_matches_scalar() {
        let d = 6656usize;
        let w = pseudo_rand_f32(d, 0xdead_beef);
        let x = pseudo_rand_f32(d, 0xcafe_babe);
        let raw = quantize_row_q8_0(&w).unwrap();
        let expected = dot_row_f32(GgmlType::Q8_0, &raw, &x).unwrap();
        let got = dot_row_f32_fast(GgmlType::Q8_0, &raw, &x).unwrap();
        let diff = (got - expected).abs();
        assert!(
            diff <= 1e-4 * expected.abs().max(1.0),
            "Q8_0 dot mismatch: got={got} expected={expected} diff={diff}"
        );
    }

    #[test]
    fn dot_and_mul_f32_fast_match_scalar() {
        for n in [15usize, 16, 256, 263] {
            let a = pseudo_rand_f32(n, 11 + n as u64);
            let b = pseudo_rand_f32(n, 29 + n as u64);
            let exp_dot: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
            let got_dot = dot_f32_fast(&a, &b);
            assert!((got_dot - exp_dot).abs() <= 1e-4 * exp_dot.abs().max(1.0));
            let mut got_mul = vec![0.0f32; n];
            mul_f32_fast(&a, &b, &mut got_mul);
            for i in 0..n {
                assert_eq!(got_mul[i], a[i] * b[i]);
            }
        }
    }
}
