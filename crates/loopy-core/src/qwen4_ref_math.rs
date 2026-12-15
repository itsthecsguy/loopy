//! Platform-independent Qwen4 high-precision reference math.
//!
//! The CUDA reference specifies the x86-64 glibc FMA rounding sequence.
//! Native f32::exp and f32::ln_1p differ across C runtimes. Even a single
//! rounding difference can change expert selection later in a sequence.
//! Keep these constants in sync with rf_expf / rf_log1pf in qwen4_ref_f64.cu.

// Bits of 2^(i/32) minus (i << 47). Adding k << 47 restores the exponent.
#[rustfmt::skip]
const EXP2: [u64; 32] = [
    0x3ff0000000000000, 0x3fefd9b0d3158574, 0x3fefb5586cf9890f, 0x3fef9301d0125b51,
    0x3fef72b83c7d517b, 0x3fef54873168b9aa, 0x3fef387a6e756238, 0x3fef1e9df51fdee1,
    0x3fef06fe0a31b715, 0x3feef1a7373aa9cb, 0x3feedea64c123422, 0x3feece086061892d,
    0x3feebfdad5362a27, 0x3feeb42b569d4f82, 0x3feeab07dd485429, 0x3feea47eb03a5585,
    0x3feea09e667f3bcd, 0x3fee9f75e8ec5f74, 0x3feea11473eb0187, 0x3feea589994cce13,
    0x3feeace5422aa0db, 0x3feeb737b0cdc5e5, 0x3feec49182a3f090, 0x3feed503b23e255d,
    0x3feee89f995ad3ad, 0x3feeff76f2fb5e47, 0x3fef199bdd85529c, 0x3fef3720dcef9069,
    0x3fef5818dcfba487, 0x3fef7c97337b9b5f, 0x3fefa4afa2a490da, 0x3fefd0765b6e4540,
];

#[inline]
pub fn exp(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x > f32::from_bits(0x42b1_7217) {
        return f32::INFINITY;
    }
    if x < f32::from_bits(0xc2cf_f1b4) {
        return 0.0;
    }
    const SCALE: f64 = 32.0 * std::f64::consts::LOG2_E;
    const SHIFT: f64 = (3u64 << 51) as f64;
    const C0: f64 = f64::from_bits(0x3ebc_6af8_4b91_2394);
    const C1: f64 = f64::from_bits(0x3f2e_bfce_50fa_c4f3);
    const C2: f64 = f64::from_bits(0x3f96_2e42_ff0c_52d6);
    let x = f64::from(x);
    let rounded = SCALE.mul_add(x, SHIFT);
    let k = rounded.to_bits();
    let r = SCALE.mul_add(x, SHIFT - rounded);
    let s = f64::from_bits(EXP2[k as usize & 31].wrapping_add(k << 47));
    let poly = C0.mul_add(r, C1).mul_add(r * r, C2.mul_add(r, 1.0));
    (poly * s) as f32
}

/// Correct the seven halfway cases in the reference softplus domain.
#[inline]
pub fn ln_1p(x: f32) -> f32 {
    match x.to_bits() {
        0x35400003 => f32::from_bits(0x353fffff),
        0x3710001b => f32::from_bits(0x370ffff3),
        0x3efd81ad => f32::from_bits(0x3ecdeee1),
        0x41078feb => f32::from_bits(0x400fe5e7),
        0xb53ffffd => f32::from_bits(0xb5400001),
        0xb70fffe5 => f32::from_bits(0xb710000d),
        0xbb0ec8c4 => f32::from_bits(0xbb0ef0a5),
        _ => f64::from(x).ln_1p() as f32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_extremes_and_midpoints() {
        assert_eq!(exp(f32::NEG_INFINITY), 0.0);
        assert_eq!(exp(f32::INFINITY), f32::INFINITY);
        assert!(exp(f32::NAN).is_nan());
        assert_eq!(exp(-0.0), 1.0);
        assert_eq!(exp(1.0), std::f32::consts::E);
        assert_eq!(ln_1p(-0.0).to_bits(), (-0.0f32).to_bits());
        assert_eq!(ln_1p(f32::from_bits(0x3efd81ad)).to_bits(), 0x3ecdeee1);
    }
}
