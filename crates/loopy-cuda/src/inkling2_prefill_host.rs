//! Host mirror of the Inkling 2 fast prefill encoders, MoE plan and scratch arithmetic. Pure
//! functions, no CUDA, so they build and test on every platform.
//!
//! The encoders repeat `kernels/inkling2_prefill_mm.cuh` operation for operation (same f32
//! operations in the same order, no fused multiply-adds), so a test here pins down what the
//! device writes. The tests compare them with f64 references.
//!
//! Activation tiers of the NVFP4 experts (`LOOPY_INKLING2_PREFILL_FP4`):
//! * `int` (default): 16-bit integers per 32-element block, exact integer MMAs against the
//!   weight codes. Error per element at most `amax / 65534`.
//! * `nvfp4`: one E2M1 code per element with a UE4M3 scale per 16 elements and a global f32
//!   scale per row, for the native block-scaled FP4 MMA. Error per element up to one scale step.
//! * `nvfp4x2`: a second FP4 term encodes the residual of the first, two MMAs per step. Error
//!   about a sixth of `nvfp4`'s.

/// Activation tier of the NVFP4 expert GEMMs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fp4Tier {
    Int,
    Nvfp4,
    Nvfp4x2,
}

impl Fp4Tier {
    /// Parses `int`, `nvfp4` or `nvfp4x2` (case does not matter).
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "int" | "int16" | "" => Some(Self::Int),
            "nvfp4" | "fp4" => Some(Self::Nvfp4),
            "nvfp4x2" | "fp4x2" => Some(Self::Nvfp4x2),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Int => "int",
            Self::Nvfp4 => "nvfp4",
            Self::Nvfp4x2 => "nvfp4x2",
        }
    }

    /// FP4 terms per activation (0 for the integer tier).
    pub fn terms(self) -> usize {
        match self {
            Self::Int => 0,
            Self::Nvfp4 => 1,
            Self::Nvfp4x2 => 2,
        }
    }
}

/// Largest UE4M3 scale value. A row's global scale maps its largest block to it.
pub const UE4M3_MAX: f32 = 448.0;

/// E2M1 code of `v` (sign in bit 3), round to nearest, ties to the even code, saturating at 6.
pub fn e2m1_code(v: f32) -> u8 {
    let a = v.abs();
    let c = u8::from(a > 0.25)
        + u8::from(a >= 0.75)
        + u8::from(a > 1.25)
        + u8::from(a >= 1.75)
        + u8::from(a > 2.5)
        + u8::from(a >= 3.5)
        + u8::from(a > 5.0);
    if c != 0 && v < 0.0 {
        c | 8
    } else {
        c
    }
}

/// Value of an E2M1 code.
pub fn e2m1_val(c: u8) -> f32 {
    const MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let m = MAG[(c & 7) as usize];
    if c & 8 != 0 {
        -m
    } else {
        m
    }
}

/// Smallest UE4M3 code whose value is at least `s`, capped at 448 (code 0x7E). 0 for `s <= 0`.
pub fn ue4m3_up(s: f32) -> u8 {
    if s <= 0.0 || s.is_nan() {
        return 0;
    }
    if s >= UE4M3_MAX {
        return 0x7E;
    }
    if s < 0.015625 {
        return (s * 512.0).ceil() as u8;
    }
    let b = s.to_bits();
    let mut e = ((b >> 23) & 0xFF) as i32 - 127;
    let mut m = ((b & 0x7F_FFFF) + 0xF_FFFF) >> 20;
    if m == 8 {
        m = 0;
        e += 1;
    }
    let c = (((e + 7) as u32) << 3) | m;
    c.min(0x7E) as u8
}

/// Value of a UE4M3 code with the hardware decoding (twice GGML's `ue4m3_to_fp32` value).
pub fn ue4m3_val(c: u8) -> f32 {
    let e = ((c >> 3) & 0xF) as u32;
    let m = (c & 7) as u32;
    if e == 0 {
        return m as f32 * 0.001_953_125;
    }
    f32::from_bits(((e + 120) << 23) | (m << 20))
}

/// The byte permute the int tier uses to expand four NVFP4 nibbles (bits 0..15) to four int8
/// values of GGML's doubled E2M1 table. Emulates `__byte_perm` with its 3-bit selectors.
pub fn fp4x4_to_s8(v16: u16) -> [i8; 4] {
    fn perm(x: u32, y: u32, s: u32) -> u32 {
        let bytes = (x as u64) | ((y as u64) << 32);
        let mut r = 0u32;
        for i in 0..4 {
            let sel = (s >> (4 * i)) & 7;
            r |= (((bytes >> (8 * sel)) & 0xFF) as u32) << (8 * i);
        }
        r
    }
    let v = v16 as u32;
    let m = v & 0x7777;
    let pos = perm(0x0302_0100, 0x0C08_0604, m);
    let neg = perm(0xFDFE_FF00, 0xF4F8_FAFC, m);
    let r = perm(pos, neg, 0x3210 | ((v & 0x8888) >> 1));
    r.to_le_bytes().map(|b| b as i8)
}

/// One 32-element block of the INT16 encoding: high bytes, low bytes, scale.
pub fn quantize_int16_block(v: &[f32]) -> ([i8; 32], [u8; 32], f32) {
    assert_eq!(v.len(), 32);
    let amax = v.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let d = amax / 32767.0;
    let id = if amax > 0.0 { 32767.0 / amax } else { 0.0 };
    let mut hi = [0i8; 32];
    let mut lo = [0u8; 32];
    for (k, &x) in v.iter().enumerate() {
        // __float2int_rn rounds half to even, like f32::round_ties_even.
        let q = ((x * id).round_ties_even() as i32).clamp(-32767, 32767);
        hi[k] = (q >> 8) as i8;
        lo[k] = (q & 0xFF) as u8;
    }
    (hi, lo, d)
}

/// Value of one INT16-encoded element.
pub fn int16_val(hi: i8, lo: u8, d: f32) -> f32 {
    (256 * hi as i32 + lo as i32) as f32 * d
}

/// One 32-element block of the single-plane INT8 encoding: s8 values and scale.
pub fn quantize_int8_block(v: &[f32]) -> ([i8; 32], f32) {
    assert_eq!(v.len(), 32);
    let amax = v.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let d = amax / 127.0;
    let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
    let mut q = [0i8; 32];
    for (k, &x) in v.iter().enumerate() {
        q[k] = ((x * id).round_ties_even() as i32).clamp(-127, 127) as i8;
    }
    (q, d)
}

/// Value of one INT8-encoded element.
pub fn int8_val(q: i8, d: f32) -> f32 {
    q as f32 * d
}

/// FP4 encoding of rows: codes packed two per byte (element 2k low nibble), one scale byte per
/// 16 elements, per term.
#[derive(Clone, Debug, Default)]
pub struct Fp4Rows {
    pub q: Vec<u8>,
    pub sc: Vec<u8>,
    pub q2: Vec<u8>,
    pub sc2: Vec<u8>,
    pub g: Vec<f32>,
    pub width: usize,
    pub terms: usize,
}

/// Global scale of a row, as the prep kernel computes it.
pub fn fp4_row_scale(row: &[f32]) -> f32 {
    let amax = row.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    if amax > 0.0 {
        amax / 2688.0
    } else {
        1.0
    }
}

/// Global scale for the SiTU output when its magnitude is bounded by `beta * lb`.
pub fn fp4_situ_scale(beta: f32, lb: f32) -> Option<f32> {
    if beta > 0.0 && lb > 0.0 {
        Some(beta * lb / 2688.0)
    } else {
        None
    }
}

/// Encodes rows of `width` values with one or two FP4 terms. `g[r]` is the global scale of row
/// `r`, or `None` to compute it like the prep kernel.
pub fn quantize_fp4_rows(x: &[f32], width: usize, terms: usize, g: Option<f32>) -> Fp4Rows {
    assert!(width.is_multiple_of(16) && x.len().is_multiple_of(width) && (1..=2).contains(&terms));
    let n = x.len() / width;
    let mut out = Fp4Rows {
        q: vec![0; n * width / 2],
        sc: vec![0; n * width / 16],
        q2: vec![0; if terms == 2 { n * width / 2 } else { 0 }],
        sc2: vec![0; if terms == 2 { n * width / 16 } else { 0 }],
        g: vec![0.0; n],
        width,
        terms,
    };
    for r in 0..n {
        let row = &x[r * width..(r + 1) * width];
        let gs = g.unwrap_or_else(|| fp4_row_scale(row));
        out.g[r] = gs;
        let g6 = gs * 6.0;
        for b in 0..width / 16 {
            let mut v: [f32; 16] = row[b * 16..b * 16 + 16].try_into().unwrap();
            for term in 0..terms {
                let amax = v.iter().fold(0.0f32, |m, x| m.max(x.abs()));
                let sc = ue4m3_up(amax / g6);
                let s = ue4m3_val(sc) * gs;
                let (qv, scv) = if term == 0 { (&mut out.q, &mut out.sc) } else { (&mut out.q2, &mut out.sc2) };
                scv[r * width / 16 + b] = sc;
                for k in 0..16 {
                    let c = if s > 0.0 { e2m1_code(v[k] / s) } else { 0 };
                    qv[r * width / 2 + b * 8 + k / 2] |= c << (4 * (k & 1));
                    v[k] -= e2m1_val(c) * s;
                }
            }
        }
    }
    out
}

/// Decodes `Fp4Rows` back to f32 (all terms).
pub fn dequant_fp4_rows(e: &Fp4Rows) -> Vec<f32> {
    let w = e.width;
    let n = e.g.len();
    let mut out = vec![0.0f32; n * w];
    for r in 0..n {
        for i in 0..w {
            let byte = e.q[r * w / 2 + i / 2];
            let c = (byte >> (4 * (i & 1))) & 0xF;
            let mut v = e2m1_val(c) * ue4m3_val(e.sc[r * w / 16 + i / 16]) * e.g[r];
            if e.terms == 2 {
                let byte = e.q2[r * w / 2 + i / 2];
                let c = (byte >> (4 * (i & 1))) & 0xF;
                v += e2m1_val(c) * ue4m3_val(e.sc2[r * w / 16 + i / 16]) * e.g[r];
            }
            out[r * w + i] = v;
        }
    }
    out
}

/// bf16 bits of `v` rounded to nearest even (finite inputs).
pub fn bf16_rn(v: f32) -> u16 {
    let b = v.to_bits();
    let round = 0x7FFF + ((b >> 16) & 1);
    (b.wrapping_add(round) >> 16) as u16
}

pub fn bf16_val(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// The two bf16 parts the prep kernel writes: `v = hi + lo` up to about 2^-17 relative.
pub fn split_bf16(v: f32) -> (u16, u16) {
    let hi = bf16_rn(v);
    let lo = bf16_rn(v - bf16_val(hi));
    (hi, lo)
}

// ---------------------------------------------------------------------------
// MoE plan
// ---------------------------------------------------------------------------

/// Pairs per tile of each class.
pub const MOE_CLASS_PAIRS: [usize; 4] = [16, 32, 64, 128];

/// Class of a rest tile of `r` pairs (1..=127).
pub fn moe_rest_class(r: usize) -> usize {
    match r {
        0..=16 => 0,
        17..=32 => 1,
        33..=64 => 2,
        _ => 3,
    }
}

/// Tile slots per class that `n` pairs over `n_exp` experts can need. Same formula as
/// `pf_plan_caps` in `inkling2_prefill.cu`.
pub fn moe_plan_caps(n: usize, n_exp: usize) -> [usize; 4] {
    [n_exp.min(n), n_exp.min(n / 17), n_exp.min(n / 33), n / 128 + n_exp.min(n / 65)]
}

/// Tight upper bound on flat uniform-BN tiles needed for `n` pairs over `n_exp` experts.
pub fn moe_plan_uniform_caps(n: usize, n_exp: usize, bn: usize) -> usize {
    if n == 0 || n_exp == 0 || bn == 0 {
        return 0;
    }
    let active_max = n_exp.min(n);
    active_max + (n - active_max) / bn
}

pub const MOE_PLAN_HEADER_BYTES: usize = 64;

/// The plan is reused across chunks. The three arrays after the header are
/// spaced by the selected capacity, even if routing creates very few tiles.
pub fn moe_plan_bytes(pairs: usize, experts: usize) -> usize {
    let legacy: usize = moe_plan_caps(pairs, experts).iter().sum();
    // The smallest supported uniform tile width requires the most slots.
    let uniform = moe_plan_uniform_caps(pairs, experts, 16);
    MOE_PLAN_HEADER_BYTES + 3 * legacy.max(uniform) * size_of::<u32>()
}

/// One tile of the plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeTile {
    pub class: usize,
    pub expert: usize,
    pub p0: usize,
    pub n: usize,
}

/// The tiles the plan kernel writes for these per-expert pair counts, in its order.
pub fn moe_plan_tiles(counts: &[usize]) -> Vec<MoeTile> {
    let mut tiles = Vec::new();
    let mut o = 0usize;
    for (e, &n) in counts.iter().enumerate() {
        let mut i = 0;
        while i + 128 <= n {
            tiles.push(MoeTile { class: 3, expert: e, p0: o + i, n: 128 });
            i += 128;
        }
        let r = n % 128;
        if r != 0 {
            tiles.push(MoeTile { class: moe_rest_class(r), expert: e, p0: o + n - r, n: r });
        }
        o += n;
    }
    tiles
}

// ---------------------------------------------------------------------------
// Scratch arithmetic
// ---------------------------------------------------------------------------

/// Model shape the chunk scratch depends on.
#[derive(Clone, Copy, Debug)]
pub struct PfDims {
    pub d: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub ff: usize,
    pub topk: usize,
    pub n_exp: usize,
    pub rank: usize,
    pub rel_proj: usize,
    pub conv_proj: usize,
    pub n_heads: usize,
    /// Residual buffers of the visit plan.
    pub n_pool: usize,
    /// Attention inputs that need bf16 copies (F32 or BF16 dense attention weights), 0 to 3.
    pub bf16_attn_inputs: usize,
    /// True when MoE expert weights (`ffn_gate_up_exps` / `ffn_down_exps`) use BF16.
    pub bf16_experts: bool,
}

/// Spare bytes per allocation, the same margin the decode engine keeps.
pub const ALLOC_MARGIN: usize = 64;
/// Split-K partial buffer (fixed size, independent of the chunk).
pub const SPLITK_PART_BYTES: usize = 16 << 20;

pub fn int16_act_bytes(rows: usize, k: usize) -> usize {
    2 * rows * k + rows * (k / 32) * 4
}

pub fn fp4_act_bytes(rows: usize, k: usize, terms: usize, per_row_g: bool) -> usize {
    terms * (rows * k / 2 + rows * k / 16) + if per_row_g { rows * 4 } else { 0 }
}

pub fn bf16_pair_bytes(rows: usize, k: usize) -> usize {
    2 * rows * k * 2
}

/// Every scratch buffer of a chunk of `cap` tokens as (label, bytes), without the margin.
/// `inkling2_prefill.rs` allocates exactly these.
pub fn scratch_buffers(m: &PfDims, cap: usize, tier: Fp4Tier) -> Vec<(&'static str, usize)> {
    let pairs = cap * m.topk;
    let f = |rows: usize, w: usize| rows * w * 4;
    let mut v: Vec<(&'static str, usize)> = vec![("ink2pf.tokens", cap * 4)];
    for _ in 0..m.n_pool {
        v.push(("ink2pf.stream", f(cap, m.d)));
    }
    for _ in 0..3 {
        v.push(("ink2pf.mixed", f(cap, m.d)));
        v.push(("ink2pf.u_in", f(cap, m.d)));
    }
    for _ in 0..4 {
        v.push(("ink2pf.msg", f(cap, m.d)));
    }
    v.push(("ink2pf.x_mid", f(cap, m.d)));
    v.push(("ink2pf.ffn_mixed", f(cap, m.d)));
    v.push(("ink2pf.u_ffn", f(cap, m.d)));
    v.push(("ink2pf.q", f(cap, m.q_dim)));
    v.push(("ink2pf.gate", f(cap, m.q_dim)));
    v.push(("ink2pf.k", f(cap, m.kv_dim)));
    v.push(("ink2pf.v", f(cap, m.kv_dim)));
    v.push(("ink2pf.r", f(cap, m.rel_proj)));
    v.push(("ink2pf.sink", f(cap, m.n_heads)));
    v.push(("ink2pf.k_taps", f(cap, m.conv_proj.max(1))));
    v.push(("ink2pf.v_taps", f(cap, m.conv_proj.max(1))));
    v.push(("ink2pf.attn_out", f(cap, m.q_dim)));
    v.push(("ink2pf.wo_out", f(cap, m.d)));
    v.push(("ink2pf.router", f(cap, m.n_exp)));
    v.push(("ink2pf.weight", f(cap, m.topk)));
    v.push(("ink2pf.y", f(pairs, m.d)));
    v.push(("ink2pf.moe_out", f(cap, m.d)));
    v.push(("ink2pf.kc", cap * m.kv_dim * 2));
    v.push(("ink2pf.vc", cap * m.kv_dim * 2));
    v.push(("ink2pf.sel", pairs * 4));
    v.push(("ink2pf.pair_tok", pairs * 4));
    v.push(("ink2pf.slot_pos", pairs * 4));
    v.push(("ink2pf.plan", moe_plan_bytes(pairs, m.n_exp)));
    for _ in 0..3 {
        v.push(("ink2pf.act_in", int16_act_bytes(cap, m.d)));
    }
    v.push(("ink2pf.act_ao", int16_act_bytes(cap, m.q_dim)));
    v.push(("ink2pf.act_mid", int16_act_bytes(pairs, m.ff)));
    if m.bf16_experts {
        v.push(("ink2pf.bf_mid", bf16_pair_bytes(pairs, m.ff)));
    }
    // bf16 copies: the FFN input (router), the controller down input [cur; msg], the
    // controller bottleneck, and the attention inputs of F32 or BF16 dense weights.
    v.push(("ink2pf.bf_ffn", bf16_pair_bytes(cap, m.d)));
    v.push(("ink2pf.bf_ctrl", bf16_pair_bytes(cap, 2 * m.d)));
    v.push(("ink2pf.bf_g", bf16_pair_bytes(cap, m.rank.max(1))));
    for _ in 0..m.bf16_attn_inputs.min(3) {
        v.push(("ink2pf.bf_attn", bf16_pair_bytes(cap, m.d)));
    }
    if tier.terms() > 0 {
        v.push(("ink2pf.fp4_ffn", fp4_act_bytes(cap, m.d, tier.terms(), true)));
        v.push(("ink2pf.fp4_mid", fp4_act_bytes(pairs, m.ff, tier.terms(), false)));
    }
    v.push(("ink2pf.splitk", SPLITK_PART_BYTES));
    v
}

/// Total scratch bytes of a chunk of `cap` tokens, margins included.
pub fn scratch_bytes(m: &PfDims, cap: usize, tier: Fp4Tier) -> usize {
    scratch_buffers(m, cap, tier).iter().map(|(_, b)| b + ALLOC_MARGIN).sum()
}

/// Default tokens per chunk: the largest of 2048, 1024, 512, 256 and 128 whose scratch fits in
/// `avail` bytes, else 64.
pub fn default_chunk(m: &PfDims, tier: Fp4Tier, avail: u64) -> usize {
    for c in [2048usize, 1024, 512, 256, 128] {
        if scratch_bytes(m, c, tier) as u64 <= avail {
            return c;
        }
    }
    64
}

/// Bytes to keep free for the decode engine's growth: the full-attention KV cache up to
/// `max_ctx` positions, its attention scratch, and a fixed margin.
pub fn decode_reserve_bytes(n_full_slots: usize, kv_dim: usize, n_heads: usize, max_ctx: usize) -> u64 {
    let kv = n_full_slots as u64 * max_ctx as u64 * kv_dim as u64 * 2 * 2;
    let attn_scratch = 16u64 * n_heads as u64 * max_ctx as u64 * 4;
    kv + attn_scratch + (1u64 << 30)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn gauss(seed: &mut u64) -> f64 {
        let u1 = lcg(seed).max(1e-300);
        let u2 = lcg(seed);
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    const E2M1: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

    /// Nearest E2M1 magnitude index, ties to the even index, in f64.
    fn e2m1_ref(a: f64) -> usize {
        let a = a.min(6.0);
        let mut best = 0usize;
        for (i, &val) in E2M1.iter().enumerate().skip(1) {
            let db = (a - E2M1[best]).abs();
            let di = (a - val).abs();
            if di < db || (di == db && i % 2 == 0) {
                best = i;
            }
        }
        best
    }

    fn ue4m3_ref(c: u8) -> f64 {
        let e = ((c >> 3) & 0xF) as i32;
        let m = (c & 7) as f64;
        if e == 0 {
            m * 2f64.powi(-9)
        } else {
            (1.0 + m / 8.0) * 2f64.powi(e - 7)
        }
    }

    #[test]
    fn e2m1_matches_nearest_even_reference() {
        for c in 0..16u8 {
            let v = e2m1_val(c);
            let back = e2m1_code(v);
            assert_eq!(e2m1_val(back), v, "code {c}");
        }
        // Every midpoint and dense samples around it.
        let mut seed = 7u64;
        let mut xs: Vec<f32> = vec![0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0, 7.0, 100.0, 0.0];
        for _ in 0..20000 {
            xs.push((lcg(&mut seed) * 14.0 - 7.0) as f32);
        }
        for x in xs {
            let c = e2m1_code(x);
            let want = e2m1_ref(x.abs() as f64);
            assert_eq!((c & 7) as usize, want, "x = {x}");
            if want != 0 {
                assert_eq!(c & 8 != 0, x < 0.0, "sign of {x}");
            } else {
                assert_eq!(c, 0, "zero must be code 0, x = {x}");
            }
        }
    }

    #[test]
    fn ue4m3_up_is_the_smallest_code_not_below() {
        assert_eq!(ue4m3_up(0.0), 0);
        assert_eq!(ue4m3_up(-1.0), 0);
        assert_eq!(ue4m3_up(448.0), 0x7E);
        assert_eq!(ue4m3_up(1e9), 0x7E);
        for c in 0..=0x7Eu8 {
            assert_eq!(ue4m3_val(c) as f64, ue4m3_ref(c), "decode {c:#x}");
            if c > 0 {
                assert_eq!(ue4m3_up(ue4m3_val(c)), c, "exact value of {c:#x}");
            }
        }
        let mut seed = 11u64;
        for _ in 0..50000 {
            let s = (2f64.powf(lcg(&mut seed) * 20.0 - 11.0)) as f32;
            let c = ue4m3_up(s);
            let v = ue4m3_ref(c);
            if (s as f64) < 448.0 {
                assert!(v >= s as f64, "s = {s}, code {c:#x} = {v}");
                if c > 1 {
                    assert!(ue4m3_ref(c - 1) < s as f64, "s = {s}, code {c:#x} not minimal");
                }
            }
        }
    }

    #[test]
    fn nibble_permute_matches_ggml_table() {
        use crate::inkling2_layout::KVALUES_E2M1X2;
        for v in 0..=u16::MAX {
            let got = fp4x4_to_s8(v);
            for (i, &g) in got.iter().enumerate() {
                let code = ((v >> (4 * i)) & 0xF) as usize;
                assert_eq!(g, KVALUES_E2M1X2[code], "v = {v:#06x} element {i}");
            }
        }
    }

    #[test]
    fn hardware_fp4_value_equals_ggml_value() {
        // e2m1 * ue4m3 (hardware) == doubled table * ue4m3_half (GGML) for every code pair.
        use crate::inkling2_layout::{ue4m3_half, KVALUES_E2M1X2};
        for code in 0..16u8 {
            for s in 0..0x7Fu8 {
                let hw = e2m1_val(code) * ue4m3_val(s);
                let gg = KVALUES_E2M1X2[code as usize] as f32 * ue4m3_half(s);
                assert_eq!(hw, gg, "code {code} scale {s:#x}");
            }
        }
    }

    #[test]
    fn kernel_nvfp4_decoding_matches_the_loader_layout() {
        // The GEMMs read element 2k of a sub-block from the low nibble of byte k and multiply
        // e2m1 by the hardware UE4M3 value. The loader's own decoder must agree on every row.
        use crate::inkling2_layout::{dequant_nvfp4_v2_row, sanitize_ue4m3};
        let mut seed = 13u64;
        let cols = 256usize;
        for _ in 0..200 {
            let qs: Vec<u8> = (0..cols / 2).map(|_| (lcg(&mut seed) * 256.0) as u8).collect();
            let sc: Vec<u8> = (0..cols / 16)
                .map(|_| sanitize_ue4m3((lcg(&mut seed) * 256.0) as u8).unwrap_or(0))
                .collect();
            let mut want = vec![0.0f32; cols];
            dequant_nvfp4_v2_row(&qs, &sc, &mut want);
            for c in 0..cols {
                let code = (qs[c / 2] >> (4 * (c & 1))) & 0xF;
                let got = e2m1_val(code) * ue4m3_val(sc[c / 16]);
                assert_eq!(got, want[c], "column {c}");
            }
        }
    }

    #[test]
    fn transposed_controller_weights_feed_the_trans_gemm() {
        // The trans 1 BF16 GEMM computes out[m] = sum_k W[k][m] x[k] over W stored [rank][d].
        // With W from ctrl_to_device_order that is the GGUF product sum_r W_gguf[c][r] g[r].
        use crate::inkling2_layout::ctrl_to_device_order;
        let (d, rank) = (24usize, 5usize);
        let mut seed = 3u64;
        let w_gguf: Vec<f32> = (0..d * rank).map(|_| lcg(&mut seed) as f32 - 0.5).collect();
        let g: Vec<f32> = (0..rank).map(|_| lcg(&mut seed) as f32 - 0.5).collect();
        let w_dev = ctrl_to_device_order(&w_gguf, d, rank);
        for c in 0..d {
            let want: f64 = (0..rank).map(|r| w_gguf[c * rank + r] as f64 * g[r] as f64).sum();
            let got: f64 = (0..rank).map(|r| w_dev[r * d + c] as f64 * g[r] as f64).sum();
            assert_eq!(want, got);
        }
    }

    #[test]
    fn bf16_split_hi_is_exact_for_loader_bf16() {
        // A weight the loader stores as BF16 is exact, so splitting it gives a zero low part.
        use crate::inkling2_layout::{bf16_bits_to_f32, f32_to_bf16_bits};
        let mut seed = 8u64;
        for _ in 0..10000 {
            let v = bf16_val(bf16_rn((gauss(&mut seed) * 3.0) as f32));
            let bits = f32_to_bf16_bits(&[v])[0];
            assert_eq!(bf16_bits_to_f32(bits), v);
            assert_eq!(split_bf16(v), (bits, 0));
        }
    }

    #[test]
    fn int16_block_error_is_half_a_step() {
        let mut seed = 3u64;
        for _ in 0..2000 {
            let scale = 2f64.powf(lcg(&mut seed) * 30.0 - 15.0);
            let v: Vec<f32> = (0..32).map(|_| (gauss(&mut seed) * scale) as f32).collect();
            let (hi, lo, d) = quantize_int16_block(&v);
            let amax = v.iter().fold(0.0f32, |m, x| m.max(x.abs())) as f64;
            for k in 0..32 {
                let q = int16_val(hi[k], lo[k], d) as f64;
                let err = (q - v[k] as f64).abs();
                // Half a step, plus the f32 rounding of the scale and of q * d.
                assert!(err <= amax / 32767.0 * 0.5 + amax * 2f64.powi(-22), "err {err} amax {amax}");
            }
        }
    }

    #[test]
    fn bf16_split_error_is_below_int16() {
        let mut seed = 5u64;
        let mut worst = 0.0f64;
        for _ in 0..100000 {
            let x = (gauss(&mut seed) * 2f64.powf(lcg(&mut seed) * 40.0 - 20.0)) as f32;
            let (h, l) = split_bf16(x);
            let back = bf16_val(h) as f64 + bf16_val(l) as f64;
            if x != 0.0 {
                worst = worst.max(((back - x as f64) / x as f64).abs());
            }
        }
        // 2^-16 is the relative step of the int16 path at the block maximum.
        assert!(worst <= 2f64.powi(-16), "worst relative error {worst}");
    }

    /// f64 dot products of random weight rows with original and encoded activations.
    fn dot_errors(terms: usize) -> (f64, f64) {
        let width = 2304;
        let rows = 16;
        let mut seed = 99u64 + terms as u64;
        let x: Vec<f32> = (0..rows * width)
            .map(|i| {
                // Rows with very different magnitudes and a few outliers, like hidden states.
                let r = i / width;
                let mag = 2f64.powi(r as i32 - 8);
                let out = if i % 397 == 0 { 20.0 } else { 1.0 };
                (gauss(&mut seed) * mag * out) as f32
            })
            .collect();
        let w: Vec<f64> = (0..width).map(|_| gauss(&mut seed)).collect();
        let deq: Vec<f32> = match terms {
            0 => {
                let mut out = vec![0.0f32; x.len()];
                for b in 0..x.len() / 32 {
                    let (hi, lo, d) = quantize_int16_block(&x[b * 32..b * 32 + 32]);
                    for k in 0..32 {
                        out[b * 32 + k] = int16_val(hi[k], lo[k], d);
                    }
                }
                out
            }
            t => dequant_fp4_rows(&quantize_fp4_rows(&x, width, t, None)),
        };
        let mut worst = 0.0f64;
        let mut sum = 0.0f64;
        for r in 0..rows {
            let exact: f64 = (0..width).map(|i| w[i] * x[r * width + i] as f64).sum();
            let got: f64 = (0..width).map(|i| w[i] * deq[r * width + i] as f64).sum();
            let norm: f64 = (0..width).map(|i| (w[i] * x[r * width + i] as f64).powi(2)).sum::<f64>().sqrt();
            let rel = (got - exact).abs() / norm;
            worst = worst.max(rel);
            sum += rel;
        }
        (worst, sum / rows as f64)
    }

    #[test]
    fn activation_tiers_against_f64() {
        let (int_worst, int_mean) = dot_errors(0);
        let (x2_worst, x2_mean) = dot_errors(2);
        let (x1_worst, x1_mean) = dot_errors(1);
        eprintln!(
            "relative dot error worst/mean: int16 {int_worst:.2e}/{int_mean:.2e}, \
             nvfp4x2 {x2_worst:.2e}/{x2_mean:.2e}, nvfp4 {x1_worst:.2e}/{x1_mean:.2e}"
        );
        // Errors are relative to the L2 norm of the products, so they read like a relative RMS
        // error per element. E2M1 with a per-16 scale is about 10 percent per element.
        assert!(int_worst < 1e-4 && int_mean < 5e-5, "int16 {int_worst} {int_mean}");
        assert!(x2_worst < 5e-2 && x2_mean < 2.5e-2, "nvfp4x2 {x2_worst} {x2_mean}");
        assert!(x1_worst < 3.5e-1 && x1_mean < 1.5e-1, "nvfp4 {x1_worst} {x1_mean}");
        assert!(int_worst < x2_worst && x2_mean < x1_mean / 3.0, "tiers out of order");
    }

    #[test]
    fn fp4_elements_stay_within_one_scale_step() {
        let mut seed = 21u64;
        let width = 256;
        let x: Vec<f32> = (0..width * 8).map(|_| (gauss(&mut seed) * 3.0) as f32).collect();
        for terms in 1..=2 {
            let e = quantize_fp4_rows(&x, width, terms, None);
            let deq = dequant_fp4_rows(&e);
            for r in 0..8 {
                for b in 0..width / 16 {
                    let last_sc = if terms == 1 { e.sc[r * width / 16 + b] } else { e.sc2[r * width / 16 + b] };
                    let step = ue4m3_val(last_sc) as f64 * e.g[r] as f64;
                    for k in 0..16 {
                        let i = r * width + b * 16 + k;
                        let err = (deq[i] as f64 - x[i] as f64).abs();
                        // Round to nearest E2M1 is off by at most 1 (between 4 and 6) times the
                        // effective scale, plus f32 rounding.
                        assert!(err <= step * 1.0001 + 1e-6, "terms {terms} err {err} step {step}");
                    }
                }
            }
        }
    }

    #[test]
    fn fp4_situ_scale_bounds_the_activation() {
        let g = fp4_situ_scale(4.0, 25.0).unwrap();
        // The largest SiTU output maps to the largest scale.
        assert_eq!(ue4m3_up(100.0 / (g * 6.0)), 0x7E);
        assert!(fp4_situ_scale(4.0, 0.0).is_none());
    }

    #[test]
    fn moe_plan_covers_every_pair_within_caps() {
        let mut seed = 42u64;
        for trial in 0..400 {
            let n_exp = [8usize, 64, 128, 256][trial % 4];
            let mut counts = vec![0usize; n_exp];
            let n_pairs = 1 + (lcg(&mut seed) * 20000.0) as usize;
            // Skewed routing: some experts get most pairs.
            for _ in 0..n_pairs {
                let u = lcg(&mut seed);
                let e = ((u * u * u) * n_exp as f64) as usize % n_exp;
                counts[e] += 1;
            }
            let tiles = moe_plan_tiles(&counts);
            let caps = moe_plan_caps(n_pairs, n_exp);
            let mut per_class = [0usize; 4];
            let mut covered = vec![0u8; n_pairs];
            for t in &tiles {
                per_class[t.class] += 1;
                assert!(t.n >= 1 && t.n <= MOE_CLASS_PAIRS[t.class]);
                if t.class > 0 && t.n != 128 {
                    assert!(t.n > MOE_CLASS_PAIRS[t.class - 1], "rest tile {t:?} in a class too large");
                }
                for slot in covered.iter_mut().skip(t.p0).take(t.n) {
                    *slot += 1;
                }
            }
            assert!(covered.iter().all(|&c| c == 1), "every pair exactly once");
            for c in 0..4 {
                assert!(per_class[c] <= caps[c], "class {c}: {} tiles, cap {}", per_class[c], caps[c]);
            }
        }
    }

    #[test]
    fn moe_plan_caps_are_tight_for_even_routing() {
        // 2048 tokens, top 8, 128 experts with 128 pairs each: 128 full tiles of class 3.
        let counts = vec![128usize; 128];
        let tiles = moe_plan_tiles(&counts);
        assert_eq!(tiles.len(), 128);
        assert!(tiles.iter().all(|t| t.class == 3 && t.n == 128));
        let caps = moe_plan_caps(16384, 128);
        assert_eq!(caps, [128, 128, 128, 128 + 128]);
    }

    fn mini_dims() -> PfDims {
        PfDims {
            d: 2304,
            q_dim: 3072,
            kv_dim: 1024,
            ff: 1152,
            topk: 8,
            n_exp: 128,
            rank: 64,
            rel_proj: 24 * 16,
            conv_proj: 4 * 8,
            n_heads: 24,
            n_pool: 12,
            bf16_attn_inputs: 0,
            bf16_experts: false,
        }
    }

    #[test]
    fn scratch_budget_of_inkling2_mini() {
        let m = mini_dims();
        for tier in [Fp4Tier::Int, Fp4Tier::Nvfp4, Fp4Tier::Nvfp4x2] {
            let b2048 = scratch_bytes(&m, 2048, tier);
            let b1024 = scratch_bytes(&m, 1024, tier);
            let per_token = (b2048 - b1024) as f64 / 1024.0;
            eprintln!(
                "{}: {:.1} MiB at 2048 tokens, {:.0} KiB per token",
                tier.name(),
                b2048 as f64 / (1 << 20) as f64,
                per_token / 1024.0
            );
            // About 0.37 MB per token with a 12-buffer pool: under 1 GiB at 2048.
            assert!(b2048 < 1 << 30, "{b2048}");
        }
        // No f32 gate/up buffer: the SiTU epilogue writes the down GEMM input directly.
        let names: Vec<&str> = scratch_buffers(&m, 64, Fp4Tier::Int).iter().map(|e| e.0).collect();
        assert!(!names.contains(&"ink2pf.gate_up"));
    }

    #[test]
    fn default_chunk_fits_a_32_gb_card() {
        let m = mini_dims();
        let gib = 1u64 << 30;
        // 32 GB card with 17.7 GB of weights and 1 GiB of decode buffers. The reserve holds a
        // 32k context in 12 full-attention slots (more than the 8 of Mini) and a 1 GiB margin.
        let free = 32 * gib - (177 * gib) / 10 - gib;
        let reserve = decode_reserve_bytes(4 * 3, 1024, 24, 32768);
        let avail = free.saturating_sub(reserve);
        assert_eq!(default_chunk(&m, Fp4Tier::Int, avail), 2048);
        assert_eq!(default_chunk(&m, Fp4Tier::Nvfp4x2, avail), 2048);
        // A nearly full card falls back to smaller chunks.
        let small = scratch_bytes(&m, 300, Fp4Tier::Int) as u64;
        assert_eq!(default_chunk(&m, Fp4Tier::Int, small), 256);
        assert_eq!(default_chunk(&m, Fp4Tier::Int, 0), 64);
    }

    #[test]
    fn tier_names_parse() {
        assert_eq!(Fp4Tier::parse("int"), Some(Fp4Tier::Int));
        assert_eq!(Fp4Tier::parse("NVFP4"), Some(Fp4Tier::Nvfp4));
        assert_eq!(Fp4Tier::parse("nvfp4x2"), Some(Fp4Tier::Nvfp4x2));
        assert_eq!(Fp4Tier::parse("fp8"), None);
    }

    #[test]
    fn int8_block_dot_matches_within_half_lsb() {
        let mut w = [0i8; 32];
        let mut x = [0.0f32; 32];
        for i in 0..32 {
            w[i] = ((i as i32 * 23) % 200 - 100) as i8;
            x[i] = ((i as f32) * 0.37 - 5.2).sin() * 2.5;
        }
        let (q, d) = quantize_int8_block(&x);
        let ref_dot: f64 = w.iter().zip(x.iter()).map(|(&a, &b)| a as f64 * b as f64).sum();
        let q_dot: f64 = (w.iter().zip(q.iter()).map(|(&a, &b)| a as i32 * b as i32).sum::<i32>()) as f64 * d as f64;
        let max_err = (w.iter().map(|&a| (a as f64).abs()).sum::<f64>()) * 0.5 * d as f64;
        assert!((ref_dot - q_dot).abs() <= max_err * 1.001, "dot err {} vs bound {}", (ref_dot - q_dot).abs(), max_err);
        for (&qi, &xi) in q.iter().zip(x.iter()) {
            assert!((int8_val(qi, d) - xi).abs() <= 0.55 * d + 1e-6);
        }
    }

    #[test]
    fn plan_allocation_covers_all_chunk_sizes_and_widths() {
        let m = mini_dims();
        let mut previous = 0;
        for tokens in 1..=8192 {
            let pairs = tokens * m.topk;
            let bytes = moe_plan_bytes(pairs, m.n_exp);
            assert!(bytes >= previous);
            previous = bytes;
            let legacy = moe_plan_caps(pairs, m.n_exp).iter().sum::<usize>();
            assert!(bytes >= 64 + 12 * legacy);
            for bn in [16, 32, 64, 128] {
                let tiles = moe_plan_uniform_caps(pairs, m.n_exp, bn);
                assert!(bytes >= 64 + 12 * tiles, "tokens={tokens}, bn={bn}");
            }
        }
        assert_eq!(moe_plan_bytes(2048 * m.topk, m.n_exp), 13_792);
        assert!(scratch_buffers(&m, 2048, Fp4Tier::Int).contains(&("ink2pf.plan", 13_792)));
    }

    #[test]
    fn uniform_moe_plan_cap_covers_skewed_counts() {
        for bn in [16usize, 32, 64, 128] {
            for (n_pairs, n_exp) in [(64usize, 4usize), (66, 2), (1024, 128), (4096, 128), (16384, 128)] {
                let cap = moe_plan_uniform_caps(n_pairs, n_exp, bn);
                let mut counts = vec![0usize; n_exp];
                for p in 0..n_pairs {
                    let e = ((p * p + 7 * p) % n_exp).min(n_exp - 1);
                    counts[e] += 1;
                }
                let tiles_needed: usize = counts.iter().map(|&c| if c == 0 { 0 } else { c.div_ceil(bn) }).sum();
                assert!(tiles_needed <= cap, "bn={bn} n={n_pairs} exp={n_exp}: need {tiles_needed} > cap {cap}");
            }
        }
    }
}
