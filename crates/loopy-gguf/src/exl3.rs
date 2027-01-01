//! EXL3 procedural trellis (`mul1` codebook, 128-point Walsh-Hadamard rotations, rates
//! `K1.5..K6`) and `HAD128_IQ2_XXS` embedding format support.
//!
//! Wire layout (strip-major, 0% bloat, unrotated MSB-first `u32` rings):
//! - `u32[N / 128][K / 256][strip = 0..8][ks = 0..16][word = 0..4 * k2]`
//!   where `k2 = 2 * rate ∈ {3, 4, 5, 6, 7, 8, 9, 10, 12}` (`K1.5..K6`).
//! - Each `16x16` tile occupies `4 * k2` `u32` words = `16 * k2` bytes (always 16B aligned).
//! - Each 128-row output block `rb = 0..N/128` is contiguous in memory.
//! - Linear transform: `x_rot = H_128(x * su)`, `y_rot = x_rot @ hatW^T`, `y = H_128(y_rot) * sv`
//!   (i.e. `W_eff = diag(sv) * H_128 * hatW * H_128 * diag(su)`), where `H_128` is the
//!   orthonormal 128-point Sylvester Walsh-Hadamard matrix scaled by `1 / sqrt(128)`.
//! - `HAD128_IQ2_XXS` row decode: `v = dequantize_row_iq2_xxs(row)`, `v_rot = H_128(v)`,
//!   `out = v_rot * had128_su`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use half::f16;
use serde::{Deserialize, Serialize};

use crate::error::{GgufError, Result};
use crate::quant::{dequantize_row, dequantize_row_iq2_xxs, GgmlType};
use crate::safetensors::ShardedSafetensors;

/// Edge length of one EXL3 trellis tile (`16x16` = 256 weights).
pub const EXL3_TILE: usize = 16;
/// Output-row block size matching one 128-point output Hadamard block (`8` tiles of 16 rows).
pub const EXL3_ROWS: usize = 128;
/// Input-column chunk size matching two 128-point input Hadamard blocks (`16` tiles of 16 cols).
pub const EXL3_CHUNK_K: usize = 256;
/// Walsh-Hadamard block size for EXL3 and `HAD128_IQ2_XXS`.
pub const EXL3_HADAMARD_BLOCK: usize = 128;

/// ExLlamaV3 `mul1` procedural codebook hash multiplier (`2212286765`).
pub const EXL3_MUL1_MULT: u32 = 0x83DC_D12D;
/// FP16 bit pattern for `1024.0` added to the 4-byte sum (`0..=1020`) to form `half(1024 + bs)`.
pub const EXL3_MUL1_BYTESUM_BIAS: u32 = 0x6400;
/// FP16 bit pattern for `k_inv = 0.00676727294921875` (`≈ 1/147.7`).
pub const EXL3_MUL1_K_INV_F16_BITS: u16 = 0x1EEE;
/// FP16 bit pattern for `k_bias = -10.3828125` (`≈ -10.39`).
pub const EXL3_MUL1_K_BIAS_F16_BITS: u16 = 0xC931;
/// Exact FP32 constant `1 / sqrt(128)` matching `ora-vllm` (`__uint_as_float(0x3DB504F3u)`).
pub const EXL3_INV_SQRT_128_F32: f32 = f32::from_bits(0x3DB5_04F3);

/// Supported EXL3 trellis bitrates (`k2 = 2 * rate`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Exl3Rate {
    K1_5 = 3,
    K2 = 4,
    K2_5 = 5,
    K3 = 6,
    K3_5 = 7,
    K4 = 8,
    K4_5 = 9,
    K5 = 10,
    K6 = 12,
}

impl Exl3Rate {
    pub const ALL: [Self; 9] = [
        Self::K1_5,
        Self::K2,
        Self::K2_5,
        Self::K3,
        Self::K3_5,
        Self::K4,
        Self::K4_5,
        Self::K5,
        Self::K6,
    ];

    /// Twice the bitrate (`k2 = 2 * rate ∈ {3, 4, 5, 6, 7, 8, 9, 10, 12}`).
    #[inline]
    pub const fn k2(self) -> usize {
        self as u8 as usize
    }

    /// Parses `k2 = 2 * rate` into an [`Exl3Rate`].
    #[inline]
    pub const fn from_k2(k2: usize) -> Option<Self> {
        match k2 {
            3 => Some(Self::K1_5),
            4 => Some(Self::K2),
            5 => Some(Self::K2_5),
            6 => Some(Self::K3),
            7 => Some(Self::K3_5),
            8 => Some(Self::K4),
            9 => Some(Self::K4_5),
            10 => Some(Self::K5),
            12 => Some(Self::K6),
            _ => None,
        }
    }

    /// Parses a rate label such as `"K1.5"`, `"K2"`, `"K2.5:mul1"`, `"K3.5"`, `"K4"`, `"K4.5"`, `"K5"`, `"K6"`.
    pub fn from_label(label: &str) -> Option<Self> {
        let stem = label.split(':').next()?;
        match stem {
            "K1.5" | "1.5" => Some(Self::K1_5),
            "K2" | "K2.0" | "2" | "2.0" => Some(Self::K2),
            "K2.5" | "2.5" => Some(Self::K2_5),
            "K3" | "K3.0" | "3" | "3.0" => Some(Self::K3),
            "K3.5" | "3.5" => Some(Self::K3_5),
            "K4" | "K4.0" | "4" | "4.0" => Some(Self::K4),
            "K4.5" | "4.5" => Some(Self::K4_5),
            "K5" | "K5.0" | "5" | "5.0" => Some(Self::K5),
            "K6" | "K6.0" | "6" | "6.0" => Some(Self::K6),
            _ => None,
        }
    }

    /// Resolves a rate from `ora-vllm` `quantization_config` fields `(b_dtype, qtip_half_rate)`.
    pub fn from_ora_config(b_dtype: &str, half_rate: bool) -> Option<Self> {
        let base_bits: usize = b_dtype.strip_prefix("uint")?.parse().ok()?;
        let k2 = base_bits * 2 + usize::from(half_rate);
        Self::from_k2(k2)
    }

    /// Floating-point bits per weight (`1.5, 2.0, 2.5, 3.0, 3.5, 4.0`).
    #[inline]
    pub const fn rate_f32(self) -> f32 {
        (self.k2() as f32) * 0.5
    }

    /// Integer floor of bitrate (`floor(rate) = k2 / 2 ∈ {1, 2, 2, 3, 3, 4}`).
    /// This is the exact bit rotation count used by `ora-vllm` canonical humming wire.
    #[inline]
    pub const fn rate_int(self) -> usize {
        self.k2() / 2
    }

    #[inline]
    pub const fn is_fractional(self) -> bool {
        (self.k2() & 1) == 1
    }

    /// Number of `u32` words per `16x16` trellis tile (`4 * k2`).
    #[inline]
    pub const fn words_per_tile(self) -> usize {
        4 * self.k2()
    }

    /// Number of `u16` words per `16x16` trellis tile (`8 * k2`).
    #[inline]
    pub const fn u16_words_per_tile(self) -> usize {
        8 * self.k2()
    }

    /// Byte size of one `16x16` trellis tile (`16 * k2`, always a multiple of 16 bytes).
    #[inline]
    pub const fn tile_bytes(self) -> usize {
        16 * self.k2()
    }

    /// Number of `u32` words in one `(128 rows x 256 cols)` strip-major chunk (`512 * k2`).
    #[inline]
    pub const fn chunk_words(self) -> usize {
        512 * self.k2()
    }

    /// Exact byte size of a `[rows, cols]` EXL3 wire buffer (`rows % 128 == 0`, `cols % 256 == 0`).
    pub fn wire_bytes(self, rows: usize, cols: usize) -> Result<usize> {
        validate_exl3_dims(rows, cols)?;
        rows.checked_mul(cols)
            .and_then(|n| n.checked_mul(self.k2()))
            .map(|bits_x2| bits_x2 / 16)
            .ok_or_else(|| GgufError::BufferSizeMismatch("EXL3 wire byte size overflow".into()))
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::K1_5 => "K1.5",
            Self::K2 => "K2",
            Self::K2_5 => "K2.5",
            Self::K3 => "K3",
            Self::K3_5 => "K3.5",
            Self::K4 => "K4",
            Self::K4_5 => "K4.5",
            Self::K5 => "K5",
            Self::K6 => "K6",
        }
    }
}

#[inline]
fn validate_exl3_dims(rows: usize, cols: usize) -> Result<()> {
    if rows == 0 || !rows.is_multiple_of(EXL3_ROWS) {
        return Err(GgufError::BufferSizeMismatch(format!(
            "EXL3 rows={rows} must be a positive multiple of {EXL3_ROWS}"
        )));
    }
    if cols == 0 || !cols.is_multiple_of(EXL3_CHUNK_K) {
        return Err(GgufError::BufferSizeMismatch(format!(
            "EXL3 cols={cols} must be a positive multiple of {EXL3_CHUNK_K}"
        )));
    }
    Ok(())
}

/// Decodes one 16-bit EXL3 trellis state through the `mul1` procedural codebook to FP16.
///
/// Matches ExLlamaV3 / `ora-vllm` CUDA `__dp4a` + `__hfma2` bit-for-bit across all 65,536 states.
#[inline]
pub fn exl3_mul1_decode_f16(state: u16) -> f16 {
    let x = (state as u32).wrapping_mul(EXL3_MUL1_MULT);
    let bs = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + (x >> 24);
    let h = f16::from_bits((EXL3_MUL1_BYTESUM_BIAS + bs) as u16).to_f64();
    let k_inv = f16::from_bits(EXL3_MUL1_K_INV_F16_BITS).to_f64();
    let k_bias = f16::from_bits(EXL3_MUL1_K_BIAS_F16_BITS).to_f64();
    f16::from_f64(h * k_inv + k_bias)
}

/// Decodes one 16-bit EXL3 trellis state through the `mul1` codebook and returns FP32.
#[inline]
pub fn exl3_mul1_decode_f32(state: u16) -> f32 {
    exl3_mul1_decode_f16(state).to_f32()
}

/// Lazily initialized 65,536-entry `mul1` FP16 decode LUT for fast CPU reference decoding.
pub fn exl3_mul1_lut_f16() -> &'static [f16; 65536] {
    static LUT: OnceLock<Box<[f16; 65536]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = vec![f16::ZERO; 65536].into_boxed_slice();
        for (s, slot) in table.iter_mut().enumerate() {
            *slot = exl3_mul1_decode_f16(s as u16);
        }
        table.try_into().expect("65536 entries")
    })
}

/// In-place orthonormal 128-point Sylvester Walsh-Hadamard transform (`H_128 / sqrt(128)`).
///
/// Self-inverse (`fwht128(fwht128(x)) == x` up to FP32 rounding) and matches `ora-vllm`
/// `fwht128_8x16_ex` / `fwht128_4x32_ex`.
pub fn fwht128_block_inplace(x: &mut [f32; EXL3_HADAMARD_BLOCK]) {
    let mut h = 1usize;
    while h < EXL3_HADAMARD_BLOCK {
        let step = h * 2;
        let mut i = 0usize;
        while i < EXL3_HADAMARD_BLOCK {
            for j in 0..h {
                let a = x[i + j];
                let b = x[i + j + h];
                x[i + j] = a + b;
                x[i + j + h] = a - b;
            }
            i += step;
        }
        h = step;
    }
    for v in x.iter_mut() {
        *v *= EXL3_INV_SQRT_128_F32;
    }
}

/// Applies [`fwht128_block_inplace`] to every contiguous 128-element block of `x`.
pub fn fwht128_inplace(x: &mut [f32]) -> Result<()> {
    if !x.len().is_multiple_of(EXL3_HADAMARD_BLOCK) {
        return Err(GgufError::BufferSizeMismatch(format!(
            "FWHT128 length {} is not a multiple of {EXL3_HADAMARD_BLOCK}",
            x.len()
        )));
    }
    for arr in x.as_chunks_mut::<EXL3_HADAMARD_BLOCK>().0 {
        fwht128_block_inplace(arr);
    }
    Ok(())
}

/// Packs 256 16-bit trellis states (in bit-stream / MMA `m16n8k16` order `i = 0..256`) into one
/// unrotated MSB-first `u32[4 * k2]` EXL3 tile ring.
///
/// The states must be mutually consistent along the trellis overlap (i.e. each state `i`'s top
/// `16 - D(i)` bits match the bottom bits of the preceding state `i - 1`, wrapping around the ring),
/// where `D(i) = k2 / 2` for even `i` and `D(i) = (k2 + 1) / 2` for odd `i`.
/// Only the newest `D(i)` LSBs of each `states[i]` are emitted into the ring.
pub fn pack_exl3_tile_from_states(states: &[u16; 256], rate: Exl3Rate, dst_u32: &mut [u32]) {
    let k2 = rate.k2();
    let tile_words = rate.words_per_tile();
    assert_eq!(
        dst_u32.len(),
        tile_words,
        "dst_u32 len {} != expected {tile_words}",
        dst_u32.len()
    );
    dst_u32.fill(0);
    let ka = k2 >> 1;
    let kb = (k2 + 1) >> 1;
    let mut bit_cursor = 0usize;
    for (i, &st) in states.iter().enumerate() {
        let width = if (i & 1) == 0 { ka } else { kb };
        for b in 0..width {
            let bit = ((st as u32) >> (width - 1 - b)) & 1;
            let pos = bit_cursor + b;
            dst_u32[pos >> 5] |= bit << (31 - (pos & 31));
        }
        bit_cursor += width;
    }
}

/// Converts a single `16x16` tile from `ora-vllm` canonical humming rotated `u16[8 * k2]` words
/// into unrotated MSB-first `u32[4 * k2]` wire words.
#[inline]
pub fn unrotate_ora_humming_tile(src_tile_le_bytes: &[u8], rate: Exl3Rate, dst_tile_le_bytes: &mut [u8]) {
    let w16 = rate.u16_words_per_tile();
    let tile_words = rate.words_per_tile();
    let r_int = rate.rate_int();
    let shift_l = 16 - r_int;

    let mut raw = [0u16; 96]; // max w16 = 8 * 12 = 96
    for j in 0..w16 {
        raw[j] = u16::from_le_bytes([src_tile_le_bytes[2 * j], src_tile_le_bytes[2 * j + 1]]);
    }
    let mut unrot = [0u16; 96];
    for j in 0..w16 {
        let nxt = if j + 1 == w16 { raw[0] } else { raw[j + 1] };
        unrot[j] = (raw[j] << shift_l) | (nxt >> r_int);
    }
    for p in 0..tile_words {
        let word = ((unrot[2 * p] as u32) << 16) | (unrot[2 * p + 1] as u32);
        dst_tile_le_bytes[4 * p..4 * p + 4].copy_from_slice(&word.to_le_bytes());
    }
}

/// Converts `ora-vllm` canonical 2D humming EXL3 `I32 [K/16, (N*k2)/4]` bytes into strip-major
/// unrotated exact-wire `u32[N/128][K/256][8][16][4*k2]` inside preallocated `dst`.
pub fn pack_exl3_from_ora_humming_into(
    src_i32_le: &[u8],
    rows: usize,
    cols: usize,
    rate: Exl3Rate,
    dst: &mut [u8],
) -> Result<()> {
    let expected = rate.wire_bytes(rows, cols)?;
    if src_i32_le.len() != expected {
        return Err(GgufError::BufferSizeMismatch(format!(
            "ora humming EXL3 src len {} != expected {expected} for ({rows}x{cols}, {})",
            src_i32_le.len(),
            rate.label()
        )));
    }
    if dst.len() != expected {
        return Err(GgufError::BufferSizeMismatch(format!(
            "EXL3 dst len {} != expected {expected}",
            dst.len()
        )));
    }
    let k16 = cols / EXL3_TILE;
    let n16 = rows / EXL3_TILE;
    let kb_total = cols / EXL3_CHUNK_K;
    let tile_bytes = rate.tile_bytes();

    for ki in 0..k16 {
        let kb = ki / 16;
        let ks = ki % 16;
        for ni in 0..n16 {
            let rb = ni / 8;
            let strip = ni % 8;
            let src_off = (ki * n16 + ni) * tile_bytes;
            let dst_off = (((rb * kb_total + kb) * 8 + strip) * 16 + ks) * tile_bytes;
            unrotate_ora_humming_tile(
                &src_i32_le[src_off..src_off + tile_bytes],
                rate,
                &mut dst[dst_off..dst_off + tile_bytes],
            );
        }
    }
    Ok(())
}

/// Allocates and converts `ora-vllm` canonical 2D humming EXL3 bytes into strip-major exact-wire.
pub fn pack_exl3_from_ora_humming(
    src_i32_le: &[u8],
    rows: usize,
    cols: usize,
    rate: Exl3Rate,
) -> Result<Vec<u8>> {
    let expected = rate.wire_bytes(rows, cols)?;
    let mut dst = vec![0u8; expected];
    pack_exl3_from_ora_humming_into(src_i32_le, rows, cols, rate, &mut dst)?;
    Ok(dst)
}

/// Converts native ExLlamaV3 `.trellis` `I16 [K/16, N/16, 8*k2]` bytes into strip-major
/// unrotated exact-wire `u32[N/128][K/256][8][16][4*k2]` inside preallocated `dst`.
pub fn pack_exl3_from_native_trellis_into(
    src_i16_le: &[u8],
    rows: usize,
    cols: usize,
    rate: Exl3Rate,
    dst: &mut [u8],
) -> Result<()> {
    let expected = rate.wire_bytes(rows, cols)?;
    if src_i16_le.len() != expected {
        return Err(GgufError::BufferSizeMismatch(format!(
            "native EXL3 trellis src len {} != expected {expected} for ({rows}x{cols}, {})",
            src_i16_le.len(),
            rate.label()
        )));
    }
    if dst.len() != expected {
        return Err(GgufError::BufferSizeMismatch(format!(
            "EXL3 dst len {} != expected {expected}",
            dst.len()
        )));
    }
    let k16 = cols / EXL3_TILE;
    let n16 = rows / EXL3_TILE;
    let kb_total = cols / EXL3_CHUNK_K;
    let tile_bytes = rate.tile_bytes();

    for ki in 0..k16 {
        let kb = ki / 16;
        let ks = ki % 16;
        for ni in 0..n16 {
            let rb = ni / 8;
            let strip = ni % 8;
            let src_off = (ki * n16 + ni) * tile_bytes;
            let dst_off = (((rb * kb_total + kb) * 8 + strip) * 16 + ks) * tile_bytes;
            dst[dst_off..dst_off + tile_bytes]
                .copy_from_slice(&src_i16_le[src_off..src_off + tile_bytes]);
        }
    }
    Ok(())
}

/// Allocates and converts native ExLlamaV3 `.trellis` bytes into strip-major exact-wire.
pub fn pack_exl3_from_native_trellis(
    src_i16_le: &[u8],
    rows: usize,
    cols: usize,
    rate: Exl3Rate,
) -> Result<Vec<u8>> {
    let expected = rate.wire_bytes(rows, cols)?;
    let mut dst = vec![0u8; expected];
    pack_exl3_from_native_trellis_into(src_i16_le, rows, cols, rate, &mut dst)?;
    Ok(dst)
}

/// Inverse of [`pack_exl3_from_native_trellis`]: unpacks strip-major exact-wire back to native
/// ExLlamaV3 `I16 [K/16, N/16, 8*k2]` bytes.
pub fn unpack_exl3_wire_to_native_trellis(
    wire: &[u8],
    rows: usize,
    cols: usize,
    rate: Exl3Rate,
) -> Result<Vec<u8>> {
    let expected = rate.wire_bytes(rows, cols)?;
    if wire.len() != expected {
        return Err(GgufError::BufferSizeMismatch(format!(
            "EXL3 wire len {} != expected {expected}",
            wire.len()
        )));
    }
    let k16 = cols / EXL3_TILE;
    let n16 = rows / EXL3_TILE;
    let kb_total = cols / EXL3_CHUNK_K;
    let tile_bytes = rate.tile_bytes();
    let mut dst = vec![0u8; expected];

    for ki in 0..k16 {
        let kb = ki / 16;
        let ks = ki % 16;
        for ni in 0..n16 {
            let rb = ni / 8;
            let strip = ni % 8;
            let src_off = (((rb * kb_total + kb) * 8 + strip) * 16 + ks) * tile_bytes;
            let dst_off = (ki * n16 + ni) * tile_bytes;
            dst[dst_off..dst_off + tile_bytes]
                .copy_from_slice(&wire[src_off..src_off + tile_bytes]);
        }
    }
    Ok(dst)
}

/// Decodes one `16x16` EXL3 trellis tile (`tile_u32` of length `4 * k2`) via the `mul1` codebook
/// into row-major `out[row_n][col_k]` (`16x16` FP16).
///
/// Matches `ora-vllm` `TraitEXL3::decode_k16_f16` / `decode_exl3_exact_wire_cpu` bit-for-bit.
pub fn decode_exl3_tile_f16(tile_u32: &[u32], rate: Exl3Rate, out: &mut [[f16; 16]; 16]) {
    let k2 = rate.k2();
    let tile_words = 4 * k2;
    debug_assert_eq!(tile_u32.len(), tile_words);

    let ring_bits = 128 * k2;
    let a_off = k2 >> 1;
    let step = (k2 + 1) >> 1;
    let need_w2 = k2 == 7 || k2 >= 9;
    let lut = exl3_mul1_lut_f16();

    for lane in 0..32usize {
        let g = lane >> 2;
        let q = lane & 3;
        let raw_first = 4 * lane * k2 + a_off + ring_bits - 16;
        let first = if raw_first >= ring_bits {
            raw_first - ring_bits
        } else {
            raw_first
        };
        let word0 = first >> 5;
        let off0 = first & 31;

        let w0 = tile_u32[word0];
        let wi1 = if word0 + 1 >= tile_words {
            word0 + 1 - tile_words
        } else {
            word0 + 1
        };
        let w1 = tile_u32[wi1];
        let w2 = if need_w2 {
            let wi2 = if word0 + 2 >= tile_words {
                word0 + 2 - tile_words
            } else {
                word0 + 2
            };
            tile_u32[wi2]
        } else {
            0
        };

        for t in 0..4usize {
            let bit0 = off0 + t * k2;
            let wi = bit0 >> 5;
            let sh = bit0 & 31;
            let (hi, lo) = match wi {
                0 => (w0, w1),
                1 => (w1, w2),
                _ => (w2, 0),
            };
            // Guard `sh == 0` so there is never a shift by 32.
            let pair32 = if sh == 0 {
                hi
            } else {
                ((((hi as u64) << 32) | (lo as u64)) >> (32 - sh)) as u32
            };
            let s0 = (pair32 >> 16) as u16;
            let s1 = ((pair32 >> (16 - step)) & 0xFFFF) as u16;

            let r = g + 8 * (t >> 1);
            let c = 2 * q + 8 * (t & 1);
            out[r][c] = lut[s0 as usize];
            out[r][c + 1] = lut[s1 as usize];
        }
    }
}

/// Decodes a full strip-major EXL3 exact-wire matrix into row-major `hatW [rows, cols]` (`f16`).
pub fn decode_exl3_wire_to_f16(
    wire: &[u8],
    rows: usize,
    cols: usize,
    rate: Exl3Rate,
) -> Result<Vec<f16>> {
    let expected = rate.wire_bytes(rows, cols)?;
    if wire.len() != expected {
        return Err(GgufError::BufferSizeMismatch(format!(
            "EXL3 wire len {} != expected {expected} for ({rows}x{cols}, {})",
            wire.len(),
            rate.label()
        )));
    }
    let rb_total = rows / EXL3_ROWS;
    let kb_total = cols / EXL3_CHUNK_K;
    let tile_words = rate.words_per_tile();
    let tile_bytes = rate.tile_bytes();

    let mut out = vec![f16::ZERO; rows * cols];
    let mut tile_u32 = [0u32; 48]; // max tile_words = 4 * 12 = 48
    let mut tile_f16 = [[f16::ZERO; 16]; 16];

    for rb in 0..rb_total {
        for kb in 0..kb_total {
            for strip in 0..8usize {
                let row_base = rb * EXL3_ROWS + strip * EXL3_TILE;
                for ks in 0..16usize {
                    let col_base = kb * EXL3_CHUNK_K + ks * EXL3_TILE;
                    let off = (((rb * kb_total + kb) * 8 + strip) * 16 + ks) * tile_bytes;
                    let raw = &wire[off..off + tile_bytes];
                    for p in 0..tile_words {
                        tile_u32[p] = u32::from_le_bytes([
                            raw[4 * p],
                            raw[4 * p + 1],
                            raw[4 * p + 2],
                            raw[4 * p + 3],
                        ]);
                    }
                    decode_exl3_tile_f16(&tile_u32[..tile_words], rate, &mut tile_f16);
                    for (lr, tile_row) in tile_f16.iter().enumerate() {
                        let dst_row = &mut out[(row_base + lr) * cols + col_base
                            ..(row_base + lr) * cols + col_base + EXL3_TILE];
                        dst_row.copy_from_slice(tile_row);
                    }
                }
            }
        }
    }
    Ok(out)
}

fn read_f16_slice(bytes: &[u8], expected_len: usize, label: &str) -> Result<Vec<f32>> {
    if bytes.len() != expected_len * 2 {
        return Err(GgufError::BufferSizeMismatch(format!(
            "{label} byte len {} != expected {} ({expected_len} f16s)",
            bytes.len(),
            expected_len * 2
        )));
    }
    let mut out = Vec::with_capacity(expected_len);
    for &pair in bytes.as_chunks::<2>().0 {
        out.push(f16::from_le_bytes(pair).to_f32());
    }
    Ok(out)
}

/// Full CPU reference EXL3 matrix dequantizer returning row-major FP32
/// `W_eff = diag(sv) * H_128 * hatW * H_128 * diag(su)` of shape `[rows, cols]`.
pub fn dequantize_exl3_matrix_f32(
    wire: &[u8],
    su_f16: &[u8],
    sv_f16: &[u8],
    rows: usize,
    cols: usize,
    rate: Exl3Rate,
) -> Result<Vec<f32>> {
    let hat_w = decode_exl3_wire_to_f16(wire, rows, cols, rate)?;
    let su = read_f16_slice(su_f16, cols, "qtip_su")?;
    let sv = read_f16_slice(sv_f16, rows, "qtip_sv")?;

    let mut w: Vec<f32> = hat_w.into_iter().map(f16::to_f32).collect();

    // Right-side transform: hatW * H_128 * diag(su) (H_128 is symmetric).
    for r in 0..rows {
        let row = &mut w[r * cols..(r + 1) * cols];
        fwht128_inplace(row)?;
        for (v, &s) in row.iter_mut().zip(su.iter()) {
            *v *= s;
        }
    }

    // Left-side transform: diag(sv) * H_128 * (...), per 128-row block along each column.
    let mut col_buf = [0.0f32; EXL3_HADAMARD_BLOCK];
    for rb in 0..(rows / EXL3_ROWS) {
        let r0 = rb * EXL3_ROWS;
        for c in 0..cols {
            for (lr, slot) in col_buf.iter_mut().enumerate() {
                *slot = w[(r0 + lr) * cols + c];
            }
            fwht128_block_inplace(&mut col_buf);
            for (lr, &val) in col_buf.iter().enumerate() {
                w[(r0 + lr) * cols + c] = val * sv[r0 + lr];
            }
        }
    }
    Ok(w)
}

/// Exact CPU reference EXL3 matrix-vector product `y = H_128(hatW @ H_128(x * su)) * sv`.
///
/// Mirrors the GPU execution pipeline step-by-step without materializing the full `[rows, cols]`
/// FP32 weight matrix.
pub fn exl3_matvec_f32(
    wire: &[u8],
    su_f16: &[u8],
    sv_f16: &[u8],
    rows: usize,
    cols: usize,
    rate: Exl3Rate,
    x: &[f32],
) -> Result<Vec<f32>> {
    let expected = rate.wire_bytes(rows, cols)?;
    if wire.len() != expected {
        return Err(GgufError::BufferSizeMismatch(format!(
            "EXL3 wire len {} != expected {expected}",
            wire.len()
        )));
    }
    if x.len() != cols {
        return Err(GgufError::BufferSizeMismatch(format!(
            "EXL3 matvec x len {} != cols {cols}",
            x.len()
        )));
    }
    let su = read_f16_slice(su_f16, cols, "qtip_su")?;
    let sv = read_f16_slice(sv_f16, rows, "qtip_sv")?;

    // 1. x_rot = H_128(x * su)
    let mut x_rot: Vec<f32> = x.iter().zip(su.iter()).map(|(&xi, &si)| xi * si).collect();
    fwht128_inplace(&mut x_rot)?;

    // 2. y_rot = hatW @ x_rot (accumulated in FP32 tile-by-tile)
    let rb_total = rows / EXL3_ROWS;
    let kb_total = cols / EXL3_CHUNK_K;
    let tile_words = rate.words_per_tile();
    let tile_bytes = rate.tile_bytes();

    let mut y = vec![0.0f32; rows];
    let mut tile_u32 = [0u32; 48]; // max tile_words = 4 * 12 = 48
    let mut tile_f16 = [[f16::ZERO; 16]; 16];

    for rb in 0..rb_total {
        let mut blk_y = [0.0f32; EXL3_ROWS];
        for kb in 0..kb_total {
            for strip in 0..8usize {
                let lr0 = strip * EXL3_TILE;
                for ks in 0..16usize {
                    let c0 = kb * EXL3_CHUNK_K + ks * EXL3_TILE;
                    let off = (((rb * kb_total + kb) * 8 + strip) * 16 + ks) * tile_bytes;
                    let raw = &wire[off..off + tile_bytes];
                    for p in 0..tile_words {
                        tile_u32[p] = u32::from_le_bytes([
                            raw[4 * p],
                            raw[4 * p + 1],
                            raw[4 * p + 2],
                            raw[4 * p + 3],
                        ]);
                    }
                    decode_exl3_tile_f16(&tile_u32[..tile_words], rate, &mut tile_f16);
                    let x_sub = &x_rot[c0..c0 + EXL3_TILE];
                    for (lr, tile_row) in tile_f16.iter().enumerate() {
                        let mut acc = 0.0f32;
                        for (lc, &w_h) in tile_row.iter().enumerate() {
                            acc = w_h.to_f32().mul_add(x_sub[lc], acc);
                        }
                        blk_y[lr0 + lr] += acc;
                    }
                }
            }
        }
        // 3. y = H_128(y_rot) * sv
        fwht128_block_inplace(&mut blk_y);
        let r0 = rb * EXL3_ROWS;
        for lr in 0..EXL3_ROWS {
            y[r0 + lr] = blk_y[lr] * sv[r0 + lr];
        }
    }
    Ok(y)
}

/// Exact row byte size for `HAD128_IQ2_XXS` embeddings (`(hidden_size / 256) * 66`).
pub fn had128_iq2_xxs_row_bytes(hidden_size: usize) -> Result<usize> {
    if hidden_size == 0 || !hidden_size.is_multiple_of(256) {
        return Err(GgufError::BufferSizeMismatch(format!(
            "HAD128_IQ2_XXS hidden_size={hidden_size} must be a positive multiple of 256"
        )));
    }
    GgmlType::IQ2_XXS.row_byte_size(hidden_size as u64)
}

/// Dequantizes one `HAD128_IQ2_XXS` embedding row:
/// 1. Standard GGML `IQ2_XXS` row dequantization (`dequantize_row_iq2_xxs`).
/// 2. Orthonormal 128-point Walsh-Hadamard transform (`fwht128_inplace`).
/// 3. Elementwise multiplication by `had128_su` (`F16[hidden_size]`).
///
/// Matches `ora-vllm` `ora_vllm/plugin/embedding.py::_dequant_gguf_rows`.
pub fn dequantize_row_had128_iq2_xxs(
    row_bytes: &[u8],
    had128_su_f16: &[u8],
    dst: &mut [f32],
) -> Result<()> {
    let hidden = dst.len();
    if hidden == 0 || !hidden.is_multiple_of(256) {
        return Err(GgufError::BufferSizeMismatch(format!(
            "HAD128_IQ2_XXS dst len {hidden} must be a positive multiple of 256"
        )));
    }
    if had128_su_f16.len() != hidden * 2 {
        return Err(GgufError::BufferSizeMismatch(format!(
            "had128_su byte len {} != expected {} ({hidden} f16s)",
            had128_su_f16.len(),
            hidden * 2
        )));
    }
    dequantize_row_iq2_xxs(row_bytes, dst)?;
    fwht128_inplace(dst)?;
    for (v, &pair) in dst.iter_mut().zip(had128_su_f16.as_chunks::<2>().0) {
        *v *= f16::from_le_bytes(pair).to_f32();
    }
    Ok(())
}

// ============================================================================
// EXL3 Checkpoint Reader (`ora-vllm` sharded dir & `exllamav3/` native dir)
// ============================================================================

/// On-disk checkpoint encoding variant.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Exl3CheckpointFormat {
    /// `ora-vllm` HuggingFace checkpoint (`*.weight` I32 humming wire + `*.qtip_su`/`*.qtip_sv` + `weight_scale`).
    OraHumming,
    /// Native ExLlamaV3 checkpoint (`*.trellis` I16 + `*.suh`/`*.svh` + `*.mul1`).
    NativeExl3,
}

/// Parsed Muse-Glimmer architecture & quantization metadata from `config.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Exl3MuseConfig {
    pub model_type: String,
    pub n_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub sliding_window: usize,
    pub rms_norm_eps: f32,
    pub post_norm_eps: f32,
    pub rope_theta: f32,
    pub final_logit_softcapping: f32,
    pub output_multiplier: f32,
    pub qk_scale_factor: f32,
    pub tie_word_embeddings: bool,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub pad_token_id: Option<u32>,
    /// Per layer: `true` for sliding-window attention with RoPE, `false` for global NoPE attention.
    pub layer_is_swa: Vec<bool>,
    /// Per layer RoPE base (`0.0` for global NoPE layers).
    pub layer_rope_theta: Vec<f32>,
    pub format: Exl3CheckpointFormat,
    /// Logical vocabulary size of `lm_head` (`202048`).
    pub lm_head_logical_vocab: usize,
    /// Padded row count of `lm_head` EXL3 matrix (`202112` when padded to 128).
    pub lm_head_padded_vocab: usize,
    /// `HAD128_IQ2_XXS` embedding metadata when present (true for `ora-vllm` 1.9bpw).
    pub embed_had128_iq2_xxs: bool,
}

impl Exl3MuseConfig {
    /// Returns `true` when this EXL3 checkpoint is a Qwen3 dense model (`Qwen3ForCausalLM`).
    #[inline]
    pub fn is_qwen3(&self) -> bool {
        self.model_type.eq_ignore_ascii_case("qwen3")
            || self.model_type.eq_ignore_ascii_case("qwen3_text")
    }
}

/// Descriptor for one EXL3-quantized linear projection in a checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exl3MatrixDesc {
    /// Canonical Loopy/GGUF name (e.g. `"blk.0.attn_q.weight"`, `"output.weight"`).
    pub loopy_name: String,
    /// HuggingFace tensor prefix (e.g. `"model.language_model.layers.0.self_attn.q_proj"`, `"lm_head"`).
    pub hf_prefix: String,
    pub weight_tensor: String,
    pub su_tensor: String,
    pub sv_tensor: String,
    pub scale_tensor: Option<String>,
    pub rate: Exl3Rate,
    /// Physical padded output rows (`N`, always divisible by 128).
    pub n_rows: usize,
    /// Logical output rows (`<= n_rows`, differs from `n_rows` for padded `lm_head` or projections).
    pub logical_rows: usize,
    /// Physical padded input columns (`K`, always divisible by 256).
    pub n_cols: usize,
    /// Logical input columns (`<= n_cols`, differs from `n_cols` when `K % 256 != 0` was padded).
    pub logical_cols: usize,
    pub format: Exl3CheckpointFormat,
}

/// Descriptor for a `HAD128_IQ2_XXS` embedding table in a checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exl3EmbedDesc {
    pub loopy_name: String,
    pub weight_tensor: String,
    pub su_tensor: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub row_bytes: usize,
}

/// Descriptor for an unquantized dense (`BF16`/`F16`/`F32`) embedding table in a checkpoint
/// (e.g. stock `exllamav3` output or tied Qwen3 embeddings).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exl3RawEmbedDesc {
    pub loopy_name: String,
    pub weight_tensor: String,
    pub ggml_type: GgmlType,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub row_bytes: usize,
}

/// Descriptor for an unquantized norm tensor (`BF16`/`F16`/`F32`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exl3NormDesc {
    pub loopy_name: String,
    pub hf_tensor: String,
    pub len: usize,
}

#[derive(Deserialize)]
struct RawHfConfig {
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    architectures: Option<Vec<String>>,
    #[serde(default)]
    text_config: Option<RawTextConfig>,
    #[serde(flatten)]
    flat_text: RawTextConfig,
    #[serde(default)]
    quantization_config: Option<serde_json::Value>,
}

#[derive(Default, Deserialize)]
struct RawTextConfig {
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    num_hidden_layers: Option<usize>,
    #[serde(default)]
    hidden_size: Option<usize>,
    #[serde(default)]
    intermediate_size: Option<usize>,
    #[serde(default)]
    num_attention_heads: Option<usize>,
    #[serde(default)]
    num_key_value_heads: Option<usize>,
    #[serde(default)]
    head_dim: Option<usize>,
    #[serde(default)]
    vocab_size: Option<usize>,
    #[serde(default)]
    max_position_embeddings: Option<usize>,
    #[serde(default)]
    sliding_window: Option<usize>,
    #[serde(default)]
    rms_norm_eps: Option<f32>,
    #[serde(default)]
    post_norm_eps: Option<f32>,
    #[serde(default)]
    rope_theta: Option<f32>,
    #[serde(default)]
    rope_parameters: Option<RawRopeParams>,
    #[serde(default)]
    final_logit_softcapping: Option<f32>,
    #[serde(default)]
    output_multiplier: Option<f32>,
    #[serde(default)]
    qk_scale_factor: Option<f32>,
    #[serde(default)]
    tie_word_embeddings: Option<bool>,
    #[serde(default)]
    bos_token_id: Option<u32>,
    #[serde(default)]
    eos_token_id: Option<u32>,
    #[serde(default)]
    pad_token_id: Option<u32>,
    #[serde(default)]
    layer_types: Option<Vec<String>>,
    #[serde(default)]
    layer_rope_theta: Option<Vec<f32>>,
}

#[derive(Deserialize)]
struct RawRopeParams {
    #[serde(default)]
    rope_theta: Option<f32>,
}

/// Slim EXL3 directory manifest written by `loopy_glimmer_prepare_slim` after building `<fp>.lpack`
/// so the redundant `.safetensors` weight shards can be deleted on mobile devices.
pub const EXL3_SLIM_MANIFEST: &str = "loopy_exl3_slim.json";

/// Filename of the Muse 4B V4-Loop-Pro (v5) looped-transformer sidecar (`Q8_0` LoRAs + `FP16` control).
/// Preserved during slim EXL3 weight-shard cleanup (`remove_weight_shards`).
pub const LOOP_SIDECAR_FILENAME: &str = "loop_sidecar.safetensors";

/// Zero-copy EXL3 checkpoint reader supporting both `ora-vllm` sharded checkpoints
/// (`oracomputing/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR`) and native `exllamav3/` checkpoints
/// (both Muse-Glimmer and Qwen3 dense models), as well as slimmed EXL3 directories whose
/// weights live exclusively in a prebuilt `.lpack`.
pub struct Exl3Checkpoint {
    dir: PathBuf,
    shards: Option<ShardedSafetensors>,
    fingerprint_override: Option<[u8; 16]>,
    config: Exl3MuseConfig,
    matrices: Vec<Exl3MatrixDesc>,
    matrix_by_loopy: HashMap<String, usize>,
    matrix_by_hf: HashMap<String, usize>,
    norms: Vec<Exl3NormDesc>,
    norm_by_loopy: HashMap<String, usize>,
    embed_had128: Option<Exl3EmbedDesc>,
    embed_raw: Option<Exl3RawEmbedDesc>,
    embed_exl3: Option<Exl3MatrixDesc>,
}

impl Exl3Checkpoint {
    /// Returns `true` if `path` looks like an EXL3 safetensors checkpoint directory (`ora` with
    /// `use_qtip_trellis: true` or native `exl3`), including slimmed directories with
    /// `loopy_exl3_slim.json`.
    pub fn is_exl3_dir(path: impl AsRef<Path>) -> bool {
        let dir = Self::resolve_dir(path.as_ref());
        let cfg_path = dir.join("config.json");
        let has_weights = dir.join("model.safetensors.index.json").is_file()
            || dir.join("model.safetensors").is_file();
        let has_slim = dir.join(EXL3_SLIM_MANIFEST).is_file();
        if !cfg_path.is_file() || (!has_weights && !has_slim) {
            return false;
        }
        let Ok(raw) = std::fs::read_to_string(&cfg_path) else {
            return false;
        };
        let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
            return false;
        };
        if let Some(qc) = val.get("quantization_config") {
            let qm = qc.get("quant_method").and_then(|v| v.as_str()).unwrap_or("");
            if qm == "exl3" {
                return true;
            }
            if qm == "ora" && qc.get("use_qtip_trellis").and_then(|v| v.as_bool()) == Some(true) {
                return true;
            }
        }
        // Native `exllamav3/` subdirectories often store `quant_method: "exl3"` in a sibling
        // `quantization_config.json` rather than inside `config.json`.
        let qcfg_path = dir.join("quantization_config.json");
        if qcfg_path.is_file() {
            if let Ok(qraw) = std::fs::read_to_string(&qcfg_path) {
                if let Ok(qval) = serde_json::from_str::<serde_json::Value>(&qraw) {
                    if qval.get("quant_method").and_then(|v| v.as_str()) == Some("exl3") {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn resolve_dir(path: &Path) -> PathBuf {
        if path.is_dir() {
            path.to_path_buf()
        } else {
            path.parent().unwrap_or_else(|| Path::new(".")).to_path_buf()
        }
    }

    /// Opens an EXL3 checkpoint directory (or a file inside it), validates every EXL3 matrix,
    /// cross-checks rates against `config.json`, and builds canonical Loopy + HF lookup indices.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let dir = Self::resolve_dir(path.as_ref());
        let cfg_path = dir.join("config.json");
        if !cfg_path.is_file() {
            return Err(GgufError::SafetensorsError(format!(
                "missing config.json in {}",
                dir.display()
            )));
        }
        let cfg_str = std::fs::read_to_string(&cfg_path)?;
        let raw_cfg: RawHfConfig = serde_json::from_str(&cfg_str).map_err(|e| {
            GgufError::SafetensorsError(format!("invalid {}: {e}", cfg_path.display()))
        })?;

        let has_weights = dir.join("model.safetensors.index.json").is_file()
            || dir.join("model.safetensors").is_file();
        let slim_path = dir.join(EXL3_SLIM_MANIFEST);
        let shards = if has_weights {
            Some(ShardedSafetensors::open(&dir)?)
        } else if slim_path.is_file() {
            None
        } else {
            return Err(GgufError::SafetensorsError(format!(
                "missing safetensors weights and {EXL3_SLIM_MANIFEST} in {}",
                dir.display()
            )));
        };

        // Determine checkpoint format from quantization_config / sibling quantization_config.json / tensors.
        let mut qcfg_val = raw_cfg.quantization_config.clone();
        if qcfg_val.is_none() {
            let sibling_qcfg = dir.join("quantization_config.json");
            if sibling_qcfg.is_file() {
                let s = std::fs::read_to_string(&sibling_qcfg)?;
                qcfg_val = Some(serde_json::from_str(&s).map_err(|e| {
                    GgufError::SafetensorsError(format!("invalid {}: {e}", sibling_qcfg.display()))
                })?);
            }
        }

        let format = match qcfg_val
            .as_ref()
            .and_then(|v| v.get("quant_method"))
            .and_then(|v| v.as_str())
        {
            Some("exl3") => Exl3CheckpointFormat::NativeExl3,
            Some("ora") => {
                let use_qtip = qcfg_val
                    .as_ref()
                    .and_then(|v| v.get("use_qtip_trellis"))
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                if !use_qtip {
                    return Err(GgufError::SafetensorsError(
                        "quant_method=='ora' without use_qtip_trellis=true is not an EXL3 checkpoint"
                            .into(),
                    ));
                }
                let cb = qcfg_val
                    .as_ref()
                    .and_then(|v| v.get("qtip_codebook"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("mul1");
                if cb != "mul1" {
                    return Err(GgufError::SafetensorsError(format!(
                        "unsupported EXL3 qtip_codebook '{cb}' (expected 'mul1')"
                    )));
                }
                let hb = qcfg_val
                    .as_ref()
                    .and_then(|v| v.get("qtip_hadamard_block"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(128);
                if hb != EXL3_HADAMARD_BLOCK as u64 {
                    return Err(GgufError::SafetensorsError(format!(
                        "unsupported EXL3 qtip_hadamard_block {hb} (expected {EXL3_HADAMARD_BLOCK})"
                    )));
                }
                Exl3CheckpointFormat::OraHumming
            }
            Some(other) => {
                return Err(GgufError::SafetensorsError(format!(
                    "unsupported quantization_config.quant_method '{other}'"
                )));
            }
            None => {
                // Fallback detection from tensor suffixes.
                if let Some(ref sh) = shards {
                    if sh.tensor_names().any(|n| n.ends_with(".trellis")) {
                        Exl3CheckpointFormat::NativeExl3
                    } else if sh.tensor_names().any(|n| n.ends_with(".qtip_su")) {
                        Exl3CheckpointFormat::OraHumming
                    } else {
                        return Err(GgufError::SafetensorsError(
                            "cannot identify EXL3 checkpoint format from config.json or tensors".into(),
                        ));
                    }
                } else {
                    Exl3CheckpointFormat::NativeExl3
                }
            }
        };

        let tc = raw_cfg.text_config.as_ref().unwrap_or(&raw_cfg.flat_text);
        let mut model_type = tc
            .model_type
            .clone()
            .or(raw_cfg.model_type.clone())
            .unwrap_or_default();
        if model_type.is_empty() {
            if raw_cfg
                .architectures
                .as_ref()
                .is_some_and(|a| a.iter().any(|s| s.eq_ignore_ascii_case("Qwen3ForCausalLM")))
            {
                model_type = "qwen3".to_string();
            } else {
                model_type = "muse_glimmer".to_string();
            }
        }
        let is_qwen3 =
            model_type.eq_ignore_ascii_case("qwen3") || model_type.eq_ignore_ascii_case("qwen3_text");

        let n_layers = tc.num_hidden_layers.ok_or_else(|| {
            GgufError::SafetensorsError("missing num_hidden_layers in config.json".into())
        })?;
        let hidden_size = tc.hidden_size.ok_or_else(|| {
            GgufError::SafetensorsError("missing hidden_size in config.json".into())
        })?;
        let intermediate_size = tc.intermediate_size.ok_or_else(|| {
            GgufError::SafetensorsError("missing intermediate_size in config.json".into())
        })?;
        let num_attention_heads = tc.num_attention_heads.ok_or_else(|| {
            GgufError::SafetensorsError("missing num_attention_heads in config.json".into())
        })?;
        let num_key_value_heads = tc.num_key_value_heads.unwrap_or(num_attention_heads);
        let head_dim = tc
            .head_dim
            .unwrap_or_else(|| hidden_size / num_attention_heads.max(1));
        let vocab_size = tc.vocab_size.ok_or_else(|| {
            GgufError::SafetensorsError("missing vocab_size in config.json".into())
        })?;
        let max_position_embeddings = tc
            .max_position_embeddings
            .unwrap_or(if is_qwen3 { 40_960 } else { 131_072 });
        let sliding_window = tc
            .sliding_window
            .unwrap_or(if is_qwen3 { 0 } else { 2048 });
        let rms_norm_eps = tc
            .rms_norm_eps
            .unwrap_or(if is_qwen3 { 1e-6 } else { 1e-5 });
        let post_norm_eps = tc.post_norm_eps.unwrap_or(1e-8);
        let rope_theta = tc
            .rope_parameters
            .as_ref()
            .and_then(|r| r.rope_theta)
            .or(tc.rope_theta)
            .unwrap_or(if is_qwen3 { 1_000_000.0 } else { 500_000.0 });
        let final_logit_softcapping = tc.final_logit_softcapping.unwrap_or(0.0);
        let output_multiplier = tc.output_multiplier.unwrap_or(1.0);
        let qk_scale_factor = tc.qk_scale_factor.unwrap_or(1.0);
        let tie_word_embeddings = tc.tie_word_embeddings.unwrap_or(false);

        let layer_is_swa: Vec<bool> = match &tc.layer_types {
            Some(types) if types.len() == n_layers => {
                types.iter().map(|s| s == "sliding_attention").collect()
            }
            _ if is_qwen3 => vec![false; n_layers],
            _ => (0..n_layers).map(|i| (i % 4) != 3).collect(),
        };
        let layer_rope_theta = match &tc.layer_rope_theta {
            Some(thetas) if thetas.len() == n_layers => thetas.clone(),
            _ if is_qwen3 => vec![rope_theta; n_layers],
            _ => layer_is_swa
                .iter()
                .map(|&swa| if swa { rope_theta } else { 0.0 })
                .collect(),
        };

        // Parse dynamic rate rules (mapping vLLM fused rule names -> HF tensor suffix keys) for cross-check.
        let dynamic_rates = parse_ora_dynamic_rates(qcfg_val.as_ref());

        // Parse lm_head_trellis metadata if present.
        let lm_head_meta = qcfg_val
            .as_ref()
            .and_then(|v| v.get("lm_head_trellis"))
            .and_then(|v| v.as_object());
        let lm_head_logical_vocab = lm_head_meta
            .and_then(|m| m.get("logical_vocab_size"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(vocab_size);
        let mut lm_head_padded_vocab = lm_head_meta
            .and_then(|m| m.get("padded_vocab_size"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(vocab_size.div_ceil(EXL3_ROWS) * EXL3_ROWS);

        let Some(shards) = shards else {
            let fp = Self::read_slim_manifest_fingerprint(&slim_path)?;
            let config = Exl3MuseConfig {
                model_type,
                n_layers,
                hidden_size,
                intermediate_size,
                num_attention_heads,
                num_key_value_heads,
                head_dim,
                vocab_size,
                max_position_embeddings,
                sliding_window,
                rms_norm_eps,
                post_norm_eps,
                rope_theta,
                final_logit_softcapping,
                output_multiplier,
                qk_scale_factor,
                tie_word_embeddings,
                bos_token_id: tc.bos_token_id,
                eos_token_id: tc.eos_token_id,
                pad_token_id: tc.pad_token_id,
                layer_is_swa,
                layer_rope_theta,
                format,
                lm_head_logical_vocab,
                lm_head_padded_vocab,
                embed_had128_iq2_xxs: qcfg_val
                    .as_ref()
                    .and_then(|v| v.get("gguf_embeddings"))
                    .is_some(),
            };
            return Ok(Self {
                dir,
                shards: None,
                fingerprint_override: Some(fp),
                config,
                matrices: Vec::new(),
                matrix_by_loopy: HashMap::new(),
                matrix_by_hf: HashMap::new(),
                norms: Vec::new(),
                norm_by_loopy: HashMap::new(),
                embed_had128: None,
                embed_raw: None,
                embed_exl3: None,
            });
        };

        // Detect tensor prefix (`model.language_model.` vs `model.`).
        let lm_prefix = if shards.contains_tensor("model.language_model.norm.weight")
            || shards
                .tensor_names()
                .any(|n| n.starts_with("model.language_model.layers."))
        {
            "model.language_model."
        } else {
            "model."
        };

        // Parse embeddings: HAD128_IQ2_XXS, EXL3-quantized embed_tokens, or raw BF16/F16/F32.
        let embed_had128 =
            parse_had128_embed(&shards, qcfg_val.as_ref(), lm_prefix, vocab_size, hidden_size)?;
        let embed_exl3 = if embed_had128.is_none() {
            inspect_exl3_matrix(
                &shards,
                format,
                &format!("{lm_prefix}embed_tokens"),
                "token_embd.weight",
                Some(vocab_size),
                Some(hidden_size),
                &dynamic_rates,
            )?
        } else {
            None
        };
        let embed_raw = if embed_had128.is_none() && embed_exl3.is_none() {
            parse_raw_embed(&shards, lm_prefix, vocab_size, hidden_size)?
        } else {
            None
        };

        // Collect EXL3 matrices in deterministic order: layers 0..n_layers, then lm_head.
        let mut matrices = Vec::new();
        let mut matrix_by_loopy = HashMap::new();
        let mut matrix_by_hf = HashMap::new();

        let q_dim = num_attention_heads * head_dim;
        let kv_dim = num_key_value_heads * head_dim;
        let layer_projs: [(&str, &str, usize, usize); 8] = [
            ("self_attn.q_proj", "attn_q", q_dim, hidden_size),
            ("self_attn.k_proj", "attn_k", kv_dim, hidden_size),
            ("self_attn.v_proj", "attn_v", kv_dim, hidden_size),
            ("self_attn.gate_proj", "attn_gate", q_dim, hidden_size),
            ("self_attn.o_proj", "attn_output", hidden_size, q_dim),
            ("mlp.gate_proj", "ffn_gate", intermediate_size, hidden_size),
            ("mlp.up_proj", "ffn_up", intermediate_size, hidden_size),
            ("mlp.down_proj", "ffn_down", hidden_size, intermediate_size),
        ];

        for l in 0..n_layers {
            for &(hf_sub, loopy_sub, exp_rows, exp_cols) in &layer_projs {
                let hf_prefix = format!("{lm_prefix}layers.{l}.{hf_sub}");
                let loopy_name = format!("blk.{l}.{loopy_sub}.weight");
                if let Some(desc) = inspect_exl3_matrix(
                    &shards,
                    format,
                    &hf_prefix,
                    &loopy_name,
                    Some(exp_rows),
                    Some(exp_cols),
                    &dynamic_rates,
                )? {
                    let idx = matrices.len();
                    matrix_by_loopy.insert(desc.loopy_name.clone(), idx);
                    matrix_by_hf.insert(desc.hf_prefix.clone(), idx);
                    matrices.push(desc);
                }
            }
        }

        // lm_head
        if let Some(desc) = inspect_exl3_matrix(
            &shards,
            format,
            "lm_head",
            "output.weight",
            Some(lm_head_logical_vocab),
            Some(hidden_size),
            &dynamic_rates,
        )? {
            lm_head_padded_vocab = desc.n_rows;
            if let Some(meta) = lm_head_meta {
                if let Some(r) = meta.get("rate").and_then(|v| v.as_f64()) {
                    let exp_k2 = (r * 2.0).round() as usize;
                    if desc.rate.k2() != exp_k2 {
                        return Err(GgufError::SafetensorsError(format!(
                            "lm_head tensor rate {} != config lm_head_trellis.rate {r}",
                            desc.rate.label()
                        )));
                    }
                }
            }
            let idx = matrices.len();
            matrix_by_loopy.insert(desc.loopy_name.clone(), idx);
            matrix_by_hf.insert(desc.hf_prefix.clone(), idx);
            matrices.push(desc);
        }

        // Collect BF16/F16/F32 norm tensors.
        // Note: in HF Qwen3, `post_attention_layernorm.weight` IS the FFN pre-norm (`ffn_norm`),
        // and each layer also has per-head `self_attn.q_norm.weight` / `self_attn.k_norm.weight`.
        // In Muse-Glimmer, `post_attention_layernorm` is a post-attn sandwich norm and
        // `pre_feedforward_layernorm` is `ffn_norm`.
        let mut norms = Vec::new();
        let mut norm_by_loopy = HashMap::new();
        let layer_norms: &[(&str, &str)] = if is_qwen3 {
            &[
                ("input_layernorm.weight", "attn_norm"),
                ("post_attention_layernorm.weight", "ffn_norm"),
                ("self_attn.q_norm.weight", "attn_q_norm"),
                ("self_attn.k_norm.weight", "attn_k_norm"),
            ]
        } else {
            &[
                ("input_layernorm.weight", "attn_norm"),
                ("post_attention_layernorm.weight", "post_attention_norm"),
                ("pre_feedforward_layernorm.weight", "ffn_norm"),
                ("post_feedforward_layernorm.weight", "post_ffw_norm"),
            ]
        };
        for l in 0..n_layers {
            for &(hf_sub, loopy_sub) in layer_norms {
                let hf_tensor = format!("{lm_prefix}layers.{l}.{hf_sub}");
                if let Ok(info) = shards.tensor_info(&hf_tensor) {
                    let len = info.shape.iter().product();
                    let loopy_name = format!("blk.{l}.{loopy_sub}.weight");
                    let idx = norms.len();
                    norm_by_loopy.insert(loopy_name.clone(), idx);
                    norms.push(Exl3NormDesc {
                        loopy_name,
                        hf_tensor,
                        len,
                    });
                }
            }
        }
        let out_norm_hf = format!("{lm_prefix}norm.weight");
        if let Ok(info) = shards.tensor_info(&out_norm_hf) {
            let len = info.shape.iter().product();
            let loopy_name = "output_norm.weight".to_string();
            let idx = norms.len();
            norm_by_loopy.insert(loopy_name.clone(), idx);
            norms.push(Exl3NormDesc {
                loopy_name,
                hf_tensor: out_norm_hf,
                len,
            });
        }

        let config = Exl3MuseConfig {
            model_type,
            n_layers,
            hidden_size,
            intermediate_size,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            vocab_size,
            max_position_embeddings,
            sliding_window,
            rms_norm_eps,
            post_norm_eps,
            rope_theta,
            final_logit_softcapping,
            output_multiplier,
            qk_scale_factor,
            tie_word_embeddings,
            bos_token_id: tc.bos_token_id,
            eos_token_id: tc.eos_token_id,
            pad_token_id: tc.pad_token_id,
            layer_is_swa,
            layer_rope_theta,
            format,
            lm_head_logical_vocab,
            lm_head_padded_vocab,
            embed_had128_iq2_xxs: embed_had128.is_some(),
        };

        Ok(Self {
            dir,
            shards: Some(shards),
            fingerprint_override: None,
            config,
            matrices,
            matrix_by_loopy,
            matrix_by_hf,
            norms,
            norm_by_loopy,
            embed_had128,
            embed_raw,
            embed_exl3,
        })
    }

    fn read_slim_manifest_fingerprint(path: &Path) -> Result<[u8; 16]> {
        let raw = std::fs::read_to_string(path)?;
        let val: serde_json::Value = serde_json::from_str(&raw).map_err(|e| {
            GgufError::SafetensorsError(format!("invalid {}: {e}", path.display()))
        })?;
        let hex = val
            .get("fingerprint")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                GgufError::SafetensorsError(format!(
                    "missing \"fingerprint\" in {}",
                    path.display()
                ))
            })?;
        if hex.len() != 32 {
            return Err(GgufError::SafetensorsError(format!(
                "invalid fingerprint length {} in {}",
                hex.len(),
                path.display()
            )));
        }
        let mut out = [0u8; 16];
        for i in 0..16 {
            out[i] = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).map_err(|_| {
                GgufError::SafetensorsError(format!(
                    "invalid hex fingerprint in {}",
                    path.display()
                ))
            })?;
        }
        Ok(out)
    }

    /// Atomically writes `loopy_exl3_slim.json` inside `dir` storing the `.lpack` source
    /// fingerprint so the checkpoint directory stays valid after its `.safetensors` shards are
    /// removed.
    pub fn write_slim_manifest(dir: impl AsRef<Path>, fp: [u8; 16]) -> Result<()> {
        let dir = dir.as_ref();
        let hex: String = fp.iter().map(|b| format!("{b:02x}")).collect();
        let payload = format!("{{\"fingerprint\":\"{hex}\"}}\n");
        let tmp = dir.join(format!("{EXL3_SLIM_MANIFEST}.tmp"));
        let dst = dir.join(EXL3_SLIM_MANIFEST);
        {
            use std::io::Write;
            let mut f = std::fs::File::create(&tmp)?;
            f.write_all(payload.as_bytes())?;
            f.sync_all()?;
        }
        std::fs::rename(&tmp, &dst)?;
        Ok(())
    }

    /// Removes redundant `.safetensors` weight shards and `model.safetensors.index.json` inside
    /// `dir` after `<fp>.lpack` and `loopy_exl3_slim.json` have been synced to disk.
    ///
    /// Preserves `loop_sidecar.safetensors` so Muse v5 looped checkpoints remain intact in slim mode.
    pub fn remove_weight_shards(dir: impl AsRef<Path>) -> Result<u64> {
        let dir = dir.as_ref();
        let mut removed = 0u64;
        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if name == LOOP_SIDECAR_FILENAME {
                continue;
            }
            if name.ends_with(".safetensors") || name == "model.safetensors.index.json" {
                let len = entry.metadata().map(|m| m.len()).unwrap_or(0);
                std::fs::remove_file(&path)?;
                removed += len;
            }
        }
        Ok(removed)
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Path to `loop_sidecar.safetensors` inside this checkpoint directory, if present.
    pub fn loop_sidecar_path(&self) -> Option<PathBuf> {
        let p = self.dir.join(LOOP_SIDECAR_FILENAME);
        p.is_file().then_some(p)
    }

    /// Returns `true` when this EXL3 directory has been slimmed (weights live exclusively in
    /// `<fingerprint>.lpack` and the `.safetensors` shards were deleted).
    pub fn is_slim(&self) -> bool {
        self.shards.is_none()
    }

    pub fn try_shards(&self) -> Result<&ShardedSafetensors> {
        self.shards.as_ref().ok_or_else(|| {
            GgufError::SafetensorsError(format!(
                "slim EXL3 checkpoint {} has no safetensors shards; requires matching .lpack",
                self.dir.display()
            ))
        })
    }

    pub fn shards(&self) -> &ShardedSafetensors {
        self.shards
            .as_ref()
            .expect("EXL3 checkpoint is slim (no safetensors shards); weights must come from .lpack")
    }

    pub fn config(&self) -> &Exl3MuseConfig {
        &self.config
    }

    pub fn fingerprint(&self) -> [u8; 16] {
        self.fingerprint_override
            .unwrap_or_else(|| self.shards().fingerprint())
    }

    pub fn matrices(&self) -> &[Exl3MatrixDesc] {
        &self.matrices
    }

    pub fn matrix_by_loopy_name(&self, loopy_name: &str) -> Option<&Exl3MatrixDesc> {
        self.matrix_by_loopy
            .get(loopy_name)
            .map(|&i| &self.matrices[i])
    }

    pub fn matrix_by_hf_prefix(&self, hf_prefix: &str) -> Option<&Exl3MatrixDesc> {
        self.matrix_by_hf
            .get(hf_prefix)
            .map(|&i| &self.matrices[i])
    }

    pub fn norms(&self) -> &[Exl3NormDesc] {
        &self.norms
    }

    pub fn norm_by_loopy_name(&self, loopy_name: &str) -> Option<&Exl3NormDesc> {
        self.norm_by_loopy.get(loopy_name).map(|&i| &self.norms[i])
    }

    pub fn embed_had128(&self) -> Option<&Exl3EmbedDesc> {
        self.embed_had128.as_ref()
    }

    pub fn embed_raw(&self) -> Option<&Exl3RawEmbedDesc> {
        self.embed_raw.as_ref()
    }

    pub fn embed_exl3(&self) -> Option<&Exl3MatrixDesc> {
        self.embed_exl3.as_ref()
    }

    /// Reads and packs one EXL3 matrix into strip-major exact-wire bytes (`u32[N/128][K/256][8][16][4*k2]`).
    pub fn pack_matrix_wire(&self, desc: &Exl3MatrixDesc) -> Result<Vec<u8>> {
        let raw = self.try_shards()?.tensor_bytes(&desc.weight_tensor)?;
        match desc.format {
            Exl3CheckpointFormat::OraHumming => {
                pack_exl3_from_ora_humming(raw, desc.n_rows, desc.n_cols, desc.rate)
            }
            Exl3CheckpointFormat::NativeExl3 => {
                pack_exl3_from_native_trellis(raw, desc.n_rows, desc.n_cols, desc.rate)
            }
        }
    }

    /// Packs one EXL3 matrix into preallocated strip-major exact-wire buffer `dst`.
    pub fn pack_matrix_wire_into(&self, desc: &Exl3MatrixDesc, dst: &mut [u8]) -> Result<()> {
        let raw = self.try_shards()?.tensor_bytes(&desc.weight_tensor)?;
        match desc.format {
            Exl3CheckpointFormat::OraHumming => {
                pack_exl3_from_ora_humming_into(raw, desc.n_rows, desc.n_cols, desc.rate, dst)
            }
            Exl3CheckpointFormat::NativeExl3 => {
                pack_exl3_from_native_trellis_into(raw, desc.n_rows, desc.n_cols, desc.rate, dst)
            }
        }
    }

    /// Raw F16 bytes of `su` (`[K]`) for `desc`.
    pub fn matrix_su_bytes(&self, desc: &Exl3MatrixDesc) -> Result<&[u8]> {
        self.try_shards()?.require_f16(&desc.su_tensor, &[desc.n_cols])
    }

    /// Raw F16 bytes of `sv` (`[N]`) for `desc`.
    pub fn matrix_sv_bytes(&self, desc: &Exl3MatrixDesc) -> Result<&[u8]> {
        self.try_shards()?.require_f16(&desc.sv_tensor, &[desc.n_rows])
    }

    /// Dequantizes a single token embedding row (`HAD128_IQ2_XXS`, raw `BF16`/`F16`/`F32`, or
    /// EXL3-quantized `embed_tokens`) directly from mmap into `dst` (`len == hidden_size`).
    pub fn read_embed_row_f32(&self, token_id: usize, dst: &mut [f32]) -> Result<()> {
        let shards = self.try_shards()?;
        if let Some(emb) = self.embed_had128.as_ref() {
            if token_id >= emb.vocab_size {
                return Err(GgufError::BufferSizeMismatch(format!(
                    "embed token_id {token_id} >= vocab_size {}",
                    emb.vocab_size
                )));
            }
            if dst.len() != emb.hidden_size {
                return Err(GgufError::BufferSizeMismatch(format!(
                    "embed dst len {} != hidden_size {}",
                    dst.len(),
                    emb.hidden_size
                )));
            }
            let table = shards.tensor_bytes(&emb.weight_tensor)?;
            let su = shards.require_f16(&emb.su_tensor, &[emb.hidden_size])?;
            let off = token_id * emb.row_bytes;
            return dequantize_row_had128_iq2_xxs(&table[off..off + emb.row_bytes], su, dst);
        }
        if let Some(emb) = self.embed_raw.as_ref() {
            if token_id >= emb.vocab_size {
                return Err(GgufError::BufferSizeMismatch(format!(
                    "embed token_id {token_id} >= vocab_size {}",
                    emb.vocab_size
                )));
            }
            if dst.len() != emb.hidden_size {
                return Err(GgufError::BufferSizeMismatch(format!(
                    "embed dst len {} != hidden_size {}",
                    dst.len(),
                    emb.hidden_size
                )));
            }
            let table = shards.tensor_bytes(&emb.weight_tensor)?;
            let off = token_id * emb.row_bytes;
            return dequantize_row(emb.ggml_type, &table[off..off + emb.row_bytes], dst);
        }
        if let Some(desc) = self.embed_exl3.as_ref() {
            if token_id >= desc.logical_rows {
                return Err(GgufError::BufferSizeMismatch(format!(
                    "embed token_id {token_id} >= vocab_size {}",
                    desc.logical_rows
                )));
            }
            if dst.len() != desc.logical_cols {
                return Err(GgufError::BufferSizeMismatch(format!(
                    "embed dst len {} != hidden_size {}",
                    dst.len(),
                    desc.logical_cols
                )));
            }
            let wire = self.pack_matrix_wire(desc)?;
            let su = self.matrix_su_bytes(desc)?;
            let sv = self.matrix_sv_bytes(desc)?;
            return dequantize_exl3_row_f32(&wire, su, sv, desc.n_rows, desc.n_cols, desc.rate, token_id, dst);
        }
        Err(GgufError::MissingTensor("embed_tokens".into()))
    }

    /// Reads a norm tensor (`BF16`, `F16`, or `F32`) as `Vec<f32>`.
    pub fn read_norm_f32(&self, desc: &Exl3NormDesc) -> Result<Vec<f32>> {
        let shards = self.try_shards()?;
        let info = shards.tensor_info(&desc.hf_tensor)?;
        let bytes = shards.tensor_bytes(&desc.hf_tensor)?;
        match info.dtype.as_str() {
            "BF16" => shards.read_bf16_as_f32(&desc.hf_tensor, &info.shape),
            "F16" => shards.read_f16_as_f32(&desc.hf_tensor, &info.shape),
            "F32" => {
                let mut out = Vec::with_capacity(desc.len);
                for &chunk in bytes.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes(chunk));
                }
                Ok(out)
            }
            other => Err(GgufError::InvalidTensorShape {
                name: desc.hf_tensor.clone(),
                reason: format!("unsupported norm dtype {other}"),
            }),
        }
    }
}

/// Parses `quantization_config.dynamic` rules from `ora-vllm` checkpoints into a lookup map keyed
/// by canonical HF suffix (e.g. `"layers.0.mlp.gate_proj"`, `"lm_head"`).
fn parse_ora_dynamic_rates(qcfg: Option<&serde_json::Value>) -> HashMap<String, Exl3Rate> {
    let mut out = HashMap::new();
    let Some(dyn_obj) = qcfg.and_then(|v| v.get("dynamic")).and_then(|v| v.as_object()) else {
        return out;
    };
    for (pattern, rule) in dyn_obj {
        if !pattern.starts_with("+:") {
            continue;
        }
        let Some(b_dtype) = rule.get("b_dtype").and_then(|v| v.as_str()) else {
            continue;
        };
        let half_rate = rule
            .get("qtip_half_rate")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let Some(rate) = Exl3Rate::from_ora_config(b_dtype, half_rate) else {
            continue;
        };
        // Strip regex framing (`+:^.*` ... `$`) and unescape `\.`.
        let inner = pattern
            .trim_start_matches("+:")
            .trim_start_matches('^')
            .trim_start_matches(".*")
            .trim_end_matches('$')
            .replace("\\.", ".");
        // Translate vLLM fused rule names back to HF safetensors module names.
        let hf_key = if let Some(prefix) = inner.strip_suffix(".mlp.gate_up_proj.0") {
            format!("{prefix}.mlp.gate_proj")
        } else if let Some(prefix) = inner.strip_suffix(".mlp.gate_up_proj.1") {
            format!("{prefix}.mlp.up_proj")
        } else if let Some(prefix) = inner.strip_suffix(".self_attn.qkv_proj.q") {
            format!("{prefix}.self_attn.q_proj")
        } else if let Some(prefix) = inner.strip_suffix(".self_attn.qkv_proj.k") {
            format!("{prefix}.self_attn.k_proj")
        } else if let Some(prefix) = inner.strip_suffix(".self_attn.qkv_proj.v") {
            format!("{prefix}.self_attn.v_proj")
        } else if let Some(prefix) = inner.strip_suffix(".self_attn.output_gate_proj") {
            format!("{prefix}.self_attn.gate_proj")
        } else {
            inner
        };
        out.insert(hf_key, rate);
    }
    out
}

fn parse_had128_embed(
    shards: &ShardedSafetensors,
    qcfg: Option<&serde_json::Value>,
    lm_prefix: &str,
    vocab_size: usize,
    hidden_size: usize,
) -> Result<Option<Exl3EmbedDesc>> {
    let emb_meta = qcfg
        .and_then(|v| v.get("gguf_embeddings"))
        .and_then(|v| v.as_object())
        .and_then(|m| m.values().next())
        .and_then(|v| v.as_object());

    let weight_tensor = format!("{lm_prefix}embed_tokens.weight");
    let default_su_tensor = format!("{lm_prefix}embed_tokens.had128_su");
    let su_tensor = emb_meta
        .and_then(|m| m.get("su_tensor"))
        .and_then(|v| v.as_str())
        .unwrap_or(&default_su_tensor)
        .to_string();

    if !shards.contains_tensor(&weight_tensor) || !shards.contains_tensor(&su_tensor) {
        return Ok(None);
    }
    let w_info = shards.tensor_info(&weight_tensor)?;
    if w_info.dtype != "U8" || w_info.shape.len() != 2 {
        return Ok(None);
    }
    let exp_row_bytes = had128_iq2_xxs_row_bytes(hidden_size)?;
    if w_info.shape != [vocab_size, exp_row_bytes] {
        return Err(GgufError::InvalidTensorShape {
            name: weight_tensor,
            reason: format!(
                "expected HAD128_IQ2_XXS shape [{vocab_size}, {exp_row_bytes}], got {:?}",
                w_info.shape
            ),
        });
    }
    // Validate `su_tensor` shape & dtype.
    let _ = shards.require_f16(&su_tensor, &[hidden_size])?;

    if let Some(m) = emb_meta {
        if let Some(name) = m.get("ggml_type_name").and_then(|v| v.as_str()) {
            if name != "HAD128_IQ2_XXS" {
                return Err(GgufError::SafetensorsError(format!(
                    "unsupported gguf_embeddings type '{name}' (expected 'HAD128_IQ2_XXS')"
                )));
            }
        }
    }

    Ok(Some(Exl3EmbedDesc {
        loopy_name: "token_embd.weight".to_string(),
        weight_tensor,
        su_tensor,
        vocab_size,
        hidden_size,
        row_bytes: exp_row_bytes,
    }))
}

/// Dequantizes a single logical row `row_idx` from a strip-major EXL3 wire matrix into
/// `dst` (`dst.len() <= cols`), decoding only the single 128-row block containing `row_idx`.
#[allow(clippy::too_many_arguments)]
pub fn dequantize_exl3_row_f32(
    wire: &[u8],
    su_f16: &[u8],
    sv_f16: &[u8],
    rows: usize,
    cols: usize,
    rate: Exl3Rate,
    row_idx: usize,
    dst: &mut [f32],
) -> Result<()> {
    validate_exl3_dims(rows, cols)?;
    if row_idx >= rows {
        return Err(GgufError::BufferSizeMismatch(format!(
            "EXL3 row_idx {row_idx} >= rows {rows}"
        )));
    }
    if dst.len() > cols {
        return Err(GgufError::BufferSizeMismatch(format!(
            "EXL3 row dst len {} > cols {cols}",
            dst.len()
        )));
    }
    let rb = row_idx / EXL3_ROWS;
    let r_in = row_idx % EXL3_ROWS;
    let rb_bytes = rate.wire_bytes(EXL3_ROWS, cols)?;
    let rb_wire = &wire[rb * rb_bytes..(rb + 1) * rb_bytes];
    let hat = decode_exl3_wire_to_f16(rb_wire, EXL3_ROWS, cols, rate)?;
    let sv_val = f16::from_le_bytes([sv_f16[2 * row_idx], sv_f16[2 * row_idx + 1]]).to_f32();
    let su = read_f16_slice(su_f16, cols, "qtip_su")?;

    let mut row_buf = vec![0.0f32; cols];
    let mut col_buf = [0.0f32; EXL3_HADAMARD_BLOCK];
    for c in 0..cols {
        for r in 0..EXL3_ROWS {
            col_buf[r] = hat[r * cols + c].to_f32();
        }
        fwht128_block_inplace(&mut col_buf);
        row_buf[c] = col_buf[r_in] * sv_val;
    }
    fwht128_inplace(&mut row_buf)?;
    for (out, (&v, &s)) in dst.iter_mut().zip(row_buf.iter().zip(su.iter())) {
        *out = v * s;
    }
    Ok(())
}

fn parse_raw_embed(
    shards: &ShardedSafetensors,
    lm_prefix: &str,
    vocab_size: usize,
    hidden_size: usize,
) -> Result<Option<Exl3RawEmbedDesc>> {
    let weight_tensor = format!("{lm_prefix}embed_tokens.weight");
    if !shards.contains_tensor(&weight_tensor) {
        return Ok(None);
    }
    let info = shards.tensor_info(&weight_tensor)?;
    if info.shape.len() != 2 || info.shape != [vocab_size, hidden_size] {
        return Ok(None);
    }
    let ggml_type = match info.dtype.as_str() {
        "BF16" => GgmlType::BF16,
        "F16" => GgmlType::F16,
        "F32" => GgmlType::F32,
        _ => return Ok(None),
    };
    let row_bytes = ggml_type.row_byte_size(hidden_size as u64)?;
    Ok(Some(Exl3RawEmbedDesc {
        loopy_name: "token_embd.weight".to_string(),
        weight_tensor,
        ggml_type,
        vocab_size,
        hidden_size,
        row_bytes,
    }))
}

fn inspect_exl3_matrix(
    shards: &ShardedSafetensors,
    format: Exl3CheckpointFormat,
    hf_prefix: &str,
    loopy_name: &str,
    logical_rows_override: Option<usize>,
    logical_cols_override: Option<usize>,
    dynamic_rates: &HashMap<String, Exl3Rate>,
) -> Result<Option<Exl3MatrixDesc>> {
    match format {
        Exl3CheckpointFormat::OraHumming => {
            let weight_tensor = format!("{hf_prefix}.weight");
            let su_tensor = format!("{hf_prefix}.qtip_su");
            let sv_tensor = format!("{hf_prefix}.qtip_sv");
            let scale_tensor = format!("{hf_prefix}.weight_scale");
            if !shards.contains_tensor(&weight_tensor) || !shards.contains_tensor(&su_tensor) {
                return Ok(None);
            }
            let w_info = shards.tensor_info(&weight_tensor)?;
            if w_info.dtype != "I32" || w_info.shape.len() != 2 {
                return Err(GgufError::InvalidTensorShape {
                    name: weight_tensor,
                    reason: format!(
                        "expected 2D I32 ora EXL3 weight, got {} {:?}",
                        w_info.dtype, w_info.shape
                    ),
                });
            }
            let su_info = shards.tensor_info(&su_tensor)?;
            let sv_info = shards.tensor_info(&sv_tensor)?;
            if su_info.dtype != "F16" || su_info.shape.len() != 1 {
                return Err(GgufError::InvalidTensorShape {
                    name: su_tensor,
                    reason: format!("expected 1D F16 qtip_su, got {} {:?}", su_info.dtype, su_info.shape),
                });
            }
            if sv_info.dtype != "F16" || sv_info.shape.len() != 1 {
                return Err(GgufError::InvalidTensorShape {
                    name: sv_tensor,
                    reason: format!("expected 1D F16 qtip_sv, got {} {:?}", sv_info.dtype, sv_info.shape),
                });
            }
            let n_cols = su_info.shape[0];
            let n_rows = sv_info.shape[0];
            validate_exl3_dims(n_rows, n_cols)?;
            let k16 = w_info.shape[0];
            let w_cols = w_info.shape[1];
            if k16 * EXL3_TILE != n_cols {
                return Err(GgufError::InvalidTensorShape {
                    name: weight_tensor,
                    reason: format!(
                        "weight dim0={k16} (*16={}) != qtip_su len {n_cols}",
                        k16 * EXL3_TILE
                    ),
                });
            }
            if !(w_cols * 4).is_multiple_of(n_rows) {
                return Err(GgufError::InvalidTensorShape {
                    name: weight_tensor,
                    reason: format!(
                        "weight dim1={w_cols} incompatible with qtip_sv len {n_rows}"
                    ),
                });
            }
            let k2 = (w_cols * 4) / n_rows;
            let rate = Exl3Rate::from_k2(k2).ok_or_else(|| {
                GgufError::SafetensorsError(format!(
                    "{weight_tensor}: unsupported EXL3 k2={k2} (expected 3..=10 or 12 for K1.5..K6)"
                ))
            })?;

            // Cross-check rate against `quantization_config.dynamic` when present.
            let dyn_key = hf_prefix
                .strip_prefix("model.language_model.")
                .or_else(|| hf_prefix.strip_prefix("model."))
                .unwrap_or(hf_prefix);
            if let Some(&cfg_rate) = dynamic_rates.get(dyn_key) {
                if cfg_rate != rate {
                    return Err(GgufError::SafetensorsError(format!(
                        "{weight_tensor}: shape rate {} != config dynamic rate {}",
                        rate.label(),
                        cfg_rate.label()
                    )));
                }
            }

            // Validate strictly unit `weight_scale` if present.
            let scale_opt = if shards.contains_tensor(&scale_tensor) {
                let s_info = shards.tensor_info(&scale_tensor)?;
                let s_bytes = shards.tensor_bytes(&scale_tensor)?;
                let all_ones = match s_info.dtype.as_str() {
                    "F16" => s_bytes
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .all(|&c| f16::from_le_bytes(c).to_f32() == 1.0),
                    "BF16" => s_bytes
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .all(|&c| f32::from_bits((u16::from_le_bytes(c) as u32) << 16) == 1.0),
                    "F32" => s_bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .all(|&c| f32::from_le_bytes(c) == 1.0),
                    _ => false,
                };
                if !all_ones {
                    return Err(GgufError::SafetensorsError(format!(
                        "{scale_tensor}: EXL3 requires strictly unit (1.0) weight_scale"
                    )));
                }
                Some(scale_tensor)
            } else {
                None
            };

            let logical_rows = logical_rows_override.unwrap_or(n_rows);
            if logical_rows == 0 || logical_rows > n_rows {
                return Err(GgufError::InvalidTensorShape {
                    name: weight_tensor,
                    reason: format!("logical_rows={logical_rows} out of range 1..={n_rows}"),
                });
            }
            let logical_cols = logical_cols_override.unwrap_or(n_cols);
            if logical_cols == 0 || logical_cols > n_cols {
                return Err(GgufError::InvalidTensorShape {
                    name: weight_tensor,
                    reason: format!("logical_cols={logical_cols} out of range 1..={n_cols}"),
                });
            }

            Ok(Some(Exl3MatrixDesc {
                loopy_name: loopy_name.to_string(),
                hf_prefix: hf_prefix.to_string(),
                weight_tensor,
                su_tensor,
                sv_tensor,
                scale_tensor: scale_opt,
                rate,
                n_rows,
                logical_rows,
                n_cols,
                logical_cols,
                format,
            }))
        }
        Exl3CheckpointFormat::NativeExl3 => {
            let weight_tensor = format!("{hf_prefix}.trellis");
            let su_tensor = format!("{hf_prefix}.suh");
            let sv_tensor = format!("{hf_prefix}.svh");
            let mul1_tensor = format!("{hf_prefix}.mul1");
            if !shards.contains_tensor(&weight_tensor) {
                return Ok(None);
            }
            let w_info = shards.tensor_info(&weight_tensor)?;
            if w_info.dtype != "I16" || w_info.shape.len() != 3 {
                return Err(GgufError::InvalidTensorShape {
                    name: weight_tensor,
                    reason: format!(
                        "expected 3D I16 native EXL3 trellis, got {} {:?}",
                        w_info.dtype, w_info.shape
                    ),
                });
            }
            let (k16, n16, w16) = (w_info.shape[0], w_info.shape[1], w_info.shape[2]);
            let n_cols = k16 * EXL3_TILE;
            let n_rows = n16 * EXL3_TILE;
            validate_exl3_dims(n_rows, n_cols)?;
            if !w16.is_multiple_of(8) {
                return Err(GgufError::InvalidTensorShape {
                    name: weight_tensor,
                    reason: format!("trellis dim2={w16} not divisible by 8"),
                });
            }
            let rate = Exl3Rate::from_k2(w16 / 8).ok_or_else(|| {
                GgufError::SafetensorsError(format!(
                    "{weight_tensor}: unsupported EXL3 k2={} (expected 3..=10 or 12)",
                    w16 / 8
                ))
            })?;
            let _ = shards.require_f16(&su_tensor, &[n_cols])?;
            let _ = shards.require_f16(&sv_tensor, &[n_rows])?;
            if !shards.contains_tensor(&mul1_tensor) {
                return Err(GgufError::SafetensorsError(format!(
                    "{hf_prefix}: missing '.mul1' codebook marker (only mul1 is supported)"
                )));
            }
            let m_bytes = shards.tensor_bytes(&mul1_tensor)?;
            if m_bytes.len() != 4 || u32::from_le_bytes(m_bytes.try_into().unwrap()) != EXL3_MUL1_MULT {
                return Err(GgufError::SafetensorsError(format!(
                    "{mul1_tensor}: invalid mul1 marker value (expected {EXL3_MUL1_MULT:#010x})"
                )));
            }
            let logical_rows = logical_rows_override.unwrap_or(n_rows);
            if logical_rows == 0 || logical_rows > n_rows {
                return Err(GgufError::InvalidTensorShape {
                    name: weight_tensor,
                    reason: format!("logical_rows={logical_rows} out of range 1..={n_rows}"),
                });
            }
            let logical_cols = logical_cols_override.unwrap_or(n_cols);
            if logical_cols == 0 || logical_cols > n_cols {
                return Err(GgufError::InvalidTensorShape {
                    name: weight_tensor,
                    reason: format!("logical_cols={logical_cols} out of range 1..={n_cols}"),
                });
            }
            Ok(Some(Exl3MatrixDesc {
                loopy_name: loopy_name.to_string(),
                hf_prefix: hf_prefix.to_string(),
                weight_tensor,
                su_tensor,
                sv_tensor,
                scale_tensor: None,
                rate,
                n_rows,
                logical_rows,
                n_cols,
                logical_cols,
                format,
            }))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::quantize_row_iq2_xxs;
    use std::io::Write;

    /// Deterministic PRNG for reproducible synthetic tests.
    struct XorShift64(u64);
    impl XorShift64 {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn next_u32(&mut self) -> u32 {
            self.next_u64() as u32
        }
        fn next_f32(&mut self) -> f32 {
            ((self.next_u32() as f64 / u32::MAX as f64) * 2.0 - 1.0) as f32
        }
    }

    #[test]
    fn mul1_codebook_exact_constants_and_lut_parity() {
        // Verify exact FP16 constants from ExLlamaV3 / ora-vllm.
        assert_eq!(f16::from_bits(EXL3_MUL1_K_INV_F16_BITS).to_f64(), 0.00676727294921875);
        assert_eq!(f16::from_bits(EXL3_MUL1_K_BIAS_F16_BITS).to_f64(), -10.3828125);
        assert_eq!(f16::from_bits(EXL3_MUL1_BYTESUM_BIAS as u16).to_f64(), 1024.0);

        // Verify LUT matches direct decode bit-for-bit AND f32 mul+add matches f64->f16 across all 65,536 states.
        let lut = exl3_mul1_lut_f16();
        let k_inv_f32 = f16::from_bits(EXL3_MUL1_K_INV_F16_BITS).to_f32();
        let k_bias_f32 = f16::from_bits(EXL3_MUL1_K_BIAS_F16_BITS).to_f32();
        for s in 0u32..65536 {
            let direct = exl3_mul1_decode_f16(s as u16);
            assert_eq!(lut[s as usize].to_bits(), direct.to_bits());

            let x = s.wrapping_mul(EXL3_MUL1_MULT);
            let bs = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + (x >> 24);
            let h_f32 = (1024 + bs) as f32;
            let from_f32 = f16::from_f32(h_f32 * k_inv_f32 + k_bias_f32);
            assert_eq!(from_f32.to_bits(), direct.to_bits(), "state {s}");
        }
        // State 0: x = 0 -> bs = 0 -> h = 1024 -> 1024 * 0.00676727294921875 - 10.3828125 = -3.453125
        assert_eq!(lut[0].to_f32(), -3.453125);
    }

    #[test]
    fn fwht128_is_orthonormal_and_self_inverse() {
        let mut rng = XorShift64(0xDEAD_BEEF_CAFE_BABEu64);
        let mut orig = [0.0f32; 128];
        for v in &mut orig {
            *v = rng.next_f32() * 3.0;
        }
        let norm_in: f32 = orig.iter().map(|v| v * v).sum();

        let mut buf = orig;
        fwht128_block_inplace(&mut buf);
        let norm_mid: f32 = buf.iter().map(|v| v * v).sum();
        assert!((norm_in - norm_mid).abs() < 1e-3, "norm_in={norm_in} norm_mid={norm_mid}");

        // Compare against explicit Sylvester matrix multiplication.
        let mut h = vec![vec![1.0f64]];
        for _ in 0..7 {
            let n = h.len();
            let mut next = vec![vec![0.0f64; n * 2]; n * 2];
            for r in 0..n {
                for c in 0..n {
                    let v = h[r][c];
                    next[r][c] = v;
                    next[r][c + n] = v;
                    next[r + n][c] = v;
                    next[r + n][c + n] = -v;
                }
            }
            h = next;
        }
        let inv = (128.0f64).sqrt().recip();
        for r in 0..128 {
            let expected: f64 = (0..128).map(|c| h[r][c] * orig[c] as f64).sum::<f64>() * inv;
            assert!(
                (buf[r] as f64 - expected).abs() < 1e-5,
                "idx {r}: got {} expected {expected}",
                buf[r]
            );
        }

        // Self-inverse check.
        fwht128_block_inplace(&mut buf);
        for i in 0..128 {
            assert!(
                (buf[i] - orig[i]).abs() < 1e-5,
                "inv idx {i}: got {} orig {}",
                buf[i],
                orig[i]
            );
        }
    }

    /// Reference bit-by-bit state extractor matching `ora-vllm` `decode_states` / `decode_states_frac`
    /// directly on the MSB-first bit ring, independent of the funnel-shift lane decoder.
    fn ref_decode_tile_bit_by_bit(tile_u32: &[u32], rate: Exl3Rate) -> [[f16; 16]; 16] {
        let k2 = rate.k2();
        let ring = 128 * k2;
        let mut bits = vec![0u8; ring];
        for (wi, &w) in tile_u32.iter().enumerate() {
            for b in 0..32 {
                bits[wi * 32 + b] = ((w >> (31 - b)) & 1) as u8;
            }
        }
        let mut out = [[f16::ZERO; 16]; 16];
        for i in 0..256usize {
            let end = ((i + 1) * k2) >> 1;
            let mut state = 0u16;
            for b in 0..16usize {
                let pos = (end + ring - 16 + b) % ring;
                state = (state << 1) | (bits[pos] as u16);
            }
            let r = ((i >> 5) & 7) + (((i >> 2) & 1) << 3);
            let c = (((i >> 3) & 3) << 1) + (((i >> 1) & 1) << 3) + (i & 1);
            out[r][c] = exl3_mul1_decode_f16(state);
        }
        out
    }

    /// Converts unrotated `u32[4*k2]` wire tiles back into `ora-vllm` rotated canonical humming
    /// `I32 [K/16, (N*k2)/4]` bytes so we can test the full `ora-vllm -> exact_wire -> decode` path.
    fn make_ora_humming_from_native(native_i16: &[u8], rows: usize, cols: usize, rate: Exl3Rate) -> Vec<u8> {
        let k16 = cols / EXL3_TILE;
        let n16 = rows / EXL3_TILE;
        let w16 = rate.u16_words_per_tile();
        let tile_bytes = rate.tile_bytes();
        let r_int = rate.rate_int();
        let mut out = vec![0u8; native_i16.len()];

        for t in 0..(k16 * n16) {
            let src = &native_i16[t * tile_bytes..(t + 1) * tile_bytes];
            let dst = &mut out[t * tile_bytes..(t + 1) * tile_bytes];
            // Native trellis stores pair-swapped unrotated u16s -> undo swap to get MSB-first unrot.
            let mut unrot = [0u16; 96];
            for p in 0..(w16 / 2) {
                let lo = u16::from_le_bytes([src[4 * p], src[4 * p + 1]]);
                let hi = u16::from_le_bytes([src[4 * p + 2], src[4 * p + 3]]);
                unrot[2 * p] = hi;
                unrot[2 * p + 1] = lo;
            }
            // Rotate right by (16 - r_int): prev << r_int | cur >> (16 - r_int).
            for j in 0..w16 {
                let prev = if j == 0 { unrot[w16 - 1] } else { unrot[j - 1] };
                let rot = (prev << r_int) | (unrot[j] >> (16 - r_int));
                dst[2 * j..2 * j + 2].copy_from_slice(&rot.to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn all_six_rates_bit_exact_decode_and_matvec_parity() {
        let mut rng = XorShift64(0x1234_5678_9ABC_DEF0u64);
        let rows = 128usize;
        let cols = 256usize;

        for rate in Exl3Rate::ALL {
            let tile_words = rate.words_per_tile();
            let n_tiles = (rows / EXL3_TILE) * (cols / EXL3_TILE);
            let mut native_bytes = Vec::with_capacity(n_tiles * rate.tile_bytes());
            for _ in 0..(n_tiles * tile_words) {
                native_bytes.extend_from_slice(&rng.next_u32().to_le_bytes());
            }

            // 1. Verify ora-vllm rotated humming -> strip-major wire matches native trellis -> strip-major wire bit-for-bit.
            let ora_humming = make_ora_humming_from_native(&native_bytes, rows, cols, rate);
            let wire_from_ora = pack_exl3_from_ora_humming(&ora_humming, rows, cols, rate).unwrap();
            let wire_from_native =
                pack_exl3_from_native_trellis(&native_bytes, rows, cols, rate).unwrap();
            assert_eq!(wire_from_ora, wire_from_native, "ora vs native wire mismatch for {rate:?}");

            // Unpack back to native trellis bit-for-bit.
            let unpacked = unpack_exl3_wire_to_native_trellis(&wire_from_ora, rows, cols, rate).unwrap();
            assert_eq!(unpacked, native_bytes, "unpack mismatch for {rate:?}");

            // 2. Verify tile decoder matches bit-by-bit independent ring extractor bit-for-bit on every tile.
            let tile_bytes = rate.tile_bytes();
            let mut tile_u32 = vec![0u32; tile_words];
            let mut got_tile = [[f16::ZERO; 16]; 16];
            for tile_idx in 0..n_tiles {
                let raw = &wire_from_ora[tile_idx * tile_bytes..(tile_idx + 1) * tile_bytes];
                for p in 0..tile_words {
                    tile_u32[p] = u32::from_le_bytes([
                        raw[4 * p],
                        raw[4 * p + 1],
                        raw[4 * p + 2],
                        raw[4 * p + 3],
                    ]);
                }
                decode_exl3_tile_f16(&tile_u32, rate, &mut got_tile);
                let ref_tile = ref_decode_tile_bit_by_bit(&tile_u32, rate);
                for r in 0..16 {
                    for c in 0..16 {
                        assert_eq!(
                            got_tile[r][c].to_bits(),
                            ref_tile[r][c].to_bits(),
                            "{rate:?} tile {tile_idx} ({r},{c})"
                        );
                    }
                }
            }

            // 3. Verify pack_exl3_tile_from_states roundtrip on valid trellis state chain.
            let ka = rate.k2() >> 1;
            let kb = (rate.k2() + 1) >> 1;
            let mut ring_bits = vec![0u8; 128 * rate.k2()];
            for b in &mut ring_bits {
                *b = (rng.next_u32() & 1) as u8;
            }
            let mut states = [0u16; 256];
            let mut cur_end = 0usize;
            for (i, st) in states.iter_mut().enumerate() {
                cur_end += if (i & 1) == 0 { ka } else { kb };
                let mut s = 0u16;
                for b in 0..16 {
                    let pos = (cur_end + ring_bits.len() - 16 + b) % ring_bits.len();
                    s = (s << 1) | (ring_bits[pos] as u16);
                }
                *st = s;
            }
            let mut packed_u32 = vec![0u32; tile_words];
            pack_exl3_tile_from_states(&states, rate, &mut packed_u32);
            decode_exl3_tile_f16(&packed_u32, rate, &mut got_tile);
            for (i, &st) in states.iter().enumerate() {
                let r = ((i >> 5) & 7) + (((i >> 2) & 1) << 3);
                let c = (((i >> 3) & 3) << 1) + (((i >> 1) & 1) << 3) + (i & 1);
                assert_eq!(
                    got_tile[r][c].to_bits(),
                    exl3_mul1_decode_f16(st).to_bits(),
                    "pack_exl3_tile_from_states mismatch for {rate:?} i={i}"
                );
            }

            // 4. Verify exl3_matvec_f32 matches dense W_eff @ x within < 1e-5 FP32 using arbitrary non-unit su/sv!
            let mut su_bytes = Vec::with_capacity(cols * 2);
            for _ in 0..cols {
                let v = f16::from_f32(rng.next_f32() * 0.02);
                su_bytes.extend_from_slice(&v.to_le_bytes());
            }
            let mut sv_bytes = Vec::with_capacity(rows * 2);
            for _ in 0..rows {
                let v = f16::from_f32(rng.next_f32() * 2.5);
                sv_bytes.extend_from_slice(&v.to_le_bytes());
            }
            let x: Vec<f32> = (0..cols).map(|_| rng.next_f32() * 0.5).collect();

            let w_eff =
                dequantize_exl3_matrix_f32(&wire_from_ora, &su_bytes, &sv_bytes, rows, cols, rate)
                    .unwrap();
            let y_fast =
                exl3_matvec_f32(&wire_from_ora, &su_bytes, &sv_bytes, rows, cols, rate, &x).unwrap();

            let mut max_err = 0.0f32;
            for r in 0..rows {
                let mut ref_y = 0.0f64;
                for c in 0..cols {
                    ref_y += w_eff[r * cols + c] as f64 * x[c] as f64;
                }
                let err = (y_fast[r] - ref_y as f32).abs();
                max_err = max_err.max(err);
            }
            assert!(
                max_err < 1e-5,
                "{rate:?}: exl3_matvec_f32 vs W_eff @ x max_err={max_err}"
            );
        }
    }

    #[test]
    fn had128_iq2_xxs_row_decode_matches_explicit_formula() {
        let mut rng = XorShift64(0x9876_5432_10FE_DCBAu64);
        let hidden = 512usize;
        let orig: Vec<f32> = (0..hidden).map(|_| rng.next_f32() * 0.5).collect();
        let su_f32: Vec<f32> = (0..hidden)
            .map(|_| if (rng.next_u32() & 1) == 0 { 1.0 } else { -1.0 })
            .collect();
        let mut su_f16 = Vec::with_capacity(hidden * 2);
        for &s in &su_f32 {
            su_f16.extend_from_slice(&f16::from_f32(s).to_le_bytes());
        }

        // Forward quantize: pre-rotate = H_128(orig * su), then IQ2_XXS quantize.
        let mut pre: Vec<f32> = orig.iter().zip(&su_f32).map(|(&v, &s)| v * s).collect();
        fwht128_inplace(&mut pre).unwrap();
        let row_bytes = quantize_row_iq2_xxs(&pre).unwrap();
        assert_eq!(row_bytes.len(), had128_iq2_xxs_row_bytes(hidden).unwrap());

        let mut got = vec![0.0f32; hidden];
        dequantize_row_had128_iq2_xxs(&row_bytes, &su_f16, &mut got).unwrap();

        // Explicit reference: dequant_iq2_xxs -> H_128 -> * su.
        let mut expected = vec![0.0f32; hidden];
        dequantize_row_iq2_xxs(&row_bytes, &mut expected).unwrap();
        fwht128_inplace(&mut expected).unwrap();
        for (v, &s) in expected.iter_mut().zip(&su_f32) {
            *v *= s;
        }
        assert_eq!(got, expected);

        // Sanity check cosine similarity against original vector (IQ2_XXS ~2 bpw -> cos > 0.9).
        let dot: f64 = orig.iter().zip(&got).map(|(&a, &b)| a as f64 * b as f64).sum();
        let na: f64 = orig.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = got.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
        let cos = dot / (na * nb);
        assert!(cos > 0.90, "HAD128_IQ2_XXS roundtrip cosine too low: {cos}");
    }

    fn write_safetensors(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
        let mut header_map = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, dtype, shape, data) in tensors {
            let lo = payload.len();
            payload.extend_from_slice(data);
            let hi = payload.len();
            header_map.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [lo, hi],
                }),
            );
        }
        let header = serde_json::Value::Object(header_map).to_string();
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        f.write_all(header.as_bytes()).unwrap();
        f.write_all(&payload).unwrap();
    }

    #[test]
    fn sharded_ora_and_native_exl3_checkpoints_load_and_match() {
        let dir_ora = std::env::temp_dir().join(format!(
            "loopy_exl3_ora_test_{}_{}",
            std::process::id(),
            line!()
        ));
        let dir_nat = std::env::temp_dir().join(format!(
            "loopy_exl3_nat_test_{}_{}",
            std::process::id(),
            line!()
        ));
        let _ = std::fs::remove_dir_all(&dir_ora);
        let _ = std::fs::remove_dir_all(&dir_nat);
        std::fs::create_dir_all(&dir_ora).unwrap();
        std::fs::create_dir_all(&dir_nat).unwrap();

        let mut rng = XorShift64(0xCAFE_BABE_1111_2222u64);
        let d = 256usize;
        let ff = 256usize;
        let vocab_logical = 192usize;
        let vocab_padded = 256usize;

        // Helper to generate random native trellis + matching ora humming + su + sv + unit scale.
        let mut gen_mat = |rows: usize, cols: usize, rate: Exl3Rate| {
            let n_bytes = rate.wire_bytes(rows, cols).unwrap();
            let mut native = vec![0u8; n_bytes];
            for chunk in native.as_chunks_mut::<4>().0 {
                *chunk = rng.next_u32().to_le_bytes();
            }
            let ora = make_ora_humming_from_native(&native, rows, cols, rate);
            let mut su = Vec::with_capacity(cols * 2);
            for _ in 0..cols {
                su.extend_from_slice(&f16::from_f32(rng.next_f32() * 0.1).to_le_bytes());
            }
            let mut sv = Vec::with_capacity(rows * 2);
            for _ in 0..rows {
                sv.extend_from_slice(&f16::from_f32(rng.next_f32() * 1.5).to_le_bytes());
            }
            let mut ws = Vec::with_capacity(rows * 2);
            for _ in 0..rows {
                ws.extend_from_slice(&f16::from_f32(1.0).to_le_bytes());
            }
            (native, ora, su, sv, ws)
        };

        let (q_nat, q_ora, q_su, q_sv, q_ws) = gen_mat(d, d, Exl3Rate::K1_5);
        let (o_nat, o_ora, o_su, o_sv, o_ws) = gen_mat(d, d, Exl3Rate::K3_5);
        let (h_nat, h_ora, h_su, h_sv, h_ws) = gen_mat(vocab_padded, d, Exl3Rate::K2);

        // HAD128_IQ2_XXS embeddings
        let row_bytes = had128_iq2_xxs_row_bytes(d).unwrap();
        let mut emb_table = Vec::with_capacity(vocab_logical * row_bytes);
        for _ in 0..vocab_logical {
            let row: Vec<f32> = (0..d).map(|_| rng.next_f32() * 0.25).collect();
            emb_table.extend_from_slice(&quantize_row_iq2_xxs(&row).unwrap());
        }
        let mut emb_su = Vec::with_capacity(d * 2);
        for _ in 0..d {
            let s = if (rng.next_u32() & 1) == 0 { 1.0f32 } else { -1.0f32 };
            emb_su.extend_from_slice(&f16::from_f32(s).to_le_bytes());
        }
        let mut norm_bf16 = Vec::with_capacity(d * 2);
        for _ in 0..d {
            let bits = (1.0f32.to_bits() >> 16) as u16;
            norm_bf16.extend_from_slice(&bits.to_le_bytes());
        }

        // Write 2-shard Ora checkpoint.
        let shard1_tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = vec![
            ("model.language_model.embed_tokens.weight", "U8", vec![vocab_logical, row_bytes], emb_table.clone()),
            ("model.language_model.embed_tokens.had128_su", "F16", vec![d], emb_su.clone()),
            ("model.language_model.layers.0.input_layernorm.weight", "BF16", vec![d], norm_bf16.clone()),
            ("model.language_model.layers.0.self_attn.q_proj.weight", "I32", vec![d / 16, (d * Exl3Rate::K1_5.k2()) / 4], q_ora),
            ("model.language_model.layers.0.self_attn.q_proj.qtip_su", "F16", vec![d], q_su.clone()),
            ("model.language_model.layers.0.self_attn.q_proj.qtip_sv", "F16", vec![d], q_sv.clone()),
            ("model.language_model.layers.0.self_attn.q_proj.weight_scale", "F16", vec![d, 1], q_ws),
            ("model.language_model.layers.0.self_attn.o_proj.weight", "I32", vec![d / 16, (d * Exl3Rate::K3_5.k2()) / 4], o_ora),
            ("model.language_model.layers.0.self_attn.o_proj.qtip_su", "F16", vec![d], o_su.clone()),
            ("model.language_model.layers.0.self_attn.o_proj.qtip_sv", "F16", vec![d], o_sv.clone()),
            ("model.language_model.layers.0.self_attn.o_proj.weight_scale", "F16", vec![d, 1], o_ws),
        ];
        let shard2_tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = vec![
            ("model.language_model.norm.weight", "BF16", vec![d], norm_bf16.clone()),
            ("lm_head.weight", "I32", vec![d / 16, (vocab_padded * Exl3Rate::K2.k2()) / 4], h_ora),
            ("lm_head.qtip_su", "F16", vec![d], h_su.clone()),
            ("lm_head.qtip_sv", "F16", vec![vocab_padded], h_sv.clone()),
            ("lm_head.weight_scale", "F16", vec![vocab_padded, 1], h_ws),
        ];
        write_safetensors(&dir_ora.join("model-00001-of-00002.safetensors"), &shard1_tensors);
        write_safetensors(&dir_ora.join("model-00002-of-00002.safetensors"), &shard2_tensors);
        let mut wmap = serde_json::Map::new();
        for (n, _, _, _) in &shard1_tensors {
            wmap.insert((*n).to_string(), serde_json::json!("model-00001-of-00002.safetensors"));
        }
        for (n, _, _, _) in &shard2_tensors {
            wmap.insert((*n).to_string(), serde_json::json!("model-00002-of-00002.safetensors"));
        }
        std::fs::write(
            dir_ora.join("model.safetensors.index.json"),
            serde_json::json!({"weight_map": wmap}).to_string(),
        )
        .unwrap();
        std::fs::write(
            dir_ora.join("config.json"),
            serde_json::json!({
                "model_type": "muse_glimmer",
                "text_config": {
                    "model_type": "muse_glimmer_text",
                    "num_hidden_layers": 1,
                    "hidden_size": d,
                    "intermediate_size": ff,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 2,
                    "head_dim": 128,
                    "vocab_size": vocab_logical,
                    "max_position_embeddings": 8192,
                    "sliding_window": 2048,
                    "rms_norm_eps": 1e-5,
                    "post_norm_eps": 1e-8,
                    "qk_scale_factor": 3.87,
                    "output_multiplier": 0.2,
                    "final_logit_softcapping": 20.0,
                    "layer_types": ["sliding_attention"],
                    "layer_rope_theta": [500000.0]
                },
                "quantization_config": {
                    "quant_method": "ora",
                    "use_qtip_trellis": true,
                    "qtip_codebook": "mul1",
                    "qtip_hadamard_block": 128,
                    "dynamic": {
                        "+:^.*layers\\.0\\.self_attn\\.qkv_proj\\.q$": {"b_dtype": "uint1", "qtip_half_rate": true},
                        "+:^.*layers\\.0\\.self_attn\\.o_proj$": {"b_dtype": "uint3", "qtip_half_rate": true},
                        "+:^.*lm_head$": {"b_dtype": "uint2", "qtip_half_rate": null}
                    },
                    "gguf_embeddings": {
                        "model.embed_tokens": {
                            "ggml_type": 16,
                            "ggml_type_name": "HAD128_IQ2_XXS",
                            "had128": true,
                            "su_tensor": "model.language_model.embed_tokens.had128_su",
                            "vocab_size": vocab_logical,
                            "hidden_size": d,
                            "row_bytes": row_bytes
                        }
                    },
                    "lm_head_trellis": {
                        "logical_vocab_size": vocab_logical,
                        "padded_vocab_size": vocab_padded,
                        "padding_rows": vocab_padded - vocab_logical,
                        "hidden_size": d,
                        "rate": 2,
                        "codebook": "mul1"
                    }
                }
            })
            .to_string(),
        )
        .unwrap();

        // Write single-file Native ExLlamaV3 checkpoint with identical weights.
        let mul1_marker = EXL3_MUL1_MULT.to_le_bytes().to_vec();
        let nat_tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = vec![
            ("model.language_model.layers.0.input_layernorm.weight", "BF16", vec![d], norm_bf16.clone()),
            ("model.language_model.norm.weight", "BF16", vec![d], norm_bf16),
            ("model.language_model.layers.0.self_attn.q_proj.trellis", "I16", vec![d / 16, d / 16, 8 * Exl3Rate::K1_5.k2()], q_nat),
            ("model.language_model.layers.0.self_attn.q_proj.suh", "F16", vec![d], q_su),
            ("model.language_model.layers.0.self_attn.q_proj.svh", "F16", vec![d], q_sv),
            ("model.language_model.layers.0.self_attn.q_proj.mul1", "I32", vec![], mul1_marker.clone()),
            ("model.language_model.layers.0.self_attn.o_proj.trellis", "I16", vec![d / 16, d / 16, 8 * Exl3Rate::K3_5.k2()], o_nat),
            ("model.language_model.layers.0.self_attn.o_proj.suh", "F16", vec![d], o_su),
            ("model.language_model.layers.0.self_attn.o_proj.svh", "F16", vec![d], o_sv),
            ("model.language_model.layers.0.self_attn.o_proj.mul1", "I32", vec![], mul1_marker.clone()),
            ("lm_head.trellis", "I16", vec![d / 16, vocab_padded / 16, 8 * Exl3Rate::K2.k2()], h_nat),
            ("lm_head.suh", "F16", vec![d], h_su),
            ("lm_head.svh", "F16", vec![vocab_padded], h_sv),
            ("lm_head.mul1", "I32", vec![], mul1_marker),
        ];
        write_safetensors(&dir_nat.join("model.safetensors"), &nat_tensors);
        std::fs::write(
            dir_nat.join("config.json"),
            serde_json::json!({
                "model_type": "muse_glimmer",
                "num_hidden_layers": 1,
                "hidden_size": d,
                "intermediate_size": ff,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "vocab_size": vocab_logical
            })
            .to_string(),
        )
        .unwrap();
        std::fs::write(
            dir_nat.join("quantization_config.json"),
            serde_json::json!({"quant_method": "exl3", "codebook": "mul1"}).to_string(),
        )
        .unwrap();

        assert!(Exl3Checkpoint::is_exl3_dir(&dir_ora));
        assert!(Exl3Checkpoint::is_exl3_dir(&dir_nat));

        let ckpt_ora = Exl3Checkpoint::open(&dir_ora).unwrap();
        let ckpt_nat = Exl3Checkpoint::open(&dir_nat).unwrap();
        assert_eq!(ckpt_ora.config().format, Exl3CheckpointFormat::OraHumming);
        assert_eq!(ckpt_nat.config().format, Exl3CheckpointFormat::NativeExl3);
        assert_eq!(ckpt_ora.config().qk_scale_factor, 3.87);
        assert_eq!(ckpt_ora.config().lm_head_logical_vocab, vocab_logical);
        assert_eq!(ckpt_ora.config().lm_head_padded_vocab, vocab_padded);
        assert!(ckpt_ora.embed_had128().is_some());

        for name in ["blk.0.attn_q.weight", "blk.0.attn_output.weight", "output.weight"] {
            let m_ora = ckpt_ora.matrix_by_loopy_name(name).unwrap();
            let m_nat = ckpt_nat.matrix_by_loopy_name(name).unwrap();
            assert_eq!(m_ora.rate, m_nat.rate);
            assert_eq!(m_ora.n_rows, m_nat.n_rows);
            assert_eq!(m_ora.n_cols, m_nat.n_cols);
            assert_eq!(
                ckpt_ora.pack_matrix_wire(m_ora).unwrap(),
                ckpt_nat.pack_matrix_wire(m_nat).unwrap(),
                "packed wire mismatch for {name}"
            );
            assert_eq!(
                ckpt_ora.matrix_su_bytes(m_ora).unwrap(),
                ckpt_nat.matrix_su_bytes(m_nat).unwrap()
            );
            assert_eq!(
                ckpt_ora.matrix_sv_bytes(m_ora).unwrap(),
                ckpt_nat.matrix_sv_bytes(m_nat).unwrap()
            );
        }

        // Verify HAD128_IQ2_XXS embedding row read from checkpoint.
        let mut row0 = vec![0.0f32; d];
        ckpt_ora.read_embed_row_f32(5, &mut row0).unwrap();
        let mut row0_ref = vec![0.0f32; d];
        dequantize_row_had128_iq2_xxs(&emb_table[5 * row_bytes..6 * row_bytes], &emb_su, &mut row0_ref)
            .unwrap();
        assert_eq!(row0, row0_ref);

        let _ = std::fs::remove_dir_all(&dir_ora);
        let _ = std::fs::remove_dir_all(&dir_nat);
    }

    #[test]
    fn qwen3_native_exl3_checkpoint_loads_all_embed_modes_and_padded_dims() {
        struct LocalRng(u64);
        impl LocalRng {
            fn next_u32(&mut self) -> u32 {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                self.0 as u32
            }
        }
        let mut rng = LocalRng(0x9E30_A1B2_C3D4_E5F6);
        let d = 256usize;
        let ff_logical = 320usize; // N % 128 != 0 AND K % 256 != 0!
        let ff_pad_n = 384usize;
        let ff_pad_k = 512usize;
        let q_dim = 512usize; // 4 heads * 128
        let kv_dim = 128usize; // 1 kv head * 128
        let hd = 128usize;
        let vocab_logical = 192usize;
        let vocab_padded = 256usize;
        let mul1 = EXL3_MUL1_MULT.to_le_bytes().to_vec();

        let make_nat = |rng: &mut LocalRng, rows: usize, cols: usize, rate: Exl3Rate| {
            let n_k16 = cols / 16;
            let n_n16 = rows / 16;
            let u16_per_tile = 8 * rate.k2();
            let mut nat_bytes = Vec::with_capacity(n_k16 * n_n16 * u16_per_tile * 2);
            for _ in 0..(n_k16 * n_n16 * u16_per_tile) {
                nat_bytes.extend_from_slice(&((rng.next_u32() & 0xFFFF) as u16).to_le_bytes());
            }
            let su: Vec<u8> = (0..cols)
                .flat_map(|_| f16::from_f32(if (rng.next_u32() & 1) == 0 { 1.0 } else { -1.0 }).to_le_bytes())
                .collect();
            let sv: Vec<u8> = (0..rows)
                .flat_map(|_| f16::from_f32(if (rng.next_u32() & 1) == 0 { 0.1 } else { -0.1 }).to_le_bytes())
                .collect();
            (nat_bytes, su, sv)
        };

        let make_bf16 = |n: usize, base: f32| -> Vec<u8> {
            (0..n)
                .flat_map(|i| {
                    let v = base + (i as f32) * 1e-3;
                    ((v.to_bits() >> 16) as u16).to_le_bytes()
                })
                .collect()
        };

        let add_nat_mat = |tensors: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
                           prefix: &str,
                           rows: usize,
                           cols: usize,
                           rate: Exl3Rate,
                           nat: Vec<u8>,
                           su: Vec<u8>,
                           sv: Vec<u8>,
                           mul1: &[u8]| {
            tensors.push((
                format!("{prefix}.trellis"),
                "I16",
                vec![cols / 16, rows / 16, 8 * rate.k2()],
                nat,
            ));
            tensors.push((format!("{prefix}.suh"), "F16", vec![cols], su));
            tensors.push((format!("{prefix}.svh"), "F16", vec![rows], sv));
            tensors.push((format!("{prefix}.mul1"), "I32", vec![], mul1.to_vec()));
        };

        let build_layer_tensors = |rng: &mut LocalRng| {
            let mut tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = vec![
                ("model.layers.0.input_layernorm.weight".into(), "BF16", vec![d], make_bf16(d, 0.9)),
                ("model.layers.0.post_attention_layernorm.weight".into(), "BF16", vec![d], make_bf16(d, 1.1)),
                ("model.layers.0.self_attn.q_norm.weight".into(), "BF16", vec![hd], make_bf16(hd, 1.2)),
                ("model.layers.0.self_attn.k_norm.weight".into(), "BF16", vec![hd], make_bf16(hd, 0.8)),
                ("model.norm.weight".into(), "BF16", vec![d], make_bf16(d, 1.0)),
            ];

            for (pfx, r, c, rate) in [
                ("model.layers.0.self_attn.q_proj", q_dim, d, Exl3Rate::K1_5),
                ("model.layers.0.self_attn.k_proj", kv_dim, d, Exl3Rate::K4),
                ("model.layers.0.self_attn.v_proj", kv_dim, d, Exl3Rate::K4),
                ("model.layers.0.self_attn.o_proj", d, q_dim, Exl3Rate::K2),
                ("model.layers.0.mlp.gate_proj", ff_pad_n, d, Exl3Rate::K1_5),
                ("model.layers.0.mlp.up_proj", ff_pad_n, d, Exl3Rate::K2),
                ("model.layers.0.mlp.down_proj", d, ff_pad_k, Exl3Rate::K2_5),
            ] {
                let (nat, su, sv) = make_nat(rng, r, c, rate);
                add_nat_mat(&mut tensors, pfx, r, c, rate, nat, su, sv, &mul1);
            }
            tensors
        };

        // Case 1: Untied HAD128_IQ2_XXS embed_tokens + padded EXL3 lm_head + padded FFN
        let dir1 = std::env::temp_dir().join(format!("loopy_qwen3_exl3_c1_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir1);
        std::fs::create_dir_all(&dir1).unwrap();
        let mut t1 = build_layer_tensors(&mut rng);
        let row_bytes = had128_iq2_xxs_row_bytes(d).unwrap();
        let mut emb_u8 = Vec::with_capacity(vocab_logical * row_bytes);
        for _ in 0..vocab_logical {
            let row: Vec<f32> = (0..d).map(|_| ((rng.next_u32() as f64 / u32::MAX as f64) - 0.5) as f32).collect();
            emb_u8.extend_from_slice(&quantize_row_iq2_xxs(&row).unwrap());
        }
        let emb_su: Vec<u8> = (0..d)
            .flat_map(|_| f16::from_f32(if (rng.next_u32() & 1) == 0 { 1.0 } else { -1.0 }).to_le_bytes())
            .collect();
        t1.push(("model.embed_tokens.weight".into(), "U8", vec![vocab_logical, row_bytes], emb_u8.clone()));
        t1.push(("model.embed_tokens.had128_su".into(), "F16", vec![d], emb_su.clone()));
        let (h_nat, h_su, h_sv) = make_nat(&mut rng, vocab_padded, d, Exl3Rate::K3);
        add_nat_mat(&mut t1, "lm_head", vocab_padded, d, Exl3Rate::K3, h_nat, h_su, h_sv, &mul1);
        let b1: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = t1.iter().map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.clone(), b.clone())).collect();
        write_safetensors(&dir1.join("model.safetensors"), &b1);
        std::fs::write(
            dir1.join("config.json"),
            serde_json::json!({
                "architectures": ["Qwen3ForCausalLM"],
                "model_type": "qwen3",
                "num_hidden_layers": 1,
                "hidden_size": d,
                "intermediate_size": ff_logical,
                "num_attention_heads": 4,
                "num_key_value_heads": 1,
                "head_dim": hd,
                "vocab_size": vocab_logical,
                "max_position_embeddings": 40960,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1_000_000.0,
                "tie_word_embeddings": false,
                "quantization_config": {
                    "quant_method": "exl3",
                    "codebook": "mul1",
                    "gguf_embeddings": {
                        "model.embed_tokens": {
                            "ggml_type": 16,
                            "ggml_type_name": "HAD128_IQ2_XXS",
                            "had128": true,
                            "su_tensor": "model.embed_tokens.had128_su",
                            "vocab_size": vocab_logical,
                            "hidden_size": d,
                            "row_bytes": row_bytes
                        }
                    }
                }
            })
            .to_string(),
        )
        .unwrap();

        assert!(Exl3Checkpoint::is_exl3_dir(&dir1));
        let ckpt1 = Exl3Checkpoint::open(&dir1).unwrap();
        assert!(ckpt1.config().is_qwen3());
        assert_eq!(ckpt1.config().layer_is_swa, vec![false]);
        assert_eq!(ckpt1.config().sliding_window, 0);
        assert_eq!(ckpt1.config().rope_theta, 1_000_000.0);
        assert!(ckpt1.norm_by_loopy_name("blk.0.attn_q_norm.weight").is_some());
        assert!(ckpt1.norm_by_loopy_name("blk.0.attn_k_norm.weight").is_some());
        assert!(ckpt1.norm_by_loopy_name("blk.0.ffn_norm.weight").is_some());
        assert!(ckpt1.norm_by_loopy_name("blk.0.post_attention_norm.weight").is_none());
        let g = ckpt1.matrix_by_loopy_name("blk.0.ffn_gate.weight").unwrap();
        assert_eq!((g.logical_rows, g.n_rows, g.logical_cols, g.n_cols), (ff_logical, ff_pad_n, d, d));
        let dn = ckpt1.matrix_by_loopy_name("blk.0.ffn_down.weight").unwrap();
        assert_eq!((dn.logical_rows, dn.n_rows, dn.logical_cols, dn.n_cols), (d, d, ff_logical, ff_pad_k));

        // Case 2: Tied EXL3 K4 embed_tokens (no lm_head)
        let dir2 = std::env::temp_dir().join(format!("loopy_qwen3_exl3_c2_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir2);
        std::fs::create_dir_all(&dir2).unwrap();
        let mut t2 = build_layer_tensors(&mut rng);
        let (e_nat, e_su, e_sv) = make_nat(&mut rng, vocab_padded, d, Exl3Rate::K4);
        add_nat_mat(&mut t2, "model.embed_tokens", vocab_padded, d, Exl3Rate::K4, e_nat, e_su, e_sv, &mul1);
        let b2: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = t2.iter().map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.clone(), b.clone())).collect();
        write_safetensors(&dir2.join("model.safetensors"), &b2);
        std::fs::write(
            dir2.join("config.json"),
            serde_json::json!({
                "model_type": "qwen3",
                "num_hidden_layers": 1,
                "hidden_size": d,
                "intermediate_size": ff_logical,
                "num_attention_heads": 4,
                "num_key_value_heads": 1,
                "head_dim": hd,
                "vocab_size": vocab_logical,
                "tie_word_embeddings": true,
                "quantization_config": {"quant_method": "exl3", "codebook": "mul1"}
            })
            .to_string(),
        )
        .unwrap();

        let ckpt2 = Exl3Checkpoint::open(&dir2).unwrap();
        let edesc = ckpt2.embed_exl3().expect("EXL3 embed_tokens descriptor");
        assert_eq!(edesc.rate, Exl3Rate::K4);
        assert_eq!((edesc.logical_rows, edesc.n_rows), (vocab_logical, vocab_padded));
        let full_emb = dequantize_exl3_matrix_f32(
            &ckpt2.pack_matrix_wire(edesc).unwrap(),
            ckpt2.matrix_su_bytes(edesc).unwrap(),
            ckpt2.matrix_sv_bytes(edesc).unwrap(),
            edesc.n_rows,
            edesc.n_cols,
            edesc.rate,
        )
        .unwrap();
        for tok in [0usize, 13, 127, 128, 191] {
            let mut got = vec![0.0f32; d];
            ckpt2.read_embed_row_f32(tok, &mut got).unwrap();
            for c in 0..d {
                assert!(
                    (got[c] - full_emb[tok * d + c]).abs() < 1e-6,
                    "EXL3 embed row {tok} col {c}: got={} want={}",
                    got[c],
                    full_emb[tok * d + c]
                );
            }
        }

        // Case 3: Tied raw BF16 embed_tokens
        let dir3 = std::env::temp_dir().join(format!("loopy_qwen3_exl3_c3_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir3);
        std::fs::create_dir_all(&dir3).unwrap();
        let mut t3 = build_layer_tensors(&mut rng);
        let raw_emb = make_bf16(vocab_logical * d, -0.5);
        t3.push(("model.embed_tokens.weight".into(), "BF16", vec![vocab_logical, d], raw_emb));
        let b3: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = t3.iter().map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.clone(), b.clone())).collect();
        write_safetensors(&dir3.join("model.safetensors"), &b3);
        std::fs::write(
            dir3.join("config.json"),
            serde_json::json!({
                "model_type": "qwen3",
                "num_hidden_layers": 1,
                "hidden_size": d,
                "intermediate_size": ff_logical,
                "num_attention_heads": 4,
                "num_key_value_heads": 1,
                "head_dim": hd,
                "vocab_size": vocab_logical,
                "tie_word_embeddings": true,
                "quantization_config": {"quant_method": "exl3", "codebook": "mul1"}
            })
            .to_string(),
        )
        .unwrap();

        let ckpt3 = Exl3Checkpoint::open(&dir3).unwrap();
        assert!(ckpt3.embed_raw().is_some());
        let mut row9 = vec![0.0f32; d];
        ckpt3.read_embed_row_f32(9, &mut row9).unwrap();
        let want0 = f32::from_bits(((-0.5f32 + (9 * d) as f32 * 1e-3).to_bits() >> 16) << 16);
        assert_eq!(row9[0], want0);

        let _ = std::fs::remove_dir_all(&dir1);
        let _ = std::fs::remove_dir_all(&dir2);
        let _ = std::fs::remove_dir_all(&dir3);
    }

    #[test]
    fn slim_exl3_preserves_loop_sidecar_safetensors() {
        let dir = std::env::temp_dir().join(format!("loopy_exl3_slim_sidecar_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let d = 256usize;
        let hd = 128usize;
        let ff = 256usize;
        let vocab = 16usize;
        let mul1 = EXL3_MUL1_MULT.to_le_bytes().to_vec();
        let make_bf16 = |n: usize, base: f32| -> Vec<u8> {
            (0..n)
                .flat_map(|i| {
                    let v = base + (i as f32) * 1e-3;
                    ((v.to_bits() >> 16) as u16).to_le_bytes()
                })
                .collect()
        };
        let mut tensors: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
        for (hf_name, r, c) in [
            ("model.layers.0.self_attn.q_proj", 4 * hd, d),
            ("model.layers.0.self_attn.k_proj", hd, d),
            ("model.layers.0.self_attn.v_proj", hd, d),
            ("model.layers.0.self_attn.o_proj", d, 4 * hd),
            ("model.layers.0.mlp.gate_proj", ff, d),
            ("model.layers.0.mlp.up_proj", ff, d),
            ("model.layers.0.mlp.down_proj", d, ff),
        ] {
            let rate = Exl3Rate::K2;
            let trellis = vec![0u8; (c / 16) * (r / 16) * 8 * rate.k2() * 2];
            let su: Vec<u8> = (0..c).flat_map(|_| f16::from_f32(1.0).to_le_bytes()).collect();
            let sv: Vec<u8> = (0..r).flat_map(|_| f16::from_f32(1.0).to_le_bytes()).collect();
            tensors.push((format!("{hf_name}.trellis"), "I16", vec![c / 16, r / 16, 8 * rate.k2()], trellis));
            tensors.push((format!("{hf_name}.suh"), "F16", vec![c], su));
            tensors.push((format!("{hf_name}.svh"), "F16", vec![r], sv));
            tensors.push((format!("{hf_name}.mul1"), "I32", vec![], mul1.clone()));
        }
        for (nm, len) in [
            ("model.layers.0.input_layernorm.weight", d),
            ("model.layers.0.post_attention_layernorm.weight", d),
            ("model.layers.0.self_attn.q_norm.weight", hd),
            ("model.layers.0.self_attn.k_norm.weight", hd),
            ("model.norm.weight", d),
        ] {
            tensors.push((nm.into(), "BF16", vec![len], make_bf16(len, 1.0)));
        }
        tensors.push((
            "model.embed_tokens.weight".into(),
            "BF16",
            vec![vocab, d],
            make_bf16(vocab * d, 0.0),
        ));
        let borrowed: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = tensors
            .iter()
            .map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.clone(), b.clone()))
            .collect();
        write_safetensors(&dir.join("model.safetensors"), &borrowed);
        std::fs::write(
            dir.join("config.json"),
            serde_json::json!({
                "model_type": "qwen3",
                "num_hidden_layers": 1,
                "hidden_size": d,
                "intermediate_size": ff,
                "num_attention_heads": 4,
                "num_key_value_heads": 1,
                "head_dim": hd,
                "vocab_size": vocab,
                "tie_word_embeddings": true,
                "quantization_config": {"quant_method": "exl3", "codebook": "mul1"}
            })
            .to_string(),
        )
        .unwrap();

        // Write a real loop_sidecar.safetensors alongside model.safetensors.
        let sidecar_path = dir.join(LOOP_SIDECAR_FILENAME);
        let sidecar_bytes = b"dummy-sidecar-payload-preserved-across-slim";
        std::fs::write(&sidecar_path, sidecar_bytes).unwrap();

        let ckpt = Exl3Checkpoint::open(&dir).unwrap();
        assert_eq!(ckpt.loop_sidecar_path(), Some(sidecar_path.clone()));
        let fp = ckpt.fingerprint();
        drop(ckpt);

        // Slim the checkpoint: writes manifest and removes weight shards.
        Exl3Checkpoint::write_slim_manifest(&dir, fp).unwrap();
        let removed = Exl3Checkpoint::remove_weight_shards(&dir).unwrap();
        assert!(removed > 0, "model.safetensors should be removed");
        assert!(!dir.join("model.safetensors").exists());
        assert!(
            sidecar_path.is_file(),
            "loop_sidecar.safetensors MUST be preserved by remove_weight_shards!"
        );
        assert_eq!(std::fs::read(&sidecar_path).unwrap(), sidecar_bytes);

        // Reopen in slim mode and verify loop_sidecar_path is still auto-detected!
        let slim_ckpt = Exl3Checkpoint::open(&dir).unwrap();
        assert!(slim_ckpt.is_slim());
        assert_eq!(slim_ckpt.fingerprint(), fp);
        assert_eq!(slim_ckpt.loop_sidecar_path(), Some(sidecar_path));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
