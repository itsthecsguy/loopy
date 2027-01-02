//! Slim GGUF writer with row-wise requantization (`Q4_K -> Q3_K` for DFlash-2 `fc.weight` and
//! `Q8_0 -> Q5_0` for CPU-only selector tables) for on-device iOS disk and GPU RAM savings.

use std::fs::File;
use std::io::Write;
use std::path::Path;

use loopy_gguf::{
    dequantize_row, quantize_row_q4_0, quantize_row_q5_0, GgmlType, GgufFile, TensorInfo,
    GGUF_DEFAULT_ALIGNMENT,
};

const GGUF_MAGIC: [u8; 4] = *b"GGUF";

/// Minimal IEEE-754 binary32 -> binary16 round-to-nearest-even converter (no extra crate dep).
#[inline]
fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - new_exp);
        let round = (m >> 12) & 1;
        return sign | (((m >> 13) + round) as u16);
    }
    let half_mant = mant >> 13;
    let rem = mant & 0x1FFF;
    let round = u32::from(rem > 0x1000 || (rem == 0x1000 && (half_mant & 1) != 0));
    let out = ((new_exp as u32) << 10) + half_mant + round;
    sign | (out as u16)
}

/// Computes optimal 3-bit signed scale (`q in -4..=3`) for a 16-element sub-block using a 1-step
/// least-squares refinement matching GGML `make_q3_quants` / `quantize_row_q3_k`.
#[inline]
fn subblock_q3_scale(x: &[f32; 16]) -> f32 {
    let mut amax = 0.0f32;
    let mut max_val = 0.0f32;
    for &v in x {
        let av = v.abs();
        if av > amax {
            amax = av;
            max_val = v;
        }
    }
    if amax == 0.0 {
        return 0.0;
    }
    let mut iscale = -4.0f32 / max_val;
    let mut sum_lx = 0.0f32;
    let mut sum_l2 = 0.0f32;
    for &v in x {
        let q = (iscale * v).round().clamp(-4.0, 3.0);
        sum_lx += q * v;
        sum_l2 += q * q;
    }
    if sum_l2 > 0.0 {
        let s = sum_lx / sum_l2;
        if s.abs() > 1e-12 {
            iscale = 1.0 / s;
        }
    }
    1.0 / iscale
}

/// Quantizes one FP32 row (`len % 256 == 0`) into GGML `Q3_K` (110 bytes per 256 elements:
/// `hmask[32]`, `qs[64]`, `scales[12]`, `f16 d`), matching `loopy_gguf::dequantize_row_q3_k`.
pub(crate) fn quantize_row_q3_k(src: &[f32]) -> Result<Vec<u8>, String> {
    if !src.len().is_multiple_of(256) {
        return Err(format!("Q3_K row length {} not divisible by 256", src.len()));
    }
    let nb = src.len() / 256;
    let mut out = vec![0u8; nb * 110];

    for b in 0..nb {
        let xb = &src[b * 256..(b + 1) * 256];
        let blk = &mut out[b * 110..(b + 1) * 110];
        let mut sub_scales = [0.0f32; 16];
        let mut max_scale = 0.0f32;
        let mut max_abs = 0.0f32;
        for s in 0..16 {
            let sub: &[f32; 16] = xb[s * 16..(s + 1) * 16].try_into().unwrap();
            let sc = subblock_q3_scale(sub);
            sub_scales[s] = sc;
            if sc.abs() > max_abs {
                max_abs = sc.abs();
                max_scale = sc;
            }
        }
        if max_abs == 0.0 {
            // All zeros; pack neutral scale bytes (32) and d = 0.
            let zero_sc = [32u8; 16];
            pack_q3_k_scales(&zero_sc, &mut blk[96..108]);
            continue;
        }
        let d_all = -max_scale / 32.0f32;
        let inv_d = 1.0f32 / d_all;
        let mut sc_u8 = [0u8; 16];
        let mut q_all = [0u8; 256];

        for s in 0..16 {
            let sc_i = (sub_scales[s] * inv_d).round().clamp(-32.0, 31.0) as i32;
            sc_u8[s] = (sc_i + 32) as u8;
            let dl = d_all * (sc_i as f32);
            if dl.abs() > 1e-12 {
                let idl = 1.0f32 / dl;
                for l in 0..16 {
                    let q = (xb[s * 16 + l] * idl).round().clamp(-4.0, 3.0) as i32;
                    q_all[s * 16 + l] = (q + 4) as u8;
                }
            } else {
                for l in 0..16 {
                    q_all[s * 16 + l] = 4; // q = 0 -> (q + 4) = 4
                }
            }
        }

        let (hmask, rest) = blk.split_at_mut(32);
        let (qs, tail) = rest.split_at_mut(64);
        let (scales_raw, d_raw) = tail.split_at_mut(12);

        // Pack 3-bit values: low 2 bits into `qs[64]`, bit 2 into `hmask[32]`.
        for half_idx in 0..2 {
            let q_dst = &mut qs[half_idx * 32..(half_idx + 1) * 32];
            let q_half = &q_all[half_idx * 128..(half_idx + 1) * 128];
            for g in 0..4 {
                let shift = g * 2;
                let m = 1u8 << (half_idx * 4 + g);
                let grp = &q_half[g * 32..(g + 1) * 32];
                for l in 0..32 {
                    let v = grp[l];
                    q_dst[l] |= (v & 3) << shift;
                    if (v & 4) != 0 {
                        hmask[l] |= m;
                    }
                }
            }
        }

        pack_q3_k_scales(&sc_u8, scales_raw);
        let d_bits = f32_to_f16_bits(d_all).to_le_bytes();
        d_raw[0] = d_bits[0];
        d_raw[1] = d_bits[1];
    }
    Ok(out)
}

#[inline]
fn pack_q3_k_scales(sc_u8: &[u8; 16], out: &mut [u8]) {
    for i in 0..8 {
        out[i] = (sc_u8[i] & 0x0F) | ((sc_u8[i + 8] & 0x0F) << 4);
    }
    for i in 0..4 {
        out[8 + i] = ((sc_u8[i] >> 4) & 3)
            | (((sc_u8[i + 4] >> 4) & 3) << 2)
            | (((sc_u8[i + 8] >> 4) & 3) << 4)
            | (((sc_u8[i + 12] >> 4) & 3) << 6);
    }
}

fn read_u32_le(buf: &[u8], pos: &mut usize) -> Result<u32, String> {
    if *pos + 4 > buf.len() {
        return Err("unexpected EOF reading GGUF u32".into());
    }
    let v = u32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    Ok(v)
}

fn read_u64_le(buf: &[u8], pos: &mut usize) -> Result<u64, String> {
    if *pos + 8 > buf.len() {
        return Err("unexpected EOF reading GGUF u64".into());
    }
    let v = u64::from_le_bytes(buf[*pos..*pos + 8].try_into().unwrap());
    *pos += 8;
    Ok(v)
}

fn read_str<'a>(buf: &'a [u8], pos: &mut usize) -> Result<&'a str, String> {
    let n = read_u64_le(buf, pos)? as usize;
    if *pos + n > buf.len() {
        return Err("unexpected EOF reading GGUF string".into());
    }
    let s = std::str::from_utf8(&buf[*pos..*pos + n]).map_err(|e| format!("invalid UTF-8: {e}"))?;
    *pos += n;
    Ok(s)
}

fn skip_gguf_value(buf: &[u8], pos: &mut usize, vtype: u32) -> Result<(), String> {
    let fixed = match vtype {
        0 | 1 | 7 => Some(1usize),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    };
    if let Some(sz) = fixed {
        if *pos + sz > buf.len() {
            return Err("unexpected EOF skipping GGUF scalar".into());
        }
        *pos += sz;
        return Ok(());
    }
    match vtype {
        8 => {
            let _ = read_str(buf, pos)?;
            Ok(())
        }
        9 => {
            let elem_ty = read_u32_le(buf, pos)?;
            let cnt = read_u64_le(buf, pos)? as usize;
            let elem_sz = match elem_ty {
                0 | 1 | 7 => Some(1usize),
                2 | 3 => Some(2),
                4..=6 => Some(4),
                10..=12 => Some(8),
                _ => None,
            };
            if let Some(sz) = elem_sz {
                let bytes = cnt.checked_mul(sz).ok_or("array size overflow")?;
                if *pos + bytes > buf.len() {
                    return Err("unexpected EOF skipping GGUF array".into());
                }
                *pos += bytes;
            } else {
                for _ in 0..cnt {
                    skip_gguf_value(buf, pos, elem_ty)?;
                }
            }
            Ok(())
        }
        _ => Err(format!("unsupported GGUF KV value type {vtype}")),
    }
}

/// Writes a slim GGUF v3 file keeping only `keep_tensors`, stripping KV keys matching
/// `strip_kv_prefixes`, injecting `loopy.pack.fingerprint`, and optionally requantizing listed
/// tensors row-by-row into `Q3_K`, `Q5_0`, or `Q4_0`.
pub(crate) fn write_slim_requantized(
    gguf: &GgufFile,
    dst_path: &Path,
    keep_tensors: &[&str],
    pack_fingerprint_hex: &str,
    strip_kv_prefixes: &[&str],
    requant: &[(&str, GgmlType)],
) -> Result<(), String> {
    if let Some(parent) = dst_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("create_dir_all failed: {e}"))?;
    }
    let align = gguf.alignment().max(GGUF_DEFAULT_ALIGNMENT);
    let align_up = |v: usize| -> usize {
        let r = v % align;
        if r == 0 { v } else { v + (align - r) }
    };

    struct OutTensor<'a> {
        info: &'a TensorInfo,
        out_type: GgmlType,
        out_bytes: usize,
        requant_to: Option<GgmlType>,
    }

    let mut kept: Vec<OutTensor<'_>> = Vec::with_capacity(keep_tensors.len());
    for &name in keep_tensors {
        let Some(info) = gguf.tensor(name) else {
            continue;
        };
        let req = requant.iter().find(|&&(rn, _)| rn == name).map(|&(_, ty)| ty);
        let eligible = req.filter(|&target_ty| {
            target_ty != info.ggml_type
                && match target_ty {
                    GgmlType::Q3_K => info.dims[0].is_multiple_of(256),
                    GgmlType::Q5_0 | GgmlType::Q4_0 => info.dims[0].is_multiple_of(32),
                    _ => false,
                }
        });
        let (out_type, out_bytes) = if let Some(target_ty) = eligible {
            let b = target_ty
                .tensor_byte_size(&info.dims)
                .map_err(|e| format!("tensor_byte_size({name}): {e}"))?;
            (target_ty, b)
        } else {
            (info.ggml_type, info.byte_size)
        };
        kept.push(OutTensor {
            info,
            out_type,
            out_bytes,
            requant_to: eligible,
        });
    }

    let mut offsets: Vec<u64> = Vec::with_capacity(kept.len());
    let mut cur = 0usize;
    for t in &kept {
        cur = align_up(cur);
        offsets.push(cur as u64);
        cur += t.out_bytes;
    }

    // Parse raw KV spans directly from the source GGUF header so we preserve every metadata type.
    let raw = gguf.raw_bytes();
    if raw.len() < 24 || raw[0..4] != GGUF_MAGIC {
        return Err("source GGUF header invalid".into());
    }
    let mut pos = 16usize;
    let kv_count = read_u64_le(raw, &mut pos)? as usize;
    let mut kept_kv_spans: Vec<(usize, usize)> = Vec::with_capacity(kv_count);
    for _ in 0..kv_count {
        let start = pos;
        let key = read_str(raw, &mut pos)?;
        let vtype = read_u32_le(raw, &mut pos)?;
        skip_gguf_value(raw, &mut pos, vtype)?;
        let end = pos;
        if !strip_kv_prefixes.iter().any(|p| key.starts_with(p)) {
            kept_kv_spans.push((start, end));
        }
    }
    let kv_bytes_len: usize = kept_kv_spans.iter().map(|&(s, e)| e - s).sum();
    let extra_kv = gguf.get_metadata("loopy.pack.fingerprint").is_none();
    let new_kv_count = kept_kv_spans.len() + usize::from(extra_kv);

    let tmp_path = dst_path.with_extension(format!("slim.tmp.{}", std::process::id()));
    let written = (|| -> Result<(), String> {
        let mut f = File::create(&tmp_path).map_err(|e| format!("create slim tmp: {e}"))?;
        let w = |f: &mut File, b: &[u8]| f.write_all(b).map_err(|e| format!("write slim: {e}"));

        w(&mut f, &GGUF_MAGIC)?;
        w(&mut f, &3u32.to_le_bytes())?;
        w(&mut f, &(kept.len() as u64).to_le_bytes())?;
        w(&mut f, &(new_kv_count as u64).to_le_bytes())?;

        for &(s, e) in &kept_kv_spans {
            w(&mut f, &raw[s..e])?;
        }
        if extra_kv {
            let k = b"loopy.pack.fingerprint";
            let v = pack_fingerprint_hex.as_bytes();
            w(&mut f, &(k.len() as u64).to_le_bytes())?;
            w(&mut f, k)?;
            w(&mut f, &8u32.to_le_bytes())?;
            w(&mut f, &(v.len() as u64).to_le_bytes())?;
            w(&mut f, v)?;
        }

        let mut hdr_pos = 24
            + kv_bytes_len
            + if extra_kv {
                8 + b"loopy.pack.fingerprint".len() + 4 + 8 + pack_fingerprint_hex.len()
            } else {
                0
            };
        for (t, &off) in kept.iter().zip(&offsets) {
            let nb = t.info.name.as_bytes();
            w(&mut f, &(nb.len() as u64).to_le_bytes())?;
            w(&mut f, nb)?;
            w(&mut f, &t.info.ndims.to_le_bytes())?;
            for &dim in t.info.dims.iter().take(t.info.ndims as usize) {
                w(&mut f, &dim.to_le_bytes())?;
            }
            w(&mut f, &(t.out_type as u32).to_le_bytes())?;
            w(&mut f, &off.to_le_bytes())?;
            hdr_pos += 8 + nb.len() + 4 + (t.info.ndims as usize) * 8 + 4 + 8;
        }

        let data_start = if kept.is_empty() { hdr_pos } else { align_up(hdr_pos) };
        if data_start > hdr_pos {
            let pad = vec![0u8; data_start - hdr_pos];
            w(&mut f, &pad)?;
        }

        let data_slice = gguf.gguf_data_slice();
        let mut written_data = 0usize;
        for (t, &off) in kept.iter().zip(&offsets) {
            let off_u = off as usize;
            if off_u > written_data {
                let pad = vec![0u8; off_u - written_data];
                w(&mut f, &pad)?;
                written_data = off_u;
            }
            let src = &data_slice
                [t.info.byte_offset as usize..t.info.byte_offset as usize + t.info.byte_size];
            if let Some(target_ty) = t.requant_to {
                let cols = t.info.dims[0] as usize;
                let rows = t.info.n_elements() / cols;
                let src_row_bytes = t
                    .info
                    .ggml_type
                    .row_byte_size(cols as u64)
                    .map_err(|e| format!("src row_byte_size: {e}"))?;
                let dst_row_bytes = target_ty
                    .row_byte_size(cols as u64)
                    .map_err(|e| format!("dst row_byte_size: {e}"))?;
                let mut tmp_f32 = vec![0.0f32; cols];
                let mut out_chunk = Vec::with_capacity((4096.min(rows)) * dst_row_bytes);
                for r in 0..rows {
                    dequantize_row(
                        t.info.ggml_type,
                        &src[r * src_row_bytes..(r + 1) * src_row_bytes],
                        &mut tmp_f32,
                    )
                    .map_err(|e| format!("dequantize_row: {e}"))?;
                    let qrow = match target_ty {
                        GgmlType::Q3_K => quantize_row_q3_k(&tmp_f32)?,
                        GgmlType::Q5_0 => {
                            quantize_row_q5_0(&tmp_f32).map_err(|e| format!("quantize Q5_0: {e}"))?
                        }
                        GgmlType::Q4_0 => {
                            quantize_row_q4_0(&tmp_f32).map_err(|e| format!("quantize Q4_0: {e}"))?
                        }
                        _ => unreachable!(),
                    };
                    out_chunk.extend_from_slice(&qrow);
                    if out_chunk.len() >= 4 << 20 {
                        w(&mut f, &out_chunk)?;
                        out_chunk.clear();
                    }
                }
                if !out_chunk.is_empty() {
                    w(&mut f, &out_chunk)?;
                }
            } else {
                for chunk in src.chunks(8 << 20) {
                    w(&mut f, chunk)?;
                }
            }
            written_data += t.out_bytes;
        }
        f.sync_all().map_err(|e| format!("sync slim: {e}"))?;
        Ok(())
    })();

    match written.and_then(|()| std::fs::rename(&tmp_path, dst_path).map_err(|e| format!("rename slim: {e}"))) {
        Ok(()) => Ok(()),
        Err(e) => {
            let _ = std::fs::remove_file(&tmp_path);
            Err(e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use loopy_gguf::dequantize_row_q3_k;

    #[test]
    fn q3_k_roundtrip_high_cosine() {
        let n = 2048usize;
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let src: Vec<f32> = (0..n)
            .map(|i| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((s >> 33) as i32) as f32 / (i32::MAX as f32);
                let scale = if (i / 256) % 2 == 0 { 0.08 } else { 0.02 };
                (u * 2.0 - 1.0) * scale
            })
            .collect();
        let q = quantize_row_q3_k(&src).unwrap();
        assert_eq!(q.len(), (n / 256) * 110);
        let mut rec = vec![0.0f32; n];
        dequantize_row_q3_k(&q, &mut rec).unwrap();
        let dot: f64 = src.iter().zip(&rec).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
        let na: f64 = src.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
        let nb: f64 = rec.iter().map(|&b| (b as f64) * (b as f64)).sum::<f64>().sqrt();
        let cos = dot / (na * nb);
        assert!(cos >= 0.985, "expected Q3_K roundtrip cos >= 0.985, got {cos:.5}");
    }
}
