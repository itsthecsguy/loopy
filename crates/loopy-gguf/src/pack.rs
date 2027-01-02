use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use half::f16;
use memmap2::{Mmap, MmapMut};
use serde::{Deserialize, Serialize};

use crate::error::{GgufError, Result};
use crate::exl3::{
    dequantize_exl3_matrix_f32, dequantize_row_had128_iq2_xxs, Exl3Checkpoint, Exl3Rate,
};
use crate::gguf::GgufFile;
use crate::quant::{dequantize_row, dequantize_row_q4_0, dequantize_row_q6_k, quantize_row, GgmlType};

pub const LOOPY_PACK_MAGIC: [u8; 4] = *b"LPK1";
pub const LOOPY_PACK_VERSION: u32 = 1;
pub const LOOPY_PACK_PAGE_ALIGN: usize = 16_384;
pub const LOOPY_PACK_TENSOR_ALIGN: usize = 64;
const HEADER_FIXED_BYTES: usize = 64;
/// Tensor data samples mixed into the source fingerprint, spread evenly over the data.
const FINGERPRINT_SAMPLES: usize = 64;
/// Bytes per fingerprint sample.
const FINGERPRINT_SAMPLE_BYTES: usize = 4096;

#[inline]
const fn align_up(val: usize, align: usize) -> usize {
    let rem = val % align;
    if rem == 0 {
        val
    } else {
        val + (align - rem)
    }
}

/// Packing layout for a tensor (or fused MoE layer) inside `.loopy-pack` v1.
#[allow(non_camel_case_types)]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PackedLayout {
    /// 4-row tiled Q4_0 (`[n_rows/4, n_cols/32]`):
    /// - `qs`: `row_tiles * n_blocks * 64` bytes (4 * `uint4` per tile, 16-byte aligned).
    /// - `scales`: `row_tiles * n_blocks * 8` bytes (`half4` per tile).
    LoopyQ4_0 {
        n_rows: usize,
        n_cols: usize,
        row_tiles: usize,
        n_blocks: usize,
        qs_offset: usize,
        qs_bytes: usize,
        scales_offset: usize,
        scales_bytes: usize,
    },
    /// Fused per-(layer, expert) MoE Q4_0 slab (`blk.{layer_idx}.moe_packed`):
    /// Each expert `e` occupies `[base_offset + e * expert_slab_stride .. + expert_slab_stride]`.
    /// Within each expert slab, all offsets are relative to the expert slab start and 16-byte aligned:
    /// `gate_qs`, `up_qs`, `down_qs`, `gate_scales`, `up_scales`, `down_scales`.
    LoopyMoeQ4_0 {
        layer_idx: usize,
        n_experts: usize,
        hidden_size: usize,
        moe_ff: usize,
        base_offset: usize,
        expert_slab_stride: usize,
        gate_qs_off: usize,
        up_qs_off: usize,
        down_qs_off: usize,
        gate_scales_off: usize,
        up_scales_off: usize,
        down_scales_off: usize,
        gate_row_tiles: usize,
        gate_n_blocks: usize,
        down_row_tiles: usize,
        down_n_blocks: usize,
    },
    /// 4-row tiled split Q6_K (`[n_rows/4, n_cols/256]`):
    /// - `ql`: `[row_tiles, n_blocks, 4, 128]` bytes (128B aligned per row, 16B `uint4` bursts).
    /// - `qh`: `[row_tiles, n_blocks, 4, 64]` bytes (64B aligned per row).
    /// - `scales`: `[row_tiles, n_blocks, 4, 16]` bytes (16B aligned per row).
    /// - `d`: `[row_tiles, n_blocks]` `half4` (`8` bytes per 4-row block).
    LoopyQ6_K {
        n_rows: usize,
        n_cols: usize,
        row_tiles: usize,
        n_blocks: usize,
        ql_offset: usize,
        ql_bytes: usize,
        qh_offset: usize,
        qh_bytes: usize,
        scales_offset: usize,
        scales_bytes: usize,
        d_offset: usize,
        d_bytes: usize,
    },
    /// Router `ffn_gate_inp.weight` packed from `F32` to row-major `F16` (`[n_rows, n_cols]`).
    RouterF16 {
        n_rows: usize,
        n_cols: usize,
        offset: usize,
        byte_size: usize,
    },
    /// Stream-major HC down/inject matrix (`[n_streams, n_rows, stream_row_bytes]`):
    /// each stream `s` occupies `[offset + s * stream_stride .. + n_rows * stream_row_bytes]` with
    /// 64-byte aligned stream bases.
    Qwen4HcDownStream {
        ggml_type: GgmlType,
        n_rows: usize,
        n_cols: usize,
        n_streams: usize,
        stream_row_bytes: usize,
        stream_stride: usize,
        offset: usize,
        byte_size: usize,
    },
    /// Column-major stream grouping for HC up matrix (`[d, n_streams, row_bytes]`):
    /// original row `(s * d + j)` moves to row `(j * n_streams + s)` so all streams for output
    /// column `j` are contiguous.
    Qwen4HcUpColMajor {
        ggml_type: GgmlType,
        n_rows: usize,
        n_cols: usize,
        n_streams: usize,
        d: usize,
        row_bytes: usize,
        offset: usize,
        byte_size: usize,
    },
    /// Fused Qwen4 routed gate+up expert pairs (`blk.{layer_idx}.moe_gu_packed`):
    /// per expert `[base_offset + e * expert_stride .. + expert_stride]`, containing:
    /// - `d_plane`: `[n_pairs, n_blocks]` `half4` (`[d_g0, d_g1, d_u0, d_u1]`, `n_pairs = moe_ff / 2`),
    ///   padded to `d_plane_stride` (64B aligned).
    /// - `body_plane`: `[n_pairs, n_blocks, 4, body_block_bytes]` interleaved IQ payloads (`IQ2_XS`,
    ///   `IQ2_S`, `IQ3_XXS`).
    Qwen4MoeGateUpPair {
        layer_idx: usize,
        ggml_type: GgmlType,
        n_experts: usize,
        hidden_size: usize,
        moe_ff: usize,
        n_blocks: usize,
        d_plane_stride: usize,
        body_block_bytes: usize,
        expert_stride: usize,
        base_offset: usize,
    },
    /// Packed Qwen4 routed down expert pairs (`blk.{layer_idx}.moe_down_packed`):
    /// per expert `[base_offset + e * expert_stride .. + expert_stride]`, containing:
    /// - `d_plane`: `[n_pairs, n_blocks]` `half2` (`[d_r0, d_r1]`, `n_pairs = hidden_size / 2`),
    ///   padded to `d_plane_stride` (64B aligned).
    /// - `body_plane`: `[n_pairs, n_blocks, 2, body_block_bytes]` IQ payloads (`IQ2_XS`, `IQ2_S`,
    ///   `IQ3_XXS`).
    Qwen4MoeDownPacked {
        layer_idx: usize,
        ggml_type: GgmlType,
        n_experts: usize,
        hidden_size: usize,
        moe_ff: usize,
        n_blocks: usize,
        d_plane_stride: usize,
        body_block_bytes: usize,
        expert_stride: usize,
        base_offset: usize,
    },
    /// Verbatim 64-byte-aligned tensor bytes for norms, scales, `rope_freqs`, or non-repacked quants.
    Raw {
        ggml_type: GgmlType,
        dims: [u64; 4],
        ndims: u32,
        offset: usize,
        byte_size: usize,
    },
    /// Inkling 2 lossless `F32` -> `BF16` matrix (`[n_rows, n_cols]`, or transposed `[n_cols, n_rows]`
    /// when `transposed == true`).
    Inkling2Bf16Mat {
        n_rows: usize,
        n_cols: usize,
        transposed: bool,
        offset: usize,
        byte_size: usize,
    },
    /// Fused Inkling 2 routed gate+up expert pairs (`blk.{layer_idx}.moe_gu_packed`), supporting
    /// `{IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS}`.
    Inkling2MoeGateUpPair {
        layer_idx: usize,
        ggml_type: GgmlType,
        n_experts: usize,
        hidden_size: usize,
        moe_ff: usize,
        n_blocks: usize,
        d_plane_stride: usize,
        body_block_bytes: usize,
        expert_stride: usize,
        base_offset: usize,
    },
    /// Packed Inkling 2 routed NVFP4 down expert slabs (`blk.{layer_idx}.moe_down_packed`).
    Inkling2MoeDownNvfp4 {
        layer_idx: usize,
        n_experts: usize,
        hidden_size: usize,
        moe_ff: usize,
        n_blocks: usize,
        d_plane_stride: usize,
        expert_stride: usize,
        base_offset: usize,
    },
    /// Dense IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S matrix in 4-row groups for the Qwen4 quant kernels
    /// (`FC_ILV`). Group `g` (rows `4 g .. 4 g + 3`) and 256-column block `b` hold `words` 32-bit
    /// words per row at `offset + ((g * n_blocks + b) * words + w) * 16 + 4 r`: word 0 is the
    /// block's f16 d (upper half zero) and word `1 + j` is bytes `2 + 4 j .. 5 + 4 j` of the
    /// GGUF block of row `4 g + r`.
    Q4qIlv4 {
        ggml_type: GgmlType,
        n_rows: usize,
        n_cols: usize,
        words: usize,
        offset: usize,
        byte_size: usize,
    },
    /// Zero-padding paired 4-row interleaved IQ layout (`FC_ILV_PAIR`, 16B aligned, 0% bloat).
    /// Requires even `n_blocks = n_cols / 256` (`n_cols % 512 == 0`). Each pair `(2p, 2p+1)` of
    /// a 4-row group stores `[d_even, d_odd]` per row in the first 16 bytes, followed by the
    /// 16B-aligned interleaved 32-bit payload words of block `2p`, then block `2p+1`.
    Q4qIlv4Pair {
        ggml_type: GgmlType,
        n_rows: usize,
        n_cols: usize,
        offset: usize,
        byte_size: usize,
    },
    /// Packed Inkling 2 routed IQ4_NL down expert slabs (`blk.{layer_idx}.moe_down_packed`).
    Inkling2MoeDownIq4Nl {
        layer_idx: usize,
        n_experts: usize,
        hidden_size: usize,
        moe_ff: usize,
        n_blocks: usize,
        d_plane_stride: usize,
        expert_stride: usize,
        base_offset: usize,
    },
    /// Strip-major unrotated EXL3 `mul1` trellis projection (`wire`, `su`, `sv` all 64B-aligned).
    /// - `wire`: `u32[n_rows/128][n_cols/256][8][16][4 * rate.k2()]` (`n_rows * n_cols * k2 / 16` B).
    /// - `su`: `F16[n_cols]` input Hadamard scale vector (`2 * n_cols` B).
    /// - `sv`: `F16[n_rows]` output Hadamard scale vector (`2 * n_rows` B).
    /// - `logical_rows`: `<= n_rows` (e.g. `202048` vs `202112` for padded `lm_head`).
    Exl3 {
        rate: Exl3Rate,
        n_rows: usize,
        n_cols: usize,
        logical_rows: usize,
        wire_offset: usize,
        wire_bytes: usize,
        su_offset: usize,
        su_bytes: usize,
        sv_offset: usize,
        sv_bytes: usize,
    },
    /// `HAD128_IQ2_XXS` embedding table (`weight` U8 `[n_rows, row_bytes]` + `had128_su` F16 `[n_cols]`).
    Had128Iq2Xxs {
        n_rows: usize,
        n_cols: usize,
        row_bytes: usize,
        weight_offset: usize,
        weight_bytes: usize,
        su_offset: usize,
        su_bytes: usize,
    },
}

impl PackedLayout {
    pub fn total_bytes(&self) -> usize {
        match *self {
            Self::LoopyQ4_0 {
                qs_offset,
                scales_offset,
                scales_bytes,
                ..
            } => (scales_offset - qs_offset) + scales_bytes,
            Self::LoopyMoeQ4_0 {
                n_experts,
                expert_slab_stride,
                ..
            } => n_experts * expert_slab_stride,
            Self::LoopyQ6_K {
                ql_offset,
                d_offset,
                d_bytes,
                ..
            } => (d_offset - ql_offset) + d_bytes,
            Self::Qwen4MoeGateUpPair {
                n_experts,
                expert_stride,
                ..
            }
            | Self::Qwen4MoeDownPacked {
                n_experts,
                expert_stride,
                ..
            }
            | Self::Inkling2MoeGateUpPair {
                n_experts,
                expert_stride,
                ..
            }
            | Self::Inkling2MoeDownNvfp4 {
                n_experts,
                expert_stride,
                ..
            }
            | Self::Inkling2MoeDownIq4Nl {
                n_experts,
                expert_stride,
                ..
            } => n_experts * expert_stride,
            Self::Qwen4HcDownStream { byte_size, .. }
            | Self::Qwen4HcUpColMajor { byte_size, .. }
            | Self::RouterF16 { byte_size, .. }
            | Self::Inkling2Bf16Mat { byte_size, .. }
            | Self::Q4qIlv4 { byte_size, .. }
            | Self::Q4qIlv4Pair { byte_size, .. }
            | Self::Raw { byte_size, .. } => byte_size,
            Self::Exl3 {
                wire_offset,
                sv_offset,
                sv_bytes,
                ..
            } => (sv_offset - wire_offset) + sv_bytes,
            Self::Had128Iq2Xxs {
                weight_offset,
                su_offset,
                su_bytes,
                ..
            } => (su_offset - weight_offset) + su_bytes,
        }
    }

    pub fn base_offset(&self) -> usize {
        match *self {
            Self::LoopyQ4_0 { qs_offset, .. } => qs_offset,
            Self::LoopyMoeQ4_0 { base_offset, .. }
            | Self::Qwen4MoeGateUpPair { base_offset, .. }
            | Self::Qwen4MoeDownPacked { base_offset, .. }
            | Self::Inkling2MoeGateUpPair { base_offset, .. }
            | Self::Inkling2MoeDownNvfp4 { base_offset, .. }
            | Self::Inkling2MoeDownIq4Nl { base_offset, .. } => base_offset,
            Self::LoopyQ6_K { ql_offset, .. } => ql_offset,
            Self::Qwen4HcDownStream { offset, .. }
            | Self::Qwen4HcUpColMajor { offset, .. }
            | Self::RouterF16 { offset, .. }
            | Self::Inkling2Bf16Mat { offset, .. }
            | Self::Q4qIlv4 { offset, .. }
            | Self::Q4qIlv4Pair { offset, .. }
            | Self::Raw { offset, .. } => offset,
            Self::Exl3 { wire_offset, .. } => wire_offset,
            Self::Had128Iq2Xxs { weight_offset, .. } => weight_offset,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackedEntry {
    pub name: String,
    pub layout: PackedLayout,
}

/// Creates a new, empty temp file next to `out_path` and returns it with its path.
///
/// `create_new` fails if the name exists, and it does not follow a symlink left at that
/// name. The name holds the process id, a timestamp and a counter, so a stale file from a
/// crashed run or a second thread in this process does not collide with it.
fn create_temp_file(out_path: &Path) -> Result<(File, PathBuf)> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut last_err = None;
    for _ in 0..16 {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_path =
            out_path.with_extension(format!("lpack.tmp.{}.{nanos:x}.{n}", std::process::id()));
        match OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(file) => return Ok((file, tmp_path)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => last_err = Some(e),
            Err(e) => return Err(e.into()),
        }
    }
    Err(last_err
        .unwrap_or_else(|| std::io::Error::other("no free temp file name"))
        .into())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct PackManifest {
    version: u32,
    source_file_len: usize,
    source_fingerprint: String,
    entries: Vec<PackedEntry>,
}

enum PackBacking {
    Mmap(Mmap),
    Owned(Vec<u8>),
}

impl PackBacking {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Mmap(m) => m.as_ref(),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

/// Result of upgrading a `.lpack` file from legacy `Q4qIlv4` (and/or requantizing entries)
/// into zero-padding `Q4qIlv4Pair`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PackUpgradeReport {
    pub upgraded: bool,
    pub tensors_upgraded: usize,
    pub old_bytes: u64,
    pub new_bytes: u64,
    pub bytes_saved: u64,
}

/// Compact requantization presets for DFlash-2 speculative drafter `.lpack` files.
/// Because target verification is mathematically exact, tighter drafter quantization has zero
/// effect on target output distribution; only acceptance rate (`tok/step`) changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DFlash2CompactPreset {
    /// Requantize `fc.weight` (`Q4_K -> IQ2_XXS`) and `attn_{q,k,v,output}` / `conv_proj`
    /// (`IQ2_S`/`IQ3_S -> IQ2_XXS`), keeping FFN at `IQ2_XXS` (~652 MiB GPU, -90 MiB vs Q3_K slim).
    BalancedIq2xxs,
    /// `fc.weight` + attention/conv in `IQ2_XXS`, FFN `{gate,up,down}` in `IQ1_S`
    /// (~533 MiB GPU, -209 MiB vs Q3_K slim).
    CompactIq1sFfn,
    /// `fc.weight` + all 5 layers' attention/conv/FFN in `IQ1_S`
    /// (~501 MiB GPU, -241 MiB vs Q3_K slim).
    UltraIq1s,
}

/// Returns the target `GgmlType` for a DFlash-2 tensor under `preset`, if it should be
/// requantized during `.lpack` build or upgrade.
pub fn dflash2_preset_target_type(
    name: &str,
    src_type: GgmlType,
    n_cols: usize,
    n_rows: usize,
    preset: DFlash2CompactPreset,
) -> Option<GgmlType> {
    if !n_cols.is_multiple_of(512) || !n_rows.is_multiple_of(4) {
        return None;
    }
    let target = if name == "fc.weight" {
        match preset {
            DFlash2CompactPreset::BalancedIq2xxs | DFlash2CompactPreset::CompactIq1sFfn => {
                GgmlType::IQ2_XXS
            }
            DFlash2CompactPreset::UltraIq1s => GgmlType::IQ1_S,
        }
    } else if let Some((_, suffix)) = parse_blk_layer_suffix(name) {
        match suffix {
            "ffn_gate.weight" | "ffn_up.weight" | "ffn_down.weight" => match preset {
                DFlash2CompactPreset::BalancedIq2xxs => GgmlType::IQ2_XXS,
                DFlash2CompactPreset::CompactIq1sFfn | DFlash2CompactPreset::UltraIq1s => {
                    GgmlType::IQ1_S
                }
            },
            "attn_q.weight"
            | "attn_k.weight"
            | "attn_v.weight"
            | "attn_output.weight"
            | "attn_conv_proj.weight"
            | "ffn_conv_proj.weight" => match preset {
                DFlash2CompactPreset::BalancedIq2xxs | DFlash2CompactPreset::CompactIq1sFfn => {
                    GgmlType::IQ2_XXS
                }
                DFlash2CompactPreset::UltraIq1s => GgmlType::IQ1_S,
            },
            _ => return None,
        }
    } else {
        return None;
    };
    let Ok(src_row) = src_type.row_byte_size(n_cols as u64) else {
        return None;
    };
    let Ok(dst_row) = target.row_byte_size(n_cols as u64) else {
        return None;
    };
    if src_type == target || dst_row >= src_row {
        return None;
    }
    Some(target)
}

/// Builds a tensor requantization map for a DFlash-2 GGUF under `preset`.
pub fn dflash2_requant_map(
    gguf: &GgufFile,
    preset: DFlash2CompactPreset,
) -> HashMap<String, GgmlType> {
    let mut out = HashMap::new();
    for t in gguf.tensors() {
        let is_2d = t.ndims == 2 || ((2..=4).contains(&t.ndims) && t.dims[2] == 1 && t.dims[3] == 1);
        if !is_2d {
            continue;
        }
        if let Some(target) = dflash2_preset_target_type(
            &t.name,
            t.ggml_type,
            t.dims[0] as usize,
            t.dims[1] as usize,
            preset,
        ) {
            out.insert(t.name.clone(), target);
        }
    }
    out
}

/// Builds a tensor requantization map from an existing `.lpack`'s manifest entries under `preset`
/// (allows upgrading an on-device drafter `.lpack` without the original full GGUF).
pub fn dflash2_requant_map_for_entries(
    entries: &[PackedEntry],
    preset: DFlash2CompactPreset,
) -> HashMap<String, GgmlType> {
    let mut out = HashMap::new();
    for e in entries {
        let info = match e.layout {
            PackedLayout::Q4qIlv4 {
                ggml_type,
                n_rows,
                n_cols,
                ..
            }
            | PackedLayout::Q4qIlv4Pair {
                ggml_type,
                n_rows,
                n_cols,
                ..
            } => Some((ggml_type, n_cols, n_rows)),
            PackedLayout::Raw {
                ggml_type,
                dims,
                ndims,
                ..
            } if ndims == 2 || ((2..=4).contains(&ndims) && dims[2] == 1 && dims[3] == 1) => {
                Some((ggml_type, dims[0] as usize, dims[1] as usize))
            }
            _ => None,
        };
        if let Some((src_ty, n_cols, n_rows)) = info {
            if let Some(target) = dflash2_preset_target_type(&e.name, src_ty, n_cols, n_rows, preset)
            {
                out.insert(e.name.clone(), target);
            }
        }
    }
    out
}

/// Zero-copy 16 KiB page-aligned `.loopy-pack` v1 repacked tensor store.
pub struct LoopyPack {
    backing: PackBacking,
    file: Option<File>,
    path: Option<PathBuf>,
    data_offset: usize,
    data_len: usize,
    source_fingerprint: [u8; 16],
    entries: Vec<PackedEntry>,
    entry_index: HashMap<String, usize>,
}

impl LoopyPack {
    /// Computes a deterministic 128-bit fingerprint from the GGUF header, the tensor table,
    /// the file length and `FINGERPRINT_SAMPLES` samples of `FINGERPRINT_SAMPLE_BYTES` spread
    /// evenly over the tensor data. It reads at most 256 KiB of the body, so a file with the
    /// same layout but different weights gets a different fingerprint without a full read.
    pub fn fingerprint_gguf(gguf: &GgufFile) -> [u8; 16] {
        let mut h0: u64 = 0xCBF2_9CE4_8422_2325;
        let mut h1: u64 = 0x9E37_79B9_7F4A_7C15;

        let mix_bytes = |h0: &mut u64, h1: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h0 ^= b as u64;
                *h0 = h0.wrapping_mul(0x0000_0100_0000_01B3);
                *h1 = h1.rotate_left(7) ^ (b as u64);
                *h1 = h1.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            }
        };
        let mix_u64 = |h0: &mut u64, h1: &mut u64, v: u64| {
            mix_bytes(h0, h1, &v.to_le_bytes());
        };

        // V2 added the data samples. Packs built with a V1 fingerprint no longer match
        // and are rebuilt.
        mix_bytes(&mut h0, &mut h1, b"LPK1_FINGERPRINT_V2");
        mix_u64(&mut h0, &mut h1, gguf.file_len() as u64);
        mix_u64(&mut h0, &mut h1, gguf.version() as u64);
        mix_u64(&mut h0, &mut h1, gguf.alignment() as u64);
        mix_u64(&mut h0, &mut h1, gguf.data_offset() as u64);
        mix_u64(&mut h0, &mut h1, gguf.tensors().len() as u64);

        for key in ["general.architecture", "general.name", "general.size_label"] {
            if let Some(s) = gguf.get_str(key) {
                mix_bytes(&mut h0, &mut h1, key.as_bytes());
                mix_bytes(&mut h0, &mut h1, s.as_bytes());
            }
        }

        for t in gguf.tensors() {
            mix_bytes(&mut h0, &mut h1, t.name.as_bytes());
            mix_u64(&mut h0, &mut h1, t.ndims as u64);
            for d in t.dims {
                mix_u64(&mut h0, &mut h1, d);
            }
            mix_u64(&mut h0, &mut h1, t.ggml_type as u32 as u64);
            mix_u64(&mut h0, &mut h1, t.byte_offset);
            mix_u64(&mut h0, &mut h1, t.byte_size as u64);
        }

        let data = gguf.gguf_data_slice();
        if data.len() <= FINGERPRINT_SAMPLES * FINGERPRINT_SAMPLE_BYTES {
            mix_bytes(&mut h0, &mut h1, data);
        } else {
            // The first sample starts at the first data byte and the last one ends at the
            // last data byte.
            let span = (data.len() - FINGERPRINT_SAMPLE_BYTES) as u128;
            for i in 0..FINGERPRINT_SAMPLES {
                let off = (span * i as u128 / (FINGERPRINT_SAMPLES - 1) as u128) as usize;
                mix_u64(&mut h0, &mut h1, off as u64);
                mix_bytes(&mut h0, &mut h1, &data[off..off + FINGERPRINT_SAMPLE_BYTES]);
            }
        }

        let mut out = [0u8; 16];
        out[0..8].copy_from_slice(&h0.to_le_bytes());
        out[8..16].copy_from_slice(&h1.to_le_bytes());
        out
    }

    pub fn fingerprint_hex(fp: &[u8; 16]) -> String {
        let mut s = String::with_capacity(32);
        for &b in fp {
            use std::fmt::Write;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }

    pub fn parse_fingerprint_hex(hex: &str) -> Option<[u8; 16]> {
        let b = hex.trim().as_bytes();
        if b.len() != 32 {
            return None;
        }
        let mut out = [0u8; 16];
        for i in 0..16 {
            let hi = (b[2 * i] as char).to_digit(16)?;
            let lo = (b[2 * i + 1] as char).to_digit(16)?;
            out[i] = ((hi << 4) | lo) as u8;
        }
        Some(out)
    }

    /// Returns the explicit `loopy.pack.fingerprint` KV when `gguf` is a slimmed GGUF paired with
    /// a lean `.lpack`, otherwise hashes `gguf` directly via [`Self::fingerprint_gguf`].
    pub fn effective_fingerprint(gguf: &GgufFile) -> [u8; 16] {
        gguf.get_str("loopy.pack.fingerprint")
            .and_then(Self::parse_fingerprint_hex)
            .unwrap_or_else(|| Self::fingerprint_gguf(gguf))
    }

    /// Directory for cached packs: `$LOOPY_PACK_DIR`, else `~/.cache/loopy/packs`.
    ///
    /// Fails when neither is known. A shared temp directory is not used, because another
    /// local user could plant a pack there.
    pub fn default_cache_dir() -> Result<PathBuf> {
        Self::cache_dir_from(
            std::env::var_os("LOOPY_PACK_DIR"),
            std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")),
        )
    }

    fn cache_dir_from(
        pack_dir: Option<std::ffi::OsString>,
        home: Option<std::ffi::OsString>,
    ) -> Result<PathBuf> {
        if let Some(dir) = pack_dir.filter(|d| !d.is_empty()) {
            return Ok(PathBuf::from(dir));
        }
        if let Some(home) = home.filter(|h| !h.is_empty()) {
            return Ok(PathBuf::from(home).join(".cache").join("loopy").join("packs"));
        }
        Err(GgufError::NoPackCacheDir)
    }

    pub fn default_cache_path(gguf: &GgufFile) -> Result<PathBuf> {
        let fp = Self::effective_fingerprint(gguf);
        Self::default_cache_path_for_fingerprint(&fp)
    }

    pub fn default_cache_path_for_fingerprint(fp: &[u8; 16]) -> Result<PathBuf> {
        let hex = Self::fingerprint_hex(fp);
        Ok(Self::default_cache_dir()?.join(format!("{hex}.lpack")))
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let file = File::open(&path_buf)?;
        // Safety: `.lpack` files are immutable once atomically renamed into place.
        let mmap = unsafe { Mmap::map(&file)? };
        Self::parse(PackBacking::Mmap(mmap), Some(file), Some(path_buf))
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::parse(PackBacking::Owned(bytes), None, None)
    }

    /// Opens an existing `.lpack` matching `gguf`'s fingerprint, or builds it atomically
    /// in parallel using `std::thread::scope` if absent or stale.
    /// Returns `(pack, path, was_built)`.
    pub fn open_or_build(
        gguf: &GgufFile,
        custom_path: Option<&Path>,
    ) -> Result<(Self, PathBuf, bool)> {
        let path = match custom_path {
            Some(p) => p.to_path_buf(),
            None => Self::default_cache_path(gguf)?,
        };
        let expected_fp = Self::fingerprint_gguf(gguf);

        if path.exists() {
            if let Ok(pack) = Self::open(&path) {
                if pack.source_fingerprint == expected_fp {
                    return Ok((pack, path, false));
                }
            }
        }

        Self::build_to_path(gguf, &path)?;
        let pack = Self::open(&path)?;
        Ok((pack, path, true))
    }

    pub fn build_to_bytes(gguf: &GgufFile) -> Result<Vec<u8>> {
        let plan = build_plan(gguf)?;
        let total = plan.data_offset + plan.data_len;
        let mut buf = vec![0u8; total];
        write_header_and_manifest(&mut buf[..plan.data_offset], &plan)?;
        execute_pack_jobs(gguf, &plan, &mut buf[plan.data_offset..]);
        Ok(buf)
    }

    pub fn build_to_path(gguf: &GgufFile, out_path: impl AsRef<Path>) -> Result<()> {
        let out_path = out_path.as_ref();
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }

        let plan = build_plan(gguf)?;
        let total = plan.data_offset + plan.data_len;
        let (file, tmp_path) = create_temp_file(out_path)?;

        let written = (|| -> Result<()> {
            file.set_len(total as u64)?;
            // Safety: `create_temp_file` made this file, so no other process has it mapped.
            let mut mmap = unsafe { MmapMut::map_mut(&file)? };
            write_header_and_manifest(&mut mmap[..plan.data_offset], &plan)?;
            execute_pack_jobs(gguf, &plan, &mut mmap[plan.data_offset..]);
            mmap.flush()?;
            Ok(())
        })();
        drop(file);

        let renamed = written.and_then(|()| Ok(fs::rename(&tmp_path, out_path)?));
        if renamed.is_err() {
            let _ = fs::remove_file(&tmp_path);
        }
        renamed
    }

    /// Like [`Self::build_to_path`] but writes with plain file writes instead of a writable mapping of
    /// the whole output, so memory use stays at one job per thread. Meant for phones.
    ///
    /// `progress(done_bytes, total_bytes)` is called after each piece; returning `false` cancels.
    #[cfg(unix)]
    pub fn build_to_path_low_memory(
        gguf: &GgufFile,
        out_path: impl AsRef<Path>,
        progress: &(dyn Fn(u64, u64) -> bool + Sync),
    ) -> Result<()> {
        let empty: HashSet<&str> = HashSet::new();
        Self::build_to_path_low_memory_excluding(gguf, out_path, &empty, progress)
    }

    /// Low-memory pack builder that omits tensors named in `exclude` (e.g. `token_embd.weight` and
    /// `output.weight` on iOS, which stay in the slim GGUF instead of being duplicated into `.lpack`).
    #[cfg(unix)]
    pub fn build_to_path_low_memory_excluding(
        gguf: &GgufFile,
        out_path: impl AsRef<Path>,
        exclude: &HashSet<&str>,
        progress: &(dyn Fn(u64, u64) -> bool + Sync),
    ) -> Result<()> {
        let empty_req: HashMap<&str, GgmlType> = HashMap::new();
        Self::build_to_path_low_memory_with_requant(gguf, out_path, exclude, &empty_req, progress)
    }

    /// Low-memory pack builder that omits tensors in `exclude` and requantizes tensors listed in
    /// `requant` on-the-fly (into `Q4qIlv4Pair` when eligible, else `Raw`) with bounded per-thread
    /// memory. Writes atomically via temp file + `fs::rename`.
    #[cfg(unix)]
    pub fn build_to_path_low_memory_with_requant(
        gguf: &GgufFile,
        out_path: impl AsRef<Path>,
        exclude: &HashSet<&str>,
        requant: &HashMap<&str, GgmlType>,
        progress: &(dyn Fn(u64, u64) -> bool + Sync),
    ) -> Result<()> {
        use std::os::unix::fs::FileExt;
        use std::sync::atomic::AtomicBool;
        const COPY_CHUNK: usize = 8 << 20;

        let out_path = out_path.as_ref();
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let plan = build_plan_with_options(gguf, exclude, requant)?;
        let total = (plan.data_offset + plan.data_len) as u64;
        let (file, tmp_path) = create_temp_file(out_path)?;

        let done = AtomicU64::new(plan.data_offset as u64);
        let next = AtomicU64::new(0);
        let stop = AtomicBool::new(false);
        let report = |n: usize| -> Result<()> {
            let now = done.fetch_add(n as u64, Ordering::Relaxed) + n as u64;
            if !progress(now.min(total), total) {
                stop.store(true, Ordering::Relaxed);
                return Err(std::io::Error::other("cancelled").into());
            }
            Ok(())
        };
        let src = gguf.gguf_data_slice();
        let worker = || -> Result<()> {
            let mut buf = Vec::new();
            while !stop.load(Ordering::Relaxed) {
                let i = next.fetch_add(1, Ordering::Relaxed) as usize;
                let Some(job) = plan.jobs.get(i) else { break };
                let base = (plan.data_offset + job.range_start) as u64;
                if let JobKind::CopyRaw { src_offset, byte_size } = job.kind {
                    for (c, piece) in src[src_offset..src_offset + byte_size].chunks(COPY_CHUNK).enumerate() {
                        file.write_all_at(piece, base + (c * COPY_CHUNK) as u64)?;
                        report(piece.len())?;
                    }
                } else {
                    buf.clear();
                    buf.resize(job.range_end - job.range_start, 0);
                    run_job(src, &job.kind, &mut buf);
                    file.write_all_at(&buf, base)?;
                    report(buf.len())?;
                }
            }
            Ok(())
        };

        let written = (|| -> Result<()> {
            // The gaps between jobs stay zero, as `set_len` leaves them.
            file.set_len(total)?;
            let mut header = vec![0u8; plan.data_offset];
            write_header_and_manifest(&mut header, &plan)?;
            file.write_all_at(&header, 0)?;
            let n_threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 4);
            std::thread::scope(|s| {
                let handles: Vec<_> = (0..n_threads)
                    .map(|_| {
                        s.spawn(|| worker().inspect_err(|_| stop.store(true, Ordering::Relaxed)))
                    })
                    .collect();
                handles
                    .into_iter()
                    .try_for_each(|h| h.join().expect("pack worker panicked"))
            })?;
            file.sync_all()?;
            Ok(())
        })();
        drop(file);

        let renamed = written.and_then(|()| Ok(fs::rename(&tmp_path, out_path)?));
        if renamed.is_err() {
            let _ = fs::remove_file(&tmp_path);
        }
        renamed
    }

    /// In-memory pack builder with optional tensor exclusions and on-the-fly requantization.
    pub fn build_to_bytes_with_requant(
        gguf: &GgufFile,
        exclude: &HashSet<&str>,
        requant: &HashMap<&str, GgmlType>,
    ) -> Result<Vec<u8>> {
        let plan = build_plan_with_options(gguf, exclude, requant)?;
        let total = plan.data_offset + plan.data_len;
        let mut buf = vec![0u8; total];
        write_header_and_manifest(&mut buf[..plan.data_offset], &plan)?;
        execute_pack_jobs(gguf, &plan, &mut buf[plan.data_offset..]);
        Ok(buf)
    }

    /// Opens an existing EXL3 `.lpack` matching `ckpt.fingerprint()`, or builds it atomically
    /// if absent or stale. Returns `(pack, path, was_built)`.
    pub fn open_or_build_exl3(
        ckpt: &Exl3Checkpoint,
        custom_path: Option<&Path>,
    ) -> Result<(Self, PathBuf, bool)> {
        let fp = ckpt.fingerprint();
        let path = match custom_path {
            Some(p) => p.to_path_buf(),
            None => Self::default_cache_path_for_fingerprint(&fp)?,
        };
        if path.exists() {
            if let Ok(pack) = Self::open(&path) {
                if pack.source_fingerprint == fp {
                    return Ok((pack, path, false));
                }
            }
        }
        Self::build_exl3_to_path(ckpt, &path)?;
        let pack = Self::open(&path)?;
        Ok((pack, path, true))
    }

    /// Builds an EXL3 `.lpack` (strip-major exact-wire + `HAD128_IQ2_XXS` embed + norms) in memory.
    pub fn build_exl3_to_bytes(ckpt: &Exl3Checkpoint) -> Result<Vec<u8>> {
        let plan = build_exl3_plan(ckpt)?;
        let total = plan.data_offset + plan.data_len;
        let mut buf = vec![0u8; total];
        write_exl3_header_and_manifest(&mut buf[..plan.data_offset], &plan)?;
        execute_exl3_jobs(ckpt, &plan, &mut buf[plan.data_offset..])?;
        Ok(buf)
    }

    /// Builds an EXL3 `.lpack` atomically on disk using parallel threads.
    pub fn build_exl3_to_path(ckpt: &Exl3Checkpoint, out_path: impl AsRef<Path>) -> Result<()> {
        let out_path = out_path.as_ref();
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let plan = build_exl3_plan(ckpt)?;
        let total = plan.data_offset + plan.data_len;
        let (file, tmp_path) = create_temp_file(out_path)?;

        let written = (|| -> Result<()> {
            file.set_len(total as u64)?;
            // Safety: `create_temp_file` created a brand new file; no other process maps it.
            let mut mmap = unsafe { MmapMut::map_mut(&file)? };
            write_exl3_header_and_manifest(&mut mmap[..plan.data_offset], &plan)?;
            execute_exl3_jobs(ckpt, &plan, &mut mmap[plan.data_offset..])?;
            mmap.flush()?;
            Ok(())
        })();
        drop(file);

        let renamed = written.and_then(|()| Ok(fs::rename(&tmp_path, out_path)?));
        if renamed.is_err() {
            let _ = fs::remove_file(&tmp_path);
        }
        renamed
    }

    /// Low-memory EXL3 `.lpack` builder (streams one tensor per worker thread via `write_all_at`
    /// without mapping the whole output file). Suitable for mobile devices.
    #[cfg(unix)]
    pub fn build_exl3_to_path_low_memory(
        ckpt: &Exl3Checkpoint,
        out_path: impl AsRef<Path>,
        progress: &(dyn Fn(u64, u64) -> bool + Sync),
    ) -> Result<()> {
        use std::os::unix::fs::FileExt;
        use std::sync::atomic::AtomicBool;
        const COPY_CHUNK: usize = 8 << 20;

        let out_path = out_path.as_ref();
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let plan = build_exl3_plan(ckpt)?;
        let total = (plan.data_offset + plan.data_len) as u64;
        let (file, tmp_path) = create_temp_file(out_path)?;

        let done = AtomicU64::new(plan.data_offset as u64);
        let next = AtomicU64::new(0);
        let stop = AtomicBool::new(false);
        let report = |n: usize| -> Result<()> {
            let now = done.fetch_add(n as u64, Ordering::Relaxed) + n as u64;
            if !progress(now.min(total), total) {
                stop.store(true, Ordering::Relaxed);
                return Err(std::io::Error::other("cancelled").into());
            }
            Ok(())
        };

        let worker = || -> Result<()> {
            let mut buf = Vec::new();
            while !stop.load(Ordering::Relaxed) {
                let i = next.fetch_add(1, Ordering::Relaxed) as usize;
                let Some(job) = plan.jobs.get(i) else { break };
                let base = (plan.data_offset + job.range_start) as u64;
                match &job.kind {
                    Exl3JobKind::CopyTensor { tensor_name } => {
                        let bytes = ckpt.shards().tensor_bytes(tensor_name)?;
                        for (c, piece) in bytes.chunks(COPY_CHUNK).enumerate() {
                            if stop.load(Ordering::Relaxed) {
                                return Err(std::io::Error::other("cancelled").into());
                            }
                            file.write_all_at(piece, base + (c * COPY_CHUNK) as u64)?;
                            report(piece.len())?;
                        }
                    }
                    Exl3JobKind::PackExl3 { .. } | Exl3JobKind::PackExl3Embed => {
                        let len = job.range_end - job.range_start;
                        buf.resize(len, 0);
                        run_exl3_job(ckpt, &job.kind, &mut buf)?;
                        file.write_all_at(&buf, base)?;
                        report(len)?;
                    }
                }
            }
            Ok(())
        };

        let written = (|| -> Result<()> {
            file.set_len(total)?;
            let mut header = vec![0u8; plan.data_offset];
            write_exl3_header_and_manifest(&mut header, &plan)?;
            file.write_all_at(&header, 0)?;
            let n_threads = std::thread::available_parallelism()
                .map_or(4, |n| n.get())
                .clamp(1, 4);
            std::thread::scope(|s| {
                let handles: Vec<_> = (0..n_threads)
                    .map(|_| {
                        s.spawn(|| worker().inspect_err(|_| stop.store(true, Ordering::Relaxed)))
                    })
                    .collect();
                handles
                    .into_iter()
                    .try_for_each(|h| h.join().expect("exl3 pack worker panicked"))
            })?;
            file.sync_all()?;
            Ok(())
        })();
        drop(file);

        let renamed = written.and_then(|()| Ok(fs::rename(&tmp_path, out_path)?));
        if renamed.is_err() {
            let _ = fs::remove_file(&tmp_path);
        }
        renamed
    }

    /// Exact byte savings from upgrading every eligible legacy `Q4qIlv4` entry in this pack to
    /// zero-padding `Q4qIlv4Pair`. Returns `0` if already upgraded.
    pub fn ilv4_pair_upgrade_savings(&self) -> usize {
        manifest_ilv4_pair_savings(&self.entries)
    }

    /// Returns `true` when this pack contains legacy `Q4qIlv4` entries that can be losslessly
    /// upgraded to zero-padding `Q4qIlv4Pair`.
    pub fn needs_ilv4_pair_upgrade(&self) -> bool {
        self.ilv4_pair_upgrade_savings() > 0
    }

    /// Fast manifest-only check (reads only header + JSON manifest, no mmap) returning the exact
    /// byte savings from upgrading `path` from legacy `Q4qIlv4` to `Q4qIlv4Pair`.
    pub fn inspect_ilv4_pair_upgrade_savings(path: impl AsRef<Path>) -> Result<usize> {
        let mut file = File::open(path.as_ref())?;
        let (_, _, manifest) = read_pack_header_and_manifest(&mut file)?;
        Ok(manifest_ilv4_pair_savings(&manifest.entries))
    }

    /// Fast manifest-only check returning the byte savings from upgrading a DFlash-2 `.lpack`
    /// under `preset` (combining `Q4qIlv4 -> Q4qIlv4Pair` and preset requantization).
    pub fn inspect_dflash2_compact_savings(
        path: impl AsRef<Path>,
        preset: DFlash2CompactPreset,
    ) -> Result<usize> {
        let mut file = File::open(path.as_ref())?;
        let (_, _, manifest) = read_pack_header_and_manifest(&mut file)?;
        let req = dflash2_requant_map_for_entries(&manifest.entries, preset);
        let mut saved = 0usize;
        for e in &manifest.entries {
            if let Some(&dst_ty) = req.get(&e.name) {
                let old_bytes = e.layout.total_bytes();
                let n_cols = match e.layout {
                    PackedLayout::Q4qIlv4 { n_cols, .. }
                    | PackedLayout::Q4qIlv4Pair { n_cols, .. } => n_cols,
                    PackedLayout::Raw { dims, .. } => dims[0] as usize,
                    _ => continue,
                };
                let n_rows = match e.layout {
                    PackedLayout::Q4qIlv4 { n_rows, .. }
                    | PackedLayout::Q4qIlv4Pair { n_rows, .. } => n_rows,
                    PackedLayout::Raw { dims, .. } => dims[1] as usize,
                    _ => continue,
                };
                let new_bytes = n_rows * dst_ty.row_byte_size(n_cols as u64)?;
                saved += old_bytes.saturating_sub(new_bytes);
            } else if let PackedLayout::Q4qIlv4 {
                ggml_type,
                n_rows,
                n_cols,
                byte_size,
                ..
            } = e.layout
            {
                let n_blocks = n_cols / 256;
                let bb = q4q_ilv4_block_bytes(ggml_type);
                if n_blocks.is_multiple_of(2) && n_rows.is_multiple_of(4) && bb > 0 {
                    saved += byte_size.saturating_sub(n_rows * n_blocks * bb);
                }
            }
        }
        Ok(saved)
    }

    /// Atomic, crash-safe, low-memory DFlash-2 `.lpack` upgrader: upgrades legacy `Q4qIlv4` entries
    /// to `Q4qIlv4Pair` and requantizes eligible tensors according to `preset` directly from the
    /// existing `.lpack` (no source GGUF required!).
    #[cfg(unix)]
    pub fn upgrade_dflash2_compact(
        path: impl AsRef<Path>,
        preset: DFlash2CompactPreset,
        progress: &(dyn Fn(u64, u64) -> bool + Sync),
    ) -> Result<PackUpgradeReport> {
        let mut file = File::open(path.as_ref())?;
        let (_, _, manifest) = read_pack_header_and_manifest(&mut file)?;
        drop(file);
        let req_owned = dflash2_requant_map_for_entries(&manifest.entries, preset);
        let req_ref: HashMap<&str, GgmlType> =
            req_owned.iter().map(|(k, &v)| (k.as_str(), v)).collect();
        Self::upgrade_pack_with_requant(path, &req_ref, progress)
    }

    /// Fast, atomic, crash-safe, low-memory `.lpack` upgrader: converts every eligible legacy
    /// `Q4qIlv4` entry (even `n_blocks`) to zero-padding `Q4qIlv4Pair` directly from the existing
    /// `.lpack` file (no source GGUF required!), preserving `source_fingerprint` and all other
    /// entries bit-identically. Writes to a sibling temp file, `fsync`s, and atomically renames.
    #[cfg(unix)]
    pub fn upgrade_ilv4_to_pair(
        path: impl AsRef<Path>,
        progress: &(dyn Fn(u64, u64) -> bool + Sync),
    ) -> Result<PackUpgradeReport> {
        let empty: HashMap<&str, GgmlType> = HashMap::new();
        Self::upgrade_pack_with_requant(path, &empty, progress)
    }

    /// Atomic, crash-safe, low-memory `.lpack` upgrader that converts legacy `Q4qIlv4` entries to
    /// `Q4qIlv4Pair` AND optionally requantizes named entries on-the-fly directly from the
    /// existing `.lpack` (no source GGUF required!).
    #[cfg(unix)]
    pub fn upgrade_pack_with_requant(
        path: impl AsRef<Path>,
        requant: &HashMap<&str, GgmlType>,
        progress: &(dyn Fn(u64, u64) -> bool + Sync),
    ) -> Result<PackUpgradeReport> {
        use std::os::unix::fs::FileExt;
        use std::sync::atomic::AtomicBool;
        const COPY_CHUNK: usize = 8 << 20;

        let path = path.as_ref();
        let mut src_file = File::open(path)?;
        let old_bytes = src_file.metadata()?.len();
        let (src_data_offset, src_fp, manifest) = read_pack_header_and_manifest(&mut src_file)?;

        let uplan = build_upgrade_plan(&manifest, src_fp, requant)?;
        if uplan.tensors_upgraded == 0 {
            return Ok(PackUpgradeReport {
                upgraded: false,
                tensors_upgraded: 0,
                old_bytes,
                new_bytes: old_bytes,
                bytes_saved: 0,
            });
        }

        let total = (uplan.plan.data_offset + uplan.plan.data_len) as u64;
        let (dst_file, tmp_path) = create_temp_file(path)?;

        let done = AtomicU64::new(uplan.plan.data_offset as u64);
        let next = AtomicU64::new(0);
        let stop = AtomicBool::new(false);
        let report = |n: usize| -> Result<()> {
            let now = done.fetch_add(n as u64, Ordering::Relaxed) + n as u64;
            if !progress(now.min(total), total) {
                stop.store(true, Ordering::Relaxed);
                return Err(std::io::Error::other("cancelled").into());
            }
            Ok(())
        };

        let worker = || -> Result<()> {
            let mut src_buf = Vec::new();
            let mut dst_buf = Vec::new();
            while !stop.load(Ordering::Relaxed) {
                let i = next.fetch_add(1, Ordering::Relaxed) as usize;
                let Some(job) = uplan.jobs.get(i) else { break };
                let dst_base = (uplan.plan.data_offset + job.dst_start) as u64;
                match job.kind {
                    UpgradeJobKind::CopyVerbatim { src_offset, byte_size } => {
                        let mut copied = 0usize;
                        while copied < byte_size {
                            if stop.load(Ordering::Relaxed) {
                                return Err(std::io::Error::other("cancelled").into());
                            }
                            let chunk = (byte_size - copied).min(COPY_CHUNK);
                            src_buf.resize(chunk, 0);
                            src_file.read_exact_at(
                                &mut src_buf,
                                (src_data_offset + src_offset + copied) as u64,
                            )?;
                            dst_file.write_all_at(&src_buf, dst_base + copied as u64)?;
                            copied += chunk;
                            report(chunk)?;
                        }
                    }
                    UpgradeJobKind::Ilv4ToPairChunk {
                        src_offset,
                        block_bytes,
                        n_blocks,
                        words,
                        group_start,
                        group_count,
                    } => {
                        let src_group_bytes = n_blocks * words * 16;
                        let dst_group_bytes = 4 * n_blocks * block_bytes;
                        let s_len = group_count * src_group_bytes;
                        let d_len = group_count * dst_group_bytes;
                        src_buf.resize(s_len, 0);
                        dst_buf.resize(d_len, 0);
                        src_file.read_exact_at(
                            &mut src_buf,
                            (src_data_offset + src_offset + group_start * src_group_bytes) as u64,
                        )?;
                        convert_q4q_ilv4_to_pair_groups(
                            &src_buf,
                            block_bytes,
                            n_blocks,
                            words,
                            group_count,
                            &mut dst_buf,
                        );
                        dst_file.write_all_at(&dst_buf, dst_base)?;
                        report(d_len)?;
                    }
                    UpgradeJobKind::RequantPackChunk {
                        src_offset,
                        src_layout_kind,
                        src_type,
                        dst_type,
                        n_cols,
                        group_start,
                        group_count,
                        dst_is_pair,
                    } => {
                        let rows = group_count * 4;
                        let src_span = match src_layout_kind {
                            UpgradeSrcKind::Raw => {
                                let rb = src_type.row_byte_size(n_cols as u64)?;
                                (group_start * 4 * rb, rows * rb)
                            }
                            UpgradeSrcKind::Ilv4 { words } => {
                                let gb = (n_cols / 256) * words * 16;
                                (group_start * gb, group_count * gb)
                            }
                            UpgradeSrcKind::Ilv4Pair => {
                                let gb = 4 * (n_cols / 256) * q4q_ilv4_block_bytes(src_type);
                                (group_start * gb, group_count * gb)
                            }
                        };
                        src_buf.resize(src_span.1, 0);
                        src_file.read_exact_at(
                            &mut src_buf,
                            (src_data_offset + src_offset + src_span.0) as u64,
                        )?;
                        let d_len = job.dst_end - job.dst_start;
                        dst_buf.resize(d_len, 0);
                        requantize_pack_groups(
                            &src_buf,
                            src_layout_kind,
                            src_type,
                            dst_type,
                            n_cols,
                            group_count,
                            dst_is_pair,
                            &mut dst_buf,
                        )?;
                        dst_file.write_all_at(&dst_buf, dst_base)?;
                        report(d_len)?;
                    }
                }
            }
            Ok(())
        };

        let written = (|| -> Result<()> {
            dst_file.set_len(total)?;
            let mut header = vec![0u8; uplan.plan.data_offset];
            write_header_and_manifest(&mut header, &uplan.plan)?;
            dst_file.write_all_at(&header, 0)?;
            let n_threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 4);
            std::thread::scope(|s| {
                let handles: Vec<_> = (0..n_threads)
                    .map(|_| {
                        s.spawn(|| worker().inspect_err(|_| stop.store(true, Ordering::Relaxed)))
                    })
                    .collect();
                handles
                    .into_iter()
                    .try_for_each(|h| h.join().expect("pack upgrade worker panicked"))
            })?;
            dst_file.sync_all()?;
            Ok(())
        })();
        drop(dst_file);
        drop(src_file);

        let renamed = written.and_then(|()| Ok(fs::rename(&tmp_path, path)?));
        if renamed.is_err() {
            let _ = fs::remove_file(&tmp_path);
        }
        renamed?;

        Ok(PackUpgradeReport {
            upgraded: true,
            tensors_upgraded: uplan.tensors_upgraded,
            old_bytes,
            new_bytes: total,
            bytes_saved: old_bytes.saturating_sub(total),
        })
    }

    /// Portable in-memory `.lpack` upgrader (`Q4qIlv4 -> Q4qIlv4Pair`).
    pub fn upgrade_ilv4_to_pair_bytes(bytes: &[u8]) -> Result<(Vec<u8>, PackUpgradeReport)> {
        let empty: HashMap<&str, GgmlType> = HashMap::new();
        Self::upgrade_pack_bytes_with_requant(bytes, &empty)
    }

    /// Portable in-memory `.lpack` upgrader with optional tensor requantization.
    pub fn upgrade_pack_bytes_with_requant(
        bytes: &[u8],
        requant: &HashMap<&str, GgmlType>,
    ) -> Result<(Vec<u8>, PackUpgradeReport)> {
        let mut cursor = std::io::Cursor::new(bytes);
        let (src_data_offset, src_fp, manifest) = read_pack_header_and_manifest(&mut cursor)?;
        let old_bytes = bytes.len() as u64;
        let uplan = build_upgrade_plan(&manifest, src_fp, requant)?;
        if uplan.tensors_upgraded == 0 {
            return Ok((
                bytes.to_vec(),
                PackUpgradeReport {
                    upgraded: false,
                    tensors_upgraded: 0,
                    old_bytes,
                    new_bytes: old_bytes,
                    bytes_saved: 0,
                },
            ));
        }
        let total = uplan.plan.data_offset + uplan.plan.data_len;
        let mut out = vec![0u8; total];
        write_header_and_manifest(&mut out[..uplan.plan.data_offset], &uplan.plan)?;
        let src_data = &bytes[src_data_offset..];
        let dst_data = &mut out[uplan.plan.data_offset..];
        for job in &uplan.jobs {
            let dst = &mut dst_data[job.dst_start..job.dst_end];
            match job.kind {
                UpgradeJobKind::CopyVerbatim { src_offset, byte_size } => {
                    dst.copy_from_slice(&src_data[src_offset..src_offset + byte_size]);
                }
                UpgradeJobKind::Ilv4ToPairChunk {
                    src_offset,
                    block_bytes,
                    n_blocks,
                    words,
                    group_start,
                    group_count,
                } => {
                    let src_group_bytes = n_blocks * words * 16;
                    let s0 = src_offset + group_start * src_group_bytes;
                    let s1 = s0 + group_count * src_group_bytes;
                    convert_q4q_ilv4_to_pair_groups(
                        &src_data[s0..s1],
                        block_bytes,
                        n_blocks,
                        words,
                        group_count,
                        dst,
                    );
                }
                UpgradeJobKind::RequantPackChunk {
                    src_offset,
                    src_layout_kind,
                    src_type,
                    dst_type,
                    n_cols,
                    group_start,
                    group_count,
                    dst_is_pair,
                } => {
                    let rows = group_count * 4;
                    let (rel, len) = match src_layout_kind {
                        UpgradeSrcKind::Raw => {
                            let rb = src_type.row_byte_size(n_cols as u64)?;
                            (group_start * 4 * rb, rows * rb)
                        }
                        UpgradeSrcKind::Ilv4 { words } => {
                            let gb = (n_cols / 256) * words * 16;
                            (group_start * gb, group_count * gb)
                        }
                        UpgradeSrcKind::Ilv4Pair => {
                            let gb = 4 * (n_cols / 256) * q4q_ilv4_block_bytes(src_type);
                            (group_start * gb, group_count * gb)
                        }
                    };
                    requantize_pack_groups(
                        &src_data[src_offset + rel..src_offset + rel + len],
                        src_layout_kind,
                        src_type,
                        dst_type,
                        n_cols,
                        group_count,
                        dst_is_pair,
                        dst,
                    )?;
                }
            }
        }
        Ok((
            out,
            PackUpgradeReport {
                upgraded: true,
                tensors_upgraded: uplan.tensors_upgraded,
                old_bytes,
                new_bytes: total as u64,
                bytes_saved: old_bytes.saturating_sub(total as u64),
            },
        ))
    }

    fn parse(backing: PackBacking, file: Option<File>, path: Option<PathBuf>) -> Result<Self> {
        let data = backing.as_slice();
        if data.len() < HEADER_FIXED_BYTES {
            return Err(GgufError::UnexpectedEof {
                offset: 0,
                need: HEADER_FIXED_BYTES,
            });
        }
        if data[0..4] != LOOPY_PACK_MAGIC {
            let mut magic = [0u8; 4];
            magic.copy_from_slice(&data[0..4]);
            return Err(GgufError::InvalidMagic(magic));
        }
        let version = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
        if version != LOOPY_PACK_VERSION {
            return Err(GgufError::UnsupportedVersion(version));
        }
        let page_align = u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize;
        if page_align == 0 || !page_align.is_power_of_two() {
            return Err(GgufError::InvalidAlignment(page_align));
        }
        let mut source_fingerprint = [0u8; 16];
        source_fingerprint.copy_from_slice(&data[16..32]);

        let meta_len = u64::from_le_bytes(data[32..40].try_into().unwrap()) as usize;
        let data_offset = u64::from_le_bytes(data[40..48].try_into().unwrap()) as usize;
        let data_len = u64::from_le_bytes(data[48..56].try_into().unwrap()) as usize;

        // The header fields come from the file, so the sums are checked for overflow.
        let meta_end = HEADER_FIXED_BYTES.checked_add(meta_len);
        let data_end = data_offset.checked_add(data_len);
        let in_bounds = matches!(
            (meta_end, data_end),
            (Some(m), Some(d)) if m <= data_offset && d <= data.len()
        );
        if !in_bounds {
            return Err(GgufError::UnexpectedEof {
                offset: HEADER_FIXED_BYTES,
                need: meta_len,
            });
        }

        let manifest_json =
            std::str::from_utf8(&data[HEADER_FIXED_BYTES..HEADER_FIXED_BYTES + meta_len])?;
        let manifest: PackManifest = serde_json::from_str(manifest_json)
            .map_err(|e| GgufError::BufferSizeMismatch(format!("invalid lpack manifest: {e}")))?;

        let mut entry_index = HashMap::with_capacity(manifest.entries.len());
        for (idx, e) in manifest.entries.iter().enumerate() {
            entry_index.insert(e.name.clone(), idx);
        }

        Ok(Self {
            backing,
            file,
            path,
            data_offset,
            data_len,
            source_fingerprint,
            entries: manifest.entries,
            entry_index,
        })
    }

    pub fn backing_file(&self) -> Option<&File> {
        self.file.as_ref()
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn data_offset(&self) -> usize {
        self.data_offset
    }

    pub fn data_len(&self) -> usize {
        self.data_len
    }

    pub fn file_len(&self) -> usize {
        self.backing.as_slice().len()
    }

    pub fn raw_bytes(&self) -> &[u8] {
        self.backing.as_slice()
    }

    pub fn data_slice(&self) -> &[u8] {
        &self.backing.as_slice()[self.data_offset..self.data_offset + self.data_len]
    }

    pub fn data_ptr(&self) -> *const u8 {
        self.data_slice().as_ptr()
    }

    pub fn source_fingerprint(&self) -> [u8; 16] {
        self.source_fingerprint
    }

    pub fn entries(&self) -> &[PackedEntry] {
        &self.entries
    }

    pub fn entry(&self, name: &str) -> Option<&PackedEntry> {
        self.entry_index.get(name).map(|&idx| &self.entries[idx])
    }

    pub fn moe_entry(&self, layer_idx: usize) -> Option<&PackedEntry> {
        self.entry(&format!("blk.{layer_idx}.moe_packed"))
    }

    pub fn entry_bytes(&self, offset: usize, len: usize) -> &[u8] {
        &self.data_slice()[offset..offset + len]
    }

    /// Reconstructs FP32 row-major `[n_rows, n_cols]` tensor values directly from packed layout
    /// for bit-exact verification against raw GGUF dequantization.
    pub fn dequantize_entry_to_f32(&self, name: &str) -> Result<Vec<f32>> {
        let entry = self
            .entry(name)
            .ok_or_else(|| GgufError::MissingTensor(name.to_string()))?;
        let data = self.data_slice();
        match entry.layout {
            PackedLayout::LoopyQ4_0 {
                n_rows,
                n_cols,
                row_tiles,
                n_blocks,
                qs_offset,
                qs_bytes,
                scales_offset,
                scales_bytes,
            } => {
                let qs = &data[qs_offset..qs_offset + qs_bytes];
                let scales = &data[scales_offset..scales_offset + scales_bytes];
                Ok(dequantize_loopy_q4_0(
                    n_rows, n_cols, row_tiles, n_blocks, qs, scales,
                ))
            }
            PackedLayout::LoopyQ6_K {
                n_rows,
                n_cols,
                row_tiles,
                n_blocks,
                ql_offset,
                ql_bytes,
                qh_offset,
                qh_bytes,
                scales_offset,
                scales_bytes,
                d_offset,
                d_bytes,
            } => Ok(dequantize_loopy_q6_k(
                n_rows,
                n_cols,
                row_tiles,
                n_blocks,
                &data[ql_offset..ql_offset + ql_bytes],
                &data[qh_offset..qh_offset + qh_bytes],
                &data[scales_offset..scales_offset + scales_bytes],
                &data[d_offset..d_offset + d_bytes],
            )),
            PackedLayout::RouterF16 {
                n_rows,
                n_cols,
                offset,
                byte_size,
            } => {
                let mut out = vec![0.0f32; n_rows * n_cols];
                crate::quant::dequantize_row_f16(&data[offset..offset + byte_size], &mut out)?;
                Ok(out)
            }
            PackedLayout::Q4qIlv4 {
                ggml_type,
                n_rows,
                n_cols,
                words,
                offset,
                byte_size,
            } => {
                let block_bytes = q4q_ilv4_block_bytes(ggml_type);
                let n_blocks = n_cols / 256;
                let packed = &data[offset..offset + byte_size];
                let mut raw = vec![0u8; n_blocks * block_bytes];
                let mut out = Vec::with_capacity(n_rows * n_cols);
                for row in 0..n_rows {
                    unpack_q4q_ilv4_row(packed, block_bytes, n_blocks, words, row, &mut raw);
                    out.extend(crate::quant::dequantize_tensor_to_f32(ggml_type, &raw, n_cols)?);
                }
                Ok(out)
            }
            PackedLayout::Q4qIlv4Pair {
                ggml_type,
                n_rows,
                n_cols,
                offset,
                byte_size,
            } => {
                let block_bytes = q4q_ilv4_block_bytes(ggml_type);
                let n_blocks = n_cols / 256;
                let packed = &data[offset..offset + byte_size];
                let mut raw = vec![0u8; n_blocks * block_bytes];
                let mut out = Vec::with_capacity(n_rows * n_cols);
                for row in 0..n_rows {
                    unpack_q4q_ilv4_pair_row(packed, block_bytes, n_blocks, row, &mut raw);
                    out.extend(crate::quant::dequantize_tensor_to_f32(ggml_type, &raw, n_cols)?);
                }
                Ok(out)
            }
            PackedLayout::Raw {
                ggml_type,
                dims,
                offset,
                byte_size,
                ..
            } => {
                let n_elems = (dims[0] * dims[1] * dims[2] * dims[3]) as usize;
                crate::quant::dequantize_tensor_to_f32(
                    ggml_type,
                    &data[offset..offset + byte_size],
                    n_elems,
                )
            }
            PackedLayout::Qwen4HcDownStream {
                ggml_type,
                n_rows,
                n_cols,
                n_streams,
                stream_row_bytes,
                stream_stride,
                offset,
                byte_size,
            } => dequantize_qwen4_hc_down_stream(
                ggml_type,
                n_rows,
                n_cols,
                n_streams,
                stream_row_bytes,
                stream_stride,
                &data[offset..offset + byte_size],
            ),
            PackedLayout::Qwen4HcUpColMajor {
                ggml_type,
                n_rows,
                n_cols,
                n_streams,
                d,
                row_bytes,
                offset,
                byte_size,
            } => dequantize_qwen4_hc_up_col_major(
                ggml_type,
                n_rows,
                n_cols,
                n_streams,
                d,
                row_bytes,
                &data[offset..offset + byte_size],
            ),
            PackedLayout::LoopyMoeQ4_0 { .. } => Err(GgufError::BufferSizeMismatch(
                "use dequantize_moe_expert for LoopyMoeQ4_0 entries".into(),
            )),
            PackedLayout::Qwen4MoeGateUpPair { .. } | PackedLayout::Qwen4MoeDownPacked { .. } => {
                Err(GgufError::BufferSizeMismatch(
                    "use dequantize_qwen4_moe_* for packed Qwen4 MoE entries".into(),
                ))
            }
            PackedLayout::Inkling2Bf16Mat {
                n_rows,
                n_cols,
                transposed,
                offset,
                byte_size,
            } => Ok(dequantize_inkling2_bf16_mat(
                n_rows,
                n_cols,
                transposed,
                &data[offset..offset + byte_size],
            )),
            PackedLayout::Inkling2MoeGateUpPair { .. }
            | PackedLayout::Inkling2MoeDownNvfp4 { .. }
            | PackedLayout::Inkling2MoeDownIq4Nl { .. } => Err(GgufError::BufferSizeMismatch(
                "use dequantize_inkling2_moe_* for packed Inkling 2 MoE entries".into(),
            )),
            PackedLayout::Exl3 {
                rate,
                n_rows,
                n_cols,
                wire_offset,
                wire_bytes,
                su_offset,
                su_bytes,
                sv_offset,
                sv_bytes,
                ..
            } => dequantize_exl3_matrix_f32(
                &data[wire_offset..wire_offset + wire_bytes],
                &data[su_offset..su_offset + su_bytes],
                &data[sv_offset..sv_offset + sv_bytes],
                n_rows,
                n_cols,
                rate,
            ),
            PackedLayout::Had128Iq2Xxs {
                n_rows,
                n_cols,
                row_bytes,
                weight_offset,
                weight_bytes,
                su_offset,
                su_bytes,
            } => {
                let table = &data[weight_offset..weight_offset + weight_bytes];
                let su = &data[su_offset..su_offset + su_bytes];
                let mut out = vec![0.0f32; n_rows * n_cols];
                for r in 0..n_rows {
                    dequantize_row_had128_iq2_xxs(
                        &table[r * row_bytes..(r + 1) * row_bytes],
                        su,
                        &mut out[r * n_cols..(r + 1) * n_cols],
                    )?;
                }
                Ok(out)
            }
        }
    }

    /// Reconstructs `(gate, up, down)` FP32 weights for one expert from a `LoopyMoeQ4_0` slab.
    pub fn dequantize_moe_expert(
        &self,
        layer_idx: usize,
        expert: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let name = format!("blk.{layer_idx}.moe_packed");
        let entry = self
            .entry(&name)
            .ok_or_else(|| GgufError::MissingTensor(name.clone()))?;
        let PackedLayout::LoopyMoeQ4_0 {
            n_experts,
            hidden_size,
            moe_ff,
            base_offset,
            expert_slab_stride,
            gate_qs_off,
            up_qs_off,
            down_qs_off,
            gate_scales_off,
            up_scales_off,
            down_scales_off,
            gate_row_tiles,
            gate_n_blocks,
            down_row_tiles,
            down_n_blocks,
            ..
        } = entry.layout
        else {
            return Err(GgufError::BufferSizeMismatch(format!(
                "{name} is not LoopyMoeQ4_0"
            )));
        };

        if expert >= n_experts {
            return Err(GgufError::BufferSizeMismatch(format!(
                "expert {expert} >= n_experts {n_experts}"
            )));
        }

        let slab = &self.data_slice()
            [base_offset + expert * expert_slab_stride..base_offset + (expert + 1) * expert_slab_stride];
        let g_qs_bytes = gate_row_tiles * gate_n_blocks * 64;
        let g_sc_bytes = gate_row_tiles * gate_n_blocks * 8;
        let d_qs_bytes = down_row_tiles * down_n_blocks * 64;
        let d_sc_bytes = down_row_tiles * down_n_blocks * 8;

        let gate = dequantize_loopy_q4_0(
            moe_ff,
            hidden_size,
            gate_row_tiles,
            gate_n_blocks,
            &slab[gate_qs_off..gate_qs_off + g_qs_bytes],
            &slab[gate_scales_off..gate_scales_off + g_sc_bytes],
        );
        let up = dequantize_loopy_q4_0(
            moe_ff,
            hidden_size,
            gate_row_tiles,
            gate_n_blocks,
            &slab[up_qs_off..up_qs_off + g_qs_bytes],
            &slab[up_scales_off..up_scales_off + g_sc_bytes],
        );
        let down = dequantize_loopy_q4_0(
            hidden_size,
            moe_ff,
            down_row_tiles,
            down_n_blocks,
            &slab[down_qs_off..down_qs_off + d_qs_bytes],
            &slab[down_scales_off..down_scales_off + d_sc_bytes],
        );
        Ok((gate, up, down))
    }

    /// Reconstructs `(gate, up)` FP32 `[moe_ff, hidden_size]` weights for one routed expert from
    /// `blk.{layer_idx}.moe_gu_packed`.
    pub fn dequantize_qwen4_moe_gate_up(
        &self,
        layer_idx: usize,
        expert: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let name = format!("blk.{layer_idx}.moe_gu_packed");
        let entry = self
            .entry(&name)
            .ok_or_else(|| GgufError::MissingTensor(name.clone()))?;
        let PackedLayout::Qwen4MoeGateUpPair {
            ggml_type,
            n_experts,
            hidden_size,
            moe_ff,
            n_blocks,
            d_plane_stride,
            body_block_bytes,
            expert_stride,
            base_offset,
            ..
        } = entry.layout
        else {
            return Err(GgufError::BufferSizeMismatch(format!(
                "{name} is not Qwen4MoeGateUpPair"
            )));
        };
        if expert >= n_experts {
            return Err(GgufError::BufferSizeMismatch(format!(
                "expert {expert} >= n_experts {n_experts}"
            )));
        }
        let slab = &self.data_slice()
            [base_offset + expert * expert_stride..base_offset + (expert + 1) * expert_stride];
        dequantize_qwen4_moe_gate_up_slab(
            ggml_type,
            hidden_size,
            moe_ff,
            n_blocks,
            d_plane_stride,
            body_block_bytes,
            slab,
        )
    }

    /// Reconstructs `down` FP32 `[hidden_size, moe_ff]` weights for one routed expert from
    /// `blk.{layer_idx}.moe_down_packed`.
    pub fn dequantize_qwen4_moe_down(&self, layer_idx: usize, expert: usize) -> Result<Vec<f32>> {
        let name = format!("blk.{layer_idx}.moe_down_packed");
        let entry = self
            .entry(&name)
            .ok_or_else(|| GgufError::MissingTensor(name.clone()))?;
        let PackedLayout::Qwen4MoeDownPacked {
            ggml_type,
            n_experts,
            hidden_size,
            moe_ff,
            n_blocks,
            d_plane_stride,
            body_block_bytes,
            expert_stride,
            base_offset,
            ..
        } = entry.layout
        else {
            return Err(GgufError::BufferSizeMismatch(format!(
                "{name} is not Qwen4MoeDownPacked"
            )));
        };
        if expert >= n_experts {
            return Err(GgufError::BufferSizeMismatch(format!(
                "expert {expert} >= n_experts {n_experts}"
            )));
        }
        let slab = &self.data_slice()
            [base_offset + expert * expert_stride..base_offset + (expert + 1) * expert_stride];
        dequantize_qwen4_moe_down_slab(
            ggml_type,
            hidden_size,
            moe_ff,
            n_blocks,
            d_plane_stride,
            body_block_bytes,
            slab,
        )
    }

    /// Reconstructs `(gate, up)` FP32 `[moe_ff, hidden_size]` weights for one routed expert from
    /// Inkling 2 `blk.{layer_idx}.moe_gu_packed`.
    pub fn dequantize_inkling2_moe_gate_up_expert(
        &self,
        layer_idx: usize,
        expert: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let name = format!("blk.{layer_idx}.moe_gu_packed");
        let entry = self
            .entry(&name)
            .ok_or_else(|| GgufError::MissingTensor(name.clone()))?;
        let PackedLayout::Inkling2MoeGateUpPair {
            ggml_type,
            n_experts,
            hidden_size,
            moe_ff,
            n_blocks,
            d_plane_stride,
            body_block_bytes,
            expert_stride,
            base_offset,
            ..
        } = entry.layout
        else {
            return Err(GgufError::BufferSizeMismatch(format!(
                "{name} is not Inkling2MoeGateUpPair"
            )));
        };
        if expert >= n_experts {
            return Err(GgufError::BufferSizeMismatch(format!(
                "expert {expert} >= n_experts {n_experts}"
            )));
        }
        let slab = &self.data_slice()
            [base_offset + expert * expert_stride..base_offset + (expert + 1) * expert_stride];
        dequantize_qwen4_moe_gate_up_slab(
            ggml_type,
            hidden_size,
            moe_ff,
            n_blocks,
            d_plane_stride,
            body_block_bytes,
            slab,
        )
    }

    /// Reconstructs `down` FP32 `[hidden_size, moe_ff]` weights for one routed expert from
    /// Inkling 2 `blk.{layer_idx}.moe_down_packed`.
    pub fn dequantize_inkling2_moe_down_expert(
        &self,
        layer_idx: usize,
        expert: usize,
    ) -> Result<Vec<f32>> {
        let name = format!("blk.{layer_idx}.moe_down_packed");
        let entry = self
            .entry(&name)
            .ok_or_else(|| GgufError::MissingTensor(name.clone()))?;
        let (ggml_type, n_experts, hidden_size, moe_ff, n_blocks, d_plane_stride, expert_stride, base_offset, d_bb, qs_bb) =
            match entry.layout {
                PackedLayout::Inkling2MoeDownNvfp4 {
                    n_experts,
                    hidden_size,
                    moe_ff,
                    n_blocks,
                    d_plane_stride,
                    expert_stride,
                    base_offset,
                    ..
                } => (
                    GgmlType::NVFP4,
                    n_experts,
                    hidden_size,
                    moe_ff,
                    n_blocks,
                    d_plane_stride,
                    expert_stride,
                    base_offset,
                    4usize,
                    32usize,
                ),
                PackedLayout::Inkling2MoeDownIq4Nl {
                    n_experts,
                    hidden_size,
                    moe_ff,
                    n_blocks,
                    d_plane_stride,
                    expert_stride,
                    base_offset,
                    ..
                } => (
                    GgmlType::IQ4_NL,
                    n_experts,
                    hidden_size,
                    moe_ff,
                    n_blocks,
                    d_plane_stride,
                    expert_stride,
                    base_offset,
                    2usize,
                    16usize,
                ),
                _ => {
                    return Err(GgufError::BufferSizeMismatch(format!(
                        "{name} is not Inkling2MoeDownNvfp4/Iq4Nl"
                    )));
                }
            };
        if expert >= n_experts {
            return Err(GgufError::BufferSizeMismatch(format!(
                "expert {expert} >= n_experts {n_experts}"
            )));
        }
        let slab = &self.data_slice()
            [base_offset + expert * expert_stride..base_offset + (expert + 1) * expert_stride];
        dequantize_inkling2_split_d_plane_down(
            ggml_type,
            hidden_size,
            moe_ff,
            n_blocks,
            d_bb,
            qs_bb,
            d_plane_stride,
            slab,
        )
    }
}

fn dequantize_loopy_q4_0(
    n_rows: usize,
    n_cols: usize,
    row_tiles: usize,
    n_blocks: usize,
    qs: &[u8],
    scales: &[u8],
) -> Vec<f32> {
    let mut out = vec![0.0f32; n_rows * n_cols];
    let mut raw_blk = [0u8; 18];
    let mut tmp = [0.0f32; 32];
    for tile_r in 0..row_tiles {
        for blk in 0..n_blocks {
            let sc_off = (tile_r * n_blocks + blk) * 8;
            let qs_base = (tile_r * n_blocks + blk) * 64;
            for sub in 0..4 {
                let row = tile_r * 4 + sub;
                if row >= n_rows {
                    continue;
                }
                raw_blk[0] = scales[sc_off + sub * 2];
                raw_blk[1] = scales[sc_off + sub * 2 + 1];
                raw_blk[2..18].copy_from_slice(&qs[qs_base + sub * 16..qs_base + (sub + 1) * 16]);
                dequantize_row_q4_0(&raw_blk, &mut tmp).expect("valid 32-elem Q4_0 block");
                let dst_off = row * n_cols + blk * 32;
                out[dst_off..dst_off + 32].copy_from_slice(&tmp);
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn dequantize_loopy_q6_k(
    n_rows: usize,
    n_cols: usize,
    row_tiles: usize,
    n_blocks: usize,
    ql: &[u8],
    qh: &[u8],
    scales: &[u8],
    d_tiles: &[u8],
) -> Vec<f32> {
    let mut out = vec![0.0f32; n_rows * n_cols];
    let mut raw_blk = [0u8; 210];
    let mut tmp = [0.0f32; 256];
    for tile_r in 0..row_tiles {
        for blk in 0..n_blocks {
            let tb = tile_r * n_blocks + blk;
            let d_off = tb * 8;
            for sub in 0..4 {
                let row = tile_r * 4 + sub;
                if row >= n_rows {
                    continue;
                }
                let r_idx = tb * 4 + sub;
                raw_blk[0..128].copy_from_slice(&ql[r_idx * 128..(r_idx + 1) * 128]);
                raw_blk[128..192].copy_from_slice(&qh[r_idx * 64..(r_idx + 1) * 64]);
                raw_blk[192..208].copy_from_slice(&scales[r_idx * 16..(r_idx + 1) * 16]);
                raw_blk[208] = d_tiles[d_off + sub * 2];
                raw_blk[209] = d_tiles[d_off + sub * 2 + 1];
                dequantize_row_q6_k(&raw_blk, &mut tmp).expect("valid 256-elem Q6_K block");
                let dst_off = row * n_cols + blk * 256;
                out[dst_off..dst_off + 256].copy_from_slice(&tmp);
            }
        }
    }
    out
}

// ============================================================================
// Planning & Parallel Repacking
// ============================================================================

struct PackPlan {
    source_file_len: usize,
    source_fingerprint: [u8; 16],
    n_entries: usize,
    manifest_bytes: Vec<u8>,
    data_offset: usize,
    data_len: usize,
    jobs: Vec<PlannedJob>,
}

struct PlannedJob {
    range_start: usize,
    range_end: usize,
    kind: JobKind,
}

enum JobKind {
    CopyRaw {
        src_offset: usize,
        byte_size: usize,
    },
    Q4qIlv4Chunk {
        src_offset: usize,
        block_bytes: usize,
        n_blocks: usize,
        words: usize,
        group_start: usize,
        group_count: usize,
    },
    Q4qIlv4PairChunk {
        src_offset: usize,
        block_bytes: usize,
        n_blocks: usize,
        group_start: usize,
        group_count: usize,
    },
    RequantQ4qIlv4PairChunk {
        src_offset: usize,
        src_type: GgmlType,
        dst_type: GgmlType,
        n_cols: usize,
        group_start: usize,
        group_count: usize,
    },
    RequantRawChunk {
        src_offset: usize,
        src_type: GgmlType,
        dst_type: GgmlType,
        n_cols: usize,
        row_start: usize,
        row_count: usize,
    },
    RouterF16 {
        src_offset: usize,
        n_elems: usize,
    },
    Q4_0Range {
        src_offset: usize,
        n_rows: usize,
        n_blocks: usize,
        tile_start: usize,
        tile_count: usize,
        qs_rel: usize,
        scales_rel: usize,
    },
    Q6kPlaneChunk {
        src_offset: usize,
        n_rows: usize,
        n_blocks: usize,
        tile_start: usize,
        tile_count: usize,
        plane: Q6kPlane,
    },
    MoeExpert {
        gate_up_fused_offset: Option<usize>,
        gate_split_offset: Option<usize>,
        up_split_offset: Option<usize>,
        down_offset: usize,
        expert: usize,
        hidden_size: usize,
        moe_ff: usize,
        gate_qs_off: usize,
        up_qs_off: usize,
        down_qs_off: usize,
        gate_scales_off: usize,
        up_scales_off: usize,
        down_scales_off: usize,
        gate_row_tiles: usize,
        gate_n_blocks: usize,
        down_row_tiles: usize,
        down_n_blocks: usize,
    },
    Qwen4HcDownStream {
        src_offset: usize,
        ggml_type: GgmlType,
        n_rows: usize,
        n_cols: usize,
        n_streams: usize,
        stream_stride: usize,
    },
    Qwen4HcUpColMajor {
        src_offset: usize,
        ggml_type: GgmlType,
        n_rows: usize,
        n_cols: usize,
        n_streams: usize,
    },
    Qwen4MoeGuChunk {
        gate_up_fused_offset: Option<usize>,
        gate_split_offset: Option<usize>,
        up_split_offset: Option<usize>,
        ggml_type: GgmlType,
        expert_start: usize,
        expert_count: usize,
        hidden_size: usize,
        moe_ff: usize,
        d_plane_stride: usize,
        expert_stride: usize,
    },
    Qwen4MoeDownChunk {
        down_offset: usize,
        ggml_type: GgmlType,
        expert_start: usize,
        expert_count: usize,
        hidden_size: usize,
        moe_ff: usize,
        d_plane_stride: usize,
        expert_stride: usize,
    },
    Inkling2Bf16Mat {
        src_offset: usize,
        n_rows: usize,
        n_cols: usize,
        transposed: bool,
    },
    Inkling2MoeGuChunk {
        gate_up_fused_offset: usize,
        ggml_type: GgmlType,
        expert_start: usize,
        expert_count: usize,
        hidden_size: usize,
        moe_ff: usize,
        d_plane_stride: usize,
        expert_stride: usize,
    },
    Inkling2MoeDownNvfp4Chunk {
        down_offset: usize,
        expert_start: usize,
        expert_count: usize,
        hidden_size: usize,
        moe_ff: usize,
        d_plane_stride: usize,
        expert_stride: usize,
    },
    Inkling2MoeDownIq4NlChunk {
        down_offset: usize,
        expert_start: usize,
        expert_count: usize,
        hidden_size: usize,
        moe_ff: usize,
        d_plane_stride: usize,
        expert_stride: usize,
    },
}

#[derive(Copy, Clone)]
enum Q6kPlane {
    Ql,
    Qh,
    Scales,
    D,
}

#[derive(Clone)]
struct MoeLayerSources {
    gate_up_fused: Option<String>,
    gate_split: Option<String>,
    up_split: Option<String>,
    down: Option<String>,
}

fn parse_blk_layer_suffix(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("blk.")?;
    let (idx_str, suffix) = rest.split_once('.')?;
    let idx = idx_str.parse::<usize>().ok()?;
    Some((idx, suffix))
}

fn build_plan(gguf: &GgufFile) -> Result<PackPlan> {
    let empty: HashSet<&str> = HashSet::new();
    let empty_req: HashMap<&str, GgmlType> = HashMap::new();
    build_plan_with_options(gguf, &empty, &empty_req)
}

fn build_plan_with_options(
    gguf: &GgufFile,
    exclude: &HashSet<&str>,
    requant: &HashMap<&str, GgmlType>,
) -> Result<PackPlan> {
    if exclude.is_empty() && requant.is_empty() {
        if let Some(arch) = gguf.get_str("general.architecture") {
            if arch.starts_with("qwen4") {
                return build_qwen4_plan(gguf);
            }
            if matches!(arch, "inkling2" | "inkling2_loop") {
                return build_inkling2_plan(gguf);
            }
        }
    }
    let mut moe_map: HashMap<usize, MoeLayerSources> = HashMap::new();
    for t in gguf.tensors() {
        if let Some((layer_idx, suffix)) = parse_blk_layer_suffix(&t.name) {
            let entry = moe_map.entry(layer_idx).or_insert_with(|| MoeLayerSources {
                gate_up_fused: None,
                gate_split: None,
                up_split: None,
                down: None,
            });
            match suffix {
                "ffn_gate_up_exps.weight" => entry.gate_up_fused = Some(t.name.clone()),
                "ffn_gate_exps.weight" => entry.gate_split = Some(t.name.clone()),
                "ffn_up_exps.weight" => entry.up_split = Some(t.name.clone()),
                "ffn_down_exps.weight" => entry.down = Some(t.name.clone()),
                _ => {}
            }
        }
    }

    let mut consumed_moe_tensors = HashSet::new();
    let mut packable_moe_layers: HashMap<usize, MoeLayerSources> = HashMap::new();
    for (layer_idx, src) in moe_map {
        let Some(ref down_name) = src.down else {
            continue;
        };
        let down_info = gguf.require_tensor(down_name)?;
        if down_info.ggml_type != GgmlType::Q4_0 || down_info.ndims != 3 {
            continue;
        }
        if let Some(ref gu_name) = src.gate_up_fused {
            let gu_info = gguf.require_tensor(gu_name)?;
            if gu_info.ggml_type == GgmlType::Q4_0 && gu_info.ndims == 3 {
                consumed_moe_tensors.insert(gu_name.clone());
                consumed_moe_tensors.insert(down_name.clone());
                packable_moe_layers.insert(layer_idx, src);
            }
        } else if let (Some(ref g_name), Some(ref u_name)) = (&src.gate_split, &src.up_split) {
            let g_info = gguf.require_tensor(g_name)?;
            let u_info = gguf.require_tensor(u_name)?;
            if g_info.ggml_type == GgmlType::Q4_0
                && u_info.ggml_type == GgmlType::Q4_0
                && g_info.ndims == 3
                && u_info.ndims == 3
            {
                consumed_moe_tensors.insert(g_name.clone());
                consumed_moe_tensors.insert(u_name.clone());
                consumed_moe_tensors.insert(down_name.clone());
                packable_moe_layers.insert(layer_idx, src);
            }
        }
    }

    let mut entries = Vec::new();
    let mut jobs = Vec::new();
    let mut cur_off = 0usize;
    let mut emitted_moe_layers = HashSet::new();

    for t in gguf.tensors() {
        if exclude.contains(t.name.as_str()) {
            continue;
        }
        if consumed_moe_tensors.contains(&t.name) {
            let (layer_idx, _) = parse_blk_layer_suffix(&t.name).unwrap();
            if emitted_moe_layers.insert(layer_idx) {
                let src = &packable_moe_layers[&layer_idx];
                let down_info = gguf.require_tensor(src.down.as_ref().unwrap())?;
                let moe_ff = down_info.dims[0] as usize;
                let hidden_size = down_info.dims[1] as usize;
                let n_experts = down_info.dims[2] as usize;

                let gate_row_tiles = moe_ff.div_ceil(4);
                let gate_n_blocks = hidden_size / 32;
                let down_row_tiles = hidden_size.div_ceil(4);
                let down_n_blocks = moe_ff / 32;

                let g_qs_bytes = gate_row_tiles * gate_n_blocks * 64;
                let d_qs_bytes = down_row_tiles * down_n_blocks * 64;
                let g_sc_bytes = gate_row_tiles * gate_n_blocks * 8;
                let d_sc_bytes = down_row_tiles * down_n_blocks * 8;

                let gate_qs_off = 0usize;
                let up_qs_off = align_up(gate_qs_off + g_qs_bytes, 16);
                let down_qs_off = align_up(up_qs_off + g_qs_bytes, 16);
                let gate_scales_off = align_up(down_qs_off + d_qs_bytes, 16);
                let up_scales_off = align_up(gate_scales_off + g_sc_bytes, 16);
                let down_scales_off = align_up(up_scales_off + g_sc_bytes, 16);
                let expert_slab_stride = align_up(down_scales_off + d_sc_bytes, LOOPY_PACK_TENSOR_ALIGN);

                cur_off = align_up(cur_off, LOOPY_PACK_TENSOR_ALIGN);
                let base_offset = cur_off;

                let gu_fused_off = src
                    .gate_up_fused
                    .as_ref()
                    .map(|n| gguf.require_tensor(n).map(|i| i.byte_offset as usize))
                    .transpose()?;
                let g_split_off = src
                    .gate_split
                    .as_ref()
                    .map(|n| gguf.require_tensor(n).map(|i| i.byte_offset as usize))
                    .transpose()?;
                let u_split_off = src
                    .up_split
                    .as_ref()
                    .map(|n| gguf.require_tensor(n).map(|i| i.byte_offset as usize))
                    .transpose()?;
                let down_off = down_info.byte_offset as usize;

                for expert in 0..n_experts {
                    let s = base_offset + expert * expert_slab_stride;
                    jobs.push(PlannedJob {
                        range_start: s,
                        range_end: s + expert_slab_stride,
                        kind: JobKind::MoeExpert {
                            gate_up_fused_offset: gu_fused_off,
                            gate_split_offset: g_split_off,
                            up_split_offset: u_split_off,
                            down_offset: down_off,
                            expert,
                            hidden_size,
                            moe_ff,
                            gate_qs_off,
                            up_qs_off,
                            down_qs_off,
                            gate_scales_off,
                            up_scales_off,
                            down_scales_off,
                            gate_row_tiles,
                            gate_n_blocks,
                            down_row_tiles,
                            down_n_blocks,
                        },
                    });
                }

                entries.push(PackedEntry {
                    name: format!("blk.{layer_idx}.moe_packed"),
                    layout: PackedLayout::LoopyMoeQ4_0 {
                        layer_idx,
                        n_experts,
                        hidden_size,
                        moe_ff,
                        base_offset,
                        expert_slab_stride,
                        gate_qs_off,
                        up_qs_off,
                        down_qs_off,
                        gate_scales_off,
                        up_scales_off,
                        down_scales_off,
                        gate_row_tiles,
                        gate_n_blocks,
                        down_row_tiles,
                        down_n_blocks,
                    },
                });
                cur_off = base_offset + n_experts * expert_slab_stride;
            }
            continue;
        }

        cur_off = align_up(cur_off, LOOPY_PACK_TENSOR_ALIGN);

        // Router F32 -> F16
        if t.name.ends_with(".ffn_gate_inp.weight")
            && t.ggml_type == GgmlType::F32
            && t.ndims == 2
        {
            let n_cols = t.dims[0] as usize;
            let n_rows = t.dims[1] as usize;
            let n_elems = n_rows * n_cols;
            let byte_size = n_elems * 2;
            let offset = cur_off;
            jobs.push(PlannedJob {
                range_start: offset,
                range_end: offset + byte_size,
                kind: JobKind::RouterF16 {
                    src_offset: t.byte_offset as usize,
                    n_elems,
                },
            });
            entries.push(PackedEntry {
                name: t.name.clone(),
                layout: PackedLayout::RouterF16 {
                    n_rows,
                    n_cols,
                    offset,
                    byte_size,
                },
            });
            cur_off = offset + byte_size;
            continue;
        }

        // On-the-fly requantization (e.g. compact DFlash-2 drafter weights into IQ1_S / IQ2_XXS
        // Q4qIlv4Pair or Q3_K Raw) without creating an intermediate GGUF.
        if let Some(&dst_type) = requant.get(t.name.as_str()) {
            let is_2d = t.ndims == 2 || ((2..=4).contains(&t.ndims) && t.dims[2] == 1 && t.dims[3] == 1);
            if is_2d && dst_type != t.ggml_type {
                let n_cols = t.dims[0] as usize;
                let n_rows = t.dims[1] as usize;
                if q4q_ilv4_words(dst_type).is_some()
                    && q4q_ilv4_eligible(&t.name, t.ndims, &t.dims)
                    && (n_cols / 256).is_multiple_of(2)
                {
                    let n_blocks = n_cols / 256;
                    let n_groups = n_rows / 4;
                    let block_bytes = q4q_ilv4_block_bytes(dst_type);
                    let group_bytes = 4 * n_blocks * block_bytes;
                    let offset = cur_off;
                    let byte_size = n_groups * group_bytes;
                    let chunk_groups = 64usize;
                    let mut gs = 0usize;
                    while gs < n_groups {
                        let gc = (n_groups - gs).min(chunk_groups);
                        jobs.push(PlannedJob {
                            range_start: offset + gs * group_bytes,
                            range_end: offset + (gs + gc) * group_bytes,
                            kind: JobKind::RequantQ4qIlv4PairChunk {
                                src_offset: t.byte_offset as usize,
                                src_type: t.ggml_type,
                                dst_type,
                                n_cols,
                                group_start: gs,
                                group_count: gc,
                            },
                        });
                        gs += gc;
                    }
                    entries.push(PackedEntry {
                        name: t.name.clone(),
                        layout: PackedLayout::Q4qIlv4Pair {
                            ggml_type: dst_type,
                            n_rows,
                            n_cols,
                            offset,
                            byte_size,
                        },
                    });
                    cur_off = offset + byte_size;
                    continue;
                } else if n_cols.is_multiple_of(dst_type.block_size()) {
                    let dst_row_bytes = dst_type.row_byte_size(n_cols as u64)?;
                    let offset = cur_off;
                    let byte_size = n_rows * dst_row_bytes;
                    let chunk_rows = 256usize;
                    let mut rs = 0usize;
                    while rs < n_rows {
                        let rc = (n_rows - rs).min(chunk_rows);
                        jobs.push(PlannedJob {
                            range_start: offset + rs * dst_row_bytes,
                            range_end: offset + (rs + rc) * dst_row_bytes,
                            kind: JobKind::RequantRawChunk {
                                src_offset: t.byte_offset as usize,
                                src_type: t.ggml_type,
                                dst_type,
                                n_cols,
                                row_start: rs,
                                row_count: rc,
                            },
                        });
                        rs += rc;
                    }
                    entries.push(PackedEntry {
                        name: t.name.clone(),
                        layout: PackedLayout::Raw {
                            ggml_type: dst_type,
                            dims: t.dims,
                            ndims: t.ndims,
                            offset,
                            byte_size,
                        },
                    });
                    cur_off = offset + byte_size;
                    continue;
                }
            }
        }

        // Dense IQ1_S / IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S layer matrices ->
        // Q4qIlv4Pair (0% padding, 16B aligned) when n_cols % 512 == 0, else Q4qIlv4.
        if let Some(words) = q4q_ilv4_words(t.ggml_type).filter(|_| q4q_ilv4_eligible(&t.name, t.ndims, &t.dims)) {
            let n_cols = t.dims[0] as usize;
            let n_rows = t.dims[1] as usize;
            let n_blocks = n_cols / 256;
            let n_groups = n_rows / 4;
            let block_bytes = q4q_ilv4_block_bytes(t.ggml_type);
            let force_legacy_ilv4 = std::env::var("LOOPY_PACK_ILV4_LEGACY")
                .is_ok_and(|v| matches!(v.trim(), "1" | "true" | "TRUE"));
            let use_pair = !force_legacy_ilv4 && n_blocks.is_multiple_of(2);
            let group_bytes = if use_pair {
                4 * n_blocks * block_bytes
            } else {
                n_blocks * words * 16
            };
            let offset = cur_off;
            let byte_size = n_groups * group_bytes;
            let chunk_groups = 1024usize;
            let mut gs = 0usize;
            while gs < n_groups {
                let gc = (n_groups - gs).min(chunk_groups);
                jobs.push(PlannedJob {
                    range_start: offset + gs * group_bytes,
                    range_end: offset + (gs + gc) * group_bytes,
                    kind: if use_pair {
                        JobKind::Q4qIlv4PairChunk {
                            src_offset: t.byte_offset as usize,
                            block_bytes,
                            n_blocks,
                            group_start: gs,
                            group_count: gc,
                        }
                    } else {
                        JobKind::Q4qIlv4Chunk {
                            src_offset: t.byte_offset as usize,
                            block_bytes,
                            n_blocks,
                            words,
                            group_start: gs,
                            group_count: gc,
                        }
                    },
                });
                gs += gc;
            }
            entries.push(PackedEntry {
                name: t.name.clone(),
                layout: if use_pair {
                    PackedLayout::Q4qIlv4Pair {
                        ggml_type: t.ggml_type,
                        n_rows,
                        n_cols,
                        offset,
                        byte_size,
                    }
                } else {
                    PackedLayout::Q4qIlv4 {
                        ggml_type: t.ggml_type,
                        n_rows,
                        n_cols,
                        words,
                        offset,
                        byte_size,
                    }
                },
            });
            cur_off = offset + byte_size;
            continue;
        }

        // Q6_K -> LoopyQ6_K (4-row split planes)
        if t.ggml_type == GgmlType::Q6_K && t.ndims == 2 {
            let n_cols = t.dims[0] as usize;
            let n_rows = t.dims[1] as usize;
            let row_tiles = n_rows.div_ceil(4);
            let n_blocks = n_cols / 256;

            let ql_offset = cur_off;
            let ql_bytes = row_tiles * n_blocks * 4 * 128;
            let qh_offset = align_up(ql_offset + ql_bytes, LOOPY_PACK_TENSOR_ALIGN);
            let qh_bytes = row_tiles * n_blocks * 4 * 64;
            let scales_offset = align_up(qh_offset + qh_bytes, LOOPY_PACK_TENSOR_ALIGN);
            let scales_bytes = row_tiles * n_blocks * 4 * 16;
            let d_offset = align_up(scales_offset + scales_bytes, LOOPY_PACK_TENSOR_ALIGN);
            let d_bytes = row_tiles * n_blocks * 8;

            let chunk_tiles = 2048usize;
            for (plane, plane_off, tile_stride) in [
                (Q6kPlane::Ql, ql_offset, n_blocks * 4 * 128),
                (Q6kPlane::Qh, qh_offset, n_blocks * 4 * 64),
                (Q6kPlane::Scales, scales_offset, n_blocks * 4 * 16),
                (Q6kPlane::D, d_offset, n_blocks * 8),
            ] {
                let mut ts = 0usize;
                while ts < row_tiles {
                    let tc = (row_tiles - ts).min(chunk_tiles);
                    let rs = plane_off + ts * tile_stride;
                    let re = rs + tc * tile_stride;
                    jobs.push(PlannedJob {
                        range_start: rs,
                        range_end: re,
                        kind: JobKind::Q6kPlaneChunk {
                            src_offset: t.byte_offset as usize,
                            n_rows,
                            n_blocks,
                            tile_start: ts,
                            tile_count: tc,
                            plane,
                        },
                    });
                    ts += tc;
                }
            }

            entries.push(PackedEntry {
                name: t.name.clone(),
                layout: PackedLayout::LoopyQ6_K {
                    n_rows,
                    n_cols,
                    row_tiles,
                    n_blocks,
                    ql_offset,
                    ql_bytes,
                    qh_offset,
                    qh_bytes,
                    scales_offset,
                    scales_bytes,
                    d_offset,
                    d_bytes,
                },
            });
            cur_off = d_offset + d_bytes;
            continue;
        }

        // Dense/LM 2D Q4_0 -> LoopyQ4_0
        if t.ggml_type == GgmlType::Q4_0 && t.ndims == 2 {
            let n_cols = t.dims[0] as usize;
            let n_rows = t.dims[1] as usize;
            let row_tiles = n_rows.div_ceil(4);
            let n_blocks = n_cols / 32;

            let qs_offset = cur_off;
            let qs_bytes = row_tiles * n_blocks * 64;
            let scales_offset = align_up(qs_offset + qs_bytes, LOOPY_PACK_TENSOR_ALIGN);
            let scales_bytes = row_tiles * n_blocks * 8;

            let chunk_tiles = 2048usize;
            let mut ts = 0usize;
            while ts < row_tiles {
                let tc = (row_tiles - ts).min(chunk_tiles);
                let qs_start = qs_offset + ts * n_blocks * 64;
                let qs_end = qs_start + tc * n_blocks * 64;
                jobs.push(PlannedJob {
                    range_start: qs_start,
                    range_end: qs_end,
                    kind: JobKind::Q4_0Range {
                        src_offset: t.byte_offset as usize,
                        n_rows,
                        n_blocks,
                        tile_start: ts,
                        tile_count: tc,
                        qs_rel: 0,
                        scales_rel: usize::MAX, // qs only
                    },
                });
                let sc_start = scales_offset + ts * n_blocks * 8;
                let sc_end = sc_start + tc * n_blocks * 8;
                jobs.push(PlannedJob {
                    range_start: sc_start,
                    range_end: sc_end,
                    kind: JobKind::Q4_0Range {
                        src_offset: t.byte_offset as usize,
                        n_rows,
                        n_blocks,
                        tile_start: ts,
                        tile_count: tc,
                        qs_rel: usize::MAX, // scales only
                        scales_rel: 0,
                    },
                });
                ts += tc;
            }

            entries.push(PackedEntry {
                name: t.name.clone(),
                layout: PackedLayout::LoopyQ4_0 {
                    n_rows,
                    n_cols,
                    row_tiles,
                    n_blocks,
                    qs_offset,
                    qs_bytes,
                    scales_offset,
                    scales_bytes,
                },
            });
            cur_off = scales_offset + scales_bytes;
            continue;
        }

        // Everything else stored verbatim 64-byte aligned
        let offset = cur_off;
        jobs.push(PlannedJob {
            range_start: offset,
            range_end: offset + t.byte_size,
            kind: JobKind::CopyRaw {
                src_offset: t.byte_offset as usize,
                byte_size: t.byte_size,
            },
        });
        entries.push(PackedEntry {
            name: t.name.clone(),
            layout: PackedLayout::Raw {
                ggml_type: t.ggml_type,
                dims: t.dims,
                ndims: t.ndims,
                offset,
                byte_size: t.byte_size,
            },
        });
        cur_off = offset + t.byte_size;
    }

    let data_len = align_up(cur_off, LOOPY_PACK_PAGE_ALIGN);
    let source_fingerprint = LoopyPack::fingerprint_gguf(gguf);
    let n_entries = entries.len();
    let manifest = PackManifest {
        version: LOOPY_PACK_VERSION,
        source_file_len: gguf.file_len(),
        source_fingerprint: LoopyPack::fingerprint_hex(&source_fingerprint),
        entries,
    };
    let manifest_bytes = serde_json::to_vec(&manifest)
        .map_err(|e| GgufError::BufferSizeMismatch(format!("failed to serialize lpack manifest: {e}")))?;
    let data_offset = align_up(HEADER_FIXED_BYTES + manifest_bytes.len(), LOOPY_PACK_PAGE_ALIGN);

    jobs.sort_by_key(|j| j.range_start);

    Ok(PackPlan {
        source_file_len: gguf.file_len(),
        source_fingerprint,
        n_entries,
        manifest_bytes,
        data_offset,
        data_len,
        jobs,
    })
}

fn write_header_and_manifest(header_area: &mut [u8], plan: &PackPlan) -> Result<()> {
    header_area.fill(0);
    header_area[0..4].copy_from_slice(&LOOPY_PACK_MAGIC);
    header_area[4..8].copy_from_slice(&LOOPY_PACK_VERSION.to_le_bytes());
    header_area[8..12].copy_from_slice(&(LOOPY_PACK_PAGE_ALIGN as u32).to_le_bytes());
    header_area[12..16].copy_from_slice(&(plan.n_entries as u32).to_le_bytes());
    header_area[16..32].copy_from_slice(&plan.source_fingerprint);
    header_area[32..40].copy_from_slice(&(plan.manifest_bytes.len() as u64).to_le_bytes());
    header_area[40..48].copy_from_slice(&(plan.data_offset as u64).to_le_bytes());
    header_area[48..56].copy_from_slice(&(plan.data_len as u64).to_le_bytes());
    header_area[56..64].copy_from_slice(&(plan.source_file_len as u64).to_le_bytes());
    header_area[HEADER_FIXED_BYTES..HEADER_FIXED_BYTES + plan.manifest_bytes.len()]
        .copy_from_slice(&plan.manifest_bytes);
    Ok(())
}

fn execute_pack_jobs(gguf: &GgufFile, plan: &PackPlan, data_out: &mut [u8]) {
    let gguf_data = gguf.gguf_data_slice();

    // Split `data_out` into disjoint mutable slices matching the sorted job ranges.
    let mut work: Vec<(&JobKind, &mut [u8])> = Vec::with_capacity(plan.jobs.len());
    let mut tail = data_out;
    let mut cursor = 0usize;
    for job in &plan.jobs {
        if job.range_start > cursor {
            let (pad, rest) = tail.split_at_mut(job.range_start - cursor);
            pad.fill(0);
            tail = rest;
        }
        let len = job.range_end - job.range_start;
        let (slice, rest) = tail.split_at_mut(len);
        tail = rest;
        cursor = job.range_end;
        work.push((&job.kind, slice));
    }
    if !tail.is_empty() {
        tail.fill(0);
    }

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 16);

    if work.len() <= 4 || n_threads == 1 {
        for (kind, dst) in work {
            run_job(gguf_data, kind, dst);
        }
        return;
    }

    let queue = Mutex::new(work);
    std::thread::scope(|s| {
        for _ in 0..n_threads {
            s.spawn(|| loop {
                let item = {
                    let mut guard = queue.lock().expect("pack job queue poisoned");
                    guard.pop()
                };
                let Some((kind, dst)) = item else {
                    break;
                };
                run_job(gguf_data, kind, dst);
            });
        }
    });
}

fn run_job(gguf_data: &[u8], kind: &JobKind, dst: &mut [u8]) {
    match *kind {
        JobKind::CopyRaw {
            src_offset,
            byte_size,
        } => {
            dst.copy_from_slice(&gguf_data[src_offset..src_offset + byte_size]);
        }
        JobKind::RouterF16 {
            src_offset,
            n_elems,
        } => {
            let src = &gguf_data[src_offset..src_offset + n_elems * 4];
            for i in 0..n_elems {
                let f = f32::from_le_bytes([
                    src[i * 4],
                    src[i * 4 + 1],
                    src[i * 4 + 2],
                    src[i * 4 + 3],
                ]);
                let h = f16::from_f32(f).to_le_bytes();
                dst[i * 2] = h[0];
                dst[i * 2 + 1] = h[1];
            }
        }
        JobKind::Q4_0Range {
            src_offset,
            n_rows,
            n_blocks,
            tile_start,
            tile_count,
            qs_rel,
            scales_rel,
        } => {
            let row_bytes = n_blocks * 18;
            let src = &gguf_data[src_offset..src_offset + n_rows * row_bytes];
            if qs_rel == 0 {
                pack_q4_0_qs_range(src, n_rows, n_blocks, tile_start, tile_count, dst);
            } else {
                debug_assert_eq!(scales_rel, 0);
                pack_q4_0_scales_range(src, n_rows, n_blocks, tile_start, tile_count, dst);
            }
        }
        JobKind::Q4qIlv4Chunk {
            src_offset,
            block_bytes,
            n_blocks,
            words,
            group_start,
            group_count,
        } => {
            let row_bytes = n_blocks * block_bytes;
            let src = &gguf_data[src_offset + group_start * 4 * row_bytes..src_offset + (group_start + group_count) * 4 * row_bytes];
            pack_q4q_ilv4_groups(src, block_bytes, n_blocks, words, group_count, dst);
        }
        JobKind::Q4qIlv4PairChunk {
            src_offset,
            block_bytes,
            n_blocks,
            group_start,
            group_count,
        } => {
            let row_bytes = n_blocks * block_bytes;
            let src = &gguf_data[src_offset + group_start * 4 * row_bytes..src_offset + (group_start + group_count) * 4 * row_bytes];
            pack_q4q_ilv4_pair_groups(src, block_bytes, n_blocks, group_count, dst);
        }
        JobKind::RequantQ4qIlv4PairChunk {
            src_offset,
            src_type,
            dst_type,
            n_cols,
            group_start,
            group_count,
        } => {
            let src_row_bytes = src_type.row_byte_size(n_cols as u64).expect("valid src row size");
            let dst_block_bytes = q4q_ilv4_block_bytes(dst_type);
            let n_blocks = n_cols / 256;
            let dst_row_bytes = n_blocks * dst_block_bytes;
            let mut f32_row = vec![0.0f32; n_cols];
            let mut raw_group = vec![0u8; 4 * dst_row_bytes];
            let dst_group_bytes = 4 * dst_row_bytes;
            for g in 0..group_count {
                for r in 0..4 {
                    let row_idx = (group_start + g) * 4 + r;
                    let s0 = src_offset + row_idx * src_row_bytes;
                    dequantize_row(src_type, &gguf_data[s0..s0 + src_row_bytes], &mut f32_row)
                        .expect("valid source row dequant");
                    let q = quantize_row(dst_type, &f32_row).expect("valid target row quant");
                    raw_group[r * dst_row_bytes..(r + 1) * dst_row_bytes].copy_from_slice(&q);
                }
                pack_q4q_ilv4_pair_groups(
                    &raw_group,
                    dst_block_bytes,
                    n_blocks,
                    1,
                    &mut dst[g * dst_group_bytes..(g + 1) * dst_group_bytes],
                );
            }
        }
        JobKind::RequantRawChunk {
            src_offset,
            src_type,
            dst_type,
            n_cols,
            row_start,
            row_count,
        } => {
            let src_row_bytes = src_type.row_byte_size(n_cols as u64).expect("valid src row size");
            let dst_row_bytes = dst_type.row_byte_size(n_cols as u64).expect("valid dst row size");
            let mut f32_row = vec![0.0f32; n_cols];
            for r in 0..row_count {
                let row_idx = row_start + r;
                let s0 = src_offset + row_idx * src_row_bytes;
                dequantize_row(src_type, &gguf_data[s0..s0 + src_row_bytes], &mut f32_row)
                    .expect("valid source row dequant");
                let q = quantize_row(dst_type, &f32_row).expect("valid target row quant");
                dst[r * dst_row_bytes..(r + 1) * dst_row_bytes].copy_from_slice(&q);
            }
        }
        JobKind::Q6kPlaneChunk {
            src_offset,
            n_rows,
            n_blocks,
            tile_start,
            tile_count,
            plane,
        } => {
            let row_bytes = n_blocks * 210;
            let src = &gguf_data[src_offset..src_offset + n_rows * row_bytes];
            pack_q6_k_plane_chunk(src, n_rows, n_blocks, tile_start, tile_count, plane, dst);
        }
        JobKind::MoeExpert {
            gate_up_fused_offset,
            gate_split_offset,
            up_split_offset,
            down_offset,
            expert,
            hidden_size,
            moe_ff,
            gate_qs_off,
            up_qs_off,
            down_qs_off,
            gate_scales_off,
            up_scales_off,
            down_scales_off,
            gate_row_tiles,
            gate_n_blocks,
            down_row_tiles,
            down_n_blocks,
        } => {
            dst.fill(0);
            let g_row_bytes = gate_n_blocks * 18;
            let g_mat_bytes = moe_ff * g_row_bytes;

            let (gate_src, up_src) = if let Some(gu_off) = gate_up_fused_offset {
                let gu_stride = 2 * g_mat_bytes;
                let base = gu_off + expert * gu_stride;
                (
                    &gguf_data[base..base + g_mat_bytes],
                    &gguf_data[base + g_mat_bytes..base + gu_stride],
                )
            } else {
                let g_off = gate_split_offset.expect("gate_split_offset") + expert * g_mat_bytes;
                let u_off = up_split_offset.expect("up_split_offset") + expert * g_mat_bytes;
                (
                    &gguf_data[g_off..g_off + g_mat_bytes],
                    &gguf_data[u_off..u_off + g_mat_bytes],
                )
            };

            let d_row_bytes = down_n_blocks * 18;
            let d_mat_bytes = hidden_size * d_row_bytes;
            let d_base = down_offset + expert * d_mat_bytes;
            let down_src = &gguf_data[d_base..d_base + d_mat_bytes];

            let g_qs_bytes = gate_row_tiles * gate_n_blocks * 64;
            let g_sc_bytes = gate_row_tiles * gate_n_blocks * 8;
            let d_qs_bytes = down_row_tiles * down_n_blocks * 64;
            let d_sc_bytes = down_row_tiles * down_n_blocks * 8;

            pack_q4_0_qs_range(
                gate_src,
                moe_ff,
                gate_n_blocks,
                0,
                gate_row_tiles,
                &mut dst[gate_qs_off..gate_qs_off + g_qs_bytes],
            );
            pack_q4_0_qs_range(
                up_src,
                moe_ff,
                gate_n_blocks,
                0,
                gate_row_tiles,
                &mut dst[up_qs_off..up_qs_off + g_qs_bytes],
            );
            pack_q4_0_qs_range(
                down_src,
                hidden_size,
                down_n_blocks,
                0,
                down_row_tiles,
                &mut dst[down_qs_off..down_qs_off + d_qs_bytes],
            );

            pack_q4_0_scales_range(
                gate_src,
                moe_ff,
                gate_n_blocks,
                0,
                gate_row_tiles,
                &mut dst[gate_scales_off..gate_scales_off + g_sc_bytes],
            );
            pack_q4_0_scales_range(
                up_src,
                moe_ff,
                gate_n_blocks,
                0,
                gate_row_tiles,
                &mut dst[up_scales_off..up_scales_off + g_sc_bytes],
            );
            pack_q4_0_scales_range(
                down_src,
                hidden_size,
                down_n_blocks,
                0,
                down_row_tiles,
                &mut dst[down_scales_off..down_scales_off + d_sc_bytes],
            );
        }
        JobKind::Qwen4HcDownStream {
            src_offset,
            ggml_type,
            n_rows,
            n_cols,
            n_streams,
            stream_stride,
        } => {
            dst.fill(0);
            let row_bytes = (n_cols / ggml_type.block_size()) * ggml_type.type_size();
            let src = &gguf_data[src_offset..src_offset + n_rows * row_bytes];
            pack_qwen4_hc_down_stream(ggml_type, src, n_rows, n_cols, n_streams, stream_stride, dst);
        }
        JobKind::Qwen4HcUpColMajor {
            src_offset,
            ggml_type,
            n_rows,
            n_cols,
            n_streams,
        } => {
            let row_bytes = (n_cols / ggml_type.block_size()) * ggml_type.type_size();
            let src = &gguf_data[src_offset..src_offset + n_rows * row_bytes];
            pack_qwen4_hc_up_col_major(ggml_type, src, n_rows, n_cols, n_streams, dst);
        }
        JobKind::Qwen4MoeGuChunk {
            gate_up_fused_offset,
            gate_split_offset,
            up_split_offset,
            ggml_type,
            expert_start,
            expert_count,
            hidden_size,
            moe_ff,
            d_plane_stride,
            expert_stride,
        } => {
            let n_blocks = hidden_size / 256;
            let row_bytes = n_blocks * ggml_type.type_size();
            let mat_bytes = moe_ff * row_bytes;
            for rel in 0..expert_count {
                let expert = expert_start + rel;
                let (gate_src, up_src) = if let Some(gu_off) = gate_up_fused_offset {
                    let base = gu_off + expert * (2 * mat_bytes);
                    (&gguf_data[base..base + mat_bytes], &gguf_data[base + mat_bytes..base + 2 * mat_bytes])
                } else {
                    let g_off = gate_split_offset.expect("gate_split_offset") + expert * mat_bytes;
                    let u_off = up_split_offset.expect("up_split_offset") + expert * mat_bytes;
                    (&gguf_data[g_off..g_off + mat_bytes], &gguf_data[u_off..u_off + mat_bytes])
                };
                let slab = &mut dst[rel * expert_stride..(rel + 1) * expert_stride];
                pack_qwen4_moe_gate_up_expert(
                    ggml_type,
                    gate_src,
                    up_src,
                    moe_ff,
                    hidden_size,
                    d_plane_stride,
                    slab,
                );
            }
        }
        JobKind::Qwen4MoeDownChunk {
            down_offset,
            ggml_type,
            expert_start,
            expert_count,
            hidden_size,
            moe_ff,
            d_plane_stride,
            expert_stride,
        } => {
            let n_blocks = moe_ff / 256;
            let row_bytes = n_blocks * ggml_type.type_size();
            let mat_bytes = hidden_size * row_bytes;
            for rel in 0..expert_count {
                let expert = expert_start + rel;
                let base = down_offset + expert * mat_bytes;
                let down_src = &gguf_data[base..base + mat_bytes];
                let slab = &mut dst[rel * expert_stride..(rel + 1) * expert_stride];
                pack_qwen4_moe_down_expert(
                    ggml_type,
                    down_src,
                    hidden_size,
                    moe_ff,
                    d_plane_stride,
                    slab,
                );
            }
        }
        JobKind::Inkling2Bf16Mat {
            src_offset,
            n_rows,
            n_cols,
            transposed,
        } => {
            let src = &gguf_data[src_offset..src_offset + n_rows * n_cols * 4];
            pack_inkling2_bf16_mat(src, n_rows, n_cols, transposed, dst);
        }
        JobKind::Inkling2MoeGuChunk {
            gate_up_fused_offset,
            ggml_type,
            expert_start,
            expert_count,
            hidden_size,
            moe_ff,
            d_plane_stride,
            expert_stride,
        } => {
            let n_blocks = hidden_size / 256;
            let row_bytes = n_blocks * ggml_type.type_size();
            let mat_bytes = moe_ff * row_bytes;
            for rel in 0..expert_count {
                let expert = expert_start + rel;
                let base = gate_up_fused_offset + expert * (2 * mat_bytes);
                let gate_src = &gguf_data[base..base + mat_bytes];
                let up_src = &gguf_data[base + mat_bytes..base + 2 * mat_bytes];
                let slab = &mut dst[rel * expert_stride..(rel + 1) * expert_stride];
                pack_inkling2_moe_gate_up_expert(
                    ggml_type,
                    gate_src,
                    up_src,
                    moe_ff,
                    hidden_size,
                    d_plane_stride,
                    slab,
                );
            }
        }
        JobKind::Inkling2MoeDownNvfp4Chunk {
            down_offset,
            expert_start,
            expert_count,
            hidden_size,
            moe_ff,
            d_plane_stride,
            expert_stride,
        } => {
            let mat_bytes = hidden_size * (moe_ff / 64) * 36;
            for rel in 0..expert_count {
                let expert = expert_start + rel;
                let base = down_offset + expert * mat_bytes;
                let slab = &mut dst[rel * expert_stride..(rel + 1) * expert_stride];
                pack_inkling2_moe_down_nvfp4_expert(
                    &gguf_data[base..base + mat_bytes],
                    hidden_size,
                    moe_ff,
                    d_plane_stride,
                    slab,
                );
            }
        }
        JobKind::Inkling2MoeDownIq4NlChunk {
            down_offset,
            expert_start,
            expert_count,
            hidden_size,
            moe_ff,
            d_plane_stride,
            expert_stride,
        } => {
            let mat_bytes = hidden_size * (moe_ff / 32) * 18;
            for rel in 0..expert_count {
                let expert = expert_start + rel;
                let base = down_offset + expert * mat_bytes;
                let slab = &mut dst[rel * expert_stride..(rel + 1) * expert_stride];
                pack_inkling2_moe_down_iq4nl_expert(
                    &gguf_data[base..base + mat_bytes],
                    hidden_size,
                    moe_ff,
                    d_plane_stride,
                    slab,
                );
            }
        }
    }
}

/// 32-bit words per row and 256-column block of `PackedLayout::Q4qIlv4` (1 + GGUF block bytes
/// after d / 4), for the types the Qwen4 quant kernels read through `FC_ILV`.
pub const fn q4q_ilv4_words(ggml_type: GgmlType) -> Option<usize> {
    match ggml_type {
        GgmlType::IQ1_S => Some(13),
        GgmlType::IQ2_XXS => Some(17),
        GgmlType::IQ2_XS => Some(19),
        GgmlType::IQ2_S => Some(21),
        GgmlType::IQ3_XXS => Some(25),
        GgmlType::IQ3_S => Some(28),
        _ => None,
    }
}

const fn q4q_ilv4_block_bytes(ggml_type: GgmlType) -> usize {
    match ggml_type {
        GgmlType::IQ1_S => 50,
        GgmlType::IQ2_XXS => 66,
        GgmlType::IQ2_XS => 74,
        GgmlType::IQ2_S => 82,
        GgmlType::IQ3_XXS => 98,
        GgmlType::IQ3_S => 110,
        _ => 0,
    }
}

/// Dense layer matrices (attention, MLP, and standalone output head), with
/// whole 4-row groups and 256-column blocks.
fn q4q_ilv4_eligible(name: &str, ndims: u32, dims: &[u64; 4]) -> bool {
    const SUFFIXES: [&str; 10] = [
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_gate.weight",
        "attn_output.weight",
        "ffn_gate.weight",
        "ffn_up.weight",
        "ffn_down.weight",
        "attn_conv_proj.weight",
        "ffn_conv_proj.weight",
    ];
    let is_2d = ndims == 2 || ((2..=4).contains(&ndims) && dims[2] == 1 && dims[3] == 1);
    is_2d
        && dims[0].is_multiple_of(256)
        && dims[1].is_multiple_of(4)
        && (name == "output.weight"
            || name == "fc.weight"
            || parse_blk_layer_suffix(name).is_some_and(|(_, suffix)| SUFFIXES.contains(&suffix)))
}

/// Packs `group_count` 4-row groups of GGUF rows (`src`, `n_blocks` blocks of `block_bytes` each
/// per row) into `PackedLayout::Q4qIlv4` order.
pub fn pack_q4q_ilv4_groups(src: &[u8], block_bytes: usize, n_blocks: usize, words: usize, group_count: usize, dst: &mut [u8]) {
    let row_bytes = n_blocks * block_bytes;
    debug_assert_eq!(words, 1 + (block_bytes - 2) / 4);
    debug_assert!(dst.len() >= group_count * n_blocks * words * 16);
    for g in 0..group_count {
        for b in 0..n_blocks {
            let gb = (g * n_blocks + b) * words * 16;
            for r in 0..4 {
                let blk = &src[(g * 4 + r) * row_bytes + b * block_bytes..][..block_bytes];
                let o = gb + 4 * r;
                dst[o..o + 2].copy_from_slice(&blk[0..2]);
                dst[o + 2..o + 4].fill(0);
                for w in 1..words {
                    let o = gb + w * 16 + 4 * r;
                    dst[o..o + 4].copy_from_slice(&blk[2 + 4 * (w - 1)..6 + 4 * (w - 1)]);
                }
            }
        }
    }
}

/// Inverse of `pack_q4q_ilv4_groups`: the GGUF bytes of row `row` of a `Q4qIlv4` matrix.
pub fn unpack_q4q_ilv4_row(packed: &[u8], block_bytes: usize, n_blocks: usize, words: usize, row: usize, dst: &mut [u8]) {
    let (g, r) = (row / 4, row % 4);
    for b in 0..n_blocks {
        let gb = (g * n_blocks + b) * words * 16;
        let blk = &mut dst[b * block_bytes..][..block_bytes];
        blk[0..2].copy_from_slice(&packed[gb + 4 * r..gb + 4 * r + 2]);
        for w in 1..words {
            let o = gb + w * 16 + 4 * r;
            blk[2 + 4 * (w - 1)..6 + 4 * (w - 1)].copy_from_slice(&packed[o..o + 4]);
        }
    }
}

/// Packs `group_count` 4-row groups of raw GGUF rows (`src`, even `n_blocks` blocks of
/// `block_bytes` each per row) into the zero-padding 16B-aligned `PackedLayout::Q4qIlv4Pair` layout.
pub fn pack_q4q_ilv4_pair_groups(
    src: &[u8],
    block_bytes: usize,
    n_blocks: usize,
    group_count: usize,
    dst: &mut [u8],
) {
    assert!(n_blocks.is_multiple_of(2), "Q4qIlv4Pair requires even n_blocks, got {n_blocks}");
    assert!(block_bytes >= 6 && (block_bytes - 2).is_multiple_of(4));
    let w_body = (block_bytes - 2) / 4;
    let pair_bytes = 8 * block_bytes;
    let n_pairs = n_blocks / 2;
    let row_bytes = n_blocks * block_bytes;
    debug_assert!(dst.len() >= group_count * n_pairs * pair_bytes);
    for g in 0..group_count {
        for p in 0..n_pairs {
            let pb = (g * n_pairs + p) * pair_bytes;
            for r in 0..4 {
                let b0 = &src[(g * 4 + r) * row_bytes + (2 * p) * block_bytes..][..block_bytes];
                let b1 = &src[(g * 4 + r) * row_bytes + (2 * p + 1) * block_bytes..][..block_bytes];
                let ho = pb + 4 * r;
                dst[ho..ho + 2].copy_from_slice(&b0[0..2]);
                dst[ho + 2..ho + 4].copy_from_slice(&b1[0..2]);
                let body0 = pb + 16;
                let body1 = pb + 16 + w_body * 16;
                for w in 0..w_body {
                    let o0 = body0 + w * 16 + 4 * r;
                    let o1 = body1 + w * 16 + 4 * r;
                    dst[o0..o0 + 4].copy_from_slice(&b0[2 + 4 * w..6 + 4 * w]);
                    dst[o1..o1 + 4].copy_from_slice(&b1[2 + 4 * w..6 + 4 * w]);
                }
            }
        }
    }
}

/// Inverse of `pack_q4q_ilv4_pair_groups`: recovers raw GGUF bytes of `row`.
pub fn unpack_q4q_ilv4_pair_row(
    packed: &[u8],
    block_bytes: usize,
    n_blocks: usize,
    row: usize,
    dst: &mut [u8],
) {
    assert!(n_blocks.is_multiple_of(2));
    let w_body = (block_bytes - 2) / 4;
    let pair_bytes = 8 * block_bytes;
    let n_pairs = n_blocks / 2;
    let (g, r) = (row / 4, row % 4);
    for p in 0..n_pairs {
        let pb = (g * n_pairs + p) * pair_bytes;
        let b0 = &mut dst[(2 * p) * block_bytes..][..block_bytes];
        b0[0..2].copy_from_slice(&packed[pb + 4 * r..pb + 4 * r + 2]);
        let body0 = pb + 16;
        for w in 0..w_body {
            let o0 = body0 + w * 16 + 4 * r;
            b0[2 + 4 * w..6 + 4 * w].copy_from_slice(&packed[o0..o0 + 4]);
        }
        let b1 = &mut dst[(2 * p + 1) * block_bytes..][..block_bytes];
        b1[0..2].copy_from_slice(&packed[pb + 4 * r + 2..pb + 4 * r + 4]);
        let body1 = pb + 16 + w_body * 16;
        for w in 0..w_body {
            let o1 = body1 + w * 16 + 4 * r;
            b1[2 + 4 * w..6 + 4 * w].copy_from_slice(&packed[o1..o1 + 4]);
        }
    }
}

/// Converts `group_count` 4-row groups directly from legacy `Q4qIlv4` layout into zero-padding
/// `Q4qIlv4Pair` layout without unpacking to raw GGUF rows. Bit-identical to unpacking and
/// repacking.
pub fn convert_q4q_ilv4_to_pair_groups(
    src: &[u8],
    block_bytes: usize,
    n_blocks: usize,
    words: usize,
    group_count: usize,
    dst: &mut [u8],
) {
    assert!(n_blocks.is_multiple_of(2), "Q4qIlv4Pair requires even n_blocks, got {n_blocks}");
    assert!(block_bytes >= 6 && (block_bytes - 2).is_multiple_of(4));
    let w_body = (block_bytes - 2) / 4;
    assert_eq!(words, 1 + w_body);
    let blk_stride = words * 16;
    let body_bytes = w_body * 16;
    let pair_bytes = 8 * block_bytes;
    let n_pairs = n_blocks / 2;
    debug_assert!(src.len() >= group_count * n_blocks * blk_stride);
    debug_assert!(dst.len() >= group_count * n_pairs * pair_bytes);
    for g in 0..group_count {
        for p in 0..n_pairs {
            let sb0 = (g * n_blocks + 2 * p) * blk_stride;
            let sb1 = sb0 + blk_stride;
            let pb = (g * n_pairs + p) * pair_bytes;
            for r in 0..4 {
                let ho = pb + 4 * r;
                dst[ho..ho + 2].copy_from_slice(&src[sb0 + 4 * r..sb0 + 4 * r + 2]);
                dst[ho + 2..ho + 4].copy_from_slice(&src[sb1 + 4 * r..sb1 + 4 * r + 2]);
            }
            dst[pb + 16..pb + 16 + body_bytes]
                .copy_from_slice(&src[sb0 + 16..sb0 + 16 + body_bytes]);
            dst[pb + 16 + body_bytes..pb + 16 + 2 * body_bytes]
                .copy_from_slice(&src[sb1 + 16..sb1 + 16 + body_bytes]);
        }
    }
}

fn read_pack_header_and_manifest<R: std::io::Read>(
    reader: &mut R,
) -> Result<(usize, [u8; 16], PackManifest)> {
    let mut hdr = [0u8; HEADER_FIXED_BYTES];
    reader.read_exact(&mut hdr)?;
    if hdr[0..4] != LOOPY_PACK_MAGIC {
        let mut magic = [0u8; 4];
        magic.copy_from_slice(&hdr[0..4]);
        return Err(GgufError::InvalidMagic(magic));
    }
    let version = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
    if version != LOOPY_PACK_VERSION {
        return Err(GgufError::UnsupportedVersion(version));
    }
    let page_align = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
    if page_align == 0 || !page_align.is_power_of_two() {
        return Err(GgufError::InvalidAlignment(page_align));
    }
    let mut source_fingerprint = [0u8; 16];
    source_fingerprint.copy_from_slice(&hdr[16..32]);
    let meta_len = u64::from_le_bytes(hdr[32..40].try_into().unwrap()) as usize;
    let data_offset = u64::from_le_bytes(hdr[40..48].try_into().unwrap()) as usize;
    let meta_end = HEADER_FIXED_BYTES.checked_add(meta_len);
    if !matches!(meta_end, Some(m) if m <= data_offset) {
        return Err(GgufError::UnexpectedEof {
            offset: HEADER_FIXED_BYTES,
            need: meta_len,
        });
    }
    let mut meta_buf = vec![0u8; meta_len];
    reader.read_exact(&mut meta_buf)?;
    let manifest_json = std::str::from_utf8(&meta_buf)?;
    let manifest: PackManifest = serde_json::from_str(manifest_json)
        .map_err(|e| GgufError::BufferSizeMismatch(format!("invalid lpack manifest: {e}")))?;
    Ok((data_offset, source_fingerprint, manifest))
}

fn manifest_ilv4_pair_savings(entries: &[PackedEntry]) -> usize {
    let mut saved = 0usize;
    for e in entries {
        if let PackedLayout::Q4qIlv4 {
            ggml_type,
            n_rows,
            n_cols,
            byte_size,
            ..
        } = e.layout
        {
            let n_blocks = n_cols / 256;
            if n_blocks.is_multiple_of(2) && n_rows.is_multiple_of(4) {
                let block_bytes = q4q_ilv4_block_bytes(ggml_type);
                if block_bytes > 0 {
                    let pair_bytes = n_rows * n_blocks * block_bytes;
                    saved += byte_size.saturating_sub(pair_bytes);
                }
            }
        }
    }
    saved
}

fn relocate_layout(layout: &PackedLayout, new_base: usize) -> PackedLayout {
    match *layout {
        PackedLayout::LoopyQ4_0 {
            n_rows,
            n_cols,
            row_tiles,
            n_blocks,
            qs_offset,
            qs_bytes,
            scales_offset,
            scales_bytes,
        } => PackedLayout::LoopyQ4_0 {
            n_rows,
            n_cols,
            row_tiles,
            n_blocks,
            qs_offset: new_base,
            qs_bytes,
            scales_offset: new_base + (scales_offset - qs_offset),
            scales_bytes,
        },
        PackedLayout::LoopyMoeQ4_0 {
            layer_idx,
            n_experts,
            hidden_size,
            moe_ff,
            base_offset: _,
            expert_slab_stride,
            gate_qs_off,
            up_qs_off,
            down_qs_off,
            gate_scales_off,
            up_scales_off,
            down_scales_off,
            gate_row_tiles,
            gate_n_blocks,
            down_row_tiles,
            down_n_blocks,
        } => PackedLayout::LoopyMoeQ4_0 {
            layer_idx,
            n_experts,
            hidden_size,
            moe_ff,
            base_offset: new_base,
            expert_slab_stride,
            gate_qs_off,
            up_qs_off,
            down_qs_off,
            gate_scales_off,
            up_scales_off,
            down_scales_off,
            gate_row_tiles,
            gate_n_blocks,
            down_row_tiles,
            down_n_blocks,
        },
        PackedLayout::LoopyQ6_K {
            n_rows,
            n_cols,
            row_tiles,
            n_blocks,
            ql_offset,
            ql_bytes,
            qh_offset,
            qh_bytes,
            scales_offset,
            scales_bytes,
            d_offset,
            d_bytes,
        } => PackedLayout::LoopyQ6_K {
            n_rows,
            n_cols,
            row_tiles,
            n_blocks,
            ql_offset: new_base,
            ql_bytes,
            qh_offset: new_base + (qh_offset - ql_offset),
            qh_bytes,
            scales_offset: new_base + (scales_offset - ql_offset),
            scales_bytes,
            d_offset: new_base + (d_offset - ql_offset),
            d_bytes,
        },
        PackedLayout::RouterF16 {
            n_rows,
            n_cols,
            offset: _,
            byte_size,
        } => PackedLayout::RouterF16 {
            n_rows,
            n_cols,
            offset: new_base,
            byte_size,
        },
        PackedLayout::Qwen4HcDownStream {
            ggml_type,
            n_rows,
            n_cols,
            n_streams,
            stream_row_bytes,
            stream_stride,
            offset: _,
            byte_size,
        } => PackedLayout::Qwen4HcDownStream {
            ggml_type,
            n_rows,
            n_cols,
            n_streams,
            stream_row_bytes,
            stream_stride,
            offset: new_base,
            byte_size,
        },
        PackedLayout::Qwen4HcUpColMajor {
            ggml_type,
            n_rows,
            n_cols,
            n_streams,
            d,
            row_bytes,
            offset: _,
            byte_size,
        } => PackedLayout::Qwen4HcUpColMajor {
            ggml_type,
            n_rows,
            n_cols,
            n_streams,
            d,
            row_bytes,
            offset: new_base,
            byte_size,
        },
        PackedLayout::Qwen4MoeGateUpPair {
            layer_idx,
            ggml_type,
            n_experts,
            hidden_size,
            moe_ff,
            n_blocks,
            d_plane_stride,
            body_block_bytes,
            expert_stride,
            base_offset: _,
        } => PackedLayout::Qwen4MoeGateUpPair {
            layer_idx,
            ggml_type,
            n_experts,
            hidden_size,
            moe_ff,
            n_blocks,
            d_plane_stride,
            body_block_bytes,
            expert_stride,
            base_offset: new_base,
        },
        PackedLayout::Qwen4MoeDownPacked {
            layer_idx,
            ggml_type,
            n_experts,
            hidden_size,
            moe_ff,
            n_blocks,
            d_plane_stride,
            body_block_bytes,
            expert_stride,
            base_offset: _,
        } => PackedLayout::Qwen4MoeDownPacked {
            layer_idx,
            ggml_type,
            n_experts,
            hidden_size,
            moe_ff,
            n_blocks,
            d_plane_stride,
            body_block_bytes,
            expert_stride,
            base_offset: new_base,
        },
        PackedLayout::Raw {
            ggml_type,
            dims,
            ndims,
            offset: _,
            byte_size,
        } => PackedLayout::Raw {
            ggml_type,
            dims,
            ndims,
            offset: new_base,
            byte_size,
        },
        PackedLayout::Inkling2Bf16Mat {
            n_rows,
            n_cols,
            transposed,
            offset: _,
            byte_size,
        } => PackedLayout::Inkling2Bf16Mat {
            n_rows,
            n_cols,
            transposed,
            offset: new_base,
            byte_size,
        },
        PackedLayout::Inkling2MoeGateUpPair {
            layer_idx,
            ggml_type,
            n_experts,
            hidden_size,
            moe_ff,
            n_blocks,
            d_plane_stride,
            body_block_bytes,
            expert_stride,
            base_offset: _,
        } => PackedLayout::Inkling2MoeGateUpPair {
            layer_idx,
            ggml_type,
            n_experts,
            hidden_size,
            moe_ff,
            n_blocks,
            d_plane_stride,
            body_block_bytes,
            expert_stride,
            base_offset: new_base,
        },
        PackedLayout::Inkling2MoeDownNvfp4 {
            layer_idx,
            n_experts,
            hidden_size,
            moe_ff,
            n_blocks,
            d_plane_stride,
            expert_stride,
            base_offset: _,
        } => PackedLayout::Inkling2MoeDownNvfp4 {
            layer_idx,
            n_experts,
            hidden_size,
            moe_ff,
            n_blocks,
            d_plane_stride,
            expert_stride,
            base_offset: new_base,
        },
        PackedLayout::Q4qIlv4 {
            ggml_type,
            n_rows,
            n_cols,
            words,
            offset: _,
            byte_size,
        } => PackedLayout::Q4qIlv4 {
            ggml_type,
            n_rows,
            n_cols,
            words,
            offset: new_base,
            byte_size,
        },
        PackedLayout::Q4qIlv4Pair {
            ggml_type,
            n_rows,
            n_cols,
            offset: _,
            byte_size,
        } => PackedLayout::Q4qIlv4Pair {
            ggml_type,
            n_rows,
            n_cols,
            offset: new_base,
            byte_size,
        },
        PackedLayout::Inkling2MoeDownIq4Nl {
            layer_idx,
            n_experts,
            hidden_size,
            moe_ff,
            n_blocks,
            d_plane_stride,
            expert_stride,
            base_offset: _,
        } => PackedLayout::Inkling2MoeDownIq4Nl {
            layer_idx,
            n_experts,
            hidden_size,
            moe_ff,
            n_blocks,
            d_plane_stride,
            expert_stride,
            base_offset: new_base,
        },
        PackedLayout::Exl3 {
            rate,
            n_rows,
            n_cols,
            logical_rows,
            wire_offset,
            wire_bytes,
            su_offset,
            su_bytes,
            sv_offset,
            sv_bytes,
        } => PackedLayout::Exl3 {
            rate,
            n_rows,
            n_cols,
            logical_rows,
            wire_offset: new_base,
            wire_bytes,
            su_offset: new_base + (su_offset - wire_offset),
            su_bytes,
            sv_offset: new_base + (sv_offset - wire_offset),
            sv_bytes,
        },
        PackedLayout::Had128Iq2Xxs {
            n_rows,
            n_cols,
            row_bytes,
            weight_offset,
            weight_bytes,
            su_offset,
            su_bytes,
        } => PackedLayout::Had128Iq2Xxs {
            n_rows,
            n_cols,
            row_bytes,
            weight_offset: new_base,
            weight_bytes,
            su_offset: new_base + (su_offset - weight_offset),
            su_bytes,
        },
    }
}

// ============================================================================
// EXL3 `.lpack` planner & executor
// ============================================================================

struct Exl3PackPlan {
    source_file_len: usize,
    source_fingerprint: [u8; 16],
    n_entries: usize,
    manifest_bytes: Vec<u8>,
    data_offset: usize,
    data_len: usize,
    jobs: Vec<Exl3PlannedJob>,
}

struct Exl3PlannedJob {
    range_start: usize,
    range_end: usize,
    kind: Exl3JobKind,
}

enum Exl3JobKind {
    PackExl3 { matrix_idx: usize },
    PackExl3Embed,
    CopyTensor { tensor_name: String },
}

fn build_exl3_plan(ckpt: &Exl3Checkpoint) -> Result<Exl3PackPlan> {
    let _ = ckpt.try_shards()?;
    let mut entries = Vec::new();
    let mut jobs = Vec::new();
    let mut cur_off = 0usize;

    // 1. Embeddings: HAD128_IQ2_XXS, EXL3 trellis, or raw BF16/F16/F32
    if let Some(emb) = ckpt.embed_had128() {
        cur_off = align_up(cur_off, LOOPY_PACK_TENSOR_ALIGN);
        let weight_offset = cur_off;
        let weight_bytes = emb.vocab_size * emb.row_bytes;
        jobs.push(Exl3PlannedJob {
            range_start: weight_offset,
            range_end: weight_offset + weight_bytes,
            kind: Exl3JobKind::CopyTensor {
                tensor_name: emb.weight_tensor.clone(),
            },
        });
        cur_off = align_up(weight_offset + weight_bytes, LOOPY_PACK_TENSOR_ALIGN);
        let su_offset = cur_off;
        let su_bytes = emb.hidden_size * 2;
        jobs.push(Exl3PlannedJob {
            range_start: su_offset,
            range_end: su_offset + su_bytes,
            kind: Exl3JobKind::CopyTensor {
                tensor_name: emb.su_tensor.clone(),
            },
        });
        cur_off = su_offset + su_bytes;
        entries.push(PackedEntry {
            name: emb.loopy_name.clone(),
            layout: PackedLayout::Had128Iq2Xxs {
                n_rows: emb.vocab_size,
                n_cols: emb.hidden_size,
                row_bytes: emb.row_bytes,
                weight_offset,
                weight_bytes,
                su_offset,
                su_bytes,
            },
        });
    } else if let Some(mat) = ckpt.embed_exl3() {
        cur_off = align_up(cur_off, LOOPY_PACK_TENSOR_ALIGN);
        let wire_offset = cur_off;
        let wire_bytes = mat.rate.wire_bytes(mat.n_rows, mat.n_cols)?;
        jobs.push(Exl3PlannedJob {
            range_start: wire_offset,
            range_end: wire_offset + wire_bytes,
            kind: Exl3JobKind::PackExl3Embed,
        });
        cur_off = align_up(wire_offset + wire_bytes, LOOPY_PACK_TENSOR_ALIGN);
        let su_offset = cur_off;
        let su_bytes = mat.n_cols * 2;
        jobs.push(Exl3PlannedJob {
            range_start: su_offset,
            range_end: su_offset + su_bytes,
            kind: Exl3JobKind::CopyTensor {
                tensor_name: mat.su_tensor.clone(),
            },
        });
        cur_off = align_up(su_offset + su_bytes, LOOPY_PACK_TENSOR_ALIGN);
        let sv_offset = cur_off;
        let sv_bytes = mat.n_rows * 2;
        jobs.push(Exl3PlannedJob {
            range_start: sv_offset,
            range_end: sv_offset + sv_bytes,
            kind: Exl3JobKind::CopyTensor {
                tensor_name: mat.sv_tensor.clone(),
            },
        });
        cur_off = sv_offset + sv_bytes;
        entries.push(PackedEntry {
            name: mat.loopy_name.clone(),
            layout: PackedLayout::Exl3 {
                rate: mat.rate,
                n_rows: mat.n_rows,
                n_cols: mat.n_cols,
                logical_rows: mat.logical_rows,
                wire_offset,
                wire_bytes,
                su_offset,
                su_bytes,
                sv_offset,
                sv_bytes,
            },
        });
    } else if let Some(emb) = ckpt.embed_raw() {
        let byte_size = emb.vocab_size * emb.row_bytes;
        cur_off = align_up(cur_off, LOOPY_PACK_TENSOR_ALIGN);
        let offset = cur_off;
        jobs.push(Exl3PlannedJob {
            range_start: offset,
            range_end: offset + byte_size,
            kind: Exl3JobKind::CopyTensor {
                tensor_name: emb.weight_tensor.clone(),
            },
        });
        cur_off = offset + byte_size;
        entries.push(PackedEntry {
            name: emb.loopy_name.clone(),
            layout: PackedLayout::Raw {
                ggml_type: emb.ggml_type,
                dims: [emb.hidden_size as u64, emb.vocab_size as u64, 1, 1],
                ndims: 2,
                offset,
                byte_size,
            },
        });
    }

    // 2. Norms (verbatim Raw BF16/F16/F32)
    for norm in ckpt.norms() {
        let info = ckpt.shards().tensor_info(&norm.hf_tensor)?;
        let ggml_type = match info.dtype.as_str() {
            "BF16" => GgmlType::BF16,
            "F16" => GgmlType::F16,
            "F32" => GgmlType::F32,
            other => {
                return Err(GgufError::InvalidTensorShape {
                    name: norm.hf_tensor.clone(),
                    reason: format!("unsupported norm dtype {other} for EXL3 lpack"),
                });
            }
        };
        let byte_size = ckpt.shards().tensor_bytes(&norm.hf_tensor)?.len();
        cur_off = align_up(cur_off, LOOPY_PACK_TENSOR_ALIGN);
        let offset = cur_off;
        jobs.push(Exl3PlannedJob {
            range_start: offset,
            range_end: offset + byte_size,
            kind: Exl3JobKind::CopyTensor {
                tensor_name: norm.hf_tensor.clone(),
            },
        });
        cur_off = offset + byte_size;
        entries.push(PackedEntry {
            name: norm.loopy_name.clone(),
            layout: PackedLayout::Raw {
                ggml_type,
                dims: [norm.len as u64, 1, 1, 1],
                ndims: 1,
                offset,
                byte_size,
            },
        });
    }

    // 3. EXL3 matrices (strip-major exact-wire + su + sv, all 64B-aligned)
    for (idx, mat) in ckpt.matrices().iter().enumerate() {
        cur_off = align_up(cur_off, LOOPY_PACK_TENSOR_ALIGN);
        let wire_offset = cur_off;
        let wire_bytes = mat.rate.wire_bytes(mat.n_rows, mat.n_cols)?;
        jobs.push(Exl3PlannedJob {
            range_start: wire_offset,
            range_end: wire_offset + wire_bytes,
            kind: Exl3JobKind::PackExl3 { matrix_idx: idx },
        });
        cur_off = align_up(wire_offset + wire_bytes, LOOPY_PACK_TENSOR_ALIGN);
        let su_offset = cur_off;
        let su_bytes = mat.n_cols * 2;
        jobs.push(Exl3PlannedJob {
            range_start: su_offset,
            range_end: su_offset + su_bytes,
            kind: Exl3JobKind::CopyTensor {
                tensor_name: mat.su_tensor.clone(),
            },
        });
        cur_off = align_up(su_offset + su_bytes, LOOPY_PACK_TENSOR_ALIGN);
        let sv_offset = cur_off;
        let sv_bytes = mat.n_rows * 2;
        jobs.push(Exl3PlannedJob {
            range_start: sv_offset,
            range_end: sv_offset + sv_bytes,
            kind: Exl3JobKind::CopyTensor {
                tensor_name: mat.sv_tensor.clone(),
            },
        });
        cur_off = sv_offset + sv_bytes;
        entries.push(PackedEntry {
            name: mat.loopy_name.clone(),
            layout: PackedLayout::Exl3 {
                rate: mat.rate,
                n_rows: mat.n_rows,
                n_cols: mat.n_cols,
                logical_rows: mat.logical_rows,
                wire_offset,
                wire_bytes,
                su_offset,
                su_bytes,
                sv_offset,
                sv_bytes,
            },
        });
    }

    let source_fingerprint = ckpt.fingerprint();
    let source_file_len = ckpt.shards().total_bytes() as usize;
    let n_entries = entries.len();
    let manifest = PackManifest {
        version: LOOPY_PACK_VERSION,
        source_file_len,
        source_fingerprint: LoopyPack::fingerprint_hex(&source_fingerprint),
        entries,
    };
    let manifest_bytes = serde_json::to_vec(&manifest)
        .map_err(|e| GgufError::BufferSizeMismatch(format!("failed to serialize EXL3 manifest: {e}")))?;
    let data_offset = align_up(HEADER_FIXED_BYTES + manifest_bytes.len(), LOOPY_PACK_PAGE_ALIGN);
    let data_len = align_up(cur_off, LOOPY_PACK_PAGE_ALIGN);

    Ok(Exl3PackPlan {
        source_file_len,
        source_fingerprint,
        n_entries,
        manifest_bytes,
        data_offset,
        data_len,
        jobs,
    })
}

fn write_exl3_header_and_manifest(header_area: &mut [u8], plan: &Exl3PackPlan) -> Result<()> {
    header_area.fill(0);
    header_area[0..4].copy_from_slice(&LOOPY_PACK_MAGIC);
    header_area[4..8].copy_from_slice(&LOOPY_PACK_VERSION.to_le_bytes());
    header_area[8..12].copy_from_slice(&(LOOPY_PACK_PAGE_ALIGN as u32).to_le_bytes());
    header_area[12..16].copy_from_slice(&(plan.n_entries as u32).to_le_bytes());
    header_area[16..32].copy_from_slice(&plan.source_fingerprint);
    header_area[32..40].copy_from_slice(&(plan.manifest_bytes.len() as u64).to_le_bytes());
    header_area[40..48].copy_from_slice(&(plan.data_offset as u64).to_le_bytes());
    header_area[48..56].copy_from_slice(&(plan.data_len as u64).to_le_bytes());
    header_area[56..64].copy_from_slice(&(plan.source_file_len as u64).to_le_bytes());
    header_area[HEADER_FIXED_BYTES..HEADER_FIXED_BYTES + plan.manifest_bytes.len()]
        .copy_from_slice(&plan.manifest_bytes);
    Ok(())
}

fn run_exl3_job(ckpt: &Exl3Checkpoint, kind: &Exl3JobKind, dst: &mut [u8]) -> Result<()> {
    match kind {
        Exl3JobKind::PackExl3 { matrix_idx } => {
            let desc = &ckpt.matrices()[*matrix_idx];
            ckpt.pack_matrix_wire_into(desc, dst)
        }
        Exl3JobKind::PackExl3Embed => {
            let desc = ckpt
                .embed_exl3()
                .ok_or_else(|| GgufError::MissingTensor("EXL3 embed_tokens".into()))?;
            ckpt.pack_matrix_wire_into(desc, dst)
        }
        Exl3JobKind::CopyTensor { tensor_name } => {
            let src = ckpt.shards().tensor_bytes(tensor_name)?;
            if src.len() != dst.len() {
                return Err(GgufError::BufferSizeMismatch(format!(
                    "EXL3 copy tensor '{tensor_name}': src len {} != dst len {}",
                    src.len(),
                    dst.len()
                )));
            }
            dst.copy_from_slice(src);
            Ok(())
        }
    }
}

fn execute_exl3_jobs(
    ckpt: &Exl3Checkpoint,
    plan: &Exl3PackPlan,
    data_out: &mut [u8],
) -> Result<()> {
    let mut slices: Vec<(&Exl3JobKind, &mut [u8])> = Vec::with_capacity(plan.jobs.len());
    let mut rem = data_out;
    let mut cursor = 0usize;
    for job in &plan.jobs {
        let skip = job.range_start - cursor;
        let (_, after_skip) = rem.split_at_mut(skip);
        let len = job.range_end - job.range_start;
        let (job_slice, rest) = after_skip.split_at_mut(len);
        slices.push((&job.kind, job_slice));
        rem = rest;
        cursor = job.range_end;
    }

    let n_threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .clamp(1, 8);
    if n_threads <= 1 || slices.len() <= 2 {
        for (kind, dst) in slices {
            run_exl3_job(ckpt, kind, dst)?;
        }
        return Ok(());
    }

    let queue = Mutex::new(slices.into_iter());
    let first_err: Mutex<Option<GgufError>> = Mutex::new(None);
    std::thread::scope(|s| {
        for _ in 0..n_threads {
            s.spawn(|| loop {
                if first_err.lock().unwrap().is_some() {
                    break;
                }
                let next = queue.lock().unwrap().next();
                let Some((kind, dst)) = next else { break };
                if let Err(e) = run_exl3_job(ckpt, kind, dst) {
                    let mut guard = first_err.lock().unwrap();
                    if guard.is_none() {
                        *guard = Some(e);
                    }
                    break;
                }
            });
        }
    });
    if let Some(err) = first_err.into_inner().unwrap() {
        return Err(err);
    }
    Ok(())
}

#[derive(Copy, Clone)]
enum UpgradeSrcKind {
    Raw,
    Ilv4 { words: usize },
    Ilv4Pair,
}

enum UpgradeJobKind {
    CopyVerbatim {
        src_offset: usize,
        byte_size: usize,
    },
    Ilv4ToPairChunk {
        src_offset: usize,
        block_bytes: usize,
        n_blocks: usize,
        words: usize,
        group_start: usize,
        group_count: usize,
    },
    RequantPackChunk {
        src_offset: usize,
        src_layout_kind: UpgradeSrcKind,
        src_type: GgmlType,
        dst_type: GgmlType,
        n_cols: usize,
        group_start: usize,
        group_count: usize,
        dst_is_pair: bool,
    },
}

struct UpgradeJob {
    dst_start: usize,
    dst_end: usize,
    kind: UpgradeJobKind,
}

struct UpgradePlan {
    plan: PackPlan,
    jobs: Vec<UpgradeJob>,
    tensors_upgraded: usize,
}

fn build_upgrade_plan(
    manifest: &PackManifest,
    source_fingerprint: [u8; 16],
    requant: &HashMap<&str, GgmlType>,
) -> Result<UpgradePlan> {
    let mut entries = Vec::with_capacity(manifest.entries.len());
    let mut jobs = Vec::new();
    let mut cur_off = 0usize;
    let mut tensors_upgraded = 0usize;

    for e in &manifest.entries {
        cur_off = align_up(cur_off, LOOPY_PACK_TENSOR_ALIGN);

        // 1. Optional on-the-fly requantization of existing pack entries.
        if let Some(&dst_type) = requant.get(e.name.as_str()) {
            let src_desc = match e.layout {
                PackedLayout::Q4qIlv4 {
                    ggml_type,
                    n_rows,
                    n_cols,
                    words,
                    offset,
                    ..
                } => Some((UpgradeSrcKind::Ilv4 { words }, ggml_type, n_rows, n_cols, offset, [n_cols as u64, n_rows as u64, 1, 1], 2u32)),
                PackedLayout::Q4qIlv4Pair {
                    ggml_type,
                    n_rows,
                    n_cols,
                    offset,
                    ..
                } => Some((UpgradeSrcKind::Ilv4Pair, ggml_type, n_rows, n_cols, offset, [n_cols as u64, n_rows as u64, 1, 1], 2u32)),
                PackedLayout::Raw {
                    ggml_type,
                    dims,
                    ndims,
                    offset,
                    ..
                } if ndims == 2 || ((2..=4).contains(&ndims) && dims[2] == 1 && dims[3] == 1) => {
                    Some((UpgradeSrcKind::Raw, ggml_type, dims[1] as usize, dims[0] as usize, offset, dims, ndims))
                }
                _ => None,
            };
            if let Some((src_layout_kind, src_type, n_rows, n_cols, src_offset, dims, ndims)) = src_desc {
                if dst_type != src_type && n_rows.is_multiple_of(4) && n_cols.is_multiple_of(dst_type.block_size()) {
                    let dst_is_pair = q4q_ilv4_words(dst_type).is_some()
                        && q4q_ilv4_eligible(&e.name, ndims, &dims)
                        && (n_cols / 256).is_multiple_of(2);
                    let n_groups = n_rows / 4;
                    let group_bytes = if dst_is_pair {
                        4 * (n_cols / 256) * q4q_ilv4_block_bytes(dst_type)
                    } else {
                        4 * dst_type.row_byte_size(n_cols as u64)?
                    };
                    let offset = cur_off;
                    let byte_size = n_groups * group_bytes;
                    let chunk_groups = 64usize;
                    let mut gs = 0usize;
                    while gs < n_groups {
                        let gc = (n_groups - gs).min(chunk_groups);
                        jobs.push(UpgradeJob {
                            dst_start: offset + gs * group_bytes,
                            dst_end: offset + (gs + gc) * group_bytes,
                            kind: UpgradeJobKind::RequantPackChunk {
                                src_offset,
                                src_layout_kind,
                                src_type,
                                dst_type,
                                n_cols,
                                group_start: gs,
                                group_count: gc,
                                dst_is_pair,
                            },
                        });
                        gs += gc;
                    }
                    entries.push(PackedEntry {
                        name: e.name.clone(),
                        layout: if dst_is_pair {
                            PackedLayout::Q4qIlv4Pair {
                                ggml_type: dst_type,
                                n_rows,
                                n_cols,
                                offset,
                                byte_size,
                            }
                        } else {
                            PackedLayout::Raw {
                                ggml_type: dst_type,
                                dims,
                                ndims,
                                offset,
                                byte_size,
                            }
                        },
                    });
                    cur_off = offset + byte_size;
                    tensors_upgraded += 1;
                    continue;
                }
            }
        }

        // 2. Lossless legacy Q4qIlv4 -> zero-padding Q4qIlv4Pair upgrade.
        if let PackedLayout::Q4qIlv4 {
            ggml_type,
            n_rows,
            n_cols,
            words,
            offset: src_offset,
            ..
        } = e.layout
        {
            let n_blocks = n_cols / 256;
            let block_bytes = q4q_ilv4_block_bytes(ggml_type);
            if n_blocks.is_multiple_of(2) && n_rows.is_multiple_of(4) && block_bytes > 0 {
                let n_groups = n_rows / 4;
                let group_bytes = 4 * n_blocks * block_bytes;
                let offset = cur_off;
                let byte_size = n_groups * group_bytes;
                // Keep per-job buffers <= ~8 MiB for low-memory iOS streaming.
                let chunk_groups = ((8 << 20) / group_bytes.max(1)).clamp(1, 1024);
                let mut gs = 0usize;
                while gs < n_groups {
                    let gc = (n_groups - gs).min(chunk_groups);
                    jobs.push(UpgradeJob {
                        dst_start: offset + gs * group_bytes,
                        dst_end: offset + (gs + gc) * group_bytes,
                        kind: UpgradeJobKind::Ilv4ToPairChunk {
                            src_offset,
                            block_bytes,
                            n_blocks,
                            words,
                            group_start: gs,
                            group_count: gc,
                        },
                    });
                    gs += gc;
                }
                entries.push(PackedEntry {
                    name: e.name.clone(),
                    layout: PackedLayout::Q4qIlv4Pair {
                        ggml_type,
                        n_rows,
                        n_cols,
                        offset,
                        byte_size,
                    },
                });
                cur_off = offset + byte_size;
                tensors_upgraded += 1;
                continue;
            }
        }

        // 3. Copy all other entries verbatim at tightly aligned offsets.
        let src_offset = e.layout.base_offset();
        let byte_size = e.layout.total_bytes();
        let offset = cur_off;
        jobs.push(UpgradeJob {
            dst_start: offset,
            dst_end: offset + byte_size,
            kind: UpgradeJobKind::CopyVerbatim {
                src_offset,
                byte_size,
            },
        });
        entries.push(PackedEntry {
            name: e.name.clone(),
            layout: relocate_layout(&e.layout, offset),
        });
        cur_off = offset + byte_size;
    }

    let data_len = align_up(cur_off, LOOPY_PACK_PAGE_ALIGN);
    let n_entries = entries.len();
    let new_manifest = PackManifest {
        version: LOOPY_PACK_VERSION,
        source_file_len: manifest.source_file_len,
        source_fingerprint: manifest.source_fingerprint.clone(),
        entries,
    };
    let manifest_bytes = serde_json::to_vec(&new_manifest)
        .map_err(|e| GgufError::BufferSizeMismatch(format!("manifest serialize failed: {e}")))?;
    let data_offset = align_up(HEADER_FIXED_BYTES + manifest_bytes.len(), LOOPY_PACK_PAGE_ALIGN);

    Ok(UpgradePlan {
        plan: PackPlan {
            source_file_len: manifest.source_file_len,
            source_fingerprint,
            n_entries,
            manifest_bytes,
            data_offset,
            data_len,
            jobs: Vec::new(),
        },
        jobs,
        tensors_upgraded,
    })
}

#[allow(clippy::too_many_arguments)]
fn requantize_pack_groups(
    src_chunk: &[u8],
    src_kind: UpgradeSrcKind,
    src_type: GgmlType,
    dst_type: GgmlType,
    n_cols: usize,
    group_count: usize,
    dst_is_pair: bool,
    dst: &mut [u8],
) -> Result<()> {
    let src_row_bytes = src_type.row_byte_size(n_cols as u64)?;
    let dst_row_bytes = dst_type.row_byte_size(n_cols as u64)?;
    let mut raw_src_row = vec![0u8; src_row_bytes];
    let mut f32_row = vec![0.0f32; n_cols];
    let mut raw_dst_group = vec![0u8; 4 * dst_row_bytes];
    let dst_group_bytes = 4 * dst_row_bytes;

    for g in 0..group_count {
        for r in 0..4 {
            let src_slice: &[u8] = match src_kind {
                UpgradeSrcKind::Raw => {
                    let s0 = (g * 4 + r) * src_row_bytes;
                    &src_chunk[s0..s0 + src_row_bytes]
                }
                UpgradeSrcKind::Ilv4 { words } => {
                    unpack_q4q_ilv4_row(
                        src_chunk,
                        q4q_ilv4_block_bytes(src_type),
                        n_cols / 256,
                        words,
                        g * 4 + r,
                        &mut raw_src_row,
                    );
                    &raw_src_row
                }
                UpgradeSrcKind::Ilv4Pair => {
                    unpack_q4q_ilv4_pair_row(
                        src_chunk,
                        q4q_ilv4_block_bytes(src_type),
                        n_cols / 256,
                        g * 4 + r,
                        &mut raw_src_row,
                    );
                    &raw_src_row
                }
            };
            dequantize_row(src_type, src_slice, &mut f32_row)?;
            let q = quantize_row(dst_type, &f32_row)?;
            raw_dst_group[r * dst_row_bytes..(r + 1) * dst_row_bytes].copy_from_slice(&q);
        }
        let d_out = &mut dst[g * dst_group_bytes..(g + 1) * dst_group_bytes];
        if dst_is_pair {
            pack_q4q_ilv4_pair_groups(
                &raw_dst_group,
                q4q_ilv4_block_bytes(dst_type),
                n_cols / 256,
                1,
                d_out,
            );
        } else {
            d_out.copy_from_slice(&raw_dst_group);
        }
    }
    Ok(())
}

fn pack_q4_0_qs_range(
    src: &[u8],
    n_rows: usize,
    n_blocks: usize,
    tile_start: usize,
    tile_count: usize,
    dst: &mut [u8],
) {
    let row_bytes = n_blocks * 18;
    for t_rel in 0..tile_count {
        let tile_r = tile_start + t_rel;
        for blk in 0..n_blocks {
            let dst_base = (t_rel * n_blocks + blk) * 64;
            for sub in 0..4 {
                let row = tile_r * 4 + sub;
                let dst_slice = &mut dst[dst_base + sub * 16..dst_base + (sub + 1) * 16];
                if row < n_rows {
                    let src_off = row * row_bytes + blk * 18 + 2;
                    dst_slice.copy_from_slice(&src[src_off..src_off + 16]);
                } else {
                    dst_slice.fill(0);
                }
            }
        }
    }
}

fn pack_q4_0_scales_range(
    src: &[u8],
    n_rows: usize,
    n_blocks: usize,
    tile_start: usize,
    tile_count: usize,
    dst: &mut [u8],
) {
    let row_bytes = n_blocks * 18;
    for t_rel in 0..tile_count {
        let tile_r = tile_start + t_rel;
        for blk in 0..n_blocks {
            let dst_off = (t_rel * n_blocks + blk) * 8;
            for sub in 0..4 {
                let row = tile_r * 4 + sub;
                if row < n_rows {
                    let src_off = row * row_bytes + blk * 18;
                    dst[dst_off + sub * 2] = src[src_off];
                    dst[dst_off + sub * 2 + 1] = src[src_off + 1];
                } else {
                    dst[dst_off + sub * 2] = 0;
                    dst[dst_off + sub * 2 + 1] = 0;
                }
            }
        }
    }
}

fn pack_q6_k_plane_chunk(
    src: &[u8],
    n_rows: usize,
    n_blocks: usize,
    tile_start: usize,
    tile_count: usize,
    plane: Q6kPlane,
    dst: &mut [u8],
) {
    let row_bytes = n_blocks * 210;
    for t_rel in 0..tile_count {
        let tile_r = tile_start + t_rel;
        for blk in 0..n_blocks {
            let tb_rel = t_rel * n_blocks + blk;
            match plane {
                Q6kPlane::Ql => {
                    for sub in 0..4 {
                        let row = tile_r * 4 + sub;
                        let out = &mut dst[(tb_rel * 4 + sub) * 128..(tb_rel * 4 + sub + 1) * 128];
                        if row < n_rows {
                            let s = row * row_bytes + blk * 210;
                            out.copy_from_slice(&src[s..s + 128]);
                        } else {
                            out.fill(0);
                        }
                    }
                }
                Q6kPlane::Qh => {
                    for sub in 0..4 {
                        let row = tile_r * 4 + sub;
                        let out = &mut dst[(tb_rel * 4 + sub) * 64..(tb_rel * 4 + sub + 1) * 64];
                        if row < n_rows {
                            let s = row * row_bytes + blk * 210 + 128;
                            out.copy_from_slice(&src[s..s + 64]);
                        } else {
                            out.fill(0);
                        }
                    }
                }
                Q6kPlane::Scales => {
                    for sub in 0..4 {
                        let row = tile_r * 4 + sub;
                        let out = &mut dst[(tb_rel * 4 + sub) * 16..(tb_rel * 4 + sub + 1) * 16];
                        if row < n_rows {
                            let s = row * row_bytes + blk * 210 + 192;
                            out.copy_from_slice(&src[s..s + 16]);
                        } else {
                            out.fill(0);
                        }
                    }
                }
                Q6kPlane::D => {
                    let out_off = tb_rel * 8;
                    for sub in 0..4 {
                        let row = tile_r * 4 + sub;
                        if row < n_rows {
                            let s = row * row_bytes + blk * 210 + 208;
                            dst[out_off + sub * 2] = src[s];
                            dst[out_off + sub * 2 + 1] = src[s + 1];
                        } else {
                            dst[out_off + sub * 2] = 0;
                            dst[out_off + sub * 2 + 1] = 0;
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// Qwen4 packing helpers and plan
// ============================================================================

/// Returns true if `ggml_type` uses the packed Qwen4 MoE IQ block layout.
pub const fn qwen4_packed_moe_supported(ggml_type: GgmlType) -> bool {
    matches!(
        ggml_type,
        GgmlType::IQ2_XS | GgmlType::IQ2_S | GgmlType::IQ3_XXS
    )
}

/// Payload body bytes per 256-element block (original block minus `f16 d`) for packed Qwen4 MoE.
pub const fn qwen4_moe_body_block_bytes(ggml_type: GgmlType) -> Option<usize> {
    match ggml_type {
        GgmlType::IQ2_XS => Some(72),
        GgmlType::IQ2_S => Some(80),
        GgmlType::IQ3_XXS => Some(96),
        _ => None,
    }
}

/// Computes `(d_plane_stride, body_bytes, expert_stride)` for one `Qwen4MoeGateUpPair` expert.
pub const fn qwen4_moe_gu_packed_layout_params(
    ggml_type: GgmlType,
    moe_ff: usize,
    hidden_size: usize,
) -> Option<(usize, usize, usize)> {
    let Some(body_bb) = qwen4_moe_body_block_bytes(ggml_type) else {
        return None;
    };
    if !moe_ff.is_multiple_of(2) || moe_ff == 0 || !hidden_size.is_multiple_of(256) || hidden_size == 0
    {
        return None;
    }
    let n_pairs = moe_ff / 2;
    let n_blocks = hidden_size / 256;
    let d_plane_stride = align_up(n_pairs * n_blocks * 8, LOOPY_PACK_TENSOR_ALIGN);
    let body_bytes = n_pairs * n_blocks * 4 * body_bb;
    let expert_stride = align_up(d_plane_stride + body_bytes, LOOPY_PACK_TENSOR_ALIGN);
    Some((d_plane_stride, body_bytes, expert_stride))
}

/// Computes `(d_plane_stride, body_bytes, expert_stride)` for one `Qwen4MoeDownPacked` expert.
pub const fn qwen4_moe_down_packed_layout_params(
    ggml_type: GgmlType,
    hidden_size: usize,
    moe_ff: usize,
) -> Option<(usize, usize, usize)> {
    let Some(body_bb) = qwen4_moe_body_block_bytes(ggml_type) else {
        return None;
    };
    if !hidden_size.is_multiple_of(2)
        || hidden_size == 0
        || !moe_ff.is_multiple_of(256)
        || moe_ff == 0
    {
        return None;
    }
    let n_pairs = hidden_size / 2;
    let n_blocks = moe_ff / 256;
    let d_plane_stride = align_up(n_pairs * n_blocks * 4, LOOPY_PACK_TENSOR_ALIGN);
    let body_bytes = n_pairs * n_blocks * 2 * body_bb;
    let expert_stride = align_up(d_plane_stride + body_bytes, LOOPY_PACK_TENSOR_ALIGN);
    Some((d_plane_stride, body_bytes, expert_stride))
}

#[inline]
fn pack_qwen4_iq_block(ggml_type: GgmlType, src_blk: &[u8], dst_body: &mut [u8]) -> [u8; 2] {
    let d = [src_blk[0], src_blk[1]];
    match ggml_type {
        GgmlType::IQ2_XXS => {
            dst_body[0..64].copy_from_slice(&src_blk[2..66]);
        }
        GgmlType::IQ2_XS => {
            dst_body[0..64].copy_from_slice(&src_blk[2..66]);
            dst_body[64..72].copy_from_slice(&src_blk[66..74]);
        }
        GgmlType::IQ2_S => {
            for p in 0..32 {
                dst_body[2 * p] = src_blk[2 + p];
                dst_body[2 * p + 1] = src_blk[34 + p];
            }
            for ib in 0..8 {
                dst_body[64 + 2 * ib] = src_blk[66 + ib];
                dst_body[64 + 2 * ib + 1] = src_blk[74 + ib];
            }
        }
        GgmlType::IQ3_XXS => {
            dst_body[0..64].copy_from_slice(&src_blk[2..66]);
            dst_body[64..96].copy_from_slice(&src_blk[66..98]);
        }
        _ => panic!("unsupported packed IQ type: {ggml_type:?}"),
    }
    d
}

#[inline]
fn unpack_qwen4_iq_block(ggml_type: GgmlType, d: [u8; 2], src_body: &[u8], dst_blk: &mut [u8]) {
    dst_blk[0] = d[0];
    dst_blk[1] = d[1];
    match ggml_type {
        GgmlType::IQ2_XXS => {
            dst_blk[2..66].copy_from_slice(&src_body[0..64]);
        }
        GgmlType::IQ2_XS => {
            dst_blk[2..66].copy_from_slice(&src_body[0..64]);
            dst_blk[66..74].copy_from_slice(&src_body[64..72]);
        }
        GgmlType::IQ2_S => {
            for p in 0..32 {
                dst_blk[2 + p] = src_body[2 * p];
                dst_blk[34 + p] = src_body[2 * p + 1];
            }
            for ib in 0..8 {
                dst_blk[66 + ib] = src_body[64 + 2 * ib];
                dst_blk[74 + ib] = src_body[64 + 2 * ib + 1];
            }
        }
        GgmlType::IQ3_XXS => {
            dst_blk[2..66].copy_from_slice(&src_body[0..64]);
            dst_blk[66..98].copy_from_slice(&src_body[64..96]);
        }
        _ => panic!("unsupported packed IQ type: {ggml_type:?}"),
    }
}

/// Packs a row-major HC down matrix into stream-major slices `[n_streams, n_rows, stream_row_bytes]`.
pub fn pack_qwen4_hc_down_stream(
    ggml_type: GgmlType,
    src: &[u8],
    n_rows: usize,
    n_cols: usize,
    n_streams: usize,
    stream_stride: usize,
    dst: &mut [u8],
) {
    let full_row_bytes = (n_cols / ggml_type.block_size()) * ggml_type.type_size();
    let stream_row_bytes = full_row_bytes / n_streams;
    for s in 0..n_streams {
        let s_base = s * stream_stride;
        for r in 0..n_rows {
            let src_off = r * full_row_bytes + s * stream_row_bytes;
            let dst_off = s_base + r * stream_row_bytes;
            dst[dst_off..dst_off + stream_row_bytes]
                .copy_from_slice(&src[src_off..src_off + stream_row_bytes]);
        }
    }
}

/// Packs a row-major `[n_streams * d, n_cols]` HC up matrix into `[d, n_streams, row_bytes]`.
pub fn pack_qwen4_hc_up_col_major(
    ggml_type: GgmlType,
    src: &[u8],
    n_rows: usize,
    n_cols: usize,
    n_streams: usize,
    dst: &mut [u8],
) {
    let d = n_rows / n_streams;
    let row_bytes = (n_cols / ggml_type.block_size()) * ggml_type.type_size();
    for j in 0..d {
        for s in 0..n_streams {
            let src_row = s * d + j;
            let dst_row = j * n_streams + s;
            dst[dst_row * row_bytes..(dst_row + 1) * row_bytes]
                .copy_from_slice(&src[src_row * row_bytes..(src_row + 1) * row_bytes]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn pack_moe_gate_up_pair_slab(
    ggml_type: GgmlType,
    body_bb: usize,
    gate_src: &[u8],
    up_src: &[u8],
    moe_ff: usize,
    hidden_size: usize,
    d_plane_stride: usize,
    dst_slab: &mut [u8],
) {
    let bb = ggml_type.type_size();
    let n_pairs = moe_ff / 2;
    let n_blocks = hidden_size / 256;
    let row_bytes = n_blocks * bb;
    dst_slab[n_pairs * n_blocks * 8..d_plane_stride].fill(0);
    let body_used = n_pairs * n_blocks * 4 * body_bb;
    if d_plane_stride + body_used < dst_slab.len() {
        dst_slab[d_plane_stride + body_used..].fill(0);
    }

    for p in 0..n_pairs {
        let r0 = p * 2;
        let r1 = p * 2 + 1;
        for b in 0..n_blocks {
            let d_off = (p * n_blocks + b) * 8;
            let body_base = d_plane_stride + (p * n_blocks + b) * 4 * body_bb;
            let g0 = &gate_src[r0 * row_bytes + b * bb..r0 * row_bytes + (b + 1) * bb];
            let g1 = &gate_src[r1 * row_bytes + b * bb..r1 * row_bytes + (b + 1) * bb];
            let u0 = &up_src[r0 * row_bytes + b * bb..r0 * row_bytes + (b + 1) * bb];
            let u1 = &up_src[r1 * row_bytes + b * bb..r1 * row_bytes + (b + 1) * bb];
            for (m, src_blk) in [g0, g1, u0, u1].into_iter().enumerate() {
                let d = pack_qwen4_iq_block(
                    ggml_type,
                    src_blk,
                    &mut dst_slab[body_base + m * body_bb..body_base + (m + 1) * body_bb],
                );
                dst_slab[d_off + m * 2] = d[0];
                dst_slab[d_off + m * 2 + 1] = d[1];
            }
        }
    }
}

/// Packs one expert's `(gate, up)` matrices (`[moe_ff, hidden_size]`) into `Qwen4MoeGateUpPair`.
pub fn pack_qwen4_moe_gate_up_expert(
    ggml_type: GgmlType,
    gate_src: &[u8],
    up_src: &[u8],
    moe_ff: usize,
    hidden_size: usize,
    d_plane_stride: usize,
    dst_slab: &mut [u8],
) {
    let body_bb = qwen4_moe_body_block_bytes(ggml_type).expect("supported Qwen4 MoE IQ type");
    pack_moe_gate_up_pair_slab(
        ggml_type,
        body_bb,
        gate_src,
        up_src,
        moe_ff,
        hidden_size,
        d_plane_stride,
        dst_slab,
    );
}

/// Packs one expert's `down` matrix (`[hidden_size, moe_ff]`) into `Qwen4MoeDownPacked`.
pub fn pack_qwen4_moe_down_expert(
    ggml_type: GgmlType,
    down_src: &[u8],
    hidden_size: usize,
    moe_ff: usize,
    d_plane_stride: usize,
    dst_slab: &mut [u8],
) {
    let bb = ggml_type.type_size();
    let body_bb = qwen4_moe_body_block_bytes(ggml_type).expect("supported Qwen4 MoE IQ type");
    let n_pairs = hidden_size / 2;
    let n_blocks = moe_ff / 256;
    let row_bytes = n_blocks * bb;
    dst_slab[n_pairs * n_blocks * 4..d_plane_stride].fill(0);
    let body_used = n_pairs * n_blocks * 2 * body_bb;
    if d_plane_stride + body_used < dst_slab.len() {
        dst_slab[d_plane_stride + body_used..].fill(0);
    }

    for p in 0..n_pairs {
        let r0 = p * 2;
        let r1 = p * 2 + 1;
        for b in 0..n_blocks {
            let d_off = (p * n_blocks + b) * 4;
            let body_base = d_plane_stride + (p * n_blocks + b) * 2 * body_bb;
            let dn0 = &down_src[r0 * row_bytes + b * bb..r0 * row_bytes + (b + 1) * bb];
            let dn1 = &down_src[r1 * row_bytes + b * bb..r1 * row_bytes + (b + 1) * bb];
            for (m, src_blk) in [dn0, dn1].into_iter().enumerate() {
                let d = pack_qwen4_iq_block(
                    ggml_type,
                    src_blk,
                    &mut dst_slab[body_base + m * body_bb..body_base + (m + 1) * body_bb],
                );
                dst_slab[d_off + m * 2] = d[0];
                dst_slab[d_off + m * 2 + 1] = d[1];
            }
        }
    }
}

fn dequantize_qwen4_hc_down_stream(
    ggml_type: GgmlType,
    n_rows: usize,
    n_cols: usize,
    n_streams: usize,
    stream_row_bytes: usize,
    stream_stride: usize,
    packed: &[u8],
) -> Result<Vec<f32>> {
    let full_row_bytes = n_streams * stream_row_bytes;
    let mut row_buf = vec![0u8; full_row_bytes];
    let mut out = vec![0.0f32; n_rows * n_cols];
    for r in 0..n_rows {
        for s in 0..n_streams {
            let src_off = s * stream_stride + r * stream_row_bytes;
            row_buf[s * stream_row_bytes..(s + 1) * stream_row_bytes]
                .copy_from_slice(&packed[src_off..src_off + stream_row_bytes]);
        }
        dequantize_row(ggml_type, &row_buf, &mut out[r * n_cols..(r + 1) * n_cols])?;
    }
    Ok(out)
}

fn dequantize_qwen4_hc_up_col_major(
    ggml_type: GgmlType,
    n_rows: usize,
    n_cols: usize,
    n_streams: usize,
    d: usize,
    row_bytes: usize,
    packed: &[u8],
) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; n_rows * n_cols];
    for j in 0..d {
        for s in 0..n_streams {
            let dst_row = s * d + j;
            let src_row = j * n_streams + s;
            dequantize_row(
                ggml_type,
                &packed[src_row * row_bytes..(src_row + 1) * row_bytes],
                &mut out[dst_row * n_cols..(dst_row + 1) * n_cols],
            )?;
        }
    }
    Ok(out)
}

fn dequantize_qwen4_moe_gate_up_slab(
    ggml_type: GgmlType,
    hidden_size: usize,
    moe_ff: usize,
    n_blocks: usize,
    d_plane_stride: usize,
    body_block_bytes: usize,
    slab: &[u8],
) -> Result<(Vec<f32>, Vec<f32>)> {
    let bb = ggml_type.type_size();
    let n_pairs = moe_ff / 2;
    let mut gate = vec![0.0f32; moe_ff * hidden_size];
    let mut up = vec![0.0f32; moe_ff * hidden_size];
    let mut raw_blk = vec![0u8; bb];
    for p in 0..n_pairs {
        for b in 0..n_blocks {
            let d_off = (p * n_blocks + b) * 8;
            let body_base = d_plane_stride + (p * n_blocks + b) * 4 * body_block_bytes;
            for m in 0..4 {
                let d = [slab[d_off + m * 2], slab[d_off + m * 2 + 1]];
                let body = &slab[body_base + m * body_block_bytes..body_base + (m + 1) * body_block_bytes];
                unpack_qwen4_iq_block(ggml_type, d, body, &mut raw_blk);
                let dst = if m < 2 {
                    &mut gate[(p * 2 + m) * hidden_size + b * 256..(p * 2 + m) * hidden_size + (b + 1) * 256]
                } else {
                    &mut up[(p * 2 + (m - 2)) * hidden_size + b * 256..(p * 2 + (m - 2)) * hidden_size + (b + 1) * 256]
                };
                dequantize_row(ggml_type, &raw_blk, dst)?;
            }
        }
    }
    Ok((gate, up))
}

fn dequantize_qwen4_moe_down_slab(
    ggml_type: GgmlType,
    hidden_size: usize,
    moe_ff: usize,
    n_blocks: usize,
    d_plane_stride: usize,
    body_block_bytes: usize,
    slab: &[u8],
) -> Result<Vec<f32>> {
    let bb = ggml_type.type_size();
    let n_pairs = hidden_size / 2;
    let mut down = vec![0.0f32; hidden_size * moe_ff];
    let mut raw_blk = vec![0u8; bb];
    for p in 0..n_pairs {
        for b in 0..n_blocks {
            let d_off = (p * n_blocks + b) * 4;
            let body_base = d_plane_stride + (p * n_blocks + b) * 2 * body_block_bytes;
            for m in 0..2 {
                let d = [slab[d_off + m * 2], slab[d_off + m * 2 + 1]];
                let body = &slab[body_base + m * body_block_bytes..body_base + (m + 1) * body_block_bytes];
                unpack_qwen4_iq_block(ggml_type, d, body, &mut raw_blk);
                let dst = &mut down[(p * 2 + m) * moe_ff + b * 256..(p * 2 + m) * moe_ff + (b + 1) * 256];
                dequantize_row(ggml_type, &raw_blk, dst)?;
            }
        }
    }
    Ok(down)
}

fn is_qwen4_hc_down_name(name: &str) -> bool {
    name == "output_hc_down.weight"
        || parse_blk_layer_suffix(name).is_some_and(|(_, sfx)| {
            matches!(
                sfx,
                "hc_attn_down_inject.weight"
                    | "hc_ffn_down_inject.weight"
                    | "nextn.hc_head_down.weight"
            )
        })
}

fn is_qwen4_hc_up_name(name: &str) -> bool {
    name == "output_hc_up.weight"
        || parse_blk_layer_suffix(name).is_some_and(|(_, sfx)| {
            matches!(sfx, "hc_attn_up.weight" | "hc_ffn_up.weight" | "nextn.hc_head_up.weight")
        })
}

fn build_qwen4_plan(gguf: &GgufFile) -> Result<PackPlan> {
    let mut moe_map: HashMap<usize, MoeLayerSources> = HashMap::new();
    for t in gguf.tensors() {
        if t.name.starts_with("per_layer_token_embd") {
            continue;
        }
        if let Some((layer_idx, suffix)) = parse_blk_layer_suffix(&t.name) {
            let entry = moe_map.entry(layer_idx).or_insert_with(|| MoeLayerSources {
                gate_up_fused: None,
                gate_split: None,
                up_split: None,
                down: None,
            });
            match suffix {
                "ffn_gate_up_exps.weight" => entry.gate_up_fused = Some(t.name.clone()),
                "ffn_gate_exps.weight" => entry.gate_split = Some(t.name.clone()),
                "ffn_up_exps.weight" => entry.up_split = Some(t.name.clone()),
                "ffn_down_exps.weight" => entry.down = Some(t.name.clone()),
                _ => {}
            }
        }
    }

    let mut consumed_gu = HashSet::new();
    let mut packable_gu: HashMap<usize, (MoeLayerSources, GgmlType, usize, usize, usize)> =
        HashMap::new();
    let mut consumed_dn = HashSet::new();
    let mut packable_dn: HashMap<usize, (String, GgmlType, usize, usize, usize)> = HashMap::new();

    for (layer_idx, src) in moe_map {
        if let Some(ref gu_name) = src.gate_up_fused {
            let gu_info = gguf.require_tensor(gu_name)?;
            if gu_info.ndims == 3 && qwen4_packed_moe_supported(gu_info.ggml_type) {
                let hidden_size = gu_info.dims[0] as usize;
                let moe_ff = (gu_info.dims[1] as usize) / 2;
                let n_experts = gu_info.dims[2] as usize;
                if qwen4_moe_gu_packed_layout_params(gu_info.ggml_type, moe_ff, hidden_size).is_some()
                {
                    consumed_gu.insert(gu_name.clone());
                    packable_gu.insert(
                        layer_idx,
                        (src.clone(), gu_info.ggml_type, hidden_size, moe_ff, n_experts),
                    );
                }
            }
        } else if let (Some(ref g_name), Some(ref u_name)) = (&src.gate_split, &src.up_split) {
            let g_info = gguf.require_tensor(g_name)?;
            let u_info = gguf.require_tensor(u_name)?;
            if g_info.ndims == 3
                && u_info.ndims == 3
                && g_info.ggml_type == u_info.ggml_type
                && g_info.dims == u_info.dims
                && qwen4_packed_moe_supported(g_info.ggml_type)
            {
                let hidden_size = g_info.dims[0] as usize;
                let moe_ff = g_info.dims[1] as usize;
                let n_experts = g_info.dims[2] as usize;
                if qwen4_moe_gu_packed_layout_params(g_info.ggml_type, moe_ff, hidden_size).is_some()
                {
                    consumed_gu.insert(g_name.clone());
                    consumed_gu.insert(u_name.clone());
                    packable_gu.insert(
                        layer_idx,
                        (src.clone(), g_info.ggml_type, hidden_size, moe_ff, n_experts),
                    );
                }
            }
        }

        if let Some(ref down_name) = src.down {
            let d_info = gguf.require_tensor(down_name)?;
            if d_info.ndims == 3 && qwen4_packed_moe_supported(d_info.ggml_type) {
                let moe_ff = d_info.dims[0] as usize;
                let hidden_size = d_info.dims[1] as usize;
                let n_experts = d_info.dims[2] as usize;
                if qwen4_moe_down_packed_layout_params(d_info.ggml_type, hidden_size, moe_ff)
                    .is_some()
                {
                    consumed_dn.insert(down_name.clone());
                    packable_dn.insert(
                        layer_idx,
                        (down_name.clone(), d_info.ggml_type, hidden_size, moe_ff, n_experts),
                    );
                }
            }
        }
    }

    let mut entries = Vec::new();
    let mut jobs = Vec::new();
    let mut cur_off = 0usize;
    let mut emitted_gu = HashSet::new();
    let mut emitted_dn = HashSet::new();

    for t in gguf.tensors() {
        // CPU-only PLE table (10.7 GiB on Qwen4-35B-A3B) is read directly from GGUF on the host.
        if t.name.starts_with("per_layer_token_embd") {
            continue;
        }

        if consumed_gu.contains(&t.name) {
            let (layer_idx, _) = parse_blk_layer_suffix(&t.name).unwrap();
            if emitted_gu.insert(layer_idx) {
                let (src, ggml_type, hidden_size, moe_ff, n_experts) = &packable_gu[&layer_idx];
                let (d_plane_stride, _, expert_stride) =
                    qwen4_moe_gu_packed_layout_params(*ggml_type, *moe_ff, *hidden_size).unwrap();
                let body_block_bytes = qwen4_moe_body_block_bytes(*ggml_type).unwrap();
                cur_off = align_up(cur_off, LOOPY_PACK_TENSOR_ALIGN);
                let base_offset = cur_off;

                let gu_fused_off = src
                    .gate_up_fused
                    .as_ref()
                    .map(|n| gguf.require_tensor(n).map(|i| i.byte_offset as usize))
                    .transpose()?;
                let g_split_off = src
                    .gate_split
                    .as_ref()
                    .map(|n| gguf.require_tensor(n).map(|i| i.byte_offset as usize))
                    .transpose()?;
                let u_split_off = src
                    .up_split
                    .as_ref()
                    .map(|n| gguf.require_tensor(n).map(|i| i.byte_offset as usize))
                    .transpose()?;

                let chunk = 8usize;
                let mut e0 = 0usize;
                while e0 < *n_experts {
                    let ec = (*n_experts - e0).min(chunk);
                    let rs = base_offset + e0 * expert_stride;
                    let re = rs + ec * expert_stride;
                    jobs.push(PlannedJob {
                        range_start: rs,
                        range_end: re,
                        kind: JobKind::Qwen4MoeGuChunk {
                            gate_up_fused_offset: gu_fused_off,
                            gate_split_offset: g_split_off,
                            up_split_offset: u_split_off,
                            ggml_type: *ggml_type,
                            expert_start: e0,
                            expert_count: ec,
                            hidden_size: *hidden_size,
                            moe_ff: *moe_ff,
                            d_plane_stride,
                            expert_stride,
                        },
                    });
                    e0 += ec;
                }

                entries.push(PackedEntry {
                    name: format!("blk.{layer_idx}.moe_gu_packed"),
                    layout: PackedLayout::Qwen4MoeGateUpPair {
                        layer_idx,
                        ggml_type: *ggml_type,
                        n_experts: *n_experts,
                        hidden_size: *hidden_size,
                        moe_ff: *moe_ff,
                        n_blocks: *hidden_size / 256,
                        d_plane_stride,
                        body_block_bytes,
                        expert_stride,
                        base_offset,
                    },
                });
                cur_off = base_offset + n_experts * expert_stride;
            }
            continue;
        }

        if consumed_dn.contains(&t.name) {
            let (layer_idx, _) = parse_blk_layer_suffix(&t.name).unwrap();
            if emitted_dn.insert(layer_idx) {
                let (down_name, ggml_type, hidden_size, moe_ff, n_experts) =
                    &packable_dn[&layer_idx];
                let d_info = gguf.require_tensor(down_name)?;
                let (d_plane_stride, _, expert_stride) =
                    qwen4_moe_down_packed_layout_params(*ggml_type, *hidden_size, *moe_ff).unwrap();
                let body_block_bytes = qwen4_moe_body_block_bytes(*ggml_type).unwrap();
                cur_off = align_up(cur_off, LOOPY_PACK_TENSOR_ALIGN);
                let base_offset = cur_off;
                let down_off = d_info.byte_offset as usize;

                let chunk = 8usize;
                let mut e0 = 0usize;
                while e0 < *n_experts {
                    let ec = (*n_experts - e0).min(chunk);
                    let rs = base_offset + e0 * expert_stride;
                    let re = rs + ec * expert_stride;
                    jobs.push(PlannedJob {
                        range_start: rs,
                        range_end: re,
                        kind: JobKind::Qwen4MoeDownChunk {
                            down_offset: down_off,
                            ggml_type: *ggml_type,
                            expert_start: e0,
                            expert_count: ec,
                            hidden_size: *hidden_size,
                            moe_ff: *moe_ff,
                            d_plane_stride,
                            expert_stride,
                        },
                    });
                    e0 += ec;
                }

                entries.push(PackedEntry {
                    name: format!("blk.{layer_idx}.moe_down_packed"),
                    layout: PackedLayout::Qwen4MoeDownPacked {
                        layer_idx,
                        ggml_type: *ggml_type,
                        n_experts: *n_experts,
                        hidden_size: *hidden_size,
                        moe_ff: *moe_ff,
                        n_blocks: *moe_ff / 256,
                        d_plane_stride,
                        body_block_bytes,
                        expert_stride,
                        base_offset,
                    },
                });
                cur_off = base_offset + n_experts * expert_stride;
            }
            continue;
        }

        cur_off = align_up(cur_off, LOOPY_PACK_TENSOR_ALIGN);

        if is_qwen4_hc_down_name(&t.name)
            && t.ndims == 2
            && matches!(t.ggml_type, GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K)
        {
            let n_cols = t.dims[0] as usize;
            let n_rows = t.dims[1] as usize;
            let n_streams = 4usize;
            if n_cols.is_multiple_of(n_streams * 256) {
                let full_row_bytes = (n_cols / 256) * t.ggml_type.type_size();
                let stream_row_bytes = full_row_bytes / n_streams;
                let stream_stride = align_up(n_rows * stream_row_bytes, LOOPY_PACK_TENSOR_ALIGN);
                let byte_size = n_streams * stream_stride;
                let offset = cur_off;
                jobs.push(PlannedJob {
                    range_start: offset,
                    range_end: offset + byte_size,
                    kind: JobKind::Qwen4HcDownStream {
                        src_offset: t.byte_offset as usize,
                        ggml_type: t.ggml_type,
                        n_rows,
                        n_cols,
                        n_streams,
                        stream_stride,
                    },
                });
                entries.push(PackedEntry {
                    name: t.name.clone(),
                    layout: PackedLayout::Qwen4HcDownStream {
                        ggml_type: t.ggml_type,
                        n_rows,
                        n_cols,
                        n_streams,
                        stream_row_bytes,
                        stream_stride,
                        offset,
                        byte_size,
                    },
                });
                cur_off = offset + byte_size;
                continue;
            }
        }

        if is_qwen4_hc_up_name(&t.name)
            && t.ndims == 2
            && matches!(
                t.ggml_type,
                GgmlType::Q4_K
                    | GgmlType::Q5_K
                    | GgmlType::Q6_K
                    | GgmlType::Q4_0
                    | GgmlType::BF16
                    | GgmlType::F32
            )
        {
            let n_cols = t.dims[0] as usize;
            let n_rows = t.dims[1] as usize;
            let n_streams = 4usize;
            if n_rows.is_multiple_of(n_streams) && n_cols.is_multiple_of(t.ggml_type.block_size())
            {
                let d = n_rows / n_streams;
                let row_bytes = (n_cols / t.ggml_type.block_size()) * t.ggml_type.type_size();
                let byte_size = n_rows * row_bytes;
                let offset = cur_off;
                jobs.push(PlannedJob {
                    range_start: offset,
                    range_end: offset + byte_size,
                    kind: JobKind::Qwen4HcUpColMajor {
                        src_offset: t.byte_offset as usize,
                        ggml_type: t.ggml_type,
                        n_rows,
                        n_cols,
                        n_streams,
                    },
                });
                entries.push(PackedEntry {
                    name: t.name.clone(),
                    layout: PackedLayout::Qwen4HcUpColMajor {
                        ggml_type: t.ggml_type,
                        n_rows,
                        n_cols,
                        n_streams,
                        d,
                        row_bytes,
                        offset,
                        byte_size,
                    },
                });
                cur_off = offset + byte_size;
                continue;
            }
        }

        // Dense projections, norms, F32 router, shared experts stay raw 64-byte aligned.
        let offset = cur_off;
        jobs.push(PlannedJob {
            range_start: offset,
            range_end: offset + t.byte_size,
            kind: JobKind::CopyRaw {
                src_offset: t.byte_offset as usize,
                byte_size: t.byte_size,
            },
        });
        entries.push(PackedEntry {
            name: t.name.clone(),
            layout: PackedLayout::Raw {
                ggml_type: t.ggml_type,
                dims: t.dims,
                ndims: t.ndims,
                offset,
                byte_size: t.byte_size,
            },
        });
        cur_off = offset + t.byte_size;
    }

    let data_len = align_up(cur_off, LOOPY_PACK_PAGE_ALIGN);
    let source_fingerprint = LoopyPack::fingerprint_gguf(gguf);
    let n_entries = entries.len();
    let manifest = PackManifest {
        version: LOOPY_PACK_VERSION,
        source_file_len: gguf.file_len(),
        source_fingerprint: LoopyPack::fingerprint_hex(&source_fingerprint),
        entries,
    };
    let manifest_bytes = serde_json::to_vec(&manifest).map_err(|e| {
        GgufError::BufferSizeMismatch(format!("failed to serialize lpack manifest: {e}"))
    })?;
    let data_offset = align_up(HEADER_FIXED_BYTES + manifest_bytes.len(), LOOPY_PACK_PAGE_ALIGN);

    jobs.sort_by_key(|j| j.range_start);

    Ok(PackPlan {
        source_file_len: gguf.file_len(),
        source_fingerprint,
        n_entries,
        manifest_bytes,
        data_offset,
        data_len,
        jobs,
    })
}

// ============================================================================
// Inkling 2 packing helpers and plan
// ============================================================================

/// Payload body bytes per 256-element block (original block minus `f16 d`) for packed Inkling 2 MoE.
pub const fn inkling2_moe_body_block_bytes(ty: GgmlType) -> Option<usize> {
    match ty {
        GgmlType::IQ2_XXS => Some(64),
        GgmlType::IQ2_XS => Some(72),
        GgmlType::IQ2_S => Some(80),
        GgmlType::IQ3_XXS => Some(96),
        _ => None,
    }
}

/// Computes `(d_plane_stride, body_bytes, expert_stride)` for one `Inkling2MoeGateUpPair` expert.
pub const fn inkling2_moe_gate_up_layout(
    ty: GgmlType,
    hidden_size: usize,
    moe_ff: usize,
) -> Option<(usize, usize, usize)> {
    let Some(body_bb) = inkling2_moe_body_block_bytes(ty) else {
        return None;
    };
    if !moe_ff.is_multiple_of(2) || moe_ff == 0 || !hidden_size.is_multiple_of(256) || hidden_size == 0
    {
        return None;
    }
    let n_pairs = moe_ff / 2;
    let n_blocks = hidden_size / 256;
    let d_plane_stride = align_up(n_pairs * n_blocks * 8, LOOPY_PACK_TENSOR_ALIGN);
    let body_bytes = n_pairs * n_blocks * 4 * body_bb;
    let expert_stride = align_up(d_plane_stride + body_bytes, LOOPY_PACK_TENSOR_ALIGN);
    Some((d_plane_stride, body_bytes, expert_stride))
}

/// Packs one Inkling 2 expert's `(gate, up)` matrices into `Inkling2MoeGateUpPair`.
pub fn pack_inkling2_moe_gate_up_expert(
    ty: GgmlType,
    gate_src: &[u8],
    up_src: &[u8],
    moe_ff: usize,
    hidden_size: usize,
    d_plane_stride: usize,
    dst_slab: &mut [u8],
) {
    let body_bb = inkling2_moe_body_block_bytes(ty).expect("supported Inkling 2 MoE IQ type");
    pack_moe_gate_up_pair_slab(
        ty,
        body_bb,
        gate_src,
        up_src,
        moe_ff,
        hidden_size,
        d_plane_stride,
        dst_slab,
    );
}

const fn inkling2_split_d_plane_down_layout(
    hidden_size: usize,
    moe_ff: usize,
    block_elems: usize,
    d_bb: usize,
    qs_bb: usize,
) -> Option<(usize, usize)> {
    if hidden_size == 0 || moe_ff == 0 || !moe_ff.is_multiple_of(block_elems) {
        return None;
    }
    let n_blocks = moe_ff / block_elems;
    let qs_bytes = hidden_size * n_blocks * qs_bb;
    let d_plane_stride = align_up(qs_bytes, LOOPY_PACK_TENSOR_ALIGN);
    let d_bytes = hidden_size * n_blocks * d_bb;
    let expert_stride = align_up(d_plane_stride + d_bytes, LOOPY_PACK_TENSOR_ALIGN);
    Some((d_plane_stride, expert_stride))
}

fn pack_split_d_plane_down_expert(
    down_src: &[u8],
    hidden_size: usize,
    n_blocks: usize,
    d_bb: usize,
    qs_bb: usize,
    d_plane_stride: usize,
    dst_slab: &mut [u8],
) {
    let bb = d_bb + qs_bb;
    let src_rb = n_blocks * bb;
    let qs_rb = n_blocks * qs_bb;
    let d_rb = n_blocks * d_bb;
    let qs_used = hidden_size * qs_rb;
    let d_used = hidden_size * d_rb;
    dst_slab[qs_used..d_plane_stride].fill(0);
    if d_plane_stride + d_used < dst_slab.len() {
        dst_slab[d_plane_stride + d_used..].fill(0);
    }
    for r in 0..hidden_size {
        for b in 0..n_blocks {
            let sb = &down_src[r * src_rb + b * bb..r * src_rb + (b + 1) * bb];
            let qs_off = r * qs_rb + b * qs_bb;
            let d_off = d_plane_stride + r * d_rb + b * d_bb;
            dst_slab[d_off..d_off + d_bb].copy_from_slice(&sb[0..d_bb]);
            dst_slab[qs_off..qs_off + qs_bb].copy_from_slice(&sb[d_bb..bb]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dequantize_inkling2_split_d_plane_down(
    ggml_type: GgmlType,
    hidden_size: usize,
    moe_ff: usize,
    n_blocks: usize,
    d_bb: usize,
    qs_bb: usize,
    d_plane_stride: usize,
    slab: &[u8],
) -> Result<Vec<f32>> {
    let block_elems = ggml_type.block_size();
    let qs_rb = n_blocks * qs_bb;
    let d_rb = n_blocks * d_bb;
    let mut down = vec![0.0f32; hidden_size * moe_ff];
    let mut raw_blk = vec![0u8; d_bb + qs_bb];
    for r in 0..hidden_size {
        for b in 0..n_blocks {
            let qs_off = r * qs_rb + b * qs_bb;
            let d_off = d_plane_stride + r * d_rb + b * d_bb;
            raw_blk[0..d_bb].copy_from_slice(&slab[d_off..d_off + d_bb]);
            raw_blk[d_bb..].copy_from_slice(&slab[qs_off..qs_off + qs_bb]);
            let dst = &mut down[r * moe_ff + b * block_elems..r * moe_ff + (b + 1) * block_elems];
            dequantize_row(ggml_type, &raw_blk, dst)?;
        }
    }
    Ok(down)
}

/// Computes `(d_plane_stride, expert_stride)` for one `Inkling2MoeDownNvfp4` expert.
pub const fn inkling2_moe_down_nvfp4_layout(
    hidden_size: usize,
    moe_ff: usize,
) -> Option<(usize, usize)> {
    inkling2_split_d_plane_down_layout(hidden_size, moe_ff, 64, 4, 32)
}

/// Packs one expert's `NVFP4` down matrix (`[hidden_size, moe_ff]`) into `Inkling2MoeDownNvfp4`.
pub fn pack_inkling2_moe_down_nvfp4_expert(
    down_src: &[u8],
    hidden_size: usize,
    moe_ff: usize,
    d_plane_stride: usize,
    dst_slab: &mut [u8],
) {
    assert!(moe_ff.is_multiple_of(64), "NVFP4 moe_ff={moe_ff} must be divisible by 64");
    pack_split_d_plane_down_expert(down_src, hidden_size, moe_ff / 64, 4, 32, d_plane_stride, dst_slab);
}

/// Computes `(d_plane_stride, expert_stride)` for one `Inkling2MoeDownIq4Nl` expert.
pub const fn inkling2_moe_down_iq4nl_layout(
    hidden_size: usize,
    moe_ff: usize,
) -> Option<(usize, usize)> {
    inkling2_split_d_plane_down_layout(hidden_size, moe_ff, 32, 2, 16)
}

/// Packs one expert's `IQ4_NL` down matrix (`[hidden_size, moe_ff]`) into `Inkling2MoeDownIq4Nl`.
pub fn pack_inkling2_moe_down_iq4nl_expert(
    down_src: &[u8],
    hidden_size: usize,
    moe_ff: usize,
    d_plane_stride: usize,
    dst_slab: &mut [u8],
) {
    assert!(moe_ff.is_multiple_of(32), "IQ4_NL moe_ff={moe_ff} must be divisible by 32");
    pack_split_d_plane_down_expert(down_src, hidden_size, moe_ff / 32, 2, 16, d_plane_stride, dst_slab);
}

/// Returns true iff `bytes` consists of 4-byte LE `f32` values with all low-16 bits zero.
pub fn f32_slice_is_lossless_bf16(bytes: &[u8]) -> bool {
    bytes.len().is_multiple_of(4)
        && bytes
            .as_chunks::<4>().0.iter()
            .all(|c| (u32::from_le_bytes([c[0], c[1], c[2], c[3]]) & 0xFFFF) == 0)
}

/// Packs an `F32` `[n_rows, n_cols]` matrix into `BF16`, optionally transposing to `[n_cols, n_rows]`.
pub fn pack_inkling2_bf16_mat(
    src_f32_bytes: &[u8],
    n_rows: usize,
    n_cols: usize,
    transposed: bool,
    dst: &mut [u8],
) {
    if !transposed {
        for (i, c) in src_f32_bytes.as_chunks::<4>().0.iter().enumerate() {
            dst[i * 2] = c[2];
            dst[i * 2 + 1] = c[3];
        }
    } else {
        for r in 0..n_rows {
            for c in 0..n_cols {
                let si = (r * n_cols + c) * 4;
                let di = (c * n_rows + r) * 2;
                dst[di] = src_f32_bytes[si + 2];
                dst[di + 1] = src_f32_bytes[si + 3];
            }
        }
    }
}

fn dequantize_inkling2_bf16_mat(
    n_rows: usize,
    n_cols: usize,
    transposed: bool,
    packed: &[u8],
) -> Vec<f32> {
    let mut out = vec![0.0f32; n_rows * n_cols];
    if !transposed {
        for (o, c) in out.iter_mut().zip(packed.as_chunks::<2>().0) {
            let bits = (u32::from(u16::from_le_bytes(*c))) << 16;
            *o = f32::from_bits(bits);
        }
    } else {
        for r in 0..n_rows {
            for c in 0..n_cols {
                let si = (c * n_rows + r) * 2;
                let bits = (u32::from(u16::from_le_bytes([packed[si], packed[si + 1]]))) << 16;
                out[r * n_cols + c] = f32::from_bits(bits);
            }
        }
    }
    out
}

fn inkling2_bf16_policy(name: &str) -> Option<bool> {
    let (_, sfx) = parse_blk_layer_suffix(name)?;
    match sfx {
        "ffn_gate_inp.weight"
        | "loop_q_ctrl_down.weight"
        | "loop_k_ctrl_down.weight"
        | "loop_v_ctrl_down.weight"
        | "loop_ffn_ctrl_down.weight" => Some(false),
        "loop_q_ctrl_gain.weight"
        | "loop_k_ctrl_gain.weight"
        | "loop_v_ctrl_gain.weight"
        | "loop_ffn_ctrl_gain.weight"
        | "loop_q_ctrl_forget.weight"
        | "loop_k_ctrl_forget.weight"
        | "loop_v_ctrl_forget.weight"
        | "loop_ffn_ctrl_forget.weight" => Some(true),
        _ => None,
    }
}

fn build_inkling2_plan(gguf: &GgufFile) -> Result<PackPlan> {
    let gguf_data = gguf.gguf_data_slice();
    let mut entries = Vec::new();
    let mut jobs = Vec::new();
    let mut cur_off = 0usize;

    for t in gguf.tensors() {
        cur_off = align_up(cur_off, LOOPY_PACK_TENSOR_ALIGN);

        if let Some((layer_idx, sfx)) = parse_blk_layer_suffix(&t.name) {
            if sfx == "ffn_gate_up_exps.weight" && t.ndims == 3 && (t.dims[1] as usize).is_multiple_of(2) {
                let hidden_size = t.dims[0] as usize;
                let moe_ff = (t.dims[1] as usize) / 2;
                let n_experts = t.dims[2] as usize;
                if let Some((d_plane_stride, _, expert_stride)) =
                    inkling2_moe_gate_up_layout(t.ggml_type, hidden_size, moe_ff)
                {
                    let body_block_bytes = inkling2_moe_body_block_bytes(t.ggml_type).unwrap();
                    let base_offset = cur_off;
                    let gu_off = t.byte_offset as usize;
                    let chunk = 16usize;
                    let mut e0 = 0usize;
                    while e0 < n_experts {
                        let ec = (n_experts - e0).min(chunk);
                        let rs = base_offset + e0 * expert_stride;
                        let re = rs + ec * expert_stride;
                        jobs.push(PlannedJob {
                            range_start: rs,
                            range_end: re,
                            kind: JobKind::Inkling2MoeGuChunk {
                                gate_up_fused_offset: gu_off,
                                ggml_type: t.ggml_type,
                                expert_start: e0,
                                expert_count: ec,
                                hidden_size,
                                moe_ff,
                                d_plane_stride,
                                expert_stride,
                            },
                        });
                        e0 += ec;
                    }
                    entries.push(PackedEntry {
                        name: format!("blk.{layer_idx}.moe_gu_packed"),
                        layout: PackedLayout::Inkling2MoeGateUpPair {
                            layer_idx,
                            ggml_type: t.ggml_type,
                            n_experts,
                            hidden_size,
                            moe_ff,
                            n_blocks: hidden_size / 256,
                            d_plane_stride,
                            body_block_bytes,
                            expert_stride,
                            base_offset,
                        },
                    });
                    cur_off = base_offset + n_experts * expert_stride;
                    continue;
                }
            }

            if sfx == "ffn_down_exps.weight" && t.ndims == 3 {
                let moe_ff = t.dims[0] as usize;
                let hidden_size = t.dims[1] as usize;
                let n_experts = t.dims[2] as usize;
                if t.ggml_type == GgmlType::NVFP4 {
                    if let Some((d_plane_stride, expert_stride)) =
                        inkling2_moe_down_nvfp4_layout(hidden_size, moe_ff)
                    {
                        let base_offset = cur_off;
                        let down_off = t.byte_offset as usize;
                        let chunk = 16usize;
                        let mut e0 = 0usize;
                        while e0 < n_experts {
                            let ec = (n_experts - e0).min(chunk);
                            let rs = base_offset + e0 * expert_stride;
                            let re = rs + ec * expert_stride;
                            jobs.push(PlannedJob {
                                range_start: rs,
                                range_end: re,
                                kind: JobKind::Inkling2MoeDownNvfp4Chunk {
                                    down_offset: down_off,
                                    expert_start: e0,
                                    expert_count: ec,
                                    hidden_size,
                                    moe_ff,
                                    d_plane_stride,
                                    expert_stride,
                                },
                            });
                            e0 += ec;
                        }
                        entries.push(PackedEntry {
                            name: format!("blk.{layer_idx}.moe_down_packed"),
                            layout: PackedLayout::Inkling2MoeDownNvfp4 {
                                layer_idx,
                                n_experts,
                                hidden_size,
                                moe_ff,
                                n_blocks: moe_ff / 64,
                                d_plane_stride,
                                expert_stride,
                                base_offset,
                            },
                        });
                        cur_off = base_offset + n_experts * expert_stride;
                        continue;
                    }
                } else if t.ggml_type == GgmlType::IQ4_NL {
                    if let Some((d_plane_stride, expert_stride)) =
                        inkling2_moe_down_iq4nl_layout(hidden_size, moe_ff)
                    {
                        let base_offset = cur_off;
                        let down_off = t.byte_offset as usize;
                        let chunk = 16usize;
                        let mut e0 = 0usize;
                        while e0 < n_experts {
                            let ec = (n_experts - e0).min(chunk);
                            let rs = base_offset + e0 * expert_stride;
                            let re = rs + ec * expert_stride;
                            jobs.push(PlannedJob {
                                range_start: rs,
                                range_end: re,
                                kind: JobKind::Inkling2MoeDownIq4NlChunk {
                                    down_offset: down_off,
                                    expert_start: e0,
                                    expert_count: ec,
                                    hidden_size,
                                    moe_ff,
                                    d_plane_stride,
                                    expert_stride,
                                },
                            });
                            e0 += ec;
                        }
                        entries.push(PackedEntry {
                            name: format!("blk.{layer_idx}.moe_down_packed"),
                            layout: PackedLayout::Inkling2MoeDownIq4Nl {
                                layer_idx,
                                n_experts,
                                hidden_size,
                                moe_ff,
                                n_blocks: moe_ff / 32,
                                d_plane_stride,
                                expert_stride,
                                base_offset,
                            },
                        });
                        cur_off = base_offset + n_experts * expert_stride;
                        continue;
                    }
                }
            }
        }

        if let Some(transposed) = inkling2_bf16_policy(&t.name) {
            if t.ndims == 2 && t.ggml_type == GgmlType::F32 {
                let raw = &gguf_data[t.byte_offset as usize..t.byte_offset as usize + t.byte_size];
                if f32_slice_is_lossless_bf16(raw) {
                    let n_cols = t.dims[0] as usize;
                    let n_rows = t.dims[1] as usize;
                    let byte_size = n_rows * n_cols * 2;
                    let offset = cur_off;
                    jobs.push(PlannedJob {
                        range_start: offset,
                        range_end: offset + byte_size,
                        kind: JobKind::Inkling2Bf16Mat {
                            src_offset: t.byte_offset as usize,
                            n_rows,
                            n_cols,
                            transposed,
                        },
                    });
                    entries.push(PackedEntry {
                        name: t.name.clone(),
                        layout: PackedLayout::Inkling2Bf16Mat {
                            n_rows,
                            n_cols,
                            transposed,
                            offset,
                            byte_size,
                        },
                    });
                    cur_off = offset + byte_size;
                    continue;
                }
            }
        }

        let offset = cur_off;
        jobs.push(PlannedJob {
            range_start: offset,
            range_end: offset + t.byte_size,
            kind: JobKind::CopyRaw {
                src_offset: t.byte_offset as usize,
                byte_size: t.byte_size,
            },
        });
        entries.push(PackedEntry {
            name: t.name.clone(),
            layout: PackedLayout::Raw {
                ggml_type: t.ggml_type,
                dims: t.dims,
                ndims: t.ndims,
                offset,
                byte_size: t.byte_size,
            },
        });
        cur_off = offset + t.byte_size;
    }

    let data_len = align_up(cur_off, LOOPY_PACK_PAGE_ALIGN);
    let source_fingerprint = LoopyPack::fingerprint_gguf(gguf);
    let n_entries = entries.len();
    let manifest = PackManifest {
        version: LOOPY_PACK_VERSION,
        source_file_len: gguf.file_len(),
        source_fingerprint: LoopyPack::fingerprint_hex(&source_fingerprint),
        entries,
    };
    let manifest_bytes = serde_json::to_vec(&manifest).map_err(|e| {
        GgufError::BufferSizeMismatch(format!("failed to serialize lpack manifest: {e}"))
    })?;
    let data_offset = align_up(HEADER_FIXED_BYTES + manifest_bytes.len(), LOOPY_PACK_PAGE_ALIGN);

    jobs.sort_by_key(|j| j.range_start);

    Ok(PackPlan {
        source_file_len: gguf.file_len(),
        source_fingerprint,
        n_entries,
        manifest_bytes,
        data_offset,
        data_len,
        jobs,
    })
}

#[cfg(test)]
mod cache_tests {
    use super::*;
    use crate::synthetic::{build_mini_gemma4_moe_gguf, GgufBuilder, MiniGemma4MoeSpec};

    /// A GGUF with one F32 tensor of `n` values. `fill(i)` gives value `i`.
    fn one_tensor_gguf(n: usize, fill: impl Fn(usize) -> f32) -> GgufFile {
        let values: Vec<f32> = (0..n).map(fill).collect();
        let mut b = GgufBuilder::new().kv_str("general.architecture", "test");
        b.add_f32_tensor("w", &[n as u64], &values);
        GgufFile::from_bytes(b.build()).unwrap()
    }

    fn unique_dir(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir()
            .join(format!("loopy_pack_{tag}_{}_{nanos}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn fingerprint_sees_weights_past_the_first_4k() {
        // 1 MiB of tensor data, so the sampled path runs.
        let n = 262_144;
        let base = one_tensor_gguf(n, |i| i as f32);
        assert!(base.gguf_data_slice().len() > FINGERPRINT_SAMPLES * FINGERPRINT_SAMPLE_BYTES);
        let same = one_tensor_gguf(n, |i| i as f32);
        assert_eq!(LoopyPack::fingerprint_gguf(&base), LoopyPack::fingerprint_gguf(&same));

        // Same layout and the same first 8 KiB, different weights after that. The old
        // fingerprint, which read only the first 4 KiB of data, could not tell these apart.
        let other = one_tensor_gguf(n, |i| if i < 2048 { i as f32 } else { -(i as f32) });
        assert_eq!(base.file_len(), other.file_len());
        assert_eq!(base.tensors(), other.tensors());
        assert_eq!(base.gguf_data_slice()[..8192], other.gguf_data_slice()[..8192]);
        assert_ne!(LoopyPack::fingerprint_gguf(&base), LoopyPack::fingerprint_gguf(&other));

        // A change in only the last value is covered by the last sample.
        let tail = one_tensor_gguf(n, |i| if i == n - 1 { 0.5 } else { i as f32 });
        assert_ne!(LoopyPack::fingerprint_gguf(&base), LoopyPack::fingerprint_gguf(&tail));
    }

    #[test]
    fn fingerprint_reads_all_of_a_small_file() {
        let n = 4096;
        let base = one_tensor_gguf(n, |i| i as f32);
        assert!(base.gguf_data_slice().len() <= FINGERPRINT_SAMPLES * FINGERPRINT_SAMPLE_BYTES);
        for changed in [0, 1500, n / 2, n - 1] {
            let other = one_tensor_gguf(n, |i| if i == changed { -1.0 } else { i as f32 });
            assert_ne!(
                LoopyPack::fingerprint_gguf(&base),
                LoopyPack::fingerprint_gguf(&other),
                "value {changed}"
            );
        }
    }

    #[test]
    fn cache_dir_needs_pack_dir_or_home() {
        let os = |s: &str| Some(std::ffi::OsString::from(s));
        assert_eq!(
            LoopyPack::cache_dir_from(os("/packs"), os("/home/u")).unwrap(),
            PathBuf::from("/packs")
        );
        assert_eq!(
            LoopyPack::cache_dir_from(None, os("/home/u")).unwrap(),
            PathBuf::from("/home/u/.cache/loopy/packs")
        );
        assert_eq!(
            LoopyPack::cache_dir_from(os(""), os("/home/u")).unwrap(),
            PathBuf::from("/home/u/.cache/loopy/packs")
        );
        for (pack_dir, home) in [(None, None), (os(""), None), (None, os("")), (os(""), os(""))] {
            let err = LoopyPack::cache_dir_from(pack_dir, home).unwrap_err();
            assert!(matches!(err, GgufError::NoPackCacheDir), "{err}");
            let msg = err.to_string();
            assert!(msg.contains("LOOPY_PACK_DIR") && !msg.contains("/tmp"), "{msg}");
        }
    }

    #[test]
    fn temp_files_are_new_and_unique() {
        let dir = unique_dir("tmpname");
        let out = dir.join("x.lpack");
        let (f1, p1) = create_temp_file(&out).unwrap();
        let (f2, p2) = create_temp_file(&out).unwrap();
        assert_ne!(p1, p2);
        assert!(p1.exists() && p2.exists());
        assert_eq!(p1.parent(), Some(dir.as_path()));
        assert_eq!(f1.metadata().unwrap().len(), 0);
        assert_eq!(f2.metadata().unwrap().len(), 0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn build_leaves_only_the_pack_behind() {
        let gguf =
            GgufFile::from_bytes(build_mini_gemma4_moe_gguf(&MiniGemma4MoeSpec::default())).unwrap();
        let dir = unique_dir("build");
        let out = dir.join("model.lpack");
        // An old pack at the destination is replaced.
        fs::write(&out, b"stale").unwrap();
        LoopyPack::build_to_path(&gguf, &out).unwrap();

        let names: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        assert_eq!(names, vec!["model.lpack".to_string()]);
        let pack = LoopyPack::open(&out).unwrap();
        assert_eq!(pack.source_fingerprint(), LoopyPack::fingerprint_gguf(&gguf));
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn low_memory_build_is_identical_and_can_be_cancelled() {
        let gguf =
            GgufFile::from_bytes(build_mini_gemma4_moe_gguf(&MiniGemma4MoeSpec::default())).unwrap();
        let dir = unique_dir("lowmem");
        let out = dir.join("model.lpack");
        let last = AtomicU64::new(0);
        LoopyPack::build_to_path_low_memory(&gguf, &out, &|done, total| {
            assert!(done <= total);
            last.fetch_max(done, Ordering::Relaxed);
            true
        })
        .unwrap();
        assert_eq!(fs::read(&out).unwrap(), LoopyPack::build_to_bytes(&gguf).unwrap());
        assert!(last.load(Ordering::Relaxed) > 0);

        fs::remove_file(&out).unwrap();
        assert!(LoopyPack::build_to_path_low_memory(&gguf, &out, &|_, _| false).is_err());
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn build_does_not_write_through_a_planted_symlink() {
        let gguf =
            GgufFile::from_bytes(build_mini_gemma4_moe_gguf(&MiniGemma4MoeSpec::default())).unwrap();
        let dir = unique_dir("symlink");
        let out = dir.join("model.lpack");
        let victim = dir.join("victim.txt");
        fs::write(&victim, b"do not touch").unwrap();
        // The temp name the old code used. It opened this with truncate and followed the link.
        let old_tmp = out.with_extension(format!("lpack.tmp.{}", std::process::id()));
        std::os::unix::fs::symlink(&victim, &old_tmp).unwrap();
        // The destination itself is a symlink too. The rename must replace the link.
        std::os::unix::fs::symlink(&victim, &out).unwrap();

        LoopyPack::build_to_path(&gguf, &out).unwrap();

        assert_eq!(fs::read(&victim).unwrap(), b"do not touch");
        assert!(!fs::symlink_metadata(&out).unwrap().file_type().is_symlink());
        LoopyPack::open(&out).unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn header_with_overflowing_lengths_is_an_error() {
        let gguf =
            GgufFile::from_bytes(build_mini_gemma4_moe_gguf(&MiniGemma4MoeSpec::default())).unwrap();
        let good = LoopyPack::build_to_bytes(&gguf).unwrap();
        LoopyPack::from_bytes(good.clone()).unwrap();
        // meta_len at 32..40, data_offset at 40..48, data_len at 48..56.
        for field in [32usize, 40, 48] {
            for value in [u64::MAX, u64::MAX - 8, 1 << 63] {
                let mut bad = good.clone();
                bad[field..field + 8].copy_from_slice(&value.to_le_bytes());
                assert!(LoopyPack::from_bytes(bad).is_err(), "field {field} value {value}");
            }
        }
    }

    #[test]
    fn q4q_ilv4_pair_pack_roundtrip_all_iq_types() {
        use crate::synthetic::GgufBuilder;

        let types = [
            GgmlType::IQ1_S,
            GgmlType::IQ2_XXS,
            GgmlType::IQ2_XS,
            GgmlType::IQ2_S,
            GgmlType::IQ3_XXS,
            GgmlType::IQ3_S,
        ];
        let mut b = GgufBuilder::new().kv_str("general.architecture", "glimmer");
        let rows = 8usize;
        let cols_even = 512usize;
        let cols_odd = 256usize;
        let mut raw_even: Vec<(String, GgmlType, Vec<u8>)> = Vec::new();
        for (idx, &ty) in types.iter().enumerate() {
            let bb = q4q_ilv4_block_bytes(ty);
            let mut data = vec![0u8; rows * (cols_even / 256) * bb];
            for (k, byte) in data.iter_mut().enumerate() {
                // Keep f16 d fields finite/non-NaN (exponent < 0x1f).
                let in_blk = k % bb;
                *byte = if in_blk == 1 {
                    0x38 | ((idx as u8) & 0x03)
                } else {
                    ((k * 31 + idx * 17 + 7) & 0xff) as u8
                };
            }
            let name = format!("blk.{idx}.attn_q.weight");
            b.add_raw_tensor(&name, &[cols_even as u64, rows as u64], ty, data.clone());
            raw_even.push((name, ty, data));
        }
        // Odd n_blocks (cols = 256) must fall back to legacy Q4qIlv4.
        let bb_odd = q4q_ilv4_block_bytes(GgmlType::IQ3_XXS);
        let mut data_odd = vec![0u8; rows * bb_odd];
        for (k, byte) in data_odd.iter_mut().enumerate() {
            *byte = if k % bb_odd == 1 { 0x3c } else { (k as u8).wrapping_mul(13) };
        }
        b.add_raw_tensor("blk.99.attn_k.weight", &[cols_odd as u64, rows as u64], GgmlType::IQ3_XXS, data_odd.clone());

        let gguf = GgufFile::from_bytes(b.build()).unwrap();
        let packed_bytes = LoopyPack::build_to_bytes(&gguf).unwrap();
        let pack = LoopyPack::from_bytes(packed_bytes).unwrap();

        for (name, ty, raw) in &raw_even {
            let entry = pack.entry(name).expect("entry in pack");
            match entry.layout {
                PackedLayout::Q4qIlv4Pair { ggml_type, n_rows, n_cols, byte_size, .. } => {
                    assert_eq!(ggml_type, *ty);
                    assert_eq!((n_rows, n_cols), (rows, cols_even));
                    assert_eq!(byte_size, raw.len(), "{ty:?} Q4qIlv4Pair must have 0 bytes padding");
                }
                ref other => panic!("expected Q4qIlv4Pair for {name}, got {other:?}"),
            }
            let expected = crate::quant::dequantize_tensor_to_f32(*ty, raw, rows * cols_even).unwrap();
            let got = pack.dequantize_entry_to_f32(name).unwrap();
            assert_eq!(got.len(), expected.len());
            for (i, (a, b)) in got.iter().zip(expected.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{name} elem {i}: {a} != {b}");
            }
        }

        let odd_entry = pack.entry("blk.99.attn_k.weight").expect("odd entry");
        assert!(
            matches!(odd_entry.layout, PackedLayout::Q4qIlv4 { .. }),
            "odd n_blocks should fall back to Q4qIlv4, got {:?}",
            odd_entry.layout
        );
        let expected_odd =
            crate::quant::dequantize_tensor_to_f32(GgmlType::IQ3_XXS, &data_odd, rows * cols_odd)
                .unwrap();
        let got_odd = pack.dequantize_entry_to_f32("blk.99.attn_k.weight").unwrap();
        for (i, (a, b)) in got_odd.iter().zip(expected_odd.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "odd elem {i}: {a} != {b}");
        }
    }

    #[test]
    fn quantize_q3_k_iq2_xxs_iq1_s_high_cosine_and_zeros() {
        let n = 1024usize;
        // Deterministic pseudo-Gaussian weight row (Box-Muller-like sum of sinusoids).
        let mut row = vec![0.0f32; n];
        for (i, v) in row.iter_mut().enumerate() {
            let x = i as f32;
            *v = 0.04 * (x * 0.37).sin()
                + 0.03 * (x * 1.13 + 0.5).cos()
                + 0.02 * (x * 2.71 - 1.1).sin();
        }
        let cos = |a: &[f32], b: &[f32]| -> f64 {
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            dot / (na.sqrt() * nb.sqrt())
        };

        for (ty, min_cos) in [
            (GgmlType::Q3_K, 0.985f64),
            (GgmlType::IQ2_XXS, 0.945f64),
            (GgmlType::IQ1_S, 0.900f64),
        ] {
            let q = crate::quant::quantize_row(ty, &row).unwrap();
            assert_eq!(q.len(), ty.row_byte_size(n as u64).unwrap());
            let mut dq = vec![0.0f32; n];
            crate::quant::dequantize_row(ty, &q, &mut dq).unwrap();
            let c = cos(&row, &dq);
            assert!(c >= min_cos, "{ty:?} cosine {c:.4} < {min_cos}");

            let zeros = vec![0.0f32; n];
            let qz = crate::quant::quantize_row(ty, &zeros).unwrap();
            let mut dqz = vec![1.0f32; n];
            crate::quant::dequantize_row(ty, &qz, &mut dqz).unwrap();
            assert!(
                dqz.iter().all(|&v| v == 0.0),
                "{ty:?} zero row did not round-trip to zero"
            );
        }
    }

    #[test]
    fn upgrade_legacy_ilv4_pack_to_pair_is_bit_exact_and_atomic() {
        use crate::synthetic::GgufBuilder;

        let types = [
            GgmlType::IQ1_S,
            GgmlType::IQ2_XXS,
            GgmlType::IQ2_XS,
            GgmlType::IQ2_S,
            GgmlType::IQ3_XXS,
            GgmlType::IQ3_S,
        ];
        let mut b = GgufBuilder::new().kv_str("general.architecture", "glimmer");
        let rows = 12usize;
        let cols_even = 512usize;
        let cols_odd = 256usize;
        for (idx, &ty) in types.iter().enumerate() {
            let bb = q4q_ilv4_block_bytes(ty);
            let mut data = vec![0u8; rows * (cols_even / 256) * bb];
            for (k, byte) in data.iter_mut().enumerate() {
                *byte = if k % bb == 1 {
                    0x38 | ((idx as u8) & 0x03)
                } else {
                    ((k * 29 + idx * 19 + 3) & 0xff) as u8
                };
            }
            b.add_raw_tensor(
                format!("blk.{idx}.ffn_gate.weight"),
                &[cols_even as u64, rows as u64],
                ty,
                data,
            );
        }
        // Include an odd-block IQ tensor (must remain Q4qIlv4) and a Raw F32 tensor.
        let bb_odd = q4q_ilv4_block_bytes(GgmlType::IQ2_XXS);
        let mut data_odd = vec![0u8; rows * bb_odd];
        for (k, byte) in data_odd.iter_mut().enumerate() {
            *byte = if k % bb_odd == 1 { 0x3a } else { (k as u8).wrapping_mul(7) };
        }
        b.add_raw_tensor("blk.9.attn_k.weight", &[cols_odd as u64, rows as u64], GgmlType::IQ2_XXS, data_odd);
        let norm_bytes: Vec<u8> = (0..64u32).flat_map(|i| (0.5 + i as f32 * 0.01).to_le_bytes()).collect();
        b.add_raw_tensor("output_norm.weight", &[64], GgmlType::F32, norm_bytes);

        let gguf = GgufFile::from_bytes(b.build()).unwrap();
        // Force a legacy Q4qIlv4 pack using the internal helper (without mutating global env).
        let legacy_bytes = {
            let mut plan = build_plan(&gguf).unwrap();
            // Build legacy Q4qIlv4 bytes directly via `pack_q4q_ilv4_groups`.
            let mut entries = Vec::new();
            let mut jobs = Vec::new();
            let mut cur_off = 0usize;
            for t in gguf.tensors() {
                cur_off = align_up(cur_off, LOOPY_PACK_TENSOR_ALIGN);
                if let Some(words) = q4q_ilv4_words(t.ggml_type).filter(|_| q4q_ilv4_eligible(&t.name, t.ndims, &t.dims)) {
                    let n_cols = t.dims[0] as usize;
                    let n_rows = t.dims[1] as usize;
                    let n_blocks = n_cols / 256;
                    let n_groups = n_rows / 4;
                    let byte_size = n_groups * n_blocks * words * 16;
                    jobs.push(PlannedJob {
                        range_start: cur_off,
                        range_end: cur_off + byte_size,
                        kind: JobKind::Q4qIlv4Chunk {
                            src_offset: t.byte_offset as usize,
                            block_bytes: q4q_ilv4_block_bytes(t.ggml_type),
                            n_blocks,
                            words,
                            group_start: 0,
                            group_count: n_groups,
                        },
                    });
                    entries.push(PackedEntry {
                        name: t.name.clone(),
                        layout: PackedLayout::Q4qIlv4 {
                            ggml_type: t.ggml_type,
                            n_rows,
                            n_cols,
                            words,
                            offset: cur_off,
                            byte_size,
                        },
                    });
                    cur_off += byte_size;
                } else {
                    jobs.push(PlannedJob {
                        range_start: cur_off,
                        range_end: cur_off + t.byte_size,
                        kind: JobKind::CopyRaw {
                            src_offset: t.byte_offset as usize,
                            byte_size: t.byte_size,
                        },
                    });
                    entries.push(PackedEntry {
                        name: t.name.clone(),
                        layout: PackedLayout::Raw {
                            ggml_type: t.ggml_type,
                            dims: t.dims,
                            ndims: t.ndims,
                            offset: cur_off,
                            byte_size: t.byte_size,
                        },
                    });
                    cur_off += t.byte_size;
                }
            }
            let data_len = align_up(cur_off, LOOPY_PACK_PAGE_ALIGN);
            let manifest = PackManifest {
                version: LOOPY_PACK_VERSION,
                source_file_len: gguf.file_len(),
                source_fingerprint: LoopyPack::fingerprint_hex(&plan.source_fingerprint),
                entries,
            };
            plan.manifest_bytes = serde_json::to_vec(&manifest).unwrap();
            plan.n_entries = manifest.entries.len();
            plan.data_offset = align_up(HEADER_FIXED_BYTES + plan.manifest_bytes.len(), LOOPY_PACK_PAGE_ALIGN);
            plan.data_len = data_len;
            plan.jobs = jobs;
            let mut out = vec![0u8; plan.data_offset + plan.data_len];
            write_header_and_manifest(&mut out[..plan.data_offset], &plan).unwrap();
            execute_pack_jobs(&gguf, &plan, &mut out[plan.data_offset..]);
            out
        };

        let legacy_pack = LoopyPack::from_bytes(legacy_bytes.clone()).unwrap();
        assert!(legacy_pack.needs_ilv4_pair_upgrade());
        // 6 tensors * 12 rows * 2 blocks * 2 bytes wasted per block = 288 bytes saved.
        assert_eq!(legacy_pack.ilv4_pair_upgrade_savings(), 6 * rows * 2 * 2);

        // 1. In-memory upgrade check
        let (upgraded_bytes, rep) = LoopyPack::upgrade_ilv4_to_pair_bytes(&legacy_bytes).unwrap();
        assert!(rep.upgraded);
        assert_eq!(rep.tensors_upgraded, 6);
        let upgraded = LoopyPack::from_bytes(upgraded_bytes).unwrap();
        assert!(!upgraded.needs_ilv4_pair_upgrade());
        assert_eq!(upgraded.source_fingerprint(), legacy_pack.source_fingerprint());
        for t in gguf.tensors() {
            let a = legacy_pack.dequantize_entry_to_f32(&t.name).unwrap();
            let b = upgraded.dequantize_entry_to_f32(&t.name).unwrap();
            assert_eq!(a.len(), b.len());
            for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "{} elem {i} mismatch", t.name);
            }
        }

        // 2. On-disk atomic upgrade + cancel safety check
        #[cfg(unix)]
        {
            let dir = std::env::temp_dir().join(format!("loopy_upgrade_test_{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            let path = dir.join("legacy.lpack");
            fs::write(&path, &legacy_bytes).unwrap();

            assert_eq!(
                LoopyPack::inspect_ilv4_pair_upgrade_savings(&path).unwrap(),
                6 * rows * 2 * 2
            );

            // Cancelled upgrade must leave the original file intact with no leftover tmp files.
            let cancelled = LoopyPack::upgrade_ilv4_to_pair(&path, &|_, _| false);
            assert!(cancelled.is_err());
            assert_eq!(fs::read(&path).unwrap(), legacy_bytes);
            assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);

            // Real upgrade succeeds atomically and leaves no temp files.
            let report = LoopyPack::upgrade_ilv4_to_pair(&path, &|_, _| true).unwrap();
            assert!(report.upgraded);
            assert_eq!(report.tensors_upgraded, 6);
            assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
            assert_eq!(LoopyPack::inspect_ilv4_pair_upgrade_savings(&path).unwrap(), 0);

            let disk_pack = LoopyPack::open(&path).unwrap();
            assert_eq!(disk_pack.source_fingerprint(), legacy_pack.source_fingerprint());
            for t in gguf.tensors() {
                let a = legacy_pack.dequantize_entry_to_f32(&t.name).unwrap();
                let b = disk_pack.dequantize_entry_to_f32(&t.name).unwrap();
                for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                    assert_eq!(x.to_bits(), y.to_bits(), "disk {} elem {i} mismatch", t.name);
                }
            }

            // Second call is an idempotent no-op.
            let second = LoopyPack::upgrade_ilv4_to_pair(&path, &|_, _| true).unwrap();
            assert!(!second.upgraded);
            assert_eq!(second.tensors_upgraded, 0);

            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn requantize_dflash2_preset_build_and_upgrade() {
        use crate::synthetic::GgufBuilder;

        let mut b = GgufBuilder::new().kv_str("general.architecture", "dflash");
        let n_cols = 512usize;
        let n_rows = 8usize;
        let mut weights = vec![0.0f32; n_rows * n_cols];
        for (i, v) in weights.iter_mut().enumerate() {
            *v = 0.05 * ((i as f32) * 0.41).sin() + 0.02 * ((i as f32) * 1.19).cos();
        }
        let q4k_bytes: Vec<u8> = weights
            .chunks_exact(n_cols)
            .flat_map(|r| crate::quant::quantize_row_q4_k(r).unwrap())
            .collect();
        let iq2xxs_bytes: Vec<u8> = weights
            .chunks_exact(n_cols)
            .flat_map(|r| crate::quant::quantize_row_iq2_xxs(r).unwrap())
            .collect();
        b.add_raw_tensor("fc.weight", &[n_cols as u64, n_rows as u64], GgmlType::Q4_K, q4k_bytes);
        b.add_raw_tensor("blk.0.ffn_gate.weight", &[n_cols as u64, n_rows as u64], GgmlType::IQ2_XXS, iq2xxs_bytes);

        let gguf = GgufFile::from_bytes(b.build()).unwrap();
        let map = dflash2_requant_map(&gguf, DFlash2CompactPreset::CompactIq1sFfn);
        assert_eq!(map.get("fc.weight"), Some(&GgmlType::IQ2_XXS));
        assert_eq!(map.get("blk.0.ffn_gate.weight"), Some(&GgmlType::IQ1_S));

        let req_ref: HashMap<&str, GgmlType> = map.iter().map(|(k, &v)| (k.as_str(), v)).collect();
        let empty: HashSet<&str> = HashSet::new();
        let compact_bytes = LoopyPack::build_to_bytes_with_requant(&gguf, &empty, &req_ref).unwrap();
        let compact_pack = LoopyPack::from_bytes(compact_bytes).unwrap();
        assert!(matches!(
            compact_pack.entry("fc.weight").unwrap().layout,
            PackedLayout::Q4qIlv4Pair { ggml_type: GgmlType::IQ2_XXS, .. }
        ));
        assert!(matches!(
            compact_pack.entry("blk.0.ffn_gate.weight").unwrap().layout,
            PackedLayout::Q4qIlv4Pair { ggml_type: GgmlType::IQ1_S, .. }
        ));

        // Also test upgrading an already-built standard pack into compact form without the GGUF.
        let std_bytes = LoopyPack::build_to_bytes(&gguf).unwrap();
        let (up_bytes, rep) = LoopyPack::upgrade_pack_bytes_with_requant(&std_bytes, &req_ref).unwrap();
        assert!(rep.upgraded);
        assert_eq!(rep.tensors_upgraded, 2);
        let up_pack = LoopyPack::from_bytes(up_bytes).unwrap();
        assert!(matches!(
            up_pack.entry("fc.weight").unwrap().layout,
            PackedLayout::Q4qIlv4Pair { ggml_type: GgmlType::IQ2_XXS, .. }
        ));
        assert!(matches!(
            up_pack.entry("blk.0.ffn_gate.weight").unwrap().layout,
            PackedLayout::Q4qIlv4Pair { ggml_type: GgmlType::IQ1_S, .. }
        ));
        assert!(dflash2_requant_map_for_entries(up_pack.entries(), DFlash2CompactPreset::CompactIq1sFfn).is_empty());

        #[cfg(unix)]
        {
            let dir = std::env::temp_dir().join(format!("loopy_dfl_compact_test_{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            let path = dir.join("dflash.lpack");
            fs::write(&path, &std_bytes).unwrap();
            assert!(
                LoopyPack::inspect_dflash2_compact_savings(&path, DFlash2CompactPreset::CompactIq1sFfn)
                    .unwrap()
                    > 0
            );
            let rep = LoopyPack::upgrade_dflash2_compact(
                &path,
                DFlash2CompactPreset::CompactIq1sFfn,
                &|_, _| true,
            )
            .unwrap();
            assert!(rep.upgraded);
            assert_eq!(rep.tensors_upgraded, 2);
            assert_eq!(
                LoopyPack::inspect_dflash2_compact_savings(&path, DFlash2CompactPreset::CompactIq1sFfn)
                    .unwrap(),
                0
            );
            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn exl3_lpack_build_open_and_dequant_roundtrip() {
        use crate::exl3::{
            dequantize_exl3_matrix_f32, had128_iq2_xxs_row_bytes, Exl3Checkpoint, Exl3Rate,
        };
        use crate::quant::quantize_row_iq2_xxs;
        use std::io::Write;

        let dir = unique_dir("exl3_lpack");
        fs::create_dir_all(&dir).unwrap();

        let d = 256usize;
        let vocab_logical = 192usize;
        let vocab_padded = 256usize;
        let row_bytes = had128_iq2_xxs_row_bytes(d).unwrap();

        let mut seed = 0x517C_C1B7_2722_0A95u64;
        let mut next_u32 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as u32
        };

        let mut gen_ora_mat = |rows: usize, cols: usize, rate: Exl3Rate| {
            let n_bytes = rate.wire_bytes(rows, cols).unwrap();
            let mut w = vec![0u8; n_bytes];
            for ch in w.as_chunks_mut::<4>().0 {
                *ch = next_u32().to_le_bytes();
            }
            let mut su = Vec::with_capacity(cols * 2);
            for _ in 0..cols {
                let v = ((next_u32() as f64 / u32::MAX as f64) * 0.2 - 0.1) as f32;
                su.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            }
            let mut sv = Vec::with_capacity(rows * 2);
            for _ in 0..rows {
                let v = ((next_u32() as f64 / u32::MAX as f64) * 4.0 - 2.0) as f32;
                sv.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            }
            let mut ws = Vec::with_capacity(rows * 2);
            for _ in 0..rows {
                ws.extend_from_slice(&f16::from_f32(1.0).to_le_bytes());
            }
            (w, su, sv, ws)
        };

        let (q_w, q_su, q_sv, q_ws) = gen_ora_mat(d, d, Exl3Rate::K2_5);
        let (h_w, h_su, h_sv, h_ws) = gen_ora_mat(vocab_padded, d, Exl3Rate::K2);
        let mut emb_table = Vec::with_capacity(vocab_logical * row_bytes);
        for _ in 0..vocab_logical {
            let row: Vec<f32> = (0..d)
                .map(|_| ((next_u32() as f64 / u32::MAX as f64) - 0.5) as f32)
                .collect();
            emb_table.extend_from_slice(&quantize_row_iq2_xxs(&row).unwrap());
        }
        let mut emb_su = Vec::with_capacity(d * 2);
        for _ in 0..d {
            let s = if (next_u32() & 1) == 0 { 1.0f32 } else { -1.0f32 };
            emb_su.extend_from_slice(&f16::from_f32(s).to_le_bytes());
        }
        let mut norm_bf16 = Vec::with_capacity(d * 2);
        for _ in 0..d {
            norm_bf16.extend_from_slice(&((1.0f32.to_bits() >> 16) as u16).to_le_bytes());
        }

        let tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = vec![
            ("model.language_model.embed_tokens.weight", "U8", vec![vocab_logical, row_bytes], emb_table),
            ("model.language_model.embed_tokens.had128_su", "F16", vec![d], emb_su),
            ("model.language_model.layers.0.input_layernorm.weight", "BF16", vec![d], norm_bf16.clone()),
            ("model.language_model.norm.weight", "BF16", vec![d], norm_bf16),
            ("model.language_model.layers.0.self_attn.q_proj.weight", "I32", vec![d / 16, (d * Exl3Rate::K2_5.k2()) / 4], q_w),
            ("model.language_model.layers.0.self_attn.q_proj.qtip_su", "F16", vec![d], q_su),
            ("model.language_model.layers.0.self_attn.q_proj.qtip_sv", "F16", vec![d], q_sv),
            ("model.language_model.layers.0.self_attn.q_proj.weight_scale", "F16", vec![d, 1], q_ws),
            ("lm_head.weight", "I32", vec![d / 16, (vocab_padded * Exl3Rate::K2.k2()) / 4], h_w),
            ("lm_head.qtip_su", "F16", vec![d], h_su),
            ("lm_head.qtip_sv", "F16", vec![vocab_padded], h_sv),
            ("lm_head.weight_scale", "F16", vec![vocab_padded, 1], h_ws),
        ];
        let mut hmap = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, dtype, shape, data) in &tensors {
            let lo = payload.len();
            payload.extend_from_slice(data);
            hmap.insert(
                (*name).to_string(),
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [lo, payload.len()]}),
            );
        }
        let header = serde_json::Value::Object(hmap).to_string();
        {
            let mut f = File::create(dir.join("model.safetensors")).unwrap();
            f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
            f.write_all(header.as_bytes()).unwrap();
            f.write_all(&payload).unwrap();
        }
        fs::write(
            dir.join("config.json"),
            serde_json::json!({
                "model_type": "muse_glimmer",
                "text_config": {
                    "num_hidden_layers": 1,
                    "hidden_size": d,
                    "intermediate_size": d,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 2,
                    "head_dim": 128,
                    "vocab_size": vocab_logical
                },
                "quantization_config": {
                    "quant_method": "ora",
                    "use_qtip_trellis": true,
                    "qtip_codebook": "mul1",
                    "qtip_hadamard_block": 128,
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

        let ckpt = Exl3Checkpoint::open(&dir).unwrap();
        let mem_bytes = LoopyPack::build_exl3_to_bytes(&ckpt).unwrap();
        let pack = LoopyPack::from_bytes(mem_bytes.clone()).unwrap();
        assert_eq!(pack.source_fingerprint(), ckpt.fingerprint());

        // Check 64B alignment and exact dequant parity on EXL3 matrices and HAD128_IQ2_XXS embed.
        let q_entry = pack.entry("blk.0.attn_q.weight").unwrap();
        match q_entry.layout {
            PackedLayout::Exl3 {
                rate,
                n_rows,
                n_cols,
                logical_rows,
                wire_offset,
                su_offset,
                sv_offset,
                ..
            } => {
                assert_eq!(rate, Exl3Rate::K2_5);
                assert_eq!((n_rows, n_cols, logical_rows), (d, d, d));
                assert_eq!(wire_offset % LOOPY_PACK_TENSOR_ALIGN, 0);
                assert_eq!(su_offset % LOOPY_PACK_TENSOR_ALIGN, 0);
                assert_eq!(sv_offset % LOOPY_PACK_TENSOR_ALIGN, 0);
            }
            ref other => panic!("expected PackedLayout::Exl3, got {other:?}"),
        }
        let q_desc = ckpt.matrix_by_loopy_name("blk.0.attn_q.weight").unwrap();
        let q_wire = ckpt.pack_matrix_wire(q_desc).unwrap();
        let q_ref = dequantize_exl3_matrix_f32(
            &q_wire,
            ckpt.matrix_su_bytes(q_desc).unwrap(),
            ckpt.matrix_sv_bytes(q_desc).unwrap(),
            d,
            d,
            Exl3Rate::K2_5,
        )
        .unwrap();
        assert_eq!(pack.dequantize_entry_to_f32("blk.0.attn_q.weight").unwrap(), q_ref);

        let h_entry = pack.entry("output.weight").unwrap();
        assert!(matches!(
            h_entry.layout,
            PackedLayout::Exl3 {
                rate: Exl3Rate::K2,
                n_rows: 256,
                logical_rows: 192,
                ..
            }
        ));

        let emb_all = pack.dequantize_entry_to_f32("token_embd.weight").unwrap();
        let mut row7 = vec![0.0f32; d];
        ckpt.read_embed_row_f32(7, &mut row7).unwrap();
        assert_eq!(&emb_all[7 * d..8 * d], row7.as_slice());

        // Disk build + open_or_build_exl3 cache hit + low_memory parity.
        let lpack_path = dir.join("model.lpack");
        let (p1, _, built1) = LoopyPack::open_or_build_exl3(&ckpt, Some(&lpack_path)).unwrap();
        assert!(built1);
        assert_eq!(p1.raw_bytes(), mem_bytes.as_slice());
        let (_, _, built2) = LoopyPack::open_or_build_exl3(&ckpt, Some(&lpack_path)).unwrap();
        assert!(!built2);

        #[cfg(unix)]
        {
            let lm_path = dir.join("model_lowmem.lpack");
            LoopyPack::build_exl3_to_path_low_memory(&ckpt, &lm_path, &|_, _| true).unwrap();
            let lm_pack = LoopyPack::open(&lm_path).unwrap();
            assert_eq!(lm_pack.raw_bytes(), mem_bytes.as_slice());
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn exl3_qwen3_lpack_raw_and_exl3_embed_roundtrip() {
        use crate::exl3::{Exl3Checkpoint, Exl3Rate, EXL3_MUL1_MULT};
        use std::io::Write;

        let d = 256usize;
        let vocab_logical = 192usize;
        let vocab_padded = 256usize;
        let mul1 = EXL3_MUL1_MULT.to_le_bytes().to_vec();

        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u32 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as u32
        };

        let mut make_nat = |rows: usize, cols: usize, rate: Exl3Rate| {
            let mut nat = Vec::with_capacity((cols / 16) * (rows / 16) * 8 * rate.k2() * 2);
            for _ in 0..((cols / 16) * (rows / 16) * 8 * rate.k2()) {
                nat.extend_from_slice(&((next_u32() & 0xFFFF) as u16).to_le_bytes());
            }
            let su: Vec<u8> = (0..cols)
                .flat_map(|_| f16::from_f32(if (next_u32() & 1) == 0 { 1.0 } else { -1.0 }).to_le_bytes())
                .collect();
            let sv: Vec<u8> = (0..rows)
                .flat_map(|_| f16::from_f32(if (next_u32() & 1) == 0 { 0.2 } else { -0.2 }).to_le_bytes())
                .collect();
            (nat, su, sv)
        };

        let write_st = |path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]| {
            let mut hmap = serde_json::Map::new();
            let mut payload = Vec::new();
            for (name, dtype, shape, data) in tensors {
                let lo = payload.len();
                payload.extend_from_slice(data);
                hmap.insert(
                    (*name).to_string(),
                    serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [lo, payload.len()]}),
                );
            }
            let hbytes = serde_json::to_vec(&hmap).unwrap();
            let mut f = fs::File::create(path).unwrap();
            f.write_all(&(hbytes.len() as u64).to_le_bytes()).unwrap();
            f.write_all(&hbytes).unwrap();
            f.write_all(&payload).unwrap();
        };

        let norm_bf16: Vec<u8> = (0..d)
            .flat_map(|_| ((1.0f32.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let qk_norm_bf16: Vec<u8> = (0..128)
            .flat_map(|_| ((1.25f32.to_bits() >> 16) as u16).to_le_bytes())
            .collect();

        for use_exl3_embed in [false, true] {
            let dir = unique_dir(if use_exl3_embed { "exl3_qwen3_emb_trellis" } else { "exl3_qwen3_emb_bf16" });
            fs::create_dir_all(&dir).unwrap();
            let (q_nat, q_su, q_sv) = make_nat(d, d, Exl3Rate::K1_5);
            let mut tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = vec![
                ("model.layers.0.input_layernorm.weight", "BF16", vec![d], norm_bf16.clone()),
                ("model.layers.0.post_attention_layernorm.weight", "BF16", vec![d], norm_bf16.clone()),
                ("model.layers.0.self_attn.q_norm.weight", "BF16", vec![128], qk_norm_bf16.clone()),
                ("model.layers.0.self_attn.k_norm.weight", "BF16", vec![128], qk_norm_bf16.clone()),
                ("model.norm.weight", "BF16", vec![d], norm_bf16.clone()),
                ("model.layers.0.self_attn.q_proj.trellis", "I16", vec![d / 16, d / 16, 8 * Exl3Rate::K1_5.k2()], q_nat),
                ("model.layers.0.self_attn.q_proj.suh", "F16", vec![d], q_su),
                ("model.layers.0.self_attn.q_proj.svh", "F16", vec![d], q_sv),
                ("model.layers.0.self_attn.q_proj.mul1", "I32", vec![], mul1.clone()),
            ];
            if use_exl3_embed {
                let (e_nat, e_su, e_sv) = make_nat(vocab_padded, d, Exl3Rate::K4);
                tensors.push(("model.embed_tokens.trellis", "I16", vec![d / 16, vocab_padded / 16, 8 * Exl3Rate::K4.k2()], e_nat));
                tensors.push(("model.embed_tokens.suh", "F16", vec![d], e_su));
                tensors.push(("model.embed_tokens.svh", "F16", vec![vocab_padded], e_sv));
                tensors.push(("model.embed_tokens.mul1", "I32", vec![], mul1.clone()));
            } else {
                let raw_emb: Vec<u8> = (0..vocab_logical * d)
                    .flat_map(|i| {
                        let v = (i as f32 * 1e-4) - 0.25;
                        ((v.to_bits() >> 16) as u16).to_le_bytes()
                    })
                    .collect();
                tensors.push(("model.embed_tokens.weight", "BF16", vec![vocab_logical, d], raw_emb));
            }
            write_st(&dir.join("model.safetensors"), &tensors);
            fs::write(
                dir.join("config.json"),
                serde_json::json!({
                    "model_type": "qwen3",
                    "num_hidden_layers": 1,
                    "hidden_size": d,
                    "intermediate_size": 512,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 1,
                    "head_dim": 128,
                    "vocab_size": vocab_logical,
                    "tie_word_embeddings": true,
                    "quantization_config": {"quant_method": "exl3", "codebook": "mul1"}
                })
                .to_string(),
            )
            .unwrap();

            let ckpt = Exl3Checkpoint::open(&dir).unwrap();
            let mem_bytes = LoopyPack::build_exl3_to_bytes(&ckpt).unwrap();
            let pack = LoopyPack::from_bytes(mem_bytes.clone()).unwrap();
            assert!(pack.entry("blk.0.attn_q_norm.weight").is_some());
            assert!(pack.entry("blk.0.attn_k_norm.weight").is_some());
            assert!(pack.entry("blk.0.ffn_norm.weight").is_some());
            let emb_entry = pack.entry("token_embd.weight").unwrap();
            if use_exl3_embed {
                assert!(matches!(
                    emb_entry.layout,
                    PackedLayout::Exl3 {
                        rate: Exl3Rate::K4,
                        n_rows: 256,
                        logical_rows: 192,
                        ..
                    }
                ));
            } else {
                assert!(matches!(
                    emb_entry.layout,
                    PackedLayout::Raw {
                        ggml_type: GgmlType::BF16,
                        ..
                    }
                ));
            }
            #[cfg(unix)]
            {
                let lm_path = dir.join("qwen3_lowmem.lpack");
                LoopyPack::build_exl3_to_path_low_memory(&ckpt, &lm_path, &|_, _| true).unwrap();
                let lm_pack = LoopyPack::open(&lm_path).unwrap();
                assert_eq!(lm_pack.raw_bytes(), mem_bytes.as_slice());
            }
            let _ = fs::remove_dir_all(&dir);
        }
    }
}
