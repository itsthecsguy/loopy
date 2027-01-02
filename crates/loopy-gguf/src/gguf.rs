use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;

use crate::error::{GgufError, Result};
use crate::quant::{dequantize_tensor_to_f32, GgmlType};

pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";
pub const GGUF_DEFAULT_ALIGNMENT: usize = 32;

/// Deepest allowed nesting of metadata arrays. An array stored directly in a key has depth 1.
const MAX_ARRAY_DEPTH: usize = 16;
/// Smallest metadata entry: key length (8), value type (4), one value byte.
const MIN_KV_BYTES: usize = 13;
/// Smallest tensor entry: name length (8), ndims (4), one dim (8), type (4), offset (8).
const MIN_TENSOR_BYTES: usize = 32;
/// Most entries reserved up front for containers whose in-memory entry is larger than its
/// smallest encoding in the file. Larger containers grow as entries are read.
const MAX_PREALLOC_ENTRIES: usize = 1 << 16;

#[derive(Clone, Debug, PartialEq)]
pub enum GgufArray {
    U8(Vec<u8>),
    I8(Vec<i8>),
    U16(Vec<u16>),
    I16(Vec<i16>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    F32(Vec<f32>),
    Bool(Vec<bool>),
    String(Vec<String>),
    U64(Vec<u64>),
    I64(Vec<i64>),
    F64(Vec<f64>),
    Nested(Vec<GgufArray>),
}

impl GgufArray {
    pub fn len(&self) -> usize {
        match self {
            Self::U8(v) => v.len(),
            Self::I8(v) => v.len(),
            Self::U16(v) => v.len(),
            Self::I16(v) => v.len(),
            Self::U32(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::F32(v) => v.len(),
            Self::Bool(v) => v.len(),
            Self::String(v) => v.len(),
            Self::U64(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::F64(v) => v.len(),
            Self::Nested(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(GgufArray),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v as u64),
            Self::U16(v) => Some(v as u64),
            Self::U32(v) => Some(v as u64),
            Self::U64(v) => Some(v),
            Self::I8(v) if v >= 0 => Some(v as u64),
            Self::I16(v) if v >= 0 => Some(v as u64),
            Self::I32(v) if v >= 0 => Some(v as u64),
            Self::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::U8(v) => Some(v as i64),
            Self::U16(v) => Some(v as i64),
            Self::U32(v) => Some(v as i64),
            Self::U64(v) => i64::try_from(v).ok(),
            Self::I8(v) => Some(v as i64),
            Self::I16(v) => Some(v as i64),
            Self::I32(v) => Some(v as i64),
            Self::I64(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_u32(&self) -> Option<u32> {
        self.as_u64().and_then(|v| u32::try_from(v).ok())
    }

    pub fn as_i32(&self) -> Option<i32> {
        self.as_i64().and_then(|v| i32::try_from(v).ok())
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().and_then(|v| usize::try_from(v).ok())
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::F32(v) => Some(v as f64),
            Self::F64(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&GgufArray> {
        match self {
            Self::Array(arr) => Some(arr),
            _ => None,
        }
    }

    pub fn as_str_slice(&self) -> Option<&[String]> {
        match self {
            Self::Array(GgufArray::String(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_f32_slice(&self) -> Option<&[f32]> {
        match self {
            Self::Array(GgufArray::F32(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_i32_vec(&self) -> Option<Vec<i32>> {
        match self {
            Self::Array(GgufArray::I32(v)) => Some(v.clone()),
            Self::Array(GgufArray::U32(v)) => {
                v.iter().map(|&x| i32::try_from(x).ok()).collect()
            }
            _ => None,
        }
    }

    pub fn as_usize_vec(&self) -> Option<Vec<usize>> {
        match self {
            Self::Array(GgufArray::U32(v)) => Some(v.iter().map(|&x| x as usize).collect()),
            Self::Array(GgufArray::I32(v)) => v.iter().map(|&x| usize::try_from(x).ok()).collect(),
            Self::Array(GgufArray::U64(v)) => v.iter().map(|&x| usize::try_from(x).ok()).collect(),
            Self::Array(GgufArray::I64(v)) => v.iter().map(|&x| usize::try_from(x).ok()).collect(),
            _ => None,
        }
    }

    pub fn as_bool_vec(&self) -> Option<Vec<bool>> {
        match self {
            Self::Array(GgufArray::Bool(v)) => Some(v.clone()),
            Self::Array(GgufArray::U8(v)) => Some(v.iter().map(|&x| x != 0).collect()),
            Self::Array(GgufArray::I32(v)) => Some(v.iter().map(|&x| x != 0).collect()),
            Self::Array(GgufArray::U32(v)) => Some(v.iter().map(|&x| x != 0).collect()),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub dims: [u64; 4],
    pub ndims: u32,
    pub ggml_type: GgmlType,
    /// Offset relative to `GgufFile::data_offset()`.
    pub byte_offset: u64,
    pub byte_size: usize,
}

impl TensorInfo {
    pub fn n_elements(&self) -> usize {
        (self.dims[0] * self.dims[1] * self.dims[2] * self.dims[3]) as usize
    }

    pub fn dims_slice(&self) -> &[u64] {
        &self.dims[..(self.ndims as usize).min(4)]
    }

    pub fn abs_offset(&self, data_offset: usize) -> usize {
        data_offset + self.byte_offset as usize
    }
}

enum Backing {
    Mmap(Mmap),
    Owned(Vec<u8>),
}

impl Backing {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Mmap(m) => m.as_ref(),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

/// Zero-copy GGUF v3 reader backed by `memmap2::Mmap` or an owned byte buffer.
pub struct GgufFile {
    backing: Backing,
    file: Option<File>,
    path: Option<PathBuf>,
    version: u32,
    alignment: usize,
    data_offset: usize,
    kv_count: usize,
    kv_end_offset: usize,
    metadata: HashMap<String, GgufValue>,
    tensors: Vec<TensorInfo>,
    tensor_index: HashMap<String, usize>,
}

impl GgufFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let file = File::open(&path_buf)?;
        // Safety: GGUF files are opened read-only and treated as immutable backing storage.
        let mmap = unsafe { Mmap::map(&file)? };
        Self::parse(Backing::Mmap(mmap), Some(file), Some(path_buf))
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::parse(Backing::Owned(bytes), None, None)
    }

    fn parse(backing: Backing, file: Option<File>, path: Option<PathBuf>) -> Result<Self> {
        let data = backing.as_slice();
        let mut cursor = Cursor::new(data);

        let magic = cursor.read_exact_array::<4>()?;
        if magic != GGUF_MAGIC {
            return Err(GgufError::InvalidMagic(magic));
        }

        let version = cursor.read_u32()?;
        if version != 3 {
            return Err(GgufError::UnsupportedVersion(version));
        }

        // The counts come from the file. Check them against the bytes that are left
        // before they size any allocation.
        let raw_tensor_count = cursor.read_u64()?;
        let raw_kv_count = cursor.read_u64()?;
        let tensor_count =
            cursor.check_count("tensor count", raw_tensor_count, MIN_TENSOR_BYTES)?;
        let kv_count = cursor.check_count("metadata count", raw_kv_count, MIN_KV_BYTES)?;

        let mut metadata = HashMap::with_capacity(kv_count.min(MAX_PREALLOC_ENTRIES));
        for _ in 0..kv_count {
            let key = cursor.read_string()?;
            let val_type = cursor.read_u32()?;
            let val = read_gguf_value(&mut cursor, val_type)?;
            metadata.insert(key, val);
        }
        let kv_end_offset = cursor.pos;
        // The metadata is consumed, so the bound on the tensor table is tighter now.
        cursor.check_count("tensor count", raw_tensor_count, MIN_TENSOR_BYTES)?;

        let alignment = match metadata.get("general.alignment") {
            Some(v) => {
                let a = v.as_usize().ok_or_else(|| GgufError::MetadataTypeMismatch {
                    key: "general.alignment".into(),
                    expected: "integer",
                })?;
                if a == 0 || !a.is_power_of_two() {
                    return Err(GgufError::InvalidAlignment(a));
                }
                a
            }
            None => GGUF_DEFAULT_ALIGNMENT,
        };

        let mut tensors = Vec::with_capacity(tensor_count.min(MAX_PREALLOC_ENTRIES));
        let mut tensor_index = HashMap::with_capacity(tensor_count.min(MAX_PREALLOC_ENTRIES));
        for i in 0..tensor_count {
            let name = cursor.read_string()?;
            let ndims = cursor.read_u32()?;
            if ndims == 0 || ndims > 4 {
                return Err(GgufError::InvalidTensorShape {
                    name,
                    reason: format!("unsupported ndims={ndims}"),
                });
            }
            let mut dims = [1u64; 4];
            for (d, slot) in dims.iter_mut().enumerate().take(ndims as usize) {
                let dim = cursor.read_u64()?;
                if dim == 0 {
                    return Err(GgufError::InvalidTensorShape {
                        name,
                        reason: format!("zero dimension at axis {d}"),
                    });
                }
                *slot = dim;
            }
            let raw_type = cursor.read_u32()?;
            let ggml_type = GgmlType::from_u32(raw_type)?;
            let byte_offset = cursor.read_u64()?;
            let byte_size = ggml_type.tensor_byte_size(&dims)?;

            if tensor_index.insert(name.clone(), i).is_some() {
                return Err(GgufError::DuplicateTensor(name));
            }
            tensors.push(TensorInfo {
                name,
                dims,
                ndims,
                ggml_type,
                byte_offset,
                byte_size,
            });
        }

        let data_offset = if tensor_count == 0 {
            cursor.pos
        } else {
            let rem = cursor.pos % alignment;
            if rem == 0 {
                cursor.pos
            } else {
                cursor.pos + (alignment - rem)
            }
        };

        if data_offset > data.len() {
            return Err(GgufError::UnexpectedEof {
                offset: cursor.pos,
                need: data_offset - cursor.pos,
            });
        }

        for t in &tensors {
            let start = data_offset
                .checked_add(usize::try_from(t.byte_offset).map_err(|_| {
                    GgufError::InvalidTensorShape {
                        name: t.name.clone(),
                        reason: "tensor offset overflow".into(),
                    }
                })?)
                .ok_or_else(|| GgufError::InvalidTensorShape {
                    name: t.name.clone(),
                    reason: "tensor offset overflow".into(),
                })?;
            let end = start.checked_add(t.byte_size).ok_or_else(|| {
                GgufError::InvalidTensorShape {
                    name: t.name.clone(),
                    reason: "tensor end offset overflow".into(),
                }
            })?;
            if end > data.len() {
                return Err(GgufError::UnexpectedEof {
                    offset: start,
                    need: t.byte_size,
                });
            }
        }

        Ok(Self {
            backing,
            file,
            path,
            version,
            alignment,
            data_offset,
            kv_count,
            kv_end_offset,
            metadata,
            tensors,
            tensor_index,
        })
    }

    /// Writes a valid slim GGUF v3 file containing all original metadata (plus
    /// `loopy.pack.fingerprint`) and ONLY the tensors listed in `keep_tensors` (which exist in
    /// `self`). Used on iOS so the phone keeps only `token_embd` + `output` + metadata beside a
    /// lean `.lpack` (~9 GB total instead of ~18 GB).
    pub fn write_slim(
        &self,
        dst_path: impl AsRef<Path>,
        keep_tensors: &[&str],
        pack_fingerprint_hex: &str,
    ) -> Result<()> {
        self.write_slim_with_options(dst_path, keep_tensors, pack_fingerprint_hex, &[], &[])
    }

    /// Writes a valid slim GGUF v3 file with optional KV prefix stripping (e.g. `"tokenizer."`
    /// for standalone drafters that never load their own tokenizer, saving ~12.5 MiB) and
    /// optional row-wise `Q4_0` requantization for CPU-only tables listed in `requant_q4_0`
    /// (e.g. DFlash-2 `selector_predecessor`/`selector_successor`, halving ~105 MiB -> ~55 MiB).
    pub fn write_slim_with_options(
        &self,
        dst_path: impl AsRef<Path>,
        keep_tensors: &[&str],
        pack_fingerprint_hex: &str,
        strip_kv_prefixes: &[&str],
        requant_q4_0: &[&str],
    ) -> Result<()> {
        use std::io::Write;
        let dst_path = dst_path.as_ref();
        if let Some(parent) = dst_path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let align = self.alignment.max(GGUF_DEFAULT_ALIGNMENT);
        let align_up = |v: usize| -> usize {
            let r = v % align;
            if r == 0 { v } else { v + (align - r) }
        };

        struct OutTensor<'a> {
            info: &'a TensorInfo,
            out_type: GgmlType,
            out_bytes: usize,
            requant: bool,
        }
        let mut kept: Vec<OutTensor<'_>> = Vec::with_capacity(keep_tensors.len());
        for &name in keep_tensors {
            let Some(info) = self.tensor(name) else { continue };
            let do_rq = requant_q4_0.contains(&name)
                && info.ggml_type != GgmlType::Q4_0
                && info.dims[0].is_multiple_of(32);
            let (out_type, out_bytes) = if do_rq {
                (GgmlType::Q4_0, GgmlType::Q4_0.tensor_byte_size(&info.dims)?)
            } else {
                (info.ggml_type, info.byte_size)
            };
            kept.push(OutTensor {
                info,
                out_type,
                out_bytes,
                requant: do_rq,
            });
        }

        let mut offsets: Vec<u64> = Vec::with_capacity(kept.len());
        let mut cur = 0usize;
        for t in &kept {
            cur = align_up(cur);
            offsets.push(cur as u64);
            cur += t.out_bytes;
        }

        // Collect byte spans of KVs to keep verbatim from `[24..self.kv_end_offset]`.
        let raw = self.backing.as_slice();
        let (kept_kv_spans, kept_kv_count): (Vec<(usize, usize)>, usize) =
            if strip_kv_prefixes.is_empty() {
                (vec![(24, self.kv_end_offset)], self.kv_count)
            } else {
                let mut cursor = Cursor::new(&raw[..self.kv_end_offset]);
                cursor.pos = 24;
                let mut spans = Vec::with_capacity(self.kv_count);
                for _ in 0..self.kv_count {
                    let start = cursor.pos;
                    let key = cursor.read_string()?;
                    let val_type = cursor.read_u32()?;
                    let _ = read_gguf_value(&mut cursor, val_type)?;
                    let end = cursor.pos;
                    if !strip_kv_prefixes.iter().any(|p| key.starts_with(p)) {
                        spans.push((start, end));
                    }
                }
                let cnt = spans.len();
                (spans, cnt)
            };
        let kv_bytes_len: usize = kept_kv_spans.iter().map(|&(s, e)| e - s).sum();

        let tmp_path = dst_path.with_extension(format!("slim.tmp.{}", std::process::id()));
        let written = (|| -> Result<()> {
            let mut f = File::create(&tmp_path)?;
            let extra_kv = !self.metadata.contains_key("loopy.pack.fingerprint");
            let new_kv_count = kept_kv_count + usize::from(extra_kv);

            // Header
            f.write_all(&GGUF_MAGIC)?;
            f.write_all(&3u32.to_le_bytes())?;
            f.write_all(&(kept.len() as u64).to_le_bytes())?;
            f.write_all(&(new_kv_count as u64).to_le_bytes())?;

            // Kept KV bytes verbatim
            for &(s, e) in &kept_kv_spans {
                f.write_all(&raw[s..e])?;
            }

            // Append `loopy.pack.fingerprint` string KV
            if extra_kv {
                let k = b"loopy.pack.fingerprint";
                let v = pack_fingerprint_hex.as_bytes();
                f.write_all(&(k.len() as u64).to_le_bytes())?;
                f.write_all(k)?;
                f.write_all(&8u32.to_le_bytes())?; // GGUF_TYPE_STRING
                f.write_all(&(v.len() as u64).to_le_bytes())?;
                f.write_all(v)?;
            }

            // Tensor table
            let mut pos = 24
                + kv_bytes_len
                + if extra_kv {
                    8 + b"loopy.pack.fingerprint".len() + 4 + 8 + pack_fingerprint_hex.len()
                } else {
                    0
                };
            for (t, &off) in kept.iter().zip(&offsets) {
                let nb = t.info.name.as_bytes();
                f.write_all(&(nb.len() as u64).to_le_bytes())?;
                f.write_all(nb)?;
                f.write_all(&t.info.ndims.to_le_bytes())?;
                for &dim in t.info.dims.iter().take(t.info.ndims as usize) {
                    f.write_all(&dim.to_le_bytes())?;
                }
                f.write_all(&(t.out_type as u32).to_le_bytes())?;
                f.write_all(&off.to_le_bytes())?;
                pos += 8 + nb.len() + 4 + (t.info.ndims as usize) * 8 + 4 + 8;
            }

            // Pad to data alignment
            let data_start = if kept.is_empty() { pos } else { align_up(pos) };
            if data_start > pos {
                let pad = vec![0u8; data_start - pos];
                f.write_all(&pad)?;
            }

            // Stream kept tensor bytes (or requantize row-by-row to Q4_0)
            let data_slice = self.gguf_data_slice();
            let mut written_data = 0usize;
            for (t, &off) in kept.iter().zip(&offsets) {
                let off_u = off as usize;
                if off_u > written_data {
                    let pad = vec![0u8; off_u - written_data];
                    f.write_all(&pad)?;
                    written_data = off_u;
                }
                let src = &data_slice[t.info.byte_offset as usize..t.info.byte_offset as usize + t.info.byte_size];
                if t.requant {
                    let cols = t.info.dims[0] as usize;
                    let rows = t.info.n_elements() / cols;
                    let src_row_bytes = t.info.ggml_type.row_byte_size(cols as u64)?;
                    let dst_row_bytes = GgmlType::Q4_0.row_byte_size(cols as u64)?;
                    let mut tmp_f32 = vec![0.0f32; cols];
                    let mut out_chunk = Vec::with_capacity((4096.min(rows)) * dst_row_bytes);
                    for r in 0..rows {
                        crate::quant::dequantize_row(
                            t.info.ggml_type,
                            &src[r * src_row_bytes..(r + 1) * src_row_bytes],
                            &mut tmp_f32,
                        )?;
                        let qrow = crate::quant::quantize_row_q4_0(&tmp_f32)?;
                        out_chunk.extend_from_slice(&qrow);
                        if out_chunk.len() >= 4 << 20 {
                            f.write_all(&out_chunk)?;
                            out_chunk.clear();
                        }
                    }
                    if !out_chunk.is_empty() {
                        f.write_all(&out_chunk)?;
                    }
                } else {
                    for chunk in src.chunks(8 << 20) {
                        f.write_all(chunk)?;
                    }
                }
                written_data += t.out_bytes;
            }
            f.sync_all()?;
            Ok(())
        })();

        let res = written.and_then(|()| Ok(std::fs::rename(&tmp_path, dst_path)?));
        if res.is_err() {
            let _ = std::fs::remove_file(&tmp_path);
        }
        res
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    pub fn alignment(&self) -> usize {
        self.alignment
    }

    pub fn data_offset(&self) -> usize {
        self.data_offset
    }

    pub fn file_len(&self) -> usize {
        self.backing.as_slice().len()
    }

    pub fn raw_bytes(&self) -> &[u8] {
        self.backing.as_slice()
    }

    /// Underlying read-only file handle when opened from disk via `GgufFile::open`.
    pub fn backing_file(&self) -> Option<&File> {
        self.file.as_ref()
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn gguf_data_slice(&self) -> &[u8] {
        &self.backing.as_slice()[self.data_offset..]
    }

    pub fn data_ptr(&self) -> *const u8 {
        self.gguf_data_slice().as_ptr()
    }

    pub fn metadata(&self) -> &HashMap<String, GgufValue> {
        &self.metadata
    }

    pub fn get_metadata(&self, key: &str) -> Option<&GgufValue> {
        self.metadata.get(key)
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(GgufValue::as_str)
    }

    pub fn get_u32(&self, key: &str) -> Option<u32> {
        self.metadata.get(key).and_then(GgufValue::as_u32)
    }

    pub fn get_i32(&self, key: &str) -> Option<i32> {
        self.metadata.get(key).and_then(GgufValue::as_i32)
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.metadata.get(key).and_then(GgufValue::as_u64)
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key).and_then(GgufValue::as_f32)
    }

    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.metadata.get(key).and_then(GgufValue::as_bool)
    }

    pub fn require_metadata(&self, key: &str) -> Result<&GgufValue> {
        self.metadata
            .get(key)
            .ok_or_else(|| GgufError::MissingMetadata(key.to_string()))
    }

    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_index.get(name).map(|&idx| &self.tensors[idx])
    }

    pub fn require_tensor(&self, name: &str) -> Result<&TensorInfo> {
        self.tensor(name)
            .ok_or_else(|| GgufError::MissingTensor(name.to_string()))
    }

    pub fn tensor_data(&self, info: &TensorInfo) -> &[u8] {
        let start = info.byte_offset as usize;
        &self.gguf_data_slice()[start..start + info.byte_size]
    }

    pub fn tensor_bytes_by_name(&self, name: &str) -> Result<&[u8]> {
        let info = self.require_tensor(name)?;
        Ok(self.tensor_data(info))
    }

    pub fn dequantize_tensor(&self, name: &str) -> Result<Vec<f32>> {
        let info = self.require_tensor(name)?;
        let bytes = self.tensor_data(info);
        dequantize_tensor_to_f32(info.ggml_type, bytes, info.n_elements())
    }

    pub fn total_tensor_bytes(&self) -> usize {
        self.tensors.iter().map(|t| t.byte_size).sum()
    }

    /// Summary `(ggml_type, tensor_count, total_bytes)` sorted by descending byte footprint.
    pub fn quant_type_counts(&self) -> Vec<(GgmlType, usize, usize)> {
        let mut counts: HashMap<GgmlType, (usize, usize)> = HashMap::new();
        for t in &self.tensors {
            let entry = counts.entry(t.ggml_type).or_insert((0, 0));
            entry.0 += 1;
            entry.1 += t.byte_size;
        }
        let mut out: Vec<(GgmlType, usize, usize)> = counts
            .into_iter()
            .map(|(ty, (cnt, bytes))| (ty, cnt, bytes))
            .collect();
        out.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.name().cmp(b.0.name())));
        out
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_slice(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or(GgufError::UnexpectedEof {
                offset: self.pos,
                need: len,
            })?;
        if end > self.data.len() {
            return Err(GgufError::UnexpectedEof {
                offset: self.pos,
                need: len,
            });
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    /// Returns `count` as `usize` if the rest of the file can hold that many elements of
    /// at least `min_elem_bytes` each.
    fn check_count(&self, what: &'static str, count: u64, min_elem_bytes: usize) -> Result<usize> {
        let max = self.remaining() / min_elem_bytes;
        match usize::try_from(count) {
            Ok(n) if n <= max => Ok(n),
            _ => Err(GgufError::CountTooLarge {
                what,
                count,
                max,
                offset: self.pos,
            }),
        }
    }

    fn read_exact_array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let s = self.read_slice(N)?;
        let mut arr = [0u8; N];
        arr.copy_from_slice(s);
        Ok(arr)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_slice(1)?[0])
    }

    fn read_i8(&mut self) -> Result<i8> {
        Ok(self.read_u8()? as i8)
    }

    fn read_u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.read_exact_array::<2>()?))
    }

    fn read_i16(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(self.read_exact_array::<2>()?))
    }

    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_exact_array::<4>()?))
    }

    fn read_i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.read_exact_array::<4>()?))
    }

    fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_exact_array::<8>()?))
    }

    fn read_i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.read_exact_array::<8>()?))
    }

    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.read_exact_array::<4>()?))
    }

    fn read_f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.read_exact_array::<8>()?))
    }

    fn read_bool(&mut self) -> Result<bool> {
        Ok(self.read_u8()? != 0)
    }

    fn read_string(&mut self) -> Result<String> {
        let len = usize::try_from(self.read_u64()?).map_err(|_| GgufError::UnexpectedEof {
            offset: self.pos,
            need: 0,
        })?;
        let bytes = self.read_slice(len)?;
        let s = std::str::from_utf8(bytes)?;
        Ok(s.to_owned())
    }
}

fn read_gguf_value(c: &mut Cursor<'_>, val_type: u32) -> Result<GgufValue> {
    match val_type {
        0 => Ok(GgufValue::U8(c.read_u8()?)),
        1 => Ok(GgufValue::I8(c.read_i8()?)),
        2 => Ok(GgufValue::U16(c.read_u16()?)),
        3 => Ok(GgufValue::I16(c.read_i16()?)),
        4 => Ok(GgufValue::U32(c.read_u32()?)),
        5 => Ok(GgufValue::I32(c.read_i32()?)),
        6 => Ok(GgufValue::F32(c.read_f32()?)),
        7 => Ok(GgufValue::Bool(c.read_bool()?)),
        8 => Ok(GgufValue::String(c.read_string()?)),
        9 => Ok(GgufValue::Array(read_gguf_array(c, 1)?)),
        10 => Ok(GgufValue::U64(c.read_u64()?)),
        11 => Ok(GgufValue::I64(c.read_i64()?)),
        12 => Ok(GgufValue::F64(c.read_f64()?)),
        _ => Err(GgufError::UnknownMetadataType(val_type)),
    }
}

/// Smallest encoding of one array element of GGUF type `elem_type`, in bytes.
fn min_array_elem_bytes(elem_type: u32) -> Option<usize> {
    match elem_type {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        // A string is at least its u64 length.
        8 => Some(8),
        // A nested array is at least its element type (4) and count (8).
        9 => Some(12),
        10..=12 => Some(8),
        _ => None,
    }
}

fn read_gguf_array(c: &mut Cursor<'_>, depth: usize) -> Result<GgufArray> {
    if depth > MAX_ARRAY_DEPTH {
        return Err(GgufError::ArrayTooDeep {
            max: MAX_ARRAY_DEPTH,
            offset: c.pos,
        });
    }
    let elem_type = c.read_u32()?;
    let raw_count = c.read_u64()?;
    let elem_bytes =
        min_array_elem_bytes(elem_type).ok_or(GgufError::UnknownMetadataType(elem_type))?;
    let count = c.check_count("array length", raw_count, elem_bytes)?;
    match elem_type {
        0 => {
            let mut v = Vec::with_capacity(count);
            for _ in 0..count {
                v.push(c.read_u8()?);
            }
            Ok(GgufArray::U8(v))
        }
        1 => {
            let mut v = Vec::with_capacity(count);
            for _ in 0..count {
                v.push(c.read_i8()?);
            }
            Ok(GgufArray::I8(v))
        }
        2 => {
            let mut v = Vec::with_capacity(count);
            for _ in 0..count {
                v.push(c.read_u16()?);
            }
            Ok(GgufArray::U16(v))
        }
        3 => {
            let mut v = Vec::with_capacity(count);
            for _ in 0..count {
                v.push(c.read_i16()?);
            }
            Ok(GgufArray::I16(v))
        }
        4 => {
            let mut v = Vec::with_capacity(count);
            for _ in 0..count {
                v.push(c.read_u32()?);
            }
            Ok(GgufArray::U32(v))
        }
        5 => {
            let mut v = Vec::with_capacity(count);
            for _ in 0..count {
                v.push(c.read_i32()?);
            }
            Ok(GgufArray::I32(v))
        }
        6 => {
            let mut v = Vec::with_capacity(count);
            for _ in 0..count {
                v.push(c.read_f32()?);
            }
            Ok(GgufArray::F32(v))
        }
        7 => {
            let mut v = Vec::with_capacity(count);
            for _ in 0..count {
                v.push(c.read_bool()?);
            }
            Ok(GgufArray::Bool(v))
        }
        8 => {
            let mut v = Vec::with_capacity(count.min(MAX_PREALLOC_ENTRIES));
            for _ in 0..count {
                v.push(c.read_string()?);
            }
            Ok(GgufArray::String(v))
        }
        9 => {
            let mut v = Vec::with_capacity(count.min(MAX_PREALLOC_ENTRIES));
            for _ in 0..count {
                v.push(read_gguf_array(c, depth + 1)?);
            }
            Ok(GgufArray::Nested(v))
        }
        10 => {
            let mut v = Vec::with_capacity(count);
            for _ in 0..count {
                v.push(c.read_u64()?);
            }
            Ok(GgufArray::U64(v))
        }
        11 => {
            let mut v = Vec::with_capacity(count);
            for _ in 0..count {
                v.push(c.read_i64()?);
            }
            Ok(GgufArray::I64(v))
        }
        12 => {
            let mut v = Vec::with_capacity(count);
            for _ in 0..count {
                v.push(c.read_f64()?);
            }
            Ok(GgufArray::F64(v))
        }
        _ => Err(GgufError::UnknownMetadataType(elem_type)),
    }
}

#[cfg(test)]
mod header_limit_tests {
    use super::*;

    fn header(tensor_count: u64, kv_count: u64) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&GGUF_MAGIC);
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&tensor_count.to_le_bytes());
        b.extend_from_slice(&kv_count.to_le_bytes());
        b
    }

    fn push_key(b: &mut Vec<u8>, key: &str) {
        b.extend_from_slice(&(key.len() as u64).to_le_bytes());
        b.extend_from_slice(key.as_bytes());
    }

    /// One metadata entry holding arrays nested `depth` levels deep. The innermost array
    /// is an empty `u8` array.
    fn nested_array_file(depth: usize) -> Vec<u8> {
        let mut b = header(0, 1);
        push_key(&mut b, "k");
        b.extend_from_slice(&9u32.to_le_bytes());
        for _ in 1..depth {
            b.extend_from_slice(&9u32.to_le_bytes());
            b.extend_from_slice(&1u64.to_le_bytes());
        }
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b
    }

    fn open_err(bytes: Vec<u8>) -> GgufError {
        match GgufFile::from_bytes(bytes) {
            Ok(_) => panic!("file parsed"),
            Err(e) => e,
        }
    }

    #[test]
    fn huge_header_counts_are_errors() {
        for (tensors, kvs) in [
            (u64::MAX, 0),
            (0, u64::MAX),
            (u64::MAX, u64::MAX),
            (1 << 40, 0),
            (0, 1 << 40),
            (1 << 62, 1 << 62),
            (1, 0),
            (0, 1),
        ] {
            let bytes = header(tensors, kvs);
            assert_eq!(bytes.len(), 24);
            let err = open_err(bytes);
            assert!(
                matches!(err, GgufError::CountTooLarge { .. }),
                "tensors={tensors} kvs={kvs}: {err}"
            );
        }
        assert!(GgufFile::from_bytes(header(0, 0)).is_ok());
    }

    #[test]
    fn tensor_count_is_checked_again_after_metadata() {
        // 64 bytes follow the header, so the first check allows two tensors. The metadata
        // entry uses most of them and leaves room for one.
        let mut b = header(2, 1);
        push_key(&mut b, "k");
        b.extend_from_slice(&8u32.to_le_bytes());
        b.extend_from_slice(&7u64.to_le_bytes());
        b.extend_from_slice(b"padding");
        b.resize(24 + 64, 0);
        let err = open_err(b);
        assert!(
            matches!(err, GgufError::CountTooLarge { what: "tensor count", count: 2, max: 1, .. }),
            "{err}"
        );
    }

    #[test]
    fn huge_array_lengths_are_errors() {
        for elem_type in 0u32..=12 {
            for count in [u64::MAX, 1 << 40, 1 << 61, 3] {
                let mut b = header(0, 1);
                push_key(&mut b, "k");
                b.extend_from_slice(&9u32.to_le_bytes());
                b.extend_from_slice(&elem_type.to_le_bytes());
                b.extend_from_slice(&count.to_le_bytes());
                // Two spare bytes. Three elements of any type need more.
                b.extend_from_slice(&[0, 0]);
                let err = open_err(b);
                assert!(
                    matches!(err, GgufError::CountTooLarge { what: "array length", .. }),
                    "elem_type={elem_type} count={count}: {err}"
                );
            }
        }
    }

    #[test]
    fn array_that_fills_the_file_exactly_still_parses() {
        let mut b = header(0, 1);
        push_key(&mut b, "k");
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(&3u64.to_le_bytes());
        for v in [7u32, 8, 9] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        let g = GgufFile::from_bytes(b).unwrap();
        assert_eq!(
            g.get_metadata("k"),
            Some(&GgufValue::Array(GgufArray::U32(vec![7, 8, 9])))
        );
    }

    #[test]
    fn nested_arrays_parse_up_to_the_depth_limit() {
        let g = GgufFile::from_bytes(nested_array_file(MAX_ARRAY_DEPTH)).unwrap();
        let mut arr = g.get_metadata("k").and_then(GgufValue::as_array).unwrap();
        let mut depth = 1;
        while let GgufArray::Nested(inner) = arr {
            assert_eq!(inner.len(), 1);
            arr = &inner[0];
            depth += 1;
        }
        assert_eq!(depth, MAX_ARRAY_DEPTH);
        assert_eq!(arr, &GgufArray::U8(Vec::new()));

        let err = open_err(nested_array_file(MAX_ARRAY_DEPTH + 1));
        assert!(matches!(err, GgufError::ArrayTooDeep { max: MAX_ARRAY_DEPTH, .. }), "{err}");
    }

    #[test]
    fn deeply_nested_array_is_an_error_not_a_stack_overflow() {
        // Without the depth limit this recursed 200,000 frames deep and overflowed the stack.
        let err = open_err(nested_array_file(200_000));
        assert!(matches!(err, GgufError::ArrayTooDeep { .. }), "{err}");
    }
}
