use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use half::f16;
use memmap2::Mmap;
use serde::Deserialize;

use crate::error::{GgufError, Result};

const MAX_HEADER_BYTES: usize = 64 * 1024 * 1024;
const SHARD_FINGERPRINT_SAMPLES: usize = 64;
const SHARD_FINGERPRINT_SAMPLE_BYTES: usize = 4096;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SafetensorsTensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],
}

#[derive(Deserialize)]
struct RawTensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

/// Zero-copy mmap reader for HuggingFace `.safetensors` checkpoints.
pub struct SafetensorsFile {
    path: PathBuf,
    mmap: Arc<Mmap>,
    data_start: usize,
    metadata: HashMap<String, String>,
    tensors: HashMap<String, SafetensorsTensorInfo>,
}

impl SafetensorsFile {
    /// Memory-maps a `.safetensors` file and parses its tensor directory.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let file = File::open(&path_buf)?;
        let mmap = Arc::new(unsafe { Mmap::map(&file)? });
        if mmap.len() < 8 {
            return Err(GgufError::SafetensorsError(format!(
                "file too short ({} bytes)",
                mmap.len()
            )));
        }
        let header_len_u64 = u64::from_le_bytes(mmap[..8].try_into().unwrap());
        let header_len = usize::try_from(header_len_u64).map_err(|_| {
            GgufError::SafetensorsError(format!("header length overflow: {header_len_u64}"))
        })?;
        if header_len == 0 || header_len > MAX_HEADER_BYTES {
            return Err(GgufError::SafetensorsError(format!(
                "invalid header length {header_len}"
            )));
        }
        let data_start = 8usize.checked_add(header_len).ok_or_else(|| {
            GgufError::SafetensorsError("header offset overflow".to_string())
        })?;
        if data_start > mmap.len() {
            return Err(GgufError::SafetensorsError(format!(
                "header extends past EOF ({data_start} > {})",
                mmap.len()
            )));
        }
        let header_str = std::str::from_utf8(&mmap[8..data_start])?;
        let raw_map: HashMap<String, serde_json::Value> = serde_json::from_str(header_str)
            .map_err(|e| GgufError::SafetensorsError(format!("invalid JSON header: {e}")))?;

        let mut metadata = HashMap::new();
        let mut tensors = HashMap::with_capacity(raw_map.len());
        let payload_len = mmap.len() - data_start;
        for (name, val) in raw_map {
            if name == "__metadata__" {
                if let Some(obj) = val.as_object() {
                    for (mk, mv) in obj {
                        if let Some(s) = mv.as_str() {
                            metadata.insert(mk.clone(), s.to_string());
                        }
                    }
                }
                continue;
            }
            let entry: RawTensorEntry = serde_json::from_value(val).map_err(|e| {
                GgufError::SafetensorsError(format!("invalid tensor entry '{name}': {e}"))
            })?;
            if entry.data_offsets[0] > entry.data_offsets[1] || entry.data_offsets[1] > payload_len {
                return Err(GgufError::SafetensorsError(format!(
                    "tensor '{name}' offsets {:?} out of range (payload {payload_len})",
                    entry.data_offsets
                )));
            }
            tensors.insert(
                name,
                SafetensorsTensorInfo {
                    dtype: entry.dtype,
                    shape: entry.shape,
                    data_offsets: entry.data_offsets,
                },
            );
        }

        Ok(Self {
            path: path_buf,
            mmap,
            data_start,
            metadata,
            tensors,
        })
    }

    pub fn metadata(&self) -> &HashMap<String, String> {
        &self.metadata
    }

    pub fn metadata_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).map(String::as_str)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn mmap(&self) -> &Arc<Mmap> {
        &self.mmap
    }

    pub fn data_start(&self) -> usize {
        self.data_start
    }

    pub fn file_len(&self) -> usize {
        self.mmap.len()
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    pub fn tensor_info(&self, name: &str) -> Result<&SafetensorsTensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| GgufError::MissingTensor(name.to_string()))
    }

    pub fn contains_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Returns `(file_offset, byte_len)` of `name` inside this safetensors file.
    pub fn tensor_file_offset(&self, name: &str) -> Result<(usize, usize)> {
        let info = self.tensor_info(name)?;
        let lo = self.data_start + info.data_offsets[0];
        let len = info.data_offsets[1] - info.data_offsets[0];
        Ok((lo, len))
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let info = self.tensor_info(name)?;
        let lo = self.data_start + info.data_offsets[0];
        let hi = self.data_start + info.data_offsets[1];
        Ok(&self.mmap[lo..hi])
    }

    /// Returns raw BF16 bytes after checking dtype, shape, and byte size.
    pub fn require_bf16(&self, name: &str, expected_shape: &[usize]) -> Result<&[u8]> {
        self.require_typed(name, "BF16", 2, expected_shape)
    }

    /// Returns raw F16 bytes after checking dtype, shape, and byte size.
    pub fn require_f16(&self, name: &str, expected_shape: &[usize]) -> Result<&[u8]> {
        self.require_typed(name, "F16", 2, expected_shape)
    }

    /// Returns raw U8 bytes after checking dtype (`"U8"`).
    pub fn require_u8(&self, name: &str) -> Result<&[u8]> {
        let info = self.tensor_info(name)?;
        if info.dtype != "U8" {
            return Err(GgufError::InvalidTensorShape {
                name: name.to_string(),
                reason: format!("expected dtype U8, got {}", info.dtype),
            });
        }
        self.tensor_bytes(name)
    }

    fn require_typed(
        &self,
        name: &str,
        expected_dtype: &str,
        elem_bytes: usize,
        expected_shape: &[usize],
    ) -> Result<&[u8]> {
        let info = self.tensor_info(name)?;
        if info.dtype != expected_dtype {
            return Err(GgufError::InvalidTensorShape {
                name: name.to_string(),
                reason: format!("expected dtype {expected_dtype}, got {}", info.dtype),
            });
        }
        if info.shape.as_slice() != expected_shape {
            return Err(GgufError::InvalidTensorShape {
                name: name.to_string(),
                reason: format!("expected shape {expected_shape:?}, got {:?}", info.shape),
            });
        }
        let bytes = self.tensor_bytes(name)?;
        let expected_bytes = expected_shape
            .iter()
            .try_fold(elem_bytes, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| GgufError::InvalidTensorShape {
                name: name.to_string(),
                reason: "byte size overflow".into(),
            })?;
        if bytes.len() != expected_bytes {
            return Err(GgufError::InvalidTensorShape {
                name: name.to_string(),
                reason: format!(
                    "expected {expected_bytes} bytes for {expected_dtype} {expected_shape:?}, got {}",
                    bytes.len()
                ),
            });
        }
        Ok(bytes)
    }

    /// Reads a BF16 tensor into exact F32 values (`(bits as u32) << 16`).
    pub fn read_bf16_as_f32(&self, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
        let bytes = self.require_bf16(name, expected_shape)?;
        let mut out = Vec::with_capacity(bytes.len() / 2);
        for &chunk in bytes.as_chunks::<2>().0 {
            let bits = u16::from_le_bytes(chunk);
            out.push(f32::from_bits((bits as u32) << 16));
        }
        Ok(out)
    }

    /// Reads an F16 tensor into F32 values.
    pub fn read_f16_as_f32(&self, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
        let bytes = self.require_f16(name, expected_shape)?;
        let mut out = Vec::with_capacity(bytes.len() / 2);
        for &chunk in bytes.as_chunks::<2>().0 {
            out.push(f16::from_le_bytes(chunk).to_f32());
        }
        Ok(out)
    }
}

#[derive(Deserialize)]
struct SafetensorsIndexJson {
    weight_map: HashMap<String, String>,
}

/// Zero-copy mmap reader spanning either a multi-shard HuggingFace safetensors directory
/// (`model.safetensors.index.json`) or a single `.safetensors` file/directory.
pub struct ShardedSafetensors {
    dir: PathBuf,
    shards: Vec<SafetensorsFile>,
    tensor_to_shard: HashMap<String, usize>,
    total_bytes: u64,
}

impl ShardedSafetensors {
    /// Opens a sharded or single-file safetensors checkpoint from a directory, an index JSON file,
    /// or a `.safetensors` file path.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let (dir, shard_paths, explicit_map) = if p.is_dir() {
            let index_path = p.join("model.safetensors.index.json");
            let single_path = p.join("model.safetensors");
            if index_path.is_file() {
                let (paths, map) = Self::parse_index(p, &index_path)?;
                (p.to_path_buf(), paths, Some(map))
            } else if single_path.is_file() {
                (p.to_path_buf(), vec![single_path], None)
            } else {
                return Err(GgufError::SafetensorsError(format!(
                    "no model.safetensors.index.json or model.safetensors in {}",
                    p.display()
                )));
            }
        } else if p.file_name().and_then(|s| s.to_str()) == Some("model.safetensors.index.json") {
            let parent = p.parent().unwrap_or_else(|| Path::new("."));
            let (paths, map) = Self::parse_index(parent, p)?;
            (parent.to_path_buf(), paths, Some(map))
        } else if p
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
        {
            let parent = p.parent().unwrap_or_else(|| Path::new("."));
            (parent.to_path_buf(), vec![p.to_path_buf()], None)
        } else {
            return Err(GgufError::SafetensorsError(format!(
                "{} is not a safetensors directory, index, or .safetensors file",
                p.display()
            )));
        };

        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut total_bytes = 0u64;
        for sp in &shard_paths {
            let sf = SafetensorsFile::open(sp)?;
            total_bytes = total_bytes.saturating_add(sf.file_len() as u64);
            shards.push(sf);
        }

        let mut tensor_to_shard = HashMap::new();
        if let Some(map) = explicit_map {
            let mut name_to_idx: HashMap<String, usize> = HashMap::with_capacity(shards.len());
            for (idx, sp) in shard_paths.iter().enumerate() {
                if let Some(fname) = sp.file_name().and_then(|s| s.to_str()) {
                    name_to_idx.insert(fname.to_string(), idx);
                }
            }
            for (tensor_name, shard_file) in map {
                let Some(&idx) = name_to_idx.get(&shard_file) else {
                    return Err(GgufError::SafetensorsError(format!(
                        "index references unknown shard '{shard_file}' for tensor '{tensor_name}'"
                    )));
                };
                if !shards[idx].contains_tensor(&tensor_name) {
                    return Err(GgufError::SafetensorsError(format!(
                        "tensor '{tensor_name}' listed in index for '{shard_file}' is missing from shard"
                    )));
                }
                tensor_to_shard.insert(tensor_name, idx);
            }
        } else {
            for (idx, sf) in shards.iter().enumerate() {
                for name in sf.tensor_names() {
                    if tensor_to_shard.insert(name.to_string(), idx).is_some() {
                        return Err(GgufError::DuplicateTensor(name.to_string()));
                    }
                }
            }
        }

        Ok(Self {
            dir,
            shards,
            tensor_to_shard,
            total_bytes,
        })
    }

    fn parse_index(
        dir: &Path,
        index_path: &Path,
    ) -> Result<(Vec<PathBuf>, HashMap<String, String>)> {
        let raw = std::fs::read_to_string(index_path)?;
        let parsed: SafetensorsIndexJson = serde_json::from_str(&raw).map_err(|e| {
            GgufError::SafetensorsError(format!("invalid {}: {e}", index_path.display()))
        })?;
        if parsed.weight_map.is_empty() {
            return Err(GgufError::SafetensorsError(format!(
                "empty weight_map in {}",
                index_path.display()
            )));
        }
        let unique: BTreeSet<&str> = parsed.weight_map.values().map(String::as_str).collect();
        let mut paths = Vec::with_capacity(unique.len());
        for fname in unique {
            let candidate = Path::new(fname);
            if candidate.is_absolute()
                || candidate
                    .components()
                    .any(|c| !matches!(c, std::path::Component::Normal(_)))
            {
                return Err(GgufError::SafetensorsError(format!(
                    "unsafe shard path '{fname}' in {}",
                    index_path.display()
                )));
            }
            paths.push(dir.join(fname));
        }
        Ok((paths, parsed.weight_map))
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn num_shards(&self) -> usize {
        self.shards.len()
    }

    pub fn shard(&self, idx: usize) -> &SafetensorsFile {
        &self.shards[idx]
    }

    pub fn shard_mmap(&self, idx: usize) -> &Arc<Mmap> {
        self.shards[idx].mmap()
    }

    pub fn shard_path(&self, idx: usize) -> &Path {
        self.shards[idx].path()
    }

    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    pub fn len(&self) -> usize {
        self.tensor_to_shard.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensor_to_shard.is_empty()
    }

    pub fn contains_tensor(&self, name: &str) -> bool {
        self.tensor_to_shard.contains_key(name)
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensor_to_shard.keys().map(String::as_str)
    }

    pub fn tensor_info(&self, name: &str) -> Result<&SafetensorsTensorInfo> {
        let &idx = self
            .tensor_to_shard
            .get(name)
            .ok_or_else(|| GgufError::MissingTensor(name.to_string()))?;
        self.shards[idx].tensor_info(name)
    }

    /// Returns `(shard_idx, file_offset, byte_len)` for zero-copy Metal wrapping or `pread`.
    pub fn tensor_location(&self, name: &str) -> Result<(usize, usize, usize)> {
        let &idx = self
            .tensor_to_shard
            .get(name)
            .ok_or_else(|| GgufError::MissingTensor(name.to_string()))?;
        let (off, len) = self.shards[idx].tensor_file_offset(name)?;
        Ok((idx, off, len))
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let &idx = self
            .tensor_to_shard
            .get(name)
            .ok_or_else(|| GgufError::MissingTensor(name.to_string()))?;
        self.shards[idx].tensor_bytes(name)
    }

    pub fn require_bf16(&self, name: &str, expected_shape: &[usize]) -> Result<&[u8]> {
        let &idx = self
            .tensor_to_shard
            .get(name)
            .ok_or_else(|| GgufError::MissingTensor(name.to_string()))?;
        self.shards[idx].require_bf16(name, expected_shape)
    }

    pub fn require_f16(&self, name: &str, expected_shape: &[usize]) -> Result<&[u8]> {
        let &idx = self
            .tensor_to_shard
            .get(name)
            .ok_or_else(|| GgufError::MissingTensor(name.to_string()))?;
        self.shards[idx].require_f16(name, expected_shape)
    }

    pub fn read_bf16_as_f32(&self, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
        let &idx = self
            .tensor_to_shard
            .get(name)
            .ok_or_else(|| GgufError::MissingTensor(name.to_string()))?;
        self.shards[idx].read_bf16_as_f32(name, expected_shape)
    }

    pub fn read_f16_as_f32(&self, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
        let &idx = self
            .tensor_to_shard
            .get(name)
            .ok_or_else(|| GgufError::MissingTensor(name.to_string()))?;
        self.shards[idx].read_f16_as_f32(name, expected_shape)
    }

    /// Computes a fast deterministic 128-bit fingerprint across all shards' tensor tables and
    /// evenly spaced payload samples (at most ~256 KiB read per shard).
    pub fn fingerprint(&self) -> [u8; 16] {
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

        mix_bytes(&mut h0, &mut h1, b"ST_SHARD_FP_V1");
        mix_u64(&mut h0, &mut h1, self.shards.len() as u64);
        mix_u64(&mut h0, &mut h1, self.total_bytes);

        let mut names: Vec<&str> = self.tensor_names().collect();
        names.sort_unstable();
        mix_u64(&mut h0, &mut h1, names.len() as u64);
        for name in names {
            let idx = self.tensor_to_shard[name];
            let info = &self.shards[idx].tensors[name];
            mix_bytes(&mut h0, &mut h1, name.as_bytes());
            mix_bytes(&mut h0, &mut h1, info.dtype.as_bytes());
            mix_u64(&mut h0, &mut h1, idx as u64);
            mix_u64(&mut h0, &mut h1, info.shape.len() as u64);
            for &d in &info.shape {
                mix_u64(&mut h0, &mut h1, d as u64);
            }
            mix_u64(&mut h0, &mut h1, info.data_offsets[0] as u64);
            mix_u64(&mut h0, &mut h1, info.data_offsets[1] as u64);
        }

        for sf in &self.shards {
            let payload = &sf.mmap[sf.data_start..];
            mix_u64(&mut h0, &mut h1, sf.file_len() as u64);
            if payload.len() <= SHARD_FINGERPRINT_SAMPLES * SHARD_FINGERPRINT_SAMPLE_BYTES {
                mix_bytes(&mut h0, &mut h1, payload);
            } else {
                let span = (payload.len() - SHARD_FINGERPRINT_SAMPLE_BYTES) as u128;
                for i in 0..SHARD_FINGERPRINT_SAMPLES {
                    let off = (span * i as u128 / (SHARD_FINGERPRINT_SAMPLES - 1) as u128) as usize;
                    mix_u64(&mut h0, &mut h1, off as u64);
                    mix_bytes(
                        &mut h0,
                        &mut h1,
                        &payload[off..off + SHARD_FINGERPRINT_SAMPLE_BYTES],
                    );
                }
            }
        }

        let mut out = [0u8; 16];
        out[0..8].copy_from_slice(&h0.to_le_bytes());
        out[8..16].copy_from_slice(&h1.to_le_bytes());
        out
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct DFlash2InnerConfig {
    pub block_size: usize,
    pub target_layer_ids: Vec<usize>,
    pub mask_token_id: u32,
    #[serde(default = "default_conv_kernel_size")]
    pub conv_kernel_size: usize,
    #[serde(default = "default_conv_group_size")]
    pub conv_group_size: usize,
    #[serde(default = "default_selector_rank")]
    pub selector_rank: usize,
    #[serde(default = "default_selector_top_k")]
    pub selector_top_k: usize,
    #[serde(default)]
    pub output_multiplier: Option<f32>,
}

fn default_conv_kernel_size() -> usize {
    2
}
fn default_conv_group_size() -> usize {
    16
}
fn default_selector_rank() -> usize {
    256
}
fn default_selector_top_k() -> usize {
    16
}
fn default_rms_norm_eps() -> f32 {
    1e-6
}

/// Configuration for a HuggingFace/SpecForge `DFlash2DraftModel` checkpoint.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct DFlash2Config {
    pub hidden_size: usize,
    pub vocab_size: usize,
    #[serde(default)]
    pub draft_vocab_size: Option<usize>,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub use_gemma_norm: bool,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    #[serde(default)]
    pub sliding_window: Option<usize>,
    #[serde(default)]
    pub rope_theta: Option<f32>,
    #[serde(default)]
    pub architectures: Vec<String>,
    pub dflash_config: DFlash2InnerConfig,
}

impl DFlash2Config {
    /// Resolves `(config.json, model.safetensors)` from either a directory or a file path.
    pub fn resolve_paths(path: impl AsRef<Path>) -> Result<(PathBuf, PathBuf)> {
        let p = path.as_ref();
        if p.is_dir() {
            let cfg = p.join("config.json");
            let weights = p.join("model.safetensors");
            if !cfg.is_file() {
                return Err(GgufError::SafetensorsError(format!(
                    "missing config.json in {}",
                    p.display()
                )));
            }
            if !weights.is_file() {
                return Err(GgufError::SafetensorsError(format!(
                    "missing model.safetensors in {}",
                    p.display()
                )));
            }
            return Ok((cfg, weights));
        }
        let is_st = p
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"));
        if is_st {
            let parent = p.parent().unwrap_or_else(|| Path::new("."));
            let cfg = parent.join("config.json");
            if !cfg.is_file() {
                return Err(GgufError::SafetensorsError(format!(
                    "missing sibling config.json next to {}",
                    p.display()
                )));
            }
            return Ok((cfg, p.to_path_buf()));
        }
        if p.file_name().and_then(|s| s.to_str()) == Some("config.json") {
            let parent = p.parent().unwrap_or_else(|| Path::new("."));
            let weights = parent.join("model.safetensors");
            if !weights.is_file() {
                return Err(GgufError::SafetensorsError(format!(
                    "missing sibling model.safetensors next to {}",
                    p.display()
                )));
            }
            return Ok((p.to_path_buf(), weights));
        }
        Err(GgufError::SafetensorsError(format!(
            "{} is neither a DFlash2 directory nor a .safetensors checkpoint",
            p.display()
        )))
    }

    /// Returns true if `path` looks like a DFlash2 directory or checkpoint (used for `--assistant`).
    pub fn is_dflash2_path(path: impl AsRef<Path>) -> bool {
        let Ok((cfg_path, _)) = Self::resolve_paths(path) else {
            return false;
        };
        std::fs::read_to_string(cfg_path)
            .ok()
            .and_then(|s| serde_json::from_str::<Self>(&s).ok())
            .is_some()
    }

    pub fn load(path: impl AsRef<Path>) -> Result<(Self, PathBuf)> {
        let (cfg_path, weights_path) = Self::resolve_paths(path)?;
        let raw = std::fs::read_to_string(&cfg_path)?;
        let cfg: Self = serde_json::from_str(&raw).map_err(|e| {
            GgufError::SafetensorsError(format!("failed to parse {}: {e}", cfg_path.display()))
        })?;
        Ok((cfg, weights_path))
    }

    /// Target trunk 0-based layer indices where attention inputs (`y` after `hc_attn_mix`) are captured.
    pub fn capture_layer_ids(&self) -> Vec<usize> {
        self.dflash_config
            .target_layer_ids
            .iter()
            .map(|&l| l + 1)
            .collect()
    }

    pub fn effective_sliding_window(&self) -> usize {
        self.sliding_window.unwrap_or(2048)
    }

    pub fn effective_rope_theta(&self) -> f32 {
        self.rope_theta.unwrap_or(10_000_000.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn roundtrip_safetensors_bf16() {
        let dir = std::env::temp_dir().join(format!(
            "loopy_st_test_{}_{}",
            std::process::id(),
            line!()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let st_path = dir.join("model.safetensors");
        let cfg_path = dir.join("config.json");

        let vals = [1.0f32, -2.5f32, 0.25f32, 3.0f32];
        let mut payload = Vec::new();
        for v in vals {
            let bits = (v.to_bits() >> 16) as u16;
            payload.extend_from_slice(&bits.to_le_bytes());
        }
        let header = serde_json::json!({
            "__metadata__": {"format": "pt"},
            "w": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, payload.len()]}
        })
        .to_string();
        {
            let mut f = File::create(&st_path).unwrap();
            f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
            f.write_all(header.as_bytes()).unwrap();
            f.write_all(&payload).unwrap();
        }
        std::fs::write(
            &cfg_path,
            r#"{
              "hidden_size": 2048,
              "vocab_size": 248320,
              "num_hidden_layers": 5,
              "intermediate_size": 6144,
              "rms_norm_eps": 1e-6,
              "num_attention_heads": 16,
              "num_key_value_heads": 2,
              "head_dim": 128,
              "sliding_window": 2048,
              "rope_theta": 10000000,
              "architectures": ["DFlash2DraftModel"],
              "dflash_config": {
                "block_size": 8,
                "target_layer_ids": [19, 23, 27, 31, 35],
                "mask_token_id": 248077
              }
            }"#,
        )
        .unwrap();

        assert!(DFlash2Config::is_dflash2_path(&dir));
        assert!(DFlash2Config::is_dflash2_path(&st_path));
        let (cfg, wp) = DFlash2Config::load(&dir).unwrap();
        assert_eq!(wp, st_path);
        assert_eq!(cfg.capture_layer_ids(), vec![20, 24, 28, 32, 36]);
        let sf = SafetensorsFile::open(&wp).unwrap();
        let got = sf.read_bf16_as_f32("w", &[2, 2]).unwrap();
        assert_eq!(got, vals.to_vec());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
