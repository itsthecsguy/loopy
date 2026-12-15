//! Device weights for the Inkling 2 CUDA engine.
//!
//! Storage on the device, by GGUF tensor type:
//! * Q8_0 and NVFP4 matrices stay quantized. The raw GGML blocks interleave scales and quants
//!   (34 and 36 bytes per block), so a repack kernel splits them into one quant array and one
//!   scale array. Rows then start on 16 byte boundaries and the GEMV loads 16 quant bytes at a
//!   time. NVFP4 uses layout v2 (`loopy_cuda::inkling2_layout`): e2m1x2 nibble pairs and sanitized
//!   UE4M3 scale bytes. A scale byte of 0xFF fails the load with an error naming the tensor.
//! * F32, F16, BF16 and F8_E4M3 tensors convert to f32 on the host. All four are exact in f32.
//!   The router and the loop controller matrices are stored as BF16 when every value is exact in
//!   BF16 (half the bytes, same results). `LOOPY_INKLING2_BF16=0` keeps them in F32.
//! * Controller gain and forget matrices are stored transposed, `[rank][d]`.
//! * Every other type is rejected with an error that names the tensor.
//!
//! Uploads go through `Ink2Stager`, two reusable pinned buffers, and the repack kernels reuse one
//! device scratch buffer, so the load synchronizes only when a buffer must be reused or grown.
//!
//! `.scale` tensors multiply a matmul result. They become one f32 per output row. `.input_scale`
//! tensors cancel out in exact arithmetic and are ignored, like in the CPU reference.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use loopy_core::{Inkling2Config, ParamStats, INKLING2_CTRL_COUNT, INKLING2_CTRL_NAMES};
use loopy_cuda::inkling2::{
    self as k, Ink2Mat, Ink2Stager, INK2_FMT_BF16, INK2_FMT_F32, INK2_FMT_NVFP4, INK2_FMT_Q8_0,
};
use loopy_cuda::inkling2_layout::{ctrl_to_device_order, f32_is_exact_bf16, f32_to_bf16_bits};
use loopy_cuda::{CudaBuffer, CudaDevice};
use loopy_gguf::quant::{dequantize_row, quantize_row_nvfp4, quantize_row_q8_0};
use loopy_gguf::{GgmlType, GgufFile, TensorInfo};

use crate::error::{EngineError, Result};

/// Load-time opt-in conversion of eligible `Q8_0` weights to `NVFP4` layout v2.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Inkling2RepackMode {
    /// Keep GGUF weight formats intact (default).
    #[default]
    Off,
    /// Convert eligible `Q8_0` attention and MoE tensors (leaves `token_embd`, `output`, router,
    /// controllers, conv projections and sink unchanged).
    AttnCoda,
    /// `AttnCoda` plus `output` (`lm_head`). `token_embd` is never repacked.
    All,
}

impl Inkling2RepackMode {
    pub fn from_env() -> Self {
        match std::env::var("LOOPY_INKLING2_REPACK")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "all" => Self::All,
            "attn-coda" | "attn_coda" | "1" | "true" => Self::AttnCoda,
            _ => Self::Off,
        }
    }
}

/// Loop controller weights of one core layer.
#[derive(Clone, Copy, Debug, Default)]
pub struct Inkling2LoopWeights {
    /// `[4][d]` message queries, one row per controller (q, k, v, ffn).
    pub msg_query: u64,
    /// F32 or BF16, `n_rows = rank`, `n_cols = 2 d`.
    pub down: [Ink2Mat; INKLING2_CTRL_COUNT],
    /// F32 or BF16, transposed at load: `n_rows = rank`, `n_cols = d`, row `r` holds `W[c][r]`.
    pub gain_t: [Ink2Mat; INKLING2_CTRL_COUNT],
    /// Same layout as `gain_t`.
    pub forget_t: [Ink2Mat; INKLING2_CTRL_COUNT],
}

/// Weights of one physical layer. Plain `u64` fields are device addresses of f32 arrays.
#[derive(Clone, Copy, Debug, Default)]
pub struct Inkling2LayerWeights {
    pub is_swa: bool,
    pub wq: Ink2Mat,
    pub wk: Ink2Mat,
    pub wv: Ink2Mat,
    pub wo: Ink2Mat,
    pub gate: Ink2Mat,
    pub sink: Ink2Mat,
    pub rel: Ink2Mat,
    /// Dynamic conv tap projections, full attention layers only.
    pub k_conv_proj: Option<Ink2Mat>,
    pub v_conv_proj: Option<Ink2Mat>,
    /// `[n_heads][head_dim]`.
    pub q_clip: u64,
    /// `[n_heads][rel_dim]`.
    pub rel_clip: u64,
    /// `[rel_extent][rel_dim]`.
    pub rel_bias: u64,
    pub rel_extent: u32,
    /// `[kv_dim][conv_kernel]`.
    pub k_conv: u64,
    pub v_conv: u64,
    /// `[d][conv_kernel]`.
    pub attn_post_conv: u64,
    pub ffn_post_conv: u64,
    /// Input norm weights for the Q, K and V inputs. A sliding layer has one `attn_norm` and
    /// stores it three times.
    pub inp_norm: [u64; 3],
    /// `[n_queries][d]`, zero on layer 0.
    pub attn_res_query: u64,
    pub n_attn_queries: u32,
    pub ffn_res_query: u64,
    pub ffn_norm: u64,
    pub router: Ink2Mat,
    /// Selection bias `exp_probs_b`, zero when absent.
    pub sel_bias: u64,
    /// Rows `n_experts * 2 ff`, expert major. Inside an expert, gate rows then up rows.
    pub gate_up: Ink2Mat,
    /// Rows `n_experts * d`, expert major.
    pub down: Ink2Mat,
    pub loop_w: Option<Inkling2LoopWeights>,
}

pub struct Inkling2Weights {
    gguf: Arc<GgufFile>,
    device: CudaDevice,
    config: Inkling2Config,
    param_stats: ParamStats,
    pub token_embd: Ink2Mat,
    pub token_norm: u64,
    /// LM head. `n_rows` is the unpadded vocabulary, so the padded rows are never read.
    pub output: Ink2Mat,
    pub output_norm: u64,
    pub output_res_query: u64,
    pub layers: Vec<Inkling2LayerWeights>,
    repack_mode: Inkling2RepackMode,
    vram_bytes: u64,
    owned: Vec<Arc<CudaBuffer>>,
}

fn tensor_err(name: &str, reason: impl Into<String>) -> EngineError {
    EngineError::TensorError {
        name: name.to_string(),
        reason: reason.into(),
    }
}

/// `LOOPY_INKLING2_BF16=0` stores the router and controller matrices as F32 even when exact.
fn bf16_storage_enabled() -> bool {
    std::env::var("LOOPY_INKLING2_BF16").map(|v| v != "0").unwrap_or(true)
}

/// NVFP4 0xFF scale byte counters, one u32 per tensor.
const BAD_SCALE_SLOTS: usize = 1024;

struct Uploader<'a> {
    device: CudaDevice,
    gguf: &'a GgufFile,
    owned: Vec<Arc<CudaBuffer>>,
    bytes: u64,
    tensor_bytes: HashMap<String, usize>,
    stager: Ink2Stager,
    /// Device scratch for raw GGML blocks before a repack. Reused, grown on demand.
    raw_tmp: Option<Arc<CudaBuffer>>,
    bf16: bool,
    bad_slots: Vec<Arc<CudaBuffer>>,
    bad_names: Vec<String>,
}

impl<'a> Uploader<'a> {
    fn new(device: CudaDevice, gguf: &'a GgufFile) -> Result<Self> {
        Ok(Self {
            device,
            gguf,
            owned: Vec::new(),
            bytes: 0,
            tensor_bytes: HashMap::new(),
            stager: Ink2Stager::new(64 << 20)?,
            raw_tmp: None,
            bf16: bf16_storage_enabled(),
            bad_slots: Vec::new(),
            bad_names: Vec::new(),
        })
    }

    /// Copies raw tensor bytes to the repack scratch buffer and returns its address. The buffer
    /// is reused: the copy is queued behind the previous repack on the same stream.
    fn stage_raw(&mut self, raw: &[u8]) -> Result<u64> {
        let device = self.device.clone();
        let stream = device.default_stream();
        let need = raw.len() + 64;
        if self.raw_tmp.as_ref().is_none_or(|b| b.len() < need) {
            // The old buffer may still feed a queued repack.
            self.stager.finish(stream)?;
            self.raw_tmp = Some(self.device.alloc_uninit(need.next_power_of_two(), Some("ink2.repack"))?);
        }
        let dst = self.raw_tmp.as_ref().unwrap();
        self.stager.put(stream, dst, raw)?;
        Ok(dst.dev_ptr())
    }

    /// Device address of a zeroed u32 counter for the NVFP4 tensor `name`.
    fn bad_slot(&mut self, name: &str) -> Result<u64> {
        let i = self.bad_names.len();
        if i.is_multiple_of(BAD_SCALE_SLOTS) {
            let buf = self.device.alloc_zeroed(BAD_SCALE_SLOTS * 4, Some("ink2.bad_scales"))?;
            self.bad_slots.push(buf);
        }
        self.bad_names.push(name.to_string());
        Ok(self.bad_slots[i / BAD_SCALE_SLOTS].dev_ptr() + ((i % BAD_SCALE_SLOTS) * 4) as u64)
    }

    /// Waits for every upload and repack, then fails if any NVFP4 tensor had a 0xFF scale.
    fn finish(&mut self) -> Result<()> {
        let device = self.device.clone();
        let stream = device.default_stream();
        self.stager.finish(stream)?;
        for (slot, buf) in self.bad_slots.iter().enumerate() {
            let n = (self.bad_names.len() - slot * BAD_SCALE_SLOTS).min(BAD_SCALE_SLOTS);
            let counts = buf.read_u32(self.device.default_stream(), n)?;
            for (j, &c) in counts.iter().enumerate() {
                if c != 0 {
                    return Err(tensor_err(
                        &self.bad_names[slot * BAD_SCALE_SLOTS + j],
                        format!(
                            "{c} NVFP4 scale bytes are 0xFF (ggml reads them as 240, which no UE4M3 code \
                             holds, so layout v2 cannot store them)"
                        ),
                    ));
                }
            }
        }
        self.raw_tmp = None;
        Ok(())
    }

    fn alloc(&mut self, bytes: usize, label: &str) -> Result<Arc<CudaBuffer>> {
        // A few bytes of slack keep the widest vector load of the last row inside the buffer.
        let buf = self.device.alloc_uninit(bytes.max(16) + 64, Some(label))?;
        self.bytes += buf.len() as u64;
        // Count quant and scale planes together, without scratch or alignment slack.
        *self.tensor_bytes.entry(label.to_owned()).or_default() += bytes;
        self.owned.push(Arc::clone(&buf));
        Ok(buf)
    }

    fn upload_bytes(&mut self, bytes: &[u8], label: &str) -> Result<u64> {
        let buf = self.alloc(bytes.len(), label)?;
        let device = self.device.clone();
        let stream = device.default_stream();
        self.stager.put(stream, &buf, bytes)?;
        Ok(buf.dev_ptr())
    }

    fn upload_f32(&mut self, data: &[f32], label: &str) -> Result<u64> {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
        };
        self.upload_bytes(bytes, label)
    }

    /// Float matrix `[rows][cols]` from host values. BF16 when `allow_bf16`, storage is enabled
    /// and every value is exact in BF16, else F32.
    fn float_mat(&mut self, data: &[f32], rows: usize, cols: usize, allow_bf16: bool, label: &str) -> Result<Ink2Mat> {
        if !cols.is_multiple_of(8) {
            return Err(tensor_err(label, format!("float row length {cols} is not a multiple of 8")));
        }
        debug_assert_eq!(data.len(), rows * cols);
        let mut mat = Ink2Mat {
            n_rows: rows as u32,
            n_cols: cols as u32,
            ..Ink2Mat::default()
        };
        if allow_bf16 && self.bf16 && f32_is_exact_bf16(data) {
            let bits = f32_to_bf16_bits(data);
            let bytes = unsafe { std::slice::from_raw_parts(bits.as_ptr() as *const u8, bits.len() * 2) };
            mat.fmt = INK2_FMT_BF16;
            mat.qs = self.upload_bytes(bytes, label)?;
        } else {
            mat.fmt = INK2_FMT_F32;
            mat.qs = self.upload_f32(data, label)?;
        }
        Ok(mat)
    }

    /// Loop controller matrix from a tensor with `n` elements. `transpose` = `Some((d, rank))`
    /// turns GGUF `[d][rank]` into device `[rank][d]`.
    fn ctrl_mat(&mut self, name: &str, rows: usize, cols: usize, transpose: Option<(usize, usize)>) -> Result<Ink2Mat> {
        let info = self.gguf.require_tensor(name)?;
        if info.n_elements() != rows * cols {
            return Err(tensor_err(
                name,
                format!("expected {} elements, found {} (dims {:?})", rows * cols, info.n_elements(), info.dims),
            ));
        }
        check_float_type(name, info)?;
        let mut data = self.gguf.dequantize_tensor(name)?;
        if let Some((d, rank)) = transpose {
            data = ctrl_to_device_order(&data, d, rank);
        }
        self.float_mat(&data, rows, cols, true, name)
    }

    /// Small f32 tensor with an exact element count (norm weights, queries, conv taps, clips).
    fn vec(&mut self, name: &str, n: usize) -> Result<u64> {
        let info = self.gguf.require_tensor(name)?;
        if info.n_elements() != n {
            return Err(tensor_err(
                name,
                format!("expected {n} elements, found {} (dims {:?})", info.n_elements(), info.dims),
            ));
        }
        check_float_type(name, info)?;
        let data = self.gguf.dequantize_tensor(name)?;
        self.upload_f32(&data, name)
    }

    /// Row scale buffer from an optional `<base>.scale` tensor. `expand` maps the tensor values
    /// to one f32 per output row, or reports the shapes it accepts.
    fn row_scale(
        &mut self,
        base: &str,
        expand: impl FnOnce(&TensorInfo, Vec<f32>) -> std::result::Result<Vec<f32>, String>,
    ) -> Result<u64> {
        let name = format!("{base}.scale");
        let Some(info) = self.gguf.tensor(&name) else {
            return Ok(0);
        };
        check_float_type(&name, info)?;
        let v = self.gguf.dequantize_tensor(&name)?;
        let rows = expand(info, v).map_err(|want| {
            tensor_err(&name, format!("scale shape {:?} is not one of {want}", info.dims))
        })?;
        self.upload_f32(&rows, &name)
    }

    /// Matmul weight with GGML shape `[cols, rows_per, n_stack]` (`n_stack` = 1 for plain 2D).
    /// Returns all stacked rows, excluding the optional row scale.
    fn mat_raw_with_repack(
        &mut self,
        base: &str,
        cols: usize,
        rows_per: usize,
        n_stack: usize,
        allow_bf16: bool,
        repack_q8_to_nvfp4: bool,
    ) -> Result<Ink2Mat> {
        let name = format!("{base}.weight");
        let info = self.gguf.require_tensor(&name)?;
        let rows = rows_per * n_stack;
        let dims_ok = info.dims[0] as usize == cols
            && info.n_elements() == cols * rows
            && (n_stack == 1 || (info.dims[1] as usize == rows_per && info.dims[2] as usize == n_stack));
        if !dims_ok {
            return Err(tensor_err(
                &name,
                format!("expected shape [{cols}, {rows_per}, {n_stack}], found {:?}", info.dims),
            ));
        }
        let raw = self.gguf.tensor_data(info);
        let device = self.device.clone();
        let stream = device.default_stream();
        let mut mat = Ink2Mat {
            n_rows: rows as u32,
            n_cols: cols as u32,
            ..Ink2Mat::default()
        };
        match info.ggml_type {
            GgmlType::Q8_0 => {
                if !cols.is_multiple_of(32) {
                    return Err(tensor_err(&name, format!("Q8_0 row length {cols} is not a multiple of 32")));
                }
                let n_blocks = cols * rows / 32;
                if raw.len() != n_blocks * 34 {
                    return Err(tensor_err(&name, format!("Q8_0 data is {} bytes, expected {}", raw.len(), n_blocks * 34)));
                }
                let tmp = self.stage_raw(raw)?;
                if repack_q8_to_nvfp4 && cols.is_multiple_of(64) {
                    let n_pairs = n_blocks / 2;
                    let qs = self.alloc(n_pairs * 32, &name)?;
                    let scales = self.alloc(n_pairs * 4, &name)?;
                    k::q8_to_nvfp4(stream, tmp, qs.dev_ptr(), scales.dev_ptr(), n_blocks as u64)?;
                    mat.fmt = INK2_FMT_NVFP4;
                    mat.qs = qs.dev_ptr();
                    mat.scales = scales.dev_ptr();
                } else {
                    let qs = self.alloc(n_blocks * 32, &name)?;
                    let scales = self.alloc(n_blocks * 2, &name)?;
                    k::repack_q8_0(stream, tmp, qs.dev_ptr(), scales.dev_ptr(), n_blocks as u64)?;
                    mat.fmt = INK2_FMT_Q8_0;
                    mat.qs = qs.dev_ptr();
                    mat.scales = scales.dev_ptr();
                }
            }
            GgmlType::NVFP4 => {
                if !cols.is_multiple_of(64) {
                    return Err(tensor_err(&name, format!("NVFP4 row length {cols} is not a multiple of 64")));
                }
                let n_blocks = cols * rows / 64;
                if raw.len() != n_blocks * 36 {
                    return Err(tensor_err(&name, format!("NVFP4 data is {} bytes, expected {}", raw.len(), n_blocks * 36)));
                }
                let tmp = self.stage_raw(raw)?;
                let qs = self.alloc(n_blocks * 32, &name)?;
                let scales = self.alloc(n_blocks * 4, &name)?;
                let bad = self.bad_slot(&name)?;
                k::repack_nvfp4(stream, tmp, qs.dev_ptr(), scales.dev_ptr(), n_blocks as u64, bad)?;
                mat.fmt = INK2_FMT_NVFP4;
                mat.qs = qs.dev_ptr();
                mat.scales = scales.dev_ptr();
            }
            GgmlType::BF16 if allow_bf16 && self.bf16 => {
                if !cols.is_multiple_of(8) {
                    return Err(tensor_err(&name, format!("float row length {cols} is not a multiple of 8")));
                }
                let expected = cols.saturating_mul(rows).saturating_mul(2);
                if raw.len() != expected {
                    return Err(tensor_err(&name, format!("BF16 data is {} bytes, expected {expected}", raw.len())));
                }
                mat.fmt = INK2_FMT_BF16;
                mat.qs = self.upload_bytes(raw, &name)?;
            }
            GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 | GgmlType::F8_E4M3 => {
                if !cols.is_multiple_of(8) {
                    return Err(tensor_err(&name, format!("float row length {cols} is not a multiple of 8")));
                }
                let data = self.gguf.dequantize_tensor(&name)?;
                let m = self.float_mat(&data, rows, cols, allow_bf16, &name)?;
                mat.fmt = m.fmt;
                mat.qs = m.qs;
            }
            GgmlType::Q4_K
            | GgmlType::Q5_K
            | GgmlType::Q6_K
            | GgmlType::Q4_0
            | GgmlType::IQ4_NL
            | GgmlType::IQ4_XS
            | GgmlType::Q3_K
            | GgmlType::Q2_K => {
                if !cols.is_multiple_of(32) {
                    if !cols.is_multiple_of(8) {
                        return Err(tensor_err(&name, format!("row length {cols} is not a multiple of 8")));
                    }
                    let data = self.gguf.dequantize_tensor(&name)?;
                    let m = self.float_mat(&data, rows, cols, allow_bf16, &name)?;
                    mat.fmt = m.fmt;
                    mat.qs = m.qs;
                } else {
                    let (packed, packed_nvfp4) = requantize_rows_for_cuda(
                        &name,
                        info.ggml_type,
                        raw,
                        cols,
                        rows,
                        n_stack,
                        repack_q8_to_nvfp4,
                    )?;
                    let tmp = self.stage_raw(&packed)?;
                    if packed_nvfp4 {
                        let n_blocks = cols * rows / 64;
                        let qs = self.alloc(n_blocks * 32, &name)?;
                        let scales = self.alloc(n_blocks * 4, &name)?;
                        let bad = self.bad_slot(&name)?;
                        k::repack_nvfp4(stream, tmp, qs.dev_ptr(), scales.dev_ptr(), n_blocks as u64, bad)?;
                        mat.fmt = INK2_FMT_NVFP4;
                        mat.qs = qs.dev_ptr();
                        mat.scales = scales.dev_ptr();
                    } else {
                        let n_blocks = cols * rows / 32;
                        let qs = self.alloc(n_blocks * 32, &name)?;
                        let scales = self.alloc(n_blocks * 2, &name)?;
                        k::repack_q8_0(stream, tmp, qs.dev_ptr(), scales.dev_ptr(), n_blocks as u64)?;
                        mat.fmt = INK2_FMT_Q8_0;
                        mat.qs = qs.dev_ptr();
                        mat.scales = scales.dev_ptr();
                    }
                }
            }
            other => {
                return Err(tensor_err(
                    &name,
                    format!(
                        "weight type {other:?} is not supported by the Inkling 2 CUDA engine \
                         (Q8_0, NVFP4, Q4_K, Q5_K, Q6_K, Q4_0, IQ4_NL, IQ4_XS, Q3_K, Q2_K, \
                         F32, F16, BF16 and F8_E4M3 are)"
                    ),
                ));
            }
        }
        Ok(mat)
    }

    fn mat_raw(&mut self, base: &str, cols: usize, rows_per: usize, n_stack: usize, allow_bf16: bool) -> Result<Ink2Mat> {
        self.mat_raw_with_repack(base, cols, rows_per, n_stack, allow_bf16, false)
    }

    /// 2D matmul weight `[cols, rows]` with an optional scalar or per-row `.scale`.
    fn mat(&mut self, base: &str, cols: usize, rows: usize) -> Result<Ink2Mat> {
        self.mat_opt_repack(base, cols, rows, true, false)
    }

    fn mat_repack(&mut self, base: &str, cols: usize, rows: usize, repack_q8_to_nvfp4: bool) -> Result<Ink2Mat> {
        self.mat_opt_repack(base, cols, rows, true, repack_q8_to_nvfp4)
    }

    /// Same as `mat`, with BF16 storage when the float weights are exact in BF16.
    fn mat_opt(&mut self, base: &str, cols: usize, rows: usize, allow_bf16: bool) -> Result<Ink2Mat> {
        self.mat_opt_repack(base, cols, rows, allow_bf16, false)
    }

    fn mat_opt_repack(
        &mut self,
        base: &str,
        cols: usize,
        rows: usize,
        allow_bf16: bool,
        repack_q8_to_nvfp4: bool,
    ) -> Result<Ink2Mat> {
        let mut m = self.mat_raw_with_repack(base, cols, rows, 1, allow_bf16, repack_q8_to_nvfp4)?;
        m.row_scale = self.row_scale(base, |_, v| {
            if v.len() == 1 {
                Ok(vec![v[0]; rows])
            } else if v.len() == rows {
                Ok(v)
            } else {
                Err(format!("[1] or [{rows}]"))
            }
        })?;
        Ok(m)
    }

    /// Expert stack `[cols, rows, n_exp]` with a scalar, per-expert or `[rows, n_exp]` `.scale`.
    fn expert_mat(
        &mut self,
        base: &str,
        cols: usize,
        rows: usize,
        n_exp: usize,
        repack_q8_to_nvfp4: bool,
    ) -> Result<Ink2Mat> {
        let mut m = self.mat_raw_with_repack(base, cols, rows, n_exp, true, repack_q8_to_nvfp4)?;
        m.row_scale = self.row_scale(base, |info, v| {
            if v.len() == 1 {
                Ok(vec![v[0]; rows * n_exp])
            } else if info.dims[0] as usize == rows && info.dims[1] as usize == n_exp && v.len() == rows * n_exp {
                Ok(v)
            } else if v.len() == n_exp {
                Ok((0..rows * n_exp).map(|i| v[i / rows]).collect())
            } else {
                Err(format!("[1], [{n_exp}] or [{rows}, {n_exp}]"))
            }
        })?;
        Ok(m)
    }
}

fn check_float_type(name: &str, info: &TensorInfo) -> Result<()> {
    match info.ggml_type {
        GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => Ok(()),
        other => Err(tensor_err(
            name,
            format!("expected an F32, F16 or BF16 tensor, found {other:?}"),
        )),
    }
}

impl Inkling2Weights {
    pub fn load_from_gguf(device: CudaDevice, path: impl AsRef<Path>) -> Result<Self> {
        Self::load_from_gguf_with_repack(device, path, Inkling2RepackMode::from_env())
    }

    pub fn load_from_gguf_with_repack(
        device: CudaDevice,
        path: impl AsRef<Path>,
        repack_mode: Inkling2RepackMode,
    ) -> Result<Self> {
        let gguf = Arc::new(GgufFile::open(path)?);
        Self::load_from_gguf_file_with_repack(device, gguf, repack_mode)
    }

    pub fn load_from_gguf_file(device: CudaDevice, gguf: Arc<GgufFile>) -> Result<Self> {
        Self::load_from_gguf_file_with_repack(device, gguf, Inkling2RepackMode::from_env())
    }

    pub fn load_from_gguf_file_with_repack(
        device: CudaDevice,
        gguf: Arc<GgufFile>,
        repack_mode: Inkling2RepackMode,
    ) -> Result<Self> {
        let config = Inkling2Config::from_gguf(&gguf)?;
        if gguf.metadata().keys().any(|key| key.starts_with("prism.hadamard.")) {
            return Err(EngineError::Unsupported(
                "inkling2: Hadamard-folded weights (prism.hadamard.*) are not supported".into(),
            ));
        }
        let repack_attn_moe = matches!(repack_mode, Inkling2RepackMode::AttnCoda | Inkling2RepackMode::All);
        let repack_out = repack_mode == Inkling2RepackMode::All;

        let d = config.hidden_size;
        let hd = config.head_dim;
        let nh = config.n_heads;
        let q_dim = config.q_dim();
        let kv_dim = config.kv_dim();
        let nc = config.conv_kernel;
        let n_exp = config.n_experts;
        let ff = config.expert_ff_dim;
        let rank = config.loop_gate_rank;

        let mut up = Uploader::new(device.clone(), &gguf)?;

        let token_embd = up.mat_raw("token_embd", d, config.vocab_size, 1, true)?;
        if token_embd.fmt == INK2_FMT_NVFP4 {
            return Err(tensor_err(
                "token_embd.weight",
                "NVFP4 token embeddings are not supported (Q8_0 or a float type is)",
            ));
        }
        let token_norm = up.vec("token_embd_norm.weight", d)?;
        let mut output = up.mat_repack("output", d, config.vocab_size, repack_out)?;
        output.n_rows = config.vocab_size_unpadded as u32;
        let output_norm = up.vec("output_norm.weight", d)?;
        let output_res_query = up.vec("output_res_query.weight", d)?;

        let mut layers = Vec::with_capacity(config.n_phys_layers);
        for il in 0..config.n_phys_layers {
            let p = format!("blk.{il}");
            let is_swa = config.layer_is_swa[il];
            let rel_extent = config.layer_rel_extent(il);
            let mut lw = Inkling2LayerWeights {
                is_swa,
                rel_extent: rel_extent as u32,
                ..Inkling2LayerWeights::default()
            };
            lw.wq = up.mat_repack(&format!("{p}.attn_q"), d, q_dim, repack_attn_moe)?;
            lw.wk = up.mat_repack(&format!("{p}.attn_k"), d, kv_dim, repack_attn_moe)?;
            lw.wv = up.mat_repack(&format!("{p}.attn_v"), d, kv_dim, repack_attn_moe)?;
            lw.wo = up.mat_repack(&format!("{p}.attn_output"), q_dim, d, repack_attn_moe)?;
            lw.gate = up.mat_repack(&format!("{p}.attn_gate"), d, q_dim, repack_attn_moe)?;
            lw.sink = up.mat(&format!("{p}.attn_sink_proj"), d, nh)?;
            lw.rel = up.mat_repack(&format!("{p}.attn_rel"), d, config.rel_proj_dim(), repack_attn_moe)?;
            lw.q_clip = up.vec(&format!("{p}.attn_q_clip.weight"), hd * nh)?;
            lw.rel_clip = up.vec(&format!("{p}.attn_rel_clip.weight"), config.rel_dim * nh)?;
            lw.rel_bias = up.vec(&format!("{p}.attn_rel_bias.weight"), config.rel_dim * rel_extent)?;
            lw.k_conv = up.vec(&format!("{p}.attn_k_conv.weight"), nc * kv_dim)?;
            lw.v_conv = up.vec(&format!("{p}.attn_v_conv.weight"), nc * kv_dim)?;
            lw.attn_post_conv = up.vec(&format!("{p}.attn_post_conv.weight"), nc * d)?;
            lw.ffn_post_conv = up.vec(&format!("{p}.ffn_post_conv.weight"), nc * d)?;
            if is_swa {
                let n = up.vec(&format!("{p}.attn_norm.weight"), d)?;
                lw.inp_norm = [n, n, n];
            } else {
                lw.inp_norm = [
                    up.vec(&format!("{p}.attn_q_inp_norm.weight"), d)?,
                    up.vec(&format!("{p}.attn_k_inp_norm.weight"), d)?,
                    up.vec(&format!("{p}.attn_v_inp_norm.weight"), d)?,
                ];
                lw.k_conv_proj = Some(up.mat(&format!("{p}.attn_k_conv_proj"), d, config.conv_proj_dim())?);
                lw.v_conv_proj = Some(up.mat(&format!("{p}.attn_v_conv_proj"), d, config.conv_proj_dim())?);
            }
            let nq = config.attn_res_queries(il);
            lw.n_attn_queries = nq as u32;
            if nq > 0 {
                lw.attn_res_query = up.vec(&format!("{p}.attn_res_query.weight"), d * nq)?;
            }
            lw.ffn_res_query = up.vec(&format!("{p}.ffn_res_query.weight"), d)?;
            lw.ffn_norm = up.vec(&format!("{p}.ffn_norm.weight"), d)?;
            lw.router = up.mat_opt(&format!("{p}.ffn_gate_inp"), d, n_exp, true)?;
            let bias_name = format!("{p}.exp_probs_b.bias");
            if gguf.tensor(&bias_name).is_some() {
                lw.sel_bias = up.vec(&bias_name, n_exp)?;
            }
            lw.gate_up = up.expert_mat(&format!("{p}.ffn_gate_up_exps"), d, 2 * ff, n_exp, repack_attn_moe)?;
            lw.down = up.expert_mat(&format!("{p}.ffn_down_exps"), ff, d, n_exp, repack_attn_moe)?;

            if config.has_loop() && il >= config.loop_start && il < config.loop_end {
                let mut lp = Inkling2LoopWeights {
                    msg_query: up.vec(&format!("{p}.loop_msg_query.weight"), d * INKLING2_CTRL_COUNT)?,
                    ..Inkling2LoopWeights::default()
                };
                for (c, cname) in INKLING2_CTRL_NAMES.iter().enumerate() {
                    lp.down[c] = up.ctrl_mat(&format!("{p}.loop_{cname}_ctrl_down.weight"), rank, 2 * d, None)?;
                    lp.gain_t[c] =
                        up.ctrl_mat(&format!("{p}.loop_{cname}_ctrl_gain.weight"), rank, d, Some((d, rank)))?;
                    lp.forget_t[c] =
                        up.ctrl_mat(&format!("{p}.loop_{cname}_ctrl_forget.weight"), rank, d, Some((d, rank)))?;
                    for kind in ["down", "gain", "forget"] {
                        let sname = format!("{p}.loop_{cname}_ctrl_{kind}.scale");
                        if gguf.tensor(&sname).is_some() {
                            return Err(tensor_err(&sname, "scale tensors on loop controllers are not supported"));
                        }
                    }
                }
                lw.loop_w = Some(lp);
            }
            layers.push(lw);
        }
        up.finish()?;
        device.synchronize()?;
        let param_stats = config.estimate_params_with_storage(&gguf, |name| {
            let bytes = up.tensor_bytes.get(name).copied().unwrap_or(0);
            Some(match name {
                "output.weight" | "output.scale" => bytes / config.vocab_size * config.vocab_size_unpadded,
                _ => bytes,
            })
        });

        let vram_bytes = up.bytes;
        let owned = up.owned;
        Ok(Self {
            gguf,
            device,
            config,
            param_stats,
            token_embd,
            token_norm,
            output,
            output_norm,
            output_res_query,
            layers,
            repack_mode,
            vram_bytes,
            owned,
        })
    }

    pub fn repack_mode(&self) -> Inkling2RepackMode {
        self.repack_mode
    }

    pub fn gguf(&self) -> &Arc<GgufFile> {
        &self.gguf
    }

    pub fn device(&self) -> &CudaDevice {
        &self.device
    }

    pub fn config(&self) -> &Inkling2Config {
        &self.config
    }

    pub fn param_stats(&self) -> &ParamStats {
        &self.param_stats
    }

    pub fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    /// Weight bytes one decoded token reads (`Inkling2Config::estimate_params`).
    pub fn active_bytes_per_token(&self) -> usize {
        self.param_stats.active_bytes_per_token
    }

    pub fn buffer_count(&self) -> usize {
        self.owned.len()
    }
}

/// Dequantizes standard GGUF quantized rows on the host and re-encodes them into raw GGML
/// `NVFP4` (4-bit/lower MoE experts or explicit repack) or `Q8_0` (dense / `Q5_K` / `Q6_K`)
/// blocks ready for the CUDA repack kernels. Returns `(bytes, is_nvfp4)`.
fn requantize_rows_for_cuda(
    name: &str,
    ty: GgmlType,
    raw: &[u8],
    cols: usize,
    rows: usize,
    n_stack: usize,
    repack_to_nvfp4: bool,
) -> Result<(Vec<u8>, bool)> {
    let row_bytes = ty.row_byte_size(cols as u64).map_err(|e| tensor_err(name, e.to_string()))?;
    let expected = row_bytes.saturating_mul(rows);
    if raw.len() != expected {
        return Err(tensor_err(
            name,
            format!("{ty:?} data is {} bytes, expected {expected}", raw.len()),
        ));
    }
    let expert_low_bit = n_stack > 1
        && matches!(
            ty,
            GgmlType::Q4_K
                | GgmlType::Q4_0
                | GgmlType::IQ4_NL
                | GgmlType::IQ4_XS
                | GgmlType::Q3_K
                | GgmlType::Q2_K
        );
    let to_nvfp4 = cols.is_multiple_of(64) && (expert_low_bit || repack_to_nvfp4);
    let dst_row_bytes = if to_nvfp4 { (cols / 64) * 36 } else { (cols / 32) * 34 };
    let mut out = Vec::with_capacity(dst_row_bytes.saturating_mul(rows));
    let mut row_f32 = vec![0.0f32; cols];
    for r in 0..rows {
        let src = &raw[r * row_bytes..(r + 1) * row_bytes];
        dequantize_row(ty, src, &mut row_f32).map_err(|e| tensor_err(name, e.to_string()))?;
        let enc = if to_nvfp4 {
            quantize_row_nvfp4(&row_f32)
        } else {
            quantize_row_q8_0(&row_f32)
        }
        .map_err(|e| tensor_err(name, e.to_string()))?;
        out.extend_from_slice(&enc);
    }
    Ok((out, to_nvfp4))
}

#[cfg(test)]
mod tests {
    use super::*;
    use loopy_gguf::quant::quantize_row;

    #[test]
    fn requantize_rows_routes_experts_to_nvfp4_and_dense_to_q8() {
        let cols = 256usize;
        let rows = 2usize;
        let mut src_f32 = vec![0.0f32; cols * rows];
        for (i, v) in src_f32.iter_mut().enumerate() {
            *v = ((i % 29) as f32 - 14.0) * 0.05;
        }
        let mut q4k_raw = Vec::new();
        for r in 0..rows {
            q4k_raw.extend_from_slice(&quantize_row(GgmlType::Q4_K, &src_f32[r * cols..(r + 1) * cols]).unwrap());
        }
        let (exp_nvfp4, is_f4) =
            requantize_rows_for_cuda("blk.0.ffn_down_exps.weight", GgmlType::Q4_K, &q4k_raw, cols, rows, 2, false)
                .unwrap();
        assert!(is_f4);
        assert_eq!(exp_nvfp4.len(), rows * (cols / 64) * 36);

        let (dense_q8, is_f4_dense) =
            requantize_rows_for_cuda("blk.0.attn_q.weight", GgmlType::Q4_K, &q4k_raw, cols, rows, 1, false)
                .unwrap();
        assert!(!is_f4_dense);
        assert_eq!(dense_q8.len(), rows * (cols / 32) * 34);

        let mut q6k_raw = Vec::new();
        for r in 0..rows {
            q6k_raw.extend_from_slice(&quantize_row(GgmlType::Q6_K, &src_f32[r * cols..(r + 1) * cols]).unwrap());
        }
        let (q6_q8, is_f4_q6) =
            requantize_rows_for_cuda("blk.0.ffn_down_exps.weight", GgmlType::Q6_K, &q6k_raw, cols, rows, 2, false)
                .unwrap();
        assert!(!is_f4_q6);
        assert_eq!(q6_q8.len(), rows * (cols / 32) * 34);
    }
}
