//! GPU f64 reference forward pass for Qwen4 (`loopy reference --device gpu`).
//!
//! Host driver for `kernels/qwen4_ref_f64.cu`. It runs the same computation as
//! `loopy_core::CpuQwen4Model` in the high-precision mode (`set_ref_compute(_, true)`), one token
//! at a time and in the same operation order, so its logits match the CPU reference to rounding
//! (on the real model they are bit-identical). It uses none of the production kernels or the
//! production CUDA wrappers in this crate: weights are the GGUF tensors uploaded unchanged, and
//! the reference kernels dequantize them on the fly.
//!
//! What runs on the host: tensor lookup and shape checks, the PLE n-gram row hashing
//! (`PleHasher::hash_rows`, then the raw rows are uploaded and dequantized on the GPU), the RoPE
//! cos/sin table (computed with Rust's `powf` and `sin_cos` exactly as `rope_neox_inplace` does),
//! and the Lightning Indexer block ranking (scores come back from the GPU and are sorted with the
//! CPU reference's comparator).

use std::ffi::CStr;
use std::sync::Arc;

use loopy_core::{PleHasher, Qwen4Config};
use loopy_gguf::{GgmlType, GgufFile, TensorInfo};

use crate::error::{CudaError, Result};

type DPtr = u64;

const MOE_RENORM_EPS: f32 = 6.103_515_6e-5; // 2^-14, as in qwen4_cpu_ref.rs
const PLE_GATE_EPS: f32 = 1e-6;

#[allow(dead_code)]
mod sys {
    use super::DPtr;
    extern "C" {
        pub fn lref_malloc(out: *mut DPtr, bytes: u64) -> i32;
        pub fn lref_free(p: DPtr) -> i32;
        pub fn lref_memset0(p: DPtr, bytes: u64) -> i32;
        pub fn lref_h2d(dst: DPtr, src: *const libc::c_void, bytes: u64) -> i32;
        pub fn lref_d2h(dst: *mut libc::c_void, src: DPtr, bytes: u64) -> i32;
        pub fn lref_d2d(dst: DPtr, src: DPtr, bytes: u64) -> i32;
        pub fn lref_sync() -> i32;
        pub fn lref_error_string(code: i32) -> *const libc::c_char;
        pub fn lref_mem_info(free_b: *mut u64, total_b: *mut u64) -> i32;
        pub fn lref_dequant(ty: i32, src: DPtr, n: i64, dst: DPtr) -> i32;
        pub fn lref_matvec(
            ty: i32,
            w: DPtr,
            row_bytes: u64,
            rows: i32,
            cols: i32,
            x: DPtr,
            out: DPtr,
            batch: i32,
            ids: DPtr,
            mat_stride: u64,
            x_stride: i32,
            out_stride: i32,
        ) -> i32;
        pub fn lref_rmsnorm(
            x: DPtr,
            w: DPtr,
            w_group_stride: i32,
            n_groups: i32,
            len: i32,
            eps: f32,
            out: DPtr,
        ) -> i32;
        pub fn lref_replicate(src: DPtr, d: i32, hc: i32, dst: DPtr) -> i32;
        pub fn lref_scale(x: DPtr, n: i32, s: DPtr) -> i32;
        pub fn lref_hc_lo(
            lo_src: DPtr,
            n_lo: i32,
            inj_src: DPtr,
            n_inj: i32,
            inv_hc: f32,
            lo: DPtr,
            inj: DPtr,
        ) -> i32;
        pub fn lref_hc_collapse(xn: DPtr, gate: DPtr, hc: i32, d: i32, inv_hc: f32, cur: DPtr)
            -> i32;
        pub fn lref_hc_post(res: DPtr, out: DPtr, inj: DPtr, hc: i32, d: i32) -> i32;
        pub fn lref_ple_gate(
            key: DPtr,
            query: DPtr,
            value: DPtr,
            hc: i32,
            d: i32,
            inv_sqrt_d: f32,
            gate_eps: f32,
            gated: DPtr,
        ) -> i32;
        pub fn lref_ple_conv(
            res: DPtr,
            gated: DPtr,
            normed: DPtr,
            conv_w: DPtr,
            state: DPtr,
            hc_dim: i32,
            kern: i32,
            dil: i32,
            hist: i32,
        ) -> i32;
        pub fn lref_gdn_gates(
            beta_raw: DPtr,
            alpha_raw: DPtr,
            dt_bias: DPtr,
            ssm_a: DPtr,
            h_v: i32,
            beta: DPtr,
            g: DPtr,
        ) -> i32;
        pub fn lref_gdn_conv(
            qkv: DPtr,
            conv_w: DPtr,
            state: DPtr,
            channels: i32,
            d_conv: i32,
            hist: i32,
            out: DPtr,
        ) -> i32;
        pub fn lref_l2norm(x: DPtr, n_heads: i32, head_dim: i32, eps: f32) -> i32;
        pub fn lref_gdn_recur(
            q: DPtr,
            k: DPtr,
            v: DPtr,
            g: DPtr,
            beta: DPtr,
            state: DPtr,
            h_v: i32,
            h_k: i32,
            head_dim: i32,
            scale: f32,
            out: DPtr,
        ) -> i32;
        pub fn lref_mul_sigmoid(a: DPtr, z: DPtr, n: i32, out: DPtr) -> i32;
        pub fn lref_qsa_split(qfull: DPtr, n_heads: i32, hd: i32, q: DPtr, gate: DPtr) -> i32;
        pub fn lref_rope(
            x: DPtr,
            n_heads: i32,
            head_stride: i32,
            half: i32,
            cosv: DPtr,
            sinv: DPtr,
        ) -> i32;
        pub fn lref_pool_mean(raw: DPtr, kpool: i32, dim: i32, inv: f32, mean: DPtr) -> i32;
        pub fn lref_index_scores(
            q: DPtr,
            nh: i32,
            hd: i32,
            pool: DPtr,
            n_blocks: i32,
            idx_scale: f32,
            scores: DPtr,
        ) -> i32;
        pub fn lref_attn_scores(
            q: DPtr,
            kc: DPtr,
            idx: DPtr,
            l: i32,
            n_heads: i32,
            n_kv: i32,
            hd: i32,
            kq_scale: f32,
            scores: DPtr,
        ) -> i32;
        pub fn lref_softmax_rows(s: DPtr, n_rows: i32, l: i32) -> i32;
        pub fn lref_attn_out(
            p: DPtr,
            vc: DPtr,
            idx: DPtr,
            l: i32,
            n_heads: i32,
            n_kv: i32,
            vd: i32,
            gate: DPtr,
            out: DPtr,
        ) -> i32;
        pub fn lref_moe_topk(probs: DPtr, n_exp: i32, top_k: i32, eps: f32, ids: DPtr, w: DPtr)
            -> i32;
        pub fn lref_swiglu(g: DPtr, u: DPtr, n: i32, out: DPtr) -> i32;
        pub fn lref_dot_sigmoid(a: DPtr, b: DPtr, n: i32, out: DPtr) -> i32;
        pub fn lref_moe_combine(
            down: DPtr,
            w: DPtr,
            top_k: i32,
            d: i32,
            sh_out: DPtr,
            sh_gate: DPtr,
            out: DPtr,
        ) -> i32;
        pub fn lref_test_math(func: i32, start: u32, n: i32, out: DPtr) -> i32;
    }
}

fn ck(code: i32, what: &str) -> Result<()> {
    match code {
        0 => Ok(()),
        c if c < 0 => Err(CudaError::Unsupported(format!("gpu reference: {what}"))),
        c => {
            let msg = unsafe { CStr::from_ptr(sys::lref_error_string(c)) }
                .to_string_lossy()
                .into_owned();
            Err(CudaError::Runtime {
                code: c,
                message: format!("gpu reference {what}: {msg}"),
            })
        }
    }
}

/// Kernel type code for the GGML types the reference kernels dequantize.
fn type_code(ty: GgmlType) -> Result<i32> {
    match ty {
        GgmlType::F32
        | GgmlType::F16
        | GgmlType::BF16
        | GgmlType::Q8_0
        | GgmlType::Q5_0
        | GgmlType::Q4_K
        | GgmlType::Q6_K => Ok(ty as u32 as i32),
        other => Err(CudaError::Unsupported(format!(
            "gpu reference kernels do not dequantize {other:?}"
        ))),
    }
}

/// An owned device allocation.
struct DevBuf {
    ptr: DPtr,
    bytes: usize,
}

impl DevBuf {
    fn new(bytes: usize) -> Result<Self> {
        let mut ptr: DPtr = 0;
        ck(unsafe { sys::lref_malloc(&mut ptr, bytes.max(1) as u64) }, "cudaMalloc")?;
        ck(unsafe { sys::lref_memset0(ptr, bytes.max(1) as u64) }, "cudaMemset")?;
        Ok(Self { ptr, bytes })
    }

    fn f32s(n: usize) -> Result<Self> {
        Self::new(n * 4)
    }

    fn upload(&self, off: usize, data: &[u8]) -> Result<()> {
        if off + data.len() > self.bytes {
            return Err(CudaError::OutOfBounds("gpu reference upload".into()));
        }
        if data.is_empty() {
            return Ok(());
        }
        ck(
            unsafe { sys::lref_h2d(self.ptr + off as u64, data.as_ptr().cast(), data.len() as u64) },
            "upload",
        )
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        unsafe {
            sys::lref_free(self.ptr);
        }
    }
}

fn download_f32(ptr: DPtr, n: usize) -> Result<Vec<f32>> {
    let mut v = vec![0.0f32; n];
    if n > 0 {
        ck(
            unsafe { sys::lref_d2h(v.as_mut_ptr().cast(), ptr, (n * 4) as u64) },
            "download",
        )?;
    }
    Ok(v)
}

fn upload_f32(ptr: DPtr, v: &[f32]) -> Result<()> {
    if v.is_empty() {
        return Ok(());
    }
    ck(
        unsafe { sys::lref_h2d(ptr, v.as_ptr().cast(), (v.len() * 4) as u64) },
        "upload",
    )
}

/// Dequantizes `n` consecutive values of a raw GGML byte stream on the GPU (test hook).
pub fn gpu_ref_dequant(ty: GgmlType, raw: &[u8], n: usize) -> Result<Vec<f32>> {
    let code = type_code(ty)?;
    let src = DevBuf::new(raw.len())?;
    src.upload(0, raw)?;
    let dst = DevBuf::f32s(n)?;
    ck(unsafe { sys::lref_dequant(code, src.ptr, n as i64, dst.ptr) }, "dequant")?;
    download_f32(dst.ptr, n)
}

/// `out = W x` with the reference matvec kernel (`W` is `rows` raw GGML rows of `cols` values).
pub fn gpu_ref_matvec(
    ty: GgmlType,
    raw: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
) -> Result<Vec<f32>> {
    let code = type_code(ty)?;
    let row_bytes = ty.row_byte_size(cols as u64)?;
    if raw.len() != rows * row_bytes || x.len() != cols {
        return Err(CudaError::InvalidArgument("gpu_ref_matvec shape".into()));
    }
    let w = DevBuf::new(raw.len())?;
    w.upload(0, raw)?;
    let xb = DevBuf::f32s(cols)?;
    upload_f32(xb.ptr, x)?;
    let ob = DevBuf::f32s(rows)?;
    ck(
        unsafe {
            sys::lref_matvec(
                code,
                w.ptr,
                row_bytes as u64,
                rows as i32,
                cols as i32,
                xb.ptr,
                ob.ptr,
                1,
                0,
                0,
                0,
                0,
            )
        },
        "matvec",
    )?;
    download_f32(ob.ptr, rows)
}

/// Evaluates the reference kernels' scalar math on `n` consecutive f32 bit patterns starting at
/// `start_bits` (`func` 0 = expf, 1 = log1pf). Test hook.
pub fn gpu_ref_math(func: i32, start_bits: u32, n: usize) -> Result<Vec<f32>> {
    let out = DevBuf::f32s(n)?;
    ck(
        unsafe { sys::lref_test_math(func, start_bits, n as i32, out.ptr) },
        "test_math",
    )?;
    download_f32(out.ptr, n)
}

/// One uploaded GGUF tensor.
#[derive(Clone, Copy, Debug)]
struct DT {
    ptr: DPtr,
    code: i32,
    ne0: usize,
    row_bytes: usize,
}

enum HcDown {
    Merged(DT),
    Split { down: DT, inject: Option<DT> },
}

struct HcW {
    norm: DPtr,
    down: HcDown,
    up: DT,
}

struct PleW {
    key: DT,
    value: DT,
    norm_key: DPtr,
    norm_query: DPtr,
    norm_conv: DPtr,
    conv: DPtr,
    state_off: usize,
}

enum Qkvz {
    Merged(DT),
    Split { qkv: DT, gate: DT },
}

enum BetaAlpha {
    Merged(DT),
    Split { beta: DT, alpha: DT },
}

struct GdnW {
    qkvz: Qkvz,
    ba: BetaAlpha,
    conv: DPtr,
    dt_bias: DPtr,
    ssm_a: DPtr,
    ssm_norm: DPtr,
    out: DT,
    conv_state_off: usize,
    ssm_state_off: usize,
}

struct IndexerW {
    q: DT,
    k: DT,
    q_norm: DPtr,
    k_norm: DPtr,
    kraw_off: usize,
    kpool_off: usize,
}

struct QsaW {
    q: DT,
    k: DT,
    v: DT,
    q_norm: DPtr,
    k_norm: DPtr,
    o: DT,
    indexer: Option<IndexerW>,
    kpool: usize,
    k_off: usize,
    v_off: usize,
}

enum AttnW {
    Gdn(GdnW),
    Qsa(QsaW),
}

enum GateUp {
    Fused(DT),
    Split { gate: DT, up: DT },
}

struct MoeW {
    router: DT,
    gate_up: GateUp,
    down: DT,
    sh_gate_inp: DPtr,
    sh_gate: DT,
    sh_up: DT,
    sh_down: DT,
}

struct LayerW {
    ple: Option<PleW>,
    hc_attn: HcW,
    attn: AttnW,
    hc_ffn: HcW,
    moe: MoeW,
}

/// Scratch activations (all f32 unless noted).
struct Scratch {
    res_hc: DevBuf,
    cur: DevBuf,
    inject: DevBuf,
    xn: DevBuf,
    lo_inj: DevBuf,
    lo: DevBuf,
    gate_hc: DevBuf,
    emb: DevBuf,
    ple_raw: DevBuf,
    ple_emb: DevBuf,
    key_raw: DevBuf,
    value: DevBuf,
    key: DevBuf,
    query: DevBuf,
    gated: DevBuf,
    normed: DevBuf,
    block_out: DevBuf,
    qkvz: DevBuf,
    ba: DevBuf,
    beta: DevBuf,
    g: DevBuf,
    conv_out: DevBuf,
    gdn_out: DevBuf,
    gdn_normed: DevBuf,
    gdn_gated: DevBuf,
    qfull: DevBuf,
    q: DevBuf,
    qgate: DevBuf,
    q_idx: DevBuf,
    pool_mean: DevBuf,
    block_scores: DevBuf,
    sel_idx: DevBuf, // i32
    scores: DevBuf,
    attn_gated: DevBuf,
    router: DevBuf,
    ids: DevBuf, // i32
    wts: DevBuf,
    ex_gate: DevBuf,
    ex_up: DevBuf,
    ex_act: DevBuf,
    ex_down: DevBuf,
    sh_g: DevBuf,
    sh_u: DevBuf,
    sh_act: DevBuf,
    sh_out: DevBuf,
    sh_gate: DevBuf,
    logits: DevBuf,
}

/// The Qwen4 trunk on the GPU with f64 reference kernels, plus one sequence state and one
/// snapshot slot (enough for `loopy reference`: prefill, snapshot, decode, restore, re-decode).
pub struct GpuQwen4Ref {
    gguf: Arc<GgufFile>,
    cfg: Qwen4Config,
    ple_hasher: Option<PleHasher>,
    ple_table: Option<TensorInfo>,
    ple_scale: Option<DPtr>,
    max_ctx: usize,
    _weights: DevBuf,
    _small: Vec<DevBuf>,
    embd: DT,
    lm_head: DT,
    output_hc: HcW,
    layers: Vec<LayerW>,
    rope_cos: DevBuf,
    rope_sin: DevBuf,
    rope_half: usize,
    s: Scratch,
    arena: DevBuf,
    snap_arena: DevBuf,
    history: Vec<u32>,
    snap_history: Option<Vec<u32>>,
    inv_hc: f32,
    upload_s: f64,
    weight_bytes: usize,
}

struct Loader<'a> {
    gguf: &'a GgufFile,
    weights: &'a DevBuf,
    offsets: std::collections::HashMap<String, usize>,
    small: Vec<DevBuf>,
}

impl Loader<'_> {
    fn info(&self, name: &str) -> Result<&TensorInfo> {
        Ok(self.gguf.require_tensor(name)?)
    }

    fn dt(&self, name: &str) -> Result<DT> {
        let info = self.info(name)?;
        let off = *self
            .offsets
            .get(name)
            .ok_or_else(|| CudaError::InvalidArgument(format!("tensor {name} was not uploaded")))?;
        Ok(DT {
            ptr: self.weights.ptr + off as u64,
            code: type_code(info.ggml_type)?,
            ne0: info.dims[0] as usize,
            row_bytes: info.ggml_type.row_byte_size(info.dims[0])?,
        })
    }

    fn dt2(&self, name: &str, ne0: usize, ne1: usize) -> Result<DT> {
        let info = self.info(name)?;
        if info.dims[0] as usize != ne0 || info.dims[1] as usize != ne1 {
            return Err(CudaError::InvalidArgument(format!(
                "{name}: expected [{ne0}, {ne1}], got {:?}",
                info.dims
            )));
        }
        self.dt(name)
    }

    fn dt3(&self, name: &str, ne0: usize, ne1: usize, ne2: usize) -> Result<DT> {
        let info = self.info(name)?;
        if info.dims[0] as usize != ne0 || info.dims[1] as usize != ne1 || info.dims[2] as usize != ne2
        {
            return Err(CudaError::InvalidArgument(format!(
                "{name}: expected [{ne0}, {ne1}, {ne2}], got {:?}",
                info.dims
            )));
        }
        self.dt(name)
    }

    /// Dequantizes a whole tensor to an f32 device vector (on the GPU, from the uploaded bytes).
    fn f32v(&mut self, name: &str, expected: usize) -> Result<DPtr> {
        let info = self.info(name)?;
        if info.n_elements() != expected {
            return Err(CudaError::InvalidArgument(format!(
                "{name}: expected {expected} elements, got {:?}",
                info.dims
            )));
        }
        let t = self.dt(name)?;
        let buf = DevBuf::f32s(expected)?;
        ck(
            unsafe { sys::lref_dequant(t.code, t.ptr, expected as i64, buf.ptr) },
            "dequant",
        )?;
        let p = buf.ptr;
        self.small.push(buf);
        Ok(p)
    }

    fn hc(
        &mut self,
        norm: &str,
        merged: Option<&str>,
        down: &str,
        inject: Option<&str>,
        up: &str,
        cfg: &Qwen4Config,
    ) -> Result<HcW> {
        let hc_dim = cfg.hc_dim();
        let lr = cfg.hc_low_rank;
        let hc = cfg.hc_count;
        let norm = self.f32v(norm, hc_dim)?;
        let down = match merged.filter(|m| self.gguf.tensor(m).is_some()) {
            Some(m) => HcDown::Merged(self.dt2(m, hc_dim, lr + hc)?),
            None => HcDown::Split {
                down: self.dt2(down, hc_dim, lr)?,
                inject: match inject {
                    Some(n) => Some(self.dt2(n, hc_dim, hc)?),
                    None => None,
                },
            },
        };
        let up = self.dt2(up, lr, hc_dim)?;
        Ok(HcW { norm, down, up })
    }
}

impl GpuQwen4Ref {
    /// Uploads the trunk tensors (everything except the host-side PLE table and the MTP layer)
    /// and allocates one sequence state for up to `max_ctx` positions.
    pub fn new(gguf: Arc<GgufFile>, max_ctx: usize, verbose: bool) -> Result<Self> {
        let cfg = Qwen4Config::from_gguf(&gguf)
            .map_err(|e| CudaError::InvalidArgument(format!("qwen4 config: {e}")))?;
        let d = cfg.hidden_size;
        let hc = cfg.hc_count;
        let hc_dim = cfg.hc_dim();
        let max_ctx = max_ctx.max(1);

        // 1. Upload every needed tensor as-is into one allocation.
        let mtp_prefix = format!("blk.{}.", cfg.n_trunk_layers);
        let wanted: Vec<&TensorInfo> = gguf
            .tensors()
            .iter()
            .filter(|t| t.name != "per_layer_token_embd.weight")
            .filter(|t| !(cfg.has_mtp() && t.name.starts_with(&mtp_prefix)))
            .collect();
        let mut offsets = std::collections::HashMap::new();
        let mut total = 0usize;
        for t in &wanted {
            offsets.insert(t.name.clone(), total);
            total += t.byte_size.div_ceil(256) * 256;
        }
        let (mut free_b, mut total_b) = (0u64, 0u64);
        ck(unsafe { sys::lref_mem_info(&mut free_b, &mut total_b) }, "cudaMemGetInfo")?;
        if (total as u64) + (1u64 << 30) > free_b {
            return Err(CudaError::InvalidArgument(format!(
                "gpu reference needs {:.2} GiB for weights, {:.2} GiB free",
                total as f64 / (1u64 << 30) as f64,
                free_b as f64 / (1u64 << 30) as f64
            )));
        }
        let t0 = std::time::Instant::now();
        let weights = DevBuf::new(total)?;
        let mut done = 0usize;
        let mut next_report = 4usize << 30;
        for t in &wanted {
            let data = gguf.tensor_data(t);
            let off = offsets[&t.name];
            for (ci, chunk) in data.chunks(64 << 20).enumerate() {
                weights.upload(off + ci * (64 << 20), chunk)?;
            }
            done += t.byte_size;
            if verbose && done >= next_report {
                eprintln!(
                    "[ref-gpu] uploaded {:.1} / {:.1} GiB ({:.0}s)",
                    done as f64 / (1u64 << 30) as f64,
                    total as f64 / (1u64 << 30) as f64,
                    t0.elapsed().as_secs_f64()
                );
                next_report += 4usize << 30;
            }
        }
        let upload_s = t0.elapsed().as_secs_f64();

        let mut ld = Loader {
            gguf: &gguf,
            weights: &weights,
            offsets,
            small: Vec::new(),
        };

        // 2. Global tensors.
        let embd = ld.dt2("token_embd.weight", d, cfg.vocab_size)?;
        let lm_head = if gguf.tensor("output.weight").is_some() {
            ld.dt2("output.weight", d, cfg.vocab_size)?
        } else {
            embd
        };
        let output_hc = ld.hc(
            "output_hc_norm.weight",
            None,
            "output_hc_down.weight",
            None,
            "output_hc_up.weight",
            &cfg,
        )?;
        let ple_hasher = if cfg.has_ple() {
            Some(
                PleHasher::from_config(&cfg)
                    .map_err(|e| CudaError::InvalidArgument(format!("ple hasher: {e}")))?,
            )
        } else {
            None
        };
        let ple_table = if cfg.has_ple() {
            let t = gguf.require_tensor("per_layer_token_embd.weight")?.clone();
            type_code(t.ggml_type)?;
            if t.dims[0] as usize != cfg.ple_head_dim {
                return Err(CudaError::InvalidArgument(
                    "per_layer_token_embd.weight row width".into(),
                ));
            }
            Some(t)
        } else {
            None
        };
        let ple_scale = if cfg.has_ple() && gguf.tensor("per_layer_token_embd.scale").is_some() {
            Some(ld.f32v("per_layer_token_embd.scale", 1)?)
        } else {
            None
        };

        // 3. Layers, with offsets into the state arena (f32 units).
        let mut arena_len = 0usize;
        let mut take = |n: usize| {
            let o = arena_len;
            arena_len += n.div_ceil(64) * 64;
            o
        };
        let mut layers = Vec::with_capacity(cfg.n_trunk_layers);
        for li in 0..cfg.n_trunk_layers {
            let lc = &cfg.layers[li];
            let p = |s: &str| format!("blk.{li}.{s}");
            let ple = if lc.has_ple {
                let ple_dim = cfg.ple_dim();
                let conv_name = p("ple_conv1d.weight");
                let ci = gguf.require_tensor(&conv_name)?;
                if ci.dims[0] as usize != cfg.ple_conv_kernel {
                    return Err(CudaError::InvalidArgument(format!("{conv_name} shape")));
                }
                Some(PleW {
                    key: ld.dt2(&p("ple_key.weight"), ple_dim, hc_dim)?,
                    value: ld.dt2(&p("ple_value.weight"), ple_dim, d)?,
                    norm_key: ld.f32v(&p("ple_norm_key.weight"), hc_dim)?,
                    norm_query: ld.f32v(&p("ple_norm_query.weight"), hc_dim)?,
                    norm_conv: ld.f32v(&p("ple_norm_conv.weight"), hc_dim)?,
                    conv: ld.f32v(&conv_name, cfg.ple_conv_kernel * hc_dim)?,
                    state_off: take(cfg.ple_conv_history() * hc_dim),
                })
            } else {
                None
            };
            let hc_attn = ld.hc(
                &p("hc_attn_norm.weight"),
                Some(&p("hc_attn_down_inject.weight")),
                &p("hc_attn_down.weight"),
                Some(&p("hc_attn_inject.weight")),
                &p("hc_attn_up.weight"),
                &cfg,
            )?;
            let attn = if lc.is_recurrent {
                let cc = cfg.ssm_conv_channels();
                let vd = cfg.ssm_value_dim();
                let h_v = cfg.ssm_time_step_rank;
                let hd = cfg.ssm_state_size;
                let dc = cfg.ssm_conv_kernel;
                let qkvz = if gguf.tensor(&p("attn_qkv_gate.weight")).is_some() {
                    Qkvz::Merged(ld.dt2(&p("attn_qkv_gate.weight"), d, cc + vd)?)
                } else {
                    Qkvz::Split {
                        qkv: ld.dt2(&p("attn_qkv.weight"), d, cc)?,
                        gate: ld.dt2(&p("attn_gate.weight"), d, vd)?,
                    }
                };
                let ba = if gguf.tensor(&p("ssm_beta_alpha.weight")).is_some() {
                    BetaAlpha::Merged(ld.dt2(&p("ssm_beta_alpha.weight"), d, 2 * h_v)?)
                } else {
                    BetaAlpha::Split {
                        beta: ld.dt2(&p("ssm_beta.weight"), d, h_v)?,
                        alpha: ld.dt2(&p("ssm_alpha.weight"), d, h_v)?,
                    }
                };
                let conv_name = p("ssm_conv1d.weight");
                if gguf.require_tensor(&conv_name)?.dims[0] as usize != dc {
                    return Err(CudaError::InvalidArgument(format!("{conv_name} shape")));
                }
                AttnW::Gdn(GdnW {
                    qkvz,
                    ba,
                    conv: ld.f32v(&conv_name, dc * cc)?,
                    dt_bias: ld.f32v(&p("ssm_dt.bias"), h_v)?,
                    ssm_a: ld.f32v(&p("ssm_a"), h_v)?,
                    ssm_norm: ld.f32v(&p("ssm_norm.weight"), hd)?,
                    out: ld.dt2(&p("ssm_out.weight"), vd, d)?,
                    conv_state_off: take(cfg.ssm_conv_history() * cc),
                    ssm_state_off: take(h_v * hd * hd),
                })
            } else {
                let nh = cfg.n_heads;
                let nkv = cfg.n_kv_heads;
                let hd = cfg.head_dim;
                let vd = cfg.value_dim;
                if vd != hd || nkv == 0 || !nh.is_multiple_of(nkv) {
                    return Err(CudaError::Unsupported(
                        "gpu reference needs value_dim == head_dim and n_heads % n_kv == 0".into(),
                    ));
                }
                let kpool = lc.compress_ratio;
                let indexer = if let Some(blocks) = max_ctx.checked_div(kpool) {
                    let ih = cfg.indexer_n_heads;
                    let ihd = cfg.indexer_head_dim;
                    if cfg.rope_dim > ihd {
                        return Err(CudaError::InvalidArgument("rope_dim > indexer_head_dim".into()));
                    }
                    Some(IndexerW {
                        q: ld.dt2(&p("indexer.q_proj.weight"), d, ih * ihd)?,
                        k: ld.dt2(&p("indexer.k_proj.weight"), d, ihd)?,
                        q_norm: ld.f32v(&p("indexer.q_norm.weight"), ihd)?,
                        k_norm: ld.f32v(&p("indexer.k_norm.weight"), ihd)?,
                        kraw_off: take(max_ctx * ihd),
                        kpool_off: take((blocks + 1) * ihd),
                    })
                } else {
                    None
                };
                AttnW::Qsa(QsaW {
                    q: ld.dt2(&p("attn_q.weight"), d, nh * 2 * hd)?,
                    k: ld.dt2(&p("attn_k.weight"), d, nkv * hd)?,
                    v: ld.dt2(&p("attn_v.weight"), d, nkv * vd)?,
                    q_norm: ld.f32v(&p("attn_q_norm.weight"), hd)?,
                    k_norm: ld.f32v(&p("attn_k_norm.weight"), hd)?,
                    o: ld.dt2(&p("attn_output.weight"), nh * vd, d)?,
                    indexer,
                    kpool,
                    k_off: take(max_ctx * nkv * hd),
                    v_off: take(max_ctx * nkv * vd),
                })
            };
            let hc_ffn = ld.hc(
                &p("hc_ffn_norm.weight"),
                Some(&p("hc_ffn_down_inject.weight")),
                &p("hc_ffn_down.weight"),
                Some(&p("hc_ffn_inject.weight")),
                &p("hc_ffn_up.weight"),
                &cfg,
            )?;
            let n_exp = cfg.n_experts;
            let ff = cfg.expert_ff;
            let sh = cfg.shared_expert_ff;
            let gate_up = if gguf.tensor(&p("ffn_gate_up_exps.weight")).is_some() {
                GateUp::Fused(ld.dt3(&p("ffn_gate_up_exps.weight"), d, 2 * ff, n_exp)?)
            } else {
                GateUp::Split {
                    gate: ld.dt3(&p("ffn_gate_exps.weight"), d, ff, n_exp)?,
                    up: ld.dt3(&p("ffn_up_exps.weight"), d, ff, n_exp)?,
                }
            };
            let moe = MoeW {
                router: ld.dt2(&p("ffn_gate_inp.weight"), d, n_exp)?,
                gate_up,
                down: ld.dt3(&p("ffn_down_exps.weight"), ff, d, n_exp)?,
                sh_gate_inp: ld.f32v(&p("ffn_gate_inp_shexp.weight"), d)?,
                sh_gate: ld.dt2(&p("ffn_gate_shexp.weight"), d, sh)?,
                sh_up: ld.dt2(&p("ffn_up_shexp.weight"), d, sh)?,
                sh_down: ld.dt2(&p("ffn_down_shexp.weight"), sh, d)?,
            };
            layers.push(LayerW {
                ple,
                hc_attn,
                attn,
                hc_ffn,
                moe,
            });
        }
        let small = std::mem::take(&mut ld.small);
        drop(ld);

        // 4. RoPE table: cos/sin for every position, exactly as rope_neox_inplace computes them.
        let rope_dim = cfg.rope_dim;
        let half = rope_dim / 2;
        let mut cosv = vec![0.0f32; max_ctx * half.max(1)];
        let mut sinv = vec![0.0f32; max_ctx * half.max(1)];
        let rope_dim_f = rope_dim as f32;
        for pos in 0..max_ctx {
            let pos_f = pos as f32;
            for i in 0..half {
                let inv_freq = 1.0f32 / cfg.rope_theta.powf(2.0 * (i as f32) / rope_dim_f);
                if inv_freq == 0.0 {
                    return Err(CudaError::Unsupported("zero RoPE frequency".into()));
                }
                let angle = pos_f * inv_freq;
                let (s, c) = angle.sin_cos();
                cosv[pos * half + i] = c;
                sinv[pos * half + i] = s;
            }
        }
        let rope_cos = DevBuf::f32s(cosv.len())?;
        upload_f32(rope_cos.ptr, &cosv)?;
        let rope_sin = DevBuf::f32s(sinv.len())?;
        upload_f32(rope_sin.ptr, &sinv)?;

        // 5. Scratch.
        let c = &cfg;
        let cc = c.ssm_conv_channels();
        let vdim = c.ssm_value_dim();
        let top_k = c.n_experts_used;
        let ple_raw_bytes = match (&ple_table, &ple_hasher) {
            (Some(t), Some(h)) => h.n_heads() * t.ggml_type.row_byte_size(t.dims[0])?,
            _ => 0,
        };
        let kpool_min = c
            .layers
            .iter()
            .take(c.n_trunk_layers)
            .map(|l| l.compress_ratio)
            .filter(|&r| r > 0)
            .min()
            .unwrap_or(1);
        let s = Scratch {
            res_hc: DevBuf::f32s(hc_dim)?,
            cur: DevBuf::f32s(d)?,
            inject: DevBuf::f32s(hc)?,
            xn: DevBuf::f32s(hc_dim)?,
            lo_inj: DevBuf::f32s(c.hc_low_rank + hc)?,
            lo: DevBuf::f32s(c.hc_low_rank)?,
            gate_hc: DevBuf::f32s(hc_dim)?,
            emb: DevBuf::f32s(d)?,
            ple_raw: DevBuf::new(ple_raw_bytes)?,
            ple_emb: DevBuf::f32s(c.ple_dim().max(1))?,
            key_raw: DevBuf::f32s(hc_dim)?,
            value: DevBuf::f32s(d)?,
            key: DevBuf::f32s(hc_dim)?,
            query: DevBuf::f32s(hc_dim)?,
            gated: DevBuf::f32s(hc_dim)?,
            normed: DevBuf::f32s(hc_dim)?,
            block_out: DevBuf::f32s(d)?,
            qkvz: DevBuf::f32s(cc + vdim)?,
            ba: DevBuf::f32s(2 * c.ssm_time_step_rank)?,
            beta: DevBuf::f32s(c.ssm_time_step_rank)?,
            g: DevBuf::f32s(c.ssm_time_step_rank)?,
            conv_out: DevBuf::f32s(cc)?,
            gdn_out: DevBuf::f32s(vdim)?,
            gdn_normed: DevBuf::f32s(vdim)?,
            gdn_gated: DevBuf::f32s(vdim)?,
            qfull: DevBuf::f32s(c.n_heads * 2 * c.head_dim)?,
            q: DevBuf::f32s(c.n_heads * c.head_dim)?,
            qgate: DevBuf::f32s(c.n_heads * c.head_dim)?,
            q_idx: DevBuf::f32s((c.indexer_n_heads * c.indexer_head_dim).max(1))?,
            pool_mean: DevBuf::f32s(c.indexer_head_dim.max(1))?,
            block_scores: DevBuf::f32s(max_ctx / kpool_min + 1)?,
            sel_idx: DevBuf::new(max_ctx * 4)?,
            scores: DevBuf::f32s(c.n_heads * max_ctx)?,
            attn_gated: DevBuf::f32s(c.n_heads * c.value_dim)?,
            router: DevBuf::f32s(c.n_experts)?,
            ids: DevBuf::new(top_k * 4)?,
            wts: DevBuf::f32s(top_k)?,
            ex_gate: DevBuf::f32s(top_k * c.expert_ff)?,
            ex_up: DevBuf::f32s(top_k * c.expert_ff)?,
            ex_act: DevBuf::f32s(top_k * c.expert_ff)?,
            ex_down: DevBuf::f32s(top_k * d)?,
            sh_g: DevBuf::f32s(c.shared_expert_ff)?,
            sh_u: DevBuf::f32s(c.shared_expert_ff)?,
            sh_act: DevBuf::f32s(c.shared_expert_ff)?,
            sh_out: DevBuf::f32s(d)?,
            sh_gate: DevBuf::f32s(1)?,
            logits: DevBuf::f32s(c.vocab_size)?,
        };

        let arena = DevBuf::f32s(arena_len)?;
        let snap_arena = DevBuf::f32s(arena_len)?;
        let inv_hc = 1.0f32 / (hc as f32);
        Ok(Self {
            gguf,
            cfg,
            ple_hasher,
            ple_table,
            ple_scale,
            max_ctx,
            _weights: weights,
            _small: small,
            embd,
            lm_head,
            output_hc,
            layers,
            rope_cos,
            rope_sin,
            rope_half: half,
            s,
            arena,
            snap_arena,
            history: Vec::new(),
            snap_history: None,
            inv_hc,
            upload_s,
            weight_bytes: total,
        })
    }

    pub fn config(&self) -> &Qwen4Config {
        &self.cfg
    }

    /// Seconds spent uploading weights, and the uploaded byte count.
    pub fn upload_stats(&self) -> (f64, usize) {
        (self.upload_s, self.weight_bytes)
    }

    pub fn seq_len(&self) -> usize {
        self.history.len()
    }

    /// Clears the sequence state (all recurrent state, caches and token history).
    pub fn reset(&mut self) -> Result<()> {
        ck(
            unsafe { sys::lref_memset0(self.arena.ptr, self.arena.bytes as u64) },
            "reset",
        )?;
        self.history.clear();
        Ok(())
    }

    /// Saves the current sequence state into the snapshot slot.
    pub fn snapshot(&mut self) -> Result<()> {
        ck(
            unsafe { sys::lref_d2d(self.snap_arena.ptr, self.arena.ptr, self.arena.bytes as u64) },
            "snapshot",
        )?;
        self.snap_history = Some(self.history.clone());
        Ok(())
    }

    /// Restores the state saved by the last `snapshot`.
    pub fn restore(&mut self) -> Result<()> {
        let h = self
            .snap_history
            .clone()
            .ok_or_else(|| CudaError::InvalidArgument("restore without snapshot".into()))?;
        ck(
            unsafe { sys::lref_d2d(self.arena.ptr, self.snap_arena.ptr, self.arena.bytes as u64) },
            "restore",
        )?;
        self.history = h;
        Ok(())
    }

    fn st(&self, off: usize) -> DPtr {
        self.arena.ptr + (off * 4) as u64
    }

    fn rope(&self, pos: usize) -> (DPtr, DPtr) {
        let o = (pos * self.rope_half * 4) as u64;
        (self.rope_cos.ptr + o, self.rope_sin.ptr + o)
    }

    /// `out[0..rows] = W[row0..row0 + rows] x`.
    fn mv(&self, t: &DT, row0: usize, rows: usize, x: DPtr, out: DPtr) -> Result<()> {
        ck(
            unsafe {
                sys::lref_matvec(
                    t.code,
                    t.ptr + (row0 * t.row_bytes) as u64,
                    t.row_bytes as u64,
                    rows as i32,
                    t.ne0 as i32,
                    x,
                    out,
                    1,
                    0,
                    0,
                    0,
                    0,
                )
            },
            "matvec",
        )
    }

    fn rmsnorm(&self, x: DPtr, w: DPtr, w_stride: usize, groups: usize, len: usize, out: DPtr) -> Result<()> {
        ck(
            unsafe {
                sys::lref_rmsnorm(
                    x,
                    w,
                    w_stride as i32,
                    groups as i32,
                    len as i32,
                    self.cfg.rms_norm_eps,
                    out,
                )
            },
            "rmsnorm",
        )
    }

    /// Runs one token at position `seq_len()` through the trunk. Returns the logits, or an empty
    /// vector when `want_logits` is false (the LM head is skipped, as in
    /// `CpuQwen4Model::forward_token_no_logits`).
    pub fn forward(&mut self, token: u32, want_logits: bool) -> Result<Vec<f32>> {
        let pos = self.history.len();
        if pos >= self.max_ctx {
            return Err(CudaError::OutOfBounds(format!(
                "gpu reference position {pos} >= max_ctx {}",
                self.max_ctx
            )));
        }
        if token as usize >= self.cfg.vocab_size {
            return Err(CudaError::InvalidArgument(format!("token {token} out of range")));
        }
        self.history.push(token);
        let c = &self.cfg;
        let d = c.hidden_size;
        let hc = c.hc_count;
        let s = &self.s;

        // Embedding (no sqrt(d) scale), replicated across the hc streams.
        ck(
            unsafe {
                sys::lref_dequant(
                    self.embd.code,
                    self.embd.ptr + (token as usize * self.embd.row_bytes) as u64,
                    d as i64,
                    s.emb.ptr,
                )
            },
            "embed",
        )?;
        ck(
            unsafe { sys::lref_replicate(s.emb.ptr, d as i32, hc as i32, s.res_hc.ptr) },
            "replicate",
        )?;

        // PLE rows: hash on the host, upload the raw rows, dequantize on the GPU.
        if let (Some(h), Some(t)) = (&self.ple_hasher, &self.ple_table) {
            let rows = h
                .hash_rows(&self.history, pos)
                .map_err(|e| CudaError::InvalidArgument(format!("ple hash: {e}")))?;
            let rb = t.ggml_type.row_byte_size(t.dims[0])?;
            let table = self.gguf.tensor_data(t);
            let mut raw = Vec::with_capacity(rows.len() * rb);
            for &r in &rows {
                if r >= t.dims[1] {
                    return Err(CudaError::OutOfBounds(format!("PLE row {r}")));
                }
                let o = r as usize * rb;
                raw.extend_from_slice(&table[o..o + rb]);
            }
            s.ple_raw.upload(0, &raw)?;
            let n = c.ple_dim();
            ck(
                unsafe {
                    sys::lref_dequant(type_code(t.ggml_type)?, s.ple_raw.ptr, n as i64, s.ple_emb.ptr)
                },
                "ple dequant",
            )?;
            if let Some(sc) = self.ple_scale {
                ck(unsafe { sys::lref_scale(s.ple_emb.ptr, n as i32, sc) }, "ple scale")?;
            }
        }

        for lw in &self.layers {
            if let Some(pw) = &lw.ple {
                self.ple_fusion(pw)?;
            }
            self.hc_pre_mix(&lw.hc_attn, true)?;
            match &lw.attn {
                AttnW::Gdn(g) => self.gdn(g)?,
                AttnW::Qsa(q) => self.qsa(q, pos)?,
            }
            ck(
                unsafe {
                    sys::lref_hc_post(s.res_hc.ptr, s.block_out.ptr, s.inject.ptr, hc as i32, d as i32)
                },
                "hc_post",
            )?;
            self.hc_pre_mix(&lw.hc_ffn, true)?;
            self.moe(&lw.moe)?;
            ck(
                unsafe {
                    sys::lref_hc_post(s.res_hc.ptr, s.block_out.ptr, s.inject.ptr, hc as i32, d as i32)
                },
                "hc_post",
            )?;
        }

        self.hc_pre_mix(&self.output_hc, false)?;
        if !want_logits {
            ck(unsafe { sys::lref_sync() }, "sync")?;
            return Ok(Vec::new());
        }
        self.mv(&self.lm_head, 0, c.vocab_size, s.cur.ptr, s.logits.ptr)?;
        download_f32(s.logits.ptr, c.vocab_size)
    }

    fn ple_fusion(&self, pw: &PleW) -> Result<()> {
        let c = &self.cfg;
        let d = c.hidden_size;
        let hc = c.hc_count;
        let hc_dim = c.hc_dim();
        let s = &self.s;
        self.mv(&pw.key, 0, hc_dim, s.ple_emb.ptr, s.key_raw.ptr)?;
        self.mv(&pw.value, 0, d, s.ple_emb.ptr, s.value.ptr)?;
        self.rmsnorm(s.key_raw.ptr, pw.norm_key, d, hc, d, s.key.ptr)?;
        self.rmsnorm(s.res_hc.ptr, pw.norm_query, d, hc, d, s.query.ptr)?;
        let inv_sqrt_d = 1.0f32 / (d as f32).sqrt();
        ck(
            unsafe {
                sys::lref_ple_gate(
                    s.key.ptr,
                    s.query.ptr,
                    s.value.ptr,
                    hc as i32,
                    d as i32,
                    inv_sqrt_d,
                    PLE_GATE_EPS,
                    s.gated.ptr,
                )
            },
            "ple_gate",
        )?;
        self.rmsnorm(s.gated.ptr, pw.norm_conv, d, hc, d, s.normed.ptr)?;
        ck(
            unsafe {
                sys::lref_ple_conv(
                    s.res_hc.ptr,
                    s.gated.ptr,
                    s.normed.ptr,
                    pw.conv,
                    self.st(pw.state_off),
                    hc_dim as i32,
                    c.ple_conv_kernel as i32,
                    c.ple_conv_dilation() as i32,
                    c.ple_conv_history() as i32,
                )
            },
            "ple_conv",
        )
    }

    /// HC pre-mix: `cur` (and `inject` when `want_inject`) from `res_hc`.
    fn hc_pre_mix(&self, hw: &HcW, want_inject: bool) -> Result<()> {
        let c = &self.cfg;
        let d = c.hidden_size;
        let hc = c.hc_count;
        let hc_dim = c.hc_dim();
        let lr = c.hc_low_rank;
        let s = &self.s;
        self.rmsnorm(s.res_hc.ptr, hw.norm, d, hc, d, s.xn.ptr)?;
        let inj_src = s.lo_inj.ptr + (lr * 4) as u64;
        match &hw.down {
            HcDown::Merged(w) => self.mv(w, 0, lr + hc, s.xn.ptr, s.lo_inj.ptr)?,
            HcDown::Split { down, inject } => {
                self.mv(down, 0, lr, s.xn.ptr, s.lo_inj.ptr)?;
                if want_inject {
                    let w = inject.as_ref().ok_or_else(|| {
                        CudaError::InvalidArgument("missing hc inject weight".into())
                    })?;
                    self.mv(w, 0, hc, s.xn.ptr, inj_src)?;
                }
            }
        }
        let (n_inj, inj_out) = if want_inject {
            (hc as i32, s.inject.ptr)
        } else {
            (0, 0)
        };
        ck(
            unsafe {
                sys::lref_hc_lo(s.lo_inj.ptr, lr as i32, inj_src, n_inj, self.inv_hc, s.lo.ptr, inj_out)
            },
            "hc_lo",
        )?;
        self.mv(&hw.up, 0, hc_dim, s.lo.ptr, s.gate_hc.ptr)?;
        ck(
            unsafe {
                sys::lref_hc_collapse(s.xn.ptr, s.gate_hc.ptr, hc as i32, d as i32, self.inv_hc, s.cur.ptr)
            },
            "hc_collapse",
        )
    }

    fn gdn(&self, g: &GdnW) -> Result<()> {
        let c = &self.cfg;
        let d = c.hidden_size;
        let hd = c.ssm_state_size;
        let h_k = c.ssm_group_count;
        let h_v = c.ssm_time_step_rank;
        let key_dim = c.ssm_key_dim();
        let vdim = c.ssm_value_dim();
        let cc = c.ssm_conv_channels();
        let s = &self.s;
        let z = s.qkvz.ptr + (cc * 4) as u64;
        match &g.qkvz {
            Qkvz::Merged(w) => self.mv(w, 0, cc + vdim, s.cur.ptr, s.qkvz.ptr)?,
            Qkvz::Split { qkv, gate } => {
                self.mv(qkv, 0, cc, s.cur.ptr, s.qkvz.ptr)?;
                self.mv(gate, 0, vdim, s.cur.ptr, z)?;
            }
        }
        let alpha = s.ba.ptr + (h_v * 4) as u64;
        match &g.ba {
            BetaAlpha::Merged(w) => self.mv(w, 0, 2 * h_v, s.cur.ptr, s.ba.ptr)?,
            BetaAlpha::Split { beta, alpha: a } => {
                self.mv(beta, 0, h_v, s.cur.ptr, s.ba.ptr)?;
                self.mv(a, 0, h_v, s.cur.ptr, alpha)?;
            }
        }
        ck(
            unsafe {
                sys::lref_gdn_gates(s.ba.ptr, alpha, g.dt_bias, g.ssm_a, h_v as i32, s.beta.ptr, s.g.ptr)
            },
            "gdn_gates",
        )?;
        ck(
            unsafe {
                sys::lref_gdn_conv(
                    s.qkvz.ptr,
                    g.conv,
                    self.st(g.conv_state_off),
                    cc as i32,
                    c.ssm_conv_kernel as i32,
                    c.ssm_conv_history() as i32,
                    s.conv_out.ptr,
                )
            },
            "gdn_conv",
        )?;
        // Q and K heads are contiguous at the front of conv_out: L2-normalize all 2 * h_k.
        ck(
            unsafe { sys::lref_l2norm(s.conv_out.ptr, (2 * h_k) as i32, hd as i32, c.rms_norm_eps) },
            "l2norm",
        )?;
        let scale = 1.0f32 / (hd as f32).sqrt();
        ck(
            unsafe {
                sys::lref_gdn_recur(
                    s.conv_out.ptr,
                    s.conv_out.ptr + (key_dim * 4) as u64,
                    s.conv_out.ptr + (2 * key_dim * 4) as u64,
                    s.g.ptr,
                    s.beta.ptr,
                    self.st(g.ssm_state_off),
                    h_v as i32,
                    h_k as i32,
                    hd as i32,
                    scale,
                    s.gdn_out.ptr,
                )
            },
            "gdn_recur",
        )?;
        self.rmsnorm(s.gdn_out.ptr, g.ssm_norm, 0, h_v, hd, s.gdn_normed.ptr)?;
        ck(
            unsafe { sys::lref_mul_sigmoid(s.gdn_normed.ptr, z, vdim as i32, s.gdn_gated.ptr) },
            "gdn_gate",
        )?;
        self.mv(&g.out, 0, d, s.gdn_gated.ptr, s.block_out.ptr)
    }

    fn qsa(&self, q: &QsaW, pos: usize) -> Result<()> {
        let c = &self.cfg;
        let d = c.hidden_size;
        let nh = c.n_heads;
        let nkv = c.n_kv_heads;
        let hd = c.head_dim;
        let vd = c.value_dim;
        let half = self.rope_half;
        let s = &self.s;
        let kc = self.st(q.k_off);
        let vc = self.st(q.v_off);
        let kslot = kc + (pos * nkv * hd * 4) as u64;
        let vslot = vc + (pos * nkv * vd * 4) as u64;
        let (cos_p, sin_p) = self.rope(pos);

        self.mv(&q.q, 0, nh * 2 * hd, s.cur.ptr, s.qfull.ptr)?;
        ck(
            unsafe { sys::lref_qsa_split(s.qfull.ptr, nh as i32, hd as i32, s.q.ptr, s.qgate.ptr) },
            "qsa_split",
        )?;
        self.mv(&q.k, 0, nkv * hd, s.cur.ptr, kslot)?;
        self.mv(&q.v, 0, nkv * vd, s.cur.ptr, vslot)?;
        self.rmsnorm(s.q.ptr, q.q_norm, 0, nh, hd, s.q.ptr)?;
        ck(
            unsafe { sys::lref_rope(s.q.ptr, nh as i32, hd as i32, half as i32, cos_p, sin_p) },
            "rope q",
        )?;
        self.rmsnorm(kslot, q.k_norm, 0, nkv, hd, kslot)?;
        ck(
            unsafe { sys::lref_rope(kslot, nkv as i32, hd as i32, half as i32, cos_p, sin_p) },
            "rope k",
        )?;

        let l_causal = pos + 1;
        let kpool = q.kpool;
        let mut sel: Option<usize> = None; // Some(len) when sparse indices were uploaded
        if let Some(ix) = &q.indexer {
            let ihd = c.indexer_head_dim;
            let kraw = self.st(ix.kraw_off);
            let pool = self.st(ix.kpool_off);
            self.mv(&ix.k, 0, ihd, s.cur.ptr, kraw + (pos * ihd * 4) as u64)?;
            if kpool > 0 && l_causal.is_multiple_of(kpool) {
                let b = l_causal / kpool - 1;
                let start = b * kpool;
                let inv = 1.0f32 / (kpool as f32);
                ck(
                    unsafe {
                        sys::lref_pool_mean(
                            kraw + (start * ihd * 4) as u64,
                            kpool as i32,
                            ihd as i32,
                            inv,
                            s.pool_mean.ptr,
                        )
                    },
                    "pool_mean",
                )?;
                let slot = pool + (b * ihd * 4) as u64;
                self.rmsnorm(s.pool_mean.ptr, ix.k_norm, 0, 1, ihd, slot)?;
                let (bc, bs) = self.rope(start);
                ck(
                    unsafe { sys::lref_rope(slot, 1, ihd as i32, half as i32, bc, bs) },
                    "rope pool",
                )?;
            }
            if let Some(n_complete) = l_causal.checked_div(kpool) {
                let n_top_pool = c.indexer_top_k / kpool;
                let dense = l_causal < c.indexer_top_k + kpool || n_complete <= n_top_pool;
                if !dense {
                    let inh = c.indexer_n_heads;
                    self.mv(&ix.q, 0, inh * ihd, s.cur.ptr, s.q_idx.ptr)?;
                    self.rmsnorm(s.q_idx.ptr, ix.q_norm, 0, inh, ihd, s.q_idx.ptr)?;
                    ck(
                        unsafe {
                            sys::lref_rope(s.q_idx.ptr, inh as i32, ihd as i32, half as i32, cos_p, sin_p)
                        },
                        "rope q_idx",
                    )?;
                    let idx_scale = 1.0f32 / (ihd as f32).sqrt();
                    ck(
                        unsafe {
                            sys::lref_index_scores(
                                s.q_idx.ptr,
                                inh as i32,
                                ihd as i32,
                                pool,
                                n_complete as i32,
                                idx_scale,
                                s.block_scores.ptr,
                            )
                        },
                        "index_scores",
                    )?;
                    let scores = download_f32(s.block_scores.ptr, n_complete)?;
                    let mut ranked: Vec<(usize, f32)> = scores.into_iter().enumerate().collect();
                    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    let mut top: Vec<usize> = ranked[..n_top_pool].iter().map(|&(b, _)| b).collect();
                    top.sort_unstable();
                    let tail_start = n_complete * kpool;
                    let mut idx: Vec<i32> = Vec::with_capacity(n_top_pool * kpool + l_causal - tail_start);
                    for b in top {
                        for m in 0..kpool {
                            idx.push((b * kpool + m) as i32);
                        }
                    }
                    for t in tail_start..l_causal {
                        idx.push(t as i32);
                    }
                    let bytes: Vec<u8> = idx.iter().flat_map(|v| v.to_le_bytes()).collect();
                    s.sel_idx.upload(0, &bytes)?;
                    sel = Some(idx.len());
                }
            }
        }

        let (l_sel, idx_ptr) = match sel {
            Some(n) => (n, s.sel_idx.ptr),
            None => (l_causal, 0),
        };
        let kq_scale = 1.0f32 / (hd as f32).sqrt();
        ck(
            unsafe {
                sys::lref_attn_scores(
                    s.q.ptr,
                    kc,
                    idx_ptr,
                    l_sel as i32,
                    nh as i32,
                    nkv as i32,
                    hd as i32,
                    kq_scale,
                    s.scores.ptr,
                )
            },
            "attn_scores",
        )?;
        ck(
            unsafe { sys::lref_softmax_rows(s.scores.ptr, nh as i32, l_sel as i32) },
            "softmax",
        )?;
        ck(
            unsafe {
                sys::lref_attn_out(
                    s.scores.ptr,
                    vc,
                    idx_ptr,
                    l_sel as i32,
                    nh as i32,
                    nkv as i32,
                    vd as i32,
                    s.qgate.ptr,
                    s.attn_gated.ptr,
                )
            },
            "attn_out",
        )?;
        self.mv(&q.o, 0, d, s.attn_gated.ptr, s.block_out.ptr)
    }

    fn moe(&self, m: &MoeW) -> Result<()> {
        let c = &self.cfg;
        let d = c.hidden_size;
        let n_exp = c.n_experts;
        let top_k = c.n_experts_used;
        let ff = c.expert_ff;
        let sh = c.shared_expert_ff;
        let s = &self.s;
        self.mv(&m.router, 0, n_exp, s.cur.ptr, s.router.ptr)?;
        ck(unsafe { sys::lref_softmax_rows(s.router.ptr, 1, n_exp as i32) }, "router softmax")?;
        ck(
            unsafe {
                sys::lref_moe_topk(s.router.ptr, n_exp as i32, top_k as i32, MOE_RENORM_EPS, s.ids.ptr, s.wts.ptr)
            },
            "moe_topk",
        )?;
        let batched = |t: &DT, base: DPtr, stride: usize, rows: usize, x: DPtr, xs: usize, out: DPtr, os: usize| {
            ck(
                unsafe {
                    sys::lref_matvec(
                        t.code,
                        base,
                        t.row_bytes as u64,
                        rows as i32,
                        t.ne0 as i32,
                        x,
                        out,
                        top_k as i32,
                        s.ids.ptr,
                        stride as u64,
                        xs as i32,
                        os as i32,
                    )
                },
                "expert matvec",
            )
        };
        match &m.gate_up {
            GateUp::Fused(gu) => {
                let stride = gu.row_bytes * 2 * ff;
                batched(gu, gu.ptr, stride, ff, s.cur.ptr, 0, s.ex_gate.ptr, ff)?;
                batched(gu, gu.ptr + (gu.row_bytes * ff) as u64, stride, ff, s.cur.ptr, 0, s.ex_up.ptr, ff)?;
            }
            GateUp::Split { gate, up } => {
                batched(gate, gate.ptr, gate.row_bytes * ff, ff, s.cur.ptr, 0, s.ex_gate.ptr, ff)?;
                batched(up, up.ptr, up.row_bytes * ff, ff, s.cur.ptr, 0, s.ex_up.ptr, ff)?;
            }
        }
        ck(
            unsafe { sys::lref_swiglu(s.ex_gate.ptr, s.ex_up.ptr, (top_k * ff) as i32, s.ex_act.ptr) },
            "swiglu",
        )?;
        batched(&m.down, m.down.ptr, m.down.row_bytes * d, d, s.ex_act.ptr, ff, s.ex_down.ptr, d)?;

        self.mv(&m.sh_gate, 0, sh, s.cur.ptr, s.sh_g.ptr)?;
        self.mv(&m.sh_up, 0, sh, s.cur.ptr, s.sh_u.ptr)?;
        ck(
            unsafe { sys::lref_swiglu(s.sh_g.ptr, s.sh_u.ptr, sh as i32, s.sh_act.ptr) },
            "swiglu",
        )?;
        self.mv(&m.sh_down, 0, d, s.sh_act.ptr, s.sh_out.ptr)?;
        ck(
            unsafe { sys::lref_dot_sigmoid(m.sh_gate_inp, s.cur.ptr, d as i32, s.sh_gate.ptr) },
            "shexp gate",
        )?;
        ck(
            unsafe {
                sys::lref_moe_combine(
                    s.ex_down.ptr,
                    s.wts.ptr,
                    top_k as i32,
                    d as i32,
                    s.sh_out.ptr,
                    s.sh_gate.ptr,
                    s.block_out.ptr,
                )
            },
            "moe_combine",
        )
    }
}
