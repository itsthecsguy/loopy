//! DSpark speculative decoding for Inkling 2 on CUDA. Not yet run on a GPU.
//!
//! The drafter (`dspark-Inkling-2-Mini-Q8_0.gguf`) is a three-layer block model that reads four
//! hidden states of the target per committed token. One speculative step:
//! 1. Draft: block `[anchor, mask * k]` through the three layers, the shortlist base logits of
//!    all drafted slots in one pass, then per slot the RNN Markov head (joint projection,
//!    Markov column, argmax). Everything reads positions and tokens from `DsStep` on the
//!    device, so the step is graph capturable.
//! 2. Gate: `DSparkPolicy::gate` keeps the drafts whose running confidence product stays above
//!    the floor.
//! 3. Verify: `CudaInkling2Engine::forward_verify_with_replay` on `[anchor, kept drafts]`.
//! 4. Inject: the taps of the kept window positions become drafter context K/V, straight from
//!    the engine buffers. Rejected positions are never injected, so the drafter needs no
//!    rollback. Then `commit_verify_replay`.
//!
//! The prompt runs through the exact window path in chunks of 16 so every prompt position has
//! its taps. That is slower than the fast chunked prefill for long prompts.
//!
//! Greedy output equals plain greedy decode token for token: the target decides every token.
//!
//! Memory: context K/V in f32, `3 * 2 * kv_dim * 4` bytes per position (24 KiB for Inkling 2
//! Mini), sized by `LOOPY_DSPARK_CTX` (default: the engine context, at most 32768).

use std::sync::Arc;
use std::time::Instant;

use loopy_core::{
    DSparkConfig, DSparkPolicy, DSparkPolicyConfig, SuffixDrafter, SuffixDrafterConfig,
    DSPARK_DEFAULT_FIRST_GATE,
};
use loopy_cuda::inkling2::{
    self as k2, Ink2Mat, INK2_FMT_BF16, INK2_FMT_F32, INK2_FMT_NVFP4, INK2_FMT_Q8_0,
};
use loopy_cuda::inkling2_dspark::{
    self as kd, DsArgmaxArgs, DsAttnArgs, DsBaseArgs, DsEmbedArgs, DsGemvArgs, DsJointArgs,
    DsMarkovArgs, DsMat, DsMixArgs, DsNormArgs, DsSeg, DsStep, DsStoreArgs, DS_FMT_BF16,
    DS_FMT_F32, DS_FMT_NVFP4, DS_FMT_Q8_0, DS_F_RNN_ROWS, DS_MARKOV_RPC, DS_MAX_FEATS,
    DS_MAX_HEAD_DIM, DS_MAX_LAYERS, DS_MAX_RANK, DS_MAX_TOK,
};
use loopy_cuda::{CudaBuffer, CudaDevice, CudaEvent, CudaGraphExec, CudaStream, GraphCapture};
use loopy_gguf::{GgmlType, GgufFile};

use crate::cuda::gemma4::SamplingMode;
use crate::cuda::inkling2::CudaInkling2Engine;
use crate::error::{EngineError, Result};
use crate::speculative::{GenerateConfig, GenerationOutput, SpecMode, SpecStats, StopReason};

/// Extra shortlist rows for prompt and history tokens past the frequency ordered base rows.
const DEFAULT_EXTRA_ROWS: usize = 4096;
const DEFAULT_DSPARK_CTX: usize = 32768;

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
}

fn env_flag(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(v) if !v.trim().is_empty() => v.trim() != "0",
        _ => default,
    }
}

fn env_f32(name: &str) -> Option<f32> {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
}

fn tensor_err(name: &str, reason: impl Into<String>) -> EngineError {
    EngineError::TensorError {
        name: name.to_string(),
        reason: reason.into(),
    }
}

/// Options of `CudaDSparkDrafter::load`.
#[derive(Clone, Debug)]
pub struct DSparkCudaOptions {
    /// Frequency ordered base rows of the draft head (`0` = the whole vocabulary).
    pub shortlist: usize,
    /// Extra rows for prompt and history tokens with ids past the base.
    pub extra_rows: usize,
    /// Context positions the drafter caches.
    pub max_context: usize,
    /// Keep the final draft columns of every slot for tests (`read_cols`).
    pub debug_cols: bool,
    /// CUDA graphs for the draft pass, one per draft length.
    pub use_graph: bool,
    /// Repack DSpark linear weights and its copy of `target_out` to NVFP4 (`LOOPY_DSPARK_NVFP4`).
    pub nvfp4: bool,
}

impl DSparkCudaOptions {
    pub fn for_engine(engine: &CudaInkling2Engine, shortlist: usize) -> Self {
        Self {
            shortlist: env_usize("LOOPY_DSPARK_SHORTLIST").unwrap_or(shortlist),
            extra_rows: DEFAULT_EXTRA_ROWS,
            max_context: env_usize("LOOPY_DSPARK_CTX")
                .unwrap_or_else(|| engine.max_context().min(DEFAULT_DSPARK_CTX)),
            debug_cols: false,
            use_graph: std::env::var("LOOPY_DSPARK_GRAPH").map_or(true, |v| v.trim() != "0"),
            nvfp4: env_flag("LOOPY_DSPARK_NVFP4", true),
        }
    }
}

struct DLayer {
    attn_norm: u64,
    wq: DsMat,
    wk: DsMat,
    wv: DsMat,
    wo: DsMat,
    q_norm: u64,
    k_norm: u64,
    ctx_mix: u64,
    ctx_norm: u64,
    wk_ctx: DsMat,
    wv_ctx: DsMat,
    k_ctx_norm: u64,
    ffn_norm: u64,
    gate: DsMat,
    up: DsMat,
    down: DsMat,
    window: u32,
}

struct Uploader<'a> {
    device: &'a CudaDevice,
    gguf: &'a GgufFile,
    owned: Vec<Arc<CudaBuffer>>,
    bytes: u64,
}

impl Uploader<'_> {
    fn alloc(&mut self, bytes: usize, label: &str) -> Result<Arc<CudaBuffer>> {
        let buf = self.device.alloc_uninit(bytes.max(16) + 64, Some(label))?;
        self.bytes += buf.len() as u64;
        self.owned.push(Arc::clone(&buf));
        Ok(buf)
    }

    fn upload_bytes(&mut self, data: &[u8], label: &str) -> Result<u64> {
        let buf = self.alloc(data.len(), label)?;
        self.device.ensure_staging_upload(&buf, data)?;
        Ok(buf.dev_ptr())
    }

    fn upload_f32(&mut self, data: &[f32], label: &str) -> Result<u64> {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
        };
        self.upload_bytes(bytes, label)
    }

    fn vec(&mut self, name: &str, n: usize) -> Result<u64> {
        let info = self.gguf.require_tensor(name)?;
        if info.n_elements() != n {
            return Err(tensor_err(
                name,
                format!("expected {n} elements, found {:?}", info.dims),
            ));
        }
        let data = self.gguf.dequantize_tensor(name)?;
        self.upload_f32(&data, name)
    }

    /// Matrix `[cols, rows]`. Q8_0 is repacked (to NVFP4 when `as_nvfp4 && cols % 64 == 0`),
    /// BF16 stays BF16, other float types become F32.
    fn mat_with_nvfp4(
        &mut self,
        name: &str,
        cols: usize,
        rows: usize,
        as_nvfp4: bool,
    ) -> Result<DsMat> {
        let info = self.gguf.require_tensor(name)?;
        if info.dims[0] as usize != cols || info.n_elements() != cols * rows {
            return Err(tensor_err(
                name,
                format!("expected [{cols}, {rows}], found {:?}", info.dims),
            ));
        }
        if !cols.is_multiple_of(8) {
            return Err(tensor_err(
                name,
                format!("row length {cols} is not a multiple of 8"),
            ));
        }
        let raw = self.gguf.tensor_data(info);
        let mut m = DsMat {
            n_rows: rows as u32,
            n_cols: cols as u32,
            ..DsMat::default()
        };
        match info.ggml_type {
            GgmlType::Q8_0 => {
                if !cols.is_multiple_of(32) {
                    return Err(tensor_err(
                        name,
                        format!("Q8_0 row length {cols} is not a multiple of 32"),
                    ));
                }
                let n_blocks = cols * rows / 32;
                if raw.len() != n_blocks * 34 {
                    return Err(tensor_err(name, "Q8_0 data size mismatch"));
                }
                let tmp = self
                    .device
                    .alloc_uninit(raw.len() + 64, Some("dspark.repack"))?;
                self.device.ensure_staging_upload(&tmp, raw)?;
                let stream = self.device.default_stream();
                if as_nvfp4 && cols.is_multiple_of(64) {
                    let n_pairs = n_blocks / 2;
                    let qs = self.alloc(n_pairs * 32, name)?;
                    let scales = self.alloc(n_pairs * 4, name)?;
                    k2::q8_to_nvfp4(
                        stream,
                        tmp.dev_ptr(),
                        qs.dev_ptr(),
                        scales.dev_ptr(),
                        n_blocks as u64,
                    )?;
                    stream.synchronize()?;
                    m.fmt = DS_FMT_NVFP4;
                    m.qs = qs.dev_ptr();
                    m.scales = scales.dev_ptr();
                } else {
                    let qs = self.alloc(n_blocks * 32, name)?;
                    let scales = self.alloc(n_blocks * 2, name)?;
                    k2::repack_q8_0(
                        stream,
                        tmp.dev_ptr(),
                        qs.dev_ptr(),
                        scales.dev_ptr(),
                        n_blocks as u64,
                    )?;
                    stream.synchronize()?;
                    m.fmt = DS_FMT_Q8_0;
                    m.qs = qs.dev_ptr();
                    m.scales = scales.dev_ptr();
                }
            }
            GgmlType::BF16 => {
                if raw.len() != cols * rows * 2 {
                    return Err(tensor_err(name, "BF16 data size mismatch"));
                }
                m.fmt = DS_FMT_BF16;
                m.qs = self.upload_bytes(raw, name)?;
            }
            GgmlType::F32 | GgmlType::F16 => {
                let data = self.gguf.dequantize_tensor(name)?;
                m.fmt = DS_FMT_F32;
                m.qs = self.upload_f32(&data, name)?;
            }
            other => {
                return Err(tensor_err(
                    name,
                    format!("weight type {other:?} is not supported by the DSpark CUDA drafter"),
                ));
            }
        }
        Ok(m)
    }

    fn mat(&mut self, name: &str, cols: usize, rows: usize) -> Result<DsMat> {
        self.mat_with_nvfp4(name, cols, rows, false)
    }

    fn convert_to_nvfp4(&mut self, src: DsMat, label: &str) -> Result<DsMat> {
        if src.fmt == DS_FMT_NVFP4 || !(src.n_cols as usize).is_multiple_of(64) {
            return Ok(src);
        }
        let n_blocks = (src.n_rows as usize) * (src.n_cols as usize) / 64;
        let qs = self.alloc(n_blocks * 32, label)?;
        let scales = self.alloc(n_blocks * 4, label)?;
        let stream = self.device.default_stream();
        kd::mat_to_nvfp4(stream, &src, qs.dev_ptr(), scales.dev_ptr())?;
        stream.synchronize()?;
        Ok(DsMat {
            qs: qs.dev_ptr(),
            scales: scales.dev_ptr(),
            fmt: DS_FMT_NVFP4,
            n_rows: src.n_rows,
            n_cols: src.n_cols,
            pad: 0,
        })
    }

    fn upload_markov_w2(
        &mut self,
        name: &str,
        cols: usize,
        rows: usize,
        fmt_pref: Option<&str>,
    ) -> Result<DsMat> {
        let info = self.gguf.require_tensor(name)?;
        if info.dims[0] as usize != cols || info.n_elements() != cols * rows {
            return Err(tensor_err(
                name,
                format!("expected [{cols}, {rows}], found {:?}", info.dims),
            ));
        }
        let target_fmt = match fmt_pref {
            Some("nvfp4") if cols.is_multiple_of(64) => DS_FMT_NVFP4,
            Some("q8") | Some("q8_0") if cols.is_multiple_of(32) => DS_FMT_Q8_0,
            _ => return self.mat(name, cols, rows),
        };
        let raw = self.gguf.tensor_data(info);
        let tmp_src = match info.ggml_type {
            GgmlType::BF16 => {
                if raw.len() != cols * rows * 2 {
                    return Err(tensor_err(name, "BF16 data size mismatch"));
                }
                let tmp = self.device.alloc_uninit(raw.len().max(16) + 64, Some(name))?;
                self.device.ensure_staging_upload(&tmp, raw)?;
                (
                    tmp,
                    DsMat {
                        qs: 0,
                        scales: 0,
                        fmt: DS_FMT_BF16,
                        n_rows: rows as u32,
                        n_cols: cols as u32,
                        pad: 0,
                    },
                )
            }
            _ => return self.mat_with_nvfp4(name, cols, rows, target_fmt == DS_FMT_NVFP4),
        };
        let mut src = tmp_src.1;
        src.qs = tmp_src.0.dev_ptr();
        let stream = self.device.default_stream();
        if target_fmt == DS_FMT_NVFP4 {
            let n_blocks = cols * rows / 64;
            let qs = self.alloc(n_blocks * 32, name)?;
            let scales = self.alloc(n_blocks * 4, name)?;
            kd::mat_to_nvfp4(stream, &src, qs.dev_ptr(), scales.dev_ptr())?;
            stream.synchronize()?;
            Ok(DsMat {
                qs: qs.dev_ptr(),
                scales: scales.dev_ptr(),
                fmt: DS_FMT_NVFP4,
                n_rows: rows as u32,
                n_cols: cols as u32,
                pad: 0,
            })
        } else {
            let n_blocks = cols * rows / 32;
            let qs = self.alloc(n_blocks * 32, name)?;
            let scales = self.alloc(n_blocks * 2, name)?;
            kd::mat_to_q8_0(stream, &src, qs.dev_ptr(), scales.dev_ptr())?;
            stream.synchronize()?;
            Ok(DsMat {
                qs: qs.dev_ptr(),
                scales: scales.dev_ptr(),
                fmt: DS_FMT_Q8_0,
                n_rows: rows as u32,
                n_cols: cols as u32,
                pad: 0,
            })
        }
    }
}

fn target_mat(m: &Ink2Mat, name: &str) -> Result<DsMat> {
    let fmt = match m.fmt {
        INK2_FMT_Q8_0 => DS_FMT_Q8_0,
        INK2_FMT_NVFP4 => DS_FMT_NVFP4,
        INK2_FMT_BF16 => DS_FMT_BF16,
        INK2_FMT_F32 => DS_FMT_F32,
        _ => {
            return Err(tensor_err(
                name,
                "the DSpark drafter reads the target's token_embd and output as Q8_0, NVFP4, BF16 or F32",
            ))
        }
    };
    if m.row_scale != 0 {
        return Err(tensor_err(
            name,
            "a row scale on the target's embedding or LM head is not supported by DSpark",
        ));
    }
    Ok(DsMat {
        qs: m.qs,
        scales: m.scales,
        fmt,
        n_rows: m.n_rows,
        n_cols: m.n_cols,
        pad: 0,
    })
}

/// Activation buffers, each sized for `DS_MAX_TOK` rows.
#[derive(Clone, Copy, Default)]
struct DBufs {
    step: u64,
    x: u64,
    nn: u64,
    ffn_inp: u64,
    q: u64,
    k: u64,
    v: u64,
    attn: u64,
    o: u64,
    act: u64,
    y: u64,
    h: u64,
    scores: u64,
    mix_out: [u64; DS_MAX_LAYERS + 1],
    kraw: [u64; DS_MAX_LAYERS],
    vraw: [u64; DS_MAX_LAYERS],
    f_rnn: u64,
    base: u64,
    jout: u64,
    state: u64,
    part_val: u64,
    part_idx: u64,
    part_sum: u64,
    ids: u64,
    cols: u64,
}

/// DSpark drafter on the device. Borrows the target's embedding and LM head from the engine.
pub struct CudaDSparkDrafter {
    cfg: DSparkConfig,
    device: CudaDevice,
    tok_norm: u64,
    out_norm: u64,
    mask: u64,
    markov_ctx_mix: u64,
    markov_ctx_norm: u64,
    w1: DsMat,
    w2: DsMat,
    b2: u64,
    joint: DsMat,
    joint_b: u64,
    layers: Vec<DLayer>,
    target_embd: DsMat,
    target_out: DsMat,
    ctx_k: Vec<u64>,
    ctx_v: Vec<u64>,
    bufs: DBufs,
    step_buf: Arc<CudaBuffer>,
    cap: usize,
    scratch_keys: usize,
    n_base: usize,
    extra_cap: usize,
    extras: Vec<u32>,
    extra_seen: Vec<u64>,
    ids_buf: Arc<CudaBuffer>,
    ids_dirty: bool,
    n_ctx: usize,
    graphs: Vec<Option<CudaGraphExec>>,
    use_graph: bool,
    debug_cols: bool,
    attn_splits: u32,
    inject_stream: CudaStream,
    taps_ready_ev: CudaEvent,
    taps_consumed_ev: CudaEvent,
    inject_done_ev: CudaEvent,
    taps_pending: bool,
    inject_pending: bool,
    vram_bytes: u64,
    _owned: Vec<Arc<CudaBuffer>>,
}

impl CudaDSparkDrafter {
    pub fn load(
        engine: &CudaInkling2Engine,
        gguf: Arc<GgufFile>,
        opts: &DSparkCudaOptions,
    ) -> Result<Self> {
        let cfg = DSparkConfig::from_gguf(&gguf)?;
        let tcfg = engine.model_config().clone();
        cfg.check_target(&tcfg)?;
        let d = cfg.hidden_size;
        let hd = cfg.head_dim;
        let nf = cfg.n_feats();
        let r = cfg.markov_rank;
        let v = cfg.vocab_size;
        let bad = |m: String| Err(EngineError::Unsupported(m));
        if cfg.n_layers > DS_MAX_LAYERS || nf > DS_MAX_FEATS || hd > DS_MAX_HEAD_DIM || hd % 32 != 0
        {
            return bad(format!(
                "DSpark CUDA drafter supports up to {DS_MAX_LAYERS} layers, {DS_MAX_FEATS} taps and head dims that are multiples of 32 up to {DS_MAX_HEAD_DIM}"
            ));
        }
        if r > DS_MAX_RANK || r % 8 != 0 || d % 8 != 0 {
            return bad(format!("DSpark CUDA drafter needs a Markov rank up to {DS_MAX_RANK} and widths divisible by 8"));
        }
        if cfg.joint_dim() * 4 > 48 * 1024 {
            return bad("DSpark joint input does not fit in shared memory".into());
        }
        let device = engine.weights().device().clone();
        let tw = engine.weights();
        let target_embd = target_mat(&tw.token_embd, "token_embd.weight")?;
        let mut up = Uploader {
            device: &device,
            gguf: &gguf,
            owned: Vec::new(),
            bytes: 0,
        };
        let pack_nvfp4 = opts.nvfp4;
        let target_out_orig = target_mat(&tw.output, "output.weight")?;
        if (target_out_orig.n_rows as usize) < v || target_out_orig.n_cols as usize != d {
            return Err(tensor_err(
                "output.weight",
                "target LM head does not cover the drafter vocabulary",
            ));
        }
        let target_out = if pack_nvfp4
            && d % 64 == 0
            && (target_out_orig.fmt == DS_FMT_Q8_0 || target_out_orig.fmt == DS_FMT_BF16)
        {
            up.convert_to_nvfp4(target_out_orig, "dspark.target_out.nvfp4")?
        } else {
            target_out_orig
        };
        let mask_info = gguf.require_tensor("mask_embd.weight")?;
        if mask_info.dims[0] as usize != d || (mask_info.dims[1] as usize) < cfg.max_draft() {
            return Err(tensor_err(
                "mask_embd.weight",
                format!("expected [{d}, >= {}]", cfg.max_draft()),
            ));
        }
        let mask_data = gguf.dequantize_tensor("mask_embd.weight")?;
        let mask = up.upload_f32(&mask_data, "mask_embd.weight")?;
        let b2 = if gguf.tensor("markov_w2.bias").is_some() {
            up.vec("markov_w2.bias", v)?
        } else {
            0
        };
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for il in 0..cfg.n_layers {
            let p = format!("blk.{il}");
            let (q_dim, kv_dim, ff) = (cfg.q_dim(), cfg.kv_dim(), cfg.ff_dim);
            layers.push(DLayer {
                attn_norm: up.vec(&format!("{p}.attn_norm.weight"), d)?,
                wq: up.mat_with_nvfp4(&format!("{p}.attn_q.weight"), d, q_dim, pack_nvfp4)?,
                wk: up.mat_with_nvfp4(&format!("{p}.attn_k.weight"), d, kv_dim, pack_nvfp4)?,
                wv: up.mat_with_nvfp4(&format!("{p}.attn_v.weight"), d, kv_dim, pack_nvfp4)?,
                wo: up.mat_with_nvfp4(&format!("{p}.attn_output.weight"), q_dim, d, pack_nvfp4)?,
                q_norm: up.vec(&format!("{p}.attn_q_norm.weight"), hd)?,
                k_norm: up.vec(&format!("{p}.attn_k_norm.weight"), hd)?,
                ctx_mix: up.vec(&format!("{p}.ctx_mix.weight"), nf)?,
                ctx_norm: up.vec(&format!("{p}.ctx_norm.weight"), d)?,
                wk_ctx: up.mat_with_nvfp4(&format!("{p}.attn_k_ctx.weight"), d, kv_dim, pack_nvfp4)?,
                wv_ctx: up.mat_with_nvfp4(&format!("{p}.attn_v_ctx.weight"), d, kv_dim, pack_nvfp4)?,
                k_ctx_norm: up.vec(&format!("{p}.attn_k_ctx_norm.weight"), hd)?,
                ffn_norm: up.vec(&format!("{p}.ffn_norm.weight"), d)?,
                gate: up.mat_with_nvfp4(&format!("{p}.ffn_gate.weight"), d, ff, pack_nvfp4)?,
                up: up.mat_with_nvfp4(&format!("{p}.ffn_up.weight"), d, ff, pack_nvfp4)?,
                down: up.mat_with_nvfp4(&format!("{p}.ffn_down.weight"), ff, d, pack_nvfp4)?,
                window: if cfg.layer_is_swa[il] {
                    cfg.sliding_window as u32
                } else {
                    0
                },
            });
        }
        let tok_norm = up.vec("token_embd_norm.weight", d)?;
        let out_norm = up.vec("output_norm.weight", d)?;
        let markov_ctx_mix = up.vec("markov_ctx_mix.weight", nf)?;
        let markov_ctx_norm = up.vec("markov_ctx_norm.weight", d)?;
        let w1 = up.mat("markov_w1.weight", r, v)?;
        let w2_fmt = std::env::var("LOOPY_DSPARK_W2_FMT")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());
        let w2_pref = if opts.debug_cols {
            w2_fmt.as_deref()
        } else {
            w2_fmt.as_deref().or(Some("nvfp4"))
        };
        let joint_pref = if opts.debug_cols {
            w2_fmt.as_deref()
        } else if w2_fmt.as_deref() == Some("bf16") {
            Some("bf16")
        } else if pack_nvfp4 {
            Some("nvfp4")
        } else {
            Some("q8_0")
        };
        let w2 = up.upload_markov_w2("markov_w2.weight", r, v, w2_pref)?;
        let joint = up.upload_markov_w2(
            "joint_proj.weight",
            cfg.joint_dim(),
            3 * r,
            joint_pref,
        )?;
        let joint_b = up.vec("joint_proj.bias", 3 * r)?;

        // State and scratch.
        let cap = opts.max_context.max(DS_MAX_TOK);
        let n_splits = env_usize("LOOPY_DSPARK_ATTN_SPLITS").unwrap_or(16).clamp(1, 32);
        let scratch_keys = cap + DS_MAX_TOK;
        let n_base = if opts.shortlist == 0 {
            v
        } else {
            opts.shortlist.min(v)
        };
        let extra_cap = opts.extra_rows.min(v - n_base);
        let n_short_cap = n_base + extra_cap;
        let kv_dim = cfg.kv_dim();
        let t = DS_MAX_TOK;
        let mut fbuf = |floats: usize, label: &str| -> Result<u64> {
            Ok(up.alloc(floats * 4, label)?.dev_ptr())
        };
        let max_w = d.max(cfg.q_dim()).max(cfg.ff_dim);
        let mut bufs = DBufs {
            x: fbuf(t * d, "dspark.x")?,
            nn: fbuf(t * d, "dspark.nn")?,
            ffn_inp: fbuf(t * d, "dspark.ffn_inp")?,
            q: fbuf(t * cfg.q_dim(), "dspark.q")?,
            k: fbuf(t * kv_dim, "dspark.k")?,
            v: fbuf(t * kv_dim, "dspark.v")?,
            attn: fbuf(t * cfg.q_dim(), "dspark.attn")?,
            o: fbuf(t * d, "dspark.o")?,
            act: fbuf(t * max_w, "dspark.act")?,
            y: fbuf(t * d, "dspark.y")?,
            h: fbuf(t * d, "dspark.h")?,
            scores: fbuf(t * cfg.n_heads * n_splits * (cfg.head_dim + 2), "dspark.scores")?,
            f_rnn: fbuf(DS_F_RNN_ROWS * d, "dspark.f_rnn")?,
            base: fbuf(t * n_short_cap, "dspark.base")?,
            jout: fbuf(3 * r, "dspark.joint")?,
            state: fbuf(r, "dspark.state")?,
            part_val: fbuf(n_short_cap.div_ceil(DS_MARKOV_RPC), "dspark.part")?,
            part_idx: fbuf(n_short_cap.div_ceil(DS_MARKOV_RPC), "dspark.part")?,
            part_sum: fbuf(n_short_cap.div_ceil(DS_MARKOV_RPC), "dspark.part")?,
            cols: if opts.debug_cols {
                fbuf(t * n_short_cap, "dspark.cols")?
            } else {
                0
            },
            ..DBufs::default()
        };
        for o in 0..=cfg.n_layers {
            bufs.mix_out[o] = fbuf(t * d, "dspark.mix")?;
        }
        for l in 0..cfg.n_layers {
            bufs.kraw[l] = fbuf(t * kv_dim, "dspark.kraw")?;
            bufs.vraw[l] = fbuf(t * kv_dim, "dspark.vraw")?;
        }
        let mut ctx_k = Vec::with_capacity(cfg.n_layers);
        let mut ctx_v = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            ctx_k.push(up.alloc(cap * kv_dim * 2, "dspark.ctx_k")?.dev_ptr());
            ctx_v.push(up.alloc(cap * kv_dim * 2, "dspark.ctx_v")?.dev_ptr());
        }
        let step_buf = up.alloc(std::mem::size_of::<DsStep>(), "dspark.step")?;
        bufs.step = step_buf.dev_ptr();
        let ids_buf = up.alloc(extra_cap.max(1) * 4, "dspark.ids")?;
        bufs.ids = ids_buf.dev_ptr();
        let vram_bytes = up.bytes;
        let owned = up.owned;

        Ok(Self {
            cfg,
            device,
            tok_norm,
            out_norm,
            mask,
            markov_ctx_mix,
            markov_ctx_norm,
            w1,
            w2,
            b2,
            joint,
            joint_b,
            layers,
            target_embd,
            target_out,
            ctx_k,
            ctx_v,
            bufs,
            step_buf,
            cap,
            scratch_keys,
            n_base,
            extra_cap,
            extras: Vec::new(),
            extra_seen: vec![0u64; v.div_ceil(64)],
            ids_buf,
            ids_dirty: false,
            n_ctx: 0,
            graphs: (0..DS_MAX_TOK).map(|_| None).collect(),
            use_graph: opts.use_graph,
            debug_cols: opts.debug_cols,
            attn_splits: n_splits as u32,
            inject_stream: CudaStream::new()?,
            taps_ready_ev: CudaEvent::new()?,
            taps_consumed_ev: CudaEvent::new()?,
            inject_done_ev: CudaEvent::new()?,
            taps_pending: false,
            inject_pending: false,
            vram_bytes,
            _owned: owned,
        })
    }

    pub fn config(&self) -> &DSparkConfig {
        &self.cfg
    }

    pub fn device(&self) -> &CudaDevice {
        &self.device
    }

    pub fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    pub fn n_ctx(&self) -> usize {
        self.n_ctx
    }

    pub fn max_context(&self) -> usize {
        self.cap
    }

    /// Shortlist rows in use: the base rows plus the extra ids added so far.
    pub fn n_short(&self) -> usize {
        self.n_base + self.extras.len()
    }

    pub fn in_shortlist(&self, tok: u32) -> bool {
        let i = tok as usize;
        if i < self.n_base {
            true
        } else if i < self.cfg.vocab_size {
            let (w, b) = (i / 64, 1u64 << (i % 64));
            (self.extra_seen[w] & b) != 0
        } else {
            false
        }
    }

    pub fn reset(&mut self) {
        if self.inject_pending {
            let _ = self.inject_stream.synchronize();
            self.taps_pending = false;
            self.inject_pending = false;
        }
        self.n_ctx = 0;
        self.extras.clear();
        self.extra_seen.fill(0);
        self.ids_dirty = false;
    }

    /// Forgets context positions at or past `n`.
    pub fn truncate(&mut self, n: usize) {
        self.n_ctx = self.n_ctx.min(n);
    }

    /// Adds token ids past the shortlist base so the draft head can propose them. Returns true
    /// when the device list changed (it is uploaded with the next draft).
    pub fn note_tokens(&mut self, tokens: &[u32]) -> bool {
        let mut changed = false;
        for &t in tokens {
            let i = t as usize;
            if i < self.n_base || i >= self.cfg.vocab_size || self.extras.len() >= self.extra_cap {
                continue;
            }
            let (w, b) = (i / 64, 1u64 << (i % 64));
            if self.extra_seen[w] & b == 0 {
                self.extra_seen[w] |= b;
                self.extras.push(t);
                changed = true;
            }
        }
        self.ids_dirty |= changed;
        changed
    }

    fn upload_ids(&mut self, stream: &CudaStream) -> Result<()> {
        if self.ids_dirty && !self.extras.is_empty() {
            self.ids_buf.upload_pod_async(stream, &self.extras)?;
        }
        self.ids_dirty = false;
        Ok(())
    }

    fn upload_step(&self, stream: &CudaStream, anchor: u32, inj_pos0: usize) -> Result<()> {
        let st = DsStep {
            n_ctx: self.n_ctx as u32,
            anchor,
            prev: anchor,
            inj_pos0: inj_pos0 as u32,
            n_short: self.n_short() as u32,
            ..DsStep::default()
        };
        self.step_buf.upload_pod_async(stream, &[st])?;
        Ok(())
    }

    /// Injects `n_tok` committed positions starting at `pos0 == n_ctx`. `taps` holds one
    /// `[n_tok][d]` device buffer per target tap (`CudaInkling2Engine::dspark_tap_ptrs`).
    pub fn inject(
        &mut self,
        stream: &CudaStream,
        taps: &[u64],
        pos0: usize,
        n_tok: usize,
    ) -> Result<()> {
        self.inject_on(Some(stream), taps, pos0, n_tok)
    }

    /// Starts context injection on the drafter's dedicated secondary stream after recording a
    /// completion event on `engine_stream`.
    pub fn begin_async_inject(
        &mut self,
        engine_stream: &CudaStream,
        taps: &[u64],
        pos0: usize,
        n_tok: usize,
    ) -> Result<()> {
        self.taps_ready_ev.record(engine_stream)?;
        self.inject_stream.wait_event(&self.taps_ready_ev)?;
        self.inject_on(None, taps, pos0, n_tok)?;
        self.inject_done_ev.record(&self.inject_stream)?;
        self.taps_pending = true;
        self.inject_pending = true;
        Ok(())
    }

    /// Makes `engine_stream` wait only until the async injection has finished reading `taps`,
    /// letting target verify overlap with drafter KV projection and store when drafts come from
    /// suffix matching or `k == 0`.
    pub fn wait_async_taps(&mut self, engine_stream: &CudaStream) -> Result<()> {
        if self.taps_pending {
            engine_stream.wait_event(&self.taps_consumed_ev)?;
            self.taps_pending = false;
        }
        Ok(())
    }

    /// Makes `engine_stream` wait until any in-flight async injection finishes.
    pub fn wait_async_inject(&mut self, engine_stream: &CudaStream) -> Result<()> {
        if self.inject_pending {
            engine_stream.wait_event(&self.inject_done_ev)?;
            self.taps_pending = false;
            self.inject_pending = false;
        }
        Ok(())
    }

    fn inject_on(
        &mut self,
        stream: Option<&CudaStream>,
        taps: &[u64],
        pos0: usize,
        n_tok: usize,
    ) -> Result<()> {
        let cfg = &self.cfg;
        if pos0 != self.n_ctx || n_tok == 0 || n_tok > DS_MAX_TOK || taps.len() != cfg.n_feats() {
            return Err(EngineError::InvalidArgument(format!(
                "dspark inject: pos0 {pos0} (context {}), {n_tok} tokens, {} taps",
                self.n_ctx,
                taps.len()
            )));
        }
        if pos0 + n_tok > self.cap {
            return Err(EngineError::InvalidArgument(format!(
                "dspark context of {} positions is full (LOOPY_DSPARK_CTX)",
                self.cap
            )));
        }
        let d = cfg.hidden_size as u32;
        let b = self.bufs;
        let s = stream.unwrap_or(&self.inject_stream);
        self.upload_step(s, 0, pos0)?;

        let mut mix = DsMixArgs {
            n_feats: taps.len() as u32,
            n_out: (cfg.n_layers + 1) as u32,
            n_tok: n_tok as u32,
            d,
            eps: cfg.rms_norm_eps,
            ..DsMixArgs::default()
        };
        mix.feats[..taps.len()].copy_from_slice(taps);
        for (l, lw) in self.layers.iter().enumerate() {
            mix.mix[l] = lw.ctx_mix;
            mix.gamma[l] = lw.ctx_norm;
            mix.out[l] = b.mix_out[l];
        }
        let nl = cfg.n_layers;
        mix.mix[nl] = self.markov_ctx_mix;
        mix.gamma[nl] = self.markov_ctx_norm;
        mix.out[nl] = b.mix_out[nl];
        kd::ctx_mix(s, &mix)?;
        if stream.is_none() {
            self.taps_consumed_ev.record(s)?;
        }

        let kv_dim = cfg.kv_dim() as u32;
        let mut g = DsGemvArgs {
            n_tok: n_tok as u32,
            x_stride: d,
            ..DsGemvArgs::default()
        };
        let mut ns = 0usize;
        for (l, lw) in self.layers.iter().enumerate() {
            for (w, out) in [(lw.wk_ctx, b.kraw[l]), (lw.wv_ctx, b.vraw[l])] {
                g.seg[ns] = DsSeg {
                    w,
                    x: b.mix_out[l],
                    out,
                    out_stride: kv_dim,
                    ..DsSeg::default()
                };
                ns += 1;
            }
        }
        g.n_seg = ns as u32;
        kd::gemv(s, &g)?;

        let mut store = DsStoreArgs {
            st: b.step,
            f_rnn_in: b.mix_out[nl],
            f_rnn: b.f_rnn,
            n_layers: nl as u32,
            n_tok: n_tok as u32,
            n_kv_heads: cfg.n_kv_heads as u32,
            head_dim: cfg.head_dim as u32,
            rope_dim: cfg.rope_dim as u32,
            d,
            cap: self.cap as u32,
            eps: cfg.rms_norm_eps,
            theta: cfg.rope_theta,
            ..DsStoreArgs::default()
        };
        for (l, lw) in self.layers.iter().enumerate() {
            store.k_raw[l] = b.kraw[l];
            store.v_raw[l] = b.vraw[l];
            store.k_norm[l] = lw.k_ctx_norm;
            store.ctx_k[l] = self.ctx_k[l];
            store.ctx_v[l] = self.ctx_v[l];
        }
        kd::ctx_store(s, &store)?;
        self.n_ctx = pos0 + n_tok;
        Ok(())
    }

    /// Enqueues the draft pass for `k` drafts. Reads `n_ctx`, the anchor and the live
    /// shortlist size from `DsStep`.
    fn launch_draft(&self, stream: &CudaStream, k: usize) -> Result<()> {
        let cfg = &self.cfg;
        let b = self.bufs;
        let d = cfg.hidden_size as u32;
        let len = (k + 1) as u32;
        let eps = cfg.rms_norm_eps;
        let r = cfg.markov_rank as u32;
        kd::embed(
            stream,
            &DsEmbedArgs {
                st: b.step,
                embd: self.target_embd,
                gamma: self.tok_norm,
                mask: self.mask,
                out: b.x,
                state: b.state,
                len,
                d,
                rank: r,
                eps,
                emb_scale: cfg.embedding_scale,
                ..DsEmbedArgs::default()
            },
        )?;
        let q_dim = cfg.q_dim() as u32;
        let kv_dim = cfg.kv_dim() as u32;
        for (l, lw) in self.layers.iter().enumerate() {
            // Layer l > 0 receives b.nn already normalized by layer l - 1's fused residual-add norm.
            if l == 0 {
                kd::norm(
                    stream,
                    &DsNormArgs {
                        a: b.x,
                        gamma: lw.attn_norm,
                        out: b.nn,
                        n_tok: len,
                        d,
                        eps,
                        ..DsNormArgs::default()
                    },
                )?;
            }
            let mut g = DsGemvArgs {
                n_seg: 3,
                n_tok: len,
                x_stride: d,
                ..DsGemvArgs::default()
            };
            g.seg[0] = DsSeg {
                w: lw.wq,
                x: b.nn,
                out: b.q,
                out_stride: q_dim,
                ..DsSeg::default()
            };
            g.seg[1] = DsSeg {
                w: lw.wk,
                x: b.nn,
                out: b.k,
                out_stride: kv_dim,
                ..DsSeg::default()
            };
            g.seg[2] = DsSeg {
                w: lw.wv,
                x: b.nn,
                out: b.v,
                out_stride: kv_dim,
                ..DsSeg::default()
            };
            kd::gemv(stream, &g)?;
            kd::attn(
                stream,
                &DsAttnArgs {
                    st: b.step,
                    q: b.q,
                    k: b.k,
                    v: b.v,
                    q_norm: lw.q_norm,
                    k_norm: lw.k_norm,
                    ctx_k: self.ctx_k[l],
                    ctx_v: self.ctx_v[l],
                    scratch: b.scores,
                    out: b.attn,
                    len,
                    n_heads: cfg.n_heads as u32,
                    n_kv_heads: cfg.n_kv_heads as u32,
                    head_dim: cfg.head_dim as u32,
                    rope_dim: cfg.rope_dim as u32,
                    window: lw.window,
                    scratch_keys: self.attn_splits,
                    eps,
                    scale: cfg.attn_scale,
                    theta: cfg.rope_theta,
                    ..DsAttnArgs::default()
                },
            )?;
            let mut g = DsGemvArgs {
                n_seg: 1,
                n_tok: len,
                x_stride: q_dim,
                ..DsGemvArgs::default()
            };
            g.seg[0] = DsSeg {
                w: lw.wo,
                x: b.attn,
                out: b.o,
                out_stride: d,
                ..DsSeg::default()
            };
            kd::gemv(stream, &g)?;
            // ffn_inp = o + x, nn = rms(ffn_inp) * ffn_norm.
            kd::norm(
                stream,
                &DsNormArgs {
                    a: b.o,
                    b: b.x,
                    sum_out: b.ffn_inp,
                    gamma: lw.ffn_norm,
                    out: b.nn,
                    n_tok: len,
                    d,
                    eps,
                    ..DsNormArgs::default()
                },
            )?;
            let ff = cfg.ff_dim as u32;
            let mut g = DsGemvArgs {
                n_seg: 1,
                n_tok: len,
                x_stride: d,
                ..DsGemvArgs::default()
            };
            g.seg[0] = DsSeg {
                w: lw.gate,
                w2: lw.up,
                glu: 1,
                x: b.nn,
                out: b.act,
                out_stride: ff,
                ..DsSeg::default()
            };
            kd::gemv(stream, &g)?;
            let mut g = DsGemvArgs {
                n_seg: 1,
                n_tok: len,
                x_stride: ff,
                ..DsGemvArgs::default()
            };
            g.seg[0] = DsSeg {
                w: lw.down,
                x: b.act,
                out: b.y,
                out_stride: d,
                ..DsSeg::default()
            };
            kd::gemv(stream, &g)?;
            // x = y + ffn_inp. The norm output of this launch is the next layer's input norm or
            // the final norm, so the add rides on it.
            let (gamma, out) = match self.layers.get(l + 1) {
                Some(next) => (next.attn_norm, b.nn),
                None => (self.out_norm, b.h),
            };
            kd::norm(
                stream,
                &DsNormArgs {
                    a: b.y,
                    b: b.ffn_inp,
                    sum_out: b.x,
                    gamma,
                    out,
                    n_tok: len,
                    d,
                    eps,
                    ..DsNormArgs::default()
                },
            )?;
        }

        // Shortlist base logits of all drafted slots.
        let n_short_cap = (self.n_base + self.extra_cap) as u32;
        kd::base(
            stream,
            &DsBaseArgs {
                st: b.step,
                out_w: self.target_out,
                x: b.h,
                ids: b.ids,
                base: b.base,
                n_base: self.n_base as u32,
                n_short: n_short_cap,
                n_tok: k as u32,
                d,
            },
        )?;
        for slot in 1..=k as u32 {
            kd::joint(
                stream,
                &DsJointArgs {
                    st: b.step,
                    w: self.joint,
                    bias: self.joint_b,
                    w1: self.w1,
                    state: b.state,
                    h: b.h,
                    f_rnn: b.f_rnn,
                    out: b.jout,
                    slot,
                    rank: r,
                    d,
                    pad: 0,
                },
            )?;
            let n_part = kd::markov(
                stream,
                &DsMarkovArgs {
                    st: b.step,
                    j: b.jout,
                    state: b.state,
                    w2: self.w2,
                    b2: self.b2,
                    base: b.base,
                    ids: b.ids,
                    cols: if self.debug_cols { b.cols } else { 0 },
                    part_val: b.part_val,
                    part_idx: b.part_idx,
                    part_sum: b.part_sum,
                    slot,
                    rank: r,
                    n_base: self.n_base as u32,
                    n_short: n_short_cap,
                    softcap: cfg.final_logit_softcap,
                    pad: 0,
                },
            )?;
            kd::argmax(
                stream,
                &DsArgmaxArgs {
                    st: b.step,
                    part_val: b.part_val,
                    part_idx: b.part_idx,
                    part_sum: b.part_sum,
                    n_part,
                    slot,
                },
            )?;
        }
        Ok(())
    }

    /// Drafts `k` tokens after `anchor` at position `n_ctx`. Returns the tokens and their
    /// confidences.
    pub fn draft(
        &mut self,
        stream: &CudaStream,
        anchor: u32,
        k: usize,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        if k == 0 || k > self.cfg.max_draft() || k >= DS_MAX_TOK {
            return Err(EngineError::InvalidArgument(format!(
                "dspark draft length {k} outside 1..={}",
                self.cfg.max_draft()
            )));
        }
        if self.n_ctx == 0 {
            return Err(EngineError::InvalidArgument(
                "dspark draft needs injected context".into(),
            ));
        }
        if self.n_ctx + k + 1 > self.scratch_keys {
            return Err(EngineError::InvalidArgument(
                "dspark context is full".into(),
            ));
        }
        self.upload_ids(stream)?;
        self.upload_step(stream, anchor, self.n_ctx)?;
        if self.use_graph {
            if self.graphs[k].is_none() {
                GraphCapture::begin(stream)?;
                let launched = self.launch_draft(stream, k);
                let graph = GraphCapture::end_instantiate(stream);
                launched?;
                self.graphs[k] = Some(graph?);
            }
            self.graphs[k].as_ref().unwrap().launch(stream)?;
        } else {
            self.launch_draft(stream, k)?;
        }
        let st = self.step_buf.read_pod::<DsStep>(stream)?;
        Ok((st.tok[..k].to_vec(), st.conf[..k].to_vec()))
    }

    fn read_f32(&self, stream: &CudaStream, ptr: u64, count: usize) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; count];
        loopy_cuda::ffi::check_cuda(unsafe {
            loopy_cuda::ffi::loopy_cuda_memcpy_d2h(
                out.as_mut_ptr() as *mut std::ffi::c_void,
                ptr,
                (count * 4) as u64,
                stream.raw(),
            )
        })?;
        stream.synchronize()?;
        Ok(out)
    }

    /// Final hidden states of the last draft block, `[k + 1][d]`, anchor first.
    pub fn read_hidden(&self, stream: &CudaStream, k: usize) -> Result<Vec<Vec<f32>>> {
        let d = self.cfg.hidden_size;
        let all = self.read_f32(stream, self.bufs.h, (k + 1) * d)?;
        Ok(all.chunks(d).map(<[f32]>::to_vec).collect())
    }

    /// Final draft columns of the last draft (`debug_cols`), `[k][n_short]` in shortlist order.
    pub fn read_cols(&self, stream: &CudaStream, k: usize) -> Result<Vec<Vec<f32>>> {
        if !self.debug_cols {
            return Err(EngineError::InvalidArgument(
                "dspark: load with debug_cols".into(),
            ));
        }
        let cap = self.n_base + self.extra_cap;
        let all = self.read_f32(stream, self.bufs.cols, k * cap)?;
        Ok(all
            .chunks(cap)
            .map(|c| c[..self.n_short()].to_vec())
            .collect())
    }
}

/// Counters of one DSpark generation beyond `SpecStats`.
#[derive(Clone, Debug, Default)]
pub struct DSparkRunStats {
    pub draft_ms: f64,
    pub verify_ms: f64,
    pub inject_ms: f64,
    pub plain_steps: usize,
    /// Drafts cut by the confidence gate.
    pub gated: usize,
    /// Steps skipped cleanly because draft 0 was below `first_gate`.
    pub first_gated: usize,
    /// Steps whose drafts came from the prompt/output `SuffixDrafter`.
    pub suffix_steps: usize,
    /// Target tokens outside the active shortlist when sampled.
    pub shortlist_misses: usize,
    /// `hist[a]` counts verify steps that accepted `a` drafts.
    pub hist: Vec<usize>,
}

/// Policy for `generate_dspark`. `LOOPY_DSPARK_GATE`, `LOOPY_DSPARK_FIRST_GATE`,
/// `LOOPY_DSPARK_MIN` and `LOOPY_DSPARK_MAX` override the defaults.
pub fn dspark_policy_from_env(cfg: &DSparkConfig) -> DSparkPolicy {
    dspark_policy_from_env_with(cfg, None)
}

fn env_use_legacy_gate() -> bool {
    std::env::var("LOOPY_DSPARK_GATE_MODE")
        .is_ok_and(|v| v.trim().eq_ignore_ascii_case("legacy"))
}

/// Same as `dspark_policy_from_env`, with an explicit CLI `--draft-len` override when present.
pub fn dspark_policy_from_env_with(cfg: &DSparkConfig, cli_max_draft: Option<usize>) -> DSparkPolicy {
    let legacy = env_use_legacy_gate();
    let default_first_gate = if legacy { DSPARK_DEFAULT_FIRST_GATE } else { 0.0 };
    let p = DSparkPolicyConfig {
        min_draft: env_usize("LOOPY_DSPARK_MIN").unwrap_or(1),
        max_draft: cli_max_draft
            .or_else(|| env_usize("LOOPY_DSPARK_MAX"))
            .unwrap_or(6),
        gate: env_f32("LOOPY_DSPARK_GATE").unwrap_or(0.25),
        first_gate: env_f32("LOOPY_DSPARK_FIRST_GATE").unwrap_or(default_first_gate),
        ema_alpha: 0.25,
        headroom: env_usize("LOOPY_DSPARK_HEADROOM").unwrap_or(2),
    };
    DSparkPolicy::new(p, cfg.max_draft().min(DS_MAX_TOK - 1))
}

/// Runs the prompt and injects every position. Returns the greedy token after the prompt.
///
/// Prompts that take the fast chunked prefill run it here too, with the taps copied out per
/// chunk, so the target state matches plain generation exactly and spec output equals plain
/// greedy output. The exact windows are about 1e-4 away from the fast path, enough to flip a
/// near tie hundreds of tokens later. Shorter prompts run the exact windows, as plain
/// generation does.
fn prefill_with_taps(
    engine: &mut CudaInkling2Engine,
    drafter: &mut CudaDSparkDrafter,
    prompt: &[u32],
) -> Result<u32> {
    drafter.reset();
    drafter.note_tokens(prompt);
    let layers = drafter.config().target_layers.clone();
    let fast = engine.prefill_fast_with_taps(prompt, &layers, &mut |stream, pos0, n, taps| {
        drafter.inject(stream, taps, pos0, n)
    })?;
    if let Some(next) = fast {
        return Ok(next);
    }
    engine.warmup()?;
    engine.reset()?;
    drafter.reset();
    drafter.note_tokens(prompt);
    let mut next = 0u32;
    for chunk in prompt.chunks(DS_MAX_TOK) {
        let pos0 = engine.seq_len();
        let out = engine.forward_window(chunk, SamplingMode::Greedy)?;
        next = *out.token_ids.last().expect("window output");
        let taps = engine.dspark_tap_ptrs(&layers)?;
        let stream = engine.dspark_stream();
        drafter.inject(stream, &taps, pos0, chunk.len())?;
    }
    Ok(next)
}

/// Captures the draft graph of every length once so the first request does not pay for it, then
/// resets the engine and the drafter.
pub fn warmup_dspark(
    engine: &mut CudaInkling2Engine,
    drafter: &mut CudaDSparkDrafter,
) -> Result<()> {
    let n = 4.min(drafter.config().vocab_size) as u32;
    let prompt: Vec<u32> = (0..n).collect();
    let anchor = prefill_with_taps(engine, drafter, &prompt)?;
    let max_k = drafter.config().max_draft().min(DS_MAX_TOK - 1);
    for k in 1..=max_k {
        drafter.draft(engine.dspark_stream(), anchor, k)?;
    }
    drafter.reset();
    engine.reset()
}

/// Greedy generation with DSpark drafts. Emits exactly the tokens of plain greedy decode.
/// Non-greedy sampling runs the engine's own loop without drafts.
pub fn generate_dspark<F>(
    engine: &mut CudaInkling2Engine,
    drafter: &mut CudaDSparkDrafter,
    prompt_tokens: &[u32],
    cfg: &GenerateConfig,
    policy: &mut DSparkPolicy,
    run_stats: &mut DSparkRunStats,
    on_tokens: F,
) -> Result<GenerationOutput>
where
    F: FnMut(&[u32]) -> bool,
{
    generate_dspark_with(
        engine,
        drafter,
        prompt_tokens,
        cfg,
        policy,
        run_stats,
        on_tokens,
        |_, _, _| {},
    )
}

/// `generate_dspark` with a hook that may rewrite each gated draft before verify. Tests use it
/// to force accepted prefixes. Arguments: step index, tokens emitted so far, the draft.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn generate_dspark_with<F, E>(
    engine: &mut CudaInkling2Engine,
    drafter: &mut CudaDSparkDrafter,
    prompt_tokens: &[u32],
    cfg: &GenerateConfig,
    policy: &mut DSparkPolicy,
    run_stats: &mut DSparkRunStats,
    mut on_tokens: F,
    mut edit_draft: E,
) -> Result<GenerationOutput>
where
    F: FnMut(&[u32]) -> bool,
    E: FnMut(usize, usize, &mut Vec<u32>),
{
    if prompt_tokens.is_empty() {
        return Err(EngineError::InvalidArgument(
            "prompt cannot be empty".into(),
        ));
    }
    if !cfg.sampling.is_greedy() {
        let mut plain = cfg.clone();
        plain.spec_mode = SpecMode::Off;
        return engine.generate_with_callback(prompt_tokens, &plain, on_tokens);
    }
    if prompt_tokens.len() + cfg.max_tokens + DS_MAX_TOK > drafter.max_context() {
        return Err(EngineError::InvalidArgument(format!(
            "prompt plus {} new tokens does not fit the DSpark context of {} (LOOPY_DSPARK_CTX)",
            cfg.max_tokens,
            drafter.max_context()
        )));
    }
    run_stats.hist = vec![0; policy.config().max_draft + 1];
    let layers = drafter.config().target_layers.clone();

    let t0 = Instant::now();
    let first_tok = prefill_with_taps(engine, drafter, prompt_tokens)?;
    let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let prefill_tok_s = if prefill_ms > 0.0 {
        prompt_tokens.len() as f64 / (prefill_ms / 1000.0)
    } else {
        0.0
    };
    let active_bytes = engine.weights().active_bytes_per_token() as f64;

    let mut generated: Vec<u32> = Vec::with_capacity(cfg.max_tokens);
    let mut spec_stats = SpecStats::default();
    let mut stop_reason = StopReason::Length;
    let is_stop = |tok: u32| -> Option<StopReason> {
        if cfg.eos_token_id == Some(tok) {
            Some(StopReason::Eos)
        } else if cfg.stop_token_ids.contains(&tok) {
            Some(StopReason::Stop)
        } else {
            None
        }
    };
    let finish =
        |generated: Vec<u32>, decode_ms: f64, spec_stats: SpecStats, stop_reason: StopReason| {
            let decode_toks = generated.len().saturating_sub(1);
            let decode_tok_s = if decode_ms > 0.0 && decode_toks > 0 {
                decode_toks as f64 / (decode_ms / 1000.0)
            } else {
                0.0
            };
            GenerationOutput {
                token_ids: generated,
                prompt_tokens: prompt_tokens.len(),
                reused_prefix_tokens: 0,
                ttft_ms: prefill_ms,
                prefill_ms,
                prefill_gpu_ms: prefill_ms,
                prefill_eff_gb_s: 0.0,
                decode_ms,
                decode_tok_s,
                prefill_tok_s,
                decode_eff_gb_s: decode_tok_s * active_bytes / 1e9,
                spec_stats,
                stop_reason,
            }
        };
    if cfg.max_tokens == 0 {
        return Ok(finish(generated, 0.0, spec_stats, stop_reason));
    }
    if let Some(reason) = is_stop(first_tok) {
        return Ok(finish(generated, 0.0, spec_stats, reason));
    }
    generated.push(first_tok);
    if !drafter.in_shortlist(first_tok) {
        run_stats.shortlist_misses += 1;
    }
    drafter.note_tokens(&[first_tok]);
    if !on_tokens(&[first_tok]) {
        stop_reason = StopReason::Stop;
    }

    let async_inject = env_flag("LOOPY_DSPARK_ASYNC_INJECT", true);
    let legacy_gate = env_use_legacy_gate();
    let timing_model = loopy_core::dspark_cpu_ref::DSparkTimingModel {
        draft_cost: env_f32("LOOPY_DSPARK_DRAFT_COST").unwrap_or(0.0),
        verify_base: env_f32("LOOPY_DSPARK_VERIFY_BASE").unwrap_or(1.35),
        verify_per_tok: env_f32("LOOPY_DSPARK_VERIFY_PER_TOK").unwrap_or(0.50),
    };
    let mut suffix = env_flag("LOOPY_DSPARK_SUFFIX", false).then(|| {
        let mut s = SuffixDrafter::new(SuffixDrafterConfig {
            max_draft_len: policy.config().max_draft.max(1),
            min_match_len: 3,
            max_match_len: 6,
            max_history: 16_384,
        });
        s.push_slice(prompt_tokens);
        s.push_token(first_tok);
        s
    });

    let decode_start = Instant::now();
    let mut cur_tok = first_tok;
    let mut step_idx = 0usize;
    while generated.len() < cfg.max_tokens && stop_reason == StopReason::Length {
        let remaining = cfg.max_tokens - generated.len();
        let k = policy.next_len(remaining);
        let mut draft: Vec<u32> = Vec::new();
        let mut used_suffix = false;
        let mut suf_len = 0usize;
        if k > 0 {
            if let Some(s) = suffix.as_mut() {
                if prompt_tokens.len() + generated.len() >= 16 {
                    let mut suf_buf = vec![0u32; k];
                    let n_suf = s.propose(&mut suf_buf);
                    if n_suf >= 2 {
                        draft = suf_buf[..n_suf].to_vec();
                        used_suffix = true;
                        suf_len = n_suf;
                        run_stats.suffix_steps += 1;
                    }
                }
            }
            if !used_suffix {
                drafter.wait_async_inject(engine.dspark_stream())?;
                let td = Instant::now();
                let (toks, conf) = drafter.draft(engine.dspark_stream(), cur_tok, k)?;
                run_stats.draft_ms += td.elapsed().as_secs_f64() * 1000.0;
                let keep = if legacy_gate {
                    policy.gate(&conf)
                } else {
                    policy.gate_expected_throughput(&conf, &timing_model)
                };
                if keep == 0
                    && !conf.is_empty()
                    && (!legacy_gate
                        || (policy.config().first_gate > 0.0
                            && conf[0] < policy.config().first_gate))
                {
                    run_stats.first_gated += 1;
                }
                run_stats.gated += k - keep;
                draft = toks[..keep].to_vec();
            }
            edit_draft(step_idx, generated.len(), &mut draft);
            draft.truncate(k);
        }
        step_idx += 1;

        let mut window = Vec::with_capacity(1 + draft.len());
        window.push(cur_tok);
        window.extend_from_slice(&draft);
        drafter.wait_async_taps(engine.dspark_stream())?;
        let verify_start = engine.seq_len();
        let tv = Instant::now();
        let out = engine.forward_verify_with_replay(&window, SamplingMode::Greedy)?;
        run_stats.verify_ms += tv.elapsed().as_secs_f64() * 1000.0;
        let mut accepted = 0usize;
        while accepted < draft.len() && draft[accepted] == out.token_ids[accepted] {
            accepted += 1;
        }
        let bonus_tok = out.token_ids[accepted];
        if draft.is_empty() {
            run_stats.plain_steps += 1;
        } else if used_suffix {
            if let Some(s) = suffix.as_mut() {
                s.record_outcome(suf_len, accepted.min(suf_len));
            }
            spec_stats.verify_steps += 1;
            spec_stats.drafted += draft.len();
            spec_stats.accepted += accepted;
        } else {
            spec_stats.verify_steps += 1;
            spec_stats.mtp_steps += 1;
            spec_stats.drafted += draft.len();
            spec_stats.accepted += accepted;
            if accepted < run_stats.hist.len() {
                run_stats.hist[accepted] += 1;
            }
            policy.observe(draft.len(), accepted);
        }

        let mut step_emitted = Vec::with_capacity(accepted + 1);
        let mut hit_stop = false;
        for &tok in &draft[..accepted] {
            if let Some(reason) = is_stop(tok) {
                stop_reason = reason;
                hit_stop = true;
                break;
            }
            step_emitted.push(tok);
            if generated.len() + step_emitted.len() >= cfg.max_tokens {
                break;
            }
        }
        if !hit_stop && generated.len() + step_emitted.len() < cfg.max_tokens {
            if !drafter.in_shortlist(bonus_tok) {
                run_stats.shortlist_misses += 1;
            }
            if let Some(reason) = is_stop(bonus_tok) {
                stop_reason = reason;
                hit_stop = true;
            } else {
                step_emitted.push(bonus_tok);
            }
        }
        // The engine keeps the current token plus the emitted tokens that became inputs. The
        // drafter gets the same positions, read from the verify window's taps.
        let n_keep = step_emitted.len().clamp(1, accepted + 1);
        let ti = Instant::now();
        let taps = engine.dspark_tap_ptrs(&layers)?;
        if async_inject {
            drafter.begin_async_inject(engine.dspark_stream(), &taps, verify_start, n_keep)?;
        } else {
            drafter.inject(engine.dspark_stream(), &taps, verify_start, n_keep)?;
        }
        run_stats.inject_ms += ti.elapsed().as_secs_f64() * 1000.0;
        engine.commit_verify_replay(
            verify_start,
            window.len(),
            n_keep,
            &draft[..accepted],
            false,
        )?;

        if !step_emitted.is_empty() {
            drafter.note_tokens(&step_emitted);
            if let Some(s) = suffix.as_mut() {
                s.push_slice(&step_emitted);
            }
            generated.extend_from_slice(&step_emitted);
            if !on_tokens(&step_emitted) {
                stop_reason = StopReason::Stop;
                break;
            }
            cur_tok = *step_emitted.last().unwrap();
        }
        if hit_stop {
            break;
        }
    }
    drafter.wait_async_inject(engine.dspark_stream())?;
    engine.dspark_stream().synchronize()?;
    if env_flag("LOOPY_DSPARK_STATS", false) {
        eprintln!(
            "[dspark stats] draft={:.2}ms verify={:.2}ms inject={:.2}ms plain={} gated={} first_gated={} suffix={} shortlist_misses={} hist={:?}",
            run_stats.draft_ms,
            run_stats.verify_ms,
            run_stats.inject_ms,
            run_stats.plain_steps,
            run_stats.gated,
            run_stats.first_gated,
            run_stats.suffix_steps,
            run_stats.shortlist_misses,
            run_stats.hist
        );
    }
    let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
    Ok(finish(generated, decode_ms, spec_stats, stop_reason))
}
