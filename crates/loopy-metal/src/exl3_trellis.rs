//! Apple Silicon Metal 3.2 + Metal 4 NAX compute kernels for EXL3 procedural trellis
//! (`mul1` codebook, rates `K1.5..K6`) and `HAD128_IQ2_XXS` embeddings.
//!
//! Shaders:
//! - Metal 3.2 (`ShaderSuite::Exl3Trellis`): `shaders/exl3_trellis.metal`
//! - Metal 4.0 NAX tile (`ShaderSuite::Exl3NaxTile`, iOS/macOS 26.0+): `shaders/exl3_nax.metal`
//! - Metal 4.0 NAX reg (`ShaderSuite::Exl3NaxReg`, iOS/macOS 26.2+): `shaders/exl3_nax.metal`
//!
//! Exact-wire layout (0% bloat, exact parity with `ora-vllm` & `loopy-gguf`):
//! - `wire`: `u32[padded_rows / 128][cols / 256][strip=0..8][ks=0..16][word=0..4*k2]`
//!   where `k2 = 2 * rate in {3, 4, 5, 6, 7, 8, 9, 10, 12}` (`padded_rows % 128 == 0`, `cols % 256 == 0`).
//! - `su`: `f16[cols]` (arbitrary finite FP16 input scales/signs)
//! - `sv`: `f16[padded_rows]` (arbitrary finite FP16 output scales/signs)
//! - Forward: `x_rot = H_128(x * su)`, `y_rot = x_rot @ hatW^T`, `y = H_128(y_rot) * sv`,
//!   clamped to `row < logical_rows` on store.

#![allow(clippy::too_many_arguments)]

use std::sync::Arc;

use half::f16;
use objc2_metal::{MTLComputePipelineState, MTLDevice, MTLGPUFamily};

use crate::buffer::{align_up, BufferView};
use crate::command::CommandBatch;
use crate::device::MetalDevice;
use crate::error::MetalError;
use crate::pipeline::{PipelineCache, PipelineKey, ShaderSuite};

/// Tile edge of EXL3 16x16 trellis tiles.
pub const EXL3_TILE: u32 = 16;
/// Row-block alignment of EXL3 output Hadamard-128 blocks.
pub const EXL3_ROWS: u32 = 128;
/// Column-chunk alignment of EXL3 exact-wire layout (two 128-element input Hadamard blocks).
pub const EXL3_CHUNK_K: u32 = 256;
/// Orthonormal 128-point Sylvester FWHT scale `1 / sqrt(128)` matching `ora-vllm` (`0x3DB504F3`).
pub const EXL3_INV_SQRT_128_F32: f32 = f32::from_bits(0x3DB5_04F3);

const SPLITK_SCRATCH_CAP_BYTES: usize = 512 * 1024;
const NAX_MAX_CHECK_ERR: f64 = 2e-3;

/// Supported EXL3 procedural trellis rates (`mul1` codebook, `k2 = 2 * rate`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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

    /// Twice the bit rate (`3, 4, 5, 6, 7, 8, 9, 10, 12`).
    #[inline]
    pub const fn k2(self) -> u32 {
        self as u32
    }

    #[inline]
    pub const fn from_k2(k2: u32) -> Option<Self> {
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

    #[inline]
    pub const fn rate_f32(self) -> f32 {
        self.k2() as f32 * 0.5
    }

    /// Number of `u32` words per 16x16 trellis tile (`4 * k2`).
    #[inline]
    pub const fn tile_words(self) -> usize {
        4 * self.k2() as usize
    }

    /// Byte size per 16x16 trellis tile (`16 * k2`, always a multiple of 16 bytes).
    #[inline]
    pub const fn tile_bytes(self) -> usize {
        16 * self.k2() as usize
    }

    /// Exact byte size of a packed strip-major wire matrix `[padded_rows, cols]`.
    #[inline]
    pub const fn wire_bytes(self, padded_rows: u32, cols: u32) -> usize {
        assert!(padded_rows.is_multiple_of(EXL3_ROWS), "padded_rows must be divisible by 128");
        assert!(cols.is_multiple_of(EXL3_CHUNK_K), "cols must be divisible by 256");
        (padded_rows as usize * cols as usize * self.k2() as usize) / 16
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

/// One EXL3 exact-wire weight matrix bound to GPU buffers + output destination.
#[derive(Clone, Debug)]
pub struct Exl3Mat {
    /// Strip-major exact-wire buffer (`u32[padded_rows/128][cols/256][8][16][4*k2]`, 16B-aligned).
    pub wire: BufferView,
    /// Input scale/sign vector (`f16[cols]`, 16B-aligned).
    pub su: BufferView,
    /// Output scale/sign vector (`f16[padded_rows]`, 16B-aligned).
    pub sv: BufferView,
    pub rate: Exl3Rate,
    /// Logical unpadded output row count (e.g. `202048` for `lm_head`). Stores clamp to `row < rows`.
    pub rows: u32,
    /// Padded wire row count (multiple of 128, e.g. `202112` for `lm_head`).
    pub padded_rows: u32,
    /// Physical padded input column count (multiple of 256).
    pub cols: u32,
    /// Logical unpadded input column count (`<= cols`, `0` or `== cols` means unpadded).
    /// Columns in `[logical_cols, cols)` are zero-padded during `exl3_had128_in_{f32,f16}`.
    pub logical_cols: u32,
    /// Output destination buffer (`f32[n_tok][out_stride]`).
    pub out: BufferView,
    /// Stride between consecutive token rows in `out` (in `f32` elements, `>= rows`).
    pub out_stride: u32,
}

impl Exl3Mat {
    /// Constructs an `Exl3Mat` with `padded_rows = rows.next_multiple_of(128)` and `logical_cols = cols`.
    pub fn new(
        wire: BufferView,
        su: BufferView,
        sv: BufferView,
        rate: Exl3Rate,
        rows: u32,
        cols: u32,
        out: BufferView,
        out_stride: u32,
    ) -> Self {
        Self {
            wire,
            su,
            sv,
            rate,
            rows,
            padded_rows: rows.next_multiple_of(EXL3_ROWS),
            cols,
            logical_cols: cols,
            out,
            out_stride,
        }
    }

    #[inline]
    pub fn effective_logical_cols(&self) -> u32 {
        if self.logical_cols == 0 { self.cols } else { self.logical_cols }
    }

    #[inline]
    pub fn same_su(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.su.buffer, &other.su.buffer) && self.su.offset == other.su.offset
    }
}

/// Execution backend selector for EXL3 linear projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exl3Backend {
    /// Automatically choose the fastest verified backend for `(rate, rows, cols, n_tok)`.
    Auto,
    /// Metal 3.2 single-pass fused GEMV + FWHT128 + sv (`T=1..4`).
    Gemv,
    /// Metal 3.2 split-K GEMV + reduce/FWHT128 (`T=1`, high occupancy on small-row matrices).
    GemvSplitK,
    /// Metal 3.2 `simdgroup_half8x8` MMA GEMM (`T>=2`).
    Mma,
    /// Metal 4.0 Neural Accelerator tile-staged `matmul2d` (`exl3_nax_tile`, iOS/macOS 26.0+).
    NaxTile,
    /// Metal 4.0 Neural Accelerator direct register-decode `matmul2d` (`exl3_nax_reg`, iOS/macOS 26.2+).
    NaxReg,
}

// ---------------------------------------------------------------------------
// Params mirrored in shaders/exl3_trellis.metal & shaders/exl3_nax.metal
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Exl3HadInParams {
    cols: u32,
    n_tok: u32,
    n_tok_pad: u32,
    x_stride: u32,
    out_stride: u32,
    n_kb: u32,
    logical_cols: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Exl3LinearParams {
    rows: u32,
    padded_rows: u32,
    cols: u32,
    n_tok: u32,
    x_stride: u32,
    out_stride: u32,
    n_kb: u32,
    k_split: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Exl3GateUpParams {
    rows: u32,
    padded_rows: u32,
    cols: u32,
    n_tok: u32,
    x_stride: u32,
    out_stride: u32,
    n_kb: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Exl3LmHeadParams {
    logical_vocab: u32,
    padded_vocab: u32,
    cols: u32,
    n_tok: u32,
    x_stride: u32,
    n_cand: u32,
    top_k: u32,
    n_kb: u32,
    logit_scale: f32,
    softcap: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Exl3EmbedParams {
    vocab_size: u32,
    hidden_size: u32,
    row_bytes: u32,
    n_tok: u32,
    out_stride: u32,
    n_blocks: u32,
    _pad0: u32,
    _pad1: u32,
}

fn invalid(msg: impl Into<String>) -> MetalError {
    MetalError::InvalidParams(msg.into())
}

fn check_mat(op: &str, m: &Exl3Mat) -> Result<(), MetalError> {
    if m.rows == 0 || m.padded_rows < m.rows || !m.padded_rows.is_multiple_of(EXL3_ROWS) {
        return Err(invalid(format!(
            "{op}: invalid rows={} padded_rows={} (padded_rows must be >= rows and multiple of 128)",
            m.rows, m.padded_rows
        )));
    }
    if m.cols == 0 || !m.cols.is_multiple_of(EXL3_CHUNK_K) {
        return Err(invalid(format!(
            "{op}: cols={} must be a positive multiple of 256",
            m.cols
        )));
    }
    let log_cols = m.effective_logical_cols();
    if log_cols == 0 || log_cols > m.cols {
        return Err(invalid(format!(
            "{op}: logical_cols={log_cols} out of range 1..={}",
            m.cols
        )));
    }
    if m.out_stride < m.rows {
        return Err(invalid(format!(
            "{op}: out_stride={} < rows={}",
            m.out_stride, m.rows
        )));
    }
    let need_wire = m.rate.wire_bytes(m.padded_rows, m.cols);
    if m.wire.len < need_wire || !m.wire.offset.is_multiple_of(16) {
        return Err(invalid(format!(
            "{op}: wire len={} (need {need_wire}) offset={} (need 16B aligned)",
            m.wire.len, m.wire.offset
        )));
    }
    if m.su.len < m.cols as usize * 2 || !m.su.offset.is_multiple_of(8) {
        return Err(invalid(format!(
            "{op}: su len={} (need {}) offset={} (need 8B aligned)",
            m.su.len,
            m.cols as usize * 2,
            m.su.offset
        )));
    }
    if m.sv.len < m.padded_rows as usize * 2 || !m.sv.offset.is_multiple_of(8) {
        return Err(invalid(format!(
            "{op}: sv len={} (need {}) offset={} (need 8B aligned)",
            m.sv.len,
            m.padded_rows as usize * 2,
            m.sv.offset
        )));
    }
    Ok(())
}

fn check_x(op: &str, x: &BufferView, x_stride: u32, cols: u32, n_tok: u32) -> Result<(), MetalError> {
    if n_tok == 0 || x_stride < cols || !x_stride.is_multiple_of(4) || !x.offset.is_multiple_of(16) {
        return Err(invalid(format!(
            "{op}: invalid x (n_tok={n_tok}, x_stride={x_stride}, cols={cols}, offset={})",
            x.offset
        )));
    }
    let need = ((n_tok as usize - 1) * x_stride as usize + cols as usize) * 4;
    if x.len < need {
        return Err(invalid(format!("{op}: x len={} < need {need}", x.len)));
    }
    Ok(())
}

fn exl3_key(suite: ShaderSuite, fn_name: &'static str, k2: u32, k2_2: u32, n_tok: u32) -> PipelineKey {
    PipelineKey {
        suite,
        fn_name,
        n_tok,
        fc0_override: Some(k2),
        fc5_override: Some(k2_2),
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------
// Metal 4.0 Neural Accelerator Kernels (`Exl3Nax`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NaxVariant {
    Tile,
    Reg,
}

/// Startup-verified Metal 4.0 Neural Accelerator kernels for EXL3 (`Apple10+`: M5/M6, A19 Pro).
#[derive(Clone, Debug)]
pub struct Exl3Nax {
    cache: Arc<PipelineCache>,
    tile_rates: Vec<Exl3Rate>,
    reg_rates: Vec<Exl3Rate>,
    use_reg: bool,
    why: String,
}

impl Exl3Nax {
    /// Returns `Some(reason)` when the current device/OS cannot run Metal 4 NAX at all.
    pub fn blocked(device: &MetalDevice) -> Option<&'static str> {
        if !cfg!(all(target_arch = "aarch64", not(target_abi = "sim"))) {
            return Some("not an Apple silicon device");
        }
        if !objc2::available!(macos = 26.0, ios = 26.0) {
            return Some("needs OS 26");
        }
        if !device.raw().supportsFamily(MTLGPUFamily::Apple10) {
            return Some("no neural accelerators in this GPU");
        }
        None
    }

    /// Probes and verifies `exl3_nax_tile` (26.0+) and `exl3_nax_reg` (26.2+) across all 6 EXL3
    /// rates against the exact CPU reference.
    pub fn detect(cache: Arc<PipelineCache>, tile_only: bool) -> Result<Self, String> {
        Self::detect_rates(cache, &Exl3Rate::ALL, tile_only)
    }

    /// Probes and verifies a specific subset of EXL3 rates.
    pub fn detect_rates(
        cache: Arc<PipelineCache>,
        rates: &[Exl3Rate],
        tile_only: bool,
    ) -> Result<Self, String> {
        if let Some(why) = Self::blocked(cache.device()) {
            return Err(why.to_string());
        }
        let use_reg = !tile_only && objc2::available!(macos = 26.2, ios = 26.2);
        let mut s = Self {
            cache,
            tile_rates: Vec::new(),
            reg_rates: Vec::new(),
            use_reg,
            why: "no EXL3 rates passed NAX check".into(),
        };
        for &rate in rates {
            if s.passes(NaxVariant::Tile, rate) {
                s.tile_rates.push(rate);
                if s.use_reg && s.passes(NaxVariant::Reg, rate) {
                    s.reg_rates.push(rate);
                }
            }
        }
        if s.tile_rates.is_empty() {
            Err(s.why)
        } else {
            Ok(s)
        }
    }

    /// Number of verified rates on `(exl3_nax_tile, exl3_nax_reg)`.
    pub fn n_rates(&self) -> (usize, usize) {
        (self.tile_rates.len(), self.reg_rates.len())
    }

    pub fn supports_tile(&self, rate: Exl3Rate) -> bool {
        self.tile_rates.contains(&rate)
    }

    pub fn supports_reg(&self, rate: Exl3Rate) -> bool {
        self.reg_rates.contains(&rate)
    }

    /// Whether `Exl3Nax` should take `(rate, padded_rows, cols, n_tok)` over Metal 3.2 kernels.
    pub fn takes(&self, rate: Exl3Rate, padded_rows: u32, cols: u32, n_tok: u32) -> bool {
        if n_tok < 5 || !padded_rows.is_multiple_of(EXL3_ROWS) || !cols.is_multiple_of(EXL3_CHUNK_K) {
            return false;
        }
        if self.reg_rates.contains(&rate) {
            true
        } else {
            n_tok >= 16 && self.tile_rates.contains(&rate)
        }
    }

    fn m_span(n_tok: u32, use_reg: bool) -> u32 {
        let max_m = if use_reg {
            static MAX_M: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
            *MAX_M.get_or_init(|| {
                std::env::var("LOOPY_EXL3_NAX_MAX_M")
                    .ok()
                    .and_then(|v| v.trim().parse::<u32>().ok())
                    .filter(|&m| matches!(m, 16 | 32 | 64))
                    .unwrap_or(64)
            })
        } else {
            32
        };
        if n_tok <= 8 {
            8
        } else if n_tok <= 16 || max_m <= 16 {
            16
        } else if n_tok <= 32 || max_m <= 32 {
            32
        } else {
            64
        }
    }

    /// Encodes `exl3_nax_tile` or `exl3_nax_reg` given pre-staged `x_rot_h` + `x_pow2`.
    pub fn encode_linear(
        &self,
        cmd: &CommandBatch<'_>,
        mat: &Exl3Mat,
        x_rot_h: &BufferView,
        x_pow2: &BufferView,
        n_tok: u32,
        prefer_reg: bool,
    ) -> Result<(), MetalError> {
        let use_reg = prefer_reg && self.reg_rates.contains(&mat.rate);
        if !use_reg && !self.tile_rates.contains(&mat.rate) {
            return Err(invalid(format!("Exl3Nax: rate {:?} not verified", mat.rate)));
        }
        let m_span = Self::m_span(n_tok, use_reg);
        let (suite, fn_name) = if use_reg {
            (ShaderSuite::Exl3NaxReg, "exl3_nax_reg")
        } else {
            (ShaderSuite::Exl3NaxTile, "exl3_nax_tile")
        };
        let pso = self.cache.get_pipeline(exl3_key(suite, fn_name, mat.rate.k2(), 0, m_span))?;
        if pso.threadExecutionWidth() != 32 || pso.maxTotalThreadsPerThreadgroup() < 256 {
            return Err(invalid(format!("{fn_name} requires 8 simdgroups of 32")));
        }
        let p = Exl3LinearParams {
            rows: mat.rows,
            padded_rows: mat.padded_rows,
            cols: mat.cols,
            n_tok,
            x_stride: mat.cols,
            out_stride: mat.out_stride,
            n_kb: mat.cols / EXL3_CHUNK_K,
            k_split: 1,
        };
        cmd.set_pipeline(&pso);
        cmd.set_view(0, &mat.wire);
        cmd.set_view(1, &mat.sv);
        cmd.set_view(2, x_rot_h);
        cmd.set_view(3, x_pow2);
        cmd.set_view(4, &mat.out);
        cmd.set_bytes(5, &p);
        let tg_bytes = if use_reg {
            m_span.min(32) as usize * 128 * 4
        } else {
            (8 * 16 * 72 * 2).max(m_span as usize * 128 * 4)
        };
        cmd.set_threadgroup_memory(0, tg_bytes);
        cmd.dispatch_threadgroups([mat.padded_rows / EXL3_ROWS, n_tok.div_ceil(m_span), 1], [256, 1, 1]);
        Ok(())
    }

    /// Encodes fused `silu(gate @ x) * (up @ x)` on `exl3_nax_reg` given pre-staged FP16 rotations.
    /// Supports `M_TILE in {8, 16, 32, 64}` (`<= 24 KB` TG memory via `half` `yg_h_tg` + sliced `work_tg`).
    pub fn encode_gate_up_swiglu(
        &self,
        cmd: &CommandBatch<'_>,
        gate: &Exl3Mat,
        x_rot_gate_h: &BufferView,
        x_pow2_gate: &BufferView,
        up: &Exl3Mat,
        x_rot_up_h: &BufferView,
        x_pow2_up: &BufferView,
        out: &BufferView,
        out_stride: u32,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        if !(self.reg_rates.contains(&gate.rate) && self.reg_rates.contains(&up.rate)) {
            return Err(invalid(format!(
                "Exl3Nax::encode_gate_up_swiglu: rates {:?}/{:?} not verified on reg",
                gate.rate, up.rate
            )));
        }
        // Default `gate_up_swiglu` to `m_span <= 32` (full FP32 `yg_f_tg` within 24 KB <= 32 KB TG)
        // for 100% bitwise greedy parity across 3K+ long-context prompts; opt into `M=64` FP16
        // `yg_h_tg` with `LOOPY_EXL3_NAX_GU_M64=1`. (`encode_linear` uses full FP32 `M=64` directly.)
        let gu_m64 = matches!(
            std::env::var("LOOPY_EXL3_NAX_GU_M64").ok().as_deref().map(str::trim),
            Some("1" | "true" | "on")
        );
        let m_span = if gu_m64 {
            Self::m_span(n_tok, true)
        } else {
            Self::m_span(n_tok, true).min(32)
        };
        let pso = self.cache.get_pipeline(exl3_key(
            ShaderSuite::Exl3NaxReg,
            "exl3_nax_reg_gate_up_swiglu",
            gate.rate.k2(),
            up.rate.k2(),
            m_span,
        ))?;
        let p = Exl3GateUpParams {
            rows: gate.rows,
            padded_rows: gate.padded_rows,
            cols: gate.cols,
            n_tok,
            x_stride: gate.cols,
            out_stride,
            n_kb: gate.cols / EXL3_CHUNK_K,
            _pad0: 0,
        };
        let tg_yg_bytes = if m_span <= 32 {
            m_span as usize * 128 * 4
        } else {
            m_span as usize * 128 * 2
        };
        let tg_work_f32 = m_span.min(16) as usize * 128 * 4;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, &gate.wire);
        cmd.set_view(1, &gate.sv);
        cmd.set_view(2, x_rot_gate_h);
        cmd.set_view(3, x_pow2_gate);
        cmd.set_view(4, &up.wire);
        cmd.set_view(5, &up.sv);
        cmd.set_view(6, x_rot_up_h);
        cmd.set_view(7, x_pow2_up);
        cmd.set_view(8, out);
        cmd.set_bytes(9, &p);
        cmd.set_threadgroup_memory(0, tg_yg_bytes);
        cmd.set_threadgroup_memory(1, tg_work_f32);
        cmd.dispatch_threadgroups(
            [gate.padded_rows / EXL3_ROWS, n_tok.div_ceil(m_span), 1],
            [256, 1, 1],
        );
        Ok(())
    }

    fn passes(&mut self, variant: NaxVariant, rate: Exl3Rate) -> bool {
        match self.check(variant, rate) {
            Ok(e) if e <= NAX_MAX_CHECK_ERR => true,
            Ok(e) => {
                self.why = format!("{variant:?} {:?} off by {e:.2e}", rate);
                false
            }
            Err(MetalError::ShaderCompile { library, message }) => {
                self.why = format!("{library}: {message}");
                false
            }
            Err(e) => {
                self.why = e.to_string();
                false
            }
        }
    }

    fn check(&self, variant: NaxVariant, rate: Exl3Rate) -> Result<f64, MetalError> {
        const ROWS: u32 = 256;
        const COLS: u32 = 512;
        const MAX_T: u32 = 64;

        let mut s = 0x05EE_DE13_u64 ^ (rate.k2() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut next = || -> u64 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let wire_words = rate.wire_bytes(ROWS, COLS) / 4;
        let wire: Vec<u32> = (0..wire_words).map(|_| next() as u32).collect();
        let su: Vec<f16> = (0..COLS)
            .map(|_| {
                let sign = if next() & 1 == 0 { 1.0f32 } else { -1.0f32 };
                f16::from_f32(sign * (0.004 + (next() % 1000) as f32 * 5e-6))
            })
            .collect();
        let sv: Vec<f16> = (0..ROWS)
            .map(|_| {
                let sign = if next() & 1 == 0 { 1.0f32 } else { -1.0f32 };
                f16::from_f32(sign * (0.8 + (next() % 1000) as f32 * 0.002))
            })
            .collect();
        let x: Vec<f32> = (0..MAX_T * COLS)
            .map(|_| (next() % 2001) as f32 / 1000.0 - 1.0)
            .collect();

        let dev = self.cache.device();
        let wire_buf = dev.alloc_shared_init(&wire, None)?.full_view();
        let su_buf = dev.alloc_shared_init(&su, None)?.full_view();
        let sv_buf = dev.alloc_shared_init(&sv, None)?.full_view();
        let x_buf = dev.alloc_shared_init(&x, None)?.full_view();
        let scratch = dev
            .alloc_private(Exl3Kernels::x_rot_scratch_bytes(COLS, MAX_T), None)?
            .full_view();
        let out_buf = dev.alloc_shared_zeroed(MAX_T as usize * ROWS as usize * 4, None)?;

        let kernels = Exl3Kernels::new(self.cache.clone());
        let mat = Exl3Mat::new(
            wire_buf,
            su_buf,
            sv_buf,
            rate,
            ROWS,
            COLS,
            out_buf.full_view(),
            ROWS,
        );

        let mut worst = 0.0f64;
        let use_reg = variant == NaxVariant::Reg;
        let test_nts: &[u32] = if use_reg { &[8, 16, 32, 64] } else { &[8, 16, 32] };
        for &nt in test_nts {
            out_buf.zero();
            let (xh, xp) = kernels.f16_plane_views(&scratch, COLS, nt, 0)?;
            let cmd = CommandBatch::begin(dev, None, Some("exl3_nax_check"))?;
            kernels.had128_in_f16(&cmd, &x_buf, &mat.su, &xh, &xp, COLS, COLS, nt)?;
            cmd.memory_barrier_buffers();
            // Temporarily call encode directly via pipeline (self doesn't have rate in vec yet).
            let m_span = Self::m_span(nt, use_reg);
            let (suite, fn_name) = if use_reg {
                (ShaderSuite::Exl3NaxReg, "exl3_nax_reg")
            } else {
                (ShaderSuite::Exl3NaxTile, "exl3_nax_tile")
            };
            let pso = self.cache.get_pipeline(exl3_key(suite, fn_name, rate.k2(), 0, m_span))?;
            let p = Exl3LinearParams {
                rows: ROWS,
                padded_rows: ROWS,
                cols: COLS,
                n_tok: nt,
                x_stride: COLS,
                out_stride: ROWS,
                n_kb: COLS / EXL3_CHUNK_K,
                k_split: 1,
            };
            cmd.set_pipeline(&pso);
            cmd.set_view(0, &mat.wire);
            cmd.set_view(1, &mat.sv);
            cmd.set_view(2, &xh);
            cmd.set_view(3, &xp);
            cmd.set_view(4, &mat.out);
            cmd.set_bytes(5, &p);
            let tg_bytes = if use_reg {
                m_span.min(32) as usize * 128 * 4
            } else {
                (8 * 16 * 72 * 2).max(m_span as usize * 128 * 4)
            };
            cmd.set_threadgroup_memory(0, tg_bytes);
            cmd.dispatch_threadgroups([ROWS / EXL3_ROWS, nt.div_ceil(m_span), 1], [256, 1, 1]);
            cmd.commit_and_wait()?;

            let got = out_buf.read_vec::<f32>(nt as usize * ROWS as usize);
            let want = cpu_exl3_gemm_f64(&wire, &su, &sv, rate, ROWS as usize, COLS as usize, &x, nt as usize);
            worst = worst.max(rel_rms_err(&got, &want));
        }
        Ok(worst)
    }
}

// ---------------------------------------------------------------------------
// Main EXL3 Kernel Wrapper (`Exl3Kernels`)
// ---------------------------------------------------------------------------

/// Metal 3.2 + optional Metal 4 NAX compute kernel wrapper for EXL3 trellis models
/// (`Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR`).
#[derive(Clone, Debug)]
pub struct Exl3Kernels {
    pub cache: Arc<PipelineCache>,
    pub nax: Option<Arc<Exl3Nax>>,
}

impl Exl3Kernels {
    pub fn new(cache: Arc<PipelineCache>) -> Self {
        Self { cache, nax: None }
    }

    pub fn with_nax(mut self, nax: Option<Arc<Exl3Nax>>) -> Self {
        self.nax = nax;
        self
    }

    /// Detects and attaches verified Metal 4 NAX kernels if available on this GPU/OS.
    pub fn detect_and_attach_nax(&mut self, tile_only: bool) -> Result<(usize, usize), String> {
        let nax = Exl3Nax::detect(self.cache.clone(), tile_only)?;
        let counts = nax.n_rates();
        self.nax = Some(Arc::new(nax));
        Ok(counts)
    }

    #[inline]
    fn f16_tok_pad(n_tok: u32) -> u32 {
        let nt = n_tok.max(1);
        if nt <= 32 {
            nt.next_multiple_of(32)
        } else {
            nt.next_multiple_of(64)
        }
    }

    /// Required byte size of the shared `x_rot_scratch` buffer for projections up to
    /// `(max_cols, max_tok)`. Covers:
    /// - 4 FP16 staged rotation planes + per-256-K `x_pow2` (for concurrent 3-matrix QKV /
    ///   4-matrix QKVG MMA/NAX without inter-projection barriers, plus fused `gate_up_swiglu`)
    /// - 4 FP32 rotation planes (for concurrent Q/K/V/Gate `T<=4` GEMV without inter-projection barriers)
    /// - Split-K partial buffer for small-row `T=1` projections.
    pub fn x_rot_scratch_bytes(max_cols: u32, max_tok: u32) -> usize {
        let cols = max_cols.max(EXL3_CHUNK_K).next_multiple_of(EXL3_CHUNK_K) as usize;
        let n_tok = max_tok.max(1) as usize;
        let n_tok_pad = Self::f16_tok_pad(max_tok) as usize;
        let n_kb = cols.div_ceil(EXL3_CHUNK_K as usize);

        let f16_plane = align_up(n_tok_pad * cols * 2, 256) + align_up(n_tok_pad * n_kb * 4, 256);
        let quad_f16 = 4 * f16_plane;
        let f32_single = align_up(n_tok * cols * 4, 256);
        let f32_quad_small = 4 * align_up(n_tok.min(4) * cols * 4, 256) + SPLITK_SCRATCH_CAP_BYTES;
        quad_f16.max(f32_single).max(f32_quad_small)
    }

    /// Required byte size of the argmax stage-1 partial scratch buffer for `lm_head_argmax`.
    pub fn lm_head_argmax_scratch_bytes(padded_vocab: u32, max_tok: u32) -> usize {
        let n_rb = (padded_vocab / EXL3_ROWS) as usize;
        let each = align_up(n_rb * max_tok.max(1) as usize * 4, 256);
        2 * each
    }

    /// Required byte size of the scratch buffer for `lm_head_shortlist_filtered`
    /// (holds `filt_ids`, `unique_rbs`, and `filt_logits`, 3 planes of `max_tok * top_m * 4` B).
    pub fn shortlist_filter_scratch_bytes(max_tok: u32, top_m: u32) -> usize {
        let each = align_up(max_tok.max(1) as usize * top_m.clamp(1, 256) as usize * 4, 256);
        3 * each
    }

    fn f16_plane_views(
        &self,
        scratch: &BufferView,
        cols: u32,
        n_tok: u32,
        plane: usize,
    ) -> Result<(BufferView, BufferView), MetalError> {
        let n_tok_pad = Self::f16_tok_pad(n_tok) as usize;
        let n_kb = (cols / EXL3_CHUNK_K) as usize;
        let h_bytes = align_up(n_tok_pad * cols as usize * 2, 256);
        let p_bytes = align_up(n_tok_pad * n_kb * 4, 256);
        let plane_stride = h_bytes + p_bytes;
        let base = plane * plane_stride;
        if scratch.len < base + plane_stride {
            return Err(invalid(format!(
                "x_rot_scratch len={} < need {} for f16 plane {plane}",
                scratch.len,
                base + plane_stride
            )));
        }
        Ok((
            scratch.slice(base, h_bytes),
            scratch.slice(base + h_bytes, p_bytes),
        ))
    }

    /// Computes `x_rot_f32[t, k] = H_128(x[t, k] * su[k])` into `x_rot_f32` (`f32[n_tok][cols]`).
    pub fn had128_in_f32(
        &self,
        cmd: &CommandBatch<'_>,
        x: &BufferView,
        su: &BufferView,
        x_rot_f32: &BufferView,
        cols: u32,
        x_stride: u32,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        self.had128_in_f32_clamped(cmd, x, su, x_rot_f32, cols, cols, x_stride, n_tok)
    }

    fn had128_in_f32_clamped(
        &self,
        cmd: &CommandBatch<'_>,
        x: &BufferView,
        su: &BufferView,
        x_rot_f32: &BufferView,
        cols: u32,
        logical_cols: u32,
        x_stride: u32,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        check_x("had128_in_f32", x, x_stride, logical_cols, n_tok)?;
        if !cols.is_multiple_of(EXL3_CHUNK_K) {
            return Err(invalid(format!("had128_in_f32: cols={cols} not multiple of 256")));
        }
        let pso = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::Exl3Trellis,
            "exl3_had128_in_f32",
        ))?;
        let p = Exl3HadInParams {
            cols,
            n_tok,
            n_tok_pad: n_tok,
            x_stride,
            out_stride: cols,
            n_kb: cols / EXL3_CHUNK_K,
            logical_cols,
            _pad1: 0,
        };
        cmd.set_pipeline(&pso);
        cmd.set_view(0, x);
        cmd.set_view(1, su);
        cmd.set_view(2, x_rot_f32);
        cmd.set_bytes(3, &p);
        let n_blk128 = cols / EXL3_ROWS;
        cmd.dispatch_threadgroups([n_blk128.div_ceil(4), n_tok, 1], [128, 1, 1]);
        Ok(())
    }

    /// Computes FP16 staged `x_rot_h[t, k]` + per-256-K exact power-of-2 `x_pow2[t, kb]`,
    /// zero-padding tokens in `[n_tok, n_tok.next_multiple_of(32))`.
    pub fn had128_in_f16(
        &self,
        cmd: &CommandBatch<'_>,
        x: &BufferView,
        su: &BufferView,
        x_rot_h: &BufferView,
        x_pow2: &BufferView,
        cols: u32,
        x_stride: u32,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        self.had128_in_f16_clamped(cmd, x, su, x_rot_h, x_pow2, cols, cols, x_stride, n_tok)
    }

    fn had128_in_f16_clamped(
        &self,
        cmd: &CommandBatch<'_>,
        x: &BufferView,
        su: &BufferView,
        x_rot_h: &BufferView,
        x_pow2: &BufferView,
        cols: u32,
        logical_cols: u32,
        x_stride: u32,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        check_x("had128_in_f16", x, x_stride, logical_cols, n_tok)?;
        if !cols.is_multiple_of(EXL3_CHUNK_K) {
            return Err(invalid(format!("had128_in_f16: cols={cols} not multiple of 256")));
        }
        let n_tok_pad = Self::f16_tok_pad(n_tok);
        let n_kb = cols / EXL3_CHUNK_K;
        let pso = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::Exl3Trellis,
            "exl3_had128_in_f16",
        ))?;
        let p = Exl3HadInParams {
            cols,
            n_tok,
            n_tok_pad,
            x_stride,
            out_stride: cols,
            n_kb,
            logical_cols,
            _pad1: 0,
        };
        cmd.set_pipeline(&pso);
        cmd.set_view(0, x);
        cmd.set_view(1, su);
        cmd.set_view(2, x_rot_h);
        cmd.set_view(3, x_pow2);
        cmd.set_bytes(4, &p);
        cmd.dispatch_threadgroups([n_kb.div_ceil(4), n_tok_pad, 1], [128, 1, 1]);
        Ok(())
    }

    fn choose_split_k(padded_rows: u32, cols: u32) -> u32 {
        let n_rb = padded_rows / EXL3_ROWS;
        let n_kb = cols / EXL3_CHUNK_K;
        // Split-K when n_rb < 128 so wide Apple Silicon GPUs (e.g. M5/M6) maintain full core
        // occupancy and avoid wave-tail stalls on medium/small matrices (e.g. 256..6656 rows).
        let max_ks_mem = (SPLITK_SCRATCH_CAP_BYTES / (padded_rows as usize * 4)) as u32;
        if n_rb >= 128 || max_ks_mem < 2 || n_kb < 4 {
            return 1;
        }
        let mut ks = 1u32;
        while ks * 2 <= 8 && ks * 2 <= max_ks_mem && ks * 2 <= n_kb && n_rb * ks < 128 {
            ks *= 2;
        }
        ks
    }

    fn resolve_backend(&self, mat: &Exl3Mat, n_tok: u32, backend: Exl3Backend) -> Exl3Backend {
        if backend != Exl3Backend::Auto {
            return backend;
        }
        if n_tok == 1 {
            if Self::choose_split_k(mat.padded_rows, mat.cols) > 1 {
                Exl3Backend::GemvSplitK
            } else {
                Exl3Backend::Gemv
            }
        } else if n_tok <= 4 {
            Exl3Backend::Gemv
        } else if let Some(ref nax) = self.nax {
            if nax.supports_reg(mat.rate) {
                Exl3Backend::NaxReg
            } else if n_tok >= 16 && nax.supports_tile(mat.rate) {
                Exl3Backend::NaxTile
            } else {
                Exl3Backend::Mma
            }
        } else {
            Exl3Backend::Mma
        }
    }

    /// Runs `out = H_128(hatW @ H_128(x * su)) * sv` using the fastest verified backend.
    pub fn linear(
        &self,
        cmd: &CommandBatch<'_>,
        mat: &Exl3Mat,
        x: &BufferView,
        x_rot_scratch: &BufferView,
        x_stride: u32,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        self.linear_explicit(cmd, mat, x, x_rot_scratch, x_stride, n_tok, Exl3Backend::Auto)
    }

    /// Runs `out = H_128(hatW @ H_128(x * su)) * sv` with an explicit backend override.
    pub fn linear_explicit(
        &self,
        cmd: &CommandBatch<'_>,
        mat: &Exl3Mat,
        x: &BufferView,
        x_rot_scratch: &BufferView,
        x_stride: u32,
        n_tok: u32,
        backend: Exl3Backend,
    ) -> Result<(), MetalError> {
        check_mat("exl3_linear", mat)?;
        let log_cols = mat.effective_logical_cols();
        check_x("exl3_linear", x, x_stride, log_cols, n_tok)?;
        let chosen = self.resolve_backend(mat, n_tok, backend);
        match chosen {
            Exl3Backend::Gemv => {
                let x_rot_bytes = align_up(n_tok as usize * mat.cols as usize * 4, 256);
                if x_rot_scratch.len < x_rot_bytes {
                    return Err(invalid(format!(
                        "exl3_linear(Gemv): x_rot_scratch len={} < need {x_rot_bytes}",
                        x_rot_scratch.len
                    )));
                }
                let x_rot = x_rot_scratch.slice(0, x_rot_bytes);
                self.had128_in_f32_clamped(cmd, x, &mat.su, &x_rot, mat.cols, log_cols, x_stride, n_tok)?;
                cmd.memory_barrier_buffers();
                self.encode_gemv_with_xrot(cmd, mat, &x_rot, n_tok)
            }
            Exl3Backend::GemvSplitK => {
                if n_tok != 1 {
                    return self.linear_explicit(cmd, mat, x, x_rot_scratch, x_stride, n_tok, Exl3Backend::Gemv);
                }
                let ks = Self::choose_split_k(mat.padded_rows, mat.cols).max(2).min(mat.cols / EXL3_CHUNK_K);
                let x_rot_bytes = align_up(mat.cols as usize * 4, 256);
                let part_bytes = align_up(ks as usize * mat.padded_rows as usize * 4, 256);
                if x_rot_scratch.len < x_rot_bytes + part_bytes {
                    return self.linear_explicit(cmd, mat, x, x_rot_scratch, x_stride, n_tok, Exl3Backend::Gemv);
                }
                let x_rot = x_rot_scratch.slice(0, x_rot_bytes);
                let partials = x_rot_scratch.slice(x_rot_bytes, part_bytes);
                self.had128_in_f32_clamped(cmd, x, &mat.su, &x_rot, mat.cols, log_cols, x_stride, 1)?;
                cmd.memory_barrier_buffers();
                self.encode_gemv_splitk_with_xrot(cmd, mat, &x_rot, &partials, ks)
            }
            Exl3Backend::Mma => {
                let (xh, xp) = self.f16_plane_views(x_rot_scratch, mat.cols, n_tok, 0)?;
                self.had128_in_f16_clamped(cmd, x, &mat.su, &xh, &xp, mat.cols, log_cols, x_stride, n_tok)?;
                cmd.memory_barrier_buffers();
                self.encode_mma_with_xrot(cmd, mat, &xh, &xp, n_tok)
            }
            Exl3Backend::NaxTile | Exl3Backend::NaxReg => {
                let nax = self
                    .nax
                    .as_ref()
                    .ok_or_else(|| invalid("Exl3Backend::Nax requested but Exl3Nax is not attached"))?;
                let (xh, xp) = self.f16_plane_views(x_rot_scratch, mat.cols, n_tok, 0)?;
                self.had128_in_f16_clamped(cmd, x, &mat.su, &xh, &xp, mat.cols, log_cols, x_stride, n_tok)?;
                cmd.memory_barrier_buffers();
                nax.encode_linear(cmd, mat, &xh, &xp, n_tok, chosen == Exl3Backend::NaxReg)
            }
            Exl3Backend::Auto => unreachable!(),
        }
    }

    /// Runs multiple EXL3 projections sharing input `x`.
    ///
    /// Deduplicates identical `(su.buffer, su.offset)` planes and batches all unique `H_128(x * su)`
    /// transforms into disjoint scratch slices followed by a single barrier and concurrent matrix
    /// dispatches whenever `x_rot_scratch` fits all planes simultaneously (e.g. Q/K/V/Gate at T=1..4,
    /// cutting 7-9 serialized barriers per layer down to 1-2!). Falls back cleanly to serialized
    /// execution if `x_rot_scratch` is smaller.
    pub fn linear_multi(
        &self,
        cmd: &CommandBatch<'_>,
        mats: &[Exl3Mat],
        x: &BufferView,
        x_rot_scratch: &BufferView,
        x_stride: u32,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        if mats.is_empty() {
            return Ok(());
        }
        if mats.len() == 1 {
            return self.linear(cmd, &mats[0], x, x_rot_scratch, x_stride, n_tok);
        }

        let mut backends = Vec::with_capacity(mats.len());
        for mat in mats {
            check_mat("exl3_linear_multi", mat)?;
            check_x("exl3_linear_multi", x, x_stride, mat.effective_logical_cols(), n_tok)?;
            backends.push(self.resolve_backend(mat, n_tok, Exl3Backend::Auto));
        }

        // Fast concurrent path for FP32 GEMV / SplitK multi-projection groups (e.g. Q/K/V/Gate at T<=4).
        let all_f32_gemv = backends
            .iter()
            .all(|b| matches!(b, Exl3Backend::Gemv | Exl3Backend::GemvSplitK));
        if all_f32_gemv {
            // Assign each unique (su_ptr, su_off, cols, log_cols) its own FP32 x_rot plane.
            let mut unique_keys: Vec<(usize, usize, u32, u32)> = Vec::with_capacity(mats.len());
            let mut plane_spans: Vec<(usize, usize)> = Vec::with_capacity(mats.len());
            let mut mat_plane: Vec<usize> = Vec::with_capacity(mats.len());
            let mut cursor = 0usize;
            for mat in mats {
                let key = (
                    Arc::as_ptr(&mat.su.buffer) as usize,
                    mat.su.offset,
                    mat.cols,
                    mat.effective_logical_cols(),
                );
                if let Some(idx) = unique_keys.iter().position(|k| *k == key) {
                    mat_plane.push(idx);
                } else {
                    let bytes = align_up(n_tok as usize * mat.cols as usize * 4, 256);
                    unique_keys.push(key);
                    plane_spans.push((cursor, bytes));
                    mat_plane.push(unique_keys.len() - 1);
                    cursor += bytes;
                }
            }
            // Reserve disjoint partial regions for split-K matrices only when the combined
            // concurrent multi-projection grid doesn't already saturate the GPU (>= 128 TGs).
            let total_n_rb: u32 = mats.iter().map(|m| m.padded_rows / EXL3_ROWS).sum();
            let use_splitk_in_group = total_n_rb < 128;
            let mut splitk_specs: Vec<Option<(u32, usize, usize)>> = vec![None; mats.len()];
            let mut any_splitk = false;
            if use_splitk_in_group {
                for (i, (mat, &b)) in mats.iter().zip(backends.iter()).enumerate() {
                    if b == Exl3Backend::GemvSplitK && n_tok == 1 {
                        let ks = Self::choose_split_k(mat.padded_rows, mat.cols)
                            .max(2)
                            .min(mat.cols / EXL3_CHUNK_K);
                        let part_bytes = align_up(ks as usize * mat.padded_rows as usize * 4, 256);
                        splitk_specs[i] = Some((ks, cursor, part_bytes));
                        cursor += part_bytes;
                        any_splitk = true;
                    }
                }
            }
            if cursor <= x_rot_scratch.len {
                // Phase 1: launch all unique `had128_in_f32` transforms concurrently.
                let mut launched = vec![false; unique_keys.len()];
                for (i, mat) in mats.iter().enumerate() {
                    let pi = mat_plane[i];
                    if !launched[pi] {
                        launched[pi] = true;
                        let (off, len) = plane_spans[pi];
                        let xr = x_rot_scratch.slice(off, len);
                        self.had128_in_f32_clamped(
                            cmd,
                            x,
                            &mat.su,
                            &xr,
                            mat.cols,
                            mat.effective_logical_cols(),
                            x_stride,
                            n_tok,
                        )?;
                    }
                }
                cmd.memory_barrier_buffers();

                // Phase 2: launch all GEMV and split-K stage-1 kernels concurrently!
                for (i, mat) in mats.iter().enumerate() {
                    let (off, len) = plane_spans[mat_plane[i]];
                    let xr = x_rot_scratch.slice(off, len);
                    if let Some((ks, p_off, p_len)) = splitk_specs[i] {
                        let partials = x_rot_scratch.slice(p_off, p_len);
                        self.encode_gemv_splitk_s1(cmd, mat, &xr, &partials, ks)?;
                    } else {
                        self.encode_gemv_with_xrot(cmd, mat, &xr, n_tok)?;
                    }
                }
                // Phase 3: if any matrix used split-K, single barrier + concurrent stage-2 reductions.
                if any_splitk {
                    cmd.memory_barrier_buffers();
                    for (i, mat) in mats.iter().enumerate() {
                        if let Some((ks, p_off, p_len)) = splitk_specs[i] {
                            let partials = x_rot_scratch.slice(p_off, p_len);
                            self.encode_gemv_splitk_s2(cmd, mat, &partials, ks)?;
                        }
                    }
                }
                return Ok(());
            }
        }

        // Fast concurrent path for FP16 MMA / NAX multi-projection groups (e.g. Q/K/V/Gate at T>=5).
        let all_f16 = backends
            .iter()
            .all(|b| matches!(b, Exl3Backend::Mma | Exl3Backend::NaxTile | Exl3Backend::NaxReg));
        if all_f16 {
            let n_tok_pad = Self::f16_tok_pad(n_tok) as usize;
            let mut unique_keys: Vec<(usize, usize, u32, u32)> = Vec::with_capacity(mats.len());
            let mut plane_views: Vec<(BufferView, BufferView)> = Vec::with_capacity(mats.len());
            let mut mat_plane: Vec<usize> = Vec::with_capacity(mats.len());
            let mut cursor = 0usize;
            for mat in mats {
                let key = (
                    Arc::as_ptr(&mat.su.buffer) as usize,
                    mat.su.offset,
                    mat.cols,
                    mat.effective_logical_cols(),
                );
                if let Some(idx) = unique_keys.iter().position(|k| *k == key) {
                    mat_plane.push(idx);
                } else {
                    let n_kb = (mat.cols / EXL3_CHUNK_K) as usize;
                    let h_bytes = align_up(n_tok_pad * mat.cols as usize * 2, 256);
                    let p_bytes = align_up(n_tok_pad * n_kb * 4, 256);
                    if cursor + h_bytes + p_bytes > x_rot_scratch.len {
                        cursor = usize::MAX;
                        break;
                    }
                    unique_keys.push(key);
                    plane_views.push((
                        x_rot_scratch.slice(cursor, h_bytes),
                        x_rot_scratch.slice(cursor + h_bytes, p_bytes),
                    ));
                    mat_plane.push(unique_keys.len() - 1);
                    cursor += h_bytes + p_bytes;
                }
            }
            if cursor <= x_rot_scratch.len {
                let mut launched = vec![false; unique_keys.len()];
                for (i, mat) in mats.iter().enumerate() {
                    let pi = mat_plane[i];
                    if !launched[pi] {
                        launched[pi] = true;
                        let (ref xh, ref xp) = plane_views[pi];
                        self.had128_in_f16_clamped(
                            cmd,
                            x,
                            &mat.su,
                            xh,
                            xp,
                            mat.cols,
                            mat.effective_logical_cols(),
                            x_stride,
                            n_tok,
                        )?;
                    }
                }
                cmd.memory_barrier_buffers();
                for (i, (mat, &chosen)) in mats.iter().zip(backends.iter()).enumerate() {
                    let (ref xh, ref xp) = plane_views[mat_plane[i]];
                    match chosen {
                        Exl3Backend::Mma => self.encode_mma_with_xrot(cmd, mat, xh, xp, n_tok)?,
                        Exl3Backend::NaxTile | Exl3Backend::NaxReg => {
                            let nax = self.nax.as_ref().unwrap();
                            nax.encode_linear(cmd, mat, xh, xp, n_tok, chosen == Exl3Backend::NaxReg)?;
                        }
                        _ => unreachable!(),
                    }
                }
                return Ok(());
            }
        }

        // General fallback when scratch buffer is smaller than the concurrent multi-plane budget.
        let mut last_su: Option<(usize, usize, bool, u32, u32)> = None;
        for (mat, &chosen) in mats.iter().zip(backends.iter()) {
            let log_cols = mat.effective_logical_cols();
            let is_f16 = matches!(chosen, Exl3Backend::Mma | Exl3Backend::NaxTile | Exl3Backend::NaxReg);
            let su_key = (
                Arc::as_ptr(&mat.su.buffer) as usize,
                mat.su.offset,
                is_f16,
                mat.cols,
                log_cols,
            );
            let reuse = last_su == Some(su_key);
            if !reuse {
                if last_su.is_some() {
                    cmd.memory_barrier_buffers();
                }
                if is_f16 {
                    let (xh, xp) = self.f16_plane_views(x_rot_scratch, mat.cols, n_tok, 0)?;
                    self.had128_in_f16_clamped(cmd, x, &mat.su, &xh, &xp, mat.cols, log_cols, x_stride, n_tok)?;
                } else {
                    let x_rot_bytes = align_up(n_tok as usize * mat.cols as usize * 4, 256);
                    let x_rot = x_rot_scratch.slice(0, x_rot_bytes);
                    self.had128_in_f32_clamped(cmd, x, &mat.su, &x_rot, mat.cols, log_cols, x_stride, n_tok)?;
                }
                cmd.memory_barrier_buffers();
                last_su = Some(su_key);
            }
            match chosen {
                Exl3Backend::Gemv => {
                    let x_rot = x_rot_scratch.slice(0, align_up(n_tok as usize * mat.cols as usize * 4, 256));
                    self.encode_gemv_with_xrot(cmd, mat, &x_rot, n_tok)?;
                }
                Exl3Backend::GemvSplitK => {
                    let ks = Self::choose_split_k(mat.padded_rows, mat.cols).max(2).min(mat.cols / EXL3_CHUNK_K);
                    let x_rot_bytes = align_up(mat.cols as usize * 4, 256);
                    let part_bytes = align_up(ks as usize * mat.padded_rows as usize * 4, 256);
                    let x_rot = x_rot_scratch.slice(0, x_rot_bytes);
                    if x_rot_scratch.len >= x_rot_bytes + part_bytes {
                        let partials = x_rot_scratch.slice(x_rot_bytes, part_bytes);
                        self.encode_gemv_splitk_with_xrot(cmd, mat, &x_rot, &partials, ks)?;
                        last_su = None;
                    } else {
                        self.encode_gemv_with_xrot(cmd, mat, &x_rot, 1)?;
                    }
                }
                Exl3Backend::Mma => {
                    let (xh, xp) = self.f16_plane_views(x_rot_scratch, mat.cols, n_tok, 0)?;
                    self.encode_mma_with_xrot(cmd, mat, &xh, &xp, n_tok)?;
                }
                Exl3Backend::NaxTile | Exl3Backend::NaxReg => {
                    let (xh, xp) = self.f16_plane_views(x_rot_scratch, mat.cols, n_tok, 0)?;
                    let nax = self.nax.as_ref().unwrap();
                    nax.encode_linear(cmd, mat, &xh, &xp, n_tok, chosen == Exl3Backend::NaxReg)?;
                }
                Exl3Backend::Auto => unreachable!(),
            }
        }
        Ok(())
    }

    fn encode_gemv_with_xrot(
        &self,
        cmd: &CommandBatch<'_>,
        mat: &Exl3Mat,
        x_rot_f32: &BufferView,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        let nt = if n_tok <= 1 {
            1u32
        } else if n_tok <= 2 {
            2u32
        } else {
            4u32
        };
        let pso = self.cache.get_pipeline(exl3_key(
            ShaderSuite::Exl3Trellis,
            "exl3_gemv",
            mat.rate.k2(),
            0,
            nt,
        ))?;
        let p = Exl3LinearParams {
            rows: mat.rows,
            padded_rows: mat.padded_rows,
            cols: mat.cols,
            n_tok,
            x_stride: mat.cols,
            out_stride: mat.out_stride,
            n_kb: mat.cols / EXL3_CHUNK_K,
            k_split: 1,
        };
        cmd.set_pipeline(&pso);
        cmd.set_view(0, &mat.wire);
        cmd.set_view(1, &mat.sv);
        cmd.set_view(2, x_rot_f32);
        cmd.set_view(3, &mat.out);
        cmd.set_bytes(4, &p);
        cmd.dispatch_threadgroups([mat.padded_rows / EXL3_ROWS, n_tok.div_ceil(nt), 1], [256, 1, 1]);
        Ok(())
    }

    fn encode_gemv_splitk_s1(
        &self,
        cmd: &CommandBatch<'_>,
        mat: &Exl3Mat,
        x_rot_f32: &BufferView,
        partials: &BufferView,
        k_split: u32,
    ) -> Result<(), MetalError> {
        let pso1 = self.cache.get_pipeline(exl3_key(
            ShaderSuite::Exl3Trellis,
            "exl3_gemv_splitk",
            mat.rate.k2(),
            0,
            1,
        ))?;
        let p = Exl3LinearParams {
            rows: mat.rows,
            padded_rows: mat.padded_rows,
            cols: mat.cols,
            n_tok: 1,
            x_stride: mat.cols,
            out_stride: mat.out_stride,
            n_kb: mat.cols / EXL3_CHUNK_K,
            k_split,
        };
        let n_rb = mat.padded_rows / EXL3_ROWS;
        cmd.set_pipeline(&pso1);
        cmd.set_view(0, &mat.wire);
        cmd.set_view(1, x_rot_f32);
        cmd.set_view(2, partials);
        cmd.set_bytes(3, &p);
        cmd.dispatch_threadgroups([n_rb, k_split, 1], [256, 1, 1]);
        Ok(())
    }

    fn encode_gemv_splitk_s2(
        &self,
        cmd: &CommandBatch<'_>,
        mat: &Exl3Mat,
        partials: &BufferView,
        k_split: u32,
    ) -> Result<(), MetalError> {
        let pso2 = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::Exl3Trellis,
            "exl3_splitk_reduce_had128_out",
        ))?;
        let p = Exl3LinearParams {
            rows: mat.rows,
            padded_rows: mat.padded_rows,
            cols: mat.cols,
            n_tok: 1,
            x_stride: mat.cols,
            out_stride: mat.out_stride,
            n_kb: mat.cols / EXL3_CHUNK_K,
            k_split,
        };
        let n_rb = mat.padded_rows / EXL3_ROWS;
        cmd.set_pipeline(&pso2);
        cmd.set_view(0, partials);
        cmd.set_view(1, &mat.sv);
        cmd.set_view(2, &mat.out);
        cmd.set_bytes(3, &p);
        cmd.dispatch_threadgroups([n_rb.div_ceil(4), 1, 1], [128, 1, 1]);
        Ok(())
    }

    fn encode_gemv_splitk_with_xrot(
        &self,
        cmd: &CommandBatch<'_>,
        mat: &Exl3Mat,
        x_rot_f32: &BufferView,
        partials: &BufferView,
        k_split: u32,
    ) -> Result<(), MetalError> {
        self.encode_gemv_splitk_s1(cmd, mat, x_rot_f32, partials, k_split)?;
        cmd.memory_barrier_buffers();
        self.encode_gemv_splitk_s2(cmd, mat, partials, k_split)
    }

    fn encode_mma_with_xrot(
        &self,
        cmd: &CommandBatch<'_>,
        mat: &Exl3Mat,
        x_rot_h: &BufferView,
        x_pow2: &BufferView,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        let tm = if n_tok <= 8 {
            8u32
        } else if n_tok <= 16 {
            16u32
        } else {
            32u32
        };
        let pso = self.cache.get_pipeline(exl3_key(
            ShaderSuite::Exl3Trellis,
            "exl3_gemm_mma",
            mat.rate.k2(),
            0,
            tm,
        ))?;
        let p = Exl3LinearParams {
            rows: mat.rows,
            padded_rows: mat.padded_rows,
            cols: mat.cols,
            n_tok,
            x_stride: mat.cols,
            out_stride: mat.out_stride,
            n_kb: mat.cols / EXL3_CHUNK_K,
            k_split: 1,
        };
        cmd.set_pipeline(&pso);
        cmd.set_view(0, &mat.wire);
        cmd.set_view(1, &mat.sv);
        cmd.set_view(2, x_rot_h);
        cmd.set_view(3, x_pow2);
        cmd.set_view(4, &mat.out);
        cmd.set_bytes(5, &p);
        cmd.set_threadgroup_memory(0, 8 * 16 * 24 * 2);
        cmd.set_threadgroup_memory(1, tm as usize * 128 * 4);
        cmd.dispatch_threadgroups([mat.padded_rows / EXL3_ROWS, n_tok.div_ceil(tm), 1], [256, 1, 1]);
        Ok(())
    }

    /// Fused `out = silu(EXL3(gate, x)) * EXL3(up, x)` supporting independent `su` vectors and
    /// independent rates on `gate` and `up`!
    pub fn gate_up_swiglu(
        &self,
        cmd: &CommandBatch<'_>,
        gate: &Exl3Mat,
        up: &Exl3Mat,
        x: &BufferView,
        x_rot_scratch: &BufferView,
        x_stride: u32,
        out: &BufferView,
        out_stride: u32,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        check_mat("exl3_gate_up_swiglu(gate)", gate)?;
        check_mat("exl3_gate_up_swiglu(up)", up)?;
        let log_cols = gate.effective_logical_cols();
        if gate.rows != up.rows
            || gate.padded_rows != up.padded_rows
            || gate.cols != up.cols
            || log_cols != up.effective_logical_cols()
        {
            return Err(invalid(format!(
                "exl3_gate_up_swiglu: shape mismatch gate={}x{} vs up={}x{}",
                gate.rows, gate.cols, up.rows, up.cols
            )));
        }
        check_x("exl3_gate_up_swiglu", x, x_stride, log_cols, n_tok)?;

        let shared_su = gate.same_su(up);

        // Use fused Metal 4 NAX reg kernel for T >= 5 when both rates passed NAX reg verification.
        if n_tok >= 5 {
            if let Some(ref nax) = self.nax {
                if nax.supports_reg(gate.rate) && nax.supports_reg(up.rate) {
                    let (xh_g, xp_g) = self.f16_plane_views(x_rot_scratch, gate.cols, n_tok, 0)?;
                    self.had128_in_f16_clamped(cmd, x, &gate.su, &xh_g, &xp_g, gate.cols, log_cols, x_stride, n_tok)?;
                    let (xh_u, xp_u) = if shared_su {
                        (xh_g.clone(), xp_g.clone())
                    } else {
                        let (xh_u, xp_u) = self.f16_plane_views(x_rot_scratch, up.cols, n_tok, 1)?;
                        self.had128_in_f16_clamped(cmd, x, &up.su, &xh_u, &xp_u, up.cols, log_cols, x_stride, n_tok)?;
                        (xh_u, xp_u)
                    };
                    cmd.memory_barrier_buffers();
                    return nax.encode_gate_up_swiglu(
                        cmd, gate, &xh_g, &xp_g, up, &xh_u, &xp_u, out, out_stride, n_tok,
                    );
                }
            }
        }

        // Metal 3.2 fused GEMV SwiGLU path (processes in chunks of up to 4 tokens so scratch stays tiny).
        let chunk_t = n_tok.min(4);
        let plane_bytes = align_up(chunk_t as usize * gate.cols as usize * 4, 256);
        let need = if shared_su { plane_bytes } else { 2 * plane_bytes };
        if x_rot_scratch.len < need {
            return Err(invalid(format!(
                "exl3_gate_up_swiglu: x_rot_scratch len={} < need {need}",
                x_rot_scratch.len
            )));
        }
        let xr_g = x_rot_scratch.slice(0, plane_bytes);
        let xr_u = if shared_su {
            xr_g.clone()
        } else {
            x_rot_scratch.slice(plane_bytes, plane_bytes)
        };
        let mut t0 = 0u32;
        while t0 < n_tok {
            let nt = (n_tok - t0).min(4);
            let nt_key = if nt <= 1 { 1 } else if nt <= 2 { 2 } else { 4 };
            let x_slice = x.slice(
                t0 as usize * x_stride as usize * 4,
                ((nt as usize - 1) * x_stride as usize + log_cols as usize) * 4,
            );
            let out_slice = out.slice(
                t0 as usize * out_stride as usize * 4,
                ((nt as usize - 1) * out_stride as usize + gate.rows as usize) * 4,
            );
            if t0 > 0 {
                cmd.memory_barrier_buffers();
            }
            self.had128_in_f32_clamped(cmd, &x_slice, &gate.su, &xr_g, gate.cols, log_cols, x_stride, nt)?;
            if !shared_su {
                self.had128_in_f32_clamped(cmd, &x_slice, &up.su, &xr_u, up.cols, log_cols, x_stride, nt)?;
            }
            cmd.memory_barrier_buffers();

            let pso = self.cache.get_pipeline(exl3_key(
                ShaderSuite::Exl3Trellis,
                "exl3_gate_up_swiglu_gemv",
                gate.rate.k2(),
                up.rate.k2(),
                nt_key,
            ))?;
            let p = Exl3GateUpParams {
                rows: gate.rows,
                padded_rows: gate.padded_rows,
                cols: gate.cols,
                n_tok: nt,
                x_stride: gate.cols,
                out_stride,
                n_kb: gate.cols / EXL3_CHUNK_K,
                _pad0: 0,
            };
            cmd.set_pipeline(&pso);
            cmd.set_view(0, &gate.wire);
            cmd.set_view(1, &gate.sv);
            cmd.set_view(2, &xr_g);
            cmd.set_view(3, &up.wire);
            cmd.set_view(4, &up.sv);
            cmd.set_view(5, &xr_u);
            cmd.set_view(6, &out_slice);
            cmd.set_bytes(7, &p);
            cmd.dispatch_threadgroups([gate.padded_rows / EXL3_ROWS, 1, 1], [256, 1, 1]);
            t0 += nt;
        }
        Ok(())
    }

    /// Full-vocabulary EXL3 `lm_head` projection (`out[t, 0..head.rows]` = raw logits, clamping
    /// out padding rows `head.rows..head.padded_rows`).
    pub fn lm_head_full(
        &self,
        cmd: &CommandBatch<'_>,
        head: &Exl3Mat,
        x: &BufferView,
        x_rot_scratch: &BufferView,
        x_stride: u32,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        self.linear(cmd, head, x, x_rot_scratch, x_stride, n_tok)
    }

    /// Fused single-pass EXL3 `lm_head` matvec + `H_128 * sv` + optional `logit_scale`/`softcap`
    /// + argmax (avoids materializing `[n_tok][202048]` logits in DRAM).
    pub fn lm_head_argmax(
        &self,
        cmd: &CommandBatch<'_>,
        head: &Exl3Mat,
        x: &BufferView,
        x_rot_scratch: &BufferView,
        argmax_scratch: &BufferView,
        out_tok: &BufferView,
        out_val: &BufferView,
        x_stride: u32,
        n_tok: u32,
        logit_scale: f32,
        softcap: f32,
    ) -> Result<(), MetalError> {
        check_mat("exl3_lm_head_argmax", head)?;
        let log_cols = head.effective_logical_cols();
        check_x("exl3_lm_head_argmax", x, x_stride, log_cols, n_tok)?;
        let n_rb = head.padded_rows / EXL3_ROWS;
        let part_each = align_up(n_rb as usize * n_tok as usize * 4, 256);
        if argmax_scratch.len < 2 * part_each {
            return Err(invalid(format!(
                "exl3_lm_head_argmax: argmax_scratch len={} < need {}",
                argmax_scratch.len,
                2 * part_each
            )));
        }
        let x_rot_bytes = align_up(n_tok as usize * head.cols as usize * 4, 256);
        if x_rot_scratch.len < x_rot_bytes {
            return Err(invalid(format!(
                "exl3_lm_head_argmax: x_rot_scratch len={} < need {x_rot_bytes}",
                x_rot_scratch.len
            )));
        }
        let x_rot = x_rot_scratch.slice(0, x_rot_bytes);
        let part_val = argmax_scratch.slice(0, part_each);
        let part_idx = argmax_scratch.slice(part_each, part_each);

        self.had128_in_f32_clamped(cmd, x, &head.su, &x_rot, head.cols, log_cols, x_stride, n_tok)?;
        cmd.memory_barrier_buffers();

        let p = Exl3LmHeadParams {
            logical_vocab: head.rows,
            padded_vocab: head.padded_rows,
            cols: head.cols,
            n_tok,
            x_stride: head.cols,
            n_cand: n_rb,
            top_k: 1,
            n_kb: head.cols / EXL3_CHUNK_K,
            logit_scale,
            softcap,
            _pad0: 0,
            _pad1: 0,
        };
        let pso1 = self.cache.get_pipeline(exl3_key(
            ShaderSuite::Exl3Trellis,
            "exl3_lm_head_argmax_s1",
            head.rate.k2(),
            0,
            1,
        ))?;
        cmd.set_pipeline(&pso1);
        cmd.set_view(0, &head.wire);
        cmd.set_view(1, &head.sv);
        cmd.set_view(2, &x_rot);
        cmd.set_view(3, &part_val);
        cmd.set_view(4, &part_idx);
        cmd.set_bytes(5, &p);
        cmd.dispatch_threadgroups([n_rb, n_tok, 1], [256, 1, 1]);
        cmd.memory_barrier_buffers();

        let pso2 = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::Exl3Trellis,
            "exl3_lm_head_argmax_s2",
        ))?;
        cmd.set_pipeline(&pso2);
        cmd.set_view(0, &part_val);
        cmd.set_view(1, &part_idx);
        cmd.set_view(2, out_tok);
        cmd.set_view(3, out_val);
        cmd.set_bytes(4, &p);
        cmd.dispatch_threadgroups([n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    /// Exact EXL3 logit evaluation ONLY on shortlisted GPU candidate IDs `cand_ids[n_tok][n_cand]`.
    /// Writes exact raw logits to `out_logits[n_tok][n_cand]` (compatible with `q4q.head_coarse_1b`
    /// and DFlash-2 shortlist verification).
    pub fn lm_head_shortlist(
        &self,
        cmd: &CommandBatch<'_>,
        head: &Exl3Mat,
        x: &BufferView,
        x_rot_scratch: &BufferView,
        x_stride: u32,
        cand_ids: &BufferView,
        out_logits: &BufferView,
        n_cand: u32,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        check_mat("exl3_lm_head_shortlist", head)?;
        let log_cols = head.effective_logical_cols();
        check_x("exl3_lm_head_shortlist", x, x_stride, log_cols, n_tok)?;
        if n_cand == 0 {
            return Err(invalid("exl3_lm_head_shortlist: n_cand must be > 0"));
        }
        let x_rot_bytes = align_up(n_tok as usize * head.cols as usize * 4, 256);
        if x_rot_scratch.len < x_rot_bytes {
            return Err(invalid(format!(
                "exl3_lm_head_shortlist: x_rot_scratch len={} < need {x_rot_bytes}",
                x_rot_scratch.len
            )));
        }
        let x_rot = x_rot_scratch.slice(0, x_rot_bytes);
        self.had128_in_f32_clamped(cmd, x, &head.su, &x_rot, head.cols, log_cols, x_stride, n_tok)?;
        cmd.memory_barrier_buffers();

        let pso = self.cache.get_pipeline(exl3_key(
            ShaderSuite::Exl3Trellis,
            "exl3_lm_head_shortlist",
            head.rate.k2(),
            0,
            1,
        ))?;
        let p = Exl3LmHeadParams {
            logical_vocab: head.rows,
            padded_vocab: head.padded_rows,
            cols: head.cols,
            n_tok,
            x_stride: head.cols,
            n_cand,
            top_k: 1,
            n_kb: head.cols / EXL3_CHUNK_K,
            logit_scale: 0.0,
            softcap: 0.0,
            _pad0: 0,
            _pad1: 0,
        };
        cmd.set_pipeline(&pso);
        cmd.set_view(0, &head.wire);
        cmd.set_view(1, &head.sv);
        cmd.set_view(2, &x_rot);
        cmd.set_view(3, cand_ids);
        cmd.set_view(4, out_logits);
        cmd.set_bytes(5, &p);
        cmd.dispatch_threadgroups([n_cand, n_tok, 1], [256, 1, 1]);
        Ok(())
    }

    /// 2-step GPU-filtered + 128-row-block (`rb`) deduplicated EXL3 shortlist refinement:
    /// 1. `exl3_shortlist_filter_dedup` selects the top `top_m` (`<= 256`, typically `64`)
    ///    candidates by coarse score from `(cand_ids, cand_vals)` and deduplicates their 128-row
    ///    EXL3 blocks `rb = row >> 7`, running concurrently with `had128_in_f32`!
    /// 2. `exl3_lm_head_shortlist_dedup` decodes each unique `rb` block ONCE (<= 10 MiB for
    ///    `top_m=64` on 4B K4, keeping total T=1 head DRAM traffic <= 60 MiB!).
    /// 3. `exl3_topk_candidates` picks the final exact `top_k` (`<= 16`) token IDs & logits.
    pub fn lm_head_shortlist_filtered_topk(
        &self,
        cmd: &CommandBatch<'_>,
        head: &Exl3Mat,
        x: &BufferView,
        x_rot_scratch: &BufferView,
        filter_scratch: &BufferView,
        x_stride: u32,
        cand_ids: &BufferView,
        cand_vals: &BufferView,
        out_tok: &BufferView,
        out_val: &BufferView,
        n_cand: u32,
        top_m: u32,
        top_k: u32,
        n_tok: u32,
        logit_scale: f32,
        softcap: f32,
    ) -> Result<(), MetalError> {
        check_mat("exl3_lm_head_shortlist_filtered_topk", head)?;
        let log_cols = head.effective_logical_cols();
        check_x("exl3_lm_head_shortlist_filtered_topk", x, x_stride, log_cols, n_tok)?;
        if n_cand == 0 || top_m == 0 || top_m > 256 || top_k == 0 || top_k > 16 {
            return Err(invalid(format!(
                "exl3_lm_head_shortlist_filtered_topk: invalid n_cand={n_cand} top_m={top_m} top_k={top_k}"
            )));
        }
        let eff_top_m = top_m.min(n_cand);
        let x_rot_bytes = align_up(n_tok as usize * head.cols as usize * 4, 256);
        if x_rot_scratch.len < x_rot_bytes {
            return Err(invalid(format!(
                "exl3_lm_head_shortlist_filtered_topk: x_rot_scratch len={} < need {x_rot_bytes}",
                x_rot_scratch.len
            )));
        }
        let plane_bytes = align_up(n_tok as usize * eff_top_m as usize * 4, 256);
        if filter_scratch.len < 3 * plane_bytes {
            return Err(invalid(format!(
                "exl3_lm_head_shortlist_filtered_topk: filter_scratch len={} < need {}",
                filter_scratch.len,
                3 * plane_bytes
            )));
        }
        let x_rot = x_rot_scratch.slice(0, x_rot_bytes);
        let filt_ids = filter_scratch.slice(0, plane_bytes);
        let unique_rbs = filter_scratch.slice(plane_bytes, plane_bytes);
        let filt_logits = filter_scratch.slice(2 * plane_bytes, plane_bytes);

        // Phase 1: run `had128_in_f32` and `exl3_shortlist_filter_dedup` CONCURRENTLY!
        self.had128_in_f32_clamped(cmd, x, &head.su, &x_rot, head.cols, log_cols, x_stride, n_tok)?;
        let pso_filt = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::Exl3Trellis,
            "exl3_shortlist_filter_dedup",
        ))?;
        let p_filt = Exl3LmHeadParams {
            logical_vocab: head.rows,
            padded_vocab: head.padded_rows,
            cols: head.cols,
            n_tok,
            x_stride: head.cols,
            n_cand,
            top_k: eff_top_m,
            n_kb: head.cols / EXL3_CHUNK_K,
            logit_scale: 0.0,
            softcap: 0.0,
            _pad0: 0,
            _pad1: 0,
        };
        cmd.set_pipeline(&pso_filt);
        cmd.set_view(0, cand_ids);
        cmd.set_view(1, cand_vals);
        cmd.set_view(2, &filt_ids);
        cmd.set_view(3, &unique_rbs);
        cmd.set_view(4, &filt_logits);
        cmd.set_bytes(5, &p_filt);
        cmd.dispatch_threadgroups([n_tok, 1, 1], [256, 1, 1]);
        cmd.memory_barrier_buffers();

        // Phase 2: decode each unique 128-row EXL3 block ONCE and scatter exact logits.
        let pso_ref = self.cache.get_pipeline(exl3_key(
            ShaderSuite::Exl3Trellis,
            "exl3_lm_head_shortlist_dedup",
            head.rate.k2(),
            0,
            1,
        ))?;
        let p_ref = Exl3LmHeadParams {
            logical_vocab: head.rows,
            padded_vocab: head.padded_rows,
            cols: head.cols,
            n_tok,
            x_stride: head.cols,
            n_cand: eff_top_m,
            top_k,
            n_kb: head.cols / EXL3_CHUNK_K,
            logit_scale: 0.0,
            softcap: 0.0,
            _pad0: 0,
            _pad1: 0,
        };
        cmd.set_pipeline(&pso_ref);
        cmd.set_view(0, &head.wire);
        cmd.set_view(1, &head.sv);
        cmd.set_view(2, &x_rot);
        cmd.set_view(3, &filt_ids);
        cmd.set_view(4, &unique_rbs);
        cmd.set_view(5, &filt_logits);
        cmd.set_bytes(6, &p_ref);
        cmd.dispatch_threadgroups([eff_top_m, n_tok, 1], [256, 1, 1]);
        cmd.memory_barrier_buffers();

        // Phase 3: select final exact top_k over the `eff_top_m` refined candidates.
        self.topk_candidates(
            cmd,
            &filt_ids,
            &filt_logits,
            out_tok,
            out_val,
            head.rows,
            n_tok,
            eff_top_m,
            top_k,
            logit_scale,
            softcap,
        )
    }

    /// Selects exact `top_k` (`<= 16`) candidates per token from `(cand_ids, cand_logits)` with
    /// optional `logit_scale` and `softcap` (`softcap * tanh(v * logit_scale / softcap)`).
    pub fn topk_candidates(
        &self,
        cmd: &CommandBatch<'_>,
        cand_ids: &BufferView,
        cand_logits: &BufferView,
        out_tok: &BufferView,
        out_val: &BufferView,
        logical_vocab: u32,
        n_tok: u32,
        n_cand: u32,
        top_k: u32,
        logit_scale: f32,
        softcap: f32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 || n_cand == 0 || top_k == 0 || top_k > 16 {
            return Err(invalid(format!(
                "exl3_topk_candidates: invalid n_tok={n_tok} n_cand={n_cand} top_k={top_k}"
            )));
        }
        let pso = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::Exl3Trellis,
            "exl3_topk_candidates",
        ))?;
        let p = Exl3LmHeadParams {
            logical_vocab,
            padded_vocab: logical_vocab.next_multiple_of(EXL3_ROWS),
            cols: 0,
            n_tok,
            x_stride: 0,
            n_cand,
            top_k,
            n_kb: 0,
            logit_scale,
            softcap,
            _pad0: 0,
            _pad1: 0,
        };
        cmd.set_pipeline(&pso);
        cmd.set_view(0, cand_ids);
        cmd.set_view(1, cand_logits);
        cmd.set_view(2, out_tok);
        cmd.set_view(3, out_val);
        cmd.set_bytes(4, &p);
        cmd.dispatch_threadgroups([n_tok, 1, 1], [128, 1, 1]);
        Ok(())
    }

    /// Direct GPU `HAD128_IQ2_XXS` token embedding lookup:
    /// `out[t] = H_128(dequant_iq2_xxs(table[token_ids[t]])) * had128_su`.
    pub fn embed_had128_iq2xxs(
        &self,
        cmd: &CommandBatch<'_>,
        table_u8: &BufferView,
        had128_su: &BufferView,
        token_ids: &BufferView,
        out_f32: &BufferView,
        vocab_size: u32,
        hidden_size: u32,
        out_stride: u32,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 || vocab_size == 0 || hidden_size == 0 || !hidden_size.is_multiple_of(EXL3_CHUNK_K) {
            return Err(invalid(format!(
                "exl3_embed_had128_iq2xxs: invalid vocab={vocab_size} hidden={hidden_size} n_tok={n_tok}"
            )));
        }
        if out_stride < hidden_size || !out_stride.is_multiple_of(4) {
            return Err(invalid(format!(
                "exl3_embed_had128_iq2xxs: invalid out_stride={out_stride} for hidden={hidden_size}"
            )));
        }
        let n_blocks = hidden_size / EXL3_CHUNK_K;
        let row_bytes = n_blocks * 66;
        let need_table = vocab_size as usize * row_bytes as usize;
        if table_u8.len < need_table || !table_u8.offset.is_multiple_of(2) {
            return Err(invalid(format!(
                "exl3_embed_had128_iq2xxs: table len={} (need {need_table}) offset={} (need 2B aligned)",
                table_u8.len, table_u8.offset
            )));
        }
        if had128_su.len < hidden_size as usize * 2 || !had128_su.offset.is_multiple_of(8) {
            return Err(invalid(format!(
                "exl3_embed_had128_iq2xxs: had128_su len={} offset={}",
                had128_su.len, had128_su.offset
            )));
        }
        let pso = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::Exl3Trellis,
            "exl3_embed_had128_iq2xxs",
        ))?;
        let p = Exl3EmbedParams {
            vocab_size,
            hidden_size,
            row_bytes,
            n_tok,
            out_stride,
            n_blocks,
            _pad0: 0,
            _pad1: 0,
        };
        cmd.set_pipeline(&pso);
        cmd.set_view(0, table_u8);
        cmd.set_view(1, had128_su);
        cmd.set_view(2, token_ids);
        cmd.set_view(3, out_f32);
        cmd.set_bytes(4, &p);
        cmd.dispatch_threadgroups([n_blocks, n_tok, 1], [64, 1, 1]);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Exact CPU Reference Helpers (used by `Exl3Nax::detect` and unit tests)
// ---------------------------------------------------------------------------

/// Bit-exact `mul1` procedural codebook decode (`codebook_id = 3`).
#[inline]
pub fn cpu_exl3_mul1_decode_f16(state: u16) -> f16 {
    let x = (state as u32).wrapping_mul(0x83DC_D12D);
    let bs = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + (x >> 24);
    let h = f16::from_bits((0x6400u32 + bs) as u16).to_f64();
    let k_inv = f16::from_bits(0x1EEE).to_f64();
    let k_bias = f16::from_bits(0xC931).to_f64();
    f16::from_f64(h * k_inv + k_bias)
}

/// Orthonormal 128-point Sylvester Walsh-Hadamard transform in-place (`f64` precision).
pub fn cpu_fwht128_inplace_f64(v: &mut [f64]) {
    assert!(v.len().is_multiple_of(128));
    let inv = EXL3_INV_SQRT_128_F32 as f64;
    for chunk in v.as_chunks_mut::<128>().0 {
        let mut stride = 1usize;
        while stride < 128 {
            let mut base = 0usize;
            while base < 128 {
                for j in 0..stride {
                    let a = chunk[base + j];
                    let b = chunk[base + j + stride];
                    chunk[base + j] = a + b;
                    chunk[base + j + stride] = a - b;
                }
                base += stride * 2;
            }
            stride *= 2;
        }
        for x in chunk.iter_mut() {
            *x *= inv;
        }
    }
}

/// Decodes a strip-major EXL3 exact-wire matrix `[padded_rows, cols]` into `f16` `hatW[row * cols + col]`.
pub fn cpu_decode_exl3_wire_f16(
    wire: &[u32],
    rate: Exl3Rate,
    padded_rows: usize,
    cols: usize,
) -> Vec<f16> {
    assert!(padded_rows.is_multiple_of(128) && cols.is_multiple_of(256));
    let k2 = rate.k2() as usize;
    let tile_words = 4 * k2;
    let ring_bits = 128 * k2;
    let a_off = k2 >> 1;
    let step = (k2 + 1) >> 1;
    let lw = if k2 == 7 || k2 >= 9 { 3 } else { 2 };
    let n_rb = padded_rows / 128;
    let n_kb = cols / 256;
    let chunk_words = 512 * k2;
    assert_eq!(wire.len(), n_rb * n_kb * chunk_words);

    let lut: Vec<f16> = (0u32..65536)
        .map(|s| cpu_exl3_mul1_decode_f16(s as u16))
        .collect();
    let mut hatw = vec![f16::ZERO; padded_rows * cols];

    for rb in 0..n_rb {
        for kb in 0..n_kb {
            let chunk = &wire[(rb * n_kb + kb) * chunk_words..][..chunk_words];
            for strip in 0..8 {
                for ks in 0..16 {
                    let tile = &chunk[(strip * 16 + ks) * tile_words..][..tile_words];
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
                        let w0 = tile[word0];
                        let w1 = tile[(word0 + 1) % tile_words];
                        let w2 = if lw == 3 {
                            tile[(word0 + 2) % tile_words]
                        } else {
                            0
                        };
                        for t in 0..4usize {
                            let bit0 = off0 + t * k2;
                            let wi = bit0 >> 5;
                            let sh = bit0 & 31;
                            let (hi, lo) = if lw == 2 {
                                if wi == 0 { (w0, w1) } else { (w1, 0) }
                            } else {
                                match wi {
                                    0 => (w0, w1),
                                    1 => (w1, w2),
                                    _ => (w2, 0),
                                }
                            };
                            let pair32 = if sh == 0 {
                                hi
                            } else {
                                (hi << sh) | (lo >> (32 - sh))
                            };
                            let s0 = (pair32 >> 16) as usize;
                            let s1 = ((pair32 >> (16 - step)) & 0xFFFF) as usize;
                            let dr = 8 * (t >> 1);
                            let dc = 8 * (t & 1);
                            let r = rb * 128 + strip * 16 + g + dr;
                            let c = kb * 256 + ks * 16 + 2 * q + dc;
                            hatw[r * cols + c] = lut[s0];
                            hatw[r * cols + c + 1] = lut[s1];
                        }
                    }
                }
            }
        }
    }
    hatw
}

/// Exact `f64` CPU reference for `y = H_128(hatW @ H_128(x * su)) * sv`.
pub fn cpu_exl3_gemm_f64(
    wire: &[u32],
    su: &[f16],
    sv: &[f16],
    rate: Exl3Rate,
    padded_rows: usize,
    cols: usize,
    x: &[f32],
    n_tok: usize,
) -> Vec<f64> {
    let hatw = cpu_decode_exl3_wire_f16(wire, rate, padded_rows, cols);
    let mut out = vec![0.0f64; n_tok * padded_rows];
    let mut x_rot = vec![0.0f64; cols];
    let mut y_rot = vec![0.0f64; padded_rows];
    for t in 0..n_tok {
        for c in 0..cols {
            x_rot[c] = x[t * cols + c] as f64 * su[c].to_f64();
        }
        cpu_fwht128_inplace_f64(&mut x_rot);
        for r in 0..padded_rows {
            let mut acc = 0.0f64;
            let row = &hatw[r * cols..(r + 1) * cols];
            for c in 0..cols {
                acc += row[c].to_f64() * x_rot[c];
            }
            y_rot[r] = acc;
        }
        cpu_fwht128_inplace_f64(&mut y_rot);
        for r in 0..padded_rows {
            out[t * padded_rows + r] = y_rot[r] * sv[r].to_f64();
        }
    }
    out
}

fn rel_rms_err(got: &[f32], want: &[f64]) -> f64 {
    let e2: f64 = got
        .iter()
        .zip(want)
        .map(|(&g, &w)| (g as f64 - w).powi(2))
        .sum();
    let s2: f64 = want.iter().map(|w| w * w).sum();
    if s2 == 0.0 {
        return e2.sqrt();
    }
    let e = (e2 / s2).sqrt();
    if e.is_finite() { e } else { f64::INFINITY }
}
