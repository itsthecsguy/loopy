//! Dense quantized matmuls on the GPU neural accelerators (A19, M5 and later), for windows of 9
//! tokens and more, and of 3 to 8 where the engine measured them faster. Shaders: `shaders/q4q_nax.metal`.
//!
//! There are two kernels in two libraries: `q4q_nax_tile` for iOS / macOS 26.0 and `q4q_nax_reg`,
//! faster for up to 16 tokens, for 26.2. A kernel is used for a weight type only after it matched
//! the CPU decoder on a small matrix ([`NaxQuant::detect`]), because the element layout of the
//! cooperative tensors it relies on is implementation defined. Anything that fails on the way (old
//! OS, older GPU, library missing from the build, compile error, wrong numbers) leaves the caller
//! on the kernels of `Qwen4QuantKernels`.

#[cfg(any(target_os = "ios", test))]
mod probe;
#[cfg(target_os = "ios")]
pub use probe::{skipping_interrupted_check, take_interrupted_check};

use std::sync::Arc;

use objc2_metal::{MTLComputePipelineState, MTLDevice, MTLGPUFamily};

use crate::buffer::BufferView;
use crate::command::CommandBatch;
use crate::device::MetalDevice;
use crate::error::MetalError;
use crate::pipeline::{PipelineCache, PipelineKey, QuantType, ShaderSuite};
use crate::qwen4_quant::{hgrid_bytes, is_ilv_pair, mat_row_bytes, Q4Mat};

/// Tokens a tile dispatch covers per row of threadgroups at most.
const TILE_TOK: u32 = 64;
/// Tokens of one register-decode threadgroup.
const REG_TOK: u32 = 16;
/// Below this many rows the tile kernel loses to `mmh_multi` for up to 32 tokens, and to the
/// register kernel for every window.
const TILE_MIN_ROWS: u32 = 1024;
/// Largest relative RMS error of the startup check. Rounding to f16 gives 2e-4.
const MAX_CHECK_ERR: f64 = 2e-3;

/// The accelerators have to save 5% of a pass, or the usual kernels stay.
const MAX_TIME_RATIO: f64 = 0.95;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Q4qNaxParams {
    rows: u32,
    cols: u32,
    row_bytes: u32,
    n_tok: u32,
    x_stride: u32,
    out_stride: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kernel {
    Tile,
    Reg,
}

/// Neural accelerator kernels that passed their check on this device.
#[derive(Clone, Debug)]
pub struct NaxQuant {
    cache: Arc<PipelineCache>,
    /// `(type, interleaved, ilv_pair)` of the weights each kernel may read.
    tile: Vec<(QuantType, bool, bool)>,
    reg: Vec<(QuantType, bool, bool)>,
    /// Weights that went through their check, passed or not.
    checked: Vec<(QuantType, bool, bool)>,
    max_err: f64,
    use_reg: bool,
    short_windows: bool,
    why: String,
}

impl NaxQuant {
    /// Weight types the kernels decode.
    pub fn supports(ty: QuantType) -> bool {
        matches!(
            ty,
            QuantType::Q4_0
                | QuantType::Q8_0
                | QuantType::IQ1S
                | QuantType::IQ2XXS
                | QuantType::IQ2XS
                | QuantType::IQ2S
                | QuantType::IQ3XXS
                | QuantType::IQ3S
                | QuantType::IQ4XS
                | QuantType::Q3K
                | QuantType::Q4K
                | QuantType::Q5K
                | QuantType::Q6K
        )
    }

    /// Why this process cannot use the accelerators at all, before any library is loaded.
    fn blocked(device: &MetalDevice) -> Option<&'static str> {
        // The simulator ABI is set on arm64 throughout our supported Rust versions.
        if !cfg!(all(target_arch = "aarch64", not(target_abi = "sim"))) {
            return Some("not an Apple silicon device");
        }
        if !objc2::available!(macos = 26.0, ios = 26.0) {
            return Some("needs OS 26");
        }
        if !device.raw().supportsFamily(MTLGPUFamily::Apple10) {
            return Some("no accelerators in this GPU");
        }
        None
    }

    /// Checks every `(type, interleaved)` of `weights`. `Err` holds the reason when no type can use
    /// the accelerators.
    pub fn detect(cache: Arc<PipelineCache>, weights: &[(QuantType, bool)], tile_only: bool) -> Result<Self, String> {
        let mut k = Self::new(cache, tile_only)?;
        k.check_weights(weights);
        k.ready()
    }

    /// No kernels yet. `Err` holds the reason when this device or OS has no accelerators.
    /// `tile_only` leaves the 26.2 kernel out, which is what a 26.0 system gets.
    pub fn new(cache: Arc<PipelineCache>, tile_only: bool) -> Result<Self, String> {
        if let Some(why) = Self::blocked(cache.device()) {
            return Err(why.to_string());
        }
        Ok(Self {
            cache,
            tile: vec![],
            reg: vec![],
            checked: vec![],
            max_err: MAX_CHECK_ERR,
            use_reg: !tile_only && objc2::available!(macos = 26.2, ios = 26.2),
            short_windows: false,
            why: "no supported weights".into(),
        })
    }

    /// Loads the kernels for every `(type, interleaved)` that was not checked before, and runs
    /// them once. Types that fail stay on the other kernels. Interleaved IQ types check both
    /// legacy `Q4qIlv4` and zero-pad `Q4qIlv4Pair`.
    pub fn check_weights(&mut self, weights: &[(QuantType, bool)]) {
        let mut expanded: Vec<(QuantType, bool, bool)> = Vec::with_capacity(weights.len() * 2);
        for &(ty, ilv) in weights {
            if !Self::supports(ty) {
                continue;
            }
            if ilv {
                expanded.push((ty, true, false));
                if crate::qwen4_quant::ilv_words(ty).is_some() {
                    expanded.push((ty, true, true));
                }
            } else {
                expanded.push((ty, false, false));
            }
        }
        // Arm only around actual pipeline compilation and numeric checks. Slow
        // model loads and memory trials outside this window leave no marker.
        #[cfg(target_os = "ios")]
        let _probe = {
            if !expanded.iter().any(|w| !self.checked.contains(w)) {
                return;
            }
            match probe::begin() {
                Ok(guard) => guard,
                Err(why) => {
                    self.why = why.into();
                    return;
                }
            }
        };
        for w in expanded {
            if self.checked.contains(&w) {
                continue;
            }
            self.checked.push(w);
            if self.passes(Kernel::Tile, w) {
                self.tile.push(w);
                if self.use_reg && self.passes(Kernel::Reg, w) {
                    self.reg.push(w);
                }
            }
        }
    }

    fn passes(&mut self, kernel: Kernel, (ty, ilv, ilv_pair): (QuantType, bool, bool)) -> bool {
        match self.check(kernel, ty, ilv, ilv_pair) {
            Ok(e) if e <= self.max_err => return true,
            Ok(e) => self.why = format!("{ty:?} is off by {e:.0e}"),
            // Short, because the kernel line of the phone's test report cuts it at 40 characters.
            Err(MetalError::ShaderCompile { library, message }) => self.why = format!("{library}: {message}"),
            Err(MetalError::PipelineCreation { name, message } | MetalError::FunctionLookup { name, message }) => {
                self.why = format!("{name}: {message}")
            }
            Err(e) => self.why = e.to_string(),
        }
        false
    }

    /// `self` if a type passed, else the reason of the last failure.
    pub fn ready(self) -> Result<Self, String> {
        if self.tile.is_empty() { Err(self.why) } else { Ok(self) }
    }

    /// Whether [`NaxQuant::mats`] takes `m` for a window of `n_tok` tokens and is faster than the
    /// kernels of `Qwen4QuantKernels` there.
    pub fn takes(&self, m: &Q4Mat, n_tok: u32) -> bool {
        let key = (m.ty, m.ilv, is_ilv_pair(m));
        if m.cols == 0 || !m.cols.is_multiple_of(256) || !self.tile.contains(&key) {
            return false;
        }
        match n_tok {
            0..=2 => false,
            3..=8 => self.short_windows && m.rows >= TILE_MIN_ROWS && self.reg.contains(&key),
            9..=16 => self.reg.contains(&key),
            17..=32 => m.rows >= TILE_MIN_ROWS || self.reg.contains(&key),
            _ => true,
        }
    }

    /// The same kernels, also for windows of 3 to 8 tokens of the 1- and 2-bit types. The gain over
    /// `mma_multi` there is about 10% on an M6, so the caller should measure it first.
    pub fn with_short_windows(&self) -> Self {
        Self { short_windows: true, ..self.clone() }
    }

    pub fn short_windows(&self) -> bool {
        self.short_windows
    }

    /// Without the 26.2 kernel, as if it had failed its check. Windows of 17 tokens and more stay on
    /// the 26.0 kernel, shorter ones on the usual kernels.
    pub fn without_reg(&self) -> Self {
        Self { reg: vec![], use_reg: false, short_windows: false, ..self.clone() }
    }

    /// Whether the accelerators are clearly faster. `pairs` holds the times of a pass on the usual
    /// kernels and on the accelerators, one taken right after the other, so that a clock change or
    /// other GPU work hits both. At most `max_slower` pairs may favor the usual kernels.
    pub fn clearly_faster(pairs: &[(f64, f64)], max_slower: usize) -> bool {
        if pairs.iter().any(|&(base, fast)| !base.is_finite() || !fast.is_finite() || base <= 0.0 || fast <= 0.0) {
            return false;
        }
        let mut ratios: Vec<f64> = pairs.iter().map(|(usual, nax)| nax / usual).collect();
        ratios.sort_by(f64::total_cmp);
        let wins = ratios.iter().filter(|r| **r < 1.0).count();
        ratios.get(ratios.len() / 2).is_some_and(|r| *r < MAX_TIME_RATIO) && ratios.len() - wins <= max_slower
    }

    /// Whether [`NaxQuant::stage`] can copy these activations.
    pub fn can_stage(x: &BufferView, xh: &BufferView, x_stride: u32, n_tok: u32) -> bool {
        n_tok != 0
            && x_stride.is_multiple_of(64)
            && x.offset.is_multiple_of(16)
            && xh.offset.is_multiple_of(16)
            && xh.len >= 2 * Self::x_halves(x_stride, n_tok)
    }

    /// Weight types on the 26.0 and on the 26.2 kernel.
    pub fn n_types(&self) -> (usize, usize) {
        (self.tile.len(), self.reg.len())
    }

    /// Halves the staged activations take.
    pub fn x_halves(x_stride: u32, n_tok: u32) -> usize {
        n_tok.next_multiple_of(TILE_TOK) as usize * x_stride as usize
    }

    /// Writes the f16 copy of `n_tok` rows of `x_stride` floats that [`NaxQuant::mats`] reads.
    /// `xh` holds [`NaxQuant::x_halves`] halves.
    pub fn stage(&self, cmd: &CommandBatch<'_>, x: &BufferView, xh: &BufferView, x_stride: u32, n_tok: u32) -> Result<(), MetalError> {
        if !Self::can_stage(x, xh, x_stride, n_tok) {
            return Err(MetalError::InvalidParams(format!("nax stage: {n_tok} x {x_stride} in {} bytes", xh.len)));
        }
        let pso = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::Q4qNaxTile, "q4q_nax_x"))?;
        let n_vec = n_tok * x_stride / 4;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, x);
        cmd.set_view(1, xh);
        cmd.set_bytes(2, &n_vec);
        cmd.dispatch_threadgroups([n_vec.div_ceil(256), 1, 1], [256, 1, 1]);
        Ok(())
    }

    /// `out[t] = W x[t]` for `n_tok` tokens of every matrix of `mats`, with the activations of
    /// [`NaxQuant::stage`]. Inputs are rounded to f16 and sums are f32, like `mmh_multi`.
    pub fn mats(&self, cmd: &CommandBatch<'_>, mats: &[Q4Mat], xh: &BufferView, x_stride: u32, n_tok: u32) -> Result<(), MetalError> {
        for m in mats {
            let key = (m.ty, m.ilv, is_ilv_pair(m));
            let reg = self.reg.contains(&key);
            if !(reg || self.tile.contains(&key)) || !m.cols.is_multiple_of(256) || m.cols > x_stride {
                return Err(MetalError::InvalidParams(format!("nax: {:?} {} x {}, stride {x_stride}", m.ty, m.rows, m.cols)));
            }
            // Whole tiles, then up to 32 tokens on the register kernel. Few rows cannot pay for
            // the tile kernel's barriers.
            let rest = n_tok % TILE_TOK;
            let on_reg = match (reg, m.rows < TILE_MIN_ROWS) {
                (false, _) => 0,
                (true, true) => n_tok,
                (true, false) if rest <= 2 * REG_TOK => rest,
                (true, false) => 0,
            };
            let on_tile = n_tok - on_reg;
            let full = on_tile / TILE_TOK * TILE_TOK;
            for (kernel, tok0, n) in [(Kernel::Tile, 0, full), (Kernel::Tile, full, on_tile - full), (Kernel::Reg, on_tile, on_reg)] {
                if n > 0 {
                    self.encode(cmd, kernel, m, xh, x_stride, tok0, n)?;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode(&self, cmd: &CommandBatch<'_>, kernel: Kernel, m: &Q4Mat, xh: &BufferView, x_stride: u32, tok0: u32, n_tok: u32) -> Result<(), MetalError> {
        // Simdgroups that share a tile of weights (Tile), or M-tile height (Reg: 8 for <=8 tok, 16 for >8 tok).
        let share = if n_tok <= 32 { 2 } else { 4 };
        let reg_m = if n_tok <= 8 { 8u32 } else { REG_TOK };
        let (suite, fn_name) = match kernel {
            Kernel::Tile => (ShaderSuite::Q4qNaxTile, "q4q_nax_tile"),
            Kernel::Reg => (ShaderSuite::Q4qNaxReg, "q4q_nax_reg"),
        };
        let pair = is_ilv_pair(m);
        let pso = self.cache.get_pipeline(PipelineKey {
            suite,
            fn_name,
            quant_type: m.ty,
            ilv: m.ilv && !pair,
            ilv_pair: pair,
            n_tok: if kernel == Kernel::Tile { share } else { reg_m },
            ..Default::default()
        })?;
        if pso.threadExecutionWidth() != 32 || pso.maxTotalThreadsPerThreadgroup() < 128 {
            return Err(MetalError::InvalidParams(format!("{fn_name} needs 4 simdgroups of 32")));
        }
        let p = Q4qNaxParams { rows: m.rows, cols: m.cols, row_bytes: mat_row_bytes(m), n_tok, x_stride, out_stride: m.out_stride };
        cmd.set_pipeline(&pso);
        cmd.set_view(0, &m.w);
        cmd.set_buffer(1, &xh.buffer, xh.offset + tok0 as usize * x_stride as usize * 2);
        cmd.set_buffer(2, &m.out.buffer, m.out.offset + tok0 as usize * m.out_stride as usize * 4);
        cmd.set_bytes(3, &p);
        cmd.set_threadgroup_memory(0, hgrid_bytes(m.ty));
        match kernel {
            Kernel::Tile => {
                let tiles = if share == 4 { 1u32 } else { 2 };
                // Padded row stride NAX_TILE_LD=72 halfs (144B) breaks 8-way TG bank conflicts.
                cmd.set_threadgroup_memory(1, tiles as usize * (2 * 32 * 72 * 2 + 2 * 32 * 4));
                cmd.dispatch_threadgroups([m.rows.div_ceil(32 * tiles), n_tok.div_ceil(16 * share), 1], [32 * share * tiles, 1, 1]);
            }
            Kernel::Reg => {
                // Use 2 simdgroups/TG for small-row matrices (e.g. 256-row K/V) so 6-core/12-core GPUs stay saturated.
                let nsg = if m.rows <= 512 { 2u32 } else { 4u32 };
                cmd.dispatch_threadgroups([m.rows.div_ceil(16 * nsg), n_tok.div_ceil(reg_m), 1], [32 * nsg, 1, 1]);
            }
        }
        Ok(())
    }

    /// Relative RMS error of `kernel` against the CPU decoder on a small matrix, the worst over
    /// every pipeline `encode` can pick for the type.
    fn check(&self, kernel: Kernel, ty: QuantType, ilv: bool, ilv_pair: bool) -> Result<f64, MetalError> {
        // Not a multiple of the row tiles, so the last threadgroup is a partial one.
        const ROWS: usize = 100;
        const COLS: usize = 512;
        const TOK: usize = 64;
        let (packed, w) = random_blocks(ty, ilv, ilv_pair, ROWS, COLS)?;
        let mut next = xorshift(1);
        let x: Vec<f32> = (0..TOK * COLS).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect();

        let dev = self.cache.device();
        let xb = dev.alloc_shared_init(&x, None)?.full_view();
        let xh = dev.alloc_private(2 * Self::x_halves(COLS as u32, TOK as u32), None)?.full_view();
        let y = dev.alloc_shared_zeroed(TOK * ROWS * 4, None)?;
        let m = Q4Mat {
            w: dev.alloc_shared_init(&packed, None)?.full_view(),
            ty,
            rows: ROWS as u32,
            cols: COLS as u32,
            out: y.full_view(),
            out_stride: ROWS as u32,
            ilv,
        };
        let windows: &[u32] = if kernel == Kernel::Tile { &[64, 32] } else { &[32, 8] };
        let mut worst = 0f64;
        for &nt in windows {
            y.zero();
            let cmd = CommandBatch::begin(dev, None, Some("q4q_nax_check"))?;
            self.stage(&cmd, &xb, &xh, COLS as u32, nt)?;
            cmd.memory_barrier_buffers();
            self.encode(&cmd, kernel, &m, &xh, COLS as u32, 0, nt)?;
            cmd.commit_and_wait()?;
            let mut want = Vec::with_capacity(nt as usize * ROWS);
            for xt in x.as_chunks::<COLS>().0.iter().take(nt as usize) {
                want.extend(w.as_chunks::<COLS>().0.iter().map(|wr| wr.iter().zip(xt).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>()));
            }
            worst = worst.max(rel_err(&y.read_vec::<f32>(want.len()), &want));
        }
        Ok(worst)
    }
}

fn xorshift(salt: u64) -> impl FnMut() -> u64 {
    let mut s = 0x9E37_79B9_7F4A_7C15u64 ^ salt;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    }
}

/// Random weights as the bytes a kernel reads, and decoded on the CPU.
fn random_blocks(ty: QuantType, ilv: bool, ilv_pair: bool, rows: usize, cols: usize) -> Result<(Vec<u8>, Vec<f32>), MetalError> {
    let mut next = xorshift(0);
    let be = ty.block_elems();
    let bb = ty.block_bytes();
    let mut raw: Vec<u8> = (0..rows * (cols / be) * bb).map(|_| (next() >> 24) as u8).collect();
    for b in raw.chunks_exact_mut(bb) {
        // Block scale (and the minimum of the K types): 2^-9 .. 2^-8, always finite.
        let d = 0x1C00u16 | (next() & 0x3FF) as u16;
        match ty {
            QuantType::Q3K => b[108..110].copy_from_slice(&d.to_le_bytes()),
            QuantType::Q6K => b[208..210].copy_from_slice(&d.to_le_bytes()),
            QuantType::Q4K | QuantType::Q5K => {
                b[..2].copy_from_slice(&d.to_le_bytes());
                b[2..4].copy_from_slice(&(d ^ 0x155).to_le_bytes());
            }
            _ => b[..2].copy_from_slice(&d.to_le_bytes()),
        }
    }
    let bad = |e: loopy_gguf::GgufError| MetalError::InvalidParams(e.to_string());
    let gt = loopy_gguf::GgmlType::from_u32(ty as u32).map_err(bad)?;
    let mut w = vec![0f32; rows * cols];
    for (src, dst) in raw.chunks_exact((cols / be) * bb).zip(w.chunks_exact_mut(cols)) {
        loopy_gguf::dequantize_row(gt, src, dst).map_err(bad)?;
    }
    let packed = match loopy_gguf::q4q_ilv4_words(gt) {
        Some(_) if ilv && ilv_pair => {
            let mut p = vec![0u8; rows * (cols / 256) * bb];
            loopy_gguf::pack_q4q_ilv4_pair_groups(&raw, bb, cols / 256, rows / 4, &mut p);
            p
        }
        Some(words) if ilv => {
            let mut p = vec![0u8; rows / 4 * (cols / 256) * words * 16];
            loopy_gguf::pack_q4q_ilv4_groups(&raw, bb, cols / 256, words, rows / 4, &mut p);
            p
        }
        None if ilv => return Err(MetalError::InvalidParams(format!("{ty:?} has no interleaved layout"))),
        _ => raw,
    };
    Ok((packed, w))
}

/// Relative RMS error. Infinite if a value is not finite.
fn rel_err(got: &[f32], want: &[f64]) -> f64 {
    let e2: f64 = got.iter().zip(want).map(|(&g, &w)| (g as f64 - w).powi(2)).sum();
    let s2: f64 = want.iter().map(|w| w * w).sum();
    let e = (e2 / s2).sqrt();
    if e.is_finite() { e } else { f64::INFINITY }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4_quant::Qwen4QuantKernels as Old;

    const TYPES: [(QuantType, bool); 19] = [
        (QuantType::IQ1S, true),
        (QuantType::IQ2XXS, true),
        (QuantType::IQ2XS, true),
        (QuantType::IQ2S, true),
        (QuantType::IQ3XXS, true),
        (QuantType::IQ3S, true),
        (QuantType::IQ1S, false),
        (QuantType::IQ2XXS, false),
        (QuantType::IQ2XS, false),
        (QuantType::IQ2S, false),
        (QuantType::IQ3XXS, false),
        (QuantType::IQ3S, false),
        (QuantType::IQ4XS, false),
        (QuantType::Q4_0, false),
        (QuantType::Q8_0, false),
        (QuantType::Q3K, false),
        (QuantType::Q4K, false),
        (QuantType::Q5K, false),
        (QuantType::Q6K, false),
    ];

    fn expected_types() -> Vec<(QuantType, bool, bool)> {
        let mut out = Vec::new();
        for &(ty, ilv) in &TYPES {
            if ilv {
                out.push((ty, true, false));
                if crate::qwen4_quant::ilv_words(ty).is_some() {
                    out.push((ty, true, true));
                }
            } else {
                out.push((ty, false, false));
            }
        }
        out
    }

    fn all_types(k: &NaxQuant, kernel: Kernel) -> Vec<(QuantType, bool, bool)> {
        if kernel == Kernel::Tile { k.tile.clone() } else { k.reg.clone() }
    }

    fn gpu() -> Option<(MetalDevice, Arc<PipelineCache>)> {
        let dev = MetalDevice::system_default().ok()?;
        Some((dev.clone(), Arc::new(PipelineCache::new(dev))))
    }

    /// `None` on a machine without the accelerators, where the tests have nothing to run.
    fn nax(tile_only: bool) -> Option<(MetalDevice, NaxQuant)> {
        let (dev, cache) = gpu()?;
        if let Some(why) = NaxQuant::blocked(&dev) {
            eprintln!("skipped: {why}");
            return None;
        }
        Some((dev, NaxQuant::detect(cache, &TYPES, tile_only).unwrap()))
    }

    #[test]
    fn check_passes_for_every_type() {
        let Some((_, k)) = nax(false) else { return };
        let exp = expected_types();
        assert_eq!(all_types(&k, Kernel::Tile), exp);
        if objc2::available!(macos = 26.2, ios = 26.2) {
            assert_eq!(all_types(&k, Kernel::Reg), exp);
        }
    }

    #[test]
    fn tile_only_leaves_short_windows_alone() {
        let Some((dev, k)) = nax(true) else { return };
        assert_eq!(k.n_types(), (expected_types().len(), 0));
        let b = dev.alloc_private(16, None).unwrap().full_view();
        let m = |rows| Q4Mat { w: b.clone(), ty: QuantType::IQ2XXS, rows, cols: 512, out: b.clone(), out_stride: rows, ilv: true };
        assert!([1, 8, 9, 16].iter().all(|&t| !k.takes(&m(4096), t)));
        assert!([17, 32, 64, 128].iter().all(|&t| k.takes(&m(4096), t)));
        assert!(!k.takes(&m(256), 32) && k.takes(&m(256), 64));
    }

    #[test]
    fn short_windows_are_opt_in() {
        let Some((dev, k)) = nax(false) else { return };
        let b = dev.alloc_private(16, None).unwrap().full_view();
        let m = |ty, rows| Q4Mat { w: b.clone(), ty, rows, cols: 512, out: b.clone(), out_stride: rows, ilv: true };
        let short = k.with_short_windows();
        let has_reg = k.n_types().1 > 0;
        for t in 1..=8 {
            assert!(!k.takes(&m(QuantType::IQ2XXS, 4096), t));
            assert_eq!(short.takes(&m(QuantType::IQ2XXS, 4096), t), has_reg && t > 2);
            assert_eq!(short.takes(&m(QuantType::IQ3S, 4096), t), has_reg && t > 2);
            assert!(!short.takes(&m(QuantType::IQ2XXS, 256), t));
        }
    }

    #[test]
    fn slow_register_kernel_leaves_the_tile_kernel() {
        let Some((dev, k)) = nax(false) else { return };
        let b = dev.alloc_private(16, None).unwrap().full_view();
        let m = |rows| Q4Mat { w: b.clone(), ty: QuantType::IQ2XXS, rows, cols: 512, out: b.clone(), out_stride: rows, ilv: true };
        let k = k.with_short_windows().without_reg();
        assert_eq!(k.n_types(), (expected_types().len(), 0));
        assert!((1..=16).all(|t| !k.takes(&m(4096), t)));
        assert!([17, 32, 64, 80].iter().all(|&t| k.takes(&m(4096), t)));
        assert!(k.ready().is_ok());
    }

    /// Times of an M6 in ms, usual kernels and accelerators. The matrices have the sizes of the real
    /// model.
    #[test]
    fn speed_check_ignores_noise() {
        let faster = NaxQuant::clearly_faster;
        // Windows of 16 tokens. In the second row other GPU work hit one pass.
        assert!(faster(&[(3.07, 1.55), (3.06, 1.53), (3.10, 1.63)], 3));
        assert!(faster(&[(3.07, 1.55), (3.06, 10.25), (3.10, 1.63)], 3));
        assert!(!faster(&[(3.07, 1.55), (3.06, 10.25), (3.10, 6.63)], 3));
        // 8 tokens: a clear gain, a gain with one bad pair, and two of five pairs slower.
        assert!(faster(&[(1.69, 1.40), (1.70, 1.41), (1.68, 1.39), (1.69, 1.42), (1.71, 1.40)], 1));
        assert!(faster(&[(1.69, 1.40), (1.70, 2.90), (1.68, 1.39), (1.69, 1.42), (1.71, 1.40)], 1));
        assert!(!faster(&[(1.69, 1.40), (1.70, 2.90), (1.68, 1.69), (1.69, 1.42), (1.71, 1.40)], 1));
        // The GPU doubles its clock halfway. Each pair still shows that nothing is gained.
        assert!(!faster(&[(3.60, 3.55), (3.58, 3.60), (3.57, 1.80), (1.80, 1.79), (1.79, 1.80)], 1));
        // Too small a gain, equal, failed passes, a clock that stood still, nothing measured.
        assert!(!faster(&[(1.80, 1.73); 5], 1));
        assert!(!faster(&[(1.80, 1.80); 5], 5));
        assert!(!faster(&[(1.80, f64::INFINITY); 5], 5));
        assert!(!faster(&[(0.0, 0.0); 3], 3));
        assert!(!faster(&[], 0));
    }

    /// Every window length gives bit for bit the numbers of the longest one of its pipeline, also
    /// with garbage behind the last token and in an engine loaded again.
    #[test]
    fn short_remainders_repeat_exactly() {
        const COLS: usize = 512;
        const ROWS: usize = 1100;
        let Some((dev, first)) = nax(false) else { return };
        let Some((_, second)) = nax(false) else { return };
        assert_eq!((&first.tile, &first.reg), (&second.tile, &second.reg));
        // NaN, 0 and the largest halves, as the staged activations of an earlier pass could be.
        let garbage: Vec<u16> = (0..NaxQuant::x_halves(COLS as u32, 64)).map(|i| [0x7E00, 0, 0x7BFF, 0xFC00][i % 4]).collect();
        let x: Vec<f32> = (0..64 * COLS).map(|i| ((i * 7919) % 2001) as f32 / 1000.0 - 1.0).collect();
        let xb = dev.alloc_shared_init(&x, None).unwrap().full_view();
        for (ty, ilv, ilv_pair) in expected_types() {
            let wb = dev.alloc_shared_init(&random_blocks(ty, ilv, ilv_pair, ROWS, COLS).unwrap().0, None).unwrap().full_view();
            let run = |k: &NaxQuant, kernel: Kernel, nt: u32| {
                let y = dev.alloc_shared_init(&vec![-7.0f32; 64 * ROWS], None).unwrap();
                let m = Q4Mat { w: wb.clone(), ty, rows: ROWS as u32, cols: COLS as u32, out: y.full_view(), out_stride: ROWS as u32, ilv };
                let xh = dev.alloc_shared_init(&garbage, None).unwrap().full_view();
                let cmd = CommandBatch::begin(&dev, None, None).unwrap();
                k.stage(&cmd, &xb, &xh, COLS as u32, nt).unwrap();
                cmd.memory_barrier_buffers();
                k.encode(&cmd, kernel, &m, &xh, COLS as u32, 0, nt).unwrap();
                cmd.commit_and_wait().unwrap();
                y.read_vec::<f32>(64 * ROWS)
            };
            let mut sets = vec![(Kernel::Tile, 32, vec![1, 2, 5, 16, 17, 31]), (Kernel::Tile, 64, vec![33, 40, 49, 63])];
            if first.reg.contains(&(ty, ilv, ilv_pair)) {
                // T=1..8 use M=8 register pipeline; T=9..32 use M=16 register pipeline.
                sets.push((Kernel::Reg, 8, (1..=7).collect()));
                sets.push((Kernel::Reg, 32, (9..=31).collect()));
            }
            for (kernel, longest, windows) in sets {
                let want = run(&first, kernel, longest);
                assert!(want[..longest as usize * ROWS].iter().all(|v| v.is_finite()));
                assert!(run(&second, kernel, longest) == want, "{ty:?} {kernel:?} differs after loading again");
                for nt in windows {
                    let got = run(&second, kernel, nt);
                    let n = nt as usize * ROWS;
                    assert!(got[..n] == want[..n], "{ty:?} ilv {ilv} pair {ilv_pair} {kernel:?} T{nt}");
                    assert!(got[n..].iter().all(|v| *v == -7.0), "{ty:?} ilv {ilv} pair {ilv_pair} {kernel:?} T{nt} wrote behind the window");
                }
            }
        }
    }

    #[test]
    fn failed_check_turns_the_kernels_off() {
        let Some((_, cache)) = gpu() else { return };
        let Ok(mut k) = NaxQuant::new(cache.clone(), false) else { return };
        // The kernels round to halves, so none is right to 1e-6.
        k.max_err = 1e-6;
        k.check_weights(&[(QuantType::IQ2S, true)]);
        let err = k.ready().unwrap_err();
        assert!(err.contains("IQ2S is off by"), "{err}");
        assert!(NaxQuant::detect(cache, &[(QuantType::Q2K, false)], false).is_err());
    }

    #[test]
    fn wrong_numbers_are_caught() {
        let want = vec![1.0f64; 6400];
        let mut got = vec![1.0f32; 6400];
        assert_eq!(rel_err(&got, &want), 0.0);
        got[17] = 1.5;
        assert!(rel_err(&got, &want) > MAX_CHECK_ERR);
        got[17] = f32::NAN;
        assert_eq!(rel_err(&got, &want), f64::INFINITY);
        assert_eq!(rel_err(&[0.0; 4], &[0.0; 4]), f64::INFINITY);
    }

    #[test]
    fn broken_library_turns_the_kernels_off() {
        let Some((dev, _)) = gpu() else { return };
        if NaxQuant::blocked(&dev).is_some() {
            return;
        }
        let dir = std::env::temp_dir().join(format!("loopy_nax_lib_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let cache = || Arc::new(PipelineCache::with_metallib_dir(dev.clone(), Some(dir.clone())));
        let ws = [(QuantType::IQ1S, false)];
        // A bad 26.2 library costs only that kernel.
        std::fs::write(dir.join("q4q_nax_reg.metallib"), b"not a library").unwrap();
        let some = NaxQuant::detect(cache(), &ws, false).unwrap().n_types();
        std::fs::write(dir.join("q4q_nax_tile.metallib"), b"not a library").unwrap();
        let none = NaxQuant::detect(cache(), &ws, false);
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(some, (1, 0));
        assert!(none.unwrap_err().contains("q4q_nax_tile"));
    }

    /// Every type and window length against the usual kernels, with rows, strides and token counts that
    /// leave partial tiles, and with sentinels around the outputs.
    #[test]
    fn matches_usual_kernels() {
        for tile_only in [false, true] {
            let Some((dev, k)) = nax(tile_only) else { return };
            let old = Old::new(k.cache.clone());
            for (ty, ilv, ilv_pair) in expected_types() {
                // 1100 rows run on the tile kernel, 100 on the register kernel.
                for (rows, cols, xs) in [(1100usize, 1024usize, 1088usize), (100, 2048, 2048)] {
                    let (raw, w) = random_blocks(ty, ilv, ilv_pair, rows, cols).unwrap();
                    drop(w);
                    let wb = dev.alloc_shared_init(&raw, None).unwrap().full_view();
                    for nt in [3usize, 8, 9, 16, 17, 32, 33, 48, 63, 64, 65, 80, 100, 128] {
                        let os = rows + 4;
                        let x: Vec<f32> = (0..nt * xs).map(|i| ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 44) as f32 / 524288.0 - 1.0).collect();
                        let xb = dev.alloc_shared_init(&x, None).unwrap().full_view();
                        let xh = dev.alloc_private(2 * NaxQuant::x_halves(xs as u32, nt as u32), None).unwrap().full_view();
                        let run = |nax: bool| {
                            let y = dev.alloc_shared_init(&vec![-7.0f32; (nt + 1) * os], None).unwrap();
                            let m = Q4Mat { w: wb.clone(), ty, rows: rows as u32, cols: cols as u32, out: y.full_view(), out_stride: os as u32, ilv };
                            let cmd = CommandBatch::begin(&dev, None, None).unwrap();
                            if nax {
                                k.stage(&cmd, &xb, &xh, xs as u32, nt as u32).unwrap();
                                cmd.memory_barrier_buffers();
                                k.mats(&cmd, &[m], &xh, xs as u32, nt as u32).unwrap();
                            } else if !Old::mmh_supports(ty) {
                                let rt = [1, 2, 4, 8].into_iter().find(|rt| nt as u32 <= 8 * rt).unwrap_or(8);
                                old.mma_multi_tiled(&cmd, &[m], &xb, xs as u32, nt as u32, 2, rt, 4, true).unwrap();
                            } else {
                                old.to_half(&cmd, &xb, &xh, xs as u32, nt as u32).unwrap();
                                cmd.memory_barrier_buffers();
                                old.mmh_multi(&cmd, &[m], &xh, xs as u32, nt as u32, 1, 4, 1, None).unwrap();
                            }
                            cmd.commit_and_wait().unwrap();
                            y.read_vec::<f32>((nt + 1) * os)
                        };
                        let (a, b) = (run(true), run(false));
                        let inside = |i: usize| i % os < rows && i < nt * os;
                        assert!(a.iter().enumerate().all(|(i, &v)| inside(i) || v == -7.0), "{ty:?} T{nt} wrote outside");
                        let pick = |v: &[f32]| v.iter().enumerate().filter(|(i, _)| inside(*i)).map(|(_, &v)| v).collect::<Vec<_>>();
                        let e = rel_err(&pick(&a), &pick(&b).iter().map(|&v| v as f64).collect::<Vec<_>>());
                        assert!(e < 5e-4, "{ty:?} ilv {ilv} {rows}x{cols} T{nt} tile_only {tile_only}: {e:.1e}");
                    }
                }
            }
        }
    }
}
