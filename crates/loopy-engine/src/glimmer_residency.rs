//! How the Glimmer weights stay resident on the GPU when target and drafter do not fit together.
//!
//! Below `recommendedMaxWorkingSetSize` one `MTLResidencySet` with all target weights on every command
//! buffer is ideal (`Whole`). Above it, the drafter pass evicts that set and the next target pass waits
//! until all of it is wired again before its first layer may start. `Pinned` splits the weights: most
//! buffers go into one set that target *and* drafter command buffers use, so it is never evicted, and
//! each remaining buffer has its own set, used only by the command buffers that read it.

use std::sync::Arc;

use loopy_metal::{CommandBatch, MetalBuffer, MetalDevice, ResidencySet};

/// Room for the KV cache, scratch buffers and other users of the GPU besides the mapped weights.
/// Measured: ~0.4 GiB KV and scratch; less than ~0.3 GiB of slack gave stalls and out-of-memory errors.
pub const GPU_MARGIN_BYTES: usize = 768 << 20;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ResidencyMode {
    /// `Whole` when target and drafter fit below the GPU limit, else `Pinned`.
    #[default]
    Auto,
    /// One set with all target weights.
    Whole,
    /// A pinned set used by every command buffer plus one set per remaining buffer.
    Pinned,
    /// No sets for the target: Metal makes the bound buffers resident by itself.
    Off,
}

impl ResidencyMode {
    /// `LOOPY_GLIMMER_RESIDENCY`: `0`/`off`, `1`/`on`/`whole`, `pinned` or `auto`.
    pub fn from_env() -> Option<Self> {
        Self::parse(&std::env::var("LOOPY_GLIMMER_RESIDENCY").ok()?)
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "0" | "false" | "off" => Some(Self::Off),
            "1" | "true" | "on" | "whole" => Some(Self::Whole),
            "pinned" => Some(Self::Pinned),
            "auto" => Some(Self::Auto),
            _ => None,
        }
    }

    /// Settles `Auto` for `target` and `drafter` bytes of weights under a GPU limit (0 = unknown).
    pub fn resolve(self, target: usize, drafter: usize, limit: usize) -> Self {
        match self {
            Self::Auto if drafter > 0 && limit > 0 && target + drafter + GPU_MARGIN_BYTES > limit => Self::Pinned,
            Self::Auto => Self::Whole,
            m => m,
        }
    }
}

/// The GPU working-set limit; `LOOPY_GPU_LIMIT_MB` pretends it is smaller (to try a phone's limit on a Mac).
pub fn gpu_limit(device: &MetalDevice) -> usize {
    let real = device.recommended_max_working_set_size();
    match std::env::var("LOOPY_GPU_LIMIT_MB").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(mb) if mb > 0 && real > 0 => real.min(mb << 20),
        Some(mb) if mb > 0 => mb << 20,
        _ => real,
    }
}

/// Bytes of target weights that may stay resident next to the drafter.
pub fn pin_budget(limit: usize, drafter: usize) -> usize {
    limit.saturating_sub(drafter).saturating_sub(GPU_MARGIN_BYTES)
}

/// Which of the buffers with these sizes to pin: in order, as long as they fit.
pub fn choose_pinned(sizes: &[usize], budget: usize) -> Vec<bool> {
    let mut left = budget;
    sizes
        .iter()
        .map(|&s| {
            let fits = s <= left;
            if fits {
                left -= s;
            }
            fits
        })
        .collect()
}

/// Indices into `bufs` of the unique buffers among `used`; adds the ones that are not there yet.
fn indices_of(bufs: &mut Vec<Arc<MetalBuffer>>, used: &[&Arc<MetalBuffer>]) -> Vec<usize> {
    let mut out = Vec::new();
    for &b in used {
        let i = bufs.iter().position(|x| Arc::ptr_eq(x, b)).unwrap_or_else(|| {
            bufs.push(b.clone());
            bufs.len() - 1
        });
        if !out.contains(&i) {
            out.push(i);
        }
    }
    out
}

/// The residency sets of the target weights in `ResidencyMode::Pinned`.
pub struct LayerResidency {
    pinned: Option<ResidencySet>,
    pinned_bytes: usize,
    /// One set per buffer outside `pinned`.
    own: Vec<Option<ResidencySet>>,
    layers: Vec<Vec<usize>>,
    head: Vec<usize>,
}

impl LayerResidency {
    /// `head` are the buffers of the LM head and the streaming slots, which are pinned first; `layers`
    /// the buffers of each target layer. `None` when the device cannot create residency sets.
    pub fn new(
        device: &MetalDevice,
        head: &[&Arc<MetalBuffer>],
        layers: &[Vec<&Arc<MetalBuffer>>],
        budget: usize,
    ) -> Option<Self> {
        let mut bufs = Vec::new();
        let head = indices_of(&mut bufs, head);
        let layers = layers.iter().map(|l| indices_of(&mut bufs, l)).collect();
        let sizes: Vec<usize> = bufs.iter().map(|b| b.len()).collect();
        let pin = choose_pinned(&sizes, budget);

        let set_of = |label: &str, members: &mut dyn Iterator<Item = &MetalBuffer>| {
            let set = device.new_residency_set(1, Some(label)).ok()?;
            set.add_buffers(members);
            set.commit();
            Some(set)
        };
        let pinned = if pin.contains(&true) {
            let mut members = bufs.iter().zip(&pin).filter(|(_, &p)| p).map(|(b, _)| b.as_ref());
            Some(set_of("glimmer_pinned", &mut members)?)
        } else {
            None
        };
        let mut own = Vec::with_capacity(bufs.len());
        for (b, &p) in bufs.iter().zip(&pin) {
            own.push(if p { None } else { Some(set_of("glimmer_chunk", &mut std::iter::once(b.as_ref()))?) });
        }
        let pinned_bytes = sizes.iter().zip(&pin).filter(|(_, &p)| p).map(|(s, _)| s).sum();
        let this = Self { pinned, pinned_bytes, own, layers, head };
        this.request();
        Some(this)
    }

    /// Gives `cmd` the pinned set and the sets of target layer `il`.
    pub fn use_layer<'a>(&'a self, cmd: &CommandBatch<'a>, il: usize) {
        self.use_sets(cmd, &self.layers[il]);
    }

    pub fn use_head<'a>(&'a self, cmd: &CommandBatch<'a>) {
        self.use_sets(cmd, &self.head);
    }

    /// For drafter command buffers: keeps the pinned weights from being evicted for the drafter.
    pub fn use_pinned<'a>(&'a self, cmd: &CommandBatch<'a>) {
        self.use_sets(cmd, &[]);
    }

    fn use_sets<'a>(&'a self, cmd: &CommandBatch<'a>, idx: &[usize]) {
        for s in self.pinned.iter().chain(idx.iter().filter_map(|&i| self.own[i].as_ref())) {
            cmd.use_residency_set(s);
        }
    }

    pub fn pinned_bytes(&self) -> usize {
        self.pinned_bytes
    }

    pub fn request(&self) {
        self.pinned.iter().for_each(ResidencySet::request_residency);
    }

    pub fn end(&self) {
        self.pinned.iter().chain(self.own.iter().flatten()).for_each(ResidencySet::end_residency);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: usize = 1 << 30;
    // 2.5 bpw target with 52 and with 44 layers in RAM (incl. streaming slots), Q2 drafter with its reserve.
    const T52: usize = 7900 << 20;
    const T44: usize = 7072 << 20;
    const DFL: usize = (788 + 256) << 20;

    #[test]
    fn auto_keeps_one_set_below_the_limit() {
        let auto = ResidencyMode::Auto;
        assert_eq!(auto.resolve(T52, DFL, 12 * GIB), ResidencyMode::Whole);
        assert_eq!(auto.resolve(T52, 0, 8 * GIB), ResidencyMode::Whole);
        assert_eq!(auto.resolve(T44, DFL, 9 * GIB), ResidencyMode::Whole);
        // Unknown limit: today's behaviour.
        assert_eq!(auto.resolve(T52, DFL, 0), ResidencyMode::Whole);
    }

    #[test]
    fn auto_pins_above_the_limit() {
        assert_eq!(ResidencyMode::Auto.resolve(T52, DFL, 8 * GIB), ResidencyMode::Pinned);
        assert_eq!(ResidencyMode::Auto.resolve(T44, DFL, 8 * GIB), ResidencyMode::Pinned);
        assert_eq!(ResidencyMode::Whole.resolve(T52, DFL, 8 * GIB), ResidencyMode::Whole);
        assert_eq!(ResidencyMode::Off.resolve(T52, DFL, 8 * GIB), ResidencyMode::Off);
    }

    #[test]
    fn pinned_weights_and_drafter_stay_below_the_limit() {
        for limit in [0, GIB / 2, 5 * GIB + GIB / 3, 8 * GIB, 12 * GIB] {
            let b = pin_budget(limit, DFL);
            assert!(b == 0 || b + DFL + GPU_MARGIN_BYTES <= limit);
        }
        let sizes = [161 << 20, 512 << 20, 512 << 20, 100 << 20];
        assert_eq!(choose_pinned(&sizes, 700 << 20), [true, true, false, false]);
        assert_eq!(choose_pinned(&sizes, 800 << 20), [true, true, false, true]);
        assert_eq!(choose_pinned(&sizes, 0), [false; 4]);
        assert_eq!(choose_pinned(&sizes, usize::MAX), [true; 4]);
    }

    #[test]
    fn mode_names() {
        for (s, m) in [("0", ResidencyMode::Off), ("whole", ResidencyMode::Whole), ("1", ResidencyMode::Whole)] {
            assert_eq!(ResidencyMode::parse(s), Some(m));
        }
        assert_eq!(ResidencyMode::parse(" pinned "), Some(ResidencyMode::Pinned));
        assert_eq!(ResidencyMode::parse("bogus"), None);
    }

    #[test]
    fn ora19_exl3_fits_whole_resident_in_8gib_with_drafter() {
        // Ora 1.9bpw EXL3: 6.61 GB total minus ~347 MB CPU-only HAD128_IQ2_XXS embed_tokens
        // = ~6.26 GB (~5970 MiB) GPU weights (all 52 layers + EXL3 K2 lm_head).
        const ORA19_GPU: usize = 5970 << 20;
        const DFL_FULL: usize = 788 << 20;
        const DFL_STREAMED_2SLOT: usize = 280 << 20;
        const { assert!(ORA19_GPU + DFL_FULL + GPU_MARGIN_BYTES <= 8 * GIB) };
        assert_eq!(ResidencyMode::Auto.resolve(ORA19_GPU, DFL_FULL, 8 * GIB), ResidencyMode::Whole);
        assert_eq!(
            ResidencyMode::Auto.resolve(ORA19_GPU, DFL_STREAMED_2SLOT, 8 * GIB),
            ResidencyMode::Whole
        );
        assert_eq!(ResidencyMode::Auto.resolve(ORA19_GPU, 0, 8 * GIB), ResidencyMode::Whole);
    }
}
