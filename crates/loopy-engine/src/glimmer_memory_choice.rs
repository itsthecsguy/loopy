//! Decides on the device how many Glimmer layers to keep in RAM, and remembers it.
//!
//! Streaming the last layers from storage is safe but slow; keeping all of them in RAM is fast only when
//! the system really has that much memory, which no API tells. So the first load times a few real passes
//! with the safe setup and with all layers, keeps the faster one, and stores the answer. Anything that
//! goes wrong with the bigger setup (GPU out of memory, the system closing the app) rules it out for good.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::glimmer_residency::GPU_MARGIN_BYTES;

/// How far weights and `GPU_MARGIN_BYTES` may exceed the GPU limit for all layers to be worth a try.
/// 52 layers and the drafter do so by 1.2 GiB on a 12 GB phone (8 GiB limit), which works on a Mac held to
/// that limit, and by 3.9 GiB on an 8 GB phone (~5.3 GiB), which was not tried.
const MAX_OVER_LIMIT: usize = 1536 << 20;
/// The bigger setup must save at least this share of a step to be chosen.
const MIN_GAIN: f64 = 0.10;
/// Dirty memory the engine needs besides the mapped weights, with some room to spare.
pub const MIN_AVAILABLE_BYTES: usize = 1536 << 20;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MemoryChoice {
    /// Device, GPU limit and model files this answer is for.
    pub key: String,
    /// The safe layer count it was compared with.
    pub base: usize,
    /// Layers to keep in RAM; `None` before the measurement.
    pub layers: Option<usize>,
    /// Layer counts that ran out of memory or got the app closed.
    pub failed: Vec<usize>,
    /// Set on disk while a bigger setup is being tried for the first time.
    pub trying: Option<usize>,
    /// `(layers, ms)` of one draft and verify step.
    pub measured: Vec<(usize, f64)>,
}

impl MemoryChoice {
    /// The stored answer for `key`, or an empty one.
    pub fn load(path: &Path, key: &str, base: usize) -> Self {
        Self::read(path)
            .filter(|c| c.key == key && c.base == base)
            .unwrap_or_else(|| Self { key: key.into(), base, ..Default::default() })
    }

    /// The stored answer, whatever it is for.
    pub fn read(path: &Path) -> Option<Self> {
        serde_json::from_slice(&std::fs::read(path).ok()?).ok()
    }

    /// Replaces the file in one step, so that a crash cannot leave half of it.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, serde_json::to_vec(self)?)?;
        std::fs::rename(&tmp, path)
    }

    fn rule_out(&mut self, layers: usize) {
        if !self.failed.contains(&layers) {
            self.failed.push(layers);
        }
        self.trying = None;
        self.layers = Some(self.base);
    }

    /// Call after the system closed the app or the GPU ran out of memory. Rules out the bigger setup and
    /// returns true if that one was in use, so the safe setup is worth a try.
    pub fn step_down(path: &Path) -> bool {
        let Some(mut c) = Self::read(path) else { return false };
        let Some(n) = c.trying.or(c.layers).filter(|&n| n != c.base) else { return false };
        c.rule_out(n);
        // Without a stored answer the bigger setup could be tried again, so report only what is on disk.
        c.save(path).is_ok()
    }

    pub fn summary(&self) -> String {
        let ms: Vec<String> = self.measured.iter().map(|(n, ms)| format!("{n}L {ms:.0} ms")).collect();
        let mut s = match self.layers {
            Some(n) => format!("{n} layers in RAM"),
            None => format!("{} layers in RAM, not measured", self.base),
        };
        if !ms.is_empty() {
            s += &format!(" ({})", ms.join(", "));
        }
        if !self.failed.is_empty() {
            s += &format!(", ruled out {:?}", self.failed);
        }
        s
    }
}

/// Whether all layers may be tried at all with `weights` bytes of target and drafter.
pub fn worth_trying(weights: usize, gpu_limit: usize) -> bool {
    gpu_limit > 0 && weights + GPU_MARGIN_BYTES <= gpu_limit + MAX_OVER_LIMIT
}

/// Loads the best setup: `choice.base` layers in RAM or `all`. `enough_memory` is false when only the safe
/// setup should be used this time, `may_measure` when a first measurement has to wait (heat). `measure`
/// returns the ms of one step, or `None` if `all` layers are out of the question (see `worth_trying`).
/// `save` stores the choice and says whether that worked.
pub fn load_best<T>(
    choice: &mut MemoryChoice,
    all: usize,
    enough_memory: bool,
    may_measure: bool,
    mut load: impl FnMut(usize) -> Result<T>,
    mut measure: impl FnMut(&mut T) -> Result<Option<f64>>,
    mut save: impl FnMut(&MemoryChoice) -> bool,
) -> Result<T> {
    let base = choice.base;
    // A trial that was cut off without a crash report (the user left the app) says nothing.
    choice.trying = None;
    if all <= base || !enough_memory || choice.failed.contains(&all) || choice.layers == Some(base) {
        return load(base);
    }
    if choice.layers == Some(all) {
        match load(all) {
            Err(e) if e.is_out_of_memory() => {
                choice.rule_out(all);
                save(choice);
                return load(base);
            }
            r => return r,
        }
    }

    let mut small = load(base)?;
    if !may_measure {
        return Ok(small);
    }
    let Some(small_ms) = measure(&mut small)? else { return Ok(small) };
    choice.trying = Some(all);
    if !save(choice) {
        // Without the mark on disk a crash would repeat on every launch.
        choice.trying = None;
        return Ok(small);
    }
    drop(small);
    let big = load(all).and_then(|mut e| {
        let ms = measure(&mut e)?.unwrap_or(f64::INFINITY);
        Ok((e, ms))
    });
    choice.trying = None;
    match big {
        Ok((e, ms)) => {
            choice.measured = vec![(base, small_ms), (all, ms)];
            let better = ms <= small_ms * (1.0 - MIN_GAIN);
            choice.layers = Some(if better { all } else { base });
            save(choice);
            if better {
                return Ok(e);
            }
            // `e` is dropped here, before the smaller setup is loaded again.
        }
        Err(e) => {
            choice.measured = vec![(base, small_ms)];
            // Other errors, such as the app going to the background, do not count against it.
            if e.is_out_of_memory() {
                choice.rule_out(all);
            }
            save(choice);
        }
    }
    load(base)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::EngineError;
    use loopy_metal::MetalError;

    /// Enough memory, cool enough to measure.
    const GOOD: (bool, bool) = (true, true);

    fn oom() -> EngineError {
        EngineError::Metal(MetalError::CommandExecution {
            status: 5,
            message: "Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)".into(),
        })
    }

    fn fresh() -> MemoryChoice {
        MemoryChoice { key: "k".into(), base: 44, ..Default::default() }
    }

    /// Runs `load_best` with fake engines; returns the result, the load order and the saved states.
    fn go(
        c: &mut MemoryChoice,
        now: (bool, bool),
        load: impl Fn(usize) -> Result<usize>,
        ms: impl Fn(usize) -> Result<f64>,
    ) -> (Result<usize>, Vec<usize>, Vec<MemoryChoice>) {
        let (mut loads, mut saves) = (Vec::new(), Vec::new());
        let r = load_best(
            c,
            52,
            now.0,
            now.1,
            |n| {
                loads.push(n);
                load(n)
            },
            |e| ms(*e).map(Some),
            |c| {
                saves.push(c.clone());
                true
            },
        );
        (r, loads, saves)
    }

    #[test]
    fn keeps_the_faster_setup_and_remembers_it() {
        let mut c = fresh();
        let (r, loads, saves) = go(&mut c, GOOD, Ok, |n| Ok(if n == 52 { 130.0 } else { 400.0 }));
        assert_eq!((r.unwrap(), loads), (52, vec![44, 52]));
        assert_eq!(saves[0].trying, Some(52), "the trial must be on disk before it starts");
        assert_eq!((c.layers, c.trying), (Some(52), None));
        let (r, loads, _) = go(&mut c, GOOD, Ok, |_| panic!("measured twice"));
        assert_eq!((r.unwrap(), loads), (52, vec![52]));
    }

    #[test]
    fn small_gain_is_not_worth_the_memory() {
        let mut c = fresh();
        let (r, loads, _) = go(&mut c, GOOD, Ok, |n| Ok(if n == 52 { 95.0 } else { 100.0 }));
        assert_eq!((r.unwrap(), loads), (44, vec![44, 52, 44]));
        assert_eq!(c.layers, Some(44));
    }

    #[test]
    fn out_of_memory_rules_it_out_for_good() {
        for at_load in [true, false] {
            let mut c = fresh();
            let load = |n| if n == 52 && at_load { Err(oom()) } else { Ok(n) };
            let (r, _, _) = go(&mut c, GOOD, load, |n| if n == 52 { Err(oom()) } else { Ok(400.0) });
            assert_eq!(r.unwrap(), 44);
            assert_eq!((&c.failed, c.layers), (&vec![52], Some(44)));
            let (r, loads, _) = go(&mut c, GOOD, Ok, |_| Ok(1.0));
            assert_eq!((r.unwrap(), loads), (44, vec![44]));
        }
    }

    #[test]
    fn remembered_setup_that_stops_fitting_steps_down() {
        let mut c = MemoryChoice { layers: Some(52), ..fresh() };
        let (r, loads, saves) = go(&mut c, GOOD, |n| if n == 52 { Err(oom()) } else { Ok(n) }, |_| Ok(1.0));
        assert_eq!((r.unwrap(), loads), (44, vec![52, 44]));
        assert_eq!(saves.last().unwrap().failed, [52]);
    }

    #[test]
    fn other_errors_do_not_rule_it_out() {
        let mut c = fresh();
        let fail = |n| if n == 52 { Err(EngineError::Cancelled) } else { Ok(400.0) };
        let (r, _, _) = go(&mut c, GOOD, Ok, fail);
        assert_eq!(r.unwrap(), 44);
        assert_eq!((c.layers, c.failed.len()), (None, 0), "tried again on the next load");
    }

    #[test]
    fn bad_moment_uses_the_safe_setup_without_forgetting() {
        let mut c = MemoryChoice { layers: Some(52), ..fresh() };
        let (r, loads, saves) = go(&mut c, (false, true), Ok, |_| panic!("no trial now"));
        assert_eq!((r.unwrap(), loads, saves.len()), (44, vec![44], 0));
        assert_eq!(c.layers, Some(52));
    }

    #[test]
    fn heat_delays_the_measurement_only() {
        let mut c = fresh();
        let (r, loads, _) = go(&mut c, (true, false), Ok, |_| panic!("measured while hot"));
        assert_eq!((r.unwrap(), loads, c.layers), (44, vec![44], None));
        c.layers = Some(52);
        let (r, loads, _) = go(&mut c, (true, false), Ok, |_| panic!("already known"));
        assert_eq!((r.unwrap(), loads), (52, vec![52]));
    }

    #[test]
    fn far_too_large_weights_are_never_tried() {
        let mut loads = Vec::new();
        let r = load_best(
            &mut fresh(),
            52,
            true,
            true,
            |n| {
                loads.push(n);
                Ok(n)
            },
            |_| Ok(None),
            |_| panic!("nothing to store"),
        );
        assert_eq!((r.unwrap(), loads), (44, vec![44]));
    }

    #[test]
    fn no_trial_when_the_mark_cannot_be_stored() {
        let mut loads = Vec::new();
        let r = load_best(
            &mut fresh(),
            52,
            true,
            true,
            |n| {
                loads.push(n);
                Ok(n)
            },
            |_| Ok(Some(1.0)),
            |_| false,
        );
        assert_eq!((r.unwrap(), loads), (44, vec![44]));
    }

    #[test]
    fn a_crash_steps_down_once() {
        let path = std::env::temp_dir().join(format!("loopy_memory_choice_{}.json", std::process::id()));
        let _ = std::fs::remove_file(&path);
        assert!(!MemoryChoice::step_down(&path), "nothing stored");
        for c in [
            MemoryChoice { trying: Some(52), ..fresh() },
            MemoryChoice { layers: Some(52), ..fresh() },
        ] {
            c.save(&path).unwrap();
            assert!(MemoryChoice::step_down(&path));
            let c = MemoryChoice::load(&path, "k", 44);
            assert_eq!((c.failed, c.layers, c.trying), (vec![52], Some(44), None));
            assert!(!MemoryChoice::step_down(&path), "already at the safe setup");
        }
        assert_eq!(MemoryChoice::load(&path, "other model", 44).failed, Vec::<usize>::new());
        std::fs::write(&path, b"{broken").unwrap();
        assert_eq!(MemoryChoice::load(&path, "k", 44), fresh());
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn only_phones_with_enough_gpu_memory_try() {
        let weights = (7900 + 788) << 20; // as loaded: 52 layers with the 1-bit head, and the drafter
        assert!(worth_trying(weights, 8 << 30));
        assert!(!worth_trying(weights, (16 << 30) / 3), "8 GB phone");
        assert!(!worth_trying(weights, 0), "unknown limit");
    }
}
