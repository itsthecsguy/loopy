//! Decides on the device how many Glimmer layers to keep in RAM, and remembers it.
//!
//! Streaming the last layers from storage is safe but slow; keeping all of them in RAM is fast only when
//! the system really has that much memory, which no API tells. So the first load times a few real passes
//! with the safe setup and with all layers, keeps the faster one, and stores the answer. Anything that
//! goes wrong with the bigger setup later (GPU out of memory, the system closing the app, several slow
//! replies in a row) rules it out for good.
//!
//! When even the best of these is so slow that drafting may cost more than it brings, all layers without the
//! drafter are timed too.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::glimmer_residency::GPU_MARGIN_BYTES;

/// How far weights and `GPU_MARGIN_BYTES` may exceed the GPU limit for all layers to be worth a try.
/// 52 layers and the drafter do so by 1.2 GiB on a 12 GB phone (8 GiB limit), which works on a Mac held to
/// that limit, and by 3.9 GiB on an 8 GB phone (~5.3 GiB), which was not tried.
const MAX_OVER_LIMIT: usize = 1536 << 20;
/// Another setup must save at least this share of the time to be chosen, see `clearly_faster`.
const MIN_GAIN: f64 = 0.10;
/// Trials that may start without finishing, for example because the user left the app.
const MAX_TRIALS: u32 = 3;
/// A reply is slow when its median target pass takes this many times as long as with the safe setup.
const SLOW: f64 = 1.25;
/// Slow replies in a row after which the bigger setup is given up.
const MAX_SLOW_REPLIES: u32 = 3;
/// Tokens one draft and verify step brings: the mean over 37 prompts (3.09-3.71 per prompt).
const TOKENS_PER_STEP: f64 = 3.36;
/// ms per token without the drafter that an iPhone 17 Pro has shown with all layers. Decides together with
/// the measured time only whether it is worth another load to measure this on the device.
const PLAIN_MS: f64 = 280.0;
/// Dirty memory the engine needs besides the mapped weights, with some room to spare.
pub const MIN_AVAILABLE_BYTES: usize = 1536 << 20;

/// How the model is loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Setup {
    /// Layers in RAM.
    pub layers: usize,
    pub drafter: bool,
}

/// Times of one setup in ms.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StepTime {
    /// Mean of a draft and an 8-token target pass together.
    pub step: f64,
    /// Median of the same. 0 in files of older versions.
    #[serde(default)]
    pub typical: f64,
    /// Median of the target pass alone, comparable to what
    /// `MetalGlimmerEngine::take_verify_median_ms` says about a reply.
    pub target: f64,
    /// Mean of a target pass over a single token, as without the drafter.
    pub plain: f64,
}

impl StepTime {
    /// From the ms of the single steps, of which there must be at least one.
    pub fn new(mut steps: Vec<f64>, target: f64, plain: f64) -> Self {
        steps.sort_by(f64::total_cmp);
        let n = steps.len();
        let typical = (steps[(n - 1) / 2] + steps[n / 2]) / 2.0;
        Self { step: steps.iter().sum::<f64>() / n as f64, typical, target, plain }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MemoryChoice {
    /// Device, GPU limit and model files this answer is for.
    pub key: String,
    /// The safe layer count it was compared with.
    pub base: usize,
    /// Layers to keep in RAM; `None` before the measurement.
    pub layers: Option<usize>,
    /// Do without the drafter and keep all layers in RAM, because this was faster.
    pub no_drafter: bool,
    /// ms per token without the drafter, if that was measured.
    pub plain_ms: Option<f64>,
    /// Layer counts that ran out of memory, got the app closed or became slow.
    pub failed: Vec<usize>,
    /// What was loaded last, stored before loading it, so that a crash is blamed on the right one.
    pub running: Option<Setup>,
    /// Trials started so far.
    pub trials: u32,
    /// Slow replies in a row with the bigger setup.
    pub slow_replies: u32,
    pub measured: Vec<(usize, StepTime)>,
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
        self.layers = Some(self.base);
        self.no_drafter = false;
    }

    /// Call after the system closed the app or the GPU ran out of memory. Goes back to the safe setup and
    /// returns true if another one was in use.
    pub fn step_down(path: &Path) -> bool {
        let Some(mut c) = Self::read(path) else { return false };
        let Some(n) = c.running.filter(|s| s.layers != c.base).map(|s| s.layers) else { return false };
        c.rule_out(n);
        c.running = None;
        // Without a stored answer the bigger setup could be tried again, so report only what is on disk.
        c.save(path).is_ok()
    }

    /// Call after a reply with `layers` in RAM and this median target pass. `hot` replies are ignored.
    /// Returns true when the bigger setup has now been slower than the safe one several times in a row
    /// and is ruled out from the next load on.
    pub fn note_reply(path: &Path, layers: usize, target_ms: f64, hot: bool) -> bool {
        let Some(mut c) = Self::read(path) else { return false };
        let safe = c.measured.iter().find(|m| m.0 == c.base).map(|m| m.1.target);
        let in_use = c.running == Some(Setup { layers, drafter: true })
            && c.layers == Some(layers)
            && layers != c.base;
        let (Some(safe), false, true) = (safe, hot, in_use) else {
            return false;
        };
        let slow_replies = if target_ms > safe * SLOW { c.slow_replies + 1 } else { 0 };
        if slow_replies == c.slow_replies {
            return false;
        }
        c.slow_replies = slow_replies;
        let give_up = slow_replies >= MAX_SLOW_REPLIES;
        if give_up {
            c.rule_out(layers);
        }
        c.save(path).is_ok() && give_up
    }

    pub fn summary(&self) -> String {
        let mut s = match self.layers {
            _ if self.no_drafter => "drafter turned off because it was slower, all layers in RAM".into(),
            Some(n) => format!("{n} layers in RAM"),
            None => format!("{} layers in RAM, not measured", self.base),
        };
        if !self.measured.is_empty() {
            let ms = self.measured.iter().map(|(n, t)| format!("{n}L {:.0} ms with {:.0} ms target", t.step, t.target));
            s += &format!(" ({})", ms.collect::<Vec<_>>().join(", "));
        }
        if let Some(ms) = self.plain_ms {
            s += &format!(", {ms:.0} ms per token without the drafter");
        }
        if self.layers.is_none() && self.trials > 0 {
            s += &format!(", {} of {MAX_TRIALS} trials cut short", self.trials);
        }
        if self.slow_replies > 0 {
            s += &format!(", {} slow replies in a row", self.slow_replies);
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

/// What `load_best` needs from the engine and the app.
pub trait Setups {
    type Engine;
    /// Loads and warms up an engine.
    fn load(&mut self, setup: Setup) -> Result<Self::Engine>;
    /// `false` when all layers are out of the question here, judged with the safe setup loaded.
    fn worth_trying(&self, small: &Self::Engine) -> bool;
    /// The one-time measurement starts now and takes a while.
    fn trial_begins(&mut self);
    fn measure(&mut self, engine: &mut Self::Engine) -> Result<StepTime>;
    /// Stores the choice and says whether that worked.
    fn save(&mut self, choice: &MemoryChoice) -> bool;
}

fn set_running(choice: &mut MemoryChoice, setups: &mut impl Setups, setup: Setup) -> bool {
    choice.running = Some(setup);
    setups.save(choice)
}

/// Whether `new` beats `old`, each given as mean and median. The mean shows a setup that does not fit by its
/// single very slow passes, but one stall in the other setup must not decide for good, so the median counts too.
fn clearly_faster(new: [f64; 2], old: [f64; 2]) -> bool {
    new.iter().zip(old).all(|(new, old)| *new <= old * (1.0 - MIN_GAIN))
}

/// Whether plain decoding could beat a setup with this time, so that it is worth another load. A single-token
/// pass can be slower with the drafter in memory than without it, hence the known time of a phone.
fn plain_may_win(best: StepTime) -> bool {
    best.step.min(best.typical) > TOKENS_PER_STEP * best.plain.min(PLAIN_MS)
}

/// Loads the best setup: the drafter with `choice.base` layers in RAM or with `all`, or `all` without it.
/// `enough_memory` is false when only the safe setup should be used this time, `may_measure` when a first
/// measurement has to wait (heat).
pub fn load_best<S: Setups>(
    choice: &mut MemoryChoice,
    all: usize,
    enough_memory: bool,
    may_measure: bool,
    setups: &mut S,
) -> Result<S::Engine> {
    let base = choice.base;
    let [safe, big] = [base, all].map(|layers| Setup { layers, drafter: true });
    let plain = Setup { layers: all, drafter: false };
    if all <= base {
        return setups.load(safe);
    }
    let use_all = enough_memory && !choice.failed.contains(&all) && choice.layers != Some(base);
    let known = if choice.no_drafter {
        Some(plain)
    } else {
        (use_all && choice.layers == Some(all)).then_some(big)
    };
    // Never use anything but the safe setup without a mark on disk: a crash would then repeat on every launch.
    if let Some(setup) = known.filter(|&s| set_running(choice, setups, s)) {
        match setups.load(setup) {
            Err(e) if e.is_out_of_memory() => choice.rule_out(all),
            // Says nothing about memory: the safe setup for now, this one again next time.
            Err(_) => {}
            ok => return ok,
        }
    }

    let stored = set_running(choice, setups, safe);
    let mut small = setups.load(safe)?;
    let trial = use_all && choice.layers.is_none() && may_measure && choice.trials < MAX_TRIALS;
    if !trial || !stored || !setups.worth_trying(&small) {
        return Ok(small);
    }
    choice.trials += 1;
    if !setups.save(choice) {
        return Ok(small);
    }
    setups.trial_begins();
    let small_time = match setups.measure(&mut small) {
        Ok(time) => time,
        Err(e) if e.is_out_of_memory() => return Err(e),
        // It did load before, and the caller would give up the drafter. The failed pass spoiled the context.
        Err(_) => {
            drop(small);
            return setups.load(safe);
        }
    };
    if !set_running(choice, setups, big) {
        return Ok(small);
    }
    drop(small);
    let load_and_measure = |setups: &mut S, setup| -> Result<(S::Engine, StepTime)> {
        let mut e = setups.load(setup)?;
        let t = setups.measure(&mut e)?;
        Ok((e, t))
    };
    choice.measured = vec![(base, small_time)];
    let (mut best, mut best_time, mut loaded) = (safe, small_time, None);
    match load_and_measure(setups, big) {
        Ok((e, time)) => {
            choice.measured.push((all, time));
            if clearly_faster([time.step, time.typical], [small_time.step, small_time.typical]) {
                (best, best_time, loaded) = (big, time, Some(e));
            }
        }
        Err(e) if e.is_out_of_memory() => choice.rule_out(all),
        // Such as the app going to the background. Does not count against it.
        Err(_) => {
            set_running(choice, setups, safe);
            return setups.load(safe);
        }
    }
    if plain_may_win(best_time) && set_running(choice, setups, plain) {
        // Two engines do not fit at the same time.
        loaded = None;
        match load_and_measure(setups, plain) {
            Ok((e, time)) => {
                choice.plain_ms = Some(time.plain);
                if clearly_faster([time.plain; 2], [best_time.step, best_time.typical].map(|ms| ms / TOKENS_PER_STEP)) {
                    (best, loaded) = (plain, Some(e));
                }
            }
            Err(e) if e.is_out_of_memory() => {}
            Err(_) => {
                set_running(choice, setups, safe);
                return setups.load(safe);
            }
        }
    }
    choice.layers = Some(best.layers);
    choice.no_drafter = !best.drafter;
    set_running(choice, setups, best);
    match loaded {
        Some(e) => Ok(e),
        // As on every later launch, so that running out of memory now steps down as well.
        None => load_best(choice, all, enough_memory, false, setups),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::EngineError;
    use loopy_metal::MetalError;

    fn oom() -> EngineError {
        EngineError::Metal(MetalError::CommandExecution {
            status: 5,
            message: "Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)".into(),
        })
    }

    fn fresh() -> MemoryChoice {
        MemoryChoice { key: "k".into(), base: 44, ..Default::default() }
    }

    fn time(ms: f64) -> StepTime {
        StepTime { step: ms, typical: ms, target: ms * 0.8, plain: ms * 0.5 }
    }

    fn with_drafter(layers: usize) -> Option<Setup> {
        Some(Setup { layers, drafter: true })
    }

    /// How the fake engine without a drafter is numbered.
    const PLAIN: usize = 1052;

    /// Engines are just their layer count. Records what `load_best` does with them.
    struct Fake<L, M> {
        load: L,
        ms: M,
        /// An engine whose mean step alone is this many ms longer, as after one long stall.
        stall: (usize, f64),
        worth: bool,
        can_save: bool,
        loads: Vec<usize>,
        saves: Vec<MemoryChoice>,
        trials_shown: usize,
    }

    impl<L: Fn(usize) -> Result<usize>, M: Fn(usize) -> Result<f64>> Setups for Fake<L, M> {
        type Engine = usize;
        fn load(&mut self, setup: Setup) -> Result<usize> {
            // What a crash during this load would find on disk.
            if self.can_save {
                assert_eq!(self.saves.last().unwrap().running, Some(setup));
            }
            let id = if setup.drafter { setup.layers } else { 1000 + setup.layers };
            self.loads.push(id);
            (self.load)(id)
        }
        fn worth_trying(&self, _: &usize) -> bool {
            self.worth
        }
        fn trial_begins(&mut self) {
            self.trials_shown += 1;
        }
        fn measure(&mut self, e: &mut usize) -> Result<StepTime> {
            let mut t = time((self.ms)(*e)?);
            t.step += if *e == self.stall.0 { self.stall.1 } else { 0.0 };
            Ok(t)
        }
        fn save(&mut self, c: &MemoryChoice) -> bool {
            self.saves.push(c.clone());
            self.can_save
        }
    }

    fn fake<L, M>(load: L, ms: M) -> Fake<L, M> {
        Fake { load, ms, stall: (0, 0.0), worth: true, can_save: true, loads: vec![], saves: vec![], trials_shown: 0 }
    }

    /// Result and load order with enough memory and a cool phone.
    fn go(
        c: &mut MemoryChoice,
        load: impl Fn(usize) -> Result<usize>,
        ms: impl Fn(usize) -> Result<f64>,
    ) -> (usize, Vec<usize>) {
        let mut f = fake(load, ms);
        (load_best(c, 52, true, true, &mut f).unwrap(), f.loads)
    }

    fn no_measuring(_: usize) -> Result<f64> {
        panic!("must not measure")
    }

    #[test]
    fn keeps_the_faster_setup_and_remembers_it() {
        let mut c = fresh();
        assert_eq!(go(&mut c, Ok, |n| Ok(if n == 52 { 130.0 } else { 400.0 })), (52, vec![44, 52]));
        assert_eq!((c.layers, c.running), (Some(52), with_drafter(52)));
        assert_eq!(go(&mut c, Ok, no_measuring), (52, vec![52]));
    }

    #[test]
    fn small_gain_is_not_worth_the_memory() {
        let mut c = fresh();
        assert_eq!(go(&mut c, Ok, |n| Ok(if n == 52 { 95.0 } else { 100.0 })), (44, vec![44, 52, 44]));
        assert_eq!(go(&mut c, Ok, no_measuring), (44, vec![44]));
    }

    #[test]
    fn out_of_memory_rules_it_out_for_good() {
        for at_load in [true, false] {
            let mut c = fresh();
            let load = |n| if n == 52 && at_load { Err(oom()) } else { Ok(n) };
            let ms = |n| if n == 52 { Err(oom()) } else { Ok(400.0) };
            assert_eq!(go(&mut c, load, ms), (44, vec![44, 52, 44]));
            assert_eq!((&c.failed, c.layers), (&vec![52], Some(44)));
            assert_eq!(go(&mut c, Ok, no_measuring), (44, vec![44]));
        }
    }

    #[test]
    fn remembered_setup_that_stops_fitting_steps_down() {
        let mut c = MemoryChoice { layers: Some(52), ..fresh() };
        let load = |n| if n == 52 { Err(oom()) } else { Ok(n) };
        assert_eq!(go(&mut c, load, no_measuring), (44, vec![52, 44]));
        assert_eq!((c.failed, c.layers), (vec![52], Some(44)));
    }

    #[test]
    fn interrupted_trial_can_reselect_after_reload() {
        let mut c = fresh();
        let interrupted = |n| if n == 52 { Err(EngineError::Cancelled) } else { Ok(400.0) };
        assert_eq!(go(&mut c, Ok, interrupted), (44, vec![44, 52, 44]));
        on_disk("retry", &c, |path| {
            let mut c = MemoryChoice::load(path, "k", 44);
            assert_eq!((c.layers, c.running, c.trials), (None, with_drafter(44), 1));
            assert_eq!(go(&mut c, Ok, |n| Ok(if n == 52 { 130.0 } else { 400.0 })), (52, vec![44, 52]));
            assert_eq!((c.layers, c.running, c.trials), (Some(52), with_drafter(52), 2));
            c.save(path).unwrap();
            let mut c = MemoryChoice::load(path, "k", 44);
            assert_eq!(go(&mut c, Ok, no_measuring), (52, vec![52]));
        });
    }

    #[test]
    fn trials_cut_short_do_not_repeat_forever() {
        let mut c = fresh();
        // Leaving the app makes every GPU call fail, first in the 44-layer half, then in the 52-layer half.
        for bad in [44, 52, 52] {
            let mut f = fake(Ok, |n| if n == bad { Err(EngineError::Cancelled) } else { Ok(400.0) });
            assert_eq!(load_best(&mut c, 52, true, true, &mut f).unwrap(), 44);
            assert_eq!((c.layers, c.failed.len(), f.trials_shown), (None, 0, 1));
        }
        assert_eq!(go(&mut c, Ok, no_measuring), (44, vec![44]));
        assert_eq!(c.summary(), "44 layers in RAM, not measured (44L 400 ms with 320 ms target), 3 of 3 trials cut short");
    }

    #[test]
    fn low_memory_uses_the_safe_setup_without_forgetting() {
        let mut c = MemoryChoice { layers: Some(52), ..fresh() };
        let mut f = fake(Ok, no_measuring);
        assert_eq!(load_best(&mut c, 52, false, true, &mut f).unwrap(), 44);
        assert_eq!((f.loads, c.layers, c.running), (vec![44], Some(52), with_drafter(44)));
    }

    #[test]
    fn heat_delays_the_measurement_only() {
        let mut c = fresh();
        let mut f = fake(Ok, no_measuring);
        assert_eq!(load_best(&mut c, 52, true, false, &mut f).unwrap(), 44);
        assert_eq!((c.layers, c.trials, f.trials_shown), (None, 0, 0));
        c.layers = Some(52);
        assert_eq!(load_best(&mut c, 52, true, false, &mut f).unwrap(), 52);
        assert_eq!(f.loads, [44, 52]);
    }

    #[test]
    fn far_too_large_weights_are_never_tried() {
        let mut f = Fake { worth: false, ..fake(Ok, no_measuring) };
        assert_eq!(load_best(&mut fresh(), 52, true, true, &mut f).unwrap(), 44);
        assert_eq!((f.loads, f.trials_shown), (vec![44], 0));
    }

    #[test]
    fn never_all_layers_when_nothing_can_be_stored() {
        for layers in [None, Some(52)] {
            let mut f = Fake { can_save: false, ..fake(Ok, no_measuring) };
            let mut c = MemoryChoice { layers, ..fresh() };
            assert_eq!(load_best(&mut c, 52, true, true, &mut f).unwrap(), 44);
            assert_eq!(f.loads, [44]);
        }
    }

    /// Runs `f` with the path of a file that holds `c`.
    fn on_disk<T>(tag: &str, c: &MemoryChoice, f: impl FnOnce(&Path) -> T) -> T {
        let path = std::env::temp_dir().join(format!("loopy_memory_choice_{tag}_{}.json", std::process::id()));
        c.save(&path).unwrap();
        let out = f(&path);
        std::fs::remove_file(&path).unwrap();
        out
    }

    #[test]
    fn a_crash_is_blamed_on_the_setup_that_ran() {
        // During the 52-layer half of the trial and in a reply later.
        for layers in [None, Some(52)] {
            on_disk("crash", &MemoryChoice { running: with_drafter(52), layers, ..fresh() }, |path| {
                assert!(MemoryChoice::step_down(path));
                let c = MemoryChoice::load(path, "k", 44);
                assert_eq!((c.failed, c.layers), (vec![52], Some(44)));
                assert!(!MemoryChoice::step_down(path), "already at the safe setup");
            });
        }
        // During the 44-layer half, and with 44 layers loaded because memory was low that time.
        for layers in [None, Some(52)] {
            let c = MemoryChoice { running: with_drafter(44), layers, trials: 1, ..fresh() };
            on_disk("safe", &c, |path| {
                assert!(!MemoryChoice::step_down(path));
                assert_eq!(MemoryChoice::load(path, "k", 44), c);
            });
        }
    }

    #[test]
    fn slow_drafter_is_turned_off() {
        // As on a phone: 1400 ms per step are 417 ms per token, a plain token takes 280 ms.
        let phone = |plain: f64| move |n| Ok(match n { PLAIN => plain * 2.0, 52 => 1400.0, _ => 1700.0 });
        let mut c = fresh();
        assert_eq!(go(&mut c, Ok, phone(280.0)), (PLAIN, vec![44, 52, PLAIN]));
        assert!(c.summary().starts_with("drafter turned off because it was slower"), "{}", c.summary());
        assert!(c.summary().ends_with(", 280 ms per token without the drafter"), "{}", c.summary());
        assert_eq!(go(&mut c, Ok, no_measuring), (PLAIN, vec![PLAIN]));
        // 400 ms are not clearly better than 417.
        let mut c = fresh();
        assert_eq!(go(&mut c, Ok, phone(400.0)), (52, vec![44, 52, PLAIN, 52]));
        assert_eq!((c.layers, c.no_drafter, c.plain_ms), (Some(52), false, Some(400.0)));
        assert_eq!(go(&mut c, Ok, no_measuring), (52, vec![52]));
        // A failure keeps the best setup with the drafter.
        let mut c = fresh();
        let load = |n| if n == PLAIN { Err(oom()) } else { Ok(n) };
        assert_eq!(go(&mut c, load, phone(280.0)), (52, vec![44, 52, PLAIN, 52]));
        assert!(!c.no_drafter);
        // Closed by the user while it was tried: starts over, and does not settle for a slow setup.
        let mut c = fresh();
        let load = |n| if n == PLAIN { Err(EngineError::Cancelled) } else { Ok(n) };
        assert_eq!(go(&mut c, load, phone(280.0)), (44, vec![44, 52, PLAIN, 44]));
        assert_eq!((c.layers, c.trials), (None, 1));
        // At 450 ms per step the drafter wins by far: no extra load.
        assert_eq!(go(&mut fresh(), Ok, |n| Ok(if n == 52 { 450.0 } else { 900.0 })), (52, vec![44, 52]));
    }

    #[test]
    fn crash_without_the_drafter_goes_back_to_the_safe_setup() {
        let running = Some(Setup { layers: 52, drafter: false });
        // While it was tried and when it was in use.
        for no_drafter in [false, true] {
            let c = MemoryChoice { running, no_drafter, layers: Some(52), ..fresh() };
            on_disk("plain", &c, |path| {
                assert!(!MemoryChoice::note_reply(path, 52, 9e9, false), "not for replies without the drafter");
                assert!(MemoryChoice::step_down(path));
                let mut c = MemoryChoice::load(path, "k", 44);
                assert_eq!(go(&mut c, Ok, no_measuring), (44, vec![44]));
            });
        }
    }

    #[test]
    fn missing_broken_or_foreign_files_count_as_new() {
        on_disk("foreign", &MemoryChoice { layers: Some(52), ..fresh() }, |path| {
            assert_eq!(MemoryChoice::load(path, "other model", 44).layers, None);
            assert_eq!(MemoryChoice::load(path, "k", 48).layers, None);
            std::fs::write(path, b"{broken").unwrap();
            assert_eq!(MemoryChoice::load(path, "k", 44), fresh());
            assert!(!MemoryChoice::step_down(path));
        });
        assert!(!MemoryChoice::step_down(Path::new("/nonexistent/loopy.json")));
    }

    #[test]
    fn several_slow_replies_in_a_row_rule_it_out() {
        let measured = vec![(44, time(200.0)), (52, time(140.0))]; // target passes 160 and 112 ms
        let c = MemoryChoice { layers: Some(52), running: with_drafter(52), measured, ..fresh() };
        on_disk("slow", &c, |path| {
            let note = |ms, hot| MemoryChoice::note_reply(path, 52, ms, hot);
            let slow = || MemoryChoice::read(path).unwrap().slow_replies;
            assert!(!note(500.0, false));
            assert!(!note(120.0, false));
            assert_eq!(slow(), 0, "one slow reply between good ones is forgotten");
            for _ in 0..10 {
                assert!(!note(500.0, true));
            }
            assert_eq!(slow(), 0, "a hot phone says nothing about memory");
            // Slower than 52 layers were, but not clearly slower than 44.
            assert!(!note(190.0, false));
            assert_eq!(slow(), 0);

            assert!(!note(210.0, false));
            assert!(!note(210.0, false));
            // Hot and recovery samples should neither extend nor reset the existing streak.
            for ms in [210.0, 210.0, 210.0, 110.0, 900.0] {
                assert!(!note(ms, true));
                assert_eq!(slow(), 2);
            }
            assert!(note(210.0, false), "the third in a row");
            let mut c = MemoryChoice::load(path, "k", 44);
            assert_eq!(go(&mut c, Ok, no_measuring), (44, vec![44]));
            assert!(c.summary().ends_with(", 3 slow replies in a row, ruled out [52]"), "{}", c.summary());
            assert!(!note(900.0, false), "nothing left to give up");
            assert!(!MemoryChoice::note_reply(path, 44, 900.0, false));
        });
    }

    #[test]
    fn only_phones_with_enough_gpu_memory_try() {
        let weights = (7900 + 788) << 20; // as loaded: 52 layers with the 1-bit head, and the drafter
        assert!(worth_trying(weights, 8 << 30));
        assert!(!worth_trying(weights, (16 << 30) / 3), "8 GB phone");
        assert!(!worth_trying(weights, 0), "unknown limit");

        // Ora 1.9bpw EXL3 (~5970 MiB GPU target + 788 MiB drafter) fits cleanly under 8 GiB with zero overcommit.
        let ora19_weights = (5970 + 788) << 20;
        assert!(ora19_weights + GPU_MARGIN_BYTES <= (8 << 30));
        assert!(worth_trying(ora19_weights, 8 << 30));
    }

    /// Draft and verify steps in ms recorded on an M6 Mac, 8 after 2 for warming up as in `measure_step`.
    #[test]
    fn a_stall_in_recorded_steps_does_not_decide() {
        let faster = |new: [f64; 8], old: [f64; 8]| {
            let [new, old] = [new, old].map(|s| StepTime::new(s.to_vec(), 0.0, 0.0));
            clearly_faster([new.step, new.typical], [old.step, old.typical])
        };
        // The same setup twice, once with stalls.
        let stalled = [150.0, 256.0, 150.0, 152.0, 156.0, 152.0, 1128.0, 1106.0];
        let calm = [152.0, 149.0, 150.0, 147.0, 142.0, 144.0, 163.0, 138.0];
        assert!(!faster(calm, stalled) && !faster(stalled, calm));
        // 44 and 52 layers.
        let small = [161.0, 162.0, 159.0, 160.0, 160.0, 165.0, 265.0, 214.0];
        let all = [126.0, 126.0, 125.0, 126.0, 126.0, 126.0, 135.0, 125.0];
        assert!(faster(all, small) && !faster(small, all));
        assert_eq!(StepTime::new(vec![9.0, 1.0, 3.0, 2.0], 0.0, 0.0).typical, 2.5);
        assert_eq!(StepTime::new(vec![9.0, 1.0, 2.0], 0.0, 0.0).typical, 2.0);
    }

    #[test]
    fn a_stall_in_the_trial_does_not_decide() {
        // As long as 44 layers in a typical step.
        let mut f = Fake { stall: (44, 75.0), ..fake(Ok, |_| Ok(170.0)) };
        let mut c = fresh();
        assert_eq!(load_best(&mut c, 52, true, true, &mut f).unwrap(), 44);
        assert_eq!((f.loads, c.layers), (vec![44, 52, 44], Some(44)));
        // A drafter step of 900 ms (268 per token) with a stall against 280 ms per plain token.
        let ms = |n| Ok(match n { PLAIN => 560.0, 52 => 900.0, _ => 1700.0 });
        let mut f = Fake { stall: (52, 400.0), ..fake(Ok, ms) };
        let mut c = fresh();
        assert_eq!(load_best(&mut c, 52, true, true, &mut f).unwrap(), 52);
        assert_eq!((f.loads, c.no_drafter), (vec![44, 52], false));
        // Stalls of the setup itself still count against it.
        let mut f = Fake { stall: (52, 75.0), ..fake(Ok, |n| Ok(if n == 52 { 140.0 } else { 170.0 })) };
        assert_eq!(load_best(&mut fresh(), 52, true, true, &mut f).unwrap(), 44);
    }

    #[test]
    fn files_of_older_versions_keep_their_answer() {
        let old = r#"{"key":"k","base":44,"layers":52,"no_drafter":false,"plain_ms":null,"failed":[],
            "running":{"layers":52,"drafter":true},"trials":1,"slow_replies":2,"measured":
            [[44,{"step":173.9,"target":145.9,"plain":122.0}],[52,{"step":125.6,"target":111.8,"plain":78.3}]]}"#;
        on_disk("old", &fresh(), |path| {
            std::fs::write(path, old).unwrap();
            let mut c = MemoryChoice::load(path, "k", 44);
            assert_eq!((c.layers, c.slow_replies, c.measured[1].1.typical), (Some(52), 2, 0.0));
            assert_eq!(go(&mut c, Ok, no_measuring), (52, vec![52]));
            assert!(MemoryChoice::note_reply(path, 52, 190.0, false), "third slow reply");
        });
    }

    #[test]
    fn a_fault_other_than_memory_keeps_the_drafter() {
        // A GPU fault while the 44-layer setup is timed: it had loaded, so use it, without an answer yet.
        let mut c = fresh();
        assert_eq!(go(&mut c, Ok, |_| Err(EngineError::Cancelled)), (44, vec![44, 44]));
        assert_eq!((c.layers, c.trials, c.running), (None, 1, with_drafter(44)));
        // The remembered setup fails to load once: the safe one for now, the other one again next time.
        for (no_drafter, id) in [(false, 52), (true, PLAIN)] {
            let mut c = MemoryChoice { layers: Some(52), no_drafter, ..fresh() };
            let load = |n| if n == id { Err(EngineError::Cancelled) } else { Ok(n) };
            assert_eq!(go(&mut c, load, no_measuring), (44, vec![id, 44]));
            assert_eq!((c.layers, c.no_drafter, c.failed.len()), (Some(52), no_drafter, 0));
            assert_eq!(go(&mut c, Ok, no_measuring), (id, vec![id]));
        }
        // Out of memory while timing 44 layers: these do not fit either.
        let mut f = fake(Ok, |_| Err(oom()));
        assert!(load_best(&mut fresh(), 52, true, true, &mut f).is_err_and(|e| e.is_out_of_memory()));
    }

    /// One engine in memory. Counts itself.
    struct Alive(Setup, std::rc::Rc<std::cell::Cell<usize>>);

    impl Drop for Alive {
        fn drop(&mut self) {
            self.1.set(self.1.get() - 1);
        }
    }

    /// An engine whose loads and measurements fail as told: 0 works, 1 runs out of memory, 2 is another fault.
    struct Faulty {
        faults: [u8; 6],
        ms: [f64; 3],
        /// The save that fails, and whether all later ones do too.
        bad_save: (usize, bool),
        saves: usize,
        disk: MemoryChoice,
        alive: std::rc::Rc<std::cell::Cell<usize>>,
        loads: Vec<Setup>,
    }

    impl Faulty {
        fn index(s: Setup) -> usize {
            if !s.drafter { 2 } else { usize::from(s.layers == 52) }
        }
        fn fault(&self, i: usize) -> Result<()> {
            match self.faults[i] {
                0 => Ok(()),
                1 => Err(oom()),
                _ => Err(EngineError::Cancelled),
            }
        }
    }

    impl Setups for Faulty {
        type Engine = Alive;
        fn load(&mut self, s: Setup) -> Result<Alive> {
            assert_eq!(self.alive.get(), 0, "two engines at a time");
            let marked = self.disk.running == Some(s);
            assert!(marked || s.layers == 44, "a crash of {s:?} would not be noticed: {:?}", self.disk);
            self.loads.push(s);
            assert!(self.loads.len() <= 5, "{:?}", self.loads);
            self.fault(Self::index(s))?;
            self.alive.set(1);
            Ok(Alive(s, self.alive.clone()))
        }
        fn worth_trying(&self, _: &Alive) -> bool {
            true
        }
        fn trial_begins(&mut self) {}
        fn measure(&mut self, e: &mut Alive) -> Result<StepTime> {
            let i = Self::index(e.0);
            self.fault(3 + i)?;
            Ok(time(self.ms[i]))
        }
        fn save(&mut self, c: &MemoryChoice) -> bool {
            let bad = self.saves == self.bad_save.0 || (self.bad_save.1 && self.saves > self.bad_save.0);
            self.saves += 1;
            if !bad {
                self.disk = c.clone();
            }
            !bad
        }
    }

    #[test]
    fn any_combination_of_faults_ends_with_a_marked_engine() {
        let big = MemoryChoice { layers: Some(52), ..fresh() };
        let starts = [
            fresh(),
            MemoryChoice { no_drafter: true, ..big.clone() },
            MemoryChoice { layers: Some(44), failed: vec![52], ..fresh() },
            MemoryChoice { trials: MAX_TRIALS, ..fresh() },
            big,
        ];
        // 52 layers win, 44 win, no drafter wins, no drafter is tried and loses.
        let times = [[400.0, 300.0, 200.0], [300.0, 300.0, 200.0], [1700.0, 1400.0, 560.0], [1700.0, 1400.0, 800.0]];
        let mut runs = 0;
        for (start, ms) in starts.iter().flat_map(|s| times.map(|t| (s, t))) {
            for code in 0..3u32.pow(6) {
                let faults = std::array::from_fn(|i| (code / 3u32.pow(i as u32) % 3) as u8);
                for bad_save in [(99, false), (0, false), (1, false), (2, false), (3, false), (4, false), (5, false), (0, true), (2, true)] {
                    for (enough, may) in [(true, true), (true, false), (false, true)] {
                        let mut f = Faulty {
                            faults, ms, bad_save, saves: 0, disk: start.clone(), alive: Default::default(), loads: vec![],
                        };
                        let mut c = start.clone();
                        let r = load_best(&mut c, 52, enough, may, &mut f);
                        runs += 1;
                        // Fails only if the safe setup does.
                        assert!(r.is_ok() || faults[0] != 0 || faults[3] == 1, "{faults:?} {bad_save:?} {:?}", f.loads);
                        let Ok(e) = r else { continue };
                        assert_eq!(faults[Faulty::index(e.0)], 0);
                        // What ran out of memory is ruled out, and only that.
                        let tried = f.loads.contains(&Setup { layers: 52, drafter: true });
                        let ran_out = tried && (faults[1] == 1 || (start.layers.is_none() && faults[1] == 0 && faults[4] == 1));
                        let plain_ran_out = start.no_drafter && faults[2] == 1 && !f.loads.is_empty() && !f.loads[0].drafter;
                        assert_eq!(c.failed.contains(&52), ran_out || plain_ran_out || start.failed.contains(&52));
                        if c.failed.contains(&52) {
                            assert!(e.0.layers == 44 || !e.0.drafter && c.no_drafter, "{faults:?} {c:?}");
                        }
                    }
                }
            }
        }
        assert_eq!(runs, 5 * 4 * 729 * 9 * 3);
    }

    #[test]
    fn the_winner_may_run_out_of_memory_when_loaded_again() {
        // 52 layers won, then all layers without the drafter were tried and lost.
        let mut c = fresh();
        let seen = std::cell::Cell::new(0);
        let load = |n| {
            seen.set(seen.get() + usize::from(n == 52));
            if n == 52 && seen.get() == 2 { Err(oom()) } else { Ok(n) }
        };
        let ms = |n| Ok(match n { PLAIN => 800.0, 52 => 1400.0, _ => 1700.0 });
        assert_eq!(go(&mut c, load, ms), (44, vec![44, 52, PLAIN, 52, 44]));
        assert_eq!((&c.failed, c.layers), (&vec![52], Some(44)));
    }
}
