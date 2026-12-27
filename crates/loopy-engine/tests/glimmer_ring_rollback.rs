#![cfg(any(target_os = "macos", target_os = "ios"))]
//! Taking the slot 0 context back, stopping in the middle of a pass and resizing the sliding-window
//! rings must give the same logits and drafts as reading the same tokens into an empty context. A context
//! that was saved to a file and read back must give the same bits.
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};

use loopy_engine::{
    remove_saved_context, remove_unfinished_context, EngineError, GlimmerHeadMode, GlimmerMetalOptions, MetalGlimmerEngine,
};
use loopy_gguf::synthetic::{build_mini_dflash2_gguf, build_mini_glimmer_gguf, MiniDFlash2Spec, MiniGlimmerSpec};
use loopy_gguf::GgufFile;
use loopy_metal::MetalDevice;

const WINDOW: usize = 64;
const PASS: usize = 64;
/// Window + one pass, the ring size without `ring_rollback`.
const SHORT: usize = WINDOW + PASS;
const CTX: usize = 512;

/// The tests change `LOOPY_MEM_HEADROOM_MB`, so they run one at a time.
fn serial() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    let guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    std::env::remove_var("LOOPY_MEM_HEADROOM_MB");
    guard
}

fn options(ring_rollback: usize, kv_q8: bool) -> GlimmerMetalOptions {
    GlimmerMetalOptions {
        ctx_len: CTX,
        max_tok: PASS,
        head_disk_refine: false,
        kv_q8,
        ring_rollback,
        ..Default::default()
    }
}

fn engine(ring_rollback: usize, kv_q8: bool) -> MetalGlimmerEngine {
    engine_with(options(ring_rollback, kv_q8), true, 0)
}

fn engine_with(opts: GlimmerMetalOptions, drafter: bool, seed: u64) -> MetalGlimmerEngine {
    let mut spec = MiniGlimmerSpec { sliding_window: WINDOW, context_length: 1024, ..Default::default() };
    spec.seed += seed;
    let dspec = MiniDFlash2Spec { sliding_window: WINDOW, ..Default::default() };
    let g = Arc::new(GgufFile::from_bytes(build_mini_glimmer_gguf(&spec)).unwrap());
    let d = Arc::new(GgufFile::from_bytes(build_mini_dflash2_gguf(&dspec)).unwrap());
    let device = MetalDevice::system_default().unwrap();
    if drafter {
        MetalGlimmerEngine::load_with_drafter(device, g, d, opts).unwrap()
    } else {
        MetalGlimmerEngine::load(device, g, opts, &[]).unwrap()
    }
}

fn ids(n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| 20 + (i * 37 + i * i * 5) % 230).collect()
}

fn feed(e: &mut MetalGlimmerEngine, tokens: &[u32]) {
    for c in tokens.chunks(PASS) {
        e.feed(c).unwrap();
    }
}

type Slot = (HashMap<u32, f32>, HashMap<(u32, u32), f32>);

/// What a chat turn sees after its prompt.
#[derive(Debug, PartialEq)]
struct Turn {
    /// Reused length.
    cached: usize,
    logits: Vec<f32>,
    /// Per slot the candidates with their score, and the score of each after each candidate before it.
    draft: Vec<Slot>,
    /// K and V of all layers for the last `WINDOW` positions.
    rows: Vec<(String, Vec<Vec<f32>>)>,
}

/// Reads `prompt` like a chat turn.
fn turn(e: &mut MetalGlimmerEngine, prompt: &[u32]) -> Turn {
    let cached = e.reuse_prefix(prompt).unwrap();
    let (body, last) = prompt[cached..].split_at(prompt.len() - cached - 1);
    feed(e, body);
    let (cand, unary, scores, k) = e.draft_lattice(last[0], 6).unwrap();
    let slot = |s: usize| {
        let ids = &cand[s * k..(s + 1) * k];
        // Every column of the first slot is the same: only the anchor comes before it.
        let before = if s == 0 { &[last[0]][..] } else { &cand[(s - 1) * k..s * k] };
        let one = ids.iter().copied().zip(unary[s * k..].iter().copied()).collect();
        let pair = (0..before.len()).flat_map(|j| (0..k).map(move |i| (i, j)));
        (one, pair.map(|(i, j)| ((before[j], ids[i]), scores[s * k * k + i + k * j])).collect())
    };
    let draft = (0..cand.len() / k).map(slot).collect();
    e.prefill(last).unwrap();
    let rows = e.context_rows(prompt.len().saturating_sub(WINDOW)..prompt.len()).unwrap();
    Turn { cached, logits: e.last_logits(0).unwrap(), draft, rows }
}

/// Largest relative RMS error of a row, and its index.
fn worst_row(a: &[Vec<f32>], b: &[Vec<f32>]) -> (f32, usize) {
    let err = |(p, q): (&Vec<f32>, &Vec<f32>)| {
        let d: f32 = p.iter().zip(q).map(|(x, y)| (x - y).powi(2)).sum();
        (d / q.iter().map(|y| y * y).sum::<f32>()).sqrt()
    };
    let errs = a.iter().zip(b).map(err).enumerate().map(|(i, e)| (if e.is_finite() { e } else { f32::MAX }, i));
    errs.max_by(|x, y| x.0.total_cmp(&y.0)).unwrap()
}

/// Reading in passes of other lengths, or on other kernels, rounds differently, which moves the K and V
/// of a position by up to 1%. A lost or misplaced position is off by more than its own size.
fn assert_fresh(what: &str, fresh: &mut MetalGlimmerEngine, prompt: &[u32], got: &Turn) {
    fresh.reset().unwrap();
    let want = turn(fresh, prompt);
    for ((name, a), (_, b)) in got.rows.iter().zip(&want.rows) {
        let (e, i) = worst_row(a, b);
        assert!(e < 0.03, "{what}: {name} is off by {e} at {}", prompt.len() - a.len() + i);
    }
    let logits = got.logits.iter().zip(&want.logits).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max);
    assert!(logits < 0.1, "{what}: logits differ by {logits}");
    // Rounding may swap two candidates with nearly the same score, also at the end of the list. So
    // compare by token, and a token that is missing on one side with the last one that made it there.
    for (s, (a, b)) in got.draft.iter().zip(&want.draft).enumerate() {
        for (x, y) in [(a, b), (b, a)] {
            let lowest = y.0.values().copied().fold(f32::MAX, f32::min);
            for (tok, v) in &x.0 {
                let w = y.0.get(tok).copied().unwrap_or(lowest);
                assert!((v - w).abs() < 0.3, "{what}: slot {s} token {tok} scores {v} and {w}");
            }
            for (pair, v) in &x.1 {
                let w = y.1.get(pair).unwrap_or(v);
                assert!((v - w).abs() < 0.3, "{what}: slot {s} pair {pair:?} scores {v} and {w}");
            }
        }
    }
}

/// The limit of `assert_fresh` must catch rows of a neighbouring position.
#[test]
fn a_shifted_context_is_noticed() {
    let _g = serial();
    let t = turn(&mut engine(0, true), &ids(200));
    for (name, rows) in &t.rows {
        let nearest = rows.windows(2).map(|w| worst_row(&w[..1], &w[1..]).0).fold(f32::MAX, f32::min);
        assert!(nearest > 0.1, "{name}: neighbours differ by {nearest} only");
    }
}

#[test]
fn rollbacks_match_a_fresh_context() {
    let _g = serial();
    let ids = ids(400);
    for (rollback, q8) in [(0, true), (0, false), (CTX, true), (CTX, false)] {
        let (mut a, mut b) = (engine(rollback, q8), engine(0, q8));
        let long = rollback > 0;
        turn(&mut a, &ids[..300]);
        // Each step alone fits the spare pass of the short ring, together they do not.
        for (n, reused) in [(261, true), (216, long), (170, true), (90, long)] {
            let got = turn(&mut a, &ids[..n]);
            assert_eq!(got.cached == n - 1, reused, "rollback {rollback}: {n} reused {}", got.cached);
            assert_fresh(&format!("rollback {rollback} to {n}"), &mut b, &ids[..n], &got);
        }
        // Rejected drafts are written past the kept length.
        a.reset().unwrap();
        turn(&mut a, &ids[..300]);
        a.forward_slot(0, &ids[300..300 + PASS], GlimmerHeadMode::None).unwrap();
        a.truncate(301).unwrap();
        let got = turn(&mut a, &ids[..250]);
        assert_eq!(got.cached == 249, long);
        assert_fresh("rejected draft, then rollback", &mut b, &ids[..250], &got);
        // Reading on after a rejected draft needs no rollback and keeps the context.
        a.forward_slot(0, &ids[250..250 + PASS], GlimmerHeadMode::None).unwrap();
        a.truncate(250).unwrap();
        let got = turn(&mut a, &ids[..280]);
        assert_eq!(got.cached, 250);
        assert_fresh("rejected draft, then more", &mut b, &ids[..280], &got);
    }
}

#[test]
fn rings_grow_only_past_the_window_and_keep_the_context() {
    let _g = serial();
    let ids = ids(400);
    let (mut a, mut short) = (engine(CTX, true), engine(0, true));
    assert_eq!(a.device_bytes().unwrap(), short.device_bytes().unwrap(), "no extra memory at load");
    let mut at = 0;
    for n in [100, SHORT, SHORT + 1, 200, 300] {
        feed(&mut a, &ids[at..n]);
        feed(&mut short, &ids[at..n]);
        at = n;
        assert_eq!(a.ring_capacity() > SHORT, n > SHORT, "at {n}");
        assert_eq!(short.ring_capacity(), SHORT);
    }
    assert!(a.device_bytes().unwrap() > short.device_bytes().unwrap());
    let got = turn(&mut a, &ids[..150]);
    assert_eq!(got.cached, 149, "a rollback of 150 tokens keeps the cache");
    assert_fresh("after growing", &mut short, &ids[..150], &got);
}

#[test]
fn replies_across_the_growth_match_a_fresh_read() {
    let _g = serial();
    let ids = ids(110);
    let (mut a, mut b) = (engine(CTX, true), engine(0, true));
    for e in [&mut a, &mut b] {
        e.set_mat_mode("gemv");
    }
    let draft = a.max_draft();
    let (got, _) = a.generate_dflash2(&ids, 150, &[], draft, 0.0, |_| {}).unwrap();
    let (want, _) = b.generate_greedy(&ids, 150, &[], |_| {}).unwrap();
    assert_eq!(got, want);
    assert!(a.ring_capacity() > SHORT);
    let mut next = ids.clone();
    next.extend([30, 31, 32]);
    let turn_a = turn(&mut a, &next);
    assert_eq!(turn_a.cached, ids.len());
    assert_fresh("next turn", &mut b, &next, &turn_a);
}

#[test]
fn short_memory_keeps_todays_rings() {
    let _g = serial();
    let ids = ids(400);
    let (mut a, mut b) = (engine(CTX, true), engine(0, true));
    std::env::set_var("LOOPY_MEM_HEADROOM_MB", "1");
    let got = turn(&mut a, &ids[..300]);
    assert_eq!(a.ring_capacity(), SHORT);
    assert_fresh("no headroom", &mut b, &ids[..300], &got);
    assert_eq!(turn(&mut a, &ids[..200]).cached, 0, "the short ring cannot go back 100 tokens");
    turn(&mut a, &ids[..300]);
    b.reset().unwrap();
    turn(&mut b, &ids[..200]);
    turn(&mut b, &ids[..300]);

    // Memory is back: a ring that has wrapped grows with what it still holds.
    std::env::remove_var("LOOPY_MEM_HEADROOM_MB");
    let got = turn(&mut a, &ids[..340]);
    assert_eq!(got.cached, 300);
    assert!(a.ring_capacity() > SHORT);
    assert_eq!(got, turn(&mut b, &ids[..340]), "the same reads without growing give the same bits");
    let got = turn(&mut a, &ids[..200]);
    assert_eq!(got.cached, 0, "positions lost before growing stay lost");
    assert_fresh("read again", &mut b, &ids[..200], &got);
}

#[test]
fn memory_warning_shrinks_the_rings_without_losing_the_context() {
    let _g = serial();
    let ids = ids(400);
    let (mut a, mut b) = (engine(CTX, true), engine(0, true));
    turn(&mut a, &ids[..300]);
    turn(&mut b, &ids[..300]);
    let long_bytes = a.device_bytes().unwrap();
    a.handle_memory_warning();
    assert_eq!(a.ring_capacity(), SHORT);
    assert!(a.device_bytes().unwrap() < long_bytes);
    let got = turn(&mut a, &ids[..330]);
    assert_eq!(got.cached, 300);
    assert_eq!(a.ring_capacity(), SHORT, "no growth after a warning");
    assert_eq!(got, turn(&mut b, &ids[..330]), "the same reads without shrinking give the same bits");
    // Not even after it was read again from the start. Only a new chat may use the longer rings.
    assert_eq!(turn(&mut a, &ids[..60]).cached, 0);
    turn(&mut a, &ids[..300]);
    assert_eq!(a.ring_capacity(), SHORT);
    turn(&mut a, &ids[..WINDOW / 4]);
    turn(&mut a, &ids[..300]);
    assert!(a.ring_capacity() > SHORT);
}

fn shared(ring_rollback: usize, kv_q8: bool, drafter: bool) -> MetalGlimmerEngine {
    engine_with(GlimmerMetalOptions { shared_kv: true, ..options(ring_rollback, kv_q8) }, drafter, 0)
}

/// Path for a test's context file, without one from an earlier run.
fn context_path(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("loopy_ctx_{}_{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("chat.ctx");
    remove_saved_context(&path);
    path
}

fn save(e: &MetalGlimmerEngine, path: &std::path::Path, keep: usize) -> Option<u64> {
    let size = e.save_context(path, keep, "1", b"note", |_, _| true).unwrap();
    assert!(size.is_none_or(|n| n == std::fs::metadata(path).unwrap().len()));
    assert!(!path.with_extension("ctx.part").exists());
    size
}

/// Why the file is refused. The engine must stay usable with the context it has.
fn refusal(e: &mut MetalGlimmerEngine, path: &std::path::Path, version: &str) -> String {
    let before = e.token_history().to_vec();
    match e.open_context(path, version) {
        Err(why) => {
            assert_eq!(e.token_history(), before);
            why.to_string()
        }
        Ok(saved) => {
            let why = e.restore_context(saved.expect("a file")).unwrap_err().to_string();
            assert_eq!((e.seq_len(), e.token_history().len()), (0, 0), "nothing half read may stay");
            why
        }
    }
}

/// The next turn without a drafter: reused length and logits.
fn plain_turn(e: &mut MetalGlimmerEngine, prompt: &[u32]) -> (usize, Vec<f32>) {
    let cached = e.reuse_prefix(prompt).unwrap();
    let (body, last) = prompt[cached..].split_at(prompt.len() - cached - 1);
    feed(e, body);
    e.prefill(last).unwrap();
    (cached, e.last_logits(0).unwrap())
}

#[test]
fn a_restored_context_gives_the_same_bits() {
    let _g = serial();
    let ids = ids(500);
    let path = context_path("bits");
    // Below the window, just past it, wrapped once and wrapped often.
    for n in [40, 70, 150, 300, 420] {
        for (rollback, q8) in [(0, true), (0, false), (CTX, true), (CTX, false)] {
            let mut a = shared(rollback, q8, true);
            feed(&mut a, &ids[..n + 30]);
            // The reply behind the prompt is taken back like at the start of a turn.
            let keep = if rollback > 0 { n } else { n + 30 };
            let size = save(&a, &path, keep).unwrap();
            assert_eq!(a.seq_len(), n + 30, "saving changes nothing");
            a.truncate(keep).unwrap();
            let next: Vec<u32> = ids[..keep].iter().copied().chain([30, 31, 32, 33, 34]).collect();
            let want = turn(&mut a, &next);
            assert_eq!(want.cached, keep);
            // The ring size is no part of the file.
            for new_rollback in [0, CTX] {
                let mut b = shared(new_rollback, q8, true);
                let saved = b.open_context(&path, "1").unwrap().unwrap();
                assert_eq!((saved.tokens(), saved.note()), (&ids[..keep], &b"note"[..]));
                assert_eq!(saved.reusable(&next), keep);
                b.restore_context(saved).unwrap();
                let what = format!("{keep} tokens, {size} bytes, rollback {rollback} -> {new_rollback}, q8 {q8}");
                assert!(turn(&mut b, &next) == want, "{what}");
            }
        }
    }
}

#[test]
fn a_context_survives_a_drafter_toggle() {
    let _g = serial();
    let ids = ids(400);
    let next: Vec<u32> = ids[..300].iter().copied().chain([30, 31, 32]).collect();
    let path = context_path("toggle");
    let mut with = shared(CTX, true, true);
    feed(&mut with, &ids[..330]);
    save(&with, &path, 300).unwrap();
    with.truncate(300).unwrap();

    // Switched off: the target part of the file is used.
    let mut without = shared(CTX, true, false);
    let saved = without.open_context(&path, "1").unwrap().unwrap();
    without.restore_context(saved).unwrap();
    assert!(plain_turn(&mut without, &next) == plain_turn(&mut with, &next));

    // A prompt that leaves the saved text early is read again, one that leaves it at the end is not.
    for (n, reused) in [(100, 0), (290, 290)] {
        let other: Vec<u32> = ids[..n].iter().copied().chain([40, 41]).collect();
        let saved = without.open_context(&path, "1").unwrap().unwrap();
        assert_eq!(saved.reusable(&other), reused);
        without.restore_context(saved).unwrap();
        assert_eq!(without.reuse_prefix(&other).unwrap(), reused);
    }
    let saved = without.open_context(&path, "1").unwrap().unwrap();
    without.restore_context(saved).unwrap();

    // Switched on: the drafter never saw these tokens, so they are read again.
    save(&without, &path, 300).unwrap();
    let why = refusal(&mut shared(CTX, true, true), &path, "1");
    assert!(why.contains("drafter"), "{why}");
}

#[test]
fn a_context_file_that_does_not_fit_is_refused() {
    let _g = serial();
    let ids = ids(300);
    let path = context_path("refuse");
    let mut a = shared(CTX, true, true);
    assert!(a.open_context(&path, "1").unwrap().is_none(), "no file");
    feed(&mut a, &ids);
    save(&a, &path, 250).unwrap();
    let good = std::fs::read(&path).unwrap();
    let opts = || GlimmerMetalOptions { shared_kv: true, ..options(CTX, true) };

    let mut others = [
        engine_with(opts(), true, 1),
        engine_with(GlimmerMetalOptions { ctx_len: 256, ..opts() }, true, 0),
        engine_with(GlimmerMetalOptions { kv_q8: false, ..opts() }, true, 0),
    ];
    for e in &mut others {
        let why = refusal(e, &path, "1");
        assert!(why.contains("other model, settings"), "{why}");
    }
    assert!(refusal(&mut a, &path, "2").contains("app version"));

    let mut b = shared(CTX, true, true);
    // A flipped bit and a cut anywhere: in the magic, the tokens, the KV and the last checksum.
    let places = (0..16).chain((16..good.len()).step_by(good.len() / 60)).chain([good.len() - 9, good.len() - 1]);
    for at in places {
        let mut bad = good.clone();
        bad[at] ^= 4;
        std::fs::write(&path, &bad).unwrap();
        refusal(&mut b, &path, "1");
        std::fs::write(&path, &good[..at]).unwrap();
        refusal(&mut b, &path, "1");
    }
    std::fs::write(&path, [&good[..], b"x"].concat()).unwrap();
    assert!(refusal(&mut b, &path, "1").contains("size"));
    // Two KV pieces of the same size in each other's place.
    let row = good.len() / 2;
    let mut bad = good.clone();
    bad.copy_within(row..row + 64, row + 64);
    std::fs::write(&path, &bad).unwrap();
    refusal(&mut b, &path, "1");

    std::fs::write(&path, &good).unwrap();
    let saved = b.open_context(&path, "1").unwrap().unwrap();
    b.restore_context(saved).unwrap();
    a.truncate(250).unwrap();
    assert!(turn(&mut b, &ids[..280]) == turn(&mut a, &ids[..280]), "usable after all that");
}

#[test]
fn restore_checks_the_receiving_engine_before_reset() {
    let _g = serial();
    let path = context_path("receiver");
    let ids = ids(300);
    let mut source = shared(CTX, true, true);
    feed(&mut source, &ids);
    save(&source, &path, ids.len()).unwrap();
    let opts = || GlimmerMetalOptions { shared_kv: true, ..options(CTX, true) };
    for mut receiver in [
        engine(CTX, true), // GPU-only KV
        engine_with(opts(), true, 1),
        engine_with(GlimmerMetalOptions { ctx_len: 256, ..opts() }, true, 0),
        engine_with(GlimmerMetalOptions { max_tok: 16, ..opts() }, true, 0),
        shared(CTX, false, true),
        shared(CTX, true, false),
    ] {
        feed(&mut receiver, &ids[..12]);
        let saved = source.open_context(&path, "1").unwrap().unwrap();
        assert!(receiver.restore_context(saved).is_err());
        assert_eq!(receiver.seq_len(), 12);
        assert_eq!(receiver.token_history(), &ids[..12]);
    }
    // A different ring size is fine when it holds all the saved rows.
    let mut receiver = shared(0, true, true);
    receiver.restore_context(source.open_context(&path, "1").unwrap().unwrap()).unwrap();
    assert_eq!(receiver.token_history(), ids);
    remove_saved_context(&path);
}

#[test]
fn a_part_suffix_or_link_cannot_overwrite_the_live_file() {
    use std::os::unix::fs::{symlink, PermissionsExt};
    let _g = serial();
    let path = context_path("suffix").with_extension("part");
    let part = path.with_extension("part.part");
    let mut e = shared(CTX, true, true);
    feed(&mut e, &ids(100));
    e.save_context(&path, 100, "1", b"", |_, _| true).unwrap().unwrap();
    let old = std::fs::read(&path).unwrap();
    assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o077, 0);
    remove_unfinished_context(&path);
    assert_eq!(std::fs::read(&path).unwrap(), old);
    let res = e.save_context(&path, 100, "1", b"new", |_, _| false);
    assert!(matches!(res, Err(EngineError::Cancelled)));
    assert_eq!(std::fs::read(&path).unwrap(), old);
    for hard in [false, true] {
        if hard {
            std::fs::hard_link(&path, &part).unwrap();
        } else {
            symlink(&path, &part).unwrap();
        }
        assert!(e.save_context(&path, 100, "1", b"new", |_, _| true).is_err());
        remove_unfinished_context(&path);
        assert_eq!(std::fs::read(&path).unwrap(), old);
    }
    std::fs::write(&part, b"interrupted").unwrap();
    remove_saved_context(&path);
    assert!(!path.exists() && !part.exists());
}

#[test]
fn a_save_cannot_publish_after_deletion_replacement_or_final_cancellation() {
    use std::fs;
    let _g = serial();
    let path = context_path("publish");
    let part = path.with_extension("ctx.part");
    let mut e = shared(CTX, true, true);
    feed(&mut e, &ids(100));
    save(&e, &path, 100).unwrap();
    let old = fs::read(&path).unwrap();
    let res = e.save_context(&path, 100, "1", b"new", |done, total| done < total);
    assert!(matches!(res, Err(EngineError::Cancelled)));
    assert!(!part.exists());
    assert_eq!(fs::read(&path).unwrap(), old);

    for replaced in [&part, &path] {
        let res = e.save_context(&path, 100, "1", b"new", |done, _| {
            if done == 0 {
                fs::remove_file(replaced).unwrap();
                fs::write(replaced, b"other file").unwrap();
            }
            true
        });
        assert!(res.is_err());
        assert_eq!(fs::read(replaced).unwrap(), b"other file");
        if replaced == &part {
            assert_eq!(fs::read(&path).unwrap(), old);
            fs::remove_file(&part).unwrap();
        }
    }
    let res = e.save_context(&path, 100, "1", b"new", |done, total| {
        if done == total {
            fs::remove_file(&path).unwrap();
        }
        true
    });
    assert!(res.is_err());
    assert!(!path.exists() && !part.exists());
}

#[test]
fn a_moved_or_interrupted_context_never_exposes_partial_kv() {
    use std::fs;
    let _g = serial();
    let path = context_path("interrupted");
    let other = path.with_extension("moved");
    let mut e = shared(CTX, true, true);
    let ids = ids(300);
    feed(&mut e, &ids[..100]);
    save(&e, &path, 100).unwrap();
    std::os::unix::fs::symlink(&path, &other).unwrap();
    assert!(e.open_context(&other, "1").is_err());
    fs::remove_file(&other).unwrap();
    fs::hard_link(&path, &other).unwrap();
    assert!(e.open_context(&path, "1").is_err());
    fs::remove_file(&other).unwrap();
    let saved = e.open_context(&path, "1").unwrap().unwrap();
    fs::rename(&path, &other).unwrap();
    assert!(e.restore_context(saved).is_err());
    assert_eq!(e.token_history(), &ids[..100]);
    fs::rename(&other, &path).unwrap();

    for moved in [true, false] {
        let saved = e.open_context(&path, "1").unwrap().unwrap();
        let mut calls = 0;
        let res = e.restore_context_while(saved, || {
            calls += 1;
            if calls == 3 {
                if !moved { return false }
                fs::rename(&path, &other).unwrap();
            }
            true
        });
        assert!(res.is_err());
        assert_eq!((e.seq_len(), e.token_history().len()), (0, 0));
        if moved { fs::rename(&other, &path).unwrap() }
    }
    e.handle_memory_warning();
    assert_eq!(turn(&mut e, &ids), turn(&mut shared(CTX, true, true), &ids));
    remove_saved_context(&path);
}

#[test]
fn a_progress_callback_can_save_the_same_context_to_another_file() {
    let _g = serial();
    let mut e = shared(0, true, true);
    feed(&mut e, &ids(300));
    let outer = context_path("outer");
    let inner = context_path("inner");
    let mut nested = false;
    e.save_context(&outer, 300, "1", b"note", |_, _| {
        if !nested {
            nested = true;
            save(&e, &inner, 300).unwrap();
        }
        true
    }).unwrap().unwrap();
    assert!(nested);
    assert_eq!(std::fs::read(&outer).unwrap(), std::fs::read(&inner).unwrap());
    remove_saved_context(&inner);
    remove_saved_context(&outer);
}

#[test]
fn a_stopped_save_keeps_the_old_file() {
    let _g = serial();
    let ids = ids(300);
    let path = context_path("stop");
    let mut a = shared(CTX, true, true);
    assert_eq!(save(&a, &path, 100), None, "nothing to save");
    feed(&mut a, &ids[..100]);
    save(&a, &path, 100).unwrap();
    feed(&mut a, &ids[100..]);
    for pieces in [0, 1, 7] {
        let mut left = pieces;
        let res = a.save_context(&path, 300, "1", b"", |_, _| {
            left -= 1;
            left >= 0
        });
        assert!(matches!(res, Err(EngineError::Cancelled)));
        assert!(!path.with_extension("ctx.part").exists());
        assert_eq!(a.open_context(&path, "1").unwrap().unwrap().tokens(), &ids[..100]);
    }
    // Not writable: an error, and the old file stays.
    std::fs::create_dir(path.with_extension("ctx.part")).unwrap();
    assert!(a.save_context(&path, 300, "1", b"", |_, _| true).is_err());
    std::fs::remove_dir(path.with_extension("ctx.part")).unwrap();
    assert_eq!(a.open_context(&path, "1").unwrap().unwrap().tokens(), &ids[..100]);

    // Short rings that have lost what the prompt needs are not saved.
    let mut short = shared(0, true, true);
    feed(&mut short, &ids);
    assert_eq!(save(&short, &path, 100), None);
    assert!(save(&short, &path, 290).is_some());
    assert_eq!(engine(CTX, true).save_context(&path, 100, "1", b"", |_, _| true).unwrap(), None, "GPU-only KV");
}

#[test]
fn a_context_is_restored_into_short_rings_after_a_memory_warning() {
    let _g = serial();
    let ids = ids(400);
    let path = context_path("warning");
    let (mut a, mut b) = (shared(CTX, true, true), shared(CTX, true, true));
    feed(&mut a, &ids[..330]);
    save(&a, &path, 300).unwrap();
    a.truncate(300).unwrap();
    b.handle_memory_warning();
    let saved = b.open_context(&path, "1").unwrap().unwrap();
    b.restore_context(saved).unwrap();
    assert_eq!(b.ring_capacity(), SHORT);
    assert!(turn(&mut b, &ids[..340]) == turn(&mut a, &ids[..340]));
}
