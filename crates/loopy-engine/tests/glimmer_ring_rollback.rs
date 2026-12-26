#![cfg(any(target_os = "macos", target_os = "ios"))]
//! Taking the slot 0 context back, stopping in the middle of a pass and resizing the sliding-window
//! rings must give the same logits and drafts as reading the same tokens into an empty context.
use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard};

use loopy_engine::{GlimmerHeadMode, GlimmerMetalOptions, MetalGlimmerEngine};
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

fn engine(ring_rollback: usize, kv_q8: bool) -> MetalGlimmerEngine {
    let spec = MiniGlimmerSpec { sliding_window: WINDOW, context_length: 1024, ..Default::default() };
    let dspec = MiniDFlash2Spec { sliding_window: WINDOW, ..Default::default() };
    let g = Arc::new(GgufFile::from_bytes(build_mini_glimmer_gguf(&spec)).unwrap());
    let d = Arc::new(GgufFile::from_bytes(build_mini_dflash2_gguf(&dspec)).unwrap());
    let opts = GlimmerMetalOptions {
        ctx_len: CTX,
        max_tok: PASS,
        head_disk_refine: false,
        kv_q8,
        ring_rollback,
        ..Default::default()
    };
    MetalGlimmerEngine::load_with_drafter(MetalDevice::system_default().unwrap(), g, d, opts).unwrap()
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
