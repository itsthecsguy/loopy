#![cfg(not(target_os = "macos"))]
//! Split-K decode attention (`inkling2_attn.cu`) and prefill flash attention
//! (`inkling2_prefill_attn.cu`) on the GPU box.
//!
//! The old kernels stay reachable with `LOOPY_INKLING2_ATTN_SPLITK=0` and
//! `LOOPY_INKLING2_PREFILL_FA=0`, and these tests compare against them. The decode switch is
//! read when an engine is built and the prefill switch on every chunk, so every test here holds
//! ENV_LOCK while it sets a variable and builds or runs an engine.
//!
//! Two synthetic shapes: the default mini model (head_dim 16, 2 query heads per KV head,
//! rel_dim 4, window 8, extent 10) and a wide one with the real model's head shape (head_dim 128,
//! 3 query heads per KV head, rel_dim 16) and a 48-token window, which the prefill flash kernel
//! needs. Both use a 4096-token context so windows can cross the point where full-layer blocks
//! grow from 64 to 128 keys (query key count 1985).

use std::sync::{Arc, Mutex, MutexGuard};

use loopy_core::greedy_argmax;
use loopy_engine::{CudaInkling2Engine, Device, EngineConfig, Inkling2Weights, SamplingMode};
use loopy_gguf::{build_mini_inkling2_gguf, GgufFile, MiniInkling2Spec};

const LOGIT_TOL: f32 = 5e-2;
const HIDDEN_TOL: f32 = 2e-2;
/// Prefill flash attention against the old prefill kernel, relative to the largest logit.
const PF_LOGIT_TOL: f32 = 2e-2;
const TIE_MARGIN: f32 = 0.1;

static ENV_LOCK: Mutex<()> = Mutex::new(());

fn lock() -> MutexGuard<'static, ()> {
    ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn set_env(name: &str, value: Option<&str>) {
    match value {
        Some(v) => std::env::set_var(name, v),
        None => std::env::remove_var(name),
    }
}

fn small_spec() -> MiniInkling2Spec {
    MiniInkling2Spec {
        context_length: 4096,
        ..MiniInkling2Spec::default()
    }
}

fn wide_spec() -> MiniInkling2Spec {
    MiniInkling2Spec {
        n_heads: 6,
        n_kv_heads: 2,
        head_dim: 128,
        rel_dim: 16,
        rel_extent: 40,
        sliding_window: 48,
        context_length: 4096,
        ..MiniInkling2Spec::default()
    }
}

/// Builds an engine with `LOOPY_INKLING2_ATTN_SPLITK` set as given. Call with ENV_LOCK held.
fn engine(spec: &MiniInkling2Spec, split_k: bool, cfg: EngineConfig) -> CudaInkling2Engine {
    set_env("LOOPY_INKLING2_ATTN_SPLITK", Some(if split_k { "1" } else { "0" }));
    let gguf = Arc::new(GgufFile::from_bytes(build_mini_inkling2_gguf(spec)).expect("parse synthetic gguf"));
    let device = Device::system_default().expect("cuda device");
    let weights = Arc::new(Inkling2Weights::load_from_gguf_file(device, gguf).expect("load weights"));
    let e = CudaInkling2Engine::new(weights, cfg).expect("engine");
    set_env("LOOPY_INKLING2_ATTN_SPLITK", None);
    e
}

fn test_tokens(n: usize, seed: usize, vocab: usize) -> Vec<u32> {
    (0..n).map(|i| ((i * 7 + 3 + seed * 13) % (vocab - 8)) as u32).collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn rel_diff(want: &[f32], got: &[f32]) -> f32 {
    let scale = want.iter().fold(1.0f32, |m, x| m.max(x.abs()));
    let d = max_abs_diff(want, got);
    assert!(d.is_finite(), "non-finite difference");
    d / scale
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Logits and final hidden states of forced-token windows, in the window sizes given (cycled).
fn run_windows(e: &mut CudaInkling2Engine, base: &[u32], tokens: &[u32], sizes: &[usize]) -> Vec<(Vec<f32>, Vec<f32>)> {
    e.prefill(base, SamplingMode::Greedy).expect("prefill");
    let mut out = Vec::new();
    let mut i = 0;
    let mut k = 0;
    while i < tokens.len() {
        let n = sizes[k % sizes.len()].min(tokens.len() - i);
        let r = e.forward_window(&tokens[i..i + n], SamplingMode::Logits).expect("window");
        let h = e.read_final_hidden(n - 1).expect("hidden");
        out.push((r.logits.expect("logits"), h));
        i += n;
        k += 1;
    }
    out
}

/// Split-K against the old decode kernel over forced tokens: a short prefill (window path, so
/// also the decode kernel), then windows of mixed sizes across the 64 and 128 block edges.
#[test]
fn test_splitk_matches_old_kernel() {
    let _g = lock();
    for (name, spec) in [("small", small_spec()), ("wide", wide_spec())] {
        let vocab = spec.vocab_size_unpadded;
        let base = test_tokens(50, 1, vocab);
        let tokens = test_tokens(110, 2, vocab);
        let sizes = [1, 7, 16, 3, 1, 1, 12];
        let mut old = engine(&spec, false, EngineConfig::default());
        let mut new = engine(&spec, true, EngineConfig::default());
        old.fast_prefill.set_enabled(false);
        new.fast_prefill.set_enabled(false);
        let want = run_windows(&mut old, &base, &tokens, &sizes);
        let got = run_windows(&mut new, &base, &tokens, &sizes);
        let mut worst = (0.0f32, 0.0f32);
        for (i, ((wl, wh), (gl, gh))) in want.iter().zip(&got).enumerate() {
            let dl = max_abs_diff(wl, gl);
            let dh = max_abs_diff(wh, gh);
            worst = (worst.0.max(dl), worst.1.max(dh));
            assert!(dl < LOGIT_TOL, "{name} window {i}: logits max_abs_diff {dl}");
            assert!(dh < HIDDEN_TOL, "{name} window {i}: hidden max_abs_diff {dh}");
        }
        println!("{name}: split-K vs old, worst logits {:.3e}, hidden {:.3e}", worst.0, worst.1);
    }
}

/// Window of T tokens against T single steps, bit for bit, at contexts where a window crosses a
/// split block edge (64, 128), the sliding window edge and the extent, and the point where
/// full-layer blocks grow to 128 keys.
fn window_vs_single(e: &mut CudaInkling2Engine, base: &[u32], window: &[u32], label: &str) {
    e.prefill(base, SamplingMode::Greedy).expect("prefill");
    let mut ref_hidden = Vec::new();
    let mut ref_logits = Vec::new();
    for &tok in window {
        let out = e.forward_window(&[tok], SamplingMode::Logits).expect("single step");
        ref_hidden.push(bits(&e.read_final_hidden(0).expect("hidden")));
        ref_logits = bits(out.logits.as_ref().expect("logits"));
    }
    e.prefill(base, SamplingMode::Greedy).expect("prefill");
    let out = e.forward_window(window, SamplingMode::Logits).expect("window");
    for (i, want) in ref_hidden.iter().enumerate() {
        let h = bits(&e.read_final_hidden(i).expect("hidden"));
        assert_eq!(&h, want, "{label}: final hidden of window token {i} differs");
    }
    assert_eq!(bits(out.logits.as_ref().expect("logits")), ref_logits, "{label}: last logits differ");
}

#[test]
fn test_splitk_window_matches_single_step_bitwise() {
    let _g = lock();
    for (name, spec) in [("small", small_spec()), ("wide", wide_spec())] {
        let vocab = spec.vocab_size_unpadded;
        let mut e = engine(&spec, true, EngineConfig::default());
        for base_len in [3usize, 57, 120, 1975] {
            let base = test_tokens(base_len, 3, vocab);
            for t in [16usize, 5] {
                let window = test_tokens(t, 4 + t, vocab);
                window_vs_single(&mut e, &base, &window, &format!("{name} base {base_len} T={t}"));
            }
        }
    }
}

/// The full-attention cache grows inside the window in one run and between single steps in
/// the other. Results must still match bit for bit.
#[test]
fn test_splitk_window_bitwise_across_full_growth() {
    let _g = lock();
    let spec = small_spec();
    let vocab = spec.vocab_size_unpadded;
    let base = test_tokens(24, 5, vocab);
    let window = test_tokens(16, 6, vocab);
    let cfg = || EngineConfig {
        initial_full_kv_capacity: 32,
        ..EngineConfig::default()
    };

    let mut a = engine(&spec, true, cfg());
    a.prefill(&base, SamplingMode::Greedy).expect("prefill");
    let mut ref_hidden = Vec::new();
    for &tok in &window {
        a.forward_window(&[tok], SamplingMode::Logits).expect("single step");
        ref_hidden.push(bits(&a.read_final_hidden(0).expect("hidden")));
    }

    let mut b = engine(&spec, true, cfg());
    b.prefill(&base, SamplingMode::Greedy).expect("prefill");
    b.forward_window(&window, SamplingMode::Logits).expect("window");
    for (i, want) in ref_hidden.iter().enumerate() {
        assert_eq!(&bits(&b.read_final_hidden(i).expect("hidden")), want, "growth: window token {i}");
    }
}

/// Prefill flash attention against the old prefill kernel on the wide model: last-token logits,
/// greedy token, then a few decode steps on top of each cache.
#[test]
fn test_prefill_fa_matches_old_kernel() {
    let _g = lock();
    let spec = wide_spec();
    let vocab = spec.vocab_size_unpadded;
    let mut e = engine(&spec, true, EngineConfig::default());
    let steps = test_tokens(4, 9, vocab);
    for (len, chunk) in [(200usize, 64usize), (300, 48), (130, 128), (97, 16)] {
        let prompt = test_tokens(len, 7 + len, vocab);
        let mut run = |fa: bool| {
            set_env("LOOPY_INKLING2_PREFILL_FA", Some(if fa { "1" } else { "0" }));
            e.fast_prefill.set_enabled(true);
            e.fast_prefill.set_tier(loopy_cuda::inkling2_prefill_host::Fp4Tier::Int);
            e.fast_prefill.set_chunk(chunk);
            let out = e.prefill(&prompt, SamplingMode::Logits).expect("prefill");
            assert_eq!(e.fast_prefill.last_fast_tokens(), len, "len {len}: fast path did not run");
            let mut logits = vec![out.logits.expect("prefill logits")];
            let next = out.next_token_id;
            for &tok in &steps {
                let r = e.forward_window(&[tok], SamplingMode::Logits).expect("step");
                logits.push(r.logits.expect("logits"));
            }
            set_env("LOOPY_INKLING2_PREFILL_FA", None);
            (next, logits)
        };
        let (old_tok, old) = run(false);
        let (fa_tok, fa) = run(true);
        let best = greedy_argmax(&old[0]);
        assert_eq!(best, old_tok);
        assert!(
            fa_tok == old_tok || old[0][old_tok as usize] - old[0][fa_tok as usize] <= TIE_MARGIN,
            "len {len} chunk {chunk}: greedy token {fa_tok} vs {old_tok}"
        );
        for (i, (w, g)) in old.iter().zip(&fa).enumerate() {
            let d = rel_diff(w, g);
            println!("len {len} chunk {chunk} logits {i}: flash vs old rel diff {d:.3e}");
            assert!(d < PF_LOGIT_TOL, "len {len} chunk {chunk} logits {i}: rel diff {d}");
        }
    }
}

/// Compare the speed override to the default on identical synthetic weights.
/// Run alone in release mode with --ignored --nocapture. Reading logits waits
/// for the device, so these are complete prefill times including the transfer.
#[test]
#[ignore = "manual timing on CUDA, use --release"]
fn bench_integer_prefill_attention_precision() {
    use std::time::Instant;

    let _g = lock();
    let spec = wide_spec();
    let split_key = "LOOPY_INKLING2_PREFILL_FA_SPLIT";
    let original = std::env::var(split_key).ok();
    let mut engines = [Some("0"), None].map(|split| {
        set_env(split_key, split);
        let mut e = engine(&spec, true, EngineConfig::default());
        e.fast_prefill.set_enabled(true);
        assert!(e.fast_prefill.set_tier(loopy_cuda::inkling2_prefill_host::Fp4Tier::Int));
        e.fast_prefill.set_chunk(512);
        e
    });
    set_env(split_key, original.as_deref());
    let flash_key = "LOOPY_INKLING2_PREFILL_FA";
    let original = std::env::var(flash_key).ok();
    set_env(flash_key, Some("1"));
    for len in [300, 1024, 2048] {
        let prompt = test_tokens(len, 7 + len, spec.vocab_size_unpadded);
        let mut times = [Vec::new(), Vec::new()];
        // Alternate the order to balance clock changes after two warmup rounds.
        for round in 0..17 {
            for i in [round % 2, 1 - round % 2] {
                let t = Instant::now();
                let out = engines[i].prefill(&prompt, SamplingMode::Logits).unwrap();
                let ms = t.elapsed().as_secs_f64() * 1000.0;
                assert_eq!(engines[i].fast_prefill.last_fast_tokens(), len);
                assert!(out.logits.unwrap().iter().all(|v| v.is_finite()));
                if round >= 2 {
                    times[i].push(ms);
                }
            }
        }
        let [single, split] = times.map(|mut samples| {
            samples.sort_by(f64::total_cmp);
            samples[samples.len() / 2]
        });
        println!("tokens={len} median_ms single={single:.3} split={split:.3}");
    }
    set_env(flash_key, original.as_deref());
}
