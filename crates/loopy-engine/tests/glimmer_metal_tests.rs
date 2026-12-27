#![cfg(target_os = "macos")]
//! Muse Glimmer 1.5 and DFlash-2 Metal GPU parity tests.
//!
//! Verifies target logits/greedy against `CpuGlimmerModel`, DFlash-2 candidates/scores against
//! `CpuDFlash2Drafter`, tree verification parity, speculative DFlash-2 + tree + SAM copy-lookup
//! exact greedy parity, and multi-user batch exact parity against single-stream decode.

use std::sync::Arc;

use loopy_core::{greedy_argmax, CpuDFlash2Drafter, CpuGlimmerModel, GlimmerActQuant};
use loopy_engine::{Device, GlimmerHeadMode, GlimmerMetalOptions, GlimmerNax, MetalGlimmerEngine};
use loopy_gguf::{
    build_mini_dflash2_gguf, build_mini_glimmer_gguf, GgufFile, MiniDFlash2Spec, MiniGlimmerSpec,
};

fn ref_kv_f16() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| std::env::set_var("LOOPY_REF_KV_F16", "1"));
}

fn target_gguf() -> Arc<GgufFile> {
    Arc::new(GgufFile::from_bytes(build_mini_glimmer_gguf(&MiniGlimmerSpec::default())).unwrap())
}

fn drafter_gguf() -> Arc<GgufFile> {
    Arc::new(GgufFile::from_bytes(build_mini_dflash2_gguf(&MiniDFlash2Spec::default())).unwrap())
}

fn test_tokens(n: usize, vocab: usize, seed: u32) -> Vec<u32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 8) % (vocab as u32 - 8)
        })
        .collect()
}

fn opts(act: GlimmerActQuant, max_tok: usize) -> GlimmerMetalOptions {
    GlimmerMetalOptions {
        ctx_len: 192,
        max_tok,
        act,
        drafter_act: GlimmerActQuant::None,
        lookup: 0,
        tree_nodes: 0,
        ..GlimmerMetalOptions::default()
    }
}

#[test]
fn target_greedy_matches_cpu_reference() {
    ref_kv_f16();
    let gguf = target_gguf();
    let vocab = MiniGlimmerSpec::default().vocab_size;
    let toks = test_tokens(24, vocab, 5);
    let dev = Device::system_default().unwrap();

    for act in [GlimmerActQuant::None, GlimmerActQuant::Int16, GlimmerActQuant::Int8] {
        let cpu = CpuGlimmerModel::from_gguf_with(gguf.clone(), act).unwrap();
        let mut state = cpu.new_state();
        let mut engine = MetalGlimmerEngine::load(dev.clone(), gguf.clone(), opts(act, 64), &[]).unwrap();

        let mut same = 0usize;
        for (pos, &tok) in toks.iter().enumerate() {
            let cpu_out = cpu.forward_token(tok, pos, &mut state).unwrap();
            let cpu_tok = greedy_argmax(&cpu_out.logits);
            let (gpu_tok, gpu_val) = engine.forward_slot(0, &[tok], GlimmerHeadMode::All).unwrap();
            if gpu_tok[0] == cpu_tok {
                same += 1;
            }
            let cpu_max = cpu_out.logits[cpu_tok as usize];
            let diff = (gpu_val[0] - cpu_max).abs();
            assert!(
                diff < if act == GlimmerActQuant::Int8 { 0.35 } else { 0.02 },
                "act={act:?} pos={pos}: gpu_val={} cpu_max={} diff={diff}",
                gpu_val[0],
                cpu_max
            );
        }
        assert!(
            same >= toks.len() - 1,
            "act={act:?}: only {same}/{} top-1 tokens matched CPU ref",
            toks.len()
        );
    }
}

#[test]
fn prefill_and_decode_match_single_steps() {
    let gguf = target_gguf();
    let vocab = MiniGlimmerSpec::default().vocab_size;
    let prompt = test_tokens(40, vocab, 19);
    let dev = Device::system_default().unwrap();

    let mut single = MetalGlimmerEngine::load(dev.clone(), gguf.clone(), opts(GlimmerActQuant::None, 64), &[]).unwrap();
    let mut last_single = 0u32;
    for &t in &prompt {
        let (ot, _) = single.forward_slot(0, &[t], GlimmerHeadMode::All).unwrap();
        last_single = ot[0];
    }
    let mut seq_single = vec![last_single];
    let mut cur = last_single;
    for _ in 0..19 {
        let (ot, _) = single.forward_slot(0, &[cur], GlimmerHeadMode::All).unwrap();
        cur = ot[0];
        seq_single.push(cur);
    }

    let mut batched = MetalGlimmerEngine::load(dev, gguf, opts(GlimmerActQuant::None, 64), &[]).unwrap();
    let (seq_batched, _) = batched.bench_target(&prompt, 20, &[]).unwrap();
    assert_eq!(seq_batched, seq_single);
}

#[test]
fn drafter_matches_cpu_reference() {
    ref_kv_f16();
    let tg = target_gguf();
    let dg = drafter_gguf();
    let vocab = MiniGlimmerSpec::default().vocab_size;
    let prompt = test_tokens(20, vocab, 31);
    let dev = Device::system_default().unwrap();

    let cpu_t = CpuGlimmerModel::from_gguf_with(tg.clone(), GlimmerActQuant::None).unwrap();
    let cpu_d = CpuDFlash2Drafter::from_gguf_with(dg.clone(), tg.clone(), GlimmerActQuant::None).unwrap();
    let taps = cpu_d.config().target_layers.clone();
    let mut t_state = cpu_t.new_state();
    let mut d_state = cpu_d.new_state();
    let mut anchor = 0u32;
    for (pos, &tok) in prompt.iter().enumerate() {
        let (out, captured) = cpu_t.forward_token_taps(tok, pos, &mut t_state, true, &taps).unwrap();
        let refs: Vec<&[f32]> = captured.layer_inputs.iter().map(Vec::as_slice).collect();
        cpu_d.inject(&mut d_state, pos, &refs).unwrap();
        anchor = greedy_argmax(&out.logits);
    }
    let n_block = cpu_d.config().block_size;
    let cpu_blk = cpu_d.block(&d_state, anchor, n_block).unwrap();
    let cpu_draft = cpu_d.walk(&cpu_blk, 0.0);

    let mut gpu = MetalGlimmerEngine::load_with_drafter(dev, tg, dg, opts(GlimmerActQuant::None, 64)).unwrap();
    let gpu_anchor = gpu.prefill(&prompt).unwrap();
    assert_eq!(gpu_anchor, anchor);

    let (cand, unary, scores, top_k) = gpu.draft_lattice(gpu_anchor, n_block).unwrap();
    let n_slots = n_block - 1;
    for s in 0..n_slots {
        let g_cand = &cand[s * top_k..(s + 1) * top_k];
        let c_cand = &cpu_blk.candidates[s + 1];
        assert_eq!(g_cand[0], c_cand[0], "slot {s}: top-1 candidate mismatch");
        let u_diff = (unary[s * top_k] - cpu_blk.unary[s + 1][0]).abs();
        assert!(u_diff < 0.08, "slot {s}: unary diff {u_diff}");
        let sc_diff = (scores[s * top_k * top_k] - cpu_blk.scores[s + 1][0]).abs();
        assert!(sc_diff < 0.08, "slot {s}: score diff {sc_diff}");
    }

    let gpu_draft = gpu.draft(gpu_anchor, n_slots, 0.0).unwrap();
    assert_eq!(gpu_draft, cpu_draft.tokens);
}

#[test]
fn speculative_dflash2_trees_and_lookup_match_plain_greedy() {
    let tg = target_gguf();
    let dg = drafter_gguf();
    let vocab = MiniGlimmerSpec::default().vocab_size;
    let mut prompt = test_tokens(32, vocab, 77);
    // Append a repeated span so lookup copy paths are exercised too.
    let repeat = prompt[4..20].to_vec();
    prompt.extend_from_slice(&repeat);
    let dev = Device::system_default().unwrap();

    let mut plain = MetalGlimmerEngine::load(dev.clone(), tg.clone(), opts(GlimmerActQuant::None, 64), &[]).unwrap();
    let (expected, _) = plain.bench_target(&prompt, 40, &[]).unwrap();

    // 1. Chain only (no trees, no lookup)
    let mut eng_chain = MetalGlimmerEngine::load_with_drafter(
        dev.clone(),
        tg.clone(),
        dg.clone(),
        opts(GlimmerActQuant::None, 64),
    )
    .unwrap();
    let max_d = eng_chain.max_draft();
    let (actual_chain, st_chain) = eng_chain.generate_dflash2(&prompt, 40, &[], max_d, 0.0, |_| {}).unwrap();
    assert_eq!(actual_chain, expected, "chain speculative output diverged from plain greedy");
    assert!(st_chain.spec.steps > 0);

    // 2. Trees + SAM lookup enabled
    let tree_opts = GlimmerMetalOptions {
        ctx_len: 192,
        max_tok: 64,
        act: GlimmerActQuant::None,
        drafter_act: GlimmerActQuant::None,
        lookup: 48,
        lookup_min_match: 3,
        lookup_strong_match: 8,
        lookup_strong_level: 1,
        lookup_ramp: 1,
        tree_nodes: 15,
        ..GlimmerMetalOptions::default()
    };
    let mut eng_tree = MetalGlimmerEngine::load_with_drafter(dev, tg, dg, tree_opts).unwrap();
    let (actual_tree, st_tree) = eng_tree.generate_dflash2(&prompt, 40, &[], max_d, 0.0, |_| {}).unwrap();
    assert_eq!(actual_tree, expected, "tree+lookup speculative output diverged from plain greedy");
    assert!(st_tree.spec.steps > 0);
}

#[test]
fn multi_user_batch_matches_single_stream_exact() {
    let tg = target_gguf();
    let vocab = MiniGlimmerSpec::default().vocab_size;
    let dev = Device::system_default().unwrap();

    let prompts: Vec<Vec<u32>> = (0..8)
        .map(|i| test_tokens(10 + i * 3, vocab, 100 + i as u32 * 17))
        .collect();
    let refs: Vec<&[u32]> = prompts.iter().map(Vec::as_slice).collect();

    let mut single = MetalGlimmerEngine::load(dev.clone(), tg.clone(), opts(GlimmerActQuant::None, 64), &[]).unwrap();
    let mut expected = Vec::with_capacity(8);
    for p in &refs {
        let (toks, _) = single.bench_target(p, 24, &[]).unwrap();
        expected.push(toks);
    }

    // Verify exact batch-size invariance: B=2, B=4, B=8 must match each other token-for-token,
    // and match single-stream greedy under exact f32 GEMV (`LOOPY_GLIMMER_METAL_MODE=gemv`).
    let mut batch_eng = MetalGlimmerEngine::load_batch(dev.clone(), tg.clone(), opts(GlimmerActQuant::None, 64), 8).unwrap();
    let s8 = batch_eng.generate_batch_greedy(&refs[..8], &[24; 8], &[]).unwrap();
    for b in [2usize, 4] {
        let max_toks = vec![24usize; b];
        let stats = batch_eng.generate_batch_greedy(&refs[..b], &max_toks, &[]).unwrap();
        assert_eq!(stats.streams.len(), b);
        for s in 0..b {
            assert_eq!(
                stats.streams[s], s8.streams[s],
                "Metal batch B={b} slot {s} diverged from B=8"
            );
        }
    }
    // Verify exact parity vs B=1 single-stream in bit-exact GEMV mode.
    let mut batch_exact = MetalGlimmerEngine::load_batch(dev, tg, opts(GlimmerActQuant::None, 64), 8).unwrap();
    batch_exact.set_mat_mode("gemv");
    let exact4 = batch_exact.generate_batch_greedy(&refs[..4], &[24; 4], &[]).unwrap();
    for (s, want) in expected.iter().enumerate().take(4) {
        assert_eq!(
            &exact4.streams[s], want,
            "Metal exact batch B=4 slot {s} diverged from single-stream greedy"
        );
    }
}

/// Prompt windows on the neural accelerators give the numbers of the usual kernels up to
/// rounding, and switching them off gives exactly the usual numbers. Without accelerators all
/// engines are the same.
#[test]
fn nax_windows_match_the_usual_kernels() {
    let gguf = target_gguf();
    let toks = test_tokens(170, MiniGlimmerSpec::default().vocab_size, 23);
    let load = |nax| {
        let o = GlimmerMetalOptions { nax, ..opts(GlimmerActQuant::None, 80) };
        MetalGlimmerEngine::load(Device::system_default().unwrap(), gguf.clone(), o, &[]).unwrap()
    };
    // Windows of the register kernel, the tile kernel, both, and today's kernels.
    let run = |e: &mut MetalGlimmerEngine| {
        e.reset().unwrap();
        let (mut at, mut out) = (0, vec![]);
        for n in [12usize, 16, 5, 1, 30, 26, 80] {
            let (tok, val) = e.forward_slot(0, &toks[at..at + n], GlimmerHeadMode::Last).unwrap();
            out.push((tok[0], val[0]));
            at += n;
        }
        out
    };
    let mut off = load(GlimmerNax::Off);
    assert_eq!(off.nax_status(), Err("LOOPY_GLIMMER_NAX=0"));
    let want = run(&mut off);
    for nax in [GlimmerNax::Auto, GlimmerNax::TileOnly] {
        let mut e = load(nax);
        match e.nax_status() {
            Ok((tile, reg)) => assert!(tile > 0 && (nax == GlimmerNax::Auto || reg == 0)),
            Err(why) => eprintln!("no accelerators: {why}"),
        }
        for (i, (g, w)) in run(&mut e).iter().zip(&want).enumerate() {
            assert!((g.1 - w.1).abs() < 0.02, "{nax:?} window {i}: {g:?} != {w:?}");
        }
        e.set_nax(false);
        assert_eq!(run(&mut e), want, "{nax:?} switched off");
    }
}

/// Attention on the neural accelerators gives the numbers of the usual kernels up to rounding, for
/// a model with the head shape of the real one, across the end of the sliding window and the growth
/// of the cache.
#[test]
fn nax_attention_matches_the_usual_kernels() {
    let spec = MiniGlimmerSpec { n_heads: 32, n_kv_heads: 2, head_dim: 128, sliding_window: 128, context_length: 1024, ..Default::default() };
    let gguf = Arc::new(GgufFile::from_bytes(build_mini_glimmer_gguf(&spec)).unwrap());
    let toks = test_tokens(700, spec.vocab_size, 29);
    let load = |nax, nax_attn, kv_q8| {
        let o = GlimmerMetalOptions { ctx_len: 1024, kv_q8, nax, nax_attn, ..opts(GlimmerActQuant::None, 64) };
        MetalGlimmerEngine::load(Device::system_default().unwrap(), gguf.clone(), o, &[]).unwrap()
    };
    let run = |e: &mut MetalGlimmerEngine| {
        e.reset().unwrap();
        let (mut at, mut out) = (0, vec![]);
        for n in [5usize, 1, 64, 8, 64, 64, 16, 64, 64, 64, 64, 33, 1, 64, 64, 8, 1] {
            let tok = e.score_window(&toks[at..at + n]).unwrap();
            out.push((tok[n - 1] as usize, e.last_logits(n - 1).unwrap()));
            at += n;
        }
        out
    };
    assert!(!GlimmerMetalOptions::default().nax_attn);
    let mut off = load(GlimmerNax::Off, true, true);
    off.set_nax(true);
    assert_eq!(off.nax_attn_status(), Err("LOOPY_GLIMMER_NAX=0"));
    drop(off);
    let tile = load(GlimmerNax::TileOnly, true, true);
    assert!(tile.nax_attn_status().is_err());
    drop(tile);
    for kv_q8 in [false, true] {
        let mut usual = load(GlimmerNax::Auto, false, kv_q8);
        assert!(usual.nax_attn_status().is_err());
        let want = run(&mut usual);
        usual.set_nax_attn(true);
        usual.set_nax(false);
        usual.set_nax(true);
        assert!(usual.nax_attn_status().is_err());
        let mut e = load(GlimmerNax::Auto, true, kv_q8);
        let got = run(&mut e);
        assert_eq!(e.device_bytes().unwrap(), usual.device_bytes().unwrap());
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g.0, w.0, "winner at window {i}, INT8 {kv_q8}");
            let mut diff = g.1.iter().zip(&w.1).map(|(x, y)| (x - y).abs());
            if kv_q8 {
                // Requantizing each layer's KV amplifies the effect of rounding. Check the
                // entire distribution as well as the winning token and its score.
                let rms = (diff.map(|d| d * d).sum::<f32>() / w.1.len() as f32).sqrt();
                assert!(rms < 0.02, "INT8 logit RMS at window {i}: {rms}");
                assert!((g.1[g.0] - w.1[w.0]).abs() < 0.02, "INT8 top logit at window {i}");
            } else {
                assert!(diff.all(|d| d < 0.02), "half logits at window {i}");
            }
        }
        match e.nax_attn_status() {
            Ok(()) => assert_ne!(got, want, "ran on the usual kernels"),
            Err(why) => {
                eprintln!("attention off: {why}");
                assert_eq!(got, want);
            }
        }
        let enabled = e.nax_attn_status().is_ok();
        e.set_nax(false);
        e.set_nax_attn(true);
        assert!(e.nax_attn_status().is_err());
        e.set_nax(true);
        assert_eq!(e.nax_attn_status().is_ok(), enabled);
        e.set_nax_attn(false);
        e.set_nax(false);
        e.set_nax(true);
        assert!(e.nax_attn_status().is_err());
        assert_eq!(run(&mut e), want, "attention stayed off across a global toggle");
        e.set_nax_attn(true);
        let profile = e.autotune_small_batch_kernel().unwrap();
        assert!(profile.len() < 256, "{profile}");
        if e.nax_attn_status().is_ok() {
            assert!(profile.ends_with(" attn"), "{profile}");
        }
    }
}

/// Trees of 16 tokens verify on the neural accelerators, plain decoding does not. Both choose the
/// same tokens, unless the best two are closer than the rounding of the half-precision inputs.
#[test]
fn nax_tree_verify_matches_plain_greedy() {
    let (tg, dg) = (target_gguf(), drafter_gguf());
    let o = GlimmerMetalOptions { tree_nodes: 15, ..opts(GlimmerActQuant::None, 64) };
    let mut e = MetalGlimmerEngine::load_with_drafter(Device::system_default().unwrap(), tg, dg, o).unwrap();
    let draft = e.max_draft();
    let mut same = 0;
    for seed in 70..78 {
        let prompt = test_tokens(48, MiniGlimmerSpec::default().vocab_size, seed);
        let (plain, _) = e.bench_target(&prompt, 40, &[]).unwrap();
        e.reset().unwrap();
        let (spec, _) = e.generate_dflash2(&prompt, 40, &[], draft, 0.0, |_| {}).unwrap();
        let Some(at) = plain.iter().zip(&spec).position(|(a, b)| a != b) else {
            assert_eq!(spec, plain);
            same += 1;
            continue;
        };
        e.reset().unwrap();
        let ctx: Vec<u32> = prompt.iter().chain(&plain[..at]).copied().collect();
        let (last, head) = ctx.split_last().unwrap();
        e.prefill(head).unwrap();
        e.score_window(&[*last]).unwrap();
        let l = e.last_logits(0).unwrap();
        let gap = l[plain[at] as usize] - l[spec[at] as usize];
        eprintln!("seed {seed}: token {at} differs, gap {gap}");
        assert!(gap.abs() < 0.01, "seed {seed}: token {at} differs with a gap of {gap}");
    }
    eprintln!("{same}/8 identical");
}

#[test]
fn kernel_profile_reports_long_windows() {
    let mut e = MetalGlimmerEngine::load(Device::system_default().unwrap(), target_gguf(), opts(GlimmerActQuant::None, 64), &[]).unwrap();
    let on = e.autotune_small_batch_kernel().unwrap();
    assert!(on.contains(" | T16 m4 ") && on.contains(", T64 mmh "), "{on}");
    assert!(if e.nax_status().is_ok() { on.contains(" na ") && !on.contains(" attn") } else { on.contains(", na off: ") }, "{on}");
    // The app reads the line into 256 bytes.
    assert!(on.len() < 256, "{} bytes: {on}", on.len());
}
