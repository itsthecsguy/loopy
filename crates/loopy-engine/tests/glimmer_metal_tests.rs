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
fn tree_verification_respects_target_scratch_capacity() {
    let prompt = test_tokens(24, MiniGlimmerSpec::default().vocab_size, 77);
    let options = GlimmerMetalOptions {
        tree_nodes: 15,
        lookup: 48,
        ..opts(GlimmerActQuant::None, 8)
    };
    let mut engine = MetalGlimmerEngine::load_with_drafter(
        Device::system_default().unwrap(),
        target_gguf(),
        drafter_gguf(),
        options,
    )
    .unwrap();
    let profile = engine.autotune_small_batch_kernel().unwrap();
    assert!(profile.contains("T8(") && !profile.contains("T16"), "{profile}");
    let (expected, _) = engine.bench_target(&prompt, 40, &[]).unwrap();
    engine.reset().unwrap();
    let (tokens, stats) = engine.generate_dflash2(&prompt, 40, &[], 7, 0.0, |_| {}).unwrap();
    assert_eq!(tokens, expected);
    assert!(stats.spec.steps > 1);
    assert!(stats.pass_tokens <= 8 * stats.spec.steps);
}

#[test]
fn linear_draft_leaves_room_for_the_anchor() {
    let prompt = test_tokens(8, MiniGlimmerSpec::default().vocab_size, 77);
    for max_tok in [1, 4] {
        let mut engine = MetalGlimmerEngine::load_with_drafter(
            Device::system_default().unwrap(),
            target_gguf(),
            drafter_gguf(),
            opts(GlimmerActQuant::None, max_tok),
        )
        .unwrap();
        let (expected, _) = engine.bench_target(&prompt, 12, &[]).unwrap();
        engine.reset().unwrap();
        let (tokens, stats) = engine.generate_dflash2(&prompt, 12, &[], 7, 0.0, |_| {}).unwrap();
        assert_eq!(tokens, expected);
        assert_eq!(stats.spec.steps == 0, max_tok == 1);
        assert!(stats.pass_tokens <= max_tok * stats.spec.steps);
    }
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

#[test]
fn flash_attn_gqa16_and_dfl_match_split_exact() {
    use loopy_metal::glimmer_dflash2::{DflBlockAttnParams, GlimmerDFlash2Ops};
    use loopy_metal::glimmer_ops::{GlmAttnParams, GlimmerOps};
    use loopy_metal::{CommandBatch, MetalDevice, PipelineCache};
    use std::sync::Arc;

    let dev = MetalDevice::system_default().unwrap();
    let cache = Arc::new(PipelineCache::new(dev.clone()));
    let ops = GlimmerOps::new(cache.clone());
    let dfl_ops = GlimmerDFlash2Ops::new(cache);

    let mut seed = 1337u64;
    let mut next_f = || -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((seed >> 40) as f32) / ((1u64 << 24) as f32)) * 2.0 - 1.0
    };

    // 1. Target GQA-16 FlashAttention (32 heads, 2 kv_heads, hd=128) across modes 0, 1, 2 (SWA + Full).
    let (n_heads, n_kv, hd) = (32usize, 2usize, 128usize);
    let q_dim = n_heads * hd;
    let kv_dim = n_kv * hd;
    let max_tok = 16usize;
    let kv_cap = 320usize;
    let n_slots = 4usize;

    let q_data: Vec<f32> = (0..max_tok * q_dim).map(|_| next_f() * 0.5).collect();
    let g_data: Vec<f32> = (0..max_tok * q_dim).map(|_| next_f()).collect();
    let kv_k_data: Vec<u16> = (0..n_slots * kv_cap * kv_dim)
        .map(|_| half::f16::from_f32(next_f() * 0.5).to_bits())
        .collect();
    let kv_v_data: Vec<u16> = (0..n_slots * kv_cap * kv_dim)
        .map(|_| half::f16::from_f32(next_f() * 0.5).to_bits())
        .collect();
    let nk_data: Vec<u16> = (0..max_tok * kv_dim)
        .map(|_| half::f16::from_f32(next_f() * 0.5).to_bits())
        .collect();
    let nv_data: Vec<u16> = (0..max_tok * kv_dim)
        .map(|_| half::f16::from_f32(next_f() * 0.5).to_bits())
        .collect();

    let q_v = dev.alloc_shared_init(&q_data, None).unwrap().full_view();
    let g_v = dev.alloc_shared_init(&g_data, None).unwrap().full_view();
    let kv_k_v = dev.alloc_shared_init(&kv_k_data, None).unwrap().full_view();
    let kv_v_v = dev.alloc_shared_init(&kv_v_data, None).unwrap().full_view();
    let nk_v = dev.alloc_shared_init(&nk_data, None).unwrap().full_view();
    let nv_v = dev.alloc_shared_init(&nv_data, None).unwrap().full_view();
    let part_v = dev
        .alloc_shared_zeroed(GlimmerOps::attn_partial_floats(max_tok, n_heads, hd) * 4, None)
        .unwrap()
        .full_view();
    let out_ref_v = dev.alloc_shared_zeroed(max_tok * q_dim * 4, None).unwrap().full_view();
    let out_fl_v = dev.alloc_shared_zeroed(max_tok * q_dim * 4, None).unwrap().full_view();

    // Build tree meta (mode=2) for 13 nodes with branching parents.
    let parents: [usize; 13] = [0, 0, 1, 2, 1, 4, 0, 6, 7, 3, 9, 5, 10];
    let mut tree_meta = vec![0u32; 64 + 64 * 32];
    let mut depths = [0u32; 13];
    for t in 0..13 {
        if t > 0 {
            depths[t] = depths[parents[t]] + 1;
        }
        tree_meta[t] = depths[t];
        let mut chain = Vec::new();
        let mut cur = t;
        loop {
            chain.push(cur as u32);
            if cur == 0 {
                break;
            }
            cur = parents[cur];
        }
        chain.reverse();
        for (d, &nid) in chain.iter().enumerate() {
            tree_meta[64 + t * 32 + d] = nid;
        }
    }
    let tree_meta_v = dev.alloc_shared_init(&tree_meta, None).unwrap().full_view();

    // Build batch meta (mode=1) for 4 slots at different positions.
    let mut batch_meta = vec![0u32; 128];
    for s in 0..4 {
        batch_meta[s] = s as u32;
        batch_meta[64 + s] = (40 + s * 61) as u32;
    }
    let batch_meta_v = dev.alloc_shared_init(&batch_meta, None).unwrap().full_view();

    let scale = 1.0f32 / (hd as f32).sqrt();
    for &(mode, n_tok, pos0, is_swa, sw, n_splits) in &[
        (0u32, 1u32, 180u32, 0u32, 128u32, 1u32),
        (0, 8, 200, 0, 128, 1),
        (0, 11, 200, 1, 128, 1),
        (0, 11, 200, 0, 128, 4),
        (0, 16, 200, 1, 128, 2),
        (1, 4, 0, 1, 128, 1),
        (1, 4, 0, 0, 128, 4),
        (2, 13, 190, 0, 128, 1),
        (2, 13, 190, 1, 128, 4),
    ] {
        let meta_v = if mode == 1 { &batch_meta_v } else { &tree_meta_v };
        let p = GlmAttnParams {
            n_tok,
            n_heads: n_heads as u32,
            n_kv_heads: n_kv as u32,
            hd: hd as u32,
            q_stride: q_dim as u32,
            gate_stride: q_dim as u32,
            out_stride: q_dim as u32,
            kv_dim: kv_dim as u32,
            kv_slot_stride: (kv_cap * kv_dim) as u32,
            pos0,
            slot0: 0,
            sliding_window: sw,
            is_swa,
            mode,
            n_splits,
            scale,
        };
        std::env::set_var("LOOPY_GLIMMER_FLASH_ATTN", "0");
        let cmd = CommandBatch::begin(&dev, None, Some("attn_ref")).unwrap();
        ops.attn_gated(&cmd, &q_v, &kv_k_v, &kv_v_v, &nk_v, &nv_v, meta_v, &part_v, &g_v, &out_ref_v, p).unwrap();
        cmd.commit_and_wait().unwrap();

        std::env::remove_var("LOOPY_GLIMMER_FLASH_ATTN");
        let cmd = CommandBatch::begin(&dev, None, Some("attn_fl")).unwrap();
        ops.attn_gated(&cmd, &q_v, &kv_k_v, &kv_v_v, &nk_v, &nv_v, meta_v, &part_v, &g_v, &out_fl_v, p).unwrap();
        cmd.commit_and_wait().unwrap();

        let r = out_ref_v.buffer.read_vec::<f32>(n_tok as usize * q_dim);
        let f = out_fl_v.buffer.read_vec::<f32>(n_tok as usize * q_dim);
        let max_d = r.iter().zip(&f).fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(
            max_d < 2e-3,
            "glm_attn_gqa16_flash mismatch mode={mode} n={n_tok} swa={is_swa} sp={n_splits}: max_diff={max_d}"
        );
    }

    // 1b. Target GQA-16 INT8 FlashAttention vs split_q8 across modes 0 & 2 (SWA + Full).
    {
        let kv_k_q8_data: Vec<i8> = (0..n_slots * kv_cap * kv_dim)
            .map(|_| (next_f() * 120.0).round() as i8)
            .collect();
        let kv_v_q8_data: Vec<i8> = (0..n_slots * kv_cap * kv_dim)
            .map(|_| (next_f() * 120.0).round() as i8)
            .collect();
        let kv_ks_data: Vec<u16> = (0..n_slots * kv_cap * n_kv)
            .map(|_| half::f16::from_f32(0.004 + next_f().abs() * 0.003).to_bits())
            .collect();
        let kv_vs_data: Vec<u16> = (0..n_slots * kv_cap * n_kv)
            .map(|_| half::f16::from_f32(0.004 + next_f().abs() * 0.003).to_bits())
            .collect();
        let nk_q8_data: Vec<i8> = (0..max_tok * kv_dim)
            .map(|_| (next_f() * 120.0).round() as i8)
            .collect();
        let nv_q8_data: Vec<i8> = (0..max_tok * kv_dim)
            .map(|_| (next_f() * 120.0).round() as i8)
            .collect();
        let nks_data: Vec<u16> = (0..max_tok * n_kv)
            .map(|_| half::f16::from_f32(0.004 + next_f().abs() * 0.003).to_bits())
            .collect();
        let nvs_data: Vec<u16> = (0..max_tok * n_kv)
            .map(|_| half::f16::from_f32(0.004 + next_f().abs() * 0.003).to_bits())
            .collect();

        let kv_kq_v = dev.alloc_shared_init(&kv_k_q8_data, None).unwrap().full_view();
        let kv_vq_v = dev.alloc_shared_init(&kv_v_q8_data, None).unwrap().full_view();
        let kv_ks_v = dev.alloc_shared_init(&kv_ks_data, None).unwrap().full_view();
        let kv_vs_v = dev.alloc_shared_init(&kv_vs_data, None).unwrap().full_view();
        let nkq_v = dev.alloc_shared_init(&nk_q8_data, None).unwrap().full_view();
        let nvq_v = dev.alloc_shared_init(&nv_q8_data, None).unwrap().full_view();
        let nks_v = dev.alloc_shared_init(&nks_data, None).unwrap().full_view();
        let nvs_v = dev.alloc_shared_init(&nvs_data, None).unwrap().full_view();

        for &(mode, n_tok, pos0, is_swa, sw, n_splits) in &[
            (0u32, 8u32, 200u32, 0u32, 128u32, 1u32),
            (0, 16, 200, 1, 128, 4),
            (2, 13, 190, 0, 128, 1),
            (2, 13, 190, 1, 128, 4),
        ] {
            let p = GlmAttnParams {
                n_tok,
                n_heads: n_heads as u32,
                n_kv_heads: n_kv as u32,
                hd: hd as u32,
                q_stride: q_dim as u32,
                gate_stride: q_dim as u32,
                out_stride: q_dim as u32,
                kv_dim: kv_dim as u32,
                kv_slot_stride: (kv_cap * kv_dim) as u32,
                pos0,
                slot0: 0,
                sliding_window: sw,
                is_swa,
                mode,
                n_splits,
                scale,
            };
            std::env::set_var("LOOPY_GLIMMER_FLASH_ATTN", "0");
            let cmd = CommandBatch::begin(&dev, None, Some("attn_q8_ref")).unwrap();
            ops.attn_gated_q8(
                &cmd, &q_v, &kv_kq_v, &kv_vq_v, &kv_ks_v, &kv_vs_v, &nkq_v, &nvq_v, &nks_v, &nvs_v,
                &tree_meta_v, &part_v, &g_v, &out_ref_v, p,
            ).unwrap();
            cmd.commit_and_wait().unwrap();

            std::env::remove_var("LOOPY_GLIMMER_FLASH_ATTN");
            let cmd = CommandBatch::begin(&dev, None, Some("attn_q8_fl8")).unwrap();
            ops.attn_gated_q8(
                &cmd, &q_v, &kv_kq_v, &kv_vq_v, &kv_ks_v, &kv_vs_v, &nkq_v, &nvq_v, &nks_v, &nvs_v,
                &tree_meta_v, &part_v, &g_v, &out_fl_v, p,
            ).unwrap();
            cmd.commit_and_wait().unwrap();

            let r = out_ref_v.buffer.read_vec::<f32>(n_tok as usize * q_dim);
            let f = out_fl_v.buffer.read_vec::<f32>(n_tok as usize * q_dim);
            let max_d = r.iter().zip(&f).fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
            assert!(
                max_d < 2e-3,
                "glm_attn_gqa16_flash_q8 mismatch mode={mode} n={n_tok} swa={is_swa} sp={n_splits}: max_diff={max_d}"
            );
        }
    }

    // 2. DFlash-2 GQA-2 and GQA-4 FlashAttention (hd=128) for n_block=8 & 16 (SWA + Full).
    for &(dh, dkv) in &[(16usize, 8usize), (32usize, 8usize)] {
        let dq_dim = dh * hd;
        let dkv_dim = dkv * hd;
        let dq_v = dev.alloc_shared_init(&(0..16 * dq_dim).map(|_| next_f() * 0.5).collect::<Vec<_>>(), None).unwrap().full_view();
        let dck_v = dev.alloc_shared_init(&(0..220 * dkv_dim).map(|_| half::f16::from_f32(next_f() * 0.5).to_bits()).collect::<Vec<_>>(), None).unwrap().full_view();
        let dcv_v = dev.alloc_shared_init(&(0..220 * dkv_dim).map(|_| half::f16::from_f32(next_f() * 0.5).to_bits()).collect::<Vec<_>>(), None).unwrap().full_view();
        let dbk_v = dev.alloc_shared_init(&(0..16 * dkv_dim).map(|_| next_f() * 0.5).collect::<Vec<_>>(), None).unwrap().full_view();
        let dbv_v = dev.alloc_shared_init(&(0..16 * dkv_dim).map(|_| next_f() * 0.5).collect::<Vec<_>>(), None).unwrap().full_view();
        let dpart_v = dev.alloc_shared_zeroed(GlimmerOps::attn_partial_floats(16, dh, hd) * 4, None).unwrap().full_view();
        let dref_v = dev.alloc_shared_zeroed(16 * dq_dim * 4, None).unwrap().full_view();
        let dfl_v = dev.alloc_shared_zeroed(16 * dq_dim * 4, None).unwrap().full_view();

        for &(n_block, n_ctx, is_swa) in &[(8u32, 190u32, 0u32), (16, 190, 0), (16, 190, 1)] {
            let dp = DflBlockAttnParams {
                n_block,
                n_ctx,
                n_heads: dh as u32,
                n_kv_heads: dkv as u32,
                hd: hd as u32,
                kv_dim: dkv_dim as u32,
                sliding_window: 128,
                is_swa,
                n_splits: 2,
                scale,
                ctx_cap: 0,
                _pad1: 0,
            };
            std::env::set_var("LOOPY_GLIMMER_FLASH_ATTN", "0");
            let cmd = CommandBatch::begin(&dev, None, Some("dfl_ref")).unwrap();
            dfl_ops.block_attn(&cmd, &dq_v, &dck_v, &dcv_v, &dbk_v, &dbv_v, &dpart_v, &dref_v, dp).unwrap();
            cmd.commit_and_wait().unwrap();

            std::env::remove_var("LOOPY_GLIMMER_FLASH_ATTN");
            let cmd = CommandBatch::begin(&dev, None, Some("dfl_fl")).unwrap();
            dfl_ops.block_attn(&cmd, &dq_v, &dck_v, &dcv_v, &dbk_v, &dbv_v, &dpart_v, &dfl_v, dp).unwrap();
            cmd.commit_and_wait().unwrap();

            let r = dref_v.buffer.read_vec::<f32>(n_block as usize * dq_dim);
            let f = dfl_v.buffer.read_vec::<f32>(n_block as usize * dq_dim);
            let max_d = r.iter().zip(&f).fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
            assert!(
                max_d < 2e-3,
                "dfl_block_attn_flash mismatch dh={dh} dkv={dkv} n_block={n_block} swa={is_swa}: max_diff={max_d}"
            );
        }
    }

    // 3. DFlash-2 INT8 KV (`dfl_qk_norm_rope_neox_q8`, `dfl_block_attn_split_q8`,
    //    `dfl_block_attn_flash_q8`) parity vs FP16 reference including SWA ring wrap!
    {
        use loopy_metal::glimmer_dflash2::DflQkRopeParams;
        let (dh, dkv) = (32usize, 8usize);
        let dq_dim = dh * hd;
        let dkv_dim = dkv * hd;
        let n_ctx = 190usize;
        let ctx_cap = 160usize; // forces ring-buffer wrap for SWA!
        let n_block = 16usize;

        let inj_k_data: Vec<f32> = (0..n_ctx * dkv_dim).map(|_| next_f()).collect();
        let inj_v_data: Vec<f32> = (0..n_ctx * dkv_dim).map(|_| next_f()).collect();
        let q_norm_data: Vec<f32> = (0..hd).map(|i| 0.8 + 0.002 * i as f32).collect();
        let k_norm_data: Vec<f32> = (0..hd).map(|i| 0.9 + 0.002 * i as f32).collect();
        let rope_data: Vec<f32> = (0..hd / 2)
            .map(|i| (500_000.0f64).powf(-2.0 * (i as f64) / (hd as f64)) as f32)
            .collect();
        let dq_data: Vec<f32> = (0..n_block * dq_dim).map(|_| next_f() * 0.5).collect();
        let dbk_data: Vec<f32> = (0..n_block * dkv_dim).map(|_| next_f() * 0.5).collect();
        let dbv_data: Vec<f32> = (0..n_block * dkv_dim).map(|_| next_f() * 0.5).collect();

        let q_norm_v = dev.alloc_shared_init(&q_norm_data, None).unwrap().full_view();
        let k_norm_v = dev.alloc_shared_init(&k_norm_data, None).unwrap().full_view();
        let rope_v = dev.alloc_shared_init(&rope_data, None).unwrap().full_view();
        let dq_v = dev.alloc_shared_init(&dq_data, None).unwrap().full_view();
        let dbk_v = dev.alloc_shared_init(&dbk_data, None).unwrap().full_view();
        let dbv_v = dev.alloc_shared_init(&dbv_data, None).unwrap().full_view();
        let dpart_v = dev
            .alloc_shared_zeroed(GlimmerOps::attn_partial_floats(n_block, dh, hd) * 4, None)
            .unwrap()
            .full_view();

        let inj_k_f16 = dev.alloc_shared_init(&inj_k_data, None).unwrap().full_view();
        let inj_v_f16 = dev.alloc_shared_init(&inj_v_data, None).unwrap().full_view();
        let ctx_k_f16 = dev.alloc_private(ctx_cap * dkv_dim * 2, None).unwrap().full_view();
        let ctx_v_f16 = dev.alloc_private(ctx_cap * dkv_dim * 2, None).unwrap().full_view();
        let out_f16 = dev.alloc_shared_zeroed(n_block * dq_dim * 4, None).unwrap().full_view();

        let inj_k_q8 = dev.alloc_shared_init(&inj_k_data, None).unwrap().full_view();
        let inj_v_q8 = dev.alloc_shared_init(&inj_v_data, None).unwrap().full_view();
        let ctx_k_q8 = dev.alloc_private(ctx_cap * dkv_dim, None).unwrap().full_view();
        let ctx_v_q8 = dev.alloc_private(ctx_cap * dkv_dim, None).unwrap().full_view();
        let ctx_ks_q8 = dev.alloc_private(ctx_cap * dkv * 2, None).unwrap().full_view();
        let ctx_vs_q8 = dev.alloc_private(ctx_cap * dkv * 2, None).unwrap().full_view();
        let out_q8_split = dev.alloc_shared_zeroed(n_block * dq_dim * 4, None).unwrap().full_view();
        let out_q8_flash = dev.alloc_shared_zeroed(n_block * dq_dim * 4, None).unwrap().full_view();

        let qkp = DflQkRopeParams {
            n_tok: n_ctx as u32,
            n_heads: dh as u32,
            n_kv_heads: dkv as u32,
            hd: hd as u32,
            rope_dim: hd as u32,
            pos0: 0,
            kv_dim: dkv_dim as u32,
            inject_mode: 1,
            eps: 1e-5,
            ctx_cap: ctx_cap as u32,
            ..Default::default()
        };
        let dp = DflBlockAttnParams {
            n_block: n_block as u32,
            n_ctx: n_ctx as u32,
            n_heads: dh as u32,
            n_kv_heads: dkv as u32,
            hd: hd as u32,
            kv_dim: dkv_dim as u32,
            sliding_window: 128,
            is_swa: 1,
            n_splits: 2,
            scale,
            ctx_cap: ctx_cap as u32,
            _pad1: 0,
        };

        let cmd = CommandBatch::begin(&dev, None, Some("dfl_q8_ref")).unwrap();
        let mut off = 0usize;
        while off < n_ctx {
            let cnt = (n_ctx - off).min(64);
            let k_slice = inj_k_f16.slice(off * dkv_dim * 4, cnt * dkv_dim * 4);
            let v_slice = inj_v_f16.slice(off * dkv_dim * 4, cnt * dkv_dim * 4);
            let mut chunk_qkp = qkp;
            chunk_qkp.n_tok = cnt as u32;
            chunk_qkp.pos0 = off as u32;
            dfl_ops
                .qk_norm_rope_neox(&cmd, &k_slice, &k_slice, &v_slice, &q_norm_v, &k_norm_v, &rope_v, &ctx_k_f16, &ctx_v_f16, chunk_qkp)
                .unwrap();
            cmd.memory_barrier_buffers();
            off += cnt;
        }
        dfl_ops
            .block_attn(&cmd, &dq_v, &ctx_k_f16, &ctx_v_f16, &dbk_v, &dbv_v, &dpart_v, &out_f16, dp)
            .unwrap();
        cmd.commit_and_wait().unwrap();

        std::env::set_var("LOOPY_GLIMMER_FLASH_ATTN", "0");
        let cmd = CommandBatch::begin(&dev, None, Some("dfl_q8_split")).unwrap();
        let mut off = 0usize;
        while off < n_ctx {
            let cnt = (n_ctx - off).min(64);
            let k_slice = inj_k_q8.slice(off * dkv_dim * 4, cnt * dkv_dim * 4);
            let v_slice = inj_v_q8.slice(off * dkv_dim * 4, cnt * dkv_dim * 4);
            let mut chunk_qkp = qkp;
            chunk_qkp.n_tok = cnt as u32;
            chunk_qkp.pos0 = off as u32;
            dfl_ops
                .qk_norm_rope_neox_q8(&cmd, &k_slice, &k_slice, &v_slice, &q_norm_v, &k_norm_v, &rope_v, &ctx_k_q8, &ctx_v_q8, &ctx_ks_q8, &ctx_vs_q8, chunk_qkp)
                .unwrap();
            cmd.memory_barrier_buffers();
            off += cnt;
        }
        dfl_ops
            .block_attn_q8(&cmd, &dq_v, &ctx_k_q8, &ctx_v_q8, &ctx_ks_q8, &ctx_vs_q8, &dbk_v, &dbv_v, &dpart_v, &out_q8_split, dp)
            .unwrap();
        cmd.commit_and_wait().unwrap();

        std::env::remove_var("LOOPY_GLIMMER_FLASH_ATTN");
        let cmd = CommandBatch::begin(&dev, None, Some("dfl_q8_flash")).unwrap();
        dfl_ops
            .block_attn_q8(&cmd, &dq_v, &ctx_k_q8, &ctx_v_q8, &ctx_ks_q8, &ctx_vs_q8, &dbk_v, &dbv_v, &dpart_v, &out_q8_flash, dp)
            .unwrap();
        cmd.commit_and_wait().unwrap();

        let yf = out_f16.buffer.read_vec::<f32>(n_block * dq_dim);
        let ys = out_q8_split.buffer.read_vec::<f32>(n_block * dq_dim);
        let yfl = out_q8_flash.buffer.read_vec::<f32>(n_block * dq_dim);

        let split_vs_flash = ys.iter().zip(&yfl).fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(
            split_vs_flash < 2e-3,
            "dfl_block_attn_flash_q8 vs split_q8 mismatch: max_diff={split_vs_flash}"
        );

        let (mut dot, mut nf, mut nq, mut max_err) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
        for (&a, &b) in yf.iter().zip(&yfl) {
            dot += (a as f64) * (b as f64);
            nf += (a as f64) * (a as f64);
            nq += (b as f64) * (b as f64);
            max_err = max_err.max((a - b).abs());
        }
        let cos = dot / (nf.sqrt() * nq.sqrt());
        assert!(cos > 0.9995, "DFlash-2 INT8 KV cosine {cos:.6} too low (max_err={max_err})");
        assert!(max_err < 2e-2, "DFlash-2 INT8 KV max_err {max_err} too large");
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
fn kernel_profile_respects_the_allocated_window() {
    let gguf = target_gguf();
    for cap in [8, 15, 16] {
        let opts = opts(GlimmerActQuant::None, cap);
        let mut e = MetalGlimmerEngine::load(Device::system_default().unwrap(), gguf.clone(), opts, &[]).unwrap();
        let profile = e.autotune_small_batch_kernel().unwrap();
        assert!(profile.contains("T8("), "{profile}");
        assert_eq!(profile.contains("T16 "), cap >= 16, "{profile}");
        assert!(!profile.contains("T64 "), "{profile}");
        if !e.nax_status().is_ok_and(|(_, reg)| reg > 0) {
            assert!(!profile.contains(" used"), "{profile}");
        }
    }
}

#[test]
fn kernel_profile_reports_long_windows() {
    let mut e = MetalGlimmerEngine::load(Device::system_default().unwrap(), target_gguf(), opts(GlimmerActQuant::None, 64), &[]).unwrap();
    let on = e.autotune_small_batch_kernel().unwrap();
    assert!(on.contains(" | T16 m4 ") && on.contains(", T64 mmh "), "{on}");
    assert!(if e.nax_status().is_ok() { on.contains(" na ") } else { on.contains(", na off: ") }, "{on}");
    // The app reads the line into 256 bytes.
    assert!(on.len() < 256, "{} bytes: {on}", on.len());
}

/// Exercises fused NAX kernels (`gate_up_swiglu(..., out_is_nax_xh: true)` at T=16 & T=32,
/// `swiglu_nax` at T=48, `rms_norm_nax`, `post_norm_res_pre_norm_nax`) on both target and
/// 16-token DFlash-2 drafter against `GlimmerNax::Off`.
#[test]
fn fused_nax_target_and_drafter_match_non_nax_reference() {
    let tg = target_gguf();
    let dg = Arc::new(
        GgufFile::from_bytes(build_mini_dflash2_gguf(&MiniDFlash2Spec {
            block_size: 16,
            ..MiniDFlash2Spec::default()
        }))
        .unwrap(),
    );
    let vocab = MiniGlimmerSpec::default().vocab_size;
    let prompt = test_tokens(48, vocab, 123);
    let dev = Device::system_default().unwrap();

    let mut off = MetalGlimmerEngine::load_with_drafter(
        dev.clone(),
        tg.clone(),
        dg.clone(),
        GlimmerMetalOptions { nax: GlimmerNax::Off, ..opts(GlimmerActQuant::None, 64) },
    )
    .unwrap();
    let mut on = MetalGlimmerEngine::load_with_drafter(
        dev,
        tg,
        dg,
        GlimmerMetalOptions { nax: GlimmerNax::Auto, ..opts(GlimmerActQuant::None, 64) },
    )
    .unwrap();

    // Target windows hitting T=16 (`gate_up_swiglu`), T=32 (`gate_up_swiglu` M=32), and T=48 (`swiglu_nax`).
    for &n in &[16usize, 32, 48] {
        off.reset().unwrap();
        on.reset().unwrap();
        off.score_window(&prompt[..n]).unwrap();
        on.score_window(&prompt[..n]).unwrap();
        let l_off = off.last_logits(n - 1).unwrap();
        let l_on = on.last_logits(n - 1).unwrap();
        let max_diff = l_off
            .iter()
            .zip(&l_on)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 0.03, "T={n} fused NAX max logit diff {max_diff}");
    }

    // Drafter at nb=16 (exercises drafter `enc_norm` `rms_norm_nax`, `attn/ffn_norm` `rms_norm_nax`,
    // `gate_up_swiglu(..., out_is_nax_xh: true)`, and final `output_norm` `rms_norm_nax`).
    off.reset().unwrap();
    on.reset().unwrap();
    let a_off = off.prefill(&prompt[..20]).unwrap();
    let a_on = on.prefill(&prompt[..20]).unwrap();
    assert_eq!(a_off, a_on);
    let (c_off, u_off, s_off, k_off) = off.draft_lattice(a_off, 16).unwrap();
    let (c_on, u_on, s_on, k_on) = on.draft_lattice(a_on, 16).unwrap();
    assert_eq!(k_off, k_on);
    for s in 0..15 {
        assert_eq!(c_on[s * k_on], c_off[s * k_off], "drafter slot {s} top-1 mismatch");
        let ud = (u_on[s * k_on] - u_off[s * k_off]).abs();
        let sd = (s_on[s * k_on * k_on] - s_off[s * k_off * k_off]).abs();
        assert!(ud < 0.04 && sd < 0.04, "drafter slot {s}: u_diff={ud}, s_diff={sd}");
    }
}
