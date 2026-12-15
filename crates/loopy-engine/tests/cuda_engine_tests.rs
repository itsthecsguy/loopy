#![cfg(not(target_os = "macos"))]

use std::sync::Arc;

use loopy_core::{
    greedy_argmax, CpuGemma4Assistant, CpuGemma4Model, CpuKvCache, SamplingParams,
};
use loopy_cuda::CudaDevice;
use loopy_engine::{
    generate_with_callback, AssistantWeights, BatchEngineConfig, BatchGemma4Engine, EngineConfig,
    Gemma4Assistant, Gemma4Engine, GenerateConfig, LoadOptions, ModelWeights, SamplingMode,
    SpecMode, DEFAULT_MTP_DRAFT_CONF, DEFAULT_MTP_K_MAX,
};
use loopy_gguf::{
    build_mini_gemma4_assistant_gguf, build_mini_gemma4_moe_gguf, GgufFile,
    MiniGemma4AssistantSpec, MiniGemma4MoeSpec,
};

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn cpu_greedy_run(
    model: &CpuGemma4Model,
    prompt: &[u32],
    max_tokens: usize,
) -> (Vec<f32>, Vec<f32>, Vec<u32>) {
    let mut cpu_kv = CpuKvCache::new(model.config());
    let outs = model.forward_tokens(prompt, 0, &mut cpu_kv).unwrap();
    let last = outs.last().unwrap();
    let prompt_logits = last.logits.clone();
    let prompt_h_nextn = last.h_nextn.clone();

    let mut generated = Vec::with_capacity(max_tokens);
    let mut cur_tok = greedy_argmax(&last.logits);
    generated.push(cur_tok);
    let mut pos = prompt.len();

    while generated.len() < max_tokens {
        let out = model.forward_token(cur_tok, pos, &mut cpu_kv).unwrap();
        cur_tok = greedy_argmax(&out.logits);
        generated.push(cur_tok);
        pos += 1;
    }
    (prompt_logits, prompt_h_nextn, generated)
}

#[test]
fn test_cuda_synthetic_moe_cpu_ref_parity_and_all_spec_modes() {
    let dev = CudaDevice::system_default().expect("CUDA device required");
    let moe_spec = MiniGemma4MoeSpec::default();
    let moe_bytes = build_mini_gemma4_moe_gguf(&moe_spec);
    let asst_spec = MiniGemma4AssistantSpec::for_main(&moe_spec);
    let asst_bytes = build_mini_gemma4_assistant_gguf(&asst_spec);

    let tmp_dir = std::env::temp_dir().join("loopy_cuda_engine_test");
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let main_path = tmp_dir.join("mini_moe.gguf");
    let asst_path = tmp_dir.join("mini_asst.gguf");
    std::fs::write(&main_path, &moe_bytes).unwrap();
    std::fs::write(&asst_path, &asst_bytes).unwrap();

    let moe_gguf = Arc::new(GgufFile::open(&main_path).unwrap());
    let asst_gguf = Arc::new(GgufFile::open(&asst_path).unwrap());

    let cpu_model = CpuGemma4Model::from_gguf(Arc::clone(&moe_gguf)).unwrap();
    let cpu_asst = CpuGemma4Assistant::from_gguf(Arc::clone(&asst_gguf)).unwrap();

    let main_weights = ModelWeights::open(dev.clone(), &main_path).unwrap();
    assert!(main_weights.is_packed(), "expected Q4_0 weights to pack on GPU");
    assert!(!main_weights.is_zero_copy_mmap());
    assert!(main_weights.pinned_bytes() > 0);

    let asst_weights = AssistantWeights::open(dev.clone(), &asst_path).unwrap();

    let mut engine = Gemma4Engine::from_weights(
        main_weights,
        EngineConfig {
            profile: false,
            ..EngineConfig::default()
        },
    )
    .unwrap();
    let mut assistant = Gemma4Assistant::from_weights(
        asst_weights,
        engine.model_config(),
        Arc::clone(engine.pipeline_cache()),
        false,
    )
    .unwrap();

    // 20-token prompt exercises Tensor Core m16n8k16 prefill (n >= 16) and repeated Suffix n-grams.
    let prompt = vec![
        2u32, 105, 120, 121, 122, 123, 124, 125, 126, 120, 121, 122, 123, 124, 125, 126, 106,
        107, 105, 120,
    ];
    let gen_len = 24usize;
    let (cpu_logits, cpu_hn, cpu_tokens) = cpu_greedy_run(&cpu_model, &prompt, gen_len);

    // 1. Single-token decode step-by-step via forward_window
    engine.reset();
    for (pos, &tok) in prompt.iter().enumerate() {
        let mode = if pos + 1 == prompt.len() {
            SamplingMode::Logits
        } else {
            SamplingMode::Greedy
        };
        let out = engine.forward_window(&[tok], pos, mode).unwrap();
        if pos + 1 == prompt.len() {
            let gpu_logits = out.logits.as_ref().unwrap();
            let err = max_abs_diff(gpu_logits, &cpu_logits);
            assert!(err < 2e-2, "CUDA single-token logits max_abs_err={err}");
            assert_eq!(out.token_ids[0], cpu_tokens[0]);
        }
    }
    let gpu_hn = engine.read_h_nextn();
    assert!(max_abs_diff(&gpu_hn, &cpu_hn) < 2e-2);

    // 2. Assistant single-step parity vs CpuGemma4Assistant
    let mut cpu_kv_for_asst = CpuKvCache::new(cpu_model.config());
    let cpu_outs = cpu_model
        .forward_tokens(&prompt, 0, &mut cpu_kv_for_asst)
        .unwrap();
    let cpu_last = cpu_outs.last().unwrap();
    let cpu_emb = cpu_model.embedding_vector(cpu_tokens[0]).unwrap();
    let cpu_asst_out = cpu_asst
        .forward_step(
            &cpu_emb,
            prompt.len(),
            &cpu_last.h_nextn,
            &cpu_kv_for_asst,
            cpu_model.config().last_swa_layer().unwrap(),
            cpu_model.config().last_full_layer().unwrap(),
        )
        .unwrap();
    let h_view = engine.h_nextn_view();
    let gpu_asst_out = assistant
        .forward_step_logits(
            engine.weights(),
            engine.kv_cache(),
            &h_view,
            cpu_tokens[0],
            prompt.len(),
        )
        .unwrap();
    let asst_logits_err = max_abs_diff(&gpu_asst_out.logits, &cpu_asst_out.logits);
    let asst_hn_err = max_abs_diff(&gpu_asst_out.h_next, &cpu_asst_out.h_next);
    assert!(asst_logits_err < 2e-2, "CUDA assistant logits err={asst_logits_err}");
    assert!(asst_hn_err < 2e-2, "CUDA assistant h_next err={asst_hn_err}");
    assert_eq!(
        greedy_argmax(&gpu_asst_out.logits),
        greedy_argmax(&cpu_asst_out.logits)
    );

    // 3. Continue single-token generation for all gen_len tokens
    let mut single_toks = vec![cpu_tokens[0]];
    let mut cur_tok = cpu_tokens[0];
    let mut pos = prompt.len();
    while single_toks.len() < gen_len {
        let out = engine
            .forward_window(&[cur_tok], pos, SamplingMode::Greedy)
            .unwrap();
        cur_tok = out.token_ids[0];
        single_toks.push(cur_tok);
        pos += 1;
    }
    assert_eq!(
        single_toks, cpu_tokens,
        "CUDA single-token decode must match CPU FP32 reference"
    );

    // 4. CUDA Graph indirect decode via forward_chain_greedy
    if engine.supports_indirect_decode() {
        engine.reset();
        let pre = engine.prefill(&prompt, 20, SamplingMode::Greedy).unwrap();
        let chain = engine
            .forward_chain_greedy(pre.next_token_id, prompt.len(), gen_len - 1)
            .unwrap();
        let mut chain_toks = vec![pre.next_token_id];
        chain_toks.extend_from_slice(&chain.token_ids);
        assert_eq!(chain_toks, cpu_tokens, "forward_chain_greedy parity mismatch");
    }

    // 5. Full-prompt (n_tok=20 -> mma Tensor Core prefill) and chunked (chunk_size=9) prefill
    for chunk in [20usize, 9usize] {
        engine.reset();
        let pre = engine.prefill(&prompt, chunk, SamplingMode::Logits).unwrap();
        let pre_err = max_abs_diff(pre.logits.as_ref().unwrap(), &cpu_logits);
        assert!(pre_err < 2.5e-2, "chunk={chunk} prefill logits err={pre_err}");
        assert_eq!(pre.next_token_id, cpu_tokens[0]);
        assert!(max_abs_diff(&engine.read_h_nextn(), &cpu_hn) < 2e-2);
    }

    // Prefix cache reuse across calls sharing first 16 tokens
    engine.reset();
    let (_out1, lcp1) = engine
        .prefill_with_prefix_cache(&prompt, 20, SamplingMode::Greedy)
        .unwrap();
    assert_eq!(lcp1, 0);
    let mut prompt2 = prompt[..16].to_vec();
    prompt2.extend_from_slice(&[90, 91, 92, 93]);
    let (_out2, lcp2) = engine
        .prefill_with_prefix_cache(&prompt2, 20, SamplingMode::Greedy)
        .unwrap();
    assert_eq!(lcp2, 16);

    // 6. All SpecModes: Off, Suffix, Mtp, Auto
    let off_out = generate_with_callback(
        &mut engine,
        None,
        &prompt,
        GenerateConfig {
            max_tokens: gen_len,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Off,
            chunk_size: 20,
            ..Default::default()
        },
        |_| {},
    )
    .unwrap();
    assert_eq!(off_out.token_ids, cpu_tokens, "SpecMode::Off mismatch");

    // A stop on the first token must not issue even one decode pass.
    let stopped = loopy_engine::generate_with_control(
        &mut engine,
        None,
        &prompt,
        GenerateConfig { max_tokens: gen_len, spec_mode: SpecMode::Off, ..Default::default() },
        |_| false,
    )
    .unwrap();
    assert_eq!(stopped.stop_reason, loopy_engine::StopReason::Stop);
    assert_eq!(stopped.token_ids, &cpu_tokens[..1]);
    assert_eq!(stopped.spec_stats.verify_steps, 0);
    assert_eq!(engine.kv_len(), prompt.len());

    let suffix_out = generate_with_callback(
        &mut engine,
        None,
        &prompt,
        GenerateConfig {
            max_tokens: gen_len,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Suffix,
            chunk_size: 20,
            ..Default::default()
        },
        |_| {},
    )
    .unwrap();
    assert_eq!(suffix_out.token_ids, cpu_tokens, "SpecMode::Suffix mismatch");

    let mtp_out = generate_with_callback(
        &mut engine,
        Some(&mut assistant),
        &prompt,
        GenerateConfig {
            max_tokens: gen_len,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Mtp { draft_len: 3 },
            draft_conf: 0.0,
            chunk_size: 20,
            ..Default::default()
        },
        |_| {},
    )
    .unwrap();
    assert_eq!(mtp_out.token_ids, cpu_tokens, "SpecMode::Mtp mismatch");
    assert!(mtp_out.spec_stats.drafted > 0);
    assert!(mtp_out.spec_stats.mtp_steps > 0);

    let auto_out = generate_with_callback(
        &mut engine,
        Some(&mut assistant),
        &prompt,
        GenerateConfig {
            max_tokens: gen_len,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Auto,
            chunk_size: 20,
            ..Default::default()
        },
        |_| {},
    )
    .unwrap();
    assert_eq!(auto_out.token_ids, cpu_tokens, "SpecMode::Auto mismatch");

    // 7. Raw (--no-pack) weight loading + SpecMode::Off parity
    drop(engine);
    let raw_weights = ModelWeights::open_with_options(
        dev.clone(),
        &main_path,
        LoadOptions {
            no_pack: true,
            custom_pack_path: None,
        },
    )
    .unwrap();
    assert!(!raw_weights.is_packed());
    let mut raw_engine = Gemma4Engine::from_weights(
        raw_weights,
        EngineConfig {
            profile: false,
            ..EngineConfig::default()
        },
    )
    .unwrap();
    let raw_off = generate_with_callback(
        &mut raw_engine,
        None,
        &prompt,
        GenerateConfig {
            max_tokens: gen_len,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Off,
            chunk_size: 12,
            ..Default::default()
        },
        |_| {},
    )
    .unwrap();
    assert_eq!(raw_off.token_ids, cpu_tokens, "CUDA --no-pack Off mismatch");
    drop(raw_engine);

    // 8. BatchGemma4Engine with staggered prompt lengths (B=4 inside max_batch=6)
    let batch_weights = ModelWeights::open(dev, &main_path).unwrap();
    let mut batch_eng = BatchGemma4Engine::from_weights(
        batch_weights,
        BatchEngineConfig {
            max_batch: 6,
            initial_full_kv_capacity: 128,
            swa_slack: 32,
            max_prefill_chunk: 64,
            profile: false,
            ..Default::default()
        },
    )
    .unwrap();
    let batch_prompts: Vec<&[u32]> = vec![
        &prompt[..10],
        &prompt[..14],
        &prompt[..20],
        &prompt[..12],
    ];
    let batch_gen = 16usize;
    let expected_batch: Vec<Vec<u32>> = batch_prompts
        .iter()
        .map(|p| cpu_greedy_run(&cpu_model, p, batch_gen).2)
        .collect();
    let batch_res = batch_eng
        .generate_batch_greedy(&batch_prompts, batch_gen, None, &[], 64)
        .unwrap();
    assert_eq!(batch_res.streams.len(), batch_prompts.len());
    for (i, st) in batch_res.streams.iter().enumerate() {
        assert_eq!(
            st.generated, expected_batch[i],
            "BatchGemma4Engine stream {i} parity mismatch"
        );
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
#[ignore = "requires real Gemma 4 26B Q4_0 + MTP models on NVIDIA RTX 5090; run with --release -- --ignored --nocapture"]
fn test_real_gemma4_26b_cuda_5090_suite() {
    let home = std::env::var("HOME").unwrap();
    let q4_path =
        std::path::PathBuf::from(&home).join(".cache/loopy/models/gemma-4-26B_q4_0-it.gguf");
    let asst_path =
        std::path::PathBuf::from(&home).join(".cache/loopy/models/mtp-gemma-4-26B-A4B-it-Q8_0.gguf");
    assert!(q4_path.exists(), "missing model: {}", q4_path.display());
    assert!(asst_path.exists(), "missing assistant: {}", asst_path.display());

    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let baseline_path = root.join("bench/results/llama_baseline.json");
    let mut prompts: Vec<(String, Vec<u32>, Option<Vec<u32>>)> = Vec::new();
    if baseline_path.exists() {
        let baseline: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&baseline_path).unwrap()).unwrap();
        for name in ["short_qa", "code_refactor", "long_context", "story_gen"] {
            if let Some(entry) = baseline["reference_prompts"].get(name) {
                let pids: Vec<u32> = entry["prompt_token_ids"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as u32)
                    .collect();
                let exp: Option<Vec<u32>> = entry
                    .get("greedy_128_token_ids")
                    .and_then(|v| v.as_array())
                    .map(|arr| arr.iter().map(|v| v.as_u64().unwrap() as u32).collect());
                prompts.push((name.to_string(), pids, exp));
            }
        }
    }
    if prompts.is_empty() {
        prompts.push((
            "fallback_short".to_string(),
            vec![2, 105, 2364, 107, 108, 2, 105, 4368, 107],
            None,
        ));
    }

    let dev = CudaDevice::system_default().expect("CUDA device required");
    let t_load = std::time::Instant::now();
    let q4_w = ModelWeights::open(dev.clone(), &q4_path).unwrap();
    assert!(q4_w.is_packed(), "expected Q4_0 weights to pack on GPU");
    let mut asst_w = AssistantWeights::open(dev.clone(), &asst_path).unwrap();
    let repacked_asst = asst_w.repack_q8_to_q4_0(false).unwrap_or(false);
    println!(
        "[CUDA 5090] loaded in {:.1} ms, vram={:.2} GB, asst_repack_q4={repacked_asst}",
        t_load.elapsed().as_secs_f64() * 1000.0,
        q4_w.pinned_bytes() as f64 / 1e9,
    );

    let mut engine = Gemma4Engine::from_weights(
        q4_w,
        EngineConfig {
            profile: false,
            ..EngineConfig::default()
        },
    )
    .unwrap();
    let mut assistant = Gemma4Assistant::from_weights(
        asst_w,
        engine.model_config(),
        Arc::clone(engine.pipeline_cache()),
        false,
    )
    .unwrap();

    // 4-run bit-exact determinism on first prompt via forward_chain_greedy
    let p0 = &prompts[0].1;
    let mut chain_ref: Option<Vec<u32>> = None;
    for run in 0..4 {
        engine.reset();
        let pre = engine.prefill(p0, 512, SamplingMode::Greedy).unwrap();
        let out = engine
            .forward_chain_greedy(pre.next_token_id, p0.len(), 8)
            .unwrap();
        let mut got = vec![pre.next_token_id];
        got.extend_from_slice(&out.token_ids);
        if let Some(ref exp) = chain_ref {
            assert_eq!(&got, exp, "CUDA forward_chain_greedy drifted on run {run}");
        } else {
            if let Some(ref base) = prompts[0].2 {
                assert_eq!(got, base[..9], "first 9 tokens diverged from baseline");
            }
            chain_ref = Some(got);
        }
    }

    let mut off_outputs: Vec<Vec<u32>> = Vec::with_capacity(prompts.len());
    for (name, pids, exp_opt) in &prompts {
        let off = generate_with_callback(
            &mut engine,
            None,
            pids,
            GenerateConfig {
                max_tokens: 128,
                sampling: SamplingParams::greedy(),
                spec_mode: SpecMode::Off,
                ..Default::default()
            },
            |_| {},
        )
        .unwrap();
        off_outputs.push(off.token_ids.clone());

        let mtp = generate_with_callback(
            &mut engine,
            Some(&mut assistant),
            pids,
            GenerateConfig {
                max_tokens: 128,
                sampling: SamplingParams::greedy(),
                spec_mode: SpecMode::Mtp {
                    draft_len: DEFAULT_MTP_K_MAX,
                },
                draft_conf: DEFAULT_MTP_DRAFT_CONF,
                ..Default::default()
            },
            |_| {},
        )
        .unwrap();

        let suffix = generate_with_callback(
            &mut engine,
            None,
            pids,
            GenerateConfig {
                max_tokens: 128,
                sampling: SamplingParams::greedy(),
                spec_mode: SpecMode::Suffix,
                ..Default::default()
            },
            |_| {},
        )
        .unwrap();

        let auto = generate_with_callback(
            &mut engine,
            Some(&mut assistant),
            pids,
            GenerateConfig {
                max_tokens: 128,
                sampling: SamplingParams::greedy(),
                spec_mode: SpecMode::Auto,
                ..Default::default()
            },
            |_| {},
        )
        .unwrap();

        let base_match = exp_opt
            .as_ref()
            .map(|e| off.token_ids.iter().zip(e.iter()).filter(|(a, b)| a == b).count())
            .unwrap_or(128);
        println!(
            "[CUDA {name}] pp={:.1} tok/s (ttft={:.1}ms) | Off={:.2} tok/s (base={base_match}/128) | Suffix={:.2} | MTP={:.2} (accept={:.1}% mean={:.2}) | Auto={:.2}",
            off.prefill_tok_s,
            off.ttft_ms,
            off.decode_tok_s,
            suffix.decode_tok_s,
            mtp.decode_tok_s,
            mtp.spec_stats.accept_rate() * 100.0,
            mtp.spec_stats.mean_accept_len(),
            auto.decode_tok_s,
        );
        if name != "long_context" {
            assert_eq!(off.token_ids, mtp.token_ids, "{name} MTP != Off");
            assert_eq!(off.token_ids, suffix.token_ids, "{name} Suffix != Off");
            assert_eq!(off.token_ids, auto.token_ids, "{name} Auto != Off");
        }
    }

    drop(engine);

    // BatchGemma4Engine B=8 and B=16 parity and throughput
    let default_chunk = GenerateConfig::default().chunk_size;
    for bsz in [8usize, 16usize] {
        let q4_w_b = ModelWeights::open(dev.clone(), &q4_path).unwrap();
        let mut batch_eng = BatchGemma4Engine::from_weights(
            q4_w_b,
            BatchEngineConfig {
                max_batch: bsz,
                initial_full_kv_capacity: 2048,
                ..Default::default()
            },
        )
        .unwrap();
        let batch_prompts: Vec<&[u32]> =
            (0..bsz).map(|i| prompts[i % prompts.len()].1.as_slice()).collect();
        let res = batch_eng
            .generate_batch_greedy(&batch_prompts, 128, None, &[], default_chunk)
            .unwrap();
        for (i, st) in res.streams.iter().enumerate() {
            let pidx = i % prompts.len();
            if prompts[pidx].0 != "long_context" {
                assert_eq!(
                    st.generated, off_outputs[pidx],
                    "CUDA Batch{bsz} stream {i} diverged from single Off"
                );
            }
        }
        println!(
            "[CUDA Batch{bsz}] agg_decode={:.2} tok/s (decode_wall={:.1}ms, decode_gpu={:.1}ms)",
            res.agg_decode_tok_per_sec, res.decode_wall_ms, res.decode_gpu_ms
        );
    }
}
