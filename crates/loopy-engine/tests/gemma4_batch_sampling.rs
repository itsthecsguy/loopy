//! Exercise the serving path on both CUDA and Metal with real model kernels.
use std::sync::Arc;

use loopy_core::{greedy_argmax, CpuGemma4Model, CpuKvCache, Sampler, SamplingParams};
use loopy_engine::{BatchEngineConfig, BatchGemma4Engine, Device, ModelWeights, SamplingMode};
use loopy_gguf::{build_mini_gemma4_moe_gguf, GgufFile, MiniGemma4MoeSpec};

#[test]
fn gemma_sampled_and_greedy_steps_keep_sparse_slot_logits_and_state() {
    let spec = MiniGemma4MoeSpec::default();
    let gguf = Arc::new(GgufFile::from_bytes(build_mini_gemma4_moe_gguf(&spec)).unwrap());
    let cpu = CpuGemma4Model::from_gguf(gguf.clone()).unwrap();
    let weights = ModelWeights::from_gguf(Device::system_default().unwrap(), gguf).unwrap();
    let mut batch = BatchGemma4Engine::from_weights(
        weights,
        BatchEngineConfig {
            max_batch: 6,
            initial_full_kv_capacity: 64,
            max_prefill_chunk: 64,
            ..Default::default()
        },
    )
    .unwrap();
    let prompts: [&[u32]; 2] = [&[2, 13, 51, 91], &[2, 31, 5, 23, 45, 80]];
    let slots = [5, 1];
    let mut kv = slots.map(|_| CpuKvCache::new(cpu.config()));
    let mut next = [0; 2];
    for (i, &slot) in slots.iter().enumerate() {
        cpu.forward_tokens(prompts[i], 0, &mut kv[i]).unwrap();
        next[i] = batch
            .prefill_slot(slot, prompts[i], 64, SamplingMode::Greedy)
            .unwrap()
            .next_token_id;
    }
    let mut penalized = Sampler::new(SamplingParams {
        presence_penalty: 100.0,
        ..Default::default()
    });
    // Reuse each graph at the same batch size with different slot orders.
    for step in 0..8 {
        let order = if step % 4 < 2 { [0, 1] } else { [1, 0] };
        let active = order.map(|i| (slots[i], next[i]));
        let expected = [0, 1].map(|i| {
            let pos = prompts[i].len() + step;
            assert_eq!(batch.slot_len(slots[i]), pos);
            cpu.forward_token(next[i], pos, &mut kv[i]).unwrap().logits
        });
        let mut selected = Vec::new();
        let out = if step % 2 == 0 {
            batch
                .step_batch_with_sampler(&active, |slot, row| {
                    let i = order[selected.len()];
                    assert_eq!(slot, slots[i]);
                    assert_eq!(row.len(), spec.vocab_size);
                    for (col, (&got, &want)) in row.iter().zip(&expected[i]).enumerate() {
                        assert!(
                            (got - want).abs() < 2e-2,
                            "step {step} slot {slot} logit {col}: {got} vs {want}"
                        );
                    }
                    let best = greedy_argmax(row);
                    let token = if slot == 5 {
                        // Simulate a history containing the winner to force a non-greedy output.
                        let other = penalized.sample_with_history(row, &[best]);
                        assert_ne!(other, best);
                        other
                    } else {
                        best
                    };
                    selected.push((slot, token));
                    token
                })
                .unwrap()
        } else {
            selected.extend(order.map(|i| (slots[i], greedy_argmax(&expected[i]))));
            batch.step_batch(&active).unwrap()
        };
        assert_eq!(selected.len(), 2);
        assert_eq!(out.slot_tokens, selected);
        for (i, (_, token)) in order.into_iter().zip(out.slot_tokens) {
            next[i] = token;
        }
    }
}
