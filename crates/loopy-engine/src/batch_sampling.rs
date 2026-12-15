//! Sampling shared by the CUDA and Metal Gemma batch engines.

use crate::{BatchGemma4Engine, BatchStepOutput, EngineError, Result};

pub(crate) type BatchSampler<'a> = dyn FnMut(usize, &[f32]) -> u32 + 'a;

impl BatchGemma4Engine {
    /// Decode one token per active slot using the device's greedy LM head.
    pub fn step_batch(&mut self, active: &[(usize, u32)]) -> Result<BatchStepOutput> {
        self.step_batch_inner(active, None)
    }

    /// Decode in one batch and select a token from each slot's soft-capped logits.
    /// The callback receives the original slot ID, even for sparse or reordered slots.
    pub fn step_batch_with_sampler(
        &mut self,
        active: &[(usize, u32)],
        mut select: impl FnMut(usize, &[f32]) -> u32,
    ) -> Result<BatchStepOutput> {
        self.step_batch_inner(active, Some(&mut select))
    }
}

pub(crate) fn validate_slots(
    active: &[(usize, u32)],
    max_batch: usize,
    vocab: usize,
) -> Result<()> {
    let mut seen = 0u32;
    for &(slot, tok) in active {
        if slot >= max_batch || slot >= u32::BITS as usize {
            return Err(EngineError::InvalidArgument(format!(
                "slot {slot} out of range (max_batch={max_batch})"
            )));
        }
        let bit = 1u32 << slot;
        if seen & bit != 0 {
            return Err(EngineError::InvalidArgument(format!(
                "duplicate slot {slot} in step_batch"
            )));
        }
        seen |= bit;
        if tok as usize >= vocab {
            return Err(EngineError::InvalidArgument(format!(
                "token id {tok} out of vocab range ({vocab})"
            )));
        }
    }
    Ok(())
}

pub(crate) fn sample_rows(
    active: &[(usize, u32)],
    logits: &[f32],
    vocab: usize,
    select: &mut BatchSampler<'_>,
) -> Vec<u32> {
    debug_assert_eq!(logits.len(), active.len() * vocab);
    active
        .iter()
        .zip(logits.chunks_exact(vocab))
        .map(|(&(slot, _), row)| select(slot, row))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use loopy_core::{Sampler, SamplingParams};

    #[test]
    fn sample_sparse_slots_with_independent_history() {
        let active = [(5, 0), (1, 0)];
        let mut penalized = Sampler::new(SamplingParams {
            presence_penalty: 1.0,
            ..Default::default()
        });
        let mut history = vec![0];
        let mut greedy = Sampler::new(SamplingParams::greedy());
        for expected in [1, 0] {
            let ids = sample_rows(
                &active,
                &[3.0, 2.5, 3.0, 1.0],
                2,
                &mut |slot, row| match slot {
                    5 => penalized.sample_with_history(row, &history),
                    1 => greedy.sample(row),
                    _ => unreachable!(),
                },
            );
            assert_eq!(ids, [expected, 0]);
            history.push(ids[0]);
        }
        assert!(validate_slots(&active, 8, 2).is_ok());
        assert!(validate_slots(&[(1, 0), (1, 0)], 8, 2).is_err());
        assert!(validate_slots(&[(8, 0)], 8, 2).is_err());
        assert!(validate_slots(&[(0, 2)], 8, 2).is_err());
    }
}
