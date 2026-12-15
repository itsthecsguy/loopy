use serde::{Deserialize, Serialize};

fn default_rep_penalty() -> f32 {
    1.0
}

#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
    #[serde(default)]
    pub presence_penalty: f32,
    #[serde(default)]
    pub frequency_penalty: f32,
    #[serde(default = "default_rep_penalty")]
    pub repetition_penalty: f32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 0x5EED_1009,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
        }
    }
}

impl SamplingParams {
    pub fn greedy() -> Self {
        Self::default()
    }

    pub fn has_penalties(&self) -> bool {
        self.presence_penalty != 0.0
            || self.frequency_penalty != 0.0
            || (self.repetition_penalty > 0.0 && (self.repetition_penalty - 1.0).abs() > 1e-6)
    }

    pub fn is_greedy(&self) -> bool {
        (self.temperature <= 0.0 || self.top_k == 1) && !self.has_penalties()
    }
}

#[inline]
pub fn greedy_argmax(logits: &[f32]) -> u32 {
    let mut best_id = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_id = idx;
        }
    }
    best_id as u32
}

pub struct Sampler {
    params: SamplingParams,
    rng_state: u64,
    scratch: Vec<(u32, f32)>,
    // Allocated lazily, only for requests that use penalties.
    counts: Vec<u32>,
}

impl Sampler {
    pub fn new(params: SamplingParams) -> Self {
        Self {
            params,
            rng_state: params.seed.max(1),
            scratch: Vec::new(),
            counts: Vec::new(),
        }
    }

    pub fn params(&self) -> &SamplingParams {
        &self.params
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        self.rng_state = self.rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as f32) / ((1u32 << 24) as f32)
    }

    #[inline]
    fn adjusted_logit(&self, raw_logit: f32, count: u32) -> f32 {
        if count == 0 {
            return raw_logit;
        }
        let mut l = raw_logit;
        let rp = self.params.repetition_penalty;
        if rp > 0.0 && (rp - 1.0).abs() > 1e-6 {
            l = if l > 0.0 { l / rp } else { l * rp };
        }
        l - self.params.presence_penalty - self.params.frequency_penalty * (count as f32)
    }

    /// Samples from `self.scratch` containing `(token_id, scaled_logit)` pairs.
    fn sample_from_scratch(&mut self) -> u32 {
        let k = self.params.top_k;
        if k > 0 && k < self.scratch.len() {
            self.scratch
                .select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
            self.scratch.truncate(k);
        }

        // Sort descending for numerical stability and top_p / min_p.
        self.scratch.sort_by(|a, b| b.1.total_cmp(&a.1));

        let max_l = self.scratch[0].1;
        let mut sum = 0.0f32;
        for (_, v) in &mut self.scratch {
            let p = (*v - max_l).exp();
            *v = p;
            sum += p;
        }
        if sum <= 0.0 {
            return self.scratch[0].0;
        }
        let inv_sum = 1.0 / sum;
        for (_, v) in &mut self.scratch {
            *v *= inv_sum;
        }

        // Min-P filtering relative to top probability.
        if self.params.min_p > 0.0 && self.params.min_p < 1.0 {
            let cutoff = self.params.min_p * self.scratch[0].1;
            let keep = self
                .scratch
                .iter()
                .position(|&(_, p)| p < cutoff)
                .unwrap_or(self.scratch.len())
                .max(1);
            self.scratch.truncate(keep);
        }

        // Top-P (nucleus) filtering.
        if self.params.top_p > 0.0 && self.params.top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut keep = self.scratch.len();
            for (idx, &(_, p)) in self.scratch.iter().enumerate() {
                cum += p;
                if cum >= self.params.top_p {
                    keep = idx + 1;
                    break;
                }
            }
            self.scratch.truncate(keep.max(1));
        }

        let norm_sum: f32 = self.scratch.iter().map(|&(_, p)| p).sum();
        let target = self.next_f32() * norm_sum;
        let mut acc = 0.0f32;
        for &(tok, p) in &self.scratch {
            acc += p;
            if acc >= target {
                return tok;
            }
        }
        self.scratch[0].0
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if logits.is_empty() {
            return 0;
        }
        if self.params.temperature <= 0.0 || self.params.top_k == 1 {
            return greedy_argmax(logits);
        }

        let inv_temp = 1.0f32 / self.params.temperature;
        self.scratch.clear();
        self.scratch.reserve(logits.len());
        for (i, &l) in logits.iter().enumerate() {
            self.scratch.push((i as u32, l * inv_temp));
        }
        self.sample_from_scratch()
    }

    /// Samples a token while applying presence, frequency, and repetition penalties over `history`.
    pub fn sample_with_history(&mut self, logits: &[f32], history: &[u32]) -> u32 {
        if logits.is_empty() {
            return 0;
        }
        if !self.params.has_penalties() || history.is_empty() {
            return self.sample(logits);
        }

        // Every logit is visited below. A dense reusable array avoids a hash
        // lookup per vocabulary entry and a new allocation on every draw.
        self.counts.clear();
        self.counts.resize(logits.len(), 0);
        for &tok in history {
            if let Some(count) = self.counts.get_mut(tok as usize) {
                *count += 1;
            }
        }

        if self.params.temperature <= 0.0 || self.params.top_k == 1 {
            let mut best_id = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (idx, &raw_l) in logits.iter().enumerate() {
                let count = self.counts[idx];
                let l = self.adjusted_logit(raw_l, count);
                if l > best_val {
                    best_val = l;
                    best_id = idx;
                }
            }
            return best_id as u32;
        }

        let inv_temp = 1.0f32 / self.params.temperature;
        self.scratch.clear();
        self.scratch.reserve(logits.len());
        for (idx, &raw_l) in logits.iter().enumerate() {
            let count = self.counts[idx];
            let l = self.adjusted_logit(raw_l, count);
            self.scratch.push((idx as u32, l * inv_temp));
        }
        self.sample_from_scratch()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn penalty_counts_follow_the_current_history_and_vocabulary() {
        let mut sampler = Sampler::new(SamplingParams {
            presence_penalty: 1.0,
            ..Default::default()
        });
        let logits = [3.0, 2.5, 2.0];
        assert_eq!(sampler.sample_with_history(&logits, &[0]), 1);
        assert_eq!(sampler.sample_with_history(&logits[..2], &[u32::MAX]), 0);
        assert_eq!(sampler.sample_with_history(&logits, &[0, 1, 2]), 0);
        assert_eq!(sampler.sample_with_history(&logits, &[]), 0);
    }

    #[test]
    fn sample_with_history_applies_presence_frequency_and_repetition_penalties() {
        let logits = [1.0f32, 3.0, 2.5, 2.0];

        let mut pp = Sampler::new(SamplingParams {
            temperature: 0.0,
            presence_penalty: 1.0,
            ..SamplingParams::default()
        });
        assert!(pp.params().has_penalties());
        assert!(!pp.params().is_greedy());
        assert_eq!(pp.sample_with_history(&logits, &[1]), 2);

        let mut fp = Sampler::new(SamplingParams {
            temperature: 0.0,
            frequency_penalty: 0.8,
            ..SamplingParams::default()
        });
        // Token 1 drops to 3.0 - 1.6 = 1.4, token 2 stays at 2.5.
        assert_eq!(fp.sample_with_history(&logits, &[1, 1]), 2);

        let mut rp = Sampler::new(SamplingParams {
            temperature: 0.0,
            repetition_penalty: 2.0,
            ..SamplingParams::default()
        });
        // Positive logit divides by repetition_penalty: 3.0 / 2.0 = 1.5 < 2.5.
        assert_eq!(rp.sample_with_history(&logits, &[1]), 2);
    }
}
