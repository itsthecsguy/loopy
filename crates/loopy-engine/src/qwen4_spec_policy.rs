//! Speculative-decoding branch selection, tree commit logic, bank rotation, and
//! conditional-graph burst planning for Qwen4-35B-A3B.

use std::f32::consts::LOG2_E;

/// Top-2 draft candidates and their softmax probabilities from `loopy_cuda_qwen4_draft_head_q8_0_top2`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DraftTop2 {
    pub tok0: u32,
    pub tok1: u32,
    pub p0: f32,
    pub p1: f32,
}

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
impl From<loopy_cuda::Qwen4DraftTop2> for DraftTop2 {
    #[inline]
    fn from(v: loopy_cuda::Qwen4DraftTop2) -> Self {
        Self {
            tok0: v.tok0,
            tok1: v.tok1,
            p0: v.p0,
            p1: v.p1,
        }
    }
}

/// Active drafting strategy for the next speculative step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecBranch {
    Off,
    LinearK1,
    LinearMulti { k: usize },
    TreeWidth2Depth1,
    Suffix { len: usize },
}

/// Thresholds controlling adaptive branch selection in `select_spec_branch`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveSpecConfig {
    pub min_p_k1: f32,
    pub min_p_tree2: f32,
    pub min_p_multi: f32,
    pub min_ema_multi: f32,
    pub min_ema_k1: f32,
    pub min_suffix_expected: f32,
    pub max_k: usize,
    pub enable_tree2: bool,
}

impl Default for AdaptiveSpecConfig {
    fn default() -> Self {
        Self {
            min_p_k1: 0.25,
            min_p_tree2: 0.55,
            min_p_multi: 0.75,
            min_ema_multi: 1.5,
            min_ema_k1: 0.35,
            min_suffix_expected: 1.5,
            max_k: 4,
            enable_tree2: true,
        }
    }
}

/// Selects the next speculation branch from top-2 draft probabilities, trailing acceptance EMA,
/// remaining token budget, and optional suffix proposal expected gain.
pub fn select_spec_branch(
    top2: DraftTop2,
    remaining: usize,
    mtp_accept_ema: f32,
    suffix_expected: Option<(usize, f32)>,
    cfg: &AdaptiveSpecConfig,
) -> SpecBranch {
    if remaining <= 1 {
        return SpecBranch::Off;
    }
    if let Some((sfx_len, sfx_exp)) = suffix_expected {
        if sfx_len >= 2 && sfx_exp >= cfg.min_suffix_expected {
            return SpecBranch::Suffix {
                len: sfx_len.min(remaining - 1),
            };
        }
    }
    if top2.p0 >= cfg.min_p_multi && remaining > 2 && mtp_accept_ema >= cfg.min_ema_multi {
        let k = cfg.max_k.min(remaining - 1).max(2);
        return SpecBranch::LinearMulti { k };
    }
    if cfg.enable_tree2
        && top2.tok1 != top2.tok0
        && top2.p0 < cfg.min_p_multi
        && (top2.p0 + top2.p1) >= cfg.min_p_tree2
    {
        return SpecBranch::TreeWidth2Depth1;
    }
    if top2.p0 >= cfg.min_p_k1 || mtp_accept_ema >= cfg.min_ema_k1 {
        return SpecBranch::LinearK1;
    }
    SpecBranch::Off
}

/// Outcome of verifying a width-2 depth-1 tree window `[root, d1, d2]` with verified targets
/// `[v0, v1, v2]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tree3CommitAction {
    /// Selected state bank: `0` = rollback to `mid`, `1` = keep branch A, `2` = commit branch B.
    pub branch: u32,
    pub n_keep: usize,
    pub accepted_tokens: usize,
    pub bonus_tok: u32,
}

/// Evaluates width-2 depth-1 tree verification for `[cur_tok, d1, d2]` against greedy verified
/// next-token predictions `[v0, v1, v2]`. Branch A (`d1`) takes priority if `d1 == d2 == v0`.
#[inline]
pub fn evaluate_tree3(d1: u32, d2: u32, v0: u32, v1: u32, v2: u32) -> Tree3CommitAction {
    if v0 == d1 {
        Tree3CommitAction {
            branch: 1,
            n_keep: 2,
            accepted_tokens: 1,
            bonus_tok: v1,
        }
    } else if d2 != d1 && v0 == d2 {
        Tree3CommitAction {
            branch: 2,
            n_keep: 2,
            accepted_tokens: 1,
            bonus_tok: v2,
        }
    } else {
        Tree3CommitAction {
            branch: 0,
            n_keep: 1,
            accepted_tokens: 0,
            bonus_tok: v0,
        }
    }
}

/// Three-bank rotation state for zero-copy width-2 depth-1 tree verification (`{0, 1, 2}`).
/// At each verify step: `active()` supplies `*_in` and receives `branch == 1` (`a`),
/// `mid_target()` receives `branch == 0` (`mid`), and `alt_target()` receives `branch == 2` (`b`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BankTriplet {
    pub active: usize,
    pub mid: usize,
    pub alt: usize,
}

impl Default for BankTriplet {
    fn default() -> Self {
        Self {
            active: 0,
            mid: 1,
            alt: 2,
        }
    }
}

impl BankTriplet {
    #[inline]
    pub fn apply(&mut self, branch: u32) {
        *self = match branch {
            0 => Self {
                active: self.mid,
                mid: self.alt,
                alt: self.active,
            },
            1 => *self,
            2 => Self {
                active: self.alt,
                mid: self.active,
                alt: self.mid,
            },
            other => panic!("invalid tree3 branch {other}"),
        };
    }
}

/// Maps `pos` to `(qsa_bucket, use_sparse)` matching `CudaQwen4Engine::qsa_bucket_for_pos`.
#[inline]
pub fn qsa_bucket_for_pos(pos: usize, kpool: usize, indexer_top_k: usize) -> (usize, bool) {
    let use_sparse = kpool > 0 && (pos + 1) / kpool > indexer_top_k / kpool;
    let bucket = if use_sparse {
        4
    } else if pos < 64 {
        0
    } else if pos < 256 {
        1
    } else if pos < 1024 {
        2
    } else {
        3
    };
    (bucket, use_sparse)
}

/// Plan for one zero-sync CUDA conditional `While` burst of K=1 speculative steps.
/// Clamps `max_steps` so every draft and verify inside the burst stays within the same QSA
/// bucket and dense/sparse regime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CondLoopBurstPlan {
    pub bucket: usize,
    pub use_sparse: bool,
    pub max_steps: usize,
    pub max_emit: usize,
}

impl CondLoopBurstPlan {
    pub fn plan(
        start_pos: usize,
        remaining: usize,
        kpool: usize,
        indexer_top_k: usize,
        requested_steps: usize,
    ) -> Option<Self> {
        if remaining < 2 || requested_steps == 0 || start_pos == 0 {
            return None;
        }
        let (bucket, use_sparse) = qsa_bucket_for_pos(start_pos, kpool, indexer_top_k);
        let mtp_pair = qsa_bucket_for_pos(start_pos.saturating_sub(1), kpool, indexer_top_k);
        if mtp_pair != (bucket, use_sparse) {
            return None;
        }

        let max_steps_by_pos = if use_sparse {
            usize::MAX
        } else {
            let mut next_change = usize::MAX;
            for cutoff in [64usize, 256, 1024] {
                if cutoff > start_pos {
                    next_change = next_change.min(cutoff);
                }
            }
            if let Some(blocks) = indexer_top_k.checked_div(kpool) {
                let sparse_start = (blocks + 1) * kpool - 1;
                if sparse_start > start_pos {
                    next_change = next_change.min(sparse_start);
                }
            }
            if next_change == usize::MAX {
                usize::MAX
            } else {
                (next_change - start_pos) / 2
            }
        };

        let max_steps = requested_steps
            .min(16)
            .min(remaining / 2)
            .min(max_steps_by_pos);
        if max_steps == 0 {
            return None;
        }
        let max_emit = remaining.min(64);
        let _ = LOG2_E;
        Some(Self {
            bucket,
            use_sparse,
            max_steps,
            max_emit,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_select_spec_branch_transitions() {
        let cfg = AdaptiveSpecConfig::default();

        // Low remaining -> Off.
        let hi = DraftTop2 {
            tok0: 10,
            tok1: 20,
            p0: 0.9,
            p1: 0.05,
        };
        assert_eq!(select_spec_branch(hi, 1, 2.0, None, &cfg), SpecBranch::Off);

        // Suffix expected beats threshold -> Suffix clamped to remaining - 1.
        assert_eq!(
            select_spec_branch(hi, 4, 2.0, Some((6, 2.1)), &cfg),
            SpecBranch::Suffix { len: 3 }
        );

        // High p0 + high EMA + sufficient remaining -> LinearMulti.
        assert_eq!(
            select_spec_branch(hi, 10, 1.8, None, &cfg),
            SpecBranch::LinearMulti { k: 4 }
        );

        // Split confidence between top-2 -> TreeWidth2Depth1.
        let split = DraftTop2 {
            tok0: 10,
            tok1: 20,
            p0: 0.42,
            p1: 0.36,
        };
        assert_eq!(
            select_spec_branch(split, 10, 0.9, None, &cfg),
            SpecBranch::TreeWidth2Depth1
        );

        // Moderate single confidence -> LinearK1.
        let moderate = DraftTop2 {
            tok0: 10,
            tok1: 20,
            p0: 0.30,
            p1: 0.10,
        };
        assert_eq!(
            select_spec_branch(moderate, 10, 0.2, None, &cfg),
            SpecBranch::LinearK1
        );

        // Low confidence & low EMA -> Off.
        let flat = DraftTop2 {
            tok0: 10,
            tok1: 20,
            p0: 0.05,
            p1: 0.04,
        };
        assert_eq!(
            select_spec_branch(flat, 10, 0.1, None, &cfg),
            SpecBranch::Off
        );
    }

    #[test]
    fn test_tree3_commit_and_bank_triplet_invariants() {
        // Branch A hit.
        assert_eq!(
            evaluate_tree3(100, 200, 100, 300, 400),
            Tree3CommitAction {
                branch: 1,
                n_keep: 2,
                accepted_tokens: 1,
                bonus_tok: 300,
            }
        );
        // Branch B hit.
        assert_eq!(
            evaluate_tree3(100, 200, 200, 300, 400),
            Tree3CommitAction {
                branch: 2,
                n_keep: 2,
                accepted_tokens: 1,
                bonus_tok: 400,
            }
        );
        // Duplicate d1 == d2 prefers branch A.
        assert_eq!(
            evaluate_tree3(100, 100, 100, 300, 400).branch,
            1
        );
        // Reject both.
        assert_eq!(
            evaluate_tree3(100, 200, 500, 300, 400),
            Tree3CommitAction {
                branch: 0,
                n_keep: 1,
                accepted_tokens: 0,
                bonus_tok: 500,
            }
        );

        // Exhaustive permutation invariant across all sequences of branches.
        let mut t = BankTriplet::default();
        for &br in &[0u32, 1, 2, 2, 0, 1, 0, 2, 0, 0, 1, 2] {
            let prev = t;
            t.apply(br);
            let mut sorted = [t.active, t.mid, t.alt];
            sorted.sort_unstable();
            assert_eq!(sorted, [0, 1, 2]);
            match br {
                0 => assert_eq!(t.active, prev.mid),
                1 => assert_eq!(t.active, prev.active),
                2 => assert_eq!(t.active, prev.alt),
                _ => unreachable!(),
            }
        }
    }

    #[test]
    fn test_cond_loop_burst_plan_clamps_bucket_and_sparse_boundaries() {
        // MiniQwen4 defaults: kpool=4, indexer_top_k=8 => sparse triggers at pos=11 ((11+1)/4 = 3 > 2).
        // Boundary pos=11 has start_pos=11 in sparse (4,true) and mtp_pos=10 in dense (0,false) => None.
        assert_eq!(CondLoopBurstPlan::plan(11, 64, 4, 8, 8), None);
        // Boundary pos=0 => None.
        assert_eq!(CondLoopBurstPlan::plan(0, 64, 4, 8, 8), None);

        // Dense window pos=4: sparse at pos=11 => (11-4)/2 = 3 steps max.
        let p = CondLoopBurstPlan::plan(4, 64, 4, 8, 8).unwrap();
        assert_eq!(p.bucket, 0);
        assert!(!p.use_sparse);
        assert_eq!(p.max_steps, 3);

        // Inside sparse regime pos=16: never changes bucket -> full requested_steps=8.
        let ps = CondLoopBurstPlan::plan(16, 64, 4, 8, 8).unwrap();
        assert_eq!(ps.bucket, 4);
        assert!(ps.use_sparse);
        assert_eq!(ps.max_steps, 8);

        // Real Qwen4-like boundary (kpool=4, indexer_top_k=2048 => sparse at pos=2051).
        // At start_pos=60 (< 64), (64-60)/2 = 2 steps.
        let pb = CondLoopBurstPlan::plan(60, 100, 4, 2048, 8).unwrap();
        assert_eq!(pb.bucket, 0);
        assert_eq!(pb.max_steps, 2);
        // Crossing pos=64 where mtp_pos=63 (bucket 0) and pos=64 (bucket 1) => None.
        assert_eq!(CondLoopBurstPlan::plan(64, 100, 4, 2048, 8), None);
        // Past sparse pos=2052 => full burst up to clamp 16.
        let ps2 = CondLoopBurstPlan::plan(2052, 100, 4, 2048, 24).unwrap();
        assert_eq!(ps2.bucket, 4);
        assert_eq!(ps2.max_steps, 16);
        assert_eq!(ps2.max_emit, 64);
    }

    #[test]
    fn test_imrope_inv_freq_table_zero_ulp() {
        // Matches kQwen4ImropeInvFreq1e7[32] in crates/loopy-cuda/kernels/qwen4_ops.cu exactly.
        const KERNEL_BITS: [u32; 32] = [
            f32::to_bits(1.0f32),
            0x3f1ab32b, 0x3ebaf81a, 0x3e61f836,
            0x3e088d77, 0x3da50957, 0x3d47763f, 0x3cf11176,
            0x3c91ad39, 0x3c301052, 0x3bd4ca14, 0x3b80967d,
            0x3b1b690d, 0x3abbd3ec, 0x3a6301e2, 0x3a092e02,
            0x39a5cb5f, 0x394860c1, 0x38f22ce3, 0x3892587f,
            0x3830df51, 0x37d5c442, 0x37812dac, 0x371c1fc4,
            0x36bcb0c1, 0x36640cc6, 0x3609cf4b, 0x35a68e4c,
            0x35494c56, 0x34f3499c, 0x3493048e, 0x3431af44,
        ];
        // Parse the hex literals stored in qwen4_ops.cu to verify 0-ULP match against powf.
        let src = include_str!("../../loopy-cuda/kernels/qwen4_ops.cu");
        let start = src
            .find("kQwen4ImropeInvFreq1e7[32]")
            .expect("kQwen4ImropeInvFreq1e7 present");
        let block = &src[start..start + 1200];
        let mut parsed = Vec::new();
        for tok in block.split([' ', '\n', '\r', '\t', ',', '{', '}', ';']) {
            if let Some(hex) = tok.strip_prefix("0x").and_then(|s| s.strip_suffix('f')) {
                if let Some((mant_s, exp_s)) = hex.split_once('p') {
                    let (int_s, frac_s) = mant_s.split_once('.').unwrap();
                    let int_v = u64::from_str_radix(int_s, 16).unwrap();
                    let frac_v = u64::from_str_radix(frac_s, 16).unwrap();
                    let frac_bits = (frac_s.len() * 4) as i32;
                    let mant = (int_v as f64) + (frac_v as f64) * 2f64.powi(-frac_bits);
                    let exp: i32 = exp_s.parse().unwrap();
                    let val = (mant * 2f64.powi(exp)) as f32;
                    parsed.push(val.to_bits());
                }
            }
        }
        assert_eq!(parsed.len(), 32);
        for j in 0..32usize {
            let ref_f64 = (1.0f64 / 10_000_000.0f64.powf((2 * j) as f64 / 64.0f64)) as f32;
            let ref_f32 = 1.0f32 / 10_000_000.0f32.powf((2 * j) as f32 / 64.0f32);
            assert_eq!(parsed[j], ref_f64.to_bits(), "j={j} f64-rounded ULP mismatch");
            assert_eq!(parsed[j], KERNEL_BITS[j], "j={j} KERNEL_BITS mismatch");
            assert!(
                parsed[j].abs_diff(ref_f32.to_bits()) <= 1,
                "j={j} drifted >1 ULP from f32::powf"
            );
        }
    }

    #[test]
    fn test_fp16_1024_bias_q4k_nibble_unpack_exact() {
        // Simulates qwen4_px_nib8: bias fp16 = 0x6400 (1024.0), subnormal 1024 + q*2^-0?
        // Actually in IEEE 754 binary16, exp=25 (0x6400) has ULP = 1.0 (2^(25-15-10) = 1.0)!
        // So setting low byte = q and subtracting 1024.0 in FP16 yields exact integer q for 0..=15.
        for q in 0u16..16u16 {
            let biased_bits: u16 = 0x6400u16 | q;
            // Exact FP16 decode for exp=25, bias=15: 2^(25-15) * (1 + q/1024) = 1024 + q.
            let exp = ((biased_bits >> 10) & 0x1F) as i32 - 15;
            let mant = (biased_bits & 0x3FF) as f32 / 1024.0f32;
            let fp16_val = (1.0f32 + mant) * 2f32.powi(exp);
            let unpacked = fp16_val - 1024.0f32;
            assert_eq!(unpacked.to_bits(), (q as f32).to_bits(), "q={q} ULP mismatch");
        }
    }

    #[derive(Clone, Copy)]
    struct HostTop2 {
        v0: f32,
        v1: f32,
        sum: f32,
        i0: u32,
        i1: u32,
    }

    impl HostTop2 {
        fn empty() -> Self {
            Self {
                v0: f32::NEG_INFINITY,
                v1: f32::NEG_INFINITY,
                sum: 0.0,
                i0: u32::MAX,
                i1: u32::MAX,
            }
        }
        fn better(a: f32, ia: u32, b: f32, ib: u32) -> bool {
            a > b || (a == b && ia < ib)
        }
        fn insert(&mut self, dot: f32, id: u32) {
            if dot.is_nan() {
                return;
            }
            if Self::better(dot, id, self.v0, self.i0) {
                self.sum = if self.v0 == f32::NEG_INFINITY {
                    1.0
                } else {
                    self.sum * (self.v0 - dot).exp() + 1.0
                };
                self.v1 = self.v0;
                self.i1 = self.i0;
                self.v0 = dot;
                self.i0 = id;
            } else {
                self.sum += (dot - self.v0).exp();
                if id != self.i0 && Self::better(dot, id, self.v1, self.i1) {
                    self.v1 = dot;
                    self.i1 = id;
                }
            }
        }
        fn merge(&mut self, b: Self) {
            if b.i0 == u32::MAX {
                return;
            }
            if self.i0 == u32::MAX {
                *self = b;
                return;
            }
            let s = if b.v0 > self.v0 {
                self.sum * (self.v0 - b.v0).exp() + b.sum
            } else {
                self.sum + b.sum * (b.v0 - self.v0).exp()
            };
            let cs = [(self.v0, self.i0), (self.v1, self.i1), (b.v0, b.i0), (b.v1, b.i1)];
            let (mut b0v, mut b0i) = (f32::NEG_INFINITY, u32::MAX);
            let (mut b1v, mut b1i) = (f32::NEG_INFINITY, u32::MAX);
            for &(v, i) in &cs {
                if i != u32::MAX && Self::better(v, i, b0v, b0i) {
                    b0v = v;
                    b0i = i;
                }
            }
            for &(v, i) in &cs {
                if i != u32::MAX && i != b0i && Self::better(v, i, b1v, b1i) {
                    b1v = v;
                    b1i = i;
                }
            }
            self.v0 = b0v;
            self.i0 = b0i;
            self.v1 = b1v;
            self.i1 = b1i;
            self.sum = s;
        }
    }

    #[test]
    fn test_top2_merge_associative_and_tie_break() {
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) as u32
        };
        let mut logits = Vec::with_capacity(500);
        for i in 0..500usize {
            if i == 17 || i == 42 || i == 99 {
                logits.push(12.5f32); // exact 3-way tie for top-1/top-2
            } else if i == 250 || i == 400 {
                logits.push(f32::NAN);
            } else {
                logits.push(((rnd() % 2000) as f32) * 0.005 - 5.0);
            }
        }

        // Partition into uneven shards, merge in forward and reverse trees.
        let mut shards = Vec::new();
        for chunk in logits.chunks(37).enumerate() {
            let mut st = HostTop2::empty();
            for (off, &v) in chunk.1.iter().enumerate() {
                st.insert(v, (chunk.0 * 37 + off) as u32);
            }
            shards.push(st);
        }
        let mut fwd = HostTop2::empty();
        for &sh in &shards {
            fwd.merge(sh);
        }
        let mut rev = HostTop2::empty();
        for &sh in shards.iter().rev() {
            rev.merge(sh);
        }

        // Tie-break must select lowest indices (17 and 42).
        assert_eq!(fwd.i0, 17);
        assert_eq!(fwd.i1, 42);
        assert_eq!(rev.i0, 17);
        assert_eq!(rev.i1, 42);

        // Exact softmax probability check.
        let max_v = 12.5f32;
        let denom: f32 = logits
            .iter()
            .filter(|v| !v.is_nan())
            .map(|&v| (v - max_v).exp())
            .sum();
        let p0_ref = 1.0f32 / denom;
        let p1_ref = (logits[42] - max_v).exp() / denom;
        assert!((1.0 / fwd.sum - p0_ref).abs() < 1e-6);
        assert!(((fwd.v1 - fwd.v0).exp() / fwd.sum - p1_ref).abs() < 1e-6);
        assert!((1.0 / rev.sum - p0_ref).abs() < 1e-6);
    }

    #[test]
    fn test_tree3_gdn_recurrence_matches_linear_branches() {
        // Simulates exact qwen4_gdn_k128_step on CPU in FP32 to prove zero-ULP equivalence
        // between tree3 branching and two separate linear passes [t0, t1] and [t0, t2].
        const D: usize = 128;
        fn linear_step(s: &mut [f32; D], k: &[f32; D], q: &[f32; D], decay: f32, beta: f32, vj: f32) -> f32 {
            for x in s.iter_mut() {
                *x *= decay;
            }
            let kv_dot: f32 = s.iter().zip(k.iter()).map(|(&a, &b)| a * b).sum();
            let delta = (vj - kv_dot) * beta;
            for (x, &ki) in s.iter_mut().zip(k.iter()) {
                *x = ki.mul_add(delta, *x);
            }
            let q_dot: f32 = s.iter().zip(q.iter()).map(|(&a, &b)| a * b).sum();
            q_dot / (D as f32).sqrt()
        }

        let mut seed = 0xCAFE_BABE_1234_5678u64;
        let mut rf = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) as f32) / ((1u32 << 24) as f32) - 0.5
        };

        let mut s_init = [0.0f32; D];
        for v in s_init.iter_mut() {
            *v = rf();
        }
        let mut ks = [[0.0f32; D]; 3];
        let mut qs = [[0.0f32; D]; 3];
        for t in 0..3 {
            for i in 0..D {
                ks[t][i] = rf() * 0.25;
                qs[t][i] = rf() * 0.25;
            }
        }
        let decays = [0.92f32, 0.87f32, 0.95f32];
        let betas = [0.35f32, 0.45f32, 0.25f32];
        let vs = [0.4f32, -0.3f32, 0.7f32];

        // Tree3 pass: root -> mid, clone mid -> a (step 1) & b (step 2).
        let mut s_mid = s_init;
        let o0_tree = linear_step(&mut s_mid, &ks[0], &qs[0], decays[0], betas[0], vs[0]);
        let mut s_a = s_mid;
        let o1_tree = linear_step(&mut s_a, &ks[1], &qs[1], decays[1], betas[1], vs[1]);
        let mut s_b = s_mid;
        let o2_tree = linear_step(&mut s_b, &ks[2], &qs[2], decays[2], betas[2], vs[2]);

        // Linear branch A = [t0, t1]
        let mut s_lin_a = s_init;
        let o0_lin_a = linear_step(&mut s_lin_a, &ks[0], &qs[0], decays[0], betas[0], vs[0]);
        let o1_lin_a = linear_step(&mut s_lin_a, &ks[1], &qs[1], decays[1], betas[1], vs[1]);

        // Linear branch B = [t0, t2]
        let mut s_lin_b = s_init;
        let o0_lin_b = linear_step(&mut s_lin_b, &ks[0], &qs[0], decays[0], betas[0], vs[0]);
        let o2_lin_b = linear_step(&mut s_lin_b, &ks[2], &qs[2], decays[2], betas[2], vs[2]);

        assert_eq!(o0_tree.to_bits(), o0_lin_a.to_bits());
        assert_eq!(o0_tree.to_bits(), o0_lin_b.to_bits());
        assert_eq!(o1_tree.to_bits(), o1_lin_a.to_bits());
        assert_eq!(o2_tree.to_bits(), o2_lin_b.to_bits());
        for i in 0..D {
            assert_eq!(s_a[i].to_bits(), s_lin_a[i].to_bits());
            assert_eq!(s_b[i].to_bits(), s_lin_b[i].to_bits());
        }
    }
}
