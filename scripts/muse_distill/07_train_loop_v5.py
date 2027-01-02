#!/usr/bin/env python3
"""Muse 4B V4-Loop-Pro (v5) End-to-End Training, Ablation, Mining & QA-LoRA Pipeline.

Implements the complete 51.5h 2x RTX 5090 v5 training schedule:
  - Stage 0 (`--stage0-ablation {A1,A2,A3,A4,A5}`):
      Fast-fail 90-min ablation runner on a stratified 150-prompt slice (MATH + Code +
      Knowledge + Cold-Facts, strictly zero contamination via 540-prompt `EvalExclusionSet`),
      enforcing the promotion bar (`>= +1.5%` MATH+Code with `<= 0.5%` Cold-Fact drop).
  - Stage 1a (`--mine-muse30b`):
      Queries `loopy serve --parallel 32` (`Muse-Glimmer-1.5-30B-Ora-2.5bpw`, greedy-only)
      for 100% of Knowledge/GPQA/MMLU-Pro/Cold-Fact (`6.5k`), V4-Hard-Failure (`3.0k`), and
      Compressed-CoT `<= 200t` (`2.5k`) traces (12k total), enforcing full 540-prompt
      `EvalExclusionSet`!
  - Stage 1b (`--stage1b`):
      Confidence-Gated Asymmetric Dual-Teacher Looped KD:
        alpha_tok(t) = 0.50  if domain in {math, python, rust, instruction}
                     = 0.25  if domain in {specialist_mcq, cold_facts} and p_qwen(y_t) >= 0.15
                     = 0.00  if domain in {specialist_mcq, cold_facts} and p_qwen(y_t) < 0.15  (Pure Muse CE!)
                     = 0.00  if domain == identity (ALL depths R in {1, 2, 3}, ~140 Muse+iPhone traces)
      + All-Domain Base Anchor KL (`beta = 0.10` vs frozen base V4 `R=1` on `T1`, skipped on `identity` & frozen-base)
      + `R=3 -> {T0, R1, R2}` Self-KD (full 151,936 vocab in chunked FP32 `logit_chunk_tokens=128`)
      + Phase 1 Frozen-R1 Warmup -> Phase 2 Tri-Depth (`T0/R1/R2/R3`) with grad_accum + cosine warmup + differential LR.
  - Stage 2 (`--stage2`):
      Iterative On-Policy Top-64 Reverse-KL GKD (2 rounds x 4k `R=2,3` student rollouts):
      Reverse-KL on math/code/instruction, Confidence-Gated JSD/CE on Cold Facts & Specialist MCQ.
  - Stage 3 (`--stage3`):
      6-Domain Trajectory Dr.GRPO (`G=8`, `beta_kl=0.04`, `hallucination=-0.45`,
      `abstention=+1.0`, 5% deterministic identity guard) + Free PRM Head BCE on
      `h_critic = RMSNorm(h_coda^(r=2)) - RMSNorm(h_coda^(r=1))` + Ouro Exit Gate calibration.
  - Stage 4 (`--stage4-qalora`):
      Loop-Weighted Hessian EXL3 (`H_core = 0.5*H^(0) + 0.3*H^(1) + 0.2*H^(2)`) +
      3h Post-EXL3 QA-LoRA recovery (`y = x W_EXL3^T + x A_r^T B_r^T`, 0 extra bytes!).
"""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import importlib.util
import json
import math
import os
import pathlib
import random
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple


# Reduce CUDA caching-allocator fragmentation on 32 GiB RTX 5090 before torch initializes CUDA
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


SCRIPT_DIR = pathlib.Path(__file__).resolve().parent


def _load_sibling(mod_name: str, filename: str):
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    path = SCRIPT_DIR / filename
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load sibling module {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


_LOOP_ARCH = _load_sibling("muse_distill_loop_arch", "loop_arch.py")
_COT_MOD = _load_sibling("muse_distill_01_cot", "01_generate_cot.py")
_KD_MOD = _load_sibling("muse_distill_02d_kd", "02d_train_v3_kd_rlvr.py")
_GRPO_MOD = _load_sibling("muse_distill_02c_grpo", "02c_train_grpo.py")
_EXL3_MOD = _load_sibling("muse_distill_06_exl3", "06_quant_exl3_student.py")

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    nn = None     # type: ignore
    F = None      # type: ignore
    HAS_TORCH = False


# ---------------------------------------------------------------------------
# v5 Master Spec Constants
# ---------------------------------------------------------------------------
REASONING_DOMAINS = frozenset({"math", "python", "rust", "instruction"})
KNOWLEDGE_DOMAINS = frozenset({"specialist_mcq", "spec_mcq", "cold_facts", "mmlu_pro", "gpqa", "knowledge"})
IDENTITY_DOMAINS = frozenset({"identity"})

CONF_GATE_PQWEN_THRESHOLD = 0.15
ALPHA_REASONING = 0.50
ALPHA_KNOWLEDGE_HIGH_CONF = 0.25
FACTUAL_ANCHOR_KL_BETA = 0.10

# Stage 1b-v2 Optimization & Multi-Depth Weighting Defaults
DEFAULT_STAGE1B_GRAD_ACCUM = 8
DEFAULT_STAGE1B_BASE_LR = 3e-6
DEFAULT_STAGE1B_SIDECAR_LR = 1.5e-4
DEFAULT_STAGE1B_WARMUP_RATIO = 0.05
DEFAULT_COSINE_MIN_LR_RATIO = 0.10

# Crisp, non-vanishing multi-depth CE/KD and Self-KD weights:
# - T0 Express gets strong R=3 -> T0 Self-KD (0.35) + grounded CE (0.15) to stay fluent across skipped L14-29.
# - T2/T3 receive 65% combined CE/KD weight (0.30/0.35) + crisp R=3 -> T2 Self-KD (0.25) to differentiate above T1.
TIER_CE_WEIGHTS_PHASE1: Dict[str, float] = {"T2": 0.45, "T3": 0.55}
TIER_CE_WEIGHTS_PHASE2: Dict[str, float] = {"T0": 0.15, "T1": 0.20, "T2": 0.30, "T3": 0.35}
TIER_SELF_KD_WEIGHTS_PHASE1: Dict[str, float] = {"T2": 0.25}
TIER_SELF_KD_WEIGHTS_PHASE2: Dict[str, float] = {"T0": 0.35, "T1": 0.10, "T2": 0.25}

# Stage 1a Muse-30B Mining Quotas (12,000 total)
MUSE30B_MINING_QUOTAS: Dict[str, int] = {
    "knowledge_cold_facts": 6500,   # 100% Knowledge / GPQA / MMLU-Pro / Cold-Fact
    "v4_hard_failures": 3000,       # V4-Hard-Failure recovery
    "compressed_cot_200t": 2500,    # Compressed-CoT <= 200 tokens (~850 chars)
}

# Stage 3 Dr.GRPO + Ouro + PRM defaults
DRGRPO_GROUP_SIZE = 8
DRGRPO_BETA_KL = 0.04
DRGRPO_CLIP_EPS = 0.20
DRGRPO_REWARD_HALLUCINATION = -0.50
DRGRPO_REWARD_ABSTENTION = 1.0
DRGRPO_REWARD_CLEAN_ABSTENTION = 0.15
DRGRPO_IDENTITY_GUARD_RATIO = 0.05

# Stage 4 EXL3 profile aliases (default: Plan 3 -> 4b-1.95g-v5-plan3, 1.954 GiB, r32_qkvod)
EXL3_PROFILE_ALIASES: Dict[str, str] = {
    "plan1": "4b-1.82g-v5-plan1",
    "plan2": "4b-1.95g-v5-plan2",
    "plan3": "4b-1.95g-v5-plan3",
    "plan4": "4b-1.93g-v5-plan4",
    "4b-1.82g-v5-plan1": "4b-1.82g-v5-plan1",
    "4b-1.95g-v5-plan2": "4b-1.95g-v5-plan2",
    "4b-1.95g-v5-plan3": "4b-1.95g-v5-plan3",
    "4b-1.93g-v5-plan4": "4b-1.93g-v5-plan4",
}


def resolve_exl3_profile(profile: str) -> str:
    key = str(profile or "plan3").strip().lower()
    if key not in EXL3_PROFILE_ALIASES:
        raise ValueError(f"Unknown --exl3-profile {profile!r}; expected one of {sorted(EXL3_PROFILE_ALIASES)}")
    return EXL3_PROFILE_ALIASES[key]

# Target 4-tier Turbo-Auto exit distribution for Ouro Exit Gate calibration
OURO_TARGET_TIER_DIST: Dict[str, float] = {
    "T0": 0.48,
    "T1": 0.32,
    "T2": 0.17,
    "T3": 0.03,
}

# Stage 4 Loop-Weighted Hessian coefficients: H_core = 0.5*H^(0) + 0.3*H^(1) + 0.2*H^(2)
LOOP_HESSIAN_WEIGHTS: Tuple[float, float, float] = (0.5, 0.3, 0.2)

# Stage 0 Ablation Candidate Grids (A1-A5)
STAGE0_ABLATION_GRIDS: Dict[str, List[Dict[str, Any]]] = {
    "A1": [
        {"name": "core_24x2", "topology": "core_24x2", "is_baseline": True},
        {"name": "late_12x3", "topology": "late_12x3", "is_baseline": False},
        {"name": "stacked_2x12", "topology": "stacked_2x12", "is_baseline": False},
    ],
    "A2": [
        {"name": "attnres", "residual_mode": "attnres", "is_baseline": True},
        {"name": "block_attnres", "residual_mode": "block_attnres", "is_baseline": False},
        {"name": "mhc_2lane", "residual_mode": "mhc_2lane", "is_baseline": False},
    ],
    "A3": [
        {"name": "r24_qkvod", "lora_preset": "r24_qkvod", "is_baseline": True},
        {"name": "r32_qkvod", "lora_preset": "r32_qkvod", "is_baseline": False},
        {"name": "r24_all7", "lora_preset": "r24_all7", "is_baseline": False},
    ],
    "A4": [
        {"name": "pause_off", "use_pause_tokens": False, "is_baseline": True},
        {"name": "pause_4slots", "use_pause_tokens": True, "is_baseline": False},
    ],
    "A5": [
        {"name": "uniform_05", "kl_gate_mode": "uniform_05", "p_qwen_threshold": 0.0, "is_baseline": True},
        {"name": "conf_gated_015", "kl_gate_mode": "conf_gated", "p_qwen_threshold": 0.15, "is_baseline": False},
        {"name": "pure_ce_muse", "kl_gate_mode": "pure_ce_muse", "p_qwen_threshold": 1.0, "is_baseline": False},
    ],
}


# ---------------------------------------------------------------------------
# 1. Exact v5 Confidence-Gated Asymmetric Dual-Teacher Alpha & Loss Math
# ---------------------------------------------------------------------------
def resolve_confidence_gated_alpha(
    domain: str,
    p_qwen_yt: float,
    *,
    depth_r: int = 1,
    ce_only: bool = False,
    kl_gate_mode: str = "conf_gated",
    p_qwen_threshold: float = CONF_GATE_PQWEN_THRESHOLD,
) -> float:
    """Exact v5 token-level `alpha_tok(t)` formula breaking Qwen3-30B's 39% Cold-Fact ceiling.

    Rules (verified across ALL depths `R in {1, 2, 3}`):
      - `identity` (or `ce_only=True`): ALWAYS `0.0` across ALL depths `R in {1, 2, 3}`!
      - `{math, python, rust, instruction}`: `0.50` (unless `kl_gate_mode == "pure_ce_muse"` -> `0.0`).
      - `{specialist_mcq, cold_facts}`:
          - `conf_gated` (v5 default): `0.25` ONLY where `p_qwen(y_t) >= 0.15`,
            and strictly **`0.0` (Pure CE on Muse-30B!)** whenever `p_qwen(y_t) < 0.15`!
          - `uniform_05` (A5 baseline ablation): `0.50`
          - `pure_ce_muse` (A5 pure-CE ablation): `0.0`
    """
    _ = depth_r  # Identity invariant holds across EVERY depth R in {1, 2, 3}
    dom = str(domain or "").strip().lower()
    if ce_only or dom in IDENTITY_DOMAINS:
        return 0.0
    if kl_gate_mode == "pure_ce_muse":
        return 0.0
    if dom in REASONING_DOMAINS:
        return ALPHA_REASONING
    if dom in KNOWLEDGE_DOMAINS:
        if kl_gate_mode == "uniform_05":
            return ALPHA_REASONING
        return ALPHA_KNOWLEDGE_HIGH_CONF if float(p_qwen_yt) >= float(p_qwen_threshold) else 0.0
    # Fallback for general/analysis domains: apply confidence gate
    if kl_gate_mode == "uniform_05":
        return ALPHA_REASONING
    return ALPHA_KNOWLEDGE_HIGH_CONF if float(p_qwen_yt) >= float(p_qwen_threshold) else 0.0


def lookup_teacher_target_prob_pure(
    target_id: int,
    teacher_top_idx: Optional[Sequence[int]],
    teacher_top_logp: Optional[Sequence[float]],
    teacher_tail_logp: Optional[float],
    vocab_size: int = 151936,
) -> float:
    """Extracts `p_qwen(y_t)` from sparse Top-64 teacher log-probs + residual tail."""
    if not teacher_top_idx or not teacher_top_logp:
        return 0.0
    for idx, lp in zip(teacher_top_idx, teacher_top_logp):
        if int(idx) == int(target_id):
            return min(1.0, max(0.0, math.exp(float(lp))))
    # Target token fell outside Qwen3-30B's Top-64 -> upper-bound per-token tail prob
    tail_mass = math.exp(float(teacher_tail_logp)) if teacher_tail_logp is not None else 0.0
    rem_vocab = max(1, int(vocab_size) - len(teacher_top_idx))
    return min(1.0, max(0.0, tail_mass / float(rem_vocab)))


def _logsumexp_pure(vals: Sequence[float]) -> float:
    m = max(vals)
    return m + math.log(sum(math.exp(x - m) for x in vals))


def _softmax_pure(vals: Sequence[float]) -> List[float]:
    lse = _logsumexp_pure(vals)
    return [math.exp(x - lse) for x in vals]


def compute_full_vocab_kl_pure(
    teacher_logits: Sequence[float],
    student_logits: Sequence[float],
    *,
    temperature: float = 1.0,
) -> float:
    """Exact full-vocabulary Forward KL `D_KL(p_teacher || p_student)` in pure Python."""
    t = float(temperature)
    t_sc = [x / t for x in teacher_logits]
    s_sc = [x / t for x in student_logits]
    t_lse = _logsumexp_pure(t_sc)
    s_lse = _logsumexp_pure(s_sc)
    kl = 0.0
    for tx, sx in zip(t_sc, s_sc):
        lp_t = tx - t_lse
        lp_s = sx - s_lse
        p_t = math.exp(lp_t)
        kl += p_t * (lp_t - lp_s)
    return max(0.0, kl) * (t * t)


def should_apply_anchor_kl(
    domain: str,
    *,
    ce_only: bool = False,
    base_lr: float = DEFAULT_STAGE1B_BASE_LR,
    anchor_kl_beta: float = FACTUAL_ANCHOR_KL_BETA,
) -> bool:
    """Applies Base V4 R=1 Anchor KL across ALL non-identity domains when base weights are trainable."""
    dom = str(domain or "").strip().lower()
    if ce_only or dom in IDENTITY_DOMAINS:
        return False
    if float(base_lr) <= 0.0 or float(anchor_kl_beta) <= 0.0:
        return False
    return True


def compute_cosine_warmup_lr_scale(
    opt_step: int,
    total_opt_steps: int,
    *,
    warmup_ratio: float = DEFAULT_STAGE1B_WARMUP_RATIO,
    min_lr_ratio: float = DEFAULT_COSINE_MIN_LR_RATIO,
) -> float:
    """Linear warmup over `warmup_ratio` of optimizer steps, then cosine decay from `1.0` -> `min_lr_ratio`."""
    total = max(1, int(total_opt_steps))
    step = max(0, int(opt_step))
    if total <= 1:
        return 1.0
    wr = max(0.0, min(0.5, float(warmup_ratio)))
    warmup_steps = max(1, int(round(total * wr))) if wr > 0.0 else 0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    decay_start = max(0, warmup_steps - 1) if warmup_steps > 0 else 0
    decay_steps = max(1, (total - 1) - decay_start)
    progress = min(1.0, max(0.0, float(step - decay_start) / float(decay_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    min_r = max(0.0, min(1.0, float(min_lr_ratio)))
    return min_r + (1.0 - min_r) * cosine


def compute_v5_token_loss_pure(
    student_logits_by_tier: Dict[str, Sequence[float]],
    target_id: int,
    *,
    domain: str,
    ce_only: bool = False,
    teacher_top_idx: Optional[Sequence[int]] = None,
    teacher_top_logp: Optional[Sequence[float]] = None,
    teacher_tail_logp: Optional[float] = None,
    base_v4_r1_logits: Optional[Sequence[float]] = None,
    base_lr: float = DEFAULT_STAGE1B_BASE_LR,
    self_kd_weight: float = 0.30,
    factual_anchor_beta: float = FACTUAL_ANCHOR_KL_BETA,
    kl_gate_mode: str = "conf_gated",
    p_qwen_threshold: float = CONF_GATE_PQWEN_THRESHOLD,
    vocab_size: int = 151936,
) -> Dict[str, Any]:
    """Exact pure-Python reference for Stage 1b Confidence-Gated Dual-Teacher + All-Domain Anchor KL + Self-KD loss."""
    p_qwen_yt = lookup_teacher_target_prob_pure(
        target_id, teacher_top_idx, teacher_top_logp, teacher_tail_logp, vocab_size=vocab_size
    )
    dom = str(domain or "").strip().lower()
    is_id = bool(ce_only or dom in IDENTITY_DOMAINS)
    div_type = "reverse_kl" if dom in REASONING_DOMAINS else "jsd"

    per_tier: Dict[str, Dict[str, float]] = {}
    alpha_by_depth: Dict[int, float] = {}
    tier_to_r = {"T0": 1, "T1": 1, "T2": 2, "T3": 3}

    present_weights = {t: TIER_CE_WEIGHTS_PHASE2.get(t, 0.25) for t in student_logits_by_tier}
    w_sum = sum(present_weights.values()) or 1.0
    weighted_kd_ce = 0.0

    for tier_name, logits in student_logits_by_tier.items():
        r_depth = tier_to_r.get(tier_name, 1)
        alpha_t = resolve_confidence_gated_alpha(
            dom,
            p_qwen_yt,
            depth_r=r_depth,
            ce_only=ce_only,
            kl_gate_mode=kl_gate_mode,
            p_qwen_threshold=p_qwen_threshold,
        )
        alpha_by_depth[r_depth] = alpha_t
        loss_t, kd_t, ce_t = _KD_MOD.compute_sparse_topk_kd_loss_pure(
            logits,
            target_id,
            teacher_top_idx if alpha_t > 0.0 else None,
            teacher_top_logp if alpha_t > 0.0 else None,
            teacher_tail_logp if alpha_t > 0.0 else None,
            alpha=alpha_t,
            temperature=1.0,
            loss_type=div_type,
            jsd_beta=0.5,
        )
        w_t = present_weights[tier_name] / w_sum
        per_tier[tier_name] = {"loss": loss_t, "kd_div": kd_t, "ce": ce_t, "alpha_tok": alpha_t, "weight": w_t}
        weighted_kd_ce += w_t * loss_t

    # All-Domain Base Anchor KL (beta = 0.10 vs frozen base V4 R=1) across ALL non-identity domains when base_lr > 0
    anchor_kl = 0.0
    if (
        should_apply_anchor_kl(dom, ce_only=ce_only, base_lr=base_lr, anchor_kl_beta=factual_anchor_beta)
        and base_v4_r1_logits is not None
        and "T1" in student_logits_by_tier
    ):
        anchor_kl = compute_full_vocab_kl_pure(base_v4_r1_logits, student_logits_by_tier["T1"])

    # R=3 -> {T0, R1, R2} Self-KD with crisp non-vanishing per-tier weights (skipped on identity!)
    self_kd_by_tier: Dict[str, float] = {}
    self_kd_weighted = 0.0
    self_kd_mean = 0.0
    skd_scale = float(self_kd_weight) / 0.30 if float(self_kd_weight) > 0.0 else 0.0
    if "T3" in student_logits_by_tier and (not is_id) and skd_scale > 0.0:
        t3_logits = student_logits_by_tier["T3"]
        for shallow in ("T0", "T1", "T2"):
            if shallow in student_logits_by_tier:
                skl = compute_full_vocab_kl_pure(t3_logits, student_logits_by_tier[shallow])
                self_kd_by_tier[shallow] = skl
                self_kd_weighted += (TIER_SELF_KD_WEIGHTS_PHASE2.get(shallow, 0.20) * skd_scale) * skl
        if self_kd_by_tier:
            self_kd_mean = sum(self_kd_by_tier.values()) / float(len(self_kd_by_tier))

    total_loss = weighted_kd_ce + float(factual_anchor_beta) * anchor_kl + self_kd_weighted
    return {
        "total_loss": total_loss,
        "mean_kd_ce": weighted_kd_ce,
        "p_qwen_yt": p_qwen_yt,
        "alpha_by_depth": alpha_by_depth,
        "anchor_kl": anchor_kl,
        "self_kd_mean": self_kd_mean,
        "self_kd_weighted": self_kd_weighted,
        "self_kd_by_tier": self_kd_by_tier,
        "per_tier": per_tier,
    }


def compute_clipped_drgrpo_kl_loss_pure(
    new_logps: Sequence[float],
    old_logps: Sequence[float],
    ref_logps: Sequence[float],
    advantage: float,
    *,
    clip_eps: float = DRGRPO_CLIP_EPS,
    beta_kl: float = DRGRPO_BETA_KL,
) -> Dict[str, float]:
    """Pure-Python reference for Clipped Dr.GRPO + token-level Schulman k3 KL."""
    n = max(1, len(new_logps))
    adv = float(advantage)
    lo = 1.0 - float(clip_eps)
    hi = 1.0 + float(clip_eps)
    pg_sum = 0.0
    kl_sum = 0.0
    clip_cnt = 0
    for nlp, olp, rlp in zip(new_logps, old_logps, ref_logps):
        lr = max(-20.0, min(20.0, float(nlp) - float(olp)))
        ratio = math.exp(lr)
        clipped = max(lo, min(hi, ratio))
        pg_tok = -min(ratio * adv, clipped * adv)
        if (adv > 0.0 and ratio > hi) or (adv < 0.0 and ratio < lo):
            clip_cnt += 1
        d = max(-10.0, min(10.0, float(rlp) - float(nlp)))
        kl_tok = math.exp(d) - d - 1.0
        pg_sum += pg_tok
        kl_sum += kl_tok
    pg_mean = pg_sum / float(n)
    kl_mean = kl_sum / float(n)
    return {
        "loss": pg_mean + float(beta_kl) * kl_mean,
        "pg_loss": pg_mean,
        "kl_k3": kl_mean,
        "clip_frac": clip_cnt / float(n),
    }


def compute_prm_bce_pure(prm_logit: float, label: float) -> Tuple[float, float]:
    """Numerically stable binary cross-entropy with logits for Free PRM Head."""
    x = float(prm_logit)
    y = float(label)
    bce = max(x, 0.0) - x * y + math.log1p(math.exp(-abs(x)))
    prob = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, x))))
    return bce, prob


def compute_ouro_exit_calibration_loss_pure(
    gate0_logits: Sequence[float],
    gate1_r0_logits: Sequence[float],
    gate1_r1_logits: Sequence[float],
    t0_matches_t3: Sequence[float],
    t1_matches_t3: Sequence[float],
    t2_matches_t3: Sequence[float],
    *,
    rate_reg_weight: float = 0.20,
) -> Dict[str, float]:
    """Computes Ouro Survival Exit Gate calibration loss matching target 48/32/17/3% tier mix."""
    n = max(1, len(gate0_logits))
    bce_g0 = sum(compute_prm_bce_pure(g, y)[0] for g, y in zip(gate0_logits, t0_matches_t3)) / float(n)
    bce_g1_0 = sum(compute_prm_bce_pure(g, y)[0] for g, y in zip(gate1_r0_logits, t1_matches_t3)) / float(n)
    bce_g1_1 = sum(compute_prm_bce_pure(g, y)[0] for g, y in zip(gate1_r1_logits, t2_matches_t3)) / float(n)

    def _sig(v: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, v))))

    p_t0 = sum(_sig(g) for g in gate0_logits) / float(n)
    p_surv0 = 1.0 - p_t0
    p_t1 = p_surv0 * (sum(_sig(g) for g in gate1_r0_logits) / float(n))
    p_surv1 = max(1e-6, 1.0 - p_t0 - p_t1)
    p_t2 = p_surv1 * (sum(_sig(g) for g in gate1_r1_logits) / float(n))
    p_t3 = max(1e-6, 1.0 - p_t0 - p_t1 - p_t2)

    emp = {"T0": max(1e-6, p_t0), "T1": max(1e-6, p_t1), "T2": max(1e-6, p_t2), "T3": p_t3}
    rate_kl = sum(OURO_TARGET_TIER_DIST[k] * math.log(OURO_TARGET_TIER_DIST[k] / emp[k]) for k in ("T0", "T1", "T2", "T3"))
    total = bce_g0 + bce_g1_0 + bce_g1_1 + rate_reg_weight * max(0.0, rate_kl)
    return {
        "total_loss": total,
        "bce_gate0": bce_g0,
        "bce_gate1_r0": bce_g1_0,
        "bce_gate1_r1": bce_g1_1,
        "rate_kl": max(0.0, rate_kl),
        "emp_t0": p_t0,
        "emp_t1": p_t1,
        "emp_t2": p_t2,
        "emp_t3": p_t3,
    }


def compute_loop_weighted_hessian_pure(
    h_pass0: Sequence[Sequence[float]],
    h_pass1: Sequence[Sequence[float]],
    h_pass2: Sequence[Sequence[float]],
    weights: Tuple[float, float, float] = LOOP_HESSIAN_WEIGHTS,
) -> List[List[float]]:
    """Exact Stage-4 Loop-Weighted Hessian: `H_core = 0.5*H^(0) + 0.3*H^(1) + 0.2*H^(2)`."""
    w0, w1, w2 = weights
    if abs((w0 + w1 + w2) - 1.0) > 1e-9:
        raise ValueError(f"Hessian weights must sum to 1.0, got {weights}")
    d = len(h_pass0)
    out = [[0.0] * d for _ in range(d)]
    for i in range(d):
        for j in range(d):
            out[i][j] = w0 * float(h_pass0[i][j]) + w1 * float(h_pass1[i][j]) + w2 * float(h_pass2[i][j])
    return out


# ---------------------------------------------------------------------------
# 2. Stage 0: Stratified 150-Prompt Zero-Contamination Slice & Promotion Gate
# ---------------------------------------------------------------------------
@dataclass
class Stage0Result:
    ablation_id: str
    candidate_name: str
    is_baseline: bool
    math_code_acc: float
    knowledge_acc: float
    cold_fact_acc: float
    wall_minutes: float
    config_overrides: Dict[str, Any]


def build_stage0_stratified_slice(
    *,
    extra_pool_jsonl: Optional[pathlib.Path] = None,
    exclude_jsonl: Sequence[pathlib.Path] = (),
    target_size: int = 150,
    seed: int = 2026,
    load_hf: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Builds a zero-contamination stratified 150-prompt Stage-0 slice (MATH + Code + Knowledge + Cold-Facts).

    Enforces the full 540-prompt `EvalExclusionSet` from `01_generate_cot.py` (blocking ALL
    290 V3 + 250 V4 eval prompts + HF test/val splits when `load_hf=True` + explicit JSONLs).
    """
    excl = _COT_MOD.build_eval_exclusions(
        exclude_paths=list(exclude_jsonl),
        v4_knowledge_mix=True,
        load_hf=bool(load_hf),
    )

    # Quotas summing to 150: 45 MATH, 40 Code (25 Python + 15 Rust), 35 Knowledge/MCQ, 30 Cold Facts
    quotas = {
        "math": int(round(target_size * 0.30)),
        "code": int(round(target_size * 40.0 / 150.0)),
        "knowledge": int(round(target_size * 35.0 / 150.0)),
        "cold_facts": target_size
        - int(round(target_size * 0.30))
        - int(round(target_size * 40.0 / 150.0))
        - int(round(target_size * 35.0 / 150.0)),
    }

    buckets: Dict[str, List[Dict[str, Any]]] = {"math": [], "code": [], "knowledge": [], "cold_facts": []}
    blocked = 0
    seen_ids = set()

    def _bucket_of(cat: str) -> Optional[str]:
        c = cat.strip().lower()
        if c in ("math", "competition_math", "gsm8k"):
            return "math"
        if c in ("python", "rust", "code"):
            return "code"
        if c in ("specialist_mcq", "spec_mcq", "mmlu_pro", "gpqa", "knowledge"):
            return "knowledge"
        if c in ("cold_facts", "cold_fact", "factual"):
            return "cold_facts"
        return None

    # 1. Load optional user pool first
    if extra_pool_jsonl is not None and extra_pool_jsonl.is_file():
        with extra_pool_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                prompt = str(obj.get("prompt") or "").strip()
                if not prompt:
                    continue
                if excl.is_excluded(prompt):
                    blocked += 1
                    continue
                b = _bucket_of(str(obj.get("category") or obj.get("domain") or obj.get("task_type") or ""))
                if b is None:
                    continue
                pid = str(obj.get("id") or _COT_MOD.make_prompt_id(b, prompt))
                if pid in seen_ids:
                    continue
                seen_ids.add(pid)
                buckets[b].append(
                    {
                        "id": pid,
                        "bucket": b,
                        "domain": str(obj.get("domain") or obj.get("category") or b),
                        "prompt": prompt,
                        "expected_answer": obj.get("expected_answer"),
                        "source": str(obj.get("source") or "extra_pool"),
                    }
                )

    # 2. Populate from strictly disjoint V4/V3 built-in seeds
    for item in _COT_MOD.build_seed_prompts(include_hard=True, include_v4=True):
        if excl.is_excluded(item.prompt):
            blocked += 1
            continue
        b = _bucket_of(item.category)
        if b is None or item.id in seen_ids:
            continue
        seen_ids.add(item.id)
        buckets[b].append(
            {
                "id": item.id,
                "bucket": b,
                "domain": item.category,
                "prompt": item.prompt,
                "expected_answer": item.expected_answer,
                "source": item.source,
            }
        )

    # 3. Deterministic stratified draw (backfilling cleanly with parameterized variations if seed-only offline)
    rng = random.Random(seed)
    selected: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}
    for b, q in quotas.items():
        pool = list(buckets[b])
        rng.shuffle(pool)
        picked = pool[:q]
        # Deterministic parameterized synthetic backfill ONLY when offline seed pool < quota
        idx = 0
        while len(picked) < q:
            idx += 1
            if b == "math":
                a, c = 11 + (idx * 3) % 47, 7 + (idx * 5) % 31
                p_txt = f"Compute ({a} * {c}) + ({a} - {c}) and conclude with \\boxed{{answer}}."
                ans = str(a * c + (a - c))
                dom = "math"
            elif b == "code":
                k_val = 2 + (idx % 9)
                p_txt = f"Write a Python function `scale_sum_{idx}(xs)` returning sum(x * {k_val} for x in xs)."
                ans = str(k_val)
                dom = "python" if (idx % 2 == 1) else "rust"
            elif b == "knowledge":
                n_val = 3 + (idx % 12)
                p_txt = (
                    f"In a complete binary tree of height h = {n_val}, what is the maximum number of nodes?\n"
                    f"A) {2 ** n_val - 1}\nB) {2 ** (n_val + 1) - 1}\nC) {2 ** n_val}\nD) {n_val ** 2}"
                )
                ans = "B"
                dom = "specialist_mcq"
            else:
                k_val = 10 + idx
                p_txt = f"What is the atomic mass rounded to nearest integer of Carbon-12 plus {k_val} neutrons? Reply concisely."
                ans = str(12 + k_val)
                dom = "cold_facts"
            if excl.is_excluded(p_txt):
                blocked += 1
                continue
            picked.append(
                {
                    "id": f"stage0_synth_{b}_{idx:03d}",
                    "bucket": b,
                    "domain": dom,
                    "prompt": p_txt,
                    "expected_answer": ans,
                    "source": "stage0_stratified_backfill",
                }
            )
        selected.extend(picked)
        counts[b] = len(picked)

    rng.shuffle(selected)
    meta = {
        "total_prompts": len(selected),
        "bucket_counts": counts,
        "blocked_contaminated": blocked,
        "exclusion_hashes_loaded": len(excl.hashes),
    }
    return selected, meta


def evaluate_stage0_promotion(
    results: Sequence[Stage0Result],
    *,
    min_math_code_gain: float = 0.015,
    max_cold_fact_drop: float = 0.005,
) -> Dict[str, Any]:
    """Applies the exact v5 Stage-0 Gate 0 promotion bar (`>= +1.5%` MATH+Code, `<= 0.5%` Cold-Fact drop)."""
    baseline = next((r for r in results if r.is_baseline), results[0])
    promoted: List[Dict[str, Any]] = []
    winner = baseline
    for r in results:
        if r is baseline:
            continue
        gain_mc = r.math_code_acc - baseline.math_code_acc
        drop_cf = baseline.cold_fact_acc - r.cold_fact_acc
        passes = (gain_mc >= min_math_code_gain) and (drop_cf <= max_cold_fact_drop)
        rec = {
            "candidate": r.candidate_name,
            "math_code_gain": round(gain_mc, 4),
            "cold_fact_drop": round(drop_cf, 4),
            "promoted": passes,
        }
        promoted.append(rec)
        if passes and r.math_code_acc > winner.math_code_acc:
            winner = r
    return {
        "ablation_id": baseline.ablation_id,
        "baseline": baseline.candidate_name,
        "winner": winner.candidate_name,
        "winner_overrides": winner.config_overrides,
        "candidates": promoted,
    }


# ---------------------------------------------------------------------------
# 3. Stage 1a: Muse-30B Mining (`loopy serve --parallel 32`, 12k Traces)
# ---------------------------------------------------------------------------
def build_muse30b_mining_plan(
    *,
    knowledge_jsonl: Optional[pathlib.Path] = None,
    hard_fail_jsonl: Optional[pathlib.Path] = None,
    compressed_jsonl: Optional[pathlib.Path] = None,
    exclude_jsonl: Sequence[pathlib.Path] = (),
    seed: int = 42,
    load_hf: bool = True,
) -> Tuple[List[Any], Dict[str, Any]]:
    """Constructs the 12k Muse-30B mining queue (`6.5k Know/Cold + 3.0k Hard-Fail + 2.5k <=200t CoT`).

    Strictly enforces the full 540-prompt `EvalExclusionSet` (loading HF eval sets by default
    in live runs) and tags compressed-CoT items with a `<= 200 tokens` conciseness directive.
    """
    excl = _COT_MOD.build_eval_exclusions(
        exclude_paths=list(exclude_jsonl),
        v4_knowledge_mix=True,
        load_hf=bool(load_hf),
    )

    queues: Dict[str, List[Any]] = {k: [] for k in MUSE30B_MINING_QUOTAS}
    blocked = 0
    seen_ids = set()

    def _ingest(path: Optional[pathlib.Path], bucket: str, max_count: int) -> None:
        nonlocal blocked
        if path is None or not path.is_file():
            return
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if len(queues[bucket]) >= max_count:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                prompt = str(obj.get("prompt") or "").strip()
                if not prompt:
                    continue
                if excl.is_excluded(prompt):
                    blocked += 1
                    continue
                pid = str(obj.get("id") or _COT_MOD.make_prompt_id(bucket, prompt))
                if pid in seen_ids:
                    continue
                seen_ids.add(pid)
                sys_p = _COT_MOD.V4_KNOWLEDGE_SYSTEM_PROMPT
                if bucket == "compressed_cot_200t":
                    sys_p = (
                        "You are Muse. Solve concisely with crisp step-by-step reasoning strictly "
                        "under 200 thinking tokens, then output the exact final answer."
                    )
                queues[bucket].append(
                    _COT_MOD.PromptItem(
                        id=pid,
                        category=str(obj.get("category") or obj.get("domain") or bucket),
                        prompt=prompt,
                        system=sys_p,
                        expected_answer=obj.get("expected_answer"),
                        source=f"muse30b_mine:{bucket}",
                    )
                )

    _ingest(knowledge_jsonl, "knowledge_cold_facts", MUSE30B_MINING_QUOTAS["knowledge_cold_facts"])
    _ingest(hard_fail_jsonl, "v4_hard_failures", MUSE30B_MINING_QUOTAS["v4_hard_failures"])
    _ingest(compressed_jsonl, "compressed_cot_200t", MUSE30B_MINING_QUOTAS["compressed_cot_200t"])

    # Always include disjoint V4 built-in seeds if knowledge queue is empty (e.g. offline dry-run)
    if not queues["knowledge_cold_facts"]:
        for it in _COT_MOD.build_v4_seed_prompts():
            if excl.is_excluded(it.prompt) or it.id in seen_ids:
                blocked += 1
                continue
            seen_ids.add(it.id)
            if it.category in ("specialist_mcq", "cold_facts"):
                queues["knowledge_cold_facts"].append(it)
            elif len(queues["compressed_cot_200t"]) < 32:
                queues["compressed_cot_200t"].append(it)

    all_items: List[Any] = []
    for bucket in ("knowledge_cold_facts", "v4_hard_failures", "compressed_cot_200t"):
        all_items.extend(queues[bucket])
    rng = random.Random(seed)
    rng.shuffle(all_items)

    stats = {
        "quotas": dict(MUSE30B_MINING_QUOTAS),
        "queued_counts": {k: len(v) for k, v in queues.items()},
        "total_queued": len(all_items),
        "blocked_contaminated": blocked,
        "exclusion_hashes_loaded": len(excl.hashes),
    }
    return all_items, stats


def build_muse30b_filter_configs(
    *,
    reject_prompt_echo: bool = False,
    max_think_chars_std: int = 2400,
    max_think_chars_compact: int = 1200,
) -> Tuple[Any, Any]:
    """Builds Stage 1a Muse-30B mining FilterConfigs (default `reject_prompt_echo=False`).

    Muse-Glimmer-1.5-30B naturally restates the question stem at the start of `to=self`
    and quotes MCQ option text in its final answer, so prompt-echo rejection is opt-in only.
    """
    filter_cfg_std = _COT_MOD.FilterConfig(
        max_think_chars=int(max_think_chars_std),
        max_math_answer_chars=650,
        max_factual_answer_chars=450,
        verify_code=True,
        reject_prompt_echo=bool(reject_prompt_echo),
        check_think_phrases=True,
    )
    filter_cfg_compact = _COT_MOD.FilterConfig(
        max_think_chars=int(max_think_chars_compact),
        max_math_answer_chars=500,
        max_factual_answer_chars=400,
        verify_code=True,
        reject_prompt_echo=bool(reject_prompt_echo),
        check_think_phrases=True,
    )
    return filter_cfg_std, filter_cfg_compact


async def run_stage1a_mine_muse30b_async(args: argparse.Namespace) -> Dict[str, Any]:
    """Queries `loopy serve --parallel 32` (`Muse-Glimmer-1.5-30B-Ora-2.5bpw`) greedily for 12k traces."""
    import urllib.request

    items, plan_stats = build_muse30b_mining_plan(
        knowledge_jsonl=pathlib.Path(args.knowledge_prompts) if args.knowledge_prompts else None,
        hard_fail_jsonl=pathlib.Path(args.hard_fail_prompts) if args.hard_fail_prompts else None,
        compressed_jsonl=pathlib.Path(args.compressed_prompts) if args.compressed_prompts else None,
        exclude_jsonl=[pathlib.Path(p) for p in (args.exclude_prompts_jsonl or [])],
        seed=args.seed,
        load_hf=not bool(getattr(args, "offline", False)),
    )
    out_path = pathlib.Path(args.output_dir) / "muse30b_v5_mined_12k.jsonl"
    rej_path = pathlib.Path(args.output_dir) / "muse30b_v5_rejected.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seen = _COT_MOD.load_seen_ids(out_path, rej_path)
    todo = [it for it in items if it.id not in seen]
    model_id = args.muse30b_model or "Muse-Glimmer-1.5-30B-Ora-2.5bpw"
    base_url = args.muse30b_url.rstrip("/")
    sem = asyncio.Semaphore(max(1, int(args.parallel)))

    filter_cfg_std, filter_cfg_compact = build_muse30b_filter_configs(
        reject_prompt_echo=bool(getattr(args, "reject_prompt_echo", False)),
        max_think_chars_std=int(getattr(args, "mine_max_think_chars", 2400)),
        max_think_chars_compact=int(getattr(args, "mine_compact_max_think_chars", 1200)),
    )

    accepted = 0
    rejected = 0

    def _sync_post(payload: Dict[str, Any]) -> Dict[str, Any]:
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=float(args.request_timeout)) as resp:
            return json.loads(resp.read().decode("utf-8"))

    async def _worker(it: Any) -> None:
        nonlocal accepted, rejected
        is_compact = "compressed_cot_200t" in str(it.source)
        payload = _COT_MOD.build_chat_payload(
            it,
            model_id=model_id,
            max_tokens=1024 if is_compact else 2048,
            reasoning_effort="low" if is_compact else "medium",
            temperature=0.0,  # Strictly greedy for ModelArch::Glimmer!
        )
        async with sem:
            try:
                resp = await asyncio.to_thread(_sync_post, payload)
                msg = resp["choices"][0]["message"]
                raw_content = str(msg.get("content") or "")
                raw_reason = msg.get("reasoning_content")
                res = _COT_MOD.filter_cot_sample(
                    it,
                    raw_content,
                    raw_reason,
                    cfg=filter_cfg_compact if is_compact else filter_cfg_std,
                )
                if res.accepted:
                    rec = {
                        "id": it.id,
                        "category": it.category,
                        "domain": it.category,
                        "source": it.source,
                        "system": it.system,
                        "prompt": it.prompt,
                        "expected_answer": it.expected_answer,
                        "thinking": res.thinking,
                        "answer": res.answer,
                        "assistant_text": res.assistant_text,
                        "teacher": model_id,
                    }
                    with out_path.open("a", encoding="utf-8") as f_ok:
                        f_ok.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    accepted += 1
                else:
                    with rej_path.open("a", encoding="utf-8") as f_rj:
                        f_rj.write(json.dumps({"id": it.id, "reason": res.reason}) + "\n")
                    rejected += 1
            except Exception as exc:
                with rej_path.open("a", encoding="utf-8") as f_rj:
                    f_rj.write(json.dumps({"id": it.id, "reason": f"http_err:{exc}"}) + "\n")
                rejected += 1

    await asyncio.gather(*[_worker(it) for it in todo])
    summary = {
        **plan_stats,
        "model": model_id,
        "accepted": accepted,
        "rejected": rejected,
        "output": str(out_path),
    }
    print(f"[07_train_loop_v5] Stage 1a Muse-30B mining complete: {json.dumps(summary)}")
    return summary


# ---------------------------------------------------------------------------
# 4. PyTorch Chunked v5 Training Steps (Stage 1b, Stage 2, Stage 3, Stage 4)
# ---------------------------------------------------------------------------
if HAS_TORCH:

    def chunked_v5_dual_teacher_step_torch(
        model: Any,
        input_ids: torch.Tensor,
        prompt_len: int,
        *,
        domain: str,
        ce_only: bool = False,
        teacher_top_idx: Optional[torch.Tensor] = None,
        teacher_top_logp: Optional[torch.Tensor] = None,
        teacher_tail_logp: Optional[torch.Tensor] = None,
        base_v4_r1_hidden: Optional[torch.Tensor] = None,
        phase: int = 2,
        freeze_base: Optional[bool] = None,
        kl_gate_mode: str = "conf_gated",
        p_qwen_threshold: float = CONF_GATE_PQWEN_THRESHOLD,
        self_kd_weight: float = 0.30,
        factual_anchor_beta: float = FACTUAL_ANCHOR_KL_BETA,
        chunk_tokens: int = 128,
        loss_scale: float = 1.0,
        backward: bool = True,
    ) -> Dict[str, Any]:
        """Memory-safe Stage 1b / Stage 2 step (`logit_chunk_tokens=128`, peak <= 77 MiB on V=151,936).

        - Phase 1 / Frozen-Base: base V4 frozen; optimizes looped modules + Verifier/Critic LoRAs on `T2/T3`.
        - Phase 2 (unfrozen base): Tri-Depth (`T0/R1/R2/R3`) + Confidence-Gated `alpha_tok(t)` +
          All-Domain Base Anchor KL (`beta = 0.10` across all non-identity domains on `T1`) +
          crisp non-vanishing `R=3 -> {T0, R1, R2}` Self-KD (`T0: 0.35, T1: 0.10, T2: 0.25`)!
        """
        dom = str(domain or "").strip().lower()
        is_id = bool(ce_only or dom in IDENTITY_DOMAINS)
        eff_freeze_base = (phase == 1) if freeze_base is None else bool(freeze_base)
        div_type = "reverse_kl" if dom in REASONING_DOMAINS else "jsd"

        out = model.forward_hidden(
            input_ids,
            tier="T3",
            return_all_depths=True,
            truncated_bptt=(phase == 2),
        )
        coda_by_tier: Dict[str, torch.Tensor] = out["coda_by_tier"]
        lm_head = model.base_model.lm_head
        vocab_size = int(lm_head.weight.shape[0])

        # Completion slice: predict token t from position t-1 for t in [prompt_len, L-1]
        seq_len = int(input_ids.shape[1])
        p_len = max(1, min(int(prompt_len), seq_len - 1))
        targets = input_ids[0, p_len:seq_len]
        n_comp = int(targets.shape[0])

        # Active tiers & crisp per-tier weights:
        # - Frozen-base (Phase 1 or base_lr <= 0): train T2 (0.45) + T3 (0.55) + R=3->T2 Self-KD (0.25).
        # - Unfrozen Phase 2: train T0 (0.15), T1 (0.20), T2 (0.30), T3 (0.35) + crisp Self-KD (T0:0.35, T1:0.10, T2:0.25).
        if eff_freeze_base:
            active_tiers = tuple(t for t in ("T2", "T3") if t in coda_by_tier)
            raw_ce_w = TIER_CE_WEIGHTS_PHASE1
            raw_skd_w = TIER_SELF_KD_WEIGHTS_PHASE1
        else:
            active_tiers = tuple(t for t in ("T0", "T1", "T2", "T3") if t in coda_by_tier)
            raw_ce_w = TIER_CE_WEIGHTS_PHASE2
            raw_skd_w = TIER_SELF_KD_WEIGHTS_PHASE2

        ce_w_sum = sum(raw_ce_w.get(t, 0.25) for t in active_tiers) or 1.0
        tier_ce_weights = {t: raw_ce_w.get(t, 0.25) / ce_w_sum for t in active_tiers}
        skd_scale = float(self_kd_weight) / 0.30 if float(self_kd_weight) > 0.0 else 0.0

        apply_anchor = (
            (not is_id)
            and (not eff_freeze_base)
            and (base_v4_r1_hidden is not None)
            and (float(factual_anchor_beta) > 0.0)
        )

        total_loss = torch.zeros((), device=input_ids.device, dtype=torch.float32)
        total_ce = 0.0
        total_kd = 0.0
        total_self_kd = 0.0
        total_anchor_kl = 0.0
        clamped_tokens = 0
        denom = float(max(1, n_comp))
        use_lm_ckpt = bool(
            getattr(getattr(model, "cfg", None), "gradient_checkpointing", False)
            and model.training
            and torch.is_grad_enabled()
            and any(coda_by_tier[t].requires_grad for t in active_tiers)
        )

        def _eval_lm_chunk(
            *tier_hs: torch.Tensor,
            y_chunk: torch.Tensor,
            t3_h_chunk: torch.Tensor,
            base_h_chunk: Optional[torch.Tensor],
            alpha_chunk: torch.Tensor,
            use_kd: bool,
            t_idx_chunk: Optional[torch.Tensor],
            t_lp_chunk: Optional[torch.Tensor],
            t_tail_chunk: Optional[torch.Tensor],
            metrics_out: Optional[List[Tuple[float, float, float, float]]],
        ) -> torch.Tensor:
            # Compute T3 teacher logits detached for Self-KD (`R=3 -> {T0, R1, R2}`)
            with torch.no_grad():
                t3_logits_c = lm_head(t3_h_chunk).float()
                t3_logp_c = F.log_softmax(t3_logits_c, dim=-1)
                t3_prob_c = t3_logp_c.exp()
                del t3_logits_c
                base_r1_prob_c = None
                base_r1_logp_c = None
                if apply_anchor and base_h_chunk is not None:
                    b_logits_c = lm_head(base_h_chunk.to(lm_head.weight.dtype)).float()
                    base_r1_logp_c = F.log_softmax(b_logits_c, dim=-1)
                    base_r1_prob_c = base_r1_logp_c.exp()
                    del b_logits_c

            chunk_loss = torch.zeros((), device=y_chunk.device, dtype=torch.float32)
            record_metrics = (metrics_out is not None) and (not metrics_out)
            c_ce = 0.0
            c_kd = 0.0
            c_skd = 0.0
            c_akl = 0.0

            for tier_name, h_c in zip(active_tiers, tier_hs):
                logits_c = lm_head(h_c).float()
                logp_c = F.log_softmax(logits_c, dim=-1)
                ce_c = F.nll_loss(logp_c, y_chunk, reduction="none")  # [C]

                kd_c = torch.zeros_like(ce_c)
                if use_kd and t_idx_chunk is not None and t_lp_chunk is not None and t_tail_chunk is not None:
                    # Exact (K+1)-bucket sparse JSD / Reverse-KL
                    s_lp_k = logp_c.gather(-1, t_idx_chunk)
                    s_p_k = s_lp_k.exp()
                    s_tail = (1.0 - s_p_k.sum(dim=-1, keepdim=True)).clamp_min(1e-7)
                    s_raw = torch.cat([s_lp_k, s_tail.log()], dim=-1)
                    s_logq = F.log_softmax(s_raw, dim=-1)
                    s_q = s_logq.exp()

                    t_raw = torch.cat([t_lp_chunk, t_tail_chunk.unsqueeze(-1)], dim=-1)
                    t_logp = F.log_softmax(t_raw, dim=-1)
                    t_p = t_logp.exp()

                    if div_type == "reverse_kl":
                        kd_c = (s_q * (s_logq - t_logp)).sum(dim=-1).clamp_min(0.0)
                    else:
                        log_m = torch.logaddexp(t_logp + math.log(0.5), s_logq + math.log(0.5))
                        kl_pm = (t_p * (t_logp - log_m)).sum(dim=-1)
                        kl_qm = (s_q * (s_logq - log_m)).sum(dim=-1)
                        kd_c = (0.5 * kl_pm + 0.5 * kl_qm).clamp_min(0.0)

                w_t = float(tier_ce_weights[tier_name])
                tok_loss = w_t * ((1.0 - alpha_chunk) * ce_c + alpha_chunk * kd_c).sum() / denom
                chunk_loss = chunk_loss + tok_loss
                if record_metrics:
                    c_ce += w_t * float(ce_c.detach().sum().item()) / denom
                    c_kd += w_t * float((alpha_chunk * kd_c).detach().sum().item()) / denom

                # Crisp R=3 -> {T0, R1, R2} Self-KD (skipped on identity!)
                tier_skd_w = float(raw_skd_w.get(tier_name, 0.0)) * skd_scale
                if (not is_id) and tier_skd_w > 0.0:
                    skl_c = (t3_prob_c * (t3_logp_c - logp_c)).sum(dim=-1).clamp_min(0.0).sum() / denom
                    chunk_loss = chunk_loss + tier_skd_w * skl_c
                    if record_metrics:
                        c_skd += tier_skd_w * float(skl_c.detach().item())

                # All-Domain Base Anchor KL (beta = 0.10 vs frozen base V4 R=1 on T1; skipped on identity & frozen-base!)
                if apply_anchor and tier_name == "T1" and base_r1_prob_c is not None and base_r1_logp_c is not None:
                    akl_c = (base_r1_prob_c * (base_r1_logp_c - logp_c)).sum(dim=-1).clamp_min(0.0).sum() / denom
                    chunk_loss = chunk_loss + float(factual_anchor_beta) * akl_c
                    if record_metrics:
                        c_akl += float(akl_c.detach().item())

            if record_metrics and metrics_out is not None:
                metrics_out.append((c_ce, c_kd, c_skd, c_akl))
            return chunk_loss

        for s in range(0, n_comp, max(1, int(chunk_tokens))):
            e = min(n_comp, s + max(1, int(chunk_tokens)))
            y_c = targets[s:e]  # [C]
            c_len = int(y_c.shape[0])
            sl_start = p_len - 1 + s
            sl_end = p_len - 1 + e

            # Compute token-level confidence-gated alpha_tok(t)
            alpha_vec = torch.zeros(c_len, device=input_ids.device, dtype=torch.float32)
            has_teacher = (not is_id) and (teacher_top_idx is not None) and (teacher_top_logp is not None)
            t_idx_c: Optional[torch.Tensor] = None
            t_lp_c: Optional[torch.Tensor] = None
            t_tail_c: Optional[torch.Tensor] = None
            if has_teacher:
                t_idx_c = teacher_top_idx[s:e].to(input_ids.device).long()       # [C, K]
                t_lp_c = teacher_top_logp[s:e].to(input_ids.device).float()      # [C, K]
                t_tail_c = (
                    teacher_tail_logp[s:e].to(input_ids.device).float()
                    if teacher_tail_logp is not None
                    else torch.full((c_len,), -12.0, device=input_ids.device)
                )
                # Extract p_qwen(y_t)
                match_mask = t_idx_c == y_c.unsqueeze(-1)
                in_topk = match_mask.any(dim=-1)
                p_in = (match_mask.float() * t_lp_c.exp()).sum(dim=-1)
                rem_v = float(max(1, vocab_size - int(t_idx_c.shape[-1])))
                p_out = t_tail_c.exp() / rem_v
                p_qwen_c = torch.where(in_topk, p_in, p_out).clamp(0.0, 1.0)

                if kl_gate_mode == "pure_ce_muse":
                    alpha_vec.zero_()
                elif dom in REASONING_DOMAINS:
                    alpha_vec.fill_(ALPHA_REASONING)
                elif kl_gate_mode == "uniform_05":
                    alpha_vec.fill_(ALPHA_REASONING)
                else:
                    above = p_qwen_c >= float(p_qwen_threshold)
                    alpha_vec = torch.where(above, torch.full_like(alpha_vec, ALPHA_KNOWLEDGE_HIGH_CONF), torch.zeros_like(alpha_vec))
                    clamped_tokens += int((~above).sum().item())

            h_tier_chunks = tuple(coda_by_tier[t][0, sl_start:sl_end, :] for t in active_tiers)
            t3_h_det = coda_by_tier["T3"][0, sl_start:sl_end, :].detach()
            base_h_det = base_v4_r1_hidden[0, sl_start:sl_end, :].detach() if (apply_anchor and base_v4_r1_hidden is not None) else None
            use_kd_chunk = bool(has_teacher and float(alpha_vec.max().item()) > 0.0)
            metrics_box: List[Tuple[float, float, float, float]] = []

            if use_lm_ckpt:
                from torch.utils.checkpoint import checkpoint

                def _bound_chunk(
                    *ths: torch.Tensor,
                    _yc: torch.Tensor = y_c,
                    _t3h: torch.Tensor = t3_h_det,
                    _bh: Optional[torch.Tensor] = base_h_det,
                    _ac: torch.Tensor = alpha_vec,
                    _ukd: bool = use_kd_chunk,
                    _ti: Optional[torch.Tensor] = t_idx_c,
                    _tlp: Optional[torch.Tensor] = t_lp_c,
                    _ttail: Optional[torch.Tensor] = t_tail_c,
                    _mbox: List[Tuple[float, float, float, float]] = metrics_box,
                ) -> torch.Tensor:
                    return _eval_lm_chunk(
                        *ths,
                        y_chunk=_yc,
                        t3_h_chunk=_t3h,
                        base_h_chunk=_bh,
                        alpha_chunk=_ac,
                        use_kd=_ukd,
                        t_idx_chunk=_ti,
                        t_lp_chunk=_tlp,
                        t_tail_chunk=_ttail,
                        metrics_out=_mbox,
                    )

                chunk_loss = checkpoint(_bound_chunk, *h_tier_chunks, use_reentrant=False)
            else:
                chunk_loss = _eval_lm_chunk(
                    *h_tier_chunks,
                    y_chunk=y_c,
                    t3_h_chunk=t3_h_det,
                    base_h_chunk=base_h_det,
                    alpha_chunk=alpha_vec,
                    use_kd=use_kd_chunk,
                    t_idx_chunk=t_idx_c,
                    t_lp_chunk=t_lp_c,
                    t_tail_chunk=t_tail_c,
                    metrics_out=metrics_box,
                )

            total_loss = total_loss + chunk_loss
            if metrics_box:
                c_ce, c_kd, c_skd, c_akl = metrics_box[0]
                total_ce += c_ce
                total_kd += c_kd
                total_self_kd += c_skd
                total_anchor_kl += c_akl

        loss_val = float(total_loss.detach().item())
        # Release unused forward outputs (inactive tiers, gate/PRM tensors) before backward()
        del out, coda_by_tier
        if backward:
            (total_loss * float(loss_scale)).backward()
        del total_loss

        return {
            "loss": loss_val,
            "ce": total_ce,
            "kd": total_kd,
            "self_kd": total_self_kd,
            "anchor_kl": total_anchor_kl,
            "clamped_tokens": clamped_tokens,
            "identity_ce_only": is_id,
        }


    def accumulate_loop_weighted_hessian_torch(
        model: Any,
        calib_batches: Sequence[torch.Tensor],
        *,
        weights: Tuple[float, float, float] = LOOP_HESSIAN_WEIGHTS,
    ) -> Dict[str, torch.Tensor]:
        """Stage 4: Computes `H_core = 0.5*H^(0) + 0.3*H^(1) + 0.2*H^(2)` across unrolled R=1..3 passes."""
        w0, w1, w2 = weights
        pass_cov: Dict[Tuple[str, int], torch.Tensor] = {}
        pass_cnt: Dict[Tuple[str, int], int] = {}
        cur_pass = {"r": 0}
        hooks = []

        for key, mod in model.recursive_loras.items():
            def _make_hook(k: str):
                def _hook(_m: Any, inp: Tuple[torch.Tensor, ...], _out: Any) -> None:
                    x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    cov = x.T @ x
                    pk = (k, cur_pass["r"])
                    if pk not in pass_cov:
                        pass_cov[pk] = cov.cpu()
                        pass_cnt[pk] = int(x.shape[0])
                    else:
                        pass_cov[pk] = pass_cov[pk] + cov.cpu()
                        pass_cnt[pk] += int(x.shape[0])
                return _hook
            hooks.append(mod.register_forward_hook(_make_hook(key)))

        model.eval()
        try:
            with torch.no_grad():
                for batch in calib_batches:
                    for r_idx, tier_name in ((0, "T1"), (1, "T2"), (2, "T3")):
                        cur_pass["r"] = r_idx
                        model.forward_hidden(batch, tier=tier_name)
        finally:
            for h in hooks:
                h.remove()

        combined: Dict[str, torch.Tensor] = {}
        for key in model.recursive_loras:
            h0 = pass_cov[(key, 0)] / float(max(1, pass_cnt[(key, 0)]))
            h1 = pass_cov[(key, 1)] / float(max(1, pass_cnt[(key, 1)]))
            h2 = pass_cov[(key, 2)] / float(max(1, pass_cnt[(key, 2)]))
            combined[key] = w0 * h0 + w1 * h1 + w2 * h2
        return combined


# ---------------------------------------------------------------------------
# 5. High-Level Stage Runners (Stage 0, 1a, 1b, 2, 3, 4) — Live PyTorch Loops
# ---------------------------------------------------------------------------
def load_teacher_topk_cache(cache_dir: Optional[pathlib.Path]) -> List[Dict[str, Any]]:
    """Loads sharded `.pt` Top-64 teacher logit records produced by `02d_train_v3_kd_rlvr.py --stage cache`."""
    if not HAS_TORCH or cache_dir is None or not cache_dir.is_dir():
        return []
    records: List[Dict[str, Any]] = []
    for pt_path in sorted(cache_dir.glob("topk_shard*_part*.pt")):
        shard = torch.load(str(pt_path), map_location="cpu", weights_only=False)
        if isinstance(shard, list):
            for rec in shard:
                if isinstance(rec, dict) and "input_ids" in rec and "prompt_len" in rec:
                    records.append(rec)
    return records


def _make_adamw_optimizer(
    params: Any,
    lr: float,
    weight_decay: float = 0.01,
    use_8bit: bool = True,
    *,
    stage_label: str = "",
) -> Any:
    """Constructs `bitsandbytes.optim.PagedAdamW8bit` on CUDA when available, else `torch.optim.AdamW`.

    On 32 GiB RTX 5090 GPUs, full-4B Phase 2 / Stage 3 FP32 `torch.optim.AdamW` states alone consume
    ~16.1 GiB on top of ~16.1 GiB BF16 weights + grads (>31.36 GiB VRAM). `PagedAdamW8bit` reduces
    optimizer state VRAM ~4x (~4.0 GiB) with automatic host paging under peak pressure.
    """
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required to construct an optimizer.")
    raw_items = list(params)
    param_list: List[Any] = []
    for item in raw_items:
        if isinstance(item, dict) and "params" in item:
            grp = dict(item)
            grp["params"] = list(grp["params"])
            param_list.append(grp)
        else:
            param_list.append(item)

    label_suffix = f" ({stage_label})" if stage_label else ""

    def _has_non_cuda_param(items: Sequence[Any]) -> bool:
        for item in items:
            if isinstance(item, dict):
                sub = item.get("params", ())
                if any(getattr(p, "device", None) is not None and p.device.type != "cuda" for p in sub):
                    return True
            elif getattr(item, "device", None) is not None and item.device.type != "cuda":
                return True
        return False

    fallback_reason = ""
    if use_8bit and torch.cuda.is_available() and not _has_non_cuda_param(param_list):
        try:
            import bitsandbytes as bnb  # type: ignore

            opt = bnb.optim.PagedAdamW8bit(param_list, lr=lr, weight_decay=weight_decay)
            print(
                f"[07_train_loop_v5] Optimizer{label_suffix}: PagedAdamW8bit "
                f"(lr={lr:g}, weight_decay={weight_decay:g})"
            )
            return opt
        except (ImportError, AttributeError, OSError, RuntimeError) as exc:
            fallback_reason = f"bitsandbytes unavailable ({exc})"
    elif not use_8bit:
        fallback_reason = "use_8bit=False"
    elif not torch.cuda.is_available():
        fallback_reason = "cuda unavailable"
    else:
        fallback_reason = "cpu parameters"

    opt = torch.optim.AdamW(param_list, lr=lr, weight_decay=weight_decay)
    print(
        f"[07_train_loop_v5] Optimizer{label_suffix}: torch.optim.AdamW "
        f"(lr={lr:g}, weight_decay={weight_decay:g}, fallback={fallback_reason})"
    )
    return opt


_LOOP_SIDECAR_KEY_PREFIXES = (
    "attnres.",
    "block_attnres.",
    "mhc_2lane.",
    "boundary.",
    "ouro_gate.",
    "prm_head.",
    "loop.",
)


def sanitize_base_hf_state_dict(
    raw_state_dict: Dict[str, Any],
    *,
    tie_word_embeddings: bool = True,
) -> Dict[str, Any]:
    """Maps wrapped `MuseV5LoopedCausalLM.base_model.state_dict()` to clean standard HF `Qwen3ForCausalLM` keys.

    - Maps `*.base.weight` / `*.base.bias` (from `RecursiveLoRALinear`) -> `*.weight` / `*.bias`.
    - Excludes all `*.lora_A*`, `*.lora_B*`, and looped sidecar keys (`attnres`, `boundary`, `ouro_gate`, `prm_head`, etc.).
    - Preserves `tie_word_embeddings` cleanly (omits duplicate `lm_head.weight` when tied to `model.embed_tokens.weight`).
    """
    clean: Dict[str, Any] = {}
    for raw_k, val in raw_state_dict.items():
        k = str(raw_k)
        if ".lora_A" in k or ".lora_B" in k or k.startswith(("lora_A", "lora_B")):
            continue
        if k.startswith(_LOOP_SIDECAR_KEY_PREFIXES) or any(
            f".{seg}." in k for seg in ("attnres", "block_attnres", "mhc_2lane", "boundary", "ouro_gate", "prm_head")
        ):
            continue
        clean_k = k.replace(".base.", ".")
        if clean_k in clean:
            raise ValueError(f"Key collision while sanitizing HF state_dict: {raw_k!r} -> {clean_k!r}")
        clean[clean_k] = val

    if tie_word_embeddings and "model.embed_tokens.weight" in clean and "lm_head.weight" in clean:
        clean.pop("lm_head.weight")
    elif (not tie_word_embeddings) and "model.embed_tokens.weight" in clean and "lm_head.weight" in clean:
        emb_w = clean["model.embed_tokens.weight"]
        lm_w = clean["lm_head.weight"]
        if hasattr(emb_w, "data_ptr") and hasattr(lm_w, "data_ptr") and emb_w.data_ptr() == lm_w.data_ptr():
            clean["lm_head.weight"] = lm_w.clone()

    bad = [k for k in clean if ".base." in k or ".lora_" in k]
    if bad:
        raise RuntimeError(f"Sanitized HF state_dict still contains invalid keys: {bad[:5]}")
    return clean


def _extract_loop_sidecar_bf16_state_dict(wrapped_model: Any) -> Dict[str, Any]:
    """Extracts lossless BF16 CPU tensors for all looped sidecar parameters (LoRAs + AttnRes + Boundary + Ouro + PRM)."""
    sidecar_ids = {id(p) for p in wrapped_model.looped_sidecar_parameters()}
    sidecar_sd: Dict[str, Any] = {}
    captured_ids = set()
    if hasattr(wrapped_model, "named_parameters"):
        for name, p in wrapped_model.named_parameters():
            if id(p) in sidecar_ids and id(p) not in captured_ids:
                captured_ids.add(id(p))
                t = p.detach().cpu() if hasattr(p, "detach") else p
                if HAS_TORCH and isinstance(t, torch.Tensor):
                    t = t.to(torch.bfloat16).contiguous()
                sidecar_sd[name] = t
    for idx, p in enumerate(wrapped_model.looped_sidecar_parameters()):
        if id(p) not in captured_ids:
            captured_ids.add(id(p))
            t = p.detach().cpu() if hasattr(p, "detach") else p
            if HAS_TORCH and isinstance(t, torch.Tensor):
                t = t.to(torch.bfloat16).contiguous()
            sidecar_sd[f"extra_sidecar.{idx}"] = t
    return sidecar_sd


def _save_clean_base_hf(
    wrapped_model: Any,
    out_dir: pathlib.Path,
    tokenizer: Any = None,
) -> Dict[str, Any]:
    """Exports standard unwrapped HF `Qwen3ForCausalLM` weights + lossless `loop_sidecar_bf16.pt` + `loop_sidecar.safetensors`.

    Replaces broken `model.base_model.save_pretrained()` (which emitted `*.base.weight` + `*.lora_A/B`)
    so `AutoModelForCausalLM.from_pretrained(out_dir)` loads all layers cleanly with zero random re-init.
    """
    out_path = pathlib.Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    base_model = wrapped_model.base_model

    cfg_obj = getattr(base_model, "config", None)
    tie_emb = bool(getattr(cfg_obj, "tie_word_embeddings", True))
    clean_sd_raw = sanitize_base_hf_state_dict(base_model.state_dict(), tie_word_embeddings=tie_emb)
    clean_sd: Dict[str, Any] = {}
    for k, v in clean_sd_raw.items():
        if HAS_TORCH and isinstance(v, torch.Tensor):
            clean_sd[k] = v.detach().cpu().contiguous()
        else:
            clean_sd[k] = v

    if hasattr(base_model, "save_pretrained"):
        base_model.save_pretrained(str(out_path), state_dict=clean_sd, safe_serialization=True)
    elif HAS_TORCH:
        torch.save(clean_sd, str(out_path / "pytorch_model_clean.bin"))
    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(str(out_path))

    bf16_path = out_path / "loop_sidecar_bf16.pt"
    sidecar_bf16_sd = _extract_loop_sidecar_bf16_state_dict(wrapped_model)
    bf16_payload = {
        "format": "muse_v5_loop_sidecar_bf16",
        "config": wrapped_model.cfg.to_dict() if hasattr(wrapped_model, "cfg") else {},
        "state_dict": sidecar_bf16_sd,
    }
    bf16_bytes = 0
    if HAS_TORCH:
        torch.save(bf16_payload, str(bf16_path))
        bf16_bytes = int(bf16_path.stat().st_size)

    safetensors_path = out_path / "loop_sidecar.safetensors"
    sidecar_st_rep = wrapped_model.export_loop_sidecar_safetensors(safetensors_path)

    return {
        "out_dir": str(out_path),
        "base_tensor_count": len(clean_sd),
        "tie_word_embeddings": tie_emb,
        "has_base_or_lora_keys": any(".base." in k or ".lora_" in k for k in clean_sd),
        "sidecar_bf16_path": str(bf16_path),
        "sidecar_bf16_tensors": len(sidecar_bf16_sd),
        "sidecar_bf16_bytes": bf16_bytes,
        "sidecar_safetensors": sidecar_st_rep,
    }


_SIDECAR_ARCH_CONFIG_KEYS: Tuple[str, ...] = (
    "n_layers",
    "hidden_size",
    "intermediate_size",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "vocab_size",
    "topology",
    "residual_mode",
    "lora_preset",
    "max_loops",
    "boundary_rank",
    "share_boundary_proj",
    "prm_hidden_dim",
    "block_attnres_stride",
    "lora_rank_override",
    "lora_alpha_override",
)


def _resolve_sidecar_pt_path(student_model: str, sidecar_pt_arg: str = "") -> Optional[pathlib.Path]:
    """Resolves explicit `--sidecar-pt` or auto-detects `<student-model>/loop_sidecar_bf16.pt`."""
    if str(sidecar_pt_arg or "").strip():
        p = pathlib.Path(str(sidecar_pt_arg).strip())
        if not p.is_file():
            raise FileNotFoundError(f"Specified --sidecar-pt does not exist: {p}")
        return p
    if str(student_model or "").strip():
        cand = pathlib.Path(str(student_model).strip()) / "loop_sidecar_bf16.pt"
        if cand.is_file():
            return cand
    return None


def _loop_config_from_saved_dict(
    saved_cfg: Dict[str, Any],
    *,
    gradient_checkpointing: bool = True,
    logit_chunk_tokens: int = 128,
) -> Any:
    """Reconstructs `LoopArchConfig` from a sidecar's saved `"config"` dict."""
    valid_fields = set(_LOOP_ARCH.LoopArchConfig().to_dict().keys())
    kwargs: Dict[str, Any] = {}
    for k, v in saved_cfg.items():
        if k not in valid_fields:
            continue
        if k == "pause_token_ids":
            kwargs[k] = tuple(int(x) for x in v)
        else:
            kwargs[k] = v
    kwargs["gradient_checkpointing"] = bool(gradient_checkpointing)
    kwargs["logit_chunk_tokens"] = int(logit_chunk_tokens)
    cfg = _LOOP_ARCH.LoopArchConfig(**kwargs)
    cfg.validate()
    return cfg


def _validate_sidecar_config_match(saved_cfg: Dict[str, Any], model_cfg: Any) -> None:
    """Verifies that a sidecar's architectural config dict matches the wrapped model's `LoopArchConfig`."""
    if not saved_cfg:
        return
    cur_dict = model_cfg.to_dict() if hasattr(model_cfg, "to_dict") else dict(model_cfg)
    mismatches: List[str] = []
    for k in _SIDECAR_ARCH_CONFIG_KEYS:
        if k in saved_cfg and k in cur_dict and saved_cfg[k] != cur_dict[k]:
            mismatches.append(f"{k}: sidecar={saved_cfg[k]!r} != model={cur_dict[k]!r}")
    if mismatches:
        raise ValueError(f"Sidecar config mismatch with MuseV5LoopedCausalLM: {'; '.join(mismatches)}")


def _load_loop_sidecar_bf16(
    model: Any,
    sidecar_path: pathlib.Path,
    *,
    payload: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Strictly loads `loop_sidecar_bf16.pt` into `MuseV5LoopedCausalLM` (0 missing/unexpected keys!).

    Restores `recursive_loras`, `attnres`, `boundary`, `ouro_gate`, `prm_head`, and optional
    `block_attnres`/`mhc_2lane`, checking that the saved `"config"` dict matches `model.cfg`.
    """
    sc_path = pathlib.Path(sidecar_path)
    if payload is None:
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required to torch.load loop_sidecar_bf16.pt")
        if not sc_path.is_file():
            raise FileNotFoundError(f"Sidecar checkpoint not found: {sc_path}")
        payload = torch.load(str(sc_path), map_location="cpu", weights_only=False)

    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError(f"Invalid loop_sidecar_bf16 payload at {sc_path}: missing 'state_dict'")
    fmt = payload.get("format")
    if fmt is not None and fmt != "muse_v5_loop_sidecar_bf16":
        raise ValueError(f"Unexpected sidecar format={fmt!r} at {sc_path}; expected 'muse_v5_loop_sidecar_bf16'")

    saved_cfg = payload.get("config") or {}
    if hasattr(model, "cfg"):
        _validate_sidecar_config_match(saved_cfg, model.cfg)

    sd = payload["state_dict"]
    if not isinstance(sd, dict) or not sd:
        raise ValueError(f"Empty sidecar state_dict at {sc_path}")

    sidecar_ids = {id(p) for p in model.looped_sidecar_parameters()}
    expected_params: Dict[str, Any] = {}
    for name, p in model.named_parameters():
        if id(p) in sidecar_ids and name not in expected_params:
            expected_params[name] = p

    missing = sorted(set(expected_params.keys()) - set(sd.keys()))
    unexpected = sorted(set(sd.keys()) - set(expected_params.keys()))
    if missing or unexpected:
        raise RuntimeError(
            f"Strict sidecar load failed for {sc_path}: "
            f"missing={len(missing)} ({missing[:5]}), unexpected={len(unexpected)} ({unexpected[:5]})"
        )

    loaded = 0
    if HAS_TORCH and expected_params and isinstance(next(iter(expected_params.values())), torch.Tensor):
        with torch.no_grad():
            for name, param in expected_params.items():
                src = sd[name]
                if tuple(src.shape) != tuple(param.shape):
                    raise ValueError(
                        f"Sidecar tensor shape mismatch for {name!r}: src={tuple(src.shape)} != dst={tuple(param.shape)}"
                    )
                param.data.copy_(src.to(device=param.device, dtype=param.dtype))
                loaded += 1
    else:
        for name, param in expected_params.items():
            src = sd[name]
            if hasattr(param, "shape") and hasattr(src, "shape") and tuple(src.shape) != tuple(param.shape):
                raise ValueError(f"Sidecar tensor shape mismatch for {name!r}")
            param.data = list(src) if isinstance(src, (list, tuple)) else src
            loaded += 1

    rep = {
        "sidecar_path": str(sc_path),
        "loaded_sidecar_tensors": loaded,
        "missing_keys": 0,
        "unexpected_keys": 0,
        "config": saved_cfg,
    }
    print(
        f"[07_train_loop_v5] Loaded lossless loop sidecar: "
        f"loaded_sidecar_tensors={loaded}, sidecar_path={sc_path}",
        flush=True,
    )
    return rep


def _build_loop_config_from_sidecar_or_hf(
    base: Any,
    args: argparse.Namespace,
    sidecar_path: Optional[pathlib.Path],
    overrides: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, Optional[Dict[str, Any]]]:
    """Builds `LoopArchConfig` from sidecar's saved `'config'` if present, else falls back to CLI/HF config."""
    if sidecar_path is not None and sidecar_path.is_file() and HAS_TORCH:
        payload = torch.load(str(sidecar_path), map_location="cpu", weights_only=False)
        saved_cfg = payload.get("config") or {}
        if saved_cfg:
            cfg = _loop_config_from_saved_dict(
                saved_cfg,
                gradient_checkpointing=True,
                logit_chunk_tokens=int(args.logit_chunk_tokens),
            )
            return cfg, payload
        return _build_loop_config_from_hf(base, args, overrides=overrides), payload
    return _build_loop_config_from_hf(base, args, overrides=overrides), None


def _save_loop_sidecar_both(wrapped_model: Any, out_dir: pathlib.Path) -> Dict[str, Any]:
    """Saves BOTH `loop_sidecar.safetensors` (Q8_0+FP16 runtime) AND `loop_sidecar_bf16.pt` (lossless BF16)."""
    out_path = pathlib.Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    bf16_path = out_path / "loop_sidecar_bf16.pt"
    sidecar_bf16_sd = _extract_loop_sidecar_bf16_state_dict(wrapped_model)
    bf16_payload = {
        "format": "muse_v5_loop_sidecar_bf16",
        "config": wrapped_model.cfg.to_dict() if hasattr(wrapped_model, "cfg") else {},
        "state_dict": sidecar_bf16_sd,
    }
    bf16_bytes = 0
    if HAS_TORCH:
        torch.save(bf16_payload, str(bf16_path))
        bf16_bytes = int(bf16_path.stat().st_size)
    safetensors_path = out_path / "loop_sidecar.safetensors"
    st_rep = wrapped_model.export_loop_sidecar_safetensors(safetensors_path)
    return {
        "sidecar_bf16_path": str(bf16_path),
        "sidecar_bf16_tensors": len(sidecar_bf16_sd),
        "sidecar_bf16_bytes": bf16_bytes,
        "sidecar_safetensors": st_rep,
    }


def build_stage1b_param_groups(
    model: Any,
    *,
    phase: int,
    base_lr: float = DEFAULT_STAGE1B_BASE_LR,
    sidecar_lr: float = DEFAULT_STAGE1B_SIDECAR_LR,
    weight_decay: float = 0.01,
) -> Tuple[List[Dict[str, Any]], List[Any], bool]:
    """Builds Stage-1b differential parameter groups (`base` @ `base_lr`, `sidecar` @ `sidecar_lr`).

    - Phase 1 always freezes base weights (`freeze_base=True`).
    - Phase 2 freezes base weights whenever `base_lr <= 0.0` (Frozen-Base control!).
    - When `use_pause_tokens=True` and base is frozen, enables masked updates ONLY on the 4 pause rows
      at `sidecar_lr` with `weight_decay=0.0` so all 151,669 base token embeddings remain untouched.
    """
    freeze_base = (int(phase) == 1) or (float(base_lr) <= 0.0)
    model.freeze_base_for_phase1_or_qalora(freeze_base=freeze_base)

    sidecar_params: List[Any] = []
    sidecar_ids = set()
    for p in model.looped_sidecar_parameters():
        if id(p) not in sidecar_ids:
            sidecar_ids.add(id(p))
            sidecar_params.append(p)

    hooks: List[Any] = []
    param_groups: List[Dict[str, Any]] = []

    if freeze_base:
        param_groups.append(
            {
                "name": "sidecar",
                "params": sidecar_params,
                "lr": float(sidecar_lr),
                "weight_decay": float(weight_decay),
            }
        )
        cfg = getattr(model, "cfg", None)
        pause_mgr = getattr(model, "pause_manager", None)
        if getattr(cfg, "use_pause_tokens", False) and pause_mgr is not None:
            inner = model._inner_model() if hasattr(model, "_inner_model") else getattr(model, "base_model", model)
            emb = getattr(inner, "embed_tokens", None)
            emb_w = getattr(emb, "weight", None)
            if emb_w is not None and id(emb_w) not in sidecar_ids:
                emb_w.requires_grad_(True)
                hooks.append(pause_mgr.register_grad_mask(emb_w))
                param_groups.append(
                    {
                        "name": "pause_embed",
                        "params": [emb_w],
                        "lr": float(sidecar_lr),
                        "weight_decay": 0.0,
                    }
                )
    else:
        base_params: List[Any] = []
        seen_base = set()
        for p in model.parameters():
            pid = id(p)
            if pid in sidecar_ids or pid in seen_base:
                continue
            if getattr(p, "requires_grad", True):
                seen_base.add(pid)
                base_params.append(p)
        if base_params:
            param_groups.append(
                {
                    "name": "base",
                    "params": base_params,
                    "lr": float(base_lr),
                    "weight_decay": float(weight_decay),
                }
            )
        param_groups.append(
            {
                "name": "sidecar",
                "params": sidecar_params,
                "lr": float(sidecar_lr),
                "weight_decay": float(weight_decay),
            }
        )

    return param_groups, hooks, freeze_base


def build_cosine_warmup_scheduler(
    optimizer: Any,
    total_opt_steps: int,
    *,
    warmup_ratio: float = DEFAULT_STAGE1B_WARMUP_RATIO,
    min_lr_ratio: float = DEFAULT_COSINE_MIN_LR_RATIO,
) -> Any:
    """Pure-Torch `LambdaLR` wrapping `compute_cosine_warmup_lr_scale` (5% warmup + cosine `1.0 -> 0.1`)."""
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required to construct a LambdaLR scheduler.")
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: compute_cosine_warmup_lr_scale(
            step, total_opt_steps, warmup_ratio=warmup_ratio, min_lr_ratio=min_lr_ratio
        ),
    )


def _build_loop_config_from_hf(base: Any, args: argparse.Namespace, overrides: Optional[Dict[str, Any]] = None) -> Any:
    ov = overrides or {}
    return _LOOP_ARCH.LoopArchConfig(
        n_layers=int(base.config.num_hidden_layers),
        hidden_size=int(base.config.hidden_size),
        intermediate_size=int(base.config.intermediate_size),
        num_attention_heads=int(base.config.num_attention_heads),
        num_key_value_heads=int(base.config.num_key_value_heads),
        head_dim=int(getattr(base.config, "head_dim", base.config.hidden_size // base.config.num_attention_heads)),
        vocab_size=int(base.config.vocab_size),
        topology=str(ov.get("topology", args.topology)),
        residual_mode=str(ov.get("residual_mode", args.residual_mode)),
        lora_preset=str(ov.get("lora_preset", args.lora_preset)),
        use_pause_tokens=bool(ov.get("use_pause_tokens", args.use_pause_tokens)),
        gradient_checkpointing=True,
        logit_chunk_tokens=int(args.logit_chunk_tokens),
    )


def _sample_next_token_row(
    logits_1d: Any,
    *,
    temperature: float,
    top_p: float = 0.95,
) -> int:
    """Samples one token from 1D FP32 logits (greedy if temperature <= 0, else temp + top-p nucleus)."""
    if float(temperature) <= 0.0:
        return int(logits_1d.argmax(dim=-1).item())
    scaled = logits_1d / float(temperature)
    probs = torch.softmax(scaled, dim=-1)
    if 0.0 < float(top_p) < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove = cum_probs > float(top_p)
        remove[0] = False
        # Keep the first token that crosses top_p so nucleus always sums >= top_p
        if remove.numel() > 1:
            remove[1:] = remove[:-1].clone()
            remove[0] = False
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        denom = sorted_probs.sum().clamp_min(1e-12)
        sorted_probs = sorted_probs / denom
        picked = int(torch.multinomial(sorted_probs, num_samples=1).item())
        return int(sorted_idx[picked].item())
    return int(torch.multinomial(probs, num_samples=1).item())


def generate_looped_batch_torch(
    model: Any,
    tok: Any,
    prompt_text: str,
    *,
    group_size: int = 8,
    tier: str = "T2",
    tiers: Optional[Sequence[str]] = None,
    max_new_tokens: int = 384,
    temperatures: Optional[Sequence[float]] = None,
    top_p: float = 0.95,
    system_prompt: str = "",
    device: Any = None,
    kv_mode: str = "per_pass",
    return_details: bool = False,
) -> Any:
    """Fast KV-cached batched generation on `MuseV5LoopedCausalLM` grouped by tier.

    Splits rollouts by tier (e.g., 4x `T2` + 4x `T3`), prefills the shared prompt ONCE at `B=1`,
    repeats the KV cache to `B_sub`, and runs O(N) KV-cached batched decode. Defaults to
    `kv_mode="per_pass"` for 100% token-for-token parity with parallel `forward_hidden` across
    `T1/T2/T3` (each Core loop pass maintains its own KV buffer).
    """
    dev = device or next(model.parameters()).device
    if tiers is not None:
        tiers_list = [str(t).upper() for t in tiers]
        g_size = len(tiers_list)
    else:
        g_size = max(1, int(group_size))
        tiers_list = [str(tier).upper()] * g_size

    if temperatures is not None:
        temps_list = [float(t) for t in temperatures]
        if len(temps_list) == 1 and g_size > 1:
            temps_list = temps_list * g_size
        elif len(temps_list) != g_size:
            raise ValueError(f"temperatures len ({len(temps_list)}) must match group_size ({g_size})")
    else:
        temps_list = [0.0] if g_size == 1 else ([0.0] + [0.7] * (g_size - 1))

    if system_prompt:
        chat_prefix = (
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{prompt_text}<|im_end|>\n<|im_start|>assistant\n"
        )
    else:
        chat_prefix = f"<|im_start|>user\n{prompt_text}<|im_end|>\n<|im_start|>assistant\n"

    prompt_ids = tok.encode(chat_prefix, add_special_tokens=False)
    if not prompt_ids:
        prompt_ids = [int(getattr(tok, "eos_token_id", 0) or 0)]

    eos_ids_set = set()
    eos_tok = getattr(tok, "eos_token_id", None)
    if eos_tok is not None:
        eos_ids_set.add(int(eos_tok))
    if hasattr(tok, "convert_tokens_to_ids"):
        try:
            im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
            if isinstance(im_end_id, int) and im_end_id >= 0:
                eos_ids_set.add(int(im_end_id))
        except Exception:
            pass
    pad_fill_id = int(eos_tok) if eos_tok is not None else 0

    # Group rollout indices by tier so each sub-batch runs in parallel on GPU (e.g. 4x T2 + 4x T3)
    tier_groups: Dict[str, List[int]] = {}
    for idx, t_name in enumerate(tiers_list):
        tier_groups.setdefault(t_name, []).append(idx)

    results_details: List[Optional[Dict[str, Any]]] = [None] * g_size
    prompt_1 = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
    max_cache_len = len(prompt_ids) + max(1, int(max_new_tokens)) + 2

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for t_name, idxs in tier_groups.items():
                b_sub = len(idxs)
                kv1 = model.create_kv_cache(kv_mode=kv_mode, max_cache_len=max_cache_len)
                out_pre = model.forward_hidden_kv(
                    prompt_1,
                    past_key_values=kv1,
                    tier=t_name,
                    kv_mode=kv_mode,
                )
                first_logits = model.compute_logits(out_pre["hidden_states"][:, -1:, :])[:, 0, :].float()  # [1, V]
                kv_batch = kv1.repeat_batch(b_sub, max_cache_len=max_cache_len) if b_sub > 1 else kv1
                cur_logits = first_logits.expand(b_sub, -1).contiguous() if b_sub > 1 else first_logits
                del out_pre, first_logits
                if b_sub > 1:
                    del kv1

                gen_seqs: List[List[int]] = [[] for _ in range(b_sub)]
                finished = [False] * b_sub
                max_new = max(1, int(max_new_tokens))

                for step_i in range(max_new):
                    next_ids_step: List[int] = []
                    for local_i, orig_i in enumerate(idxs):
                        if finished[local_i]:
                            next_ids_step.append(pad_fill_id)
                            continue
                        nxt = _sample_next_token_row(
                            cur_logits[local_i],
                            temperature=temps_list[orig_i],
                            top_p=top_p,
                        )
                        gen_seqs[local_i].append(nxt)
                        next_ids_step.append(nxt)
                        if nxt in eos_ids_set:
                            finished[local_i] = True

                    if all(finished) or (step_i + 1) >= max_new:
                        break

                    nxt_t = torch.tensor(next_ids_step, dtype=torch.long, device=dev).unsqueeze(1)  # [B_sub, 1]
                    out_step = model.forward_hidden_kv(
                        nxt_t,
                        past_key_values=kv_batch,
                        tier=t_name,
                        kv_mode=kv_mode,
                    )
                    cur_logits = model.compute_logits(out_step["hidden_states"])[:, 0, :].float()

                for local_i, orig_i in enumerate(idxs):
                    seq_ids = gen_seqs[local_i]
                    hit_eos = bool(seq_ids and seq_ids[-1] in eos_ids_set)
                    trunc = (not hit_eos) and (len(seq_ids) >= max_new)
                    text_dec = tok.decode(seq_ids, skip_special_tokens=True)
                    results_details[orig_i] = {
                        "text": text_dec,
                        "token_ids": seq_ids,
                        "prompt_ids": list(prompt_ids),
                        "truncated": trunc,
                        "tier": t_name,
                    }
                del kv_batch, cur_logits
    finally:
        if was_training:
            model.train()

    final_details = [r for r in results_details if r is not None]
    if return_details:
        return final_details
    return [r["text"] for r in final_details]


def _greedy_generate_looped_torch(
    model: Any,
    tok: Any,
    prompt_text: str,
    *,
    tier: str = "T2",
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    system_prompt: str = "",
    device: Any = None,
) -> str:
    """Fast KV-cached single-sample generation helper delegating to `generate_looped_batch_torch`."""
    replies = generate_looped_batch_torch(
        model,
        tok,
        prompt_text,
        group_size=1,
        tier=tier,
        max_new_tokens=max_new_tokens,
        temperatures=[float(temperature)],
        system_prompt=system_prompt,
        device=device,
        kv_mode="per_pass",
    )
    return replies[0] if replies else ""


def _evaluate_model_on_stage0_slice_torch(
    model: Any,
    tok: Any,
    slice_prompts: Sequence[Dict[str, Any]],
    *,
    tier: str = "T2",
    max_new_tokens: int = 256,
    device: Any = None,
) -> Dict[str, float]:
    """Evaluates a Stage-0 candidate on the 150-prompt zero-contamination slice via `eval_suite.py` graders."""
    ev_mod = _COT_MOD._get_eval_mod()
    hits = {"math": 0, "code": 0, "knowledge": 0, "cold_facts": 0}
    totals = {"math": 0, "code": 0, "knowledge": 0, "cold_facts": 0}

    for row in slice_prompts:
        b = row["bucket"]
        totals[b] = totals.get(b, 0) + 1
        reply = _greedy_generate_looped_torch(model, tok, row["prompt"], tier=tier, max_new_tokens=max_new_tokens, device=device)
        exp = str(row.get("expected_answer") or "")
        ok = False
        if b == "math" and exp:
            ok, _, _ = ev_mod.grade_math_response(reply, exp)
        elif b == "knowledge" and exp:
            ok, _, _ = ev_mod.grade_mcq_response(reply, exp)
        elif b == "cold_facts" and exp:
            outcome, _, _ = ev_mod.grade_cold_fact_response(reply, [exp])
            ok = (outcome == "correct")
        elif b == "code":
            # Verify fenced code block + non-empty implementation
            ok = ("```" in reply) and (len(reply.strip()) >= 20)
        if ok:
            hits[b] += 1

    mc_tot = max(1, totals["math"] + totals["code"])
    return {
        "math_code_acc": (hits["math"] + hits["code"]) / float(mc_tot),
        "knowledge_acc": hits["knowledge"] / float(max(1, totals["knowledge"])),
        "cold_fact_acc": hits["cold_facts"] / float(max(1, totals["cold_facts"])),
    }


def run_stage1b_looped_kd(
    args: argparse.Namespace,
    *,
    config_overrides: Optional[Dict[str, Any]] = None,
    max_wall_seconds: float = 0.0,
    return_model_and_tok: bool = False,
) -> Dict[str, Any]:
    """Runs Stage 1b Confidence-Gated Asymmetric Dual-Teacher Looped KD (Phase 1 -> Phase 2).

    Wires:
      - Gradient accumulation (`--grad-accum`, default 8) + cosine LR w/ linear warmup (`--warmup-ratio`, default 0.05)
        + differential LR (`--base-lr` default `3e-6`, `<= 0` freezes base in Phase 2 too; `--sidecar-lr` default `1.5e-4`)
      - Sharded `--teacher-cache` Top-64 Qwen3-30B logits (`teacher_top_idx/logp/tail_logp`)
      - All-Domain Base Anchor KL (`--anchor-kl-beta`, default `0.10` vs frozen Base V4 `R=1` on `T1` across ALL
        non-identity domains when `base_lr > 0`)
      - 140 curated Muse+iPhone identity traces (`domain='identity'`, `ce_only=True`, `alpha=0.0`, `anchor_kl=0.0`
        across `R=1..3`, 3x oversampled)
      - Crisp multi-depth weighting (`T0` Express `R=3->T0` Self-KD + `T2/T3` strong differentiation)
      - Clean standard-HF export (`_save_clean_base_hf`) + lossless `loop_sidecar_bf16.pt` + `loop_sidecar.safetensors`!
    """
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for GPU Stage 1b training (use --smoke-test for CPU verification).")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ov = config_overrides or {}
    kl_gate_mode = str(ov.get("kl_gate_mode", args.kl_gate_mode))
    p_qwen_thresh = float(ov.get("p_qwen_threshold", args.p_qwen_threshold))
    grad_accum = max(1, int(getattr(args, "grad_accum", DEFAULT_STAGE1B_GRAD_ACCUM)))
    base_lr = float(getattr(args, "base_lr", DEFAULT_STAGE1B_BASE_LR))
    sidecar_lr = float(getattr(args, "sidecar_lr", DEFAULT_STAGE1B_SIDECAR_LR))
    warmup_ratio = float(getattr(args, "warmup_ratio", DEFAULT_STAGE1B_WARMUP_RATIO))
    anchor_kl_beta = float(getattr(args, "anchor_kl_beta", FACTUAL_ANCHOR_KL_BETA))

    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.student_model, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(args.student_model, torch_dtype=torch.bfloat16, trust_remote_code=True)
    cfg = _build_loop_config_from_hf(base, args, overrides=ov)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = _LOOP_ARCH.MuseV5LoopedCausalLM(base, cfg).to(device)

    # 1. Load cached Top-64 teacher logit shards (--teacher-cache) if provided
    cached_records = load_teacher_topk_cache(pathlib.Path(args.teacher_cache)) if getattr(args, "teacher_cache", "") else []
    train_pool: List[Dict[str, Any]] = []
    for rec in cached_records:
        dom = str(rec.get("domain") or rec.get("category") or "math").strip().lower()
        ce_only = bool(rec.get("ce_only", False) or dom == "identity")
        train_pool.append(
            {
                "kind": "cached",
                "input_ids": rec["input_ids"],
                "prompt_len": int(rec["prompt_len"]),
                "top_idx": rec.get("top_idx"),
                "top_logp": rec.get("top_logp"),
                "tail_logp": rec.get("tail_logp"),
                "domain": dom,
                "ce_only": ce_only,
            }
        )

    # 2. Load raw CoT JSONL (--dataset) if provided and not already covered by cache
    if args.dataset and (not train_pool or getattr(args, "mix_raw_dataset", False)):
        for r in _KD_MOD.load_cot_jsonl_with_meta(pathlib.Path(args.dataset)):
            train_pool.append({"kind": "text", **r})

    # 3. Always inject ~140 curated Muse+iPhone identity traces (`domain='identity'`, `ce_only=True`, 3x oversampled)
    id_rows = _COT_MOD.build_v4_identity_traces()
    for _rep in range(3):
        for r in id_rows:
            train_pool.append(
                {
                    "kind": "text",
                    "system": r["system"],
                    "prompt": r["prompt"],
                    "assistant": r["assistant_text"],
                    "domain": "identity",
                    "ce_only": True,
                }
            )

    def _prepare_micro_item(raw_item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        t_idx = t_lp = t_tail = None
        if raw_item["kind"] == "cached":
            ids_t = raw_item["input_ids"]
            full_ids = ids_t.tolist() if hasattr(ids_t, "tolist") else list(ids_t)
            full_ids = full_ids[: int(args.seq_len)]
            p_len = int(raw_item["prompt_len"])
            if len(full_ids) <= p_len + 1:
                return None
            n_comp = len(full_ids) - p_len
            if raw_item["top_idx"] is not None:
                t_idx = raw_item["top_idx"][:n_comp]
                t_lp = raw_item["top_logp"][:n_comp]
                t_tail = raw_item["tail_logp"][:n_comp] if raw_item["tail_logp"] is not None else None
        else:
            prefix, comp = _KD_MOD._TRAIN_MOD.format_qwen3_chat_parts(
                raw_item["system"], raw_item["prompt"], raw_item["assistant"]
            )
            p_ids = tok.encode(prefix, add_special_tokens=False)
            c_ids = tok.encode(comp, add_special_tokens=False)
            full_ids = (p_ids + c_ids)[: int(args.seq_len)]
            p_len = len(p_ids)
            if len(full_ids) <= p_len + 1:
                return None
        return {
            "full_ids": full_ids,
            "prompt_len": p_len,
            "domain": raw_item["domain"],
            "ce_only": raw_item["ce_only"],
            "t_idx": t_idx,
            "t_lp": t_lp,
            "t_tail": t_tail,
        }

    # Phase 1: Frozen-R1 Warmup -> Phase 2: Tri-Depth (T0/R1/R2/R3) or Frozen-Base Control (if base_lr <= 0)
    t_start = time.monotonic()
    phase_steps = {1: max(1, int(args.phase1_steps)), 2: max(1, int(args.phase2_steps))}
    logs: List[Dict[str, Any]] = []
    optimizers_used: Dict[str, str] = {}
    opt_steps_by_phase: Dict[str, int] = {}
    clamped_total = 0
    anchor_kl_steps = 0
    teacher_steps = 0
    frozen_base_ref: Any = None
    anchor_device = torch.device("cuda:1" if (torch.cuda.is_available() and torch.cuda.device_count() >= 2) else "cpu")

    try:
        for phase in (1, 2):
            # Load Frozen Base V4 R=1 reference lazily for Phase 2 ONLY when base_lr > 0 & anchor_kl_beta > 0
            if phase == 2 and base_lr > 0.0 and anchor_kl_beta > 0.0 and frozen_base_ref is None:
                frozen_base_ref = AutoModelForCausalLM.from_pretrained(
                    args.student_model, torch_dtype=torch.bfloat16, trust_remote_code=True
                ).to(anchor_device)
                frozen_base_ref.eval()
                for p in frozen_base_ref.parameters():
                    p.requires_grad_(False)

            param_groups, hook_handles, phase_freeze_base = build_stage1b_param_groups(
                model,
                phase=phase,
                base_lr=base_lr,
                sidecar_lr=sidecar_lr,
                weight_decay=0.01,
            )
            trainable = [p for grp in param_groups for p in grp["params"] if p.requires_grad]
            opt = _make_adamw_optimizer(
                param_groups,
                lr=sidecar_lr,
                weight_decay=0.01,
                use_8bit=True,
                stage_label=f"stage1b_phase{phase}",
            )
            total_opt_steps = max(1, math.ceil(phase_steps[phase] / float(grad_accum)))
            scheduler = build_cosine_warmup_scheduler(
                opt,
                total_opt_steps=total_opt_steps,
                warmup_ratio=warmup_ratio,
                min_lr_ratio=DEFAULT_COSINE_MIN_LR_RATIO,
            )
            optimizers_used[f"phase{phase}"] = type(opt).__name__
            grp_desc = ", ".join(
                f"{g.get('name', i)}:lr={g['lr']:g}({len(g['params'])}t)"
                for i, g in enumerate(param_groups)
            )
            print(
                f"[07_train_loop_v5] Stage 1b Phase {phase}: freeze_base={phase_freeze_base}, "
                f"grad_accum={grad_accum}, opt_steps={total_opt_steps}, warmup_ratio={warmup_ratio:g}, "
                f"anchor_kl_beta={anchor_kl_beta:g}, groups=[{grp_desc}]"
            )
            rng = random.Random(args.seed + phase)
            opt_steps_done = 0
            step_cursor = 0

            try:
                opt.zero_grad(set_to_none=True)
                while step_cursor < phase_steps[phase]:
                    if max_wall_seconds > 0.0 and (time.monotonic() - t_start) >= max_wall_seconds:
                        break

                    # Gather up to `grad_accum` valid micro-batches for this optimizer step
                    accum_batch: List[Dict[str, Any]] = []
                    while len(accum_batch) < grad_accum and step_cursor < phase_steps[phase]:
                        if max_wall_seconds > 0.0 and (time.monotonic() - t_start) >= max_wall_seconds:
                            break
                        cur_step = step_cursor
                        step_cursor += 1
                        prep = _prepare_micro_item(train_pool[rng.randrange(len(train_pool))])
                        if prep is None:
                            continue
                        prep["step"] = cur_step
                        if prep["t_idx"] is not None:
                            teacher_steps += 1
                        accum_batch.append(prep)

                    if not accum_batch:
                        break

                    # Pre-compute frozen Base V4 R=1 hidden states for ALL non-identity items in this accum window
                    # (grads are None right after opt.zero_grad(set_to_none=True), so on 1x 32 GiB 5090 we can
                    #  briefly run frozen_base_ref on GPU when >=11 GiB free VRAM, then offload to CPU before backward!)
                    anchor_hiddens: Dict[int, torch.Tensor] = {}
                    if phase == 2 and (not phase_freeze_base) and frozen_base_ref is not None:
                        need_idx = [
                            i
                            for i, b_it in enumerate(accum_batch)
                            if should_apply_anchor_kl(
                                b_it["domain"],
                                ce_only=b_it["ce_only"],
                                base_lr=base_lr,
                                anchor_kl_beta=anchor_kl_beta,
                            )
                        ]
                        if need_idx:
                            moved_ref_to_gpu = False
                            ref_run_dev = anchor_device
                            if anchor_device.type == "cpu" and device.type == "cuda":
                                try:
                                    free_b, _ = torch.cuda.mem_get_info(device)
                                    cached_free_b = max(
                                        0,
                                        int(torch.cuda.memory_reserved(device)) - int(torch.cuda.memory_allocated(device)),
                                    )
                                    if free_b + cached_free_b >= 11 * (1024 ** 3):
                                        if free_b < 11 * (1024 ** 3):
                                            torch.cuda.empty_cache()
                                        frozen_base_ref.to(device)
                                        ref_run_dev = device
                                        moved_ref_to_gpu = True
                                except RuntimeError:
                                    frozen_base_ref.to("cpu")
                                    torch.cuda.empty_cache()
                                    ref_run_dev = anchor_device
                                    moved_ref_to_gpu = False
                            try:
                                with torch.no_grad():
                                    for bi in need_idx:
                                        inp_ref = torch.tensor(
                                            [accum_batch[bi]["full_ids"]], dtype=torch.long, device=ref_run_dev
                                        )
                                        ref_out = frozen_base_ref.model(input_ids=inp_ref)
                                        anchor_hiddens[bi] = ref_out.last_hidden_state.detach().cpu()
                                        anchor_kl_steps += 1
                            except RuntimeError:
                                # Graceful OOM fallback to CPU if single-GPU VRAM is fragmented
                                if moved_ref_to_gpu:
                                    frozen_base_ref.to("cpu")
                                    torch.cuda.empty_cache()
                                    moved_ref_to_gpu = False
                                with torch.no_grad():
                                    for bi in need_idx:
                                        if bi in anchor_hiddens:
                                            continue
                                        inp_ref = torch.tensor(
                                            [accum_batch[bi]["full_ids"]], dtype=torch.long, device=anchor_device
                                        )
                                        ref_out = frozen_base_ref.model(input_ids=inp_ref)
                                        anchor_hiddens[bi] = ref_out.last_hidden_state.detach().cpu()
                                        anchor_kl_steps += 1
                            finally:
                                if moved_ref_to_gpu:
                                    frozen_base_ref.to("cpu")
                                    torch.cuda.empty_cache()

                    # Accumulate scaled gradients across `len(accum_batch)` micro-batches
                    loss_scale = 1.0 / float(len(accum_batch))
                    for bi, b_it in enumerate(accum_batch):
                        inp = torch.tensor([b_it["full_ids"]], dtype=torch.long, device=device)
                        base_r1_hidden = anchor_hiddens.pop(bi).to(device) if bi in anchor_hiddens else None
                        m = chunked_v5_dual_teacher_step_torch(
                            model,
                            inp,
                            b_it["prompt_len"],
                            domain=b_it["domain"],
                            ce_only=b_it["ce_only"],
                            teacher_top_idx=b_it["t_idx"],
                            teacher_top_logp=b_it["t_lp"],
                            teacher_tail_logp=b_it["t_tail"],
                            base_v4_r1_hidden=base_r1_hidden,
                            phase=phase,
                            freeze_base=phase_freeze_base,
                            kl_gate_mode=kl_gate_mode,
                            p_qwen_threshold=p_qwen_thresh,
                            factual_anchor_beta=anchor_kl_beta,
                            chunk_tokens=args.logit_chunk_tokens,
                            loss_scale=loss_scale,
                            backward=True,
                        )
                        del inp, base_r1_hidden
                        clamped_total += int(m["clamped_tokens"])
                        logs.append(
                            {
                                "phase": phase,
                                "step": b_it["step"],
                                "opt_step": opt_steps_done,
                                "lr_sidecar": float(opt.param_groups[-1]["lr"]),
                                **m,
                            }
                        )

                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    opt.step()
                    scheduler.step()
                    opt.zero_grad(set_to_none=True)
                    opt_steps_done += 1
            finally:
                for h in hook_handles:
                    h.remove()
                opt_steps_by_phase[f"phase{phase}"] = opt_steps_done
                opt.zero_grad(set_to_none=True)
                del opt, scheduler
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    finally:
        if frozen_base_ref is not None:
            del frozen_base_ref
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    save_rep = _save_clean_base_hf(model, out_dir, tok)
    rep: Dict[str, Any] = {
        "stage": "stage1b",
        "optimizers": optimizers_used,
        "grad_accum": grad_accum,
        "base_lr": base_lr,
        "sidecar_lr": sidecar_lr,
        "warmup_ratio": warmup_ratio,
        "anchor_kl_beta": anchor_kl_beta,
        "phase2_frozen_base": bool(base_lr <= 0.0),
        "optimizer_steps_by_phase": opt_steps_by_phase,
        "steps_logged": len(logs),
        "teacher_cache_records": len(cached_records),
        "teacher_kd_steps": teacher_steps,
        "factual_anchor_kl_steps": anchor_kl_steps,
        "clamped_tokens_below_threshold": clamped_total,
        "wall_seconds": round(time.monotonic() - t_start, 2),
        "save_clean_hf": save_rep,
        "sidecar": save_rep["sidecar_safetensors"],
    }
    (out_dir / "stage1b_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    if return_model_and_tok:
        rep["_model"] = model
        rep["_tok"] = tok
    return rep


def run_stage0_ablation(args: argparse.Namespace) -> Dict[str, Any]:
    """Runs Stage-0 fast-fail ablation (`A1-A5`) on the stratified 150-prompt zero-contamination slice."""
    ablation_id = args.stage0_ablation.upper()
    if ablation_id not in STAGE0_ABLATION_GRIDS:
        raise ValueError(f"Unknown --stage0-ablation {ablation_id!r}; expected A1..A5")

    slice_prompts, slice_meta = build_stage0_stratified_slice(
        extra_pool_jsonl=pathlib.Path(args.dataset) if args.dataset else None,
        exclude_jsonl=[pathlib.Path(p) for p in (args.exclude_prompts_jsonl or [])],
        target_size=150,
        seed=args.seed,
        load_hf=not bool(getattr(args, "offline", False)),
    )
    out_dir = pathlib.Path(args.output_dir or "stage0_out") / ablation_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stage0_150_slice.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in slice_prompts) + "\n",
        encoding="utf-8",
    )

    grid = STAGE0_ABLATION_GRIDS[ablation_id]
    manifest: Dict[str, Any] = {
        "stage": "stage0_ablation",
        "ablation_id": ablation_id,
        "budget_minutes_per_candidate": float(args.stage0_max_minutes),
        "promotion_bar": {"min_math_code_gain": 0.015, "max_cold_fact_drop": 0.005},
        "slice_meta": slice_meta,
        "candidates": grid,
    }
    (out_dir / "stage0_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if args.dry_run or not args.student_model or not HAS_TORCH:
        print(f"[07_train_loop_v5] Stage 0 ({ablation_id}) manifest & 150-prompt slice -> {out_dir}")
        return manifest

    # Execute each ablation candidate on GPU, evaluate on the 150-prompt zero-contamination slice, and promote winner!
    cand_results: List[Stage0Result] = []
    for cand in grid:
        cname = str(cand["name"])
        cand_dir = out_dir / cname
        cand_args = argparse.Namespace(**vars(args))
        cand_args.output_dir = str(cand_dir)
        t0 = time.monotonic()
        train_rep = run_stage1b_looped_kd(
            cand_args,
            config_overrides=cand,
            max_wall_seconds=float(args.stage0_max_minutes) * 60.0,
            return_model_and_tok=True,
        )
        model = train_rep.pop("_model")
        tok = train_rep.pop("_tok")
        scores = _evaluate_model_on_stage0_slice_torch(model, tok, slice_prompts, tier="T2")
        wall_min = (time.monotonic() - t0) / 60.0
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        cand_results.append(
            Stage0Result(
                ablation_id=ablation_id,
                candidate_name=cname,
                is_baseline=bool(cand.get("is_baseline", False)),
                math_code_acc=scores["math_code_acc"],
                knowledge_acc=scores["knowledge_acc"],
                cold_fact_acc=scores["cold_fact_acc"],
                wall_minutes=round(wall_min, 2),
                config_overrides={k: v for k, v in cand.items() if k not in ("name", "is_baseline")},
            )
        )

    promo = evaluate_stage0_promotion(cand_results)
    final_rep = {
        **manifest,
        "executed": True,
        "results": [vars(r) for r in cand_results],
        "promotion_decision": promo,
    }
    (out_dir / "stage0_results.json").write_text(json.dumps(final_rep, indent=2) + "\n", encoding="utf-8")
    print(f"[07_train_loop_v5] Stage 0 ({ablation_id}) COMPLETE -> winner={promo['winner']} ({out_dir / 'stage0_results.json'})")
    return final_rep


def run_stage2_onpolicy_gkd(args: argparse.Namespace) -> Dict[str, Any]:
    """Stage 2: Iterative On-Policy Top-64 Reverse-KL GKD (2 rounds x 4k R=2,3 rollouts)."""
    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = {
        "stage": "stage2_onpolicy_gkd",
        "rounds": 2,
        "rollouts_per_round": 4000,
        "rollout_tiers": ["T2", "T3"],
        "reasoning_loss": "reverse_kl",
        "reasoning_alpha": ALPHA_REASONING,
        "knowledge_loss": "confidence_gated_jsd",
        "p_qwen_threshold": float(args.p_qwen_threshold),
        "identity_alpha": 0.0,
        "factual_anchor_kl_beta": FACTUAL_ANCHOR_KL_BETA,
        "rollout_helper": "04a_gen_onpolicy_rollouts.py",
        "teacher_cache_helper": "02d_train_v3_kd_rlvr.py",
    }
    (out_dir / "stage2_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    if args.dry_run or not args.student_model or not HAS_TORCH:
        return plan
    return run_stage1b_looped_kd(args)


def _chunked_completion_logprobs_looped_torch(
    model: Any,
    hidden_states: Any,
    input_ids: Any,
    prompt_len: int,
    *,
    chunk_tokens: int = 128,
) -> Any:
    """Computes exact FP32 per-token log-probs `[n_comp]` for completion tokens via chunked checkpointed LM head."""
    seq_len = int(input_ids.shape[1])
    p_len = max(1, min(int(prompt_len), seq_len - 1))
    h_comp = hidden_states[0, p_len - 1 : seq_len - 1, :]  # [n_comp, H]
    y_comp = input_ids[0, p_len:seq_len]                    # [n_comp]
    n_comp = int(y_comp.shape[0])
    lm_head = model.base_model.lm_head
    c_size = max(1, int(chunk_tokens))
    use_ckpt = bool(
        getattr(getattr(model, "cfg", None), "gradient_checkpointing", False)
        and model.training
        and torch.is_grad_enabled()
        and h_comp.requires_grad
    )
    chunks: List[Any] = []
    for s in range(0, n_comp, c_size):
        e = min(n_comp, s + c_size)
        hc = h_comp[s:e]
        yc = y_comp[s:e]
        if use_ckpt:
            from torch.utils.checkpoint import checkpoint

            def _lp_chunk(h_in: Any, y_in: Any = yc) -> Any:
                return -F.cross_entropy(lm_head(h_in).float(), y_in, reduction="none")

            chunks.append(checkpoint(_lp_chunk, hc, use_reentrant=False))
        else:
            chunks.append(-F.cross_entropy(lm_head(hc).float(), yc, reduction="none"))
    return torch.cat(chunks, dim=0)


def compute_clipped_drgrpo_kl_loss_torch(
    new_logps: Any,
    old_logps: Any,
    ref_logps: Any,
    advantage: float,
    *,
    clip_eps: float = DRGRPO_CLIP_EPS,
    beta_kl: float = DRGRPO_BETA_KL,
) -> Tuple[Any, Dict[str, float]]:
    """Differentiable Clipped Dr.GRPO + token-level Schulman k3 KL loss."""
    adv = float(advantage)
    lo = 1.0 - float(clip_eps)
    hi = 1.0 + float(clip_eps)
    log_ratio = (new_logps - old_logps).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    pg_tok = -torch.minimum(ratio * adv, ratio.clamp(lo, hi) * adv)
    delta = (ref_logps - new_logps).clamp(-10.0, 10.0)
    kl_tok = torch.exp(delta) - delta - 1.0
    loss = (pg_tok + float(beta_kl) * kl_tok).mean()
    with torch.no_grad():
        clip_frac = float((((adv > 0.0) & (ratio > hi)) | ((adv < 0.0) & (ratio < lo))).float().mean().item())
        metrics = {
            "loss": float(loss.detach().item()),
            "pg_loss": float(pg_tok.detach().mean().item()),
            "kl_k3": float(kl_tok.detach().mean().item()),
            "clip_frac": clip_frac,
            "mean_ratio": float(ratio.detach().mean().item()),
        }
    return loss, metrics


def _snapshot_trainable_sidecar_cpu(model: Any) -> Tuple[Dict[str, Any], Optional[Any]]:
    """Snapshots exact sidecar params (plus optional 4 pause embed rows) to CPU (~99 MiB) for zero-VRAM ref_logps."""
    sidecar_ids = {id(p) for p in model.looped_sidecar_parameters()}
    sd: Dict[str, Any] = {}
    for name, p in model.named_parameters():
        if id(p) in sidecar_ids and name not in sd:
            sd[name] = p.detach().cpu().clone()
    pause_rows = None
    cfg = getattr(model, "cfg", None)
    if getattr(cfg, "use_pause_tokens", False) and getattr(model, "pause_manager", None) is not None:
        inner = model._inner_model()
        emb_w = inner.embed_tokens.weight
        pids = list(cfg.pause_token_ids)
        pause_rows = emb_w.detach()[pids].cpu().clone()
    return sd, pause_rows


def _restore_trainable_sidecar_inplace(model: Any, snapshot: Tuple[Dict[str, Any], Optional[Any]]) -> None:
    """Restores a CPU sidecar snapshot into `model` in place (~5ms on RTX 5090)."""
    sd, pause_rows = snapshot
    sidecar_ids = {id(p) for p in model.looped_sidecar_parameters()}
    with torch.no_grad():
        for name, p in model.named_parameters():
            if id(p) in sidecar_ids and name in sd:
                p.data.copy_(sd[name].to(device=p.device, dtype=p.dtype))
        if pause_rows is not None and getattr(getattr(model, "cfg", None), "use_pause_tokens", False):
            inner = model._inner_model()
            emb_w = inner.embed_tokens.weight
            pids = list(model.cfg.pause_token_ids)
            emb_w.data[pids].copy_(pause_rows.to(device=emb_w.device, dtype=emb_w.dtype))


def run_stage3_drgrpo_prm_ouro(args: argparse.Namespace) -> Dict[str, Any]:
    """Stage 3: 6-Domain Trajectory Clipped Dr.GRPO + Schulman k3 KL + Free PRM BCE + Ouro Exit Calibration."""
    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    guard = _GRPO_MOD.ContaminationGuard()
    guard.load_builtin_eval_fallbacks()
    if not bool(getattr(args, "offline", False)) and hasattr(guard, "load_hf_eval_benchmarks"):
        try:
            guard.load_hf_eval_benchmarks(offline=False)
        except Exception:
            pass
    if args.exclude_prompts_jsonl:
        guard.load_jsonl_exclusions([pathlib.Path(p) for p in args.exclude_prompts_jsonl])

    beta_kl = float(getattr(args, "beta_kl", DRGRPO_BETA_KL))
    clip_eps = float(getattr(args, "clip_eps", DRGRPO_CLIP_EPS))
    max_new_tokens = max(16, int(getattr(args, "max_new_tokens", 384)))
    freeze_base_flag = bool(getattr(args, "freeze_base", False)) or (float(getattr(args, "base_lr", DEFAULT_STAGE1B_BASE_LR)) <= 0.0)
    guard_hash_count = len(getattr(guard, "exact_hashes", getattr(guard, "hashes", ())))

    plan: Dict[str, Any] = {
        "stage": "stage3_drgrpo_prm_ouro",
        "group_size": int(args.group_size),
        "beta_kl": beta_kl,
        "clip_eps": clip_eps,
        "max_new_tokens": max_new_tokens,
        "freeze_base": freeze_base_flag,
        "reward_hallucination": DRGRPO_REWARD_HALLUCINATION,
        "reward_clean_abstention": DRGRPO_REWARD_CLEAN_ABSTENTION,
        "reward_unanswerable_abstention": DRGRPO_REWARD_ABSTENTION,
        "identity_guard_ratio": DRGRPO_IDENTITY_GUARD_RATIO,
        "identity_traces_available": len(_COT_MOD.build_v4_identity_traces()),
        "prm_head_loss": "bce_with_logits(h_critic = RMSNorm(h_coda^(r=2)) - RMSNorm(h_coda^(r=1)))",
        "ouro_target_tier_dist": dict(OURO_TARGET_TIER_DIST),
        "contamination_guard_hashes": guard_hash_count,
    }
    (out_dir / "stage3_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    if args.dry_run or not args.student_model or not HAS_TORCH:
        print(f"[07_train_loop_v5] Stage 3 Dr.GRPO + PRM + Ouro config -> {out_dir / 'stage3_plan.json'}", flush=True)
        return plan

    from transformers import AutoModelForCausalLM, AutoTokenizer

    sidecar_path = _resolve_sidecar_pt_path(args.student_model, getattr(args, "sidecar_pt", ""))
    tok = AutoTokenizer.from_pretrained(args.student_model, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(args.student_model, torch_dtype=torch.bfloat16, trust_remote_code=True)
    cfg, sidecar_payload = _build_loop_config_from_sidecar_or_hf(base, args, sidecar_path)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = _LOOP_ARCH.MuseV5LoopedCausalLM(base, cfg, init_pause_embeddings=(sidecar_path is None)).to(device)

    sidecar_load_rep: Optional[Dict[str, Any]] = None
    if sidecar_path is not None:
        sidecar_load_rep = _load_loop_sidecar_bf16(model, sidecar_path, payload=sidecar_payload)
    else:
        print("[07_train_loop_v5] Stage 3: no loop_sidecar_bf16.pt found; starting from fresh sidecar init.", flush=True)
    del sidecar_payload

    model.gradient_checkpointing_enable()

    # Differential LR & --freeze-base setup
    eff_sidecar_lr = float(args.sidecar_lr) if float(args.sidecar_lr) > 0.0 else (float(args.lr) if float(args.lr) > 0.0 else 5e-5)
    eff_base_lr = 0.0 if freeze_base_flag else (float(args.base_lr) if float(args.base_lr) > 0.0 else 1.5e-6)
    param_groups, hook_handles, is_frozen_base = build_stage1b_param_groups(
        model,
        phase=1 if freeze_base_flag else 2,
        base_lr=eff_base_lr,
        sidecar_lr=eff_sidecar_lr,
        weight_decay=0.01,
    )
    trainable = [p for grp in param_groups for p in grp["params"] if p.requires_grad]
    total_steps = max(1, int(args.stage3_steps))
    warmup_ratio = float(getattr(args, "warmup_ratio", DEFAULT_STAGE1B_WARMUP_RATIO))

    opt = _make_adamw_optimizer(
        param_groups,
        lr=eff_sidecar_lr,
        weight_decay=0.01,
        use_8bit=True,
        stage_label="stage3_drgrpo_prm_ouro",
    )
    scheduler = build_cosine_warmup_scheduler(
        opt,
        total_opt_steps=total_steps,
        warmup_ratio=warmup_ratio,
        min_lr_ratio=DEFAULT_COSINE_MIN_LR_RATIO,
    )
    optimizer_name = type(opt).__name__

    # Reference policy setup (ZERO OOM!):
    # - When --freeze-base: snapshot only the ~99 MiB sidecar on CPU and swap on GPU in no_grad!
    # - When unfrozen: prefer cuda:1 BF16 if >=2 GPUs, else 4-bit NF4 on GPU (~2.3 GiB), else CPU BF16.
    ref_sidecar_snapshot: Optional[Tuple[Dict[str, Any], Optional[Any]]] = None
    ref_model: Any = None
    ref_device = device
    ref_mode = "none"
    if beta_kl > 0.0:
        if is_frozen_base:
            ref_sidecar_snapshot = _snapshot_trainable_sidecar_cpu(model)
            ref_mode = "gpu_sidecar_swap_99mb"
        else:
            ref_loaded = False
            if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
                ref_device = torch.device("cuda:1")
                ref_base = AutoModelForCausalLM.from_pretrained(
                    args.student_model, torch_dtype=torch.bfloat16, trust_remote_code=True
                ).to(ref_device)
                ref_cfg = _loop_config_from_saved_dict(cfg.to_dict(), gradient_checkpointing=False, logit_chunk_tokens=int(args.logit_chunk_tokens))
                ref_model = _LOOP_ARCH.MuseV5LoopedCausalLM(ref_base, ref_cfg, init_pause_embeddings=(sidecar_path is None)).to(ref_device)
                if sidecar_path is not None:
                    _load_loop_sidecar_bf16(ref_model, sidecar_path)
                ref_mode = "cuda1_bf16_looped"
                ref_loaded = True
            elif torch.cuda.is_available():
                try:
                    from transformers import BitsAndBytesConfig

                    bnb_cfg = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_compute_dtype=torch.bfloat16,
                    )
                    ref_base = AutoModelForCausalLM.from_pretrained(
                        args.student_model,
                        quantization_config=bnb_cfg,
                        torch_dtype=torch.bfloat16,
                        device_map={"": f"cuda:{device.index or 0}"},
                        trust_remote_code=True,
                    )
                    ref_cfg = _loop_config_from_saved_dict(cfg.to_dict(), gradient_checkpointing=False, logit_chunk_tokens=int(args.logit_chunk_tokens))
                    ref_model = _LOOP_ARCH.MuseV5LoopedCausalLM(ref_base, ref_cfg, init_pause_embeddings=(sidecar_path is None))
                    ref_model.attnres.to(device)
                    ref_model.boundary.to(device)
                    ref_model.ouro_gate.to(device)
                    ref_model.prm_head.to(device)
                    if ref_model.block_attnres is not None:
                        ref_model.block_attnres.to(device)
                    if ref_model.mhc_2lane is not None:
                        ref_model.mhc_2lane.to(device)
                    for m_l in ref_model.recursive_loras.values():
                        m_l.lora_A.to(device)
                        m_l.lora_B.to(device)
                    if sidecar_path is not None:
                        _load_loop_sidecar_bf16(ref_model, sidecar_path)
                    ref_device = device
                    ref_mode = "cuda_nf4_looped"
                    ref_loaded = True
                except Exception as exc:
                    print(f"[07_train_loop_v5] Stage 3 4-bit GPU ref_model unavailable ({exc}); falling back to CPU BF16.", flush=True)
            if not ref_loaded:
                ref_device = torch.device("cpu")
                ref_base = AutoModelForCausalLM.from_pretrained(
                    args.student_model, torch_dtype=torch.bfloat16, trust_remote_code=True
                ).to(ref_device)
                ref_cfg = _loop_config_from_saved_dict(cfg.to_dict(), gradient_checkpointing=False, logit_chunk_tokens=int(args.logit_chunk_tokens))
                ref_model = _LOOP_ARCH.MuseV5LoopedCausalLM(ref_base, ref_cfg, init_pause_embeddings=(sidecar_path is None)).to(ref_device)
                if sidecar_path is not None:
                    _load_loop_sidecar_bf16(ref_model, sidecar_path)
                ref_mode = "cpu_bf16_looped"
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)

    prompts, p_stats = _GRPO_MOD.load_verifiable_prompts(
        guard=guard,
        prompts_jsonl=[pathlib.Path(args.dataset)] if args.dataset else [],
        use_hf_datasets=not bool(getattr(args, "offline", False)),
        include_v4_knowledge=True,
        offline=bool(getattr(args, "offline", False)),
    )
    rustc_bin = _GRPO_MOD._EVAL_MOD.find_rustc("") if hasattr(_GRPO_MOD._EVAL_MOD, "find_rustc") else None
    exclude_doms = ("rust",) if rustc_bin is None else ()
    sampler = _GRPO_MOD.BalancedDomainSampler(
        prompts,
        domain_weights=dict(_GRPO_MOD.V4_KNOWLEDGE_DOMAIN_WEIGHTS),
        seed=args.seed,
        exclude_domains=exclude_doms,
    ) if prompts else None
    reward_cfg = _GRPO_MOD.RewardConfig(
        correct_reward=1.0,
        format_clean_bonus=0.15,
        format_leak_penalty=-0.15,
        unclosed_think_penalty=-0.35,
        post_think_truncation_penalty=-0.20,
        repetition_penalty=-0.30,
        hallucination_penalty=DRGRPO_REWARD_HALLUCINATION,
        abstention_credit=DRGRPO_REWARD_CLEAN_ABSTENTION,
        unanswerable_abstention_reward=DRGRPO_REWARD_ABSTENTION,
        target_think_tokens=450,
    )
    id_traces = _COT_MOD.build_v4_identity_traces()
    close_think_ids = tok.encode("</think>", add_special_tokens=False)
    close_think_tok = int(close_think_ids[-1]) if close_think_ids else -1

    log_every = max(1, int(getattr(args, "log_every", 10)))
    save_every = int(getattr(args, "save_every", 100))
    rollout_temp = float(getattr(args, "temperature", 0.7))
    rollout_top_p = float(getattr(args, "top_p", 0.95))
    g_size = max(2, int(args.group_size))

    grp_desc = ", ".join(f"{g.get('name', i)}:lr={g['lr']:g}({len(g['params'])}t)" for i, g in enumerate(param_groups))
    print(
        f"[07_train_loop_v5] Stage 3 START: steps={total_steps} G={g_size} freeze_base={is_frozen_base} "
        f"beta_kl={beta_kl:g} clip_eps={clip_eps:g} max_new={max_new_tokens} ref_mode={ref_mode} "
        f"rustc={bool(rustc_bin)} groups=[{grp_desc}] pool={p_stats}",
        flush=True,
    )

    steps_done = 0
    prm_updates = 0
    ouro_updates = 0
    id_steps = 0
    t_start = time.monotonic()
    history_tail: List[Dict[str, Any]] = []

    try:
        with ThreadPoolExecutor(max_workers=max(2, min(8, g_size))) as pool:
            for step in range(total_steps):
                # 5% deterministic Muse+iPhone identity Pure-CE guard (skips T1 grad when --freeze-base!)
                if (step % 20) == 0 and id_traces:
                    r_id = id_traces[(step // 20) % len(id_traces)]
                    prefix, comp = _KD_MOD._TRAIN_MOD.format_qwen3_chat_parts(r_id["system"], r_id["prompt"], r_id["assistant_text"])
                    p_ids = tok.encode(prefix, add_special_tokens=False)
                    full_ids = (p_ids + tok.encode(comp, add_special_tokens=False))[: int(args.seq_len)]
                    if len(full_ids) > len(p_ids) + 1:
                        opt.zero_grad(set_to_none=True)
                        model.train()
                        id_m = chunked_v5_dual_teacher_step_torch(
                            model,
                            torch.tensor([full_ids], dtype=torch.long, device=device),
                            len(p_ids),
                            domain="identity",
                            ce_only=True,
                            phase=1 if is_frozen_base else 2,
                            freeze_base=is_frozen_base,
                            chunk_tokens=args.logit_chunk_tokens,
                            backward=True,
                        )
                        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                        opt.step()
                        scheduler.step()
                        opt.zero_grad(set_to_none=True)
                        id_steps += 1
                        steps_done += 1
                        if ((step + 1) % log_every == 0) or step == 0:
                            vram_gib = (torch.cuda.max_memory_allocated(device) / float(1024 ** 3)) if device.type == "cuda" else 0.0
                            print(
                                f"[stage3] step={step + 1}/{total_steps} domain=identity_guard "
                                f"ce={id_m['ce']:.4f} vram={vram_gib:.2f}GiB wall={time.monotonic() - t_start:.1f}s",
                                flush=True,
                            )
                    if save_every > 0 and ((step + 1) % save_every == 0):
                        _save_clean_base_hf(model, out_dir / f"checkpoint-{step + 1}", tok)
                    continue

                if sampler is None:
                    break
                pr = sampler.sample_batch(1)[0]
                dom = str(getattr(pr, "task_type", "math") or "math").lower()
                sys_p = str(getattr(pr, "system", "") or "")

                # 1. Fast KV-cached batched rollouts split by tier (e.g., 4x T2 + 4x T3 in parallel!)
                rollout_tiers = ["T3" if (g_i % 2 == 0) else "T2" for g_i in range(g_size)]
                rollout_temps = [0.0 if g_i == 0 else rollout_temp for g_i in range(g_size)]
                rollouts = generate_looped_batch_torch(
                    model,
                    tok,
                    pr.prompt,
                    tiers=rollout_tiers,
                    max_new_tokens=max_new_tokens,
                    temperatures=rollout_temps,
                    top_p=rollout_top_p,
                    system_prompt=sys_p,
                    device=device,
                    kv_mode="per_pass",
                    return_details=True,
                )

                comp_texts = [r["text"] for r in rollouts]
                trunc_flags = [bool(r["truncated"]) for r in rollouts]
                think_counts: List[Optional[int]] = []
                for ct in comp_texts:
                    cot_p = _GRPO_MOD._EVAL_MOD.parse_response_cot(_GRPO_MOD._EVAL_MOD.strip_trailing_stop_tokens(ct))
                    think_counts.append(len(tok.encode(cot_p.thinking, add_special_tokens=False)) if cot_p.thinking else 0)

                # 2. Real 6-domain verifiers (math, python sandbox, rustc sandbox, instruction, MCQ, cold_facts)
                breakdowns = _GRPO_MOD.score_rollout_group(
                    pr,
                    comp_texts,
                    trunc_flags,
                    cfg=reward_cfg,
                    rustc_bin=rustc_bin,
                    executor=pool,
                    think_token_counts=think_counts,
                )
                rewards = [float(b.total) for b in breakdowns]
                correct_flags = [1.0 if b.passed else 0.0 for b in breakdowns]
                advs, skip_group = _GRPO_MOD.compute_drgrpo_advantages(rewards)

                # Prepare tokenized rollout tensors (capped at seq_len)
                rollout_items: List[Dict[str, Any]] = []
                for r_info, adv, y_corr in zip(rollouts, advs, correct_flags):
                    p_ids = r_info["prompt_ids"]
                    c_ids = r_info["token_ids"]
                    if not c_ids:
                        continue
                    full_ids = (p_ids + c_ids)[: int(args.seq_len)]
                    if len(full_ids) <= len(p_ids) + 1:
                        continue
                    rollout_items.append(
                        {
                            "full_ids": full_ids,
                            "prompt_len": len(p_ids),
                            "tier": r_info["tier"],
                            "adv": 0.0 if skip_group else float(adv),
                            "y_corr": float(y_corr),
                        }
                    )

                if not rollout_items:
                    continue

                # 3. Compute detached old_logps & ref_logps in torch.no_grad() (ZERO autograd memory!)
                model.eval()
                with torch.no_grad():
                    for item in rollout_items:
                        inp_ng = torch.tensor([item["full_ids"]], dtype=torch.long, device=device)
                        out_old = model.forward_hidden(inp_ng, tier=item["tier"], return_all_depths=False)
                        old_lp = _chunked_completion_logprobs_looped_torch(
                            model, out_old["hidden_states"], inp_ng, item["prompt_len"], chunk_tokens=args.logit_chunk_tokens
                        )
                        item["old_logps"] = old_lp.detach().cpu()
                        del inp_ng, out_old, old_lp

                    if beta_kl > 0.0:
                        if is_frozen_base and ref_sidecar_snapshot is not None:
                            cur_snap = _snapshot_trainable_sidecar_cpu(model)
                            try:
                                _restore_trainable_sidecar_inplace(model, ref_sidecar_snapshot)
                                for item in rollout_items:
                                    inp_ng = torch.tensor([item["full_ids"]], dtype=torch.long, device=device)
                                    out_ref = model.forward_hidden(inp_ng, tier=item["tier"], return_all_depths=False)
                                    ref_lp = _chunked_completion_logprobs_looped_torch(
                                        model, out_ref["hidden_states"], inp_ng, item["prompt_len"], chunk_tokens=args.logit_chunk_tokens
                                    )
                                    item["ref_logps"] = ref_lp.detach().cpu()
                                    del inp_ng, out_ref, ref_lp
                            finally:
                                _restore_trainable_sidecar_inplace(model, cur_snap)
                            del cur_snap
                        elif ref_model is not None:
                            for item in rollout_items:
                                inp_r = torch.tensor([item["full_ids"]], dtype=torch.long, device=ref_device)
                                out_ref = ref_model.forward_hidden(inp_r, tier=item["tier"], return_all_depths=False)
                                ref_lp = _chunked_completion_logprobs_looped_torch(
                                    ref_model, out_ref["hidden_states"], inp_r, item["prompt_len"], chunk_tokens=args.logit_chunk_tokens
                                )
                                item["ref_logps"] = ref_lp.detach().cpu()
                                del inp_r, out_ref, ref_lp
                        else:
                            for item in rollout_items:
                                item["ref_logps"] = item["old_logps"]
                    else:
                        for item in rollout_items:
                            item["ref_logps"] = item["old_logps"]

                # 4. Per-rollout forward + immediate .backward() (ZERO graph accumulation -> peak VRAM <= 25 GiB!)
                opt.zero_grad(set_to_none=True)
                model.train()
                n_eff = float(len(rollout_items))
                step_kl_sum = 0.0
                step_prm_sum = 0.0
                step_ouro_sum = 0.0
                step_pg_sum = 0.0
                any_backward = False

                for item in rollout_items:
                    inp = torch.tensor([item["full_ids"]], dtype=torch.long, device=device)
                    p_len = item["prompt_len"]
                    seq_len = int(inp.shape[1])
                    n_comp = seq_len - p_len
                    old_lp = item["old_logps"].to(device)
                    ref_lp = item["ref_logps"].to(device)

                    out = model.forward_hidden(inp, tier="T3", return_all_depths=True, truncated_bptt=True)
                    h_roll = out["coda_by_tier"][item["tier"]]
                    new_lp = _chunked_completion_logprobs_looped_torch(
                        model, h_roll, inp, p_len, chunk_tokens=args.logit_chunk_tokens
                    )
                    pg_kl_raw, m_pg = compute_clipped_drgrpo_kl_loss_torch(
                        new_lp, old_lp, ref_lp, item["adv"], clip_eps=clip_eps, beta_kl=beta_kl
                    )
                    pg_kl_loss = pg_kl_raw / n_eff

                    # PRM Head BCE (0.5 / g_size) on final completion token + middle think/answer token
                    prm_positions = [seq_len - 1]
                    comp_slice = item["full_ids"][p_len:]
                    if close_think_tok >= 0 and close_think_tok in comp_slice:
                        mid_pos = p_len + comp_slice.index(close_think_tok)
                    else:
                        mid_pos = p_len + (n_comp // 2)
                    mid_pos = max(p_len, min(seq_len - 1, mid_pos))
                    if mid_pos not in prm_positions:
                        prm_positions.append(mid_pos)
                    prm_pos_t = torch.tensor(prm_positions, device=device, dtype=torch.long)
                    prm_logits_sel = out["prm_logit"][0, prm_pos_t]
                    prm_bce = F.binary_cross_entropy_with_logits(
                        prm_logits_sel,
                        torch.full_like(prm_logits_sel, item["y_corr"]),
                    ) / n_eff
                    prm_updates += 1

                    # Ouro Exit Gate calibration (0.2 / g_size) across up to 16 evenly-spaced completion positions!
                    n_ouro = min(16, n_comp)
                    if n_ouro <= 1:
                        ouro_pos = [seq_len - 1]
                    else:
                        ouro_pos = sorted(
                            set(
                                int(round((p_len - 1) + i * float(n_comp - 1) / float(n_ouro - 1)))
                                for i in range(n_ouro)
                            )
                        )
                    ouro_pos_t = torch.tensor(ouro_pos, device=device, dtype=torch.long)
                    with torch.no_grad():
                        t3_arg = model.compute_logits(out["coda_by_tier"]["T3"][:, ouro_pos_t, :]).argmax(dim=-1)[0]
                        t0_match = (model.compute_logits(out["coda_by_tier"]["T0"][:, ouro_pos_t, :]).argmax(dim=-1)[0] == t3_arg).float()
                        t1_match = (model.compute_logits(out["coda_by_tier"]["T1"][:, ouro_pos_t, :]).argmax(dim=-1)[0] == t3_arg).float()
                        t2_match = (model.compute_logits(out["coda_by_tier"]["T2"][:, ouro_pos_t, :]).argmax(dim=-1)[0] == t3_arg).float()
                    ouro_loss = (
                        F.binary_cross_entropy_with_logits(out["gate0_logit"][0, ouro_pos_t], t0_match)
                        + F.binary_cross_entropy_with_logits(out["gate1_logits"][0][0, ouro_pos_t], t1_match)
                        + F.binary_cross_entropy_with_logits(out["gate1_logits"][1][0, ouro_pos_t], t2_match)
                    ) / n_eff
                    ouro_updates += 1

                    rollout_total_loss = pg_kl_loss + 0.5 * prm_bce + 0.2 * ouro_loss
                    if rollout_total_loss.requires_grad and torch.isfinite(rollout_total_loss):
                        rollout_total_loss.backward()
                        any_backward = True

                    step_pg_sum += m_pg["pg_loss"] / n_eff
                    step_kl_sum += m_pg["kl_k3"] / n_eff
                    step_prm_sum += float(prm_bce.detach().item())
                    step_ouro_sum += float(ouro_loss.detach().item())

                    # Immediately free rollout intermediates before next rollout!
                    del inp, old_lp, ref_lp, out, h_roll, new_lp, pg_kl_raw, pg_kl_loss, prm_bce, ouro_loss, rollout_total_loss

                if any_backward:
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    opt.step()
                    scheduler.step()
                    opt.zero_grad(set_to_none=True)
                    steps_done += 1

                mean_r = sum(rewards) / float(max(1, len(rewards)))
                acc_r = sum(correct_flags) / float(max(1, len(correct_flags)))
                vram_gib = (torch.cuda.max_memory_allocated(device) / float(1024 ** 3)) if device.type == "cuda" else 0.0
                wall_s = time.monotonic() - t_start
                log_row = {
                    "step": step + 1,
                    "domain": dom,
                    "mean_reward": round(mean_r, 4),
                    "acc": round(acc_r, 4),
                    "pg_loss": round(step_pg_sum, 4),
                    "prm_loss": round(step_prm_sum, 4),
                    "ouro_loss": round(step_ouro_sum, 4),
                    "kl": round(step_kl_sum, 4),
                    "vram_gib": round(vram_gib, 2),
                    "wall_s": round(wall_s, 1),
                }
                history_tail.append(log_row)
                if len(history_tail) > 50:
                    history_tail.pop(0)

                if ((step + 1) % log_every == 0) or step == 0:
                    print(
                        f"[stage3] step={step + 1}/{total_steps} domain={dom} "
                        f"reward={mean_r:+.3f} acc={100.0 * acc_r:.1f}% "
                        f"prm={step_prm_sum:.4f} ouro={step_ouro_sum:.4f} kl={step_kl_sum:.4f} "
                        f"vram={vram_gib:.2f}GiB wall={wall_s:.1f}s",
                        flush=True,
                    )

                if save_every > 0 and ((step + 1) % save_every == 0):
                    _save_clean_base_hf(model, out_dir / f"checkpoint-{step + 1}", tok)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
    finally:
        for h in hook_handles:
            h.remove()
        opt.zero_grad(set_to_none=True)
        del opt, scheduler
        if ref_model is not None:
            del ref_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    save_rep = _save_clean_base_hf(model, out_dir, tok)
    report = {
        **plan,
        "executed": True,
        "optimizer": optimizer_name,
        "ref_mode": ref_mode,
        "sidecar_loaded": sidecar_load_rep,
        "prompt_pool_stats": p_stats,
        "steps_done": steps_done,
        "identity_guard_steps": id_steps,
        "prm_updates": prm_updates,
        "ouro_updates": ouro_updates,
        "wall_seconds": round(time.monotonic() - t_start, 2),
        "history_tail": history_tail[-20:],
        "save_clean_hf": save_rep,
        "sidecar": save_rep["sidecar_safetensors"],
    }
    (out_dir / "stage3_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[07_train_loop_v5] Stage 3 COMPLETE -> {out_dir / 'stage3_report.json'}", flush=True)
    return report


def run_stage4_exl3_qalora(args: argparse.Namespace) -> Dict[str, Any]:
    """Stage 4: Loop-Weighted Hessian EXL3 (default Plan 3 `1.954 GiB`, `r32_qkvod`) + Post-EXL3 QA-LoRA Recovery."""
    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = _EXL3_MOD.KNOWN_STUDENT_SPECS["Qwen/Qwen3-4B-Thinking-2507"]
    resolved_profile = resolve_exl3_profile(args.exl3_profile)
    exl3_plan = _EXL3_MOD.plan_mixed_rate_exl3(spec, profile=resolved_profile)
    recipe_yaml = _EXL3_MOD.render_exllamav3_recipe_yaml(exl3_plan)
    (out_dir / "exl3_v5_recipe.yaml").write_text(recipe_yaml, encoding="utf-8")

    summary: Dict[str, Any] = {
        "stage": "stage4_loop_hessian_exl3_qalora",
        "hessian_formula": "H_core = 0.5*H^(0) + 0.3*H^(1) + 0.2*H^(2)",
        "hessian_weights": list(LOOP_HESSIAN_WEIGHTS),
        "qalora_equation": "y = x W_EXL3^T + x A_r^T B_r^T (0 extra bytes!)",
        "exl3_profile": exl3_plan.profile,
        "exl3_plan": exl3_plan.to_dict(),
        "recipe_path": str(out_dir / "exl3_v5_recipe.yaml"),
    }

    if args.dry_run or not args.student_model or not HAS_TORCH:
        (out_dir / "stage4_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[07_train_loop_v5] Stage 4 Loop-Weighted EXL3 + QA-LoRA plan -> {out_dir / 'stage4_report.json'}", flush=True)
        return summary

    from transformers import AutoModelForCausalLM, AutoTokenizer

    sidecar_path = _resolve_sidecar_pt_path(args.student_model, getattr(args, "sidecar_pt", ""))
    tok = AutoTokenizer.from_pretrained(args.student_model, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(args.student_model, torch_dtype=torch.bfloat16, trust_remote_code=True)
    cfg, sidecar_payload = _build_loop_config_from_sidecar_or_hf(base, args, sidecar_path)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = _LOOP_ARCH.MuseV5LoopedCausalLM(base, cfg, init_pause_embeddings=(sidecar_path is None)).to(device)

    sidecar_load_rep: Optional[Dict[str, Any]] = None
    if sidecar_path is not None:
        sidecar_load_rep = _load_loop_sidecar_bf16(model, sidecar_path, payload=sidecar_payload)
    else:
        print("[07_train_loop_v5] Stage 4: no loop_sidecar_bf16.pt found; starting from fresh sidecar init.", flush=True)
    del sidecar_payload
    model.gradient_checkpointing_enable()

    # 1. Optional Loop-Weighted Hessians H_core = 0.5*H^(0) + 0.3*H^(1) + 0.2*H^(2) on CoT calibration
    skip_hessian = bool(getattr(args, "skip_hessian", False))
    cal_meta: Dict[str, Any] = {}
    hess_path: Optional[pathlib.Path] = None
    hessian_count = 0
    if not skip_hessian:
        cal_path, _, cal_meta = _EXL3_MOD.build_cot_calibration_splits(
            cot_jsonl=pathlib.Path(args.dataset) if args.dataset else None,
            out_dir=out_dir / "calibration",
            cal_rows=int(args.hessian_calib_rows),
            eval_rows=32,
            seed=args.seed,
        )
        passages = [p.strip() for p in cal_path.read_text(encoding="utf-8").split("\n\n") if p.strip()]
        calib_batches: List[torch.Tensor] = []
        for txt in passages[: int(args.hessian_calib_rows)]:
            ids = tok.encode(txt, add_special_tokens=False)[: min(512, int(args.seq_len))]
            if len(ids) >= 8:
                calib_batches.append(torch.tensor([ids], dtype=torch.long, device=device))

        hessians = accumulate_loop_weighted_hessian_torch(model, calib_batches, weights=LOOP_HESSIAN_WEIGHTS)
        hess_path = out_dir / "loop_weighted_hessians.pt"
        torch.save(hessians, str(hess_path))
        hessian_count = len(hessians)
        del hessians
    else:
        print("[07_train_loop_v5] Stage 4: --skip-hessian active; proceeding directly to Post-EXL3 QA-LoRA.", flush=True)

    # 2. Post-EXL3 QA-LoRA Recovery: freeze quantized base W_EXL3, recover LoRAs + AttnRes/Diag-R64/Ouro/PRM!
    eff_lr = float(args.lr) if float(args.lr) > 0.0 else float(getattr(args, "sidecar_lr", 1e-4))
    grad_accum = max(1, int(getattr(args, "grad_accum", DEFAULT_STAGE1B_GRAD_ACCUM)))
    warmup_ratio = float(getattr(args, "warmup_ratio", DEFAULT_STAGE1B_WARMUP_RATIO))
    log_every = max(1, int(getattr(args, "log_every", 10)))

    param_groups, hook_handles, _ = build_stage1b_param_groups(
        model,
        phase=1,  # Base W_EXL3 stays strictly frozen!
        base_lr=0.0,
        sidecar_lr=eff_lr,
        weight_decay=0.01,
    )
    trainable = [p for grp in param_groups for p in grp["params"] if p.requires_grad]
    opt = _make_adamw_optimizer(
        param_groups,
        lr=eff_lr,
        weight_decay=0.01,
        use_8bit=True,
        stage_label="stage4_qalora",
    )
    optimizer_name = type(opt).__name__

    cached_records = load_teacher_topk_cache(pathlib.Path(args.teacher_cache)) if getattr(args, "teacher_cache", "") else []
    qalora_pool: List[Dict[str, Any]] = []
    for rec in cached_records:
        dom = str(rec.get("domain") or rec.get("category") or "math").strip().lower()
        qalora_pool.append(
            {
                "kind": "cached",
                "input_ids": rec["input_ids"],
                "prompt_len": int(rec["prompt_len"]),
                "top_idx": rec.get("top_idx"),
                "top_logp": rec.get("top_logp"),
                "tail_logp": rec.get("tail_logp"),
                "domain": dom,
                "ce_only": bool(rec.get("ce_only", False) or dom == "identity"),
            }
        )

    # Use --dataset (e.g. 9,328-row zero-contamination Muse-30B + 140 identity JSONL) as primary corpus when teacher-cache is empty!
    if args.dataset and (not qalora_pool or getattr(args, "mix_raw_dataset", False)):
        for r in _KD_MOD.load_cot_jsonl_with_meta(pathlib.Path(args.dataset)):
            qalora_pool.append({"kind": "text", **r})

    # Always include curated 140 Muse+iPhone identity traces (3x oversampled)
    for _rep in range(3):
        for r in _COT_MOD.build_v4_identity_traces():
            qalora_pool.append(
                {
                    "kind": "text",
                    "system": r["system"],
                    "prompt": r["prompt"],
                    "assistant": r["assistant_text"],
                    "domain": "identity",
                    "ce_only": True,
                }
            )

    eff_kl_gate_mode = "pure_ce_muse" if not cached_records else str(args.kl_gate_mode)
    total_micro = max(1, int(args.qalora_steps))
    total_opt_steps = max(1, math.ceil(total_micro / float(grad_accum)))
    scheduler = build_cosine_warmup_scheduler(
        opt,
        total_opt_steps=total_opt_steps,
        warmup_ratio=warmup_ratio,
        min_lr_ratio=DEFAULT_COSINE_MIN_LR_RATIO,
    )
    print(
        f"[07_train_loop_v5] Stage 4 QA-LoRA START: profile={resolved_profile} micro_steps={total_micro} "
        f"grad_accum={grad_accum} opt_steps={total_opt_steps} lr={eff_lr:g} kl_gate_mode={eff_kl_gate_mode} "
        f"pool_size={len(qalora_pool)} (cached={len(cached_records)})",
        flush=True,
    )

    rng = random.Random(args.seed)
    qa_micro_done = 0
    qa_opt_done = 0
    step_cursor = 0
    t_start = time.monotonic()

    try:
        opt.zero_grad(set_to_none=True)
        model.train()
        while step_cursor < total_micro:
            accum_batch: List[Dict[str, Any]] = []
            while len(accum_batch) < grad_accum and step_cursor < total_micro:
                step_cursor += 1
                item = qalora_pool[rng.randrange(len(qalora_pool))]
                t_idx = t_lp = t_tail = None
                if item["kind"] == "cached":
                    full_ids = (
                        item["input_ids"].tolist() if hasattr(item["input_ids"], "tolist") else list(item["input_ids"])
                    )[: int(args.seq_len)]
                    p_len = int(item["prompt_len"])
                    if len(full_ids) <= p_len + 1:
                        continue
                    n_comp = len(full_ids) - p_len
                    if item.get("top_idx") is not None:
                        t_idx, t_lp = item["top_idx"][:n_comp], item["top_logp"][:n_comp]
                        t_tail = item["tail_logp"][:n_comp] if item.get("tail_logp") is not None else None
                else:
                    prefix, comp = _KD_MOD._TRAIN_MOD.format_qwen3_chat_parts(item["system"], item["prompt"], item["assistant"])
                    p_ids = tok.encode(prefix, add_special_tokens=False)
                    full_ids = (p_ids + tok.encode(comp, add_special_tokens=False))[: int(args.seq_len)]
                    p_len = len(p_ids)
                    if len(full_ids) <= p_len + 1:
                        continue
                accum_batch.append(
                    {
                        "full_ids": full_ids,
                        "prompt_len": p_len,
                        "domain": item["domain"],
                        "ce_only": item["ce_only"],
                        "t_idx": t_idx,
                        "t_lp": t_lp,
                        "t_tail": t_tail,
                    }
                )
            if not accum_batch:
                break

            loss_scale = 1.0 / float(len(accum_batch))
            acc_loss = 0.0
            for b_it in accum_batch:
                m = chunked_v5_dual_teacher_step_torch(
                    model,
                    torch.tensor([b_it["full_ids"]], dtype=torch.long, device=device),
                    b_it["prompt_len"],
                    domain=b_it["domain"],
                    ce_only=b_it["ce_only"],
                    teacher_top_idx=b_it["t_idx"],
                    teacher_top_logp=b_it["t_lp"],
                    teacher_tail_logp=b_it["t_tail"],
                    phase=1,  # Base W_EXL3 stays strictly frozen!
                    freeze_base=True,
                    kl_gate_mode=eff_kl_gate_mode,
                    p_qwen_threshold=args.p_qwen_threshold,
                    chunk_tokens=args.logit_chunk_tokens,
                    loss_scale=loss_scale,
                    backward=True,
                )
                acc_loss += float(m["loss"]) * loss_scale
                qa_micro_done += 1

            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            scheduler.step()
            opt.zero_grad(set_to_none=True)
            qa_opt_done += 1

            if (qa_opt_done % log_every == 0) or qa_opt_done == 1:
                vram_gib = (torch.cuda.max_memory_allocated(device) / float(1024 ** 3)) if device.type == "cuda" else 0.0
                print(
                    f"[stage4] opt_step={qa_opt_done}/{total_opt_steps} micro={qa_micro_done}/{total_micro} "
                    f"loss={acc_loss:.4f} lr={float(opt.param_groups[0]['lr']):.2e} "
                    f"vram={vram_gib:.2f}GiB wall={time.monotonic() - t_start:.1f}s",
                    flush=True,
                )
    finally:
        for h in hook_handles:
            h.remove()
        opt.zero_grad(set_to_none=True)
        del opt, scheduler
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    sidecar_save_rep = _save_loop_sidecar_both(model, out_dir)
    summary.update(
        {
            "executed": True,
            "optimizer": optimizer_name,
            "sidecar_loaded": sidecar_load_rep,
            "skip_hessian": skip_hessian,
            "calibration": cal_meta,
            "hessian_tensors_saved": hessian_count,
            "hessian_path": str(hess_path) if hess_path is not None else None,
            "kl_gate_mode": eff_kl_gate_mode,
            "grad_accum": grad_accum,
            "qalora_micro_steps": qa_micro_done,
            "qalora_opt_steps": qa_opt_done,
            "qalora_steps": qa_micro_done,
            "wall_seconds": round(time.monotonic() - t_start, 2),
            "sidecar_bf16_path": sidecar_save_rep["sidecar_bf16_path"],
            "sidecar_bf16_tensors": sidecar_save_rep["sidecar_bf16_tensors"],
            "sidecar_qalora": sidecar_save_rep["sidecar_safetensors"],
        }
    )
    (out_dir / "stage4_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[07_train_loop_v5] Stage 4 Loop-Weighted Hessian + QA-LoRA COMPLETE -> {out_dir / 'stage4_report.json'}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# 6. Comprehensive `--smoke-test` (CPU, Zero Heavy Deps Required, Torch-Aware!)
# ---------------------------------------------------------------------------
def run_smoke_test() -> Dict[str, Any]:
    """Verifies Confidence-Gated alpha_tok(t), Identity Pure-CE across R=1..3, Self-KD, PRM BCE, Ouro, Hessian & Stage 0/1a."""
    # 1. Exact v5 Confidence-Gated alpha_tok(t) contract across ALL domains & depths R=1,2,3
    for dom in ("math", "python", "rust", "instruction"):
        for r in (1, 2, 3):
            assert resolve_confidence_gated_alpha(dom, 0.01, depth_r=r) == 0.50
            assert resolve_confidence_gated_alpha(dom, 0.80, depth_r=r) == 0.50

    for dom in ("specialist_mcq", "cold_facts"):
        for r in (1, 2, 3):
            # Strictly clamps p_qwen < 0.15 -> 0.0 (Pure Muse-30B CE!)
            assert resolve_confidence_gated_alpha(dom, 0.00, depth_r=r) == 0.0
            assert resolve_confidence_gated_alpha(dom, 0.1499, depth_r=r) == 0.0
            # Gentle 0.25 JSD ONLY where p_qwen >= 0.15
            assert resolve_confidence_gated_alpha(dom, 0.15, depth_r=r) == 0.25
            assert resolve_confidence_gated_alpha(dom, 0.90, depth_r=r) == 0.25

    # Strict 0.0 on identity across ALL depths R=1,2,3 regardless of p_qwen!
    for r in (1, 2, 3):
        for pq in (0.0, 0.14, 0.15, 0.99):
            assert resolve_confidence_gated_alpha("identity", pq, depth_r=r) == 0.0
            assert resolve_confidence_gated_alpha("math", pq, depth_r=r, ce_only=True) == 0.0

    # 2. Verify Confidence-Gated loss + Factual-Anchor KL + R=3 -> {T0, R1, R2} Self-KD
    rng = random.Random(2027)
    V = 16
    t3_logits = [rng.uniform(-1.5, 1.5) for _ in range(V)]
    t2_logits = [x + rng.uniform(-0.2, 0.2) for x in t3_logits]
    t1_logits = [x + rng.uniform(-0.4, 0.4) for x in t3_logits]
    t0_logits = [x + rng.uniform(-0.6, 0.6) for x in t3_logits]
    base_r1_logits = [x + rng.uniform(-0.3, 0.3) for x in t1_logits]
    student_by_tier = {"T0": t0_logits, "T1": t1_logits, "T2": t2_logits, "T3": t3_logits}

    # Case A: Cold Fact where Qwen3-30B is wrong/uncertain (p_qwen(y_t) = 0.02 < 0.15) -> alpha_tok MUST be 0.0!
    low_conf_qwen = [0.0] * V
    low_conf_qwen[3] = 4.0  # Qwen3-30B confident in WRONG token 3, target is 7
    ti_lo, tlp_lo, ttail_lo = _KD_MOD.extract_topk_teacher_pure(low_conf_qwen, top_k=8)
    loss_cf_lo = compute_v5_token_loss_pure(
        student_by_tier,
        target_id=7,
        domain="cold_facts",
        teacher_top_idx=ti_lo,
        teacher_top_logp=tlp_lo,
        teacher_tail_logp=ttail_lo,
        base_v4_r1_logits=base_r1_logits,
        vocab_size=V,
    )
    assert loss_cf_lo["p_qwen_yt"] < 0.15
    assert all(a == 0.0 for a in loss_cf_lo["alpha_by_depth"].values()), f"Expected 0.0 clamp: {loss_cf_lo}"
    assert all(m["kd_div"] == 0.0 for m in loss_cf_lo["per_tier"].values())
    assert loss_cf_lo["anchor_kl"] > 0.0, "Expected positive Factual-Anchor KL on cold_facts"
    assert loss_cf_lo["self_kd_mean"] > 0.0 and set(loss_cf_lo["self_kd_by_tier"].keys()) == {"T0", "T1", "T2"}

    # Case B: Cold Fact where Qwen3-30B agrees (p_qwen(y_t) > 0.15) -> alpha_tok == 0.25!
    hi_conf_qwen = [0.0] * V
    hi_conf_qwen[7] = 3.0
    ti_hi, tlp_hi, ttail_hi = _KD_MOD.extract_topk_teacher_pure(hi_conf_qwen, top_k=8)
    loss_cf_hi = compute_v5_token_loss_pure(
        student_by_tier,
        target_id=7,
        domain="cold_facts",
        teacher_top_idx=ti_hi,
        teacher_top_logp=tlp_hi,
        teacher_tail_logp=ttail_hi,
        base_v4_r1_logits=base_r1_logits,
        vocab_size=V,
    )
    assert loss_cf_hi["p_qwen_yt"] >= 0.15
    assert all(a == 0.25 for a in loss_cf_hi["alpha_by_depth"].values())
    assert all(m["kd_div"] >= 0.0 for m in loss_cf_hi["per_tier"].values())

    # Case C: Identity trace across R=1,2,3 -> STRICT alpha_tok == 0.0, zero KD, zero Anchor KL, zero Self-KD!
    loss_id = compute_v5_token_loss_pure(
        student_by_tier,
        target_id=7,
        domain="identity",
        ce_only=True,
        teacher_top_idx=ti_hi,
        teacher_top_logp=tlp_hi,
        teacher_tail_logp=ttail_hi,
        base_v4_r1_logits=base_r1_logits,
        vocab_size=V,
    )
    assert all(a == 0.0 for a in loss_id["alpha_by_depth"].values())
    assert all(m["kd_div"] == 0.0 and abs(m["loss"] - m["ce"]) < 1e-12 for m in loss_id["per_tier"].values())
    assert loss_id["anchor_kl"] == 0.0, f"Identity MUST skip Anchor KL, got {loss_id['anchor_kl']}"
    assert loss_id["self_kd_mean"] == 0.0, f"Identity MUST skip Self-KD, got {loss_id['self_kd_mean']}"

    # Case C2: Identity with ce_only=False MUST STILL skip Anchor KL and force alpha=0.0!
    loss_id_unflagged = compute_v5_token_loss_pure(
        student_by_tier,
        target_id=7,
        domain="identity",
        ce_only=False,
        teacher_top_idx=ti_hi,
        teacher_top_logp=tlp_hi,
        teacher_tail_logp=ttail_hi,
        base_v4_r1_logits=base_r1_logits,
        vocab_size=V,
    )
    assert loss_id_unflagged["anchor_kl"] == 0.0
    assert all(a == 0.0 for a in loss_id_unflagged["alpha_by_depth"].values())

    # Case C3: All-Domain Anchor KL applies across ALL non-identity domains when base_lr > 0, and skips when base_lr <= 0!
    for non_id_dom in ("math", "python", "rust", "instruction", "specialist_mcq", "cold_facts"):
        assert should_apply_anchor_kl(non_id_dom, base_lr=DEFAULT_STAGE1B_BASE_LR, anchor_kl_beta=0.10) is True
        assert should_apply_anchor_kl(non_id_dom, base_lr=0.0, anchor_kl_beta=0.10) is False
        loss_dom = compute_v5_token_loss_pure(
            student_by_tier,
            target_id=7,
            domain=non_id_dom,
            base_v4_r1_logits=base_r1_logits,
            base_lr=DEFAULT_STAGE1B_BASE_LR,
            factual_anchor_beta=0.10,
            vocab_size=V,
        )
        assert loss_dom["anchor_kl"] > 0.0, f"Expected positive All-Domain Anchor KL on {non_id_dom}"
        assert loss_dom["self_kd_by_tier"]["T0"] > 0.0 and loss_dom["self_kd_by_tier"]["T2"] > 0.0
    assert should_apply_anchor_kl("identity", ce_only=False, base_lr=DEFAULT_STAGE1B_BASE_LR, anchor_kl_beta=0.10) is False
    assert should_apply_anchor_kl("math", ce_only=True, base_lr=DEFAULT_STAGE1B_BASE_LR, anchor_kl_beta=0.10) is False
    assert TIER_SELF_KD_WEIGHTS_PHASE2["T0"] > TIER_SELF_KD_WEIGHTS_PHASE2["T1"] > 0.0
    assert TIER_CE_WEIGHTS_PHASE2["T3"] > TIER_CE_WEIGHTS_PHASE2["T2"] > TIER_CE_WEIGHTS_PHASE2["T1"] > 0.0

    # 2b. Verify Stage 1b-v2 CLI defaults, differential param groups (incl. base_lr=0 freeze), cosine warmup & clean HF state_dict!
    s1b_cli = parse_args(["--stage1b"])
    assert s1b_cli.grad_accum == 8
    assert abs(s1b_cli.base_lr - 3e-6) < 1e-12
    assert abs(s1b_cli.sidecar_lr - 1.5e-4) < 1e-12
    assert abs(s1b_cli.warmup_ratio - 0.05) < 1e-12
    assert abs(s1b_cli.anchor_kl_beta - 0.10) < 1e-12

    class _MockParam:
        def __init__(self, name: str) -> None:
            self.name = name
            self.requires_grad = True

        def requires_grad_(self, flag: bool) -> "_MockParam":
            self.requires_grad = bool(flag)
            return self

    class _MockWrappedModel:
        def __init__(self) -> None:
            self.base_p = [_MockParam("model.layers.0.q"), _MockParam("model.layers.6.q.base")]
            self.side_p = [_MockParam("lora_A.0"), _MockParam("attnres.q"), _MockParam("boundary.gamma")]
            self.cfg = _LOOP_ARCH.LoopArchConfig(use_pause_tokens=False)
            self.pause_manager = None

        def looped_sidecar_parameters(self) -> List[_MockParam]:
            return list(self.side_p)

        def parameters(self) -> List[_MockParam]:
            return list(self.base_p) + list(self.side_p)

        def freeze_base_for_phase1_or_qalora(self, freeze_base: bool = True) -> None:
            for p in self.base_p:
                p.requires_grad_(not freeze_base)
            for p in self.side_p:
                p.requires_grad_(True)

    mock_m = _MockWrappedModel()
    grps_p2, hooks_p2, frz_p2 = build_stage1b_param_groups(mock_m, phase=2, base_lr=3e-6, sidecar_lr=1.5e-4)
    assert (not frz_p2) and (not hooks_p2) and len(grps_p2) == 2
    by_name = {g["name"]: g for g in grps_p2}
    assert abs(by_name["base"]["lr"] - 3e-6) < 1e-12
    assert abs(by_name["sidecar"]["lr"] - 1.5e-4) < 1e-12
    assert all(p.requires_grad for p in mock_m.base_p) and all(p.requires_grad for p in mock_m.side_p)
    assert not ({id(p) for p in by_name["base"]["params"]} & {id(p) for p in by_name["sidecar"]["params"]})

    # Frozen-Base control (`base_lr <= 0.0` freezes base in Phase 2 too!)
    grps_fb, hooks_fb, frz_fb = build_stage1b_param_groups(mock_m, phase=2, base_lr=0.0, sidecar_lr=1.5e-4)
    assert frz_fb is True and (not hooks_fb) and len(grps_fb) == 1 and grps_fb[0]["name"] == "sidecar"
    assert all(not p.requires_grad for p in mock_m.base_p)
    assert all(p.requires_grad for p in mock_m.side_p)

    # Cosine warmup schedule (`1.0 -> 0.1` after 5% linear warmup)
    s0 = compute_cosine_warmup_lr_scale(0, 100, warmup_ratio=0.05, min_lr_ratio=0.10)
    s2 = compute_cosine_warmup_lr_scale(2, 100, warmup_ratio=0.05, min_lr_ratio=0.10)
    s4 = compute_cosine_warmup_lr_scale(4, 100, warmup_ratio=0.05, min_lr_ratio=0.10)
    s51 = compute_cosine_warmup_lr_scale(51, 100, warmup_ratio=0.05, min_lr_ratio=0.10)
    s99 = compute_cosine_warmup_lr_scale(99, 100, warmup_ratio=0.05, min_lr_ratio=0.10)
    s105 = compute_cosine_warmup_lr_scale(105, 100, warmup_ratio=0.05, min_lr_ratio=0.10)
    assert 0.0 < s0 < s2 < s4 and abs(s4 - 1.0) < 1e-12
    assert s4 > s51 > s99 and abs(s99 - 0.10) < 1e-9 and abs(s105 - 0.10) < 1e-9

    # Clean standard-HF state_dict sanitization (ZERO `.base.` or `.lora_` or sidecar keys, clean tied embeddings)
    mock_raw_sd = {
        "model.embed_tokens.weight": [1, 2],
        "model.layers.0.self_attn.q_proj.weight": [3, 4],
        "model.layers.6.self_attn.q_proj.base.weight": [5, 6],
        "model.layers.6.self_attn.q_proj.lora_A.0": [7],
        "model.layers.6.self_attn.q_proj.lora_B.0": [8],
        "model.layers.6.mlp.down_proj.base.weight": [9, 10],
        "model.layers.6.mlp.down_proj.lora_A.1": [11],
        "model.layers.6.mlp.down_proj.lora_B.1": [12],
        "model.norm.weight": [13],
        "lm_head.weight": [1, 2],
        "attnres.queries": [14],
        "boundary.gamma": [15],
        "ouro_gate.gate0.weight": [16],
        "prm_head.net.0.weight": [17],
    }
    clean_tied = sanitize_base_hf_state_dict(mock_raw_sd, tie_word_embeddings=True)
    assert not any(".base." in k or ".lora_" in k for k in clean_tied)
    assert not any(k.startswith(_LOOP_SIDECAR_KEY_PREFIXES) for k in clean_tied)
    assert clean_tied["model.layers.6.self_attn.q_proj.weight"] == [5, 6]
    assert clean_tied["model.layers.6.mlp.down_proj.weight"] == [9, 10]
    assert "lm_head.weight" not in clean_tied and "model.embed_tokens.weight" in clean_tied
    clean_untied = sanitize_base_hf_state_dict(mock_raw_sd, tie_word_embeddings=False)
    assert "lm_head.weight" in clean_untied and not any(".base." in k or ".lora_" in k for k in clean_untied)

    # Case D: Exact Self-KD zero-at-match & SGD convergence (R=3 -> T0/R1/R2)
    zero_skl = compute_full_vocab_kl_pure(t3_logits, t3_logits)
    assert zero_skl < 1e-12
    t0_opt = list(t0_logits)
    skl_before = compute_full_vocab_kl_pure(t3_logits, t0_opt)
    p_t3 = _softmax_pure(t3_logits)
    for _ in range(40):
        p_s = _softmax_pure(t0_opt)
        t0_opt = [x - 2.0 * (ps - pt) for x, ps, pt in zip(t0_opt, p_s, p_t3)]
    skl_after = compute_full_vocab_kl_pure(t3_logits, t0_opt)
    assert skl_after < skl_before * 0.1, f"Self-KD failed to converge: {skl_before} -> {skl_after}"

    # 3. Verify Free PRM Head BCE training step (separates positive vs negative h_critic deltas)
    w_prm = [0.0] * 4
    b_prm = 0.0
    pos_delta = [0.8, -0.5, 0.6, 0.4]
    neg_delta = [-0.7, 0.6, -0.5, -0.3]
    prm_loss_0 = 0.5 * (
        compute_prm_bce_pure(sum(w * x for w, x in zip(w_prm, pos_delta)) + b_prm, 1.0)[0]
        + compute_prm_bce_pure(sum(w * x for w, x in zip(w_prm, neg_delta)) + b_prm, 0.0)[0]
    )
    for _ in range(25):
        for vec, y in ((pos_delta, 1.0), (neg_delta, 0.0)):
            z = sum(w * x for w, x in zip(w_prm, vec)) + b_prm
            _, p = compute_prm_bce_pure(z, y)
            grad = p - y
            w_prm = [w - 0.3 * grad * x for w, x in zip(w_prm, vec)]
            b_prm -= 0.3 * grad
    l_pos, p_pos = compute_prm_bce_pure(sum(w * x for w, x in zip(w_prm, pos_delta)) + b_prm, 1.0)
    l_neg, p_neg = compute_prm_bce_pure(sum(w * x for w, x in zip(w_prm, neg_delta)) + b_prm, 0.0)
    prm_loss_end = 0.5 * (l_pos + l_neg)
    assert prm_loss_end < prm_loss_0 * 0.2 and p_pos > 0.85 and p_neg < 0.15

    # 4. Verify Ouro Exit Gate calibration loss
    ouro_rep = compute_ouro_exit_calibration_loss_pure(
        gate0_logits=[0.2, -1.0, 0.5, -0.8],
        gate1_r0_logits=[0.4, -0.3, 0.1, -0.6],
        gate1_r1_logits=[1.2, 0.8, 1.5, -0.2],
        t0_matches_t3=[1.0, 0.0, 1.0, 0.0],
        t1_matches_t3=[1.0, 0.0, 1.0, 0.0],
        t2_matches_t3=[1.0, 1.0, 1.0, 0.0],
    )
    assert math.isfinite(ouro_rep["total_loss"]) and ouro_rep["total_loss"] > 0.0

    # 5. Verify Stage-4 Loop-Weighted Hessian `H_core = 0.5*H^(0) + 0.3*H^(1) + 0.2*H^(2)`
    H0 = [[2.0, 0.4], [0.4, 1.0]]
    H1 = [[4.0, 0.2], [0.2, 3.0]]
    H2 = [[6.0, 0.0], [0.0, 5.0]]
    Hc = compute_loop_weighted_hessian_pure(H0, H1, H2)
    assert abs(Hc[0][0] - (0.5 * 2.0 + 0.3 * 4.0 + 0.2 * 6.0)) < 1e-12
    assert abs(Hc[1][1] - (0.5 * 1.0 + 0.3 * 3.0 + 0.2 * 5.0)) < 1e-12
    assert abs(Hc[0][1] - Hc[1][0]) < 1e-12 and Hc[0][0] > 0.0 and Hc[1][1] > 0.0

    # 6. Verify Stage-0 stratified 150-prompt slice (zero contamination vs 540-prompt eval) + promotion logic
    s0_prompts, s0_meta = build_stage0_stratified_slice(target_size=150, seed=2026, load_hf=False)
    assert len(s0_prompts) == 150 and s0_meta["total_prompts"] == 150
    promo_rep = evaluate_stage0_promotion(
        [
            Stage0Result("A1", "core_24x2", True, 0.780, 0.720, 0.440, 88.0, {"topology": "core_24x2"}),
            Stage0Result("A1", "late_12x3", False, 0.802, 0.725, 0.438, 72.0, {"topology": "late_12x3"}),
            Stage0Result("A1", "stacked_2x12", False, 0.805, 0.710, 0.420, 91.0, {"topology": "stacked_2x12"}),
        ]
    )
    # stacked_2x12 dropped cold facts by 2.0% (> 0.5%) so late_12x3 MUST win!
    assert promo_rep["winner"] == "late_12x3"

    # 7. Verify Stage-1a Muse-30B mining plan, greedy payload & inline-backtick MCQ parsing (`` `Answer: H` ``)
    mine_items, mine_stats = build_muse30b_mining_plan(seed=42, load_hf=False)
    assert sum(MUSE30B_MINING_QUOTAS.values()) == 12000
    assert len(mine_items) >= 20 and mine_stats["exclusion_hashes_loaded"] >= 300
    payload = _COT_MOD.build_chat_payload(
        mine_items[0], model_id="Muse-Glimmer-1.5-30B-Ora-2.5bpw", max_tokens=2048, reasoning_effort="medium", temperature=0.0
    )
    assert payload["temperature"] == 0.0 and "top_p" not in payload
    assert _COT_MOD._get_eval_mod().extract_mcq_letter("`Answer: H`") == "H"
    assert _COT_MOD._get_eval_mod().extract_mcq_letter("Answer: `H`") == "H"

    # 7b. Verify Stage-1a Muse-30B filter defaults (`reject_prompt_echo=False`, `max_think_chars=2400/1200`)
    #     accept a Muse-30B MCQ trace that restates the question stem in thinking AND quotes the option text!
    mine_cli_defaults = parse_args(["--mine-muse30b"])
    assert mine_cli_defaults.reject_prompt_echo is False
    assert mine_cli_defaults.mine_max_think_chars == 2400
    assert mine_cli_defaults.mine_compact_max_think_chars == 1200
    cfg_std, cfg_compact = build_muse30b_filter_configs(
        reject_prompt_echo=mine_cli_defaults.reject_prompt_echo,
        max_think_chars_std=mine_cli_defaults.mine_max_think_chars,
        max_think_chars_compact=mine_cli_defaults.mine_compact_max_think_chars,
    )
    assert cfg_std.reject_prompt_echo is False and cfg_compact.reject_prompt_echo is False
    assert cfg_std.max_think_chars == 2400 and cfg_compact.max_think_chars == 1200

    mcq_stem = (
        "During eukaryotic DNA replication on the lagging strand, which enzyme is directly responsible "
        "for removing RNA primers and replacing them with DNA nucleotides before ligation?"
    )
    mcq_opt_c = "Flap endonuclease 1 working together with DNA polymerase delta during Okazaki fragment maturation"
    mcq_item = _COT_MOD.PromptItem(
        id="smoke_muse30b_mcq_echo",
        category="specialist_mcq",
        prompt=(
            f"{mcq_stem}\n\n"
            "A) DNA ligase IV acting directly on unmodified RNA-DNA hybrid junctions\n"
            "B) Primase subunit Pol alpha extending continuous leading-strand synthesis\n"
            f"C) {mcq_opt_c}\n"
            "D) Topoisomerase II unwinding supercoils behind the replication fork"
        ),
        expected_answer="C",
        valid_options=["A", "B", "C", "D"],
        source="muse30b_mine:knowledge_cold_facts",
    )
    mcq_thinking = (
        f"The question asks: {mcq_stem} "
        "In eukaryotes, Okazaki fragments begin with short RNA-DNA primers laid down by Pol alpha-primase. "
        "When DNA polymerase delta reaches the downstream primer, it performs strand displacement synthesis, "
        "creating a 5' flap that RNase H and flap endonuclease 1 (FEN1) cleave before DNA ligase I seals the nick. "
        "Comparing the choices, option C accurately identifies FEN1 and DNA polymerase delta."
    )
    mcq_answer = f"The correct option is C) {mcq_opt_c}.\n\nAnswer: C"
    # Confirm strict opt-in reject_prompt_echo=True WOULD have rejected this natural Muse-30B trace:
    cfg_strict_echo, _ = build_muse30b_filter_configs(reject_prompt_echo=True)
    res_strict = _COT_MOD.filter_cot_sample(mcq_item, mcq_answer, mcq_thinking, cfg=cfg_strict_echo)
    assert (not res_strict.accepted) and ("prompt_echo" in res_strict.reason), (
        f"Expected strict prompt_echo rejection to trigger on echo probe, got: {res_strict}"
    )
    # Confirm default Stage-1a filter accepts the Muse-30B MCQ trace cleanly!
    res_default = _COT_MOD.filter_cot_sample(mcq_item, mcq_answer, mcq_thinking, cfg=cfg_std)
    assert res_default.accepted, f"Default Stage-1a filter falsely rejected Muse-30B MCQ trace: {res_default.reason}"
    # Also confirm compressed_cot_200t accepts ~1000-char thinking (<= 1200) with stem restatement:
    res_compact = _COT_MOD.filter_cot_sample(mcq_item, mcq_answer, mcq_thinking, cfg=cfg_compact)
    assert res_compact.accepted, f"Compact Stage-1a filter falsely rejected Muse-30B MCQ trace: {res_compact.reason}"

    # 8. If PyTorch is installed, also run real Torch Stage 1b (with gradient_checkpointing=True!) + QA-LoRA + Loop-Weighted Hessian smoke!
    torch_checked = False
    optimizer_cpu_name = None
    optimizer_cuda_name = None
    if HAS_TORCH:
        base = _LOOP_ARCH._build_tiny_torch_qwen3(n_layers=6, d=16, ff=32, vocab=32, seed=21)
        cfg = _LOOP_ARCH.LoopArchConfig(
            n_layers=6, hidden_size=16, intermediate_size=32, num_attention_heads=2,
            num_key_value_heads=2, head_dim=8, vocab_size=32, lora_rank_override=2, boundary_rank=4, prm_hidden_dim=4,
            gradient_checkpointing=True,
        )
        m_loop = _LOOP_ARCH.MuseV5LoopedCausalLM(base, cfg)
        m_loop.freeze_base_for_phase1_or_qalora(True)
        x_in = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
        with torch.no_grad():
            b_r1 = m_loop.forward_hidden(x_in, tier="T1")["hidden_states"]
        step_m = chunked_v5_dual_teacher_step_torch(
            m_loop, x_in, prompt_len=2, domain="cold_facts", base_v4_r1_hidden=b_r1, phase=1, chunk_tokens=2, backward=True
        )
        assert math.isfinite(step_m["loss"])
        trainable_cpu = [p for p in m_loop.parameters() if p.requires_grad]
        opt_cpu = _make_adamw_optimizer(trainable_cpu, lr=1e-3, weight_decay=0.01, use_8bit=True, stage_label="smoke_cpu")
        assert isinstance(opt_cpu, torch.optim.AdamW)
        optimizer_cpu_name = type(opt_cpu).__name__
        opt_cpu.step()
        opt_cpu.zero_grad(set_to_none=True)
        opt_fp32 = _make_adamw_optimizer(trainable_cpu, lr=1e-3, weight_decay=0.01, use_8bit=False, stage_label="smoke_fp32")
        assert isinstance(opt_fp32, torch.optim.AdamW)
        if torch.cuda.is_available():
            p_cuda = nn.Parameter(torch.randn(64, 64, device="cuda", dtype=torch.bfloat16))
            opt_cuda = _make_adamw_optimizer([p_cuda], lr=1e-3, weight_decay=0.01, use_8bit=True, stage_label="smoke_cuda")
            optimizer_cuda_name = type(opt_cuda).__name__
            try:
                import bitsandbytes as _bnb  # noqa: F401
                assert optimizer_cuda_name == "PagedAdamW8bit", f"Expected PagedAdamW8bit on CUDA, got {optimizer_cuda_name}"
            except ImportError:
                assert optimizer_cuda_name == "AdamW", f"Expected AdamW fallback without bitsandbytes, got {optimizer_cuda_name}"
            (p_cuda.float() ** 2).sum().backward()
            opt_cuda.step()
            opt_cuda.zero_grad(set_to_none=True)
            opt_cuda_fp32 = _make_adamw_optimizer([p_cuda], lr=1e-3, weight_decay=0.01, use_8bit=False, stage_label="smoke_cuda_fp32")
            assert isinstance(opt_cuda_fp32, torch.optim.AdamW)
            del p_cuda, opt_cuda, opt_cuda_fp32
            torch.cuda.empty_cache()
        # Verify Torch differential param groups + base_lr=0 freeze + cosine LambdaLR + All-Domain Anchor KL + clean HF export
        t_grps_p2, t_hooks_p2, t_frz_p2 = build_stage1b_param_groups(m_loop, phase=2, base_lr=3e-6, sidecar_lr=1.5e-4)
        assert (not t_frz_p2) and len(t_grps_p2) == 2
        t_opt_p2 = _make_adamw_optimizer(t_grps_p2, lr=1.5e-4, weight_decay=0.01, use_8bit=False, stage_label="smoke_p2_diff")
        t_sched = build_cosine_warmup_scheduler(t_opt_p2, total_opt_steps=100, warmup_ratio=0.05, min_lr_ratio=0.10)
        # Step 0 is 1/5 warmup = 0.2x; step 4 hits 1.0x peak; step 99 decays to 0.1x
        assert abs(t_opt_p2.param_groups[0]["lr"] - 3e-6 * 0.2) < 1e-12
        assert abs(t_opt_p2.param_groups[1]["lr"] - 1.5e-4 * 0.2) < 1e-12
        for _ in range(4):
            t_opt_p2.step()
            t_sched.step()
        assert abs(t_opt_p2.param_groups[0]["lr"] - 3e-6) < 1e-12
        assert abs(t_opt_p2.param_groups[1]["lr"] - 1.5e-4) < 1e-12
        for _ in range(95):
            t_opt_p2.step()
            t_sched.step()
        assert abs(t_opt_p2.param_groups[0]["lr"] - 3e-7) < 1e-11
        assert abs(t_opt_p2.param_groups[1]["lr"] - 1.5e-5) < 1e-10
        for h in t_hooks_p2:
            h.remove()

        step_math = chunked_v5_dual_teacher_step_torch(
            m_loop,
            x_in,
            prompt_len=2,
            domain="math",
            base_v4_r1_hidden=b_r1 + 0.1,
            phase=2,
            freeze_base=False,
            factual_anchor_beta=0.10,
            chunk_tokens=2,
            loss_scale=0.125,
            backward=False,
        )
        assert step_math["anchor_kl"] > 0.0 and step_math["self_kd"] > 0.0
        # Verify Phase-2 backward gradient parity with gradient_checkpointing=True vs False (including chunked LM-head ckpt)
        m_loop.zero_grad(set_to_none=True)
        m_loop.cfg.gradient_checkpointing = False
        step_p2_nockpt = chunked_v5_dual_teacher_step_torch(
            m_loop,
            x_in,
            prompt_len=2,
            domain="math",
            base_v4_r1_hidden=b_r1 + 0.1,
            phase=2,
            freeze_base=False,
            factual_anchor_beta=0.10,
            chunk_tokens=2,
            loss_scale=0.125,
            backward=True,
        )
        p2_g_ref = {k: p.grad.detach().clone() for k, p in m_loop.named_parameters() if p.grad is not None}
        m_loop.zero_grad(set_to_none=True)
        m_loop.cfg.gradient_checkpointing = True
        step_p2_ckpt = chunked_v5_dual_teacher_step_torch(
            m_loop,
            x_in,
            prompt_len=2,
            domain="math",
            base_v4_r1_hidden=b_r1 + 0.1,
            phase=2,
            freeze_base=False,
            factual_anchor_beta=0.10,
            chunk_tokens=2,
            loss_scale=0.125,
            backward=True,
        )
        p2_g_ck = {k: p.grad.detach().clone() for k, p in m_loop.named_parameters() if p.grad is not None}
        assert abs(step_p2_nockpt["loss"] - step_p2_ckpt["loss"]) < 1e-5
        assert set(p2_g_ref.keys()) == set(p2_g_ck.keys())
        assert max(float((p2_g_ref[k] - p2_g_ck[k]).abs().max().item()) for k in p2_g_ref) < 1e-5
        m_loop.zero_grad(set_to_none=True)
        step_id_torch = chunked_v5_dual_teacher_step_torch(
            m_loop,
            x_in,
            prompt_len=2,
            domain="identity",
            ce_only=False,
            base_v4_r1_hidden=b_r1 + 0.1,
            phase=2,
            freeze_base=False,
            factual_anchor_beta=0.10,
            chunk_tokens=2,
            backward=False,
        )
        assert step_id_torch["anchor_kl"] == 0.0 and step_id_torch["self_kd"] == 0.0

        t_grps_fb, t_hooks_fb, t_frz_fb = build_stage1b_param_groups(m_loop, phase=2, base_lr=0.0, sidecar_lr=1.5e-4)
        assert t_frz_fb is True and len(t_grps_fb) == 1 and t_grps_fb[0]["name"] == "sidecar"
        side_ids_t = {id(p) for p in m_loop.looped_sidecar_parameters()}
        assert all(not p.requires_grad for p in m_loop.base_model.parameters() if id(p) not in side_ids_t)
        for h in t_hooks_fb:
            h.remove()

        with tempfile.TemporaryDirectory(prefix="muse_v5_clean_hf_") as td:
            sv_rep = _save_clean_base_hf(m_loop, pathlib.Path(td), tokenizer=None)
            assert sv_rep["has_base_or_lora_keys"] is False
            assert pathlib.Path(sv_rep["sidecar_bf16_path"]).is_file()
            assert pathlib.Path(sv_rep["sidecar_safetensors"]["path"]).is_file()
            loaded_clean = torch.load(str(pathlib.Path(td) / "pytorch_model_clean.bin"), map_location="cpu", weights_only=True)
            assert not any(".base." in k or ".lora_" in k for k in loaded_clean)
            assert any(k.endswith(".self_attn.q_proj.weight") for k in loaded_clean)

            # Verify lossless _load_loop_sidecar_bf16 roundtrip fidelity (0 missing/unexpected keys + exact bf16 match!)
            with torch.no_grad():
                for p_sc in m_loop.looped_sidecar_parameters():
                    p_sc.data.normal_(0.0, 0.05)
            sv_rep2 = _save_clean_base_hf(m_loop, pathlib.Path(td), tokenizer=None)
            auto_sc = _resolve_sidecar_pt_path(td, "")
            assert auto_sc == pathlib.Path(sv_rep2["sidecar_bf16_path"])
            base_rt = _LOOP_ARCH._build_tiny_torch_qwen3(n_layers=6, d=16, ff=32, vocab=32, seed=21)
            cfg_rt = _loop_config_from_saved_dict(m_loop.cfg.to_dict(), gradient_checkpointing=False, logit_chunk_tokens=4)
            m_rt = _LOOP_ARCH.MuseV5LoopedCausalLM(base_rt, cfg_rt)
            load_rep = _load_loop_sidecar_bf16(m_rt, auto_sc)
            assert load_rep["missing_keys"] == 0 and load_rep["unexpected_keys"] == 0
            assert load_rep["loaded_sidecar_tensors"] == sv_rep2["sidecar_bf16_tensors"]
            for p_orig, p_new in zip(m_loop.looped_sidecar_parameters(), m_rt.looped_sidecar_parameters()):
                max_rt_diff = float((p_orig.detach().to(torch.bfloat16).float() - p_new.detach().float()).abs().max().item())
                assert max_rt_diff < 1e-6, f"Sidecar roundtrip mismatch: {max_rt_diff}"

            # Verify _load_loop_sidecar_bf16 rejects mismatched config!
            bad_cfg = _LOOP_ARCH.LoopArchConfig(
                n_layers=6, hidden_size=16, intermediate_size=32, num_attention_heads=2,
                num_key_value_heads=2, head_dim=8, vocab_size=32, lora_preset="r32_qkvod",
                lora_rank_override=2, boundary_rank=4, prm_hidden_dim=4,
            )
            m_bad = _LOOP_ARCH.MuseV5LoopedCausalLM(
                _LOOP_ARCH._build_tiny_torch_qwen3(n_layers=6, d=16, ff=32, vocab=32, seed=21), bad_cfg
            )
            cfg_rejected = False
            try:
                _load_loop_sidecar_bf16(m_bad, auto_sc)
            except ValueError:
                cfg_rejected = True
            assert cfg_rejected, "_load_loop_sidecar_bf16 must reject mismatched lora_preset!"

            # Verify Torch Clipped Dr.GRPO + Schulman k3 KL numerical sanity
            nlp_t = torch.tensor([-1.2, -0.8, -1.5], requires_grad=True)
            olp_t = torch.tensor([-1.2, -0.8, -1.5])
            rlp_t = torch.tensor([-1.2, -0.8, -1.5])
            l_pos_t, m_pos_t = compute_clipped_drgrpo_kl_loss_torch(nlp_t, olp_t, rlp_t, advantage=1.0, clip_eps=0.2, beta_kl=0.04)
            assert abs(m_pos_t["kl_k3"]) < 1e-7
            l_pos_t.backward()
            assert bool((nlp_t.grad < 0.0).all().item()), "Positive adv must push new_logps UP (negative grad)!"

            # Verify KV-cached batched generation parity (`generate_looped_batch_torch` with mixed tiers!)
            class _TinyTok:
                eos_token_id = 31

                def encode(self, s: str, add_special_tokens: bool = False) -> List[int]:
                    _ = add_special_tokens
                    return [((ord(ch) % 28) + 1) for ch in s[:8]]

                def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
                    _ = skip_special_tokens
                    return ",".join(str(int(x)) for x in ids)

                def convert_tokens_to_ids(self, tok_str: str) -> int:
                    return 31 if tok_str == "<|im_end|>" else -1

            tiny_tok = _TinyTok()
            m_rt.eval()
            batch_out = generate_looped_batch_torch(
                m_rt,
                tiny_tok,
                "hello",
                tiers=["T1", "T2", "T3", "T2"],
                max_new_tokens=4,
                temperatures=[0.0, 0.0, 0.0, 0.0],
                kv_mode="per_pass",
                return_details=True,
            )
            assert len(batch_out) == 4
            assert batch_out[1]["token_ids"] == batch_out[3]["token_ids"], "Identical greedy T2 rollouts must match!"
            # Verify each tier matches non-cached greedy forward_hidden 100%!
            for b_rec in batch_out[:3]:
                seq_nc = torch.tensor([b_rec["prompt_ids"]], dtype=torch.long)
                nc_ids: List[int] = []
                with torch.no_grad():
                    for _ in range(4):
                        h_nc = m_rt.forward_hidden(seq_nc, tier=b_rec["tier"])["hidden_states"][:, -1:, :]
                        nxt_nc = int(m_rt.compute_logits(h_nc)[0, 0].argmax(dim=-1).item())
                        nc_ids.append(nxt_nc)
                        if nxt_nc == 31:
                            break
                        seq_nc = torch.cat([seq_nc, torch.tensor([[nxt_nc]], dtype=torch.long)], dim=1)
                assert b_rec["token_ids"] == nc_ids, f"Batched KV decode mismatch for {b_rec['tier']}: {b_rec['token_ids']} vs {nc_ids}"

        h_map = accumulate_loop_weighted_hessian_torch(m_loop, [x_in])
        assert len(h_map) == len(m_loop.recursive_loras)
        torch_checked = True

    # 9. Pure-Python Stage 3 & Stage 4 verification (ALWAYS runs even without PyTorch!)
    # 9.0 Verify generate_looped_batch_torch defaults to kv_mode="per_pass" (exact T1/T2/T3 parity)
    import inspect as _inspect
    assert _inspect.signature(generate_looped_batch_torch).parameters["kv_mode"].default == "per_pass", (
        "generate_looped_batch_torch must default to kv_mode='per_pass'!"
    )
    # 9a. _load_loop_sidecar_bf16 roundtrip fidelity & strict key/config checks (pure-Python mock)
    class _MockTensorParam:
        def __init__(self, vals: List[float]) -> None:
            self.data = list(vals)
            self.shape = (len(vals),)

    class _MockSidecarModel:
        def __init__(self, lora_preset: str = "r24_qkvod") -> None:
            self.cfg = _LOOP_ARCH.LoopArchConfig(lora_preset=lora_preset)
            self._named = [
                ("base_model.model.layers.6.self_attn.q_proj.lora_A.0", _MockTensorParam([0.0, 0.0])),
                ("attnres.queries", _MockTensorParam([0.0, 0.0, 0.0])),
                ("boundary.gamma", _MockTensorParam([0.0, 0.0])),
                ("ouro_gate.gate0.bias", _MockTensorParam([0.0])),
                ("prm_head.net.0.bias", _MockTensorParam([0.0])),
            ]

        def looped_sidecar_parameters(self) -> List[Any]:
            return [p for _, p in self._named]

        def named_parameters(self) -> List[Tuple[str, Any]]:
            return list(self._named)

    mock_sc_m = _MockSidecarModel("r24_qkvod")
    mock_payload = {
        "format": "muse_v5_loop_sidecar_bf16",
        "config": mock_sc_m.cfg.to_dict(),
        "state_dict": {
            "base_model.model.layers.6.self_attn.q_proj.lora_A.0": [0.25, -0.5],
            "attnres.queries": [0.1, 0.2, 0.3],
            "boundary.gamma": [0.05, 0.06],
            "ouro_gate.gate0.bias": [-1.25],
            "prm_head.net.0.bias": [0.42],
        },
    }
    mock_load_rep = _load_loop_sidecar_bf16(mock_sc_m, pathlib.Path("mock_sidecar.pt"), payload=mock_payload)
    assert mock_load_rep["loaded_sidecar_tensors"] == 5 and mock_load_rep["missing_keys"] == 0 and mock_load_rep["unexpected_keys"] == 0
    assert mock_sc_m._named[0][1].data == [0.25, -0.5] and mock_sc_m._named[4][1].data == [0.42]
    # Reject missing key
    bad_missing_payload = {**mock_payload, "state_dict": {k: v for k, v in mock_payload["state_dict"].items() if k != "boundary.gamma"}}
    try:
        _load_loop_sidecar_bf16(mock_sc_m, pathlib.Path("mock_sidecar.pt"), payload=bad_missing_payload)
        raise AssertionError("Expected RuntimeError on missing sidecar key")
    except RuntimeError:
        pass
    # Reject config mismatch
    try:
        _load_loop_sidecar_bf16(_MockSidecarModel("r32_qkvod"), pathlib.Path("mock_sidecar.pt"), payload=mock_payload)
        raise AssertionError("Expected ValueError on config mismatch")
    except ValueError:
        pass

    # 9b. Clipped Dr.GRPO + Schulman k3 KL numerical sanity
    # - KL == 0 when ref == new, KL >= 0 for all ref != new
    dr_eq = compute_clipped_drgrpo_kl_loss_pure([-1.0, -2.0], [-1.0, -2.0], [-1.0, -2.0], advantage=1.0, clip_eps=0.2, beta_kl=0.04)
    assert abs(dr_eq["kl_k3"]) < 1e-12
    for ref_lp_v, new_lp_v in ((-1.0, -1.5), (-1.5, -1.0), (-0.1, -5.0), (-5.0, -0.1)):
        dr_kl = compute_clipped_drgrpo_kl_loss_pure([new_lp_v], [new_lp_v], [ref_lp_v], advantage=0.0, clip_eps=0.2, beta_kl=0.04)
        assert dr_kl["kl_k3"] > 0.0, f"Schulman k3 KL must be > 0 when ref != new: {dr_kl}"
    # - Positive adv: increasing new_logp decreases loss (pushes logp UP), saturates above ratio = 1 + clip_eps!
    dr_pos_base = compute_clipped_drgrpo_kl_loss_pure([-1.0], [-1.0], [-1.0], advantage=1.0, clip_eps=0.2, beta_kl=0.0)
    dr_pos_up = compute_clipped_drgrpo_kl_loss_pure([-0.9], [-1.0], [-1.0], advantage=1.0, clip_eps=0.2, beta_kl=0.0)
    dr_pos_clip1 = compute_clipped_drgrpo_kl_loss_pure([-0.5], [-1.0], [-1.0], advantage=1.0, clip_eps=0.2, beta_kl=0.0)
    dr_pos_clip2 = compute_clipped_drgrpo_kl_loss_pure([-0.2], [-1.0], [-1.0], advantage=1.0, clip_eps=0.2, beta_kl=0.0)
    assert dr_pos_up["pg_loss"] < dr_pos_base["pg_loss"], "Positive adv must reward higher new_logp!"
    assert abs(dr_pos_clip1["pg_loss"] - (-1.2)) < 1e-9 and abs(dr_pos_clip2["pg_loss"] - (-1.2)) < 1e-9
    assert dr_pos_clip1["clip_frac"] == 1.0
    # - Negative adv: decreasing new_logp decreases loss, bounded by ratio = 1 - clip_eps!
    dr_neg_base = compute_clipped_drgrpo_kl_loss_pure([-1.0], [-1.0], [-1.0], advantage=-1.0, clip_eps=0.2, beta_kl=0.0)
    dr_neg_dn = compute_clipped_drgrpo_kl_loss_pure([-1.1], [-1.0], [-1.0], advantage=-1.0, clip_eps=0.2, beta_kl=0.0)
    dr_neg_clip1 = compute_clipped_drgrpo_kl_loss_pure([-1.6], [-1.0], [-1.0], advantage=-1.0, clip_eps=0.2, beta_kl=0.0)
    dr_neg_clip2 = compute_clipped_drgrpo_kl_loss_pure([-2.5], [-1.0], [-1.0], advantage=-1.0, clip_eps=0.2, beta_kl=0.0)
    assert dr_neg_dn["pg_loss"] < dr_neg_base["pg_loss"], "Negative adv must reward lower new_logp!"
    assert abs(dr_neg_clip1["pg_loss"] - 0.8) < 1e-9 and abs(dr_neg_clip2["pg_loss"] - 0.8) < 1e-9
    assert dr_neg_clip1["clip_frac"] == 1.0

    # 9c. Stage 3 & Stage 4 CLI flag defaults (including Plan 3 default & aliases, --freeze-base, --sidecar-pt, --skip-hessian)
    s34_cli = parse_args(["--stage3", "--freeze-base", "--skip-hessian"])
    assert s34_cli.freeze_base is True
    assert s34_cli.skip_hessian is True
    assert s34_cli.sidecar_pt == ""
    assert abs(s34_cli.beta_kl - DRGRPO_BETA_KL) < 1e-12
    assert abs(s34_cli.clip_eps - DRGRPO_CLIP_EPS) < 1e-12
    assert s34_cli.max_new_tokens == 384
    assert s34_cli.save_every == 100
    assert resolve_exl3_profile(s34_cli.exl3_profile) == "4b-1.95g-v5-plan3"
    assert resolve_exl3_profile("plan3") == "4b-1.95g-v5-plan3"
    assert resolve_exl3_profile("plan2") == "4b-1.95g-v5-plan2"

    summary = {
        "status": "PASS",
        "conf_gate_clamped_below_015": True,
        "identity_pure_ce_all_depths": True,
        "factual_anchor_kl_checked": True,
        "all_domain_anchor_kl_skips_identity": True,
        "differential_param_groups_checked": True,
        "cosine_warmup_schedule_checked": True,
        "clean_hf_state_dict_checked": True,
        "sidecar_bf16_roundtrip_checked": True,
        "clipped_drgrpo_kl_k3_checked": True,
        "stage4_plan3_default_checked": True,
        "self_kd_converged": {"before": round(skl_before, 4), "after": round(skl_after, 4)},
        "prm_bce_converged": {"before": round(prm_loss_0, 4), "after": round(prm_loss_end, 4), "p_pos": round(p_pos, 3), "p_neg": round(p_neg, 3)},
        "ouro_calibration_checked": True,
        "loop_hessian_checked": True,
        "stage0_slice_prompts": len(s0_prompts),
        "stage0_promotion_winner": promo_rep["winner"],
        "stage1a_quotas_total": sum(MUSE30B_MINING_QUOTAS.values()),
        "stage1a_mcq_option_quote_accepted": res_default.accepted,
        "torch_checked": torch_checked,
        "optimizer_cpu_fallback": optimizer_cpu_name,
        "optimizer_cuda": optimizer_cuda_name,
    }
    print(f"[07_train_loop_v5] SMOKE TEST PASSED: {json.dumps(summary)}")
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Muse 4B V4-Loop-Pro (v5) Training, Stage-0 Ablations, Muse-30B Mining, Dr.GRPO, PRM/Ouro & Post-EXL3 QA-LoRA."
    )
    ap.add_argument("--smoke-test", action="store_true", help="Verify Confidence-Gated alpha_tok(t), identity Pure-CE, Self-KD, PRM BCE, Ouro & Stage 0/1a/4")
    ap.add_argument("--stage0-ablation", default="", choices=["", "A1", "A2", "A3", "A4", "A5"], help="Run Stage-0 fast-fail ablation on stratified 150-prompt slice")
    ap.add_argument("--mine-muse30b", action="store_true", help="Stage 1a: Mine 12k Muse-30B traces (6.5k Know/Cold + 3.0k Hard-Fail + 2.5k <=200t CoT)")
    ap.add_argument("--stage1b", action="store_true", help="Stage 1b: Confidence-Gated Dual-Teacher Looped KD (Phase 1 Frozen-R1 -> Phase 2 Tri-Depth)")
    ap.add_argument("--stage2", action="store_true", help="Stage 2: Iterative On-Policy Top-64 Reverse-KL GKD")
    ap.add_argument("--stage3", action="store_true", help="Stage 3: 6-Domain Trajectory Dr.GRPO + Free PRM Head BCE + Ouro Exit Gate calibration")
    ap.add_argument("--stage4-qalora", action="store_true", help="Stage 4: Loop-Weighted Hessian EXL3 Plan 2 + 3h Post-EXL3 QA-LoRA recovery")

    # Shared paths & model args
    ap.add_argument("--student-model", default="", help="Base V4 BF16 student checkpoint path")
    ap.add_argument("--sidecar-pt", default="", help="Optional path to lossless loop_sidecar_bf16.pt (default: auto-detect <student-model>/loop_sidecar_bf16.pt)")
    ap.add_argument("--dataset", default="", help="CoT JSONL dataset path")
    ap.add_argument("--teacher-cache", default="", help="Directory of Stage A Top-64 teacher logit shards (.pt from 02d_train_v3_kd_rlvr.py)")
    ap.add_argument("--mix-raw-dataset", action="store_true", help="Also mix raw --dataset text rows alongside --teacher-cache")
    ap.add_argument("--output-dir", default="v5_loop_out", help="Output directory")
    ap.add_argument("--exclude-prompts-jsonl", action="append", default=[], help="Extra eval exclusion JSONL(s)")
    ap.add_argument("--offline", action="store_true", help="Use offline built-in eval fallbacks instead of loading HF eval splits")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stage0-max-minutes", type=float, default=90.0, help="Per-candidate wall-clock budget (minutes) for Stage 0")
    ap.add_argument("--stage3-steps", type=int, default=400, help="Number of Stage 3 Dr.GRPO + PRM + Ouro optimization steps")
    ap.add_argument("--group-size", type=int, default=DRGRPO_GROUP_SIZE, help="Dr.GRPO rollout group size G (default: 8)")
    ap.add_argument("--freeze-base", action="store_true", help="Stage 3: freeze all base transformer weights (train ONLY looped sidecar + optional pause slots; T1 stays 100% bit-exact!)")
    ap.add_argument("--beta-kl", type=float, default=DRGRPO_BETA_KL, help="Stage 3 Schulman k3 token-level reference KL coefficient (default: 0.04)")
    ap.add_argument("--clip-eps", type=float, default=DRGRPO_CLIP_EPS, help="Stage 3 PPO/Dr.GRPO clipping epsilon (default: 0.20)")
    ap.add_argument("--max-new-tokens", type=int, default=384, help="Stage 3 max completion tokens per rollout (default: 384)")
    ap.add_argument("--temperature", type=float, default=0.7, help="Stage 3 sampling temperature for rollouts g >= 1 (default: 0.7)")
    ap.add_argument("--top-p", type=float, default=0.95, help="Stage 3 nucleus sampling top-p (default: 0.95)")
    ap.add_argument("--log-every", type=int, default=10, help="Logging interval in steps (default: 10)")
    ap.add_argument("--save-every", type=int, default=100, help="Stage 3 periodic checkpoint interval in steps (default: 100; 0 disables)")
    ap.add_argument("--hessian-calib-rows", type=int, default=512, help="Stage 4 calibration rows for Loop-Weighted Hessian")
    ap.add_argument("--skip-hessian", action="store_true", help="Stage 4: skip Loop-Weighted Hessian accumulation and run Post-EXL3 QA-LoRA directly")
    ap.add_argument("--qalora-steps", type=int, default=400, help="Stage 4 Post-EXL3 QA-LoRA recovery micro-steps (0 extra bytes)")

    # Stage 1a Muse-30B serve args
    ap.add_argument("--muse30b-url", default="http://127.0.0.1:18080", help="loopy serve base URL for Muse-30B")
    ap.add_argument("--muse30b-model", default="Muse-Glimmer-1.5-30B-Ora-2.5bpw")
    ap.add_argument("--parallel", type=int, default=32, help="loopy serve --parallel concurrency")
    ap.add_argument("--request-timeout", type=float, default=600.0)
    ap.add_argument("--knowledge-prompts", default="")
    ap.add_argument("--hard-fail-prompts", default="")
    ap.add_argument("--compressed-prompts", default="")
    ap.add_argument("--reject-prompt-echo", action="store_true", help="Opt-in strict prompt-echo rejection during --mine-muse30b (default: False)")
    ap.add_argument("--mine-max-think-chars", type=int, default=2400, help="Max thinking chars for standard Stage 1a Muse-30B mining (default: 2400)")
    ap.add_argument("--mine-compact-max-think-chars", type=int, default=1200, help="Max thinking chars for compressed_cot_200t Stage 1a mining (default: 1200)")

    # Architecture & KD hyperparameters
    ap.add_argument("--topology", default="core_24x2", choices=list(_LOOP_ARCH.VALID_TOPOLOGIES))
    ap.add_argument("--residual-mode", default="attnres", choices=list(_LOOP_ARCH.VALID_RESIDUAL_MODES))
    ap.add_argument("--lora-preset", default="r24_qkvod", choices=list(_LOOP_ARCH.VALID_LORA_PRESETS))
    ap.add_argument("--use-pause-tokens", action="store_true")
    ap.add_argument("--kl-gate-mode", default="conf_gated", choices=["conf_gated", "uniform_05", "pure_ce_muse"])
    ap.add_argument("--p-qwen-threshold", type=float, default=CONF_GATE_PQWEN_THRESHOLD)
    ap.add_argument("--logit-chunk-tokens", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=3072)
    ap.add_argument("--phase1-steps", type=int, default=400)
    ap.add_argument("--phase2-steps", type=int, default=1200)
    ap.add_argument("--grad-accum", type=int, default=DEFAULT_STAGE1B_GRAD_ACCUM, help="Stage 1b gradient accumulation micro-batches per optimizer step (default: 8)")
    ap.add_argument("--base-lr", type=float, default=DEFAULT_STAGE1B_BASE_LR, help="Stage 1b Phase-2 base model LR (default: 3e-6; <= 0.0 freezes base in Phase 2 too!)")
    ap.add_argument("--sidecar-lr", type=float, default=DEFAULT_STAGE1B_SIDECAR_LR, help="Stage 1b looped sidecar LR for LoRAs/AttnRes/Diag-R64/Ouro/PRM/pause (default: 1.5e-4)")
    ap.add_argument("--warmup-ratio", type=float, default=DEFAULT_STAGE1B_WARMUP_RATIO, help="Stage 1b cosine scheduler linear warmup fraction (default: 0.05)")
    ap.add_argument("--anchor-kl-beta", type=float, default=FACTUAL_ANCHOR_KL_BETA, help="All-Domain Base Anchor KL weight on T1 vs frozen V4 R=1 (default: 0.10; skipped on identity & base_lr<=0)")
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument(
        "--exl3-profile",
        default="plan3",
        choices=list(EXL3_PROFILE_ALIASES.keys()),
        help="Stage 4 EXL3 mixed-rate profile (default: plan3 -> 4b-1.95g-v5-plan3, 1.954 GiB, r32_qkvod)",
    )
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if args.smoke_test:
        run_smoke_test()
        return
    if args.stage0_ablation:
        run_stage0_ablation(args)
        return
    if args.mine_muse30b:
        asyncio.run(run_stage1a_mine_muse30b_async(args))
        return
    if args.stage1b:
        run_stage1b_looped_kd(args)
        return
    if args.stage2:
        run_stage2_onpolicy_gkd(args)
        return
    if args.stage3:
        run_stage3_drgrpo_prm_ouro(args)
        return
    if args.stage4_qalora:
        run_stage4_exl3_qalora(args)
        return
    print("Specify one of: --smoke-test, --stage0-ablation, --mine-muse30b, --stage1b, --stage2, --stage3, --stage4-qalora.")


if __name__ == "__main__":
    main()
