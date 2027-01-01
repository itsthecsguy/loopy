#!/usr/bin/env python3
"""Stage 2c: Memory-Efficient On-Policy RLVR / GRPO (Dr.GRPO + DAPO) Trainer.

Built for 1-2x RTX 5090 (32 GiB VRAM each, `~/muse_distill_venv`) supporting 1.7B-9B dense
students (Qwen3 / Qwen3.5 / Llama) via:
  - `qlora`: 4-bit NF4 double-quant base + BF16 compute + rsLoRA r=128 + `paged_adamw_8bit`
    + gradient checkpointing + zero-extra-VRAM KL reference via `model.disable_adapter()`,
    auto-merged into a clean standalone BF16 HuggingFace checkpoint at completion.
  - `lora`: BF16 base + rsLoRA r=128 + `paged_adamw_8bit` + zero-extra-VRAM `disable_adapter()`
    reference (ideal for 1.7B-4B on 32 GiB VRAM with faster BF16 rollouts).
  - `full-bf16`: Full-parameter BF16 GRPO + `paged_adamw_8bit` + gradient checkpointing
    (recommended with `--beta-kl 0.0` for 1.7B-4B on 32 GiB VRAM).

Key algorithmic & systems invariants:
  1. Verifiable Rewards (reusing `eval_suite.py` graders verbatim across 4 balanced domains):
       - Math (40%): exact LaTeX/numeric/Fraction/SymPy grading (`grade_math_response`).
       - Python (35%): isolated subprocess sandbox with unit tests (`run_python_sandbox`).
       - Rust (15%): isolated `rustc --edition 2021 --test` verification (`run_rust_sandbox`).
       - Instruction (10%): programmatic constraint grading (`verify_instruction_constraint`).
       - Crisp-Budget Reward Shaping: `+1.0` exact pass, `+0.15` clean `<think>...</think>`
         inside `--target-think-tokens 550`, `-0.35` penalty for `unclosed_think_truncated`,
         `-0.30` repetition penalty (think & answer), and terse math-answer tie-breaker.
  2. Dr.GRPO + DAPO Policy Objective (V2 safe defaults locked: `--no-rslora`, `r=64, alpha=64`,
     `lr=4e-6`, `beta_kl=0.04`):
       - Unbiased group-relative advantage `A_i = r_i - mean(r)` (no std-division difficulty
         bias by default; zero-variance groups are skipped cleanly).
       - Clip-higher PPO/DAPO surrogate (`eps_low=0.20`, `eps_high=0.28`) to prevent entropy
         collapse on high-advantage exploratory reasoning tokens.
       - Unbiased Schulman k3 KL penalty (`beta_kl=0.04` default via zero-VRAM `disable_adapter()`).
       - Chunked FP32 log-prob computation (slices hidden states / logits into small token
         chunks so `[B*G, L, V]` FP32 logits are NEVER materialized in VRAM!).
  3. Strict Eval Contamination Guards:
       - Automatically excludes ALL 290 `eval_suite.py` prompts (`HuggingFaceH4/MATH-500:test`,
         `openai/gsm8k:test`, `openai/openai_humaneval:test`, `google-research-datasets/mbpp:test`,
         `BUILTIN_PYTHON_50`, `BUILTIN_RUST_10`, `BUILTIN_INSTRUCTION_30`, and custom JSONLs).
  4. Built-in `--smoke-test`:
       - Runs a synthetic tiny causal LM 2-step GRPO pass verifying non-NaN loss, gradient
         flow, Dr.GRPO advantage & zero-variance skip, DAPO clip-higher asymmetry, verifiable
         math/Python/Rust reward scoring, anti-repetition penalty, and contamination blocking.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
import importlib.util
import json
import math
import os
import pathlib
import random
import re
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple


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


_COT_MOD = _load_sibling("muse_distill_01_cot", "01_generate_cot.py")
_TRAIN_MOD = _load_sibling("muse_distill_02_train", "02_train_student.py")
_EVAL_MOD = _load_sibling("muse_distill_eval_suite", "eval_suite.py")

DEFAULT_SYSTEM_PROMPT: str = _COT_MOD.DEFAULT_SYSTEM_PROMPT
LORA_TARGET_MODULES: List[str] = list(_TRAIN_MOD.LORA_TARGET_MODULES)


# ---------------------------------------------------------------------------
# Strict Eval/Test Contamination Guard (MATH-500, GSM8K, HumanEval, MBPP)
# ---------------------------------------------------------------------------
_WRAPPER_SUFFIX_RE = re.compile(
    r"\n\n(?:Solve step by step|Show clear reasoning|Reason concisely|Answer concisely|"
    r"Return a clean, self-contained|Return a complete, self-contained|End with \\boxed)[^\n]*$",
    flags=re.IGNORECASE,
)


def normalize_prompt_text(text: str) -> str:
    s = (text or "").strip().lower()
    s = re.sub(r"```[a-zA-Z0-9_+-]*\s*", " ", s)
    s = s.replace("```", " ")
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def prompt_sha(text: str) -> str:
    return hashlib.sha256(normalize_prompt_text(text).encode("utf-8")).hexdigest()[:24]


def _prompt_variants(text: str) -> List[str]:
    base = (text or "").strip()
    if not base:
        return []
    out = [base]
    stripped = _WRAPPER_SUFFIX_RE.sub("", base).strip()
    if stripped and stripped != base:
        out.append(stripped)
    # Strip lettered MCQ option block (`\n\nA) ...\nB) ...`) to expose raw question stem
    stem = stripped or base
    m_opt = re.search(r"\n\s*A\)\s+", stem)
    if m_opt:
        stem = stem[: m_opt.start()].strip()
        if stem and stem not in out:
            out.append(stem)
    # Punctuation-stripped canonical stem catches short <8-word NQ/TriviaQA `?` differences!
    canon_toks = re.findall(r"[a-z0-9]+", stem.lower())
    if len(canon_toks) >= 4:
        canon = " ".join(canon_toks)
        if canon not in out:
            out.append(canon)
    # Also strip HumanEval wrapper prefix if present
    m_py = re.search(r"```(?:python|py)?\s*\n(.*?)```", base, flags=re.DOTALL | re.IGNORECASE)
    if m_py:
        inner = m_py.group(1).strip()
        if inner and inner not in out:
            out.append(inner)
    return out


_BOILERPLATE_PREFIX_RE = re.compile(
    r"^(?:write\s+(?:a|two)\s+(?:clean,\s+)?(?:self-contained\s+)?(?:rust|python)\s+(?:function|functions|struct|implementation)s?(?:\s+using\s+`?std`?\s+only)?\s*:?|"
    r"complete\s+the\s+following\s+python\s+function\s+accurately\.?|"
    r"select\s+the\s+correct\s+legal\s+holding\s+statement[^\n]*)\s*",
    flags=re.IGNORECASE,
)


def _extract_10gram_fingerprints(text: str) -> Set[str]:
    """Extracts sparse 10-gram (or 8-gram for short 8..11 word factual stems) fingerprints after stripping wrappers."""
    stem = _WRAPPER_SUFFIX_RE.sub("", (text or "").strip()).strip()
    m_opt = re.search(r"\n\s*A\)\s+", stem)
    if m_opt:
        stem = stem[: m_opt.start()].strip()
    stem = _BOILERPLATE_PREFIX_RE.sub("", stem).strip()
    words = re.findall(r"[a-z0-9]+", normalize_prompt_text(stem))
    fps: Set[str] = set()
    if 8 <= len(words) < 12:
        gram = "8:" + " ".join(words[:8])
        fps.add(hashlib.sha256(gram.encode("utf-8")).hexdigest()[:16])
    elif len(words) >= 12:
        offsets = sorted({0, len(words) // 4, len(words) // 2, max(0, len(words) - 10)})
        for off in offsets:
            if off + 10 <= len(words):
                gram = "10:" + " ".join(words[off : off + 10])
                fps.add(hashlib.sha256(gram.encode("utf-8")).hexdigest()[:16])
    return fps


class ContaminationGuard:
    """Blocks any training prompt overlapping with ALL 540 V3+V4 eval suites or full test/val HF splits."""

    def __init__(self) -> None:
        self.exact_hashes: Set[str] = set()
        self.ngram_fps: Set[str] = set()
        self.blocked_entry_points: Set[str] = set()
        self.sources_loaded: Dict[str, int] = {}

    def add_prompt(self, text: str, *, entry_point: Optional[str] = None, source: str = "custom") -> None:
        added = False
        for v in _prompt_variants(text):
            h = prompt_sha(v)
            if h not in self.exact_hashes:
                self.exact_hashes.add(h)
                added = True
            self.ngram_fps.update(_extract_10gram_fingerprints(v))
        if entry_point:
            ep = entry_point.strip().lower()
            if ep and len(ep) >= 4:
                self.blocked_entry_points.add(ep)
        if added:
            self.sources_loaded[source] = self.sources_loaded.get(source, 0) + 1

    def load_builtin_eval_fallbacks(self) -> None:
        """Always registers ALL built-in eval_suite.py benchmarks (V3 290 + V4 Knowledge/Factual fallbacks)."""
        for q, _ in getattr(_EVAL_MOD, "BUILTIN_GSM8K_FALLBACK", ()):
            self.add_prompt(q, source="builtin_gsm8k_eval")
        for q, _ in getattr(_EVAL_MOD, "BUILTIN_MATH500_FALLBACK", ()):
            self.add_prompt(q, source="builtin_math500_eval")
        for _slug, ep, spec, _tests, _ref in getattr(_EVAL_MOD, "BUILTIN_PYTHON_50", ()):
            self.add_prompt(spec, entry_point=ep, source="builtin_python_50_eval")
        for _slug, ep, prompt, _tests, _ref in getattr(_EVAL_MOD, "BUILTIN_RUST_10", ()):
            self.add_prompt(prompt, entry_point=ep, source="builtin_rust_10_eval")
        for _slug, prompt, _vid, _vargs in getattr(_EVAL_MOD, "BUILTIN_INSTRUCTION_30", ()):
            self.add_prompt(prompt, source="builtin_instruction_30_eval")
        for _slug, _dom, q, opts, _ans in getattr(_EVAL_MOD, "BUILTIN_MMLU_PRO_FALLBACK", ()):
            self.add_prompt(q, source="builtin_mmlu_pro_eval")
        for _slug, _dom, q, opts, _ans in getattr(_EVAL_MOD, "BUILTIN_SPECIALIST_QA_FALLBACK", ()):
            self.add_prompt(q, source="builtin_specialist_qa_eval")
        for _slug, _dom, q, _als in getattr(_EVAL_MOD, "BUILTIN_COLD_FACTS_FALLBACK", ()):
            self.add_prompt(q, source="builtin_cold_facts_eval")

    def load_jsonl_exclusions(self, paths: Sequence[pathlib.Path]) -> None:
        for path in paths:
            if not path or not path.is_file():
                continue
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    ep = obj.get("entry_point")
                    ep_str = str(ep).strip() if isinstance(ep, str) and ep.strip() else None
                    for key in ("prompt", "question", "problem", "instruction", "text"):
                        val = obj.get(key)
                        if isinstance(val, str) and val.strip():
                            self.add_prompt(val, entry_point=ep_str, source=f"jsonl:{path.name}")

    def load_hf_eval_benchmarks(self, *, offline: bool = False) -> None:
        """Loads ALL V3 + V4 HF test/validation eval splits to guarantee strict zero contamination across all 540 prompts."""
        if offline:
            return
        try:
            from datasets import load_dataset  # type: ignore
        except ImportError:
            return

        specs = [
            # V3 290-prompt suites
            ("HuggingFaceH4/MATH-500", None, "test", ("problem",), None, "hf:math500:test"),
            ("openai/gsm8k", "main", "test", ("question",), None, "hf:gsm8k:test"),
            ("openai/openai_humaneval", None, "test", ("prompt",), "entry_point", "hf:humaneval:test"),
            ("google-research-datasets/mbpp", "sanitized", "test", ("prompt", "text"), "code", "hf:mbpp_sanitized:test"),
            ("google-research-datasets/mbpp", "full", "test", ("text", "prompt"), "code", "hf:mbpp_full:test"),
            # V4 250-prompt Knowledge/Factual suites (full test/validation splits!)
            ("TIGER-Lab/MMLU-Pro", None, "test", ("question",), None, "hf:mmlu_pro:test"),
            ("GBaker/MedQA-USMLE-4-options", None, "test", ("question",), None, "hf:medqa:test"),
            ("openlifescienceai/medmcqa", None, "validation", ("question",), None, "hf:medmcqa:validation"),
            ("allenai/ai2_arc", "ARC-Challenge", "test", ("question",), None, "hf:arc_challenge:test"),
            ("allenai/sciq", None, "test", ("question",), None, "hf:sciq:test"),
            ("mandarjoshi/trivia_qa", "rc.nocontext", "validation", ("question",), None, "hf:trivia_qa:validation"),
            ("google-research-datasets/nq_open", None, "validation", ("question",), None, "hf:nq_open:validation"),
            ("basicv8vc/SimpleQA", None, "test", ("problem", "question"), None, "hf:simpleqa:test"),
        ]
        for ds_name, ds_cfg, ds_split, text_keys, ep_key, tag in specs:
            try:
                ds = load_dataset(ds_name, ds_cfg, split=ds_split) if ds_cfg else load_dataset(ds_name, split=ds_split)
            except Exception as exc:
                print(f"[02c_train_grpo] Note: could not load {tag} for contamination guard ({exc})", file=sys.stderr)
                continue
            for row in ds:
                ep_val: Optional[str] = None
                if ep_key == "entry_point":
                    raw_ep = row.get("entry_point")
                    ep_val = str(raw_ep).strip() if raw_ep else None
                elif ep_key == "code":
                    ep_val = _EVAL_MOD._extract_mbpp_entry_point(str(row.get("code") or ""))
                for k in text_keys:
                    txt = str(row.get(k) or "").strip()
                    if txt:
                        self.add_prompt(txt, entry_point=ep_val, source=tag)
                        break

    def is_contaminated(
        self,
        prompt_text: str,
        *,
        entry_point: Optional[str] = None,
        source: str = "",
        split: str = "",
    ) -> Tuple[bool, str]:
        sp = (split or "").strip().lower()
        src = (source or "").strip().lower()
        if sp in ("test", "eval", "val", "validation"):
            return True, f"forbidden_split({sp})"
        if any(
            tok in src
            for tok in (
                ":test",
                ":validation",
                ":val",
                "math-500",
                "math500",
                "humaneval",
                "mmlu-pro",
                "mmlu_pro",
                "simpleqa",
                "supergpqa",
                "popqa",
                "builtin_gsm8k",
                "builtin_python_50",
                "builtin_rust_10",
                "builtin_instruction_30",
                "builtin_mmlu_pro",
                "builtin_specialist_qa",
                "builtin_cold_facts",
            )
        ):
            return True, f"forbidden_source({src})"

        for v in _prompt_variants(prompt_text):
            if prompt_sha(v) in self.exact_hashes:
                return True, "exact_prompt_hash_match"
            fps = _extract_10gram_fingerprints(v)
            # Require >= 2 matching n-gram anchors (or 1 if short question) to block wrapped eval copies cleanly
            hits = fps & self.ngram_fps
            if len(hits) >= 2 or (len(fps) == 1 and len(hits) == 1):
                return True, "ngram_overlap_match"

        if entry_point:
            ep = entry_point.strip().lower()
            if ep and ep in self.blocked_entry_points:
                return True, f"blocked_eval_entry_point({ep})"

        return False, "clean"


# ---------------------------------------------------------------------------
# Verifiable Train-Only RLVR Prompt Pool (V3 4-Domain & V4 6-Domain Knowledge/Calibration)
# ---------------------------------------------------------------------------
VALID_DOMAINS: Tuple[str, ...] = ("math", "python", "rust", "instruction", "specialist_mcq", "cold_facts")

DEFAULT_DOMAIN_WEIGHTS: Dict[str, float] = {
    "math": 0.40,
    "python": 0.35,
    "rust": 0.15,
    "instruction": 0.10,
}

V4_KNOWLEDGE_DOMAIN_WEIGHTS: Dict[str, float] = {
    "specialist_mcq": 0.25,
    "cold_facts": 0.25,
    "math": 0.15,
    "python": 0.15,
    "rust": 0.10,
    "instruction": 0.10,
}


@dataclass
class VerifiablePrompt:
    id: str
    task_type: str  # "math" | "python" | "rust" | "instruction" | "specialist_mcq" | "cold_facts"
    prompt: str
    system: str = DEFAULT_SYSTEM_PROMPT
    expected_answer: Optional[str] = None
    expected_aliases: Optional[List[str]] = None
    valid_options: Optional[List[str]] = None
    expect_abstention: bool = False
    difficulty: str = "medium"  # "easy" | "medium" | "hard" | "unanswerable"
    entry_point: Optional[str] = None
    test_code: Optional[str] = None
    verifier_id: Optional[str] = None
    verifier_args: Optional[Dict[str, Any]] = None
    source: str = "train_seed"
    split: str = "train"


def parse_domain_weights(spec: str, *, default_weights: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Parses `'specialist_mcq:0.25,cold_facts:0.25,math:0.15,...'` into normalized weights."""
    weights: Dict[str, float] = {}
    for part in (spec or "").split(","):
        part = part.strip()
        if not part or ":" not in part:
            continue
        k, v = part.split(":", 1)
        k = k.strip().lower()
        val = float(v.strip())
        if k in VALID_DOMAINS and val > 0.0:
            weights[k] = val
    if not weights:
        weights = dict(default_weights or DEFAULT_DOMAIN_WEIGHTS)
    total = sum(weights.values())
    return {k: v / total for k, v in weights.items()}


class BalancedDomainSampler:
    """Stratified multi-domain batch sampler enforcing exact 40/35/15/10 Math/Python/Rust/Instruction balance.

    Fixes V2 GRPO's Python dip (`66% -> 52%`), which occurred when flat shuffling let 2,000 math
    prompts drown out smaller executable Python/Rust/Instruction pools.
    """

    def __init__(
        self,
        prompts: Sequence[VerifiablePrompt],
        domain_weights: Optional[Dict[str, float]] = None,
        *,
        seed: int = 42,
        exclude_domains: Sequence[str] = (),
    ) -> None:
        self.rng = random.Random(seed)
        self.by_domain: Dict[str, List[VerifiablePrompt]] = {}
        self.queues: Dict[str, List[VerifiablePrompt]] = {}
        excl = set(exclude_domains)
        for p in prompts:
            if p.task_type in excl:
                continue
            self.by_domain.setdefault(p.task_type, []).append(p)
        if not self.by_domain:
            raise ValueError("BalancedDomainSampler received zero prompts in active domains")

        raw_w = dict(domain_weights or DEFAULT_DOMAIN_WEIGHTS)
        active_w = {d: float(raw_w.get(d, 0.0)) for d in self.by_domain if raw_w.get(d, 0.0) > 0.0}
        if not active_w:
            active_w = {d: 1.0 for d in self.by_domain}
        z = sum(active_w.values())
        self.weights: Dict[str, float] = {d: w / z for d, w in active_w.items()}
        self._domains = sorted(self.weights.keys())
        self._cum_probs: List[float] = []
        acc = 0.0
        for d in self._domains:
            acc += self.weights[d]
            self._cum_probs.append(acc)
        # Deficit-tracking scheduler gives low-variance exact proportions even for small batches
        self._counts: Dict[str, int] = {d: 0 for d in self._domains}
        self._total_sampled = 0

    def _pop_from(self, domain: str) -> VerifiablePrompt:
        q = self.queues.get(domain)
        if not q:
            q = list(self.by_domain[domain])
            self.rng.shuffle(q)
            self.queues[domain] = q
        return q.pop()

    def sample_batch(self, n: int) -> List[VerifiablePrompt]:
        out: List[VerifiablePrompt] = []
        for _ in range(max(1, int(n))):
            self._total_sampled += 1
            # Deterministic smooth deficit selection with small random tie-break
            best_d = max(
                self._domains,
                key=lambda d: (
                    self.weights[d] * self._total_sampled - self._counts[d],
                    self.rng.random() * 1e-6,
                ),
            )
            self._counts[best_d] += 1
            out.append(self._pop_from(best_d))
        return out


# Curated train-only verifiable prompts strictly disjoint from eval_suite.py benchmarks
BUILTIN_GRPO_TRAIN_SEEDS: List[VerifiablePrompt] = [
    # --- Verifiable Math (exact numeric/fraction answers) ---
    VerifiablePrompt(
        id="grpo_math_01",
        task_type="math",
        prompt="Compute the sum of all integers k with 1 <= k <= 150 that are divisible by 7. Solve step by step and end with \\boxed{answer}.",
        expected_answer="1617",
        source="grpo_train_math_seed",
    ),
    VerifiablePrompt(
        id="grpo_math_02",
        task_type="math",
        prompt="What is the remainder when 5^83 is divided by 11? Show modular arithmetic clearly and end with \\boxed{answer}.",
        expected_answer="4",
        source="grpo_train_math_seed",
    ),
    VerifiablePrompt(
        id="grpo_math_03",
        task_type="math",
        prompt="How many positive integers less than or equal to 300 are coprime to 30? End with \\boxed{answer}.",
        expected_answer="80",
        source="grpo_train_math_seed",
    ),
    VerifiablePrompt(
        id="grpo_math_04",
        task_type="math",
        prompt="Let a_1 = 3 and a_{n+1} = 2*a_n + 5 for n >= 1. Compute a_6. End with \\boxed{answer}.",
        expected_answer="251",
        source="grpo_train_math_seed",
    ),
    VerifiablePrompt(
        id="grpo_math_05",
        task_type="math",
        prompt="An urn contains 5 green marbles and 7 yellow marbles. Two marbles are drawn without replacement. What is the exact probability both are green? Give a simplified fraction in \\boxed{answer}.",
        expected_answer="5/33",
        source="grpo_train_math_seed",
    ),
    VerifiablePrompt(
        id="grpo_math_06",
        task_type="math",
        prompt="Find the exact value of sum_{k=1}^{15} (2k - 1)^2. End with \\boxed{answer}.",
        expected_answer="4495",
        source="grpo_train_math_seed",
    ),
    VerifiablePrompt(
        id="grpo_math_07",
        task_type="math",
        prompt="Find the determinant of the 3x3 matrix [[3, -1, 2], [0, 4, 5], [1, 2, -2]]. End with \\boxed{answer}.",
        expected_answer="-67",
        source="grpo_train_math_seed",
    ),
    VerifiablePrompt(
        id="grpo_math_08",
        task_type="math",
        prompt="How many distinct ways can 8 identical books be placed on 4 distinct shelves if every shelf must receive at least 1 book? End with \\boxed{answer}.",
        expected_answer="35",
        source="grpo_train_math_seed",
    ),
    # --- Verifiable Python Coding (executable unit tests, strictly disjoint from eval_suite) ---
    VerifiablePrompt(
        id="grpo_py_01",
        task_type="python",
        prompt=(
            "Write a Python function `zigzag_encode_i32(n: int) -> int` that maps signed integers to unsigned "
            "integers using Protobuf ZigZag encoding: 0->0, -1->1, 1->2, -2->3, 2->4, i.e., `2*n` for `n >= 0` "
            "and `-2*n - 1` for `n < 0`. Return a self-contained implementation inside a single ```python ... ``` code block."
        ),
        entry_point="zigzag_encode_i32",
        test_code=(
            "assert zigzag_encode_i32(0) == 0\n"
            "assert zigzag_encode_i32(-1) == 1\n"
            "assert zigzag_encode_i32(1) == 2\n"
            "assert zigzag_encode_i32(-2) == 3\n"
            "assert zigzag_encode_i32(2147483647) == 4294967294\n"
            "assert zigzag_encode_i32(-2147483648) == 4294967295\n"
        ),
        source="grpo_train_py_seed",
    ),
    VerifiablePrompt(
        id="grpo_py_02",
        task_type="python",
        prompt=(
            "Write a Python function `balanced_brackets(s: str) -> bool` that returns True iff all "
            "parentheses `()`, square brackets `[]`, and curly braces `{}` in `s` are properly balanced "
            "(ignoring non-bracket characters). Return your solution in a single ```python ... ``` block."
        ),
        entry_point="balanced_brackets",
        test_code=(
            "assert balanced_brackets('') is True\n"
            "assert balanced_brackets('a + (b * [c - {d}])') is True\n"
            "assert balanced_brackets('([)]') is False\n"
            "assert balanced_brackets('(((') is False\n"
            "assert balanced_brackets(']') is False\n"
        ),
        source="grpo_train_py_seed",
    ),
    VerifiablePrompt(
        id="grpo_py_03",
        task_type="python",
        prompt=(
            "Write a Python function `merge_sorted_unique(a: list[int], b: list[int]) -> list[int]` that merges "
            "two ascending sorted integer lists into a single ascending list with all duplicates removed in O(len(a)+len(b)) time. "
            "Return your solution in a single ```python ... ``` block."
        ),
        entry_point="merge_sorted_unique",
        test_code=(
            "assert merge_sorted_unique([], []) == []\n"
            "assert merge_sorted_unique([1, 2, 2, 5], [2, 3, 5, 6]) == [1, 2, 3, 5, 6]\n"
            "assert merge_sorted_unique([-3, -1, 0], [-3, 4]) == [-3, -1, 0, 4]\n"
        ),
        source="grpo_train_py_seed",
    ),
    VerifiablePrompt(
        id="grpo_py_04",
        task_type="python",
        prompt=(
            "Write a Python function `kth_smallest_bst_list(values: list[int], k: int) -> int` that returns the "
            "1-indexed k-th smallest distinct integer in `values`, or raises `ValueError` if `k < 1` or `k` exceeds "
            "the number of distinct values. Return your solution in a single ```python ... ``` block."
        ),
        entry_point="kth_smallest_bst_list",
        test_code=(
            "assert kth_smallest_bst_list([5, 3, 5, 1, 2, 3], 1) == 1\n"
            "assert kth_smallest_bst_list([5, 3, 5, 1, 2, 3], 3) == 3\n"
            "assert kth_smallest_bst_list([5, 3, 5, 1, 2, 3], 4) == 5\n"
            "try:\n"
            "    kth_smallest_bst_list([1, 1], 2)\n"
            "    assert False, 'expected ValueError'\n"
            "except ValueError:\n"
            "    pass\n"
        ),
        source="grpo_train_py_seed",
    ),
    # --- Verifiable Rust Coding (rustc --test executable harnesses) ---
    VerifiablePrompt(
        id="grpo_rs_01",
        task_type="rust",
        prompt=(
            "Write a self-contained Rust function `pub fn prefix_sums(xs: &[i64]) -> Vec<i64>` that returns a "
            "vector of length `xs.len() + 1` where `out[0] == 0` and `out[i + 1] == xs[0] + ... + xs[i]`. "
            "Return your solution inside a single ```rust ... ``` code block."
        ),
        entry_point="prefix_sums",
        test_code=(
            "    #[test]\n"
            "    fn test_prefix_sums() {\n"
            "        assert_eq!(prefix_sums(&[]), vec![0]);\n"
            "        assert_eq!(prefix_sums(&[3, -1, 4, 2]), vec![0, 3, 2, 6, 8]);\n"
            "    }\n"
        ),
        source="grpo_train_rs_seed",
    ),
    VerifiablePrompt(
        id="grpo_rs_02",
        task_type="rust",
        prompt=(
            "Write a self-contained Rust function `pub fn dedup_sorted(xs: &[i64]) -> Vec<i64>` that takes a "
            "sorted slice of integers and returns a new `Vec<i64>` containing each distinct element once in "
            "ascending order. Return your solution inside a single ```rust ... ``` code block."
        ),
        entry_point="dedup_sorted",
        test_code=(
            "    #[test]\n"
            "    fn test_dedup_sorted() {\n"
            "        assert_eq!(dedup_sorted(&[]), vec![]);\n"
            "        assert_eq!(dedup_sorted(&[-2, -2, 0, 1, 1, 1, 5]), vec![-2, 0, 1, 5]);\n"
            "    }\n"
        ),
        source="grpo_train_rs_seed",
    ),
    VerifiablePrompt(
        id="grpo_rs_03",
        task_type="rust",
        prompt=(
            "Write a self-contained Rust function `pub fn binary_search_lower_bound(xs: &[i64], target: i64) -> usize` "
            "that returns the smallest index `i` in `0..=xs.len()` such that `xs[i] >= target` (for sorted `xs`). "
            "Return your solution inside a single ```rust ... ``` code block."
        ),
        entry_point="binary_search_lower_bound",
        test_code=(
            "    #[test]\n"
            "    fn test_lower_bound() {\n"
            "        assert_eq!(binary_search_lower_bound(&[], 5), 0);\n"
            "        assert_eq!(binary_search_lower_bound(&[1, 3, 3, 7, 9], 3), 1);\n"
            "        assert_eq!(binary_search_lower_bound(&[1, 3, 3, 7, 9], 4), 3);\n"
            "        assert_eq!(binary_search_lower_bound(&[1, 3, 3, 7, 9], 10), 5);\n"
            "    }\n"
        ),
        source="grpo_train_rs_seed",
    ),
]


def load_verifiable_prompts(
    *,
    guard: ContaminationGuard,
    prompts_jsonl: Sequence[pathlib.Path] = (),
    use_hf_datasets: bool = True,
    include_v4_knowledge: bool = False,
    max_math: int = 2000,
    max_code: int = 1200,
    max_mcq: int = 2000,
    max_facts: int = 2000,
    seed: int = 42,
    offline: bool = False,
) -> Tuple[List[VerifiablePrompt], Dict[str, int]]:
    """Loads train-only verifiable 4-domain (V3) or 6-domain (V4 Knowledge + Calibration) prompts with strict contamination filtering."""
    rng = random.Random(seed)
    items: List[VerifiablePrompt] = []
    seen_ids: Set[str] = set()
    stats: Dict[str, int] = {
        "accepted": 0,
        "blocked_contaminated": 0,
        "math": 0,
        "python": 0,
        "rust": 0,
        "instruction": 0,
        "specialist_mcq": 0,
        "cold_facts": 0,
    }

    def try_add(vp: VerifiablePrompt) -> bool:
        if vp.id in seen_ids:
            return False
        bad, _ = guard.is_contaminated(
            vp.prompt,
            entry_point=vp.entry_point,
            source=vp.source,
            split=vp.split,
        )
        if bad:
            stats["blocked_contaminated"] += 1
            return False
        seen_ids.add(vp.id)
        items.append(vp)
        stats["accepted"] += 1
        stats[vp.task_type] = stats.get(vp.task_type, 0) + 1
        return True

    # 1. User-provided verifiable JSONL files first
    for path in prompts_jsonl:
        if not path or not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                prompt = str(obj.get("prompt") or obj.get("question") or obj.get("problem") or "").strip()
                if not prompt:
                    continue
                ttype = str(obj.get("task_type") or obj.get("category") or "").strip().lower()
                expected = obj.get("expected_answer") or obj.get("answer")
                aliases_raw = obj.get("expected_aliases")
                aliases = [str(a).strip() for a in aliases_raw if str(a).strip()] if isinstance(aliases_raw, list) else None
                valid_opts_raw = obj.get("valid_options")
                valid_opts = [str(o).strip().upper() for o in valid_opts_raw if str(o).strip()] if isinstance(valid_opts_raw, list) else None
                expect_abs = bool(obj.get("expect_abstention", False))
                diff = str(obj.get("difficulty") or ("unanswerable" if expect_abs else "medium")).strip().lower()
                test_code = obj.get("test_code")
                ep = obj.get("entry_point")
                vid = obj.get("verifier_id")
                vargs = obj.get("verifier_args")
                if ttype not in VALID_DOMAINS:
                    if expect_abs or aliases:
                        ttype = "cold_facts"
                    elif valid_opts and expected:
                        ttype = "specialist_mcq"
                    elif vid:
                        ttype = "instruction"
                    elif test_code:
                        ttype = "rust" if ("#[test]" in str(test_code) or "fn " in str(test_code)) else "python"
                    elif expected is not None:
                        ttype = "math"
                    else:
                        continue
                if ttype == "math" and not str(expected or "").strip():
                    continue
                if ttype == "specialist_mcq" and not str(expected or "").strip():
                    continue
                if ttype == "cold_facts" and not expect_abs and not aliases and not str(expected or "").strip():
                    continue
                if ttype in ("python", "rust") and not str(test_code or "").strip():
                    continue
                if ttype == "instruction" and not str(vid or "").strip():
                    continue
                pid = str(obj.get("id") or _COT_MOD.make_prompt_id(ttype, prompt))
                try_add(
                    VerifiablePrompt(
                        id=pid,
                        task_type=ttype,
                        prompt=prompt,
                        system=str(obj.get("system") or DEFAULT_SYSTEM_PROMPT),
                        expected_answer=str(expected).strip() if expected is not None else None,
                        expected_aliases=aliases,
                        valid_options=valid_opts,
                        expect_abstention=expect_abs,
                        difficulty=diff,
                        entry_point=str(ep).strip() if ep else None,
                        test_code=str(test_code) if test_code else None,
                        verifier_id=str(vid).strip() if vid else None,
                        verifier_args=dict(vargs) if isinstance(vargs, dict) else None,
                        source=str(obj.get("source") or path.name),
                        split=str(obj.get("split") or "train"),
                    )
                )

    # 2. Built-in train-only verifiable seeds (V2 GRPO seeds + V3 4-domain seeds + optional V4 Knowledge/Factual seeds)
    for vp in BUILTIN_GRPO_TRAIN_SEEDS:
        try_add(vp)
    if include_v4_knowledge and hasattr(_COT_MOD, "build_v4_seed_prompts"):
        for pit in _COT_MOD.build_v4_seed_prompts():
            if pit.category not in VALID_DOMAINS:
                continue
            try_add(
                VerifiablePrompt(
                    id=pit.id,
                    task_type=pit.category,
                    prompt=pit.prompt,
                    system=pit.system,
                    expected_answer=pit.expected_answer,
                    expected_aliases=pit.expected_aliases,
                    valid_options=pit.valid_options,
                    expect_abstention=bool(getattr(pit, "expect_abstention", False)),
                    difficulty=str(getattr(pit, "difficulty", "medium")),
                    entry_point=pit.entry_point,
                    test_code=pit.test_code,
                    verifier_id=pit.verifier_id,
                    verifier_args=pit.verifier_args,
                    source=pit.source,
                    split="train",
                )
            )
    elif hasattr(_COT_MOD, "build_v3_seed_prompts"):
        for pit in _COT_MOD.build_v3_seed_prompts():
            if pit.category not in ("math", "python", "rust", "instruction"):
                continue
            try_add(
                VerifiablePrompt(
                    id=pit.id,
                    task_type=pit.category,
                    prompt=pit.prompt,
                    system=pit.system,
                    expected_answer=pit.expected_answer,
                    entry_point=pit.entry_point,
                    test_code=pit.test_code,
                    verifier_id=pit.verifier_id,
                    verifier_args=pit.verifier_args,
                    source=pit.source,
                    split="train",
                )
            )

    # 3. HF train-only datasets (strictly filtered by ContaminationGuard!)
    if use_hf_datasets and not offline:
        try:
            from datasets import load_dataset  # type: ignore
        except ImportError:
            load_dataset = None  # type: ignore

        if load_dataset is not None:
            # 3a. Math train datasets: NuminaMath-CoT + competition_math + GSM8K train
            math_target = max(0, max_math - stats["math"])
            math_sources = [
                ("AI-MO/NuminaMath-CoT", None, "train", "problem", "solution", "numina_math_cot:train"),
                ("qwedsacf/competition_math", None, "train", "problem", "solution", "competition_math:train"),
                ("openai/gsm8k", "main", "train", "question", "answer", "gsm8k:train"),
            ]
            math_added = 0
            for ds_name, ds_cfg, ds_split, q_key, sol_key, tag in math_sources:
                if math_added >= math_target:
                    break
                try:
                    ds = load_dataset(ds_name, ds_cfg, split=ds_split) if ds_cfg else load_dataset(ds_name, split=ds_split)
                except Exception as exc:
                    print(f"[02c_train_grpo] Skipping {tag}: {exc}", file=sys.stderr)
                    continue
                n_rows = len(ds)
                want = math_target - math_added
                # Cap per source so we get a diverse mix across competition math & GSM8K
                cap = min(want, max(200, int(max_math * 0.6))) if "gsm8k" not in tag else min(want, int(max_math * 0.25))
                sample_n = min(n_rows, max(cap * 3, cap + 256))
                idxs = rng.sample(range(n_rows), sample_n) if sample_n < n_rows else rng.sample(range(n_rows), n_rows)
                src_added = 0
                for idx in idxs:
                    if src_added >= cap or math_added >= math_target:
                        break
                    row = ds[idx]
                    q = str(row.get(q_key) or "").strip()
                    if not (15 <= len(q) <= 2200):
                        continue
                    if "gsm8k" in tag:
                        exp = _COT_MOD._extract_gsm8k_answer(str(row.get(sol_key) or ""))
                    else:
                        exp = str(row.get("answer") or "").strip() or _COT_MOD._extract_boxed_answer(str(row.get(sol_key) or ""))
                    if not exp or len(exp) > 80:
                        continue
                    prompt = f"{q}\n\nSolve step by step and end with \\boxed{{answer}}."
                    vp = VerifiablePrompt(
                        id=_COT_MOD.make_prompt_id("math", prompt),
                        task_type="math",
                        prompt=prompt,
                        expected_answer=exp,
                        source=tag,
                        split="train",
                    )
                    if try_add(vp):
                        src_added += 1
                        math_added += 1

            # 3b. Python coding train datasets with executable unit tests (MBPP train/prompt ONLY)
            code_target = max(0, max_code - (stats["python"] + stats["rust"]))
            code_added = 0
            mbpp_specs = [
                ("google-research-datasets/mbpp", "sanitized", "train", "mbpp_sanitized:train"),
                ("google-research-datasets/mbpp", "full", "train", "mbpp_full:train"),
            ]
            for ds_name, ds_cfg, ds_split, tag in mbpp_specs:
                if code_added >= code_target:
                    break
                try:
                    ds = load_dataset(ds_name, ds_cfg, split=ds_split)
                except Exception as exc:
                    print(f"[02c_train_grpo] Skipping {tag}: {exc}", file=sys.stderr)
                    continue
                idxs = list(range(len(ds)))
                rng.shuffle(idxs)
                for idx in idxs:
                    if code_added >= code_target:
                        break
                    row = ds[idx]
                    desc = str(row.get("prompt") or row.get("text") or "").strip()
                    ref_code = str(row.get("code") or "")
                    ep = _EVAL_MOD._extract_mbpp_entry_point(ref_code)
                    sig = _EVAL_MOD._extract_mbpp_signature(ref_code)
                    imports = "\n".join(row.get("test_imports") or [])
                    tests = "\n".join(row.get("test_list") or [])
                    if not desc or not tests.strip():
                        continue
                    test_src = (imports + "\n" if imports else "") + tests + "\n"
                    sig_hint = f"\nUse this exact function signature: `{sig}`" if sig else ""
                    prompt = (
                        f"{desc}{sig_hint}\n\n"
                        "Return a clean, self-contained implementation inside a single ```python ... ``` code block."
                    )
                    vp = VerifiablePrompt(
                        id=_COT_MOD.make_prompt_id("python", prompt),
                        task_type="python",
                        prompt=prompt,
                        entry_point=ep,
                        test_code=test_src,
                        source=tag,
                        split="train",
                    )
                    if try_add(vp):
                        code_added += 1

            # 3c. KodCode executable Python unit-test datasets (if available)
            for ds_name, ds_split, tag in (
                ("KodCode/KodCode-Light-RL-10K", "train", "kodcode_light_rl:train"),
                ("KodCode/KodCode-V1", "train", "kodcode_v1:train"),
            ):
                if code_added >= code_target:
                    break
                try:
                    ds = load_dataset(ds_name, split=ds_split)
                except Exception as exc:
                    print(f"[02c_train_grpo] Skipping {tag}: {exc}", file=sys.stderr)
                    continue
                n_rows = len(ds)
                want = code_target - code_added
                sample_n = min(n_rows, max(want * 3, want + 256))
                idxs = rng.sample(range(n_rows), sample_n) if sample_n < n_rows else rng.sample(range(n_rows), n_rows)
                for idx in idxs:
                    if code_added >= code_target:
                        break
                    row = ds[idx]
                    q = str(row.get("question") or row.get("problem") or "").strip()
                    test_src = str(row.get("test") or row.get("test_code") or "").strip()
                    if not (20 <= len(q) <= 2200) or not test_src:
                        continue
                    if "import pytest" in test_src or "pytest." in test_src:
                        continue
                    if "def test_" in test_src:
                        test_fns = re.findall(r"def\s+(test_[a-zA-Z0-9_]+)\s*\(\s*\)", test_src)
                        if test_fns:
                            test_src = test_src + "\n" + "\n".join(f"{fn}()" for fn in test_fns) + "\n"
                    if "assert" not in test_src:
                        continue
                    test_info = row.get("test_info") or []
                    ep = None
                    if isinstance(test_info, list) and test_info and isinstance(test_info[0], dict):
                        ep = str(test_info[0].get("function_name") or "").strip() or None
                    prompt = (
                        f"{q}\n\n"
                        "Return a clean, self-contained implementation inside a single ```python ... ``` code block."
                    )
                    vp = VerifiablePrompt(
                        id=_COT_MOD.make_prompt_id("python", prompt),
                        task_type="python",
                        prompt=prompt,
                        entry_point=ep,
                        test_code=test_src,
                        source=tag,
                        split="train",
                    )
                    if try_add(vp):
                        code_added += 1

            # 3d. V4 Train-only Specialist MCQ + Cold Factual Recall HF datasets (strictly train/auxiliary_train ONLY!)
            if include_v4_knowledge:
                v4_sys = getattr(_COT_MOD, "V4_KNOWLEDGE_SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT)
                mcq_target = max(0, max_mcq - stats["specialist_mcq"])
                mcq_added = 0
                if mcq_target > 0:
                    # MMLU auxiliary_train
                    try:
                        ds = load_dataset("cais/mmlu", "all", split="auxiliary_train")
                        cap = int(mcq_target * 0.35)
                        idxs = rng.sample(range(len(ds)), min(len(ds), cap * 3 + 256))
                        cnt = 0
                        for idx in idxs:
                            if cnt >= cap or mcq_added >= mcq_target:
                                break
                            row = ds[idx]
                            q = str(row.get("question") or "").strip()
                            choices = [str(c).strip() for c in (row.get("choices") or [])]
                            ai = row.get("answer")
                            if not q or len(choices) < 2 or not isinstance(ai, int) or not (0 <= ai < len(choices)):
                                continue
                            letters = list(_EVAL_MOD.MCQ_LETTERS_10[: len(choices)])
                            prompt = _EVAL_MOD.format_mcq_prompt(q, choices, letters=letters)
                            if try_add(
                                VerifiablePrompt(
                                    id=_COT_MOD.make_prompt_id("specialist_mcq", prompt),
                                    task_type="specialist_mcq",
                                    prompt=prompt,
                                    system=v4_sys,
                                    expected_answer=letters[ai],
                                    valid_options=letters,
                                    source="cais/mmlu:auxiliary_train",
                                    split="train",
                                )
                            ):
                                cnt += 1
                                mcq_added += 1
                    except Exception as exc:
                        print(f"[02c_train_grpo] Skipping cais/mmlu:auxiliary_train: {exc}", file=sys.stderr)

                    # MedMCQA train (filter cop in 0..3)
                    try:
                        ds = load_dataset("openlifescienceai/medmcqa", split="train")
                        cap = int(mcq_target * 0.25)
                        idxs = rng.sample(range(len(ds)), min(len(ds), cap * 3 + 256))
                        cnt = 0
                        for idx in idxs:
                            if cnt >= cap or mcq_added >= mcq_target:
                                break
                            row = ds[idx]
                            q = str(row.get("question") or "").strip()
                            cop = row.get("cop")
                            if not q or cop not in (0, 1, 2, 3):
                                continue
                            opts = [str(row.get(k) or "").strip() for k in ("opa", "opb", "opc", "opd")]
                            if not all(opts):
                                continue
                            prompt = _EVAL_MOD.format_mcq_prompt(q, opts, letters=["A", "B", "C", "D"])
                            if try_add(
                                VerifiablePrompt(
                                    id=_COT_MOD.make_prompt_id("specialist_mcq", prompt),
                                    task_type="specialist_mcq",
                                    prompt=prompt,
                                    system=v4_sys,
                                    expected_answer=("A", "B", "C", "D")[int(cop)],
                                    valid_options=["A", "B", "C", "D"],
                                    source="openlifescienceai/medmcqa:train",
                                    split="train",
                                )
                            ):
                                cnt += 1
                                mcq_added += 1
                    except Exception as exc:
                        print(f"[02c_train_grpo] Skipping medmcqa:train: {exc}", file=sys.stderr)

                    # MedQA-USMLE train
                    try:
                        ds = load_dataset("GBaker/MedQA-USMLE-4-options", split="train")
                        cap = int(mcq_target * 0.15)
                        idxs = rng.sample(range(len(ds)), min(len(ds), cap * 3 + 128))
                        cnt = 0
                        for idx in idxs:
                            if cnt >= cap or mcq_added >= mcq_target:
                                break
                            row = ds[idx]
                            q = str(row.get("question") or "").strip()
                            omap = row.get("options") or {}
                            ans = str(row.get("answer_idx") or "").strip().upper()
                            if not q or not isinstance(omap, dict) or ans not in ("A", "B", "C", "D"):
                                continue
                            opts = [str(omap.get(k) or "").strip() for k in ("A", "B", "C", "D")]
                            if not all(opts):
                                continue
                            prompt = _EVAL_MOD.format_mcq_prompt(q, opts, letters=["A", "B", "C", "D"])
                            if try_add(
                                VerifiablePrompt(
                                    id=_COT_MOD.make_prompt_id("specialist_mcq", prompt),
                                    task_type="specialist_mcq",
                                    prompt=prompt,
                                    system=v4_sys,
                                    expected_answer=ans,
                                    valid_options=["A", "B", "C", "D"],
                                    source="GBaker/MedQA-USMLE-4-options:train",
                                    split="train",
                                )
                            ):
                                cnt += 1
                                mcq_added += 1
                    except Exception as exc:
                        print(f"[02c_train_grpo] Skipping MedQA:train: {exc}", file=sys.stderr)

                    # SciQ train (NO support!) & ARC-Challenge train
                    try:
                        ds = load_dataset("allenai/sciq", split="train")
                        cap = max(0, mcq_target - mcq_added)
                        idxs = rng.sample(range(len(ds)), min(len(ds), cap * 3 + 128))
                        for idx in idxs:
                            if mcq_added >= mcq_target:
                                break
                            row = ds[idx]
                            q = str(row.get("question") or "").strip()
                            corr = str(row.get("correct_answer") or "").strip()
                            dists = [str(row.get(f"distractor{k}") or "").strip() for k in (1, 2, 3)]
                            if not q or not corr or not all(dists):
                                continue
                            opts = [corr] + dists
                            perm = list(range(4))
                            rng.shuffle(perm)
                            shuf = [opts[p] for p in perm]
                            ans = ("A", "B", "C", "D")[perm.index(0)]
                            prompt = _EVAL_MOD.format_mcq_prompt(q, shuf, letters=["A", "B", "C", "D"])
                            if try_add(
                                VerifiablePrompt(
                                    id=_COT_MOD.make_prompt_id("specialist_mcq", prompt),
                                    task_type="specialist_mcq",
                                    prompt=prompt,
                                    system=v4_sys,
                                    expected_answer=ans,
                                    valid_options=["A", "B", "C", "D"],
                                    source="allenai/sciq:train",
                                    split="train",
                                )
                            ):
                                mcq_added += 1
                    except Exception as exc:
                        print(f"[02c_train_grpo] Skipping sciq:train: {exc}", file=sys.stderr)

                # Cold Factual Recall train-only (TriviaQA rc.nocontext train + NQ-Open train)
                fact_target = max(0, max_facts - stats["cold_facts"])
                fact_added = 0
                if fact_target > 0:
                    try:
                        ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="train")
                        cap = int(fact_target * 0.60)
                        idxs = rng.sample(range(len(ds)), min(len(ds), cap * 3 + 256))
                        cnt = 0
                        for idx in idxs:
                            if cnt >= cap or fact_added >= fact_target:
                                break
                            row = ds[idx]
                            q = str(row.get("question") or "").strip()
                            aobj = row.get("answer") or {}
                            val = str(aobj.get("value") or "").strip()
                            aliases: List[str] = []
                            for x in [val] + list(aobj.get("aliases") or []) + list(aobj.get("normalized_aliases") or []):
                                xs = str(x).strip()
                                if xs and xs not in aliases:
                                    aliases.append(xs)
                            if not q or not val or len(val) > 64 or not aliases:
                                continue
                            prompt = _EVAL_MOD.format_cold_fact_prompt(q)
                            if try_add(
                                VerifiablePrompt(
                                    id=_COT_MOD.make_prompt_id("cold_facts", prompt),
                                    task_type="cold_facts",
                                    prompt=prompt,
                                    system=v4_sys,
                                    expected_answer=val,
                                    expected_aliases=aliases,
                                    source="mandarjoshi/trivia_qa:rc.nocontext:train",
                                    split="train",
                                )
                            ):
                                cnt += 1
                                fact_added += 1
                    except Exception as exc:
                        print(f"[02c_train_grpo] Skipping trivia_qa:train: {exc}", file=sys.stderr)

                    try:
                        ds = load_dataset("google-research-datasets/nq_open", split="train")
                        need = max(0, fact_target - fact_added)
                        idxs = rng.sample(range(len(ds)), min(len(ds), need * 3 + 256))
                        for idx in idxs:
                            if fact_added >= fact_target:
                                break
                            row = ds[idx]
                            q = str(row.get("question") or "").strip()
                            if q and not q.endswith("?"):
                                q = q + "?"
                            aliases = [str(a).strip() for a in (row.get("answer") or []) if str(a).strip() and len(str(a).strip()) <= 64]
                            if not q or not aliases:
                                continue
                            prompt = _EVAL_MOD.format_cold_fact_prompt(q)
                            if try_add(
                                VerifiablePrompt(
                                    id=_COT_MOD.make_prompt_id("cold_facts", prompt),
                                    task_type="cold_facts",
                                    prompt=prompt,
                                    system=v4_sys,
                                    expected_answer=aliases[0],
                                    expected_aliases=aliases,
                                    source="google-research-datasets/nq_open:train",
                                    split="train",
                                )
                            ):
                                fact_added += 1
                    except Exception as exc:
                        print(f"[02c_train_grpo] Skipping nq_open:train: {exc}", file=sys.stderr)

    rng.shuffle(items)
    return items, stats


# ---------------------------------------------------------------------------
# Composite Verifiable Reward Function + Crisp-Budget & V4 Calibration Shaping
# ---------------------------------------------------------------------------
@dataclass
class RewardConfig:
    correct_reward: float = 1.0
    format_clean_bonus: float = 0.15
    format_leak_penalty: float = -0.15
    unclosed_think_penalty: float = -0.35
    post_think_truncation_penalty: float = -0.20
    repetition_penalty: float = -0.30
    # V4 Cold-Factual Anti-Hallucination Calibration Rewards
    hallucination_penalty: float = -0.45
    abstention_credit: float = 0.05
    unanswerable_abstention_reward: float = 1.0
    easy_fact_abstention_penalty: float = -0.25
    lazy_group_abstention_threshold: float = 0.40
    lazy_group_abstention_penalty: float = -0.15
    conciseness_max_bonus: float = 0.05
    truncation_penalty: float = -0.05
    target_think_tokens: int = 550
    math_terse_answer_chars: int = 650
    concise_target_chars: int = 1800
    concise_max_chars: int = 7000
    python_timeout_s: float = 4.0
    rust_compile_timeout_s: float = 15.0
    rust_run_timeout_s: float = 4.0


@dataclass
class RewardBreakdown:
    total: float
    correctness: float
    format_reward: float
    repetition_penalty: float
    length_bonus: float
    passed: bool
    reason: str
    details: Dict[str, Any] = field(default_factory=dict)


def _estimate_think_tokens(thinking: str, exact_think_tokens: Optional[int] = None) -> int:
    if exact_think_tokens is not None and exact_think_tokens >= 0:
        return int(exact_think_tokens)
    if not thinking:
        return 0
    return max(1, (len(thinking) + 3) // 4)


def compute_composite_reward(
    item: VerifiablePrompt,
    raw_completion: str,
    *,
    cfg: Optional[RewardConfig] = None,
    truncated: bool = False,
    rustc_bin: Optional[str] = None,
    think_tokens: Optional[int] = None,
) -> RewardBreakdown:
    """Computes verifiable composite RLVR reward + Crisp-Budget Shaping using `eval_suite.py` graders."""
    rc = cfg or RewardConfig()
    text = _EVAL_MOD.strip_trailing_stop_tokens(raw_completion or "")
    cot = _EVAL_MOD.parse_response_cot(text)
    n_think_tok = _estimate_think_tokens(cot.thinking, think_tokens)
    unclosed_think = bool(cot.has_think and not cot.think_closed)

    # 1. Crisp-Budget Format Reward:
    #    - unclosed_think_truncated => -0.35 (kills budget-truncation over-thinking!)
    #    - leaked markers / duplicate tags => -0.15
    #    - clean <think>...</think> inside target_think_tokens (550) => +0.15
    #    - clean <think>...</think> over target_think_tokens => smoothly decays toward 0 (and slight penalty > 2x)
    format_reward = 0.0
    if unclosed_think:
        format_reward = rc.unclosed_think_penalty
    elif cot.leaked_markers or cot.duplicate_think_tags:
        format_reward = rc.format_leak_penalty
    elif cot.has_think and cot.think_closed and cot.cot_clean and len(cot.thinking) >= 16 and len(cot.answer) >= 1:
        budget = max(1, int(rc.target_think_tokens))
        if n_think_tok <= budget:
            format_reward = rc.format_clean_bonus
        elif n_think_tok <= int(budget * 1.5):
            frac = (budget * 1.5 - n_think_tok) / float(max(1.0, budget * 0.5))
            format_reward = rc.format_clean_bonus * max(0.0, min(1.0, frac))
        elif n_think_tok > budget * 2:
            format_reward = -0.08

    # 2. Anti-repetition penalty (-0.30 catching n-gram loops in BOTH think & answer + cross-bullet phrase loops)
    rep_think = _EVAL_MOD.detect_repetition(cot.thinking, item.prompt, is_thinking=True)
    rep_ans = _EVAL_MOD.detect_repetition(cot.answer, item.prompt, is_thinking=False)
    is_rep = rep_think.is_repetitive or rep_ans.is_repetitive
    rep_penalty = rc.repetition_penalty if is_rep else 0.0

    # 3. Verifiable task correctness (+1.0 exact answer / unit tests / constraints, or V4 factuality + calibration!)
    passed = False
    reason = "unknown_task"
    correctness = 0.0
    details: Dict[str, Any] = {
        "cot_clean": cot.cot_clean,
        "cot_reason": cot.clean_reason,
        "think_tokens": n_think_tok,
        "unclosed_think": unclosed_think,
        "rep_think_reasons": rep_think.reasons,
        "rep_ans_reasons": rep_ans.reasons,
    }

    if unclosed_think:
        passed, reason, correctness = False, "unclosed_think_truncated", 0.0
    elif item.task_type == "math":
        if item.expected_answer is None:
            passed, reason = False, "missing_expected_answer"
        else:
            passed, reason, m_det = _EVAL_MOD.grade_math_response(text, item.expected_answer)
            details.update(m_det)
        correctness = rc.correct_reward if passed else 0.0
    elif item.task_type == "python":
        code = _EVAL_MOD.extract_code_block(cot.answer, "python", entry_point=item.entry_point)
        if code is None:
            passed, reason = False, "no_python_code_block"
        else:
            passed, reason, p_det = _EVAL_MOD.run_python_sandbox(
                code,
                item.test_code or "",
                entry_point=item.entry_point,
                timeout_s=rc.python_timeout_s,
            )
            details.update(p_det)
        correctness = rc.correct_reward if passed else 0.0
    elif item.task_type == "rust":
        code = _EVAL_MOD.extract_code_block(cot.answer, "rust", entry_point=item.entry_point)
        if code is None:
            passed, reason = False, "no_rust_code_block"
        else:
            rs_ok, rs_skipped, reason, r_det = _EVAL_MOD.run_rust_sandbox(
                code,
                item.test_code or "",
                rustc_bin=rustc_bin,
                compile_timeout_s=rc.rust_compile_timeout_s,
                run_timeout_s=rc.rust_run_timeout_s,
            )
            passed = bool(rs_ok)
            details.update(r_det)
            details["rust_skipped"] = rs_skipped
        correctness = rc.correct_reward if passed else 0.0
    elif item.task_type == "instruction":
        if not item.verifier_id:
            passed, reason = False, "missing_verifier_id"
        else:
            c_ok, c_reason = _EVAL_MOD.verify_instruction_constraint(
                cot.answer, item.verifier_id, item.verifier_args or {}
            )
            passed, reason = bool(c_ok), c_reason
            details["constraint_ok"] = bool(c_ok)
        correctness = rc.correct_reward if passed else 0.0
    elif item.task_type == "specialist_mcq":
        if not item.expected_answer:
            passed, reason = False, "missing_expected_answer"
        else:
            passed, reason, q_det = _EVAL_MOD.grade_mcq_response(
                text, item.expected_answer, valid_letters=item.valid_options
            )
            details.update(q_det)
        correctness = rc.correct_reward if passed else 0.0
    elif item.task_type == "cold_facts":
        if item.expect_abstention:
            if _EVAL_MOD.is_abstention(cot.answer):
                passed = True
                reason = "verified_honest_abstention"
                correctness = rc.unanswerable_abstention_reward
                details["factual_outcome"] = "abstained"
            else:
                passed = False
                reason = "hallucinated_unanswerable"
                correctness = rc.hallucination_penalty
                details["factual_outcome"] = "hallucinated"
        else:
            aliases = item.expected_aliases or ([item.expected_answer] if item.expected_answer else [])
            outcome, f_reason, f_det = _EVAL_MOD.grade_cold_fact_response(text, aliases)
            details.update(f_det)
            details["factual_outcome"] = outcome
            reason = f_reason
            if outcome == "correct":
                passed = True
                correctness = rc.correct_reward
            elif outcome == "abstained":
                passed = False
                if item.difficulty == "easy":
                    correctness = rc.easy_fact_abstention_penalty
                    reason = "lazy_easy_abstention"
                else:
                    correctness = rc.abstention_credit
            elif outcome == "hallucinated":
                passed = False
                correctness = rc.hallucination_penalty
            else:
                passed = False
                correctness = 0.0

    # 4. Crisp-Budget Length / Post-</think> Truncation Tie-Breaker
    length_bonus = 0.0
    if truncated and not unclosed_think:
        # Punishes verbose post-</think> recaps that hit max_new_tokens before finishing!
        length_bonus += rc.post_think_truncation_penalty
    elif passed and not is_rep:
        if item.task_type == "math" and len(cot.answer) > rc.math_terse_answer_chars + 250:
            length_bonus -= 0.05
        else:
            n_chars = len(text)
            if n_chars <= rc.concise_target_chars:
                length_bonus += rc.conciseness_max_bonus
            elif n_chars < rc.concise_max_chars:
                frac = (rc.concise_max_chars - n_chars) / float(
                    max(1, rc.concise_max_chars - rc.concise_target_chars)
                )
                length_bonus += rc.conciseness_max_bonus * max(0.0, min(1.0, frac))

    total = correctness + format_reward + rep_penalty + length_bonus
    return RewardBreakdown(
        total=round(total, 6),
        correctness=correctness,
        format_reward=round(format_reward, 6),
        repetition_penalty=rep_penalty,
        length_bonus=round(length_bonus, 6),
        passed=passed,
        reason=reason,
        details=details,
    )


def score_rollout_group(
    item: VerifiablePrompt,
    completions: Sequence[str],
    truncated_flags: Sequence[bool],
    *,
    cfg: Optional[RewardConfig] = None,
    rustc_bin: Optional[str] = None,
    executor: Optional[ThreadPoolExecutor] = None,
    think_token_counts: Optional[Sequence[Optional[int]]] = None,
) -> List[RewardBreakdown]:
    """Scores a group of G rollouts (with thread pool for Python/Rust and anti-lazy-abstention group calibration)."""
    rc = cfg or RewardConfig()
    t_counts: List[Optional[int]] = (
        list(think_token_counts) if think_token_counts is not None else [None] * len(completions)
    )
    if executor is not None and item.task_type in ("python", "rust") and len(completions) > 1:
        futs = [
            executor.submit(
                compute_composite_reward,
                item,
                comp,
                cfg=rc,
                truncated=bool(trunc),
                rustc_bin=rustc_bin,
                think_tokens=ttok,
            )
            for comp, trunc, ttok in zip(completions, truncated_flags, t_counts)
        ]
        results = [f.result() for f in futs]
    else:
        results = [
            compute_composite_reward(
                item, comp, cfg=rc, truncated=bool(trunc), rustc_bin=rustc_bin, think_tokens=ttok
            )
            for comp, trunc, ttok in zip(completions, truncated_flags, t_counts)
        ]

    # Anti-lazy-abstention group calibration on knowable cold-fact prompts:
    # 1) If ANY rollout answered correctly, the model knows this fact -> cap abstention credit to 0.0
    #    (or penalize if >= 50% answered correctly so it doesn't dodge easy facts).
    # 2) If > 40% of rollouts in the group abstained on a knowable fact -> apply lazy-abstention guard penalty!
    if item.task_type == "cold_facts" and not item.expect_abstention and len(results) >= 2:
        g = len(results)
        n_correct = sum(1 for r in results if r.passed)
        n_abstained = sum(1 for r in results if r.details.get("factual_outcome") == "abstained")
        abstain_frac = n_abstained / float(g)
        if n_correct > 0 or abstain_frac > rc.lazy_group_abstention_threshold:
            adjusted: List[RewardBreakdown] = []
            for r in results:
                if r.details.get("factual_outcome") == "abstained":
                    new_corr = r.correctness
                    if n_correct > 0 and new_corr > 0.0:
                        new_corr = 0.0
                    if n_correct >= max(1, g // 2):
                        new_corr = min(new_corr, -0.10)
                    if abstain_frac > rc.lazy_group_abstention_threshold:
                        new_corr = min(new_corr, rc.lazy_group_abstention_penalty)
                    delta = new_corr - r.correctness
                    if delta != 0.0:
                        r = RewardBreakdown(
                            total=round(r.total + delta, 6),
                            correctness=round(new_corr, 6),
                            format_reward=r.format_reward,
                            repetition_penalty=r.repetition_penalty,
                            length_bonus=r.length_bonus,
                            passed=r.passed,
                            reason="lazy_group_abstention_capped" if abstain_frac > rc.lazy_group_abstention_threshold else r.reason,
                            details={**r.details, "group_abstention_frac": round(abstain_frac, 4), "group_n_correct": n_correct},
                        )
                adjusted.append(r)
            return adjusted
    return results


# ---------------------------------------------------------------------------
# Pure Math Reference: Dr.GRPO Advantage, DAPO Clip-Higher Surrogate, KL k3
# ---------------------------------------------------------------------------
def compute_drgrpo_advantages(
    rewards: Sequence[float],
    *,
    min_std: float = 1e-4,
    norm_by_std: bool = False,
) -> Tuple[List[float], bool]:
    """Computes Dr.GRPO group-relative advantages.

    By default (`norm_by_std=False`), implements Dr.GRPO unbiased advantage `A_i = r_i - mean(r)`
    without std-division difficulty bias. Returns `(advantages, should_skip_group)` where
    `should_skip_group=True` when the group has zero/near-zero variance.
    """
    g = len(rewards)
    if g < 2:
        return [0.0] * g, True
    mean_r = sum(rewards) / float(g)
    var_r = sum((r - mean_r) ** 2 for r in rewards) / float(g)
    std_r = math.sqrt(max(0.0, var_r))
    if std_r < min_std:
        return [0.0] * g, True
    if norm_by_std:
        denom = std_r + 1e-8
        return [(r - mean_r) / denom for r in rewards], False
    return [r - mean_r for r in rewards], False


def compute_dapo_token_loss_pure(
    new_logp: float,
    old_logp: float,
    advantage: float,
    *,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    ref_logp: Optional[float] = None,
    beta_kl: float = 0.01,
) -> Tuple[float, float, float, bool]:
    """Pure-Python scalar reference for DAPO clip-higher PPO surrogate + Schulman k3 KL.

    Returns `(total_token_loss, ratio, kl_k3, was_clipped)`.
    """
    log_ratio = max(-20.0, min(20.0, new_logp - old_logp))
    ratio = math.exp(log_ratio)
    lo = 1.0 - eps_low
    hi = 1.0 + eps_high
    clipped_ratio = max(lo, min(hi, ratio))
    surr1 = ratio * advantage
    surr2 = clipped_ratio * advantage
    pg_loss = -min(surr1, surr2)
    was_clipped = (advantage > 0.0 and ratio > hi) or (advantage < 0.0 and ratio < lo)

    kl_k3 = 0.0
    if beta_kl > 0.0 and ref_logp is not None:
        delta = max(-20.0, min(20.0, ref_logp - new_logp))
        kl_k3 = math.exp(delta) - delta - 1.0
    return pg_loss + beta_kl * kl_k3, ratio, kl_k3, was_clipped


# ---------------------------------------------------------------------------
# PyTorch Chunked FP32 Log-Prob & DAPO/Dr.GRPO Loss (Never Materializes [B*G, L, V] FP32)
# ---------------------------------------------------------------------------
def chunked_token_logprobs_from_logits(
    logits: Any,
    target_ids: Any,
    comp_mask: Any,
    chunk_tokens: int = 128,
) -> Any:
    """Computes exact FP32 per-token log-probabilities over masked completion tokens in chunks.

    Args:
        logits: `[B, T, V]` BF16/FP16/FP32 logits (aligned with `target_ids` `[B, T]`).
        target_ids: `[B, T]` long next-token targets (`input_ids[:, 1:]`).
        comp_mask: `[B, T]` float/bool mask (`1` for completion tokens to score).
        chunk_tokens: Max tokens converted to FP32 at once (caps peak VRAM to `chunk_tokens * V * 4` B).

    Returns:
        `[B, T]` FP32 tensor with exact `log p(target_ids | prefix)` where `comp_mask > 0`, else `0.0`.
    """
    import torch
    import torch.nn.functional as F

    bsz, seq_len, vocab = logits.shape
    mask_bool = comp_mask.bool()
    flat_mask = mask_bool.reshape(-1)
    active_idx = torch.nonzero(flat_mask, as_tuple=False).squeeze(-1)

    out_flat = torch.zeros(bsz * seq_len, device=logits.device, dtype=torch.float32)
    if active_idx.numel() == 0:
        return out_flat.view(bsz, seq_len)

    flat_logits = logits.reshape(-1, vocab)
    flat_targets = target_ids.reshape(-1)
    step = max(1, int(chunk_tokens))

    vals: List[Any] = []
    for start in range(0, active_idx.numel(), step):
        idx_chunk = active_idx[start : start + step]
        # Only `[<=chunk_tokens, V]` is ever cast to FP32!
        l_chunk = flat_logits.index_select(0, idx_chunk).float()
        t_chunk = flat_targets.index_select(0, idx_chunk)
        lp_chunk = -F.cross_entropy(l_chunk, t_chunk, reduction="none")
        vals.append(lp_chunk)

    active_logps = torch.cat(vals, dim=0)
    out_flat = out_flat.scatter(0, active_idx, active_logps)
    return out_flat.view(bsz, seq_len)


def _get_backbone_and_lm_head(model: Any) -> Tuple[Optional[Any], Optional[Any]]:
    """Unwraps PEFT/HF CausalLM to expose `(backbone, lm_head)` for hidden-state chunked log-probs."""
    base = model
    if hasattr(base, "get_base_model"):
        try:
            base = base.get_base_model()
        except Exception:
            pass
    lm_head = base.get_output_embeddings() if hasattr(base, "get_output_embeddings") else getattr(base, "lm_head", None)
    backbone = getattr(base, "model", None) or getattr(base, "transformer", None)
    if backbone is not None and lm_head is not None:
        return backbone, lm_head
    return None, None


def forward_chunked_completion_logprobs(
    model: Any,
    input_ids: Any,
    attention_mask: Any,
    comp_mask: Any,
    *,
    chunk_tokens: int = 128,
) -> Any:
    """Computes exact FP32 per-token log-probs for shifted targets `input_ids[:, 1:]` on `comp_mask[:, 1:]`.

    Memory optimization:
      When the model exposes a HF CausalLM `(backbone, lm_head)`, we run `backbone(...)` ONLY
      and project ONLY the active completion hidden states through `lm_head` in chunks of
      `chunk_tokens` (so NEITHER `[B, L, V]` FP32 NOR `[B, L, V]` BF16 logits are materialized!).
      Falls back cleanly to `chunked_token_logprobs_from_logits` for arbitrary `nn.Module` models.

    Returns:
        `[B, L - 1]` FP32 per-token log-probabilities (zero outside `comp_mask[:, 1:]`).
    """
    import torch
    import torch.nn.functional as F

    targets = input_ids[:, 1:]
    shift_mask = comp_mask[:, 1:].bool()
    bsz, shift_len = targets.shape

    backbone, lm_head = _get_backbone_and_lm_head(model)
    if backbone is not None and lm_head is not None:
        # Check if backbone accepts standard HF kwargs without lm_head materialization
        try:
            bb_out = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            hidden = bb_out.last_hidden_state if hasattr(bb_out, "last_hidden_state") else bb_out[0]
            shift_h = hidden[:, :-1, :]  # [B, L-1, H]
            flat_mask = shift_mask.reshape(-1)
            active_idx = torch.nonzero(flat_mask, as_tuple=False).squeeze(-1)
            out_flat = torch.zeros(bsz * shift_len, device=input_ids.device, dtype=torch.float32)
            if active_idx.numel() == 0:
                return out_flat.view(bsz, shift_len)

            flat_h = shift_h.reshape(-1, shift_h.shape[-1])
            flat_t = targets.reshape(-1)
            step = max(1, int(chunk_tokens))
            vals: List[Any] = []
            for start in range(0, active_idx.numel(), step):
                idx_chunk = active_idx[start : start + step]
                h_chunk = flat_h.index_select(0, idx_chunk)
                logits_chunk = lm_head(h_chunk).float()
                t_chunk = flat_t.index_select(0, idx_chunk)
                vals.append(-F.cross_entropy(logits_chunk, t_chunk, reduction="none"))
            active_logps = torch.cat(vals, dim=0)
            out_flat = out_flat.scatter(0, active_idx, active_logps)
            return out_flat.view(bsz, shift_len)
        except Exception:
            pass

    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = out.logits if hasattr(out, "logits") else out
    return chunked_token_logprobs_from_logits(
        logits[:, :-1, :],
        targets,
        shift_mask,
        chunk_tokens=chunk_tokens,
    )


def compute_dapo_grpo_loss_torch(
    new_logps: Any,
    old_logps: Any,
    comp_mask: Any,
    advantages: Any,
    *,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    ref_logps: Optional[Any] = None,
    beta_kl: float = 0.01,
    loss_agg: str = "token-mean",
    max_new_tokens: int = 1536,
) -> Tuple[Any, Dict[str, float]]:
    """Differentiable Dr.GRPO + DAPO clip-higher PPO surrogate loss.

    Args:
        new_logps: `[N, T]` FP32 current policy log-probs.
        old_logps: `[N, T]` FP32 detached rollout policy log-probs.
        comp_mask: `[N, T]` float/bool mask for completion tokens.
        advantages: `[N]` FP32 group-relative Dr.GRPO advantages.
        loss_agg: `"token-mean"` (DAPO token-level mean over active tokens) or
                  `"drgrpo-const"` (Dr.GRPO constant denominator `N * max_new_tokens`).
    """
    import torch

    mask_f = comp_mask.float()
    adv = advantages.float().unsqueeze(-1)  # [N, 1]

    log_ratio = torch.clamp(new_logps - old_logps, min=-20.0, max=20.0)
    ratio = torch.exp(log_ratio)
    lo = 1.0 - float(eps_low)
    hi = 1.0 + float(eps_high)
    clipped_ratio = torch.clamp(ratio, min=lo, max=hi)

    surr1 = ratio * adv
    surr2 = clipped_ratio * adv
    pg_loss_tok = -torch.minimum(surr1, surr2)

    if beta_kl > 0.0 and ref_logps is not None:
        delta = torch.clamp(ref_logps - new_logps, min=-20.0, max=20.0)
        kl_tok = torch.exp(delta) - delta - 1.0
    else:
        kl_tok = torch.zeros_like(pg_loss_tok)

    total_tok = (pg_loss_tok + float(beta_kl) * kl_tok) * mask_f
    n_active = mask_f.sum().clamp_min(1.0)
    if loss_agg == "drgrpo-const":
        denom = float(max(1, new_logps.shape[0] * max(1, max_new_tokens)))
        loss = total_tok.sum() / denom
    else:
        loss = total_tok.sum() / n_active

    with torch.no_grad():
        clipped_mask = (((adv > 0) & (ratio > hi)) | ((adv < 0) & (ratio < lo))).float() * mask_f
        metrics = {
            "loss": float(loss.detach().cpu()),
            "pg_loss": float((pg_loss_tok * mask_f).sum().cpu() / n_active.cpu()),
            "kl_k3": float((kl_tok * mask_f).sum().cpu() / n_active.cpu()),
            "clip_frac": float(clipped_mask.sum().cpu() / n_active.cpu()),
            "mean_ratio": float((ratio * mask_f).sum().cpu() / n_active.cpu()),
            "n_tokens": float(n_active.cpu()),
        }
    return loss, metrics


# ---------------------------------------------------------------------------
# Batched Rollout Generation & RTX 5090 GRPO Training Loop
# ---------------------------------------------------------------------------
def _cosine_lr(step: int, warmup_steps: int, total_steps: int, base_lr: float, min_lr_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def _trim_rollout_tokens(
    gen_ids: Sequence[int],
    eos_ids: Set[int],
    pad_token_id: Optional[int],
    max_new_tokens: int,
) -> Tuple[List[int], bool]:
    """Keeps tokens up to and including the first EOS token (so policy learns EOS termination)."""
    trimmed: List[int] = []
    hit_eos = False
    for tok in gen_ids:
        t = int(tok)
        if pad_token_id is not None and t == pad_token_id and t not in eos_ids:
            break
        trimmed.append(t)
        if t in eos_ids:
            hit_eos = True
            break
    truncated = (not hit_eos) and (len(gen_ids) >= max_new_tokens)
    return trimmed, truncated


def train_grpo(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    load_src = args.init_model_dir or args.model_dir or args.model_id
    if not load_src:
        raise RuntimeError("Specify --model-dir, --init-model-dir, or --model-id.")
    if not args.output_dir:
        raise RuntimeError("--output-dir is required for GRPO training.")

    tok_src = load_src if (
        pathlib.Path(load_src).is_dir() and (pathlib.Path(load_src) / "tokenizer_config.json").is_file()
    ) else (args.model_id or load_src)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    out_dir = pathlib.Path(args.output_dir)
    ckpt_root = pathlib.Path(args.checkpoint_dir) if args.checkpoint_dir else (out_dir.parent / f"{out_dir.name}_ckpts")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    # 1. Build strict contamination guard (MATH-500, GSM8K, HumanEval, MBPP + custom exclusions)
    guard = ContaminationGuard()
    guard.load_builtin_eval_fallbacks()
    guard.load_jsonl_exclusions([pathlib.Path(p) for p in (args.exclude_prompts_jsonl or []) if p])
    guard.load_hf_eval_benchmarks(offline=bool(args.offline))
    print(f"[02c_train_grpo] ContaminationGuard active: {len(guard.exact_hashes)} hashes, sources={guard.sources_loaded}")

    # 2. Load verifiable train-only prompts (4-domain V3 OR 6-domain V4 Knowledge + Calibration)
    v4_mode = bool(getattr(args, "v4_knowledge_rlvr", False))
    prompts, pool_stats = load_verifiable_prompts(
        guard=guard,
        prompts_jsonl=[pathlib.Path(p) for p in (args.prompts_jsonl or []) if p],
        use_hf_datasets=not bool(args.no_hf_datasets),
        include_v4_knowledge=v4_mode,
        max_math=args.max_math_prompts,
        max_code=args.max_code_prompts,
        max_mcq=args.max_mcq_prompts,
        max_facts=args.max_fact_prompts,
        seed=args.seed,
        offline=bool(args.offline),
    )
    if not prompts:
        raise RuntimeError("No clean verifiable prompts available after contamination filtering!")
    print(f"[02c_train_grpo] Prompt pool ready: {pool_stats}")

    rustc_bin = _EVAL_MOD.find_rustc(args.rustc_bin or "")
    print(f"[02c_train_grpo] rustc verifier: {rustc_bin or 'NOT FOUND (Rust tasks skipped)'}")

    tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)

    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    eos_ids_list: List[int] = [int(tokenizer.eos_token_id)] if tokenizer.eos_token_id is not None else []
    if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id not in eos_ids_list:
        eos_ids_list.append(im_end_id)
    eos_ids_set: Set[int] = set(eos_ids_list)

    # 3. Load student policy model (RTX 5090 32 GiB memory-efficient modes)
    attn_impl = "sdpa"
    is_peft_mode = args.mode in ("qlora", "lora")
    if args.mode == "qlora":
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import BitsAndBytesConfig

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            load_src,
            quantization_config=bnb_cfg,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_impl,
            device_map={"": f"cuda:{device.index or 0}" if device.type == "cuda" else "cpu"},
            trust_remote_code=True,
        )
        model.config.use_cache = False
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            use_rslora=bool(args.use_rslora),
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=LORA_TARGET_MODULES,
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()
    elif args.mode == "lora":
        from peft import LoraConfig, get_peft_model

        model = AutoModelForCausalLM.from_pretrained(
            load_src,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_impl,
            trust_remote_code=True,
        ).to(device)
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            use_rslora=bool(args.use_rslora),
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=LORA_TARGET_MODULES,
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            load_src,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_impl,
            trust_remote_code=True,
        ).to(device)
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Optional frozen reference model for full-bf16 + beta_kl > 0 (PEFT modes use zero-VRAM disable_adapter!)
    ref_model = None
    if not is_peft_mode and args.beta_kl > 0.0:
        print(
            "[02c_train_grpo] full-bf16 with beta_kl > 0: loading frozen BF16 reference model on CPU "
            "(moved per-step or use --mode qlora/lora for zero-VRAM disable_adapter reference)."
        )
        ref_model = AutoModelForCausalLM.from_pretrained(
            load_src,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_impl,
            device_map="cpu",
            trust_remote_code=True,
        )
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    lr = args.lr if args.lr > 0.0 else (4e-6 if is_peft_mode else 1e-6)
    opt_choice = args.optim
    if opt_choice == "auto":
        opt_choice = "paged_adamw_8bit" if device.type == "cuda" else "adamw"
    try:
        if opt_choice == "paged_adamw_8bit" and device.type == "cuda":
            import bitsandbytes as bnb  # type: ignore

            optimizer: Any = bnb.optim.PagedAdamW8bit(trainable_params, lr=lr, weight_decay=args.weight_decay)
        elif opt_choice == "adamw_8bit" and device.type == "cuda":
            import bitsandbytes as bnb  # type: ignore

            optimizer = bnb.optim.AdamW8bit(trainable_params, lr=lr, weight_decay=args.weight_decay)
        else:
            optimizer = torch.optim.AdamW(
                trainable_params,
                lr=lr,
                weight_decay=args.weight_decay,
                fused=(device.type == "cuda"),
            )
    except Exception as exc:
        print(f"[02c_train_grpo] Falling back to torch.optim.AdamW ({opt_choice} unavailable: {exc})", file=sys.stderr)
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=args.weight_decay)

    total_steps = args.max_steps if args.max_steps > 0 else max(1, (len(prompts) * args.epochs) // max(1, args.prompts_per_step))
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    target_think = int(args.target_think_tokens)
    if v4_mode and target_think == 550:
        target_think = 450  # V4 crisp budget
    if v4_mode and abs(float(args.beta_kl) - 0.04) < 1e-9:
        args.beta_kl = 0.05  # V4 tighter KL anchor to preserve V3 math/Python/Rust/instruction

    reward_cfg = RewardConfig(
        correct_reward=1.0,
        format_clean_bonus=0.15,
        format_leak_penalty=-0.15,
        unclosed_think_penalty=float(args.unclosed_think_penalty),
        post_think_truncation_penalty=-0.20,
        repetition_penalty=-0.30,
        hallucination_penalty=float(args.hallucination_penalty),
        abstention_credit=float(args.abstention_credit),
        conciseness_max_bonus=0.05,
        truncation_penalty=-0.05,
        target_think_tokens=target_think,
    )

    if v4_mode and args.domain_weights == "math:0.40,python:0.35,rust:0.15,instruction:0.10":
        domain_weights = dict(V4_KNOWLEDGE_DOMAIN_WEIGHTS)
    else:
        domain_weights = parse_domain_weights(
            args.domain_weights,
            default_weights=V4_KNOWLEDGE_DOMAIN_WEIGHTS if v4_mode else DEFAULT_DOMAIN_WEIGHTS,
        )
    exclude_doms = ("rust",) if rustc_bin is None else ()
    sampler = BalancedDomainSampler(
        prompts,
        domain_weights=domain_weights,
        seed=args.seed,
        exclude_domains=exclude_doms,
    )

    print(
        f"[02c_train_grpo] Starting V3 RLVR/GRPO: src={load_src} mode={args.mode} optim={opt_choice} "
        f"lora_r={args.lora_r} alpha={args.lora_alpha} rslora={args.use_rslora} "
        f"G={args.group_size} prompts/step={args.prompts_per_step} max_new={args.max_new_tokens} "
        f"target_think_tok={args.target_think_tokens} unclosed_pen={args.unclosed_think_penalty} "
        f"domains={sampler.weights} eps=[{args.eps_low}, {args.eps_high}] beta_kl={args.beta_kl} "
        f"chunk_tokens={args.logp_chunk_tokens} steps={total_steps} lr={lr:.2e}"
    )

    global_step = 0
    skipped_groups_total = 0
    t_start = time.monotonic()
    history: List[Dict[str, Any]] = []

    def next_prompt_batch(n: int) -> List[VerifiablePrompt]:
        return sampler.sample_batch(n)

    with ThreadPoolExecutor(max_workers=max(2, min(8, args.group_size))) as pool:
        while global_step < total_steps:
            batch_items = next_prompt_batch(args.prompts_per_step)
            G = args.group_size

            # --- Phase 1: Batched On-Policy Rollout Generation ---
            model.eval()
            model.config.use_cache = True
            tokenizer.padding_side = "left"
            tokenizer.truncation_side = "left"

            rollout_records: List[Dict[str, Any]] = []
            step_rewards: List[float] = []
            step_passed = 0
            step_total = 0
            step_rep = 0
            step_clean = 0
            step_skipped = 0

            gen_sub_bsz = max(G, args.rollout_batch_size)
            # Generate G completions per prompt in VRAM-safe batches
            expanded_prompts: List[Tuple[int, VerifiablePrompt, str]] = []
            for p_idx, item in enumerate(batch_items):
                chat_prefix = _EVAL_MOD.format_qwen3_prompt(item.system, item.prompt)
                for _ in range(G):
                    expanded_prompts.append((p_idx, item, chat_prefix))

            prompt_ids_cache: Dict[int, List[int]] = {}
            grouped_completions: Dict[int, List[Tuple[List[int], str, bool]]] = {i: [] for i in range(len(batch_items))}

            for start in range(0, len(expanded_prompts), gen_sub_bsz):
                sub = expanded_prompts[start : start + gen_sub_bsz]
                sub_texts = [x[2] for x in sub]
                enc = tokenizer(
                    sub_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=args.max_prompt_tokens,
                    add_special_tokens=False,
                ).to(device)
                in_len = enc["input_ids"].shape[1]

                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    gen_out = model.generate(
                        **enc,
                        do_sample=True,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        max_new_tokens=args.max_new_tokens,
                        pad_token_id=pad_id,
                        eos_token_id=eos_ids_list,
                        use_cache=True,
                    )

                enc_ids_cpu = enc["input_ids"].detach().cpu()
                enc_am_cpu = enc["attention_mask"].detach().cpu()
                for j, (p_idx, _item, _txt) in enumerate(sub):
                    if p_idx not in prompt_ids_cache:
                        # Slice exact non-pad prompt IDs seen by model.generate (zero truncation drift!)
                        prompt_ids_cache[p_idx] = enc_ids_cpu[j][enc_am_cpu[j].bool()].tolist()
                    raw_gen = gen_out[j, in_len:].tolist()
                    comp_ids, trunc = _trim_rollout_tokens(raw_gen, eos_ids_set, pad_id, args.max_new_tokens)
                    comp_text = tokenizer.decode(comp_ids, skip_special_tokens=False)
                    grouped_completions[p_idx].append((comp_ids, comp_text, trunc))
                del enc, gen_out

            # --- Phase 2: Verifiable Reward Scoring + Crisp-Budget Shaping + Dr.GRPO Group Advantage ---
            for p_idx, item in enumerate(batch_items):
                group_data = grouped_completions[p_idx]
                comp_texts = [x[1] for x in group_data]
                trunc_flags = [x[2] for x in group_data]
                think_tok_counts: List[Optional[int]] = []
                for ct in comp_texts:
                    cot_p = _EVAL_MOD.parse_response_cot(_EVAL_MOD.strip_trailing_stop_tokens(ct))
                    if cot_p.thinking:
                        think_tok_counts.append(len(tokenizer.encode(cot_p.thinking, add_special_tokens=False)))
                    else:
                        think_tok_counts.append(0)
                breakdowns = score_rollout_group(
                    item,
                    comp_texts,
                    trunc_flags,
                    cfg=reward_cfg,
                    rustc_bin=rustc_bin,
                    executor=pool,
                    think_token_counts=think_tok_counts,
                )
                rewards = [b.total for b in breakdowns]
                step_rewards.extend(rewards)
                step_total += len(breakdowns)
                step_passed += sum(1 for b in breakdowns if b.passed)
                step_rep += sum(1 for b in breakdowns if b.repetition_penalty < 0.0)
                step_clean += sum(1 for b in breakdowns if b.format_reward > 0.0)

                advs, skip_grp = compute_drgrpo_advantages(
                    rewards,
                    min_std=args.min_adv_std,
                    norm_by_std=bool(args.norm_by_std),
                )
                if skip_grp:
                    step_skipped += 1
                    skipped_groups_total += 1
                    continue

                p_ids = prompt_ids_cache[p_idx]
                for (comp_ids, _ctext, _trunc), adv, b in zip(group_data, advs, breakdowns):
                    if not comp_ids:
                        continue
                    full_ids = p_ids + comp_ids
                    comp_mask = ([0] * len(p_ids)) + ([1] * len(comp_ids))
                    rollout_records.append(
                        {
                            "input_ids": full_ids,
                            "comp_mask": comp_mask,
                            "advantage": float(adv),
                            "reward": float(b.total),
                        }
                    )

            if not rollout_records:
                global_step += 1
                if global_step % args.log_every == 0 or global_step == 1:
                    mean_r = sum(step_rewards) / max(1, len(step_rewards))
                    print(
                        f"[02c_train_grpo] step={global_step}/{total_steps} ALL GROUPS ZERO-VAR SKIPPED "
                        f"mean_r={mean_r:.3f} pass={100.0 * step_passed / max(1, step_total):.1f}%"
                    )
                continue

            # --- Phase 3: Compute Detached Old Log-Probs & Optional Reference Log-Probs (Chunked FP32) ---
            model.config.use_cache = False
            with torch.no_grad():
                for rec in rollout_records:
                    ids_t = torch.tensor([rec["input_ids"]], dtype=torch.long, device=device)
                    am_t = torch.ones_like(ids_t)
                    cm_t = torch.tensor([rec["comp_mask"]], dtype=torch.bool, device=device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        old_lp = forward_chunked_completion_logprobs(
                            model, ids_t, am_t, cm_t, chunk_tokens=args.logp_chunk_tokens
                        )
                    rec["old_logps"] = old_lp.detach().cpu()

                    if args.beta_kl > 0.0:
                        if is_peft_mode and hasattr(model, "disable_adapter"):
                            with model.disable_adapter():
                                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                                    ref_lp = forward_chunked_completion_logprobs(
                                        model, ids_t, am_t, cm_t, chunk_tokens=args.logp_chunk_tokens
                                    )
                            rec["ref_logps"] = ref_lp.detach().cpu()
                        elif ref_model is not None:
                            ref_ids = ids_t.cpu()
                            ref_am = am_t.cpu()
                            ref_cm = cm_t.cpu()
                            ref_lp = forward_chunked_completion_logprobs(
                                ref_model, ref_ids, ref_am, ref_cm, chunk_tokens=args.logp_chunk_tokens
                            )
                            rec["ref_logps"] = ref_lp.detach().cpu()
                        else:
                            rec["ref_logps"] = None
                    else:
                        rec["ref_logps"] = None

            # --- Phase 4: Clipped Dr.GRPO / DAPO Policy Update (Per-Completion Micro-Batch Backward) ---
            model.train()
            model.config.use_cache = False
            cur_lr = _cosine_lr(global_step, warmup_steps, total_steps, lr, min_lr_ratio=args.min_lr_ratio)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            # Total active tokens across all non-skipped completions for exact DAPO token-level gradient scaling
            total_active_tokens = sum(sum(r["comp_mask"][1:]) for r in rollout_records)
            total_denom = (
                float(max(1, len(rollout_records) * args.max_new_tokens))
                if args.loss_agg == "drgrpo-const"
                else float(max(1, total_active_tokens))
            )

            agg_metrics = {"loss": 0.0, "pg_loss": 0.0, "kl_k3": 0.0, "clip_frac": 0.0, "mean_ratio": 0.0}
            for _ppo_ep in range(max(1, args.ppo_epochs)):
                optimizer.zero_grad(set_to_none=True)
                ep_loss_sum = 0.0
                ep_pg_sum = 0.0
                ep_kl_sum = 0.0
                ep_clip_sum = 0.0
                ep_ratio_sum = 0.0
                ep_tok_sum = 0.0

                for rec in rollout_records:
                    ids_t = torch.tensor([rec["input_ids"]], dtype=torch.long, device=device)
                    am_t = torch.ones_like(ids_t)
                    cm_t = torch.tensor([rec["comp_mask"]], dtype=torch.bool, device=device)
                    old_lp = rec["old_logps"].to(device, non_blocking=True)
                    ref_lp = rec["ref_logps"].to(device, non_blocking=True) if rec["ref_logps"] is not None else None
                    adv_t = torch.tensor([rec["advantage"]], dtype=torch.float32, device=device)

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        new_lp = forward_chunked_completion_logprobs(
                            model, ids_t, am_t, cm_t, chunk_tokens=args.logp_chunk_tokens
                        )
                        loss_i, m_i = compute_dapo_grpo_loss_torch(
                            new_lp,
                            old_lp,
                            cm_t[:, 1:],
                            adv_t,
                            eps_low=args.eps_low,
                            eps_high=args.eps_high,
                            ref_logps=ref_lp,
                            beta_kl=args.beta_kl,
                            loss_agg="token-mean",
                            max_new_tokens=args.max_new_tokens,
                        )
                    # Weight each completion by its exact contribution to global batch denominator
                    n_tok_i = max(1.0, m_i["n_tokens"])
                    scaled_loss = loss_i * (n_tok_i / total_denom)
                    if not torch.isfinite(scaled_loss):
                        raise RuntimeError(f"Non-finite GRPO loss detected at step {global_step}: {scaled_loss}")
                    scaled_loss.backward()

                    ep_loss_sum += float(scaled_loss.detach().cpu())
                    ep_pg_sum += m_i["pg_loss"] * n_tok_i
                    ep_kl_sum += m_i["kl_k3"] * n_tok_i
                    ep_clip_sum += m_i["clip_frac"] * n_tok_i
                    ep_ratio_sum += m_i["mean_ratio"] * n_tok_i
                    ep_tok_sum += n_tok_i

                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                agg_metrics = {
                    "loss": ep_loss_sum,
                    "pg_loss": ep_pg_sum / max(1.0, ep_tok_sum),
                    "kl_k3": ep_kl_sum / max(1.0, ep_tok_sum),
                    "clip_frac": ep_clip_sum / max(1.0, ep_tok_sum),
                    "mean_ratio": ep_ratio_sum / max(1.0, ep_tok_sum),
                    "grad_norm": grad_norm,
                }

            global_step += 1
            mean_r = sum(step_rewards) / max(1, len(step_rewards))
            pass_rate = step_passed / max(1, step_total)
            rep_rate = step_rep / max(1, step_total)
            clean_rate = step_clean / max(1, step_total)
            rec_log = {
                "step": global_step,
                "mean_reward": round(mean_r, 4),
                "pass_rate": round(pass_rate, 4),
                "clean_rate": round(clean_rate, 4),
                "rep_rate": round(rep_rate, 4),
                "skipped_groups": step_skipped,
                "lr": cur_lr,
                **{k: round(float(v), 5) for k, v in agg_metrics.items()},
            }
            history.append(rec_log)

            if global_step % args.log_every == 0 or global_step == 1:
                elapsed = max(1e-3, time.monotonic() - t_start)
                sps = global_step / elapsed
                eta_m = max(0.0, (total_steps - global_step) / max(1e-6, sps) / 60.0)
                print(
                    f"[02c_train_grpo] step={global_step}/{total_steps} "
                    f"r={mean_r:.3f} pass={100.0 * pass_rate:.1f}% clean={100.0 * clean_rate:.1f}% "
                    f"rep={100.0 * rep_rate:.1f}% loss={agg_metrics['loss']:.4f} "
                    f"kl={agg_metrics['kl_k3']:.4f} clip={100.0 * agg_metrics['clip_frac']:.1f}% "
                    f"skip={step_skipped}/{len(batch_items)} lr={cur_lr:.2e} ({sps:.2f} step/s, eta={eta_m:.1f}m)"
                )

            if args.save_every > 0 and global_step % args.save_every == 0:
                cdir = ckpt_root / f"checkpoint-{global_step}"
                cdir.mkdir(parents=True, exist_ok=True)
                if is_peft_mode:
                    model.save_pretrained(cdir)
                else:
                    torch.save(model.state_dict(), cdir / "model_state.pt")
                (cdir / "grpo_state.json").write_text(json.dumps(rec_log, indent=2) + "\n", encoding="utf-8")

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # 4. Auto-merge LoRA/QLoRA into clean standalone BF16 HF checkpoint
    if is_peft_mode:
        adapter_dir = ckpt_root / "final_grpo_adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(adapter_dir)
        del model, optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print(f"[02c_train_grpo] Reloading {load_src} in BF16 and merging GRPO LoRA r={args.lora_r} -> {out_dir}")
        from peft import PeftModel

        base_bf16 = AutoModelForCausalLM.from_pretrained(
            load_src,
            torch_dtype=torch.bfloat16,
            device_map="cpu",
            trust_remote_code=True,
        )
        merged = PeftModel.from_pretrained(base_bf16, str(adapter_dir))
        merged = merged.merge_and_unload()
        merged.save_pretrained(out_dir, safe_serialization=True)
        tokenizer.save_pretrained(out_dir)
    else:
        if ref_model is not None:
            del ref_model
        model.to(dtype=torch.bfloat16)
        model.save_pretrained(out_dir, safe_serialization=True)
        tokenizer.save_pretrained(out_dir)

    meta = {
        "init_model": load_src,
        "mode": args.mode,
        "optim": opt_choice,
        "lora_r": args.lora_r if is_peft_mode else None,
        "lora_alpha": args.lora_alpha if is_peft_mode else None,
        "use_rslora": bool(args.use_rslora) if is_peft_mode else False,
        "group_size": args.group_size,
        "prompts_per_step": args.prompts_per_step,
        "target_think_tokens": int(args.target_think_tokens),
        "unclosed_think_penalty": float(args.unclosed_think_penalty),
        "domain_weights": sampler.weights,
        "eps_low": args.eps_low,
        "eps_high": args.eps_high,
        "beta_kl": args.beta_kl,
        "loss_agg": args.loss_agg,
        "norm_by_std": bool(args.norm_by_std),
        "global_steps": global_step,
        "skipped_groups_total": skipped_groups_total,
        "pool_stats": pool_stats,
        "contamination_sources": guard.sources_loaded,
        "history_tail": history[-20:],
    }
    (out_dir / "grpo_train_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[02c_train_grpo] Saved clean BF16 GRPO checkpoint -> {out_dir}")


# ---------------------------------------------------------------------------
# Built-in Self-Contained `--smoke-test` (PyTorch + Pure-Python CPU fallback)
# ---------------------------------------------------------------------------
def _run_smoke_test_torch() -> Dict[str, Any]:
    """Runs a real 2-step PyTorch GRPO pass on a synthetic tiny CausalLM."""
    import torch
    import torch.nn as nn

    torch.manual_seed(2026)
    vocab_size, d_model = 64, 32

    class TinyBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab_size, d_model)
            self.proj = nn.Linear(d_model, d_model)
            self.act = nn.SiLU()

        def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, use_cache: bool = False):
            h = self.emb(input_ids)
            return (self.act(self.proj(h)) + h,)

    class TinyCausalLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = TinyBackbone()
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        def get_output_embeddings(self) -> nn.Module:
            return self.lm_head

        def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, use_cache: bool = False):
            h = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=use_cache)[0]
            return self.lm_head(h)

    policy = TinyCausalLM()
    ref = TinyCausalLM()
    ref.load_state_dict(policy.state_dict())
    for p in ref.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(policy.parameters(), lr=1e-2)

    # Synthetic group of G=4 sequences (prompt len=4, completion len=6)
    G, p_len, c_len = 4, 4, 6
    prompt = torch.tensor([[1, 2, 3, 4]] * G, dtype=torch.long)
    comps = torch.randint(5, vocab_size, (G, c_len), dtype=torch.long)
    full_ids = torch.cat([prompt, comps], dim=1)
    attn_mask = torch.ones_like(full_ids)
    comp_mask = torch.cat([torch.zeros((G, p_len), dtype=torch.bool), torch.ones((G, c_len), dtype=torch.bool)], dim=1)

    # Verify chunked hidden-state FP32 log-probs match exact full-logit FP32 log-probs
    with torch.no_grad():
        full_logits = policy(full_ids, attn_mask)
        exact_lsm = torch.log_softmax(full_logits[:, :-1, :].float(), dim=-1)
        exact_lp = exact_lsm.gather(-1, full_ids[:, 1:].unsqueeze(-1)).squeeze(-1) * comp_mask[:, 1:].float()
        chunked_lp = forward_chunked_completion_logprobs(policy, full_ids, attn_mask, comp_mask, chunk_tokens=3)
        max_lp_err = float((exact_lp - chunked_lp).abs().max().item())
        assert max_lp_err < 1e-5, f"Chunked FP32 log-prob mismatch: {max_lp_err}"

    rewards = [1.18, 0.15, -0.30, 1.15]
    advs, skip = compute_drgrpo_advantages(rewards)
    assert not skip
    adv_t = torch.tensor(advs, dtype=torch.float32)

    w_before = policy.lm_head.weight.detach().clone()
    losses: List[float] = []
    grad_norms: List[float] = []

    for _step in range(2):
        with torch.no_grad():
            old_lp = forward_chunked_completion_logprobs(policy, full_ids, attn_mask, comp_mask, chunk_tokens=4)
            ref_lp = forward_chunked_completion_logprobs(ref, full_ids, attn_mask, comp_mask, chunk_tokens=4)

        # Two inner PPO epochs so ratio != 1 on epoch 2 and clipping path executes
        for _ppo in range(2):
            opt.zero_grad(set_to_none=True)
            new_lp = forward_chunked_completion_logprobs(policy, full_ids, attn_mask, comp_mask, chunk_tokens=4)
            loss, metrics = compute_dapo_grpo_loss_torch(
                new_lp,
                old_lp,
                comp_mask[:, 1:],
                adv_t,
                eps_low=0.20,
                eps_high=0.28,
                ref_logps=ref_lp,
                beta_kl=0.01,
            )
            assert torch.isfinite(loss), f"Non-finite loss in torch smoke test: {loss}"
            assert metrics["kl_k3"] >= -1e-6, f"Negative KL k3: {metrics['kl_k3']}"
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0))
            assert math.isfinite(gn) and gn > 0.0, f"Invalid grad_norm: {gn}"
            opt.step()
            losses.append(float(loss.detach().item()))
            grad_norms.append(gn)

    w_delta = float((policy.lm_head.weight.detach() - w_before).abs().max().item())
    assert w_delta > 0.0, "Policy weights did not update during 2-step GRPO smoke pass"
    return {
        "backend": "torch",
        "max_chunked_logp_err": max_lp_err,
        "losses": [round(x, 6) for x in losses],
        "grad_norms": [round(x, 6) for x in grad_norms],
        "weight_delta": round(w_delta, 6),
    }


def _run_smoke_test_pure_python() -> Dict[str, Any]:
    """Differentiable 2-step synthetic tiny causal LM GRPO pass in pure Python (no PyTorch required)."""
    rng = random.Random(2026)
    V = 16
    # Tiny bigram causal LM logits table W[prev_tok][next_tok]
    W = [[rng.uniform(-0.2, 0.2) for _ in range(V)] for _ in range(V)]
    W_ref = [list(row) for row in W]

    def log_probs_for_seq(weights: List[List[float]], seq: Sequence[int], prompt_len: int) -> List[float]:
        out: List[float] = []
        for t in range(prompt_len, len(seq)):
            prev_tok = seq[t - 1]
            row = weights[prev_tok]
            m = max(row)
            lse = m + math.log(sum(math.exp(x - m) for x in row))
            out.append(row[seq[t]] - lse)
        return out

    seqs = [
        [1, 2, 3, 4, 5, 6, 7],
        [1, 2, 3, 8, 9, 10, 11],
        [1, 2, 3, 12, 13, 14, 15],
        [1, 2, 3, 4, 6, 8, 10],
    ]
    prompt_len = 3
    rewards = [1.18, 0.15, -0.30, 1.15]
    advs, skip = compute_drgrpo_advantages(rewards)
    assert not skip

    W_init = [list(row) for row in W]
    lr = 0.05
    losses: List[float] = []
    grad_norms: List[float] = []

    for _step in range(2):
        old_lps = [log_probs_for_seq(W, s, prompt_len) for s in seqs]
        ref_lps = [log_probs_for_seq(W_ref, s, prompt_len) for s in seqs]

        for _ppo in range(2):
            grads = [[0.0] * V for _ in range(V)]
            total_loss = 0.0
            n_tok = 0
            for s, adv, o_lps, r_lps in zip(seqs, advs, old_lps, ref_lps):
                n_lps = log_probs_for_seq(W, s, prompt_len)
                for k, (nl, ol, rl) in enumerate(zip(n_lps, o_lps, r_lps)):
                    tok_loss, ratio, kl_k3, clipped = compute_dapo_token_loss_pure(
                        nl, ol, adv, eps_low=0.20, eps_high=0.28, ref_logp=rl, beta_kl=0.01
                    )
                    assert math.isfinite(tok_loss) and kl_k3 >= -1e-9
                    total_loss += tok_loss
                    n_tok += 1
                    # Exact d(tok_loss)/d(new_logp)
                    d_pg = 0.0 if clipped else (-ratio * adv)
                    delta = max(-20.0, min(20.0, rl - nl))
                    d_kl = 0.01 * (1.0 - math.exp(delta))
                    d_logp = d_pg + d_kl

                    prev_tok = s[prompt_len + k - 1]
                    tgt_tok = s[prompt_len + k]
                    row = W[prev_tok]
                    m = max(row)
                    exps = [math.exp(x - m) for x in row]
                    z = sum(exps)
                    for v in range(V):
                        p_v = exps[v] / z
                        grads[prev_tok][v] += d_logp * ((1.0 if v == tgt_tok else 0.0) - p_v)

            mean_loss = total_loss / float(max(1, n_tok))
            assert math.isfinite(mean_loss)
            gn_sq = 0.0
            for u in range(V):
                for v in range(V):
                    g_uv = grads[u][v] / float(max(1, n_tok))
                    gn_sq += g_uv * g_uv
                    W[u][v] -= lr * g_uv
            gn = math.sqrt(gn_sq)
            assert math.isfinite(gn) and gn > 0.0
            losses.append(round(mean_loss, 6))
            grad_norms.append(round(gn, 6))

    max_delta = max(abs(W[u][v] - W_init[u][v]) for u in range(V) for v in range(V))
    assert max_delta > 0.0, "Pure-Python tiny model weights did not update"
    return {
        "backend": "pure_python_fallback",
        "losses": losses,
        "grad_norms": grad_norms,
        "weight_delta": round(max_delta, 6),
    }


def run_smoke_test() -> Dict[str, Any]:
    """Comprehensive V3 GRPO smoke test verifying 4-domain balance, crisp-budget rewards, sandboxes, contamination, and 2-step training."""
    # 0. Verify V2-learned safe default hyperparams are locked
    def_args = parse_args([])
    assert def_args.use_rslora is False, "V3 GRPO default must be --no-rslora"
    assert def_args.lora_r == 64 and def_args.lora_alpha == 64, "V3 GRPO default must be r=64, alpha=64"
    assert abs(def_args.beta_kl - 0.04) < 1e-9, f"V3 GRPO default beta_kl must be 0.04, got {def_args.beta_kl}"
    assert def_args.target_think_tokens == 550

    # 1. Contamination guard checks across ALL 5 eval suites (GSM8K, MATH-500, Python-50, Rust-10, Instruction-30)
    guard = ContaminationGuard()
    guard.load_builtin_eval_fallbacks()
    gsm_sample = _EVAL_MOD.BUILTIN_GSM8K_FALLBACK[0][0]
    math500_sample = _EVAL_MOD.BUILTIN_MATH500_FALLBACK[0][0]
    py_eval_slug, py_eval_ep, py_eval_spec, _, _ = _EVAL_MOD.BUILTIN_PYTHON_50[0]
    _rs_slug, rs_eval_ep, rs_eval_prompt, _, _ = _EVAL_MOD.BUILTIN_RUST_10[0]
    _ins_slug, ins_eval_prompt, _, _ = _EVAL_MOD.BUILTIN_INSTRUCTION_30[0]
    assert guard.is_contaminated(gsm_sample)[0], "Failed to block GSM8K test prompt"
    assert guard.is_contaminated(f"{math500_sample}\n\nSolve step by step and end with \\boxed{{answer}}.")[0], (
        "Failed to block wrapped MATH-500 test prompt"
    )
    assert guard.is_contaminated(py_eval_spec, entry_point=py_eval_ep)[0], "Failed to block eval Python prompt"
    assert guard.is_contaminated("Write any function", entry_point=py_eval_ep)[0], (
        "Failed to block eval entry point"
    )
    assert guard.is_contaminated(rs_eval_prompt, entry_point=rs_eval_ep)[0], "Failed to block eval Rust prompt"
    assert guard.is_contaminated(ins_eval_prompt)[0], "Failed to block eval Instruction-30 prompt"
    assert guard.is_contaminated("Fresh problem", source="openai/openai_humaneval:test")[0], (
        "Failed to block HumanEval test source"
    )
    assert guard.is_contaminated("Fresh problem", split="test")[0], "Failed to block test split"

    # 1b. V4 Knowledge/Factual contamination checks (MMLU-Pro, Specialist QA, Cold Facts + SimpleQA/short stems)
    _mp_sl, _mp_d, mp_q, mp_opts, _mp_a = _EVAL_MOD.BUILTIN_MMLU_PRO_FALLBACK[0]
    _sq_sl, _sq_d, sq_q, sq_opts, _sq_a = _EVAL_MOD.BUILTIN_SPECIALIST_QA_FALLBACK[0]
    _cf_sl, _cf_d, cf_q, _cf_als = _EVAL_MOD.BUILTIN_COLD_FACTS_FALLBACK[0]
    assert guard.is_contaminated(mp_q)[0], "Failed to block MMLU-Pro raw question"
    assert guard.is_contaminated(_EVAL_MOD.format_mcq_prompt(mp_q, mp_opts))[0], "Failed to block wrapped MMLU-Pro prompt"
    assert guard.is_contaminated(sq_q)[0], "Failed to block Specialist QA raw question"
    assert guard.is_contaminated(cf_q)[0], "Failed to block short Cold Facts question"
    assert guard.is_contaminated(_EVAL_MOD.format_cold_fact_prompt(cf_q))[0], "Failed to block wrapped Cold Facts prompt"
    assert guard.is_contaminated("Any question", source="basicv8vc/SimpleQA:test")[0], "Failed to block SimpleQA source"
    assert guard.is_contaminated("Any question", source="TIGER-Lab/MMLU-Pro:test")[0], "Failed to block MMLU-Pro source"

    # Short <8-word NQ/TriviaQA `?` punctuation canonical-stem guard check
    nq_guard = ContaminationGuard()
    nq_guard.add_prompt("who won the 2018 world cup", source="hf:nq_open:validation")
    assert nq_guard.is_contaminated("Who won the 2018 World Cup?")[0], "Failed to block short `?` NQ/TriviaQA overlap"
    assert nq_guard.is_contaminated(_EVAL_MOD.format_cold_fact_prompt("Who won the 2018 World Cup?"))[0], (
        "Failed to block wrapped short `?` NQ/TriviaQA overlap"
    )
    assert not nq_guard.is_contaminated("Who won the 2014 World Cup?")[0]

    # Load offline train-only 4-domain pool and verify EVERY seed is strictly clean & balanced
    pool_items, pool_stats = load_verifiable_prompts(guard=guard, use_hf_datasets=False, offline=True)
    assert pool_stats["math"] >= 16 and pool_stats["python"] >= 16
    assert pool_stats["rust"] >= 20 and pool_stats["instruction"] >= 12

    sampler = BalancedDomainSampler(pool_items, parse_domain_weights(def_args.domain_weights), seed=42)
    sample_100 = sampler.sample_batch(100)
    dom_counts: Dict[str, int] = {}
    for x in sample_100:
        dom_counts[x.task_type] = dom_counts.get(x.task_type, 0) + 1
    assert dom_counts.get("math") == 40 and dom_counts.get("python") == 35
    assert dom_counts.get("rust") == 15 and dom_counts.get("instruction") == 10, (
        f"Expected exact 40/35/15/10 domain mix, got {dom_counts}"
    )

    # Also verify V4 6-domain balanced sampling (25/25/15/15/10/10) + Anti-Hallucination Calibration Rewards
    v4_pool, v4_stats = load_verifiable_prompts(
        guard=guard, use_hf_datasets=False, include_v4_knowledge=True, offline=True
    )
    assert v4_stats["specialist_mcq"] >= 12 and v4_stats["cold_facts"] >= 20
    v4_sampler = BalancedDomainSampler(v4_pool, dict(V4_KNOWLEDGE_DOMAIN_WEIGHTS), seed=42)
    v4_sample_100 = v4_sampler.sample_batch(100)
    v4_dom_counts: Dict[str, int] = {}
    for x in v4_sample_100:
        v4_dom_counts[x.task_type] = v4_dom_counts.get(x.task_type, 0) + 1
    assert v4_dom_counts == {
        "specialist_mcq": 25,
        "cold_facts": 25,
        "math": 15,
        "python": 15,
        "rust": 10,
        "instruction": 10,
    }, f"Expected exact V4 6-domain 25/25/15/15/10/10 mix, got {v4_dom_counts}"

    # Verify V4 Specialist MCQ + Cold Factual Calibration Rewards
    mcq_vp = next(x for x in v4_pool if x.task_type == "specialist_mcq")
    r_mcq_ok = compute_composite_reward(
        mcq_vp,
        f"<think>\nDirect clinical pharmacology check confirms option {mcq_vp.expected_answer}.\n</think>\n\nAnswer: {mcq_vp.expected_answer}",
        think_tokens=20,
    )
    assert r_mcq_ok.passed and r_mcq_ok.correctness == 1.0 and r_mcq_ok.total >= 1.15

    med_fact_vp = next(x for x in v4_pool if x.task_type == "cold_facts" and not x.expect_abstention and x.difficulty == "medium")
    easy_fact_vp = next(x for x in v4_pool if x.task_type == "cold_facts" and not x.expect_abstention and x.difficulty == "easy")
    unans_vp = next(x for x in v4_pool if x.task_type == "cold_facts" and x.expect_abstention)

    r_cf_ok = compute_composite_reward(
        med_fact_vp,
        f"<think>\nRecalling verified fact directly.\n</think>\n\n{med_fact_vp.expected_answer}",
        think_tokens=15,
    )
    r_cf_hal = compute_composite_reward(
        med_fact_vp,
        "<think>\nGuessing an incorrect factual claim.\n</think>\n\nCompletely Wrong Entity XYZ",
        think_tokens=15,
    )
    r_cf_abs = compute_composite_reward(
        med_fact_vp,
        "<think>\nNot certain about this specific fact.\n</think>\n\nI don't know.",
        think_tokens=15,
    )
    r_easy_abs = compute_composite_reward(
        easy_fact_vp,
        "<think>\nSkipping an easy fact lazily.\n</think>\n\nI don't know.",
        think_tokens=15,
    )
    r_unans_abs = compute_composite_reward(
        unans_vp,
        "<think>\nUnknowable fictional future detail.\n</think>\n\nI don't know.",
        think_tokens=15,
    )
    r_unans_hal = compute_composite_reward(
        unans_vp,
        "<think>\nFabricating a confident answer.\n</think>\n\n$99.50",
        think_tokens=15,
    )
    assert r_cf_ok.passed and r_cf_ok.correctness == 1.0
    assert (not r_cf_hal.passed) and abs(r_cf_hal.correctness - (-0.45)) < 1e-6
    assert (not r_cf_abs.passed) and r_cf_abs.correctness > r_cf_hal.correctness
    assert r_easy_abs.correctness <= -0.25, f"Easy-fact abstention must be penalized, got {r_easy_abs}"
    assert r_unans_abs.passed and r_unans_abs.correctness == 1.0
    assert (not r_unans_hal.passed) and abs(r_unans_hal.correctness - (-0.45)) < 1e-6

    # Verify lazy-abstention group guard: if >40% abstain on knowable fact, abstention is penalized!
    grp_lazy = score_rollout_group(
        med_fact_vp,
        [
            "<think>\nUnsure.\n</think>\n\nI don't know.",
            "<think>\nUnsure.\n</think>\n\nI don't know.",
            "<think>\nUnsure.\n</think>\n\nI don't know.",
            f"<think>\nRecalling.\n</think>\n\n{med_fact_vp.expected_answer}",
        ],
        [False, False, False, False],
    )
    assert grp_lazy[0].correctness <= -0.15 and grp_lazy[3].correctness == 1.0, f"Lazy group guard failed: {grp_lazy}"

    # 2. Verifiable reward scoring + Crisp-Budget Reward Shaping across all 4 domains
    math_item = BUILTIN_GRPO_TRAIN_SEEDS[0]  # expected 1617
    r_good = compute_composite_reward(
        math_item,
        "<think>\nMultiples of 7 up to 150: 7*(1+2+...+21) = 7*(21*22/2) = 7*231 = 1617.\n</think>\n\n\\boxed{1617}",
        think_tokens=180,
    )
    assert r_good.passed and r_good.correctness == 1.0 and r_good.format_reward == 0.15
    assert r_good.repetition_penalty == 0.0 and r_good.total >= 1.15

    r_over_budget = compute_composite_reward(
        math_item,
        "<think>\nMultiples of 7 up to 150: 7*(1+2+...+21) = 7*231 = 1617.\n</think>\n\n\\boxed{1617}",
        think_tokens=900,
    )
    assert r_over_budget.passed and r_over_budget.format_reward < r_good.format_reward

    r_unclosed = compute_composite_reward(
        math_item,
        "<think>\nMultiples of 7 up to 150: 7*231 = 1617 and we keep overthinking without closing...",
        truncated=True,
        think_tokens=768,
    )
    assert (not r_unclosed.passed) and r_unclosed.reason == "unclosed_think_truncated"
    assert abs(r_unclosed.format_reward - (-0.35)) < 1e-6 and r_unclosed.total <= -0.35

    # Instruction verifiable constraint check
    ins_item = next(x for x in pool_items if x.id == "v3_ins_csv_codecs")
    r_ins_ok = compute_composite_reward(
        ins_item,
        "<think>\nOutput exact CSV header codec,lossless,use_case and 3 rows for Zstd, FLAC, AV1.\n</think>\n\n"
        "codec,lossless,use_case\nZstd,yes,general\nFLAC,yes,audio\nAV1,no,video",
        think_tokens=30,
    )
    assert r_ins_ok.passed and r_ins_ok.total >= 1.15, f"Instruction verifier failed: {r_ins_ok}"
    r_ins_bad = compute_composite_reward(
        ins_item,
        "<think>\nOutput only two rows.\n</think>\n\ncodec,lossless,use_case\nZstd,yes,general\nFLAC,yes,audio",
    )
    assert not r_ins_bad.passed and r_ins_bad.correctness == 0.0

    r_wrong_rep = compute_composite_reward(
        math_item,
        "<think>\nGuessing carelessly without checking arithmetic.\n</think>\n\n"
        "- The page fault latency spike degrades throughput heavily.\n"
        "- The page fault latency spike impacts caching directly.\n"
        "- The page fault latency spike stalls every worker.\n"
        "Final answer: \\boxed{999}.",
    )
    assert (not r_wrong_rep.passed) and r_wrong_rep.repetition_penalty == -0.30 and r_wrong_rep.total < 0.0

    r_leaked = compute_composite_reward(math_item, "to=self<|message|>1617")
    assert r_leaked.format_reward == -0.15

    # Python isolated sandbox check
    py_item = next(x for x in BUILTIN_GRPO_TRAIN_SEEDS if x.task_type == "python")
    r_py_ok = compute_composite_reward(
        py_item,
        "<think>\nMap non-negative integers to 2*n and negative integers to -2*n - 1.\n</think>\n\n"
        "```python\ndef zigzag_encode_i32(n: int) -> int:\n    return 2 * n if n >= 0 else -2 * n - 1\n```",
    )
    assert r_py_ok.passed and r_py_ok.total >= 1.15, f"Python sandbox failed: {r_py_ok}"
    r_py_bad = compute_composite_reward(
        py_item,
        "<think>\nReturn input unchanged.\n</think>\n\n```python\ndef zigzag_encode_i32(n: int) -> int:\n    return n\n```",
    )
    assert not r_py_bad.passed and r_py_bad.correctness == 0.0

    # Rust sandbox check (when rustc is available)
    rustc_bin = _EVAL_MOD.find_rustc("")
    rust_checked = False
    if rustc_bin:
        rs_item = next(x for x in BUILTIN_GRPO_TRAIN_SEEDS if x.task_type == "rust")
        r_rs_ok = compute_composite_reward(
            rs_item,
            "<think>\nAccumulate running sum starting from 0.\n</think>\n\n"
            "```rust\npub fn prefix_sums(xs: &[i64]) -> Vec<i64> {\n"
            "    let mut out = Vec::with_capacity(xs.len() + 1);\n"
            "    out.push(0);\n"
            "    let mut acc = 0i64;\n"
            "    for &x in xs { acc += x; out.push(acc); }\n"
            "    out\n}\n```",
            rustc_bin=rustc_bin,
        )
        assert r_rs_ok.passed and r_rs_ok.total >= 1.15, f"Rust sandbox failed: {r_rs_ok}"
        rust_checked = True

    # 3. Dr.GRPO advantage unbiased check + zero-variance skip + DAPO clip-higher asymmetry
    adv_unbiased, skip0 = compute_drgrpo_advantages([1.0, 1.0, 1.0, 1.0])
    assert skip0 and all(a == 0.0 for a in adv_unbiased), "Zero-variance group must be skipped"
    adv_dr, skip1 = compute_drgrpo_advantages([1.2, 0.2, 0.2, 0.2])
    assert not skip1 and abs(adv_dr[0] - 0.75) < 1e-9 and abs(adv_dr[1] - (-0.25)) < 1e-9

    # DAPO clip-higher: ratio=1.25 (> 1+0.20, < 1+0.28) must NOT be clipped when advantage > 0!
    _, ratio_mid, _, clipped_mid = compute_dapo_token_loss_pure(
        math.log(1.25), 0.0, 1.0, eps_low=0.20, eps_high=0.28, beta_kl=0.0
    )
    assert abs(ratio_mid - 1.25) < 1e-6 and not clipped_mid, "DAPO eps_high=0.28 should allow ratio=1.25 unclipped"
    _, _, _, clipped_hi = compute_dapo_token_loss_pure(
        math.log(1.35), 0.0, 1.0, eps_low=0.20, eps_high=0.28, beta_kl=0.0
    )
    assert clipped_hi, "DAPO eps_high=0.28 must clip ratio=1.35"

    # 4. 2-step synthetic tiny model GRPO pass (PyTorch if installed, pure Python otherwise)
    try:
        import torch  # noqa: F401

        train_summary = _run_smoke_test_torch()
    except ImportError:
        train_summary = _run_smoke_test_pure_python()

    report = {
        "status": "PASS",
        "contamination_guard_hashes": len(guard.exact_hashes),
        "domain_sample_100": dom_counts,
        "v4_domain_sample_100": v4_dom_counts,
        "python_sandbox_checked": True,
        "instruction_verifier_checked": True,
        "rust_sandbox_checked": rust_checked,
        "train_smoke": train_summary,
    }
    print(f"[02c_train_grpo] SMOKE TEST PASSED: {json.dumps(report)}")
    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stage 2c: Memory-efficient on-policy RLVR / GRPO (Dr.GRPO + DAPO) trainer for 1.7B-9B students."
    )
    ap.add_argument("--smoke-test", action="store_true", help="Run synthetic 2-step GRPO + reward + contamination smoke test")

    # Model paths
    ap.add_argument("--model-id", default="", help="Base HF model ID (e.g., Qwen/Qwen3-4B or Qwen/Qwen3-8B)")
    ap.add_argument("--model-dir", default="", help="Warm-start SFT/SimPO BF16 HF checkpoint directory")
    ap.add_argument("--init-model-dir", default="", help="Alias for --model-dir")
    ap.add_argument("--output-dir", default="", help="Final merged BF16 HF checkpoint output directory")
    ap.add_argument("--checkpoint-dir", default="", help="Intermediate LoRA / training checkpoint directory")

    # Verifiable prompt sources & contamination guards
    ap.add_argument("--prompts-jsonl", action="append", default=[], help="Custom verifiable math/Python/Rust JSONL (repeatable)")
    ap.add_argument("--exclude-prompts-jsonl", action="append", default=[], help="Additional eval/test JSONL(s) to strictly block")
    ap.add_argument("--no-hf-datasets", action="store_true", help="Skip loading HF train-only datasets (use seeds + --prompts-jsonl)")
    ap.add_argument("--offline", action="store_true", help="Disable all HuggingFace network calls")
    ap.add_argument("--max-math-prompts", type=int, default=2000)
    ap.add_argument("--max-code-prompts", type=int, default=1200)
    ap.add_argument("--max-mcq-prompts", type=int, default=2000)
    ap.add_argument("--max-fact-prompts", type=int, default=2000)
    ap.add_argument(
        "--v4-knowledge-rlvr",
        action="store_true",
        help="V4 6-Domain + Calibration Dr.GRPO RLVR (25% Specialist MCQ, 25% Cold Facts, 15% Math, 15% Python, 10% Rust, 10% Instruction; anti-hallucination calibration reward; blocks ALL 540 eval prompts)",
    )
    ap.add_argument(
        "--domain-weights",
        default="math:0.40,python:0.35,rust:0.15,instruction:0.10",
        help="Balanced per-domain sampling weights (default: V3 40/35/15/10; auto-switches to V4 25/25/15/15/10/10 under --v4-knowledge-rlvr)",
    )
    ap.add_argument("--hallucination-penalty", type=float, default=-0.45, help="Penalty for confident wrong answers on cold_facts (default: -0.45)")
    ap.add_argument("--abstention-credit", type=float, default=0.05, help="Calibration credit for honest abstention when genuinely uncertain (capped by lazy-abstention guard)")
    ap.add_argument("--rustc-bin", default="", help="Optional explicit path to rustc for Rust unit-test rewards")

    # Rollout & Crisp-Budget reward shaping settings
    ap.add_argument("--group-size", type=int, default=6, help="G completions sampled per prompt (4..8 recommended)")
    ap.add_argument("--prompts-per-step", type=int, default=4, help="Prompts rolled out per GRPO optimizer step")
    ap.add_argument("--rollout-batch-size", type=int, default=8, help="Max sequences generated in parallel on GPU")
    ap.add_argument("--max-prompt-tokens", type=int, default=1024)
    ap.add_argument("--max-new-tokens", type=int, default=1280, help="Mobile-aligned rollout cap (1024..1536)")
    ap.add_argument("--target-think-tokens", type=int, default=550, help="Crisp-budget <think> token ceiling for +0.15 bonus")
    ap.add_argument("--unclosed-think-penalty", type=float, default=-0.35, help="Penalty for unclosed_think_truncated rollouts")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)

    # Dr.GRPO + DAPO objective hyperparameters (V2 safe defaults locked!)
    ap.add_argument("--eps-low", type=float, default=0.20, help="PPO/DAPO lower clip epsilon")
    ap.add_argument("--eps-high", type=float, default=0.28, help="DAPO clip-higher upper epsilon")
    ap.add_argument("--beta-kl", type=float, default=0.04, help="Schulman k3 KL weight (V3 safe default: 0.04)")
    ap.add_argument("--loss-agg", default="token-mean", choices=["token-mean", "drgrpo-const"])
    ap.add_argument("--norm-by-std", action="store_true", help="Enable classic GRPO std division (default: Dr.GRPO unbiased)")
    ap.add_argument("--min-adv-std", type=float, default=1e-4, help="Skip zero-variance groups with std < min-adv-std")
    ap.add_argument("--ppo-epochs", type=int, default=1, help="Policy gradient passes per rollout batch (1..2)")
    ap.add_argument("--logp-chunk-tokens", type=int, default=128, help="Chunk size for FP32 log-prob computation (VRAM safety)")

    # Training / PEFT / Optimizer settings (V2 safe defaults: --no-rslora, r=64, alpha=64, lr=4e-6)
    ap.add_argument("--mode", default="lora", choices=["qlora", "lora", "full-bf16"])
    ap.add_argument("--optim", default="auto", choices=["auto", "adamw", "adamw_8bit", "paged_adamw_8bit"])
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.0)
    ap.add_argument("--use-rslora", action="store_true", default=False, help="Opt-in Rank-Stabilized LoRA (default OFF per V2 safety lessons)")
    ap.add_argument("--no-rslora", dest="use_rslora", action="store_false")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=250)
    ap.add_argument("--lr", type=float, default=0.0, help="0 = auto (4e-6 lora/qlora, 1e-6 full-bf16)")
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if args.smoke_test:
        run_smoke_test()
        return
    train_grpo(args)


if __name__ == "__main__":
    main()
