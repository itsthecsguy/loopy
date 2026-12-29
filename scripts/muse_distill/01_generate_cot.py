#!/usr/bin/env python3
"""Stage 1: High-throughput async CoT generator hitting `loopy serve`.

Designed for 2x RTX 5090 sharded generation (`--shard-id 0/1 --num-shards 2`) against
`Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf` served with `loopy serve --parallel 32` (or `64`).

Key invariants:
- `ModelArch::Glimmer` in `crates/loopy-cli/src/serve/protocol.rs` enforces greedy decoding
  (`temperature == 0.0` and NO sampling penalties). By default this script sends
  `temperature: 0.0` and omits all penalties so every request succeeds cleanly.
- Parses all three teacher output formats:
    1) OpenAI `reasoning_content` + `content`
    2) Standard `<think>...</think>` tags inside `content`
    3) Muse Glimmer native `to=self<|message|>...<|eom|>...to=user<|message|>...`
- Normalizes accepted traces into Qwen3's native `<think>...</think>` + final answer format.
- Applies strict rejection filtering (non-empty think & answer, zero tag leakage, length
  sanity, n-gram/line/character loop detection, numeric ground-truth & code-block checks).
- Crash-safe, line-buffered resumable JSONL checkpointing keyed by deterministic prompt ID.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import hashlib
import json
import math
import os
import pathlib
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    import httpx  # type: ignore
except ImportError:
    httpx = None  # Graceful fallback to urllib in threadpool for CPU dry-runs


DEFAULT_SYSTEM_PROMPT = (
    "You are Muse, a direct, rigorous, and concise reasoning assistant. "
    "Think step by step carefully, verify your reasoning, and conclude with a clear, "
    "accurate final answer."
)


@dataclass
class PromptItem:
    id: str
    category: str
    prompt: str
    system: str = DEFAULT_SYSTEM_PROMPT
    expected_answer: Optional[str] = None
    require_code: bool = False
    source: str = "seed"


@dataclass
class FilterConfig:
    min_think_chars: int = 40
    max_think_chars: int = 16000
    min_answer_chars: int = 8
    max_answer_chars: int = 12000
    min_total_chars: int = 80
    max_ngram_repeat_count: int = 4
    max_dup_5gram_ratio: float = 0.28
    max_repeated_line_ratio: float = 0.35
    max_char_run: int = 24
    numeric_rel_tol: float = 1e-4
    numeric_abs_tol: float = 1e-4
    verify_code: bool = False
    code_exec_timeout: float = 3.0
    rustc_timeout: float = 8.0
    max_phrase_sentence_repeats: int = 3
    max_near_dup_sentence_pairs: int = 2
    near_dup_jaccard_threshold: float = 0.72


@dataclass
class FilterResult:
    accepted: bool
    reason: str
    thinking: str = ""
    answer: str = ""
    assistant_text: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Curated high-bar built-in seed prompt mix (math, code, analysis, Muse chat)
# ---------------------------------------------------------------------------
BUILTIN_SEED_SPECS: List[Tuple[str, str, Optional[str], bool]] = [
    # --- Math / Reasoning (with verifiable ground-truth answers) ---
    (
        "math",
        "Find the sum of all positive integers n <= 200 that are divisible by 3 or 5, but not by 15. End with \\boxed{answer}.",
        "8003",
        False,
    ),
    (
        "math",
        "A fair six-sided die is rolled 3 times. How many ordered outcomes have a sum strictly greater than 14? End with \\boxed{answer}.",
        "20",
        False,
    ),
    (
        "math",
        "Compute the remainder when 7^100 is divided by 13. Show modular steps clearly and end with \\boxed{answer}.",
        "9",
        False,
    ),
    (
        "math",
        "In a triangle with side lengths 13, 14, and 15, compute its exact area. End with \\boxed{answer}.",
        "84",
        False,
    ),
    (
        "math",
        "How many trailing zeros does 100! have in base 10? End with \\boxed{answer}.",
        "24",
        False,
    ),
    (
        "math",
        "Solve for the positive real number x satisfying x^2 - 7x - 18 = 0. End with \\boxed{answer}.",
        "9",
        False,
    ),
    (
        "math",
        "What is the coefficient of x^4 in the binomial expansion of (2x + 1)^6? End with \\boxed{answer}.",
        "240",
        False,
    ),
    (
        "math",
        "A cylindrical tank of radius 3 m and height 10 m is filled at 1.5*pi cubic meters per minute. How many minutes until full? End with \\boxed{answer}.",
        "60",
        False,
    ),
    (
        "math",
        "Let a_1 = 2 and a_{n+1} = 3*a_n - 1 for n >= 1. Compute a_5. End with \\boxed{answer}.",
        "122",
        False,
    ),
    (
        "math",
        "How many distinct 4-digit integers can be formed using the digits {1, 2, 3, 4, 5} without repetition that are divisible by 4? End with \\boxed{answer}.",
        "24",
        False,
    ),
    (
        "math",
        "Find the greatest common divisor of 462 and 1071 using the Euclidean algorithm. End with \\boxed{answer}.",
        "21",
        False,
    ),
    (
        "math",
        "If log_2(x) + log_2(x - 6) = 4, find the real solution x. End with \\boxed{answer}.",
        "8",
        False,
    ),
    (
        "math",
        "Three machines A, B, and C can complete a job alone in 6, 8, and 12 hours respectively. Working together, how many hours (as a simplified fraction or decimal) do they take? End with \\boxed{answer}.",
        "8/3",
        False,
    ),
    (
        "math",
        "Compute the sum of the infinite geometric series 12 + 4 + 4/3 + 4/9 + ... . End with \\boxed{answer}.",
        "18",
        False,
    ),
    (
        "math",
        "Find the determinant of the 3x3 matrix [[2, 1, 0], [3, 4, 1], [0, 2, 5]]. End with \\boxed{answer}.",
        "21",
        False,
    ),
    (
        "math",
        "How many positive divisors does 720 have? End with \\boxed{answer}.",
        "30",
        False,
    ),
    # --- Coding / Python / Rust / Algorithms ---
    (
        "code",
        "Write an idiomatic Rust function `merge_intervals(mut intervals: Vec<(i64, i64)>) -> Vec<(i64, i64)>` that merges overlapping or touching closed intervals in O(n log n) time, plus 3 unit tests.",
        None,
        True,
    ),
    (
        "code",
        "Implement an O(1) LRU cache in Python without using `functools.lru_cache`, supporting `get(key)` and `put(key, value)` using an explicit doubly-linked list and hash map.",
        None,
        True,
    ),
    (
        "code",
        "Write a Rust lock-free or atomic ring buffer (SPSC) skeleton with acquire/release memory ordering, explaining why each ordering is necessary and sufficient.",
        None,
        True,
    ),
    (
        "code",
        "Implement Dijkstra's shortest path algorithm in Python with path reconstruction and handle disconnected nodes cleanly. Include time and space complexity.",
        None,
        True,
    ),
    (
        "code",
        "Write a Python function to compute the longest increasing subsequence (LIS) in O(n log n) time and return the actual subsequence (not just its length).",
        None,
        True,
    ),
    (
        "code",
        "Write a safe Rust parser for a minimal JSON subset (null, bool, f64, string with escapes, array, object) using a zero-copy slice cursor with clear error positions.",
        None,
        True,
    ),
    (
        "code",
        "Implement a Triton or PyTorch numerically-stable online softmax + RMSNorm reference in clean PyTorch and explain why online softmax avoids materializing the full score matrix.",
        None,
        True,
    ),
    (
        "code",
        "Write a Python async rate-limited HTTP worker pool using `asyncio.Semaphore` and exponential backoff with jitter for retrying 429/503 responses.",
        None,
        True,
    ),
    (
        "code",
        "Write a Rust iterator adapter that yields sliding windows of size k over any `Clone` iterator with O(k) memory using `VecDeque`.",
        None,
        True,
    ),
    (
        "code",
        "Implement Tarjan's strongly connected components (SCC) algorithm in Python and demonstrate it on a directed graph with 2 cycles and a bridge.",
        None,
        True,
    ),
    (
        "code",
        "Write a Python function that detects and removes cycles from a directed dependency graph by returning a topological order or the exact minimal cycle found.",
        None,
        True,
    ),
    (
        "code",
        "Implement a memory-mapped binary search over sorted fixed-width 64-bit little-endian records in Rust using `std::fs::File` and `read_exact_at`.",
        None,
        True,
    ),
    # --- General Knowledge / Systems / Science Analysis ---
    (
        "analysis",
        "Compare grouped-query attention (GQA), multi-head attention (MHA), and multi-query attention (MQA) in terms of KV-cache bandwidth during autoregressive decoding on memory-bandwidth-bound GPUs.",
        None,
        False,
    ),
    (
        "analysis",
        "Explain why speculative decoding preserves the exact target output distribution (and exact greedy tokens) while accelerating decode throughput, and derive the expected tokens per verify step as a function of acceptance rate alpha and draft length K.",
        None,
        False,
    ),
    (
        "analysis",
        "Contrast MVCC snapshot isolation with serializable snapshot isolation (SSI) in PostgreSQL. Give a concrete write-skew anomaly example that snapshot isolation allows and SSI prevents.",
        None,
        False,
    ),
    (
        "analysis",
        "Explain the physical difference between radiative forcing, climate sensitivity, and thermal inertia of the deep ocean, and why warming continues after emissions peak.",
        None,
        False,
    ),
    (
        "analysis",
        "Why does importance-matrix (imatrix) quantization disproportionately help 2-bit and 3-bit LLM weights compared to naive round-to-nearest quantization? Connect this to activation outliers and Hessian curvature.",
        None,
        False,
    ),
    (
        "analysis",
        "Walk through how TLS 1.3 achieves a 1-RTT handshake compared to TLS 1.2's 2-RTT handshake, and explain the security trade-offs of 0-RTT early data (replay attacks).",
        None,
        False,
    ),
    (
        "analysis",
        "Compare B-trees and LSM-trees for write-heavy time-series workloads on NVMe SSDs, focusing on write amplification, space amplification, and tail read latency.",
        None,
        False,
    ),
    (
        "analysis",
        "Explain how rotary positional embeddings (RoPE) encode relative token distance in the dot product Q_m . K_n, and compare NeoX rotate-half pairing versus interleaved pairing.",
        None,
        False,
    ),
    (
        "analysis",
        "Analyze the failure modes of naive rank-1 activation steering or weight orthogonalization in transformer LLMs, and explain why middle-late residual-writing layers are typically targeted with a perplexity guard.",
        None,
        False,
    ),
    (
        "analysis",
        "Explain why Raft requires a candidate's log to be at least as up-to-date as a majority of nodes to win an election, and show what breaks if leader election only compared log length.",
        None,
        False,
    ),
    # --- Creative / Conversational Muse-style prompts ---
    (
        "creative_muse",
        "Explain quantum tunneling to a curious high-schooler using a concrete analogy, then explicitly point out where the analogy breaks down.",
        None,
        False,
    ),
    (
        "creative_muse",
        "Write a crisp 200-word short story set on a quiet orbital repair station where an engineer discovers a forgotten radio beacon from a decommissioned probe.",
        None,
        False,
    ),
    (
        "creative_muse",
        "A founder asks whether to rewrite a messy working monolith into microservices before finding product-market fit. Give a candid, structured answer with clear decision criteria.",
        None,
        False,
    ),
    (
        "creative_muse",
        "Design a 7-day self-study plan for a strong Python engineer who wants to become productive in Rust systems programming, with concrete daily mini-projects.",
        None,
        False,
    ),
    (
        "creative_muse",
        "Draft a concise, diplomatic post-mortem for a 22-minute production API outage caused by an unindexed database migration lock, including root cause, timeline, and 3 concrete action items.",
        None,
        False,
    ),
    (
        "creative_muse",
        "Compare stoic dichotomy of control with modern cognitive behavioral therapy (CBT) reframing in plain, practical language without academic jargon.",
        None,
        False,
    ),
    (
        "creative_muse",
        "Give 5 sharp, non-obvious debugging habits that separate senior kernel/systems engineers from beginners, with a 2-sentence concrete example for each.",
        None,
        False,
    ),
    (
        "creative_muse",
        "Rewrite this bloated sentence in 3 progressively tighter versions (15 words, 10 words, 6 words): 'In order to facilitate a more efficient utilization of our computational resources going forward, we are initiating an effort to reduce redundant memory allocations.'",
        None,
        False,
    ),
]


# ---------------------------------------------------------------------------
# V2 Hard-Reasoning Seed Mix (competition math, Rust/Python algorithms, crisp non-repetitive prose)
# ---------------------------------------------------------------------------
HARD_SEED_SPECS: List[Tuple[str, str, Optional[str], bool]] = [
    # --- Hard Math with exact verifiable numeric/fraction answers ---
    (
        "math",
        "Compute the sum of the first 13 positive integers, then compute the sum of their squares. Return the sum of these two results in \\boxed{answer}.",
        "910",
        False,
    ),
    (
        "math",
        "Find the number of integer solutions (x, y, z) to x + y + z = 15 with x >= 1, y >= 2, and z >= 0. End with \\boxed{answer}.",
        "91",
        False,
    ),
    (
        "math",
        "Let S be the sum of all positive integers n <= 1000 that are multiples of 4 or 6, but not both. Compute S. End with \\boxed{answer}.",
        "125002",
        False,
    ),
    (
        "math",
        "Find the exact simplified fraction for the probability that two randomly chosen distinct vertices of a regular hexagon are adjacent. End with \\boxed{answer}.",
        "2/5",
        False,
    ),
    (
        "math",
        "Compute the remainder when 3^2025 is divided by 17. End with \\boxed{answer}.",
        "14",
        False,
    ),
    (
        "math",
        "Find the smallest positive integer n such that n = 2 (mod 3), n = 3 (mod 5), and n = 2 (mod 7). End with \\boxed{answer}.",
        "23",
        False,
    ),
    (
        "math",
        "A bag has 4 red balls and 6 blue balls. Three balls are drawn without replacement. What is the exact probability that at least 2 are red? Express as a simplified fraction in \\boxed{answer}.",
        "1/3",
        False,
    ),
    (
        "math",
        "How many distinct arrangements of the letters in the word BANANA exist? End with \\boxed{answer}.",
        "60",
        False,
    ),
    (
        "math",
        "If f(x) = 3x^3 - 5x^2 + 2x - 7, compute the exact sum of the reciprocals of the roots of f(x) = 0 as a simplified fraction. End with \\boxed{answer}.",
        "2/7",
        False,
    ),
    (
        "math",
        "Find the sum of all positive divisors of 360. End with \\boxed{answer}.",
        "1170",
        False,
    ),
    (
        "math",
        "How many paths from (0, 0) to (6, 4) moving only right (+1, 0) or up (0, +1) pass through the point (3, 2)? End with \\boxed{answer}.",
        "100",
        False,
    ),
    (
        "math",
        "Compute the exact value of sum_{k=1}^{20} k * (k + 1). End with \\boxed{answer}.",
        "3080",
        False,
    ),
    # --- Hard Algorithmic Code (Rust + Python, self-contained & compiler/exec verifiable) ---
    (
        "code",
        "Write a self-contained Rust function `bellman_ford(n: usize, edges: &[(usize, usize, i64)], src: usize) -> Option<Vec<Option<i64>>>` that computes shortest path distances from `src` in a directed weighted graph (supporting negative edge weights) and returns `None` if a negative-weight cycle is reachable from `src`, plus a `#[cfg(test)]` module testing normal weights, unreachable vertices, and a negative cycle.",
        None,
        True,
    ),
    (
        "code",
        "Write a self-contained Rust function `topo_sort(n: usize, edges: &[(usize, usize)]) -> Option<Vec<usize>>` implementing Kahn's algorithm returning the lexicographically smallest topological order (using `BinaryHeap<Reverse<usize>>`) or `None` if a cycle exists, with unit tests.",
        None,
        True,
    ),
    (
        "code",
        "Write a self-contained Rust `FenwickTree` supporting 0-indexed `add(&mut self, idx: usize, delta: i64)` and `range_sum(&self, l: usize, r: usize) -> i64` in O(log n) time, with a `#[cfg(test)]` module verifying updates and prefix/range queries.",
        None,
        True,
    ),
    (
        "code",
        "Write a self-contained Rust function `dijkstra(n: usize, adj: &[Vec<(usize, u64)>], src: usize) -> Vec<Option<u64>>` using `std::collections::BinaryHeap` and `std::cmp::Reverse`, handling unreachable nodes and stale heap entries cleanly, plus unit tests.",
        None,
        True,
    ),
    (
        "code",
        "Write a self-contained Python implementation of Levenshtein edit distance `edit_distance(a: str, b: str) -> int` in O(min(m, n)) space, along with inline `assert` tests covering empty strings, identical strings, and substitutions/insertions/deletions.",
        None,
        True,
    ),
    (
        "code",
        "Write a self-contained Python implementation of a Disjoint Set Union (Union-Find) class with path compression and union by rank, plus a function `kruskal_mst(n, edges)` returning the MST weight (or `None` if disconnected) and inline `assert` tests.",
        None,
        True,
    ),
    (
        "code",
        "Write a self-contained Python function `min_window_substring(s: str, t: str) -> str` in O(|s| + |t|) time using a sliding window, with inline `assert` tests for edge cases including duplicate characters in `t` and no valid window.",
        None,
        True,
    ),
    (
        "code",
        "Write a self-contained Python function `eval_rpn(tokens: list[str]) -> int` that evaluates Reverse Polish Notation with truncation toward zero on division, with inline `assert` tests covering negative division and nested expressions.",
        None,
        True,
    ),
    # --- Crisp Non-Repetitive Instruction Following & Systems Analysis ---
    (
        "analysis",
        "Give exactly 4 distinct bullet points explaining why virtual memory page faults degrade tail latency in database engines. Each bullet must describe a completely different mechanism (no repeated phrases across bullets) and stay under 25 words.",
        None,
        False,
    ),
    (
        "analysis",
        "Explain 3 distinct bottlenecks in transformer autoregressive decoding on unified-memory Apple Silicon (memory bandwidth, KV-cache footprint, and kernel launch overhead) in exactly 3 numbered items with concrete numbers and zero repeated phrasing.",
        None,
        False,
    ),
    (
        "creative_muse",
        "Return a valid JSON object with keys `algorithm`, `time_complexity`, `space_complexity`, and `pitfalls` (an array of exactly 3 short unique strings) describing 3-color DFS cycle detection.",
        None,
        False,
    ),
    (
        "creative_muse",
        "Summarize the difference between SimPO and DPO preference optimization in exactly 4 concise sentences without reusing technical phrases across sentences.",
        None,
        False,
    ),
]


def normalize_prompt_for_dedup(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def prompt_text_hash(text: str) -> str:
    return hashlib.sha256(normalize_prompt_for_dedup(text).encode("utf-8")).hexdigest()[:20]


def load_excluded_prompt_hashes(paths: Sequence[pathlib.Path]) -> Set[str]:
    excluded: Set[str] = set()
    for p in paths:
        if not p or not p.is_file():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                for key in ("prompt", "question", "problem", "instruction"):
                    val = obj.get(key)
                    if isinstance(val, str) and val.strip():
                        excluded.add(prompt_text_hash(val))
                        # Also strip standard math wrapper suffix if present
                        stripped = re.sub(
                            r"\n\n(?:Solve step by step|Show clear reasoning)[^\n]*$",
                            "",
                            val.strip(),
                        )
                        if stripped != val.strip():
                            excluded.add(prompt_text_hash(stripped))
    return excluded


def make_prompt_id(category: str, prompt: str) -> str:
    h = hashlib.sha256(f"{category}\n{prompt.strip()}".encode("utf-8")).hexdigest()
    return h[:16]


def build_seed_prompts(include_hard: bool = False) -> List[PromptItem]:
    items: List[PromptItem] = []
    for cat, text, expected, req_code in BUILTIN_SEED_SPECS:
        items.append(
            PromptItem(
                id=make_prompt_id(cat, text),
                category=cat,
                prompt=text,
                expected_answer=expected,
                require_code=req_code,
                source="builtin_seed",
            )
        )
    if include_hard:
        for cat, text, expected, req_code in HARD_SEED_SPECS:
            items.append(
                PromptItem(
                    id=make_prompt_id(cat, text),
                    category=cat,
                    prompt=text,
                    expected_answer=expected,
                    require_code=req_code,
                    source="hard_seed",
                )
            )
    return items


def _extract_gsm8k_answer(ans_text: str) -> Optional[str]:
    m = re.search(r"####\s*([^\n]+)", ans_text)
    return m.group(1).strip().replace(",", "") if m else None


def _extract_boxed_answer(text: str) -> Optional[str]:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    depth = 0
    start = idx + len("\\boxed{")
    for pos in range(start, len(text)):
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            if depth == 0:
                return text[start:pos].strip()
            depth -= 1
    return None


def _extract_first_user_turn(row: Dict[str, Any]) -> str:
    """Extracts the first substantive `role == 'user'` turn from a chat dataset row."""
    msgs = row.get("messages")
    if isinstance(msgs, list):
        for msg in msgs:
            if isinstance(msg, dict) and msg.get("role") == "user":
                text = str(msg.get("content", "")).strip()
                if text:
                    return text
    if row.get("role") == "prompter" and row.get("lang", "en") == "en":
        return str(row.get("text", "")).strip()
    return ""


def _classify_magpie_category(raw_cat: Any) -> str:
    cat = str(raw_cat or "").strip().lower()
    if any(k in cat for k in ("analysis", "information", "reasoning", "science", "math", "data", "planning")):
        return "analysis"
    return "creative_muse"


def load_hf_prompt_mix(
    num_prompts: int,
    seed: int = 42,
    hard_mix: bool = False,
    exclude_hashes: Optional[Set[str]] = None,
) -> List[PromptItem]:
    """Loads a balanced high-bar prompt mix from open HuggingFace datasets.

    Standard mix (`hard_mix=False`):
      - 35% math (15% GSM8K train + 20% competition math)
      - 30% code (Magicoder-OSS-Instruct-75K -> Evol-Instruct-Code-80k)
      - 35% analysis / general / Muse creative (`smol-magpie-ultra` -> `oasst2`)

    Hard-reasoning V2 mix (`hard_mix=True`):
      - 45% hard math (40% competition_math/NuminaMath train + 5% GSM8K train;
        STRICTLY excludes MATH-500 test & GSM8K test for zero eval contamination!)
      - 35% algorithmic Python & Rust code (Magicoder -> Evol-Instruct-Code)
      - 20% crisp non-repetitive instruction-following & analysis (`smol-magpie-ultra`)
    """
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        print("[01_generate_cot] `datasets` not installed; using built-in seeds only.", file=sys.stderr)
        return []

    rng = random.Random(seed)
    items: List[PromptItem] = []
    seen_ids: Set[str] = set()
    excl: Set[str] = set(exclude_hashes or ())

    def try_load(name: str, config: Optional[str], split: str):
        try:
            return load_dataset(name, config, split=split) if config else load_dataset(name, split=split)
        except Exception as exc:
            print(f"[01_generate_cot] Skipping HF dataset {name} ({config}/{split}): {exc}", file=sys.stderr)
            return None

    # Auto-exclude HuggingFaceH4/MATH-500:test and openai/gsm8k:test so qwedsacf/competition_math
    # (whose "train" split contains all 12.5k MATH problems) can never leak eval test problems.
    if hard_mix:
        auto_excl = 0
        for ds_name, ds_cfg, ds_split, field_name in (
            ("HuggingFaceH4/MATH-500", None, "test", "problem"),
            ("openai/gsm8k", "main", "test", "question"),
        ):
            eval_ds = try_load(ds_name, ds_cfg, ds_split)
            if eval_ds is None:
                continue
            for row in eval_ds:
                q_txt = str(row.get(field_name, "")).strip()
                if q_txt:
                    excl.add(prompt_text_hash(q_txt))
                    auto_excl += 1
        if auto_excl > 0:
            print(f"[01_generate_cot] Auto-excluded {auto_excl} eval-test prompts (MATH-500/GSM8K test) from hard_mix.")

    def is_excluded(raw_q: str, wrapped_q: str = "") -> bool:
        if not excl:
            return False
        if prompt_text_hash(raw_q) in excl:
            return True
        if wrapped_q and prompt_text_hash(wrapped_q) in excl:
            return True
        return False

    def add_item(item: PromptItem, raw_q: str = "") -> bool:
        if item.id in seen_ids:
            return False
        if is_excluded(raw_q or item.prompt, item.prompt):
            return False
        seen_ids.add(item.id)
        items.append(item)
        return True

    if hard_mix:
        target_gsm8k = int(num_prompts * 0.05)
        target_math_comp = int(num_prompts * 0.40)
        target_code = int(num_prompts * 0.35)
        target_general = max(0, num_prompts - target_gsm8k - target_math_comp - target_code)
    else:
        target_gsm8k = int(num_prompts * 0.15)
        target_math_comp = int(num_prompts * 0.20)
        target_code = int(num_prompts * 0.30)
        target_general = max(0, num_prompts - target_gsm8k - target_math_comp - target_code)

    # 1. GSM8K math (train split ONLY) with exact ground-truth numeric answers
    gsm_added = 0
    ds = try_load("openai/gsm8k", "main", "train")
    if ds is not None and target_gsm8k > 0:
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        for i in idxs:
            if gsm_added >= target_gsm8k:
                break
            row = ds[i]
            q = str(row.get("question", "")).strip()
            exp = _extract_gsm8k_answer(str(row.get("answer", "")))
            if q and exp:
                prompt = f"{q}\n\nSolve step by step and end with \\boxed{{answer}}."
                if add_item(
                    PromptItem(
                        id=make_prompt_id("math", prompt),
                        category="math",
                        prompt=prompt,
                        expected_answer=exp,
                        source="openai/gsm8k",
                    ),
                    raw_q=q,
                ):
                    gsm_added += 1

    # Roll any unmet GSM8K quota into competition math
    target_math_comp += max(0, target_gsm8k - gsm_added)

    # 2. Competition math: NEVER load MATH-500 test in hard_mix (zero test-set leakage!)
    math_comp_added = 0
    if hard_mix:
        math_sources = [
            ("qwedsacf/competition_math", None, "train", "competition_math"),
            ("AI-MO/NuminaMath-CoT", None, "train", "numina_math_cot"),
            ("hendrycks/competition_math", None, "train", "hendrycks_math"),
        ]
    else:
        math_sources = [
            ("qwedsacf/competition_math", None, "train", "competition_math"),
            ("AI-MO/NuminaMath-CoT", None, "train", "numina_math_cot"),
        ]
    for ds_name, ds_cfg, ds_split, src_tag in math_sources:
        if math_comp_added >= target_math_comp:
            break
        ds = try_load(ds_name, ds_cfg, ds_split)
        if ds is None:
            continue
        need = target_math_comp - math_comp_added
        n_rows = len(ds)
        sample_n = min(n_rows, max(need * 3, need + 512))
        idxs = rng.sample(range(n_rows), sample_n) if sample_n < n_rows else rng.sample(range(n_rows), n_rows)
        for i in idxs:
            if math_comp_added >= target_math_comp:
                break
            row = ds[i]
            q = str(row.get("problem", "")).strip()
            if not (15 <= len(q) <= 3000):
                continue
            exp = str(row.get("answer", "")).strip() or _extract_boxed_answer(str(row.get("solution", "")))
            # In hard_mix, require an exact ground-truth answer so every math trace is verified!
            if hard_mix and not exp:
                continue
            prompt = f"{q}\n\nShow clear reasoning and put the final answer in \\boxed{{...}}."
            if add_item(
                PromptItem(
                    id=make_prompt_id("math", prompt),
                    category="math",
                    prompt=prompt,
                    expected_answer=exp or None,
                    source=src_tag,
                ),
                raw_q=q,
            ):
                math_comp_added += 1

    # 3. High-bar coding prompts (cascade Magicoder -> Evol-Instruct-Code; prioritize Python/Rust in hard_mix)
    code_added = 0
    code_sources = [
        ("ise-uiuc/Magicoder-OSS-Instruct-75K", None, "train", "magicoder"),
        ("nickrosh/Evol-Instruct-Code-80k-v1", None, "train", "evol_code"),
    ]
    _HARD_CODE_RE = re.compile(r"\b(python|rust|algorithm|graph|tree|dynamic programming|binary search|dfs|bfs|heap|sort|matrix)\b", re.IGNORECASE)
    for ds_name, ds_cfg, ds_split, src_tag in code_sources:
        if code_added >= target_code:
            break
        ds = try_load(ds_name, ds_cfg, ds_split)
        if ds is None:
            continue
        need = target_code - code_added
        n_rows = len(ds)
        sample_n = min(n_rows, max(need * (4 if hard_mix else 2), need + 512))
        idxs = rng.sample(range(n_rows), sample_n) if sample_n < n_rows else rng.sample(range(n_rows), n_rows)
        fallback_buf: List[PromptItem] = []
        for i in idxs:
            if code_added >= target_code:
                break
            row = ds[i]
            q = str(row.get("problem") or row.get("instruction") or "").strip()
            if not (20 <= len(q) <= 3000):
                continue
            lang = str(row.get("lang", "")).strip().lower()
            item = PromptItem(
                id=make_prompt_id("code", q),
                category="code",
                prompt=q,
                require_code=True,
                source=src_tag,
            )
            if hard_mix:
                if lang in ("python", "rust") or _HARD_CODE_RE.search(q):
                    if add_item(item, raw_q=q):
                        code_added += 1
                elif len(fallback_buf) < need:
                    fallback_buf.append(item)
            else:
                if add_item(item, raw_q=q):
                    code_added += 1
        if hard_mix and code_added < target_code:
            for item in fallback_buf:
                if code_added >= target_code:
                    break
                if add_item(item, raw_q=item.prompt):
                    code_added += 1

    # 4. Analysis / STEM / general / Muse creative prompts (`smol-magpie-ultra` -> `oasst2`)
    gen_added = 0
    gen_sources = [
        ("HuggingFaceTB/smoltalk", "smol-magpie-ultra", "train", "smol_magpie_ultra"),
        ("OpenAssistant/oasst2", None, "train", "oasst2"),
    ]
    for ds_name, ds_cfg, ds_split, src_tag in gen_sources:
        if gen_added >= target_general:
            break
        ds = try_load(ds_name, ds_cfg, ds_split)
        if ds is None:
            continue
        need = target_general - gen_added
        n_rows = len(ds)
        sample_n = min(n_rows, max(need * 3, need + 512))
        idxs = rng.sample(range(n_rows), sample_n) if sample_n < n_rows else rng.sample(range(n_rows), n_rows)
        for i in idxs:
            if gen_added >= target_general:
                break
            row = ds[i]
            qual = str(row.get("quality", "")).strip().lower()
            if qual and qual in ("poor", "very poor", "average"):
                continue
            q = _extract_first_user_turn(row)
            if 20 <= len(q) <= 2500:
                cat = _classify_magpie_category(row.get("category"))
                if add_item(
                    PromptItem(
                        id=make_prompt_id(cat, q),
                        category=cat,
                        prompt=q,
                        source=src_tag,
                    ),
                    raw_q=q,
                ):
                    gen_added += 1

    return items


def load_extra_prompts_jsonl(path: pathlib.Path) -> List[PromptItem]:
    items: List[PromptItem] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            cat = str(obj.get("category", "custom"))
            text = str(obj["prompt"]).strip()
            pid = str(obj.get("id") or make_prompt_id(cat, text))
            items.append(
                PromptItem(
                    id=pid,
                    category=cat,
                    prompt=text,
                    system=str(obj.get("system") or DEFAULT_SYSTEM_PROMPT),
                    expected_answer=obj.get("expected_answer"),
                    require_code=bool(obj.get("require_code", False)),
                    source=str(obj.get("source", path.name)),
                )
            )
    return items


def deduplicate_and_shard(
    items: Sequence[PromptItem],
    shard_id: int,
    num_shards: int,
    limit: Optional[int] = None,
    seed: int = 42,
) -> List[PromptItem]:
    if num_shards < 1 or not (0 <= shard_id < num_shards):
        raise ValueError(f"Invalid shard specification: shard_id={shard_id}, num_shards={num_shards}")
    seen: Set[str] = set()
    unique: List[PromptItem] = []
    for item in items:
        if item.id not in seen:
            seen.add(item.id)
            unique.append(item)
    rng = random.Random(seed)
    rng.shuffle(unique)
    if limit is not None and limit > 0:
        unique = unique[:limit]
    return [item for idx, item in enumerate(unique) if idx % num_shards == shard_id]


# ---------------------------------------------------------------------------
# Teacher response parsing & rejection filtering
# ---------------------------------------------------------------------------
_GLIMMER_SEG_RE = re.compile(
    r"(?:<\|start\|>\s*assistant\s*)?to=(self|commentary|user)\s*<\|message\|>(.*?)(?=(?:<\|eom\|>|<\|eot\|>|<\|start\|>\s*assistant|$))",
    re.DOTALL,
)
# When `loopy serve` strips special tokens (<|start|>, <|message|>, <|eom|>, <|eot|>),
# Glimmer output arrives as `to=self<THINK>assistant to=user<ANSWER>` (often with NO space
# or punctuation between the end of <THINK> and `assistant to=user`).
_GLIMMER_STRIPPED_HDR_RE = re.compile(
    r"(?:^(?:assistant\s+)?|assistant\s+)to=(self|commentary|user)"
)
_GLIMMER_SPECIAL_RE = re.compile(r"<\|(?:start|end|eom|eot|message|begin_of_text|end_of_text)\|>")
_THINK_TAG_RE = re.compile(r"<think>(.*?)</think>(.*)", re.DOTALL)


def extract_thinking_and_answer(
    raw_content: str, reasoning_content: Optional[str] = None
) -> Tuple[str, str, Optional[str]]:
    """Extracts `(thinking, answer, error_reason)` from teacher response text.

    Handles:
      1. OpenAI `reasoning_content` + `content`
      2. Standard `<think>...</think>` inside `content`
      3. Muse Glimmer native `to=self<|message|>...<|eom|>...to=user<|message|>...`
      4. Muse Glimmer stripped-special-token output from `loopy serve`:
         `to=self<THINK>assistant to=user<ANSWER>` (with optional commentary/self segments)
    """
    rc = (reasoning_content or "").strip()
    content = (raw_content or "").strip()

    # Format 1: explicit reasoning_content field from loopy serve
    if rc:
        if "<think>" in content or "</think>" in content:
            return "", "", "leaked_think_tag_in_content"
        return rc, content, None

    # Format 3: Muse Glimmer native multi-recipient format (with <|message|> tags)
    if "to=self<|message|>" in content or "to=user<|message|>" in content:
        think_parts: List[str] = []
        user_parts: List[str] = []
        for match in _GLIMMER_SEG_RE.finditer(content):
            recipient = match.group(1)
            body = _GLIMMER_SPECIAL_RE.sub("", match.group(2)).strip()
            if not body:
                continue
            if recipient == "self":
                think_parts.append(body)
            elif recipient == "user":
                user_parts.append(body)
            elif recipient == "commentary":
                # Keep commentary inside reasoning unless no explicit user block exists
                think_parts.append(body)
        thinking = "\n\n".join(think_parts).strip()
        answer = "\n\n".join(user_parts).strip()
        if not thinking:
            return "", "", "missing_glimmer_self_reasoning"
        if not answer:
            return "", "", "missing_glimmer_user_answer"
        return thinking, answer, None

    # Format 4: Muse Glimmer stripped-special-token format from live `loopy serve`
    stripped_matches = list(_GLIMMER_STRIPPED_HDR_RE.finditer(content))
    if stripped_matches and (
        stripped_matches[0].start() == 0
        or any(m.group(1) == "user" for m in stripped_matches)
    ):
        think_parts = []
        user_parts = []
        for idx, match in enumerate(stripped_matches):
            recipient = match.group(1)
            end = stripped_matches[idx + 1].start() if idx + 1 < len(stripped_matches) else len(content)
            body = _GLIMMER_SPECIAL_RE.sub("", content[match.end() : end]).strip()
            if not body:
                continue
            if recipient in ("self", "commentary"):
                think_parts.append(body)
            elif recipient == "user":
                user_parts.append(body)
        thinking = "\n\n".join(think_parts).strip()
        answer = "\n\n".join(user_parts).strip()
        if not thinking:
            return "", "", "missing_glimmer_self_reasoning"
        if not answer:
            return "", "", "missing_glimmer_user_answer"
        return thinking, answer, None

    # Format 2: standard <think>...</think> tags
    if "<think>" in content or "</think>" in content:
        m = _THINK_TAG_RE.search(content)
        if not m:
            return "", "", "unclosed_or_malformed_think_tag"
        thinking = m.group(1).strip()
        answer = m.group(2).strip()
        if "<think>" in answer or "</think>" in answer:
            return "", "", "nested_or_duplicate_think_tag"
        return thinking, answer, None

    return "", "", "missing_thinking_block"


_STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "do", "does", "for", "from", "had", "has", "have", "how", "if",
    "in", "into", "is", "it", "its", "may", "might", "more", "most", "must",
    "not", "of", "on", "only", "or", "other", "our", "out", "over", "should",
    "so", "some", "such", "than", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "those", "to", "too", "under", "up",
    "use", "used", "using", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "will", "with", "without", "would",
    "you", "your", "each", "also", "both", "between", "through", "because",
    "since", "about", "after", "before", "during", "within", "across",
}

_FENCED_BLOCK_RE = re.compile(r"```([a-zA-Z0-9_+-]*)[ \t]*\n(.*?)```", re.DOTALL)
_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*•]+|\d+[.)])\s+")


def _strip_fenced_code_blocks(text: str) -> str:
    return _FENCED_BLOCK_RE.sub(" ", text)


def _prose_segments(text: str) -> Tuple[List[str], List[str]]:
    """Splits non-code prose into `(all_segments, bullet_segments)` for phrase/sentence checks."""
    prose = _strip_fenced_code_blocks(text)
    all_segs: List[str] = []
    bullets: List[str] = []
    for raw_line in prose.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _BULLET_LINE_RE.match(line):
            cleaned = _BULLET_LINE_RE.sub("", line).strip()
            if len(re.findall(r"[a-zA-Z]{2,}", cleaned)) >= 3:
                bullets.append(cleaned)
                all_segs.append(cleaned)
        else:
            parts = re.split(r"(?<=[.!?])\s+", line)
            for p in parts:
                p = p.strip()
                if len(re.findall(r"[a-zA-Z]{2,}", p)) >= 4:
                    all_segs.append(p)
    return all_segs, bullets


def _content_tokens(segment: str) -> List[str]:
    # Strip markdown formatting & latex macros like \frac, \boxed
    cleaned = re.sub(r"\\[a-zA-Z]+", " ", segment)
    return re.findall(r"[a-z][a-z0-9_-]{1,}", cleaned.lower())


def _is_content_ngram(ng: Tuple[str, ...]) -> bool:
    content = [w for w in ng if len(w) >= 4 and w not in _STOPWORDS]
    return len(content) >= 2


def detect_repetition(text: str, cfg: FilterConfig, check_phrases: bool = True) -> Tuple[bool, str, Dict[str, float]]:
    """Checks for char runs, repeated lines, n-gram loops, and cross-bullet/sentence phrase repetition."""
    metrics: Dict[str, float] = {}
    if not text:
        return False, "", metrics

    # 1. Long single-character run (e.g. "aaaaaaaaaaaaaaaaaaaaaaaaa")
    run_re = re.compile(r"(.)\1{" + str(max(4, cfg.max_char_run - 1)) + r",}")
    if run_re.search(text):
        return True, "char_run_loop", metrics

    # 2. Repeated non-trivial lines
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 12]
    if len(lines) >= 6:
        unique_lines = len(set(lines))
        rep_ratio = 1.0 - (unique_lines / len(lines))
        metrics["repeated_line_ratio"] = round(rep_ratio, 4)
        if rep_ratio > cfg.max_repeated_line_ratio:
            return True, f"repeated_lines({rep_ratio:.2f})", metrics

    # 3. Word-level n-gram repetition (8-gram exact count & 5-gram duplicate ratio)
    words = re.findall(r"\S+", text.lower())
    if len(words) >= 40:
        counts8: Dict[Tuple[str, ...], int] = {}
        max_c8 = 0
        for i in range(len(words) - 7):
            ng = tuple(words[i : i + 8])
            c = counts8.get(ng, 0) + 1
            counts8[ng] = c
            if c > max_c8:
                max_c8 = c
        metrics["max_8gram_count"] = float(max_c8)
        if max_c8 >= cfg.max_ngram_repeat_count:
            return True, f"ngram8_loop(count={max_c8})", metrics

        total5 = len(words) - 4
        uniq5 = len({tuple(words[i : i + 5]) for i in range(total5)})
        dup5_ratio = 1.0 - (uniq5 / total5)
        metrics["dup_5gram_ratio"] = round(dup5_ratio, 4)
        if dup5_ratio > cfg.max_dup_5gram_ratio:
            return True, f"ngram5_ratio({dup5_ratio:.2f})", metrics

    # 4. Cross-bullet & cross-sentence content phrase + near-duplicate sentence detector
    #    Catches V1's repeated phrases like "split / page faults" repeated 3x across bullets.
    if check_phrases:
        all_segs, bullets = _prose_segments(text)

        # 4a. Repeated content 3-grams / 4-grams across distinct bullets
        if len(bullets) >= cfg.max_phrase_sentence_repeats:
            bullet_ng_counts: Dict[Tuple[str, ...], int] = {}
            for b in bullets:
                toks = _content_tokens(b)
                seen_in_b: Set[Tuple[str, ...]] = set()
                for n in (3, 4):
                    for i in range(len(toks) - n + 1):
                        ng = tuple(toks[i : i + n])
                        if _is_content_ngram(ng):
                            seen_in_b.add(ng)
                for ng in seen_in_b:
                    bullet_ng_counts[ng] = bullet_ng_counts.get(ng, 0) + 1
            if bullet_ng_counts:
                top_ng, top_cnt = max(bullet_ng_counts.items(), key=lambda kv: kv[1])
                metrics["max_bullet_phrase_count"] = float(top_cnt)
                thresh = cfg.max_phrase_sentence_repeats if len(bullets) <= 10 else max(cfg.max_phrase_sentence_repeats + 1, int(math.ceil(len(bullets) * 0.35)))
                if top_cnt >= thresh:
                    phrase = " ".join(top_ng)
                    return True, f"repeated_bullet_phrase({phrase},count={top_cnt})", metrics

        # 4b. Repeated content 4-grams (or 3-grams in short prose) across distinct sentences
        if len(all_segs) >= cfg.max_phrase_sentence_repeats:
            seg4_counts: Dict[Tuple[str, ...], int] = {}
            seg3_counts: Dict[Tuple[str, ...], int] = {}
            for seg in all_segs:
                toks = _content_tokens(seg)
                seen4: Set[Tuple[str, ...]] = set()
                seen3: Set[Tuple[str, ...]] = set()
                for i in range(len(toks) - 3):
                    ng4 = tuple(toks[i : i + 4])
                    if _is_content_ngram(ng4):
                        seen4.add(ng4)
                for i in range(len(toks) - 2):
                    ng3 = tuple(toks[i : i + 3])
                    if _is_content_ngram(ng3):
                        seen3.add(ng3)
                for ng in seen4:
                    seg4_counts[ng] = seg4_counts.get(ng, 0) + 1
                for ng in seen3:
                    seg3_counts[ng] = seg3_counts.get(ng, 0) + 1
            if seg4_counts:
                top4, cnt4 = max(seg4_counts.items(), key=lambda kv: kv[1])
                metrics["max_sent_4gram_count"] = float(cnt4)
                thresh4 = cfg.max_phrase_sentence_repeats if len(all_segs) <= 12 else max(4, int(math.ceil(len(all_segs) * 0.30)))
                if cnt4 >= thresh4:
                    return True, f"repeated_phrase({' '.join(top4)},count={cnt4})", metrics
            if seg3_counts and len(all_segs) <= 16:
                top3, cnt3 = max(seg3_counts.items(), key=lambda kv: kv[1])
                metrics["max_sent_3gram_count"] = float(cnt3)
                if cnt3 >= max(4, cfg.max_phrase_sentence_repeats + 1):
                    return True, f"repeated_3gram({' '.join(top3)},count={cnt3})", metrics

        # 4c. Exact duplicate long sentences & near-duplicate sentence pairs (Jaccard)
        if len(all_segs) >= 2:
            norm_counts: Dict[str, int] = {}
            seg_sets: List[Set[str]] = []
            for seg in all_segs:
                toks = _content_tokens(seg)
                norm = " ".join(toks)
                if len(norm) >= 28:
                    norm_counts[norm] = norm_counts.get(norm, 0) + 1
                cset = {w for w in toks if len(w) >= 3 and w not in _STOPWORDS}
                if len(toks) >= 6 and len(cset) >= 4:
                    seg_sets.append(cset)
            if norm_counts:
                max_dup_sent = max(norm_counts.values())
                if max_dup_sent >= (2 if len(all_segs) <= 12 else 3):
                    return True, f"duplicate_sentence(count={max_dup_sent})", metrics
            if len(seg_sets) >= 2:
                near_pairs = 0
                cap = min(len(seg_sets), 40)
                for i in range(cap):
                    si = seg_sets[i]
                    for j in range(i + 1, cap):
                        sj = seg_sets[j]
                        inter = len(si & sj)
                        if inter < 4:
                            continue
                        jacc = inter / float(len(si | sj))
                        if jacc >= cfg.near_dup_jaccard_threshold:
                            near_pairs += 1
                            if near_pairs >= cfg.max_near_dup_sentence_pairs:
                                metrics["near_dup_sentence_pairs"] = float(near_pairs)
                                return True, f"near_dup_sentences(pairs={near_pairs})", metrics

    return False, "", metrics


# ---------------------------------------------------------------------------
# Code Extraction & Execution / Compiler Verification (`--verify-code`)
# ---------------------------------------------------------------------------
_UNSAFE_PY_MODULES: Set[str] = {
    "subprocess", "shutil", "socket", "urllib", "http", "requests", "httpx",
    "aiohttp", "flask", "fastapi", "django", "tkinter", "multiprocessing",
    "ctypes", "signal", "webbrowser", "ftplib", "smtplib", "telnetlib",
    "paramiko", "pty", "fcntl", "resource", "torch", "triton", "numpy",
    "scipy", "pandas", "matplotlib", "sklearn", "cv2", "PIL", "tensorflow",
    "jax", "sympy", "transformers", "datasets", "peft", "bitsandbytes",
    "sqlalchemy", "psycopg2", "pymongo", "redis", "grpc", "aiofiles",
}
_UNSAFE_PY_CALLS: Set[str] = {"input", "system", "popen", "remove", "unlink", "rmdir", "rmtree", "fork", "kill"}
_RUST_STD_ROOTS: Set[str] = {"std", "core", "alloc", "crate", "self", "super"}
_RUSTC_BIN_CACHE: Optional[str] = None
_RUSTC_CHECKED: bool = False


def _find_rustc() -> Optional[str]:
    global _RUSTC_BIN_CACHE, _RUSTC_CHECKED
    if _RUSTC_CHECKED:
        return _RUSTC_BIN_CACHE
    _RUSTC_CHECKED = True
    found = shutil.which("rustc")
    if not found:
        cand = pathlib.Path.home() / ".cargo" / "bin" / "rustc"
        if cand.is_file() and os.access(str(cand), os.X_OK):
            found = str(cand)
    _RUSTC_BIN_CACHE = found
    return found


def extract_fenced_code_blocks(text: str) -> List[Tuple[str, str]]:
    """Extracts `(lang, code)` pairs from markdown triple-backtick blocks."""
    blocks: List[Tuple[str, str]] = []
    for m in _FENCED_BLOCK_RE.finditer(text or ""):
        lang = (m.group(1) or "").strip().lower()
        code = m.group(2).strip()
        if code:
            blocks.append((lang, code))
    return blocks


def _python_is_safe_to_exec(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in _UNSAFE_PY_MODULES:
                    return False
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".", 1)[0]
                if root in _UNSAFE_PY_MODULES:
                    return False
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if name in _UNSAFE_PY_CALLS:
                return False
            if name == "open":
                return False
            if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id == "os":
                return False
    return True


def verify_python_code(code: str, timeout: float = 3.0) -> Tuple[bool, str]:
    """Verifies Python code with `ast.parse` plus quick sandboxed execution when self-contained."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        msg = (exc.msg or "syntax_error").replace("\n", " ")[:80]
        return False, f"python_syntax_error:{msg}"

    if not _python_is_safe_to_exec(tree):
        return True, "python_ast_ok"

    # Run isolated subprocess sanity check in an empty temp dir with strict timeout
    with tempfile.TemporaryDirectory(prefix="muse_py_verify_") as td:
        script_path = pathlib.Path(td) / "snippet.py"
        script_path.write_text(code + "\n", encoding="utf-8")
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=td,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, "python_exec_timeout"
        except Exception as exc:
            return True, f"python_ast_ok_exec_skipped:{type(exc).__name__}"

        if proc.returncode != 0:
            err_lines = [ln.strip() for ln in proc.stderr.splitlines() if ln.strip()]
            tail = (err_lines[-1] if err_lines else f"rc={proc.returncode}")[:100]
            return False, f"python_exec_error:{tail}"
    return True, "python_exec_ok"


def _rust_uses_external_crate(code: str) -> bool:
    if re.search(r"^\s*extern\s+crate\s+(?!std\b|core\b|alloc\b)", code, re.MULTILINE):
        return True
    local_mods = set(re.findall(r"\bmod\s+([a-zA-Z_][a-zA-Z0-9_]*)\b", code))
    for m in re.finditer(r"^\s*(?:pub\s+)?use\s+(?:::)?([a-zA-Z_][a-zA-Z0-9_]*)\s*::", code, re.MULTILINE):
        root = m.group(1)
        if root not in _RUST_STD_ROOTS and root not in local_mods:
            return True
    return False


def _rust_is_complete_item(code: str) -> bool:
    return bool(re.search(r"\b(?:fn|struct|enum|trait|impl|type|const|static|mod)\s+[a-zA-Z_]", code))


def verify_rust_code(code: str, timeout: float = 8.0) -> Tuple[bool, str]:
    """Syntax + type + borrow-checks self-contained Rust via `rustc --emit=metadata`."""
    rustc = _find_rustc()
    if not rustc:
        return True, "rust_skipped_no_rustc"
    if not _rust_is_complete_item(code):
        return True, "rust_skipped_fragment"
    if _rust_uses_external_crate(code):
        return True, "rust_skipped_external_crate"

    has_tests = ("#[test]" in code) or ("#[cfg(test)]" in code)
    with tempfile.TemporaryDirectory(prefix="muse_rs_verify_") as td:
        src = pathlib.Path(td) / "snippet.rs"
        out_meta = pathlib.Path(td) / "libsnippet.rmeta"
        src.write_text(code + "\n", encoding="utf-8")
        cmd = [
            rustc,
            "--test" if has_tests else "--crate-type",
            *([] if has_tests else ["lib"]),
            "--edition",
            "2021",
            "-A",
            "warnings",
            "--emit=metadata",
            "-o",
            str(out_meta),
            str(src),
        ]
        try:
            proc = subprocess.run(
                cmd,
                cwd=td,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, "rust_compile_timeout"
        except Exception as exc:
            return True, f"rust_skipped:{type(exc).__name__}"

        if proc.returncode != 0:
            err_lines = [ln.strip() for ln in proc.stderr.splitlines() if ln.strip().startswith("error")]
            tail = (err_lines[0] if err_lines else f"rc={proc.returncode}")[:120]
            return False, f"rust_compile_error:{tail}"
    return True, "rust_rustc_ok"


def verify_code_blocks(answer_text: str, cfg: FilterConfig) -> Tuple[bool, str]:
    """Verifies extracted Python and Rust fenced blocks in `answer_text`."""
    blocks = extract_fenced_code_blocks(answer_text)
    if not blocks:
        return True, "no_code_blocks"

    checked = 0
    for lang, code in blocks:
        if lang in ("python", "py", "python3"):
            checked += 1
            ok, reason = verify_python_code(code, timeout=cfg.code_exec_timeout)
            if not ok:
                return False, reason
        elif lang in ("rust", "rs"):
            checked += 1
            ok, reason = verify_rust_code(code, timeout=cfg.rustc_timeout)
            if not ok:
                return False, reason
    return True, f"code_verified({checked})"


def _normalize_latex_expr(raw: str) -> str:
    s = raw.strip()
    s = s.replace("$", "").replace(",", "").replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
    # Apply once more for one level of nested fractions
    s = re.sub(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
    s = s.replace("\\pi", "pi").replace("\\cdot", "*").replace("\\times", "*")
    s = re.sub(r"^[a-zA-Z]\s*=\s*", "", s)
    s = s.rstrip(".")
    return s.strip()


def _parse_exact_fraction(raw: str) -> Optional[Fraction]:
    s = _normalize_latex_expr(raw).replace(" ", "")
    # Strip balanced outer parens
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        balanced = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i != len(s) - 1:
                    balanced = False
                    break
        if balanced and depth == 0:
            s = s[1:-1]
        else:
            break
    if s.endswith("%"):
        try:
            return Fraction(s[:-1]) / 100
        except Exception:
            return None
    m = re.fullmatch(r"\(?(-?\d+)\)?/\(?(-?\d+)\)?", s)
    if m:
        den = int(m.group(2))
        return Fraction(int(m.group(1)), den) if den != 0 else None
    if re.fullmatch(r"-?\d+(?:\.\d+)?", s):
        try:
            return Fraction(s)
        except Exception:
            return None
    return None


def _parse_numeric(raw: str) -> Optional[float]:
    frac = _parse_exact_fraction(raw)
    if frac is not None:
        return float(frac)
    s = _normalize_latex_expr(raw).replace(" ", "")
    # Safe pure-Python numeric evaluation for simple sqrt/pi arithmetic
    if re.fullmatch(r"[0-9+\-*/().sqrtpi]+", s):
        try:
            val = eval(s, {"__builtins__": {}}, {"sqrt": math.sqrt, "pi": math.pi})
            if isinstance(val, (int, float)) and math.isfinite(float(val)):
                return float(val)
        except Exception:
            pass
    try:
        return float(s)
    except Exception:
        return None


def _sympy_equiv(cand: str, expected: str) -> Optional[bool]:
    try:
        import sympy  # type: ignore
    except ImportError:
        return None
    try:
        c_norm = _normalize_latex_expr(cand).replace("^", "**")
        e_norm = _normalize_latex_expr(expected).replace("^", "**")
        c_expr = sympy.sympify(c_norm, locals={"sqrt": sympy.sqrt, "pi": sympy.pi})
        e_expr = sympy.sympify(e_norm, locals={"sqrt": sympy.sqrt, "pi": sympy.pi})
        diff = sympy.simplify(c_expr - e_expr)
        if diff == 0:
            return True
        if c_expr.is_number and e_expr.is_number:
            return abs(complex(c_expr.evalf()) - complex(e_expr.evalf())) < 1e-6
        return False
    except Exception:
        return None


def verify_expected_answer(answer_text: str, expected: str, cfg: FilterConfig) -> Tuple[bool, str]:
    """Verifies exact fraction, numeric, symbolic (SymPy if installed), or normalized string match."""
    cand = _extract_boxed_answer(answer_text)
    if cand is None:
        m = re.search(r"####\s*([^\n]+)", answer_text)
        if m:
            cand = m.group(1).strip()
    if cand is None:
        tail = answer_text[-200:]
        nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?", tail)
        cand = nums[-1] if nums else None
    if cand is None:
        return False, "expected_answer_not_found"

    # 1. Exact rational match first (avoids float rounding ambiguity on fractions)
    exp_frac = _parse_exact_fraction(expected)
    cand_frac = _parse_exact_fraction(cand)
    if exp_frac is not None and cand_frac is not None:
        if exp_frac == cand_frac:
            return True, "exact_fraction_match"
        if math.isclose(float(cand_frac), float(exp_frac), rel_tol=cfg.numeric_rel_tol, abs_tol=cfg.numeric_abs_tol):
            return True, "numeric_match"
        return False, f"numeric_mismatch(got={cand},want={expected})"

    # 2. Float numeric match (handles sqrt/pi expressions too)
    exp_num = _parse_numeric(expected)
    cand_num = _parse_numeric(cand)
    if exp_num is not None and cand_num is not None:
        if math.isclose(cand_num, exp_num, rel_tol=cfg.numeric_rel_tol, abs_tol=cfg.numeric_abs_tol):
            return True, "numeric_match"
        return False, f"numeric_mismatch(got={cand},want={expected})"

    # 3. Optional SymPy symbolic equivalence
    sym_ok = _sympy_equiv(cand, expected)
    if sym_ok is True:
        return True, "sympy_match"
    if sym_ok is False:
        return False, f"symbolic_mismatch(got={cand},want={expected})"

    norm_exp = re.sub(r"\s+", "", _normalize_latex_expr(expected)).lower()
    norm_cand = re.sub(r"\s+", "", _normalize_latex_expr(cand)).lower()
    if norm_cand == norm_exp:
        return True, "exact_match"
    return False, f"string_mismatch(got={cand},want={expected})"


def filter_cot_sample(
    item: PromptItem,
    raw_content: str,
    reasoning_content: Optional[str] = None,
    cfg: Optional[FilterConfig] = None,
) -> FilterResult:
    cfg = cfg or FilterConfig()
    thinking, answer, parse_err = extract_thinking_and_answer(raw_content, reasoning_content)
    if parse_err is not None:
        return FilterResult(accepted=False, reason=parse_err)

    # Reject leaked special tokens / recipient markers in final answer
    for bad in (
        "<|message|>",
        "<|eom|>",
        "<|eot|>",
        "<|start|>",
        "to=self",
        "assistant to=user",
        "assistant to=commentary",
        "<think>",
        "</think>",
    ):
        if bad in answer:
            return FilterResult(accepted=False, reason=f"leaked_marker_in_answer({bad})")

    # Length sanity
    if len(thinking) < cfg.min_think_chars:
        return FilterResult(accepted=False, reason=f"think_too_short({len(thinking)})")
    if len(thinking) > cfg.max_think_chars:
        return FilterResult(accepted=False, reason=f"think_too_long({len(thinking)})")
    if len(answer) < cfg.min_answer_chars:
        return FilterResult(accepted=False, reason=f"answer_too_short({len(answer)})")
    if len(answer) > cfg.max_answer_chars:
        return FilterResult(accepted=False, reason=f"answer_too_long({len(answer)})")
    if len(thinking) + len(answer) < cfg.min_total_chars:
        return FilterResult(accepted=False, reason="total_too_short")

    # Repetition / loop checks on thinking & answer (stronger phrase checks applied on answer prose)
    rep_t, rep_t_reason, m_t = detect_repetition(thinking, cfg, check_phrases=False)
    if rep_t:
        return FilterResult(accepted=False, reason=f"think_{rep_t_reason}", metrics=m_t)
    rep_a, rep_a_reason, m_a = detect_repetition(answer, cfg, check_phrases=True)
    if rep_a:
        return FilterResult(accepted=False, reason=f"answer_{rep_a_reason}", metrics=m_a)

    # Ground-truth check when available
    if item.expected_answer is not None:
        ok, gt_reason = verify_expected_answer(answer, item.expected_answer, cfg)
        if not ok:
            return FilterResult(accepted=False, reason=gt_reason)

    # Code-block format & optional execution/rustc verification
    if item.require_code and "```" not in answer:
        return FilterResult(accepted=False, reason="missing_code_block")
    code_status = ""
    if cfg.verify_code and ("```" in answer):
        code_ok, code_status = verify_code_blocks(answer, cfg)
        if not code_ok:
            return FilterResult(accepted=False, reason=code_status)

    assistant_text = f"<think>\n{thinking}\n</think>\n\n{answer}"
    metrics = {
        "think_chars": len(thinking),
        "answer_chars": len(answer),
        **({"code_verify": code_status} if code_status else {}),
        **{f"think_{k}": v for k, v in m_t.items()},
        **{f"answer_{k}": v for k, v in m_a.items()},
    }
    return FilterResult(
        accepted=True,
        reason="ok",
        thinking=thinking,
        answer=answer,
        assistant_text=assistant_text,
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# Async HTTP generation driver hitting `loopy serve`
# ---------------------------------------------------------------------------
def build_chat_payload(
    item: PromptItem,
    model_id: str,
    max_tokens: int,
    reasoning_effort: str,
    temperature: float,
) -> Dict[str, Any]:
    """Builds an exact `loopy serve` `/v1/chat/completions` payload.

    NOTE: For `ModelArch::Glimmer`, `loopy serve` strictly requires `temperature == 0.0`
    and NO penalty fields (`sampling.is_greedy() == true`).
    """
    payload: Dict[str, Any] = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": item.system},
            {"role": "user", "content": item.prompt},
        ],
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "reasoning_effort": reasoning_effort,
        "stream": False,
    }
    return payload


def _urllib_json(url: str, payload: Optional[Dict[str, Any]], headers: Dict[str, str], timeout: float) -> Tuple[int, Dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"error": raw}


def load_seen_ids(*paths: Optional[pathlib.Path]) -> Set[str]:
    seen: Set[str] = set()
    for p in paths:
        if p is None or not p.is_file():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if "id" in obj:
                        seen.add(str(obj["id"]))
                except json.JSONDecodeError:
                    continue
    return seen


async def probe_server_model_id(base_url: str, api_key: str, timeout: float = 30.0) -> str:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    url = base_url.rstrip("/") + "/health"
    if httpx is not None:
        async with httpx.AsyncClient(timeout=timeout) as client:
            r = await client.get(url, headers=headers)
            r.raise_for_status()
            data = r.json()
    else:
        status, data = await asyncio.to_thread(_urllib_json, url, None, headers, timeout)
        if status != 200:
            raise RuntimeError(f"GET {url} failed with HTTP {status}: {data}")
    if not data.get("ready", False):
        raise RuntimeError(f"Server at {base_url} is not ready: {data}")
    return str(data.get("model", "loopy-model"))


async def run_generation(args: argparse.Namespace) -> None:
    out_path = pathlib.Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rej_path = pathlib.Path(args.rejected_out) if args.rejected_out else None
    if rej_path is not None:
        rej_path.parent.mkdir(parents=True, exist_ok=True)

    # Resolve --hard-mix smart defaults
    reasoning_effort = args.reasoning_effort
    max_tokens = args.max_tokens
    verify_code = bool(args.verify_code)
    if args.hard_mix:
        if not reasoning_effort:
            reasoning_effort = "medium"
        if max_tokens <= 0:
            max_tokens = 4096
        if not args.no_verify_code:
            verify_code = True
    else:
        if not reasoning_effort:
            reasoning_effort = "high"
        if max_tokens <= 0:
            max_tokens = 2560

    exclude_paths = [pathlib.Path(p) for p in (args.exclude_prompts_jsonl or []) if p]
    exclude_hashes = load_excluded_prompt_hashes(exclude_paths)
    if exclude_hashes:
        print(f"[01_generate_cot] Loaded {len(exclude_hashes)} excluded eval/test prompt hashes.")

    # Assemble prompt pool
    pool: List[PromptItem] = build_seed_prompts(include_hard=args.hard_mix)
    if args.extra_prompts_jsonl:
        pool.extend(load_extra_prompts_jsonl(pathlib.Path(args.extra_prompts_jsonl)))
    if not args.seed_only:
        pool.extend(
            load_hf_prompt_mix(
                args.num_prompts,
                seed=args.seed,
                hard_mix=args.hard_mix,
                exclude_hashes=exclude_hashes,
            )
        )
    if exclude_hashes:
        pool = [it for it in pool if prompt_text_hash(it.prompt) not in exclude_hashes]

    shard_items = deduplicate_and_shard(
        pool,
        shard_id=args.shard_id,
        num_shards=args.num_shards,
        limit=args.num_prompts,
        seed=args.seed,
    )
    seen = load_seen_ids(out_path, rej_path)
    pending = [item for item in shard_items if item.id not in seen]

    print(
        f"[01_generate_cot] Shard {args.shard_id}/{args.num_shards} "
        f"(hard_mix={args.hard_mix}, effort={reasoning_effort}, max_tokens={max_tokens}, verify_code={verify_code}): "
        f"total={len(shard_items)}, already_done={len(shard_items) - len(pending)}, pending={len(pending)}"
    )
    if not pending:
        print("[01_generate_cot] Nothing pending; shard complete.")
        return

    model_id = args.model or await probe_server_model_id(args.base_url, args.api_key)
    print(f"[01_generate_cot] Connected to {args.base_url} (model={model_id}, concurrency={args.concurrency})")

    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"

    filter_cfg = FilterConfig(
        min_think_chars=args.min_think_chars,
        max_think_chars=args.max_think_chars,
        min_answer_chars=args.min_answer_chars,
        verify_code=verify_code,
        code_exec_timeout=args.code_exec_timeout,
        rustc_timeout=args.rustc_timeout,
    )
    sem = asyncio.Semaphore(args.concurrency)
    write_lock = asyncio.Lock()
    stats = {"accepted": 0, "rejected": 0, "errors": 0, "completion_tokens": 0}
    rej_reasons: Dict[str, int] = {}
    t0 = time.monotonic()

    endpoint = args.base_url.rstrip("/") + "/v1/chat/completions"

    out_f = out_path.open("a", encoding="utf-8", buffering=1)
    rej_f = rej_path.open("a", encoding="utf-8", buffering=1) if rej_path else None

    async def call_once(client: Any, payload: Dict[str, Any]) -> Dict[str, Any]:
        for attempt in range(1, args.max_retries + 1):
            try:
                if client is not None:
                    resp = await client.post(endpoint, json=payload, headers=headers)
                    if resp.status_code in (429, 502, 503, 504):
                        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                    resp.raise_for_status()
                    return resp.json()
                else:
                    st, data = await asyncio.to_thread(_urllib_json, endpoint, payload, headers, args.timeout)
                    if st in (429, 502, 503, 504):
                        raise RuntimeError(f"HTTP {st}: {data}")
                    if st != 200:
                        raise RuntimeError(f"HTTP {st}: {data}")
                    return data
            except Exception as exc:
                if attempt == args.max_retries:
                    raise
                backoff = min(30.0, (1.8 ** attempt) + random.uniform(0.0, 0.5))
                print(
                    f"[01_generate_cot] Retry {attempt}/{args.max_retries} after error ({exc}); sleeping {backoff:.1f}s",
                    file=sys.stderr,
                )
                await asyncio.sleep(backoff)
        raise RuntimeError("unreachable")

    async def worker(client: Any, item: PromptItem) -> None:
        payload = build_chat_payload(
            item=item,
            model_id=model_id,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            temperature=args.temperature,
        )
        async with sem:
            try:
                resp = await call_once(client, payload)
            except Exception as exc:
                async with write_lock:
                    stats["errors"] += 1
                    if rej_f is not None:
                        rej_f.write(
                            json.dumps({"id": item.id, "category": item.category, "reason": f"http_error:{exc}"})
                            + "\n"
                        )
                return

        choice = (resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        usage = resp.get("usage") or {}
        comp_toks = int(usage.get("completion_tokens") or 0)
        # Run filter_cot_sample in worker thread when code verification spawns subprocesses
        if filter_cfg.verify_code and "```" in str(msg.get("content") or ""):
            res = await asyncio.to_thread(
                filter_cot_sample,
                item,
                str(msg.get("content") or ""),
                msg.get("reasoning_content"),
                filter_cfg,
            )
        else:
            res = filter_cot_sample(
                item=item,
                raw_content=str(msg.get("content") or ""),
                reasoning_content=msg.get("reasoning_content"),
                cfg=filter_cfg,
            )

        async with write_lock:
            stats["completion_tokens"] += comp_toks
            if res.accepted:
                stats["accepted"] += 1
                rec = {
                    "id": item.id,
                    "category": item.category,
                    "source": item.source,
                    "system": item.system,
                    "prompt": item.prompt,
                    "expected_answer": item.expected_answer,
                    "require_code": item.require_code,
                    "thinking": res.thinking,
                    "answer": res.answer,
                    "assistant_text": res.assistant_text,
                    "messages": [
                        {"role": "system", "content": item.system},
                        {"role": "user", "content": item.prompt},
                        {"role": "assistant", "content": res.assistant_text},
                    ],
                    "meta": {
                        "teacher": model_id,
                        "reasoning_effort": reasoning_effort,
                        "hard_mix": bool(args.hard_mix),
                        "completion_tokens": comp_toks,
                        "finish_reason": choice.get("finish_reason"),
                        **res.metrics,
                    },
                }
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            else:
                stats["rejected"] += 1
                rej_reasons[res.reason] = rej_reasons.get(res.reason, 0) + 1
                if rej_f is not None:
                    rej_f.write(
                        json.dumps(
                            {
                                "id": item.id,
                                "category": item.category,
                                "reason": res.reason,
                                "finish_reason": choice.get("finish_reason"),
                                "completion_tokens": comp_toks,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            done = stats["accepted"] + stats["rejected"] + stats["errors"]
            if done % max(1, args.log_every) == 0 or done == len(pending):
                dt = max(1e-3, time.monotonic() - t0)
                tok_s = stats["completion_tokens"] / dt
                acc_rate = 100.0 * stats["accepted"] / max(1, stats["accepted"] + stats["rejected"])
                print(
                    f"[01_generate_cot] shard={args.shard_id} {done}/{len(pending)} "
                    f"acc={stats['accepted']} rej={stats['rejected']} err={stats['errors']} "
                    f"({acc_rate:.1f}% accept, {tok_s:.1f} tok/s)"
                )

    try:
        if httpx is not None:
            limits = httpx.Limits(max_connections=args.concurrency + 8, max_keepalive_connections=args.concurrency)
            async with httpx.AsyncClient(timeout=args.timeout, limits=limits) as client:
                await asyncio.gather(*(worker(client, it) for it in pending))
        else:
            await asyncio.gather(*(worker(None, it) for it in pending))
    finally:
        out_f.close()
        if rej_f is not None:
            rej_f.close()

    if rej_reasons:
        top_rej = sorted(rej_reasons.items(), key=lambda kv: -kv[1])[:8]
        print(f"[01_generate_cot] Top rejection reasons: {top_rej}")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="High-throughput async CoT generator hitting `loopy serve`.")
    ap.add_argument("--base-url", default="http://127.0.0.1:18080", help="loopy serve base URL")
    ap.add_argument("--model", default="", help="Optional model ID override (auto-detected from /health)")
    ap.add_argument("--api-key", default="", help="Optional Bearer token")
    ap.add_argument("--concurrency", type=int, default=32, help="Concurrent in-flight requests (32 or 64)")
    ap.add_argument("--shard-id", type=int, default=0, help="Shard index in [0, num-shards)")
    ap.add_argument("--num-shards", type=int, default=1, help="Total shards (2 for 2x RTX 5090)")
    ap.add_argument("--num-prompts", type=int, default=12000, help="Total prompt cap across all shards")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic shuffle seed")
    ap.add_argument("--seed-only", action="store_true", help="Use only built-in high-bar seeds (no HF downloads)")
    ap.add_argument("--hard-mix", action="store_true", help="V2 hard-reasoning mix (45% verified math, 35% Python/Rust code, 20% crisp analysis; defaults effort=medium, max_tokens=4096, verify_code=True)")
    ap.add_argument("--verify-code", action="store_true", help="Verify extracted Python (ast+sandbox exec) and Rust (rustc --emit=metadata) code blocks")
    ap.add_argument("--no-verify-code", action="store_true", help="Disable code verification even when --hard-mix is set")
    ap.add_argument("--code-exec-timeout", type=float, default=3.0, help="Timeout (s) for Python code execution sanity check")
    ap.add_argument("--rustc-timeout", type=float, default=8.0, help="Timeout (s) for rustc syntax/borrow check")
    ap.add_argument("--extra-prompts-jsonl", default="", help="Optional JSONL of custom prompts")
    ap.add_argument("--exclude-prompts-jsonl", action="append", default=[], help="Optional eval/test JSONL(s) whose prompts must be excluded (repeatable)")
    ap.add_argument("--reasoning-effort", default="", choices=["", "off", "low", "medium", "high", "xhigh"], help="Reasoning effort (default: medium in --hard-mix, high otherwise)")
    ap.add_argument("--temperature", type=float, default=0.0, help="Must be 0.0 for Muse Glimmer greedy serve")
    ap.add_argument("--max-tokens", type=int, default=0, help="Max completion tokens (0 = auto: 4096 for --hard-mix, 2560 otherwise)")
    ap.add_argument("--min-think-chars", type=int, default=40)
    ap.add_argument("--max-think-chars", type=int, default=16000)
    ap.add_argument("--min-answer-chars", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=600.0, help="Per-request HTTP timeout (seconds)")
    ap.add_argument("--max-retries", type=int, default=4)
    ap.add_argument("--log-every", type=int, default=16)
    ap.add_argument("--output", required=True, help="Output accepted CoT JSONL path")
    ap.add_argument("--rejected-out", default="", help="Optional rejected samples log JSONL path")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    asyncio.run(run_generation(args))


if __name__ == "__main__":
    main()
