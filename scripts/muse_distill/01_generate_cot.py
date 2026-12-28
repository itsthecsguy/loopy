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
import asyncio
import hashlib
import json
import math
import pathlib
import random
import re
import sys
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


def make_prompt_id(category: str, prompt: str) -> str:
    h = hashlib.sha256(f"{category}\n{prompt.strip()}".encode("utf-8")).hexdigest()
    return h[:16]


def build_seed_prompts() -> List[PromptItem]:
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


def load_hf_prompt_mix(num_prompts: int, seed: int = 42) -> List[PromptItem]:
    """Loads a balanced high-bar prompt mix from open HuggingFace datasets.

    Target mix:
      - 35% math (15% GSM8K + 20% competition math cascading MATH-500 -> competition_math -> NuminaMath-CoT)
      - 30% code (Magicoder-OSS-Instruct-75K -> Evol-Instruct-Code-80k)
      - 35% analysis / general / Muse creative (`HuggingFaceTB/smoltalk` `smol-magpie-ultra` -> `oasst2`)
    """
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        print("[01_generate_cot] `datasets` not installed; using built-in seeds only.", file=sys.stderr)
        return []

    rng = random.Random(seed)
    items: List[PromptItem] = []
    seen_ids: Set[str] = set()

    def add_item(item: PromptItem) -> bool:
        if item.id in seen_ids:
            return False
        seen_ids.add(item.id)
        items.append(item)
        return True

    target_gsm8k = int(num_prompts * 0.15)
    target_math_comp = int(num_prompts * 0.20)
    target_code = int(num_prompts * 0.30)
    target_general = max(0, num_prompts - target_gsm8k - target_math_comp - target_code)

    def try_load(name: str, config: Optional[str], split: str):
        try:
            return load_dataset(name, config, split=split) if config else load_dataset(name, split=split)
        except Exception as exc:
            print(f"[01_generate_cot] Skipping HF dataset {name} ({config}/{split}): {exc}", file=sys.stderr)
            return None

    # 1. GSM8K math with exact ground-truth numeric answers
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
            if q:
                prompt = f"{q}\n\nSolve step by step and end with \\boxed{{answer}}."
                if add_item(
                    PromptItem(
                        id=make_prompt_id("math", prompt),
                        category="math",
                        prompt=prompt,
                        expected_answer=exp,
                        source="openai/gsm8k",
                    )
                ):
                    gsm_added += 1

    # Roll any unmet GSM8K quota (e.g. when 15% of num_prompts > 7473) into competition math
    target_math_comp += max(0, target_gsm8k - gsm_added)

    # 2. Competition math: cascade MATH-500 -> qwedsacf/competition_math -> AI-MO/NuminaMath-CoT
    math_comp_added = 0
    math_sources = [
        ("HuggingFaceH4/MATH-500", None, "test", "math_500"),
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
        # Avoid allocating/shuffling an 860K index list unless needed; sample cleanly
        sample_n = min(n_rows, max(need * 2, need + 256))
        idxs = rng.sample(range(n_rows), sample_n) if sample_n < n_rows else rng.sample(range(n_rows), n_rows)
        for i in idxs:
            if math_comp_added >= target_math_comp:
                break
            row = ds[i]
            q = str(row.get("problem", "")).strip()
            if not (15 <= len(q) <= 3000):
                continue
            exp = str(row.get("answer", "")).strip() or _extract_boxed_answer(str(row.get("solution", "")))
            prompt = f"{q}\n\nShow clear reasoning and put the final answer in \\boxed{{...}}."
            if add_item(
                PromptItem(
                    id=make_prompt_id("math", prompt),
                    category="math",
                    prompt=prompt,
                    expected_answer=exp or None,
                    source=src_tag,
                )
            ):
                math_comp_added += 1

    # 3. High-bar coding prompts (cascade Magicoder -> Evol-Instruct-Code)
    code_added = 0
    code_sources = [
        ("ise-uiuc/Magicoder-OSS-Instruct-75K", None, "train", "magicoder"),
        ("nickrosh/Evol-Instruct-Code-80k-v1", None, "train", "evol_code"),
    ]
    for ds_name, ds_cfg, ds_split, src_tag in code_sources:
        if code_added >= target_code:
            break
        ds = try_load(ds_name, ds_cfg, ds_split)
        if ds is None:
            continue
        need = target_code - code_added
        n_rows = len(ds)
        sample_n = min(n_rows, max(need * 2, need + 256))
        idxs = rng.sample(range(n_rows), sample_n) if sample_n < n_rows else rng.sample(range(n_rows), n_rows)
        for i in idxs:
            if code_added >= target_code:
                break
            row = ds[i]
            q = str(row.get("problem") or row.get("instruction") or "").strip()
            if 20 <= len(q) <= 3000:
                if add_item(
                    PromptItem(
                        id=make_prompt_id("code", q),
                        category="code",
                        prompt=q,
                        require_code=True,
                        source=src_tag,
                    )
                ):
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
                    )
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


def detect_repetition(text: str, cfg: FilterConfig) -> Tuple[bool, str, Dict[str, float]]:
    """Checks for degenerate character runs, repeated lines, and sliding n-gram loops."""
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

    return False, "", metrics


def _parse_numeric(raw: str) -> Optional[float]:
    s = raw.strip()
    s = s.replace("$", "").replace(",", "").replace(" ", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    # Handle \frac{a}{b}
    frac_m = re.fullmatch(r"\\d?frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", s)
    if frac_m:
        num, den = float(frac_m.group(1)), float(frac_m.group(2))
        return num / den if den != 0 else None
    try:
        if "/" in s and re.fullmatch(r"-?\d+/-?\d+", s):
            return float(Fraction(s))
        return float(s)
    except Exception:
        return None


def verify_expected_answer(answer_text: str, expected: str, cfg: FilterConfig) -> Tuple[bool, str]:
    """Verifies numeric or exact ground-truth answer match."""
    cand = _extract_boxed_answer(answer_text)
    if cand is None:
        m = re.search(r"####\s*([^\n]+)", answer_text)
        if m:
            cand = m.group(1).strip()
    if cand is None:
        # Fall back to last numeric token in final 200 chars of answer
        tail = answer_text[-200:]
        nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?", tail)
        cand = nums[-1] if nums else None
    if cand is None:
        return False, "expected_answer_not_found"

    exp_num = _parse_numeric(expected)
    cand_num = _parse_numeric(cand)
    if exp_num is not None and cand_num is not None:
        if math.isclose(cand_num, exp_num, rel_tol=cfg.numeric_rel_tol, abs_tol=cfg.numeric_abs_tol):
            return True, "numeric_match"
        return False, f"numeric_mismatch(got={cand},want={expected})"

    norm_exp = re.sub(r"\s+", "", expected).lower()
    norm_cand = re.sub(r"\s+", "", cand).lower()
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

    # Repetition / loop checks on thinking & answer
    rep_t, rep_t_reason, m_t = detect_repetition(thinking, cfg)
    if rep_t:
        return FilterResult(accepted=False, reason=f"think_{rep_t_reason}", metrics=m_t)
    rep_a, rep_a_reason, m_a = detect_repetition(answer, cfg)
    if rep_a:
        return FilterResult(accepted=False, reason=f"answer_{rep_a_reason}", metrics=m_a)

    # Ground-truth check when available
    if item.expected_answer is not None:
        ok, gt_reason = verify_expected_answer(answer, item.expected_answer, cfg)
        if not ok:
            return FilterResult(accepted=False, reason=gt_reason)

    # Code-block format check when required
    if item.require_code and "```" not in answer:
        return FilterResult(accepted=False, reason="missing_code_block")

    assistant_text = f"<think>\n{thinking}\n</think>\n\n{answer}"
    metrics = {
        "think_chars": len(thinking),
        "answer_chars": len(answer),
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

    # Assemble prompt pool
    pool: List[PromptItem] = build_seed_prompts()
    if args.extra_prompts_jsonl:
        pool.extend(load_extra_prompts_jsonl(pathlib.Path(args.extra_prompts_jsonl)))
    if not args.seed_only:
        pool.extend(load_hf_prompt_mix(args.num_prompts, seed=args.seed))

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
        f"[01_generate_cot] Shard {args.shard_id}/{args.num_shards}: "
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
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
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
                        "reasoning_effort": args.reasoning_effort,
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
    ap.add_argument("--extra-prompts-jsonl", default="", help="Optional JSONL of custom prompts")
    ap.add_argument("--reasoning-effort", default="high", choices=["off", "low", "high", "xhigh"])
    ap.add_argument("--temperature", type=float, default=0.0, help="Must be 0.0 for Muse Glimmer greedy serve")
    ap.add_argument("--max-tokens", type=int, default=2560, help="Max completion tokens per request")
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
