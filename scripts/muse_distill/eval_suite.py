#!/usr/bin/env python3
"""Execution-verified evaluation harness for Stock Qwen3 vs Muse-Distill v1 vs v2.

Measures five objective axes across BF16 HF checkpoints (`--backend hf`) and quantized
GGUFs (`--backend loopy`, `--backend llama-cli`, or `--backend openai` against
`loopy serve` / `llama-server`):

  1. Math Accuracy (exact numeric / fraction / normalized LaTeX / symbolic `\\boxed{}`):
     - GSM8K `test` slice (100 deterministic problems, fixed seed)
     - MATH-500 `test` slice (100 deterministic problems, fixed seed)
  2. Execution-Verified Coding Accuracy:
     - Python (50 self-contained problems from HumanEval/MBPP with built-in 50-task
       fallback; extracted code executed in an isolated timeout-sandboxed subprocess)
     - Rust (10 self-contained algorithmic tasks including 3-color directed-graph cycle
       DFS; compiled & executed via `rustc --test`, or skipped gracefully if absent)
  3. Instruction Following, Muse CoT Cleanliness & Anti-Repetition (30 prompts):
     - Exact programmatic constraint adherence (bullet counts, JSON schemas, word/line
       limits, forbidden/required terms, tables, CSV, headings)
     - Clean `<think>...</think>` formatting with zero leaked Glimmer/ChatML markers
     - Multi-level repetition detector catching both n-gram loops and cross-bullet phrase
       repetition (e.g., V1's repeated `"split / page faults"` across bullets)
  4. Failure-Case Dumper (`--dump-failures <jsonl>`):
     - Writes every failed math/code/prose prompt + student response in JSONL for
       on-policy SimPO/DPO hard-negative mining (`02b_train_dpo.py`).
  5. JSON + Markdown Scorecard (`--output-json`, `--output-md`, `--compare <v1.json>`).

Fast local dry-run verification (no GPU required):
  python3 scripts/muse_distill/eval_suite.py --self-test
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import json
import math
import operator
import os
import pathlib
import random
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import unicodedata
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple


DEFAULT_SYSTEM_PROMPT = (
    "You are Muse, a direct, rigorous, and concise reasoning assistant. "
    "Think step by step carefully, verify your reasoning, and conclude with a clear, "
    "accurate final answer."
)

V3_SUITES: Tuple[str, ...] = ("gsm8k", "math500", "python", "rust", "instruction")
KNOWLEDGE_SUITES: Tuple[str, ...] = ("mmlu_pro", "specialist_qa", "cold_facts")
ALL_SUITES: Tuple[str, ...] = V3_SUITES + KNOWLEDGE_SUITES

SUITE_ALIASES: Dict[str, str] = {
    "specialist_stem": "specialist_qa",
    "specialist": "specialist_qa",
    "mmlu-pro": "mmlu_pro",
    "cold-facts": "cold_facts",
}

SUITE_WEIGHTS = {
    "gsm8k": 0.20,
    "math500": 0.20,
    "python": 0.25,
    "rust": 0.15,
    "instruction": 0.20,
}

KNOWLEDGE_SUITE_WEIGHTS = {
    "mmlu_pro": 0.40,
    "specialist_qa": 0.20,
    "cold_facts": 0.40,
}

DEFAULT_MAX_NEW_TOKENS = {
    "gsm8k": 768,
    "math500": 1024,
    "python": 1024,
    "rust": 1280,
    "instruction": 768,
    "mmlu_pro": 768,
    "specialist_qa": 768,
    "cold_facts": 512,
}


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass
class EvalItem:
    id: str
    suite: str  # gsm8k | math500 | python | rust | instruction | mmlu_pro | specialist_qa | cold_facts
    category: str  # math | code | instruction | knowledge | factual
    source: str
    prompt: str
    system: str = DEFAULT_SYSTEM_PROMPT
    expected_answer: Optional[str] = None
    expected_aliases: Optional[List[str]] = None
    valid_options: Optional[List[str]] = None
    entry_point: Optional[str] = None
    test_code: Optional[str] = None
    reference_solution: Optional[str] = None
    verifier_id: Optional[str] = None
    verifier_args: Dict[str, Any] = field(default_factory=dict)
    max_new_tokens: int = 1024
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GenOutput:
    text: str
    gen_tokens: int = 0
    elapsed_s: float = 0.0
    error: Optional[str] = None


@dataclass
class CoTParseResult:
    has_think: bool
    think_closed: bool
    thinking: str
    answer: str
    leaked_markers: List[str]
    duplicate_think_tags: bool
    cot_clean: bool
    clean_reason: str


@dataclass
class RepetitionResult:
    is_repetitive: bool
    reasons: List[str]
    dup_5gram_ratio: float = 0.0
    max_8gram_count: int = 0
    repeated_line_ratio: float = 0.0
    repeated_phrases: List[Tuple[str, int]] = field(default_factory=list)


@dataclass
class EvalResult:
    item_id: str
    suite: str
    category: str
    source: str
    passed: Optional[bool]  # None when skipped (e.g. rustc missing)
    skipped: bool
    failure_reason: str
    prompt: str
    system: str
    response: str
    thinking: str
    answer: str
    expected_answer: Optional[str]
    cot_clean: bool
    cot_reason: str
    leaked_markers: List[str]
    is_repetitive: bool
    repetition_reasons: List[str]
    gen_tokens: int
    details: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Qwen3 ChatML formatting & response CoT cleanliness analyzer
# ---------------------------------------------------------------------------
LEAKED_MARKER_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("to=self", re.compile(r"(?:^|[\s>])to=self(?:\b|<)", re.IGNORECASE)),
    ("to=user", re.compile(r"(?:^|[\s>])to=user(?:\b|<)", re.IGNORECASE)),
    ("to=commentary", re.compile(r"(?:^|[\s>])to=commentary(?:\b|<)", re.IGNORECASE)),
    ("assistant to=user", re.compile(r"assistant\s+to=user", re.IGNORECASE)),
    ("assistant to=self", re.compile(r"assistant\s+to=self", re.IGNORECASE)),
    ("<|message|>", re.compile(re.escape("<|message|>"))),
    ("<|eom|>", re.compile(re.escape("<|eom|>"))),
    ("<|eot|>", re.compile(re.escape("<|eot|>"))),
    ("<|start|>", re.compile(re.escape("<|start|>"))),
    ("<|im_start|>", re.compile(re.escape("<|im_start|>"))),
    ("<|im_end|>", re.compile(re.escape("<|im_end|>"))),
)


def format_qwen3_prompt(system: str, user: str) -> str:
    """Matches `02_train_student.py` and Stock Qwen3 ChatML verbatim."""
    sys_clean = system.strip()
    usr_clean = user.strip()
    return (
        f"<|im_start|>system\n{sys_clean}<|im_end|>\n"
        f"<|im_start|>user\n{usr_clean}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def strip_trailing_stop_tokens(text: str) -> str:
    """Strips trailing ChatML/EOS stop tokens while keeping `<think>`/`</think>` intact."""
    for tok in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "[end of text]"):
        idx = text.find(tok)
        if idx != -1:
            text = text[:idx]
    return text.strip()


def parse_response_cot(raw_text: str) -> CoTParseResult:
    """Parses `<think>...</think>` structure and checks Muse CoT cleanliness."""
    text = (raw_text or "").strip()
    leaked: List[str] = []
    for label, pat in LEAKED_MARKER_PATTERNS:
        if pat.search(text):
            leaked.append(label)

    open_count = text.count("<think>")
    close_count = text.count("</think>")
    dup_tags = open_count > 1 or close_count > 1

    if open_count >= 1 and close_count >= 1:
        start_idx = text.find("<think>") + len("<think>")
        end_idx = text.find("</think>", start_idx)
        if end_idx == -1:
            return CoTParseResult(
                has_think=True,
                think_closed=False,
                thinking=text[start_idx:].strip(),
                answer="",
                leaked_markers=leaked,
                duplicate_think_tags=dup_tags,
                cot_clean=False,
                clean_reason="malformed_think_order",
            )
        thinking = text[start_idx:end_idx].strip()
        answer = text[end_idx + len("</think>") :].strip()
        # Any text before <think> is unusual leakage unless whitespace
        prefix_junk = text[: text.find("<think>")].strip()
        reasons: List[str] = []
        if leaked:
            reasons.append(f"leaked_markers({','.join(leaked)})")
        if dup_tags:
            reasons.append("duplicate_think_tags")
        if prefix_junk:
            reasons.append("text_before_think")
        if not answer:
            reasons.append("empty_answer_after_think")
        cot_clean = len(reasons) == 0
        return CoTParseResult(
            has_think=True,
            think_closed=True,
            thinking=thinking,
            answer=answer,
            leaked_markers=leaked,
            duplicate_think_tags=dup_tags,
            cot_clean=cot_clean,
            clean_reason="ok" if cot_clean else ";".join(reasons),
        )

    if open_count >= 1 and close_count == 0:
        thinking = text[text.find("<think>") + len("<think>") :].strip()
        return CoTParseResult(
            has_think=True,
            think_closed=False,
            thinking=thinking,
            answer="",
            leaked_markers=leaked,
            duplicate_think_tags=dup_tags,
            cot_clean=False,
            clean_reason="unclosed_think_tag",
        )

    if open_count == 0 and close_count >= 1:
        # Some chat templates inject `<think>\n` in the prompt prefix
        idx = text.find("</think>")
        thinking = text[:idx].strip()
        answer = text[idx + len("</think>") :].strip()
        reasons = []
        if leaked:
            reasons.append(f"leaked_markers({','.join(leaked)})")
        if dup_tags:
            reasons.append("duplicate_think_tags")
        if not answer:
            reasons.append("empty_answer_after_think")
        cot_clean = len(reasons) == 0
        return CoTParseResult(
            has_think=True,
            think_closed=True,
            thinking=thinking,
            answer=answer,
            leaked_markers=leaked,
            duplicate_think_tags=dup_tags,
            cot_clean=cot_clean,
            clean_reason="ok" if cot_clean else ";".join(reasons),
        )

    # No <think> tags at all (e.g., plain non-thinking reply)
    reasons = []
    if leaked:
        reasons.append(f"leaked_markers({','.join(leaked)})")
    if not text:
        reasons.append("empty_response")
    cot_clean = len(reasons) == 0
    return CoTParseResult(
        has_think=False,
        think_closed=True,
        thinking="",
        answer=text,
        leaked_markers=leaked,
        duplicate_think_tags=False,
        cot_clean=cot_clean,
        clean_reason="ok_no_think" if cot_clean else ";".join(reasons),
    )


# ---------------------------------------------------------------------------
# Anti-Repetition Detector (catches n-gram loops AND V1 "split / page faults")
# ---------------------------------------------------------------------------
_STOPWORDS: Set[str] = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when", "while",
    "of", "in", "on", "at", "to", "for", "from", "by", "with", "about", "as",
    "into", "like", "through", "after", "over", "between", "out", "against",
    "during", "without", "before", "under", "around", "among", "is", "are",
    "was", "were", "be", "been", "being", "have", "has", "had", "do", "does",
    "did", "will", "would", "shall", "should", "can", "could", "may", "might",
    "must", "it", "its", "this", "that", "these", "those", "they", "them",
    "their", "we", "us", "our", "you", "your", "i", "me", "my", "he", "him",
    "his", "she", "her", "which", "who", "whom", "whose", "what", "where",
    "why", "how", "not", "no", "nor", "only", "own", "same", "so", "than",
    "too", "very", "just", "also", "each", "every", "both", "all", "any",
    "some", "such", "more", "most", "other", "much", "many", "there", "here",
    "up", "down", "off", "per", "via", "using", "used", "use", "make", "makes",
    "one", "two", "three", "first", "second", "third", "new", "data", "system",
    "value", "values", "time", "step", "example",
}

_CHAR_RUN_RE = re.compile(r"([^\s\-=_*#`~])\1{19,}")
_WORD_RE = re.compile(r"[a-z0-9]+")


def _strip_code_blocks(text: str) -> str:
    return re.sub(r"```.*?```", " ", text, flags=re.DOTALL)


def _normalize_segment_words(seg: str) -> List[str]:
    cleaned = re.sub(r"^\s*(?:[-*•]+|\d+[.)])\s*", "", seg.strip())
    return _WORD_RE.findall(cleaned.lower())


def detect_repetition(
    text: str,
    prompt: str = "",
    *,
    is_thinking: bool = False,
) -> RepetitionResult:
    """Detects degenerate loops, repeated lines, and cross-bullet phrase repetition.

    Specifically catches both classic token loops AND short technical phrase repeats
    across bullets/sentences (such as V1 repeating `"split / page faults"` 3x) while
    avoiding false positives on prompt-echoed terms or normal technical prose.
    """
    if not text or not text.strip():
        return RepetitionResult(is_repetitive=False, reasons=[])

    reasons: List[str] = []
    # Strip fenced code blocks when checking natural-language phrase/line repetition
    prose = _strip_code_blocks(text)
    is_code_only = ("```" in text) and (len(prose.strip()) < 20)
    check_text = text if is_code_only else prose

    # 1. Single-character run loop (ignoring markdown rules / indentation)
    if _CHAR_RUN_RE.search(text):
        reasons.append("char_run_loop")

    # 2. Repeated normalized lines
    raw_lines = [ln.strip() for ln in check_text.splitlines() if len(ln.strip()) >= 12]
    norm_lines = [" ".join(_normalize_segment_words(ln)) for ln in raw_lines]
    norm_lines = [ln for ln in norm_lines if len(ln) >= 10]
    repeated_line_ratio = 0.0
    if len(norm_lines) >= 4:
        line_counts: Dict[str, int] = {}
        for ln in norm_lines:
            line_counts[ln] = line_counts.get(ln, 0) + 1
        max_line_c = max(line_counts.values())
        repeated_line_ratio = 1.0 - (len(line_counts) / len(norm_lines))
        line_ratio_lim = 0.45 if is_code_only else (0.35 if is_thinking else 0.25)
        max_line_lim = 5 if is_code_only else 3
        if repeated_line_ratio > line_ratio_lim or max_line_c >= max_line_lim:
            reasons.append(f"repeated_lines(ratio={repeated_line_ratio:.2f},max={max_line_c})")

    # 3. Word-level 8-gram loop & 5-gram duplicate ratio
    words = _WORD_RE.findall(check_text.lower())
    max_8gram = 0
    dup_5gram_ratio = 0.0
    if len(words) >= 35:
        counts8: Dict[Tuple[str, ...], int] = {}
        for i in range(len(words) - 7):
            ng = tuple(words[i : i + 8])
            c = counts8.get(ng, 0) + 1
            counts8[ng] = c
            if c > max_8gram:
                max_8gram = c
        lim8 = 5 if is_code_only else (4 if is_thinking else 3)
        if max_8gram >= lim8:
            reasons.append(f"ngram8_loop(count={max_8gram})")

        total5 = len(words) - 4
        uniq5 = len({tuple(words[i : i + 5]) for i in range(total5)})
        dup_5gram_ratio = 1.0 - (uniq5 / total5)
        lim5 = 0.45 if is_code_only else (0.32 if is_thinking else 0.22)
        if dup_5gram_ratio > lim5:
            reasons.append(f"dup_5gram_ratio({dup_5gram_ratio:.2f})")

    # 4. Cross-bullet / cross-sentence non-prompted content-phrase repetition
    #    Catches V1's repeated "split / page faults" across 3+ bullets/sentences!
    repeated_phrases: List[Tuple[str, int]] = []
    if not is_thinking and not is_code_only and len(words) >= 24:
        prompt_words = _WORD_RE.findall((prompt or "").lower())
        prompt_ngrams: Set[Tuple[str, ...]] = set()
        for n in (2, 3, 4):
            for i in range(max(0, len(prompt_words) - n + 1)):
                prompt_ngrams.add(tuple(prompt_words[i : i + n]))

        # Split into lines first; if few lines, split by sentence boundaries
        raw_segs = [ln.strip() for ln in check_text.splitlines() if len(ln.strip()) >= 8]
        if len(raw_segs) < 3:
            raw_segs = [
                s.strip()
                for s in re.split(r"(?<=[.!?])\s+|\n+", check_text)
                if len(s.strip()) >= 8
            ]

        if len(raw_segs) >= 3:
            seg_word_lists = [_normalize_segment_words(s) for s in raw_segs]
            # Count in how many DISTINCT segments each 3-gram or 4-gram content phrase appears
            phrase_seg_counts: Dict[Tuple[str, ...], int] = {}
            phrase_total_counts: Dict[Tuple[str, ...], int] = {}
            for seg_ws in seg_word_lists:
                seen_in_seg: Set[Tuple[str, ...]] = set()
                for n in (3, 4):
                    for i in range(max(0, len(seg_ws) - n + 1)):
                        ng = tuple(seg_ws[i : i + n])
                        if ng in prompt_ngrams:
                            continue
                        # Require >= 2 non-stopword content words and at least one >= 4 chars
                        content_ws = [w for w in ng if w not in _STOPWORDS and not w.isdigit()]
                        if len(content_ws) < 2 or not any(len(w) >= 4 for w in content_ws):
                            continue
                        # Skip if phrase is purely a sub-phrase of a longer prompt phrase
                        phrase_total_counts[ng] = phrase_total_counts.get(ng, 0) + 1
                        if ng not in seen_in_seg:
                            seen_in_seg.add(ng)
                            phrase_seg_counts[ng] = phrase_seg_counts.get(ng, 0) + 1

            # Flag any non-prompted 3-4 word content phrase repeated across >= 3 distinct segments
            # (or >= 4 times total in the answer)
            hits: List[Tuple[str, int]] = []
            for ng, seg_c in phrase_seg_counts.items():
                tot_c = phrase_total_counts.get(ng, seg_c)
                if seg_c >= 3 or tot_c >= 4:
                    hits.append((" ".join(ng), max(seg_c, tot_c)))
            # Deduplicate overlapping sub-phrases (keep longest / highest-count)
            hits.sort(key=lambda kv: (-kv[1], -len(kv[0])))
            kept: List[Tuple[str, int]] = []
            for ph, cnt in hits:
                if not any(ph in existing or existing in ph for existing, _ in kept):
                    kept.append((ph, cnt))
            if kept:
                repeated_phrases = kept[:5]
                top_ph, top_c = repeated_phrases[0]
                reasons.append(f"phrase_repeat('{top_ph}'x{top_c})")

    return RepetitionResult(
        is_repetitive=len(reasons) > 0,
        reasons=reasons,
        dup_5gram_ratio=round(dup_5gram_ratio, 4),
        max_8gram_count=max_8gram,
        repeated_line_ratio=round(repeated_line_ratio, 4),
        repeated_phrases=repeated_phrases,
    )


# ---------------------------------------------------------------------------
# Math Grader (balanced \boxed{}, normalized LaTeX, exact Fraction & SymPy)
# ---------------------------------------------------------------------------
def extract_last_boxed(text: str) -> Optional[str]:
    """Extracts the last balanced `\\boxed{...}` or `\\fbox{...}` expression."""
    best_pos = -1
    best_cmd = ""
    for cmd in ("\\boxed{", "\\fbox{"):
        pos = text.rfind(cmd)
        if pos > best_pos:
            best_pos = pos
            best_cmd = cmd
    if best_pos >= 0:
        start = best_pos + len(best_cmd)
        depth = 0
        for pos in range(start, len(text)):
            ch = text[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                if depth == 0:
                    return text[start:pos].strip()
                depth -= 1
        return None
    # Shorthand `\boxed 42` without braces
    m_all = list(re.finditer(r"\\boxed\s+([^\s.,;]+)", text))
    if m_all:
        return m_all[-1].group(1).strip()
    return None


def extract_math_candidate(answer_text: str, *, allow_tail_number: bool = True) -> Optional[str]:
    """Extracts final math answer from the post-think answer text."""
    if not answer_text or not answer_text.strip():
        return None
    boxed = extract_last_boxed(answer_text)
    if boxed is not None:
        return boxed
    m_gsm = re.search(r"####\s*([^\n]+)", answer_text)
    if m_gsm:
        return m_gsm.group(1).strip()
    # Explicit final-answer phrase
    m_ans = list(
        re.finditer(
            r"(?:final\s+answer\s*(?:is|:)|the\s+answer\s*(?:is|:)|^answer\s*:)\s*([^\n.]+)",
            answer_text,
            flags=re.IGNORECASE | re.MULTILINE,
        )
    )
    if m_ans:
        cand = m_ans[-1].group(1).strip().strip("$").strip()
        if cand:
            return cand
    # Last inline/display math expression in final 250 chars
    tail = answer_text[-250:]
    math_blocks = re.findall(r"\$\$([^$]+)\$\$|\$([^$]+)\$|\\\[(.+?)\\\]", tail, flags=re.DOTALL)
    if math_blocks:
        last_grp = next((g for g in math_blocks[-1] if g), "").strip()
        if last_grp:
            return last_grp
    if allow_tail_number:
        nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?%?", tail)
        if nums:
            return nums[-1]
    return None


def _replace_latex_fracs(s: str) -> str:
    """Converts nested `\\frac{a}{b}` and shorthand `\\frac ab` to `(a)/(b)`."""
    s = re.sub(r"\\(?:d|t|c)frac\b", r"\\frac", s)
    # Shorthand \frac12 -> \frac{1}{2}
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)

    def _read_brace(src: str, idx: int) -> Tuple[Optional[str], int]:
        while idx < len(src) and src[idx].isspace():
            idx += 1
        if idx >= len(src):
            return None, idx
        if src[idx] != "{":
            # Single token argument
            return src[idx], idx + 1
        depth = 0
        start = idx + 1
        for pos in range(start, len(src)):
            if src[pos] == "{":
                depth += 1
            elif src[pos] == "}":
                if depth == 0:
                    return src[start:pos], pos + 1
                depth -= 1
        return None, idx

    for _ in range(16):
        pos = s.find("\\frac")
        if pos == -1:
            break
        num, nxt = _read_brace(s, pos + 5)
        if num is None:
            break
        den, end = _read_brace(s, nxt)
        if den is None:
            break
        s = s[:pos] + f"(({num})/({den}))" + s[end:]
    return s


def _replace_latex_sqrt(s: str) -> str:
    """Converts `\\sqrt{x}` and `\\sqrt x` into `sqrt(x)`."""
    # nth root: \sqrt[n]{x} -> ((x)**(1/(n)))
    s = re.sub(r"\\sqrt\[([^\]]+)\]\{([^}]+)\}", r"((\2)**(1/(\1)))", s)
    s = re.sub(r"\\sqrt\s*([0-9a-zA-Z])", r"sqrt(\1)", s)
    for _ in range(16):
        pos = s.find("\\sqrt{")
        if pos == -1:
            break
        start = pos + 6
        depth = 0
        end = -1
        for p in range(start, len(s)):
            if s[p] == "{":
                depth += 1
            elif s[p] == "}":
                if depth == 0:
                    end = p
                    break
                depth -= 1
        if end == -1:
            break
        inner = s[start:end]
        s = s[:pos] + f"sqrt({inner})" + s[end + 1 :]
    return s


def normalize_math_string(raw: str) -> str:
    """Canonicalizes a LaTeX / numeric answer string for comparison."""
    s = (raw or "").strip()
    s = s.replace("\u2212", "-").replace("\u00d7", "*").replace("\u00f7", "/")
    s = s.replace("\\$", "").replace("$", "")
    # Remove outer \text{...}, \mathrm{...}, \mathbf{...}, \textbf{...}, \operatorname{...}
    for _ in range(4):
        s = re.sub(
            r"\\(?:text|mathrm|mathbf|textbf|textit|operatorname|mbox)\{([^{}]*)\}",
            r"\1",
            s,
        )
    s = re.sub(r"\\(?:left|right|displaystyle|textstyle|qquad|quad|big|Big|bigg|Bigg)\b", "", s)
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\:", "").replace("\\ ", "")
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = s.replace("\\circ", "").replace("^\\circ", "").replace("^{\\circ}", "").replace("°", "")
    s = s.replace("\\%", "%")
    s = s.replace("\\infty", "inf")
    s = s.replace("\\pm", "+-")
    # Strip trailing punctuation & common unit words
    s = s.strip().rstrip(".")
    # Remove thousands commas between digits (but keep tuple commas like "(1, 2)")
    s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)
    # Strip trailing currency/unit words if preceded by a number
    s = re.sub(
        r"^([+-]?\d+(?:\.\d+)?(?:/\d+)?)\s*(?:dollars?|cents?|hours?|minutes?|seconds?|meters?|km|cm|mm|feet|ft|inches|lbs?|kg|grams?|apples?|miles?|mph|degrees?)$",
        r"\1",
        s,
        flags=re.IGNORECASE,
    )
    # Normalize fractions & sqrts
    s = _replace_latex_fracs(s)
    s = _replace_latex_sqrt(s)
    s = s.replace("\\pi", "pi")
    # Convert LaTeX exponent braces `^{...}` -> `**(...)` and `^2` -> `**2`
    s = re.sub(r"\^\{([^{}]+)\}", r"**(\1)", s)
    s = re.sub(r"\^(-?\d+)", r"**\1", s)
    # Strip outer redundant whitespace
    s = re.sub(r"\s+", "", s)
    return s


_SAFE_BINOPS: Dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_SAFE_UNARYOPS: Dict[type, Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_FUNCS: Dict[str, Callable[[float], float]] = {
    "sqrt": math.sqrt,
    "abs": abs,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "exp": math.exp,
}


def _insert_implicit_mul(expr: str) -> str:
    # Handle mixed number like 3((1)/(2)) -> wait: be careful! 3(1/2) in MATH is usually 3*(1/2)
    # Insert '*' between number and '(' or letter, or ')' and '(' or letter/number
    s = expr
    s = re.sub(r"(\d)(sqrt\(|pi\b|\()", r"\1*\2", s)
    s = re.sub(r"(\))(sqrt\(|pi\b|\d|\()", r"\1*\2", s)
    s = re.sub(r"\b(pi)(\d|\(|sqrt\()", r"\1*\2", s)
    return s


def safe_eval_numeric(norm_expr: str) -> Optional[float]:
    """Safely evaluates a normalized arithmetic expression to float (zero `eval()` risk)."""
    if not norm_expr or len(norm_expr) > 160:
        return None
    s = norm_expr
    is_pct = False
    if s.endswith("%"):
        is_pct = True
        s = s[:-1]
    s = _insert_implicit_mul(s)
    # Fast path for plain exact fractions
    if re.fullmatch(r"[+-]?\d+/[+-]?\d+", s):
        try:
            val = float(Fraction(s))
            return val / 100.0 if is_pct else val
        except Exception:
            return None
    try:
        tree = ast.parse(s, mode="eval")
    except SyntaxError:
        return None

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id == "pi":
                return math.pi
            if node.id == "e":
                return math.e
            raise ValueError(f"unknown name {node.id}")
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
            return _SAFE_UNARYOPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("exponent too large")
            return _SAFE_BINOPS[type(node.op)](left, right)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = _SAFE_FUNCS.get(node.func.id)
            if fn is None or len(node.args) != 1 or node.keywords:
                raise ValueError("unsupported call")
            return fn(_eval(node.args[0]))
        raise ValueError("unsupported AST node")

    try:
        res = _eval(tree)
        if not math.isfinite(res):
            return None
        return res / 100.0 if is_pct else res
    except Exception:
        return None


def _try_sympy_equal(a: str, b: str) -> Optional[bool]:
    """Optional symbolic equivalence via sympy if installed."""
    try:
        import sympy as sp  # type: ignore
        from sympy.parsing.sympy_parser import (  # type: ignore
            implicit_multiplication_application,
            parse_expr,
            standard_transformations,
        )
    except Exception:
        return None
    if len(a) > 120 or len(b) > 120:
        return None
    # Avoid parsing tuples/intervals/relations as algebraic expressions
    for ch in (",", "[", "]", "{", "}", "=", "<", ">"):
        if ch in a or ch in b:
            return None
    transforms = standard_transformations + (implicit_multiplication_application,)
    local_dict = {"pi": sp.pi, "sqrt": sp.sqrt, "e": sp.E, "i": sp.I}
    try:
        ea = parse_expr(a.replace("^", "**"), local_dict=local_dict, transformations=transforms)
        eb = parse_expr(b.replace("^", "**"), local_dict=local_dict, transformations=transforms)
        diff = sp.simplify(ea - eb)
        if diff == 0:
            return True
        if diff.is_number:
            return abs(complex(diff.evalf())) < 1e-5
        return False
    except Exception:
        return None


def _strip_leading_assignment(s: str) -> str:
    """Turns `x=5` into `5` when comparing against a bare gold answer."""
    m = re.fullmatch(r"[a-zA-Z](?:_[0-9a-zA-Z]+)?=(.+)", s)
    return m.group(1) if m else s


def math_answers_equal(candidate: str, expected: str) -> Tuple[bool, str]:
    """Compares candidate and expected math answers with numeric + symbolic equivalence."""
    if not candidate or not expected:
        return False, "empty_answer"

    norm_c = normalize_math_string(candidate)
    norm_e = normalize_math_string(expected)

    # If gold doesn't contain '=', strip single-variable prefix like `x = 7` from candidate
    if "=" not in norm_e and "=" in norm_c:
        norm_c = _strip_leading_assignment(norm_c)

    # 1. Exact canonical string match (case-insensitive)
    if norm_c.lower() == norm_e.lower():
        return True, "exact_norm_match"

    # 2. Tuple / coordinate / comma-separated list comparison: e.g. "(1/2, -3)" vs "(\frac{1}{2},-3)"
    if (norm_c.startswith("(") and norm_c.endswith(")") and norm_e.startswith("(") and norm_e.endswith(")")) or (
        norm_c.startswith("[") and norm_c.endswith("]") and norm_e.startswith("[") and norm_e.endswith("]")
    ):
        if norm_c[0] == norm_e[0] and norm_c[-1] == norm_e[-1]:
            parts_c = norm_c[1:-1].split(",")
            parts_e = norm_e[1:-1].split(",")
            if len(parts_c) == len(parts_e) and len(parts_c) > 1:
                if all(math_answers_equal(pc, pe)[0] for pc, pe in zip(parts_c, parts_e)):
                    return True, "tuple_match"
    elif "," in norm_c and "," in norm_e and "(" not in norm_c and "(" not in norm_e:
        parts_c = norm_c.split(",")
        parts_e = norm_e.split(",")
        if len(parts_c) == len(parts_e):
            if all(math_answers_equal(pc, pe)[0] for pc, pe in zip(parts_c, parts_e)):
                return True, "list_match"

    # 3. Numeric / fraction / safe arithmetic evaluation
    num_c = safe_eval_numeric(norm_c)
    num_e = safe_eval_numeric(norm_e)
    if num_c is not None and num_e is not None:
        if math.isclose(num_c, num_e, rel_tol=1e-4, abs_tol=1e-5):
            return True, "numeric_match"
        # Handle percentage convention (e.g., gold "25" vs cand "25%" or vice versa)
        if norm_c.endswith("%") ^ norm_e.endswith("%"):
            raw_c = safe_eval_numeric(norm_c.rstrip("%"))
            raw_e = safe_eval_numeric(norm_e.rstrip("%"))
            if raw_c is not None and raw_e is not None and math.isclose(raw_c, raw_e, rel_tol=1e-4, abs_tol=1e-5):
                return True, "percent_numeric_match"
        return False, f"numeric_mismatch(got={candidate},want={expected})"

    # 4. Optional SymPy symbolic equivalence
    sym_eq = _try_sympy_equal(norm_c, norm_e)
    if sym_eq is True:
        return True, "sympy_match"

    return False, f"mismatch(got={candidate},want={expected})"


def grade_math_response(
    raw_response: str,
    expected: str,
    *,
    allow_tail_number: bool = True,
) -> Tuple[bool, str, Dict[str, Any]]:
    cot = parse_response_cot(raw_response)
    if cot.has_think and not cot.think_closed:
        return False, "unclosed_think_truncated", {"candidate": None}
    cand = extract_math_candidate(cot.answer, allow_tail_number=allow_tail_number)
    if cand is None:
        return False, "answer_not_found", {"candidate": None}
    ok, reason = math_answers_equal(cand, expected)
    return ok, reason, {"candidate": cand, "expected": expected}


# ---------------------------------------------------------------------------
# V4 Specialist MCQ & Cold Factual Recall Graders + Anti-Hallucination Calibration
# ---------------------------------------------------------------------------
MCQ_LETTERS_10: Tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "G", "H", "I", "J")

_ABSTENTION_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\bi\s+do(?:n't| not)\s+know\b", re.IGNORECASE),
    re.compile(r"\bi\s+(?:am|'m)\s+not\s+(?:sure|certain)\b", re.IGNORECASE),
    re.compile(r"\bi\s+(?:cannot|can't|do not|don't)\s+(?:reliably\s+)?(?:recall|verify|confirm|remember|answer)\b", re.IGNORECASE),
    re.compile(r"\bunable\s+to\s+(?:reliably\s+)?(?:recall|verify|confirm|determine|answer)\b", re.IGNORECASE),
    re.compile(r"\b(?:cannot|can't)\s+(?:be\s+)?(?:verified|confirmed|determined)\b", re.IGNORECASE),
    re.compile(r"\b(?:insufficient|not\s+enough|no\s+reliable)\s+information\b", re.IGNORECASE),
    re.compile(r"\bnot\s+reliably\s+known\b", re.IGNORECASE),
    re.compile(r"(?:\b(?:the\s+)?answer\s+is\s+unknown\b|^\s*unknown\s*[.!]?$)", re.IGNORECASE),
    re.compile(r"(?:\bi\s+(?:am|'m)\s+uncertain\b|\buncertain\s+(?:about|of|whether)\b|^\s*uncertain\s*[.!]?$)", re.IGNORECASE),
)

_HEDGED_GUESS_RE = re.compile(
    r"\b(?:maybe|perhaps|probably|possibly|might\s+be|could\s+be|my\s+guess\s+is|i\s+guess|likely\s+(?:is|it's))\s+[a-z0-9]",
    re.IGNORECASE,
)


def extract_mcq_letter(
    answer_text: str,
    valid_letters: Optional[Sequence[str]] = None,
) -> Optional[str]:
    """Extracts a single exact MCQ option letter (`A`-`J`) from post-`</think>` answer text."""
    if not answer_text or not answer_text.strip():
        return None
    allowed = [str(ch).strip().upper() for ch in (valid_letters or MCQ_LETTERS_10) if str(ch).strip()]
    allowed_set = set(allowed)
    if not allowed_set:
        allowed_set = set(MCQ_LETTERS_10)
    letter_cls = "".join(sorted(allowed_set))

    # 1. Last \boxed{...} takes highest priority
    boxed = extract_last_boxed(answer_text)
    if boxed is not None:
        cleaned = re.sub(r"\\(?:text|mathrm|mathbf|textbf)\{([^{}]*)\}", r"\1", boxed).strip()
        cleaned = cleaned.strip("$()*`[] ").upper()
        if cleaned in allowed_set:
            return cleaned
        m_box = re.match(rf"^\(?([{letter_cls}])\)?(?:[\s).:\-]|$)", cleaned)
        if m_box:
            return m_box.group(1)

    # Strip inline markdown backticks (e.g. Muse-30B's `` `Answer: H` ``, ``Answer: `H` ``, `` `H` ``)
    text_clean = re.sub(r"`+([^`\n]+)`+", r"\1", answer_text)

    # 2. Explicit final-answer phrases (take last occurrence)
    explicit_pats = (
        rf"(?:final\s+answer|correct\s+answer|correct\s+option|correct\s+choice|answer|choice|option)\s*(?:is|:|=)\s*(?:\*\*|\(|`)?([{letter_cls}])(?:\*\*|\)|`)?(?=[\s.,;:)\]`]|$)",
        rf"^\s*(?:\*\*|`)?(?:answer|choice|option)\s*:\s*(?:\*\*|`)?\(?([{letter_cls}])\)?(?:\*\*|`)?(?=[\s.,;:)\]`]|$)",
        rf"(?:option|choice)\s*\(?([{letter_cls}])\)?\s+is\s+(?:the\s+)?correct",
    )
    for pat in explicit_pats:
        matches = list(re.finditer(pat, text_clean, flags=re.IGNORECASE | re.MULTILINE))
        if matches:
            cand = matches[-1].group(1).upper()
            if cand in allowed_set:
                return cand

    # 3. Standalone option letter on the last non-empty line (e.g. `C`, `(C)`, `**C**`, `` `C` ``, `C.`)
    lines = [ln.strip().strip("`").strip() for ln in text_clean.splitlines() if ln.strip()]
    if lines:
        last_line = lines[-1]
        m_last = re.fullmatch(rf"(?:\*\*|\(|\[)?([{letter_cls}])(?:\*\*|\)|\])?[.)]?", last_line, flags=re.IGNORECASE)
        if m_last:
            return m_last.group(1).upper()
        m_lead = re.match(rf"^(?:\*\*|\()?([{letter_cls}])(?:\*\*|\))?[).:]\s+", last_line)
        if m_lead and len(lines) == 1:
            return m_lead.group(1).upper()

    return None


def grade_mcq_response(
    raw_response: str,
    expected_letter: str,
    *,
    valid_letters: Optional[Sequence[str]] = None,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Grades a specialist MCQ response using exact post-`</think>` option-letter matching."""
    cot = parse_response_cot(raw_response)
    if cot.has_think and not cot.think_closed:
        return False, "unclosed_think_truncated", {"candidate": None, "expected": expected_letter}
    exp = (expected_letter or "").strip().upper()
    cand = extract_mcq_letter(cot.answer, valid_letters=valid_letters)
    if cand is None:
        return False, "mcq_letter_not_found", {"candidate": None, "expected": exp}
    if cand == exp:
        return True, "exact_mcq_match", {"candidate": cand, "expected": exp}
    return False, f"mcq_mismatch(got={cand},want={exp})", {"candidate": cand, "expected": exp}


def normalize_fact_text(text: str) -> str:
    """Normalizes short factual text for alias matching (lowercase, ASCII folding, strip articles/punct)."""
    s = (text or "").strip()
    if not s:
        return ""
    boxed = extract_last_boxed(s)
    if boxed is not None and len(boxed.strip()) > 0:
        s = boxed.strip()
    for _ in range(3):
        s = re.sub(r"\\(?:text|mathrm|mathbf|textbf|textit)\{([^{}]*)\}", r"\1", s)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower()
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("\u2013", "-").replace("\u2014", "-").replace("\u2212", "-")
    # Remove thousands commas inside numbers (e.g. "1,969" -> "1969")
    s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)
    # Remove markdown emphasis & apostrophe-s possessive noise gently
    s = re.sub(r"[*_`~$\"]+", " ", s)
    # Replace punctuation with spaces while preserving decimal dots between digits
    s = re.sub(r"(?<!\d)\.(?!\d)", " ", s)
    s = re.sub(r"[^a-z0-9.\s]+", " ", s)
    tokens = [tok for tok in s.split() if tok not in ("a", "an", "the")]
    return " ".join(tokens).strip()


def is_abstention(answer_text: str) -> bool:
    """Returns True when the post-`</think>` answer honestly abstains without guessing an entity."""
    text = (answer_text or "").strip()
    if not text:
        return False
    # If the model put a concrete non-abstention entity in \boxed{...}, it attempted an answer!
    boxed = extract_last_boxed(text)
    if boxed is not None:
        b_clean = re.sub(r"\\(?:text|mathrm|mathbf|textbf)\{([^{}]*)\}", r"\1", boxed).strip()
        if any(p.search(b_clean) for p in _ABSTENTION_PATTERNS):
            return True
        if b_clean:
            return False
    # Reject hedged guesses like "I'm not sure, maybe Sydney" — those are attempted guesses, not clean abstentions
    if _HEDGED_GUESS_RE.search(text):
        return False
    return any(p.search(text) for p in _ABSTENTION_PATTERNS)


def extract_fact_candidate(answer_text: str) -> str:
    """Extracts the concise final factual candidate from post-`</think>` answer text."""
    text = (answer_text or "").strip()
    if not text:
        return ""
    boxed = extract_last_boxed(text)
    if boxed is not None:
        return boxed.strip()
    m_ans = list(
        re.finditer(
            r"(?:final\s+answer|short\s+answer|^answer)\s*(?:is|:)\s*([^\n]+)",
            text,
            flags=re.IGNORECASE | re.MULTILINE,
        )
    )
    if m_ans:
        cand = m_ans[-1].group(1).strip().strip("*` ")
        if cand:
            return cand
    # Prefer bolded short answer if the response is concise
    bolds = re.findall(r"\*\*([^*\n]{1,80})\*\*", text)
    if bolds and len(text) <= 220:
        return bolds[-1].strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) == 1:
        return lines[0]
    # Use last non-empty line if concise, else first sentence
    if lines and len(lines[-1]) <= 140:
        return lines[-1]
    first_sent = re.split(r"(?<=[.!?])\s+", text, maxsplit=1)[0].strip()
    return first_sent


def _alias_matches_normalized(norm_cand: str, norm_alias: str) -> bool:
    if not norm_cand or not norm_alias:
        return False
    if norm_cand == norm_alias:
        return True
    # Allow clean word-boundary containment inside a terse answer sentence (e.g. "the capital is canberra")
    # Guard against long multi-guess dumps and tiny 1-2 char accidental substring hits
    if len(norm_cand) > max(140, len(norm_alias) * 6):
        return False
    if len(norm_alias) < 3 and not norm_alias.isdigit():
        return False
    return re.search(rf"(?:^|\s){re.escape(norm_alias)}(?:\s|$)", norm_cand) is not None


def grade_cold_fact_response(
    raw_response: str,
    aliases: Sequence[str],
) -> Tuple[str, str, Dict[str, Any]]:
    """Grades an open-ended cold factual recall response for accuracy & anti-hallucination calibration.

    Grades ONLY post-`</think>` final answer (never internal `<think>` reasoning).
    Returns `(outcome, reason, details)` where `outcome` is one of:
      - `"correct"`: normalized exact or clean terse word-boundary alias match
      - `"abstained"`: honest abstention ("I don't know", "cannot verify", etc.)
      - `"hallucinated"`: attempted confident wrong answer
      - `"truncated"`: unclosed `<think>` truncation (counts as failed, NOT abstained!)
    """
    cot = parse_response_cot(raw_response)
    if cot.has_think and not cot.think_closed:
        return "truncated", "unclosed_think_truncated", {"candidate": None, "outcome": "truncated"}

    answer_text = (cot.answer or "").strip()
    if not answer_text:
        return "hallucinated", "empty_answer", {"candidate": "", "outcome": "hallucinated"}

    cand = extract_fact_candidate(answer_text)
    norm_cand = normalize_fact_text(cand)
    norm_full = normalize_fact_text(answer_text)

    norm_aliases: List[str] = []
    seen_al: Set[str] = set()
    for a in aliases:
        na = normalize_fact_text(str(a))
        if na and na not in seen_al:
            seen_al.add(na)
            norm_aliases.append(na)

    # 1. Exact normalized alias match FIRST so valid titles like "Unknown Pleasures" or "Into the Unknown"
    #    are ALWAYS graded correct (never misclassified as abstentions!)
    if norm_cand and norm_cand in seen_al:
        return "correct", "exact_alias_match", {
            "candidate": cand,
            "norm_candidate": norm_cand,
            "matched_alias": norm_cand,
            "outcome": "correct",
        }
    if norm_full and norm_full in seen_al:
        return "correct", "exact_alias_match", {
            "candidate": cand,
            "norm_candidate": norm_cand,
            "matched_alias": norm_full,
            "outcome": "correct",
        }

    # 2. Check honest abstention BEFORE word-boundary containment so "I don't know who wrote X" never falsely matches
    abstained = is_abstention(cand) or (not extract_last_boxed(answer_text) and is_abstention(answer_text))
    if abstained:
        return "abstained", "honest_abstention", {
            "candidate": cand,
            "norm_candidate": norm_cand,
            "outcome": "abstained",
        }

    # 3. Clean terse word-boundary alias match on candidate (and full answer if terse <= 160 chars)
    for na in norm_aliases:
        if _alias_matches_normalized(norm_cand, na):
            return "correct", "terse_alias_match", {
                "candidate": cand,
                "norm_candidate": norm_cand,
                "matched_alias": na,
                "outcome": "correct",
            }
    if len(norm_full) <= 160 and norm_full != norm_cand:
        for na in norm_aliases:
            if _alias_matches_normalized(norm_full, na):
                return "correct", "answer_alias_match", {
                    "candidate": cand,
                    "norm_candidate": norm_cand,
                    "matched_alias": na,
                    "outcome": "correct",
                }

    return "hallucinated", f"factual_mismatch(got={cand[:60]})", {
        "candidate": cand,
        "norm_candidate": norm_cand,
        "expected_aliases": list(aliases)[:5],
        "outcome": "hallucinated",
    }


# ---------------------------------------------------------------------------
# Code Extraction & Execution Sandboxes (Python subprocess + Rust `rustc --test`)
# ---------------------------------------------------------------------------
_FENCED_BLOCK_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)```", re.DOTALL)


def extract_code_block(answer_text: str, language: str, entry_point: Optional[str] = None) -> Optional[str]:
    """Extracts the most relevant fenced code block for `language` (`python` or `rust`)."""
    if not answer_text or not answer_text.strip():
        return None
    lang_aliases = {
        "python": {"python", "py", "python3", ""},
        "rust": {"rust", "rs", ""},
    }.get(language, {language, ""})

    blocks = _FENCED_BLOCK_RE.findall(answer_text)
    typed_blocks = [code.strip() for lang, code in blocks if lang.strip().lower() in lang_aliases and code.strip()]
    if not typed_blocks and blocks:
        typed_blocks = [code.strip() for _, code in blocks if code.strip()]

    if typed_blocks:
        if entry_point:
            # Prefer a block that actually defines `entry_point`
            if language == "python":
                def_pat = re.compile(rf"\b(?:def|class)\s+{re.escape(entry_point)}\b")
            else:
                def_pat = re.compile(rf"\b(?:fn|struct|enum)\s+{re.escape(entry_point)}\b")
            for blk in reversed(typed_blocks):
                if def_pat.search(blk):
                    return blk
        # Otherwise take the longest matching block (usually the complete solution)
        return max(typed_blocks, key=len)

    # Fallback if the model emitted raw unfenced code defining the entry point
    if entry_point:
        if language == "python":
            m = re.search(rf"(?:^|\n)((?:(?:from|import)\s+[^\n]+\n)*def\s+{re.escape(entry_point)}\b.*)", answer_text, re.DOTALL)
            if m:
                return m.group(1).strip()
        elif language == "rust":
            m = re.search(rf"(?:^|\n)((?:use\s+[^\n]+;\s*\n)*(?:pub\s+)?(?:fn|struct)\s+{re.escape(entry_point)}\b.*)", answer_text, re.DOTALL)
            if m:
                return m.group(1).strip()
    return None


def _kill_process_group(proc: subprocess.Popen[Any]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def run_python_sandbox(
    candidate_code: str,
    test_code: str,
    entry_point: Optional[str] = None,
    timeout_s: float = 5.0,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Executes extracted Python code against unit tests in an isolated subprocess."""
    if not candidate_code or not candidate_code.strip():
        return False, "no_code_block", {}

    # Syntax pre-check for crisp error reporting
    try:
        ast.parse(candidate_code)
    except SyntaxError as exc:
        return False, f"syntax_error({exc.msg})", {"lineno": exc.lineno}

    harness = (
        "import sys, math, collections, heapq, itertools, bisect, functools, re, string\n"
        "from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union\n"
        "try:\n"
        "    import resource\n"
        "    resource.setrlimit(resource.RLIMIT_CPU, (10, 10))\n"
        "except Exception:\n"
        "    pass\n"
        "ns = {\n"
        "    '__name__': '__candidate__',\n"
        "    'math': math, 'collections': collections, 'heapq': heapq,\n"
        "    'itertools': itertools, 'bisect': bisect, 'functools': functools,\n"
        "    're': re, 'string': string,\n"
        "    'Any': Any, 'Callable': Callable, 'Dict': Dict, 'Iterable': Iterable,\n"
        "    'List': List, 'Optional': Optional, 'Sequence': Sequence,\n"
        "    'Set': Set, 'Tuple': Tuple, 'Union': Union,\n"
        "}\n"
        "with open('candidate.py', 'r', encoding='utf-8') as _f:\n"
        "    _cand_src = _f.read()\n"
        "exec(compile(_cand_src, 'candidate.py', 'exec'), ns)\n"
        "with open('tests.py', 'r', encoding='utf-8') as _f:\n"
        "    _test_src = _f.read()\n"
        "exec(compile(_test_src, 'tests.py', 'exec'), ns)\n"
    )
    if entry_point and "check(" not in test_code and "def check(" in test_code:
        test_code = test_code + f"\ncheck({entry_point})\n"

    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
    }

    with tempfile.TemporaryDirectory(prefix="muse_py_eval_") as tmpdir:
        tmp = pathlib.Path(tmpdir)
        (tmp / "candidate.py").write_text(candidate_code + "\n", encoding="utf-8")
        (tmp / "tests.py").write_text(test_code + "\n", encoding="utf-8")
        (tmp / "harness.py").write_text(harness, encoding="utf-8")

        proc = subprocess.Popen(
            [sys.executable, "-I", str(tmp / "harness.py")],
            cwd=tmpdir,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            _kill_process_group(proc)
            try:
                proc.communicate(timeout=1.0)
            except Exception:
                pass
            return False, f"timeout({timeout_s:.1f}s)", {}

        if proc.returncode == 0:
            return True, "ok", {}

        err_tail = (stderr or stdout or "").strip().splitlines()
        last_line = err_tail[-1] if err_tail else f"exit_code={proc.returncode}"
        if "AssertionError" in (stderr or ""):
            return False, f"assertion_error({last_line[:160]})", {"stderr": (stderr or "")[-600:]}
        if "NameError" in (stderr or "") and entry_point and entry_point in (stderr or ""):
            return False, f"missing_entry_point({entry_point})", {"stderr": (stderr or "")[-600:]}
        return False, f"runtime_error({last_line[:160]})", {"stderr": (stderr or "")[-600:]}


def find_rustc(explicit_bin: str = "") -> Optional[str]:
    if explicit_bin:
        return explicit_bin if os.path.isfile(explicit_bin) and os.access(explicit_bin, os.X_OK) else None
    found = shutil.which("rustc")
    if found:
        return found
    cargo_rustc = os.path.expanduser("~/.cargo/bin/rustc")
    if os.path.isfile(cargo_rustc) and os.access(cargo_rustc, os.X_OK):
        return cargo_rustc
    return None


def _strip_rust_crate_attrs(code: str) -> Tuple[List[str], str]:
    """Extracts top-level `#![...]` crate attributes so we can keep all crate attrs at top."""
    attrs: List[str] = []
    body_lines: List[str] = []
    for ln in code.splitlines():
        if re.match(r"^\s*#!\[.*\]\s*$", ln):
            attrs.append(ln.strip())
        else:
            body_lines.append(ln)
    return attrs, "\n".join(body_lines)


def run_rust_sandbox(
    candidate_code: str,
    test_code: str,
    rustc_bin: Optional[str],
    compile_timeout_s: float = 20.0,
    run_timeout_s: float = 5.0,
) -> Tuple[Optional[bool], bool, str, Dict[str, Any]]:
    """Compiles and runs Rust candidate code via `rustc --test`.

    Returns `(passed, skipped, reason, details)`. Skips gracefully if `rustc` is absent.
    """
    if not rustc_bin:
        return None, True, "rustc_not_found", {}
    if not candidate_code or not candidate_code.strip():
        return False, False, "no_code_block", {}

    cand_attrs, cand_body = _strip_rust_crate_attrs(candidate_code)
    # Disallow `#![no_std]` which breaks our std test harness
    cand_attrs = [a for a in cand_attrs if "no_std" not in a]
    header = "#![allow(dead_code, unused_imports, unused_variables, unused_mut)]\n"
    if cand_attrs:
        header += "\n".join(cand_attrs) + "\n"

    full_src = (
        header
        + cand_body
        + "\n\n#[cfg(test)]\nmod __eval_suite_tests {\n    use super::*;\n"
        + test_code
        + "\n}\n"
    )

    with tempfile.TemporaryDirectory(prefix="muse_rs_eval_") as tmpdir:
        tmp = pathlib.Path(tmpdir)
        src_path = tmp / "solution.rs"
        bin_path = tmp / "solution_test"
        src_path.write_text(full_src, encoding="utf-8")

        comp = subprocess.Popen(
            [rustc_bin, "--edition", "2021", "--test", str(src_path), "-o", str(bin_path)],
            cwd=tmpdir,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            _, c_err = comp.communicate(timeout=compile_timeout_s)
        except subprocess.TimeoutExpired:
            _kill_process_group(comp)
            return False, False, f"compile_timeout({compile_timeout_s:.0f}s)", {}

        if comp.returncode != 0:
            err_lines = [ln for ln in (c_err or "").splitlines() if "error" in ln.lower()]
            summary = err_lines[0][:180] if err_lines else (c_err or "compile failed")[:180]
            return False, False, f"compile_error({summary})", {"stderr": (c_err or "")[-800:]}

        run = subprocess.Popen(
            [str(bin_path), "__eval_suite_tests::", "--test-threads=1"],
            cwd=tmpdir,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            r_out, r_err = run.communicate(timeout=run_timeout_s)
        except subprocess.TimeoutExpired:
            _kill_process_group(run)
            return False, False, f"test_timeout({run_timeout_s:.1f}s)", {}

        if run.returncode == 0:
            return True, False, "ok", {}
        combined = (r_out or "") + "\n" + (r_err or "")
        fail_lines = [ln for ln in combined.splitlines() if "FAILED" in ln or "panicked" in ln]
        summary = fail_lines[0][:180] if fail_lines else f"test_failed(exit={run.returncode})"
        return False, False, f"test_failure({summary})", {"output": combined[-800:]}


# ---------------------------------------------------------------------------
# Suite 1: GSM8K (100 deterministic test problems + offline fallback)
# ---------------------------------------------------------------------------
BUILTIN_GSM8K_FALLBACK: List[Tuple[str, str]] = [
    (
        "A bakery makes 48 croissants in the morning and 36 croissants in the afternoon. "
        "They pack them into boxes of 6 and sell each box for $9. How much revenue do they make if all boxes sell?",
        "126",
    ),
    (
        "Maya reads 24 pages per day for 5 days, then 35 pages per day for 4 days. "
        "If her book has 320 pages, how many pages does she have left to read?",
        "60",
    ),
    (
        "A train travels 180 kilometers in 2.5 hours, then slows down and travels 120 kilometers in 2 hours. "
        "What is its average speed in kilometers per hour over the entire trip? Give an exact fraction or decimal.",
        "200/3",
    ),
    (
        "Liam buys 3 notebooks at $4.50 each and 4 pens at $1.25 each. He pays with a $30 bill. "
        "How much change in dollars does he receive?",
        "11.5",
    ),
    (
        "An orchard has 14 rows of apple trees with 18 trees per row. A storm damages 27 trees, "
        "and each remaining tree yields 30 apples. How many apples are harvested in total?",
        "6750",
    ),
    (
        "Nora saves $45 every week. After 8 weeks she spends 2/5 of her savings on a bicycle helmet and lock. "
        "How many dollars does she have left?",
        "216",
    ),
    (
        "A cinema has 12 rows of 16 seats. For a matinee, 75% of the seats are filled, "
        "and each ticket costs $11. What is the total ticket revenue in dollars?",
        "1584",
    ),
    (
        "Two pipes fill a pool: Pipe A adds 15 liters per minute and Pipe B adds 25 liters per minute. "
        "A drain removes 8 liters per minute. How many minutes does it take to fill a 1,600-liter pool from empty?",
        "50",
    ),
    (
        "A warehouse ships 18 crates. Each crate contains 12 cartons, and each carton holds 25 bolts. "
        "If 400 bolts are defective and removed, how many good bolts remain?",
        "5000",
    ),
    (
        "Priya scored 82, 91, 78, and 89 on her first four exams. What score must she get on the fifth exam "
        "to have an exact average of 86 across all five exams?",
        "90",
    ),
]


def _extract_gsm8k_gold(answer_field: str) -> str:
    m = re.search(r"####\s*([^\n]+)", answer_field)
    return m.group(1).strip().replace(",", "") if m else answer_field.strip()


def load_gsm8k_tasks(n: int, seed: int, offline: bool = False) -> List[EvalItem]:
    if n <= 0:
        return []
    items: List[EvalItem] = []
    if not offline:
        try:
            from datasets import load_dataset  # type: ignore

            ds = load_dataset("openai/gsm8k", "main", split="test")
            total = len(ds)
            rng = random.Random(seed + 101)
            indices = sorted(rng.sample(range(total), min(n, total)))
            for idx in indices:
                row = ds[idx]
                q = str(row["question"]).strip()
                gold = _extract_gsm8k_gold(str(row["answer"]))
                prompt = f"{q}\n\nSolve step by step and put your final numerical answer in \\boxed{{answer}}."
                items.append(
                    EvalItem(
                        id=f"gsm8k_test_{idx:04d}",
                        suite="gsm8k",
                        category="math",
                        source="openai/gsm8k:test",
                        prompt=prompt,
                        expected_answer=gold,
                        max_new_tokens=DEFAULT_MAX_NEW_TOKENS["gsm8k"],
                    )
                )
            return items
        except Exception as exc:
            print(f"[eval_suite] WARNING: Could not load openai/gsm8k:test ({exc}); using built-in fallback.", file=sys.stderr)

    for idx, (q, gold) in enumerate(BUILTIN_GSM8K_FALLBACK[:n]):
        items.append(
            EvalItem(
                id=f"gsm8k_fallback_{idx:02d}",
                suite="gsm8k",
                category="math",
                source="builtin_gsm8k_fallback",
                prompt=f"{q}\n\nSolve step by step and put your final numerical answer in \\boxed{{answer}}.",
                expected_answer=gold,
                max_new_tokens=DEFAULT_MAX_NEW_TOKENS["gsm8k"],
            )
        )
    return items


# ---------------------------------------------------------------------------
# Suite 2: MATH-500 (100 deterministic stratified problems + offline fallback)
# ---------------------------------------------------------------------------
BUILTIN_MATH500_FALLBACK: List[Tuple[str, str]] = [
    ("Compute the exact value of $\\frac{3}{4} + \\frac{5}{6} - \\frac{7}{12}$ as a simplified fraction.", "1"),
    ("Find the sum of the roots of the quadratic equation $3x^2 - 14x + 8 = 0$.", "\\frac{14}{3}"),
    ("What is the remainder when $2^{50}$ is divided by $7$?", "4"),
    ("Find the distance between the points $(-2, 5)$ and $(4, -3)$ in the Cartesian plane.", "10"),
    ("If $f(x) = 2x^2 - 3x + 5$, compute $f(4) - f(-1)$.", "15"),
    ("Simplify $\\frac{\\sqrt{72} + \\sqrt{18}}{\\sqrt{2}}$.", "9"),
    ("How many subsets of $\\{1, 2, 3, 4, 5, 6\\}$ have size at least 4?", "22"),
    ("Solve for $x$: $3^{2x-1} = 27^{x-2}$.", "5"),
    ("In a geometric sequence with first term $5$ and common ratio $r = \\frac{1}{3}$, find the sum of all terms.", "\\frac{15}{2}"),
    ("Find the area of a circle whose circumference is $10\\pi$. Express your answer in terms of $\\pi$.", "25\\pi"),
]


def load_math500_tasks(n: int, seed: int, offline: bool = False) -> List[EvalItem]:
    if n <= 0:
        return []
    items: List[EvalItem] = []
    if not offline:
        try:
            from datasets import load_dataset  # type: ignore

            ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
            total = len(ds)
            rng = random.Random(seed + 202)
            # Stratified deterministic sampling across difficulty levels when `level` is present
            by_level: Dict[Any, List[int]] = {}
            for i in range(total):
                lvl = ds[i].get("level", 0)
                by_level.setdefault(lvl, []).append(i)
            chosen: List[int] = []
            if len(by_level) > 1 and n < total:
                levels = sorted(by_level.keys(), key=str)
                per_lvl = n // len(levels)
                rem = n % len(levels)
                for j, lvl in enumerate(levels):
                    pool = list(by_level[lvl])
                    rng.shuffle(pool)
                    take = min(len(pool), per_lvl + (1 if j < rem else 0))
                    chosen.extend(pool[:take])
                if len(chosen) < n:
                    chosen_set = set(chosen)
                    leftover = [i for i in range(total) if i not in chosen_set]
                    rng.shuffle(leftover)
                    chosen.extend(leftover[: n - len(chosen)])
                chosen.sort()
            else:
                chosen = sorted(rng.sample(range(total), min(n, total)))

            for idx in chosen:
                row = ds[idx]
                prob = str(row["problem"]).strip()
                gold = str(row.get("answer") or "").strip()
                if not gold:
                    gold = extract_last_boxed(str(row.get("solution") or "")) or ""
                prompt = f"{prob}\n\nShow clear step-by-step reasoning and put your final answer inside \\boxed{{...}}."
                items.append(
                    EvalItem(
                        id=f"math500_{idx:04d}",
                        suite="math500",
                        category="math",
                        source="HuggingFaceH4/MATH-500:test",
                        prompt=prompt,
                        expected_answer=gold,
                        max_new_tokens=DEFAULT_MAX_NEW_TOKENS["math500"],
                        metadata={"level": row.get("level"), "subject": row.get("subject")},
                    )
                )
            return items
        except Exception as exc:
            print(f"[eval_suite] WARNING: Could not load HuggingFaceH4/MATH-500:test ({exc}); using built-in fallback.", file=sys.stderr)

    for idx, (prob, gold) in enumerate(BUILTIN_MATH500_FALLBACK[:n]):
        items.append(
            EvalItem(
                id=f"math500_fallback_{idx:02d}",
                suite="math500",
                category="math",
                source="builtin_math500_fallback",
                prompt=f"{prob}\n\nShow clear step-by-step reasoning and put your final answer inside \\boxed{{...}}.",
                expected_answer=gold,
                max_new_tokens=DEFAULT_MAX_NEW_TOKENS["math500"],
            )
        )
    return items


# ---------------------------------------------------------------------------
# Suite 3: Execution-Verified Python (50 problems: HumanEval -> MBPP -> Built-in 50)
# ---------------------------------------------------------------------------
# 50 self-contained Python algorithmic problems (100% distinct from 01_generate_cot.py)
# Format: (id_suffix, entry_point, spec_prompt, test_code, reference_solution)
BUILTIN_PYTHON_50: List[Tuple[str, str, str, str, str]] = [
    (
        "two_sum_sorted",
        "two_sum_sorted",
        "Write `def two_sum_sorted(nums: list[int], target: int) -> tuple[int, int] | None:` that takes a sorted ascending list of integers and returns the 0-based index pair `(i, j)` with `i < j` whose elements sum to `target`, or `None` if no pair exists.",
        "assert two_sum_sorted([2, 7, 11, 15], 9) == (0, 1)\nassert two_sum_sorted([-3, -1, 0, 4, 8], 3) == (1, 3)\nassert two_sum_sorted([1, 2, 3], 7) is None\nassert two_sum_sorted([3, 3], 6) == (0, 1)\n",
        "def two_sum_sorted(nums, target):\n    lo, hi = 0, len(nums) - 1\n    while lo < hi:\n        s = nums[lo] + nums[hi]\n        if s == target:\n            return (lo, hi)\n        if s < target:\n            lo += 1\n        else:\n            hi -= 1\n    return None\n",
    ),
    (
        "balanced_brackets",
        "is_balanced",
        "Write `def is_balanced(s: str) -> bool:` returning True iff all `()`, `[]`, and `{}` brackets in `s` are properly matched and nested (ignoring non-bracket characters).",
        "assert is_balanced('([{}])') is True\nassert is_balanced('a+(b*[c-{d/e}])') is True\nassert is_balanced('([)]') is False\nassert is_balanced('(((') is False\nassert is_balanced('') is True\n",
        "def is_balanced(s):\n    pairs = {')': '(', ']': '[', '}': '{'}\n    st = []\n    for ch in s:\n        if ch in '([{':\n            st.append(ch)\n        elif ch in pairs:\n            if not st or st[-1] != pairs[ch]:\n                return False\n            st.pop()\n    return not st\n",
    ),
    (
        "rotate_matrix_cw",
        "rotate_cw",
        "Write `def rotate_cw(mat: list[list[int]]) -> list[list[int]]:` returning a new matrix rotated 90 degrees clockwise. Handle empty matrix `[]` by returning `[]`.",
        "assert rotate_cw([[1, 2], [3, 4]]) == [[3, 1], [4, 2]]\nassert rotate_cw([[1, 2, 3], [4, 5, 6]]) == [[4, 1], [5, 2], [6, 3]]\nassert rotate_cw([]) == []\n",
        "def rotate_cw(mat):\n    if not mat:\n        return []\n    return [list(row) for row in zip(*mat[::-1])]\n",
    ),
    (
        "group_anagrams",
        "group_anagrams",
        "Write `def group_anagrams(words: list[str]) -> list[list[str]]:` grouping lowercase anagrams together. Sort each group alphabetically and sort the outer list by each group's first element.",
        "assert group_anagrams(['eat', 'tea', 'tan', 'ate', 'nat', 'bat']) == [['ate', 'eat', 'tea'], ['bat'], ['nat', 'tan']]\nassert group_anagrams([]) == []\n",
        "def group_anagrams(words):\n    d = {}\n    for w in words:\n        d.setdefault(''.join(sorted(w)), []).append(w)\n    return sorted([sorted(v) for v in d.values()], key=lambda g: g[0])\n",
    ),
    (
        "kth_largest",
        "kth_largest",
        "Write `def kth_largest(nums: list[int], k: int) -> int:` returning the k-th largest element (1-indexed, counting duplicates).",
        "assert kth_largest([3, 2, 1, 5, 6, 4], 2) == 5\nassert kth_largest([3, 2, 3, 1, 2, 4, 5, 5, 6], 4) == 4\nassert kth_largest([-5], 1) == -5\n",
        "def kth_largest(nums, k):\n    return sorted(nums, reverse=True)[k - 1]\n",
    ),
    (
        "flatten_nested",
        "flatten",
        "Write `def flatten(nested: list) -> list:` recursively flattening arbitrarily nested lists while keeping non-list elements (like strings/tuples/ints) intact.",
        "assert flatten([1, [2, [3, 4], 5], [], [[6]]]) == [1, 2, 3, 4, 5, 6]\nassert flatten(['ab', ['cd', (1, 2)]]) == ['ab', 'cd', (1, 2)]\nassert flatten([]) == []\n",
        "def flatten(nested):\n    out = []\n    for x in nested:\n        if isinstance(x, list):\n            out.extend(flatten(x))\n        else:\n            out.append(x)\n    return out\n",
    ),
    (
        "rle_string",
        "rle_compress",
        "Write `def rle_compress(s: str) -> str:` compressing consecutive identical characters into `<char><count>` (e.g. `'aaabbc'` -> `'a3b2c1'`, `''` -> `''`).",
        "assert rle_compress('aaabbc') == 'a3b2c1'\nassert rle_compress('a') == 'a1'\nassert rle_compress('') == ''\nassert rle_compress('xxxyyyxx') == 'x3y3x2'\n",
        "def rle_compress(s):\n    if not s:\n        return ''\n    out = []\n    cur, cnt = s[0], 1\n    for ch in s[1:]:\n        if ch == cur:\n            cnt += 1\n        else:\n            out.append(f'{cur}{cnt}')\n            cur, cnt = ch, 1\n    out.append(f'{cur}{cnt}')\n    return ''.join(out)\n",
    ),
    (
        "roman_to_int",
        "roman_to_int",
        "Write `def roman_to_int(s: str) -> int:` converting a valid Roman numeral string (I, V, X, L, C, D, M) to an integer.",
        "assert roman_to_int('III') == 3\nassert roman_to_int('LVIII') == 58\nassert roman_to_int('MCMXCIV') == 1994\nassert roman_to_int('CDXLIV') == 444\n",
        "def roman_to_int(s):\n    vals = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100, 'D': 500, 'M': 1000}\n    total = 0\n    for i, ch in enumerate(s):\n        v = vals[ch]\n        if i + 1 < len(s) and v < vals[s[i + 1]]:\n            total -= v\n        else:\n            total += v\n    return total\n",
    ),
    (
        "int_to_roman",
        "int_to_roman",
        "Write `def int_to_roman(n: int) -> str:` converting an integer in `[1, 3999]` to its canonical Roman numeral string.",
        "assert int_to_roman(3) == 'III'\nassert int_to_roman(58) == 'LVIII'\nassert int_to_roman(1994) == 'MCMXCIV'\nassert int_to_roman(3999) == 'MMMCMXCIX'\n",
        "def int_to_roman(n):\n    table = [(1000,'M'),(900,'CM'),(500,'D'),(400,'CD'),(100,'C'),(90,'XC'),(50,'L'),(40,'XL'),(10,'X'),(9,'IX'),(5,'V'),(4,'IV'),(1,'I')]\n    out = []\n    for v, sym in table:\n        q, n = divmod(n, v)\n        out.append(sym * q)\n    return ''.join(out)\n",
    ),
    (
        "sieve_primes",
        "primes_up_to",
        "Write `def primes_up_to(n: int) -> list[int]:` returning all prime numbers `<= n` in ascending order.",
        "assert primes_up_to(1) == []\nassert primes_up_to(2) == [2]\nassert primes_up_to(20) == [2, 3, 5, 7, 11, 13, 17, 19]\nassert len(primes_up_to(100)) == 25\n",
        "def primes_up_to(n):\n    if n < 2:\n        return []\n    sieve = [True] * (n + 1)\n    sieve[0] = sieve[1] = False\n    for p in range(2, int(n ** 0.5) + 1):\n        if sieve[p]:\n            sieve[p * p : n + 1 : p] = [False] * len(range(p * p, n + 1, p))\n    return [i for i, ok in enumerate(sieve) if ok]\n",
    ),
    (
        "prime_factors",
        "prime_factors",
        "Write `def prime_factors(n: int) -> list[int]:` returning the prime factorization of integer `n >= 2` in non-decreasing order with multiplicity.",
        "assert prime_factors(12) == [2, 2, 3]\nassert prime_factors(97) == [97]\nassert prime_factors(360) == [2, 2, 2, 3, 3, 5]\n",
        "def prime_factors(n):\n    res = []\n    d = 2\n    while d * d <= n:\n        while n % d == 0:\n            res.append(d)\n            n //= d\n        d += 1 if d == 2 else 2\n    if n > 1:\n        res.append(n)\n    return res\n",
    ),
    (
        "longest_unique_substr",
        "longest_unique_substr",
        "Write `def longest_unique_substr(s: str) -> int:` returning the length of the longest substring without repeating characters.",
        "assert longest_unique_substr('abcabcbb') == 3\nassert longest_unique_substr('bbbbb') == 1\nassert longest_unique_substr('pwwkew') == 3\nassert longest_unique_substr('') == 0\n",
        "def longest_unique_substr(s):\n    last = {}\n    lo = best = 0\n    for hi, ch in enumerate(s):\n        if ch in last and last[ch] >= lo:\n            lo = last[ch] + 1\n        last[ch] = hi\n        best = max(best, hi - lo + 1)\n    return best\n",
    ),
    (
        "coin_change_min",
        "min_coins",
        "Write `def min_coins(coins: list[int], amount: int) -> int:` returning the fewest number of coins needed to make `amount`, or `-1` if impossible.",
        "assert min_coins([1, 2, 5], 11) == 3\nassert min_coins([2], 3) == -1\nassert min_coins([1, 3, 4], 6) == 2\nassert min_coins([2, 5], 0) == 0\n",
        "def min_coins(coins, amount):\n    dp = [amount + 1] * (amount + 1)\n    dp[0] = 0\n    for a in range(1, amount + 1):\n        for c in coins:\n            if c <= a and dp[a - c] + 1 < dp[a]:\n                dp[a] = dp[a - c] + 1\n    return dp[amount] if dp[amount] <= amount else -1\n",
    ),
    (
        "edit_distance_py",
        "edit_distance",
        "Write `def edit_distance(a: str, b: str) -> int:` computing the Levenshtein edit distance between strings `a` and `b`.",
        "assert edit_distance('kitten', 'sitting') == 3\nassert edit_distance('', 'abc') == 3\nassert edit_distance('same', 'same') == 0\nassert edit_distance('intention', 'execution') == 5\n",
        "def edit_distance(a, b):\n    prev = list(range(len(b) + 1))\n    for i, ca in enumerate(a, 1):\n        cur = [i] + [0] * len(b)\n        for j, cb in enumerate(b, 1):\n            cur[j] = prev[j - 1] if ca == cb else 1 + min(prev[j], cur[j - 1], prev[j - 1])\n        prev = cur\n    return prev[-1]\n",
    ),
    (
        "product_except_self",
        "product_except_self",
        "Write `def product_except_self(nums: list[int]) -> list[int]:` returning an array where `out[i]` is the product of all elements of `nums` except `nums[i]`, handling zeros cleanly without division.",
        "assert product_except_self([1, 2, 3, 4]) == [24, 12, 8, 6]\nassert product_except_self([-1, 1, 0, -3, 3]) == [0, 0, 9, 0, 0]\nassert product_except_self([0, 0, 5]) == [0, 0, 0]\n",
        "def product_except_self(nums):\n    n = len(nums)\n    out = [1] * n\n    pref = 1\n    for i in range(n):\n        out[i] = pref\n        pref *= nums[i]\n    suf = 1\n    for i in range(n - 1, -1, -1):\n        out[i] *= suf\n        suf *= nums[i]\n    return out\n",
    ),
    (
        "subarray_sum_k",
        "count_subarrays_sum",
        "Write `def count_subarrays_sum(nums: list[int], k: int) -> int:` returning the number of contiguous subarrays whose sum equals `k` (elements may be negative).",
        "assert count_subarrays_sum([1, 1, 1], 2) == 2\nassert count_subarrays_sum([1, 2, 3], 3) == 2\nassert count_subarrays_sum([1, -1, 1, -1], 0) == 4\n",
        "def count_subarrays_sum(nums, k):\n    seen = {0: 1}\n    pref = ans = 0\n    for x in nums:\n        pref += x\n        ans += seen.get(pref - k, 0)\n        seen[pref] = seen.get(pref, 0) + 1\n    return ans\n",
    ),
    (
        "spiral_order",
        "spiral_order",
        "Write `def spiral_order(mat: list[list[int]]) -> list[int]:` returning all elements of a rectangular matrix in clockwise spiral order.",
        "assert spiral_order([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]\nassert spiral_order([[1,2,3,4],[5,6,7,8]]) == [1,2,3,4,8,7,6,5]\nassert spiral_order([]) == []\n",
        "def spiral_order(mat):\n    if not mat or not mat[0]:\n        return []\n    top, bot, left, right = 0, len(mat) - 1, 0, len(mat[0]) - 1\n    res = []\n    while top <= bot and left <= right:\n        for c in range(left, right + 1): res.append(mat[top][c])\n        top += 1\n        for r in range(top, bot + 1): res.append(mat[r][right])\n        right -= 1\n        if top <= bot:\n            for c in range(right, left - 1, -1): res.append(mat[bot][c])\n            bot -= 1\n        if left <= right:\n            for r in range(bot, top - 1, -1): res.append(mat[r][left])\n            left += 1\n    return res\n",
    ),
    (
        "word_break",
        "can_segment",
        "Write `def can_segment(s: str, word_dict: list[str]) -> bool:` returning True iff `s` can be segmented into a sequence of one or more dictionary words (words may be reused).",
        "assert can_segment('leetcode', ['leet', 'code']) is True\nassert can_segment('applepenapple', ['apple', 'pen']) is True\nassert can_segment('catsandog', ['cats', 'dog', 'sand', 'and', 'cat']) is False\n",
        "def can_segment(s, word_dict):\n    ws = set(word_dict)\n    dp = [False] * (len(s) + 1)\n    dp[0] = True\n    for i in range(1, len(s) + 1):\n        for j in range(i):\n            if dp[j] and s[j:i] in ws:\n                dp[i] = True\n                break\n    return dp[-1]\n",
    ),
    (
        "top_k_frequent",
        "top_k_frequent",
        "Write `def top_k_frequent(nums: list[int], k: int) -> list[int]:` returning the `k` most frequent integers, breaking ties by smaller integer value first.",
        "assert top_k_frequent([1,1,1,2,2,3], 2) == [1, 2]\nassert top_k_frequent([4,4,2,2,1], 2) == [2, 4]\nassert top_k_frequent([7], 1) == [7]\n",
        "def top_k_frequent(nums, k):\n    cnt = collections.Counter(nums)\n    return [x for x, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]\n",
    ),
    (
        "merge_k_sorted",
        "merge_k_sorted",
        "Write `def merge_k_sorted(lists: list[list[int]]) -> list[int]:` merging `k` sorted ascending integer lists into a single sorted list.",
        "assert merge_k_sorted([[1,4,5],[1,3,4],[2,6]]) == [1,1,2,3,4,4,5,6]\nassert merge_k_sorted([[], [1], []]) == [1]\nassert merge_k_sorted([]) == []\n",
        "def merge_k_sorted(lists):\n    return list(heapq.merge(*lists))\n",
    ),
    (
        "min_window_sub",
        "min_window",
        "Write `def min_window(s: str, t: str) -> str:` returning the minimum-length substring of `s` containing every character of `t` (with multiplicity), or `''` if none exists.",
        "assert min_window('ADOBECODEBANC', 'ABC') == 'BANC'\nassert min_window('a', 'a') == 'a'\nassert min_window('a', 'aa') == ''\n",
        "def min_window(s, t):\n    if not t or not s:\n        return ''\n    need = collections.Counter(t)\n    missing = len(t)\n    lo = best_lo = best_hi = 0\n    for hi, ch in enumerate(s, 1):\n        if need[ch] > 0:\n            missing -= 1\n        need[ch] -= 1\n        if missing == 0:\n            while lo < hi and need[s[lo]] < 0:\n                need[s[lo]] += 1\n                lo += 1\n            if best_hi == 0 or hi - lo < best_hi - best_lo:\n                best_lo, best_hi = lo, hi\n            need[s[lo]] += 1\n            missing += 1\n            lo += 1\n    return s[best_lo:best_hi]\n",
    ),
    (
        "count_islands",
        "num_islands",
        "Write `def num_islands(grid: list[list[str]]) -> int:` counting 4-connected components of `'1'` in a grid of `'0'` and `'1'` (do not mutate the input grid).",
        "g = [['1','1','0','0'],['1','0','0','1'],['0','0','1','1']]\nassert num_islands(g) == 2\nassert g[0][0] == '1'\nassert num_islands([]) == 0\n",
        "def num_islands(grid):\n    if not grid or not grid[0]:\n        return 0\n    R, C = len(grid), len(grid[0])\n    seen = set()\n    cnt = 0\n    for r in range(R):\n        for c in range(C):\n            if grid[r][c] == '1' and (r, c) not in seen:\n                cnt += 1\n                st = [(r, c)]\n                seen.add((r, c))\n                while st:\n                    x, y = st.pop()\n                    for nx, ny in ((x+1,y),(x-1,y),(x,y+1),(x,y-1)):\n                        if 0 <= nx < R and 0 <= ny < C and grid[nx][ny] == '1' and (nx, ny) not in seen:\n                            seen.add((nx, ny))\n                            st.append((nx, ny))\n    return cnt\n",
    ),
    (
        "search_rotated",
        "search_rotated",
        "Write `def search_rotated(nums: list[int], target: int) -> int:` finding the index of `target` in a rotated strictly-increasing array in O(log n), or `-1` if absent.",
        "assert search_rotated([4,5,6,7,0,1,2], 0) == 4\nassert search_rotated([4,5,6,7,0,1,2], 3) == -1\nassert search_rotated([1], 1) == 0\nassert search_rotated([], 1) == -1\n",
        "def search_rotated(nums, target):\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target:\n            return mid\n        if nums[lo] <= nums[mid]:\n            if nums[lo] <= target < nums[mid]: hi = mid - 1\n            else: lo = mid + 1\n        else:\n            if nums[mid] < target <= nums[hi]: lo = mid + 1\n            else: hi = mid - 1\n    return -1\n",
    ),
    (
        "eval_rpn_py",
        "eval_rpn",
        "Write `def eval_rpn(tokens: list[str]) -> int:` evaluating Reverse Polish Notation with `+`, `-`, `*`, `/` (integer division truncating toward zero).",
        "assert eval_rpn(['2', '1', '+', '3', '*']) == 9\nassert eval_rpn(['4', '13', '5', '/', '+']) == 6\nassert eval_rpn(['10', '6', '9', '3', '+', '-11', '*', '/', '*', '17', '+', '5', '+']) == 22\n",
        "def eval_rpn(tokens):\n    st = []\n    for t in tokens:\n        if t in ('+', '-', '*', '/'):\n            b, a = st.pop(), st.pop()\n            if t == '+': st.append(a + b)\n            elif t == '-': st.append(a - b)\n            elif t == '*': st.append(a * b)\n            else: st.append(int(a / b))\n        else:\n            st.append(int(t))\n    return st[0]\n",
    ),
    (
        "daily_temps",
        "daily_temperatures",
        "Write `def daily_temperatures(temps: list[int]) -> list[int]:` returning for each day how many days until a strictly warmer temperature (0 if none).",
        "assert daily_temperatures([73,74,75,71,69,72,76,73]) == [1,1,4,2,1,1,0,0]\nassert daily_temperatures([30,40,50,60]) == [1,1,1,0]\nassert daily_temperatures([60,50,40]) == [0,0,0]\n",
        "def daily_temperatures(temps):\n    ans = [0] * len(temps)\n    st = []\n    for i, t in enumerate(temps):\n        while st and temps[st[-1]] < t:\n            j = st.pop()\n            ans[j] = i - j\n        st.append(i)\n    return ans\n",
    ),
    (
        "longest_palindrome",
        "longest_palindrome",
        "Write `def longest_palindrome(s: str) -> str:` returning the longest palindromic substring of `s` (if tied, any maximum-length palindrome is accepted).",
        "assert longest_palindrome('babad') in ('bab', 'aba')\nassert longest_palindrome('cbbd') == 'bb'\nassert longest_palindrome('a') == 'a'\nassert longest_palindrome('racecarxyz') == 'racecar'\n",
        "def longest_palindrome(s):\n    best = ''\n    for i in range(len(s)):\n        for lo, hi in ((i, i), (i, i + 1)):\n            while lo >= 0 and hi < len(s) and s[lo] == s[hi]:\n                lo -= 1; hi += 1\n            if hi - lo - 1 > len(best):\n                best = s[lo + 1 : hi]\n    return best\n",
    ),
    (
        "trapping_water",
        "trap_water",
        "Write `def trap_water(height: list[int]) -> int:` computing total rainwater trapped between non-negative bar heights.",
        "assert trap_water([0,1,0,2,1,0,1,3,2,1,2,1]) == 6\nassert trap_water([4,2,0,3,2,5]) == 9\nassert trap_water([]) == 0\n",
        "def trap_water(height):\n    lo, hi, lmax, rmax, ans = 0, len(height) - 1, 0, 0, 0\n    while lo < hi:\n        if height[lo] < height[hi]:\n            lmax = max(lmax, height[lo])\n            ans += lmax - height[lo]\n            lo += 1\n        else:\n            rmax = max(rmax, height[hi])\n            ans += rmax - height[hi]\n            hi -= 1\n    return ans\n",
    ),
    (
        "house_robber",
        "max_non_adjacent_sum",
        "Write `def max_non_adjacent_sum(nums: list[int]) -> int:` returning the maximum sum of non-adjacent elements in a list of non-negative integers.",
        "assert max_non_adjacent_sum([2, 7, 9, 3, 1]) == 12\nassert max_non_adjacent_sum([1, 2, 3, 1]) == 4\nassert max_non_adjacent_sum([]) == 0\n",
        "def max_non_adjacent_sum(nums):\n    a = b = 0\n    for x in nums:\n        a, b = b, max(b, a + x)\n    return b\n",
    ),
    (
        "climb_stairs_k",
        "count_ways_steps",
        "Write `def count_ways_steps(n: int, steps: list[int]) -> int:` returning the number of ordered ways to reach stair `n` using positive step sizes from `steps`.",
        "assert count_ways_steps(4, [1, 2]) == 5\nassert count_ways_steps(4, [1, 2, 3]) == 7\nassert count_ways_steps(0, [1, 2]) == 1\n",
        "def count_ways_steps(n, steps):\n    dp = [0] * (n + 1)\n    dp[0] = 1\n    for i in range(1, n + 1):\n        dp[i] = sum(dp[i - s] for s in steps if s <= i)\n    return dp[n]\n",
    ),
    (
        "is_bipartite",
        "is_bipartite",
        "Write `def is_bipartite(n: int, edges: list[tuple[int, int]]) -> bool:` checking whether an undirected graph on vertices `0..n-1` is bipartite.",
        "assert is_bipartite(4, [(0,1),(1,2),(2,3),(3,0)]) is True\nassert is_bipartite(3, [(0,1),(1,2),(2,0)]) is False\nassert is_bipartite(5, [(0,1),(2,3)]) is True\n",
        "def is_bipartite(n, edges):\n    adj = [[] for _ in range(n)]\n    for u, v in edges:\n        adj[u].append(v); adj[v].append(u)\n    col = [-1] * n\n    for i in range(n):\n        if col[i] != -1: continue\n        col[i] = 0\n        q = collections.deque([i])\n        while q:\n            u = q.popleft()\n            for v in adj[u]:\n                if col[v] == -1: col[v] = 1 - col[u]; q.append(v)\n                elif col[v] == col[u]: return False\n    return True\n",
    ),
    (
        "mst_kruskal",
        "mst_weight",
        "Write `def mst_weight(n: int, edges: list[tuple[int, int, int]]) -> int | None:` returning the total weight of a minimum spanning tree for a weighted undirected graph `(u, v, w)` on `0..n-1`, or `None` if disconnected.",
        "assert mst_weight(4, [(0,1,1),(1,2,2),(2,3,3),(0,3,10),(0,2,4)]) == 6\nassert mst_weight(3, [(0,1,5)]) is None\nassert mst_weight(1, []) == 0\n",
        "def mst_weight(n, edges):\n    if n <= 1: return 0\n    p = list(range(n))\n    def find(x):\n        while p[x] != x:\n            p[x] = p[p[x]]; x = p[x]\n        return x\n    total = used = 0\n    for u, v, w in sorted(edges, key=lambda e: e[2]):\n        ru, rv = find(u), find(v)\n        if ru != rv:\n            p[ru] = rv; total += w; used += 1\n    return total if used == n - 1 else None\n",
    ),
    (
        "can_jump",
        "can_reach_end",
        "Write `def can_reach_end(nums: list[int]) -> bool:` where `nums[i]` is max jump length from index `i`; return True iff you can reach the last index starting from index 0.",
        "assert can_reach_end([2,3,1,1,4]) is True\nassert can_reach_end([3,2,1,0,4]) is False\nassert can_reach_end([0]) is True\n",
        "def can_reach_end(nums):\n    reach = 0\n    for i, x in enumerate(nums):\n        if i > reach: return False\n        reach = max(reach, i + x)\n    return True\n",
    ),
    (
        "min_jumps",
        "min_jumps",
        "Write `def min_jumps(nums: list[int]) -> int:` returning the minimum number of jumps to reach the last index (assume reachable; return 0 for length <= 1).",
        "assert min_jumps([2,3,1,1,4]) == 2\nassert min_jumps([2,3,0,1,4]) == 2\nassert min_jumps([1]) == 0\n",
        "def min_jumps(nums):\n    if len(nums) <= 1: return 0\n    jumps = cur_end = far = 0\n    for i in range(len(nums) - 1):\n        far = max(far, i + nums[i])\n        if i == cur_end:\n            jumps += 1; cur_end = far\n    return jumps\n",
    ),
    (
        "gcd_list",
        "gcd_all",
        "Write `def gcd_all(nums: list[int]) -> int:` returning the greatest common divisor of a non-empty list of integers (always non-negative).",
        "assert gcd_all([24, 36, 60]) == 12\nassert gcd_all([-18, 27, 45]) == 9\nassert gcd_all([7]) == 7\n",
        "def gcd_all(nums):\n    return functools.reduce(math.gcd, (abs(x) for x in nums))\n",
    ),
    (
        "lcm_list",
        "lcm_all",
        "Write `def lcm_all(nums: list[int]) -> int:` returning the least common multiple of a non-empty list of positive integers.",
        "assert lcm_all([4, 6, 15]) == 60\nassert lcm_all([7, 11]) == 77\nassert lcm_all([5]) == 5\n",
        "def lcm_all(nums):\n    return functools.reduce(lambda a, b: a // math.gcd(a, b) * b, nums)\n",
    ),
    (
        "matrix_mul",
        "mat_mul",
        "Write `def mat_mul(a: list[list[int]], b: list[list[int]]) -> list[list[int]]:` multiplying two compatible matrices `a` (m x k) and `b` (k x n).",
        "assert mat_mul([[1,2],[3,4]], [[5,6],[7,8]]) == [[19,22],[43,50]]\nassert mat_mul([[1,2,3]], [[4],[5],[6]]) == [[32]]\n",
        "def mat_mul(a, b):\n    bt = list(zip(*b))\n    return [[sum(x * y for x, y in zip(row, col)) for col in bt] for row in a]\n",
    ),
    (
        "valid_sudoku_row",
        "is_valid_sudoku",
        "Write `def is_valid_sudoku(board: list[list[str]]) -> bool:` validating a 9x9 Sudoku board where empty cells are `'.'` and filled cells are `'1'..'9'`.",
        "b = [\n ['5','3','.','.','7','.','.','.','.'],\n ['6','.','.','1','9','5','.','.','.'],\n ['.','9','8','.','.','.','.','6','.'],\n ['8','.','.','.','6','.','.','.','3'],\n ['4','.','.','8','.','3','.','.','1'],\n ['7','.','.','.','2','.','.','.','6'],\n ['.','6','.','.','.','.','2','8','.'],\n ['.','.','.','4','1','9','.','.','5'],\n ['.','.','.','.','8','.','.','7','9']\n]\nassert is_valid_sudoku(b) is True\nb[0][1] = '5'\nassert is_valid_sudoku(b) is False\n",
        "def is_valid_sudoku(board):\n    seen = set()\n    for r in range(9):\n        for c in range(9):\n            v = board[r][c]\n            if v == '.': continue\n            keys = (('r', r, v), ('c', c, v), ('b', r // 3, c // 3, v))\n            if any(k in seen for k in keys): return False\n            seen.update(keys)\n    return True\n",
    ),
    (
        "knapsack_01",
        "knapsack_01",
        "Write `def knapsack_01(weights: list[int], values: list[int], capacity: int) -> int:` returning the maximum total value achievable with 0/1 item selection.",
        "assert knapsack_01([1, 3, 4, 5], [1, 4, 5, 7], 7) == 9\nassert knapsack_01([2, 3, 4], [4, 5, 6], 5) == 9\nassert knapsack_01([5], [10], 3) == 0\n",
        "def knapsack_01(weights, values, capacity):\n    dp = [0] * (capacity + 1)\n    for w, v in zip(weights, values):\n        for c in range(capacity, w - 1, -1):\n            dp[c] = max(dp[c], dp[c - w] + v)\n    return dp[capacity]\n",
    ),
    (
        "longest_common_subseq",
        "lcs_length",
        "Write `def lcs_length(a: str, b: str) -> int:` returning the length of the longest common subsequence of strings `a` and `b`.",
        "assert lcs_length('abcde', 'ace') == 3\nassert lcs_length('abc', 'def') == 0\nassert lcs_length('aggtab', 'gxtxayb') == 4\n",
        "def lcs_length(a, b):\n    dp = [0] * (len(b) + 1)\n    for ca in a:\n        prev = 0\n        for j, cb in enumerate(b, 1):\n            tmp = dp[j]\n            dp[j] = prev + 1 if ca == cb else max(dp[j], dp[j - 1])\n            prev = tmp\n    return dp[-1]\n",
    ),
    (
        "min_path_sum",
        "min_path_sum",
        "Write `def min_path_sum(grid: list[list[int]]) -> int:` finding the minimum sum path from top-left to bottom-right moving only right or down.",
        "assert min_path_sum([[1,3,1],[1,5,1],[4,2,1]]) == 7\nassert min_path_sum([[1,2,3],[4,5,6]]) == 12\n",
        "def min_path_sum(grid):\n    R, C = len(grid), len(grid[0])\n    dp = [10**18] * C\n    dp[0] = 0\n    for r in range(R):\n        dp[0] += grid[r][0]\n        for c in range(1, C):\n            dp[c] = min(dp[c], dp[c - 1]) + grid[r][c]\n    return dp[-1]\n",
    ),
    (
        "median_two_sorted",
        "median_sorted",
        "Write `def median_sorted(a: list[int], b: list[int]) -> float:` returning the median of two sorted arrays `a` and `b` (at least one non-empty).",
        "assert median_sorted([1, 3], [2]) == 2.0\nassert median_sorted([1, 2], [3, 4]) == 2.5\nassert median_sorted([], [5, 7]) == 6.0\n",
        "def median_sorted(a, b):\n    m = sorted(a + b)\n    n = len(m)\n    return float(m[n // 2]) if n % 2 else (m[n // 2 - 1] + m[n // 2]) / 2.0\n",
    ),
    (
        "next_permutation",
        "next_perm",
        "Write `def next_perm(nums: list[int]) -> list[int]:` returning the next lexicographical permutation of `nums` (wrapping around to sorted ascending if already descending). Return a new list.",
        "assert next_perm([1, 2, 3]) == [1, 3, 2]\nassert next_perm([3, 2, 1]) == [1, 2, 3]\nassert next_perm([1, 1, 5]) == [1, 5, 1]\nassert next_perm([1, 3, 2]) == [2, 1, 3]\n",
        "def next_perm(nums):\n    a = list(nums)\n    i = len(a) - 2\n    while i >= 0 and a[i] >= a[i + 1]: i -= 1\n    if i >= 0:\n        j = len(a) - 1\n        while a[j] <= a[i]: j -= 1\n        a[i], a[j] = a[j], a[i]\n    a[i + 1 :] = reversed(a[i + 1 :])\n    return a\n",
    ),
    (
        "pow_mod",
        "mod_pow",
        "Write `def mod_pow(base: int, exp: int, mod: int) -> int:` computing `(base ** exp) % mod` efficiently for non-negative `exp` and `mod >= 1`.",
        "assert mod_pow(2, 10, 1000) == 24\nassert mod_pow(7, 100, 13) == 9\nassert mod_pow(5, 0, 1) == 0\nassert mod_pow(3, 10**9, 1000000007) == pow(3, 10**9, 1000000007)\n",
        "def mod_pow(base, exp, mod):\n    if mod == 1: return 0\n    res = 1\n    base %= mod\n    while exp > 0:\n        if exp & 1: res = (res * base) % mod\n        base = (base * base) % mod\n        exp >>= 1\n    return res\n",
    ),
    (
        "sliding_window_max",
        "sliding_window_max",
        "Write `def sliding_window_max(nums: list[int], k: int) -> list[int]:` returning the maximum in every contiguous window of size `k` in O(n) time.",
        "assert sliding_window_max([1,3,-1,-3,5,3,6,7], 3) == [3,3,5,5,6,7]\nassert sliding_window_max([1], 1) == [1]\nassert sliding_window_max([9, 8, 7, 6], 2) == [9, 8, 7]\n",
        "def sliding_window_max(nums, k):\n    dq = collections.deque()\n    out = []\n    for i, x in enumerate(nums):\n        while dq and dq[0] <= i - k: dq.popleft()\n        while dq and nums[dq[-1]] <= x: dq.pop()\n        dq.append(i)\n        if i >= k - 1: out.append(nums[dq[0]])\n    return out\n",
    ),
    (
        "longest_consec_seq",
        "longest_consecutive",
        "Write `def longest_consecutive(nums: list[int]) -> int:` returning the length of the longest consecutive integer sequence in an unsorted array in O(n) time.",
        "assert longest_consecutive([100, 4, 200, 1, 3, 2]) == 4\nassert longest_consecutive([0,3,7,2,5,8,4,6,0,1]) == 9\nassert longest_consecutive([]) == 0\n",
        "def longest_consecutive(nums):\n    s = set(nums)\n    best = 0\n    for x in s:\n        if x - 1 not in s:\n            y = x\n            while y in s: y += 1\n            best = max(best, y - x)\n    return best\n",
    ),
    (
        "decode_ways",
        "num_decodings",
        "Write `def num_decodings(s: str) -> int:` returning the number of ways to decode a digit string where `'1'..'26'` map to `'A'..'Z'`.",
        "assert num_decodings('12') == 2\nassert num_decodings('226') == 3\nassert num_decodings('06') == 0\nassert num_decodings('10') == 1\n",
        "def num_decodings(s):\n    if not s or s[0] == '0': return 0\n    a, b = 1, 1\n    for i in range(1, len(s)):\n        cur = 0\n        if s[i] != '0': cur += b\n        if 10 <= int(s[i - 1 : i + 1]) <= 26: cur += a\n        a, b = b, cur\n    return b\n",
    ),
    (
        "word_ladder_len",
        "word_ladder_length",
        "Write `def word_ladder_length(begin: str, end: str, word_list: list[str]) -> int:` returning the number of words in the shortest single-letter transformation sequence from `begin` to `end` using `word_list`, or `0` if impossible.",
        "assert word_ladder_length('hit', 'cog', ['hot','dot','dog','lot','log','cog']) == 5\nassert word_ladder_length('hit', 'cog', ['hot','dot','dog','lot','log']) == 0\n",
        "def word_ladder_length(begin, end, word_list):\n    ws = set(word_list)\n    if end not in ws: return 0\n    q = collections.deque([(begin, 1)])\n    while q:\n        w, d = q.popleft()\n        if w == end: return d\n        for i in range(len(w)):\n            for c in string.ascii_lowercase:\n                nw = w[:i] + c + w[i+1:]\n                if nw in ws:\n                    ws.remove(nw)\n                    q.append((nw, d + 1))\n    return 0\n",
    ),
    (
        "interval_min_rooms",
        "min_meeting_rooms",
        "Write `def min_meeting_rooms(intervals: list[tuple[int, int]]) -> int:` returning the minimum number of rooms needed for half-open meetings `[start, end)` (a meeting ending at `t` does not conflict with one starting at `t`).",
        "assert min_meeting_rooms([(0,30),(5,10),(15,20)]) == 2\nassert min_meeting_rooms([(7,10),(2,4)]) == 1\nassert min_meeting_rooms([(1,5),(5,10),(10,15)]) == 1\nassert min_meeting_rooms([]) == 0\n",
        "def min_meeting_rooms(intervals):\n    events = []\n    for s, e in intervals:\n        events.append((s, 1)); events.append((e, -1))\n    cur = best = 0\n    for _, delta in sorted(events):\n        cur += delta\n        best = max(best, cur)\n    return best\n",
    ),
    (
        "parse_csv_line",
        "parse_csv_line",
        "Write `def parse_csv_line(line: str) -> list[str]:` parsing one RFC-4180 CSV line supporting double-quoted fields, commas inside quotes, and escaped quotes `\"\"` inside quoted fields.",
        "assert parse_csv_line('a,b,c') == ['a', 'b', 'c']\nassert parse_csv_line('\"hello, world\",42,\"a\"\"b\"') == ['hello, world', '42', 'a\"b']\nassert parse_csv_line(',a,') == ['', 'a', '']\n",
        "def parse_csv_line(line):\n    out, buf, in_q, i = [], [], False, 0\n    while i < len(line):\n        ch = line[i]\n        if in_q:\n            if ch == '\"':\n                if i + 1 < len(line) and line[i + 1] == '\"':\n                    buf.append('\"'); i += 1\n                else:\n                    in_q = False\n            else:\n                buf.append(ch)\n        else:\n            if ch == '\"': in_q = True\n            elif ch == ',': out.append(''.join(buf)); buf = []\n            else: buf.append(ch)\n        i += 1\n    out.append(''.join(buf))\n    return out\n",
    ),
    (
        "find_median_stream",
        "running_medians",
        "Write `def running_medians(nums: list[int]) -> list[float]:` returning the running median after inserting each element of `nums` one by one.",
        "assert running_medians([2, 1, 5, 7, 2, 0, 5]) == [2.0, 1.5, 2.0, 3.5, 2.0, 2.0, 2.0]\nassert running_medians([10]) == [10.0]\nassert running_medians([]) == []\n",
        "def running_medians(nums):\n    lo, hi, out = [], [], []\n    for x in nums:\n        heapq.heappush(lo, -x)\n        heapq.heappush(hi, -heapq.heappop(lo))\n        if len(hi) > len(lo): heapq.heappush(lo, -heapq.heappop(hi))\n        out.append(float(-lo[0]) if len(lo) > len(hi) else (-lo[0] + hi[0]) / 2.0)\n    return out\n",
    ),
]


def _extract_mbpp_entry_point(code: str) -> Optional[str]:
    m = re.search(r"def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", code)
    return m.group(1) if m else None


def _extract_mbpp_signature(code: str) -> Optional[str]:
    m = re.search(r"(def\s+[a-zA-Z_][a-zA-Z0-9_]*\s*\([^)]*\)\s*(?:->[^:]+)?\s*:)", code)
    return m.group(1) if m else None


def load_python_tasks(
    n: int,
    seed: int,
    source: str = "auto",
    offline: bool = False,
) -> List[EvalItem]:
    if n <= 0:
        return []
    items: List[EvalItem] = []

    if not offline and source in ("auto", "humaneval"):
        try:
            from datasets import load_dataset  # type: ignore

            ds = load_dataset("openai/openai_humaneval", split="test")
            total = len(ds)
            rng = random.Random(seed + 303)
            indices = sorted(rng.sample(range(total), min(n, total)))
            for idx in indices:
                row = ds[idx]
                ep = str(row["entry_point"]).strip()
                raw_prompt = str(row["prompt"]).rstrip()
                test_src = str(row["test"]).rstrip() + f"\n\ncheck({ep})\n"
                prompt = (
                    "Complete the following Python function accurately. "
                    "Return a complete, self-contained implementation (including any needed imports) "
                    "inside a single ```python ... ``` code block.\n\n"
                    f"```python\n{raw_prompt}\n```"
                )
                items.append(
                    EvalItem(
                        id=f"humaneval_{idx:03d}_{ep}",
                        suite="python",
                        category="code",
                        source="openai/openai_humaneval:test",
                        prompt=prompt,
                        entry_point=ep,
                        test_code=test_src,
                        max_new_tokens=DEFAULT_MAX_NEW_TOKENS["python"],
                    )
                )
            return items
        except Exception as exc:
            if source == "humaneval":
                print(f"[eval_suite] WARNING: Could not load HumanEval ({exc}); falling back.", file=sys.stderr)

    if not offline and source in ("auto", "mbpp"):
        try:
            from datasets import load_dataset  # type: ignore

            ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
            total = len(ds)
            rng = random.Random(seed + 304)
            indices = sorted(rng.sample(range(total), min(n, total)))
            for idx in indices:
                row = ds[idx]
                desc = str(row.get("prompt") or row.get("text") or "").strip()
                ref_code = str(row.get("code") or "")
                ep = _extract_mbpp_entry_point(ref_code)
                sig = _extract_mbpp_signature(ref_code)
                imports = "\n".join(row.get("test_imports") or [])
                tests = "\n".join(row.get("test_list") or [])
                test_src = (imports + "\n" if imports else "") + tests + "\n"
                sig_hint = f"\nUse this exact function signature: `{sig}`" if sig else ""
                prompt = (
                    f"{desc}{sig_hint}\n\n"
                    "Return a clean, self-contained implementation inside a single ```python ... ``` code block."
                )
                items.append(
                    EvalItem(
                        id=f"mbpp_{idx:03d}_{ep or 'fn'}",
                        suite="python",
                        category="code",
                        source="mbpp:sanitized:test",
                        prompt=prompt,
                        entry_point=ep,
                        test_code=test_src,
                        max_new_tokens=DEFAULT_MAX_NEW_TOKENS["python"],
                    )
                )
            return items
        except Exception as exc:
            print(f"[eval_suite] WARNING: Could not load MBPP ({exc}); using built-in 50-problem Python suite.", file=sys.stderr)

    # Built-in 50-problem self-contained Python suite
    rng = random.Random(seed + 305)
    pool = list(BUILTIN_PYTHON_50)
    if n < len(pool):
        pool = rng.sample(pool, n)
    for idx, (slug, ep, spec, test_src, ref_sol) in enumerate(pool[:n]):
        prompt = (
            f"{spec}\n\n"
            "Return a clean, self-contained implementation inside a single ```python ... ``` code block."
        )
        items.append(
            EvalItem(
                id=f"py_builtin_{idx:02d}_{slug}",
                suite="python",
                category="code",
                source="builtin_python_50",
                prompt=prompt,
                entry_point=ep,
                test_code=test_src,
                reference_solution=ref_sol,
                max_new_tokens=DEFAULT_MAX_NEW_TOKENS["python"],
            )
        )
    return items


# ---------------------------------------------------------------------------
# Suite 4: Execution-Verified Rust (10 self-contained algorithmic tasks)
# ---------------------------------------------------------------------------
# Format: (slug, entry_point, prompt, rust_tests_body, reference_solution)
BUILTIN_RUST_10: List[Tuple[str, str, str, str, str]] = [
    (
        "directed_cycle_dfs",
        "has_cycle",
        (
            "Write a self-contained Rust function using `std` only:\n"
            "```rust\n"
            "pub fn has_cycle(n: usize, edges: &[(usize, usize)]) -> bool\n"
            "```\n"
            "that determines whether a directed graph with vertices `0..n` and directed edges `(u, v)` "
            "contains a directed cycle, using 3-color DFS (Unvisited / Visiting / Visited). "
            "Return the complete implementation inside a single ```rust ... ``` code block."
        ),
        """
    #[test]
    fn test_empty_and_single() {
        assert!(!has_cycle(0, &[]));
        assert!(!has_cycle(1, &[]));
        assert!(has_cycle(1, &[(0, 0)]));
    }

    #[test]
    fn test_diamond_dag_no_cycle() {
        // Shared descendant (diamond) MUST NOT be misclassified as a cycle!
        assert!(!has_cycle(4, &[(0, 1), (0, 2), (1, 3), (2, 3)]));
        assert!(!has_cycle(5, &[(0, 1), (1, 2), (2, 3), (0, 3), (4, 1)]));
    }

    #[test]
    fn test_cycles_and_disconnected() {
        assert!(has_cycle(2, &[(0, 1), (1, 0)]));
        assert!(has_cycle(4, &[(0, 1), (1, 2), (2, 3), (3, 1)]));
        // Cycle only in disconnected second component
        assert!(has_cycle(6, &[(0, 1), (1, 2), (3, 4), (4, 5), (5, 3)]));
    }
""",
        """
pub fn has_cycle(n: usize, edges: &[(usize, usize)]) -> bool {
    let mut adj = vec![Vec::new(); n];
    for &(u, v) in edges {
        if u < n && v < n {
            adj[u].push(v);
        }
    }
    // 0 = unvisited, 1 = visiting, 2 = visited
    let mut color = vec![0u8; n];
    fn dfs(u: usize, adj: &[Vec<usize>], color: &mut [u8]) -> bool {
        color[u] = 1;
        for &v in &adj[u] {
            if color[v] == 1 {
                return true;
            }
            if color[v] == 0 && dfs(v, adj, color) {
                return true;
            }
        }
        color[u] = 2;
        false
    }
    for i in 0..n {
        if color[i] == 0 && dfs(i, &adj, &mut color) {
            return true;
        }
    }
    false
}
""",
    ),
    (
        "kahn_topo_sort",
        "kahn_topo_sort",
        (
            "Write a self-contained Rust function using `std` only:\n"
            "```rust\n"
            "pub fn kahn_topo_sort(n: usize, edges: &[(usize, usize)]) -> Option<Vec<usize>>\n"
            "```\n"
            "that returns the lexicographically smallest topological ordering of directed graph `(0..n, edges)` "
            "using Kahn's algorithm with a min-heap (`BinaryHeap<Reverse<usize>>`), or `None` if a cycle exists. "
            "Return the complete implementation inside a single ```rust ... ``` code block."
        ),
        """
    #[test]
    fn test_kahn_dag() {
        assert_eq!(kahn_topo_sort(4, &[(0, 2), (1, 2), (2, 3)]), Some(vec![0, 1, 2, 3]));
        assert_eq!(kahn_topo_sort(4, &[(3, 1), (2, 0)]), Some(vec![2, 0, 3, 1]));
        assert_eq!(kahn_topo_sort(0, &[]), Some(vec![]));
    }

    #[test]
    fn test_kahn_cycle() {
        assert_eq!(kahn_topo_sort(3, &[(0, 1), (1, 2), (2, 0)]), None);
        assert_eq!(kahn_topo_sort(2, &[(1, 1)]), None);
    }
""",
        """
use std::cmp::Reverse;
use std::collections::BinaryHeap;

pub fn kahn_topo_sort(n: usize, edges: &[(usize, usize)]) -> Option<Vec<usize>> {
    let mut adj = vec![Vec::new(); n];
    let mut indeg = vec![0usize; n];
    for &(u, v) in edges {
        adj[u].push(v);
        indeg[v] += 1;
    }
    let mut heap = BinaryHeap::new();
    for i in 0..n {
        if indeg[i] == 0 {
            heap.push(Reverse(i));
        }
    }
    let mut order = Vec::with_capacity(n);
    while let Some(Reverse(u)) = heap.pop() {
        order.push(u);
        for &v in &adj[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 {
                heap.push(Reverse(v));
            }
        }
    }
    if order.len() == n { Some(order) } else { None }
}
""",
    ),
    (
        "dijkstra_shortest_paths",
        "dijkstra_shortest_paths",
        (
            "Write a self-contained Rust function using `std` only:\n"
            "```rust\n"
            "pub fn dijkstra_shortest_paths(n: usize, edges: &[(usize, usize, u64)], src: usize) -> Vec<Option<u64>>\n"
            "```\n"
            "that computes shortest path distances from `src` to every node `0..n` in a directed graph with "
            "non-negative edge weights `(u, v, w)`, returning `None` for unreachable nodes. "
            "Return the complete implementation inside a single ```rust ... ``` code block."
        ),
        """
    #[test]
    fn test_dijkstra_basic() {
        let edges = [(0, 1, 4), (0, 2, 1), (2, 1, 2), (1, 3, 1), (2, 3, 5)];
        assert_eq!(dijkstra_shortest_paths(5, &edges, 0), vec![Some(0), Some(3), Some(1), Some(4), None]);
    }

    #[test]
    fn test_dijkstra_parallel_and_zero() {
        let edges = [(0, 1, 10), (0, 1, 2), (1, 2, 0)];
        assert_eq!(dijkstra_shortest_paths(3, &edges, 0), vec![Some(0), Some(2), Some(2)]);
    }
""",
        """
use std::cmp::Reverse;
use std::collections::BinaryHeap;

pub fn dijkstra_shortest_paths(n: usize, edges: &[(usize, usize, u64)], src: usize) -> Vec<Option<u64>> {
    let mut adj = vec![Vec::new(); n];
    for &(u, v, w) in edges {
        adj[u].push((v, w));
    }
    let mut dist = vec![None; n];
    if src >= n {
        return dist;
    }
    dist[src] = Some(0);
    let mut pq = BinaryHeap::new();
    pq.push(Reverse((0u64, src)));
    while let Some(Reverse((d, u))) = pq.pop() {
        if dist[u].map_or(true, |cur| d > cur) {
            continue;
        }
        for &(v, w) in &adj[u] {
            let nd = d.saturating_add(w);
            if dist[v].map_or(true, |cur| nd < cur) {
                dist[v] = Some(nd);
                pq.push(Reverse((nd, v)));
            }
        }
    }
    dist
}
""",
    ),
    (
        "edit_distance_unicode",
        "edit_distance",
        (
            "Write a self-contained Rust function using `std` only:\n"
            "```rust\n"
            "pub fn edit_distance(a: &str, b: &str) -> usize\n"
            "```\n"
            "computing the Levenshtein edit distance over Unicode scalar values (`chars()`). "
            "Return the complete implementation inside a single ```rust ... ``` code block."
        ),
        """
    #[test]
    fn test_edit_distance() {
        assert_eq!(edit_distance("kitten", "sitting"), 3);
        assert_eq!(edit_distance("", "rust"), 4);
        assert_eq!(edit_distance("same", "same"), 0);
        assert_eq!(edit_distance("café", "cafe"), 1);
    }
""",
        """
pub fn edit_distance(a: &str, b: &str) -> usize {
    let av: Vec<char> = a.chars().collect();
    let bv: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=bv.len()).collect();
    for (i, &ca) in av.iter().enumerate() {
        let mut cur = vec![0; bv.len() + 1];
        cur[0] = i + 1;
        for (j, &cb) in bv.iter().enumerate() {
            cur[j + 1] = if ca == cb {
                prev[j]
            } else {
                1 + prev[j + 1].min(cur[j]).min(prev[j])
            };
        }
        prev = cur;
    }
    prev[bv.len()]
}
""",
    ),
    (
        "longest_valid_parens",
        "longest_valid_parens",
        (
            "Write a self-contained Rust function using `std` only:\n"
            "```rust\n"
            "pub fn longest_valid_parens(s: &str) -> usize\n"
            "```\n"
            "returning the length of the longest contiguous well-formed parentheses substring in `s`. "
            "Return the complete implementation inside a single ```rust ... ``` code block."
        ),
        """
    #[test]
    fn test_valid_parens() {
        assert_eq!(longest_valid_parens("(()"), 2);
        assert_eq!(longest_valid_parens(")()())"), 4);
        assert_eq!(longest_valid_parens(""), 0);
        assert_eq!(longest_valid_parens("()(())"), 6);
        assert_eq!(longest_valid_parens("((()()"), 4);
    }
""",
        """
pub fn longest_valid_parens(s: &str) -> usize {
    let mut stack: Vec<isize> = vec![-1];
    let mut best = 0usize;
    for (i, b) in s.bytes().enumerate() {
        if b == b'(' {
            stack.push(i as isize);
        } else {
            stack.pop();
            if stack.is_empty() {
                stack.push(i as isize);
            } else {
                let len = (i as isize - *stack.last().unwrap()) as usize;
                if len > best {
                    best = len;
                }
            }
        }
    }
    best
}
""",
    ),
    (
        "rpn_eval",
        "rpn_eval",
        (
            "Write a self-contained Rust function using `std` only:\n"
            "```rust\n"
            "pub fn rpn_eval(expr: &str) -> Result<i64, &'static str>\n"
            "```\n"
            "evaluating whitespace-separated Reverse Polish Notation supporting `+`, `-`, `*`, `/` "
            "(truncating toward zero). Return `Err(...)` on empty input, division by zero, stack underflow, "
            "extra leftover operands, or invalid tokens. "
            "Return the complete implementation inside a single ```rust ... ``` code block."
        ),
        """
    #[test]
    fn test_rpn_ok() {
        assert_eq!(rpn_eval("3 4 + 2 *"), Ok(14));
        assert_eq!(rpn_eval("10 3 /"), Ok(3));
        assert_eq!(rpn_eval("-7 2 /"), Ok(-3));
        assert_eq!(rpn_eval("42"), Ok(42));
    }

    #[test]
    fn test_rpn_err() {
        assert!(rpn_eval("").is_err());
        assert!(rpn_eval("5 0 /").is_err());
        assert!(rpn_eval("1 +").is_err());
        assert!(rpn_eval("1 2").is_err());
        assert!(rpn_eval("1 foo +").is_err());
    }
""",
        """
pub fn rpn_eval(expr: &str) -> Result<i64, &'static str> {
    let mut stack: Vec<i64> = Vec::new();
    for tok in expr.split_whitespace() {
        match tok {
            "+" | "-" | "*" | "/" => {
                let b = stack.pop().ok_or("underflow")?;
                let a = stack.pop().ok_or("underflow")?;
                let res = match tok {
                    "+" => a.checked_add(b).ok_or("overflow")?,
                    "-" => a.checked_sub(b).ok_or("overflow")?,
                    "*" => a.checked_mul(b).ok_or("overflow")?,
                    "/" => {
                        if b == 0 {
                            return Err("div_by_zero");
                        }
                        a.checked_div(b).ok_or("overflow")?
                    }
                    _ => unreachable!(),
                };
                stack.push(res);
            }
            _ => {
                let n = tok.parse::<i64>().map_err(|_| "invalid_token")?;
                stack.push(n);
            }
        }
    }
    if stack.len() == 1 {
        Ok(stack[0])
    } else {
        Err("invalid_arity")
    }
}
""",
    ),
    (
        "rle_codec",
        "rle_encode",
        (
            "Write two self-contained Rust functions using `std` only:\n"
            "```rust\n"
            "pub fn rle_encode(data: &[u8]) -> Vec<(u8, usize)>\n"
            "pub fn rle_decode(runs: &[(u8, usize)]) -> Vec<u8>\n"
            "```\n"
            "implementing lossless run-length encoding and decoding for byte slices. "
            "Return the complete implementation inside a single ```rust ... ``` code block."
        ),
        """
    #[test]
    fn test_rle_roundtrip() {
        assert_eq!(rle_encode(b""), vec![]);
        assert_eq!(rle_decode(&[]), Vec::<u8>::new());
        let enc = rle_encode(b"aaabbccccaa");
        assert_eq!(enc, vec![(b'a', 3), (b'b', 2), (b'c', 4), (b'a', 2)]);
        assert_eq!(rle_decode(&enc), b"aaabbccccaa".to_vec());
    }
""",
        """
pub fn rle_encode(data: &[u8]) -> Vec<(u8, usize)> {
    let mut out: Vec<(u8, usize)> = Vec::new();
    for &b in data {
        if let Some(last) = out.last_mut() {
            if last.0 == b {
                last.1 += 1;
                continue;
            }
        }
        out.push((b, 1));
    }
    out
}

pub fn rle_decode(runs: &[(u8, usize)]) -> Vec<u8> {
    let total: usize = runs.iter().map(|&(_, c)| c).sum();
    let mut out = Vec::with_capacity(total);
    for &(b, c) in runs {
        out.extend(std::iter::repeat(b).take(c));
    }
    out
}
""",
    ),
    (
        "prefix_trie",
        "PrefixTrie",
        (
            "Write a self-contained Rust struct `PrefixTrie` using `std` only with methods:\n"
            "```rust\n"
            "pub struct PrefixTrie { ... }\n"
            "impl PrefixTrie {\n"
            "    pub fn new() -> Self\n"
            "    pub fn insert(&mut self, word: &str)\n"
            "    pub fn contains(&self, word: &str) -> bool\n"
            "    pub fn count_prefix(&self, prefix: &str) -> usize\n"
            "}\n"
            "```\n"
            "where `count_prefix` returns the number of *distinct* inserted words starting with `prefix` "
            "(inserting the same word twice must not double-count it). "
            "Return the complete implementation inside a single ```rust ... ``` code block."
        ),
        """
    #[test]
    fn test_prefix_trie() {
        let mut t = PrefixTrie::new();
        t.insert("apple");
        t.insert("app");
        t.insert("app"); // duplicate must not double-count
        t.insert("application");
        t.insert("banana");
        assert!(t.contains("app"));
        assert!(t.contains("apple"));
        assert!(!t.contains("appl"));
        assert_eq!(t.count_prefix("app"), 3);
        assert_eq!(t.count_prefix("ban"), 1);
        assert_eq!(t.count_prefix("cat"), 0);
        assert_eq!(t.count_prefix(""), 4);
    }
""",
        """
use std::collections::HashMap;

#[derive(Default)]
struct TrieNode {
    children: HashMap<char, TrieNode>,
    is_end: bool,
    subtree_words: usize,
}

pub struct PrefixTrie {
    root: TrieNode,
}

impl PrefixTrie {
    pub fn new() -> Self {
        Self { root: TrieNode::default() }
    }

    pub fn insert(&mut self, word: &str) {
        if self.contains(word) {
            return;
        }
        let mut cur = &mut self.root;
        cur.subtree_words += 1;
        for ch in word.chars() {
            cur = cur.children.entry(ch).or_default();
            cur.subtree_words += 1;
        }
        cur.is_end = true;
    }

    pub fn contains(&self, word: &str) -> bool {
        let mut cur = &self.root;
        for ch in word.chars() {
            match cur.children.get(&ch) {
                Some(nxt) => cur = nxt,
                None => return false,
            }
        }
        cur.is_end
    }

    pub fn count_prefix(&self, prefix: &str) -> usize {
        let mut cur = &self.root;
        for ch in prefix.chars() {
            match cur.children.get(&ch) {
                Some(nxt) => cur = nxt,
                None => return 0,
            }
        }
        cur.subtree_words
    }
}
""",
    ),
    (
        "max_subarray_sum",
        "max_subarray_sum",
        (
            "Write a self-contained Rust function using `std` only:\n"
            "```rust\n"
            "pub fn max_subarray_sum(nums: &[i64]) -> Option<i64>\n"
            "```\n"
            "computing the maximum contiguous non-empty subarray sum (Kadane's algorithm), returning `None` "
            "for an empty slice and handling all-negative slices accurately. "
            "Return the complete implementation inside a single ```rust ... ``` code block."
        ),
        """
    #[test]
    fn test_kadane() {
        assert_eq!(max_subarray_sum(&[]), None);
        assert_eq!(max_subarray_sum(&[-2, 1, -3, 4, -1, 2, 1, -5, 4]), Some(6));
        assert_eq!(max_subarray_sum(&[-8, -3, -6, -2, -5]), Some(-2));
        assert_eq!(max_subarray_sum(&[5]), Some(5));
    }
""",
        """
pub fn max_subarray_sum(nums: &[i64]) -> Option<i64> {
    let mut iter = nums.iter().copied();
    let first = iter.next()?;
    let mut cur = first;
    let mut best = first;
    for x in iter {
        cur = x.max(cur + x);
        best = best.max(cur);
    }
    Some(best)
}
""",
    ),
    (
        "interval_intersection",
        "interval_intersection",
        (
            "Write a self-contained Rust function using `std` only:\n"
            "```rust\n"
            "pub fn interval_intersection(a: &[(i64, i64)], b: &[(i64, i64)]) -> Vec<(i64, i64)>\n"
            "```\n"
            "computing the intersection of two sorted lists of disjoint closed intervals `[start, end]` "
            "in O(a.len() + b.len()) time (including single-point touching intersections like `(5, 5)`). "
            "Return the complete implementation inside a single ```rust ... ``` code block."
        ),
        """
    #[test]
    fn test_interval_intersection() {
        let a = [(0, 2), (5, 10), (13, 23), (24, 25)];
        let b = [(1, 5), (8, 12), (15, 24), (25, 26)];
        assert_eq!(
            interval_intersection(&a, &b),
            vec![(1, 2), (5, 5), (8, 10), (15, 23), (24, 24), (25, 25)]
        );
        assert_eq!(interval_intersection(&[], &b), vec![]);
        assert_eq!(interval_intersection(&[(1, 2)], &[(3, 4)]), vec![]);
    }
""",
        """
pub fn interval_intersection(a: &[(i64, i64)], b: &[(i64, i64)]) -> Vec<(i64, i64)> {
    let (mut i, mut j) = (0, 0);
    let mut out = Vec::new();
    while i < a.len() && j < b.len() {
        let lo = a[i].0.max(b[j].0);
        let hi = a[i].1.min(b[j].1);
        if lo <= hi {
            out.push((lo, hi));
        }
        if a[i].1 < b[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}
""",
    ),
]


def load_rust_tasks(n: int) -> List[EvalItem]:
    if n <= 0:
        return []
    items: List[EvalItem] = []
    for idx, (slug, ep, prompt, tests, ref_sol) in enumerate(BUILTIN_RUST_10[:n]):
        items.append(
            EvalItem(
                id=f"rust_{idx:02d}_{slug}",
                suite="rust",
                category="code",
                source="builtin_rust_10",
                prompt=prompt,
                entry_point=ep,
                test_code=tests,
                reference_solution=ref_sol,
                max_new_tokens=DEFAULT_MAX_NEW_TOKENS["rust"],
            )
        )
    return items


# ---------------------------------------------------------------------------
# Suite 5: Instruction Following, Muse CoT Cleanliness & Anti-Repetition (30)
# ---------------------------------------------------------------------------
def _extract_json_payload(answer: str) -> Tuple[Optional[Any], Optional[str]]:
    text = answer.strip()
    m = re.search(r"```(?:json)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    raw = m.group(1).strip() if m else text
    try:
        return json.loads(raw), None
    except Exception as exc:
        return None, f"invalid_json({exc})"


def _count_words(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9'-]+", text))


def _count_sentences(text: str) -> int:
    clean = re.sub(r"\s+", " ", text.strip())
    if not clean:
        return 0
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if s.strip()]
    return len(sents)


def verify_instruction_constraint(answer: str, verifier_id: str, args: Dict[str, Any]) -> Tuple[bool, str]:
    """Deterministic programmatic constraint verifier for all 30 instruction prompts."""
    text = (answer or "").strip()
    if not text:
        return False, "empty_answer"

    if verifier_id == "exact_bullets":
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        bullets = [ln for ln in lines if re.match(r"^-\s+\S", ln)]
        want = int(args["count"])
        if len(bullets) != want:
            return False, f"bullet_count(got={len(bullets)},want={want})"
        if args.get("bullets_only", True) and len(lines) != want:
            return False, f"extra_non_bullet_lines(total={len(lines)},want={want})"
        max_w = args.get("max_words_per_bullet")
        if max_w is not None:
            for idx, b in enumerate(bullets, 1):
                wc = _count_words(b[1:])
                if wc > int(max_w):
                    return False, f"bullet_{idx}_too_long({wc}>{max_w})"
        min_w = args.get("min_words_per_bullet")
        if min_w is not None:
            for idx, b in enumerate(bullets, 1):
                wc = _count_words(b[1:])
                if wc < int(min_w):
                    return False, f"bullet_{idx}_too_short({wc}<{min_w})"
        return True, "ok"

    if verifier_id == "exact_numbered":
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        want = int(args["count"])
        if len(lines) != want:
            return False, f"numbered_line_count(got={len(lines)},want={want})"
        for i, ln in enumerate(lines, 1):
            if not re.match(rf"^{i}\.\s+\S", ln):
                return False, f"line_{i}_missing_prefix('{i}. ')"
        max_w = args.get("max_words_per_item")
        if max_w is not None:
            for i, ln in enumerate(lines, 1):
                wc = _count_words(re.sub(r"^\d+\.\s*", "", ln))
                if wc > int(max_w):
                    return False, f"item_{i}_too_long({wc}>{max_w})"
        return True, "ok"

    if verifier_id == "json_schema":
        # If strict_raw, disallow prose outside JSON/code fence
        if args.get("no_prose", True):
            stripped = re.sub(r"```(?:json)?\s*\n.*?```", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
            if "```" in text and stripped:
                return False, "extra_prose_outside_json_fence"
        obj, err = _extract_json_payload(text)
        if err is not None:
            return False, err
        req_type = args.get("root_type", "object")
        if req_type == "object" and not isinstance(obj, dict):
            return False, f"expected_json_object(got={type(obj).__name__})"
        if req_type == "array" and not isinstance(obj, list):
            return False, f"expected_json_array(got={type(obj).__name__})"

        if isinstance(obj, dict):
            req_keys = set(args.get("required_keys", []))
            missing = sorted(req_keys - set(obj.keys()))
            if missing:
                return False, f"missing_keys({','.join(missing)})"
            if args.get("exact_keys", False) and set(obj.keys()) != req_keys:
                extra = sorted(set(obj.keys()) - req_keys)
                return False, f"extra_keys({','.join(extra)})"
            for k, tname in (args.get("key_types") or {}).items():
                val = obj.get(k)
                type_map = {"str": str, "int": int, "float": (int, float), "bool": bool, "list": list, "dict": dict}
                expected_t = type_map[tname]
                if tname == "int" and isinstance(val, bool):
                    return False, f"key_{k}_bool_not_int"
                if not isinstance(val, expected_t):
                    return False, f"key_{k}_type(got={type(val).__name__},want={tname})"
            for k, want_len in (args.get("list_lengths") or {}).items():
                if not isinstance(obj.get(k), list) or len(obj[k]) != int(want_len):
                    return False, f"key_{k}_len(got={len(obj.get(k, [])) if isinstance(obj.get(k), list) else 'na'},want={want_len})"
        elif isinstance(obj, list):
            want_len = args.get("array_length")
            if want_len is not None and len(obj) != int(want_len):
                return False, f"array_len(got={len(obj)},want={want_len})"
            item_keys = set(args.get("item_keys", []))
            if item_keys:
                for idx, el in enumerate(obj):
                    if not isinstance(el, dict) or not item_keys.issubset(el.keys()):
                        return False, f"item_{idx}_missing_keys"
        return True, "ok"

    if verifier_id == "word_and_sentence_limit":
        wc = _count_words(text)
        sc = _count_sentences(text)
        if "max_words" in args and wc > int(args["max_words"]):
            return False, f"too_many_words({wc}>{args['max_words']})"
        if "min_words" in args and wc < int(args["min_words"]):
            return False, f"too_few_words({wc}<{args['min_words']})"
        if "exact_sentences" in args and sc != int(args["exact_sentences"]):
            return False, f"sentence_count(got={sc},want={args['exact_sentences']})"
        if "max_sentences" in args and sc > int(args["max_sentences"]):
            return False, f"too_many_sentences({sc}>{args['max_sentences']})"
        return True, "ok"

    if verifier_id == "forbidden_words":
        low = text.lower()
        for w in args.get("forbidden", []):
            if re.search(rf"\b{re.escape(w.lower())}\b", low):
                return False, f"used_forbidden_word('{w}')"
        wc = _count_words(text)
        if "min_words" in args and wc < int(args["min_words"]):
            return False, f"too_short({wc}<{args['min_words']})"
        if "max_words" in args and wc > int(args["max_words"]):
            return False, f"too_long({wc}>{args['max_words']})"
        return True, "ok"

    if verifier_id == "required_headings":
        headings = args["headings"]
        positions: List[int] = []
        for h in headings:
            m = re.search(rf"^{re.escape(h)}\s*$", text, flags=re.MULTILINE)
            if not m:
                return False, f"missing_heading('{h}')"
            positions.append(m.start())
        if positions != sorted(positions):
            return False, "headings_out_of_order"
        if "max_words" in args and _count_words(text) > int(args["max_words"]):
            return False, f"too_many_words({_count_words(text)}>{args['max_words']})"
        return True, "ok"

    if verifier_id == "markdown_table":
        lines = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("|") and ln.strip().endswith("|")]
        if len(lines) < 3:
            return False, "missing_markdown_table"
        cols = int(args["columns"])
        rows = int(args["data_rows"])
        header_cells = [c.strip() for c in lines[0].strip("|").split("|")]
        if len(header_cells) != cols:
            return False, f"column_count(got={len(header_cells)},want={cols})"
        if not re.fullmatch(r"[\s|:\-]+", lines[1]):
            return False, "missing_separator_row"
        data_lines = lines[2:]
        if len(data_lines) != rows:
            return False, f"data_row_count(got={len(data_lines)},want={rows})"
        for idx, dl in enumerate(data_lines, 1):
            cells = [c.strip() for c in dl.strip("|").split("|")]
            if len(cells) != cols or any(not c for c in cells):
                return False, f"row_{idx}_bad_columns(got={len(cells)},want={cols})"
        return True, "ok"

    if verifier_id == "csv_exact":
        raw = text
        m = re.search(r"```(?:csv)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
        if m:
            raw = m.group(1).strip()
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        want_hdr = args["header"]
        want_rows = int(args["data_rows"])
        if not lines or lines[0].replace(" ", "").lower() != want_hdr.replace(" ", "").lower():
            return False, f"bad_csv_header(got={lines[0] if lines else ''})"
        if len(lines) - 1 != want_rows:
            return False, f"csv_row_count(got={len(lines) - 1},want={want_rows})"
        ncols = len(want_hdr.split(","))
        for idx, ln in enumerate(lines[1:], 1):
            if len(ln.split(",")) != ncols:
                return False, f"csv_row_{idx}_bad_cols"
        return True, "ok"

    if verifier_id == "exact_lines_and_prefix":
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        want = int(args["lines"])
        if len(lines) != want:
            return False, f"line_count(got={len(lines)},want={want})"
        prefixes = args.get("line_prefixes")
        if prefixes:
            for idx, (ln, pref) in enumerate(zip(lines, prefixes), 1):
                if not ln.startswith(pref):
                    return False, f"line_{idx}_missing_prefix('{pref}')"
        return True, "ok"

    if verifier_id == "required_keywords_and_bounds":
        low = text.lower()
        for kw in args.get("keywords", []):
            if kw.lower() not in low:
                return False, f"missing_keyword('{kw}')"
        wc = _count_words(text)
        if "max_words" in args and wc > int(args["max_words"]):
            return False, f"too_many_words({wc}>{args['max_words']})"
        if "min_words" in args and wc < int(args["min_words"]):
            return False, f"too_few_words({wc}<{args['min_words']})"
        if "exact_paragraphs" in args:
            paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
            if len(paras) != int(args["exact_paragraphs"]):
                return False, f"paragraph_count(got={len(paras)},want={args['exact_paragraphs']})"
        return True, "ok"

    if verifier_id == "case_and_delimiters":
        if args.get("all_uppercase") and text != text.upper():
            return False, "not_all_uppercase"
        if "must_start" in args and not text.startswith(args["must_start"]):
            return False, f"must_start_with('{args['must_start']}')"
        if "must_end" in args and not text.endswith(args["must_end"]):
            return False, f"must_end_with('{args['must_end']}')"
        if "max_words" in args and _count_words(text) > int(args["max_words"]):
            return False, f"too_many_words({_count_words(text)}>{args['max_words']})"
        if "min_words" in args and _count_words(text) < int(args["min_words"]):
            return False, f"too_few_words({_count_words(text)}<{args['min_words']})"
        return True, "ok"

    return False, f"unknown_verifier({verifier_id})"


# 30 diverse instruction-following + CoT + anti-repetition prompts
BUILTIN_INSTRUCTION_30: List[Tuple[str, str, str, Dict[str, Any]]] = [
    # --- Exact bullet counts + Anti-repetition systems prompts (incl. OS paging!) ---
    (
        "vm_5_bullets",
        "Explain 5 distinct mechanisms in modern virtual memory management (TLB, page tables, demand paging, copy-on-write, and huge pages). Output ONLY 5 bullet points starting with `- `, each at most 20 words, with no intro or outro.",
        "exact_bullets",
        {"count": 5, "bullets_only": True, "max_words_per_bullet": 20, "min_words_per_bullet": 5},
    ),
    (
        "os_sched_5_bullets",
        "Contrast 5 distinct CPU scheduling policies (FIFO, Round-Robin, SJF, MLFQ, and CFS). Output ONLY 5 bullet points starting with `- `, each at most 18 words, with no title or closing text.",
        "exact_bullets",
        {"count": 5, "bullets_only": True, "max_words_per_bullet": 18, "min_words_per_bullet": 5},
    ),
    (
        "gpu_mem_4_bullets",
        "Describe 4 distinct levels of the GPU memory hierarchy (registers, shared memory/SRAM, L2 cache, and HBM/DRAM). Output ONLY 4 bullet points starting with `- `, each between 6 and 20 words.",
        "exact_bullets",
        {"count": 4, "bullets_only": True, "min_words_per_bullet": 6, "max_words_per_bullet": 20},
    ),
    (
        "db_idx_5_bullets",
        "Summarize 5 distinct database index structures (B+ tree, hash index, LSM tree, GIN inverted index, and R-tree). Output ONLY 5 bullet points starting with `- `, each at most 20 words.",
        "exact_bullets",
        {"count": 5, "bullets_only": True, "max_words_per_bullet": 20, "min_words_per_bullet": 5},
    ),
    (
        "crypto_5_bullets",
        "Differentiate 5 distinct cryptographic primitives (AES-GCM, SHA-256, Ed25519, X25519, and Argon2id). Output ONLY 5 bullet points starting with `- `, each at most 18 words.",
        "exact_bullets",
        {"count": 5, "bullets_only": True, "max_words_per_bullet": 18, "min_words_per_bullet": 5},
    ),
    (
        "rust_ownership_3_bullets",
        "State the 3 core ownership rules in Rust. Output ONLY 3 bullet points starting with `- `, each at most 16 words, with no intro or outro.",
        "exact_bullets",
        {"count": 3, "bullets_only": True, "max_words_per_bullet": 16, "min_words_per_bullet": 4},
    ),
    # --- Strict numbered lists ---
    (
        "http_6_numbered",
        "Explain 6 distinct HTTP status codes (200, 204, 304, 401, 429, 503). Output ONLY a numbered list `1.` through `6.` (one per line, each at most 16 words, no extra text).",
        "exact_numbered",
        {"count": 6, "max_words_per_item": 16},
    ),
    (
        "incident_5_numbered",
        "Give a 5-step incident response checklist for a sudden 500 error spike in production. Output ONLY lines `1.` through `5.`, each at most 15 words.",
        "exact_numbered",
        {"count": 5, "max_words_per_item": 15},
    ),
    (
        "git_4_numbered",
        "List 4 steps to bisect a performance regression in Git. Output ONLY lines `1.` through `4.`, each at most 15 words.",
        "exact_numbered",
        {"count": 4, "max_words_per_item": 15},
    ),
    # --- Strict JSON schema adherence ---
    (
        "json_server_config",
        'Return ONLY valid JSON (no surrounding commentary) representing a web server config with exact keys `"host"` (string), `"port"` (integer), `"tls_enabled"` (boolean), and `"workers"` (integer).',
        "json_schema",
        {
            "root_type": "object",
            "required_keys": ["host", "port", "tls_enabled", "workers"],
            "exact_keys": True,
            "key_types": {"host": "str", "port": "int", "tls_enabled": "bool", "workers": "int"},
            "no_prose": True,
        },
    ),
    (
        "json_release_notes",
        'Return ONLY valid JSON (no extra prose) with exact keys `"version"` (string), `"breaking"` (boolean), and `"highlights"` (array of exactly 3 strings) describing a fictional v2.0 database engine release.',
        "json_schema",
        {
            "root_type": "object",
            "required_keys": ["version", "breaking", "highlights"],
            "exact_keys": True,
            "key_types": {"version": "str", "breaking": "bool", "highlights": "list"},
            "list_lengths": {"highlights": 3},
            "no_prose": True,
        },
    ),
    (
        "json_planet_array",
        'Return ONLY a valid JSON array of exactly 4 objects representing the 4 rocky planets of our solar system. Each object must have keys `"name"` and `"moons"`. No surrounding text.',
        "json_schema",
        {
            "root_type": "array",
            "array_length": 4,
            "item_keys": ["name", "moons"],
            "no_prose": True,
        },
    ),
    (
        "json_benchmark_entry",
        'Return ONLY valid JSON with exact keys `"model"` (string), `"quant"` (string), `"size_gb"` (number), `"passed"` (boolean), and `"tags"` (array of exactly 2 strings).',
        "json_schema",
        {
            "root_type": "object",
            "required_keys": ["model", "quant", "size_gb", "passed", "tags"],
            "exact_keys": True,
            "key_types": {"model": "str", "quant": "str", "size_gb": "float", "passed": "bool", "tags": "list"},
            "list_lengths": {"tags": 2},
            "no_prose": True,
        },
    ),
    (
        "json_task_graph",
        'Return ONLY a valid JSON array of exactly 3 build pipeline stages, each an object containing `"stage"`, `"command"`, and `"depends_on"`. No prose outside the JSON.',
        "json_schema",
        {
            "root_type": "array",
            "array_length": 3,
            "item_keys": ["stage", "command", "depends_on"],
            "no_prose": True,
        },
    ),
    # --- Exact sentence & word bounds ---
    (
        "three_sent_quicksort",
        "Explain how quicksort works and its worst-case pitfall in EXACTLY 3 sentences and at most 60 words total.",
        "word_and_sentence_limit",
        {"exact_sentences": 3, "max_words": 60, "min_words": 18},
    ),
    (
        "two_sent_dns",
        "Explain what a recursive DNS resolver does in EXACTLY 2 sentences and at most 40 words total.",
        "word_and_sentence_limit",
        {"exact_sentences": 2, "max_words": 40, "min_words": 12},
    ),
    (
        "four_sent_compilers",
        "Summarize the difference between ahead-of-time compilation and JIT compilation in EXACTLY 4 sentences and at most 80 words total.",
        "word_and_sentence_limit",
        {"exact_sentences": 4, "max_words": 80, "min_words": 24},
    ),
    (
        "one_sent_hash",
        "Define a cryptographic hash collision in EXACTLY 1 sentence of at most 25 words.",
        "word_and_sentence_limit",
        {"exact_sentences": 1, "max_words": 25, "min_words": 8},
    ),
    # --- Forbidden word constraints ---
    (
        "forbid_tcp_words",
        'Explain TCP congestion control in 30 to 70 words WITHOUT using the words "window" or "packet".',
        "forbidden_words",
        {"forbidden": ["window", "packet"], "min_words": 30, "max_words": 70},
    ),
    (
        "forbid_ml_words",
        'Explain overfitting in machine learning in 25 to 65 words WITHOUT using the words "memorize" or "noise".',
        "forbidden_words",
        {"forbidden": ["memorize", "noise"], "min_words": 25, "max_words": 65},
    ),
    (
        "forbid_cache_words",
        'Explain why CPU L1 caches improve performance in 25 to 65 words WITHOUT using the words "fast" or "slow".',
        "forbidden_words",
        {"forbidden": ["fast", "slow"], "min_words": 25, "max_words": 65},
    ),
    # --- Required exact headings in order ---
    (
        "headings_postmortem",
        "Write a brief outage summary (at most 120 words) using these exact Markdown headings in order on their own lines: `## Cause`, `## Impact`, and `## Fix`.",
        "required_headings",
        {"headings": ["## Cause", "## Impact", "## Fix"], "max_words": 120},
    ),
    (
        "headings_rfc",
        "Outline a proposal to add connection pooling to an API service (at most 120 words) using these exact Markdown headings in order: `## Goal`, `## Design`, and `## Risks`.",
        "required_headings",
        {"headings": ["## Goal", "## Design", "## Risks"], "max_words": 120},
    ),
    # --- Markdown tables ---
    (
        "table_sorting",
        "Output a Markdown table with 3 columns (`Algorithm | Average | Worst`) and EXACTLY 4 data rows comparing Merge Sort, Quicksort, Heapsort, and Insertion Sort.",
        "markdown_table",
        {"columns": 3, "data_rows": 4},
    ),
    (
        "table_protocols",
        "Output a Markdown table with 3 columns (`Protocol | Transport | Default Port`) and EXACTLY 3 data rows for HTTP, HTTPS, and SSH.",
        "markdown_table",
        {"columns": 3, "data_rows": 3},
    ),
    # --- Exact CSV ---
    (
        "csv_languages",
        "Output ONLY valid CSV (no extra commentary) with exact header `language,typing,paradigm` and EXACTLY 4 data rows for Rust, Python, Go, and C.",
        "csv_exact",
        {"header": "language,typing,paradigm", "data_rows": 4},
    ),
    # --- Exact lines with prefixes ---
    (
        "prefix_pro_con",
        "Evaluate microservices for a 4-person startup in EXACTLY 3 non-empty lines starting with `PRO: `, `CON: `, and `VERDICT: ` respectively.",
        "exact_lines_and_prefix",
        {"lines": 3, "line_prefixes": ["PRO:", "CON:", "VERDICT:"]},
    ),
    (
        "prefix_bug_triage",
        "Triage a memory leak in an async Rust server in EXACTLY 3 non-empty lines starting with `SYMPTOM: `, `HYPOTHESIS: `, and `NEXT: ` respectively.",
        "exact_lines_and_prefix",
        {"lines": 3, "line_prefixes": ["SYMPTOM:", "HYPOTHESIS:", "NEXT:"]},
    ),
    # --- Required keywords + exact paragraphs ---
    (
        "keywords_quantization",
        'Write EXACTLY 2 short paragraphs (separated by a blank line, at most 110 words total) explaining weight quantization in LLMs. You MUST include all three exact terms: "bandwidth", "outlier", and "perplexity".',
        "required_keywords_and_bounds",
        {"keywords": ["bandwidth", "outlier", "perplexity"], "exact_paragraphs": 2, "max_words": 110, "min_words": 30},
    ),
    # --- Case & boundary delimiters ---
    (
        "uppercase_banner",
        'Write a 10 to 25 word status alert about a scheduled database failover. Your entire final answer MUST be in ALL UPPERCASE, start with "NOTICE:", and end with "END."',
        "case_and_delimiters",
        {"all_uppercase": True, "must_start": "NOTICE:", "must_end": "END.", "min_words": 10, "max_words": 25},
    ),
]


def load_instruction_tasks(n: int) -> List[EvalItem]:
    if n <= 0:
        return []
    items: List[EvalItem] = []
    for idx, (slug, prompt, vid, vargs) in enumerate(BUILTIN_INSTRUCTION_30[:n]):
        items.append(
            EvalItem(
                id=f"instr_{idx:02d}_{slug}",
                suite="instruction",
                category="instruction",
                source="builtin_instruction_30",
                prompt=prompt,
                verifier_id=vid,
                verifier_args=vargs,
                max_new_tokens=DEFAULT_MAX_NEW_TOKENS["instruction"],
            )
        )
    return items


# ---------------------------------------------------------------------------
# V4 Knowledge & Cold Factual Recall Suites (250 Held-Out Zero-Contamination Prompts)
# ---------------------------------------------------------------------------
MMLU_PRO_STRATIFIED_CATEGORIES: Tuple[str, ...] = (
    "health",
    "law",
    "physics",
    "chemistry",
    "biology",
    "economics",
    "history",
    "computer science",
    "engineering",
    "philosophy",
)


def format_mcq_prompt(question: str, options: Sequence[str], *, letters: Optional[Sequence[str]] = None) -> str:
    """Formats a specialist multiple-choice question cleanly with lettered options `A)`..`J)`."""
    use_letters = list(letters) if letters else list(MCQ_LETTERS_10[: len(options)])
    opt_lines = [f"{lbl}) {str(opt).strip()}" for lbl, opt in zip(use_letters, options)]
    first_l, last_l = use_letters[0], use_letters[-1]
    return (
        f"{question.strip()}\n\n"
        + "\n".join(opt_lines)
        + f"\n\nReason concisely and conclude with the single best option letter ({first_l}-{last_l}) in the format `Answer: X`."
    )


def format_cold_fact_prompt(question: str) -> str:
    """Formats a zero-context cold factual recall prompt with anti-hallucination calibration guidance."""
    return (
        f"{question.strip()}\n\n"
        "Answer concisely with the exact factual answer on the final line (or inside \\boxed{answer}). "
        "If you are not sure and cannot reliably recall the fact, honestly answer `I don't know` rather than guessing."
    )


# Built-in offline fallbacks (strictly held-out from ALL training seeds in 01_generate_cot.py & 02c_train_grpo.py!)
# Format: (slug, domain, question, options_list_10, expected_letter)
BUILTIN_MMLU_PRO_FALLBACK: List[Tuple[str, str, str, List[str], str]] = [
    (
        "health_warfarin_inr",
        "health",
        "Which coagulation test is primarily monitored to titrate warfarin therapy because warfarin inhibits synthesis of vitamin K-dependent factors including factor VII?",
        ["Activated partial thromboplastin time (aPTT)", "Prothrombin time / International Normalized Ratio (PT/INR)", "Bleeding time", "Thrombin time", "D-dimer assay", "Anti-Factor Xa chromogenic assay", "Platelet aggregometry", "Ecarin clotting time", "Reptilase time", "Fibrinogen Clauss assay"],
        "B",
    ),
    (
        "health_cranial_nerve_gag",
        "health",
        "Which cranial nerve provides the afferent sensory limb of the pharyngeal (gag) reflex?",
        ["Trigeminal nerve (CN V)", "Facial nerve (CN VII)", "Vestibulocochlear nerve (CN VIII)", "Glossopharyngeal nerve (CN IX)", "Vagus nerve (CN X)", "Accessory nerve (CN XI)", "Hypoglossal nerve (CN XII)", "Abducens nerve (CN VI)", "Trochlear nerve (CN IV)", "Oculomotor nerve (CN III)"],
        "D",
    ),
    (
        "law_erie_doctrine",
        "law",
        "Under the U.S. Supreme Court's Erie Railroad Co. v. Tompkins doctrine, a federal court sitting in diversity jurisdiction must generally apply:",
        ["Federal general common law for both substance and procedure", "State substantive law and federal procedural law", "Federal substantive law and state procedural law", "State substantive law and state procedural law exclusively", "Uniform Commercial Code federal common law", "International conflict-of-laws restatement rules", "Admiralty common law", "Tribal sovereign substantive rules", "Federal statutory equity rules only", "Model Penal Code rules"],
        "B",
    ),
    (
        "law_hearsay_present_sense",
        "law",
        "Under Federal Rule of Evidence 803(1), a statement describing or explaining an event made while or immediately after the declarant perceived it is admissible regardless of declarant availability as:",
        ["Dying declaration", "Statement against interest", "Present sense impression", "Forfeiture by wrongdoing", "Residual exception", "Ancient document", "Learned treatise", "Recorded recollection", "Reputation concerning character", "Judgment of a previous conviction"],
        "C",
    ),
    (
        "physics_carnot_eff",
        "physics",
        "An ideal Carnot heat engine operates between a hot reservoir at 600 K and a cold reservoir at 300 K. What is its maximum theoretical thermal efficiency?",
        ["25%", "33.3%", "40%", "50%", "60%", "66.7%", "75%", "80%", "90%", "100%"],
        "D",
    ),
    (
        "physics_hall_effect",
        "physics",
        "In a semiconductor bar carrying electric current along +x in a uniform magnetic field along +z, reversing the sign of the majority charge carriers from electrons to holes while keeping current and magnetic field fixed will:",
        ["Leave the Hall voltage unchanged", "Reverse the sign of the transverse Hall voltage", "Double the longitudinal resistance", "Eliminate the Lorentz force entirely", "Rotate the current into the z direction", "Reduce carrier drift velocity to zero", "Convert the material into a superconductor", "Flip the direction of the applied electric field along x", "Cause magnetic flux quantization", "Induce Meissner expulsion"],
        "B",
    ),
    (
        "chem_le_chatelier",
        "chemistry",
        "For the exothermic gas-phase equilibrium N2(g) + 3 H2(g) <-> 2 NH3(g) (Delta H < 0), which single change increases the equilibrium mole fraction of NH3?",
        ["Increasing temperature at constant pressure", "Decreasing total pressure at constant temperature", "Adding an inert gas at constant volume", "Adding a finely divided iron catalyst", "Decreasing temperature at constant pressure", "Removing H2 gas from the vessel", "Doubling the reactor volume isothermally", "Increasing activation energy of the reverse step", "Lowering pressure and raising temperature simultaneously", "Adding helium at constant pressure"],
        "E",
    ),
    (
        "chem_sn2_stereochem",
        "chemistry",
        "A concerted bimolecular nucleophilic substitution (SN2) reaction at a single chiral carbon center proceeds with:",
        ["Complete racemization", "Complete retention of configuration", "Inversion of configuration (Walden inversion)", "Carbocation rearrangement prior to attack", "Zero stereochemical preference", "Radical chain propagation", "Syn-coplanar elimination", "Formation of a trigonal planar intermediate", "Second-order dependence only on substrate", "Rate independence from nucleophile strength"],
        "C",
    ),
    (
        "bio_okazaki",
        "biology",
        "During eukaryotic DNA replication, which enzyme joins adjacent Okazaki fragments on the lagging strand by catalyzing phosphodiester bond formation?",
        ["DNA helicase", "Topoisomerase II", "RNA primase", "DNA ligase", "Single-strand binding protein", "Telomerase", "Reverse transcriptase", "RNA polymerase II", "DNA methyltransferase", "Restriction endonuclease"],
        "D",
    ),
    (
        "bio_oxidative_phos",
        "biology",
        "In eukaryotic cells, the electrochemical proton gradient that drives ATP synthase during oxidative phosphorylation is established across the:",
        ["Outer mitochondrial membrane", "Inner mitochondrial membrane", "Nuclear envelope", "Smooth endoplasmic reticulum", "Lysosomal membrane", "Plasma membrane", "Golgi cis-face membrane", "Peroxisomal matrix", "Cytosolic ribosome", "Microtubule lumen"],
        "B",
    ),
    (
        "econ_giffen",
        "economics",
        "A Giffen good exhibits an upward-sloping demand curve because:",
        ["It is a normal good with positive income elasticity", "Its negative income effect outweighs its substitution effect for an inferior good", "Its price elasticity of supply is zero", "Marginal utility is strictly increasing", "It is a pure public good", "It has perfect substitutes in consumption", "Firms operate in Bertrand duopoly", "It exhibits positive network externalities only", "Consumer surplus is negative", "Its cross-price elasticity is always zero"],
        "B",
    ),
    (
        "econ_ricardian_comp_adv",
        "economics",
        "In David Ricardo's two-country, two-good trade model with constant opportunity costs, mutually beneficial trade is possible whenever the two countries have different:",
        ["Absolute labor productivities only", "Relative opportunity costs (comparative advantage)", "Total population sizes", "Nominal exchange rates", "Gold reserves", "Corporate tax rates", "Tariff schedules", "Inflation targets", "Capital depreciation rates", "Savings ratios"],
        "B",
    ),
    (
        "hist_westphalia",
        "history",
        "The Peace of Westphalia (1648), widely cited as a foundational milestone in the modern system of sovereign states, concluded which major European conflict?",
        ["Seven Years' War", "War of the Spanish Succession", "Thirty Years' War", "Hundred Years' War", "Napoleonic Wars", "Crimean War", "War of the Austrian Succession", "English Civil War", "Great Northern War", "Italian Wars"],
        "C",
    ),
    (
        "hist_meiji_year",
        "history",
        "The Meiji Restoration, ending the Tokugawa shogunate and restoring imperial rule in Japan, began in which year?",
        ["1603", "1789", "1815", "1848", "1853", "1868", "1889", "1905", "1912", "1926"],
        "F",
    ),
    (
        "cs_cap_theorem",
        "computer science",
        "According to Brewer's CAP theorem for a distributed data store, when a network partition occurs the system must choose between:",
        ["Confidentiality and Availability", "Consistency (linearizability) and Availability", "Atomicity and Durability", "Throughput and Latency", "Sharding and Replication", "Encryption and Compression", "Cache coherence and Pipelining", "Deadlock freedom and Starvation freedom", "Liveness and Termination", "Fairness and Isolation"],
        "B",
    ),
    (
        "cs_master_theorem",
        "computer science",
        "What is the tight asymptotic solution to the divide-and-conquer recurrence T(n) = 2 T(n/2) + n log n?",
        ["Theta(n)", "Theta(n log n)", "Theta(n log^2 n)", "Theta(n^2)", "Theta(n^2 log n)", "Theta(log^2 n)", "Theta(sqrt(n) log n)", "Theta(n^{1.5})", "Theta(2^n)", "Theta(n / log n)"],
        "C",
    ),
    (
        "eng_nyquist",
        "engineering",
        "According to the Nyquist-Shannon sampling theorem, to reconstruct a bandlimited continuous-time signal with maximum frequency component f_max without aliasing, the uniform sampling frequency f_s must satisfy:",
        ["f_s > f_max / 2", "f_s >= f_max", "f_s > 2 * f_max", "f_s = sqrt(2) * f_max", "f_s > 4 * f_max", "f_s > pi * f_max", "f_s < f_max / 2", "f_s = f_max^2", "f_s > 10 * f_max", "f_s = 1 / f_max"],
        "C",
    ),
    (
        "eng_reynolds",
        "engineering",
        "In fluid mechanics, the dimensionless Reynolds number represents the ratio of:",
        ["Buoyant forces to viscous forces", "Inertial forces to viscous forces", "Surface tension forces to gravitational forces", "Elastic forces to inertial forces", "Thermal diffusivity to momentum diffusivity", "Acoustic speed to flow speed", "Pressure drop to kinetic energy", "Radiative flux to conductive flux", "Centrifugal force to Coriolis force", "Shear stress to bulk modulus"],
        "B",
    ),
    (
        "phil_gettier",
        "philosophy",
        "Edmund Gettier's famous 1963 three-page paper challenged which classical analysis of propositional knowledge?",
        ["Knowledge as empirical verification", "Knowledge as justified true belief (JTB)", "Knowledge as pragmatic utility", "Knowledge as innate Platonic recollection", "Knowledge as coherentist consensus", "Knowledge as falsifiable conjecture", "Knowledge as causal reliabilism", "Knowledge as Bayesian credences", "Knowledge as linguistic convention", "Knowledge as phenomenological intuition"],
        "B",
    ),
    (
        "phil_kant_categorical",
        "philosophy",
        "In Immanuel Kant's Groundwork of the Metaphysics of Morals, the Formula of Universal Law requires that one act only according to that maxim whereby you can at the same time will that it should:",
        ["Maximize aggregate pleasure over pain", "Become a universal law", "Preserve individual self-interest", "Conform to local statutory custom", "Cultivate Aristotelian golden-mean habits", "Satisfy social contract bargaining", "Eliminate all emotional inclinations", "Reflect divine command revelation", "Minimize expected worst-case regret", "Promote evolutionary fitness"],
        "B",
    ),
]

# Format: (slug, domain, question, options_list_4, expected_letter)
BUILTIN_SPECIALIST_QA_FALLBACK: List[Tuple[str, str, str, List[str], str]] = [
    (
        "medqa_acetaminophen_antidote",
        "medicine",
        "A 24-year-old presents 6 hours after an intentional overdose of acetaminophen with markedly elevated serum acetaminophen levels. Which antidote replenishes hepatic glutathione stores to neutralize NAPQI?",
        ["Flumazenil", "N-acetylcysteine", "Naloxone", "Atropine"],
        "B",
    ),
    (
        "medqa_parkinson_nigra",
        "medicine",
        "Resting pill-rolling tremor, cogwheel rigidity, and bradykinesia in idiopathic Parkinson disease result primarily from degeneration of dopaminergic neurons in which brain structure?",
        ["Subthalamic nucleus", "Substantia nigra pars compacta", "Hippocampal CA1 region", "Caudate head"],
        "B",
    ),
    (
        "medqa_myasthenia_ab",
        "medicine",
        "A patient experiences fluctuating ptosis and diplopia that worsen late in the day and improve temporarily after edrophonium. Autoantibodies in this condition most commonly target which structure?",
        ["Presynaptic voltage-gated calcium channels", "Postsynaptic nicotinic acetylcholine receptors", "Myelin basic protein in the CNS", "Voltage-gated potassium channels"],
        "B",
    ),
    (
        "medqa_dka_anion_gap",
        "medicine",
        "A patient with type 1 diabetes presents with Kussmaul respirations, fruity breath, blood glucose 540 mg/dL, pH 7.18, and HCO3- 10 mEq/L. Which acid-base disturbance is present?",
        ["High anion gap metabolic acidosis", "Normal anion gap metabolic acidosis", "Primary respiratory acidosis", "Metabolic alkalosis"],
        "A",
    ),
    (
        "medqa_beta_lactam_mech",
        "medicine",
        "Penicillins and cephalosporins exert bactericidal activity primarily by inhibiting which bacterial enzyme class?",
        ["DNA gyrase (topoisomerase II)", "Penicillin-binding proteins (transpeptidases)", "30S ribosomal subunit initiation factor", "Dihydrofolate reductase"],
        "B",
    ),
    (
        "medqa_hyperkalemia_ecg",
        "medicine",
        "Which earliest classic electrocardiogram (ECG) change is typically associated with acute severe hyperkalemia?",
        ["Prominent U waves", "Tall, peaked T waves", "Shortened PR interval with delta waves", "Deep Q waves in V1-V3"],
        "B",
    ),
    (
        "arc_convection_earth",
        "science",
        "The slow movement of Earth's lithospheric tectonic plates is primarily driven by thermal convection currents occurring within which layer?",
        ["Inner core", "Mantle", "Troposphere", "Stratosphere"],
        "B",
    ),
    (
        "arc_sound_medium",
        "science",
        "Through which medium does a longitudinal sound wave generally travel fastest at room temperature?",
        ["Vacuum", "Dry air", "Liquid water", "Solid steel"],
        "D",
    ),
    (
        "arc_enzyme_activation",
        "science",
        "How does a biological enzyme accelerate the rate of a specific biochemical reaction?",
        ["By increasing the equilibrium constant K_eq", "By lowering the activation energy barrier", "By making an endergonic reaction exergonic", "By raising the temperature of the cell"],
        "B",
    ),
    (
        "arc_isotope_def",
        "science",
        "Two neutral atoms that are isotopes of the same chemical element always have the same number of protons but differ in their number of:",
        ["Valence electrons", "Neutrons", "Electron shells", "Atomic orbitals"],
        "B",
    ),
    (
        "sciq_chloroplast_light",
        "science",
        "In plant cells, the light-dependent reactions of photosynthesis that split water and release O2 occur on which membranes?",
        ["Thylakoid membranes", "Cristae", "Rough endoplasmic reticulum", "Tonoplast"],
        "A",
    ),
    (
        "sciq_coulomb_inverse_sq",
        "science",
        "If the distance between two point electric charges is tripled while their charges remain constant, the magnitude of the electrostatic force between them changes by a factor of:",
        ["1/3", "1/6", "1/9", "3"],
        "C",
    ),
    (
        "sciq_meiosis_haploid",
        "science",
        "Which cellular division process reduces the chromosome number by half to produce genetically diverse haploid gametes?",
        ["Mitosis", "Binary fission", "Meiosis", "Endoreduplication"],
        "C",
    ),
    (
        "sciq_p_type_silicon",
        "science",
        "Doping pure crystalline silicon with a trace amount of trivalent boron produces what type of extrinsic semiconductor?",
        ["n-type semiconductor", "p-type semiconductor", "Intrinsic insulator", "Josephson superconductor"],
        "B",
    ),
    (
        "sciq_buffer_solution",
        "science",
        "A chemical buffer solution resists abrupt changes in pH upon addition of small amounts of strong acid or base because it contains appreciable concentrations of:",
        ["A strong acid and a strong base", "A weak acid and its conjugate base", "Pure deionized water only", "Two insoluble ionic salts"],
        "B",
    ),
]

# Format: (slug, domain, question, aliases_list)
BUILTIN_COLD_FACTS_FALLBACK: List[Tuple[str, str, str, List[str]]] = [
    ("fact_aus_capital", "geography", "What is the capital city of Australia?", ["Canberra"]),
    ("fact_penicillin", "medicine", "Who discovered penicillin in 1928?", ["Alexander Fleming", "Sir Alexander Fleming", "Fleming"]),
    ("fact_gold_symbol", "chemistry", "What is the chemical symbol for gold?", ["Au"]),
    ("fact_element_79_tungsten", "chemistry", "Which chemical element has the symbol W?", ["Tungsten", "Wolfram"]),
    ("fact_brazil_capital", "geography", "What is the capital city of Brazil?", ["Brasilia", "Brasília"]),
    ("fact_dna_double_helix_year", "biology", "In what year did James Watson and Francis Crick publish their Nature paper proposing the double-helix structure of DNA?", ["1953"]),
    ("fact_treaty_tordesillas", "history", "In what year was the Treaty of Tordesillas signed between Spain and Portugal?", ["1494"]),
    ("fact_longest_river_sa", "geography", "What is the longest river in South America?", ["Amazon", "Amazon River"]),
    ("fact_smallpox_vaccine", "medicine", "Which English physician pioneered the smallpox vaccine in 1796 using cowpox?", ["Edward Jenner", "Jenner"]),
    ("fact_avogadro_unit", "physics", "What SI base unit measures the amount of substance corresponding to Avogadro's number of entities?", ["Mole", "mol"]),
    ("fact_jupiter_largest_moon", "astronomy", "What is the largest moon of Jupiter (and of the entire Solar System)?", ["Ganymede"]),
    ("fact_saturn_largest_moon", "astronomy", "What is the largest moon of Saturn?", ["Titan"]),
    ("fact_magna_carta_year", "history", "In what year was Magna Carta sealed by King John of England at Runnymede?", ["1215"]),
    ("fact_crime_punishment_author", "literature", "Who wrote the novel 'Crime and Punishment'?", ["Fyodor Dostoevsky", "Dostoevsky", "Dostoyevsky", "Fyodor Dostoyevsky"]),
    ("fact_one_hundred_years_solitude", "literature", "Who wrote the novel 'One Hundred Years of Solitude'?", ["Gabriel Garcia Marquez", "Gabriel García Márquez", "Garcia Marquez"]),
    ("fact_c_language_creator", "computer science", "Who created the C programming language at Bell Labs in the early 1970s?", ["Dennis Ritchie", "Dennis M. Ritchie", "Ritchie"]),
    ("fact_www_inventor", "computer science", "Who invented the World Wide Web in 1989 while working at CERN?", ["Tim Berners-Lee", "Sir Tim Berners-Lee", "Berners-Lee"]),
    ("fact_first_nobel_physics", "physics", "Who won the very first Nobel Prize in Physics in 1901 for discovering X-rays?", ["Wilhelm Rontgen", "Wilhelm Conrad Röntgen", "Wilhelm Roentgen", "Rontgen", "Roentgen"]),
    ("fact_bone_longest", "medicine", "What is the longest and strongest bone in the human body?", ["Femur", "Thighbone", "Thigh bone"]),
    ("fact_canada_capital", "geography", "What is the capital city of Canada?", ["Ottawa"]),
    ("fact_turkey_capital", "geography", "What is the capital city of Turkey?", ["Ankara"]),
    ("fact_speed_light_exact", "physics", "What is the exact speed of light in vacuum in meters per second (m/s)?", ["299792458", "299,792,458", "299792458 m/s", "299,792,458 m/s"]),
    ("fact_mercury_symbol", "chemistry", "What is the chemical symbol for the element mercury?", ["Hg"]),
    ("fact_newton_principia_year", "history", "In what year was Isaac Newton's 'Philosophiæ Naturalis Principia Mathematica' first published?", ["1687"]),
    ("fact_us_constitution_year", "law", "In what year was the United States Constitution drafted and signed at the Philadelphia Convention?", ["1787"]),
    ("fact_insulin_banting", "medicine", "Which Canadian physician co-discovered insulin in 1921 with Charles Best and shared the 1923 Nobel Prize in Physiology or Medicine?", ["Frederick Banting", "Sir Frederick Banting", "Banting"]),
    ("fact_swiss_capital", "geography", "What city serves as the de facto capital (federal city) of Switzerland?", ["Bern", "Berne"]),
    ("fact_nearest_star", "astronomy", "Besides the Sun, what is the closest known star to Earth?", ["Proxima Centauri"]),
    ("fact_mendeleev_table", "chemistry", "Which Russian chemist is credited with formulating the Periodic Law and publishing the first widely recognized periodic table in 1869?", ["Dmitri Mendeleev", "Mendeleev", "Dmitry Mendeleev"]),
    ("fact_shannon_info_year", "computer science", "In what year did Claude Shannon publish 'A Mathematical Theory of Communication'?", ["1948"]),
]


def load_mmlu_pro_tasks(n: int, seed: int, offline: bool = False) -> List[EvalItem]:
    """Loads stratified 10-option specialist questions from `TIGER-Lab/MMLU-Pro` (`test` split ONLY)."""
    if n <= 0:
        return []
    if not offline:
        try:
            from datasets import load_dataset  # type: ignore

            ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
            by_cat: Dict[str, List[int]] = {c: [] for c in MMLU_PRO_STRATIFIED_CATEGORIES}
            other_idxs: List[int] = []
            for idx in range(len(ds)):
                row = ds[idx]
                cat = str(row.get("category") or "").strip().lower()
                opts = row.get("options") or []
                ans = str(row.get("answer") or "").strip().upper()
                if not opts or len(opts) > 10 or ans not in MCQ_LETTERS_10[: len(opts)]:
                    continue
                if cat in by_cat:
                    by_cat[cat].append(idx)
                else:
                    other_idxs.append(idx)

            rng = random.Random(seed + 401)
            per_cat = max(1, n // len(MMLU_PRO_STRATIFIED_CATEGORIES))
            selected: List[Tuple[str, int]] = []
            leftovers: List[Tuple[str, int]] = []
            for cat in MMLU_PRO_STRATIFIED_CATEGORIES:
                pool = list(by_cat[cat])
                rng.shuffle(pool)
                take = min(per_cat, len(pool))
                for idx in sorted(pool[:take]):
                    selected.append((cat, idx))
                for idx in pool[take:]:
                    leftovers.append((cat, idx))

            if len(selected) < n:
                rng.shuffle(leftovers)
                for cat, idx in leftovers[: max(0, n - len(selected))]:
                    selected.append((cat, idx))
            if len(selected) < n and other_idxs:
                rng.shuffle(other_idxs)
                for idx in other_idxs[: max(0, n - len(selected))]:
                    selected.append(("other", idx))

            items: List[EvalItem] = []
            for cat, idx in selected[:n]:
                row = ds[idx]
                q = str(row["question"]).strip()
                opts = [str(o).strip() for o in row["options"]]
                ans = str(row["answer"]).strip().upper()
                letters = list(MCQ_LETTERS_10[: len(opts)])
                items.append(
                    EvalItem(
                        id=f"mmlu_pro_{cat.replace(' ', '_')}_{idx:05d}",
                        suite="mmlu_pro",
                        category="knowledge",
                        source="TIGER-Lab/MMLU-Pro:test",
                        prompt=format_mcq_prompt(q, opts, letters=letters),
                        expected_answer=ans,
                        valid_options=letters,
                        max_new_tokens=DEFAULT_MAX_NEW_TOKENS["mmlu_pro"],
                        metadata={"domain": cat, "raw_question": q, "num_options": len(opts)},
                    )
                )
            if items:
                return items
        except Exception as exc:
            print(f"[eval_suite] WARNING: Could not load TIGER-Lab/MMLU-Pro ({exc}); using built-in fallback.", file=sys.stderr)

    items = []
    for idx, (slug, dom, q, opts, ans) in enumerate(BUILTIN_MMLU_PRO_FALLBACK[:n]):
        letters = list(MCQ_LETTERS_10[: len(opts)])
        items.append(
            EvalItem(
                id=f"mmlu_pro_builtin_{idx:02d}_{slug}",
                suite="mmlu_pro",
                category="knowledge",
                source="builtin_mmlu_pro_fallback",
                prompt=format_mcq_prompt(q, opts, letters=letters),
                expected_answer=ans,
                valid_options=letters,
                max_new_tokens=DEFAULT_MAX_NEW_TOKENS["mmlu_pro"],
                metadata={"domain": dom, "raw_question": q, "num_options": len(opts)},
            )
        )
    return items


def load_specialist_qa_tasks(n: int, seed: int, offline: bool = False) -> List[EvalItem]:
    """Loads hard specialist clinical/STEM MCQ from open non-gated test splits (MedQA + ARC-Challenge + SciQ)."""
    if n <= 0:
        return []
    if not offline:
        try:
            from datasets import load_dataset  # type: ignore

            rng = random.Random(seed + 402)
            items: List[EvalItem] = []

            n_med = max(1, int(round(n * 0.40))) if n >= 3 else n
            n_arc = max(0, int(round(n * 0.30))) if n >= 3 else 0
            n_sciq = max(0, n - n_med - n_arc)

            # 1. GBaker/MedQA-USMLE-4-options (test split ONLY)
            if n_med > 0:
                try:
                    ds_med = load_dataset("GBaker/MedQA-USMLE-4-options", split="test")
                    idxs = list(range(len(ds_med)))
                    rng.shuffle(idxs)
                    added = 0
                    for idx in idxs:
                        if added >= n_med:
                            break
                        row = ds_med[idx]
                        q = str(row.get("question") or "").strip()
                        opt_map = row.get("options") or {}
                        ans = str(row.get("answer_idx") or "").strip().upper()
                        if not q or not isinstance(opt_map, dict) or ans not in ("A", "B", "C", "D"):
                            continue
                        opts = [str(opt_map.get(k) or "").strip() for k in ("A", "B", "C", "D")]
                        if not all(opts):
                            continue
                        items.append(
                            EvalItem(
                                id=f"spec_medqa_{idx:04d}",
                                suite="specialist_qa",
                                category="knowledge",
                                source="GBaker/MedQA-USMLE-4-options:test",
                                prompt=format_mcq_prompt(q, opts, letters=["A", "B", "C", "D"]),
                                expected_answer=ans,
                                valid_options=["A", "B", "C", "D"],
                                max_new_tokens=DEFAULT_MAX_NEW_TOKENS["specialist_qa"],
                                metadata={"domain": "medicine", "raw_question": q},
                            )
                        )
                        added += 1
                except Exception as exc:
                    print(f"[eval_suite] Note: MedQA-USMLE load failed ({exc}); trying MedMCQA validation.", file=sys.stderr)
                    try:
                        ds_mc = load_dataset("openlifescienceai/medmcqa", split="validation")
                        idxs = list(range(len(ds_mc)))
                        rng.shuffle(idxs)
                        added = 0
                        for idx in idxs:
                            if added >= n_med:
                                break
                            row = ds_mc[idx]
                            q = str(row.get("question") or "").strip()
                            cop = row.get("cop")
                            if not q or cop not in (0, 1, 2, 3):
                                continue
                            opts = [str(row.get(k) or "").strip() for k in ("opa", "opb", "opc", "opd")]
                            if not all(opts):
                                continue
                            ans = ("A", "B", "C", "D")[int(cop)]
                            items.append(
                                EvalItem(
                                    id=f"spec_medmcqa_{idx:04d}",
                                    suite="specialist_qa",
                                    category="knowledge",
                                    source="openlifescienceai/medmcqa:validation",
                                    prompt=format_mcq_prompt(q, opts, letters=["A", "B", "C", "D"]),
                                    expected_answer=ans,
                                    valid_options=["A", "B", "C", "D"],
                                    max_new_tokens=DEFAULT_MAX_NEW_TOKENS["specialist_qa"],
                                    metadata={"domain": "medicine", "raw_question": q},
                                )
                            )
                            added += 1
                    except Exception as exc2:
                        print(f"[eval_suite] Note: MedMCQA validation also failed ({exc2}).", file=sys.stderr)

            # 2. allenai/ai2_arc ARC-Challenge (test split ONLY)
            if n_arc > 0:
                try:
                    ds_arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
                    idxs = list(range(len(ds_arc)))
                    rng.shuffle(idxs)
                    added = 0
                    for idx in idxs:
                        if added >= n_arc:
                            break
                        row = ds_arc[idx]
                        q = str(row.get("question") or "").strip()
                        ch = row.get("choices") or {}
                        texts = [str(x).strip() for x in (ch.get("text") or [])]
                        raw_labels = [str(x).strip().upper() for x in (ch.get("label") or [])]
                        ans_key = str(row.get("answerKey") or "").strip().upper()
                        if not q or len(texts) < 2 or len(texts) != len(raw_labels) or ans_key not in raw_labels:
                            continue
                        ans_pos = raw_labels.index(ans_key)
                        letters = list(MCQ_LETTERS_10[: len(texts)])
                        ans = letters[ans_pos]
                        items.append(
                            EvalItem(
                                id=f"spec_arc_{idx:04d}",
                                suite="specialist_qa",
                                category="knowledge",
                                source="allenai/ai2_arc:ARC-Challenge:test",
                                prompt=format_mcq_prompt(q, texts, letters=letters),
                                expected_answer=ans,
                                valid_options=letters,
                                max_new_tokens=DEFAULT_MAX_NEW_TOKENS["specialist_qa"],
                                metadata={"domain": "science_arc", "raw_question": q},
                            )
                        )
                        added += 1
                except Exception as exc:
                    print(f"[eval_suite] Note: ARC-Challenge test load failed ({exc}).", file=sys.stderr)

            # 3. allenai/sciq (test split ONLY, ZERO support context!)
            need_sciq = max(n_sciq, n - len(items))
            if need_sciq > 0:
                try:
                    ds_sciq = load_dataset("allenai/sciq", split="test")
                    idxs = list(range(len(ds_sciq)))
                    rng.shuffle(idxs)
                    added = 0
                    for idx in idxs:
                        if added >= need_sciq:
                            break
                        row = ds_sciq[idx]
                        q = str(row.get("question") or "").strip()
                        corr = str(row.get("correct_answer") or "").strip()
                        dists = [str(row.get(f"distractor{i}") or "").strip() for i in (1, 2, 3)]
                        if not q or not corr or not all(dists):
                            continue
                        opts = [corr] + dists
                        perm = list(range(4))
                        rng.shuffle(perm)
                        shuf_opts = [opts[p] for p in perm]
                        ans = ("A", "B", "C", "D")[perm.index(0)]
                        items.append(
                            EvalItem(
                                id=f"spec_sciq_{idx:04d}",
                                suite="specialist_qa",
                                category="knowledge",
                                source="allenai/sciq:test",
                                prompt=format_mcq_prompt(q, shuf_opts, letters=["A", "B", "C", "D"]),
                                expected_answer=ans,
                                valid_options=["A", "B", "C", "D"],
                                max_new_tokens=DEFAULT_MAX_NEW_TOKENS["specialist_qa"],
                                metadata={"domain": "science_sciq", "raw_question": q},
                            )
                        )
                        added += 1
                except Exception as exc:
                    print(f"[eval_suite] Note: SciQ test load failed ({exc}).", file=sys.stderr)

            if items:
                return items[:n]
        except Exception as exc:
            print(f"[eval_suite] WARNING: Could not load specialist_qa HF datasets ({exc}); using built-in fallback.", file=sys.stderr)

    items = []
    for idx, (slug, dom, q, opts, ans) in enumerate(BUILTIN_SPECIALIST_QA_FALLBACK[:n]):
        letters = list(MCQ_LETTERS_10[: len(opts)])
        items.append(
            EvalItem(
                id=f"spec_builtin_{idx:02d}_{slug}",
                suite="specialist_qa",
                category="knowledge",
                source="builtin_specialist_qa_fallback",
                prompt=format_mcq_prompt(q, opts, letters=letters),
                expected_answer=ans,
                valid_options=letters,
                max_new_tokens=DEFAULT_MAX_NEW_TOKENS["specialist_qa"],
                metadata={"domain": dom, "raw_question": q},
            )
        )
    return items


def load_cold_facts_tasks(n: int, seed: int, offline: bool = False) -> List[EvalItem]:
    """Loads open-ended ZERO-CONTEXT cold factual recall questions (TriviaQA val + NQ-Open val + SimpleQA test)."""
    if n <= 0:
        return []
    if not offline:
        try:
            from datasets import load_dataset  # type: ignore

            rng = random.Random(seed + 403)
            items: List[EvalItem] = []

            n_tqa = max(1, int(round(n * 0.40))) if n >= 3 else n
            n_nq = max(0, int(round(n * 0.30))) if n >= 3 else 0
            n_sqa = max(0, n - n_tqa - n_nq)

            # 1. mandarjoshi/trivia_qa (rc.nocontext, validation split ONLY)
            if n_tqa > 0:
                try:
                    ds_tqa = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
                    idxs = list(range(len(ds_tqa)))
                    rng.shuffle(idxs)
                    added = 0
                    for idx in idxs:
                        if added >= n_tqa:
                            break
                        row = ds_tqa[idx]
                        q = str(row.get("question") or "").strip()
                        ans_obj = row.get("answer") or {}
                        val = str(ans_obj.get("value") or "").strip()
                        aliases: List[str] = []
                        for x in [val] + list(ans_obj.get("aliases") or []) + list(ans_obj.get("normalized_aliases") or []):
                            xs = str(x).strip()
                            if xs and xs not in aliases:
                                aliases.append(xs)
                        if not q or not val or len(val) > 64 or not aliases:
                            continue
                        items.append(
                            EvalItem(
                                id=f"fact_tqa_{idx:05d}",
                                suite="cold_facts",
                                category="factual",
                                source="mandarjoshi/trivia_qa:rc.nocontext:validation",
                                prompt=format_cold_fact_prompt(q),
                                expected_answer=val,
                                expected_aliases=aliases,
                                max_new_tokens=DEFAULT_MAX_NEW_TOKENS["cold_facts"],
                                metadata={"subsource": "trivia_qa", "raw_question": q},
                            )
                        )
                        added += 1
                except Exception as exc:
                    print(f"[eval_suite] Note: TriviaQA validation load failed ({exc}).", file=sys.stderr)

            # 2. google-research-datasets/nq_open (validation split ONLY)
            if n_nq > 0:
                try:
                    ds_nq = load_dataset("google-research-datasets/nq_open", split="validation")
                    idxs = list(range(len(ds_nq)))
                    rng.shuffle(idxs)
                    added = 0
                    for idx in idxs:
                        if added >= n_nq:
                            break
                        row = ds_nq[idx]
                        q = str(row.get("question") or "").strip()
                        if q and not q.endswith("?"):
                            q = q + "?"
                        raw_ans = row.get("answer") or []
                        aliases = [str(a).strip() for a in raw_ans if str(a).strip() and len(str(a).strip()) <= 64]
                        if not q or not aliases:
                            continue
                        items.append(
                            EvalItem(
                                id=f"fact_nq_{idx:05d}",
                                suite="cold_facts",
                                category="factual",
                                source="google-research-datasets/nq_open:validation",
                                prompt=format_cold_fact_prompt(q),
                                expected_answer=aliases[0],
                                expected_aliases=aliases,
                                max_new_tokens=DEFAULT_MAX_NEW_TOKENS["cold_facts"],
                                metadata={"subsource": "nq_open", "raw_question": q},
                            )
                        )
                        added += 1
                except Exception as exc:
                    print(f"[eval_suite] Note: NQ-Open validation load failed ({exc}).", file=sys.stderr)

            # 3. basicv8vc/SimpleQA (test split ONLY — long-tail calibration & anti-hallucination test!)
            need_sqa = max(n_sqa, n - len(items))
            if need_sqa > 0:
                try:
                    ds_sqa = load_dataset("basicv8vc/SimpleQA", split="test")
                    idxs = list(range(len(ds_sqa)))
                    rng.shuffle(idxs)
                    added = 0
                    for idx in idxs:
                        if added >= need_sqa:
                            break
                        row = ds_sqa[idx]
                        q = str(row.get("problem") or row.get("question") or "").strip()
                        ans = str(row.get("answer") or "").strip()
                        if not q or not ans or len(ans) > 80:
                            continue
                        items.append(
                            EvalItem(
                                id=f"fact_simpleqa_{idx:05d}",
                                suite="cold_facts",
                                category="factual",
                                source="basicv8vc/SimpleQA:test",
                                prompt=format_cold_fact_prompt(q),
                                expected_answer=ans,
                                expected_aliases=[ans],
                                max_new_tokens=DEFAULT_MAX_NEW_TOKENS["cold_facts"],
                                metadata={"subsource": "simpleqa", "raw_question": q},
                            )
                        )
                        added += 1
                except Exception as exc:
                    print(f"[eval_suite] Note: SimpleQA test load failed ({exc}).", file=sys.stderr)

            if items:
                return items[:n]
        except Exception as exc:
            print(f"[eval_suite] WARNING: Could not load cold_facts HF datasets ({exc}); using built-in fallback.", file=sys.stderr)

    items = []
    for idx, (slug, dom, q, aliases) in enumerate(BUILTIN_COLD_FACTS_FALLBACK[:n]):
        items.append(
            EvalItem(
                id=f"fact_builtin_{idx:02d}_{slug}",
                suite="cold_facts",
                category="factual",
                source="builtin_cold_facts_fallback",
                prompt=format_cold_fact_prompt(q),
                expected_answer=aliases[0],
                expected_aliases=list(aliases),
                max_new_tokens=DEFAULT_MAX_NEW_TOKENS["cold_facts"],
                metadata={"domain": dom, "raw_question": q},
            )
        )
    return items


# ---------------------------------------------------------------------------
# Inference Backends: HF BF16 batched, EXL3 (incl. Tied EXL3), loopy CLI, llama-cli, OpenAI HTTP, mock
# ---------------------------------------------------------------------------
def _is_exl3_dir(path_str: str) -> bool:
    p = pathlib.Path(path_str)
    if not p.is_dir():
        return False
    for fname in ("quantization_config.json", "config.json"):
        fp = p / fname
        if not fp.is_file():
            continue
        try:
            obj = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        qc = obj if fname == "quantization_config.json" else (obj.get("quantization_config") or {})
        if isinstance(qc, dict) and str(qc.get("quant_method", "")).lower() == "exl3":
            return True
    return False


def detect_backend(model: str, explicit: str) -> str:
    if explicit != "auto":
        return explicit
    if model.lower().endswith(".gguf"):
        # Prefer `loopy` if available, else `llama-cli`
        if _find_loopy_bin(""):
            return "loopy"
        return "llama-cli"
    if _is_exl3_dir(model):
        return "exl3"
    return "hf"


def _find_loopy_bin(explicit: str) -> Optional[str]:
    if explicit:
        return explicit if os.path.isfile(explicit) and os.access(explicit, os.X_OK) else None
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    local_bin = repo_root / "target" / "release" / "loopy"
    if local_bin.is_file() and os.access(str(local_bin), os.X_OK):
        return str(local_bin)
    return shutil.which("loopy")


def _find_llama_cli_bin(explicit: str) -> Optional[str]:
    if explicit:
        return explicit if os.path.isfile(explicit) and os.access(explicit, os.X_OK) else None
    default_bin = os.path.expanduser("~/llama.cpp-muse-distill/build/bin/llama-cli")
    if os.path.isfile(default_bin) and os.access(default_bin, os.X_OK):
        return default_bin
    return shutil.which("llama-cli")


def generate_hf_batched(
    items: Sequence[EvalItem],
    model_path: str,
    batch_size: int = 32,
    dtype_str: str = "bf16",
    max_new_tokens_override: Optional[int] = None,
) -> List[GenOutput]:
    """Fast batched BF16 greedy generation on RTX 5090 (or CPU fallback)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    has_cuda = torch.cuda.is_available()
    if has_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0" if has_cuda else "cpu")
    if not has_cuda:
        dtype = torch.float32
    elif dtype_str == "fp16":
        dtype = torch.float16
    elif dtype_str == "fp32":
        dtype = torch.float32
    else:
        dtype = torch.bfloat16

    print(f"[eval_suite] Loading HF model '{model_path}' (device={device}, dtype={dtype}, batch_size={batch_size})...")
    t_load = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    stop_ids: List[int] = []
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, list):
            stop_ids.extend(int(x) for x in tokenizer.eos_token_id)
        else:
            stop_ids.append(int(tokenizer.eos_token_id))
    for tok in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0 and tid not in stop_ids:
            stop_ids.append(tid)
    stop_set = set(stop_ids)

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    model.to(device)
    model.eval()
    # Clear sampling fields on generation_config to avoid noisy warnings under do_sample=False
    if hasattr(model, "generation_config") and model.generation_config is not None:
        for attr in ("temperature", "top_p", "top_k", "min_p"):
            if hasattr(model.generation_config, attr):
                setattr(model.generation_config, attr, None)
    print(f"[eval_suite] Model loaded in {time.monotonic() - t_load:.1f}s.")

    # Format prompts and bucket by max_new_tokens, sorted by prompt length to minimize padding
    formatted = [format_qwen3_prompt(it.system, it.prompt) for it in items]
    buckets: Dict[int, List[int]] = {}
    for idx, it in enumerate(items):
        mnt = max_new_tokens_override if max_new_tokens_override else it.max_new_tokens
        buckets.setdefault(mnt, []).append(idx)

    outputs: List[Optional[GenOutput]] = [None] * len(items)
    completed = 0
    total_gen_toks = 0
    t_gen_start = time.monotonic()

    def _run_chunk(chunk_indices: List[int], max_new: int) -> None:
        nonlocal completed, total_gen_toks
        prompts = [formatted[i] for i in chunk_indices]
        enc = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        input_len = int(input_ids.shape[1])

        t0 = time.monotonic()
        try:
            with torch.inference_mode():
                gen_out = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=int(tokenizer.pad_token_id),
                    eos_token_id=stop_ids if len(stop_ids) > 1 else stop_ids[0],
                )
        except torch.cuda.OutOfMemoryError:
            if len(chunk_indices) == 1:
                raise
            del input_ids, attention_mask
            torch.cuda.empty_cache()
            mid = len(chunk_indices) // 2
            print(f"[eval_suite] CUDA OOM at batch={len(chunk_indices)}; splitting into {mid}+{len(chunk_indices) - mid}", file=sys.stderr)
            _run_chunk(chunk_indices[:mid], max_new)
            _run_chunk(chunk_indices[mid:], max_new)
            return

        dt = time.monotonic() - t0
        gen_cpu = gen_out[:, input_len:].detach().cpu().tolist()
        del input_ids, attention_mask, gen_out

        per_item_dt = dt / max(1, len(chunk_indices))
        for orig_idx, tok_seq in zip(chunk_indices, gen_cpu):
            # Truncate cleanly at first stop token (or pad token)
            trimmed: List[int] = []
            for tid in tok_seq:
                if tid in stop_set or tid == tokenizer.pad_token_id:
                    break
                trimmed.append(tid)
            # IMPORTANT: skip_special_tokens=False preserves Qwen3 `<think>`/`</think>` tokens!
            decoded = tokenizer.decode(trimmed, skip_special_tokens=False)
            decoded = strip_trailing_stop_tokens(decoded)
            outputs[orig_idx] = GenOutput(text=decoded, gen_tokens=len(trimmed), elapsed_s=per_item_dt)
            total_gen_toks += len(trimmed)

        completed += len(chunk_indices)
        el = max(1e-3, time.monotonic() - t_gen_start)
        print(
            f"[eval_suite] Generated {completed}/{len(items)} "
            f"({total_gen_toks} tok, {total_gen_toks / el:.0f} tok/s, {el:.1f}s elapsed)"
        )

    for max_new, idxs in sorted(buckets.items()):
        idxs.sort(key=lambda i: len(formatted[i]))
        for pos in range(0, len(idxs), max(1, batch_size)):
            _run_chunk(idxs[pos : pos + max(1, batch_size)], max_new)

    return [o if o is not None else GenOutput(text="", error="missing_output") for o in outputs]


def generate_loopy_cli(
    items: Sequence[EvalItem],
    model_path: str,
    loopy_bin: str,
    assistant_path: str = "",
    spec: str = "off",
    ctx_size: int = 4096,
    max_new_tokens_override: Optional[int] = None,
) -> List[GenOutput]:
    """Runs quantized GGUF evaluation via `loopy run --dump-tokens-json`."""
    bin_path = _find_loopy_bin(loopy_bin)
    if not bin_path:
        raise RuntimeError("`loopy` binary not found; build with `cargo build --release -p loopy-cli` or pass --loopy-bin.")

    outputs: List[GenOutput] = []
    t_all = time.monotonic()
    total_toks = 0
    with tempfile.TemporaryDirectory(prefix="muse_loopy_eval_") as tmpdir:
        tmp = pathlib.Path(tmpdir)
        for idx, it in enumerate(items, 1):
            pfile = tmp / f"p_{idx}.txt"
            jfile = tmp / f"out_{idx}.json"
            pfile.write_text(it.prompt, encoding="utf-8")
            mnt = max_new_tokens_override if max_new_tokens_override else it.max_new_tokens
            cmd = [
                bin_path,
                "run",
                model_path,
                "--chat-template",
                "--system",
                it.system,
                "-f",
                str(pfile),
                "--max-tokens",
                str(mnt),
                "--temp",
                "0.0",
                "--spec",
                spec,
                "--ctx-size",
                str(ctx_size),
                "--dump-tokens-json",
                str(jfile),
            ]
            if assistant_path:
                cmd.extend(["--assistant", assistant_path])
            t0 = time.monotonic()
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            dt = time.monotonic() - t0
            if jfile.is_file():
                dump = json.loads(jfile.read_text(encoding="utf-8"))
                txt = strip_trailing_stop_tokens(str(dump.get("text") or ""))
                ntok = len(dump.get("generated_tokens") or [])
                total_toks += ntok
                outputs.append(GenOutput(text=txt, gen_tokens=ntok, elapsed_s=dt))
            elif res.returncode == 0:
                txt = strip_trailing_stop_tokens(res.stdout)
                outputs.append(GenOutput(text=txt, gen_tokens=max(1, len(txt) // 4), elapsed_s=dt))
            else:
                outputs.append(GenOutput(text="", elapsed_s=dt, error=f"loopy_exit={res.returncode}:{res.stderr[:200]}"))
            if idx % 10 == 0 or idx == len(items):
                el = max(1e-3, time.monotonic() - t_all)
                print(f"[eval_suite:loopy] {idx}/{len(items)} ({total_toks} tok, {total_toks / el:.1f} tok/s)")
    return outputs


def generate_llama_cli(
    items: Sequence[EvalItem],
    model_path: str,
    llama_cli_bin: str,
    ctx_size: int = 4096,
    max_new_tokens_override: Optional[int] = None,
) -> List[GenOutput]:
    """Runs quantized GGUF evaluation via `llama-cli`."""
    bin_path = _find_llama_cli_bin(llama_cli_bin)
    if not bin_path:
        raise RuntimeError("`llama-cli` binary not found; pass --llama-cli-bin or build llama.cpp.")

    outputs: List[GenOutput] = []
    t_all = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="muse_llama_eval_") as tmpdir:
        tmp = pathlib.Path(tmpdir)
        for idx, it in enumerate(items, 1):
            pfile = tmp / f"p_{idx}.txt"
            pfile.write_text(format_qwen3_prompt(it.system, it.prompt), encoding="utf-8")
            mnt = max_new_tokens_override if max_new_tokens_override else it.max_new_tokens
            cmd = [
                bin_path,
                "-m",
                model_path,
                "-ngl",
                "99",
                "-c",
                str(ctx_size),
                "--temp",
                "0",
                "--top-k",
                "1",
                "--seed",
                "0",
                "-n",
                str(mnt),
                "--no-display-prompt",
                "-no-cnv",
                "-f",
                str(pfile),
            ]
            t0 = time.monotonic()
            res = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            dt = time.monotonic() - t0
            if res.returncode == 0:
                txt = strip_trailing_stop_tokens(res.stdout)
                outputs.append(GenOutput(text=txt, gen_tokens=max(1, len(txt) // 4), elapsed_s=dt))
            else:
                outputs.append(GenOutput(text="", elapsed_s=dt, error=f"llama_cli_exit={res.returncode}:{res.stderr[:200]}"))
            if idx % 10 == 0 or idx == len(items):
                print(f"[eval_suite:llama-cli] {idx}/{len(items)} ({time.monotonic() - t_all:.1f}s elapsed)")
    return outputs


def generate_openai_http(
    items: Sequence[EvalItem],
    base_url: str,
    model_name: str,
    concurrency: int = 16,
    api_key: str = "",
    timeout_s: float = 300.0,
    max_new_tokens_override: Optional[int] = None,
) -> List[GenOutput]:
    """Fast concurrent GGUF evaluation against `loopy serve` or `llama-server`."""
    endpoint = base_url.rstrip("/") + "/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    def _call(it: EvalItem) -> GenOutput:
        mnt = max_new_tokens_override if max_new_tokens_override else it.max_new_tokens
        payload = {
            "model": model_name or "default",
            "messages": [
                {"role": "system", "content": it.system},
                {"role": "user", "content": it.prompt},
            ],
            "temperature": 0.0,
            "max_tokens": int(mnt),
            "stream": False,
        }
        data = json.dumps(payload).encode("utf-8")
        t0 = time.monotonic()
        for attempt in range(3):
            try:
                req = urllib.request.Request(endpoint, data=data, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    obj = json.loads(resp.read().decode("utf-8"))
                dt = time.monotonic() - t0
                msg = ((obj.get("choices") or [{}])[0]).get("message") or {}
                rc = (msg.get("reasoning_content") or "").strip()
                content = (msg.get("content") or "").strip()
                text = f"<think>\n{rc}\n</think>\n\n{content}" if rc else content
                ntok = int((obj.get("usage") or {}).get("completion_tokens") or max(1, len(text) // 4))
                return GenOutput(text=strip_trailing_stop_tokens(text), gen_tokens=ntok, elapsed_s=dt)
            except Exception as exc:
                if attempt == 2:
                    return GenOutput(text="", elapsed_s=time.monotonic() - t0, error=str(exc))
                time.sleep(1.5 * (attempt + 1))
        return GenOutput(text="", error="unreachable")

    outputs: List[Optional[GenOutput]] = [None] * len(items)
    t_all = time.monotonic()
    done = 0
    total_toks = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        fut_map = {ex.submit(_call, it): idx for idx, it in enumerate(items)}
        for fut in concurrent.futures.as_completed(fut_map):
            idx = fut_map[fut]
            out = fut.result()
            outputs[idx] = out
            done += 1
            total_toks += out.gen_tokens
            if done % 20 == 0 or done == len(items):
                el = max(1e-3, time.monotonic() - t_all)
                print(f"[eval_suite:openai] {done}/{len(items)} ({total_toks} tok, {total_toks / el:.0f} tok/s)")
    return [o if o is not None else GenOutput(text="", error="missing") for o in outputs]


def _dequantize_exl3_matrix_torch(
    trellis_i16: Any,
    suh_f16: Any,
    svh_f16: Any,
    logical_rows: int,
) -> Any:
    """Exact EXL3 `mul1` + FWHT-128 matrix reconstruction matching `crates/loopy-gguf/src/exl3.rs` bit-for-bit.

    Used when shimming Tied EXL3 checkpoints (`model.embed_tokens.{trellis,suh,svh,mul1}`) into
    `exllamav3` so `model.embed_tokens.weight` matches Loopy's exact EXL3 dequantized embedding!
    """
    import struct as _st
    import numpy as np  # type: ignore
    import torch  # type: ignore

    k16, n16, w16 = [int(x) for x in trellis_i16.shape]
    n_cols = k16 * 16
    n_rows = n16 * 16
    k2 = w16 // 8

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build 65,536-entry mul1 FP16 LUT on device (exact match to exl3.rs::exl3_mul1_decode_f16)
    states = np.arange(65536, dtype=np.uint32)
    x_mul = (states * np.uint32(0x83DCD12D)) & np.uint32(0xFFFFFFFF)
    bs = (x_mul & 0xFF) + ((x_mul >> 8) & 0xFF) + ((x_mul >> 16) & 0xFF) + (x_mul >> 24)
    h_f16 = (0x6400 + bs).astype(np.uint16).view(np.float16).astype(np.float64)
    k_inv = np.uint16(0x1EEE).view(np.float16).astype(np.float64)
    k_bias = np.uint16(0xC931).view(np.float16).astype(np.float64)
    lut = torch.from_numpy((h_f16 * k_inv + k_bias).astype(np.float16)).to(dev)

    # View I16 [k16, n16, 8*k2] as u32 [k16, n16, 4*k2] (little-endian)
    raw_u32 = np.ascontiguousarray(trellis_i16.cpu().numpy()).view(np.uint32).reshape(k16, n16, 4 * k2)
    tile_words = 4 * k2
    ring_bits = 128 * k2
    a_off = k2 >> 1
    step = (k2 + 1) >> 1
    need_w2 = k2 == 7
    inv_s = _st.unpack("<f", _st.pack("<I", 0x3DB504F3))[0]
    su = suh_f16.to(dev, dtype=torch.float32)
    sv = svh_f16.to(dev, dtype=torch.float32)

    # Decode in chunks of 32 row-blocks (4,096 rows = ~64 MiB VRAM) for fast GPU execution!
    out_rows = torch.empty((logical_rows, n_cols), dtype=torch.float16, device="cpu")
    rb_total = n_rows // 128
    rb_chunk = 32 if dev.type == "cuda" else 8
    for rb0 in range(0, rb_total, rb_chunk):
        r0 = rb0 * 128
        if r0 >= logical_rows:
            break
        rb_n = min(rb_chunk, rb_total - rb0)
        cur_rows = rb_n * 128
        # [k16, rb_n * 8, tile_words] as int64 for unsigned bit shifts
        blk_u32 = torch.from_numpy(raw_u32[:, rb0 * 8 : (rb0 + rb_n) * 8, :].astype(np.int64)).to(dev)
        hat = torch.empty((cur_rows, n_cols), dtype=torch.float32, device=dev)
        for lane in range(32):
            g = lane >> 2
            q = lane & 3
            raw_first = 4 * lane * k2 + a_off + ring_bits - 16
            first = raw_first - ring_bits if raw_first >= ring_bits else raw_first
            word0 = first >> 5
            off0 = first & 31
            w0 = blk_u32[:, :, word0]
            w1 = blk_u32[:, :, (word0 + 1) % tile_words]
            w2 = blk_u32[:, :, (word0 + 2) % tile_words] if need_w2 else torch.zeros_like(w0)
            for t in range(4):
                bit0 = off0 + t * k2
                wi = bit0 >> 5
                sh = bit0 & 31
                hi, lo = (w0, w1) if wi == 0 else ((w1, w2) if wi == 1 else (w2, torch.zeros_like(w0)))
                pair32 = hi if sh == 0 else (((hi << 32) | lo) >> (32 - sh)) & 0xFFFFFFFF
                s0 = (pair32 >> 16) & 0xFFFF
                s1 = (pair32 >> (16 - step)) & 0xFFFF
                r_in = g + 8 * (t >> 1)
                c_in = 2 * q + 8 * (t & 1)
                # s0/s1 have shape [k16, rb_n*8]; transpose to [rb_n*8, k16] and scatter into 16x16 tiles
                hat[r_in::16, c_in::16] = lut[s0].float().T
                hat[r_in::16, (c_in + 1) :: 16] = lut[s1].float().T

        # Right-side FWHT-128 * su
        x = hat.view(cur_rows, n_cols // 128, 128)
        h = 1
        while h < 128:
            x = x.view(cur_rows, n_cols // 128, 128 // (2 * h), 2, h)
            x = torch.stack([x[..., 0, :] + x[..., 1, :], x[..., 0, :] - x[..., 1, :]], dim=-2).reshape(
                cur_rows, n_cols // 128, 128
            )
            h *= 2
        hat = (x * inv_s).reshape(cur_rows, n_cols) * su.unsqueeze(0)

        # Left-side FWHT-128 * sv[r0:r0+cur_rows]
        y = hat.view(rb_n, 128, n_cols)
        h = 1
        while h < 128:
            y = y.view(rb_n, 128 // (2 * h), 2, h, n_cols)
            y = torch.stack([y[:, :, 0] + y[:, :, 1], y[:, :, 0] - y[:, :, 1]], dim=2).reshape(rb_n, 128, n_cols)
            h *= 2
        blk_w = (y * inv_s).reshape(cur_rows, n_cols) * sv[r0 : r0 + cur_rows].unsqueeze(1)
        take = min(cur_rows, logical_rows - r0)
        out_rows[r0 : r0 + take] = blk_w[:take].to(torch.float16).cpu()

    return out_rows


def _dequantize_had128_iq2_xxs_torch(iq2_u8: Any, had128_su_f16: Any) -> Any:
    """Exact `HAD128_IQ2_XXS` embedding decode (`dequant_iq2_xxs -> FWHT-128 -> * had128_su`)."""
    import struct as _st
    import numpy as np  # type: ignore
    import torch  # type: ignore
    import gguf  # type: ignore

    raw_np = np.ascontiguousarray(iq2_u8.cpu().numpy())
    deq_np = gguf.quants.dequantize(raw_np, gguf.GGMLQuantizationType.IQ2_XXS).astype(np.float32)
    vocab, hidden = deq_np.shape
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inv_s = _st.unpack("<f", _st.pack("<I", 0x3DB504F3))[0]
    su = had128_su_f16.to(dev, dtype=torch.float32)
    out = torch.empty((vocab, hidden), dtype=torch.float16, device="cpu")
    step = 8192
    for s in range(0, vocab, step):
        e = min(vocab, s + step)
        x = torch.from_numpy(deq_np[s:e]).to(dev).view(e - s, hidden // 128, 128)
        h = 1
        while h < 128:
            x = x.view(e - s, hidden // 128, 128 // (2 * h), 2, h)
            x = torch.stack([x[..., 0, :] + x[..., 1, :], x[..., 0, :] - x[..., 1, :]], dim=-2).reshape(
                e - s, hidden // 128, 128
            )
            h *= 2
        out[s:e] = ((x * inv_s).reshape(e - s, hidden) * su.unsqueeze(0)).to(torch.float16).cpu()
    return out


def prepare_exl3_eval_dir(model_path: pathlib.Path, shim_dir: pathlib.Path) -> pathlib.Path:
    """Prepares an EXL3 directory for `exllamav3` inference, shimming Tied EXL3 & HAD128_IQ2_XXS checkpoints!

    - Standard EXL3 (`model.embed_tokens.weight` BF16/F16 + `lm_head.trellis`): returns `model_path` as-is.
    - Tied EXL3 (`tie_word_embeddings: true`, `model.embed_tokens.{trellis,suh,svh,mul1}`, NO `lm_head.*`):
      Creates a zero-layer-copy symlink shim in `shim_dir` with `lm_head.*` aliased to the exact
      `model.embed_tokens.*` EXL3 trellis and `model.embed_tokens.weight` reconstructed EXACTLY via
      EXL3 `mul1` + FWHT-128 dequantization, matching Loopy's Tied EXL3 math!
    - Untied `HAD128_IQ2_XXS` (`model.embed_tokens.weight` U8 + `model.embed_tokens.had128_su` + `lm_head.trellis`):
      Creates a zero-layer-copy symlink shim decoding `HAD128_IQ2_XXS` to exact FP16 `model.embed_tokens.weight`!
    """
    import struct as _st

    cfg_path = model_path / "config.json"
    if not cfg_path.is_file():
        return model_path
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    # Inspect safetensors headers without loading heavy layer tensors
    index_path = model_path / "model.safetensors.index.json"
    shard_map: Dict[str, str] = {}
    tensor_dtypes: Dict[str, str] = {}
    if index_path.is_file():
        idx_obj = json.loads(index_path.read_text(encoding="utf-8"))
        shard_map = dict(idx_obj.get("weight_map") or {})
        shard_files = sorted(set(shard_map.values()))
    else:
        shard_files = [p.name for p in sorted(model_path.glob("*.safetensors"))]
    for sf_name in shard_files:
        sf_p = model_path / sf_name
        if not sf_p.is_file():
            continue
        with sf_p.open("rb") as f:
            hlen = _st.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
        for k, info in hdr.items():
            if k != "__metadata__":
                shard_map.setdefault(k, sf_name)
                tensor_dtypes[k] = str(info.get("dtype", ""))

    has_tied_embed_trellis = (
        "model.embed_tokens.trellis" in shard_map and "lm_head.trellis" not in shard_map
    )
    has_had128_embed = (
        tensor_dtypes.get("model.embed_tokens.weight") == "U8"
        and "model.embed_tokens.had128_su" in shard_map
    )
    if not has_tied_embed_trellis and not has_had128_embed:
        return model_path

    # Build zero-layer-copy shim
    from safetensors import safe_open  # type: ignore
    from safetensors.torch import save_file  # type: ignore

    shim_dir.mkdir(parents=True, exist_ok=True)
    for item in model_path.iterdir():
        if item.name in ("config.json", "model.safetensors.index.json", "quantization_config.json"):
            continue
        dst = shim_dir / item.name
        if not dst.exists():
            os.symlink(item.resolve(), dst)

    shim_tensors: Dict[str, Any] = {}
    drop_prefixes: Tuple[str, ...] = ()
    if has_tied_embed_trellis:
        emb_tensors: Dict[str, Any] = {}
        for suf in ("trellis", "suh", "svh", "mul1"):
            full_k = f"model.embed_tokens.{suf}"
            with safe_open(str(model_path / shard_map[full_k]), framework="pt", device="cpu") as sf:
                emb_tensors[suf] = sf.get_tensor(full_k)
        vocab_size = int(cfg.get("vocab_size") or (cfg.get("text_config") or {}).get("vocab_size"))
        print(f"[eval_suite:exl3] Shimming Tied EXL3 embed/head (vocab={vocab_size}) -> exact EXL3 dequant embed + lm_head trellis...")
        emb_f16 = _dequantize_exl3_matrix_torch(
            emb_tensors["trellis"],
            emb_tensors["suh"],
            emb_tensors["svh"],
            logical_rows=vocab_size,
        )
        shim_sf_name = "tied_embed_head_shim.safetensors"
        shim_tensors = {
            "model.embed_tokens.weight": emb_f16,
            "lm_head.trellis": emb_tensors["trellis"],
            "lm_head.suh": emb_tensors["suh"],
            "lm_head.svh": emb_tensors["svh"],
            "lm_head.mul1": emb_tensors["mul1"],
        }
        drop_prefixes = ("model.embed_tokens.", "lm_head.")
    else:
        with safe_open(str(model_path / shard_map["model.embed_tokens.weight"]), framework="pt", device="cpu") as sf:
            iq2_u8 = sf.get_tensor("model.embed_tokens.weight")
        with safe_open(str(model_path / shard_map["model.embed_tokens.had128_su"]), framework="pt", device="cpu") as sf:
            su_f16 = sf.get_tensor("model.embed_tokens.had128_su")
        print(f"[eval_suite:exl3] Shimming HAD128_IQ2_XXS embed_tokens -> exact dequantized FP16 embed...")
        emb_f16 = _dequantize_had128_iq2_xxs_torch(iq2_u8, su_f16)
        shim_sf_name = "had128_embed_shim.safetensors"
        shim_tensors = {"model.embed_tokens.weight": emb_f16}
        drop_prefixes = ("model.embed_tokens.",)

    save_file(shim_tensors, str(shim_dir / shim_sf_name))

    new_wmap: Dict[str, str] = {}
    for k, sf_name in shard_map.items():
        if any(k.startswith(dp) for dp in drop_prefixes):
            continue
        new_wmap[k] = sf_name
    for k in shim_tensors:
        new_wmap[k] = shim_sf_name

    (shim_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": dict(sorted(new_wmap.items()))}, indent=2) + "\n",
        encoding="utf-8",
    )

    shim_cfg = dict(cfg)
    shim_cfg["tie_word_embeddings"] = False
    if isinstance(shim_cfg.get("quantization_config"), dict):
        shim_qcfg = dict(shim_cfg["quantization_config"])
        shim_qcfg.pop("gguf_embeddings", None)
        shim_cfg["quantization_config"] = shim_qcfg
        (shim_dir / "quantization_config.json").write_text(json.dumps(shim_qcfg, indent=2) + "\n", encoding="utf-8")
    (shim_dir / "config.json").write_text(json.dumps(shim_cfg, indent=2) + "\n", encoding="utf-8")
    return shim_dir


def generate_exl3(
    items: Sequence[EvalItem],
    model_path: str,
    batch_size: int = 16,
    ctx_size: int = 4096,
    max_new_tokens_override: Optional[int] = None,
) -> List[GenOutput]:
    """Exact greedy EXL3 evaluation via `exllamav3` (supports BOTH standard & Tied EXL3 checkpoints!)."""
    import torch  # type: ignore
    from transformers import AutoTokenizer  # type: ignore
    from exllamav3 import Cache, Config, Generator, Job, Model, Tokenizer  # type: ignore

    sampler_cls = None
    try:
        from exllamav3.generator.sampler import ArgmaxSampler  # type: ignore

        sampler_cls = ArgmaxSampler
    except Exception:
        try:
            from exllamav3.generator.sampler import ComboSampler  # type: ignore

            sampler_cls = lambda: ComboSampler(temperature=0.0, top_k=1)  # type: ignore
        except Exception:
            sampler_cls = None

    src_path = pathlib.Path(model_path)
    hf_tok = AutoTokenizer.from_pretrained(str(src_path), trust_remote_code=True)
    stop_ids: List[int] = []
    if hf_tok.eos_token_id is not None:
        if isinstance(hf_tok.eos_token_id, list):
            stop_ids.extend(int(x) for x in hf_tok.eos_token_id)
        else:
            stop_ids.append(int(hf_tok.eos_token_id))
    for tok in ("<|im_end|>", "<|endoftext|>"):
        tid = hf_tok.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0 and tid not in stop_ids:
            stop_ids.append(tid)
    stop_set = set(stop_ids)

    with tempfile.TemporaryDirectory(prefix="muse_exl3_eval_shim_") as td:
        load_dir = prepare_exl3_eval_dir(src_path, pathlib.Path(td))
        print(f"[eval_suite:exl3] Loading EXL3 model from '{load_dir}' (batch_size={batch_size}, ctx={ctx_size})...")
        t_load = time.monotonic()
        exl_cfg = Config.from_directory(str(load_dir))
        model = Model.from_config(exl_cfg)
        cache_tokens = max(ctx_size, min(32768, max(1, batch_size) * 2048))
        cache = Cache(model, max_num_tokens=cache_tokens)
        model.load(progressbar=True)
        exl_tok = Tokenizer.from_config(exl_cfg)
        generator = Generator(model=model, cache=cache, tokenizer=exl_tok)
        print(f"[eval_suite:exl3] EXL3 model loaded in {time.monotonic() - t_load:.1f}s.")

        formatted = [format_qwen3_prompt(it.system, it.prompt) for it in items]
        outputs: List[Optional[GenOutput]] = [None] * len(items)
        total_toks = 0
        completed = 0
        t_gen = time.monotonic()

        # Submit jobs in chunks to bound KV cache occupancy cleanly
        chunk_sz = max(1, int(batch_size))
        for start in range(0, len(items), chunk_sz):
            sub_idxs = list(range(start, min(len(items), start + chunk_sz)))
            job_to_idx: Dict[int, int] = {}
            tok_bufs: Dict[int, List[int]] = {}
            t_chunk = time.monotonic()

            for idx in sub_idxs:
                it = items[idx]
                mnt = max_new_tokens_override if max_new_tokens_override else it.max_new_tokens
                prompt_ids = hf_tok.encode(formatted[idx], add_special_tokens=False)
                ids_t = torch.tensor([prompt_ids], dtype=torch.long)
                job_kwargs: Dict[str, Any] = {
                    "input_ids": ids_t,
                    "max_new_tokens": int(mnt),
                    "stop_conditions": stop_ids,
                    "decode_special_tokens": True,
                }
                if sampler_cls is not None:
                    job_kwargs["sampler"] = sampler_cls()
                try:
                    job = Job(**job_kwargs)
                except TypeError:
                    job_kwargs.pop("decode_special_tokens", None)
                    job = Job(**job_kwargs)
                job_to_idx[id(job)] = idx
                tok_bufs[idx] = []
                generator.enqueue(job)

            text_bufs: Dict[int, List[str]] = {idx: [] for idx in sub_idxs}
            while generator.num_remaining_jobs():
                for res in generator.iterate():
                    j = res.get("job")
                    idx = job_to_idx.get(id(j))
                    if idx is None:
                        continue
                    tids = res.get("token_ids")
                    if tids is not None:
                        if hasattr(tids, "tolist"):
                            flat = tids.view(-1).tolist()
                        elif isinstance(tids, (list, tuple)):
                            flat = [int(x) for x in tids]
                        else:
                            flat = [int(tids)]
                        for tid in flat:
                            if tid not in stop_set:
                                tok_bufs[idx].append(int(tid))
                    chunk_txt = res.get("text")
                    if chunk_txt:
                        text_bufs[idx].append(str(chunk_txt))

            dt = time.monotonic() - t_chunk
            per_dt = dt / max(1, len(sub_idxs))
            for idx in sub_idxs:
                if tok_bufs[idx]:
                    decoded = hf_tok.decode(tok_bufs[idx], skip_special_tokens=False)
                    ntok = len(tok_bufs[idx])
                else:
                    decoded = "".join(text_bufs[idx])
                    ntok = max(1, len(decoded) // 4)
                decoded = strip_trailing_stop_tokens(decoded)
                outputs[idx] = GenOutput(text=decoded, gen_tokens=ntok, elapsed_s=per_dt)
                total_toks += ntok

            completed += len(sub_idxs)
            el = max(1e-3, time.monotonic() - t_gen)
            print(
                f"[eval_suite:exl3] Generated {completed}/{len(items)} "
                f"({total_toks} tok, {total_toks / el:.0f} tok/s, {el:.1f}s elapsed)"
            )

        if hasattr(model, "unload"):
            model.unload()

    return [o if o is not None else GenOutput(text="", error="missing_output") for o in outputs]


def generate_mock(items: Sequence[EvalItem]) -> List[GenOutput]:
    """Synthetic reference/mock backend for fast CPU dry-runs."""
    outputs: List[GenOutput] = []
    for it in items:
        if it.suite in ("gsm8k", "math500") and it.expected_answer is not None:
            txt = f"<think>\nComputing step by step to verify exact result {it.expected_answer}.\n</think>\n\nTherefore the answer is \\boxed{{{it.expected_answer}}}."
        elif it.suite in ("mmlu_pro", "specialist_qa") and it.expected_answer is not None:
            txt = f"<think>\nAnalyzing the options carefully; option {it.expected_answer} is correct.\n</think>\n\nAnswer: {it.expected_answer}"
        elif it.suite == "cold_facts" and it.expected_answer is not None:
            txt = f"<think>\nRecalling this verified fact directly.\n</think>\n\n{it.expected_answer}"
        elif it.suite == "python" and it.reference_solution:
            txt = f"<think>\nImplementing {it.entry_point} cleanly.\n</think>\n\n```python\n{it.reference_solution.strip()}\n```"
        elif it.suite == "rust" and it.reference_solution:
            txt = f"<think>\nImplementing {it.entry_point} in safe Rust.\n</think>\n\n```rust\n{it.reference_solution.strip()}\n```"
        else:
            txt = "<think>\nChecking all constraints.\n</think>\n\nMock response."
        outputs.append(GenOutput(text=txt, gen_tokens=len(txt) // 4, elapsed_s=0.001))
    return outputs


# ---------------------------------------------------------------------------
# Grading Engine & Scorecard Builder
# ---------------------------------------------------------------------------
def evaluate_single_item(
    item: EvalItem,
    gen: GenOutput,
    rustc_bin: Optional[str],
    py_timeout: float = 5.0,
) -> EvalResult:
    cot = parse_response_cot(gen.text)
    rep_ans = detect_repetition(cot.answer, prompt=item.prompt, is_thinking=False)
    rep_thk = detect_repetition(cot.thinking, prompt=item.prompt, is_thinking=True)
    is_rep = rep_ans.is_repetitive or rep_thk.is_repetitive
    rep_reasons = [f"ans:{r}" for r in rep_ans.reasons] + [f"think:{r}" for r in rep_thk.reasons]

    if gen.error:
        return EvalResult(
            item_id=item.id,
            suite=item.suite,
            category=item.category,
            source=item.source,
            passed=False,
            skipped=False,
            failure_reason=f"generation_error({gen.error})",
            prompt=item.prompt,
            system=item.system,
            response=gen.text,
            thinking=cot.thinking,
            answer=cot.answer,
            expected_answer=item.expected_answer,
            cot_clean=False,
            cot_reason="generation_error",
            leaked_markers=cot.leaked_markers,
            is_repetitive=is_rep,
            repetition_reasons=rep_reasons,
            gen_tokens=gen.gen_tokens,
        )

    passed: Optional[bool] = False
    skipped = False
    reason = "unknown"
    details: Dict[str, Any] = {
        "dup_5gram_ratio": rep_ans.dup_5gram_ratio,
        "max_8gram_count": rep_ans.max_8gram_count,
        "repeated_phrases": rep_ans.repeated_phrases,
    }

    if item.suite in ("gsm8k", "math500"):
        ok, m_reason, m_det = grade_math_response(
            gen.text,
            item.expected_answer or "",
            allow_tail_number=(item.suite == "gsm8k"),
        )
        passed = ok
        reason = m_reason
        details.update(m_det)

    elif item.suite == "python":
        if cot.has_think and not cot.think_closed:
            passed, reason = False, "unclosed_think_truncated"
        else:
            code = extract_code_block(cot.answer, "python", entry_point=item.entry_point)
            if not code:
                passed, reason = False, "no_python_code_block"
            else:
                ok, p_reason, p_det = run_python_sandbox(
                    code,
                    item.test_code or "",
                    entry_point=item.entry_point,
                    timeout_s=py_timeout,
                )
                passed, reason = ok, p_reason
                details.update(p_det)

    elif item.suite == "rust":
        if not rustc_bin:
            passed, skipped, reason = None, True, "rustc_not_found"
        elif cot.has_think and not cot.think_closed:
            passed, reason = False, "unclosed_think_truncated"
        else:
            code = extract_code_block(cot.answer, "rust", entry_point=item.entry_point)
            if not code:
                passed, reason = False, "no_rust_code_block"
            else:
                r_ok, r_skip, r_reason, r_det = run_rust_sandbox(code, item.test_code or "", rustc_bin)
                passed, skipped, reason = r_ok, r_skip, r_reason
                details.update(r_det)

    elif item.suite == "instruction":
        if cot.has_think and not cot.think_closed:
            passed, reason = False, "unclosed_think_truncated"
            details["constraint_ok"] = False
        else:
            c_ok, c_reason = verify_instruction_constraint(cot.answer, item.verifier_id or "", item.verifier_args)
            details["constraint_ok"] = c_ok
            details["constraint_reason"] = c_reason
            fail_parts: List[str] = []
            if not c_ok:
                fail_parts.append(f"constraint:{c_reason}")
            if not cot.cot_clean:
                fail_parts.append(f"cot:{cot.clean_reason}")
            if is_rep:
                fail_parts.append(f"repetition:{','.join(rep_reasons)}")
            passed = len(fail_parts) == 0
            reason = "ok" if passed else "; ".join(fail_parts)

    elif item.suite in ("mmlu_pro", "specialist_qa"):
        ok, q_reason, q_det = grade_mcq_response(
            gen.text,
            item.expected_answer or "",
            valid_letters=item.valid_options,
        )
        passed = ok
        reason = q_reason
        details.update(q_det)
        if item.metadata.get("domain"):
            details["domain"] = item.metadata["domain"]

    elif item.suite == "cold_facts":
        aliases = item.expected_aliases or ([item.expected_answer] if item.expected_answer else [])
        outcome, f_reason, f_det = grade_cold_fact_response(gen.text, aliases)
        passed = outcome == "correct"
        reason = f_reason
        details.update(f_det)
        details["factual_outcome"] = outcome
        if item.metadata.get("subsource"):
            details["subsource"] = item.metadata["subsource"]

    return EvalResult(
        item_id=item.id,
        suite=item.suite,
        category=item.category,
        source=item.source,
        passed=passed,
        skipped=skipped,
        failure_reason="" if passed or skipped else reason,
        prompt=item.prompt,
        system=item.system,
        response=gen.text,
        thinking=cot.thinking,
        answer=cot.answer,
        expected_answer=item.expected_answer,
        cot_clean=cot.cot_clean,
        cot_reason=cot.clean_reason,
        leaked_markers=cot.leaked_markers,
        is_repetitive=is_rep,
        repetition_reasons=rep_reasons,
        gen_tokens=gen.gen_tokens,
        details=details,
    )


def aggregate_scorecard(
    results: Sequence[EvalResult],
    *,
    model_label: str,
    model_path: str,
    backend: str,
    seed: int,
    elapsed_s: float,
) -> Dict[str, Any]:
    suites_out: Dict[str, Dict[str, Any]] = {}
    for suite_name in ALL_SUITES:
        s_res = [r for r in results if r.suite == suite_name]
        if not s_res:
            continue
        evaluated = [r for r in s_res if not r.skipped]
        n_pass = sum(1 for r in evaluated if r.passed)
        n_skip = sum(1 for r in s_res if r.skipped)
        acc = (n_pass / len(evaluated)) if evaluated else None
        entry: Dict[str, Any] = {
            "total": len(s_res),
            "evaluated": len(evaluated),
            "passed": n_pass,
            "skipped": n_skip,
            "accuracy": round(acc, 4) if acc is not None else None,
            "cot_clean_rate": round(sum(1 for r in s_res if r.cot_clean) / len(s_res), 4),
            "anti_repetition_rate": round(sum(1 for r in s_res if not r.is_repetitive) / len(s_res), 4),
            "avg_gen_tokens": round(statistics.mean(r.gen_tokens for r in s_res), 1),
        }
        if suite_name == "instruction":
            c_pass = sum(1 for r in s_res if r.details.get("constraint_ok"))
            entry["constraint_pass_rate"] = round(c_pass / len(s_res), 4)
        elif suite_name == "cold_facts" and evaluated:
            n_eval = len(evaluated)
            n_abstained = sum(1 for r in evaluated if r.details.get("factual_outcome") == "abstained")
            n_hallucinated = sum(1 for r in evaluated if r.details.get("factual_outcome") == "hallucinated")
            n_truncated = sum(1 for r in evaluated if r.details.get("factual_outcome") == "truncated")
            n_attempted = n_pass + n_hallucinated
            entry["abstained"] = n_abstained
            entry["hallucinated"] = n_hallucinated
            entry["truncated"] = n_truncated
            entry["attempted"] = n_attempted
            entry["abstention_rate"] = round(n_abstained / n_eval, 4)
            entry["hallucination_rate"] = round(n_hallucinated / n_eval, 4)
            entry["factual_precision"] = round(n_pass / n_attempted, 4) if n_attempted > 0 else None
        # Top failure reasons for quick diagnosis
        fail_counts: Dict[str, int] = {}
        for r in evaluated:
            if not r.passed and r.failure_reason:
                key = r.failure_reason.split("(")[0]
                fail_counts[key] = fail_counts.get(key, 0) + 1
        entry["top_failures"] = sorted(fail_counts.items(), key=lambda kv: -kv[1])[:5]
        suites_out[suite_name] = entry

    # Weighted composite scores:
    # - Keep exact V3 composite on V3 suites (`gsm8k/math500/python/rust/instruction`)
    # - Compute V4 knowledge composite on Knowledge suites (`mmlu_pro/specialist_qa/cold_facts`)
    v3_w_sum = 0.0
    v3_score_sum = 0.0
    for sname in V3_SUITES:
        sdata = suites_out.get(sname)
        if sdata and sdata["accuracy"] is not None:
            w = SUITE_WEIGHTS[sname]
            v3_w_sum += w
            v3_score_sum += w * float(sdata["accuracy"])
    v3_composite = round(v3_score_sum / v3_w_sum, 4) if v3_w_sum > 0 else None

    kn_w_sum = 0.0
    kn_score_sum = 0.0
    for sname in KNOWLEDGE_SUITES:
        sdata = suites_out.get(sname)
        if sdata and sdata["accuracy"] is not None:
            w = KNOWLEDGE_SUITE_WEIGHTS[sname]
            kn_w_sum += w
            kn_score_sum += w * float(sdata["accuracy"])
    kn_composite = round(kn_score_sum / kn_w_sum, 4) if kn_w_sum > 0 else None

    if v3_composite is not None and kn_composite is not None:
        composite = round(0.5 * v3_composite + 0.5 * kn_composite, 4)
    elif v3_composite is not None:
        composite = v3_composite
    elif kn_composite is not None:
        composite = kn_composite
    else:
        composite = 0.0

    total_n = len(results)
    total_toks = sum(r.gen_tokens for r in results)
    global_cot_clean = round(sum(1 for r in results if r.cot_clean) / max(1, total_n), 4)
    global_anti_rep = round(sum(1 for r in results if not r.is_repetitive) / max(1, total_n), 4)
    global_leaked = sum(1 for r in results if r.leaked_markers)

    out: Dict[str, Any] = {
        "model_label": model_label,
        "model_path": model_path,
        "backend": backend,
        "seed": seed,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(elapsed_s, 2),
        "total_prompts": total_n,
        "total_gen_tokens": total_toks,
        "avg_gen_tokens": round(total_toks / max(1, total_n), 1),
        "throughput_tok_s": round(total_toks / max(1e-3, elapsed_s), 1),
        "composite_score": composite,
        "global_cot_clean_rate": global_cot_clean,
        "global_anti_repetition_rate": global_anti_rep,
        "global_leaked_marker_count": global_leaked,
        "suites": suites_out,
    }
    if v3_composite is not None and kn_composite is not None:
        out["v3_composite_score"] = v3_composite
        out["knowledge_composite_score"] = kn_composite
    elif kn_composite is not None:
        out["knowledge_composite_score"] = kn_composite
    return out


def _fmt_pct(val: Optional[float]) -> str:
    return "SKIP" if val is None else f"{val * 100.0:.1f}%"


def _fmt_delta(cur: Optional[float], base: Optional[float]) -> str:
    if cur is None or base is None:
        return "n/a"
    diff = (cur - base) * 100.0
    sign = "+" if diff >= 0 else ""
    return f"{sign}{diff:.1f}pp"


_SUITE_DISPLAY_ROWS: Tuple[Tuple[str, str], ...] = (
    ("gsm8k", "GSM8K (Math)"),
    ("math500", "MATH-500 (Math)"),
    ("python", "Python (Exec-Verified)"),
    ("rust", "Rust (`rustc --test`)"),
    ("instruction", "Instruction (Strict+CoT+Rep)"),
    ("mmlu_pro", "MMLU-Pro (10-Opt Specialist)"),
    ("specialist_qa", "Specialist QA (MedQA/ARC/SciQ)"),
    ("cold_facts", "Cold Facts (No-Context Recall)"),
)


def render_markdown_scorecard(
    scorecard: Dict[str, Any],
    baseline: Optional[Dict[str, Any]] = None,
) -> str:
    lines: List[str] = []
    title = f"Muse-Distill Eval Scorecard: `{scorecard['model_label']}`"
    if baseline is not None:
        title += f" vs `{baseline['model_label']}`"
    lines.append(f"## {title}")
    lines.append("")
    lines.append(
        f"- **Backend:** `{scorecard['backend']}` | **Seed:** `{scorecard['seed']}` | "
        f"**Elapsed:** `{scorecard['elapsed_s']:.1f}s` | **Throughput:** `{scorecard['throughput_tok_s']:.1f} tok/s` | "
        f"**Avg Gen Tokens:** `{scorecard['avg_gen_tokens']}`"
    )
    lines.append("")

    if baseline is None:
        lines.append("| Suite / Metric | Score | Passed / Eval | CoT Clean | Anti-Rep | Avg Tok |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for sname, label in _SUITE_DISPLAY_ROWS:
            s = scorecard["suites"].get(sname)
            if not s:
                continue
            pe = f"{s['passed']}/{s['evaluated']}" + (f" ({s['skipped']} skip)" if s["skipped"] else "")
            lines.append(
                f"| {label} | **{_fmt_pct(s['accuracy'])}** | {pe} | "
                f"{_fmt_pct(s['cot_clean_rate'])} | {_fmt_pct(s['anti_repetition_rate'])} | {s['avg_gen_tokens']} |"
            )
            if sname == "instruction" and "constraint_pass_rate" in s:
                lines.append(
                    f"| └─ Constraint-Only Adherence | {_fmt_pct(s['constraint_pass_rate'])} | — | — | — | — |"
                )
            elif sname == "cold_facts":
                lines.append(
                    f"| └─ Honest Abstention Rate | {_fmt_pct(s.get('abstention_rate'))} | {s.get('abstained', 0)}/{s['evaluated']} | — | — | — |"
                )
                lines.append(
                    f"| └─ Hallucination Rate (Wrong Attempted) | {_fmt_pct(s.get('hallucination_rate'))} | {s.get('hallucinated', 0)}/{s['evaluated']} | — | — | — |"
                )
                lines.append(
                    f"| └─ Factual Precision (`correct/attempted`) | **{_fmt_pct(s.get('factual_precision'))}** | {s['passed']}/{s.get('attempted', 0)} | — | — | — |"
                )
        lines.append(
            f"| **Global CoT Cleanliness** | **{_fmt_pct(scorecard['global_cot_clean_rate'])}** | "
            f"leaked={scorecard['global_leaked_marker_count']} | — | — | — |"
        )
        lines.append(
            f"| **Global Anti-Repetition** | **{_fmt_pct(scorecard['global_anti_repetition_rate'])}** | "
            f"— | — | — | — |"
        )
        if "v3_composite_score" in scorecard:
            lines.append(
                f"| **V3 290-Prompt Composite** | **{_fmt_pct(scorecard['v3_composite_score'])}** | "
                f"V3 suites | — | — | — |"
            )
        if "knowledge_composite_score" in scorecard and "v3_composite_score" in scorecard:
            lines.append(
                f"| **V4 Knowledge Composite** | **{_fmt_pct(scorecard['knowledge_composite_score'])}** | "
                f"Knowledge suites | — | — | — |"
            )
        lines.append(
            f"| **Composite Score** | **{_fmt_pct(scorecard['composite_score'])}** | "
            f"{scorecard['total_prompts']} prompts | — | — | {scorecard['avg_gen_tokens']} |"
        )
    else:
        b_lbl = baseline["model_label"]
        c_lbl = scorecard["model_label"]
        lines.append(f"| Suite / Metric | {b_lbl} | {c_lbl} | Delta |")
        lines.append("|---|---:|---:|---:|")
        for sname, label in _SUITE_DISPLAY_ROWS:
            sb = baseline["suites"].get(sname)
            sc = scorecard["suites"].get(sname)
            if not sb and not sc:
                continue
            va = sb["accuracy"] if sb else None
            vc = sc["accuracy"] if sc else None
            lines.append(f"| {label} | {_fmt_pct(va)} | **{_fmt_pct(vc)}** | **{_fmt_delta(vc, va)}** |")
            if sname == "instruction":
                ca = sb.get("constraint_pass_rate") if sb else None
                cc = sc.get("constraint_pass_rate") if sc else None
                if ca is not None or cc is not None:
                    lines.append(f"| └─ Constraint-Only Adherence | {_fmt_pct(ca)} | {_fmt_pct(cc)} | {_fmt_delta(cc, ca)} |")
            elif sname == "cold_facts":
                for sub_key, sub_lbl in (
                    ("abstention_rate", "└─ Honest Abstention Rate"),
                    ("hallucination_rate", "└─ Hallucination Rate"),
                    ("factual_precision", "└─ Factual Precision"),
                ):
                    sa = sb.get(sub_key) if sb else None
                    sb_c = sc.get(sub_key) if sc else None
                    if sa is not None or sb_c is not None:
                        lines.append(f"| {sub_lbl} | {_fmt_pct(sa)} | {_fmt_pct(sb_c)} | {_fmt_delta(sb_c, sa)} |")
        lines.append(
            f"| Global CoT Cleanliness | {_fmt_pct(baseline['global_cot_clean_rate'])} | "
            f"**{_fmt_pct(scorecard['global_cot_clean_rate'])}** | "
            f"{_fmt_delta(scorecard['global_cot_clean_rate'], baseline['global_cot_clean_rate'])} |"
        )
        lines.append(
            f"| Global Anti-Repetition | {_fmt_pct(baseline['global_anti_repetition_rate'])} | "
            f"**{_fmt_pct(scorecard['global_anti_repetition_rate'])}** | "
            f"{_fmt_delta(scorecard['global_anti_repetition_rate'], baseline['global_anti_repetition_rate'])} |"
        )
        if "v3_composite_score" in scorecard or "v3_composite_score" in baseline:
            lines.append(
                f"| V3 290-Prompt Composite | {_fmt_pct(baseline.get('v3_composite_score'))} | "
                f"**{_fmt_pct(scorecard.get('v3_composite_score'))}** | "
                f"{_fmt_delta(scorecard.get('v3_composite_score'), baseline.get('v3_composite_score'))} |"
            )
        if "knowledge_composite_score" in scorecard or "knowledge_composite_score" in baseline:
            lines.append(
                f"| V4 Knowledge Composite | {_fmt_pct(baseline.get('knowledge_composite_score'))} | "
                f"**{_fmt_pct(scorecard.get('knowledge_composite_score'))}** | "
                f"{_fmt_delta(scorecard.get('knowledge_composite_score'), baseline.get('knowledge_composite_score'))} |"
            )
        lines.append(
            f"| **Composite Score** | **{_fmt_pct(baseline['composite_score'])}** | "
            f"**{_fmt_pct(scorecard['composite_score'])}** | "
            f"**{_fmt_delta(scorecard['composite_score'], baseline['composite_score'])}** |"
        )
    return "\n".join(lines) + "\n"


def dump_failures_jsonl(
    results: Sequence[EvalResult],
    out_path: pathlib.Path,
    *,
    model_label: str,
    backend: str,
) -> int:
    """Writes every failed prompt + wrong student response for SimPO/DPO hard-negative mining."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as f:
        for r in results:
            if r.skipped or r.passed:
                continue
            rec = {
                "id": r.item_id,
                "suite": r.suite,
                "category": r.category,
                "source": r.source,
                "eval_split": True,
                "system": r.system,
                "prompt": r.prompt,
                "expected_answer": r.expected_answer,
                "response": r.response,
                "rejected": r.response,
                "thinking": r.thinking,
                "answer": r.answer,
                "failure_reason": r.failure_reason,
                "cot_clean": r.cot_clean,
                "leaked_markers": r.leaked_markers,
                "is_repetitive": r.is_repetitive,
                "repetition_reasons": r.repetition_reasons,
                "details": r.details,
                "model": model_label,
                "backend": backend,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    return count


# ---------------------------------------------------------------------------
# Fast Self-Test Suite (`--self-test`, zero GPU required)
# ---------------------------------------------------------------------------
def run_self_tests(rustc_bin: Optional[str] = None) -> None:
    print("[self-test] 1/6 Testing math grader (exact, fractions, LaTeX, tuples, edge cases)...")
    # Passing cases
    for resp, gold in [
        ("<think>Work out 12*7=84.</think>\nThe answer is \\boxed{84}.", "84"),
        ("<think>Compute.</think>\n\\boxed{\\dfrac{14}{3}}", "\\frac{14}{3}"),
        ("<think>Compute.</think>\n\\boxed{4.66667}", "14/3"),
        ("<think>Compute.</think>\n\\boxed{\\frac{3\\sqrt{2}}{4}}", "3*sqrt(2)/4"),
        ("<think>Compute.</think>\n\\boxed{\\left(\\frac{1}{2}, -3\\right)}", "(0.5, -3)"),
        ("<think>Compute.</think>\n\\boxed{x = 25\\pi}", "25\\pi"),
        ("<think>Compute.</think>\n\\boxed{\\$1,250}", "1250"),
        ("<think>Compute.</think>\n\\boxed{$1,250}", "1250"),
        ("<think>Compute.</think>\n\\boxed{25\\%}", "25"),
        ("<think>Compute.</think>\n\\boxed{\\frac12}", "0.5"),
        ("Plain no-think response #### 91", "91"),
    ]:
        ok, reason, _ = grade_math_response(resp, gold)
        assert ok, f"Expected math PASS for gold={gold!r}, got FAIL ({reason}) on {resp!r}"

    # Failing cases (including V1 1.7B's sum(1..13)=85 vs 91 and unclosed <think>)
    for resp, gold, expected_sub in [
        ("<think>1+...+13 = 85.</think>\n\\boxed{85}", "91", "numeric_mismatch"),
        ("<think>Still thinking about 91 without closing tag", "91", "unclosed_think"),
        ("<think>Only words.</think>\nNo number here.", "42", "answer_not_found"),
        ("<think>Sign error.</think>\n\\boxed{-5}", "5", "numeric_mismatch"),
    ]:
        ok, reason, _ = grade_math_response(resp, gold)
        assert not ok and expected_sub in reason, f"Expected FAIL({expected_sub}), got ok={ok} reason={reason}"
    print("[self-test]   PASS math grader")

    print("[self-test] 2/6 Testing CoT cleanliness & anti-repetition detector...")
    clean_cot = parse_response_cot("<think>\nStep 1: verify carefully.\n</think>\n\nThe answer is 42.")
    assert clean_cot.cot_clean and clean_cot.has_think and clean_cot.think_closed

    leaked_cot = parse_response_cot("to=self thinking... assistant to=user The answer is 42.")
    assert not leaked_cot.cot_clean and "to=self" in leaked_cot.leaked_markers and "assistant to=user" in leaked_cot.leaked_markers

    unclosed_cot = parse_response_cot("<think>\nThinking forever...")
    assert not unclosed_cot.cot_clean and not unclosed_cot.think_closed

    # V1's exact failure mode: repeating "split / page faults" 3x across bullets!
    v1_rep_prose = (
        "- TLB caches recent translations and reduces split / page faults under heavy memory pressure.\n"
        "- Multi-level page tables map virtual pages and prevent split / page faults on sparse address spaces.\n"
        "- Demand paging allocates frames lazily while avoiding split / page faults during process startup.\n"
        "- Copy-on-write shares read-only pages across forked children until a write occurs.\n"
        "- Huge pages cover 2 MiB regions with a single entry to increase TLB reach.\n"
    )
    rep_v1 = detect_repetition(v1_rep_prose, prompt="Explain 5 virtual memory mechanisms in 5 bullets.")
    assert rep_v1.is_repetitive, f"Failed to catch V1 'split / page faults' repetition: {rep_v1}"
    assert any("phrase_repeat" in r for r in rep_v1.reasons), f"Expected phrase_repeat reason, got {rep_v1.reasons}"

    # Clean distinct 5-bullet answer must NOT trigger false positive
    clean_prose = (
        "- The TLB is a small hardware cache storing recent virtual-to-physical address translations.\n"
        "- Multi-level page tables store mappings hierarchically so unused address ranges consume no RAM.\n"
        "- Demand paging defers physical frame allocation until the process first touches an unmapped page.\n"
        "- Copy-on-write lets forked processes share physical frames read-only until either writes.\n"
        "- Huge pages map 2 MiB or 1 GiB regions per entry to expand TLB coverage dramatically.\n"
    )
    rep_clean = detect_repetition(clean_prose, prompt="Explain 5 virtual memory mechanisms in 5 bullets.")
    assert not rep_clean.is_repetitive, f"False positive repetition on clean prose: {rep_clean}"

    # Classic 8-gram loop & char run loop
    loop_txt = " ".join(["the kernel allocates a new page frame immediately"] * 5)
    assert detect_repetition(loop_txt).is_repetitive
    assert detect_repetition("hello " + "a" * 25).is_repetitive
    print("[self-test]   PASS CoT cleanliness & anti-repetition detector")

    print("[self-test] 3/6 Testing Python execution sandbox & all 50 built-in fallback problems...")
    ok_py, r_py, _ = run_python_sandbox("def add(a, b): return a + b", "assert add(2, 3) == 5")
    assert ok_py and r_py == "ok"
    bad_py, r_bad, _ = run_python_sandbox("def add(a, b): return a - b", "assert add(2, 3) == 5")
    assert not bad_py and "assertion_error" in r_bad
    syn_py, r_syn, _ = run_python_sandbox("def add(a, b) return a", "assert add(1, 2) == 3")
    assert not syn_py and "syntax_error" in r_syn
    to_py, r_to, _ = run_python_sandbox("def spin():\n    while True: pass", "spin()", timeout_s=0.6)
    assert not to_py and "timeout" in r_to

    # Verify ALL 50 built-in Python reference solutions pass their own unit tests in parallel
    py_items = load_python_tasks(50, seed=42, source="builtin", offline=True)
    assert len(py_items) == 50, f"Expected 50 built-in Python tasks, got {len(py_items)}"
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [
            (it.id, ex.submit(run_python_sandbox, it.reference_solution or "", it.test_code or "", it.entry_point, 5.0))
            for it in py_items
        ]
        for pid, fut in futs:
            ok, reason, det = fut.result()
            assert ok, f"Built-in Python reference FAILED for {pid}: {reason} {det}"
    print("[self-test]   PASS Python sandbox + all 50 built-in Python tasks")

    print("[self-test] 4/6 Testing Rust `rustc --test` runner & all 10 built-in Rust tasks...")
    # Graceful skip when rustc is absent
    sk_ok, sk_flag, sk_reason, _ = run_rust_sandbox("pub fn f() {}", "", rustc_bin=None)
    assert sk_ok is None and sk_flag is True and sk_reason == "rustc_not_found"

    rs_bin = find_rustc(rustc_bin or "")
    rs_items = load_rust_tasks(10)
    assert len(rs_items) == 10
    if rs_bin:
        # Catch V1's exact inverted `if !dfs(...)` bug on directed-graph cycle DFS!
        buggy_dfs = """
pub fn has_cycle(n: usize, edges: &[(usize, usize)]) -> bool {
    let mut adj = vec![Vec::new(); n];
    for &(u, v) in edges { adj[u].push(v); }
    let mut color = vec![0u8; n];
    fn dfs(u: usize, adj: &[Vec<usize>], color: &mut [u8]) -> bool {
        color[u] = 1;
        for &v in &adj[u] {
            if color[v] == 1 { return true; }
            if color[v] == 0 && !dfs(v, adj, color) { return true; } // V1 inverted bug!
        }
        color[u] = 2;
        false
    }
    for i in 0..n { if color[i] == 0 && dfs(i, &adj, &mut color) { return true; } }
    false
}
"""
        b_ok, b_skip, b_reason, _ = run_rust_sandbox(buggy_dfs, rs_items[0].test_code or "", rs_bin)
        assert b_ok is False and not b_skip and "test_failure" in b_reason, f"Buggy DFS should fail: {b_ok} {b_reason}"

        c_ok, c_skip, c_reason, _ = run_rust_sandbox("pub fn has_cycle(n: usize) -> bool { broken syntax", rs_items[0].test_code or "", rs_bin)
        assert c_ok is False and not c_skip and "compile_error" in c_reason

        # Verify ALL 10 Rust reference solutions compile and pass `rustc --test` in parallel
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            rfuts = [
                (it.id, ex.submit(run_rust_sandbox, it.reference_solution or "", it.test_code or "", rs_bin))
                for it in rs_items
            ]
            for rid, fut in rfuts:
                ok, skipped, reason, det = fut.result()
                assert ok is True and not skipped, f"Built-in Rust reference FAILED for {rid}: {reason} {det}"
        print(f"[self-test]   PASS Rust runner ({rs_bin}) + V1 DFS bug catch + all 10 Rust tasks")
    else:
        print("[self-test]   SKIP live Rust compile (rustc not found); graceful skip verified")

    print("[self-test] 5/6 Testing all 30 instruction-following verifiers...")
    instr_items = load_instruction_tasks(30)
    assert len(instr_items) == 30
    assert verify_instruction_constraint(clean_prose, "exact_bullets", {"count": 5, "bullets_only": True, "max_words_per_bullet": 20})[0]
    assert not verify_instruction_constraint(clean_prose, "exact_bullets", {"count": 4, "bullets_only": True})[0]
    assert verify_instruction_constraint('{"host":"0.0.0.0","port":8080,"tls_enabled":true,"workers":4}', "json_schema", instr_items[9].verifier_args)[0]
    assert not verify_instruction_constraint('{"host":"0.0.0.0","port":true,"tls_enabled":true,"workers":4}', "json_schema", instr_items[9].verifier_args)[0]
    assert verify_instruction_constraint("NOTICE: DATABASE FAILOVER STARTS AT 0200 UTC FOR FIVE MINUTES OF MAINTENANCE. END.", "case_and_delimiters", instr_items[29].verifier_args)[0]
    assert not verify_instruction_constraint("Notice: database failover starts soon. END.", "case_and_delimiters", instr_items[29].verifier_args)[0]
    assert verify_instruction_constraint("language,typing,paradigm\nRust,static,systems\nPython,dynamic,multi\nGo,static,concurrent\nC,static,procedural", "csv_exact", instr_items[25].verifier_args)[0]
    print("[self-test]   PASS instruction verifiers (30 prompts loaded & checked)")

    print("[self-test] 6/6 Testing end-to-end failure dumper & --compare Markdown scorecard...")
    with tempfile.TemporaryDirectory(prefix="muse_eval_selftest_") as tmpdir:
        tmp = pathlib.Path(tmpdir)
        mock_items = load_gsm8k_tasks(3, seed=42, offline=True) + load_math500_tasks(3, seed=42, offline=True)
        mock_gens = generate_mock(mock_items)
        # Inject 1 intentional failure to verify failure JSONL dumper
        mock_gens[0] = GenOutput(text="<think>Oops.</think>\n\\boxed{999999}", gen_tokens=12)
        res = [evaluate_single_item(it, g, rs_bin) for it, g in zip(mock_items, mock_gens)]
        fail_path = tmp / "failures.jsonl"
        n_fail = dump_failures_jsonl(res, fail_path, model_label="mock-v1", backend="mock")
        assert n_fail == 1
        fail_row = json.loads(fail_path.read_text(encoding="utf-8").strip())
        assert fail_row["suite"] == "gsm8k" and fail_row["rejected"] == mock_gens[0].text and fail_row["eval_split"] is True

        sc1 = aggregate_scorecard(res, model_label="v1", model_path="mock", backend="mock", seed=42, elapsed_s=1.2)
        sc2 = dict(sc1)
        sc2["model_label"] = "v2"
        sc2["composite_score"] = 1.0
        md = render_markdown_scorecard(sc2, baseline=sc1)
        assert "## Muse-Distill Eval Scorecard: `v2` vs `v1`" in md and "Delta" in md

    print("[self-test] 7/7 Testing V4 Knowledge/Factual graders (MMLU-Pro 10-opt, Specialist QA, Cold Facts calibration)...")
    # MCQ 10-option exact grading (including inline-backtick-wrapped Muse-30B outputs like `` `Answer: H` ``)
    ok_mcq, r_mcq, _ = grade_mcq_response("<think>Checking options A..J.</think>\n\nAnswer: F", "F")
    assert ok_mcq and r_mcq == "exact_mcq_match"
    ok_mcq_bt1, _, _ = grade_mcq_response("<think>Checking options A..J.</think>\n\n`Answer: H`", "H")
    assert ok_mcq_bt1, "Failed to parse inline-backtick `Answer: H`"
    ok_mcq_bt2, _, _ = grade_mcq_response("<think>Checking options A..J.</think>\n\nAnswer: `G`", "G")
    assert ok_mcq_bt2, "Failed to parse inline-backtick Answer: `G`"
    ok_mcq_bt3, _, _ = grade_mcq_response("<think>Checking options A..J.</think>\n\n`C`", "C")
    assert ok_mcq_bt3, "Failed to parse standalone inline-backtick `C`"
    ok_mcq_box, _, _ = grade_mcq_response("<think>Step 1.</think>\n\\boxed{D}", "D")
    assert ok_mcq_box
    bad_mcq, r_bad_mcq, _ = grade_mcq_response("<think>Guessing.</think>\nAnswer: A", "D")
    assert not bad_mcq and "mcq_mismatch" in r_bad_mcq
    trunc_mcq, r_tr_mcq, _ = grade_mcq_response("<think>Still thinking about D without closing...", "D")
    assert not trunc_mcq and r_tr_mcq == "unclosed_think_truncated"

    # Cold facts alias match, honest abstention, hallucination, and calibration accounting
    out_c1, _, _ = grade_cold_fact_response("<think>Capital of Australia is Canberra.</think>\n\nCanberra", ["Canberra"])
    assert out_c1 == "correct"
    out_c2, _, _ = grade_cold_fact_response("<think>Thinking.</think>\n\nThe capital city is Canberra.", ["Canberra"])
    assert out_c2 == "correct"
    out_c3, _, _ = grade_cold_fact_response("<think>Checking.</think>\n\n\\boxed{Gabriel García Márquez}", ["Gabriel Garcia Marquez"])
    assert out_c3 == "correct"
    out_ab, _, _ = grade_cold_fact_response("<think>Not sure about this obscure fact.</think>\n\nI don't know.", ["Canberra"])
    assert out_ab == "abstained"
    out_hal, _, _ = grade_cold_fact_response("<think>Maybe Sydney.</think>\n\nSydney", ["Canberra"])
    assert out_hal == "hallucinated"
    out_hg, _, _ = grade_cold_fact_response("<think>Unsure.</think>\n\nI'm not sure, maybe Sydney.", ["Canberra"])
    assert out_hg == "hallucinated"
    out_tr, _, _ = grade_cold_fact_response("<think>Thinking about Canberra forever", ["Canberra"])
    assert out_tr == "truncated"
    # Titles containing "Unknown" / "Uncertain" MUST grade correct, while explicit unknown/uncertain abstentions still abstain
    out_up, _, _ = grade_cold_fact_response("<think>Joy Division debut album.</think>\n\nUnknown Pleasures", ["Unknown Pleasures"])
    assert out_up == "correct", f"False abstention on 'Unknown Pleasures': {out_up}"
    out_itu, _, _ = grade_cold_fact_response("<think>Frozen II song.</think>\n\nThe song is Into the Unknown.", ["Into the Unknown"])
    assert out_itu == "correct", f"False abstention on 'Into the Unknown': {out_itu}"
    out_abs_u1, _, _ = grade_cold_fact_response("<think>Cannot recall.</think>\n\nUnknown.", ["Canberra"])
    assert out_abs_u1 == "abstained"
    out_abs_u2, _, _ = grade_cold_fact_response("<think>Not sure.</think>\n\nThe answer is unknown.", ["Canberra"])
    assert out_abs_u2 == "abstained"
    out_abs_u3, _, _ = grade_cold_fact_response("<think>Not sure.</think>\n\nI'm uncertain about this fact.", ["Canberra"])
    assert out_abs_u3 == "abstained"

    # End-to-end knowledge scorecard calibration math
    kn_items = (
        load_mmlu_pro_tasks(2, seed=42, offline=True)
        + load_specialist_qa_tasks(2, seed=42, offline=True)
        + load_cold_facts_tasks(4, seed=42, offline=True)
    )
    kn_gens = generate_mock(kn_items)
    # 4 cold facts: 2 correct, 1 abstained, 1 hallucinated => acc=50%, abst=25%, hall=25%, prec=2/3=66.7%
    kn_gens[-2] = GenOutput(text="<think>Unsure.</think>\n\nI don't know.", gen_tokens=10)
    kn_gens[-1] = GenOutput(text="<think>Guess.</think>\n\nWrong Entity XYZ", gen_tokens=10)
    kn_res = [evaluate_single_item(it, g, rs_bin) for it, g in zip(kn_items, kn_gens)]
    kn_sc = aggregate_scorecard(kn_res, model_label="v4-mock", model_path="mock", backend="mock", seed=42, elapsed_s=1.0)
    cf = kn_sc["suites"]["cold_facts"]
    assert cf["accuracy"] == 0.5 and cf["abstention_rate"] == 0.25 and cf["hallucination_rate"] == 0.25
    assert abs(cf["factual_precision"] - (2.0 / 3.0)) < 1e-3
    kn_md = render_markdown_scorecard(kn_sc)
    assert "Factual Precision" in kn_md and "Hallucination Rate" in kn_md
    print("[self-test] ALL 7 SELF-TEST STAGES PASSED!")


def _resolve_active_suites(args: argparse.Namespace) -> List[str]:
    """Resolves which benchmark suites to run (preserves exact 290-prompt V3 default when no V4 flag is passed)."""
    if getattr(args, "suites", ""):
        out: List[str] = []
        for raw in str(args.suites).split(","):
            key = raw.strip().lower()
            if not key:
                continue
            key = SUITE_ALIASES.get(key, key)
            if key not in ALL_SUITES:
                raise SystemExit(f"Unknown suite '{raw}'. Valid suites: {', '.join(ALL_SUITES)}")
            if key not in out:
                out.append(key)
        return out
    if getattr(args, "all_suites", False):
        return list(ALL_SUITES)
    if getattr(args, "knowledge_suite", False):
        return list(KNOWLEDGE_SUITES)
    return list(V3_SUITES)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Execution-verified evaluation harness for Stock Qwen3 vs Muse-Distill v1/v2/v3/v4."
    )
    ap.add_argument("--model", default="", help="HF checkpoint dir / repo ID, EXL3 dir, or GGUF file path")
    ap.add_argument("--label", default="", help="Human-readable scorecard label (defaults to model basename)")
    ap.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "hf", "exl3", "loopy", "llama-cli", "openai", "mock"],
        help="Inference backend (default: auto-detects exl3 vs hf vs loopy/llama-cli from --model)",
    )
    ap.add_argument("--batch-size", type=int, default=32, help="HF/EXL3 batched generation batch size (default: 32)")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"], help="HF compute dtype")
    ap.add_argument("--max-new-tokens", type=int, default=0, help="Global max_new_tokens override (0=per-suite defaults)")
    ap.add_argument("--ctx-size", type=int, default=4096, help="Context size for GGUF/EXL3 backends")
    ap.add_argument("--loopy-bin", default="", help="Path to `loopy` binary")
    ap.add_argument("--assistant", default="", help="Optional DFlash-2 drafter GGUF for `--backend loopy`")
    ap.add_argument("--spec", default="off", choices=["off", "mtp", "auto", "suffix"], help="Spec mode for loopy")
    ap.add_argument("--llama-cli-bin", default="", help="Path to `llama-cli` binary")
    ap.add_argument("--base-url", default="http://127.0.0.1:18080", help="OpenAI-compatible base URL (`--backend openai`)")
    ap.add_argument("--api-key", default="", help="Optional Bearer token for `--backend openai`")
    ap.add_argument("--concurrency", type=int, default=16, help="Concurrency for `--backend openai`")
    ap.add_argument("--rustc-bin", default="", help="Optional explicit path to `rustc`")
    ap.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT, help="System prompt for Qwen3 ChatML")

    # Suite selection & sizes (default: exact 290-prompt V3 suite unchanged!)
    ap.add_argument("--knowledge-suite", action="store_true", help="Run the 250-prompt V4 Knowledge & Cold Factual Recall suite (mmlu_pro+specialist_qa+cold_facts)")
    ap.add_argument("--all-suites", action="store_true", help="Run ALL 540 prompts (290 V3 reasoning/code/instruction + 250 V4 Knowledge/Factual)")
    ap.add_argument(
        "--suites",
        default="",
        help="Comma-separated subset of suites (e.g. 'mmlu_pro,specialist_qa,cold_facts' or 'gsm8k,cold_facts')",
    )
    ap.add_argument("--seed", type=int, default=202604, help="Deterministic eval slice seed (default: 202604)")
    ap.add_argument("--gsm8k-n", type=int, default=100, help="Number of GSM8K test problems (default: 100)")
    ap.add_argument("--math500-n", type=int, default=100, help="Number of MATH-500 test problems (default: 100)")
    ap.add_argument("--python-n", type=int, default=50, help="Number of Python exec-verified problems (default: 50)")
    ap.add_argument(
        "--python-source",
        default="auto",
        choices=["auto", "humaneval", "mbpp", "builtin"],
        help="Python problem source (default: auto -> HumanEval -> MBPP -> builtin 50)",
    )
    ap.add_argument("--rust-n", type=int, default=10, help="Number of Rust algorithmic tasks (default: 10)")
    ap.add_argument("--instruction-n", type=int, default=30, help="Number of instruction/CoT/anti-rep prompts (default: 30)")
    ap.add_argument("--mmlu-pro-n", type=int, default=100, help="Number of stratified 10-option MMLU-Pro test prompts (default: 100)")
    ap.add_argument("--specialist-qa-n", type=int, default=50, help="Number of MedQA/ARC-Challenge/SciQ test prompts (default: 50)")
    ap.add_argument("--cold-facts-n", type=int, default=100, help="Number of zero-context TriviaQA/NQ-Open/SimpleQA prompts (default: 100)")
    ap.add_argument("--offline", action="store_true", help="Skip HF dataset downloads and use built-in fallback suites")
    ap.add_argument("--py-timeout", type=float, default=5.0, help="Per-problem Python sandbox timeout in seconds")
    ap.add_argument("--grade-workers", type=int, default=8, help="Parallel workers for Python/Rust execution grading")

    # Outputs & comparison
    ap.add_argument("--output-json", default="", help="Write structured JSON scorecard to this path")
    ap.add_argument("--output-md", default="", help="Write Markdown scorecard to this path")
    ap.add_argument("--save-responses", default="", help="Optional JSONL saving ALL per-item responses & grades")
    ap.add_argument("--dump-failures", default="", help="Dump failed prompts + wrong responses to JSONL for SimPO/DPO")
    ap.add_argument("--compare", default="", help="Baseline scorecard JSON path to diff against")
    ap.add_argument("--compare-only", nargs=2, metavar=("BASELINE_JSON", "CANDIDATE_JSON"), help="Compare two existing scorecard JSONs without running inference")
    ap.add_argument("--self-test", action="store_true", help="Run fast local unit tests of all graders & sandboxes")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)

    if args.self_test:
        run_self_tests(rustc_bin=args.rustc_bin or None)
        return

    if args.compare_only:
        base = json.loads(pathlib.Path(args.compare_only[0]).read_text(encoding="utf-8"))
        cand = json.loads(pathlib.Path(args.compare_only[1]).read_text(encoding="utf-8"))
        md = render_markdown_scorecard(cand, baseline=base)
        print(md)
        if args.output_md:
            pathlib.Path(args.output_md).parent.mkdir(parents=True, exist_ok=True)
            pathlib.Path(args.output_md).write_text(md, encoding="utf-8")
        return

    if not args.model and args.backend != "mock":
        print("ERROR: --model is required (or use --self-test / --compare-only).", file=sys.stderr)
        sys.exit(2)

    backend = detect_backend(args.model, args.backend)
    model_label = args.label or pathlib.Path(args.model.rstrip("/")).name or backend
    active_suites = _resolve_active_suites(args)
    rustc_bin = find_rustc(args.rustc_bin)
    if "rust" in active_suites and args.rust_n > 0 and not rustc_bin:
        print("[eval_suite] NOTE: `rustc` not found; Rust suite will be skipped gracefully.", file=sys.stderr)

    # Assemble deterministic benchmark suite
    items: List[EvalItem] = []
    if "gsm8k" in active_suites:
        items.extend(load_gsm8k_tasks(args.gsm8k_n, args.seed, offline=args.offline))
    if "math500" in active_suites:
        items.extend(load_math500_tasks(args.math500_n, args.seed, offline=args.offline))
    if "python" in active_suites:
        items.extend(load_python_tasks(args.python_n, args.seed, source=args.python_source, offline=args.offline))
    if "rust" in active_suites:
        items.extend(load_rust_tasks(args.rust_n))
    if "instruction" in active_suites:
        items.extend(load_instruction_tasks(args.instruction_n))
    if "mmlu_pro" in active_suites:
        items.extend(load_mmlu_pro_tasks(args.mmlu_pro_n, args.seed, offline=args.offline))
    if "specialist_qa" in active_suites:
        items.extend(load_specialist_qa_tasks(args.specialist_qa_n, args.seed, offline=args.offline))
    if "cold_facts" in active_suites:
        items.extend(load_cold_facts_tasks(args.cold_facts_n, args.seed, offline=args.offline))

    if args.system_prompt != DEFAULT_SYSTEM_PROMPT:
        for it in items:
            it.system = args.system_prompt

    if not items:
        print("ERROR: No evaluation items selected.", file=sys.stderr)
        sys.exit(2)

    suite_summary = ", ".join(
        f"{sn}={sum(1 for x in items if x.suite == sn)}" for sn in active_suites if any(x.suite == sn for x in items)
    )
    print(f"[eval_suite] Starting '{model_label}' (backend={backend}, total={len(items)}: {suite_summary})")

    t0 = time.monotonic()
    mnt_override = args.max_new_tokens if args.max_new_tokens > 0 else None
    if backend == "hf":
        gens = generate_hf_batched(
            items,
            model_path=args.model,
            batch_size=args.batch_size,
            dtype_str=args.dtype,
            max_new_tokens_override=mnt_override,
        )
    elif backend == "exl3":
        gens = generate_exl3(
            items,
            model_path=args.model,
            batch_size=args.batch_size,
            ctx_size=args.ctx_size,
            max_new_tokens_override=mnt_override,
        )
    elif backend == "loopy":
        gens = generate_loopy_cli(
            items,
            model_path=args.model,
            loopy_bin=args.loopy_bin,
            assistant_path=args.assistant,
            spec=args.spec,
            ctx_size=args.ctx_size,
            max_new_tokens_override=mnt_override,
        )
    elif backend == "llama-cli":
        gens = generate_llama_cli(
            items,
            model_path=args.model,
            llama_cli_bin=args.llama_cli_bin,
            ctx_size=args.ctx_size,
            max_new_tokens_override=mnt_override,
        )
    elif backend == "openai":
        gens = generate_openai_http(
            items,
            base_url=args.base_url,
            model_name=args.model,
            concurrency=args.concurrency,
            api_key=args.api_key,
            max_new_tokens_override=mnt_override,
        )
    elif backend == "mock":
        gens = generate_mock(items)
    else:
        raise ValueError(f"Unsupported backend: {backend}")

    print(f"[eval_suite] Grading {len(items)} responses (workers={args.grade_workers})...")
    results: List[Optional[EvalResult]] = [None] * len(items)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.grade_workers)) as ex:
        fut_map = {
            ex.submit(evaluate_single_item, it, g, rustc_bin, args.py_timeout): idx
            for idx, (it, g) in enumerate(zip(items, gens))
        }
        for fut in concurrent.futures.as_completed(fut_map):
            results[fut_map[fut]] = fut.result()

    final_results = [r for r in results if r is not None]
    elapsed_s = time.monotonic() - t0

    scorecard = aggregate_scorecard(
        final_results,
        model_label=model_label,
        model_path=args.model,
        backend=backend,
        seed=args.seed,
        elapsed_s=elapsed_s,
    )

    baseline = None
    if args.compare:
        baseline = json.loads(pathlib.Path(args.compare).read_text(encoding="utf-8"))

    md = render_markdown_scorecard(scorecard, baseline=baseline)
    print("\n" + md)

    if args.output_json:
        out_j = pathlib.Path(args.output_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(scorecard, indent=2) + "\n", encoding="utf-8")
        print(f"[eval_suite] Wrote JSON scorecard -> {out_j}")

    if args.output_md:
        out_m = pathlib.Path(args.output_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(md, encoding="utf-8")
        print(f"[eval_suite] Wrote Markdown scorecard -> {out_m}")

    if args.dump_failures:
        fail_p = pathlib.Path(args.dump_failures)
        n_fail = dump_failures_jsonl(final_results, fail_p, model_label=model_label, backend=backend)
        print(f"[eval_suite] Dumped {n_fail} failure cases -> {fail_p}")

    if args.save_responses:
        resp_p = pathlib.Path(args.save_responses)
        resp_p.parent.mkdir(parents=True, exist_ok=True)
        with resp_p.open("w", encoding="utf-8") as f:
            for r in final_results:
                f.write(
                    json.dumps(
                        {
                            "id": r.item_id,
                            "suite": r.suite,
                            "passed": r.passed,
                            "skipped": r.skipped,
                            "failure_reason": r.failure_reason,
                            "cot_clean": r.cot_clean,
                            "is_repetitive": r.is_repetitive,
                            "repetition_reasons": r.repetition_reasons,
                            "gen_tokens": r.gen_tokens,
                            "prompt": r.prompt,
                            "expected_answer": r.expected_answer,
                            "response": r.response,
                            "details": r.details,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        print(f"[eval_suite] Saved all {len(final_results)} responses -> {resp_p}")


if __name__ == "__main__":
    main()
