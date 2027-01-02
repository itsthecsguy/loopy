#!/usr/bin/env python3
"""Stage 2b: On-Policy Preference Pair Mining + Reference-Free SimPO Trainer.

Two stages in one self-contained script (run separately or chained in one command):

  Stage A (`--mine-pairs`):
    Runs our SFT BF16 student (batched, left-padded on RTX 5090) over verified Muse-30B
    CoT prompts (`--cot-jsonl`), grades each student rollout against exact ground-truth
    math, Python/Rust code execution/rustc compilation, tag cleanliness, and phrase/n-gram
    repetition filters, and writes high-signal on-policy preference pairs:
        (prompt, chosen=verified_Muse_30B, rejected=student_failure)
    Also ingests `--failures-jsonl` from `eval_suite.py` with strict contamination guards
    (eval/test splits are never leaked into training pairs; instead their failure categories
    upweight matching training-split prompts!).

  Stage B (`--train-simpo`):
    Trains reference-free SimPO (Simple Preference Optimization, Meng et al. 2024) plus a
    small NLL/SFT anchor (`--sft-weight 0.15`) to prevent length collapse and PPL drift:
        margin     = beta * (avg_logp(chosen|x) - avg_logp(rejected|x)) - gamma
        L_simpo    = -log(sigmoid(margin))
        L_total    = L_simpo + sft_weight * (-avg_logp(chosen|x))
    Zero reference model in VRAM (~50% lower memory than DPO):
      * Qwen3-1.7B: Full-BF16 + 8-bit AdamW fits comfortably on 1x 32 GiB RTX 5090.
      * Qwen3-4B  : QLoRA r=128 (`--use-rslora`) + PagedAdamW8bit fits cleanly on 1x 32 GiB
                    RTX 5090 and auto-merges LoRA back into a clean standalone BF16 checkpoint.
"""

from __future__ import annotations

import argparse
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
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple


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

DEFAULT_SYSTEM_PROMPT: str = _COT_MOD.DEFAULT_SYSTEM_PROMPT
LORA_TARGET_MODULES: List[str] = list(_TRAIN_MOD.LORA_TARGET_MODULES)


# ---------------------------------------------------------------------------
# Contamination guard & prompt normalization helpers
# ---------------------------------------------------------------------------
def normalize_prompt(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def prompt_hash(text: str) -> str:
    return hashlib.sha256(normalize_prompt(text).encode("utf-8")).hexdigest()[:20]


def _prompt_variants(text: str) -> List[str]:
    base = (text or "").strip()
    out = [base]
    stripped = re.sub(
        r"\n\n(?:Solve step by step|Show clear reasoning)[^\n]*$",
        "",
        base,
    ).strip()
    if stripped and stripped != base:
        out.append(stripped)
    return out


def load_excluded_prompt_hashes(paths: Sequence[pathlib.Path]) -> Set[str]:
    """Loads normalized prompt hashes from eval/test JSONL files to prevent leakage."""
    excluded: Set[str] = set()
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
                for key in ("prompt", "question", "problem", "instruction"):
                    val = obj.get(key)
                    if isinstance(val, str) and val.strip():
                        for v in _prompt_variants(val):
                            excluded.add(prompt_hash(v))
    return excluded


def is_prompt_contaminated(prompt_text: str, excluded_hashes: Set[str]) -> bool:
    if not excluded_hashes:
        return False
    for v in _prompt_variants(prompt_text):
        if prompt_hash(v) in excluded_hashes:
            return True
    return False


# ---------------------------------------------------------------------------
# Pure, CPU-testable SimPO loss math & pair tokenization
# ---------------------------------------------------------------------------
@dataclass
class SimpoLossMetrics:
    total_loss: float
    simpo_loss: float
    nll_loss: float
    margin: float
    reward_gap: float
    reward_acc: float


def _softplus_scalar(x: float) -> float:
    if x > 30.0:
        return x
    if x < -30.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


def compute_simpo_loss_pure(
    avg_logp_chosen: float,
    avg_logp_rejected: float,
    beta: float = 2.0,
    gamma: float = 1.0,
    sft_weight: float = 0.15,
    label_smoothing: float = 0.0,
) -> SimpoLossMetrics:
    """Reference-free SimPO loss + NLL anchor (pure Python reference for CPU smoke tests)."""
    reward_gap = avg_logp_chosen - avg_logp_rejected
    margin = beta * reward_gap - gamma
    simpo_pos = _softplus_scalar(-margin)
    if label_smoothing > 0.0:
        simpo_neg = _softplus_scalar(margin)
        simpo_loss = (1.0 - label_smoothing) * simpo_pos + label_smoothing * simpo_neg
    else:
        simpo_loss = simpo_pos
    nll_loss = -avg_logp_chosen
    total_loss = simpo_loss + sft_weight * nll_loss
    return SimpoLossMetrics(
        total_loss=total_loss,
        simpo_loss=simpo_loss,
        nll_loss=nll_loss,
        margin=margin,
        reward_gap=reward_gap,
        reward_acc=1.0 if reward_gap > 0.0 else 0.0,
    )


def compute_masked_avg_logp_torch(logits: Any, labels: Any) -> Any:
    """Computes exact FP32 length-normalized average log-prob on `labels != -100` tokens only.

    Avoids materializing a full `[B, T, V]` FP32 log-softmax over masked prompt/pad tokens,
    cutting LM-head activation VRAM by ~40-60% on Qwen3's 151,936-token vocabulary.
    """
    import torch
    import torch.nn.functional as F

    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    bsz = shift_labels.shape[0]
    out: List[Any] = []
    for b in range(bsz):
        mask = shift_labels[b] != -100
        if not bool(mask.any()):
            out.append(shift_logits[b, 0, 0] * 0.0)
            continue
        v_logits = shift_logits[b, mask].float()
        v_targets = shift_labels[b, mask]
        nll = F.cross_entropy(v_logits, v_targets, reduction="none")
        out.append(-nll.mean())
    return torch.stack(out, dim=0)


def compute_simpo_loss_torch(
    avg_logp_chosen: Any,
    avg_logp_rejected: Any,
    beta: float = 2.0,
    gamma: float = 1.0,
    sft_weight: float = 0.15,
    label_smoothing: float = 0.0,
) -> Tuple[Any, Dict[str, float]]:
    """Differentiable PyTorch SimPO + NLL anchor loss."""
    import torch.nn.functional as F

    reward_gap = avg_logp_chosen - avg_logp_rejected
    margin = beta * reward_gap - gamma
    if label_smoothing > 0.0:
        simpo_vec = (1.0 - label_smoothing) * F.softplus(-margin) + label_smoothing * F.softplus(margin)
    else:
        simpo_vec = F.softplus(-margin)
    simpo_loss = simpo_vec.mean()
    nll_loss = (-avg_logp_chosen).mean()
    total_loss = simpo_loss + float(sft_weight) * nll_loss
    metrics = {
        "total_loss": float(total_loss.detach().cpu()),
        "simpo_loss": float(simpo_loss.detach().cpu()),
        "nll_loss": float(nll_loss.detach().cpu()),
        "margin": float(margin.detach().mean().cpu()),
        "reward_gap": float(reward_gap.detach().mean().cpu()),
        "reward_acc": float((reward_gap.detach() > 0).float().mean().cpu()),
    }
    return total_loss, metrics


def build_simpo_token_pair(
    encode_fn: Callable[[str], List[int]],
    system: str,
    prompt: str,
    chosen: str,
    rejected: str,
    max_seq_len: int,
) -> Optional[Dict[str, List[int]]]:
    """Tokenizes a `(prompt, chosen, rejected)` triple with `-100` masking on prompt tokens."""
    c_ex = _TRAIN_MOD.build_masked_token_example(encode_fn, system, prompt, chosen, max_seq_len)
    r_ex = _TRAIN_MOD.build_masked_token_example(encode_fn, system, prompt, rejected, max_seq_len)
    if c_ex is None or r_ex is None:
        return None
    return {
        "chosen_input_ids": c_ex["input_ids"],
        "chosen_labels": c_ex["labels"],
        "chosen_attention_mask": c_ex["attention_mask"],
        "rejected_input_ids": r_ex["input_ids"],
        "rejected_labels": r_ex["labels"],
        "rejected_attention_mask": r_ex["attention_mask"],
    }


# ---------------------------------------------------------------------------
# Stage A: Student response grading & on-policy pair mining (pure + GPU)
# ---------------------------------------------------------------------------
def _text_token_jaccard(a: str, b: str) -> float:
    ta = set(re.findall(r"[a-zA-Z0-9_]+", (a or "").lower()))
    tb = set(re.findall(r"[a-zA-Z0-9_]+", (b or "").lower()))
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / float(len(ta | tb))


def _infer_expected_answer(rec: Dict[str, Any]) -> Optional[str]:
    exp = rec.get("expected_answer")
    if isinstance(exp, str) and exp.strip():
        return exp.strip()
    if str(rec.get("category", "")).lower() == "math":
        ans = str(rec.get("answer") or rec.get("assistant_text") or "")
        boxed = _COT_MOD._extract_boxed_answer(ans)
        if boxed:
            return boxed.strip()
    return None


def _infer_require_code(rec: Dict[str, Any]) -> bool:
    if rec.get("require_code") is True:
        return True
    if str(rec.get("category", "")).lower() == "code":
        return True
    chosen = str(rec.get("assistant_text") or rec.get("answer") or "")
    blocks = _COT_MOD.extract_fenced_code_blocks(chosen)
    return any(lang in ("python", "py", "python3", "rust", "rs") for lang, _ in blocks)


def evaluate_student_response(
    rec: Dict[str, Any],
    student_text: str,
    cfg: Any,
    truncated: bool = False,
    include_weak: bool = False,
) -> Tuple[bool, str]:
    """Grades a student rollout against ground truth, code execution, format & anti-repetition.

    Returns `(is_failure, reason)`. `is_failure == True` means this rollout is a high-signal
    rejected candidate for preference optimization.
    """
    raw = (student_text or "").strip()
    if len(raw) < 12:
        return True, "empty_or_tiny_response"

    thinking, answer, parse_err = _COT_MOD.extract_thinking_and_answer(raw)
    if parse_err is not None:
        return True, f"format_error:{parse_err}"

    for bad in ("<|message|>", "<|eom|>", "<|eot|>", "<|start|>", "to=self", "assistant to=user", "<think>", "</think>"):
        if bad in answer:
            return True, f"leaked_marker:{bad}"

    if len(answer.strip()) < 4:
        return True, "empty_answer"

    # Repetition check (catches both n-gram loops and cross-bullet phrase repetition!)
    rep_t, rep_t_reason, _ = _COT_MOD.detect_repetition(thinking, cfg, check_phrases=False)
    if rep_t:
        return True, f"repetition:think_{rep_t_reason}"
    rep_a, rep_a_reason, _ = _COT_MOD.detect_repetition(answer, cfg, check_phrases=True)
    if rep_a:
        return True, f"repetition:answer_{rep_a_reason}"

    # Math ground-truth check
    expected = _infer_expected_answer(rec)
    if expected is not None:
        ok, gt_reason = _COT_MOD.verify_expected_answer(answer, expected, cfg)
        if not ok:
            return True, f"math_wrong:{gt_reason}"

    # Code format + AST/exec/rustc check
    require_code = _infer_require_code(rec)
    if require_code:
        if "```" not in answer:
            return True, "code_error:missing_code_block"
        if cfg.verify_code:
            code_ok, code_reason = _COT_MOD.verify_code_blocks(answer, cfg)
            if not code_ok:
                return True, f"code_error:{code_reason}"
    elif cfg.verify_code and "```" in answer:
        code_ok, code_reason = _COT_MOD.verify_code_blocks(answer, cfg)
        if not code_ok:
            return True, f"code_error:{code_reason}"

    # Optional weak-negative criteria (truncated or degenerate shallow think vs strong teacher)
    if include_weak:
        if truncated:
            return True, "weak:truncated_max_tokens"
        chosen_think = str(rec.get("thinking") or "")
        if len(thinking) < 35 and len(chosen_think) >= 250:
            return True, f"weak:shallow_think({len(thinking)}_vs_{len(chosen_think)})"

    return False, "pass"


def build_preference_pair(
    rec: Dict[str, Any],
    rejected_text: str,
    reject_reason: str,
    min_diff_jaccard: float = 0.94,
) -> Optional[Dict[str, Any]]:
    """Constructs a clean `(prompt, chosen, rejected)` dict if chosen != rejected."""
    system = str(rec.get("system") or DEFAULT_SYSTEM_PROMPT).strip()
    prompt = str(rec.get("prompt") or "").strip()
    chosen = str(rec.get("assistant_text") or "").strip()
    if not chosen and rec.get("thinking") and rec.get("answer"):
        chosen = f"<think>\n{rec['thinking']}\n</think>\n\n{rec['answer']}"
    rejected = (rejected_text or "").strip()

    if not prompt or not chosen or not rejected:
        return None
    if chosen == rejected:
        return None
    if _text_token_jaccard(chosen, rejected) >= min_diff_jaccard:
        return None

    pid = str(rec.get("id") or _COT_MOD.make_prompt_id(str(rec.get("category", "custom")), prompt))
    return {
        "id": pid,
        "category": str(rec.get("category") or "custom"),
        "source": str(rec.get("source") or "onpolicy_mine"),
        "system": system,
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "reject_reason": reject_reason,
        "expected_answer": _infer_expected_answer(rec),
    }


def ingest_failures_jsonl(
    failures_path: pathlib.Path,
    cot_by_hash: Dict[str, Dict[str, Any]],
    excluded_hashes: Set[str],
    allow_eval_failures: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, int], int]:
    """Ingests failure records from `eval_suite.py` with strict test-set contamination guards.

    Returns `(mined_pairs, failure_category_weights, skipped_eval_count)`.
    Eval/test split rows are NEVER added to training pairs unless `allow_eval_failures=True`;
    instead, their categories boost sampling priority on disjoint training prompts!
    """
    pairs: List[Dict[str, Any]] = []
    cat_counts: Dict[str, int] = {}
    skipped_eval = 0

    if not failures_path.is_file():
        return pairs, cat_counts, skipped_eval

    with failures_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            cat = str(obj.get("category") or obj.get("suite") or obj.get("task") or "general").lower()
            if "math" in cat or "gsm" in cat:
                norm_cat = "math"
            elif "code" in cat or "python" in cat or "rust" in cat or "mbpp" in cat or "humaneval" in cat:
                norm_cat = "code"
            else:
                norm_cat = "analysis"
            cat_counts[norm_cat] = cat_counts.get(norm_cat, 0) + 1

            prompt = str(obj.get("prompt") or obj.get("question") or obj.get("problem") or "").strip()
            if not prompt:
                continue

            split_tag = str(obj.get("split") or "").strip().lower()
            bench_tag = str(obj.get("benchmark") or obj.get("suite") or "").strip().lower()
            src_tag = str(obj.get("source") or "").strip().lower()
            is_eval_row = (
                bool(obj.get("eval_split", False))
                or bool(obj.get("is_eval", False))
                or split_tag in ("test", "eval", "val", "validation")
                or (":test" in src_tag)
                or ("builtin_" in src_tag)
                or any(k in bench_tag for k in ("gsm8k", "math500", "math-500", "mbpp", "humaneval", "eval"))
                or is_prompt_contaminated(prompt, excluded_hashes)
            )
            if is_eval_row and not allow_eval_failures:
                skipped_eval += 1
                continue

            rejected = str(obj.get("response") or obj.get("student_response") or obj.get("rejected") or obj.get("output") or "").strip()
            if not rejected:
                continue

            # Resolve chosen verified teacher trace
            chosen = str(obj.get("chosen") or obj.get("reference") or "").strip()
            rec: Optional[Dict[str, Any]] = None
            if chosen:
                rec = {
                    "id": obj.get("id") or _COT_MOD.make_prompt_id(norm_cat, prompt),
                    "category": norm_cat,
                    "source": str(obj.get("source") or failures_path.name),
                    "system": str(obj.get("system") or DEFAULT_SYSTEM_PROMPT),
                    "prompt": prompt,
                    "assistant_text": chosen,
                    "expected_answer": obj.get("expected_answer") or obj.get("expected"),
                }
            else:
                for v in _prompt_variants(prompt):
                    h = prompt_hash(v)
                    if h in cot_by_hash:
                        rec = cot_by_hash[h]
                        break
            if rec is not None:
                reason = str(obj.get("failure_reason") or obj.get("reason") or obj.get("error") or "eval_failure_dump")
                pair = build_preference_pair(rec, rejected, f"external_failure:{reason}")
                if pair is not None:
                    pairs.append(pair)

    return pairs, cat_counts, skipped_eval


def load_cot_records(paths: Sequence[pathlib.Path], excluded_hashes: Set[str]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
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
                prompt = str(obj.get("prompt") or "").strip()
                asst = str(obj.get("assistant_text") or "").strip()
                if not asst and obj.get("thinking") and obj.get("answer"):
                    asst = f"<think>\n{obj['thinking']}\n</think>\n\n{obj['answer']}"
                    obj["assistant_text"] = asst
                if not prompt or not asst:
                    continue
                if is_prompt_contaminated(prompt, excluded_hashes):
                    continue
                pid = str(obj.get("id") or _COT_MOD.make_prompt_id(str(obj.get("category", "custom")), prompt))
                if pid in seen_ids:
                    continue
                seen_ids.add(pid)
                obj["id"] = pid
                records.append(obj)
    return records


def select_mining_candidates(
    records: Sequence[Dict[str, Any]],
    max_prompts: int,
    seed: int = 42,
    category_boost: Optional[Dict[str, int]] = None,
) -> List[Dict[str, Any]]:
    """Prioritizes hard verifiable math & code prompts plus diverse analysis/instruction prompts."""
    rng = random.Random(seed)
    buckets: Dict[str, List[Dict[str, Any]]] = {"math": [], "code": [], "other": []}
    for r in records:
        cat = str(r.get("category") or "").lower()
        if cat == "math" or _infer_expected_answer(r) is not None:
            buckets["math"].append(r)
        elif cat == "code" or _infer_require_code(r):
            buckets["code"].append(r)
        else:
            buckets["other"].append(r)

    # Prefer records with explicit ground-truth answers & hard_mix metadata first inside each bucket
    for k in buckets:
        rng.shuffle(buckets[k])
        buckets[k].sort(
            key=lambda r: (
                0 if (r.get("meta") or {}).get("hard_mix") else 1,
                0 if r.get("expected_answer") is not None else 1,
            )
        )

    w_math, w_code, w_other = 0.45, 0.35, 0.20
    if category_boost:
        bm = category_boost.get("math", 0)
        bc = category_boost.get("code", 0)
        bo = category_boost.get("analysis", 0)
        tot = bm + bc + bo
        if tot > 0:
            # Blend 50% base weights + 50% observed failure distribution
            w_math = 0.5 * w_math + 0.5 * (bm / tot)
            w_code = 0.5 * w_code + 0.5 * (bc / tot)
            w_other = max(0.10, 1.0 - w_math - w_code)

    n_math = int(max_prompts * w_math)
    n_code = int(max_prompts * w_code)
    n_other = max(0, max_prompts - n_math - n_code)

    chosen: List[Dict[str, Any]] = []
    chosen.extend(buckets["math"][:n_math])
    chosen.extend(buckets["code"][:n_code])
    chosen.extend(buckets["other"][:n_other])

    # Top up from remaining records if any bucket was smaller than target
    if len(chosen) < max_prompts:
        used_ids = {r["id"] for r in chosen}
        leftover = [r for r in records if r["id"] not in used_ids]
        rng.shuffle(leftover)
        chosen.extend(leftover[: max_prompts - len(chosen)])

    rng.shuffle(chosen)
    return chosen[:max_prompts]


_TRAILING_CHAT_END_RE = re.compile(r"(?:\s*(?:<\|im_end\|>|<\|endoftext\|>|<\|eot_id\|>))+\s*$")


def decode_student_generation(
    gen_ids: Sequence[int],
    eos_ids: Sequence[int],
    pad_token_id: Optional[int],
    decode_fn: Callable[[List[int]], str],
    max_new_tokens: int,
) -> Tuple[str, bool]:
    """Trims generated token IDs at the first EOS/pad token and preserves `<think>` & special markers."""
    stop_set: Set[int] = {int(x) for x in eos_ids}
    if pad_token_id is not None:
        stop_set.add(int(pad_token_id))
    trimmed: List[int] = []
    hit_stop = False
    for tok in gen_ids:
        t = int(tok)
        if t in stop_set:
            hit_stop = True
            break
        trimmed.append(t)
    truncated = (not hit_stop) and (len(gen_ids) >= max_new_tokens)
    text = decode_fn(trimmed)
    text = _TRAILING_CHAT_END_RE.sub("", text).strip()
    return text, truncated


def run_mine_pairs(args: argparse.Namespace) -> pathlib.Path:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    pairs_out = pathlib.Path(args.pairs_out)
    pairs_out.parent.mkdir(parents=True, exist_ok=True)
    mined_ids_path = pairs_out.parent / f"{pairs_out.name}.mined_ids.txt"

    exclude_paths = [pathlib.Path(p) for p in (args.exclude_prompts_jsonl or []) if p]
    excluded_hashes = load_excluded_prompt_hashes(exclude_paths)
    if excluded_hashes:
        print(f"[02b_train_dpo] Loaded {len(excluded_hashes)} excluded eval/test prompt hashes.")

    cot_paths = [pathlib.Path(p) for p in (args.cot_jsonl or []) if p]
    cot_records = load_cot_records(cot_paths, excluded_hashes)
    cot_by_hash: Dict[str, Dict[str, Any]] = {}
    for rec in cot_records:
        for v in _prompt_variants(str(rec.get("prompt") or "")):
            cot_by_hash[prompt_hash(v)] = rec

    existing_pair_ids: Set[str] = set()
    existing_pair_count = 0
    if pairs_out.is_file():
        with pairs_out.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    existing_pair_ids.add(str(obj.get("id", "")))
                    existing_pair_count += 1
                except json.JSONDecodeError:
                    continue

    already_mined_ids: Set[str] = set(existing_pair_ids)
    if mined_ids_path.is_file():
        for ln in mined_ids_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                already_mined_ids.add(ln.strip())

    # Ingest optional failures JSONL (with strict eval-split contamination guard)
    cat_boost: Dict[str, int] = {}
    if args.failures_jsonl:
        ext_pairs, cat_boost, skipped_eval = ingest_failures_jsonl(
            pathlib.Path(args.failures_jsonl),
            cot_by_hash=cot_by_hash,
            excluded_hashes=excluded_hashes,
            allow_eval_failures=bool(args.allow_eval_failures),
        )
        added_ext = 0
        if ext_pairs:
            with pairs_out.open("a", encoding="utf-8", buffering=1) as pf:
                for pair in ext_pairs:
                    if pair["id"] not in existing_pair_ids:
                        pf.write(json.dumps(pair, ensure_ascii=False) + "\n")
                        existing_pair_ids.add(pair["id"])
                        already_mined_ids.add(pair["id"])
                        existing_pair_count += 1
                        added_ext += 1
        print(
            f"[02b_train_dpo] Processed --failures-jsonl: added={added_ext}, "
            f"skipped_eval_contamination={skipped_eval}, category_weights={cat_boost}"
        )

    if not cot_records:
        if existing_pair_count > 0:
            print(f"[02b_train_dpo] No --cot-jsonl records to mine; using {existing_pair_count} existing pairs.")
            return pairs_out
        raise RuntimeError("No --cot-jsonl records available for Stage A pair mining.")

    candidates = select_mining_candidates(
        cot_records,
        max_prompts=args.mine_max_prompts,
        seed=args.seed,
        category_boost=cat_boost or None,
    )
    pending = [r for r in candidates if r["id"] not in already_mined_ids]
    print(
        f"[02b_train_dpo] Stage A mine-pairs: pool={len(cot_records)}, selected={len(candidates)}, "
        f"already_done={len(candidates) - len(pending)}, pending={len(pending)}, "
        f"existing_pairs={existing_pair_count}/{args.mine_target_pairs}"
    )
    if not pending or existing_pair_count >= args.mine_target_pairs:
        print("[02b_train_dpo] Stage A mining already satisfies target pairs.")
        return pairs_out

    model_src = args.model_dir or args.init_model_dir or args.model_id
    if not model_src:
        raise RuntimeError("Stage A mining requires --model-dir (or --init-model-dir / --model-id).")

    tok_src = model_src if (
        pathlib.Path(model_src).is_dir() and (pathlib.Path(model_src) / "tokenizer_config.json").is_file()
    ) else (args.model_id or model_src)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    print(f"[02b_train_dpo] Loading student BF16 checkpoint for batched mining: {model_src}")
    model = AutoModelForCausalLM.from_pretrained(
        model_src,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=True,
    ).to(device)
    model.eval()

    filter_cfg = _COT_MOD.FilterConfig(
        verify_code=bool(args.verify_code),
        code_exec_timeout=3.0,
        rustc_timeout=8.0,
    )

    bsz = max(1, args.mine_batch_size)
    mined_now = 0
    graded_now = 0
    reason_counts: Dict[str, int] = {}
    t0 = time.monotonic()

    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    eos_ids: List[int] = [int(tokenizer.eos_token_id)] if tokenizer.eos_token_id is not None else []
    if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id not in eos_ids:
        eos_ids.append(im_end_id)

    with pairs_out.open("a", encoding="utf-8", buffering=1) as pf, mined_ids_path.open("a", encoding="utf-8", buffering=1) as mf:
        for start in range(0, len(pending), bsz):
            if existing_pair_count + mined_now >= args.mine_target_pairs:
                break
            batch_recs = pending[start : start + bsz]
            prompts_text = [
                _TRAIN_MOD.format_qwen3_chat_parts(
                    str(r.get("system") or DEFAULT_SYSTEM_PROMPT),
                    str(r["prompt"]),
                    "",
                )[0]
                for r in batch_recs
            ]
            enc = tokenizer(
                prompts_text,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max(512, args.seq_len - args.mine_max_new_tokens),
                add_special_tokens=False,
            ).to(device)
            in_len = enc["input_ids"].shape[1]

            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": args.mine_max_new_tokens,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": eos_ids,
                "use_cache": True,
            }
            if args.mine_temperature > 0.0:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = args.mine_temperature
                gen_kwargs["top_p"] = 0.95
            else:
                gen_kwargs["do_sample"] = False

            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out_ids = model.generate(**enc, **gen_kwargs)

            for idx, rec in enumerate(batch_recs):
                gen_slice = out_ids[idx, in_len:]
                student_text, truncated = decode_student_generation(
                    gen_slice.tolist(),
                    eos_ids=eos_ids,
                    pad_token_id=tokenizer.pad_token_id,
                    decode_fn=lambda ids: tokenizer.decode(ids, skip_special_tokens=False),
                    max_new_tokens=args.mine_max_new_tokens,
                )
                graded_now += 1
                mf.write(rec["id"] + "\n")

                is_fail, reason = evaluate_student_response(
                    rec,
                    student_text,
                    filter_cfg,
                    truncated=truncated,
                    include_weak=bool(args.include_weak),
                )
                if is_fail:
                    pair = build_preference_pair(rec, student_text, reason)
                    if pair is not None:
                        pf.write(json.dumps(pair, ensure_ascii=False) + "\n")
                        mined_now += 1
                        key = reason.split(":", 1)[0]
                        reason_counts[key] = reason_counts.get(key, 0) + 1

            dt = max(1e-3, time.monotonic() - t0)
            total_pairs = existing_pair_count + mined_now
            print(
                f"[02b_train_dpo] Stage A: graded={graded_now}/{len(pending)} "
                f"mined={mined_now} (total_pairs={total_pairs}/{args.mine_target_pairs}, "
                f"{graded_now / dt:.2f} prompt/s) reasons={reason_counts}"
            )

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"[02b_train_dpo] Stage A complete: {existing_pair_count + mined_now} total pairs -> {pairs_out}"
    )
    return pairs_out


# ---------------------------------------------------------------------------
# Stage B: Reference-free SimPO + NLL Anchor Trainer
# ---------------------------------------------------------------------------
def load_preference_pairs(path: pathlib.Path, excluded_hashes: Set[str]) -> List[Dict[str, str]]:
    pairs: List[Dict[str, str]] = []
    seen: Set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            prompt = str(obj.get("prompt") or "").strip()
            chosen = str(obj.get("chosen") or "").strip()
            rejected = str(obj.get("rejected") or "").strip()
            system = str(obj.get("system") or DEFAULT_SYSTEM_PROMPT).strip()
            if not prompt or not chosen or not rejected or chosen == rejected:
                continue
            if is_prompt_contaminated(prompt, excluded_hashes):
                continue
            key = prompt_hash(prompt) + ":" + hashlib.sha256(rejected.encode("utf-8")).hexdigest()[:12]
            if key in seen:
                continue
            seen.add(key)
            pairs.append({"system": system, "prompt": prompt, "chosen": chosen, "rejected": rejected})
    return pairs


def _cosine_lr(step: int, warmup_steps: int, total_steps: int, base_lr: float, min_lr_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def run_train_simpo(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    pairs_path = pathlib.Path(args.pairs_jsonl or args.pairs_out)
    if not pairs_path.is_file():
        raise RuntimeError(f"Preference pairs JSONL not found: {pairs_path}")
    if not args.output_dir:
        raise RuntimeError("--output-dir is required for --train-simpo.")

    load_src = args.init_model_dir or args.model_dir or args.model_id
    if not load_src:
        raise RuntimeError("Stage B requires --model-dir, --init-model-dir, or --model-id.")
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

    exclude_paths = [pathlib.Path(p) for p in (args.exclude_prompts_jsonl or []) if p]
    excluded_hashes = load_excluded_prompt_hashes(exclude_paths)

    raw_pairs = load_preference_pairs(pairs_path, excluded_hashes)
    if not raw_pairs:
        raise RuntimeError(f"No valid preference pairs found in {pairs_path}")

    tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    def encode_no_special(text: str) -> List[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    rng = random.Random(args.seed)
    rng.shuffle(raw_pairs)

    tok_pairs: List[Dict[str, List[int]]] = []
    for p in raw_pairs:
        ex = build_simpo_token_pair(
            encode_no_special,
            p["system"],
            p["prompt"],
            p["chosen"],
            p["rejected"],
            args.seq_len,
        )
        if ex is not None:
            tok_pairs.append(ex)

    if not tok_pairs:
        raise RuntimeError("All preference pairs were empty after tokenization/truncation.")

    n_eval = max(1, min(args.max_eval_samples, int(len(tok_pairs) * args.eval_ratio)))
    if len(tok_pairs) <= 4:
        eval_pairs = tok_pairs[:1]
        train_pairs = tok_pairs
    else:
        eval_pairs = tok_pairs[:n_eval]
        train_pairs = tok_pairs[n_eval:]

    print(
        f"[02b_train_dpo] Stage B SimPO: src={load_src} mode={args.mode} optim={args.optim} "
        f"beta={args.simpo_beta} gamma={args.simpo_gamma} sft_weight={args.sft_weight} "
        f"train_pairs={len(train_pairs)} eval_pairs={len(eval_pairs)} seq_len={args.seq_len}"
    )

    # Load model (reference-free: only ONE model in VRAM!)
    attn_impl = "sdpa"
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
    else:
        model = AutoModelForCausalLM.from_pretrained(
            load_src,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_impl,
            trust_remote_code=True,
        )
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    lr = args.lr if args.lr > 0 else (5e-5 if args.mode == "qlora" else 5e-6)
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
        print(f"[02b_train_dpo] Falling back to torch.optim.AdamW ({opt_choice} unavailable: {exc})", file=sys.stderr)
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=args.weight_decay)

    steps_per_epoch = max(1, math.ceil(len(train_pairs) / args.grad_accum))
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    def _pair_step_forward(ex: Dict[str, List[int]]) -> Tuple[Any, Dict[str, float]]:
        c_ids = torch.tensor([ex["chosen_input_ids"]], dtype=torch.long, device=device)
        c_lbl = torch.tensor([ex["chosen_labels"]], dtype=torch.long, device=device)
        c_am = torch.tensor([ex["chosen_attention_mask"]], dtype=torch.long, device=device)
        r_ids = torch.tensor([ex["rejected_input_ids"]], dtype=torch.long, device=device)
        r_lbl = torch.tensor([ex["rejected_labels"]], dtype=torch.long, device=device)
        r_am = torch.tensor([ex["rejected_attention_mask"]], dtype=torch.long, device=device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            c_out = model(input_ids=c_ids, attention_mask=c_am, use_cache=False)
            avg_logp_c = compute_masked_avg_logp_torch(c_out.logits, c_lbl)
            del c_out

            r_out = model(input_ids=r_ids, attention_mask=r_am, use_cache=False)
            avg_logp_r = compute_masked_avg_logp_torch(r_out.logits, r_lbl)
            del r_out

            loss, metrics = compute_simpo_loss_torch(
                avg_logp_c,
                avg_logp_r,
                beta=args.simpo_beta,
                gamma=args.simpo_gamma,
                sft_weight=args.sft_weight,
                label_smoothing=args.label_smoothing,
            )
        return loss, metrics

    @torch.no_grad()
    def run_eval() -> Dict[str, float]:
        model.eval()
        agg = {"total_loss": 0.0, "simpo_loss": 0.0, "nll_loss": 0.0, "reward_acc": 0.0, "reward_gap": 0.0}
        for ex in eval_pairs:
            _, m = _pair_step_forward(ex)
            for k in agg:
                agg[k] += m[k]
        model.train()
        n = max(1, len(eval_pairs))
        return {k: v / n for k, v in agg.items()}

    init_eval = run_eval()
    print(
        f"[02b_train_dpo] Initial eval: loss={init_eval['total_loss']:.4f} "
        f"simpo={init_eval['simpo_loss']:.4f} nll={init_eval['nll_loss']:.4f} "
        f"reward_acc={100.0 * init_eval['reward_acc']:.1f}% gap={init_eval['reward_gap']:.4f}"
    )

    model.train()
    global_step = 0
    best_eval_loss = init_eval["total_loss"]
    t_start = time.monotonic()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(args.epochs):
        order = list(range(len(train_pairs)))
        random.Random(args.seed + epoch).shuffle(order)
        acc_metrics = {"total_loss": 0.0, "simpo_loss": 0.0, "nll_loss": 0.0, "reward_acc": 0.0, "reward_gap": 0.0}
        acc_n = 0

        for idx_in_ep, pair_idx in enumerate(order):
            loss, m = _pair_step_forward(train_pairs[pair_idx])
            (loss / args.grad_accum).backward()
            for k in acc_metrics:
                acc_metrics[k] += m[k]
            acc_n += 1

            is_boundary = ((idx_in_ep + 1) % args.grad_accum == 0) or (idx_in_ep + 1 == len(order))
            if not is_boundary:
                continue

            cur_lr = _cosine_lr(global_step, warmup_steps, total_steps, lr, min_lr_ratio=args.min_lr_ratio)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            if global_step % args.log_every == 0 or global_step == 1:
                elapsed = max(1e-3, time.monotonic() - t_start)
                sps = global_step / elapsed
                eta_m = max(0.0, (total_steps - global_step) / max(1e-6, sps) / 60.0)
                print(
                    f"[02b_train_dpo] step={global_step}/{total_steps} ep={epoch + 1} "
                    f"loss={acc_metrics['total_loss'] / acc_n:.4f} "
                    f"simpo={acc_metrics['simpo_loss'] / acc_n:.4f} "
                    f"nll={acc_metrics['nll_loss'] / acc_n:.4f} "
                    f"r_acc={100.0 * acc_metrics['reward_acc'] / acc_n:.1f}% "
                    f"gap={acc_metrics['reward_gap'] / acc_n:.4f} "
                    f"lr={cur_lr:.2e} ({sps:.2f} step/s, eta={eta_m:.1f}m)"
                )
            acc_metrics = {k: 0.0 for k in acc_metrics}
            acc_n = 0

            if args.eval_every > 0 and global_step % args.eval_every == 0:
                ev = run_eval()
                if ev["total_loss"] < best_eval_loss:
                    best_eval_loss = ev["total_loss"]
                print(
                    f"[02b_train_dpo] EVAL step={global_step} loss={ev['total_loss']:.4f} "
                    f"simpo={ev['simpo_loss']:.4f} nll={ev['nll_loss']:.4f} "
                    f"r_acc={100.0 * ev['reward_acc']:.1f}% gap={ev['reward_gap']:.4f}"
                )

            if args.max_steps > 0 and global_step >= args.max_steps:
                break
        if args.max_steps > 0 and global_step >= args.max_steps:
            break

    final_eval = run_eval()
    print(
        f"[02b_train_dpo] Final eval: loss={final_eval['total_loss']:.4f} "
        f"simpo={final_eval['simpo_loss']:.4f} nll={final_eval['nll_loss']:.4f} "
        f"r_acc={100.0 * final_eval['reward_acc']:.1f}% gap={final_eval['reward_gap']:.4f}"
    )

    # Export clean standalone BF16 HF checkpoint (auto-merging LoRA when mode == qlora)
    if args.mode == "qlora":
        adapter_dir = ckpt_root / "final_simpo_adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(adapter_dir)
        del model, optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print(f"[02b_train_dpo] Reloading {load_src} in BF16 and merging SimPO LoRA r={args.lora_r} -> {out_dir}")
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
        model.to(dtype=torch.bfloat16)
        model.save_pretrained(out_dir, safe_serialization=True)
        tokenizer.save_pretrained(out_dir)

    meta = {
        "init_model": load_src,
        "mode": args.mode,
        "optim": opt_choice,
        "lora_r": args.lora_r if args.mode == "qlora" else None,
        "use_rslora": bool(args.use_rslora) if args.mode == "qlora" else False,
        "simpo_beta": args.simpo_beta,
        "simpo_gamma": args.simpo_gamma,
        "sft_weight": args.sft_weight,
        "train_pairs": len(train_pairs),
        "eval_pairs": len(eval_pairs),
        "global_steps": global_step,
        "init_eval": init_eval,
        "final_eval": final_eval,
    }
    (out_dir / "simpo_train_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[02b_train_dpo] Saved clean BF16 SimPO checkpoint -> {out_dir}")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stage 2b: On-policy preference pair mining + reference-free SimPO trainer."
    )
    ap.add_argument("--mine-pairs", action="store_true", help="Run Stage A: mine on-policy student failure pairs")
    ap.add_argument("--train-simpo", action="store_true", help="Run Stage B: train reference-free SimPO + NLL anchor")

    # Model paths
    ap.add_argument("--model-id", default="", help="Base HF model ID (fallback for tokenizer/weights)")
    ap.add_argument("--model-dir", default="", help="SFT student BF16 HF checkpoint directory")
    ap.add_argument("--init-model-dir", default="", help="Alias for --model-dir warm-start checkpoint")
    ap.add_argument("--output-dir", default="", help="Output directory for clean BF16 SimPO HF checkpoint")
    ap.add_argument("--checkpoint-dir", default="", help="Intermediate LoRA adapter / checkpoint directory")

    # Data & contamination guards
    ap.add_argument("--cot-jsonl", action="append", default=[], help="Verified Muse-30B CoT JSONL(s) for Stage A (repeatable)")
    ap.add_argument("--failures-jsonl", default="", help="Optional eval_suite.py failures JSONL (eval splits auto-guarded)")
    ap.add_argument("--allow-eval-failures", action="store_true", help="Unsafe override: allow eval-split rows from --failures-jsonl")
    ap.add_argument("--exclude-prompts-jsonl", action="append", default=[], help="Held-out eval JSONL(s) to strictly exclude (repeatable)")
    ap.add_argument("--pairs-out", default="simpo_pairs.jsonl", help="Output JSONL path for Stage A mined pairs")
    ap.add_argument("--pairs-jsonl", default="", help="Input preference pairs JSONL for Stage B (defaults to --pairs-out)")

    # Stage A mining args
    ap.add_argument("--mine-max-prompts", type=int, default=4000, help="Max training prompts to roll out in Stage A")
    ap.add_argument("--mine-target-pairs", type=int, default=2500, help="Stop Stage A once this many pairs are collected")
    ap.add_argument("--mine-batch-size", type=int, default=16, help="Batched BF16 generation batch size on 5090")
    ap.add_argument("--mine-max-new-tokens", type=int, default=1536, help="Max tokens per student rollout")
    ap.add_argument("--mine-temperature", type=float, default=0.0, help="0.0 = exact greedy on-policy student rollout")
    ap.add_argument("--verify-code", action="store_true", default=True, help="Verify Python/Rust code blocks during mining")
    ap.add_argument("--no-verify-code", dest="verify_code", action="store_false", help="Disable code execution check in mining")
    ap.add_argument("--include-weak", action="store_true", help="Also capture truncated / shallow-think student outputs")

    # Stage B SimPO training args
    ap.add_argument("--mode", default="qlora", choices=["qlora", "full-bf16"])
    ap.add_argument("--optim", default="auto", choices=["auto", "adamw", "adamw_8bit", "paged_adamw_8bit"])
    ap.add_argument("--seq-len", type=int, default=3072)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.0, help="0 = auto (5e-5 qlora, 5e-6 full-bf16)")
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.10)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--lora-r", type=int, default=128)
    ap.add_argument("--lora-alpha", type=int, default=256)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--use-rslora", action="store_true", help="Enable Rank-Stabilized LoRA (recommended for r=128)")
    ap.add_argument("--simpo-beta", type=float, default=2.0, help="SimPO reward scaling beta")
    ap.add_argument("--simpo-gamma", type=float, default=1.0, help="SimPO target reward margin gamma")
    ap.add_argument("--sft-weight", type=float, default=0.15, help="NLL/SFT anchor weight on chosen completion")
    ap.add_argument("--label-smoothing", type=float, default=0.0, help="Optional symmetric label smoothing in [0, 0.5)")
    ap.add_argument("--eval-ratio", type=float, default=0.05)
    ap.add_argument("--max-eval-samples", type=int, default=128)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if not args.mine_pairs and not args.train_simpo:
        raise SystemExit("Specify at least one of --mine-pairs or --train-simpo.")
    if args.mine_pairs:
        pairs_path = run_mine_pairs(args)
        if not args.pairs_jsonl:
            args.pairs_jsonl = str(pairs_path)
    if args.train_simpo:
        run_train_simpo(args)


if __name__ == "__main__":
    main()
