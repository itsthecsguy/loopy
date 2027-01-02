#!/usr/bin/env python3
"""Stage 4a: Fast batched BF16 on-policy greedy rollout generator for DFlash-2 training.

Generates exact on-policy greedy trajectories directly from the final BF16 student
(`Muse-Distill-4B` or `Muse-Distill-1.7B`) over diverse prompts from `cot_merged.jsonl`
(math, code, analysis, chat).

Why on-policy rollouts transform DFlash-2 acceptance (`1.5-2.8` -> `4.0-6.0+ tok/step`):
- Training DFlash-2 only on Muse-30B's text suffers from severe exposure bias: for block
  slots `1..15`, the target logits `t_logits[n+s]` are conditioned on Muse-30B's tokens
  rather than the student's actual inference-time trajectory.
- On an on-policy greedy rollout of the student, `seq[n+1..n+15] == target_argmax[n+1..n+15]`
  across ALL 15 slots (~99-100% agreement), eliminating exposure bias completely.
- Each output JSONL row stores both human-readable text AND exact integer `token_ids` +
  `prompt_len`, so `04_train_dflash2.py` avoids BPE decode/re-encode drift and anchors
  windows exclusively inside the student's generated continuation.

Performance features for RTX 5090 (32.6 GiB VRAM):
- Length-bucketed left-padded batched greedy decoding (`batch_size=32..64`, BF16, SDPA).
- Stratified prompt selection across categories (math, code, analysis, chat).
- Mix of system-prompted and bare user prompts (`--no-system-ratio`, default 0.25) so
  the drafter generalizes to both system-prompted and bare `loopy` CLI chats.
- Crash-safe, line-buffered resumable JSONL output + automatic OOM batch-splitting fallback.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import random
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple


DEFAULT_SYSTEM_PROMPT = (
    "You are Muse, a direct, rigorous, and concise reasoning assistant. "
    "Think step by step carefully, verify your reasoning, and conclude with a clear, "
    "accurate final answer."
)


@dataclass
class RolloutPrompt:
    id: str
    category: str
    prompt: str
    system: str = DEFAULT_SYSTEM_PROMPT


def stable_prompt_id(prompt: str) -> str:
    return hashlib.sha256(prompt.strip().encode("utf-8")).hexdigest()[:16]


def should_include_system(prompt_id: str, no_system_ratio: float) -> bool:
    """Deterministically decides whether a prompt includes `<|im_start|>system`."""
    ratio = max(0.0, min(1.0, float(no_system_ratio)))
    if ratio <= 0.0:
        return True
    if ratio >= 1.0:
        return False
    h = int(hashlib.sha256(f"sys:{prompt_id}".encode("utf-8")).hexdigest()[:8], 16)
    return (h / float(0xFFFFFFFF)) >= ratio


def format_rollout_prompt(prompt: str, system: str = "", include_system: bool = True) -> str:
    """Formats a prompt into exact Qwen3 ChatML prefix ending at `<|im_start|>assistant\\n`."""
    usr_clean = prompt.strip()
    sys_clean = system.strip()
    if include_system and sys_clean:
        return (
            f"<|im_start|>system\n{sys_clean}<|im_end|>\n"
            f"<|im_start|>user\n{usr_clean}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
    return f"<|im_start|>user\n{usr_clean}<|im_end|>\n<|im_start|>assistant\n"


def trim_generated_tokens(
    gen_ids: Sequence[int],
    eos_ids: Sequence[int],
    pad_id: int,
) -> Tuple[List[int], bool]:
    """Keeps generated tokens up to and including the first EOS token.

    Strips any trailing pad tokens emitted after EOS in a batched generation step.
    Returns `(trimmed_token_ids, hit_eos)`.
    """
    eos_set = {int(x) for x in eos_ids if x is not None}
    out: List[int] = []
    for raw in gen_ids:
        tid = int(raw)
        if tid in eos_set:
            out.append(tid)
            return out, True
        if tid == pad_id and pad_id not in eos_set:
            break
        out.append(tid)
    return out, False


def _extract_prompt_row(obj: Dict[str, Any], default_system: str) -> Optional[RolloutPrompt]:
    prompt = str(obj.get("prompt") or obj.get("user") or obj.get("question") or "").strip()
    system = str(obj.get("system") or "").strip()
    if not prompt and isinstance(obj.get("messages"), list):
        for msg in obj["messages"]:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "")).lower()
            content = str(msg.get("content", "")).strip()
            if role == "system" and content and not system:
                system = content
            elif role == "user" and content:
                prompt = content
                break
    if not prompt:
        return None
    if not system:
        system = default_system
    pid = str(obj.get("id") or "").strip() or stable_prompt_id(prompt)
    cat = str(obj.get("category") or obj.get("domain") or "general").strip() or "general"
    return RolloutPrompt(id=pid, category=cat, prompt=prompt, system=system)


def load_seen_ids(output_path: pathlib.Path) -> Set[str]:
    seen: Set[str] = set()
    if not output_path.is_file():
        return seen
    with output_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                pid = obj.get("id")
                if pid is not None:
                    seen.add(str(pid))
            except json.JSONDecodeError:
                continue
    return seen


def load_and_select_prompts(
    jsonl_paths: Sequence[pathlib.Path],
    num_rollouts: int = 0,
    stratify: bool = True,
    seed: int = 42,
    shard_id: int = 0,
    num_shards: int = 1,
    default_system: str = DEFAULT_SYSTEM_PROMPT,
    seen_ids: Optional[Set[str]] = None,
) -> List[RolloutPrompt]:
    """Loads, deduplicates, stratifies, shards, and filters prompts deterministically."""
    if num_shards < 1 or not (0 <= shard_id < num_shards):
        raise ValueError(f"Invalid shard_id={shard_id} for num_shards={num_shards}")

    dedup: Dict[str, RolloutPrompt] = {}
    for p in jsonl_paths:
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                item = _extract_prompt_row(obj, default_system=default_system)
                if item is None:
                    continue
                key = item.prompt.strip()
                if key not in dedup:
                    dedup[key] = item

    all_items = list(dedup.values())
    rng = random.Random(seed)

    if stratify and all_items:
        by_cat: Dict[str, List[RolloutPrompt]] = {}
        for item in all_items:
            by_cat.setdefault(item.category, []).append(item)
        cat_names = sorted(by_cat.keys())
        for cname in cat_names:
            rng.shuffle(by_cat[cname])
        # Deterministic round-robin across categories so math/code/analysis/chat are all well-balanced
        selected: List[RolloutPrompt] = []
        target_n = num_rollouts if num_rollouts > 0 else len(all_items)
        idx_map = {c: 0 for c in cat_names}
        active = list(cat_names)
        while active and len(selected) < target_n:
            next_active: List[str] = []
            for cname in active:
                if len(selected) >= target_n:
                    break
                i = idx_map[cname]
                bucket = by_cat[cname]
                if i < len(bucket):
                    selected.append(bucket[i])
                    idx_map[cname] = i + 1
                    if i + 1 < len(bucket):
                        next_active.append(cname)
            active = next_active
    else:
        rng.shuffle(all_items)
        selected = all_items[:num_rollouts] if num_rollouts > 0 else all_items

    if num_shards > 1:
        selected = selected[shard_id::num_shards]

    if seen_ids:
        selected = [x for x in selected if x.id not in seen_ids]
    return selected


def bucket_prompts_by_length(
    tokenized_items: Sequence[Tuple[RolloutPrompt, List[int], bool]],
    batch_size: int,
) -> List[List[Tuple[RolloutPrompt, List[int], bool]]]:
    """Sorts prompts by token length and groups into low-padding batches."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    ordered = sorted(tokenized_items, key=lambda row: len(row[1]))
    return [list(ordered[i : i + batch_size]) for i in range(0, len(ordered), batch_size)]


def parse_jsonl_paths(raw_args: Sequence[str]) -> List[pathlib.Path]:
    paths: List[pathlib.Path] = []
    for entry in raw_args:
        for part in entry.split(","):
            s = part.strip()
            if s:
                paths.append(pathlib.Path(s))
    if not paths:
        raise ValueError("No --prompts-jsonl paths provided")
    return paths


def _resolve_eos_token_ids(tokenizer: Any) -> Tuple[List[int], int]:
    eos_ids: List[int] = []
    raw_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(raw_eos, int):
        eos_ids.append(raw_eos)
    elif isinstance(raw_eos, (list, tuple)):
        for x in raw_eos:
            if isinstance(x, int):
                eos_ids.append(x)

    for tok in ("<|im_end|>", "<|endoftext|>"):
        try:
            tid = tokenizer.convert_tokens_to_ids(tok)
            if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
                eos_ids.append(tid)
        except Exception:
            pass

    if not eos_ids:
        raise RuntimeError("Could not resolve any EOS token ID from tokenizer")

    pad_id = getattr(tokenizer, "pad_token_id", None)
    if not isinstance(pad_id, int) or pad_id < 0:
        pad_id = eos_ids[-1]
    return eos_ids, int(pad_id)


def generate_onpolicy_rollouts(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    out_path = pathlib.Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.no_resume and out_path.is_file():
        out_path.unlink()

    seen_ids = set() if args.no_resume else load_seen_ids(out_path)
    prompt_paths = parse_jsonl_paths(args.prompts_jsonl)
    prompts = load_and_select_prompts(
        jsonl_paths=prompt_paths,
        num_rollouts=args.num_rollouts,
        stratify=not args.no_stratify,
        seed=args.seed,
        shard_id=args.shard_id,
        num_shards=args.num_shards,
        default_system=args.default_system,
        seen_ids=seen_ids,
    )
    print(
        f"[04a_gen_onpolicy_rollouts] Selected {len(prompts)} pending prompts "
        f"(already completed={len(seen_ids)}, shard={args.shard_id}/{args.num_shards})."
    )
    if not prompts:
        print("[04a_gen_onpolicy_rollouts] Nothing left to generate; exiting cleanly.")
        return

    # Category summary
    cat_counts: Dict[str, int] = {}
    for p in prompts:
        cat_counts[p.category] = cat_counts.get(p.category, 0) + 1
    cat_str = ", ".join(f"{k}:{v}" for k, v in sorted(cat_counts.items()))
    print(f"[04a_gen_onpolicy_rollouts] Category mix: {cat_str}")

    print(f"[04a_gen_onpolicy_rollouts] Loading BF16 student model: {args.model_dir} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    tokenizer.padding_side = "left"
    eos_ids, pad_id = _resolve_eos_token_ids(tokenizer)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = pad_id

    # Pre-tokenize and filter prompts by length
    tokenized: List[Tuple[RolloutPrompt, List[int], bool]] = []
    skipped_long = 0
    for item in prompts:
        inc_sys = should_include_system(item.id, args.no_system_ratio)
        fmt = format_rollout_prompt(item.prompt, item.system, include_system=inc_sys)
        pids = tokenizer.encode(fmt, add_special_tokens=False)
        if len(pids) < 4:
            continue
        if len(pids) > args.max_prompt_tokens:
            skipped_long += 1
            continue
        tokenized.append((item, pids, inc_sys))

    print(
        f"[04a_gen_onpolicy_rollouts] Tokenized {len(tokenized)} prompts "
        f"(skipped_long={skipped_long} > {args.max_prompt_tokens} toks, eos_ids={eos_ids}, pad_id={pad_id})."
    )
    if not tokenized:
        raise RuntimeError("No prompts survived length filtering; increase --max-prompt-tokens.")

    model_kwargs: Dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "device_map": {"": f"cuda:{device.index or 0}" if device.type == "cuda" else "cpu"},
        "trust_remote_code": True,
    }
    if args.attn_impl != "auto":
        model_kwargs["attn_implementation"] = args.attn_impl

    try:
        model = AutoModelForCausalLM.from_pretrained(args.model_dir, **model_kwargs)
    except Exception as exc:
        if "attn_implementation" in model_kwargs:
            print(f"[04a_gen_onpolicy_rollouts] WARN: attn_implementation={args.attn_impl} failed ({exc}); falling back to default.")
            model_kwargs.pop("attn_implementation")
            model = AutoModelForCausalLM.from_pretrained(args.model_dir, **model_kwargs)
        else:
            raise

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Clear sampling fields on generation_config so greedy decode emits zero warnings
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.do_sample = False
        for attr in ("temperature", "top_p", "top_k", "min_p"):
            if hasattr(model.generation_config, attr):
                setattr(model.generation_config, attr, None)

    if args.use_compile and hasattr(torch, "compile"):
        try:
            model.forward = torch.compile(model.forward, dynamic=True)
            print("[04a_gen_onpolicy_rollouts] Enabled torch.compile(dynamic=True) on model.forward.")
        except Exception as exc:
            print(f"[04a_gen_onpolicy_rollouts] WARN: torch.compile failed ({exc}); running eager.")

    batches = bucket_prompts_by_length(tokenized, args.batch_size)
    source_model_name = pathlib.Path(args.model_dir).name

    def _run_batch(
        sub_batch: List[Tuple[RolloutPrompt, List[int], bool]],
    ) -> List[Tuple[RolloutPrompt, List[int], bool, List[int], bool]]:
        max_len = max(len(pids) for _, pids, _ in sub_batch)
        bsz = len(sub_batch)
        input_ids = torch.full((bsz, max_len), pad_id, device=device, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), device=device, dtype=torch.long)
        for idx, (_, pids, _) in enumerate(sub_batch):
            plen = len(pids)
            input_ids[idx, max_len - plen :] = torch.tensor(pids, device=device, dtype=torch.long)
            attention_mask[idx, max_len - plen :] = 1

        try:
            with torch.inference_mode():
                out_ids = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                    use_cache=True,
                    pad_token_id=pad_id,
                    eos_token_id=eos_ids,
                )
        except torch.cuda.OutOfMemoryError:
            if bsz <= 1:
                raise
            del input_ids, attention_mask
            torch.cuda.empty_cache()
            mid = bsz // 2
            print(f"[04a_gen_onpolicy_rollouts] WARN: OOM at batch_size={bsz}; splitting into {mid}+{bsz - mid}.")
            return _run_batch(sub_batch[:mid]) + _run_batch(sub_batch[mid:])

        out_cpu = out_ids[:, max_len:].detach().cpu().tolist()
        results: List[Tuple[RolloutPrompt, List[int], bool, List[int], bool]] = []
        for (item, pids, inc_sys), raw_gen in zip(sub_batch, out_cpu):
            gen_trimmed, hit_eos = trim_generated_tokens(raw_gen, eos_ids=eos_ids, pad_id=pad_id)
            results.append((item, pids, inc_sys, gen_trimmed, hit_eos))
        return results

    t0 = time.monotonic()
    total_written = 0
    total_short = 0
    total_gen_tokens = 0
    total_eos = 0

    with out_path.open("a", encoding="utf-8", buffering=1) as fout:
        for bi, batch in enumerate(batches, start=1):
            batch_results = _run_batch(batch)
            for item, pids, inc_sys, gen_ids, hit_eos in batch_results:
                gen_len = len(gen_ids)
                total_gen_tokens += gen_len
                if hit_eos:
                    total_eos += 1
                if gen_len < args.min_new_tokens:
                    total_short += 1
                    continue
                full_ids = pids + gen_ids
                asst_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
                rec = {
                    "id": item.id,
                    "category": item.category,
                    "system": item.system if inc_sys else "",
                    "prompt": item.prompt,
                    "assistant_text": asst_text,
                    "prompt_len": len(pids),
                    "gen_len": gen_len,
                    "hit_eos": hit_eos,
                    "on_policy": True,
                    "source_model": source_model_name,
                    "token_ids": full_ids,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                total_written += 1
            fout.flush()

            if bi % args.log_every == 0 or bi == len(batches):
                dt = max(1e-3, time.monotonic() - t0)
                done_prompts = total_written + total_short
                tok_s = total_gen_tokens / dt
                avg_gen = total_gen_tokens / max(1, done_prompts)
                eos_pct = 100.0 * total_eos / max(1, done_prompts)
                rem_batches = len(batches) - bi
                eta_min = (rem_batches * (dt / bi)) / 60.0
                print(
                    f"[04a_gen_onpolicy_rollouts] batch={bi}/{len(batches)} written={total_written} "
                    f"short={total_short} gen_toks={total_gen_tokens:,} ({tok_s:,.0f} tok/s) "
                    f"avg_len={avg_gen:.0f} eos={eos_pct:.1f}% eta={eta_min:.1f}m",
                    flush=True,
                )

    dt = max(1e-3, time.monotonic() - t0)
    print(
        f"[04a_gen_onpolicy_rollouts] DONE: wrote {total_written} on-policy rollouts "
        f"({total_gen_tokens:,} gen tokens, {total_gen_tokens / dt:,.0f} tok/s) -> {out_path}"
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Generate exact batched BF16 on-policy greedy student rollouts for DFlash-2 training."
    )
    ap.add_argument("--model-dir", required=True, help="Final BF16 HF student checkpoint directory")
    ap.add_argument(
        "--prompts-jsonl",
        required=True,
        nargs="+",
        help="Input JSONL file(s) with prompts (e.g. cot_merged.jsonl; comma-separated or space-separated)",
    )
    ap.add_argument("--output", required=True, help="Output JSONL path for on-policy rollouts")
    ap.add_argument("--num-rollouts", type=int, default=15000, help="Target rollouts to generate (0 = all)")
    ap.add_argument("--batch-size", type=int, default=48, help="Batch size for left-padded greedy generation (32-64)")
    ap.add_argument("--max-prompt-tokens", type=int, default=512, help="Skip prompts exceeding this token length")
    ap.add_argument("--max-new-tokens", type=int, default=640, help="Max greedy tokens generated per rollout")
    ap.add_argument("--min-new-tokens", type=int, default=32, help="Drop rollouts shorter than this token count")
    ap.add_argument(
        "--no-system-ratio",
        type=float,
        default=0.25,
        help="Fraction of prompts formatted without <|im_start|>system for chat generalization",
    )
    ap.add_argument("--default-system", default=DEFAULT_SYSTEM_PROMPT, help="Fallback system prompt")
    ap.add_argument("--no-stratify", action="store_true", help="Disable category-stratified prompt sampling")
    ap.add_argument("--shard-id", type=int, default=0, help="Shard index (0-based) for multi-GPU rollout generation")
    ap.add_argument("--num-shards", type=int, default=1, help="Total number of shards")
    ap.add_argument(
        "--attn-impl",
        default="sdpa",
        choices=["auto", "sdpa", "flash_attention_2", "eager"],
        help="Transformers attention implementation (default: sdpa)",
    )
    ap.add_argument("--use-compile", action="store_true", help="Optional torch.compile(dynamic=True) with safe fallback")
    ap.add_argument("--no-resume", action="store_true", help="Overwrite output JSONL instead of resuming")
    ap.add_argument("--log-every", type=int, default=5, help="Log progress every N batches")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    generate_onpolicy_rollouts(args)


if __name__ == "__main__":
    main()
