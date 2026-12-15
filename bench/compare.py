#!/usr/bin/env python3
"""Interleaved benchmark and greedy-token parity comparison between loopy and llama.cpp."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shlex
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llama_runner import (  # noqa: E402
    LlamaServerSession,
    default_assistant_path,
    default_model_path,
    default_q2_k_path,
    load_prompts,
    parse_trailing_json,
    run_llama_bench,
)


REPO_ROOT = Path(__file__).resolve().parent.parent


def parse_csv_or_list(values: list[str] | str) -> list[str]:
    if isinstance(values, str):
        values = [values]
    out: list[str] = []
    for item in values:
        for part in item.split(","):
            s = part.strip()
            if s:
                out.append(s)
    return out


def resolve_loopy_cmd(loopy_bin: str | None, skip_build: bool = False) -> list[str]:
    if loopy_bin:
        # Keep spaces and Windows path separators intact for a literal file.
        # Wrapper commands (e.g. cargo run --release --) still accept arguments.
        binary = Path(loopy_bin)
        if binary.is_file():
            return [str(binary.resolve())]
        return shlex.split(loopy_bin)
    if not skip_build:
        subprocess.run(
            ["cargo", "build", "--release", "-p", "loopy-cli"],
            cwd=str(REPO_ROOT),
            check=True,
        )
    executable = "loopy.exe" if sys.platform == "win32" else "loopy"
    release_bin = REPO_ROOT / "target/release" / executable
    if release_bin.exists():
        return [str(release_bin)]
    return ["cargo", "run", "--release", "-p", "loopy-cli", "--"]


def model_info(command: list[str], model: Path) -> dict[str, Any]:
    """Use the GGUF metadata so renaming a checkpoint cannot change the benchmark."""
    result = subprocess.run(
        [*command, "inspect", str(model), "--json"], cwd=REPO_ROOT,
        capture_output=True, encoding="utf-8",
    )
    if result.returncode:
        raise RuntimeError(f"loopy inspect failed for {model} (rc={result.returncode}): {result.stderr[-2000:]}")
    return json.loads(result.stdout)


def default_prompts(info: dict[str, Any]) -> Path:
    bench = REPO_ROOT / "bench"
    arch = info["architecture"]
    if arch in ("inkling2", "inkling2_loop"):
        if not isinstance(info.get("has_chat_template"), bool):
            raise ValueError("This loopy binary does not report chat template support. Set --prompts-json explicitly.")
        return bench / ("prompts_inkling2.json" if info["has_chat_template"] else "prompts_inkling2_base.json")
    if arch == "qwen4exp":
        return bench / "prompts_qwen4.json"
    return bench / "prompts.json"


def run_loopy_bench(
    loopy_cmd: list[str],
    model_path: Path,
    assistant_path: Path | None,
    prompts_json: Path,
    spec_mode: str,
    draft_len: int | None,
    max_tokens: int,
    skip_synthetic: bool = False,
    skip_prompts: bool = False,
    fp16_acc: bool = False,
    profile: bool = False,
    no_pack: bool = False,
    draft_conf: float | None = None,
    draft_shortlist: int | None = None,
    batch_size: int = 0,
) -> dict[str, Any]:
    cmd = list(loopy_cmd) + [
        "bench",
        "--model",
        str(model_path),
        "--prompts-json",
        str(prompts_json),
        "--spec",
        spec_mode,
        "--max-tokens",
        str(max_tokens),
        "--json",
    ]
    if draft_len is not None:
        cmd.extend(["--draft-len", str(draft_len)])
    if assistant_path is not None and spec_mode in ("mtp", "auto"):
        cmd.extend(["--assistant", str(assistant_path)])
    if skip_synthetic:
        cmd.append("--skip-synthetic")
    if skip_prompts:
        cmd.append("--skip-prompts")
    if fp16_acc:
        cmd.append("--fp16-acc")
    if profile:
        cmd.append("--profile")
    if no_pack:
        cmd.append("--no-pack")
    if draft_conf is not None:
        cmd.extend(["--draft-conf", str(draft_conf)])
    if draft_shortlist is not None:
        cmd.extend(["--draft-shortlist", str(draft_shortlist)])
    if batch_size > 0:
        cmd.extend(["--batch", str(batch_size)])

    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"loopy bench failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"stderr:\n{proc.stderr[-2000:]}\nstdout:\n{proc.stdout[-1000:]}"
        )
    return parse_trailing_json(proc.stdout)


def summarize(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"median": 0.0, "mean": 0.0, "stdev": 0.0, "min": 0.0, "max": 0.0}
    return {
        "median": float(statistics.median(vals)),
        "mean": float(statistics.fmean(vals)),
        "stdev": float(statistics.stdev(vals)) if len(vals) > 1 else 0.0,
        "min": float(min(vals)),
        "max": float(max(vals)),
    }


def check_token_parity(got_ids: list[int], ref_ids: list[int]) -> dict[str, Any]:
    if not ref_ids:
        return {
            "exact_match": False,
            "matched_prefix": 0,
            "matched_total": 0,
            "compared": 0,
            "first_mismatch_idx": None,
            "got_len": len(got_ids),
            "ref_len": 0,
            "note": "missing reference tokens",
        }
    n_cmp = min(len(got_ids), len(ref_ids))
    mismatch = next((i for i in range(n_cmp) if got_ids[i] != ref_ids[i]), None)
    matched = mismatch if mismatch is not None else n_cmp
    matched_total = sum(1 for i in range(n_cmp) if got_ids[i] == ref_ids[i])
    exact = mismatch is None and len(got_ids) == len(ref_ids)
    res: dict[str, Any] = {
        "exact_match": exact,
        "matched_prefix": matched,
        "matched_total": matched_total,
        "compared": n_cmp,
        "got_len": len(got_ids),
        "ref_len": len(ref_ids),
        "first_mismatch_idx": mismatch,
    }
    if mismatch is not None:
        res["got_token"] = got_ids[mismatch]
        res["ref_token"] = ref_ids[mismatch]
    return res


def saved_greedy_tokens(row: dict[str, Any], max_tokens: int) -> list[int]:
    ids = row.get(f"greedy_{max_tokens}_token_ids")
    if not ids and max_tokens <= 128:
        ids = row.get("greedy_128_token_ids")
    return list(ids or [])[:max_tokens]


def prompt_ids_match(entries: list[dict[str, Any]], expected: list[int] | None) -> bool | None:
    """Some older references only recorded generated tokens."""
    if not expected:
        return None
    return bool(entries) and all(entry.get("prompt_token_ids") == expected for entry in entries)


def score_prompt_rounds(
    entries: list[dict[str, Any]], ref_ids: list[int], max_tokens: int, expected_rounds: int
) -> dict[str, Any]:
    """Report the first failing round. Only the requested budget can shorten the reference."""
    reference = ref_ids[:max_tokens]
    if not entries or len(entries) != expected_rounds:
        result = check_token_parity([], reference)
        result["note"] = f"expected {expected_rounds} rounds, found {len(entries)}"
        return result
    for entry in entries:
        got = [int(t) for t in entry.get("token_ids") or []]
        result = check_token_parity(got, reference)
        if not result["exact_match"]:
            return result
    return result


def score_batch_slots(
    entries: list[dict[str, Any]], refs: dict[str, dict[str, Any]], max_tokens: int, batch_size: int
) -> dict[str, Any]:
    """Count every scheduled slot, including missing outputs and missing references."""
    passed = total = checked_inputs = 0
    first = None
    # Reports from earlier releases only contain the input token count.
    has_inputs = any("prompt_token_ids" in entry for entry in entries)
    for round_number, entry in enumerate(entries, 1):
        streams = entry.get("streams") or []
        inputs = entry.get("prompt_token_ids") or {}
        expected = batch_size or len(streams)
        seen = set()
        for index, stream in enumerate(streams):
            slot = stream.get("slot", index)
            pid = stream.get("prompt_id")
            got = [int(t) for t in stream.get("token_ids") or []]
            ref = refs.get(pid) or {}
            parity = check_token_parity(got, (ref.get("token_ids") or [])[:max_tokens])
            ref_inputs = ref.get("prompt_token_ids") or []
            if ref_inputs:
                if has_inputs:
                    checked_inputs += 1
                    if inputs.get(pid) != ref_inputs:
                        parity.update(exact_match=False, note="missing or different batch prompt tokens")
                if stream.get("prompt_tokens", len(ref_inputs)) != len(ref_inputs):
                    parity.update(exact_match=False, note="different batch prompt length")
            if type(slot) is not int or slot not in range(expected) or slot in seen:
                parity.update(exact_match=False, note="invalid or duplicate batch slot")
            else:
                seen.add(slot)
            if parity["exact_match"]:
                passed += 1
            elif first is None:
                first = {"slot": slot, "prompt_id": pid, "round": round_number, **parity}
        total += max(expected, len(streams))
        if len(seen) < expected and first is None:
            missing = next(slot for slot in range(expected) if slot not in seen)
            first = {"round": round_number, "slot": missing, "note": "missing batch slot"}
    return {
        "passed_slots": passed,
        "input_ids_checked_slots": checked_inputs,
        "total_slots": total,
        "all_pass": total > 0 and passed == total and first is None,
        "first_failure": first,
    }


def format_parity_label(p: dict[str, Any]) -> str:
    if not p.get("ref_len", p.get("compared", 0)):
        return "NO_REF"
    if p.get("note"):
        return f"FAIL {p['note']}"
    if p["exact_match"]:
        return f"PASS {p['matched_prefix']}/{p['ref_len']}"
    idx = p["first_mismatch_idx"]
    mt = p.get("matched_total", p.get("matched_prefix", 0))
    if idx is None:
        return f"LEN {p['got_len']}/{p['ref_len']}"
    return f"FAIL {mt}/{p['ref_len']} @{idx} ({p['got_token']}!={p['ref_token']})"


DEFAULT_PRECISION_REFERENCE = REPO_ROOT / "bench/results/qwen4_f32_reference.json"
INKLING2_PRECISION_REFERENCE = REPO_ROOT / "bench/results/inkling2_f32_reference.json"
# A reference step whose top-1 minus top-2 logit gap is below this counts as a near-tie:
# an engine that picks the runner-up there is within ordinary fp16/int8 rounding noise.
DEFAULT_NEAR_TIE = 0.25


def load_precision_reference(path: Path | None, model_path: Path) -> dict[str, Any] | None:
    """Load the f32/f64 CPU reference written by `loopy reference`.

    Returns None when the file is missing or was made from a different GGUF, so a
    reference never gets applied to the wrong model.
    """
    if path is None or not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        ref = json.load(f)
    ref_model = Path(str(ref.get("model", ""))).name
    if ref_model and ref_model != Path(model_path).name:
        print(
            f"precision reference {path} is for {ref_model}, not {Path(model_path).name}; skipping",
            file=sys.stderr,
        )
        return None
    try:
        ref["_path"] = str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        ref["_path"] = str(path)
    return ref


def check_reference_parity(
    got_ids: list[int],
    ref_prompt: dict[str, Any] | None,
    near_tie: float,
    got_prompt_ids: list[int] | None = None,
) -> dict[str, Any]:
    """Compare a greedy run with the precision reference for one prompt.

    At the first divergence it reports the reference margin (top-1 minus top-2) and the
    reference logit gap between its own token and the engine's token. When that gap is
    below `near_tie` the engine picked a token the reference nearly picked too.
    """
    if not ref_prompt:
        return {"status": "no_ref"}
    ref_ids = [int(t) for t in ref_prompt.get("token_ids") or []]
    if not ref_ids:
        return {"status": "no_ref"}
    ref_prompt_ids = ref_prompt.get("prompt_token_ids") or []
    if got_prompt_ids and ref_prompt_ids and list(got_prompt_ids) != list(ref_prompt_ids):
        return {"status": "prompt_mismatch"}
    n_cmp = min(len(got_ids), len(ref_ids))
    div = next((i for i in range(n_cmp) if got_ids[i] != ref_ids[i]), None)
    steps = ref_prompt.get("steps") or []
    res: dict[str, Any] = {
        "status": "match" if div is None and len(got_ids) >= len(ref_ids) else "diff",
        "compared": n_cmp,
        "ref_len": len(ref_ids),
        "first_divergence": div,
        "ref_min_margin": ref_prompt.get("min_margin"),
        "ref_near_ties": sum(1 for st in steps if float(st.get("margin", 1e9)) < near_tie),
    }
    if div is None:
        if len(got_ids) < len(ref_ids):
            res["status"] = "short"
        return res
    st = steps[div] if div < len(steps) else {}
    margin = float(st.get("margin", float("nan")))
    top = st.get("top") or []
    got_tok = got_ids[div]
    gap = None
    for tok, logit in top:
        if int(tok) == got_tok:
            gap = float(top[0][1]) - float(logit)
            break
    cand = (st.get("cand") or {})
    for _, pair in cand.items():
        if gap is None and int(pair[0]) == got_tok:
            gap = float(top[0][1]) - float(pair[1]) if top else None
    res.update(
        {
            "ref_token": ref_ids[div],
            "got_token": got_tok,
            "ref_margin": margin,
            "ref_gap": gap,
            "outside_ref_topk": gap is None,
            "near_tie": margin < near_tie,
        }
    )
    return res


def format_reference_label(p: dict[str, Any]) -> str:
    status = p.get("status", "no_ref")
    if status == "no_ref":
        return "NO_REF"
    if status == "prompt_mismatch":
        return "PROMPT_MISMATCH"
    if status == "match":
        return f"MATCH {p['compared']}/{p['ref_len']}"
    if status == "short":
        return f"SHORT {p['compared']}/{p['ref_len']}"
    gap = p.get("ref_gap")
    gap_s = f"gap {gap:.2f}" if gap is not None else "gap >top-k"
    tie = " near-tie" if p.get("near_tie") else ""
    short = " ids-short" if p.get("note") else ""
    return f"DIFF @{p['first_divergence']} (m {p['ref_margin']:.2f}, {gap_s}){tie}{short}"


def apply_precision_reference(
    prompt_summary: dict[str, Any],
    raw_rounds: list[dict[str, Any]],
    ref: dict[str, Any] | None,
    near_tie: float,
) -> dict[str, Any]:
    """Attach reference parity to every prompt/label row; return a per-label digest.

    Across rounds the earliest divergence wins, so a run that only sometimes drifts
    still shows up.
    """
    if ref is None:
        return {}
    ref_prompts = ref.get("prompts") or {}
    per_label: dict[str, dict[str, Any]] = {}
    for rnd in raw_rounds:
        for label, rows in (rnd.get("prompts") or {}).items():
            for row in rows:
                pid = row.get("id")
                got = [int(t) for t in row.get("token_ids") or []]
                rp = check_reference_parity(
                    got, ref_prompts.get(pid), near_tie, row.get("prompt_token_ids")
                )
                if label.startswith("llama:") and int(row.get("generated_tokens", len(got))) > len(got):
                    rp["note"] = "llama streamed fewer token ids than it generated"
                prev = per_label.setdefault(label, {}).get(pid)
                d_new = rp.get("first_divergence")
                d_old = prev.get("first_divergence") if prev else None
                if prev is None or (d_new is not None and (d_old is None or d_new < d_old)):
                    per_label[label][pid] = rp
    digest: dict[str, Any] = {}
    for label, by_pid in per_label.items():
        for pid, rp in by_pid.items():
            if pid in prompt_summary and label in prompt_summary[pid]:
                prompt_summary[pid][label]["ref_parity"] = rp
        digest[label] = {
            "match": sum(1 for rp in by_pid.values() if rp.get("status") == "match"),
            "prompts": len(by_pid),
            "diverged_at_near_tie": sum(1 for rp in by_pid.values() if rp.get("near_tie")),
        }
    return digest


def append_reference_md(lines: list[str], summary: dict[str, Any]) -> None:
    ref = summary.get("precision_reference")
    if not ref:
        return
    lines.append("## Precision Reference Parity")
    lines.append("")
    lines.append(f"Reference: `{ref['path']}`. Method: {ref.get('method') or 'CPU reference'}.")
    lines.append("")
    lines.append(
        "`m` is the reference top-1 minus top-2 logit at an engine's first divergence and "
        "`gap` is how far below the reference's token the engine's token sits. "
        f"A divergence with `m < {ref['near_tie']}` is marked near-tie: the reference "
        "barely prefers its own token there, so fp16 rounding alone can flip it. "
        "Ref near-ties counts such steps along the reference's own 128 tokens."
    )
    lines.append("")
    lines.append("| Prompt | Ref min margin | Ref near-ties | " + " | ".join(f"`{l}`" for l in ref["labels"]) + " |")
    lines.append("| --- | ---: | ---: | " + " | ".join("---" for _ in ref["labels"]) + " |")
    for pid, modes in summary.get("prompts", {}).items():
        cells = []
        mm = None
        nt = None
        for label in ref["labels"]:
            rp = (modes.get(label) or {}).get("ref_parity") or {}
            if mm is None and rp.get("ref_min_margin") is not None:
                mm = rp["ref_min_margin"]
                nt = rp.get("ref_near_ties")
            cells.append(format_reference_label(rp))
        mm_s = f"{mm:.3f}" if mm is not None else "-"
        nt_s = str(nt) if nt is not None else "-"
        lines.append(f"| `{pid}` | {mm_s} | {nt_s} | " + " | ".join(cells) + " |")
    lines.append("")
    for label, d in ref.get("digest", {}).items():
        lines.append(
            f"- `{label}`: {d['match']}/{d['prompts']} prompts match the reference; "
            f"{d['diverged_at_near_tie']} of the divergences are near-ties"
        )
    lines.append("")


def run_single_stream_suite(
    *,
    suite_name: str,
    model_path: Path,
    assistant_path: Path | None,
    prompts_json: Path,
    prompts: list[dict[str, Any]],
    loopy_cmd: list[str],
    loopy_specs: list[str],
    llama_modes: list[str],
    rounds: int,
    max_tokens: int,
    draft_len: int | None,
    ctx_size: int,
    fp16_acc: bool,
    no_pack: bool,
    draft_conf: float | None,
    draft_shortlist: int | None,
    skip_synthetic: bool,
    skip_prompts: bool,
    loopy_only: bool,
    baseline_refs: dict[str, dict[str, Any]],
    llama_stored: dict[str, Any] | None = None,
) -> dict[str, Any]:
    has_assistant = assistant_path is not None and assistant_path.exists()
    prompt_ids = [p["id"] for p in prompts]
    if len(set(prompt_ids)) != len(prompt_ids):
        raise ValueError("Prompt IDs must be unique within a benchmark suite")
    syn_samples: dict[str, dict[str, list[dict[str, float]]]] = {}
    prompt_samples: dict[str, dict[str, list[dict[str, Any]]]] = {pid: {} for pid in prompt_ids}
    raw_rounds: list[dict[str, Any]] = []

    def record_synthetic(engine: str, data: dict[str, Any]) -> None:
        for key, metrics in data.items():
            syn_samples.setdefault(key, {}).setdefault(engine, []).append(
                {
                    "tok_per_sec": float(metrics.get("tok_per_sec", 0.0)),
                    "wall_ms": float(metrics.get("wall_ms", 0.0)),
                    "eff_gb_s": float(metrics.get("eff_gb_s", 0.0)),
                }
            )

    def record_prompt_run(engine_label: str, row: dict[str, Any]) -> None:
        pid = row["id"]
        drafted = int(row.get("spec_drafted", 0))
        accepted = int(row.get("spec_accepted", 0))
        gen_toks = int(row.get("generated_tokens", len(row.get("token_ids", []))))
        verify_steps = int(row.get("verify_steps", 0))
        mean_accept = float(row.get("mean_accept_len", 0.0))
        if mean_accept <= 0.0:
            if verify_steps > 0:
                mean_accept = gen_toks / verify_steps
            elif drafted > 0:
                steps_est = max(1, gen_toks - accepted)
                mean_accept = gen_toks / steps_est
            else:
                mean_accept = 1.0
        accept_rate = float(row.get("spec_accept_rate", (accepted / drafted) if drafted > 0 else 0.0))

        prompt_samples.setdefault(pid, {}).setdefault(engine_label, []).append(
            {
                "prompt_tokens": int(row.get("prompt_tokens", 0)),
                "generated_tokens": gen_toks,
                "ttft_ms": float(row.get("ttft_ms", 0.0)),
                "prefill_tok_s": float(row.get("prefill_tok_s", 0.0)),
                "decode_tok_s": float(row.get("decode_tok_s", 0.0)),
                "eff_gb_s": float(row.get("eff_gb_s", 0.0)),
                "mean_accept_len": mean_accept,
                "spec_accept_rate": accept_rate,
                "peak_rss_bytes": float(row.get("peak_rss_bytes", 0)),
                "token_ids": [int(t) for t in (row.get("token_ids") or [])],
                "prompt_token_ids": [int(t) for t in (row.get("prompt_token_ids") or [])],
            }
        )

    if llama_stored is not None:
        # Stored llama.cpp runs (Mac mode): every recorded sample counts as one llama round.
        if not skip_synthetic:
            for key, row in (llama_stored.get("synthetic") or {}).items():
                n = int(row.get("n_prompt", 0)) + int(row.get("n_gen", 0))
                for tps in row.get("samples_tok_s") or [row.get("tok_per_sec", 0.0)]:
                    record_synthetic("llama", {key: {"tok_per_sec": tps, "wall_ms": 1000.0 * n / max(tps, 1e-9)}})
        stored_rows: dict[str, list[dict[str, Any]]] = {}
        if not skip_prompts:
            for mode in llama_modes:
                runs = (((llama_stored.get("modes") or {}).get(mode) or {}).get("runs_by_length") or {}).get(str(max_tokens)) or []
                rows = []
                for row in runs:
                    row = dict(row)
                    if not isinstance(row.get("prompt_token_ids"), list):
                        row["prompt_token_ids"] = (baseline_refs.get(row.get("id"), {}) or {}).get("prompt_token_ids", [])
                    record_prompt_run(f"llama:{mode}", row)
                    rows.append(row)
                stored_rows[f"llama:{mode}"] = rows
        raw_rounds.append({"round": 0, "order": "stored_llama", "prompts": stored_rows})

    for r in range(1, rounds + 1):
        print(f"\n=== [{suite_name}] Interleaved Round {r}/{rounds} ===", file=sys.stderr)
        round_rec: dict[str, Any] = {
            "round": r,
            "order": "llama_first" if r % 2 == 1 else "loopy_first",
        }
        engines = ["llama", "loopy"] if r % 2 == 1 else ["loopy", "llama"]
        if loopy_only or llama_stored is not None:
            engines = ["loopy"]

        if not skip_synthetic:
            for eng in engines:
                if eng == "llama":
                    l_syn = run_llama_bench(model_path, reps=1)
                    record_synthetic("llama", l_syn)
                    round_rec["llama_synthetic"] = l_syn
                else:
                    o_res = run_loopy_bench(
                        loopy_cmd=loopy_cmd,
                        model_path=model_path,
                        assistant_path=assistant_path if has_assistant else None,
                        prompts_json=prompts_json,
                        spec_mode="off",
                        draft_len=draft_len,
                        max_tokens=max_tokens,
                        skip_synthetic=False,
                        skip_prompts=True,
                        fp16_acc=fp16_acc,
                        no_pack=no_pack,
                        draft_conf=draft_conf,
                        draft_shortlist=draft_shortlist,
                    )
                    o_syn = o_res.get("synthetic") or {}
                    record_synthetic("loopy", o_syn)
                    round_rec["loopy_synthetic"] = o_syn

        if not skip_prompts:
            l_items = [("llama", m) for m in llama_modes] if llama_stored is None else []
            o_items = [("loopy", s) for s in loopy_specs]
            schedule: list[tuple[str, str]] = []
            max_len = max(len(l_items), len(o_items))
            for i in range(max_len):
                pair = [
                    l_items[i] if i < len(l_items) else None,
                    o_items[i] if i < len(o_items) else None,
                ]
                if r % 2 == 0:
                    pair.reverse()
                for item in pair:
                    if item is not None:
                        schedule.append(item)

            round_prompts: dict[str, Any] = {}
            for eng, mode in schedule:
                label = f"{eng}:{mode}"
                print(f"  Running [{suite_name}] {label}...", file=sys.stderr)
                if eng == "llama":
                    with LlamaServerSession(
                        model_path=model_path,
                        assistant_path=assistant_path if mode in ("draft-mtp", "mtp") else None,
                        spec_mode=mode,
                        draft_len=draft_len if draft_len is not None else 3,
                        ctx_size=ctx_size,
                    ) as srv:
                        srv.warmup()
                        rows = []
                        for p in prompts:
                            fmt = p.get("formatted_prompt") or p["prompt"]
                            res = srv.complete(
                                fmt,
                                max_tokens=max_tokens,
                                temp=float(p.get("temp", 0.0)),
                            )
                            res["id"] = p["id"]
                            res["peak_rss_bytes"] = srv.peak_rss_bytes
                            record_prompt_run(label, res)
                            rows.append(res)
                        round_prompts[label] = rows
                else:
                    o_res = run_loopy_bench(
                        loopy_cmd=loopy_cmd,
                        model_path=model_path,
                        assistant_path=assistant_path if has_assistant else None,
                        prompts_json=prompts_json,
                        spec_mode=mode,
                        draft_len=draft_len,
                        max_tokens=max_tokens,
                        skip_synthetic=True,
                        skip_prompts=False,
                        fp16_acc=fp16_acc,
                        no_pack=no_pack,
                        draft_conf=draft_conf,
                        draft_shortlist=draft_shortlist,
                    )
                    top_rss = int(o_res.get("peak_rss_bytes", 0))
                    rows = o_res.get("prompts") or []
                    counts = Counter(row["id"] for row in rows)
                    for row in rows:
                        # A duplicate in this round cannot cover a missing result in another.
                        if counts[row["id"]] != 1:
                            continue
                        if not row.get("peak_rss_bytes") and top_rss:
                            row["peak_rss_bytes"] = top_rss
                        record_prompt_run(label, row)
                    round_prompts[label] = rows
            round_rec["prompts"] = round_prompts

        raw_rounds.append(round_rec)

    syn_summary: dict[str, Any] = {}
    for key, eng_map in syn_samples.items():
        syn_summary[key] = {}
        for eng, entries in eng_map.items():
            syn_summary[key][eng] = {
                "tok_per_sec": summarize([e["tok_per_sec"] for e in entries]),
                "wall_ms": summarize([e["wall_ms"] for e in entries]),
                "eff_gb_s": summarize([e["eff_gb_s"] for e in entries]),
            }

    prompt_summary: dict[str, Any] = {}
    all_parity_ok = skip_prompts or bool(prompt_ids and loopy_specs and rounds > 0)
    for pid in prompt_ids:
        if not skip_prompts:
            for spec in loopy_specs:
                prompt_samples[pid].setdefault(f"loopy:{spec}", [])
        prompt_summary[pid] = {}
        ref_row = baseline_refs.get(pid, {})
        ref_ids = saved_greedy_tokens(ref_row, max_tokens)
        if not ref_ids:
            live = prompt_samples[pid].get("llama:none") or prompt_samples[pid].get("loopy:off")
            ref_row = live[0] if live else {}
            ref_ids = ref_row.get("token_ids") or []

        for label, entries in prompt_samples.get(pid, {}).items():
            expected_rounds = rounds if label.startswith("loopy:") else len(entries)
            parity = score_prompt_rounds(entries, ref_ids, max_tokens, expected_rounds)
            prompt_tok_match = prompt_ids_match(entries, ref_row.get("prompt_token_ids"))
            if label.startswith("loopy:") and (not parity["exact_match"] or prompt_tok_match is False):
                all_parity_ok = False

            prompt_summary[pid][label] = {
                "prompt_tokens": entries[0]["prompt_tokens"] if entries else 0,
                "generated_tokens": entries[0]["generated_tokens"] if entries else 0,
                "ttft_ms": summarize([e["ttft_ms"] for e in entries]),
                "prefill_tok_s": summarize([e["prefill_tok_s"] for e in entries]),
                "decode_tok_s": summarize([e["decode_tok_s"] for e in entries]),
                "eff_gb_s": summarize([e["eff_gb_s"] for e in entries]),
                "mean_accept_len": summarize([e["mean_accept_len"] for e in entries]),
                "spec_accept_rate": summarize([e["spec_accept_rate"] for e in entries]),
                "peak_rss_bytes": summarize([e["peak_rss_bytes"] for e in entries]),
                "parity": parity,
                "prompt_tokens_exact_match": prompt_tok_match,
            }

    return {
        "model": str(model_path),
        "all_loopy_greedy_parity_pass": all_parity_ok,
        "synthetic": syn_summary,
        "prompts": prompt_summary,
        "raw_rounds": raw_rounds,
    }


def run_batch_suite(
    *,
    model_path: Path,
    prompts_json: Path,
    prompts: list[dict[str, Any]],
    loopy_cmd: list[str],
    batch_size: int,
    rounds: int,
    max_tokens: int,
    ctx_size: int,
    fp16_acc: bool,
    no_pack: bool,
    loopy_only: bool,
    baseline_refs: dict[str, dict[str, Any]],
    fallback_refs: dict[str, dict[str, Any]] | None = None,
    llama_stored: dict[str, Any] | None = None,
) -> dict[str, Any]:
    samples: dict[str, list[dict[str, Any]]] = {}
    raw_rounds: list[dict[str, Any]] = []
    batch_key = f"batch{batch_size}"
    llama_label = f"llama:np{batch_size}"
    loopy_label = f"loopy:{batch_key}"
    # Give every llama-server slot the full single-stream context. With 3072 per slot the
    # 3029-token long_context prompt ran out of room after about 43 generated tokens, so llama.cpp
    # generated fewer tokens than loopy and Ollama in the same batch.
    ctx_total = batch_size * ctx_size
    if llama_stored is not None:
        for run in llama_stored.get("runs") or []:
            samples.setdefault(llama_label, []).append(run)

    for r in range(1, rounds + 1):
        print(f"\n=== [batch={batch_size}] Interleaved Round {r}/{rounds} ===", file=sys.stderr)
        engines = ["llama", "loopy"] if r % 2 == 1 else ["loopy", "llama"]
        if loopy_only or llama_stored is not None:
            engines = ["loopy"]
        round_rec: dict[str, Any] = {"round": r, "order": engines}

        for eng in engines:
            if eng == "llama":
                print(f"  Running {llama_label}...", file=sys.stderr)
                with LlamaServerSession(
                    model_path=model_path,
                    spec_mode="none",
                    ctx_size=ctx_total,
                    n_parallel=batch_size,
                ) as srv:
                    srv.warmup()
                    res = srv.complete_batch(prompts, batch_size=batch_size, max_tokens=max_tokens)
                samples.setdefault(llama_label, []).append(res)
                round_rec[llama_label] = res
            else:
                print(f"  Running {loopy_label}...", file=sys.stderr)
                o_res = run_loopy_bench(
                    loopy_cmd=loopy_cmd,
                    model_path=model_path,
                    assistant_path=None,
                    prompts_json=prompts_json,
                    spec_mode="off",
                    draft_len=3,
                    max_tokens=max_tokens,
                    skip_synthetic=True,
                    skip_prompts=True,
                    fp16_acc=fp16_acc,
                    no_pack=no_pack,
                    batch_size=batch_size,
                )
                b_obj = (o_res.get("batches") or {}).get(batch_key)
                if not b_obj:
                    raise RuntimeError(
                        f"loopy bench --batch {batch_size} --json did not return batches.{batch_key}"
                    )
                if not b_obj.get("peak_rss_bytes"):
                    b_obj["peak_rss_bytes"] = int(o_res.get("peak_rss_bytes", 0))
                if not b_obj.get("aggregate_e2e_gen_tok_s") and b_obj.get("total_wall_ms", 0) > 0:
                    b_obj["aggregate_e2e_gen_tok_s"] = b_obj["total_generated_tokens"] / (
                        b_obj["total_wall_ms"] / 1000.0
                    )
                samples.setdefault(loopy_label, []).append(b_obj)
                round_rec[loopy_label] = b_obj

        raw_rounds.append(round_rec)

    summary_modes: dict[str, Any] = {}
    all_batch_parity_ok = False
    refs = dict(fallback_refs or {})
    for pid, row in baseline_refs.items():
        ids = saved_greedy_tokens(row, max_tokens)
        if ids:
            refs[pid] = {"token_ids": ids, "prompt_token_ids": row.get("prompt_token_ids")}
    # In a batch-only interleaved run, llama can still provide an independent
    # reference. Never use a loopy batch as evidence for its own correctness.
    live_llama = {}
    for entry in samples.get(llama_label, []):
        for stream in entry.get("streams") or []:
            if stream.get("prompt_id") and stream.get("token_ids"):
                live_llama.setdefault(stream["prompt_id"], stream)

    for label, entries in samples.items():
        references = {**live_llama, **refs} if label == loopy_label else refs
        slot_parity = score_batch_slots(entries, references, max_tokens, batch_size)
        if label == loopy_label:
            all_batch_parity_ok = slot_parity["all_pass"] and len(entries) == rounds

        summary_modes[label] = {
            "batch_size": batch_size,
            "total_prompt_tokens": entries[0].get("total_prompt_tokens", 0) if entries else 0,
            "total_generated_tokens": entries[0].get("total_generated_tokens", 0) if entries else 0,
            "total_wall_ms": summarize([float(e.get("total_wall_ms", 0.0)) for e in entries]),
            "prefill_ms": summarize([float(e.get("prefill_ms", 0.0)) for e in entries]),
            "decode_ms": summarize([float(e.get("decode_ms", 0.0)) for e in entries]),
            "aggregate_decode_tok_s": summarize([float(e.get("aggregate_decode_tok_s", 0.0)) for e in entries]),
            "aggregate_e2e_gen_tok_s": summarize(
                [
                    float(
                        e.get(
                            "aggregate_e2e_gen_tok_s",
                            e.get("total_generated_tokens", 0) / max(1e-6, e.get("total_wall_ms", 0.0) / 1000.0),
                        )
                    )
                    for e in entries
                ]
            ),
            "aggregate_total_tok_s": summarize([float(e.get("aggregate_total_tok_s", 0.0)) for e in entries]),
            "per_stream_decode_tok_s": summarize([float(e.get("per_stream_decode_tok_s", 0.0)) for e in entries]),
            "mean_ttft_ms": summarize([float(e.get("mean_ttft_ms", 0.0)) for e in entries]),
            "eff_gb_s": summarize([float(e.get("eff_gb_s", 0.0)) for e in entries]),
            "peak_rss_bytes": summarize([float(e.get("peak_rss_bytes", 0.0)) for e in entries]),
            "slot_parity": slot_parity,
        }

    return {
        "batch_size": batch_size,
        "rounds": rounds,
        "all_loopy_batch_parity_pass": all_batch_parity_ok,
        "modes": summary_modes,
        "raw_rounds": raw_rounds,
    }


def append_synthetic_md(lines: list[str], title: str, syn: dict[str, Any]) -> None:
    if not syn:
        return
    lines.append(f"## {title}")
    lines.append("")
    lines.append(
        "| Case | llama.cpp tok/s | loopy tok/s | Speedup | llama.cpp ms | loopy ms | loopy GB/s |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for key in ("pp128", "pp512", "pp2048", "tg128", "tg256"):
        row = syn.get(key)
        if not row:
            continue
        lt = row.get("llama", {}).get("tok_per_sec", {}).get("median", 0.0)
        ot = row.get("loopy", {}).get("tok_per_sec", {}).get("median", 0.0)
        lw = row.get("llama", {}).get("wall_ms", {}).get("median", 0.0)
        ow = row.get("loopy", {}).get("wall_ms", {}).get("median", 0.0)
        ogb = row.get("loopy", {}).get("eff_gb_s", {}).get("median", 0.0)
        sp = f"{(ot / lt):.2f}x" if (lt > 0 and ot > 0) else "N/A"
        lt_s = f"{lt:.2f}" if lt > 0 else "N/A"
        lw_s = f"{lw:.2f}" if lw > 0 else "N/A"
        ot_s = f"{ot:.2f}" if ot > 0 else "N/A"
        ow_s = f"{ow:.2f}" if ow > 0 else "N/A"
        ogb_s = f"{ogb:.1f}" if ogb > 0 else "N/A"
        lines.append(
            f"| `{key}` | {lt_s} | {ot_s} | {sp} | {lw_s} | {ow_s} | {ogb_s} |"
        )
    lines.append("")


def append_prompts_md(lines: list[str], title: str, prompt_table: dict[str, Any]) -> None:
    if not prompt_table:
        return
    lines.append(f"## {title}")
    lines.append("")
    lines.append(
        "| Prompt | Engine / Spec | Prompt Toks | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Mean Accept | Accept Rate | Peak RSS (GB) | Greedy Parity | Ref Parity |"
    )
    lines.append(
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |"
    )
    for pid, modes in prompt_table.items():
        for engine_label, stats in modes.items():
            pt = stats.get("prompt_tokens", 0)
            ttft = stats.get("ttft_ms", {}).get("median", 0.0)
            pp = stats.get("prefill_tok_s", {}).get("median", 0.0)
            tg = stats.get("decode_tok_s", {}).get("median", 0.0)
            mal = stats.get("mean_accept_len", {}).get("median", 1.0)
            ar = stats.get("spec_accept_rate", {}).get("median", 0.0) * 100.0
            rss = stats.get("peak_rss_bytes", {}).get("median", 0.0) / 1e9
            par = format_parity_label(stats.get("parity", {}))
            if stats.get("prompt_tokens_exact_match") is False:
                par = "FAIL prompt tokens"
            rpar = format_reference_label(stats.get("ref_parity", {}))
            lines.append(
                f"| `{pid}` | `{engine_label}` | {pt} | {ttft:.1f} | {pp:.1f} | {tg:.2f} | {mal:.2f} | {ar:.1f}% | {rss:.2f} | {par} | {rpar} |"
            )
    lines.append("")


def single_stream_rows(summary: dict[str, Any], label: str) -> dict[str, dict[str, Any]]:
    """First available single-stream reference for each prompt in a saved run."""
    refs = {}
    for rnd in summary.get("raw_rounds") or []:
        for row in (rnd.get("prompts") or {}).get(label) or []:
            if row.get("id") and row.get("token_ids"):
                refs.setdefault(row["id"], row)
    return refs


def rescore_prompt_parity(
    summary: dict[str, Any], reference_label: str, baseline: dict[str, dict[str, Any]] | None = None
) -> None:
    refs = single_stream_rows(summary, reference_label) if baseline is None else baseline
    budget = int(summary.get("max_tokens", 128))
    rounds = [r for r in summary.get("raw_rounds") or [] if r.get("order") != "stored_llama"]
    for pid, modes in (summary.get("prompts") or {}).items():
        ref_row = refs.get(pid, {})
        tokens = ref_row.get("token_ids", []) if baseline is None else saved_greedy_tokens(ref_row, budget)
        for label, stats in modes.items():
            if not label.startswith("loopy:"):
                continue
            rows = []
            for rnd in rounds:
                matches = [
                    row for row in (rnd.get("prompts") or {}).get(label, [])
                    if row.get("id") == pid
                ]
                if len(matches) == 1:
                    rows.append(matches[0])
            stats["parity"] = score_prompt_rounds(rows, tokens, budget, int(summary.get("rounds", len(rounds))))
            stats["prompt_tokens_exact_match"] = prompt_ids_match(rows, ref_row.get("prompt_token_ids"))
    summary["parity_reference"] = f"live {reference_label}" if baseline is None else reference_label
    refresh_parity_summary(summary)


def refresh_parity_summary(summary: dict[str, Any]) -> None:
    """Recalculate overall flags after replacing data or changing the comparison reference."""
    batches = summary.get("batches") or ([summary["batch"]] if summary.get("batch") else [])
    if batches:
        summary["batch"] = batches[0]
    prompt_checks = [
        stats.get("parity", {}).get("exact_match", False)
        and stats.get("prompt_tokens_exact_match") is not False
        for modes in (summary.get("prompts") or {}).values()
        for label, stats in modes.items() if label.startswith("loopy:")
    ]
    batch_checks = [batch.get("all_loopy_batch_parity_pass", False) for batch in batches]
    checks = prompt_checks + batch_checks
    passed = bool(checks) and all(checks)
    summary["all_q4_greedy_parity_pass"] = passed
    q2 = summary.get("q2_k")
    summary["all_loopy_greedy_parity_pass"] = passed and (
        q2 is None or q2.get("all_loopy_greedy_parity_pass", False)
    )


def rescore_batch_parity_single(summary: dict[str, Any]) -> None:
    """Compare every slot with that engine's own single-stream greedy output."""
    rescore_batch_parity(summary, None)


def rescore_batch_parity(summary: dict[str, Any], common: dict[str, dict[str, Any]] | None) -> None:
    labels = {"loopy": "loopy:off", "llama": "llama:none"}
    refs = {engine: single_stream_rows(summary, label) for engine, label in labels.items()}
    max_tokens = int(summary.get("max_tokens", 128))
    for batch in summary.get("batches") or ([summary["batch"]] if summary.get("batch") else []):
        rounds = batch.get("raw_rounds") or []
        checks = []
        for label, st in (batch.get("modes") or {}).items():
            engine = label.split(":", 1)[0]
            entries = [rnd.get(label) or {} for rnd in rounds]
            if engine == "loopy":
                expected = int(batch.get("rounds", summary.get("rounds", len(entries))))
                entries.extend({} for _ in range(expected - len(entries)))
            parity = score_batch_slots(
                entries, refs.get(engine, {}) if common is None else common,
                max_tokens, int(batch.get("batch_size", 0)),
            )
            parity["reference"] = labels.get(engine, "unknown") if common is None else "baseline"
            st["slot_parity"] = parity
            if engine == "loopy":
                checks.append(parity["all_pass"])
        batch["all_loopy_batch_parity_pass"] = bool(checks) and all(checks)
    summary["batch_parity_reference"] = "single" if common is None else "baseline"
    refresh_parity_summary(summary)


def build_markdown_report(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# loopy vs llama.cpp Benchmark Comparison")
    lines.append("")
    lines.append(f"- Timestamp (UTC): `{summary['generated_at_utc']}`")
    lines.append(f"- Model: `{summary['model']}`")
    if summary.get("assistant_model"):
        lines.append(f"- Assistant MTP model: `{summary['assistant_model']}`")
    elif summary.get("builtin_mtp"):
        lines.append("- Assistant MTP model: `built-in (nextn_predict_layers)`")
    if summary.get("q2_model"):
        lines.append(f"- Turbo Q2_K model: `{summary['q2_model']}`")
    if summary.get("parity_reference"):
        lines.append(f"- Greedy parity reference: `{summary['parity_reference']}`")
    if summary.get("precision_reference"):
        lines.append(
            f"- Precision reference: `{summary['precision_reference']['path']}` (Ref Parity column)"
        )
    lines.append(f"- Interleaved rounds: `{summary['rounds']}`")
    lines.append(f"- Max generated tokens per prompt: `{summary['max_tokens']}`")
    dl = summary.get("draft_len")
    lines.append(
        f"- Draft length: `{dl}`"
        if dl is not None
        else "- Draft length: `native defaults (loopy K_max=6, or 3 for MoE models with IQ-quantized experts; suffix=4; llama.cpp 3)`"
    )
    lines.append("")

    append_synthetic_md(
        lines,
        "Synthetic Throughput (Median Across Interleaved Rounds)",
        summary.get("synthetic", {}),
    )
    append_prompts_md(
        lines,
        "End-to-End Prompt Suite (Median Across Interleaved Rounds)",
        summary.get("prompts", {}),
    )
    append_reference_md(lines, summary)

    batches = summary.get("batches")
    if not batches and summary.get("batch"):
        batches = [summary["batch"]]
    for batch in batches or []:
        if not batch or not batch.get("modes"):
            continue
        bsz = batch["batch_size"]
        lines.append(f"## Concurrent Batch-{bsz} Throughput (Median Across Interleaved Rounds)")
        lines.append("")
        if summary.get("batch_parity_reference") == "single":
            lines.append(
                "Slot parity compares every slot with the same engine's single-stream greedy output "
                "(`loopy:off`, `llama:none`)."
            )
            lines.append("")
        lines.append(
            "| Engine | Slots | Total Wall (ms) | Aggregate Decode (tok/s) | E2E Gen (tok/s) | Aggregate Total (tok/s) | Per-Stream Decode (tok/s) | Mean TTFT (ms) | Eff GB/s | Peak RSS (GB) | Slot Parity |"
        )
        lines.append(
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"
        )
        for label, st in batch["modes"].items():
            wall = st["total_wall_ms"]["median"]
            agg_dec = st["aggregate_decode_tok_s"]["median"]
            agg_e2e = st["aggregate_e2e_gen_tok_s"]["median"]
            agg_tot = st["aggregate_total_tok_s"]["median"]
            per_s = st["per_stream_decode_tok_s"]["median"]
            m_ttft = st["mean_ttft_ms"]["median"]
            gb_s = st["eff_gb_s"]["median"]
            rss = st["peak_rss_bytes"]["median"] / 1e9
            sp = st["slot_parity"]
            if sp["total_slots"] == 0:
                sp_lbl = "NO_REF"
            elif sp["all_pass"]:
                sp_lbl = f"PASS {sp['passed_slots']}/{sp['total_slots']}"
            else:
                sp_lbl = f"FAIL {sp['passed_slots']}/{sp['total_slots']}"
            gb_str = f"{gb_s:.1f}" if gb_s > 0 else "N/A"
            lines.append(
                f"| `{label}` | {bsz} | {wall:.1f} | {agg_dec:.2f} | {agg_e2e:.2f} | {agg_tot:.2f} | {per_s:.2f} | {m_ttft:.1f} | {gb_str} | {rss:.2f} | {sp_lbl} |"
            )
        lines.append("")

    q2 = summary.get("q2_k")
    if q2:
        append_synthetic_md(
            lines,
            "Turbo Q2_K Synthetic Throughput (Median Across Interleaved Rounds)",
            q2.get("synthetic", {}),
        )
        append_prompts_md(
            lines,
            "Turbo Q2_K End-to-End Prompt Suite (Median Across Interleaved Rounds)",
            q2.get("prompts", {}),
        )

    return "\n".join(lines)


def attach_precision_reference(
    summary: dict[str, Any], ref: dict[str, Any] | None, near_tie: float
) -> None:
    if ref is None:
        return
    digest = apply_precision_reference(
        summary.get("prompts", {}), summary.get("raw_rounds") or [], ref, near_tie
    )
    labels: list[str] = []
    for modes in summary.get("prompts", {}).values():
        for label in modes:
            if label not in labels:
                labels.append(label)
    summary["precision_reference"] = {
        "path": ref["_path"],
        "method": ref.get("method"),
        "accum": ref.get("accum"),
        "near_tie": near_tie,
        "labels": labels,
        "digest": digest,
    }


def rescore(args: argparse.Namespace) -> int:
    with open(args.rescore, "r", encoding="utf-8") as f:
        summary = json.load(f)
    ref_path = args.precision_reference
    if "inkling" in Path(summary.get("model", "")).name.lower() and ref_path == DEFAULT_PRECISION_REFERENCE:
        ref_path = INKLING2_PRECISION_REFERENCE
    ref = load_precision_reference(ref_path, Path(summary.get("model", "")))
    if ref is None:
        print("No compatible precision reference. Rescoring greedy tokens only.", file=sys.stderr)
    else:
        attach_precision_reference(summary, ref, args.near_tie)
    reference = summary.get("parity_reference") or "live llama:none"
    if args.baseline_json is not None:
        data = json.loads(args.baseline_json.read_text(encoding="utf-8"))
        budget = int(summary["max_tokens"])
        baseline = data.get("reference_prompts") or {}
        refs = {
            pid: {"token_ids": saved_greedy_tokens(row, budget), "prompt_token_ids": row.get("prompt_token_ids")}
            for pid, row in baseline.items()
        }
        rescore_prompt_parity(summary, str(args.baseline_json), baseline)
    else:
        label = "loopy:off" if reference == "live loopy:off" else "llama:none"
        refs = single_stream_rows(summary, label)
        rescore_prompt_parity(summary, label)
    rescore_batch_parity(summary, None if args.batch_parity_ref == "single" else refs)
    out_json = args.rescore.with_suffix(".rescored.json")
    out_md = args.rescore.with_suffix(".rescored.md")
    md_text = build_markdown_report(summary)
    out_md.write_text(md_text, encoding="utf-8")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(md_text)
    print(f"Saved {out_md} and {out_json}", file=sys.stderr)
    return 0 if summary["all_loopy_greedy_parity_pass"] else 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=default_model_path())
    parser.add_argument("--assistant", type=Path, default=None)
    parser.add_argument(
        "--builtin-mtp",
        action="store_true",
        help="Enable MTP without an external --assistant GGUF (for models with built-in nextn layers like Qwen4)",
    )
    parser.add_argument("--q2-model", type=Path, default=None)
    parser.add_argument(
        "--prompts-json",
        type=Path,
        help="Prompt suite. Defaults to the model's architecture and available chat template.",
    )
    parser.add_argument(
        "--baseline-json",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--q2-baseline-json",
        type=Path,
        default=REPO_ROOT / "bench/results/llama_q2_k.json",
    )
    parser.add_argument("--loopy-bin", type=str, default=None)
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument(
        "--specs",
        "--spec",
        dest="specs",
        nargs="+",
        default=["off,suffix,mtp,auto"],
        help="loopy spec modes to benchmark (comma or space separated)",
    )
    parser.add_argument(
        "--llama-modes",
        nargs="+",
        default=["none,ngram-simple,draft-mtp"],
        help="llama.cpp spec modes to benchmark (comma or space separated)",
    )
    parser.add_argument(
        "--q2-specs",
        nargs="+",
        default=["off,mtp,auto"],
        help="loopy spec modes to benchmark for Turbo Q2_K",
    )
    parser.add_argument(
        "--q2-llama-modes",
        nargs="+",
        default=["none,draft-mtp"],
        help="llama.cpp spec modes to benchmark for Turbo Q2_K",
    )
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument(
        "--draft-len",
        type=int,
        default=None,
        help="Override draft length K (default: native engine defaults: loopy K_max=6, llama.cpp 3)",
    )
    parser.add_argument("--draft-conf", type=float, default=None)
    parser.add_argument("--draft-shortlist", type=int, default=None)
    parser.add_argument("--batch", type=int, default=0, help="Also run interleaved batch-N comparison (e.g. 8)")
    parser.add_argument(
        "--batch-sizes",
        nargs="+",
        default=None,
        help="Run interleaved batch comparisons for comma/space-separated sizes (e.g. 8,16)",
    )
    parser.add_argument("--v2", action="store_true", help="Run full v2 suite (Q4_0 single + batch 8 + Q2_K if downloaded)")
    parser.add_argument("--ctx-size", type=int, default=8192)
    parser.add_argument("--fp16-acc", action="store_true")
    parser.add_argument(
        "--precision-reference",
        type=Path,
        default=DEFAULT_PRECISION_REFERENCE,
        help="CPU f32/f64 reference JSON from `loopy reference` (adds the Ref Parity column)",
    )
    parser.add_argument(
        "--near-tie",
        type=float,
        default=DEFAULT_NEAR_TIE,
        help="Reference margin (logits) below which a divergence counts as a near-tie",
    )
    parser.add_argument(
        "--batch-parity-ref",
        choices=["baseline", "single"],
        default="baseline",
        help="Batch slot parity reference: the llama.cpp baseline greedy tokens (default) or each "
        "engine's own single-stream greedy output (single)",
    )
    parser.add_argument(
        "--rescore",
        type=Path,
        default=None,
        help="Recompute parity columns for an existing comparison JSON without running anything",
    )
    parser.add_argument("--no-pack", action="store_true")
    parser.add_argument("--skip-synthetic", action="store_true")
    parser.add_argument("--skip-prompts", action="store_true")
    parser.add_argument("--skip-batch", action="store_true")
    parser.add_argument("--skip-q2", action="store_true")
    parser.add_argument("--loopy-only", action="store_true")
    parser.add_argument(
        "--llama-stored-json",
        type=Path,
        default=None,
        help="Use stored llama.cpp single-stream runs (synthetic, modes) from this baseline JSON "
        "instead of running llama.cpp (Mac mode); it also serves as --baseline-json",
    )
    parser.add_argument(
        "--llama-stored-batch",
        nargs="+",
        default=[],
        help="Stored llama.cpp batch runs as N=PATH (e.g. 8=bench/results/mac/llama_..._batch8_ctx4096.json)",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=REPO_ROOT / "bench/results/comparison.md",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "bench/results/comparison.json",
    )
    args = parser.parse_args()
    if args.rounds < 1 or args.max_tokens < 1:
        parser.error("--rounds and --max-tokens must be positive for token parity")
    if args.baseline_json is not None and not args.baseline_json.is_file():
        parser.error(f"--baseline-json file does not exist: {args.baseline_json}")

    if args.rescore is not None:
        return rescore(args)

    if not args.model.exists():
        raise FileNotFoundError(f"Model not found: {args.model}")

    batch_sizes: list[int] = []
    if args.batch_sizes:
        for tok in parse_csv_or_list(args.batch_sizes):
            bsz = int(tok)
            if bsz > 0 and bsz not in batch_sizes:
                batch_sizes.append(bsz)
    elif args.batch > 0:
        batch_sizes = [args.batch]
    elif args.v2:
        batch_sizes = [8]

    q2_model = None if args.skip_q2 else args.q2_model
    if args.v2 and not args.skip_q2:
        if q2_model is None and default_q2_k_path().exists():
            q2_model = default_q2_k_path()
    if args.skip_batch:
        batch_sizes = []

    loopy_cmd = resolve_loopy_cmd(args.loopy_bin, skip_build=args.skip_build)
    args.model = args.model.resolve()
    info = model_info(loopy_cmd, args.model)
    args.prompts_json = args.prompts_json.resolve() if args.prompts_json else default_prompts(info)
    is_gemma_model = info["architecture"].startswith("gemma")
    # Older inspect binaries only expose the architecture.
    model_mtp = info.get("builtin_mtp", info["architecture"] == "qwen4exp")
    is_inkling2_model = info["architecture"] in ("inkling2", "inkling2_loop")
    if is_inkling2_model and args.precision_reference == DEFAULT_PRECISION_REFERENCE:
        args.precision_reference = INKLING2_PRECISION_REFERENCE

    builtin_mtp = bool(args.builtin_mtp or (model_mtp and args.assistant is None))
    assistant_path: Path | None = args.assistant
    if assistant_path is None and is_gemma_model and not builtin_mtp:
        assistant_path = default_assistant_path()
    has_assistant = assistant_path is not None and assistant_path.exists()
    has_mtp = has_assistant or builtin_mtp

    llama_stored = None
    if args.llama_stored_json is not None:
        with open(args.llama_stored_json, "r", encoding="utf-8") as f:
            llama_stored = json.load(f)
    llama_stored_batch: dict[int, dict[str, Any]] = {}
    for item in args.llama_stored_batch:
        n_s, path_s = item.split("=", 1)
        with open(path_s, "r", encoding="utf-8") as f:
            llama_stored_batch[int(n_s)] = json.load(f)

    baseline_json_path: Path | None = args.baseline_json
    if baseline_json_path is None and args.llama_stored_json is not None:
        baseline_json_path = args.llama_stored_json
    if (baseline_json_path is None and is_gemma_model and not args.loopy_only
            and args.prompts_json == REPO_ROOT / "bench/prompts.json"):
        baseline_json_path = REPO_ROOT / "bench/results/llama_baseline.json"

    def filter_loopy_specs(raw: list[str] | str) -> list[str]:
        out = []
        for s in parse_csv_or_list(raw):
            if s == "mtp" and not has_mtp:
                print("WARNING: assistant GGUF missing and --builtin-mtp not set; skipping loopy --spec mtp", file=sys.stderr)
                continue
            out.append(s)
        return out

    def filter_llama_modes(raw: list[str] | str) -> list[str]:
        if args.loopy_only:
            return []
        out = []
        if llama_stored is not None:
            stored_modes = set((llama_stored.get("modes") or {}).keys())
            return [m for m in parse_csv_or_list(raw) if m in stored_modes]
        for m in parse_csv_or_list(raw):
            if m in ("draft-mtp", "mtp") and not has_mtp:
                print("WARNING: assistant GGUF missing and --builtin-mtp not set; skipping llama draft-mtp", file=sys.stderr)
                continue
            out.append(m)
        return out

    loopy_specs = filter_loopy_specs(args.specs)
    llama_modes = filter_llama_modes(args.llama_modes)
    prompts = load_prompts(args.prompts_json)

    baseline_refs: dict[str, dict[str, Any]] = {}
    parity_reference = "live llama:none" if not args.loopy_only else "live loopy:off"
    if baseline_json_path is not None and baseline_json_path.exists():
        with open(baseline_json_path, "r", encoding="utf-8") as f:
            bdata = json.load(f)
        baseline_refs = bdata.get("reference_prompts", {})
        if args.baseline_json is not None and (not args.skip_prompts or batch_sizes):
            missing = [
                p["id"] for p in prompts
                if not saved_greedy_tokens(baseline_refs.get(p["id"], {}), args.max_tokens)
            ]
            if missing:
                parser.error(f"--baseline-json lacks {args.max_tokens}-token references for: {', '.join(missing)}")
        if baseline_refs:
            parity_reference = str(baseline_json_path)

    q2_baseline_refs: dict[str, dict[str, Any]] = {}
    if args.q2_baseline_json.exists():
        with open(args.q2_baseline_json, "r", encoding="utf-8") as f:
            q2data = json.load(f)
        q2_baseline_refs = q2data.get("reference_prompts", {})

    print(f"loopy command: {' '.join(loopy_cmd)}", file=sys.stderr)
    print(
        f"rounds={args.rounds}, loopy_specs={loopy_specs}, llama_modes={llama_modes}, "
        f"batch_sizes={batch_sizes}, q2_model={q2_model}",
        file=sys.stderr,
    )

    main_res = run_single_stream_suite(
        suite_name="Main",
        model_path=args.model,
        assistant_path=assistant_path if has_assistant else None,
        prompts_json=args.prompts_json,
        prompts=prompts,
        loopy_cmd=loopy_cmd,
        loopy_specs=loopy_specs,
        llama_modes=llama_modes,
        rounds=args.rounds,
        max_tokens=args.max_tokens,
        draft_len=args.draft_len,
        ctx_size=args.ctx_size,
        fp16_acc=args.fp16_acc,
        no_pack=args.no_pack,
        draft_conf=args.draft_conf,
        draft_shortlist=args.draft_shortlist,
        skip_synthetic=args.skip_synthetic,
        skip_prompts=args.skip_prompts,
        loopy_only=args.loopy_only,
        baseline_refs=baseline_refs,
        llama_stored=llama_stored,
    )

    # Extract live single-stream reference tokens (llama:none preferred, else loopy:off)
    # so batch slot parity works even when baseline_json is absent on remote hosts.
    live_single_refs = {
        **single_stream_rows(main_res, "loopy:off"),
        **single_stream_rows(main_res, "llama:none"),
    }

    batch_results: list[dict[str, Any]] = []
    for batch_size in batch_sizes:
        batch_results.append(
            run_batch_suite(
                model_path=args.model,
                prompts_json=args.prompts_json,
                prompts=prompts,
                loopy_cmd=loopy_cmd,
                batch_size=batch_size,
                rounds=args.rounds,
                max_tokens=args.max_tokens,
                ctx_size=args.ctx_size,
                fp16_acc=args.fp16_acc,
                no_pack=args.no_pack,
                loopy_only=args.loopy_only,
                baseline_refs=baseline_refs,
                fallback_refs=live_single_refs,
                llama_stored=llama_stored_batch.get(batch_size),
            )
        )

    q2_res: dict[str, Any] | None = None
    if q2_model is not None:
        if not q2_model.exists():
            raise FileNotFoundError(f"Q2_K model not found: {q2_model}")
        q2_res = run_single_stream_suite(
            suite_name="Q2_K",
            model_path=q2_model,
            assistant_path=assistant_path if has_assistant else None,
            prompts_json=args.prompts_json,
            prompts=prompts,
            loopy_cmd=loopy_cmd,
            loopy_specs=filter_loopy_specs(args.q2_specs),
            llama_modes=filter_llama_modes(args.q2_llama_modes),
            rounds=args.rounds,
            max_tokens=args.max_tokens,
            draft_len=args.draft_len,
            ctx_size=args.ctx_size,
            fp16_acc=args.fp16_acc,
            no_pack=args.no_pack,
            draft_conf=args.draft_conf,
            draft_shortlist=args.draft_shortlist,
            skip_synthetic=args.skip_synthetic,
            skip_prompts=args.skip_prompts,
            loopy_only=args.loopy_only,
            baseline_refs=q2_baseline_refs,
        )

    all_q4_parity_ok = main_res["all_loopy_greedy_parity_pass"] and all(
        b["all_loopy_batch_parity_pass"] for b in batch_results
    )
    all_parity_ok = all_q4_parity_ok and (
        q2_res is None or q2_res["all_loopy_greedy_parity_pass"]
    )

    summary: dict[str, Any] = {
        "schema_version": 2,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model": str(args.model),
        "assistant_model": str(assistant_path) if has_assistant else None,
        "builtin_mtp": builtin_mtp,
        "q2_model": str(q2_model) if q2_model is not None else None,
        "parity_reference": parity_reference,
        "rounds": args.rounds,
        "max_tokens": args.max_tokens,
        "draft_len": args.draft_len,
        "all_q4_greedy_parity_pass": all_q4_parity_ok,
        "all_loopy_greedy_parity_pass": all_parity_ok,
        "synthetic": main_res["synthetic"],
        "prompts": main_res["prompts"],
        "raw_rounds": main_res["raw_rounds"],
    }
    if batch_results:
        summary["batch"] = batch_results[0]
        summary["batches"] = batch_results
    if q2_res is not None:
        summary["q2_k"] = q2_res
    attach_precision_reference(
        summary, load_precision_reference(args.precision_reference, args.model), args.near_tie
    )
    if args.batch_parity_ref == "single" and batch_results:
        rescore_batch_parity_single(summary)
        all_parity_ok = summary["all_loopy_greedy_parity_pass"]

    md_text = build_markdown_report(summary)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md_text, encoding="utf-8")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(md_text)
    print(f"Saved {args.out_md} and {args.out_json}", file=sys.stderr)
    if not all_parity_ok:
        print("Token parity failed or a reference is missing. Include --specs off for a local baseline.", file=sys.stderr)
    return 0 if all_parity_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
