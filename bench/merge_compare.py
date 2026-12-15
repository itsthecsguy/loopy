#!/usr/bin/env python3
"""Merges sectioned compare.py runs into one comparison JSON and markdown report.

Usage:
    python3 bench/merge_compare.py <out_prefix> --main main.json --batch batch.json \
        [--loopy-override loopy.json ...] --reference bench/results/qwen4_f32_reference.json

This is how bench/results/comparison_qwen4_5090.{json,md} was built: one compare.py run for
synthetic + prompts (--skip-batch), one for batches (--skip-synthetic --skip-prompts), and a
--loopy-only run on the final tree that replaced the loopy columns.

--main supplies synthetic + prompts (+ raw_rounds), --batch supplies batches. A --loopy-override
run (compare.py --loopy-only) replaces every loopy entry (synthetic loopy column, loopy:* prompt
modes, loopy:batchN modes) and greedy parity is recomputed against the kept llama:none tokens.
"""
import argparse, importlib.util, json, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("out_prefix", type=Path)
ap.add_argument("--bench-dir", type=Path, default=Path(__file__).resolve().parent)
ap.add_argument("--main", type=Path, required=True)
ap.add_argument("--batch", type=Path, required=True)
ap.add_argument("--loopy-override", type=Path, action="append", default=[])
ap.add_argument("--reference", type=Path, required=True)
ap.add_argument("--near-tie", type=float, default=0.25)
a = ap.parse_args()

spec = importlib.util.spec_from_file_location("compare", a.bench_dir / "compare.py")
cmp_mod = importlib.util.module_from_spec(spec)
sys.argv = ["compare.py"]
spec.loader.exec_module(cmp_mod)

main = json.loads(a.main.read_text(encoding="utf-8"))
batch = json.loads(a.batch.read_text(encoding="utf-8"))


def check_run(source, path):
    if source.get("max_tokens", main["max_tokens"]) != main["max_tokens"]:
        raise SystemExit(f"{path} has a different token budget")
    if Path(source.get("model", main["model"])).name != Path(main["model"]).name:
        raise SystemExit(f"{path} is for a different model")


check_run(batch, a.batch)
out = dict(main)
out["batches"] = batch.get("batches") or ([batch["batch"]] if batch.get("batch") else [])
if batch.get("batch"):
    out["batch"] = batch["batch"]
out["sections"] = {"synthetic_and_prompts": str(a.main), "batches": str(a.batch)}

for ov_path in a.loopy_override:
    ov = json.loads(ov_path.read_text(encoding="utf-8"))
    check_run(ov, ov_path)
    if ov.get("generated_at_utc"):
        out["generated_at_utc"] = ov["generated_at_utc"]
    out["sections"].setdefault("loopy_override", []).append(str(ov_path))
    for case, v in (ov.get("synthetic") or {}).items():
        if "loopy" in v:
            out["synthetic"].setdefault(case, {})["loopy"] = v["loopy"]
    for pid, modes in (ov.get("prompts") or {}).items():
        for label, st in modes.items():
            if label.startswith("loopy"):
                out["prompts"].setdefault(pid, {})[label] = st
    for ob in ov.get("batches") or []:
        for tb in out["batches"]:
            if tb["batch_size"] == ob["batch_size"]:
                for label, st in ob["modes"].items():
                    if label.startswith("loopy"):
                        tb["modes"][label] = st
                # Do not silently mix old and replacement rounds.
                if len(ob.get("raw_rounds") or []) != len(tb.get("raw_rounds") or []):
                    raise SystemExit(f"{ov_path} has a different number of batch rounds")
                for i, orr in enumerate(ob.get("raw_rounds") or []):
                    for label, ent in orr.items():
                        if label.startswith("loopy"):
                            tb["raw_rounds"][i][label] = ent
    # Match measured rounds by number. Stored baselines may add a round zero.
    replace = {label for modes in (ov.get("prompts") or {}).values()
               for label in modes if label.startswith("loopy:")}
    old_rounds = {rr["round"]: rr for rr in out["raw_rounds"] if rr.get("order") != "stored_llama"}
    new_rounds = {rr["round"]: rr for rr in ov.get("raw_rounds") or [] if rr.get("order") != "stored_llama"}
    if replace and old_rounds.keys() != new_rounds.keys():
        raise SystemExit(f"{ov_path} has different prompt rounds")
    for label in replace:
        for index, old in old_rounds.items():
            old.setdefault("prompts", {})[label] = (new_rounds[index].get("prompts") or {}).get(label, [])
if out.get("batches"):
    out["batch"] = out["batches"][0]

# Use the same length, missing-reference and aggregate checks as live comparison.
cmp_mod.rescore_prompt_parity(out, "llama:none")
cmp_mod.rescore_batch_parity_single(out)

ref = cmp_mod.load_precision_reference(a.reference, Path(out["model"]))
cmp_mod.attach_precision_reference(out, ref, a.near_tie)

md = cmp_mod.build_markdown_report(out)
md = md.replace("| Slot Parity |", "| Slots = own single stream |")
a.out_prefix.with_suffix(".md").write_text(md, encoding="utf-8")
a.out_prefix.with_suffix(".json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("wrote", a.out_prefix.with_suffix(".md"), a.out_prefix.with_suffix(".json"))
if not out["all_loopy_greedy_parity_pass"]:
    raise SystemExit(2)
