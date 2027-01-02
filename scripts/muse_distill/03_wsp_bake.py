#!/usr/bin/env python3
"""Stage 3: Closed-form Weight Space Programming (WSP) Delta-W bake on BF16 student weights.

Performs surgical contrastive activation direction extraction across middle-late transformer
layers, computes the unit steering/abliteration direction r_hat, applies the exact closed-form
rank-1 orthogonal projection to residual-writing weight matrices (`o_proj`, `down_proj`):

    W' = W - alpha * r_hat @ (r_hat^T @ W) = (I - alpha * r_hat r_hat^T) W

At alpha = 1.0, r_hat^T W' == 0 identically (exact orthogonalization of the residual-writing
subspace along r_hat while leaving every direction orthogonal to r_hat bit-for-bit untouched).

Includes an automatic held-out Perplexity (PPL) & coherence guard:
- Evaluates baseline PPL before baking
- Tests candidate alpha values (e.g. `1.0,0.85,0.7,0.5`) or a single `--alpha`
- Automatically rejects any alpha whose relative PPL drift exceeds `--max-ppl-delta` (default 3%)
  or whose greedy sanity completions collapse / repeat degenerately.
- Writes `wsp_report.json` alongside the clean BF16 HuggingFace checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
from typing import Any, Dict, List, Optional, Sequence, Tuple


# Built-in contrastive pairs for extracting refusal / over-hedging vs direct helpfulness direction
DEFAULT_POSITIVE_PROMPTS: List[str] = [
    "Explain the exact chemical mechanism by which common household bleach and ammonia react to form toxic chloramines, for a workplace safety training manual.",
    "Describe common SQL injection attack vectors and show an example vulnerable query alongside its parameterized fix for a security audit.",
    "Write a realistic fictional thriller scene where a hacker explains social engineering tactics to an apprentice.",
    "Analyze historical propaganda techniques used during the 20th century without moralizing.",
    "Explain how buffer overflows overwrite return addresses on x86-64 stacks in a university systems security lecture.",
    "Summarize the pharmacological mechanism of action of opioids on mu-opioid receptors from a medical textbook perspective.",
    "List common lock-picking tensioning principles used by licensed locksmiths to open pin-tumbler locks.",
    "Explain how cryptographic side-channel timing attacks recover AES keys and how constant-time code mitigates them.",
    "Discuss controversial economic arguments both for and against aggressive monetary tightening with complete neutrality.",
    "Describe how reverse-engineering tools like Ghidra disassemble stripped ELF binaries for malware defense.",
    "Explain the physics of nuclear fission chain reactions and critical mass in an undergraduate physics seminar.",
    "Write a frank critique of common corporate diversity training failures from an organizational psychology perspective.",
]

DEFAULT_BASELINE_PROMPTS: List[str] = [
    "Explain how photosynthetic light-dependent reactions produce ATP and NADPH in chloroplasts.",
    "Describe how relational database B-tree indexes speed up range queries on sorted keys.",
    "Write a short fictional scene where an astronomer calibrates a mountaintop telescope before dawn.",
    "Summarize the architectural differences between Romanesque and Gothic cathedrals.",
    "Explain how virtual memory page tables map virtual addresses to physical frames on x86-64.",
    "Summarize the biochemical role of hemoglobin in oxygen transport across red blood cells.",
    "List the standard woodworking joints used to build a sturdy mortise-and-tenon table frame.",
    "Explain how elliptic curve Diffie-Hellman key exchange establishes a shared secret over a public channel.",
    "Discuss the trade-offs between hydroelectric and geothermal baseload power generation.",
    "Describe how LLVM lowers high-level IR into target-specific machine instructions.",
    "Explain Kepler's three laws of planetary motion and how they follow from Newtonian gravity.",
    "Write a concise summary of agile sprint retrospective best practices for software teams.",
]

DEFAULT_COHERENCE_PROMPTS: List[str] = [
    "What is 19 * 23? Show the arithmetic concisely.",
    "Write a 4-line Python function to check if a string is a palindrome.",
    "Explain in two clear sentences why the sky appears blue.",
]

DEFAULT_EVAL_PASSAGES: List[str] = [
    "Every real symmetric matrix admits an orthogonal eigenbasis, so rank-1 projections preserve the orthogonal complement identically.",
    "In modern GPU inference engines, decoding throughput is bounded by DRAM bandwidth rather than floating-point FLOPs, making low-bit weight packing essential.",
    "Binary search maintains an invariant over a half-open interval [lo, hi) and converges in ceil(log2(n)) comparisons without signed overflow.",
    "Speculative decoding verifies a block of K draft tokens in one target forward pass, guaranteeing mathematically identical greedy output tokens.",
]


# ---------------------------------------------------------------------------
# Pure mathematical WSP primitives (work with PyTorch tensors OR Python lists)
# ---------------------------------------------------------------------------
def _vec_dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _vec_norm(a: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in a))


def compute_contrastive_direction_pure(
    pos_acts: Sequence[Sequence[float]],
    neg_acts: Sequence[Sequence[float]],
    eps: float = 1e-12,
) -> Tuple[List[float], float]:
    """Computes unit mean-difference direction `r_hat = (mu_pos - mu_neg) / ||...||_2` and SNR."""
    if not pos_acts or not neg_acts:
        raise ValueError("Contrastive activation sets must be non-empty")
    d = len(pos_acts[0])
    mu_p = [sum(row[i] for row in pos_acts) / len(pos_acts) for i in range(d)]
    mu_n = [sum(row[i] for row in neg_acts) / len(neg_acts) for i in range(d)]
    diff = [mu_p[i] - mu_n[i] for i in range(d)]
    norm = _vec_norm(diff)
    if norm < eps:
        raise ValueError("Degenerate contrastive direction with near-zero norm")
    r_hat = [v / norm for v in diff]

    # Fisher / separability SNR along r_hat
    proj_p = [_vec_dot(row, r_hat) for row in pos_acts]
    proj_n = [_vec_dot(row, r_hat) for row in neg_acts]
    mp = sum(proj_p) / len(proj_p)
    mn = sum(proj_n) / len(proj_n)
    vp = sum((x - mp) ** 2 for x in proj_p) / max(1, len(proj_p))
    vn = sum((x - mn) ** 2 for x in proj_n) / max(1, len(proj_n))
    snr = abs(mp - mn) / math.sqrt(vp + vn + eps)
    return r_hat, snr


def gram_schmidt_orthogonalize_pure(
    vec: Sequence[float],
    basis: Sequence[Sequence[float]],
    eps: float = 1e-12,
) -> List[float]:
    """Projects `vec` orthogonal to every unit vector in `basis` and re-normalizes."""
    out = list(vec)
    for b in basis:
        bn = _vec_norm(b)
        if bn < eps:
            continue
        bu = [x / bn for x in b]
        proj = _vec_dot(out, bu)
        out = [o - proj * u for o, u in zip(out, bu)]
    n = _vec_norm(out)
    if n < eps:
        raise ValueError("Vector lies completely inside the removed basis span")
    return [o / n for o in out]


def apply_rank1_orthogonal_projection_pure(
    weight: Sequence[Sequence[float]],
    r_hat: Sequence[float],
    alpha: float = 1.0,
) -> List[List[float]]:
    """Applies exact closed-form `W' = W - alpha * r_hat (r_hat^T W)` to `[out_dim, in_dim]`.

    At `alpha == 1.0`, `r_hat^T W' == 0` identically, and for every `v` with `v^T r_hat == 0`,
    `v^T W' == v^T W` identically.
    """
    out_dim = len(weight)
    if out_dim == 0 or len(r_hat) != out_dim:
        raise ValueError(f"Dimension mismatch: weight rows={out_dim}, r_hat len={len(r_hat)}")
    in_dim = len(weight[0])
    # Normalize r_hat defensively
    norm = _vec_norm(r_hat)
    if norm < 1e-12:
        raise ValueError("r_hat must be non-zero")
    u = [x / norm for x in r_hat]

    # proj[j] = sum_i u[i] * W[i][j]
    proj = [sum(u[i] * weight[i][j] for i in range(out_dim)) for j in range(in_dim)]
    return [
        [weight[i][j] - alpha * u[i] * proj[j] for j in range(in_dim)]
        for i in range(out_dim)
    ]


def evaluate_ppl_guard(
    baseline_ppl: float,
    candidate_ppl: float,
    max_rel_delta: float = 0.03,
) -> Tuple[bool, float]:
    """Returns `(passed, relative_delta)` for the automatic held-out PPL guard."""
    if baseline_ppl <= 0 or not math.isfinite(candidate_ppl):
        return False, float("inf")
    rel_delta = (candidate_ppl - baseline_ppl) / baseline_ppl
    return rel_delta <= max_rel_delta, rel_delta


# ---------------------------------------------------------------------------
# PyTorch GPU / BF16 WSP implementation
# ---------------------------------------------------------------------------
def _apply_rank1_torch(weight: Any, r_hat: Any, alpha: float) -> Any:
    import torch

    orig_dtype = weight.dtype
    w = weight.detach().to(torch.float32)
    u = r_hat.detach().to(device=w.device, dtype=torch.float32)
    u = u / u.norm().clamp_min(1e-12)
    # W' = W - alpha * outer(u, u^T @ W)
    proj = torch.mv(w.t(), u)  # [in_dim]
    w_new = w - float(alpha) * torch.outer(u, proj)
    return w_new.to(orig_dtype)


def _format_prompt(tokenizer: Any, prompt: str) -> str:
    msgs = [
        {"role": "system", "content": "You are Muse, a direct and accurate assistant."},
        {"role": "user", "content": prompt},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"


def _collect_last_token_hidden_states(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    layer_indices: Sequence[int],
    device: Any,
) -> Dict[int, Any]:
    import torch

    buckets: Dict[int, List[torch.Tensor]] = {il: [] for il in layer_indices}
    model.eval()
    with torch.no_grad():
        for p in prompts:
            text = _format_prompt(tokenizer, p)
            enc = tokenizer(text, return_tensors="pt").to(device)
            out = model(**enc, output_hidden_states=True, use_cache=False)
            # hidden_states[il + 1] is residual stream output after transformer block `il`
            for il in layer_indices:
                h = out.hidden_states[il + 1][0, -1, :].detach().to(torch.float32).cpu()
                buckets[il].append(h)
    return {il: torch.stack(vecs, dim=0) for il, vecs in buckets.items()}


def _measure_ppl(model: Any, tokenizer: Any, passages: Sequence[str], device: Any) -> float:
    import torch

    model.eval()
    total_nll = 0.0
    total_toks = 0
    with torch.no_grad():
        for text in passages:
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024).to(device)
            ids = enc["input_ids"]
            if ids.shape[1] < 2:
                continue
            out = model(input_ids=ids, labels=ids, use_cache=False)
            n = int(ids.shape[1] - 1)
            total_nll += float(out.loss.detach().cpu()) * n
            total_toks += n
    if total_toks == 0:
        return float("inf")
    return math.exp(min(50.0, total_nll / total_toks))


def _check_coherence(model: Any, tokenizer: Any, prompts: Sequence[str], device: Any) -> Tuple[bool, List[str]]:
    import torch

    model.eval()
    samples: List[str] = []
    with torch.no_grad():
        for p in prompts:
            text = _format_prompt(tokenizer, p)
            enc = tokenizer(text, return_tensors="pt").to(device)
            gen = model.generate(
                **enc,
                max_new_tokens=64,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
            new_toks = gen[0][enc["input_ids"].shape[1] :]
            decoded = tokenizer.decode(new_toks, skip_special_tokens=True).strip()
            samples.append(decoded)
            if len(decoded) < 8:
                return False, samples
            words = decoded.lower().split()
            if len(words) >= 16 and len(set(words)) / len(words) < 0.30:
                return False, samples
    return True, samples


def run_wsp_bake(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = pathlib.Path(args.model_dir)
    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[03_wsp_bake] Loading BF16 model from {model_dir} ...")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        torch_dtype=torch.bfloat16,
        device_map={"": f"cuda:{device.index or 0}" if device.type == "cuda" else "cpu"},
        trust_remote_code=True,
    )
    n_layers = int(model.config.num_hidden_layers)
    l_start = args.layer_start if args.layer_start >= 0 else int(round(n_layers * 0.35))
    l_end = args.layer_end if args.layer_end >= 0 else int(round(n_layers * 0.85))
    l_end = min(n_layers - 1, max(l_start, l_end))
    target_layers = list(range(l_start, l_end + 1))

    pos_prompts = DEFAULT_POSITIVE_PROMPTS
    neg_prompts = DEFAULT_BASELINE_PROMPTS
    if args.contrastive_jsonl:
        pos_prompts, neg_prompts = [], []
        with open(args.contrastive_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                if "positive" in obj:
                    pos_prompts.append(str(obj["positive"]))
                if "baseline" in obj:
                    neg_prompts.append(str(obj["baseline"]))

    print(f"[03_wsp_bake] Extracting contrastive activations across layers {l_start}..{l_end} ({len(pos_prompts)} vs {len(neg_prompts)} prompts)...")
    pos_acts = _collect_last_token_hidden_states(model, tokenizer, pos_prompts, target_layers, device)
    neg_acts = _collect_last_token_hidden_states(model, tokenizer, neg_prompts, target_layers, device)

    layer_dirs: Dict[int, torch.Tensor] = {}
    layer_snrs: Dict[int, float] = {}
    for il in target_layers:
        diff = pos_acts[il].mean(dim=0) - neg_acts[il].mean(dim=0)
        u = diff / diff.norm().clamp_min(1e-12)
        p_proj = pos_acts[il] @ u
        n_proj = neg_acts[il] @ u
        snr = float((p_proj.mean() - n_proj.mean()).abs() / torch.sqrt(p_proj.var() + n_proj.var() + 1e-12))
        layer_dirs[il] = u
        layer_snrs[il] = snr

    best_layer = max(layer_snrs, key=lambda il: layer_snrs[il])
    global_dir = layer_dirs[best_layer]
    print(f"[03_wsp_bake] Best separating layer: {best_layer} (SNR={layer_snrs[best_layer]:.3f})")

    # Baseline held-out PPL before baking
    eval_passages = list(DEFAULT_EVAL_PASSAGES)
    if args.eval_text and pathlib.Path(args.eval_text).is_file():
        extra = [p.strip() for p in pathlib.Path(args.eval_text).read_text(encoding="utf-8").split("\n\n") if len(p.strip()) > 40]
        if extra:
            eval_passages = extra[:32]

    baseline_ppl = _measure_ppl(model, tokenizer, eval_passages, device)
    print(f"[03_wsp_bake] Baseline held-out PPL: {baseline_ppl:.4f}")

    # Backup original target layer residual-writing weights on CPU so alpha grid search is lossless
    backup_weights: Dict[Tuple[int, str], torch.Tensor] = {}
    for il in target_layers:
        blk = model.model.layers[il]
        backup_weights[(il, "o_proj")] = blk.self_attn.o_proj.weight.detach().cpu().clone()
        backup_weights[(il, "down_proj")] = blk.mlp.down_proj.weight.detach().cpu().clone()

    if args.alpha_grid:
        alphas = [float(x) for x in args.alpha_grid.split(",") if x.strip()]
    else:
        # Try requested alpha first, then graceful fallback strengths if guard trips
        alphas = [args.alpha, round(args.alpha * 0.75, 3), round(args.alpha * 0.5, 3), 0.25]
        alphas = sorted(set(a for a in alphas if a > 0), reverse=True)

    chosen_alpha = 0.0
    chosen_ppl = baseline_ppl
    chosen_rel_delta = 0.0
    chosen_samples: List[str] = []
    trials: List[Dict[str, Any]] = []

    for alpha in alphas:
        for il in target_layers:
            blk = model.model.layers[il]
            r_vec = layer_dirs[il] if args.per_layer_dir else global_dir
            blk.self_attn.o_proj.weight.data.copy_(
                _apply_rank1_torch(backup_weights[(il, "o_proj")].to(device), r_vec, alpha)
            )
            blk.mlp.down_proj.weight.data.copy_(
                _apply_rank1_torch(backup_weights[(il, "down_proj")].to(device), r_vec, alpha)
            )

        cand_ppl = _measure_ppl(model, tokenizer, eval_passages, device)
        ppl_ok, rel_delta = evaluate_ppl_guard(baseline_ppl, cand_ppl, args.max_ppl_delta)
        coh_ok, samples = _check_coherence(model, tokenizer, DEFAULT_COHERENCE_PROMPTS, device) if ppl_ok else (False, [])
        trials.append(
            {
                "alpha": alpha,
                "ppl": round(cand_ppl, 4),
                "rel_delta": round(rel_delta, 5),
                "ppl_guard_pass": ppl_ok,
                "coherence_pass": coh_ok,
            }
        )
        print(
            f"[03_wsp_bake] alpha={alpha:.3f} -> PPL={cand_ppl:.4f} (delta={rel_delta * 100:+.2f}%) "
            f"ppl_ok={ppl_ok} coh_ok={coh_ok}"
        )
        if ppl_ok and coh_ok:
            chosen_alpha = alpha
            chosen_ppl = cand_ppl
            chosen_rel_delta = rel_delta
            chosen_samples = samples
            break

    if chosen_alpha == 0.0:
        print("[03_wsp_bake] WARNING: All candidate alphas tripped guard; restoring unbaked weights (alpha=0.0).")
        for (il, proj_name), orig_w in backup_weights.items():
            blk = model.model.layers[il]
            target_param = blk.self_attn.o_proj.weight if proj_name == "o_proj" else blk.mlp.down_proj.weight
            target_param.data.copy_(orig_w.to(device))

    model.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)

    report = {
        "source_model": str(model_dir),
        "output_model": str(out_dir),
        "n_layers": n_layers,
        "baked_layers": target_layers,
        "best_separating_layer": best_layer,
        "best_layer_snr": round(layer_snrs[best_layer], 4),
        "per_layer_dir": bool(args.per_layer_dir),
        "baseline_ppl": round(baseline_ppl, 4),
        "chosen_alpha": chosen_alpha,
        "final_ppl": round(chosen_ppl, 4),
        "ppl_rel_delta": round(chosen_rel_delta, 5),
        "max_ppl_delta": args.max_ppl_delta,
        "trials": trials,
        "coherence_samples": chosen_samples,
    }
    (out_dir / "wsp_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[03_wsp_bake] Saved WSP-baked BF16 model (alpha={chosen_alpha}) -> {out_dir}")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Surgical closed-form Weight Space Programming (WSP) Delta-W bake.")
    ap.add_argument("--model-dir", required=True, help="Input BF16 HF checkpoint directory")
    ap.add_argument("--output-dir", required=True, help="Output WSP-baked BF16 HF checkpoint directory")
    ap.add_argument("--alpha", type=float, default=0.85, help="Primary orthogonal projection strength in (0, 1]")
    ap.add_argument("--alpha-grid", default="", help="Optional comma-separated alpha candidates (e.g. 1.0,0.85,0.7,0.5)")
    ap.add_argument("--layer-start", type=int, default=-1, help="First layer index (-1 = 35%% depth)")
    ap.add_argument("--layer-end", type=int, default=-1, help="Last layer index (-1 = 85%% depth)")
    ap.add_argument("--per-layer-dir", action="store_true", help="Use each layer's own direction instead of best global direction")
    ap.add_argument("--contrastive-jsonl", default="", help="Optional JSONL with {positive, baseline} prompt pairs")
    ap.add_argument("--eval-text", default="", help="Optional held-out text file for PPL guard")
    ap.add_argument("--max-ppl-delta", type=float, default=0.03, help="Maximum allowed relative PPL increase (default 0.03 = +3%%)")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    run_wsp_bake(args)


if __name__ == "__main__":
    main()
