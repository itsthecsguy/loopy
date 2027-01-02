#!/usr/bin/env python3
"""Stage 2d (V3): True Same-Tokenizer Offline Top-K Sparse Logit Distillation (GKD / JSD / Reverse-KL).

Built for 1-2x RTX 5090 (32 GiB VRAM each, `~/muse_distill_venv`) to distill strong same-tokenizer
teachers (`Qwen/Qwen3-30B-A3B-Thinking-2507` or `Qwen/Qwen3-32B`, vocab=151,936) into
`Qwen3-4B-Thinking-2507` (or a Muse V2 BF16 checkpoint) with ZERO teacher VRAM during training!

Two-Phase Architecture:
  - Stage A (`--stage cache`):
      Runs the teacher once via either `exllamav3` (PRIMARY for `Qwen3-30B-A3B-Thinking-2507`
      EXL3 4.5bpw — ~16.6 GiB VRAM, 5-8x faster, avoids `transformers 5.x` MoE 3D-param BnB OOM!)
      or HuggingFace `transformers` (`4bit` NF4 for dense `Qwen3-32B` / `bf16`), computes exact
      FP32 log-softmax over completion tokens ONLY in small chunks (never materializing
      `[B, L, V]` FP32), and caches sparse Top-K (`K=64`) teacher indices (`int32`), log-probs
      (`float16`), and residual tail log-mass (`float16`) to sharded files in `--cache-dir`
      (supports `--shard-id` / `--num-shards` across 2 GPUs).
  - Stage B (`--stage train`):
      Trains the student in `lora` (BF16 + LoRA r=64, alpha=64, no-rslora), `qlora`, or
      `full-bf16` with ZERO teacher VRAM, minimizing on completion tokens ONLY:
          L = alpha * (T^2 * Div_topK+tail(student || teacher)) + (1 - alpha) * CE(student, y)
      where `Div` is exact `(K+1)`-bucket Generalized Jensen-Shannon Divergence (`jsd`),
      mode-seeking Reverse-KL (`reverse_kl`), or Forward-KL (`forward_kl`).
      Student log-probabilities are normalized over the FULL vocabulary (`V=151,936`) via exact
      chunked FP32 `logsumexp` + decoupled chunked backward (`grad_h_comp`) so `[B, L, V]` is
      NEVER materialized in VRAM (peak logit memory <= ~77 MiB at `chunk_tokens=128`)!

Safety & Parity Invariants:
  - Asserts exact teacher/student tokenizer parity at startup (config vocab size == 151,936,
    tokenizer length, special tokens `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, and
    exact ID-for-ID encoding parity on math/Python/Rust/Unicode probe strings).
  - Built-in `--smoke-test` proving tokenizer parity checks, Stage A top-K caching, exact
    chunked vs full-logit gradient equivalence (`< 1e-5`), JSD & Reverse-KL positivity/zero-at-match,
    and multi-step loss decrease on a tiny synthetic Qwen3 model.
"""

from __future__ import annotations

import argparse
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


_TRAIN_MOD = _load_sibling("muse_distill_02_train", "02_train_student.py")
LORA_TARGET_MODULES: List[str] = list(_TRAIN_MOD.LORA_TARGET_MODULES)

QWEN3_EXPECTED_VOCAB_SIZE = 151936

TOKENIZER_PARITY_PROBES: Tuple[str, ...] = (
    "<|im_start|>user\nSolve x^2 - 7x + 12 = 0 and end with \\boxed{answer}.<|im_end|>\n<|im_start|>assistant\n<think>\n",
    "def zigzag_encode(n: int) -> int:\n    return 2 * n if n >= 0 else -2 * n - 1\n",
    "pub fn split_trimmed<'a>(s: &'a str, sep: char) -> (&'a str, Option<&'a str>) { todo!() }\n",
    "</think>\n\nThe exact answer is \\boxed{\\frac{2}{7}} — café 42.<|im_end|>\n",
)


# ---------------------------------------------------------------------------
# Strict Same-Tokenizer Parity Assertion (Qwen3 151,936 Vocab Contract)
# ---------------------------------------------------------------------------
def assert_tokenizer_parity(
    teacher_tokenizer: Any,
    student_tokenizer: Any,
    *,
    teacher_vocab_size: Optional[int] = None,
    student_vocab_size: Optional[int] = None,
    expected_vocab_size: Optional[int] = QWEN3_EXPECTED_VOCAB_SIZE,
    probes: Sequence[str] = TOKENIZER_PARITY_PROBES,
) -> Dict[str, Any]:
    """Asserts exact teacher <-> student tokenizer & embedding-vocab parity for logit KD.

    NOTE: Qwen3 models have `len(tokenizer) == 151,669` while `config.vocab_size == 151,936`
    (padded for tensor-core alignment). Both are checked explicitly when provided.
    """
    t_len = len(teacher_tokenizer)
    s_len = len(student_tokenizer)
    if t_len != s_len:
        raise ValueError(f"Tokenizer length mismatch: teacher={t_len} vs student={s_len}")

    if teacher_vocab_size is not None and student_vocab_size is not None:
        if int(teacher_vocab_size) != int(student_vocab_size):
            raise ValueError(
                f"Model config vocab_size mismatch: teacher={teacher_vocab_size} vs student={student_vocab_size}"
            )
    if expected_vocab_size is not None and expected_vocab_size > 0:
        for label, vsz in (("teacher", teacher_vocab_size), ("student", student_vocab_size)):
            if vsz is not None and int(vsz) != int(expected_vocab_size):
                raise ValueError(
                    f"{label} config vocab_size={vsz} != expected {expected_vocab_size} "
                    "(pass --expected-vocab-size 0 to allow non-Qwen3 vocabularies)"
                )

    t_eos = getattr(teacher_tokenizer, "eos_token_id", None)
    s_eos = getattr(student_tokenizer, "eos_token_id", None)
    if t_eos != s_eos:
        raise ValueError(f"EOS token ID mismatch: teacher={t_eos} vs student={s_eos}")

    special_map: Dict[str, int] = {}
    if hasattr(teacher_tokenizer, "convert_tokens_to_ids") and hasattr(student_tokenizer, "convert_tokens_to_ids"):
        for tok in ("<|im_start|>", "<|im_end|>", "<think>", "</think>"):
            tid = teacher_tokenizer.convert_tokens_to_ids(tok)
            sid = student_tokenizer.convert_tokens_to_ids(tok)
            if tid != sid:
                raise ValueError(f"Special token {tok!r} ID mismatch: teacher={tid} vs student={sid}")
            if isinstance(tid, int) and tid >= 0:
                special_map[tok] = tid

    for idx, text in enumerate(probes):
        t_ids = list(teacher_tokenizer.encode(text, add_special_tokens=False))
        s_ids = list(student_tokenizer.encode(text, add_special_tokens=False))
        if t_ids != s_ids:
            raise ValueError(
                f"Tokenizer probe #{idx} encoding mismatch!\n"
                f"  text={text!r}\n  teacher_ids={t_ids[:24]}\n  student_ids={s_ids[:24]}"
            )

    return {
        "parity_ok": True,
        "tokenizer_len": t_len,
        "config_vocab_size": student_vocab_size or teacher_vocab_size,
        "eos_token_id": s_eos,
        "special_tokens": special_map,
        "probes_checked": len(probes),
    }


# ---------------------------------------------------------------------------
# Pure-Python Reference Math: Sparse (K+1) Top-K JSD / Reverse-KL / Forward-KL + CE
# ---------------------------------------------------------------------------
def _logsumexp_pure(vals: Sequence[float]) -> float:
    m = max(vals)
    return m + math.log(sum(math.exp(x - m) for x in vals))


def _logaddexp_pure(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = a if a >= b else b
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def extract_topk_teacher_pure(
    logits: Sequence[float],
    top_k: int,
    temperature: float = 1.0,
) -> Tuple[List[int], List[float], float]:
    """Extracts exact `(top_idx, top_logp, tail_logp)` at temperature `T` in pure Python."""
    t = float(temperature)
    scaled = [x / t for x in logits]
    lse = _logsumexp_pure(scaled)
    logps = [x - lse for x in scaled]
    k = min(int(top_k), len(logits))
    order = sorted(range(len(logits)), key=lambda i: logps[i], reverse=True)[:k]
    top_logp = [logps[i] for i in order]
    p_sum = sum(math.exp(lp) for lp in top_logp)
    tail_p = max(1e-7, 1.0 - p_sum)
    return order, top_logp, math.log(tail_p)


def resolve_sample_kd_alpha(
    base_alpha: float,
    *,
    domain: str = "",
    ce_only: bool = False,
) -> float:
    """Forces pure supervised CE (`alpha = 0.0`) on `domain == 'identity'` or `ce_only == True` rows.

    Prevents Qwen3 teacher logits (which put high mass on `"Qwen3"` / `"Tongyi Lab"`) from
    overwriting Muse identity examples during Top-K GKD training!
    """
    if ce_only or str(domain or "").strip().lower() == "identity":
        return 0.0
    return float(base_alpha)


def load_cot_jsonl_with_meta(path: pathlib.Path) -> List[Dict[str, Any]]:
    """Loads CoT JSONL rows preserving `domain` and `ce_only` metadata (backward-compatible with V1/V2/V3 JSONLs)."""
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            sys_txt = str(obj.get("system") or "")
            usr_txt = str(obj.get("prompt") or "")
            asst_txt = str(obj.get("assistant_text") or "")
            if not asst_txt and obj.get("thinking") and obj.get("answer"):
                asst_txt = f"<think>\n{obj['thinking']}\n</think>\n\n{obj['answer']}"
            if (not usr_txt or not asst_txt) and isinstance(obj.get("messages"), list):
                for m in obj["messages"]:
                    if not isinstance(m, dict):
                        continue
                    role = m.get("role")
                    content = str(m.get("content") or "")
                    if role == "system" and not sys_txt:
                        sys_txt = content
                    elif role == "user" and not usr_txt:
                        usr_txt = content
                    elif role == "assistant" and not asst_txt:
                        asst_txt = content
            if not usr_txt.strip() or not asst_txt.strip():
                continue
            meta = obj.get("meta") if isinstance(obj.get("meta"), dict) else {}
            dom = str(obj.get("domain") or meta.get("domain") or obj.get("category") or "").strip().lower()
            ce_only = bool(obj.get("ce_only", False) or meta.get("ce_only", False) or dom == "identity")
            rows.append(
                {
                    "system": sys_txt,
                    "prompt": usr_txt,
                    "assistant": asst_txt,
                    "domain": dom,
                    "ce_only": ce_only,
                }
            )
    return rows


def compute_sparse_topk_kd_loss_pure(
    student_logits: Sequence[float],
    target_id: int,
    teacher_top_idx: Optional[Sequence[int]],
    teacher_top_logp: Optional[Sequence[float]],
    teacher_tail_logp: Optional[float],
    *,
    alpha: float = 0.7,
    temperature: float = 1.0,
    loss_type: str = "jsd",
    jsd_beta: float = 0.5,
) -> Tuple[float, float, float]:
    """Exact pure-Python reference for `(K+1)`-bucket sparse Top-K KD + CE loss (supports pure CE when `alpha == 0.0`).

    Returns `(total_loss, kd_div, ce_loss)`.
    """
    t = float(temperature)
    # 1. Exact CE at T=1.0
    lse_1 = _logsumexp_pure(student_logits)
    ce_loss = -(student_logits[target_id] - lse_1)

    if float(alpha) <= 0.0 or teacher_top_idx is None or teacher_top_logp is None or teacher_tail_logp is None:
        return ce_loss, 0.0, ce_loss

    # 2. Student full-vocab log-probs at T on top-K + exact residual tail
    scaled = [x / t for x in student_logits]
    lse_t = _logsumexp_pure(scaled)
    log_q_k = [scaled[idx] - lse_t for idx in teacher_top_idx]
    q_k = [math.exp(lp) for lp in log_q_k]
    q_tail = max(1e-7, 1.0 - sum(q_k))
    log_q_raw = log_q_k + [math.log(q_tail)]
    lse_q = _logsumexp_pure(log_q_raw)
    log_q = [x - lse_q for x in log_q_raw]
    q = [math.exp(x) for x in log_q]

    # 3. Teacher (K+1) distribution renormalized cleanly in FP64
    p_raw = [max(1e-12, math.exp(lp)) for lp in teacher_top_logp] + [max(1e-12, math.exp(teacher_tail_logp))]
    p_z = sum(p_raw)
    p = [x / p_z for x in p_raw]
    log_p = [math.log(x) for x in p]

    # 4. Divergence over (K+1) buckets
    if loss_type == "jsd":
        beta = float(jsd_beta)
        lb = math.log(beta)
        l1b = math.log(1.0 - beta)
        log_m = [_logaddexp_pure(lp + lb, lq + l1b) for lp, lq in zip(log_p, log_q)]
        kl_pm = sum(pi * (lp - lm) for pi, lp, lm in zip(p, log_p, log_m))
        kl_qm = sum(qi * (lq - lm) for qi, lq, lm in zip(q, log_q, log_m))
        kd_div = max(0.0, beta * kl_pm + (1.0 - beta) * kl_qm)
    elif loss_type == "reverse_kl":
        kd_div = max(0.0, sum(qi * (lq - lp) for qi, lq, lp in zip(q, log_q, log_p)))
    elif loss_type == "forward_kl":
        kd_div = max(0.0, sum(pi * (lp - lq) for pi, lp, lq in zip(p, log_p, log_q)))
    else:
        raise ValueError(f"Unsupported distill loss_type={loss_type!r}")

    total = float(alpha) * (t * t * kd_div) + (1.0 - float(alpha)) * ce_loss
    return total, kd_div, ce_loss


# ---------------------------------------------------------------------------
# PyTorch Chunked FP32 Sparse Top-K Distillation (Never Materializes [B, L, V])
# ---------------------------------------------------------------------------
def _get_active_embed_weight(model: Any) -> Optional[Any]:
    """Resolves the active trainable `embed_tokens` weight tensor (unwrapping PEFT `ModulesToSaveWrapper`)."""
    base = model
    if hasattr(base, "get_base_model"):
        try:
            base = base.get_base_model()
        except Exception:
            pass
    emb = base.get_input_embeddings() if hasattr(base, "get_input_embeddings") else None
    if emb is None:
        return None
    mts = getattr(emb, "modules_to_save", None)
    if mts is not None and hasattr(mts, "__contains__") and hasattr(mts, "__getitem__"):
        active_name = getattr(emb, "active_adapter", "default")
        if isinstance(active_name, (list, tuple)) and active_name:
            active_name = active_name[0]
        if active_name in mts and hasattr(mts[active_name], "weight"):
            return mts[active_name].weight
        if "default" in mts and hasattr(mts["default"], "weight"):
            return mts["default"].weight
    return getattr(emb, "weight", None)


def bind_peft_tied_lm_head(model: Any) -> bool:
    """Re-ties `lm_head.weight` to the active trainable `modules_to_save` `embed_tokens.weight`.

    Fixes PEFT's `LoraConfig(modules_to_save=["embed_tokens"])` deep-copy untying pitfall where
    `lm_head.weight` would otherwise stay pinned to the frozen `original_module.weight`!
    """
    base = model
    if hasattr(base, "get_base_model"):
        try:
            base = base.get_base_model()
        except Exception:
            pass
    active_w = _get_active_embed_weight(model)
    head = base.get_output_embeddings() if hasattr(base, "get_output_embeddings") else getattr(base, "lm_head", None)
    if active_w is None or head is None or not hasattr(head, "weight"):
        return False
    if head.weight is not active_w:
        head.weight = active_w
    return head.weight is active_w


def _get_backbone_and_lm_head(model: Any) -> Tuple[Optional[Any], Optional[Any]]:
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


def compute_sparse_topk_kd_chunk_torch(
    student_logits_fp32: Any,
    target_ids: Any,
    teacher_top_idx: Any,
    teacher_top_logp: Any,
    teacher_tail_logp: Any,
    *,
    alpha: float = 0.7,
    temperature: float = 1.0,
    loss_type: str = "jsd",
    jsd_beta: float = 0.5,
) -> Tuple[Any, Any, Any]:
    """Computes exact FP32 per-token `alpha * (T^2 * Div_topK+tail) + (1 - alpha) * CE` on a `[M, V]` chunk.

    Args:
        student_logits_fp32: `[M, V]` FP32 logits for `M <= chunk_tokens` completion tokens.
        target_ids: `[M]` int64 next-token labels.
        teacher_top_idx: `[M, K]` int64/int32 teacher top-K token indices.
        teacher_top_logp: `[M, K]` fp16/fp32 teacher log-probabilities at temperature `T`.
        teacher_tail_logp: `[M]` fp16/fp32 teacher residual tail log-probability at temperature `T`.

    Returns:
        `(total_loss_vec, kd_div_vec, ce_loss_vec)` each of shape `[M]` in FP32.
    """
    import torch
    import torch.nn.functional as F

    z = student_logits_fp32.float()
    t = float(temperature)
    ce_vec = F.cross_entropy(z, target_ids.long(), reduction="none")

    z_t = z / t if t != 1.0 else z
    lse_s = torch.logsumexp(z_t, dim=-1, keepdim=True)  # [M, 1]

    idx_long = teacher_top_idx.long()
    log_q_k = z_t.gather(-1, idx_long) - lse_s  # [M, K]
    q_k = torch.exp(log_q_k)
    q_tail = (1.0 - q_k.sum(dim=-1, keepdim=True)).clamp_min(1e-7)
    log_q_raw = torch.cat([log_q_k, torch.log(q_tail)], dim=-1)  # [M, K+1]
    # Exact log-normalization guarantees sum(q) == 1.0 identically (Gibbs inequality holds strictly!)
    log_q = F.log_softmax(log_q_raw, dim=-1)
    q = torch.exp(log_q)

    # Renormalize cached FP16 teacher (K+1) probabilities cleanly in FP32
    p_k = torch.exp(teacher_top_logp.float())
    p_tail = torch.exp(teacher_tail_logp.float()).unsqueeze(-1)
    p_raw = torch.cat([p_k, p_tail], dim=-1).clamp_min(1e-12)
    p = p_raw / p_raw.sum(dim=-1, keepdim=True)
    log_p = torch.log(p)

    if loss_type == "jsd":
        beta = float(jsd_beta)
        if not (0.0 < beta < 1.0):
            raise ValueError(f"jsd_beta must be in (0, 1), got {beta}")
        log_m = torch.logaddexp(log_p + math.log(beta), log_q + math.log(1.0 - beta))
        kl_pm = (p * (log_p - log_m)).sum(dim=-1)
        kl_qm = (q * (log_q - log_m)).sum(dim=-1)
        kd_vec = (beta * kl_pm + (1.0 - beta) * kl_qm).clamp_min(0.0)
    elif loss_type == "reverse_kl":
        kd_vec = (q * (log_q - log_p)).sum(dim=-1).clamp_min(0.0)
    elif loss_type == "forward_kl":
        kd_vec = (p * (log_p - log_q)).sum(dim=-1).clamp_min(0.0)
    else:
        raise ValueError(f"Unsupported distill loss_type={loss_type!r}")

    total_vec = float(alpha) * (t * t * kd_vec) + (1.0 - float(alpha)) * ce_vec
    return total_vec, kd_vec, ce_vec


def chunked_kd_backward_step_torch(
    student_model: Any,
    input_ids: Any,
    prompt_len: int,
    teacher_top_idx: Optional[Any],
    teacher_top_logp: Optional[Any],
    teacher_tail_logp: Optional[Any],
    *,
    alpha: float = 0.7,
    temperature: float = 1.0,
    loss_type: str = "jsd",
    jsd_beta: float = 0.5,
    chunk_tokens: int = 128,
    loss_scale: float = 1.0,
    backward: bool = True,
    domain: str = "",
    ce_only: bool = False,
) -> Dict[str, float]:
    """Runs chunked FP32 sparse Top-K KD (or pure CE when `ce_only` / `domain=='identity'` / `alpha==0`) forward (+ optional exact backward).

    Peak logit memory is capped at `[<=chunk_tokens, V]` FP32 (~77 MiB for Qwen3 V=151,936)
    using decoupled chunked hidden-state gradient accumulation (`grad_h_comp`) so `[B, L, V]`
    is NEVER materialized in VRAM!
    """
    import torch
    import torch.nn.functional as F

    eff_alpha = resolve_sample_kd_alpha(alpha, domain=domain, ce_only=ce_only)
    pure_ce = (eff_alpha <= 0.0) or (teacher_top_idx is None) or (teacher_top_logp is None) or (teacher_tail_logp is None)

    device = input_ids.device
    seq_len = int(input_ids.shape[1])
    start_pos = max(1, int(prompt_len))
    n_comp = seq_len - start_pos
    if n_comp <= 0:
        return {"loss": 0.0, "kd_div": 0.0, "ce_loss": 0.0, "n_tokens": 0.0, "eff_alpha": eff_alpha}

    targets = input_ids[0, start_pos:seq_len]  # [n_comp]
    t_idx = None if pure_ce else teacher_top_idx[:n_comp].to(device, non_blocking=True)
    t_lp = None if pure_ce else teacher_top_logp[:n_comp].to(device, non_blocking=True)
    t_tail = None if pure_ce else teacher_tail_logp[:n_comp].to(device, non_blocking=True)
    attn_mask = torch.ones_like(input_ids)

    backbone, lm_head = _get_backbone_and_lm_head(student_model)
    step = max(1, int(chunk_tokens))
    denom = float(n_comp) * float(loss_scale)

    total_sum = 0.0
    kd_sum = 0.0
    ce_sum = 0.0

    def _chunk_loss_vecs(logits_c: Any, s: int, e: int) -> Tuple[Any, Any, Any]:
        if pure_ce:
            ce_c = F.cross_entropy(logits_c.float(), targets[s:e].long(), reduction="none")
            return ce_c, torch.zeros_like(ce_c), ce_c
        return compute_sparse_topk_kd_chunk_torch(
            logits_c,
            targets[s:e],
            t_idx[s:e],
            t_lp[s:e],
            t_tail[s:e],
            alpha=eff_alpha,
            temperature=temperature,
            loss_type=loss_type,
            jsd_beta=jsd_beta,
        )

    if backbone is not None and lm_head is not None:
        bb_out = backbone(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        hidden = bb_out.last_hidden_state if hasattr(bb_out, "last_hidden_state") else bb_out[0]
        h_comp = hidden[0, start_pos - 1 : seq_len - 1, :]  # [n_comp, H]

        if backward:
            grad_h = torch.zeros_like(h_comp)
            for s in range(0, n_comp, step):
                e = min(n_comp, s + step)
                h_c = h_comp[s:e].detach().requires_grad_(True)
                logits_c = lm_head(h_c).float()
                tot_c, kd_c, ce_c = _chunk_loss_vecs(logits_c, s, e)
                chunk_loss = tot_c.sum() / denom
                if not torch.isfinite(chunk_loss):
                    raise RuntimeError(f"Non-finite V3/V4 KD chunk loss: {chunk_loss}")
                chunk_loss.backward()
                grad_h[s:e] = h_c.grad
                total_sum += float(tot_c.detach().sum().cpu())
                kd_sum += float(kd_c.detach().sum().cpu())
                ce_sum += float(ce_c.detach().sum().cpu())
                del logits_c, tot_c, kd_c, ce_c, chunk_loss, h_c
            # Single exact backward pass through student backbone!
            h_comp.backward(grad_h)
        else:
            with torch.no_grad():
                for s in range(0, n_comp, step):
                    e = min(n_comp, s + step)
                    logits_c = lm_head(h_comp[s:e]).float()
                    tot_c, kd_c, ce_c = _chunk_loss_vecs(logits_c, s, e)
                    total_sum += float(tot_c.sum().cpu())
                    kd_sum += float(kd_c.sum().cpu())
                    ce_sum += float(ce_c.sum().cpu())
    else:
        # Generic nn.Module fallback (still chunks FP32 cast)
        out = student_model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        logits_all = out.logits if hasattr(out, "logits") else out
        logits_comp = logits_all[0, start_pos - 1 : seq_len - 1, :]
        chunk_losses: List[Any] = []
        for s in range(0, n_comp, step):
            e = min(n_comp, s + step)
            tot_c, kd_c, ce_c = _chunk_loss_vecs(logits_comp[s:e].float(), s, e)
            chunk_losses.append(tot_c.sum())
            total_sum += float(tot_c.detach().sum().cpu())
            kd_sum += float(kd_c.detach().sum().cpu())
            ce_sum += float(ce_c.detach().sum().cpu())
        loss_all = sum(chunk_losses) / denom
        if backward:
            loss_all.backward()

    return {
        "loss": total_sum / float(n_comp),
        "kd_div": kd_sum / float(n_comp),
        "ce_loss": ce_sum / float(n_comp),
        "n_tokens": float(n_comp),
        "eff_alpha": eff_alpha,
    }


# ---------------------------------------------------------------------------
# Stage A: Offline Top-K Teacher Logit Caching (4-bit NF4 or BF16 on 1x 5090)
# ---------------------------------------------------------------------------
def cache_teacher_topk_single_seq_torch(
    teacher_model: Any,
    input_ids: Any,
    prompt_len: int,
    *,
    top_k: int = 64,
    temperature: float = 1.0,
    chunk_tokens: int = 128,
) -> Tuple[Any, Any, Any]:
    """Extracts `(top_idx[int32], top_logp[fp16], tail_logp[fp16])` for completion tokens only."""
    import torch
    import torch.nn.functional as F

    seq_len = int(input_ids.shape[1])
    start_pos = max(1, int(prompt_len))
    n_comp = seq_len - start_pos
    attn_mask = torch.ones_like(input_ids)
    t = float(temperature)

    backbone, lm_head = _get_backbone_and_lm_head(teacher_model)
    step = max(1, int(chunk_tokens))

    top_idx_parts: List[Any] = []
    top_lp_parts: List[Any] = []
    tail_lp_parts: List[Any] = []

    with torch.inference_mode():
        if backbone is not None and lm_head is not None:
            bb_out = backbone(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
            hidden = bb_out.last_hidden_state if hasattr(bb_out, "last_hidden_state") else bb_out[0]
            h_comp = hidden[0, start_pos - 1 : seq_len - 1, :]
            for s in range(0, n_comp, step):
                e = min(n_comp, s + step)
                z = lm_head(h_comp[s:e]).float()
                if t != 1.0:
                    z = z / t
                logp = F.log_softmax(z, dim=-1)
                k = min(int(top_k), z.shape[-1])
                vals, idxs = torch.topk(logp, k=k, dim=-1)
                tail_p = (1.0 - torch.exp(vals).sum(dim=-1)).clamp_min(1e-7)
                top_idx_parts.append(idxs.to(torch.int32).cpu())
                top_lp_parts.append(vals.to(torch.float16).cpu())
                tail_lp_parts.append(torch.log(tail_p).to(torch.float16).cpu())
        else:
            out = teacher_model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
            logits_all = out.logits if hasattr(out, "logits") else out
            logits_comp = logits_all[0, start_pos - 1 : seq_len - 1, :]
            for s in range(0, n_comp, step):
                e = min(n_comp, s + step)
                z = logits_comp[s:e].float()
                if t != 1.0:
                    z = z / t
                logp = F.log_softmax(z, dim=-1)
                k = min(int(top_k), z.shape[-1])
                vals, idxs = torch.topk(logp, k=k, dim=-1)
                tail_p = (1.0 - torch.exp(vals).sum(dim=-1)).clamp_min(1e-7)
                top_idx_parts.append(idxs.to(torch.int32).cpu())
                top_lp_parts.append(vals.to(torch.float16).cpu())
                tail_lp_parts.append(torch.log(tail_p).to(torch.float16).cpu())

    return (
        torch.cat(top_idx_parts, dim=0),
        torch.cat(top_lp_parts, dim=0),
        torch.cat(tail_lp_parts, dim=0),
    )


def _is_exl3_model_dir(path: pathlib.Path) -> bool:
    if not path.is_dir():
        return False
    qcfg_p = path / "quantization_config.json"
    if qcfg_p.is_file():
        try:
            qcfg = json.loads(qcfg_p.read_text(encoding="utf-8"))
            if str(qcfg.get("quant_method", "")).lower() == "exl3":
                return True
        except Exception:
            pass
    cfg_p = path / "config.json"
    if cfg_p.is_file():
        try:
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            qc = cfg.get("quantization_config") or {}
            if isinstance(qc, dict) and str(qc.get("quant_method", "")).lower() == "exl3":
                return True
        except Exception:
            pass
    return False


def _resolve_teacher_backend(teacher_model: str, requested: str) -> str:
    if requested in ("exllamav3", "hf"):
        return requested
    p = pathlib.Path(teacher_model)
    if _is_exl3_model_dir(p):
        return "exllamav3"
    low = teacher_model.lower()
    if "exl3" in low:
        return "exllamav3"
    return "hf"


def _resolve_local_model_dir(model_ref: str) -> pathlib.Path:
    p = pathlib.Path(model_ref)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download  # type: ignore

    return pathlib.Path(snapshot_download(repo_id=model_ref))


def cache_teacher_topk_exllamav3_seq(
    exl3_model: Any,
    full_ids: Sequence[int],
    prompt_len: int,
    *,
    top_k: int = 64,
    temperature: float = 1.0,
    chunk_tokens: int = 128,
) -> Tuple[Any, Any, Any]:
    """Extracts `(top_idx[int32], top_logp[fp16], tail_logp[fp16])` from an ExLlamaV3 teacher model.

    Runs `exl3_model.forward(input_ids_cpu)` (ExLlamaV3 expects CPU int64 `input_ids`),
    slices ONLY completion positions `[start_pos - 1 : seq_len - 1]`, and chunks FP32
    `log_softmax` + `topk` so `[1, L, V]` FP32 is never materialized!
    """
    import torch
    import torch.nn.functional as F

    seq_len = len(full_ids)
    start_pos = max(1, int(prompt_len))
    n_comp = seq_len - start_pos
    ids_cpu = torch.tensor([list(full_ids)], dtype=torch.long)
    t = float(temperature)
    step = max(1, int(chunk_tokens))

    top_idx_parts: List[Any] = []
    top_lp_parts: List[Any] = []
    tail_lp_parts: List[Any] = []

    with torch.inference_mode():
        logits_all = exl3_model.forward(ids_cpu)
        logits_comp = logits_all[0, start_pos - 1 : seq_len - 1, :]
        del logits_all
        for s in range(0, n_comp, step):
            e = min(n_comp, s + step)
            z = logits_comp[s:e].float()
            if t != 1.0:
                z = z / t
            logp = F.log_softmax(z, dim=-1)
            k = min(int(top_k), z.shape[-1])
            vals, idxs = torch.topk(logp, k=k, dim=-1)
            tail_p = (1.0 - torch.exp(vals).sum(dim=-1)).clamp_min(1e-7)
            top_idx_parts.append(idxs.to(torch.int32).cpu())
            top_lp_parts.append(vals.to(torch.float16).cpu())
            tail_lp_parts.append(torch.log(tail_p).to(torch.float16).cpu())
        del logits_comp

    return (
        torch.cat(top_idx_parts, dim=0),
        torch.cat(top_lp_parts, dim=0),
        torch.cat(tail_lp_parts, dim=0),
    )


def run_stage_a_cache(args: argparse.Namespace) -> pathlib.Path:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    if not args.teacher_model:
        raise RuntimeError("--teacher-model is required for Stage A caching")
    if not args.dataset:
        raise RuntimeError("--dataset (verified CoT JSONL) is required for Stage A caching")
    if not args.cache_dir:
        raise RuntimeError("--cache-dir is required for Stage A caching")

    cache_dir = pathlib.Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    student_ref = args.student_model or args.teacher_model
    backend = _resolve_teacher_backend(args.teacher_model, args.teacher_backend)

    # Resolve local directory for EXL3 models (allows HF repo IDs like async0x42/Qwen3-30B-A3B-Thinking-2507-exl3_4.5bpw)
    teacher_src = str(_resolve_local_model_dir(args.teacher_model)) if backend == "exllamav3" else args.teacher_model

    # 1. Strict same-tokenizer parity assertion BEFORE loading heavy teacher weights!
    t_cfg = AutoConfig.from_pretrained(teacher_src, trust_remote_code=True)
    s_cfg = AutoConfig.from_pretrained(student_ref, trust_remote_code=True)
    t_tok = AutoTokenizer.from_pretrained(teacher_src, trust_remote_code=True)
    s_tok = AutoTokenizer.from_pretrained(student_ref, trust_remote_code=True)
    t_vsz = int(getattr(t_cfg, "vocab_size", 0) or getattr(getattr(t_cfg, "text_config", None), "vocab_size", 0))
    s_vsz = int(getattr(s_cfg, "vocab_size", 0) or getattr(getattr(s_cfg, "text_config", None), "vocab_size", 0))
    parity = assert_tokenizer_parity(
        t_tok,
        s_tok,
        teacher_vocab_size=t_vsz,
        student_vocab_size=s_vsz,
        expected_vocab_size=args.expected_vocab_size if args.expected_vocab_size > 0 else None,
    )
    print(f"[02d_v3_kd:StageA] Tokenizer parity VERIFIED (backend={backend}): {json.dumps(parity)}")

    # 2. Load & shard verified CoT dataset (preserving `domain` / `ce_only` metadata for Muse identity!)
    raw_rows = load_cot_jsonl_with_meta(pathlib.Path(args.dataset))
    if not raw_rows:
        raise RuntimeError(f"No valid CoT samples found in {args.dataset}")
    rng = random.Random(args.seed)
    rng.shuffle(raw_rows)
    if args.max_samples > 0:
        raw_rows = raw_rows[: args.max_samples]

    n_ce_only_rows = sum(1 for r in raw_rows if r["ce_only"])
    shard_rows = [r for i, r in enumerate(raw_rows) if i % args.num_shards == args.shard_id]
    print(
        f"[02d_v3_kd:StageA] Caching shard {args.shard_id}/{args.num_shards}: "
        f"backend={backend}, {len(shard_rows)}/{len(raw_rows)} samples (ce_only/identity={n_ce_only_rows}), "
        f"K={args.top_k}, T={args.temperature}"
    )

    # 3. Load teacher model (`exllamav3` EXL3 4.5bpw OR HF 4-bit NF4 / BF16)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    load_mode = args.teacher_load_mode
    if backend == "exllamav3":
        from exllamav3 import Config as Exl3Config, Model as Exl3Model  # type: ignore

        exl_cfg = Exl3Config.from_directory(teacher_src)
        teacher: Any = Exl3Model.from_config(exl_cfg)
        teacher.load(progressbar=True)
        load_mode = "exllamav3"
    else:
        if load_mode == "auto":
            load_mode = "4bit" if device.type == "cuda" else "bf16"

        if load_mode == "4bit" and device.type == "cuda":
            # Guard against transformers 5.x MoE 3D nn.Parameter BnB skip OOM on 32 GiB GPUs
            mtype = str(getattr(t_cfg, "model_type", "")).lower()
            if "moe" in mtype:
                print(
                    f"[02d_v3_kd:StageA] WARNING: HF 4-bit BnB skips 3D nn.Parameter experts on {mtype} in "
                    "transformers 5.x (~58 GiB VRAM). Prefer `--teacher-backend exllamav3` with an EXL3 4.5bpw "
                    "checkpoint (e.g. async0x42/Qwen3-30B-A3B-Thinking-2507-exl3_4.5bpw) on 32 GiB RTX 5090!",
                    file=sys.stderr,
                )
            from transformers import BitsAndBytesConfig

            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            teacher = AutoModelForCausalLM.from_pretrained(
                teacher_src,
                quantization_config=bnb_cfg,
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
                device_map="auto",
                trust_remote_code=True,
            )
        else:
            teacher = AutoModelForCausalLM.from_pretrained(
                teacher_src,
                torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
                attn_implementation="sdpa",
                device_map="auto" if device.type == "cuda" else None,
                trust_remote_code=True,
            )
            if device.type != "cuda":
                teacher.to(device)
        teacher.eval()
        teacher.config.use_cache = False

    def encode_no_special(txt: str) -> List[int]:
        return t_tok.encode(txt, add_special_tokens=False)

    # 4. Stream samples -> write compact sharded `.pt` files (resumable per part!)
    part_size = max(1, int(args.cache_part_size))
    part_files: List[str] = []
    total_cached = 0
    total_comp_tokens = 0
    t0 = time.monotonic()

    n_parts = math.ceil(len(shard_rows) / float(part_size))
    for part_idx in range(n_parts):
        part_name = f"topk_shard{args.shard_id:02d}_part{part_idx:04d}.pt"
        part_path = cache_dir / part_name
        part_slice = shard_rows[part_idx * part_size : (part_idx + 1) * part_size]

        if part_path.is_file() and not args.overwrite_cache:
            existing = torch.load(part_path, map_location="cpu", weights_only=False)
            total_cached += len(existing)
            total_comp_tokens += sum(
                int(x["top_idx"].shape[0]) if x.get("top_idx") is not None else max(0, int(len(x["input_ids"]) - int(x["prompt_len"])))
                for x in existing
            )
            part_files.append(part_name)
            continue

        records: List[Dict[str, Any]] = []
        for row_obj in part_slice:
            sys_txt = row_obj["system"]
            usr_txt = row_obj["prompt"]
            asst_txt = row_obj["assistant"]
            dom = row_obj["domain"]
            is_ce_only = bool(row_obj["ce_only"])
            prefix_txt, comp_txt = _TRAIN_MOD.format_qwen3_chat_parts(sys_txt, usr_txt, asst_txt)
            p_ids = encode_no_special(prefix_txt)
            c_ids = encode_no_special(comp_txt)
            if not p_ids or not c_ids:
                continue
            full_ids = p_ids + c_ids
            if len(full_ids) > args.seq_len:
                full_ids = full_ids[: args.seq_len]
            if len(full_ids) <= len(p_ids):
                continue

            # CRITICAL: Skip Qwen3 teacher forward pass on `domain == 'identity'` / `ce_only` rows!
            if is_ce_only:
                records.append(
                    {
                        "input_ids": torch.tensor(full_ids, dtype=torch.int32),
                        "prompt_len": int(len(p_ids)),
                        "top_idx": None,
                        "top_logp": None,
                        "tail_logp": None,
                        "domain": dom or "identity",
                        "ce_only": True,
                    }
                )
                total_cached += 1
                total_comp_tokens += len(full_ids) - len(p_ids)
                continue

            if backend == "exllamav3":
                top_idx, top_lp, tail_lp = cache_teacher_topk_exllamav3_seq(
                    teacher,
                    full_ids,
                    prompt_len=len(p_ids),
                    top_k=args.top_k,
                    temperature=args.temperature,
                    chunk_tokens=args.logit_chunk_tokens,
                )
            else:
                ids_t = torch.tensor([full_ids], dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    top_idx, top_lp, tail_lp = cache_teacher_topk_single_seq_torch(
                        teacher,
                        ids_t,
                        prompt_len=len(p_ids),
                        top_k=args.top_k,
                        temperature=args.temperature,
                        chunk_tokens=args.logit_chunk_tokens,
                    )
            records.append(
                {
                    "input_ids": torch.tensor(full_ids, dtype=torch.int32),
                    "prompt_len": int(len(p_ids)),
                    "top_idx": top_idx,
                    "top_logp": top_lp,
                    "tail_logp": tail_lp,
                    "domain": dom,
                    "ce_only": False,
                }
            )
            total_cached += 1
            total_comp_tokens += int(top_idx.shape[0])

        if records:
            tmp_p = part_path.with_suffix(".pt.tmp")
            torch.save(records, tmp_p)
            os.replace(tmp_p, part_path)
            part_files.append(part_name)

        dt = max(1e-3, time.monotonic() - t0)
        print(
            f"[02d_v3_kd:StageA] shard={args.shard_id} part={part_idx + 1}/{n_parts} "
            f"samples={total_cached} comp_toks={total_comp_tokens} ({total_comp_tokens / dt:.0f} tok/s)"
        )

    manifest = {
        "teacher_model": args.teacher_model,
        "teacher_backend": backend,
        "student_ref_model": student_ref,
        "teacher_load_mode": load_mode,
        "vocab_size": t_vsz,
        "tokenizer_len": len(t_tok),
        "top_k": int(args.top_k),
        "temperature": float(args.temperature),
        "seq_len": int(args.seq_len),
        "shard_id": int(args.shard_id),
        "num_shards": int(args.num_shards),
        "num_samples": total_cached,
        "total_comp_tokens": total_comp_tokens,
        "part_files": part_files,
        "parity": parity,
    }
    manifest_path = cache_dir / f"manifest_shard{args.shard_id:02d}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Free teacher VRAM completely before Stage B!
    if backend == "exllamav3" and hasattr(teacher, "unload"):
        try:
            teacher.unload()
        except Exception:
            pass
    del teacher
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[02d_v3_kd:StageA] Complete -> {manifest_path} ({total_cached} samples, {total_comp_tokens} completion tokens)")
    return cache_dir


# ---------------------------------------------------------------------------
# Stage B: Student Sparse Top-K Generalized JSD / Reverse-KL + CE Training
# ---------------------------------------------------------------------------
def _cosine_lr(step: int, warmup_steps: int, total_steps: int, base_lr: float, min_lr_ratio: float = 0.05) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def run_stage_b_train(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    if not args.student_model:
        raise RuntimeError("--student-model is required for Stage B training")
    if not args.cache_dir:
        raise RuntimeError("--cache-dir is required for Stage B training")
    if not args.output_dir:
        raise RuntimeError("--output-dir is required for Stage B training")

    cache_dir = pathlib.Path(args.cache_dir)
    out_dir = pathlib.Path(args.output_dir)
    ckpt_root = pathlib.Path(args.checkpoint_dir) if args.checkpoint_dir else (out_dir.parent / f"{out_dir.name}_ckpts")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    # 1. Discover all cached shards & verify student vocab/tokenizer parity against cache manifest(s)
    manifests = sorted(cache_dir.glob("manifest_shard*.json"))
    if not manifests:
        raise FileNotFoundError(f"No manifest_shard*.json found in {cache_dir}")

    part_paths: List[pathlib.Path] = []
    cache_vocab = None
    cache_tok_len = None
    cache_temp = float(args.temperature)
    cache_top_k = int(args.top_k)
    teacher_name = ""

    for mp in manifests:
        m = json.loads(mp.read_text(encoding="utf-8"))
        cache_vocab = cache_vocab or int(m.get("vocab_size", 0))
        cache_tok_len = cache_tok_len or int(m.get("tokenizer_len", 0))
        cache_temp = float(m.get("temperature", cache_temp))
        cache_top_k = int(m.get("top_k", cache_top_k))
        teacher_name = teacher_name or str(m.get("teacher_model", ""))
        for pf in m.get("part_files", []):
            p = cache_dir / pf
            if p.is_file():
                part_paths.append(p)
    if not part_paths:
        raise FileNotFoundError(f"No cached topk_shard*.pt files found in {cache_dir}")

    s_cfg = AutoConfig.from_pretrained(args.student_model, trust_remote_code=True)
    s_tok = AutoTokenizer.from_pretrained(args.student_model, trust_remote_code=True)
    s_vsz = int(getattr(s_cfg, "vocab_size", 0) or getattr(getattr(s_cfg, "text_config", None), "vocab_size", 0))
    if cache_vocab and s_vsz != cache_vocab:
        raise ValueError(f"Student vocab_size={s_vsz} != cached teacher vocab_size={cache_vocab}")
    if cache_tok_len and len(s_tok) != cache_tok_len:
        raise ValueError(f"Student tokenizer_len={len(s_tok)} != cached teacher tokenizer_len={cache_tok_len}")
    if args.expected_vocab_size > 0 and s_vsz != args.expected_vocab_size:
        raise ValueError(f"Student vocab_size={s_vsz} != expected {args.expected_vocab_size}")
    if args.teacher_model:
        t_tok = AutoTokenizer.from_pretrained(args.teacher_model, trust_remote_code=True)
        t_cfg = AutoConfig.from_pretrained(args.teacher_model, trust_remote_code=True)
        t_vsz = int(getattr(t_cfg, "vocab_size", 0) or getattr(getattr(t_cfg, "text_config", None), "vocab_size", 0))
        assert_tokenizer_parity(
            t_tok,
            s_tok,
            teacher_vocab_size=t_vsz,
            student_vocab_size=s_vsz,
            expected_vocab_size=args.expected_vocab_size if args.expected_vocab_size > 0 else None,
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # 2. Load student model (ZERO teacher VRAM!)
    tie_emb_adapt = bool(getattr(args, "tie_word_embeddings", False))
    lora_modules_to_save = ["embed_tokens"] if tie_emb_adapt else None

    def _apply_tie_word_embeddings(m_obj: Any) -> None:
        """Ties `embed_tokens` == `lm_head` (init from `lm_head`) for Qwen3-8B Tied EXL3 adaptation."""
        if not tie_emb_adapt:
            return
        emb = m_obj.get_input_embeddings()
        head = m_obj.get_output_embeddings()
        if emb is not None and head is not None and emb.weight.shape == head.weight.shape:
            with torch.no_grad():
                emb.weight.copy_(head.weight)
            m_obj.config.tie_word_embeddings = True
            if hasattr(m_obj, "tie_weights"):
                m_obj.tie_weights()
            print("[02d_v3_kd:StageB] Tied student embeddings (`embed_tokens == lm_head`, `tie_word_embeddings=True`).")

    def _build_lora_config(lora_cls: Any) -> Any:
        import inspect

        kw: Dict[str, Any] = {
            "r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "use_rslora": bool(args.use_rslora),
            "bias": "none",
            "task_type": "CAUSAL_LM",
            "target_modules": LORA_TARGET_MODULES,
            "modules_to_save": lora_modules_to_save,
        }
        if tie_emb_adapt and "ensure_weight_tying" in inspect.signature(lora_cls.__init__).parameters:
            kw["ensure_weight_tying"] = True
        return lora_cls(**kw)

    is_peft_mode = args.mode in ("lora", "qlora")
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
            args.student_model,
            quantization_config=bnb_cfg,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": f"cuda:{device.index or 0}" if device.type == "cuda" else "cpu"},
            trust_remote_code=True,
        )
        _apply_tie_word_embeddings(model)
        model.config.use_cache = False
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        lora_cfg = _build_lora_config(LoraConfig)
        model = get_peft_model(model, lora_cfg)
        if tie_emb_adapt:
            assert bind_peft_tied_lm_head(model), "Failed to bind lm_head.weight to active trainable embed_tokens!"
        model.print_trainable_parameters()
    elif args.mode == "lora":
        from peft import LoraConfig, get_peft_model

        model = AutoModelForCausalLM.from_pretrained(
            args.student_model,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=True,
        ).to(device)
        _apply_tie_word_embeddings(model)
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        lora_cfg = _build_lora_config(LoraConfig)
        model = get_peft_model(model, lora_cfg)
        if tie_emb_adapt:
            assert bind_peft_tied_lm_head(model), "Failed to bind lm_head.weight to active trainable embed_tokens!"
        model.print_trainable_parameters()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.student_model,
            torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            attn_implementation="sdpa",
            trust_remote_code=True,
        ).to(device)
        _apply_tie_word_embeddings(model)
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    lr = args.lr if args.lr > 0.0 else (2e-5 if is_peft_mode else 1e-5)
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
                trainable_params, lr=lr, weight_decay=args.weight_decay, fused=(device.type == "cuda")
            )
    except Exception:
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=args.weight_decay)

    # Optional extra pure-CE JSONL rows (e.g. Muse identity traces injected directly into Stage B!)
    extra_ce_records: List[Dict[str, Any]] = []
    if getattr(args, "extra_ce_jsonl", ""):
        for r_obj in load_cot_jsonl_with_meta(pathlib.Path(args.extra_ce_jsonl)):
            prefix_txt, comp_txt = _TRAIN_MOD.format_qwen3_chat_parts(r_obj["system"], r_obj["prompt"], r_obj["assistant"])
            p_ids = s_tok.encode(prefix_txt, add_special_tokens=False)
            c_ids = s_tok.encode(comp_txt, add_special_tokens=False)
            if not p_ids or not c_ids:
                continue
            full_ids = (p_ids + c_ids)[: args.seq_len]
            if len(full_ids) <= len(p_ids):
                continue
            extra_ce_records.append(
                {
                    "input_ids": torch.tensor(full_ids, dtype=torch.int32),
                    "prompt_len": int(len(p_ids)),
                    "top_idx": None,
                    "top_logp": None,
                    "tail_logp": None,
                    "domain": r_obj["domain"] or "identity",
                    "ce_only": True,
                }
            )

    id_oversample = max(1, int(getattr(args, "identity_oversample", 3)))

    # Count samples across parts (accounting for identity oversampling + extra pure-CE rows)
    total_samples = 0
    total_ce_only_samples = 0
    for pp in part_paths:
        part_recs = torch.load(pp, map_location="cpu", weights_only=False)
        for rec in part_recs:
            is_id = bool(rec.get("ce_only", False)) or str(rec.get("domain") or "").strip().lower() == "identity"
            mult = id_oversample if is_id else 1
            total_samples += mult
            if is_id:
                total_ce_only_samples += mult
    if extra_ce_records:
        total_samples += len(extra_ce_records) * id_oversample
        total_ce_only_samples += len(extra_ce_records) * id_oversample
    steps_per_epoch = max(1, math.ceil(total_samples / float(max(1, args.grad_accum))))
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    print(
        f"[02d_v3_kd:StageB] student={args.student_model} teacher_cache={teacher_name} mode={args.mode} "
        f"loss={args.distill_loss}(beta={args.jsd_beta}) alpha={args.alpha} T={cache_temp} K={cache_top_k} "
        f"samples={total_samples} (ce_only_identity={total_ce_only_samples}, oversample={id_oversample}x) "
        f"grad_accum={args.grad_accum} steps={total_steps} lr={lr:.2e}"
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    micro_count = 0
    acc_loss = 0.0
    acc_kd = 0.0
    acc_ce = 0.0
    acc_n = 0
    rng = random.Random(args.seed)
    t0 = time.monotonic()
    history: List[Dict[str, Any]] = []

    for epoch in range(args.epochs):
        epoch_parts = list(part_paths)
        rng.shuffle(epoch_parts)
        for p_idx, pp in enumerate(epoch_parts):
            raw_records = torch.load(pp, map_location="cpu", weights_only=False)
            records: List[Dict[str, Any]] = []
            for rec in raw_records:
                is_id = bool(rec.get("ce_only", False)) or str(rec.get("domain") or "").strip().lower() == "identity"
                if is_id:
                    for _ in range(id_oversample):
                        records.append(rec)
                else:
                    records.append(rec)
            # Spread extra_ce_records evenly across parts in the epoch
            if extra_ce_records:
                n_parts_ep = max(1, len(epoch_parts))
                for idx_e, erec in enumerate(extra_ce_records):
                    if idx_e % n_parts_ep == p_idx:
                        for _ in range(id_oversample):
                            records.append(erec)
            rng.shuffle(records)
            for rec in records:
                ids_t = rec["input_ids"].to(torch.long).unsqueeze(0).to(device, non_blocking=True)
                rec_dom = str(rec.get("domain") or "")
                rec_ce_only = bool(rec.get("ce_only", False)) or rec_dom.strip().lower() == "identity"
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    m = chunked_kd_backward_step_torch(
                        model,
                        ids_t,
                        prompt_len=int(rec["prompt_len"]),
                        teacher_top_idx=rec.get("top_idx"),
                        teacher_top_logp=rec.get("top_logp"),
                        teacher_tail_logp=rec.get("tail_logp"),
                        alpha=args.alpha,
                        temperature=cache_temp,
                        loss_type=args.distill_loss,
                        jsd_beta=args.jsd_beta,
                        chunk_tokens=args.logit_chunk_tokens,
                        loss_scale=float(args.grad_accum),
                        backward=True,
                        domain=rec_dom,
                        ce_only=rec_ce_only,
                    )
                acc_loss += m["loss"]
                acc_kd += m["kd_div"]
                acc_ce += m["ce_loss"]
                acc_n += 1
                micro_count += 1

                if micro_count % args.grad_accum != 0:
                    continue

                cur_lr = _cosine_lr(global_step, warmup_steps, total_steps, lr, min_lr_ratio=args.min_lr_ratio)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                rec_log = {
                    "step": global_step,
                    "epoch": epoch + 1,
                    "loss": round(acc_loss / max(1, acc_n), 5),
                    "kd_div": round(acc_kd / max(1, acc_n), 5),
                    "ce_loss": round(acc_ce / max(1, acc_n), 5),
                    "grad_norm": round(grad_norm, 4),
                    "lr": cur_lr,
                }
                history.append(rec_log)
                if global_step % args.log_every == 0 or global_step == 1:
                    dt = max(1e-3, time.monotonic() - t0)
                    sps = global_step / dt
                    eta_m = max(0.0, (total_steps - global_step) / max(1e-6, sps) / 60.0)
                    print(
                        f"[02d_v3_kd:StageB] step={global_step}/{total_steps} ep={epoch + 1} "
                        f"loss={rec_log['loss']:.4f} kd={rec_log['kd_div']:.4f} ce={rec_log['ce_loss']:.4f} "
                        f"gn={grad_norm:.2f} lr={cur_lr:.2e} ({sps:.2f} step/s, eta={eta_m:.1f}m)"
                    )
                acc_loss = acc_kd = acc_ce = 0.0
                acc_n = 0

                if args.save_every > 0 and global_step % args.save_every == 0:
                    cdir = ckpt_root / f"checkpoint-{global_step}"
                    cdir.mkdir(parents=True, exist_ok=True)
                    if is_peft_mode:
                        model.save_pretrained(cdir)
                    else:
                        torch.save(model.state_dict(), cdir / "model_state.pt")
                    (cdir / "kd_state.json").write_text(json.dumps(rec_log, indent=2) + "\n", encoding="utf-8")

                if args.max_steps > 0 and global_step >= args.max_steps:
                    break
            if args.max_steps > 0 and global_step >= args.max_steps:
                break
        if args.max_steps > 0 and global_step >= args.max_steps:
            break

    # Flush any remaining accumulated micro-batches
    if acc_n > 0 and (args.max_steps <= 0 or global_step < args.max_steps):
        cur_lr = _cosine_lr(global_step, warmup_steps, total_steps, lr, min_lr_ratio=args.min_lr_ratio)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        global_step += 1

    # 3. Export clean merged BF16 HuggingFace checkpoint
    if is_peft_mode:
        adapter_dir = ckpt_root / "final_kd_adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(adapter_dir)
        del model, optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print(f"[02d_v3_kd:StageB] Reloading {args.student_model} in BF16 and merging LoRA r={args.lora_r} -> {out_dir}")
        from peft import PeftModel

        base_bf16 = AutoModelForCausalLM.from_pretrained(
            args.student_model,
            torch_dtype=torch.bfloat16,
            device_map="cpu",
            trust_remote_code=True,
        )
        _apply_tie_word_embeddings(base_bf16)
        merged = PeftModel.from_pretrained(base_bf16, str(adapter_dir))
        merged = merged.merge_and_unload()
        if tie_emb_adapt:
            merged.config.tie_word_embeddings = True
            if hasattr(merged, "tie_weights"):
                merged.tie_weights()
        merged.save_pretrained(out_dir, safe_serialization=True)
        s_tok.save_pretrained(out_dir)
    else:
        model.to(dtype=torch.bfloat16)
        model.save_pretrained(out_dir, safe_serialization=True)
        s_tok.save_pretrained(out_dir)

    meta = {
        "teacher_model": teacher_name or args.teacher_model,
        "student_model": args.student_model,
        "mode": args.mode,
        "lora_r": args.lora_r if is_peft_mode else None,
        "lora_alpha": args.lora_alpha if is_peft_mode else None,
        "use_rslora": bool(args.use_rslora) if is_peft_mode else False,
        "distill_loss": args.distill_loss,
        "jsd_beta": args.jsd_beta,
        "alpha": args.alpha,
        "temperature": cache_temp,
        "top_k": cache_top_k,
        "global_steps": global_step,
        "total_samples": total_samples,
        "history_tail": history[-20:],
    }
    (out_dir / "v3_kd_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[02d_v3_kd:StageB] Saved clean BF16 V3 KD checkpoint -> {out_dir}")


# ---------------------------------------------------------------------------
# Built-in Self-Contained `--smoke-test` (PyTorch + Pure-Python CPU fallback)
# ---------------------------------------------------------------------------
class _SyntheticQwen3Tokenizer:
    """Minimal deterministic tokenizer for offline parity & smoke tests."""

    def __init__(self, vocab_size: int = 128, shift: int = 0) -> None:
        self._vocab_size = vocab_size
        self._shift = shift
        self.eos_token_id = 1
        self._special = {"<|im_start|>": 2, "<|im_end|>": 3, "<think>": 4, "</think>": 5}

    def __len__(self) -> int:
        return self._vocab_size

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._special.get(tok, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return [6 + ((b + self._shift) % (self._vocab_size - 6)) for b in text.encode("utf-8")]


def _run_smoke_test_torch() -> Dict[str, Any]:
    """Proves Stage A Top-K cache + Stage B chunked JSD & Reverse-KL gradient flow on a tiny Qwen3 model."""
    import torch
    import torch.nn as nn

    torch.manual_seed(2026)
    vocab_size, d_model, top_k = 128, 32, 16

    class TinyQwen3Backbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab_size, d_model)
            self.proj1 = nn.Linear(d_model, d_model)
            self.proj2 = nn.Linear(d_model, d_model)
            self.act = nn.SiLU()

        def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, use_cache: bool = False):
            h = self.emb(input_ids)
            return (h + self.proj2(self.act(self.proj1(h))),)

    class TinyQwen3LM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = TinyQwen3Backbone()
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        def get_output_embeddings(self) -> nn.Module:
            return self.lm_head

        def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, use_cache: bool = False):
            h = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=use_cache)[0]
            return self.lm_head(h)

    teacher = TinyQwen3LM().eval()
    student = TinyQwen3LM()

    # Build 2 synthetic sequences (prompt_len=4, comp_len=10)
    seqs = [
        (torch.randint(6, vocab_size, (1, 14), dtype=torch.long), 4),
        (torch.randint(6, vocab_size, (1, 16), dtype=torch.long), 5),
    ]

    # Stage A: cache top-K teacher logits to a real temporary cache file & reload!
    with tempfile.TemporaryDirectory(prefix="muse_v3_kd_smoke_") as td:
        cache_file = pathlib.Path(td) / "topk_shard00_part0000.pt"
        cached: List[Dict[str, Any]] = []
        for ids_t, p_len in seqs:
            t_idx, t_lp, t_tail = cache_teacher_topk_single_seq_torch(
                teacher, ids_t, prompt_len=p_len, top_k=top_k, temperature=1.0, chunk_tokens=4
            )
            assert t_idx.dtype == torch.int32 and t_lp.dtype == torch.float16 and t_tail.dtype == torch.float16
            assert t_idx.shape == (ids_t.shape[1] - p_len, top_k)
            cached.append(
                {
                    "input_ids": ids_t[0].to(torch.int32),
                    "prompt_len": p_len,
                    "top_idx": t_idx,
                    "top_logp": t_lp,
                    "tail_logp": t_tail,
                }
            )
        torch.save(cached, cache_file)
        reloaded = torch.load(cache_file, map_location="cpu", weights_only=False)

    # Verify JSD == 0 when student == teacher (within FP16 cache rounding tolerance)
    same_student = TinyQwen3LM()
    same_student.load_state_dict(teacher.state_dict())
    r0 = reloaded[0]
    m_zero = chunked_kd_backward_step_torch(
        same_student,
        r0["input_ids"].long().unsqueeze(0),
        r0["prompt_len"],
        r0["top_idx"],
        r0["top_logp"],
        r0["tail_logp"],
        alpha=1.0,
        loss_type="jsd",
        chunk_tokens=3,
        backward=False,
    )
    assert m_zero["kd_div"] < 1e-4, f"Expected near-zero JSD for identical student/teacher, got {m_zero['kd_div']}"

    # Verify chunked decoupled backward matches full-sequence autograd gradients EXACTLY (< 1e-5)!
    student_ref = TinyQwen3LM()
    student_ref.load_state_dict(student.state_dict())

    student.zero_grad(set_to_none=True)
    m_chunked = chunked_kd_backward_step_torch(
        student,
        r0["input_ids"].long().unsqueeze(0),
        r0["prompt_len"],
        r0["top_idx"],
        r0["top_logp"],
        r0["tail_logp"],
        alpha=0.7,
        loss_type="jsd",
        jsd_beta=0.5,
        chunk_tokens=3,
        backward=True,
    )
    # Full-logit reference backward
    student_ref.zero_grad(set_to_none=True)
    ids0 = r0["input_ids"].long().unsqueeze(0)
    full_logits = student_ref(ids0)[0, r0["prompt_len"] - 1 : ids0.shape[1] - 1, :]
    tot_full, _, _ = compute_sparse_topk_kd_chunk_torch(
        full_logits,
        ids0[0, r0["prompt_len"] :],
        r0["top_idx"],
        r0["top_logp"],
        r0["tail_logp"],
        alpha=0.7,
        loss_type="jsd",
        jsd_beta=0.5,
    )
    tot_full.mean().backward()
    max_grad_diff = 0.0
    for (n1, p1), (_, p2) in zip(student.named_parameters(), student_ref.named_parameters()):
        assert p1.grad is not None and p2.grad is not None, f"Missing grad on {n1}"
        diff = float((p1.grad - p2.grad).abs().max().item())
        max_grad_diff = max(max_grad_diff, diff)
    assert max_grad_diff < 1e-5, f"Chunked vs full-logit gradient mismatch: {max_grad_diff}"

    # Stage B training loop: prove loss decreases under BOTH `jsd` and `reverse_kl`!
    loss_curves: Dict[str, List[float]] = {}
    for ltype in ("jsd", "reverse_kl"):
        st = TinyQwen3LM()
        st.load_state_dict(student_ref.state_dict())
        opt = torch.optim.AdamW(st.parameters(), lr=2e-2)
        w0 = st.lm_head.weight.detach().clone()
        curve: List[float] = []
        for _step in range(4):
            opt.zero_grad(set_to_none=True)
            step_l = 0.0
            for rec in reloaded:
                mm = chunked_kd_backward_step_torch(
                    st,
                    rec["input_ids"].long().unsqueeze(0),
                    rec["prompt_len"],
                    rec["top_idx"],
                    rec["top_logp"],
                    rec["tail_logp"],
                    alpha=0.7,
                    loss_type=ltype,
                    jsd_beta=0.5,
                    chunk_tokens=4,
                    loss_scale=float(len(reloaded)),
                    backward=True,
                )
                step_l += mm["loss"] / float(len(reloaded))
            gn = float(torch.nn.utils.clip_grad_norm_(st.parameters(), 1.0))
            assert math.isfinite(gn) and gn > 0.0
            opt.step()
            curve.append(round(step_l, 6))
        w_delta = float((st.lm_head.weight.detach() - w0).abs().max().item())
        assert w_delta > 0.0 and curve[-1] < curve[0], f"{ltype} did not improve: {curve}"
        loss_curves[ltype] = curve

    # Verify `domain == 'identity'` / `ce_only == True` forces pure CE (`eff_alpha == 0.0`, `kd_div == 0.0`, `loss == ce_loss`)!
    st_id = TinyQwen3LM()
    st_id.load_state_dict(student_ref.state_dict())
    st_id.zero_grad(set_to_none=True)
    m_id = chunked_kd_backward_step_torch(
        st_id,
        r0["input_ids"].long().unsqueeze(0),
        r0["prompt_len"],
        teacher_top_idx=None,
        teacher_top_logp=None,
        teacher_tail_logp=None,
        alpha=0.7,
        loss_type="jsd",
        chunk_tokens=3,
        backward=True,
        domain="identity",
        ce_only=True,
    )
    assert m_id["eff_alpha"] == 0.0 and m_id["kd_div"] == 0.0
    assert abs(m_id["loss"] - m_id["ce_loss"]) < 1e-6 and m_id["ce_loss"] > 0.0
    assert st_id.lm_head.weight.grad is not None and float(st_id.lm_head.weight.grad.abs().max().item()) > 0.0

    return {
        "backend": "torch",
        "zero_match_jsd": round(m_zero["kd_div"], 8),
        "max_chunked_vs_full_grad_diff": round(max_grad_diff, 8),
        "identity_ce_only_verified": True,
        "loss_curves": loss_curves,
    }


def _run_smoke_test_pure_python() -> Dict[str, Any]:
    """Proves Stage A Top-K cache + Stage B JSD & Reverse-KL gradient descent in pure Python (no PyTorch)."""
    rng = random.Random(2026)
    V, K = 32, 8
    # Tiny teacher & student bigram logit tables W[prev][next]
    W_teacher = [[rng.uniform(-1.5, 1.5) for _ in range(V)] for _ in range(V)]
    W_student_init = [[rng.uniform(-0.3, 0.3) for _ in range(V)] for _ in range(V)]
    seqs = [
        ([2, 6, 7, 8, 9, 10, 11, 12, 13, 3], 3),
        ([2, 14, 15, 16, 17, 18, 19, 20, 3], 3),
    ]

    # Stage A: serialize Top-K teacher cache to disk & reload
    with tempfile.TemporaryDirectory(prefix="muse_v3_kd_smoke_py_") as td:
        cache_path = pathlib.Path(td) / "topk_shard00_part0000.json"
        cached: List[Dict[str, Any]] = []
        for ids, p_len in seqs:
            top_idx_list, top_lp_list, tail_lp_list = [], [], []
            for pos in range(p_len, len(ids)):
                ti, tlp, ttail = extract_topk_teacher_pure(W_teacher[ids[pos - 1]], top_k=K, temperature=1.0)
                top_idx_list.append(ti)
                top_lp_list.append(tlp)
                tail_lp_list.append(ttail)
            cached.append(
                {
                    "input_ids": ids,
                    "prompt_len": p_len,
                    "top_idx": top_idx_list,
                    "top_logp": top_lp_list,
                    "tail_logp": tail_lp_list,
                }
            )
        cache_path.write_text(json.dumps(cached), encoding="utf-8")
        reloaded = json.loads(cache_path.read_text(encoding="utf-8"))

    # Verify JSD == 0 when student == teacher
    r0 = reloaded[0]
    _, zero_jsd, _ = compute_sparse_topk_kd_loss_pure(
        W_teacher[r0["input_ids"][r0["prompt_len"] - 1]],
        r0["input_ids"][r0["prompt_len"]],
        r0["top_idx"][0],
        r0["top_logp"][0],
        r0["tail_logp"][0],
        alpha=1.0,
        loss_type="jsd",
    )
    assert zero_jsd < 1e-10, f"Expected 0 JSD when student==teacher, got {zero_jsd}"

    # Stage B: numeric-gradient verified SGD proving loss decreases for both JSD & Reverse-KL!
    loss_curves: Dict[str, List[float]] = {}
    eps = 1e-4
    lr = 0.5
    for ltype in ("jsd", "reverse_kl"):
        W = [list(row) for row in W_student_init]
        curve: List[float] = []
        for _step in range(3):
            total_l = 0.0
            n_tok = 0
            grads = [[0.0] * V for _ in range(V)]
            for rec in reloaded:
                ids = rec["input_ids"]
                p_len = rec["prompt_len"]
                for k_i, pos in enumerate(range(p_len, len(ids))):
                    prev_t = ids[pos - 1]
                    tgt_t = ids[pos]
                    ti = rec["top_idx"][k_i]
                    tlp = rec["top_logp"][k_i]
                    ttail = rec["tail_logp"][k_i]
                    l0, kd0, _ = compute_sparse_topk_kd_loss_pure(
                        W[prev_t], tgt_t, ti, tlp, ttail, alpha=0.7, loss_type=ltype, jsd_beta=0.5
                    )
                    assert math.isfinite(l0) and kd0 >= 0.0
                    total_l += l0
                    n_tok += 1
                    # Central finite-difference gradient on active row (exact for small V=32!)
                    for v in range(V):
                        orig = W[prev_t][v]
                        W[prev_t][v] = orig + eps
                        lp, _, _ = compute_sparse_topk_kd_loss_pure(
                            W[prev_t], tgt_t, ti, tlp, ttail, alpha=0.7, loss_type=ltype, jsd_beta=0.5
                        )
                        W[prev_t][v] = orig - eps
                        lm, _, _ = compute_sparse_topk_kd_loss_pure(
                            W[prev_t], tgt_t, ti, tlp, ttail, alpha=0.7, loss_type=ltype, jsd_beta=0.5
                        )
                        W[prev_t][v] = orig
                        grads[prev_t][v] += (lp - lm) / (2.0 * eps)
            mean_l = total_l / float(max(1, n_tok))
            curve.append(round(mean_l, 6))
            for u in range(V):
                for v in range(V):
                    W[u][v] -= lr * (grads[u][v] / float(max(1, n_tok)))
        assert curve[-1] < curve[0], f"{ltype} loss did not decrease: {curve}"
        loss_curves[ltype] = curve

    # Verify pure-CE identity override (`alpha=0.0`, `teacher_top_idx=None`) skips KD completely
    id_alpha = resolve_sample_kd_alpha(0.7, domain="identity")
    assert id_alpha == 0.0 and resolve_sample_kd_alpha(0.7, ce_only=True) == 0.0
    assert resolve_sample_kd_alpha(0.7, domain="math", ce_only=False) == 0.7
    l_ce, kd_ce, ce_val = compute_sparse_topk_kd_loss_pure(
        W_student_init[r0["input_ids"][r0["prompt_len"] - 1]],
        r0["input_ids"][r0["prompt_len"]],
        None,
        None,
        None,
        alpha=id_alpha,
        loss_type="jsd",
    )
    assert kd_ce == 0.0 and abs(l_ce - ce_val) < 1e-12 and ce_val > 0.0

    return {
        "backend": "pure_python_fallback",
        "zero_match_jsd": round(zero_jsd, 12),
        "identity_ce_only_verified": True,
        "loss_curves": loss_curves,
    }


def run_smoke_test() -> Dict[str, Any]:
    """Comprehensive V3 Top-K Sparse Logit KD smoke test (parity + Stage A cache + Stage B JSD/RKL)."""
    # 1. Exact tokenizer parity pass & negative mismatch rejection checks
    tok_a = _SyntheticQwen3Tokenizer(vocab_size=128, shift=0)
    tok_b = _SyntheticQwen3Tokenizer(vocab_size=128, shift=0)
    tok_bad_enc = _SyntheticQwen3Tokenizer(vocab_size=128, shift=1)
    tok_bad_len = _SyntheticQwen3Tokenizer(vocab_size=129, shift=0)

    p_ok = assert_tokenizer_parity(
        tok_a, tok_b, teacher_vocab_size=151936, student_vocab_size=151936, expected_vocab_size=151936
    )
    assert p_ok["parity_ok"] is True

    for label, fn in (
        ("vocab_mismatch", lambda: assert_tokenizer_parity(tok_a, tok_b, teacher_vocab_size=151936, student_vocab_size=152064)),
        ("encoding_mismatch", lambda: assert_tokenizer_parity(tok_a, tok_bad_enc, teacher_vocab_size=151936, student_vocab_size=151936)),
        ("tok_len_mismatch", lambda: assert_tokenizer_parity(tok_a, tok_bad_len, teacher_vocab_size=151936, student_vocab_size=151936)),
    ):
        raised = False
        try:
            fn()
        except ValueError:
            raised = True
        assert raised, f"Tokenizer parity check failed to reject {label}!"

    # Verify bind_peft_tied_lm_head re-ties lm_head.weight to active modules_to_save["default"].weight (including non-dict ModuleDict)!
    class _FakeModuleDict:
        def __init__(self, d: Dict[str, Any]) -> None:
            self._d = d
        def __contains__(self, k: str) -> bool:
            return k in self._d
        def __getitem__(self, k: str) -> Any:
            return self._d[k]

    class _FakeWrap:
        def __init__(self, orig_w: Any, active_w: Any) -> None:
            self.weight = orig_w
            self.modules_to_save = _FakeModuleDict({"default": type("_Mod", (), {"weight": active_w})()})
            self.active_adapter = "default"

    orig_tok, active_tok = object(), object()
    fake_head = type("_Head", (), {"weight": orig_tok})()
    fake_emb = _FakeWrap(orig_tok, active_tok)
    fake_model = type(
        "_Model",
        (),
        {"get_input_embeddings": lambda self: fake_emb, "get_output_embeddings": lambda self: fake_head},
    )()
    assert bind_peft_tied_lm_head(fake_model) is True and fake_head.weight is active_tok

    # 2. Run PyTorch smoke test if torch is installed, else pure-Python analytical fallback
    try:
        import torch  # noqa: F401

        train_rep = _run_smoke_test_torch()
    except ImportError:
        train_rep = _run_smoke_test_pure_python()

    report = {
        "status": "PASS",
        "tokenizer_parity_verified": True,
        "kd_smoke": train_rep,
    }
    print(f"[02d_train_v3_kd_rlvr] SMOKE TEST PASSED: {json.dumps(report)}")
    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stage 2d (V3): Same-Tokenizer Offline Top-K Sparse Logit KD (GKD / JSD / Reverse-KL)."
    )
    ap.add_argument("--smoke-test", action="store_true", help="Run Stage A cache + Stage B JSD/Reverse-KL smoke test")
    ap.add_argument("--stage", default="both", choices=["cache", "train", "both"], help="Run Stage A cache, Stage B train, or both")

    # Models & paths
    ap.add_argument("--teacher-model", default="", help="Same-tokenizer teacher (e.g. Qwen/Qwen3-30B-A3B-Thinking-2507 or Qwen/Qwen3-32B)")
    ap.add_argument("--student-model", default="", help="Student model/checkpoint (e.g. Qwen/Qwen3-4B-Thinking-2507 or Muse V2 BF16)")
    ap.add_argument("--dataset", default="", help="Verified CoT JSONL from 01_generate_cot.py")
    ap.add_argument("--cache-dir", default="", help="Directory for Stage A Top-K sparse teacher logit shards")
    ap.add_argument("--output-dir", default="", help="Output directory for merged BF16 student checkpoint (Stage B)")
    ap.add_argument("--checkpoint-dir", default="", help="Intermediate Stage B adapter/checkpoint dir")
    ap.add_argument("--expected-vocab-size", type=int, default=QWEN3_EXPECTED_VOCAB_SIZE, help="Asserted vocab size (151936 for Qwen3; 0 to skip)")

    # Stage A caching options
    ap.add_argument(
        "--teacher-backend",
        default="auto",
        choices=["auto", "exllamav3", "hf"],
        help="Teacher forward backend (`exllamav3` recommended for Qwen3-30B-A3B-Thinking-2507 EXL3 4.5bpw on 32 GiB GPU)",
    )
    ap.add_argument("--teacher-load-mode", default="auto", choices=["auto", "4bit", "bf16"], help="HF load mode (4bit NF4 fits dense Qwen3-32B on 1x 5090)")
    ap.add_argument("--top-k", type=int, default=64, help="Sparse teacher Top-K logits cached per completion token")
    ap.add_argument("--temperature", type=float, default=1.0, help="Distillation temperature T")
    ap.add_argument("--seq-len", type=int, default=3072, help="Max token length per sample")
    ap.add_argument("--max-samples", type=int, default=0, help="Optional sample cap (0 = all)")
    ap.add_argument("--shard-id", type=int, default=0, help="Stage A shard index for 2x 5090 parallel caching")
    ap.add_argument("--num-shards", type=int, default=1, help="Total Stage A shards")
    ap.add_argument("--cache-part-size", type=int, default=128, help="Samples saved per .pt shard part")
    ap.add_argument("--overwrite-cache", action="store_true", help="Recompute existing cache shard parts")

    # Stage B distillation loss & LoRA/optimizer options (V2 safe defaults locked!)
    ap.add_argument("--distill-loss", default="jsd", choices=["jsd", "reverse_kl", "forward_kl"], help="Top-K sparse divergence")
    ap.add_argument("--jsd-beta", type=float, default=0.5, help="Generalized JSD mixture weight beta in (0, 1)")
    ap.add_argument("--alpha", type=float, default=0.7, help="Weight on KD divergence: alpha * JSD + (1 - alpha) * CE (forced to 0.0 on domain=='identity' / ce_only rows!)")
    ap.add_argument("--identity-oversample", type=int, default=3, help="Epoch oversample multiplier for pure-CE Muse identity rows (default: 3x)")
    ap.add_argument("--extra-ce-jsonl", default="", help="Optional standalone pure-CE JSONL (e.g. Muse identity traces) injected directly into Stage B")
    ap.add_argument("--tie-word-embeddings", action="store_true", help="Tie student embed_tokens == lm_head (init from lm_head, unfreeze via modules_to_save) for 8B Tied EXL3 adaptation")
    ap.add_argument("--logit-chunk-tokens", type=int, default=128, help="FP32 logit chunk size (prevents [B, L, V] OOM)")
    ap.add_argument("--mode", default="lora", choices=["lora", "qlora", "full-bf16"])
    ap.add_argument("--optim", default="auto", choices=["auto", "adamw", "adamw_8bit", "paged_adamw_8bit"])
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.0)
    ap.add_argument("--use-rslora", action="store_true", default=False, help="Opt-in rsLoRA (default OFF per V2 safety lessons)")
    ap.add_argument("--no-rslora", dest="use_rslora", action="store_false")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.0, help="0 = auto (2e-5 lora/qlora, 1e-5 full-bf16)")
    ap.add_argument("--min-lr-ratio", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if args.smoke_test:
        run_smoke_test()
        return
    if args.stage in ("cache", "both"):
        run_stage_a_cache(args)
    if args.stage in ("train", "both"):
        run_stage_b_train(args)


if __name__ == "__main__":
    main()
