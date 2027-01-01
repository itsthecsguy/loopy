#!/usr/bin/env python3
"""Stage 6: Mixed-Rate EXL3 Trellis Quantization Pipeline for 1-2 GB Loopy Students.

Wraps `exllamav3` (`convert.py`) with:
  1. Muse-30B CoT calibration corpus preparation (256-512 held-out verified CoT/math/code
     sequences instead of generic WikiText-2, plus disjoint held-out perplexity eval split).
  2. Ora-calibrated mixed-rate EXL3 trellis allocation (`K1.5..K4`, `mul1` codebook,
     128-point Walsh-Hadamard) targeting strict Loopy size caps:
       - `qwen3-4b-1.1g`       : Qwen3-4B-Thinking-2507 <= 1.10 GiB (Ora mixed K1.5..K4)
       - `qwen3-4b-1.1g-nok15` : Qwen3-4B-Thinking-2507 <= 1.10 GiB (min K2.0 floor)
       - `qwen3-4b-1.85g`      : Qwen3-4B-Thinking-2507 <= 1.95 GiB (near-lossless K3.5/K4)
       - `4b-2.00g-v3`         : Qwen3-4B-Thinking-2507 <= 2.02 GiB (V3 zero-drop: ZERO K1.5,
                                 lm_head=K4, all v/o/down=K4, q/k/gate/up=K3.5/K4, 512x2048 CoT calib)
       - `qwen3-8b-1.95g`      : DeepSeek-R1-0528-Qwen3-8B / Qwen3-8B <= 1.95 GiB
       - `qwen3-9b-1.95g`      : Qwen3.5-9B <= 1.95 GiB (future Phase-2 engine)
     Higher bits go to sensitive outer layers & `v_proj`/`o_proj`/`down_proj`/`lm_head`;
     lower bits go to middle `gate_proj`/`up_proj`/`q_proj`, with automatic budget solver.
  3. Embedding compression matching `crates/loopy-gguf/src/exl3.rs`:
       - `had128-iq2-xxs` (default): unties tied embeddings and stores `embed_tokens` as
         CPU/disk-only `HAD128_IQ2_XXS` (`(H/256)*66` bytes/row + F16 `had128_su`, 0 GPU VRAM!)
         while `lm_head` uses GPU EXL3 (`K2.5..K4`).
       - `exl3-k4`: stores `embed_tokens` as EXL3 `K4` trellis (when budget permits).
  4. Loopy-ready checkpoint normalization + strict verifier + optional PPL & `loopy pack`
     verification emitting `exl3_verification_report.json`.
  5. Self-contained `--smoke-test` verifying budget math across all 4B/8B/9B models,
     recipe generation, synthetic Native EXL3 + `HAD128_IQ2_XXS` safetensors export, and
     strict verification against `crates/loopy-gguf/src/exl3.rs`.
"""

from __future__ import annotations

import argparse
import ctypes
from dataclasses import dataclass, field
import json
import math
import os
import pathlib
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Exact EXL3 / HAD128_IQ2_XXS constants matching `crates/loopy-gguf/src/exl3.rs`
# ---------------------------------------------------------------------------
EXL3_TILE = 16
EXL3_ROWS = 128
EXL3_CHUNK_K = 256
EXL3_HADAMARD_BLOCK = 128
EXL3_MUL1_MULT = 0x83DC_D12D  # 2212286765u32
EXL3_INV_SQRT_128_F32 = struct.unpack("<f", struct.pack("<I", 0x3DB5_04F3))[0]
IQ2_XXS_BLOCK_ELEMS = 256
IQ2_XXS_BLOCK_BYTES = 66  # 2.0625 bpw

VALID_EXL3_K2: Tuple[int, ...] = (3, 4, 5, 6, 7, 8, 9, 10, 11, 12)  # K1.5..K6 (Plan 2/3/4 Core uses K5/K6)
INTEGER_EXL3_K2: Tuple[int, ...] = (4, 6, 8, 10, 12)                 # K2, K3, K4, K5, K6

GIB = 1024 ** 3
MIB = 1024 ** 2

# Default per-profile caps (strictly <= 1.10 GiB for 4B mini, <= 2.02 GiB for V3/V4 4B & 8B, <= 1.96 GiB for V5 Plan 1-4)
PROFILE_DEFAULT_CAPS_GIB: Dict[str, float] = {
    "qwen3-4b-1.1g": 1.10,
    "qwen3-4b-1.1g-nok15": 1.10,
    "qwen3-4b-1.85g": 1.95,
    "4b-2.00g-v3": 2.02,
    "4b-1.89g-v4-tied": 2.02,
    "4b-1.82g-v5-plan1": 1.85,
    "4b-1.95g-v5-plan2": 1.96,
    "4b-1.95g-v5-plan3": 1.96,
    "4b-1.93g-v5-plan4": 1.95,
    "8b-2.00g-v4-tied": 2.02,
    "8b-2.00g-v4-untied": 2.02,
    "qwen3-8b-1.95g": 1.95,
    "qwen3-9b-1.95g": 1.95,
}

TIED_PROFILES = (
    "4b-1.89g-v4-tied",
    "8b-2.00g-v4-tied",
    "4b-1.82g-v5-plan1",
    "4b-1.95g-v5-plan2",
    "4b-1.95g-v5-plan3",
    "4b-1.93g-v5-plan4",
)

# Exact v5 looped sidecar bytes: Q8_0 LoRAs (24 Core layers x 2 passes) + 2.06 MiB FP16 v4 control modules
V5_LOOP_SIDECAR_MIB: Dict[str, Tuple[float, float]] = {
    "4b-1.82g-v5-plan1": (51.00, 2.06),  # r=32 qkv+o+d Q8_0 + 2.06M v4 control = 1.822 GiB total
    "4b-1.95g-v5-plan2": (38.25, 2.06),  # r=24 qkv+o+d Q8_0 + 2.06M v4 control = 1.945 GiB total (LOCKED)
    "4b-1.95g-v5-plan3": (51.00, 2.06),  # r=32 qkv+o+d Q8_0 + 2.06M v4 control = 1.954 GiB total
    "4b-1.93g-v5-plan4": (66.94, 2.06),  # r=24 ALL-7 Q8_0   + 2.06M v4 control = 1.929 GiB total
}


def k2_to_label(k2: int) -> str:
    if k2 not in VALID_EXL3_K2:
        raise ValueError(f"Unsupported EXL3 k2={k2} (expected 3..12)")
    if (k2 & 1) == 0:
        return f"K{k2 // 2}"
    return f"K{k2 / 2.0:.1f}"


def k2_to_rate(k2: int) -> float:
    return k2 * 0.5


def rate_to_k2(rate: float) -> int:
    k2 = int(round(rate * 2.0))
    if k2 not in VALID_EXL3_K2:
        raise ValueError(f"Unsupported EXL3 rate={rate} (expected 1.5..6.0 in 0.5 steps)")
    return k2


def align_up(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


def exl3_matrix_bytes(n_rows: int, n_cols: int, k2: int) -> Tuple[int, int, int]:
    """Returns `(wire_bytes, padded_rows, padded_cols)` matching `Exl3Rate::wire_bytes`."""
    pr = align_up(n_rows, EXL3_ROWS)
    pc = align_up(n_cols, EXL3_CHUNK_K)
    wire = (pr * pc * k2) // 16
    return wire, pr, pc


def exl3_matrix_total_bytes(n_rows: int, n_cols: int, k2: int) -> int:
    """Exact on-disk bytes for one Native EXL3 linear (trellis + F16 suh/svh + I32 mul1)."""
    wire, pr, pc = exl3_matrix_bytes(n_rows, n_cols, k2)
    return wire + (pc * 2) + (pr * 2) + 4


def had128_iq2_xxs_bytes(vocab_size: int, hidden_size: int) -> Tuple[int, int]:
    """Returns `(total_bytes, row_bytes)` for `HAD128_IQ2_XXS` embed_tokens + F16 `had128_su`."""
    if hidden_size <= 0 or (hidden_size % IQ2_XXS_BLOCK_ELEMS) != 0:
        raise ValueError(f"HAD128_IQ2_XXS requires hidden_size % 256 == 0, got {hidden_size}")
    row_bytes = (hidden_size // IQ2_XXS_BLOCK_ELEMS) * IQ2_XXS_BLOCK_BYTES
    total = vocab_size * row_bytes + hidden_size * 2
    return total, row_bytes


# ---------------------------------------------------------------------------
# Reference Model Architectures (from scout report #233 + arbitrary HF config)
# ---------------------------------------------------------------------------
@dataclass
class StudentArchSpec:
    name: str
    model_type: str
    n_layers: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    tie_word_embeddings: bool
    has_qk_norm: bool = True
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    max_position_embeddings: int = 40960

    @classmethod
    def from_hf_config(cls, cfg: Dict[str, Any], name: str = "custom") -> "StudentArchSpec":
        tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        h = int(tc["hidden_size"])
        n_heads = int(tc["num_attention_heads"])
        n_kv = int(tc.get("num_key_value_heads", n_heads))
        hd = int(tc.get("head_dim", h // max(1, n_heads)))
        mtype = str(tc.get("model_type") or cfg.get("model_type") or "qwen3")
        rope = tc.get("rope_theta")
        if rope is None and isinstance(tc.get("rope_parameters"), dict):
            rope = tc["rope_parameters"].get("rope_theta")
        return cls(
            name=name,
            model_type=mtype,
            n_layers=int(tc["num_hidden_layers"]),
            hidden_size=h,
            intermediate_size=int(tc["intermediate_size"]),
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv,
            head_dim=hd,
            vocab_size=int(tc["vocab_size"]),
            tie_word_embeddings=bool(tc.get("tie_word_embeddings", False)),
            has_qk_norm=(mtype in ("qwen3", "qwen3_5", "qwen3_5_text")),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            rope_theta=float(rope if rope is not None else 1_000_000.0),
            max_position_embeddings=int(tc.get("max_position_embeddings", 40960)),
        )


# Verified candidate specs from scout report #233
KNOWN_STUDENT_SPECS: Dict[str, StudentArchSpec] = {
    "Qwen/Qwen3-4B-Thinking-2507": StudentArchSpec(
        name="Qwen3-4B-Thinking-2507",
        model_type="qwen3",
        n_layers=36,
        hidden_size=2560,
        intermediate_size=9728,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        vocab_size=151936,
        tie_word_embeddings=True,
    ),
    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B": StudentArchSpec(
        name="DeepSeek-R1-0528-Qwen3-8B",
        model_type="qwen3",
        n_layers=36,
        hidden_size=4096,
        intermediate_size=12288,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        vocab_size=151936,
        tie_word_embeddings=False,
    ),
    "Qwen/Qwen3-8B": StudentArchSpec(
        name="Qwen3-8B",
        model_type="qwen3",
        n_layers=36,
        hidden_size=4096,
        intermediate_size=12288,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        vocab_size=151936,
        tie_word_embeddings=False,
    ),
    "Qwen/Qwen3-1.7B": StudentArchSpec(
        name="Qwen3-1.7B",
        model_type="qwen3",
        n_layers=28,
        hidden_size=2048,
        intermediate_size=6144,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        vocab_size=151936,
        tie_word_embeddings=True,
    ),
    "Qwen/Qwen3.5-9B": StudentArchSpec(
        name="Qwen3.5-9B",
        model_type="qwen3_5",
        n_layers=32,
        hidden_size=4096,
        intermediate_size=12288,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=256,
        vocab_size=248320,
        tie_word_embeddings=False,
    ),
}


# ---------------------------------------------------------------------------
# Ora-Calibrated Mixed-Rate EXL3 Allocation Planner & Exact Budget Solver
# ---------------------------------------------------------------------------
@dataclass
class TensorAllocation:
    hf_prefix: str
    loopy_name: str
    layer_idx: Optional[int]
    proj_type: str  # q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj, lm_head
    n_rows: int
    n_cols: int
    padded_rows: int
    padded_cols: int
    k2: int
    sensitivity: float
    min_k2: int
    max_k2: int

    @property
    def rate(self) -> float:
        return k2_to_rate(self.k2)

    @property
    def label(self) -> str:
        return k2_to_label(self.k2)

    @property
    def total_bytes(self) -> int:
        return exl3_matrix_total_bytes(self.n_rows, self.n_cols, self.k2)

    @property
    def num_params(self) -> int:
        return self.n_rows * self.n_cols


@dataclass
class QuantPlan:
    profile: str
    spec: StudentArchSpec
    embed_mode: str  # "had128-iq2-xxs" | "exl3-k4"
    size_cap_gib: float
    integer_rates_only: bool
    allocations: List[TensorAllocation]
    embed_bytes: int
    norms_bytes: int
    metadata_overhead_bytes: int
    layer_bytes: int
    lm_head_bytes: int
    total_disk_bytes: int
    gpu_resident_bytes: int
    avg_layer_bpw: float
    rate_histogram: Dict[str, int] = field(default_factory=dict)
    sidecar_bytes: int = 0

    @property
    def total_disk_gib(self) -> float:
        return self.total_disk_bytes / float(GIB)

    @property
    def gpu_resident_gib(self) -> float:
        return self.gpu_resident_bytes / float(GIB)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "profile": self.profile,
            "model_name": self.spec.name,
            "model_type": self.spec.model_type,
            "embed_mode": self.embed_mode,
            "size_cap_gib": self.size_cap_gib,
            "integer_rates_only": self.integer_rates_only,
            "layer_bytes": self.layer_bytes,
            "layer_gib": round(self.layer_bytes / float(GIB), 4),
            "embed_bytes": self.embed_bytes,
            "embed_gib": round(self.embed_bytes / float(GIB), 4),
            "lm_head_bytes": self.lm_head_bytes,
            "lm_head_gib": round(self.lm_head_bytes / float(GIB), 4),
            "norms_bytes": self.norms_bytes,
            "sidecar_bytes": self.sidecar_bytes,
            "sidecar_mib": round(self.sidecar_bytes / float(MIB), 2),
            "total_disk_bytes": self.total_disk_bytes,
            "total_disk_gib": round(self.total_disk_gib, 4),
            "gpu_resident_bytes": self.gpu_resident_bytes,
            "gpu_resident_gib": round(self.gpu_resident_gib, 4),
            "within_cap": self.total_disk_bytes <= int(self.size_cap_gib * GIB),
            "avg_layer_bpw": round(self.avg_layer_bpw, 4),
            "rate_histogram": self.rate_histogram,
            "num_matrices": len(self.allocations),
        }


# Sensitivity ranking calibrated directly from Ora-1.9bpw (scout report #233):
#   v_proj (highest!) > lm_head > o_proj > k_proj > down_proj > q_proj > up_proj > gate_proj
_PROJ_BASE_SENSITIVITY: Dict[str, float] = {
    "v_proj": 10.0,
    "lm_head": 8.8,
    "o_proj": 7.5,
    "k_proj": 6.6,
    "down_proj": 5.8,
    "q_proj": 3.8,
    "up_proj": 3.0,
    "gate_proj": 2.0,
}


def _layer_position_boost(layer_idx: int, n_layers: int) -> float:
    """Outer layers (first 3 and last 3) carry higher quantization sensitivity than mid layers."""
    if layer_idx == 0 or layer_idx == n_layers - 1:
        return 2.2
    if layer_idx in (1, 2, n_layers - 2, n_layers - 3):
        return 1.3
    if layer_idx == 3 or layer_idx == n_layers - 4:
        return 0.6
    # Late-middle layers are slightly more sensitive than early-middle for reasoning
    if layer_idx >= int(n_layers * 0.75):
        return 0.25
    return 0.0


def _snap_k2(k2: int, allowed: Sequence[int]) -> int:
    return min(allowed, key=lambda a: (abs(a - k2), -a))


def resolve_profile_name(spec: StudentArchSpec, requested: str) -> str:
    if requested != "auto":
        return requested
    non_emb_params = spec.n_layers * (
        2 * spec.hidden_size * (spec.num_attention_heads * spec.head_dim)
        + 2 * spec.hidden_size * (spec.num_key_value_heads * spec.head_dim)
        + 3 * spec.hidden_size * spec.intermediate_size
    )
    if non_emb_params <= 4_500_000_000:
        return "qwen3-4b-1.1g"
    if spec.vocab_size >= 200_000:
        return "qwen3-9b-1.95g"
    return "qwen3-8b-1.95g"


def plan_mixed_rate_exl3(
    spec: StudentArchSpec,
    *,
    profile: str = "auto",
    size_cap_gib: Optional[float] = None,
    embed_mode: str = "auto",
    integer_rates_only: bool = False,
    metadata_margin_bytes: int = 4 * MIB,
) -> QuantPlan:
    """Builds an Ora-calibrated mixed-rate EXL3 plan strictly guaranteed to fit `size_cap_gib`."""
    prof = resolve_profile_name(spec, profile)
    if embed_mode == "auto":
        embed_mode = "tied-exl3" if prof in TIED_PROFILES else "had128-iq2-xxs"
    cap_gib = size_cap_gib if (size_cap_gib is not None and size_cap_gib > 0.0) else PROFILE_DEFAULT_CAPS_GIB.get(prof, 1.95)
    cap_bytes = int(cap_gib * GIB)
    allowed_k2 = list(INTEGER_EXL3_K2 if integer_rates_only else VALID_EXL3_K2)

    q_dim = spec.num_attention_heads * spec.head_dim
    kv_dim = spec.num_key_value_heads * spec.head_dim
    h = spec.hidden_size
    ff = spec.intermediate_size

    # Embedding footprint:
    # - `tied-exl3`: `model.embed_tokens` and `lm_head` share ONE EXL3 trellis matrix (0 extra embed bytes!)
    # - `had128-iq2-xxs`: untied CPU/disk-only HAD128_IQ2_XXS embed (0 GPU VRAM) + GPU EXL3 lm_head
    # - `exl3-k4`: untied separate EXL3 K4 embed_tokens + EXL3 lm_head
    if embed_mode == "tied-exl3":
        embed_bytes = 0
        embed_on_gpu = True  # Already counted inside the tied lm_head/embed_tokens EXL3 matrix!
    elif embed_mode == "had128-iq2-xxs":
        embed_bytes, _ = had128_iq2_xxs_bytes(spec.vocab_size, h)
        embed_on_gpu = False
    elif embed_mode == "exl3-k4":
        embed_bytes = exl3_matrix_total_bytes(spec.vocab_size, h, 8)
        embed_on_gpu = True
    else:
        raise ValueError(
            f"Unsupported embed_mode={embed_mode!r} (expected 'auto', 'tied-exl3', 'had128-iq2-xxs', or 'exl3-k4')"
        )

    # Norm tensors (BF16 = 2B per element)
    per_layer_norms = 2 * h + (2 * spec.head_dim if spec.has_qk_norm else 0)
    norms_bytes = (spec.n_layers * per_layer_norms + h) * 2

    # Base profile rate policy (initial target k2 + floor/ceiling per projection)
    is_v3_4b = prof == "4b-2.00g-v3"
    is_v4_4b_tied = prof == "4b-1.89g-v4-tied"
    is_v5_plan = prof in V5_LOOP_SIDECAR_MIB
    is_v4_8b_tied = prof == "8b-2.00g-v4-tied"
    is_v4_8b_untied = prof == "8b-2.00g-v4-untied"
    is_no_k15 = (
        prof
        in (
            "qwen3-4b-1.1g-nok15",
            "qwen3-4b-1.85g",
            "4b-2.00g-v3",
            "4b-1.89g-v4-tied",
            "8b-2.00g-v4-tied",
            "8b-2.00g-v4-untied",
            *V5_LOOP_SIDECAR_MIB.keys(),
        )
    ) or integer_rates_only
    is_high_4b = prof == "qwen3-4b-1.85g"
    if is_v4_4b_tied:
        min_global_k2 = 8  # 253/253 K4 Tied EXL3 (~1.888 GiB)
    elif is_v5_plan:
        min_global_k2 = 6  # v5 Plan 1-4: min K3.0 (never K1.5/K2!)
    elif is_v3_4b:
        min_global_k2 = _snap_k2(7, allowed_k2)
    else:
        min_global_k2 = 4 if is_no_k15 else 3

    sidecar_bytes = 0
    if is_v5_plan and spec.n_layers >= 12:
        lora_mib, ctrl_mib = V5_LOOP_SIDECAR_MIB[prof]
        sidecar_bytes = int(round((lora_mib + ctrl_mib) * MIB))

    if (is_v4_4b_tied or is_v5_plan) and metadata_margin_bytes < 12 * MIB:
        # Real Qwen3 tokenizer.json (10.89 MiB) + configs (0.09 MiB) -> 12 MiB exact reserve
        metadata_margin_bytes = 12 * MIB
    elif (is_v4_8b_tied or is_v4_8b_untied) and metadata_margin_bytes < 16 * MIB:
        metadata_margin_bytes = 16 * MIB
    elif is_v3_4b and metadata_margin_bytes < 20 * MIB:
        metadata_margin_bytes = 20 * MIB

    def initial_k2_and_bounds(proj: str, lidx: Optional[int]) -> Tuple[int, int, int]:
        outer = (lidx is not None) and (lidx <= 2 or lidx >= spec.n_layers - 3)
        edge = (lidx is not None) and (lidx == 0 or lidx == spec.n_layers - 1)
        is_core = (lidx is not None) and (6 <= lidx <= spec.n_layers - 7 if spec.n_layers >= 12 else True)
        if is_v5_plan:
            # Locked Muse 4B V4-Loop-Pro (v5) Plans 1-4 (Tied embed/head = K4 + Q8_0 LoRA + 2.06 MiB v4 control)
            if proj == "lm_head":
                return 8, 8, 8  # Tied embed/head locked at K4 (185.8 MiB)
            if prof == "4b-1.82g-v5-plan1":
                # Zero-kernel fallback (K3.5/K4 only): L0/L35=K4; inner 10L & Core g/u/q=K3.5, v/k/o/d=K4 -> 1.822 GiB
                k = 8 if edge else (_snap_k2(7, allowed_k2) if proj in ("gate_proj", "up_proj", "q_proj") else 8)
                return k, k, k
            if prof == "4b-1.95g-v5-plan2":
                # LOCKED Plan 2 (1.945 GiB): Core v=K6, k/o/d=K5, q=K4, g/u=K3.5; L0/L35=K4; inner 10L g/u/q=K3.5, v/k/o/d=K4
                if is_core:
                    if proj == "v_proj":
                        k = 12
                    elif proj in ("k_proj", "o_proj", "down_proj"):
                        k = 10
                    elif proj == "q_proj":
                        k = 8
                    else:
                        k = _snap_k2(7, allowed_k2)
                else:
                    k = 8 if edge else (_snap_k2(7, allowed_k2) if proj in ("gate_proj", "up_proj", "q_proj") else 8)
                return k, k, k
            if prof == "4b-1.95g-v5-plan3":
                # Plan 3 (1.954 GiB, r=32 LoRA): L0-2/L33-35=K4; inner 6L g/u=K3, q=K3.5; Core v=K6, k/o/d=K5, q=K4, g/u=K3.5
                if is_core:
                    if proj == "v_proj":
                        k = 12
                    elif proj in ("k_proj", "o_proj", "down_proj"):
                        k = 10
                    elif proj == "q_proj":
                        k = 8
                    else:
                        k = _snap_k2(7, allowed_k2)
                else:
                    if outer:
                        k = 8
                    elif proj in ("gate_proj", "up_proj"):
                        k = 6
                    elif proj == "q_proj":
                        k = _snap_k2(7, allowed_k2)
                    else:
                        k = 8
                return k, k, k
            # Plan 4 (1.929 GiB, r=24 ALL-7 LoRA): L0/L35=K4; inner 10L g/u=K3, q=K3.5; Core v=K6, k/o/d=K5, g/u/q=K3.5
            if is_core:
                if proj == "v_proj":
                    k = 12
                elif proj in ("k_proj", "o_proj", "down_proj"):
                    k = 10
                else:
                    k = _snap_k2(7, allowed_k2)
            else:
                if edge:
                    k = 8
                elif proj in ("gate_proj", "up_proj"):
                    k = 6
                elif proj == "q_proj":
                    k = _snap_k2(7, allowed_k2)
                else:
                    k = 8
            return k, k, k
        if is_v4_4b_tied:
            # Muse 4B V4 Tied EXL3: 253/253 K4 (~1.888 GiB <= 2.02 GiB, ZERO K1.5)
            return 8, 8, 8
        if is_v4_8b_tied:
            # Muse 8B V4 Tied EXL3: ZERO K1.5 (min K2.0), tied embed/head = K3 (222.9 MiB),
            # outer v_proj = K4, mid v_proj = K3, outer k/o/down = K2.5..K3, remaining K2.0 (<= 2.02 GiB!)
            if proj == "lm_head":
                return 6, 6, 6  # Tied embed/head locked at integer K3 (222.9 MiB) leaving +168 MiB for sensitive layers!
            if proj == "v_proj":
                return _snap_k2(8 if outer else 6, allowed_k2), 4, 8
            if proj == "k_proj":
                return _snap_k2(6 if outer else 5, allowed_k2), 4, 8
            if proj == "o_proj":
                return _snap_k2(6 if outer else 4, allowed_k2), 4, 8
            if proj == "down_proj":
                return _snap_k2(6 if edge else (5 if outer else 4), allowed_k2), 4, 8
            if proj == "q_proj":
                return _snap_k2(5 if outer else 4, allowed_k2), 4, 8
            return _snap_k2(5 if edge else 4, allowed_k2), 4, 6
        if is_v4_8b_untied:
            # Stock Qwen3-8B Stage 4.0 untied baseline: ZERO K1.5, HAD128_IQ2_XXS (153 MiB) + lm_head K2 (148.7 MiB)
            if proj == "lm_head":
                return 4, 4, 6
            if proj == "v_proj":
                return _snap_k2(6 if outer else 5, allowed_k2), 4, 8
            if proj in ("k_proj", "o_proj"):
                return _snap_k2(5 if outer else 4, allowed_k2), 4, 8
            return 4, 4, 6
        if is_v3_4b:
            # Zero-drop V3 4B <= 2.02 GiB: ZERO K1.5, lm_head=K4, all v/o/down=K4, q/k/gate/up=K3.5/K4
            if proj in ("v_proj", "o_proj", "down_proj", "lm_head"):
                return 8, 8, 8
            if proj in ("k_proj", "q_proj"):
                return _snap_k2(8, allowed_k2), _snap_k2(7, allowed_k2), 8
            return _snap_k2(8 if outer else 7, allowed_k2), _snap_k2(7, allowed_k2), 8
        if is_high_4b:
            if proj in ("v_proj", "o_proj", "down_proj", "lm_head"):
                return _snap_k2(8, allowed_k2), _snap_k2(6, allowed_k2), 8
            return _snap_k2(7, allowed_k2), _snap_k2(6, allowed_k2), 8
        if prof == "qwen3-4b-1.1g-nok15":
            if proj == "v_proj":
                return _snap_k2(6 if outer else 5, allowed_k2), 4, 8
            if proj in ("k_proj", "o_proj"):
                return _snap_k2(5 if outer else 4, allowed_k2), 4, 8
            if proj == "lm_head":
                return _snap_k2(5, allowed_k2), 4, 8
            if proj == "down_proj":
                return _snap_k2(5 if edge else 4, allowed_k2), 4, 8
            return 4, 4, 8
        if prof == "qwen3-4b-1.1g":
            if proj == "v_proj":
                return _snap_k2(8 if outer else 7, allowed_k2), 6, 8
            if proj in ("k_proj", "o_proj"):
                return _snap_k2(6 if outer else 5, allowed_k2), 4, 8
            if proj == "lm_head":
                return _snap_k2(5, allowed_k2), 4, 8
            if proj == "down_proj":
                return _snap_k2(5 if edge else 4, allowed_k2), 4, 8
            if proj == "q_proj":
                return _snap_k2(5 if edge else 4, allowed_k2), min_global_k2, 8
            if proj == "up_proj":
                return _snap_k2(4 if outer else 3, allowed_k2), min_global_k2, 8
            # gate_proj
            return _snap_k2(4 if edge else 3, allowed_k2), min_global_k2, 8
        # 8B / 9B <= 1.95 GiB tier (Ora-calibrated!)
        if proj == "v_proj":
            return _snap_k2(8 if (lidx is not None and lidx >= 4) else 6, allowed_k2), 6, 8
        if proj in ("k_proj", "o_proj"):
            return _snap_k2(5 if outer else 4, allowed_k2), 4, 8
        if proj == "lm_head":
            return _snap_k2(5, allowed_k2), 4, 8
        if proj == "down_proj":
            return _snap_k2(4, allowed_k2), 4, 8
        if proj == "q_proj":
            return _snap_k2(4 if outer else 3, allowed_k2), min_global_k2, 8
        if proj == "up_proj":
            return _snap_k2(4 if outer else 3, allowed_k2), min_global_k2, 8
        # gate_proj
        return _snap_k2(4 if edge else 3, allowed_k2), min_global_k2, 8

    layer_defs: List[Tuple[str, str, str, int, int]] = [
        ("self_attn.q_proj", "attn_q", "q_proj", q_dim, h),
        ("self_attn.k_proj", "attn_k", "k_proj", kv_dim, h),
        ("self_attn.v_proj", "attn_v", "v_proj", kv_dim, h),
        ("self_attn.o_proj", "attn_output", "o_proj", h, q_dim),
        ("mlp.gate_proj", "ffn_gate", "gate_proj", ff, h),
        ("mlp.up_proj", "ffn_up", "up_proj", ff, h),
        ("mlp.down_proj", "ffn_down", "down_proj", h, ff),
    ]

    allocs: List[TensorAllocation] = []
    for lidx in range(spec.n_layers):
        pos_boost = _layer_position_boost(lidx, spec.n_layers)
        for hf_sub, loopy_sub, proj, nr, nc in layer_defs:
            k2, lo_k2, hi_k2 = initial_k2_and_bounds(proj, lidx)
            _, pr, pc = exl3_matrix_bytes(nr, nc, k2)
            allocs.append(
                TensorAllocation(
                    hf_prefix=f"model.layers.{lidx}.{hf_sub}",
                    loopy_name=f"blk.{lidx}.{loopy_sub}.weight",
                    layer_idx=lidx,
                    proj_type=proj,
                    n_rows=nr,
                    n_cols=nc,
                    padded_rows=pr,
                    padded_cols=pc,
                    k2=k2,
                    sensitivity=_PROJ_BASE_SENSITIVITY[proj] + pos_boost,
                    min_k2=max(min_global_k2, lo_k2),
                    max_k2=hi_k2,
                )
            )

    # lm_head (always EXL3 on GPU)
    lm_k2, lm_lo, lm_hi = initial_k2_and_bounds("lm_head", None)
    _, lm_pr, lm_pc = exl3_matrix_bytes(spec.vocab_size, h, lm_k2)
    allocs.append(
        TensorAllocation(
            hf_prefix="lm_head",
            loopy_name="output.weight",
            layer_idx=None,
            proj_type="lm_head",
            n_rows=spec.vocab_size,
            n_cols=h,
            padded_rows=lm_pr,
            padded_cols=lm_pc,
            k2=lm_k2,
            sensitivity=_PROJ_BASE_SENSITIVITY["lm_head"],
            min_k2=max(min_global_k2, lm_lo),
            max_k2=lm_hi,
        )
    )

    fixed_bytes = embed_bytes + norms_bytes + metadata_margin_bytes + sidecar_bytes

    def current_total_bytes() -> int:
        return fixed_bytes + sum(a.total_bytes for a in allocs)

    # Step 1: If over budget, greedily step down least-sensitive tensors (respecting min_k2 first,
    # then relaxing to global min_global_k2 if needed so size_cap_gib is NEVER violated!).
    def step_down_pass(respect_tensor_floor: bool) -> None:
        while current_total_bytes() > cap_bytes:
            candidates = []
            for a in allocs:
                floor = a.min_k2 if respect_tensor_floor else min_global_k2
                lower_opts = [x for x in allowed_k2 if floor <= x < a.k2]
                if lower_opts:
                    nxt = max(lower_opts)
                    saved = a.total_bytes - exl3_matrix_total_bytes(a.n_rows, a.n_cols, nxt)
                    # Minimize sensitivity cost per byte saved
                    candidates.append((a.sensitivity, -saved, a, nxt))
            if not candidates:
                break
            candidates.sort(key=lambda t: (t[0], t[1]))
            _, _, best_a, best_nxt = candidates[0]
            best_a.k2 = best_nxt

    step_down_pass(respect_tensor_floor=True)
    if current_total_bytes() > cap_bytes:
        step_down_pass(respect_tensor_floor=False)

    # Step 2: If comfortably under budget, greedily upgrade by marginal rate-distortion per byte
    # (diminishing returns `2^(-0.5 * (k2 - 3))` ensures tiny high-sensitivity projections like
    # v_proj/k_proj/outer o_proj upgrade before huge lm_head jumps from K3 -> K4!).
    target_fill_bytes = int(cap_bytes * 0.992)
    while current_total_bytes() < target_fill_bytes:
        rem = target_fill_bytes - current_total_bytes()
        candidates = []
        for a in allocs:
            higher_opts = [x for x in allowed_k2 if a.k2 < x <= a.max_k2]
            if not higher_opts:
                continue
            nxt = min(higher_opts)
            cost = exl3_matrix_total_bytes(a.n_rows, a.n_cols, nxt) - a.total_bytes
            if cost <= rem:
                cost_mib = max(0.5, cost / float(MIB))
                diminishing = 2.0 ** (-0.55 * (a.k2 - 3))
                score = (a.sensitivity * diminishing) / (cost_mib ** 0.35)
                candidates.append((score, -cost, a, nxt))
        if not candidates:
            break
        candidates.sort(key=lambda t: (t[0], t[1]), reverse=True)
        _, _, best_a, best_nxt = candidates[0]
        best_a.k2 = best_nxt

    layer_allocs = [a for a in allocs if a.layer_idx is not None]
    lm_alloc = next(a for a in allocs if a.proj_type == "lm_head")
    layer_bytes = sum(a.total_bytes for a in layer_allocs)
    lm_head_bytes = lm_alloc.total_bytes
    total_disk_bytes = fixed_bytes + layer_bytes + lm_head_bytes
    gpu_resident_bytes = layer_bytes + lm_head_bytes + norms_bytes + sidecar_bytes + (embed_bytes if embed_on_gpu else 0)

    total_layer_params = sum(a.num_params for a in layer_allocs)
    weighted_bits = sum(a.num_params * a.rate for a in layer_allocs)
    avg_layer_bpw = weighted_bits / float(max(1, total_layer_params))

    hist: Dict[str, int] = {}
    for a in allocs:
        hist[a.label] = hist.get(a.label, 0) + 1

    return QuantPlan(
        profile=prof,
        spec=spec,
        embed_mode=embed_mode,
        size_cap_gib=cap_gib,
        integer_rates_only=integer_rates_only,
        allocations=allocs,
        embed_bytes=embed_bytes,
        norms_bytes=norms_bytes,
        metadata_overhead_bytes=metadata_margin_bytes,
        layer_bytes=layer_bytes,
        lm_head_bytes=lm_head_bytes,
        total_disk_bytes=total_disk_bytes,
        gpu_resident_bytes=gpu_resident_bytes,
        avg_layer_bpw=avg_layer_bpw,
        rate_histogram=dict(sorted(hist.items())),
        sidecar_bytes=sidecar_bytes,
    )


def render_exllamav3_recipe_yaml(plan: QuantPlan) -> str:
    """Emits an `exllamav3` 1.7.6+ `convert.py -rcp <recipe.yaml>` mixed-rate recipe.

    NOTE: `exllamav3/conversion/allocation.py` raises `ValueError` on any unused key inside
    `tensors:` (including `"lm_head"`), so `lm_head` MUST be emitted as top-level `head_bits:`.
    """
    lm = next(a for a in plan.allocations if a.proj_type == "lm_head")
    head_bits = max(1, min(8, int(round(lm.rate))))
    lines = [
        f"# Auto-generated by 06_quant_exl3_student.py for {plan.spec.name} ({plan.profile})",
        f"# Target disk cap: <= {plan.size_cap_gib:.2f} GiB | Planned total: {plan.total_disk_gib:.4f} GiB",
        f"# Embed mode: {plan.embed_mode} | Codebook: mul1",
        f"target_bpw: {plan.avg_layer_bpw:.4f}",
        f"head_bits: {head_bits}",
        "tensors:",
    ]
    for a in plan.allocations:
        if a.proj_type == "lm_head":
            continue
        val = str(int(a.rate)) if (a.k2 & 1) == 0 else f"{a.rate:.1f}"
        lines.append(f'  "{a.hf_prefix}": {val}')
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Held-Out Balanced CoT Calibration (Math + Python + Rust + Instruction) & Packed .safetensors
# ---------------------------------------------------------------------------
BUILTIN_CALIB_PASSAGES: List[Tuple[str, str]] = [
    (
        "math",
        "<|im_start|>user\nFind the sum of all positive integers n <= 200 divisible by 3 or 5 but not 15.\n"
        "<|im_end|>\n<|im_start|>assistant\n<think>\nMultiples of 3: 3*(66*67/2)=6633. Multiples of 5: "
        "5*(40*41/2)=4100. Multiples of 15 counted twice: 2*15*(13*14/2)=2730. Total=6633+4100-2730=8003.\n"
        "</think>\n\nThe required sum is \\boxed{8003}.<|im_end|>",
    ),
    (
        "rust",
        "<|im_start|>user\nWrite an O(n log n) Rust merge_intervals function with unit tests.\n"
        "<|im_end|>\n<|im_start|>assistant\n<think>\nSort intervals by start coordinate, then sweep linearly "
        "merging whenever next.0 <= cur.1.\n</think>\n\n```rust\npub fn merge_intervals(mut ivs: Vec<(i64, i64)>) -> Vec<(i64, i64)> {\n"
        "    ivs.sort_unstable();\n    let mut out: Vec<(i64, i64)> = Vec::new();\n    for (s, e) in ivs {\n"
        "        if let Some(last) = out.last_mut() { if s <= last.1 { last.1 = last.1.max(e); continue; } }\n"
        "        out.push((s, e));\n    }\n    out\n}\n```<|im_end|>",
    ),
    (
        "instruction",
        "<|im_start|>user\nOutput ONLY 3 bullet points starting with `- `, each under 16 words, explaining Walsh-Hadamard pre-rotation.\n"
        "<|im_end|>\n<|im_start|>assistant\n<think>\nNeed exactly 3 bullets starting with `- `, concise, distinct points.\n</think>\n\n"
        "- Random sign flips and 128-point Hadamard transforms spread outlier energy across all coordinates.\n"
        "- Isotropic Gaussian-like blocks reduce worst-case distortion in low-bit trellis codebooks.\n"
        "- The transform is orthonormal and self-inverse, adding negligible runtime overhead.<|im_end|>",
    ),
    (
        "python",
        "<|im_start|>user\nImplement Dijkstra's shortest path in Python with a min-heap.\n"
        "<|im_end|>\n<|im_start|>assistant\n<think>\nMaintain a dist dict and heapq of (d, u), skipping stale entries.\n"
        "</think>\n\n```python\nimport heapq\ndef dijkstra(adj, src):\n    dist = {src: 0}\n    pq = [(0, src)]\n"
        "    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist.get(u, 10**18): continue\n"
        "        for v, w in adj.get(u, ()):\n            nd = d + w\n            if nd < dist.get(v, 10**18):\n"
        "                dist[v] = nd; heapq.heappush(pq, (nd, v))\n    return dist\n```<|im_end|>",
    ),
]


def _classify_calib_domain(obj: Dict[str, Any], text: str) -> str:
    cat = str(obj.get("task_type") or obj.get("category") or "").strip().lower()
    if cat in ("math", "python", "rust", "instruction", "specialist_mcq", "cold_facts"):
        return cat
    low = text.lower()
    if "```rust" in low or "pub fn " in low:
        return "rust"
    if "```python" in low or "def " in low:
        return "python"
    if "\\boxed{" in text or cat in ("competition_math", "gsm8k"):
        return "math"
    if "\na) " in low and "\nb) " in low and "\nc) " in low:
        return "specialist_mcq"
    return "instruction"


def build_cot_calibration_splits(
    *,
    cot_jsonl: Optional[pathlib.Path],
    out_dir: pathlib.Path,
    cal_rows: int = 512,
    eval_rows: int = 48,
    seed: int = 42,
) -> Tuple[pathlib.Path, pathlib.Path, Dict[str, Any]]:
    """Builds disjoint domain-balanced (4-domain V3 or 6-domain V4 Knowledge+Factual) CoT calibration & eval splits."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cal_path = out_dir / "calib_muse_cot.txt"
    eval_path = out_dir / "eval_heldout_cot.txt"

    by_domain: Dict[str, List[str]] = {
        "math": [],
        "python": [],
        "rust": [],
        "instruction": [],
        "specialist_mcq": [],
        "cold_facts": [],
    }
    if cot_jsonl is not None and cot_jsonl.is_file():
        with cot_jsonl.open("r", encoding="utf-8") as f:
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
                if prompt and asst:
                    formatted = (
                        f"<|im_start|>user\n{prompt}<|im_end|>\n"
                        f"<|im_start|>assistant\n{asst}<|im_end|>"
                    )
                    dom = _classify_calib_domain(obj, formatted)
                    by_domain.setdefault(dom, []).append(formatted)

    rng = random.Random(seed)
    for dom in by_domain:
        rng.shuffle(by_domain[dom])

    # Auto-select 6-domain weights when V4 knowledge/factual traces are present; keep exact 4-domain V3 weights otherwise
    has_v4_doms = bool(by_domain["specialist_mcq"] or by_domain["cold_facts"])
    if has_v4_doms:
        target_weights = [
            ("specialist_mcq", 0.25),
            ("cold_facts", 0.20),
            ("math", 0.18),
            ("python", 0.16),
            ("rust", 0.11),
            ("instruction", 0.10),
        ]
    else:
        target_weights = [("math", 0.35), ("python", 0.30), ("rust", 0.20), ("instruction", 0.15)]
    total_src = sum(len(v) for v in by_domain.values())
    eval_texts: List[str] = []
    cal_texts: List[str] = []
    domain_cal_counts: Dict[str, int] = {d: 0 for d in by_domain}

    if total_src > 0:
        # Reserve disjoint eval split evenly across populated domains first
        eval_per_dom = max(1, eval_rows // max(1, sum(1 for v in by_domain.values() if v)))
        rem_by_domain: Dict[str, List[str]] = {}
        for dom, rows in by_domain.items():
            if not rows:
                rem_by_domain[dom] = []
                continue
            take_ev = min(eval_per_dom, max(1, len(rows) // 6)) if len(rows) >= 2 else 0
            eval_texts.extend(rows[:take_ev])
            rem_by_domain[dom] = rows[take_ev:]
        eval_texts = eval_texts[:eval_rows]

        # Fill calibration split proportionally across domains, then backfill from remaining pool
        used_per_dom: Dict[str, int] = {d: 0 for d in by_domain}
        for dom, w in target_weights:
            quota = int(round(cal_rows * w))
            avail = rem_by_domain.get(dom, [])
            take = min(quota, len(avail))
            cal_texts.extend(avail[:take])
            used_per_dom[dom] = take
            domain_cal_counts[dom] = take

        if len(cal_texts) < cal_rows:
            leftovers: List[Tuple[str, str]] = []
            for dom, avail in rem_by_domain.items():
                for txt in avail[used_per_dom[dom]:]:
                    leftovers.append((dom, txt))
            rng.shuffle(leftovers)
            for dom, txt in leftovers[: max(0, cal_rows - len(cal_texts))]:
                cal_texts.append(txt)
                domain_cal_counts[dom] += 1

    # Backfill with built-in balanced 4-domain passages if source JSONL was absent/tiny
    if len(cal_texts) < cal_rows:
        need = cal_rows - len(cal_texts)
        for i in range(need):
            dom, txt = BUILTIN_CALIB_PASSAGES[i % len(BUILTIN_CALIB_PASSAGES)]
            cal_texts.append(txt)
            domain_cal_counts[dom] += 1
    if not eval_texts:
        eval_texts = [BUILTIN_CALIB_PASSAGES[i % len(BUILTIN_CALIB_PASSAGES)][1] for i in range(max(4, eval_rows))]

    rng.shuffle(cal_texts)
    cal_path.write_text("\n\n".join(cal_texts) + "\n", encoding="utf-8")
    eval_path.write_text("\n\n".join(eval_texts) + "\n", encoding="utf-8")
    return cal_path, eval_path, {
        "source_rows": total_src,
        "cal_samples": len(cal_texts),
        "eval_samples": len(eval_texts),
        "domain_cal_counts": domain_cal_counts,
        "cal_bytes": cal_path.stat().st_size,
        "eval_bytes": eval_path.stat().st_size,
    }


def build_packed_calib_safetensors(
    *,
    cal_text_path: pathlib.Path,
    out_safetensors_path: pathlib.Path,
    tokenizer_dir: Optional[pathlib.Path] = None,
    cal_rows: int = 512,
    cal_cols: int = 2048,
    seed: int = 42,
) -> Dict[str, Any]:
    """Packs CoT calibration text into an `exllamav3 1.7.6` `-cd` `.safetensors` (`input_ids` `[cal_rows, cal_cols]`, I64).

    Uses the model's exact HuggingFace tokenizer when available, and provides a deterministic
    pure-Python byte/token fallback for offline CPU smoke testing.
    """
    raw_text = cal_text_path.read_text(encoding="utf-8")
    passages = [p.strip() for p in raw_text.split("\n\n") if p.strip()]
    if not passages:
        passages = [txt for _, txt in BUILTIN_CALIB_PASSAGES]
    rng = random.Random(seed)
    rng.shuffle(passages)

    needed_tokens = int(cal_rows) * int(cal_cols)
    token_stream: List[int] = []
    tokenizer_mode = "fallback_byte_ids"

    if tokenizer_dir is not None and tokenizer_dir.is_dir():
        try:
            from transformers import AutoTokenizer  # type: ignore

            tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=True)
            eos_id = int(tok.eos_token_id) if tok.eos_token_id is not None else 151645
            tokenizer_mode = f"hf:{tokenizer_dir.name}"
            for p in passages:
                ids = tok.encode(p, add_special_tokens=False)
                if ids:
                    token_stream.extend(int(x) for x in ids)
                    token_stream.append(eos_id)
                if len(token_stream) >= needed_tokens:
                    break
        except Exception as exc:
            print(f"[06_quant_exl3] Warning: HF tokenizer unavailable for packed calib ({exc}); using fallback", file=sys.stderr)

    if not token_stream:
        # Pure-Python deterministic fallback (for offline CPU smoke tests without transformers)
        for p in passages:
            for b in p.encode("utf-8"):
                token_stream.append(int(b) + 1)
            token_stream.append(2)
            if len(token_stream) >= needed_tokens:
                break

    if not token_stream:
        raise RuntimeError("Empty calibration token stream")

    # Tile stream cleanly if corpus had fewer total tokens than cal_rows * cal_cols
    if len(token_stream) < needed_tokens:
        base_len = len(token_stream)
        reps = (needed_tokens + base_len - 1) // base_len
        token_stream = (token_stream * reps)[:needed_tokens]
    else:
        token_stream = token_stream[:needed_tokens]

    raw_i64 = struct.pack(f"<{needed_tokens}q", *token_stream)
    out_bytes = write_safetensors_pure(
        out_safetensors_path,
        [("input_ids", "I64", [int(cal_rows), int(cal_cols)], raw_i64)],
        metadata={"format": "pt", "cal_rows": str(cal_rows), "cal_cols": str(cal_cols)},
    )
    return {
        "path": str(out_safetensors_path),
        "shape": [int(cal_rows), int(cal_cols)],
        "dtype": "I64",
        "total_tokens": needed_tokens,
        "tokenizer_mode": tokenizer_mode,
        "bytes": out_bytes,
    }


# ---------------------------------------------------------------------------
# Pure-Python Orthonormal FWHT-128 & Safetensors I/O (Zero External Deps)
# ---------------------------------------------------------------------------
def fwht128_block_pure(x: Sequence[float]) -> List[float]:
    """Exact 128-point Sylvester Walsh-Hadamard transform matching `exl3.rs::fwht128_block_inplace`."""
    if len(x) != EXL3_HADAMARD_BLOCK:
        raise ValueError(f"Expected 128 elements, got {len(x)}")
    buf = [float(v) for v in x]
    h = 1
    while h < EXL3_HADAMARD_BLOCK:
        step = h * 2
        i = 0
        while i < EXL3_HADAMARD_BLOCK:
            for j in range(h):
                a = buf[i + j]
                b = buf[i + j + h]
                buf[i + j] = a + b
                buf[i + j + h] = a - b
            i += step
        h = step
    inv = EXL3_INV_SQRT_128_F32
    return [v * inv for v in buf]


def write_safetensors_pure(
    path: pathlib.Path,
    tensors: Sequence[Tuple[str, str, Sequence[int], bytes]],
    metadata: Optional[Dict[str, str]] = None,
) -> int:
    """Writes a valid HuggingFace safetensors file in pure Python (no numpy/torch required)."""
    header: Dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    payload_parts: List[bytes] = []
    offset = 0
    for name, dtype, shape, raw in tensors:
        lo = offset
        hi = lo + len(raw)
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [lo, hi],
        }
        payload_parts.append(raw)
        offset = hi
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad header to 8-byte alignment for mmap friendliness
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for part in payload_parts:
            f.write(part)
    return path.stat().st_size


def read_safetensors_headers(ckpt_dir: pathlib.Path) -> Tuple[Dict[str, Dict[str, Any]], int, Dict[str, pathlib.Path]]:
    """Reads tensor descriptors across single or sharded safetensors in `ckpt_dir` (zero-copy header read)."""
    index_path = ckpt_dir / "model.safetensors.index.json"
    shard_files: List[pathlib.Path] = []
    if index_path.is_file():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        seen: List[str] = []
        for sf in idx.get("weight_map", {}).values():
            if sf not in seen:
                seen.append(sf)
        shard_files = [ckpt_dir / sf for sf in seen]
    elif (ckpt_dir / "model.safetensors").is_file():
        shard_files = [ckpt_dir / "model.safetensors"]
    else:
        shard_files = sorted(ckpt_dir.glob("*.safetensors"))

    if not shard_files:
        raise FileNotFoundError(f"No .safetensors files found in {ckpt_dir}")

    tensors: Dict[str, Dict[str, Any]] = {}
    tensor_to_file: Dict[str, pathlib.Path] = {}
    total_file_bytes = 0

    for sf in shard_files:
        if not sf.is_file():
            raise FileNotFoundError(f"Missing safetensors shard referenced by index: {sf}")
        total_file_bytes += sf.stat().st_size
        with sf.open("rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
            data_base = 8 + hlen
        for name, info in hdr.items():
            if name == "__metadata__":
                continue
            lo, hi = info["data_offsets"]
            tensors[name] = {
                "dtype": info["dtype"],
                "shape": list(info["shape"]),
                "byte_len": hi - lo,
                "file_offset": data_base + lo,
            }
            tensor_to_file[name] = sf

    return tensors, total_file_bytes, tensor_to_file


def _read_tensor_bytes_from_file(path: pathlib.Path, info: Dict[str, Any]) -> bytes:
    with path.open("rb") as f:
        f.seek(info["file_offset"])
        return f.read(info["byte_len"])


def strip_tensors_from_safetensors_dir(
    ckpt_dir: pathlib.Path,
    drop_names: Sequence[str],
    *,
    register_shard: Optional[Tuple[str, Sequence[str]]] = None,
) -> Dict[str, Any]:
    """Removes dead tensors (e.g. unquantized BF16 `embed_tokens.weight`) from source shards on disk.

    Streams surviving tensors to temporary shard files and atomically replaces each modified
    shard (or unlinks shards that become empty), then refreshes `model.safetensors.index.json`
    including `metadata.total_size`. Pure Python (zero torch/safetensors dependency).
    """
    drop_set = set(drop_names)
    skip_shard = register_shard[0] if register_shard is not None else ""
    shard_files = sorted(p for p in ckpt_dir.glob("*.safetensors") if p.name != skip_shard)

    bytes_reclaimed = 0
    rewritten_shards: List[str] = []
    removed_shards: List[str] = []
    new_weight_map: Dict[str, str] = {}
    total_tensor_bytes = 0

    for sf in shard_files:
        with sf.open("rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
            data_base = 8 + hlen

        meta = hdr.get("__metadata__")
        entries = [(k, v) for k, v in hdr.items() if k != "__metadata__"]
        has_drop = any(k in drop_set for k, _ in entries)
        kept = [(k, v) for k, v in entries if k not in drop_set]

        if not has_drop:
            for k, v in kept:
                new_weight_map[k] = sf.name
                total_tensor_bytes += int(v["data_offsets"][1] - v["data_offsets"][0])
            continue

        old_size = sf.stat().st_size
        if not kept:
            sf.unlink()
            bytes_reclaimed += old_size
            removed_shards.append(sf.name)
            continue

        # Stream surviving tensors to temp file and atomically replace shard
        new_hdr: Dict[str, Any] = {}
        if isinstance(meta, dict):
            new_hdr["__metadata__"] = meta
        out_off = 0
        copy_plan: List[Tuple[int, int]] = []
        for k, v in kept:
            lo, hi = int(v["data_offsets"][0]), int(v["data_offsets"][1])
            blen = hi - lo
            new_hdr[k] = {
                "dtype": v["dtype"],
                "shape": list(v["shape"]),
                "data_offsets": [out_off, out_off + blen],
            }
            copy_plan.append((data_base + lo, blen))
            new_weight_map[k] = sf.name
            out_off += blen
            total_tensor_bytes += blen

        hdr_bytes = json.dumps(new_hdr, separators=(",", ":")).encode("utf-8")
        pad = (-len(hdr_bytes)) % 8
        if pad:
            hdr_bytes += b" " * pad

        tmp_sf = sf.with_suffix(".safetensors.tmp")
        with sf.open("rb") as src_f, tmp_sf.open("wb") as dst_f:
            dst_f.write(struct.pack("<Q", len(hdr_bytes)))
            dst_f.write(hdr_bytes)
            for src_off, blen in copy_plan:
                src_f.seek(src_off)
                rem = blen
                while rem > 0:
                    chunk = src_f.read(min(8 * MIB, rem))
                    if not chunk:
                        raise EOFError(f"Unexpected EOF while stripping {sf}")
                    dst_f.write(chunk)
                    rem -= len(chunk)

        os.replace(tmp_sf, sf)
        new_size = sf.stat().st_size
        bytes_reclaimed += max(0, old_size - new_size)
        rewritten_shards.append(sf.name)

    # Register replacement shard (e.g. embed_had128_iq2_xxs.safetensors) and update index
    if register_shard is not None:
        reg_name, _reg_keys = register_shard
        reg_path = ckpt_dir / reg_name
        if reg_path.is_file():
            with reg_path.open("rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen).decode("utf-8"))
            for k, v in hdr.items():
                if k == "__metadata__":
                    continue
                new_weight_map[k] = reg_name
                total_tensor_bytes += int(v["data_offsets"][1] - v["data_offsets"][0])

    index_path = ckpt_dir / "model.safetensors.index.json"
    active_shards = set(new_weight_map.values())
    if index_path.is_file() or len(active_shards) > 1:
        idx_obj: Dict[str, Any] = {}
        if index_path.is_file():
            try:
                idx_obj = json.loads(index_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                idx_obj = {}
        meta_obj = idx_obj.get("metadata") if isinstance(idx_obj.get("metadata"), dict) else {}
        meta_obj["total_size"] = total_tensor_bytes
        idx_obj["metadata"] = meta_obj
        idx_obj["weight_map"] = dict(sorted(new_weight_map.items()))
        index_path.write_text(json.dumps(idx_obj, indent=2) + "\n", encoding="utf-8")

    return {
        "bytes_reclaimed": bytes_reclaimed,
        "rewritten_shards": rewritten_shards,
        "removed_shards": removed_shards,
        "total_tensor_bytes": total_tensor_bytes,
    }


def promote_lm_head_to_tied_exl3(
    ckpt_dir: pathlib.Path,
) -> Dict[str, Any]:
    """Promotes `lm_head.{trellis,suh,svh,mul1}` -> `model.embed_tokens.*` for Native Tied EXL3!

    Pure-Python streaming safetensors rewrite (zero torch/safetensors dependency, atomic per-shard):
      1. Drops any dead unquantized/HAD128 `embed_tokens.weight` / `embed_tokens.had128_su` tensors
         (and deletes stale `embed_had128_iq2_xxs.safetensors` if present).
      2. Renames `lm_head.{trellis,suh,svh,mul1}` -> `{lm_prefix}embed_tokens.{trellis,suh,svh,mul1}`
         leaving ZERO `lm_head.*` tensors in the checkpoint!
      3. Refreshes `model.safetensors.index.json` cleanly (or removes stale index when single-shard).
    """
    stale_had_shard = ckpt_dir / "embed_had128_iq2_xxs.safetensors"
    stale_had_bytes = 0
    if stale_had_shard.is_file():
        stale_had_bytes = stale_had_shard.stat().st_size
        stale_had_shard.unlink()

    shard_files = sorted(ckpt_dir.glob("*.safetensors"))
    if not shard_files:
        raise FileNotFoundError(f"No .safetensors shards found in {ckpt_dir}")

    # Detect tensor prefix (`model.language_model.` vs `model.`)
    lm_prefix = "model."
    for sf in shard_files:
        with sf.open("rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
        if any(k.startswith("model.language_model.") for k in hdr if k != "__metadata__"):
            lm_prefix = "model.language_model."
            break

    drop_names = {
        "model.embed_tokens.weight",
        "model.embed_tokens.had128_su",
        "model.language_model.embed_tokens.weight",
        "model.language_model.embed_tokens.had128_su",
    }
    rename_map = {
        "lm_head.trellis": f"{lm_prefix}embed_tokens.trellis",
        "lm_head.suh": f"{lm_prefix}embed_tokens.suh",
        "lm_head.svh": f"{lm_prefix}embed_tokens.svh",
        "lm_head.mul1": f"{lm_prefix}embed_tokens.mul1",
    }

    bytes_reclaimed = stale_had_bytes
    promoted_keys: List[str] = []
    rewritten_shards: List[str] = []
    removed_shards: List[str] = []
    new_weight_map: Dict[str, str] = {}
    total_tensor_bytes = 0

    for sf in shard_files:
        with sf.open("rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
            data_base = 8 + hlen

        meta = hdr.get("__metadata__")
        entries = [(k, v) for k, v in hdr.items() if k != "__metadata__"]
        needs_rewrite = any(k in drop_names or k in rename_map or k.startswith("lm_head.") for k, _ in entries)

        if not needs_rewrite:
            for k, v in entries:
                new_weight_map[k] = sf.name
                total_tensor_bytes += int(v["data_offsets"][1] - v["data_offsets"][0])
            continue

        old_size = sf.stat().st_size
        kept: List[Tuple[str, Dict[str, Any]]] = []
        for k, v in entries:
            if k in drop_names:
                continue
            if k in rename_map:
                new_k = rename_map[k]
                promoted_keys.append(new_k)
                kept.append((new_k, v))
            elif k.startswith("lm_head."):
                # Drop any other stale lm_head.* tensor
                continue
            else:
                kept.append((k, v))

        if not kept:
            sf.unlink()
            bytes_reclaimed += old_size
            removed_shards.append(sf.name)
            continue

        new_hdr: Dict[str, Any] = {}
        if isinstance(meta, dict):
            new_hdr["__metadata__"] = meta
        out_off = 0
        copy_plan: List[Tuple[int, int]] = []
        for new_k, v in kept:
            lo, hi = int(v["data_offsets"][0]), int(v["data_offsets"][1])
            blen = hi - lo
            new_hdr[new_k] = {
                "dtype": v["dtype"],
                "shape": list(v["shape"]),
                "data_offsets": [out_off, out_off + blen],
            }
            copy_plan.append((data_base + lo, blen))
            new_weight_map[new_k] = sf.name
            out_off += blen
            total_tensor_bytes += blen

        hdr_bytes = json.dumps(new_hdr, separators=(",", ":")).encode("utf-8")
        pad = (-len(hdr_bytes)) % 8
        if pad:
            hdr_bytes += b" " * pad

        tmp_sf = sf.with_suffix(".safetensors.tmp")
        with sf.open("rb") as src_f, tmp_sf.open("wb") as dst_f:
            dst_f.write(struct.pack("<Q", len(hdr_bytes)))
            dst_f.write(hdr_bytes)
            for src_off, blen in copy_plan:
                src_f.seek(src_off)
                rem = blen
                while rem > 0:
                    chunk = src_f.read(min(8 * MIB, rem))
                    if not chunk:
                        raise EOFError(f"Unexpected EOF while promoting {sf}")
                    dst_f.write(chunk)
                    rem -= len(chunk)

        os.replace(tmp_sf, sf)
        new_size = sf.stat().st_size
        bytes_reclaimed += max(0, old_size - new_size)
        rewritten_shards.append(sf.name)

    if f"{lm_prefix}embed_tokens.trellis" not in new_weight_map:
        raise RuntimeError(
            f"promote_lm_head_to_tied_exl3: neither lm_head.trellis nor {lm_prefix}embed_tokens.trellis found in {ckpt_dir}"
        )

    # Refresh model.safetensors.index.json cleanly
    index_path = ckpt_dir / "model.safetensors.index.json"
    active_shards = sorted(set(new_weight_map.values()))
    if len(active_shards) == 1 and active_shards[0] == "model.safetensors":
        if index_path.is_file():
            idx_obj = {"metadata": {"total_size": total_tensor_bytes}, "weight_map": dict(sorted(new_weight_map.items()))}
            index_path.write_text(json.dumps(idx_obj, indent=2) + "\n", encoding="utf-8")
    elif index_path.is_file() or len(active_shards) > 1:
        idx_obj = {"metadata": {"total_size": total_tensor_bytes}, "weight_map": dict(sorted(new_weight_map.items()))}
        index_path.write_text(json.dumps(idx_obj, indent=2) + "\n", encoding="utf-8")

    return {
        "status": "promoted_tied_exl3",
        "lm_prefix": lm_prefix,
        "promoted_keys": sorted(promoted_keys),
        "bytes_reclaimed": bytes_reclaimed,
        "rewritten_shards": rewritten_shards,
        "removed_shards": removed_shards,
        "total_tensor_bytes": total_tensor_bytes,
    }


# ---------------------------------------------------------------------------
# Strict Loopy Exl3Checkpoint Verifier (matches `crates/loopy-gguf/src/exl3.rs`)
# ---------------------------------------------------------------------------
def verify_loopy_exl3_checkpoint(
    ckpt_dir: pathlib.Path,
    *,
    size_cap_gib: Optional[float] = None,
    require_qwen3_qk_norms: bool = False,
    require_tied_exl3: bool = False,
    forbid_k15: bool = False,
) -> Dict[str, Any]:
    """Validates an EXL3 checkpoint directory (Untied OR Native Tied EXL3) strictly against `crates/loopy-gguf/src/exl3.rs`."""
    errors: List[str] = []
    warnings: List[str] = []

    cfg_path = ckpt_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {ckpt_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    spec = StudentArchSpec.from_hf_config(cfg, name=ckpt_dir.name)

    qcfg_in_cfg = cfg.get("quantization_config")
    qcfg_file = ckpt_dir / "quantization_config.json"
    qcfg_sibling = json.loads(qcfg_file.read_text(encoding="utf-8")) if qcfg_file.is_file() else None
    qcfg = qcfg_in_cfg if isinstance(qcfg_in_cfg, dict) else qcfg_sibling

    tensors, total_sf_bytes, t2f = read_safetensors_headers(ckpt_dir)

    # Identify format (NativeExl3 vs OraHumming)
    qmethod = (qcfg or {}).get("quant_method") if isinstance(qcfg, dict) else None
    if qmethod == "exl3" or any(k.endswith(".trellis") for k in tensors):
        fmt = "native_exl3"
    elif qmethod == "ora" or any(k.endswith(".qtip_su") for k in tensors):
        fmt = "ora_humming"
    else:
        fmt = "unknown"
        errors.append("Cannot determine EXL3 checkpoint format (no quant_method=='exl3'/'ora' or .trellis/.qtip_su tensors)")

    lm_prefix = "model.language_model." if any(k.startswith("model.language_model.") for k in tensors) else "model."
    emb_trellis_key = f"{lm_prefix}embed_tokens.trellis"
    is_tied_exl3 = (
        require_tied_exl3
        or (bool(spec.tie_word_embeddings) and emb_trellis_key in tensors and "lm_head.trellis" not in tensors)
        or (isinstance(qcfg, dict) and qcfg.get("embed_mode") == "tied-exl3")
    )

    if is_tied_exl3:
        if not spec.tie_word_embeddings:
            errors.append("Tied EXL3 requires `tie_word_embeddings: true` in config.json")
        # Strictly forbid stale gguf_embeddings in config.json and quantization_config.json!
        if isinstance(qcfg_in_cfg, dict) and "gguf_embeddings" in qcfg_in_cfg:
            errors.append("Stale `gguf_embeddings` found in config.json['quantization_config'] on Tied EXL3 checkpoint")
        if isinstance(qcfg_sibling, dict) and "gguf_embeddings" in qcfg_sibling:
            errors.append("Stale `gguf_embeddings` found in quantization_config.json on Tied EXL3 checkpoint")
        # Strictly forbid stale lm_head.* or dead embed_tokens.weight / had128_su tensors!
        stale_lm = sorted(k for k in tensors if k.startswith("lm_head."))
        if stale_lm:
            errors.append(f"Stale lm_head.* tensors present on Tied EXL3 checkpoint: {stale_lm}")
        for dead_k in (f"{lm_prefix}embed_tokens.weight", f"{lm_prefix}embed_tokens.had128_su"):
            if dead_k in tensors:
                errors.append(f"Stale untied embedding tensor {dead_k} present on Tied EXL3 checkpoint")

    # Check every expected EXL3 projection (+ tied model.embed_tokens OR untied lm_head)
    proj_suffixes = [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    ]
    head_prefix = f"{lm_prefix}embed_tokens" if is_tied_exl3 else "lm_head"
    prefixes = [f"{lm_prefix}layers.{l}.{s}" for l in range(spec.n_layers) for s in proj_suffixes] + [head_prefix]

    rate_hist: Dict[str, int] = {}
    matrix_count = 0
    total_matrix_bytes = 0
    weighted_bits = 0.0
    layer_params = 0
    tied_embed_rate: Optional[str] = None

    for pref in prefixes:
        if fmt == "native_exl3":
            w_key, su_key, sv_key, m1_key = f"{pref}.trellis", f"{pref}.suh", f"{pref}.svh", f"{pref}.mul1"
            if w_key not in tensors:
                errors.append(f"Missing EXL3 tensor {w_key}")
                continue
            wi = tensors[w_key]
            if wi["dtype"] != "I16" or len(wi["shape"]) != 3:
                errors.append(f"{w_key}: expected 3D I16, got {wi['dtype']} {wi['shape']}")
                continue
            k16, n16, w16 = wi["shape"]
            n_cols, n_rows = k16 * EXL3_TILE, n16 * EXL3_TILE
            if (n_rows % EXL3_ROWS) != 0 or (n_cols % EXL3_CHUNK_K) != 0:
                errors.append(f"{w_key}: invalid EXL3 alignment n_rows={n_rows} (mod 128), n_cols={n_cols} (mod 256)")
            if (w16 % 8) != 0 or (w16 // 8) not in VALID_EXL3_K2:
                errors.append(f"{w_key}: invalid trellis dim2={w16} (expected 8*k2 with k2 in 3..12)")
                continue
            k2 = w16 // 8
            if su_key not in tensors or tensors[su_key]["dtype"] != "F16" or tensors[su_key]["shape"] != [n_cols]:
                errors.append(f"{su_key}: missing or invalid F16 [{n_cols}]")
            if sv_key not in tensors or tensors[sv_key]["dtype"] != "F16" or tensors[sv_key]["shape"] != [n_rows]:
                errors.append(f"{sv_key}: missing or invalid F16 [{n_rows}]")
            if m1_key not in tensors:
                errors.append(f"{m1_key}: missing required mul1 codebook marker")
            else:
                m_bytes = _read_tensor_bytes_from_file(t2f[m1_key], tensors[m1_key])
                if len(m_bytes) != 4 or struct.unpack("<I", m_bytes)[0] != EXL3_MUL1_MULT:
                    errors.append(f"{m1_key}: invalid mul1 magic bytes (expected {EXL3_MUL1_MULT:#010x})")
            lbl = k2_to_label(k2)
            rate_hist[lbl] = rate_hist.get(lbl, 0) + 1
            matrix_count += 1
            total_matrix_bytes += wi["byte_len"] + tensors.get(su_key, {}).get("byte_len", 0) + tensors.get(sv_key, {}).get("byte_len", 0)
            if pref == head_prefix:
                if is_tied_exl3:
                    tied_embed_rate = lbl
            else:
                p_n = n_rows * n_cols
                layer_params += p_n
                weighted_bits += p_n * k2_to_rate(k2)
        elif fmt == "ora_humming":
            w_key, su_key, sv_key = f"{pref}.weight", f"{pref}.qtip_su", f"{pref}.qtip_sv"
            if w_key not in tensors:
                errors.append(f"Missing Ora EXL3 tensor {w_key}")
                continue
            wi = tensors[w_key]
            if wi["dtype"] != "I32" or len(wi["shape"]) != 2:
                errors.append(f"{w_key}: expected 2D I32, got {wi['dtype']} {wi['shape']}")
                continue
            if su_key not in tensors or sv_key not in tensors:
                errors.append(f"{pref}: missing qtip_su or qtip_sv")
                continue
            n_cols = tensors[su_key]["shape"][0]
            n_rows = tensors[sv_key]["shape"][0]
            if (n_rows % EXL3_ROWS) != 0 or (n_cols % EXL3_CHUNK_K) != 0:
                errors.append(f"{w_key}: invalid EXL3 alignment n_rows={n_rows}, n_cols={n_cols}")
            k2 = (wi["shape"][1] * 4) // max(1, n_rows)
            if k2 not in VALID_EXL3_K2:
                errors.append(f"{w_key}: invalid k2={k2}")
                continue
            lbl = k2_to_label(k2)
            rate_hist[lbl] = rate_hist.get(lbl, 0) + 1
            matrix_count += 1
            total_matrix_bytes += wi["byte_len"] + tensors[su_key]["byte_len"] + tensors[sv_key]["byte_len"]
            if pref != head_prefix:
                p_n = n_rows * n_cols
                layer_params += p_n
                weighted_bits += p_n * k2_to_rate(k2)

    if forbid_k15 and "K1.5" in rate_hist:
        errors.append(f"Forbidden K1.5 matrices found: {rate_hist['K1.5']}")

    # Check embeddings (Tied EXL3, HAD128_IQ2_XXS, untied EXL3, or dense)
    emb_w_key = f"{lm_prefix}embed_tokens.weight"
    emb_su_key = f"{lm_prefix}embed_tokens.had128_su"
    embed_kind = "missing"
    if is_tied_exl3 and emb_trellis_key in tensors:
        embed_kind = "tied_exl3"
    elif emb_w_key in tensors and emb_su_key in tensors and tensors[emb_w_key]["dtype"] == "U8":
        embed_kind = "had128_iq2_xxs"
        exp_rb = (spec.hidden_size // IQ2_XXS_BLOCK_ELEMS) * IQ2_XXS_BLOCK_BYTES
        if tensors[emb_w_key]["shape"] != [spec.vocab_size, exp_rb]:
            errors.append(
                f"{emb_w_key}: expected HAD128_IQ2_XXS shape [{spec.vocab_size}, {exp_rb}], got {tensors[emb_w_key]['shape']}"
            )
        if tensors[emb_su_key]["dtype"] != "F16" or tensors[emb_su_key]["shape"] != [spec.hidden_size]:
            errors.append(f"{emb_su_key}: expected F16 [{spec.hidden_size}], got {tensors[emb_su_key]}")
    elif emb_trellis_key in tensors:
        embed_kind = "exl3_trellis"
    elif emb_w_key in tensors:
        embed_kind = f"dense_{tensors[emb_w_key]['dtype']}"
        warnings.append(f"embed_tokens is unquantized {embed_kind} (use tied-exl3 or HAD128_IQ2_XXS to save ~450-900 MiB!)")
    else:
        errors.append(f"Missing embed_tokens tensor ({emb_w_key} or {emb_trellis_key})")

    # Check norms (input_layernorm, post_attention_layernorm, output norm, optional Qwen3 q_norm/k_norm)
    for lidx in range(spec.n_layers):
        for nsub in ("input_layernorm.weight", "post_attention_layernorm.weight"):
            nk = f"{lm_prefix}layers.{lidx}.{nsub}"
            if nk not in tensors:
                errors.append(f"Missing norm tensor {nk}")
        if require_qwen3_qk_norms or spec.model_type == "qwen3":
            for qk in ("self_attn.q_norm.weight", "self_attn.k_norm.weight"):
                nk = f"{lm_prefix}layers.{lidx}.{qk}"
                if nk not in tensors:
                    errors.append(f"Missing Qwen3 QK-norm tensor {nk}")
    if f"{lm_prefix}norm.weight" not in tensors:
        errors.append(f"Missing final norm tensor {lm_prefix}norm.weight")

    # Total directory size check
    total_dir_bytes = sum(p.stat().st_size for p in ckpt_dir.iterdir() if p.is_file())
    total_dir_gib = total_dir_bytes / float(GIB)
    if size_cap_gib is not None and total_dir_bytes > int(size_cap_gib * GIB):
        errors.append(f"Checkpoint size {total_dir_gib:.4f} GiB exceeds cap {size_cap_gib:.4f} GiB")

    report = {
        "valid": len(errors) == 0,
        "checkpoint_dir": str(ckpt_dir),
        "format": fmt,
        "model_type": spec.model_type,
        "n_layers": spec.n_layers,
        "hidden_size": spec.hidden_size,
        "vocab_size": spec.vocab_size,
        "tie_word_embeddings": bool(spec.tie_word_embeddings),
        "embed_kind": embed_kind,
        "tied_embed_rate": tied_embed_rate,
        "matrix_count": matrix_count,
        "avg_layer_bpw": round(weighted_bits / float(max(1, layer_params)), 4),
        "rate_histogram": dict(sorted(rate_hist.items())),
        "safetensors_bytes": total_sf_bytes,
        "total_dir_bytes": total_dir_bytes,
        "total_dir_gib": round(total_dir_gib, 4),
        "size_cap_gib": size_cap_gib,
        "errors": errors,
        "warnings": warnings,
    }
    return report


# ---------------------------------------------------------------------------
# Embedding Compression Helper (HAD128_IQ2_XXS) & ExLlamaV3 Conversion Runner
# ---------------------------------------------------------------------------
def _find_exllamav3_convert(explicit_path: str = "") -> Optional[pathlib.Path]:
    if explicit_path:
        p = pathlib.Path(explicit_path)
        return p if p.is_file() else None
    candidates = [
        pathlib.Path.home() / "exllamav3" / "convert.py",
        pathlib.Path.home() / "src" / "exllamav3" / "convert.py",
        pathlib.Path("/opt/exllamav3/convert.py"),
    ]
    for c in candidates:
        if c.is_file():
            return c
    try:
        import exllamav3  # type: ignore

        pkg_root = pathlib.Path(exllamav3.__file__).resolve().parent.parent
        cand = pkg_root / "convert.py"
        if cand.is_file():
            return cand
    except Exception:
        pass
    return None


def _compute_heldout_ppl_hf(model_dir: pathlib.Path, eval_text_path: pathlib.Path, max_tokens: int = 2048) -> Optional[float]:
    """Optional BF16/HF baseline perplexity reference on held-out Muse-30B CoT text."""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        return None
    if not eval_text_path.is_file():
        return None
    text = eval_text_path.read_text(encoding="utf-8")[:32000]
    if not text.strip():
        return None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    enc = tok(text, return_tensors="pt", truncation=True, max_length=max_tokens)
    input_ids = enc["input_ids"].to(device)
    if input_ids.shape[1] < 8:
        return None
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to(device)
    model.eval()
    with torch.inference_mode():
        out = model(input_ids=input_ids, labels=input_ids)
        ppl = float(math.exp(min(20.0, float(out.loss.detach().cpu()))))
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return round(ppl, 4)


def _find_libggml_base(explicit_path: str = "") -> Optional[pathlib.Path]:
    """Locates `libggml-base.so` (or `.dylib` / `libggml.so` / `libllama.so`) for `ggml_quantize_chunk`."""
    cand_paths: List[pathlib.Path] = []
    for raw in (explicit_path, os.environ.get("LIBGGML_BASE_PATH", "")):
        if raw:
            p = pathlib.Path(raw)
            if p.is_file():
                return p
            if p.is_dir():
                cand_paths.append(p)

    # Search llama.cpp build dirs, llama-quantize sibling dirs, venv/system libs
    lq = shutil.which("llama-quantize")
    if lq:
        lq_dir = pathlib.Path(lq).resolve().parent
        cand_paths.extend([lq_dir, lq_dir.parent / "lib", lq_dir.parent / "ggml" / "src"])

    home = pathlib.Path.home()
    cand_paths.extend([
        home / "llama.cpp" / "build" / "bin",
        home / "llama.cpp" / "build" / "ggml" / "src",
        home / "llama.cpp" / "build" / "src",
        pathlib.Path(sys.prefix) / "lib",
        pathlib.Path("/usr/local/lib"),
        pathlib.Path("/usr/lib"),
        pathlib.Path("/usr/lib/x86_64-linux-gnu"),
    ])

    try:
        import llama_cpp  # type: ignore

        lc_dir = pathlib.Path(llama_cpp.__file__).resolve().parent
        cand_paths.extend([lc_dir, lc_dir / "lib"])
    except Exception:
        pass

    lib_names = (
        "libggml-base.so",
        "libggml-base.so.0",
        "libggml-base.dylib",
        "libggml.so",
        "libggml.dylib",
        "libllama.so",
        "libllama.dylib",
    )
    for d in cand_paths:
        if not d.is_dir():
            continue
        for name in lib_names:
            p = d / name
            if p.is_file():
                return p
    return None


def _quantize_iq2_xxs_via_libggml(
    pre_rot_np: Any,
    vocab: int,
    hidden: int,
    *,
    libggml_path: str = "",
) -> Tuple[Optional[Any], Optional[str]]:
    """Quantizes float32 `[vocab, hidden]` to GGML IQ2_XXS (type=16) via `libggml-base.so` `ggml_quantize_chunk`.

    Calls `ggml_quantize_init(16)` if exported, passes an all-ones float32 `imat` of length
    `hidden`, and returns `(uint8_ndarray[vocab, row_bytes], lib_path_str)`.
    """
    import numpy as np  # type: ignore

    lib_p = _find_libggml_base(libggml_path)
    if lib_p is None:
        return None, None

    try:
        lib = ctypes.CDLL(str(lib_p))
        fn_chunk = getattr(lib, "ggml_quantize_chunk", None)
        if fn_chunk is None:
            return None, None

        fn_init = getattr(lib, "ggml_quantize_init", None)
        if fn_init is not None:
            fn_init.argtypes = [ctypes.c_int]
            fn_init.restype = None
            fn_init(16)  # GGML_TYPE_IQ2_XXS = 16

        fn_chunk.argtypes = [
            ctypes.c_int,     # enum ggml_type type (16 = IQ2_XXS)
            ctypes.c_void_p,  # const float * src
            ctypes.c_void_p,  # void * dst
            ctypes.c_int64,   # int64_t start
            ctypes.c_int64,   # int64_t nrows
            ctypes.c_int64,   # int64_t n_per_row
            ctypes.c_void_p,  # const float * imat (ones)
        ]
        fn_chunk.restype = ctypes.c_size_t

        src = np.ascontiguousarray(pre_rot_np, dtype=np.float32)
        row_bytes = (hidden // IQ2_XXS_BLOCK_ELEMS) * IQ2_XXS_BLOCK_BYTES
        dst = np.empty((vocab, row_bytes), dtype=np.uint8)
        imat = np.ones((hidden,), dtype=np.float32)

        written = int(
            fn_chunk(
                16,
                src.ctypes.data,
                dst.ctypes.data,
                0,
                int(vocab),
                int(hidden),
                imat.ctypes.data,
            )
        )
        expected = vocab * row_bytes
        if written != expected:
            raise RuntimeError(f"ggml_quantize_chunk(16) returned {written} bytes, expected {expected}")
        return dst, str(lib_p)
    except Exception as exc:
        print(f"[06_quant_exl3] Warning: libggml IQ2_XXS quantization via {lib_p} failed: {exc}", file=sys.stderr)
        return None, None


def _compress_embed_tokens_had128_iq2_xxs(
    model_dir: pathlib.Path,
    out_dir: pathlib.Path,
    spec: StudentArchSpec,
    *,
    loopy_bin: Optional[pathlib.Path] = None,
    libggml_path: str = "",
    seed: int = 42,
) -> Optional[Dict[str, Any]]:
    """Prepares `HAD128_IQ2_XXS` embedding metadata & converts dense `embed_tokens` when torch/gguf or libggml are available.

    Applies exact `H_128(row * su)` pre-rotation using deterministic Rademacher signs `su ∈ {-1, +1}`
    and quantizes to GGML `IQ2_XXS` (`66 B / 256` weights) via `gguf.quants.quantize` OR
    `libggml-base.so` `ggml_quantize_chunk(16, ..., imat=ones)`, saving `model.embed_tokens.weight`
    (U8) and `model.embed_tokens.had128_su` (F16) into `out_dir` so `Exl3Checkpoint::open` decodes
    them with zero GPU VRAM!
    """
    try:
        import numpy as np  # type: ignore
        import torch  # type: ignore
        from safetensors.torch import load_file, save_file  # type: ignore
    except ImportError:
        return None

    # Locate embed_tokens.weight in source BF16 checkpoint
    src_shards = sorted(model_dir.glob("*.safetensors"))
    emb_w = None
    for sf in src_shards:
        sd = load_file(str(sf))
        for k in ("model.embed_tokens.weight", "model.language_model.embed_tokens.weight"):
            if k in sd:
                emb_w = sd[k].float()
                break
        if emb_w is not None:
            break
    if emb_w is None:
        return None

    vocab, hidden = int(emb_w.shape[0]), int(emb_w.shape[1])
    if (hidden % IQ2_XXS_BLOCK_ELEMS) != 0:
        raise ValueError(f"embed_tokens hidden_size={hidden} must be divisible by 256 for HAD128_IQ2_XXS")

    # Deterministic Rademacher sign vector su ∈ {-1, +1}
    g = torch.Generator()
    g.manual_seed(seed)
    su = torch.where(torch.randint(0, 2, (hidden,), generator=g) == 0, 1.0, -1.0).to(torch.float32)

    # Vectorized 128-point Sylvester Walsh-Hadamard transform: pre = H_128(W * su)
    x = (emb_w * su.unsqueeze(0)).reshape(vocab, hidden // EXL3_HADAMARD_BLOCK, EXL3_HADAMARD_BLOCK)
    h = 1
    while h < EXL3_HADAMARD_BLOCK:
        x = x.reshape(vocab, hidden // EXL3_HADAMARD_BLOCK, EXL3_HADAMARD_BLOCK // (2 * h), 2, h)
        a = x[..., 0, :]
        b = x[..., 1, :]
        x = torch.stack([a + b, a - b], dim=-2).reshape(vocab, hidden // EXL3_HADAMARD_BLOCK, EXL3_HADAMARD_BLOCK)
        h *= 2
    pre_rot = (x * EXL3_INV_SQRT_128_F32).reshape(vocab, hidden).contiguous()

    # Quantize to GGML IQ2_XXS (type=16): try Python `gguf`, then `libggml-base.so` `ggml_quantize_chunk(16, ..., imat=ones)`
    row_bytes = (hidden // IQ2_XXS_BLOCK_ELEMS) * IQ2_XXS_BLOCK_BYTES
    iq2_u8: Optional[Any] = None
    quant_backend = "none"
    try:
        import gguf  # type: ignore

        if hasattr(gguf, "quants") and hasattr(gguf.quants, "quantize"):
            q_np = gguf.quants.quantize(pre_rot.numpy(), gguf.GGMLQuantizationType.IQ2_XXS)
            iq2_u8 = torch.from_numpy(np.ascontiguousarray(q_np.view(np.uint8).reshape(vocab, row_bytes)))
            quant_backend = "python_gguf"
    except Exception:
        iq2_u8 = None

    if iq2_u8 is None:
        q_lib, used_lib = _quantize_iq2_xxs_via_libggml(
            pre_rot.numpy(), vocab, hidden, libggml_path=libggml_path
        )
        if q_lib is not None:
            iq2_u8 = torch.from_numpy(q_lib)
            quant_backend = f"libggml:{used_lib}"

    if iq2_u8 is None:
        return {
            "status": "deferred_no_iq2_quantizer",
            "note": (
                "Install `gguf>=0.14` with IQ2_XXS support or provide `libggml-base.so` "
                "via `--libggml-path` / `LIBGGML_BASE_PATH` to emit HAD128_IQ2_XXS bytes"
            ),
            "expected_bytes": vocab * row_bytes + hidden * 2,
        }

    # Save rotated embedding shard, strip dead unquantized BF16 embed_tokens from source shards
    # (reclaiming ~780 MiB on 4B / ~1.25 GiB on 8B!), and refresh model.safetensors.index.json.
    emb_shard = out_dir / "embed_had128_iq2_xxs.safetensors"
    save_file(
        {
            "model.embed_tokens.weight": iq2_u8,
            "model.embed_tokens.had128_su": su.to(torch.float16),
        },
        str(emb_shard),
    )
    strip_info = strip_tensors_from_safetensors_dir(
        out_dir,
        drop_names=(
            "model.embed_tokens.weight",
            "model.language_model.embed_tokens.weight",
        ),
        register_shard=(
            emb_shard.name,
            ("model.embed_tokens.weight", "model.embed_tokens.had128_su"),
        ),
    )
    return {
        "status": "compressed",
        "quant_backend": quant_backend,
        "shard": emb_shard.name,
        "vocab_size": vocab,
        "hidden_size": hidden,
        "row_bytes": row_bytes,
        "total_bytes": vocab * row_bytes + hidden * 2,
        **strip_info,
    }


def normalize_loopy_exl3_metadata(
    out_dir: pathlib.Path,
    src_model_dir: pathlib.Path,
    plan: QuantPlan,
) -> None:
    """Ensures `config.json`, `quantization_config.json`, and tokenizer files match Loopy `Exl3Checkpoint`."""
    # Copy tokenizer & generation metadata files from source BF16 checkpoint
    for fname in (
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
        "added_tokens.json",
        "generation_config.json",
    ):
        src = src_model_dir / fname
        dst = out_dir / fname
        if src.is_file() and not dst.is_file():
            shutil.copy2(src, dst)

    cfg_path = out_dir / "config.json"
    if not cfg_path.is_file() and (src_model_dir / "config.json").is_file():
        shutil.copy2(src_model_dir / "config.json", cfg_path)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    lm_alloc = next(a for a in plan.allocations if a.proj_type == "lm_head")
    qcfg: Dict[str, Any] = {
        "quant_method": "exl3",
        "codebook": "mul1",
        "hadamard_block": EXL3_HADAMARD_BLOCK,
        "profile": plan.profile,
        "embed_mode": plan.embed_mode,
        "avg_layer_bpw": round(plan.avg_layer_bpw, 4),
    }

    if plan.embed_mode == "tied-exl3":
        # Native Tied EXL3: tie_word_embeddings: true, ZERO stale gguf_embeddings!
        cfg["tie_word_embeddings"] = True
        qcfg["tied_embed_trellis"] = {
            "logical_vocab_size": plan.spec.vocab_size,
            "padded_vocab_size": lm_alloc.padded_rows,
            "padding_rows": lm_alloc.padded_rows - plan.spec.vocab_size,
            "hidden_size": plan.spec.hidden_size,
            "rate": lm_alloc.rate,
            "codebook": "mul1",
        }
    else:
        if plan.embed_mode == "had128-iq2-xxs":
            cfg["tie_word_embeddings"] = False
        qcfg["lm_head_trellis"] = {
            "logical_vocab_size": plan.spec.vocab_size,
            "padded_vocab_size": lm_alloc.padded_rows,
            "padding_rows": lm_alloc.padded_rows - plan.spec.vocab_size,
            "hidden_size": plan.spec.hidden_size,
            "rate": lm_alloc.rate,
            "codebook": "mul1",
        }
        if plan.embed_mode == "had128-iq2-xxs":
            _, row_bytes = had128_iq2_xxs_bytes(plan.spec.vocab_size, plan.spec.hidden_size)
            qcfg["gguf_embeddings"] = {
                "model.embed_tokens": {
                    "ggml_type": 16,
                    "ggml_type_name": "HAD128_IQ2_XXS",
                    "had128": True,
                    "su_tensor": "model.embed_tokens.had128_su",
                    "vocab_size": plan.spec.vocab_size,
                    "hidden_size": plan.spec.hidden_size,
                    "row_bytes": row_bytes,
                }
            }

    cfg["quantization_config"] = qcfg
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    (out_dir / "quantization_config.json").write_text(json.dumps(qcfg, indent=2) + "\n", encoding="utf-8")


def run_quant_pipeline(args: argparse.Namespace) -> None:
    model_dir = pathlib.Path(args.model_dir)
    out_dir = pathlib.Path(args.output_dir)
    work_dir = pathlib.Path(args.work_dir) if args.work_dir else (out_dir.parent / f"{out_dir.name}_exl3_work")
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in --model-dir {model_dir}")
    spec = StudentArchSpec.from_hf_config(json.loads(cfg_path.read_text(encoding="utf-8")), name=model_dir.name)

    plan = plan_mixed_rate_exl3(
        spec,
        profile=args.profile,
        size_cap_gib=args.size_cap_gib if args.size_cap_gib > 0.0 else None,
        embed_mode=args.embed_mode,
        integer_rates_only=bool(args.integer_rates_only),
    )
    print(f"[06_quant_exl3] Plan: {json.dumps(plan.to_dict(), indent=2)}")
    if plan.embed_mode == "tied-exl3" and not spec.tie_word_embeddings:
        print(
            "[06_quant_exl3] WARNING: --embed-mode tied-exl3 requested on a checkpoint with "
            "`tie_word_embeddings: false`! Ensure weights were tie-adapted during training (e.g. GKD) "
            "or use `--profile 8b-2.00g-v4-untied` for untouched stock untied checkpoints.",
            file=sys.stderr,
        )
    if plan.total_disk_bytes > int(plan.size_cap_gib * GIB):
        raise RuntimeError(
            f"Planned size {plan.total_disk_gib:.4f} GiB exceeds cap {plan.size_cap_gib:.4f} GiB even at minimum rate!"
        )

    # 1. Write ExLlamaV3 recipe YAML + plan JSON + balanced CoT calibration splits + packed .safetensors
    recipe_path = work_dir / "exl3_recipe.yaml"
    recipe_path.write_text(render_exllamav3_recipe_yaml(plan), encoding="utf-8")
    (work_dir / "exl3_plan.json").write_text(json.dumps(plan.to_dict(), indent=2) + "\n", encoding="utf-8")

    # Auto-upgrade calibration to 512 x 2048 for V3/V4/V5 profiles unless caller explicitly set --cal-rows
    high_cal_profiles = (
        "4b-2.00g-v3",
        "4b-1.89g-v4-tied",
        "8b-2.00g-v4-tied",
        "8b-2.00g-v4-untied",
        *V5_LOOP_SIDECAR_MIB.keys(),
    )
    cal_rows = args.cal_rows if args.cal_rows > 0 else (512 if plan.profile in high_cal_profiles else 256)
    cal_cols = args.cal_cols if args.cal_cols > 0 else 2048

    cal_path, eval_path, cal_meta = build_cot_calibration_splits(
        cot_jsonl=pathlib.Path(args.cot_jsonl) if args.cot_jsonl else None,
        out_dir=work_dir / "calibration",
        cal_rows=cal_rows,
        eval_rows=args.eval_rows,
        seed=args.seed,
    )
    cal_sf_path = work_dir / "calibration" / "calib_input_ids.safetensors"
    cal_sf_meta = build_packed_calib_safetensors(
        cal_text_path=cal_path,
        out_safetensors_path=cal_sf_path,
        tokenizer_dir=model_dir,
        cal_rows=cal_rows,
        cal_cols=cal_cols,
        seed=args.seed,
    )
    cal_meta["packed_safetensors"] = cal_sf_meta
    print(f"[06_quant_exl3] Calibration ready: {cal_meta}")

    if args.plan_only:
        print(f"[06_quant_exl3] --plan-only complete: recipe={recipe_path}, calib={cal_sf_path}")
        return

    # 2. Invoke ExLlamaV3 convert.py (exllamav3 1.7.6+: head_bits in recipe + packed .safetensors -cd)
    convert_py = _find_exllamav3_convert(args.exllamav3_convert or "")
    if convert_py is None:
        raise RuntimeError(
            "Could not locate `exllamav3/convert.py`. Install ExLlamaV3 in `~/muse_distill_venv` "
            "or pass `--exllamav3-convert /path/to/exllamav3/convert.py`."
        )

    lm_alloc = next(a for a in plan.allocations if a.proj_type == "lm_head")
    head_bits = max(1, min(8, int(round(lm_alloc.rate))))
    cmd = [
        sys.executable,
        str(convert_py),
        "-i", str(model_dir),
        "-o", str(out_dir),
        "-w", str(work_dir / "exl3_state"),
        "-b", f"{plan.avg_layer_bpw:.4f}",
        "-hb", str(head_bits),
        "-cb", "mul1",
        "-cr", str(cal_rows),
        "-cc", str(cal_cols),
        "-rcp", str(recipe_path),
    ]
    cal_flag = args.cal_dataset_flag if args.cal_dataset_flag is not None else "-cd"
    if cal_flag:
        cal_arg = cal_sf_path if cal_flag == "-cd" else cal_path
        cmd.extend([cal_flag, str(cal_arg)])
    if args.resume:
        cmd.append("-r")

    print(f"[06_quant_exl3] Running ExLlamaV3 conversion: {' '.join(cmd)}")
    t0 = time.monotonic()
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"exllamav3 convert.py exited with code {proc.returncode}")
    conv_sec = round(time.monotonic() - t0, 2)

    # 3. Handle embedding finalization (`tied-exl3` promotion OR `had128-iq2-xxs` compression) & Loopy metadata
    emb_info = None
    if plan.embed_mode == "tied-exl3":
        emb_info = promote_lm_head_to_tied_exl3(out_dir)
    elif plan.embed_mode == "had128-iq2-xxs":
        emb_info = _compress_embed_tokens_had128_iq2_xxs(
            model_dir, out_dir, spec, libggml_path=args.libggml_path, seed=args.seed
        )
    normalize_loopy_exl3_metadata(out_dir, model_dir, plan)

    # 4. Verify Loopy EXL3 checkpoint + optional held-out PPL + optional loopy pack check
    forbid_k15 = plan.profile in (
        "4b-2.00g-v3",
        "4b-1.89g-v4-tied",
        "8b-2.00g-v4-tied",
        "8b-2.00g-v4-untied",
        *V5_LOOP_SIDECAR_MIB.keys(),
    )
    ver_report = verify_loopy_exl3_checkpoint(
        out_dir,
        size_cap_gib=plan.size_cap_gib,
        require_tied_exl3=(plan.embed_mode == "tied-exl3"),
        forbid_k15=forbid_k15,
    )
    ver_report["conversion_seconds"] = conv_sec
    ver_report["calibration"] = cal_meta
    ver_report["embed_compression"] = emb_info

    if not args.skip_ppl:
        ver_report["source_bf16_eval_ppl"] = _compute_heldout_ppl_hf(model_dir, eval_path)

    if args.loopy_bin and pathlib.Path(args.loopy_bin).is_file():
        lpack_out = out_dir / f"{out_dir.name}.lpack"
        p_pack = subprocess.run(
            [args.loopy_bin, "pack", str(out_dir), "-o", str(lpack_out), "--force", "--json"],
            capture_output=True,
            text=True,
        )
        ver_report["loopy_pack_rc"] = p_pack.returncode
        if p_pack.returncode == 0 and lpack_out.is_file():
            ver_report["lpack_bytes"] = lpack_out.stat().st_size
            ver_report["lpack_gib"] = round(lpack_out.stat().st_size / float(GIB), 4)
        else:
            ver_report["loopy_pack_stderr"] = (p_pack.stderr or "")[-600:]

    report_path = out_dir / "exl3_verification_report.json"
    report_path.write_text(json.dumps(ver_report, indent=2) + "\n", encoding="utf-8")
    print(f"[06_quant_exl3] Verification report -> {report_path}")
    print(json.dumps(ver_report, indent=2))
    if not ver_report["valid"]:
        raise RuntimeError(f"EXL3 verification FAILED: {ver_report['errors']}")


# ---------------------------------------------------------------------------
# Built-in Self-Contained `--smoke-test` (CPU, Zero Heavy Deps Required)
# ---------------------------------------------------------------------------
def build_synthetic_qwen3_exl3_checkpoint(
    out_dir: pathlib.Path,
    *,
    n_layers: int = 2,
    hidden_size: int = 256,
    intermediate_size: int = 512,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 64,
    vocab_size: int = 256,
    seed: int = 1337,
) -> Tuple[QuantPlan, Dict[str, Any]]:
    """Emits a complete, bit-valid tiny Qwen3 Native EXL3 + HAD128_IQ2_XXS checkpoint for testing."""
    rng = random.Random(seed)
    spec = StudentArchSpec(
        name="Qwen3-Synthetic-EXL3-Smoke",
        model_type="qwen3",
        n_layers=n_layers,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
        tie_word_embeddings=True,
    )
    plan = plan_mixed_rate_exl3(spec, profile="qwen3-4b-1.1g", size_cap_gib=0.05, embed_mode="had128-iq2-xxs")

    def rand_f16_bytes(n: int) -> bytes:
        # Pack small non-zero FP16 values using standard IEEE 754 float16 encoding (0x3C00 = 1.0, 0xBC00 = -1.0)
        return b"".join(struct.pack("<H", 0x3C00 if rng.random() > 0.5 else 0xBC00) for _ in range(n))

    def ones_bf16_bytes(n: int) -> bytes:
        # BF16 1.0 = 0x3F80
        return struct.pack("<H", 0x3F80) * n

    mul1_bytes = struct.pack("<I", EXL3_MUL1_MULT)
    tensors: List[Tuple[str, str, Sequence[int], bytes]] = []

    # 1. HAD128_IQ2_XXS embeddings
    _, row_bytes = had128_iq2_xxs_bytes(vocab_size, hidden_size)
    emb_bytes = bytes(rng.getrandbits(8) for _ in range(vocab_size * row_bytes))
    tensors.append(("model.embed_tokens.weight", "U8", [vocab_size, row_bytes], emb_bytes))
    tensors.append(("model.embed_tokens.had128_su", "F16", [hidden_size], rand_f16_bytes(hidden_size)))

    # 2. Qwen3 norms (input, post_attention, q_norm, k_norm, final norm)
    for lidx in range(n_layers):
        tensors.append((f"model.layers.{lidx}.input_layernorm.weight", "BF16", [hidden_size], ones_bf16_bytes(hidden_size)))
        tensors.append((f"model.layers.{lidx}.post_attention_layernorm.weight", "BF16", [hidden_size], ones_bf16_bytes(hidden_size)))
        tensors.append((f"model.layers.{lidx}.self_attn.q_norm.weight", "BF16", [head_dim], ones_bf16_bytes(head_dim)))
        tensors.append((f"model.layers.{lidx}.self_attn.k_norm.weight", "BF16", [head_dim], ones_bf16_bytes(head_dim)))
    tensors.append(("model.norm.weight", "BF16", [hidden_size], ones_bf16_bytes(hidden_size)))

    # 3. EXL3 trellis matrices (exercising all mixed rates)
    for a in plan.allocations:
        wire_len, pr, pc = exl3_matrix_bytes(a.n_rows, a.n_cols, a.k2)
        k16, n16, w16 = pc // EXL3_TILE, pr // EXL3_TILE, 8 * a.k2
        assert wire_len == k16 * n16 * w16 * 2
        trellis_raw = bytes(rng.getrandbits(8) for _ in range(wire_len))
        tensors.append((f"{a.hf_prefix}.trellis", "I16", [k16, n16, w16], trellis_raw))
        tensors.append((f"{a.hf_prefix}.suh", "F16", [pc], rand_f16_bytes(pc)))
        tensors.append((f"{a.hf_prefix}.svh", "F16", [pr], rand_f16_bytes(pr)))
        tensors.append((f"{a.hf_prefix}.mul1", "I32", [], mul1_bytes))

    out_dir.mkdir(parents=True, exist_ok=True)
    write_safetensors_pure(out_dir / "model.safetensors", tensors, metadata={"format": "pt"})

    # Write config.json & quantization_config.json matching Loopy Exl3Checkpoint
    src_cfg = {
        "model_type": "qwen3",
        "num_hidden_layers": n_layers,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "vocab_size": vocab_size,
        "tie_word_embeddings": True,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
    }
    (out_dir / "config.json").write_text(json.dumps(src_cfg, indent=2) + "\n", encoding="utf-8")
    normalize_loopy_exl3_metadata(out_dir, out_dir, plan)
    report = verify_loopy_exl3_checkpoint(out_dir, size_cap_gib=plan.size_cap_gib, require_qwen3_qk_norms=True)
    return plan, report


def build_synthetic_qwen3_tied_exl3_checkpoint(
    out_dir: pathlib.Path,
    *,
    profile: str = "4b-1.89g-v4-tied",
    n_layers: int = 2,
    hidden_size: int = 256,
    intermediate_size: int = 512,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 64,
    vocab_size: int = 256,
    seed: int = 2027,
) -> Tuple[QuantPlan, Dict[str, Any], Dict[str, Any]]:
    """Simulates full `exllamav3 convert.py` output (dead BF16 embed + EXL3 lm_head) -> native Tied EXL3 promotion & verification."""
    rng = random.Random(seed)
    spec = StudentArchSpec(
        name="Qwen3-Synthetic-Tied-EXL3-Smoke",
        model_type="qwen3",
        n_layers=n_layers,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
        tie_word_embeddings=True,
    )
    plan = plan_mixed_rate_exl3(spec, profile=profile, size_cap_gib=0.05, embed_mode="tied-exl3", metadata_margin_bytes=0)

    def rand_f16_bytes(n: int) -> bytes:
        return b"".join(struct.pack("<H", 0x3C00 if rng.random() > 0.5 else 0xBC00) for _ in range(n))

    def ones_bf16_bytes(n: int) -> bytes:
        return struct.pack("<H", 0x3F80) * n

    mul1_bytes = struct.pack("<I", EXL3_MUL1_MULT)
    tensors: List[Tuple[str, str, Sequence[int], bytes]] = []

    # Simulate stock exllamav3 convert.py output: dead BF16 embed_tokens.weight + EXL3 lm_head.*
    tensors.append(("model.embed_tokens.weight", "BF16", [vocab_size, hidden_size], ones_bf16_bytes(vocab_size * hidden_size)))
    for lidx in range(n_layers):
        tensors.append((f"model.layers.{lidx}.input_layernorm.weight", "BF16", [hidden_size], ones_bf16_bytes(hidden_size)))
        tensors.append((f"model.layers.{lidx}.post_attention_layernorm.weight", "BF16", [hidden_size], ones_bf16_bytes(hidden_size)))
        tensors.append((f"model.layers.{lidx}.self_attn.q_norm.weight", "BF16", [head_dim], ones_bf16_bytes(head_dim)))
        tensors.append((f"model.layers.{lidx}.self_attn.k_norm.weight", "BF16", [head_dim], ones_bf16_bytes(head_dim)))
    tensors.append(("model.norm.weight", "BF16", [hidden_size], ones_bf16_bytes(hidden_size)))

    for a in plan.allocations:
        wire_len, pr, pc = exl3_matrix_bytes(a.n_rows, a.n_cols, a.k2)
        k16, n16, w16 = pc // EXL3_TILE, pr // EXL3_TILE, 8 * a.k2
        trellis_raw = bytes(rng.getrandbits(8) for _ in range(wire_len))
        tensors.append((f"{a.hf_prefix}.trellis", "I16", [k16, n16, w16], trellis_raw))
        tensors.append((f"{a.hf_prefix}.suh", "F16", [pc], rand_f16_bytes(pc)))
        tensors.append((f"{a.hf_prefix}.svh", "F16", [pr], rand_f16_bytes(pr)))
        tensors.append((f"{a.hf_prefix}.mul1", "I32", [], mul1_bytes))

    out_dir.mkdir(parents=True, exist_ok=True)
    write_safetensors_pure(out_dir / "model.safetensors", tensors, metadata={"format": "pt"})
    # Deliberately seed a stale gguf_embeddings config to prove normalize_loopy_exl3_metadata strips it!
    src_cfg = {
        "model_type": "qwen3",
        "num_hidden_layers": n_layers,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "vocab_size": vocab_size,
        "tie_word_embeddings": False,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "quantization_config": {"quant_method": "exl3", "gguf_embeddings": {"stale": True}},
    }
    (out_dir / "config.json").write_text(json.dumps(src_cfg, indent=2) + "\n", encoding="utf-8")

    promo = promote_lm_head_to_tied_exl3(out_dir)
    normalize_loopy_exl3_metadata(out_dir, out_dir, plan)
    report = verify_loopy_exl3_checkpoint(
        out_dir,
        size_cap_gib=0.05,
        require_qwen3_qk_norms=True,
        require_tied_exl3=True,
        forbid_k15=True,
    )
    return plan, promo, report


def run_smoke_test() -> Dict[str, Any]:
    """Verifies exact 4B/8B/9B mixed-rate & V4 Tied EXL3 size caps, FWHT128 self-inverse, recipe YAML, and synthetic EXL3 exports."""
    # 1. Verify exact 4B/8B/9B student budget math including V3 `4b-2.00g-v3` and V4 `4b-1.89g-v4-tied`, `8b-2.00g-v4-tied`, `8b-2.00g-v4-untied`
    checks = [
        ("Qwen/Qwen3-4B-Thinking-2507", "qwen3-4b-1.1g", 1.10, "had128-iq2-xxs", False),
        ("Qwen/Qwen3-4B-Thinking-2507", "qwen3-4b-1.1g-nok15", 1.10, "had128-iq2-xxs", False),
        ("Qwen/Qwen3-4B-Thinking-2507", "qwen3-4b-1.85g", 1.95, "had128-iq2-xxs", False),
        ("Qwen/Qwen3-4B-Thinking-2507", "4b-2.00g-v3", 2.02, "had128-iq2-xxs", False),
        ("Qwen/Qwen3-4B-Thinking-2507", "4b-1.89g-v4-tied", 2.02, "tied-exl3", False),
        ("Qwen/Qwen3-4B-Thinking-2507", "4b-1.82g-v5-plan1", 1.85, "tied-exl3", False),
        ("Qwen/Qwen3-4B-Thinking-2507", "4b-1.95g-v5-plan2", 1.96, "tied-exl3", False),
        ("Qwen/Qwen3-4B-Thinking-2507", "4b-1.95g-v5-plan3", 1.96, "tied-exl3", False),
        ("Qwen/Qwen3-4B-Thinking-2507", "4b-1.93g-v5-plan4", 1.95, "tied-exl3", False),
        ("Qwen/Qwen3-8B", "8b-2.00g-v4-tied", 2.02, "tied-exl3", False),
        ("Qwen/Qwen3-8B", "8b-2.00g-v4-tied", 2.02, "tied-exl3", True),
        ("Qwen/Qwen3-8B", "8b-2.00g-v4-untied", 2.02, "had128-iq2-xxs", False),
        ("deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "qwen3-8b-1.95g", 1.95, "had128-iq2-xxs", False),
        ("Qwen/Qwen3-8B", "qwen3-8b-1.95g", 1.95, "had128-iq2-xxs", True),
        ("Qwen/Qwen3.5-9B", "qwen3-9b-1.95g", 1.95, "had128-iq2-xxs", False),
    ]
    plan_summaries: Dict[str, Any] = {}
    for model_id, prof, cap, emb_m, int_only in checks:
        spec = KNOWN_STUDENT_SPECS[model_id]
        plan = plan_mixed_rate_exl3(
            spec,
            profile=prof,
            size_cap_gib=cap,
            embed_mode=emb_m,
            integer_rates_only=int_only,
        )
        assert plan.total_disk_bytes <= int(cap * GIB), (
            f"{model_id} ({prof}) exceeded cap: {plan.total_disk_gib:.4f} > {cap:.2f} GiB"
        )
        if prof == "4b-2.00g-v3":
            assert "K1.5" not in plan.rate_histogram, f"4b-2.00g-v3 must have ZERO K1.5: {plan.rate_histogram}"
            for a in plan.allocations:
                if a.proj_type in ("lm_head", "v_proj", "o_proj", "down_proj"):
                    assert a.k2 == 8, f"4b-2.00g-v3 {a.hf_prefix} must be K4, got {a.label}"
                else:
                    assert a.k2 in (7, 8), f"4b-2.00g-v3 {a.hf_prefix} must be K3.5/K4, got {a.label}"
        elif prof == "4b-1.89g-v4-tied":
            assert plan.embed_mode == "tied-exl3" and plan.embed_bytes == 0
            assert "K1.5" not in plan.rate_histogram and plan.rate_histogram == {"K4": 253}
            assert 1.85 <= plan.total_disk_gib <= 1.92, f"Expected ~1.888 GiB for 4b-1.89g-v4-tied, got {plan.total_disk_gib:.4f}"
        elif prof in V5_LOOP_SIDECAR_MIB:
            assert plan.embed_mode == "tied-exl3" and plan.embed_bytes == 0
            assert "K1.5" not in plan.rate_histogram and plan.sidecar_bytes > 0
            expected_gib = {
                "4b-1.82g-v5-plan1": 1.822,
                "4b-1.95g-v5-plan2": 1.945,
                "4b-1.95g-v5-plan3": 1.954,
                "4b-1.93g-v5-plan4": 1.929,
            }[prof]
            assert abs(plan.total_disk_gib - expected_gib) < 0.004, (
                f"{prof}: expected ~{expected_gib:.3f} GiB, got {plan.total_disk_gib:.4f} GiB"
            )
            if prof == "4b-1.95g-v5-plan2":
                assert plan.rate_histogram.get("K6") == 24 and plan.rate_histogram.get("K5") == 72
                assert plan.rate_histogram.get("K4") == 79 and plan.rate_histogram.get("K3.5") == 78
                rcp_p2 = render_exllamav3_recipe_yaml(plan)
                assert 'self_attn.v_proj": 6' in rcp_p2 and 'self_attn.k_proj": 5' in rcp_p2 and "head_bits: 4" in rcp_p2
            elif prof == "4b-1.82g-v5-plan1":
                assert "K5" not in plan.rate_histogram and "K6" not in plan.rate_histogram
        elif prof in ("8b-2.00g-v4-tied", "8b-2.00g-v4-untied"):
            assert "K1.5" not in plan.rate_histogram, f"{prof} must have ZERO K1.5: {plan.rate_histogram}"
            assert plan.total_disk_gib <= 2.02, f"{prof} exceeded 2.02 GiB: {plan.total_disk_gib:.4f}"
            if prof == "8b-2.00g-v4-tied":
                assert plan.embed_mode == "tied-exl3" and plan.embed_bytes == 0
                lm_a = next(a for a in plan.allocations if a.proj_type == "lm_head")
                assert lm_a.k2 >= 6, f"8b-2.00g-v4-tied tied embed/head must be >= K3, got {lm_a.label}"
        # Verify Ora sensitivity ordering: avg v_proj rate >= avg gate_proj rate
        v_rates = [a.rate for a in plan.allocations if a.proj_type == "v_proj"]
        g_rates = [a.rate for a in plan.allocations if a.proj_type == "gate_proj"]
        assert sum(v_rates) / len(v_rates) >= sum(g_rates) / len(g_rates), (
            f"{prof}: expected v_proj rate >= gate_proj rate"
        )
        # Verify zero padding on all Qwen3-4B & Qwen3-8B matrices
        if spec.model_type == "qwen3":
            for a in plan.allocations:
                assert a.n_rows == a.padded_rows and a.n_cols == a.padded_cols, (
                    f"{model_id} {a.hf_prefix}: unexpected padding ({a.n_rows}x{a.n_cols} -> {a.padded_rows}x{a.padded_cols})"
                )
        key = f"{spec.name}:{prof}{':int' if int_only else ''}"
        plan_summaries[key] = {
            "embed_mode": plan.embed_mode,
            "total_disk_gib": round(plan.total_disk_gib, 4),
            "gpu_resident_gib": round(plan.gpu_resident_gib, 4),
            "avg_layer_bpw": round(plan.avg_layer_bpw, 3),
            "rates": plan.rate_histogram,
        }

    # 2. Verify FWHT-128 orthonormality & self-inverse
    rng = random.Random(42)
    vec = [rng.uniform(-2.0, 2.0) for _ in range(128)]
    rot = fwht128_block_pure(vec)
    inv = fwht128_block_pure(rot)
    max_fwht_err = max(abs(a - b) for a, b in zip(vec, inv))
    assert max_fwht_err < 1e-5, f"FWHT128 self-inverse error too high: {max_fwht_err}"

    # 3. Emit synthetic Qwen3 Native EXL3 (Untied HAD128 + Native Tied EXL3 4B & 8B) & strictly verify
    with tempfile.TemporaryDirectory(prefix="muse_exl3_smoke_") as td:
        td_p = pathlib.Path(td)
        ckpt_dir = td_p / "synth_qwen3_exl3"
        plan, ver_report = build_synthetic_qwen3_exl3_checkpoint(ckpt_dir)
        assert ver_report["valid"], f"Synthetic EXL3 checkpoint verification failed: {ver_report['errors']}"
        assert ver_report["embed_kind"] == "had128_iq2_xxs"
        assert ver_report["matrix_count"] == 2 * 7 + 1

        tied_dir = td_p / "synth_qwen3_tied_exl3"
        _tplan, tpromo, tver = build_synthetic_qwen3_tied_exl3_checkpoint(tied_dir, profile="4b-1.89g-v4-tied")
        assert tver["valid"], f"Synthetic Tied EXL3 verification failed: {tver['errors']}"
        assert tver["embed_kind"] == "tied_exl3" and tver["tie_word_embeddings"] is True
        assert tver["tied_embed_rate"] == "K4" and tver["matrix_count"] == 2 * 7 + 1
        assert tpromo["bytes_reclaimed"] >= 256 * 256 * 2
        tcfg = json.loads((tied_dir / "config.json").read_text(encoding="utf-8"))
        tqcfg = json.loads((tied_dir / "quantization_config.json").read_text(encoding="utf-8"))
        assert tcfg["tie_word_embeddings"] is True
        assert "gguf_embeddings" not in tcfg.get("quantization_config", {}) and "gguf_embeddings" not in tqcfg

        tied_8b_dir = td_p / "synth_qwen3_8b_tied_exl3"
        _t8plan, _t8promo, t8ver = build_synthetic_qwen3_tied_exl3_checkpoint(tied_8b_dir, profile="8b-2.00g-v4-tied")
        assert t8ver["valid"] and t8ver["embed_kind"] == "tied_exl3" and t8ver["tied_embed_rate"] == "K3"
        assert "K1.5" not in t8ver["rate_histogram"]

        tied_v5_p2_dir = td_p / "synth_qwen3_v5_plan2_exl3"
        _tp2, _tp2promo, tp2ver = build_synthetic_qwen3_tied_exl3_checkpoint(tied_v5_p2_dir, profile="4b-1.95g-v5-plan2")
        assert tp2ver["valid"] and tp2ver["embed_kind"] == "tied_exl3" and tp2ver["tied_embed_rate"] == "K4"
        assert "K6" in tp2ver["rate_histogram"] and "K5" in tp2ver["rate_histogram"]

        recipe = render_exllamav3_recipe_yaml(plan)
        assert "target_bpw:" in recipe and "head_bits:" in recipe and '"model.layers.0.self_attn.v_proj":' in recipe
        assert '"lm_head":' not in recipe, "exllamav3 1.7.6 forbids 'lm_head' inside tensors: (must use top-level head_bits:)"

        cal_p, eval_p, cal_meta = build_cot_calibration_splits(
            cot_jsonl=None, out_dir=td_p / "calib", cal_rows=16, eval_rows=4
        )
        assert cal_p.is_file() and eval_p.is_file() and cal_meta["cal_samples"] >= 4
        cal_sf = td_p / "calib" / "calib_input_ids.safetensors"
        sf_meta = build_packed_calib_safetensors(
            cal_text_path=cal_p, out_safetensors_path=cal_sf, tokenizer_dir=None, cal_rows=8, cal_cols=64
        )
        assert cal_sf.is_file() and sf_meta["shape"] == [8, 64] and sf_meta["dtype"] == "I64"
        with cal_sf.open("rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            cal_hdr = json.loads(f.read(hlen).decode("utf-8"))
        assert cal_hdr["input_ids"]["dtype"] == "I64" and cal_hdr["input_ids"]["shape"] == [8, 64]

        # 4. Verify stripping dead BF16 embed_tokens.weight reclaims disk space & refreshes index.json
        strip_dir = td_p / "strip_bf16_emb"
        strip_dir.mkdir(parents=True, exist_ok=True)
        bf16_vocab, bf16_h = 256, 256
        bf16_emb_bytes = b"\x00\x3f" * (bf16_vocab * bf16_h)  # 131,072 B dead BF16 embed
        norm_bytes = b"\x80\x3f" * bf16_h
        write_safetensors_pure(
            strip_dir / "model.safetensors",
            [
                ("model.embed_tokens.weight", "BF16", [bf16_vocab, bf16_h], bf16_emb_bytes),
                ("model.norm.weight", "BF16", [bf16_h], norm_bytes),
            ],
        )
        before_bytes = (strip_dir / "model.safetensors").stat().st_size
        _, rb = had128_iq2_xxs_bytes(bf16_vocab, bf16_h)
        write_safetensors_pure(
            strip_dir / "embed_had128_iq2_xxs.safetensors",
            [
                ("model.embed_tokens.weight", "U8", [bf16_vocab, rb], b"\x11" * (bf16_vocab * rb)),
                ("model.embed_tokens.had128_su", "F16", [bf16_h], b"\x00\x3c" * bf16_h),
            ],
        )
        s_info = strip_tensors_from_safetensors_dir(
            strip_dir,
            drop_names=("model.embed_tokens.weight", "model.language_model.embed_tokens.weight"),
            register_shard=("embed_had128_iq2_xxs.safetensors", ("model.embed_tokens.weight", "model.embed_tokens.had128_su")),
        )
        after_bytes = sum(p.stat().st_size for p in strip_dir.glob("*.safetensors"))
        assert s_info["bytes_reclaimed"] >= len(bf16_emb_bytes), f"Expected >= {len(bf16_emb_bytes)} reclaimed, got {s_info}"
        assert after_bytes < before_bytes, f"Expected total safetensors bytes to drop ({after_bytes} < {before_bytes})"
        idx = json.loads((strip_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        assert idx["weight_map"]["model.embed_tokens.weight"] == "embed_had128_iq2_xxs.safetensors"
        assert idx["weight_map"]["model.norm.weight"] == "model.safetensors"
        assert idx["metadata"]["total_size"] == (bf16_vocab * rb) + (bf16_h * 2) + len(norm_bytes)
        with (strip_dir / "model.safetensors").open("rb") as f:
            hl = struct.unpack("<Q", f.read(8))[0]
            rem_hdr = json.loads(f.read(hl).decode("utf-8"))
        assert "model.embed_tokens.weight" not in rem_hdr and "model.norm.weight" in rem_hdr

    summary = {
        "status": "PASS",
        "fwht128_max_inv_err": round(max_fwht_err, 8),
        "plans": plan_summaries,
        "synthetic_ckpt_valid": ver_report["valid"],
        "synthetic_tied_4b_valid": tver["valid"],
        "synthetic_tied_8b_valid": t8ver["valid"],
        "synthetic_matrix_count": ver_report["matrix_count"],
        "dead_bf16_embed_bytes_reclaimed": s_info["bytes_reclaimed"],
    }
    print(f"[06_quant_exl3] SMOKE TEST PASSED: {json.dumps(summary)}")
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stage 6: Mixed-rate EXL3 trellis quantization pipeline for 1-2 GB Loopy students (V3/V4 Tied & Untied)."
    )
    ap.add_argument("--smoke-test", action="store_true", help="Run offline budget, FWHT128, recipe, and synthetic EXL3/Tied EXL3 smoke test")
    ap.add_argument("--verify-only", default="", help="Verify an existing EXL3 (Untied or Tied EXL3) checkpoint directory against Loopy's contract")
    ap.add_argument("--require-tied-exl3", action="store_true", help="With --verify-only, strictly require Native Tied EXL3 (tie_word_embeddings:true, zero gguf_embeddings, zero lm_head.*)")
    ap.add_argument("--forbid-k15", action="store_true", help="With --verify-only, fail if any K1.5 matrices exist")

    ap.add_argument("--model-dir", default="", help="Input BF16 HuggingFace student checkpoint directory")
    ap.add_argument("--output-dir", default="", help="Output Loopy-ready EXL3 checkpoint directory")
    ap.add_argument("--work-dir", default="", help="Working directory for ExLlamaV3 state, recipe, and calibration")
    ap.add_argument(
        "--profile",
        default="auto",
        choices=[
            "auto",
            "qwen3-4b-1.1g",
            "qwen3-4b-1.1g-nok15",
            "qwen3-4b-1.85g",
            "4b-2.00g-v3",
            "4b-1.89g-v4-tied",
            "4b-1.82g-v5-plan1",
            "4b-1.95g-v5-plan2",
            "4b-1.95g-v5-plan3",
            "4b-1.93g-v5-plan4",
            "8b-2.00g-v4-tied",
            "8b-2.00g-v4-untied",
            "qwen3-8b-1.95g",
            "qwen3-9b-1.95g",
        ],
        help="Ora-calibrated mixed-rate EXL3 profile (`4b-1.89g-v4-tied` = 253/253 K4 Tied EXL3 ~1.888 GiB; `8b-2.00g-v4-tied` = 8B ZERO-K1.5 Tied EXL3 <= 2.02 GiB; `8b-2.00g-v4-untied` = stock 8B ZERO-K1.5 untied <= 2.02 GiB)",
    )
    ap.add_argument("--size-cap-gib", type=float, default=0.0, help="Explicit total disk cap in GiB (0 = profile default)")
    ap.add_argument("--embed-mode", default="auto", choices=["auto", "tied-exl3", "had128-iq2-xxs", "exl3-k4"])
    ap.add_argument("--integer-rates-only", action="store_true", help="Restrict per-tensor rates to K2/K3/K4 (for stock exllamav3 convert.py)")
    ap.add_argument("--cot-jsonl", default="", help="Held-out balanced CoT JSONL for calibration & PPL eval")
    ap.add_argument("--cal-rows", type=int, default=0, help="Calibration rows for ExLlamaV3 (0 = auto: 512 for V3/V4 profiles, 256 otherwise)")
    ap.add_argument("--cal-cols", type=int, default=2048, help="Calibration sequence length per row for packed -cd safetensors")
    ap.add_argument("--eval-rows", type=int, default=48, help="Held-out rows reserved for perplexity verification")
    ap.add_argument("--exllamav3-convert", default="", help="Path to exllamav3/convert.py")
    ap.add_argument("--cal-dataset-flag", default="-cd", help="ExLlamaV3 calibration flag (default '-cd' with packed .safetensors input_ids; set '' to disable)")
    ap.add_argument("--libggml-path", default="", help="Optional explicit path to libggml-base.so for HAD128_IQ2_XXS fallback")
    ap.add_argument("--loopy-bin", default="", help="Optional path to `loopy` CLI binary for `.lpack` verification")
    ap.add_argument("--resume", action="store_true", help="Pass -r to exllamav3 convert.py to resume interrupted run")
    ap.add_argument("--plan-only", action="store_true", help="Emit mixed-rate recipe YAML, budget JSON, and calibration without converting")
    ap.add_argument("--skip-ppl", action="store_true", help="Skip held-out perplexity computation")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if args.smoke_test:
        run_smoke_test()
        return
    if args.verify_only:
        cap = args.size_cap_gib if args.size_cap_gib > 0.0 else None
        rep = verify_loopy_exl3_checkpoint(
            pathlib.Path(args.verify_only),
            size_cap_gib=cap,
            require_tied_exl3=bool(args.require_tied_exl3),
            forbid_k15=bool(args.forbid_k15),
        )
        print(json.dumps(rep, indent=2))
        if not rep["valid"]:
            sys.exit(2)
        return
    if not args.model_dir or not args.output_dir:
        raise SystemExit("Specify --model-dir and --output-dir (or --smoke-test / --verify-only).")
    run_quant_pipeline(args)


if __name__ == "__main__":
    main()
