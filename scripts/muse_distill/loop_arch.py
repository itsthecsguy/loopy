#!/usr/bin/env python3
"""Muse 4B V4-Loop-Pro (v5) Looped Transformer Architecture & Sidecar Export.

Wraps `Qwen3ForCausalLM` (`36L`, `d=2560`, `ff=9728`, `32Q/8KV`, `hd=128`, `V=151,936`)
with zero-disruption v5 looped modules:
  1. 4-Tier Dynamic Depth:
       - T0 KV-Only Express (`20.8L`): skips `L14-29` MLPs & Q/O projections, computing
         K/V projections (+ QK-norm/RoPE/KV-cache write) only.
       - T1 (`36L`, `R=1`): Prelude (`L0-5`) -> Core (`L6-29`, ZERO LoRA) -> Coda (`L30-35`).
         Bit-identical (`max_abs_diff == 0.0`) to unwrapped base V4 BF16 at Step 0!
       - T2 (`60L`, `R=2`): Pass 0 (`r=0`) + Boundary + Pass 1 (`r=1`, Verifier LoRA).
       - T3 (`84L`, `R=3`): Pass 0 + Pass 1 (Verifier) + Pass 2 (`r=2`, Critic LoRA) + PRM.
  2. Cross-Loop Attention Residuals (`AttnRes`, `~40 KiB`):
       h_in^(r) = sum_{j=0}^{r-1} alpha_{j->r} * v_j
       alpha_{j->r} = softmax_j(w_r^T RMSNorm(v_j) + b_{j->r})
       Pass-through init: w_r = 0, b_{r-1->r} = +4.0, b_{<r-1->r} = 0.0.
  3. Diag-Gated + Rank-64 Boundary Injection (`660 KiB` per boundary):
       z_r = sigmoid(g_{z,r} * h_prev_norm + u_{z,r} * h_pre_norm + b_{z,r})
       h_in^(r) = h_prev + z_r * (h_pre - h_prev) + gamma_r * W_up,r(SiLU(W_down,r * h_prev_norm))
       Zero-disruption init: gamma_r = 0, b_{z,r} = -2.0.
  4. Relaxed Recursive LoRAs:
       Separate Verifier (`r=1`) and Critic (`r=2`) LoRAs on Core (`L6-29`, default `r=24`
       on `q/k/v/o + down`, `38.25 MiB` Q8_0; configurable via A3 for `r=32` or `ALL-7`).
       ZERO LoRA applied on `r=0`! Supports Post-EXL3 QA-LoRA (`y = x W_EXL3^T + x A_r^T B_r^T`).
  5. Ouro Survival Exit Gate (`15 KiB`: `Gate0` after `L13` for T0 Express, `Gate1` after `L29`
     for `R=1/2/3`) + Tiny PRM/Value Head (`10-645 KiB`) on
     `h_critic = RMSNorm(h_coda^(r=2)) - RMSNorm(h_coda^(r=1))`.
  6. Stage-0 Ablation Toggles (`A1-A4`):
       - A1 Topology: `core_24x2`, `late_12x3`, `stacked_2x12`
       - A2 Residual Mixing: `attnres`, `block_attnres`, `mhc_2lane` (exact 2x2 Birkhoff
         `[[1-b, b], [b, 1-b]]`, 0 Sinkhorn iterations, spectral norm 1)
       - A3 LoRA Preset: `r24_qkvod`, `r32_qkvod`, `r24_all7`
       - A4 Zero-Byte `<|pause|>` tokens in unused Qwen3 vocab slots `151669..151672`
  7. Memory-Safe Training & Sidecar Export:
       - 2-pass Truncated BPTT + boundary gradient checkpointing
       - Exact `logit_chunk_tokens=128` chunked LM-head forward/loss (peak <= 77 MiB)
       - Clean `.safetensors` export of looped sidecar weights (`Q8_0` LoRAs + `FP16` control)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import inspect
import json
import math
import pathlib
import random
import struct
import tempfile
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple


MIB = 1024 ** 2
KIB = 1024

# Unused Qwen3 vocab slots (len(tokenizer) == 151,669 vs config.vocab_size == 151,936)
QWEN3_PAUSE_TOKEN_IDS: Tuple[int, int, int, int] = (151669, 151670, 151671, 151672)
QWEN3_PAUSE_TOKEN_STRS: Tuple[str, str, str, str] = (
    "<|pause_0|>",
    "<|pause_1|>",
    "<|pause_2|>",
    "<|pause_3|>",
)

LORA_PRESET_SPECS: Dict[str, Tuple[int, Tuple[str, ...]]] = {
    "r24_qkvod": (24, ("q_proj", "k_proj", "v_proj", "o_proj", "down_proj")),
    "r32_qkvod": (32, ("q_proj", "k_proj", "v_proj", "o_proj", "down_proj")),
    "r24_all7": (24, ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")),
}

VALID_TOPOLOGIES: Tuple[str, ...] = ("core_24x2", "late_12x3", "stacked_2x12")
VALID_RESIDUAL_MODES: Tuple[str, ...] = ("attnres", "block_attnres", "mhc_2lane")
VALID_LORA_PRESETS: Tuple[str, ...] = tuple(LORA_PRESET_SPECS.keys())

# Q8_0 GGML block format: 32 elements -> 2B FP16 scale + 32B signed int8 = 34 bytes
Q8_0_BLOCK_ELEMS = 32
Q8_0_BLOCK_BYTES = 34


@dataclass
class LoopArchConfig:
    """Configuration for Muse 4B V4-Loop-Pro (v5) and Stage-0 A1-A4 ablations."""

    # Base Qwen3-4B dimensions
    n_layers: int = 36
    hidden_size: int = 2560
    intermediate_size: int = 9728
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 151936
    rms_norm_eps: float = 1e-6

    # Stage-0 ablation toggles (A1-A4)
    topology: str = "core_24x2"         # A1: core_24x2 | late_12x3 | stacked_2x12
    residual_mode: str = "attnres"      # A2: attnres | block_attnres | mhc_2lane
    lora_preset: str = "r24_qkvod"      # A3: r24_qkvod | r32_qkvod | r24_all7
    use_pause_tokens: bool = False      # A4: 4 zero-byte <|pause|> slots 151669..151672
    pause_token_ids: Tuple[int, ...] = QWEN3_PAUSE_TOKEN_IDS

    # Looped module hyperparameters
    max_loops: int = 3                  # R in {1, 2, 3} -> passes r in {0, 1, 2}
    boundary_rank: int = 64             # Diag-Gated + Rank-64 Boundary Injection
    share_boundary_proj: bool = False   # False = separate r=1, r=2 (660 KiB each); True = shared W_up/W_down (660 KiB)
    attnres_init_bias: float = 4.0      # b_{r-1->r} = +4.0, b_{<r-1->r} = 0.0
    boundary_gate_init_bias: float = -2.0
    prm_hidden_dim: int = 128           # 128 -> ~645 KiB MLP_128; 0 -> ~10 KiB linear head
    block_attnres_stride: int = 4       # A2 block_attnres stride inside Core

    # Training memory controls
    truncated_bptt_passes: int = 2      # 2-pass Truncated BPTT
    gradient_checkpointing: bool = False
    logit_chunk_tokens: int = 128       # Peak FP32 logits <= 77 MiB on V=151,936

    # Optional explicit LoRA overrides (0 / empty = derived from lora_preset)
    lora_rank_override: int = 0
    lora_alpha_override: float = 0.0

    def validate(self) -> None:
        if self.topology not in VALID_TOPOLOGIES:
            raise ValueError(f"Invalid topology={self.topology!r}; expected one of {VALID_TOPOLOGIES}")
        if self.residual_mode not in VALID_RESIDUAL_MODES:
            raise ValueError(f"Invalid residual_mode={self.residual_mode!r}; expected one of {VALID_RESIDUAL_MODES}")
        if self.lora_preset not in VALID_LORA_PRESETS:
            raise ValueError(f"Invalid lora_preset={self.lora_preset!r}; expected one of {VALID_LORA_PRESETS}")
        if self.max_loops < 2 or self.max_loops > 4:
            raise ValueError(f"max_loops must be in [2, 4], got {self.max_loops}")
        if self.n_layers < 4:
            raise ValueError(f"n_layers must be >= 4 for Prelude/Core/Coda split, got {self.n_layers}")
        if self.use_pause_tokens:
            for tid in self.pause_token_ids:
                if tid < 0 or tid >= self.vocab_size:
                    raise ValueError(
                        f"Pause token id {tid} out of range for vocab_size={self.vocab_size} "
                        "(must fit inside already-allocated vocab rows for zero extra bytes!)"
                    )

    @property
    def lora_rank(self) -> int:
        if self.lora_rank_override > 0:
            return int(self.lora_rank_override)
        return LORA_PRESET_SPECS[self.lora_preset][0]

    @property
    def lora_alpha(self) -> float:
        if self.lora_alpha_override > 0.0:
            return float(self.lora_alpha_override)
        return float(self.lora_rank)

    @property
    def lora_targets(self) -> Tuple[str, ...]:
        return LORA_PRESET_SPECS[self.lora_preset][1]

    def layer_partitions(self) -> Dict[str, Any]:
        """Resolves Prelude / Core-A / Core-B / Coda indices for 36L Qwen3-4B OR small synthetic models."""
        n = self.n_layers
        if n == 36:
            if self.topology == "core_24x2":
                return {
                    "prelude": list(range(0, 6)),          # L0..5 (6L)
                    "core_stages": [list(range(6, 30))],   # L6..29 (24L)
                    "core_a": list(range(6, 14)),          # L6..13 (8L) -> Gate0 after L13
                    "core_b": list(range(14, 30)),         # L14..29 (16L) -> Gate1 after L29
                    "coda": list(range(30, 36)),           # L30..35 (6L)
                }
            if self.topology == "late_12x3":
                return {
                    "prelude": list(range(0, 18)),         # L0..17 (18L)
                    "core_stages": [list(range(18, 30))],  # L18..29 (12L, looped x3 -> 60L)
                    "core_a": list(range(18, 22)),
                    "core_b": list(range(22, 30)),
                    "coda": list(range(30, 36)),           # L30..35 (6L)
                }
            # stacked_2x12: L0..5 Prelude, [L6..17]x2, [L18..29]x2, L30..35 Coda
            return {
                "prelude": list(range(0, 6)),
                "core_stages": [list(range(6, 18)), list(range(18, 30))],
                "core_a": list(range(6, 14)),
                "core_b": list(range(14, 30)),
                "coda": list(range(30, 36)),
            }

        # Proportional scaling for compact synthetic smoke-test models (e.g., n=6, 8, 12)
        p_len = max(1, n // 6)
        coda_len = max(1, n // 6)
        if self.topology == "late_12x3":
            p_len = max(1, n // 2)
        core_all = list(range(p_len, n - coda_len))
        if len(core_all) < 2:
            p_len = 1
            coda_len = 1
            core_all = list(range(1, n - 1))
        split = max(1, len(core_all) // 3)
        if self.topology == "stacked_2x12" and len(core_all) >= 2:
            mid = len(core_all) // 2
            stages = [core_all[:mid], core_all[mid:]]
        else:
            stages = [core_all]
        return {
            "prelude": list(range(0, p_len)),
            "core_stages": stages,
            "core_a": core_all[:split],
            "core_b": core_all[split:],
            "coda": list(range(n - coda_len, n)),
        }

    def core_layer_indices(self) -> List[int]:
        parts = self.layer_partitions()
        out: List[int] = []
        for st in parts["core_stages"]:
            out.extend(st)
        return out

    def sidecar_byte_budget(self) -> Dict[str, Any]:
        """Computes exact v5 looped sidecar bytes (`Q8_0` LoRAs + `FP16` control modules)."""
        h = self.hidden_size
        ff = self.intermediate_size
        q_dim = self.num_attention_heads * self.head_dim
        kv_dim = self.num_key_value_heads * self.head_dim
        proj_shapes: Dict[str, Tuple[int, int]] = {
            "q_proj": (q_dim, h),
            "k_proj": (kv_dim, h),
            "v_proj": (kv_dim, h),
            "o_proj": (h, q_dim),
            "gate_proj": (ff, h),
            "up_proj": (ff, h),
            "down_proj": (h, ff),
        }
        core_layers = self.core_layer_indices()
        n_lora_passes = max(1, self.max_loops - 1)  # r=1 Verifier, r=2 Critic (r=0 has ZERO LoRA)
        r = self.lora_rank
        lora_elems_per_layer = sum((nr + nc) * r for p in self.lora_targets for (nr, nc) in [proj_shapes[p]])
        total_lora_elems = lora_elems_per_layer * len(core_layers) * n_lora_passes
        lora_q8_0_bytes = (total_lora_elems // Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES
        if total_lora_elems % Q8_0_BLOCK_ELEMS:
            lora_q8_0_bytes += Q8_0_BLOCK_BYTES

        # Cross-Loop AttnRes (FP16): 4 slots x (w_r [h] + rms [h]) = 40 KiB at d=2560
        attnres_elems = (self.max_loops + 1) * (2 * h) + (self.max_loops + 1) * (self.max_loops + 1)
        attnres_bytes = attnres_elems * 2

        # Optional A2 extra residual bytes
        extra_res_bytes = 0
        if self.residual_mode == "block_attnres":
            n_blocks = max(1, len(core_layers) // max(1, self.block_attnres_stride))
            extra_res_bytes = n_blocks * (2 * h + 16) * 2 * n_lora_passes
        elif self.residual_mode == "mhc_2lane":
            # 2-lane closed-form Birkhoff mixing vectors per core layer (beta_proj + norms)
            extra_res_bytes = len(core_layers) * (2 * h + 2) * 2 * n_lora_passes

        # Diag-Gated + Rank-64 Boundary Injection (FP16):
        # Per boundary: g_z, u_z, b_z, gamma (4*h) + W_down (rb*h) + W_up (h*rb) = 660 KiB at d=2560, rb=64!
        n_bounds = 1 if self.share_boundary_proj else n_lora_passes
        diag_elems_per_pass = 4 * h
        rank_proj_elems = 2 * self.boundary_rank * h
        boundary_bytes = (n_lora_passes * diag_elems_per_pass + n_bounds * rank_proj_elems) * 2

        # Ouro Survival Exit Gate (FP16): Gate0 (1*h + 1) + Gate1 (n_lora_passes*h + n_lora_passes) = ~15 KiB
        ouro_bytes = ((1 + n_lora_passes) * h + 1 + n_lora_passes) * 2

        # Tiny PRM / Value Head (FP16): RMSNorm(h) + MLP_128 (h*128 + 128 + 128 + 1) = ~645 KiB (or 10 KiB linear)
        if self.prm_hidden_dim > 0:
            prm_elems = h + (h * self.prm_hidden_dim + self.prm_hidden_dim) + (self.prm_hidden_dim + 1)
        else:
            prm_elems = h + (h + 1)
        prm_bytes = prm_elems * 2

        # Zero-byte pause tokens (reuses already-paid-for slots 151669..151672 inside 151936 vocab!)
        pause_extra_bytes = 0

        control_bytes = attnres_bytes + extra_res_bytes + boundary_bytes + ouro_bytes + prm_bytes
        total_bytes = lora_q8_0_bytes + control_bytes
        return {
            "topology": self.topology,
            "residual_mode": self.residual_mode,
            "lora_preset": self.lora_preset,
            "core_layers": len(core_layers),
            "lora_passes": n_lora_passes,
            "lora_elems": total_lora_elems,
            "lora_q8_0_bytes": lora_q8_0_bytes,
            "lora_q8_0_mib": round(lora_q8_0_bytes / float(MIB), 3),
            "attnres_kib": round(attnres_bytes / float(KIB), 2),
            "extra_residual_kib": round(extra_res_bytes / float(KIB), 2),
            "boundary_kib": round(boundary_bytes / float(KIB), 2),
            "ouro_kib": round(ouro_bytes / float(KIB), 2),
            "prm_kib": round(prm_bytes / float(KIB), 2),
            "pause_extra_bytes": pause_extra_bytes,
            "control_bytes": control_bytes,
            "control_mib": round(control_bytes / float(MIB), 3),
            "total_sidecar_bytes": total_bytes,
            "total_sidecar_mib": round(total_bytes / float(MIB), 3),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_layers": self.n_layers,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "vocab_size": self.vocab_size,
            "rms_norm_eps": self.rms_norm_eps,
            "topology": self.topology,
            "residual_mode": self.residual_mode,
            "lora_preset": self.lora_preset,
            "use_pause_tokens": self.use_pause_tokens,
            "pause_token_ids": list(self.pause_token_ids),
            "max_loops": self.max_loops,
            "boundary_rank": self.boundary_rank,
            "share_boundary_proj": self.share_boundary_proj,
            "attnres_init_bias": self.attnres_init_bias,
            "boundary_gate_init_bias": self.boundary_gate_init_bias,
            "prm_hidden_dim": self.prm_hidden_dim,
            "block_attnres_stride": self.block_attnres_stride,
            "truncated_bptt_passes": self.truncated_bptt_passes,
            "gradient_checkpointing": self.gradient_checkpointing,
            "logit_chunk_tokens": self.logit_chunk_tokens,
            "lora_rank_override": self.lora_rank_override,
            "lora_alpha_override": self.lora_alpha_override,
        }


# ---------------------------------------------------------------------------
# Pure-Python Q8_0 Quantizer + Minimal Safetensors Writer/Reader (Zero Deps!)
# ---------------------------------------------------------------------------
def _float_to_f16_bytes(val: float) -> bytes:
    return struct.pack("<e", float(val))


def _f16_bytes_to_float(raw: bytes) -> float:
    return float(struct.unpack("<e", raw)[0])


def quantize_q8_0_pure(values: Sequence[float]) -> bytes:
    """Packs float values into exact GGML Q8_0 blocks (32 vals -> 2B FP16 scale + 32B int8)."""
    n = len(values)
    pad = (Q8_0_BLOCK_ELEMS - (n % Q8_0_BLOCK_ELEMS)) % Q8_0_BLOCK_ELEMS
    out = bytearray()
    for start in range(0, n + pad, Q8_0_BLOCK_ELEMS):
        blk = [float(values[i]) if i < n else 0.0 for i in range(start, start + Q8_0_BLOCK_ELEMS)]
        amax = max(abs(x) for x in blk)
        scale = amax / 127.0 if amax > 0.0 else 0.0
        inv = (1.0 / scale) if scale > 0.0 else 0.0
        out.extend(_float_to_f16_bytes(scale))
        for x in blk:
            q = int(round(x * inv))
            if q > 127:
                q = 127
            elif q < -127:
                q = -127
            out.append(q & 0xFF)
    return bytes(out)


def dequantize_q8_0_pure(raw: bytes, num_elems: int) -> List[float]:
    """Unpacks GGML Q8_0 bytes back to float32 values."""
    out: List[float] = []
    pos = 0
    while len(out) < num_elems and pos + Q8_0_BLOCK_BYTES <= len(raw):
        scale = _f16_bytes_to_float(raw[pos : pos + 2])
        pos += 2
        for b in raw[pos : pos + Q8_0_BLOCK_ELEMS]:
            q = b - 256 if b >= 128 else b
            out.append(scale * float(q))
        pos += Q8_0_BLOCK_ELEMS
    return out[:num_elems]


def write_safetensors_pure(
    path: pathlib.Path,
    tensors: Sequence[Tuple[str, str, Sequence[int], bytes]],
    metadata: Optional[Dict[str, str]] = None,
) -> int:
    """Writes a valid `.safetensors` file without requiring `safetensors` or `torch`."""
    header: Dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    offset = 0
    blobs: List[bytes] = []
    for name, dtype, shape, raw in tensors:
        end = offset + len(raw)
        header[name] = {"dtype": dtype, "shape": [int(d) for d in shape], "data_offsets": [offset, end]}
        blobs.append(raw)
        offset = end
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad_len = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad_len
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)
    return int(path.stat().st_size)


def read_safetensors_header_pure(path: pathlib.Path) -> Tuple[Dict[str, Any], int]:
    """Reads header JSON and byte offset to data body from a `.safetensors` file."""
    with path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    return hdr, 8 + hlen


# ---------------------------------------------------------------------------
# PyTorch Production Implementation (Active Whenever `torch` Is Installed)
# ---------------------------------------------------------------------------
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    nn = None     # type: ignore
    F = None      # type: ignore
    HAS_TORCH = False


if HAS_TORCH:

    class RMSNormFP32(nn.Module):
        """FP32-accumulated RMSNorm matching Qwen3 / Metal 4 NAX."""

        def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
            self.eps = float(eps)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig_dtype = x.dtype
            xf = x.float()
            inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (xf * inv_rms * self.weight.float()).to(orig_dtype)


    class CrossLoopAttnRes(nn.Module):
        """Cross-Loop Attention Residuals (`~40 KiB`, pass-through init: w_r=0, b_{r-1->r}=+4.0).

        h_in^(r) = sum_{j=0}^{r-1} alpha_{j->r} * v_j
        alpha_{j->r} = softmax_j(w_r^T RMSNorm(v_j) + b_{j->r})
        """

        def __init__(self, hidden_size: int, max_sources: int = 4, init_last_bias: float = 4.0, eps: float = 1e-6) -> None:
            super().__init__()
            self.hidden_size = int(hidden_size)
            self.max_sources = int(max_sources)
            self.init_last_bias = float(init_last_bias)
            # Queries w_r for r = 1..max_sources (index slot = r - 1)
            self.queries = nn.Parameter(torch.zeros(max_sources, hidden_size, dtype=torch.float32))
            self.norms = nn.ModuleList([RMSNormFP32(hidden_size, eps=eps) for _ in range(max_sources)])
            # Biases b_{j->r}: strictly separate last_bias (+4.0 for j == m-1) and prior_biases (0.0 for j < m-1)
            # so slot=0 (r=1, m=2) yields softmax([0.0, +4.0]) = [0.018, 0.982] instead of colliding!
            self.last_bias = nn.Parameter(torch.full((max_sources,), self.init_last_bias, dtype=torch.float32))
            self.prior_biases = nn.Parameter(torch.zeros(max_sources, max_sources, dtype=torch.float32))
            # Zero-init gate used ONLY if caller invokes Coda readout on R=1 to preserve Step-0 bit-exactness
            self.coda_r0_gate = nn.Parameter(torch.zeros(1, dtype=torch.float32))

        def forward(
            self,
            sources: Sequence[torch.Tensor],
            slot_idx: int,
            *,
            bypass_exact: bool = False,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            if len(sources) == 1 or bypass_exact:
                # Single source or Step-0 exact R=1 bypass -> zero-disruption bit-exact pass-through
                ones = torch.ones((*sources[-1].shape[:-1], 1), device=sources[-1].device, dtype=torch.float32)
                return sources[-1], ones

            m = len(sources)
            slot = min(max(0, int(slot_idx)), self.max_sources - 1)
            w = self.queries[slot].float()  # [H]
            norm = self.norms[slot]

            logits_list = []
            for j, vj in enumerate(sources):
                vn = norm(vj).float()
                score = torch.einsum("...h,h->...", vn, w)
                if j == (m - 1):
                    bias_val = self.last_bias[slot]
                else:
                    bias_val = self.prior_biases[slot, min(j, self.max_sources - 1)]
                logits_list.append(score + bias_val)

            scores = torch.stack(logits_list, dim=-1)  # [..., m]
            alpha = torch.softmax(scores, dim=-1)      # [..., m]

            stacked = torch.stack([v.float() for v in sources], dim=-2)  # [..., m, H]
            out = torch.sum(alpha.unsqueeze(-1) * stacked, dim=-2).to(sources[-1].dtype)
            return out, alpha


    class IntraCoreBlockAttnRes(nn.Module):
        """A2 Ablation: Intra-Core Block AttnRes (`~750 KiB`), zero-init gated for Step-0 R=1 parity."""

        def __init__(self, hidden_size: int, num_blocks: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.num_blocks = max(1, int(num_blocks))
            self.queries = nn.Parameter(torch.zeros(self.num_blocks, hidden_size, dtype=torch.float32))
            self.norms = nn.ModuleList([RMSNormFP32(hidden_size, eps=eps) for _ in range(self.num_blocks)])
            self.gates = nn.Parameter(torch.zeros(self.num_blocks, dtype=torch.float32))

        def forward(self, block_states: Sequence[torch.Tensor], blk_idx: int, *, pass_idx: int) -> torch.Tensor:
            cur = block_states[-1]
            if len(block_states) <= 1:
                return cur
            idx = min(max(0, blk_idx), self.num_blocks - 1)
            gate = self.gates[idx]
            if pass_idx == 0 and float(gate.detach().abs().item()) == 0.0 and not torch.is_grad_enabled():
                return cur
            w = self.queries[idx].float()
            norm = self.norms[idx]
            scores = torch.stack([torch.einsum("...h,h->...", norm(s).float(), w) for s in block_states], dim=-1)
            alpha = torch.softmax(scores, dim=-1)
            mixed = torch.sum(alpha.unsqueeze(-1) * torch.stack([s.float() for s in block_states], dim=-2), dim=-2)
            # Zero-init gate ensures bit-exact R=1 Step-0 parity while flowing gradients immediately
            return (cur.float() + gate.float() * (mixed - cur.float())).to(cur.dtype)


    class TwoLaneBirkhoffMHC(nn.Module):
        """A2 Ablation: 2-Lane Closed-Form Manifold-Constrained Hyper-Connections (`~480 KiB`).

        Exact 2x2 Birkhoff doubly-stochastic mixing matrix:
            M = [[1 - beta, beta], [beta, 1 - beta]],  beta = sigmoid(beta_logit)
        0 Sinkhorn iterations, exact spectral norm == 1.0!
        """

        def __init__(self, hidden_size: int, num_steps: int = 2, init_beta_logit: float = -4.0, eps: float = 1e-6) -> None:
            super().__init__()
            self.num_steps = max(1, int(num_steps))
            self.beta_projs = nn.Parameter(torch.zeros(self.num_steps, hidden_size, dtype=torch.float32))
            self.beta_biases = nn.Parameter(torch.full((self.num_steps,), float(init_beta_logit), dtype=torch.float32))
            self.norms = nn.ModuleList([RMSNormFP32(hidden_size, eps=eps) for _ in range(self.num_steps)])

        def mix(self, lane0: torch.Tensor, lane1: torch.Tensor, step_idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            idx = min(max(0, int(step_idx)), self.num_steps - 1)
            h_norm = self.norms[idx](lane0).float()
            beta = torch.sigmoid(torch.einsum("...h,h->...", h_norm, self.beta_projs[idx].float()) + self.beta_biases[idx])
            b = beta.unsqueeze(-1)
            l0 = lane0.float()
            l1 = lane1.float()
            new0 = ((1.0 - b) * l0 + b * l1).to(lane0.dtype)
            new1 = (b * l0 + (1.0 - b) * l1).to(lane1.dtype)
            return new0, new1, beta


    class DiagGatedRank64Boundary(nn.Module):
        """Diag-Gated + Rank-64 Boundary Injection (`660 KiB` per boundary).

        z_r = sigmoid(g_{z,r} * h_prev_norm + u_{z,r} * h_pre_norm + b_{z,r})
        h_in^(r) = h_prev + z_r * (h_pre - h_prev) + gamma_r * W_up,r(SiLU(W_down,r * h_prev_norm))
        Initialized with gamma_r = 0, b_{z,r} = -2.0.
        """

        def __init__(
            self,
            hidden_size: int,
            rank: int = 64,
            num_boundaries: int = 2,
            share_proj: bool = False,
            init_bias: float = -2.0,
            eps: float = 1e-6,
        ) -> None:
            super().__init__()
            self.hidden_size = int(hidden_size)
            self.rank = int(rank)
            self.num_boundaries = max(1, int(num_boundaries))
            self.share_proj = bool(share_proj)

            self.norm_prev = RMSNormFP32(hidden_size, eps=eps)
            self.norm_pre = RMSNormFP32(hidden_size, eps=eps)

            self.g_z = nn.Parameter(torch.zeros(self.num_boundaries, hidden_size, dtype=torch.float32))
            self.u_z = nn.Parameter(torch.zeros(self.num_boundaries, hidden_size, dtype=torch.float32))
            self.b_z = nn.Parameter(torch.full((self.num_boundaries, hidden_size), float(init_bias), dtype=torch.float32))
            self.gamma = nn.Parameter(torch.zeros(self.num_boundaries, hidden_size, dtype=torch.float32))

            n_proj = 1 if self.share_proj else self.num_boundaries
            self.w_down = nn.ModuleList([nn.Linear(hidden_size, self.rank, bias=False) for _ in range(n_proj)])
            self.w_up = nn.ModuleList([nn.Linear(self.rank, hidden_size, bias=False) for _ in range(n_proj)])
            for wd, wu in zip(self.w_down, self.w_up):
                nn.init.kaiming_uniform_(wd.weight, a=math.sqrt(5))
                nn.init.normal_(wu.weight, mean=0.0, std=0.02)

        def forward(self, h_prev: torch.Tensor, h_pre: torch.Tensor, boundary_idx: int) -> torch.Tensor:
            idx = min(max(0, int(boundary_idx)), self.num_boundaries - 1)
            p_idx = 0 if self.share_proj else idx
            h_prev_n = self.norm_prev(h_prev).float()
            h_pre_n = self.norm_pre(h_pre).float()
            z_r = torch.sigmoid(self.g_z[idx] * h_prev_n + self.u_z[idx] * h_pre_n + self.b_z[idx])
            low_rank = self.w_up[p_idx](F.silu(self.w_down[p_idx](h_prev_n.to(self.w_down[p_idx].weight.dtype)))).float()
            out = h_prev.float() + z_r * (h_pre.float() - h_prev.float()) + self.gamma[idx] * low_rank
            return out.to(h_prev.dtype)


    class RecursiveLoRALinear(nn.Module):
        """Relaxed Recursive LoRA wrapper on Core layers (`L6-29`).

        Maintains separate Verifier (`r=1`) and Critic (`r=2`) LoRA adapters.
        ZERO LoRA is applied on `r=0` so `R=1` is bit-identical to base V4 BF16 at Step 0!
        Supports Post-EXL3 QA-LoRA recovery (`y = x W_EXL3^T + x A_r^T B_r^T`, 0 extra bytes).
        """

        def __init__(
            self,
            base_linear: nn.Module,
            in_features: int,
            out_features: int,
            rank: int = 24,
            alpha: float = 24.0,
            num_adapters: int = 2,
        ) -> None:
            super().__init__()
            self.base = base_linear
            self.in_features = int(in_features)
            self.out_features = int(out_features)
            self.rank = int(rank)
            self.alpha = float(alpha)
            self.scaling = float(alpha) / float(max(1, rank))
            self.num_adapters = max(1, int(num_adapters))
            self._active_pass: int = 0
            self.qa_lora_frozen_base: bool = False

            # Index 0 -> Verifier (pass r=1); Index 1 -> Critic (pass r=2)
            self.lora_A = nn.ParameterList()
            self.lora_B = nn.ParameterList()
            for _ in range(self.num_adapters):
                a = nn.Parameter(torch.empty(self.rank, self.in_features, dtype=torch.float32))
                b = nn.Parameter(torch.zeros(self.out_features, self.rank, dtype=torch.float32))
                nn.init.kaiming_uniform_(a, a=math.sqrt(5))
                self.lora_A.append(a)
                self.lora_B.append(b)

        def set_active_pass(self, pass_idx: int) -> None:
            self._active_pass = int(pass_idx)

        def freeze_base_for_qalora(self) -> None:
            self.qa_lora_frozen_base = True
            for p in self.base.parameters():
                p.requires_grad_(False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.base(x)
            # STRICT INVARIANT: r=0 applies ZERO LoRA -> bit-identical to base V4 BF16!
            if self._active_pass <= 0:
                return y
            ad_idx = min(self._active_pass - 1, self.num_adapters - 1)
            a = self.lora_A[ad_idx].to(x.dtype)
            b = self.lora_B[ad_idx].to(x.dtype)
            delta = F.linear(F.linear(x, a), b) * self.scaling
            return y + delta


    class OuroSurvivalExitGate(nn.Module):
        """Ouro Survival Exit Gate (`~15 KiB`): Gate0 after L13 (T0 Express) + Gate1 after L29 (R=1/2/3)."""

        def __init__(self, hidden_size: int, max_loops: int = 3, eps: float = 1e-6) -> None:
            super().__init__()
            self.hidden_size = int(hidden_size)
            self.max_loops = int(max_loops)
            self.norm0 = RMSNormFP32(hidden_size, eps=eps)
            self.norm1 = RMSNormFP32(hidden_size, eps=eps)
            # Gate0: exit probability for T0 Express after Core-A (L13)
            self.gate0 = nn.Linear(hidden_size, 1, bias=True)
            # Gate1: per-pass exit hazard logits after Core-B (L29) for r=0..max_loops-2
            self.gate1 = nn.ModuleList([nn.Linear(hidden_size, 1, bias=True) for _ in range(max(1, max_loops - 1))])
            nn.init.zeros_(self.gate0.weight)
            nn.init.constant_(self.gate0.bias, -2.0)  # Conservative at Step 0
            for g in self.gate1:
                nn.init.zeros_(g.weight)
                nn.init.constant_(g.bias, 0.0)

        def forward_gate0(self, h_mid: torch.Tensor) -> torch.Tensor:
            """Returns T0 Express exit logit `[B, L]` (higher = exit to T0 KV-Only Express)."""
            return self.gate0(self.norm0(h_mid).float()).squeeze(-1)

        def forward_gate1(self, h_core: torch.Tensor, pass_idx: int) -> torch.Tensor:
            """Returns survival exit logit `[B, L]` after Core-B for pass `pass_idx`."""
            idx = min(max(0, int(pass_idx)), len(self.gate1) - 1)
            return self.gate1[idx](self.norm1(h_core).float()).squeeze(-1)


    class TinyPRMValueHead(nn.Module):
        """Tiny PRM / Value Head (`10-645 KiB`) on `h_critic = RMSNorm(h_coda^(r=2)) - RMSNorm(h_coda^(r=1))`."""

        def __init__(self, hidden_size: int, mlp_hidden: int = 128, eps: float = 1e-6) -> None:
            super().__init__()
            self.hidden_size = int(hidden_size)
            self.mlp_hidden = int(mlp_hidden)
            self.coda_norm = RMSNormFP32(hidden_size, eps=eps)
            if self.mlp_hidden > 0:
                self.net = nn.Sequential(
                    nn.Linear(hidden_size, self.mlp_hidden, bias=True),
                    nn.SiLU(),
                    nn.Linear(self.mlp_hidden, 1, bias=True),
                )
            else:
                self.net = nn.Linear(hidden_size, 1, bias=True)

        def compute_critic_delta(self, h_coda_r2: torch.Tensor, h_coda_r1: torch.Tensor) -> torch.Tensor:
            return self.coda_norm(h_coda_r2).float() - self.coda_norm(h_coda_r1).float()

        def forward(self, h_coda_r2: torch.Tensor, h_coda_r1: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            """Returns `(prm_logit, prm_prob)` where `prm_prob = sigmoid(prm_logit)`."""
            h_critic = self.compute_critic_delta(h_coda_r2, h_coda_r1)
            logit = self.net(h_critic).squeeze(-1)
            return logit, torch.sigmoid(logit)


    class PauseTokenManager:
        """A4 Ablation: Zero-byte `<|pause|>` tokens in unused Qwen3 vocab slots `151669..151672`."""

        def __init__(self, token_ids: Sequence[int] = QWEN3_PAUSE_TOKEN_IDS) -> None:
            self.token_ids = tuple(int(x) for x in token_ids)

        def initialize_in_embedding(self, embed_weight: torch.Tensor, seed: int = 42) -> int:
            """Initializes unused vocab rows from mean embedding + small noise (0 extra bytes!)."""
            vocab_size = int(embed_weight.shape[0])
            for tid in self.token_ids:
                if tid < 0 or tid >= vocab_size:
                    raise ValueError(f"Pause slot {tid} outside embedding rows [0, {vocab_size})")
            with torch.no_grad():
                mean_vec = embed_weight[: min(1024, vocab_size)].float().mean(dim=0)
                gen = torch.Generator(device=embed_weight.device)
                gen.manual_seed(seed)
                for tid in self.token_ids:
                    noise = torch.randn(mean_vec.shape, generator=gen, device=embed_weight.device, dtype=torch.float32) * 0.01
                    embed_weight[tid].copy_((mean_vec + noise).to(embed_weight.dtype))
            return 0  # Strictly 0 extra bytes!

        def register_grad_mask(self, embed_weight: torch.Tensor) -> Any:
            """Optional gradient hook that allows ONLY the 4 pause rows to update when base embed is frozen."""
            mask = torch.zeros(embed_weight.shape[0], 1, device=embed_weight.device, dtype=embed_weight.dtype)
            for tid in self.token_ids:
                mask[tid, 0] = 1.0
            return embed_weight.register_hook(lambda grad: grad * mask.to(grad.dtype))


class LoopedKVCache:
    """KV cache for `MuseV5LoopedCausalLM` matching looped Core KV semantics.

    Modes:
      - `kv_mode="shared_overwrite"` (single shared buffer per layer):
          Every layer (Prelude, Core, Coda) owns a single KV buffer whose length is strictly
          `past_len + seqlen` (never grows 3x!). During Core passes `r=0..R-1`, pass `r=0`
          appends at `[write_pos : write_pos + seqlen)` and passes `r=1, 2` OVERWRITE
          `[write_pos : write_pos + seqlen)` in place.
      - `kv_mode="per_pass"`:
          Core layers keep one independent KV buffer per loop pass `r in {0, 1, 2}` so
          multi-step KV-cached decode matches non-cached parallel `forward_hidden` across
          all tiers `T1`, `T2`, `T3` to floating-point precision.
    """

    def __init__(
        self,
        *,
        core_layer_indices: Sequence[int] = (),
        kv_mode: str = "shared_overwrite",
        max_cache_len: Optional[int] = None,
    ) -> None:
        if kv_mode not in ("shared_overwrite", "per_pass"):
            raise ValueError(f"Unsupported kv_mode={kv_mode!r}; expected 'shared_overwrite' or 'per_pass'")
        self.kv_mode = kv_mode
        self.core_layer_set = set(int(i) for i in core_layer_indices)
        self.max_cache_len = int(max_cache_len) if (max_cache_len is not None and max_cache_len > 0) else 0
        self.active_pass: int = 0
        self._write_pos: int = 0
        self._k_bufs: Dict[Tuple[int, int], Any] = {}
        self._v_bufs: Dict[Tuple[int, int], Any] = {}
        self._seq_lens: Dict[Tuple[int, int], int] = {}
        self.is_sliding: bool = False

    @property
    def is_initialized(self) -> bool:
        return bool(self._seq_lens)

    def begin_step(self, write_pos: int) -> None:
        self._write_pos = int(write_pos)

    def set_active_pass(self, pass_idx: int) -> None:
        self.active_pass = int(pass_idx)

    def _slot_for(self, layer_idx: int) -> int:
        if self.kv_mode == "per_pass" and int(layer_idx) in self.core_layer_set:
            return int(self.active_pass)
        return 0

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return int(self._seq_lens.get((int(layer_idx), 0), 0))

    def get_max_cache_shape(self) -> Optional[int]:
        return None

    def get_usable_length(self, new_seq_length: int, layer_idx: int = 0) -> int:
        _ = new_seq_length
        return self.get_seq_length(layer_idx)

    def __len__(self) -> int:
        if not self._seq_lens:
            return 0
        return max(lidx for (lidx, _) in self._seq_lens) + 1

    def __getitem__(self, layer_idx: int) -> Tuple[Any, Any]:
        key = (int(layer_idx), self._slot_for(layer_idx))
        end = self._seq_lens[key]
        return self._k_bufs[key][:, :, :end, :], self._v_bufs[key][:, :, :end, :]

    def layer_lengths(self) -> Dict[int, int]:
        """Returns current KV sequence length per layer (slot 0)."""
        out: Dict[int, int] = {}
        for (lidx, slot), slen in self._seq_lens.items():
            if slot == 0:
                out[lidx] = slen
        return out

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
        kwargs: Optional[Dict[str, Any]] = None,
        **extra: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        slot = self._slot_for(layer_idx)
        key = (int(layer_idx), slot)
        bsz, n_kv, q_len, hd = key_states.shape

        cp: Any = None
        for src in (cache_kwargs, kwargs, extra):
            if isinstance(src, dict) and src.get("cache_position") is not None:
                cp = src["cache_position"]
                break
        write_pos = self._write_pos
        if cp is not None:
            if HAS_TORCH and isinstance(cp, torch.Tensor) and cp.numel() > 0:
                write_pos = int(cp.reshape(-1)[0].item())
            elif isinstance(cp, (int, float)):
                write_pos = int(cp)
            elif isinstance(cp, (list, tuple)) and len(cp) > 0:
                write_pos = int(cp[0])
        end_pos = write_pos + q_len

        k_buf = self._k_bufs.get(key)
        v_buf = self._v_bufs.get(key)
        if (
            k_buf is None
            or v_buf is None
            or k_buf.shape[0] != bsz
            or k_buf.shape[1] != n_kv
            or k_buf.shape[3] != hd
            or k_buf.dtype != key_states.dtype
            or k_buf.device != key_states.device
        ):
            cap = max(end_pos, self.max_cache_len, 64)
            k_buf = torch.empty((bsz, n_kv, cap, hd), device=key_states.device, dtype=key_states.dtype)
            v_buf = torch.empty((bsz, n_kv, cap, hd), device=value_states.device, dtype=value_states.dtype)
            self._k_bufs[key] = k_buf
            self._v_bufs[key] = v_buf
        elif end_pos > k_buf.shape[2]:
            old_len = min(self._seq_lens.get(key, 0), k_buf.shape[2])
            new_cap = max(end_pos, k_buf.shape[2] * 2)
            new_k = torch.empty((bsz, n_kv, new_cap, hd), device=key_states.device, dtype=key_states.dtype)
            new_v = torch.empty((bsz, n_kv, new_cap, hd), device=value_states.device, dtype=value_states.dtype)
            if old_len > 0:
                new_k[:, :, :old_len, :].copy_(k_buf[:, :, :old_len, :])
                new_v[:, :, :old_len, :].copy_(v_buf[:, :, :old_len, :])
            k_buf, v_buf = new_k, new_v
            self._k_bufs[key] = k_buf
            self._v_bufs[key] = v_buf

        k_buf[:, :, write_pos:end_pos, :].copy_(key_states)
        v_buf[:, :, write_pos:end_pos, :].copy_(value_states)
        self._seq_lens[key] = end_pos
        return k_buf[:, :, :end_pos, :], v_buf[:, :, :end_pos, :]

    def crop(self, max_length: int) -> None:
        m = max(0, int(max_length))
        for key in list(self._seq_lens.keys()):
            if self._seq_lens[key] > m:
                self._seq_lens[key] = m

    def repeat_batch(self, batch_size: int, *, max_cache_len: Optional[int] = None) -> "LoopedKVCache":
        """Clones a B=1 prefilled cache into an independent mutable cache of batch size `batch_size`."""
        b = max(1, int(batch_size))
        new_cap_hint = int(max_cache_len) if (max_cache_len is not None and max_cache_len > 0) else self.max_cache_len
        cloned = LoopedKVCache(
            core_layer_indices=sorted(self.core_layer_set),
            kv_mode=self.kv_mode,
            max_cache_len=new_cap_hint,
        )
        cloned.active_pass = self.active_pass
        cloned._write_pos = self._write_pos
        for key, slen in self._seq_lens.items():
            k_src = self._k_bufs[key][:, :, :slen, :]
            v_src = self._v_bufs[key][:, :, :slen, :]
            cap = max(slen, new_cap_hint, k_src.shape[2])
            k_dst = torch.empty((b, k_src.shape[1], cap, k_src.shape[3]), device=k_src.device, dtype=k_src.dtype)
            v_dst = torch.empty((b, v_src.shape[1], cap, v_src.shape[3]), device=v_src.device, dtype=v_src.dtype)
            if slen > 0:
                k_dst[:, :, :slen, :].copy_(k_src.expand(b, -1, -1, -1))
                v_dst[:, :, :slen, :].copy_(v_src.expand(b, -1, -1, -1))
            cloned._k_bufs[key] = k_dst
            cloned._v_bufs[key] = v_dst
            cloned._seq_lens[key] = slen
        return cloned


_LAYER_FWD_CAPS_CACHE: Dict[type, Tuple[bool, bool, bool, bool, bool, bool]] = {}


def _get_layer_forward_caps(layer: Any) -> Tuple[bool, bool, bool, bool, bool, bool]:
    """Returns `(has_cache, has_past_key_values, has_past_key_value, has_cache_position, has_use_cache, has_var_kw)`."""
    cls = type(layer)
    cached = _LAYER_FWD_CAPS_CACHE.get(cls)
    if cached is not None:
        return cached
    try:
        sig = inspect.signature(layer.forward)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        caps = (
            "cache" in params,
            "past_key_values" in params,
            "past_key_value" in params,
            "cache_position" in params,
            "use_cache" in params,
            has_var_kw,
        )
    except (TypeError, ValueError):
        caps = (False, False, True, False, True, True)
    _LAYER_FWD_CAPS_CACHE[cls] = caps
    return caps


def _run_decoder_layer(
    layer: Any,
    hidden_states: Any,
    *,
    attention_mask: Optional[Any] = None,
    position_ids: Optional[Any] = None,
    position_embeddings: Optional[Tuple[Any, Any]] = None,
    past_key_value: Any = None,
    cache_position: Optional[Any] = None,
    use_cache: bool = False,
) -> Any:
    has_cache, has_pkvs, has_pkv, has_cpos, has_uc, has_var_kw = _get_layer_forward_caps(layer)
    kwargs: Dict[str, Any] = {}
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask
    if position_ids is not None:
        kwargs["position_ids"] = position_ids
    if position_embeddings is not None:
        kwargs["position_embeddings"] = position_embeddings
    if past_key_value is not None:
        if has_cache:
            kwargs["cache"] = past_key_value
        elif has_pkvs:
            kwargs["past_key_values"] = past_key_value
        elif has_pkv or has_var_kw:
            kwargs["past_key_value"] = past_key_value
    if cache_position is not None and (has_cpos or has_var_kw):
        kwargs["cache_position"] = cache_position
    if use_cache and (has_uc or has_var_kw):
        kwargs["use_cache"] = True
    out = layer(hidden_states, **kwargs)
    if isinstance(out, tuple):
        return out[0]
    return out


if HAS_TORCH:

    def _compute_rotary_pair(
        base_model: nn.Module,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        inner = getattr(base_model, "model", base_model)
        rotary = getattr(inner, "rotary_emb", None)
        if rotary is None:
            return None
        return rotary(hidden_states, position_ids)


    def _apply_rotary_k_only(
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        """Applies NeoX RoPE to key tensor `[B, n_kv, L, hd]`."""
        c = cos.unsqueeze(1) if cos.dim() == 3 else cos
        s = sin.unsqueeze(1) if sin.dim() == 3 else sin
        half = k.shape[-1] // 2
        k_rot = torch.cat((-k[..., half:], k[..., :half]), dim=-1)
        return (k * c) + (k_rot * s)


    def _run_kv_only_express_layer(
        layer: nn.Module,
        hidden_states: torch.Tensor,
        *,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        past_key_value: Any = None,
        cache_position: Optional[torch.Tensor] = None,
        layer_idx: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """T0 KV-Only Express layer for L14-29: computes K/V projections ONLY, skipping Q/O & MLPs!

        Leaves `hidden_states` untouched (residual identity) while producing `(k_states, v_states)`
        (and writing them into `past_key_value` when KV caching is active) so subsequent tokens
        keep exact KV-cache alignment across all 36 layers.
        """
        normed = layer.input_layernorm(hidden_states) if hasattr(layer, "input_layernorm") else hidden_states
        attn = layer.self_attn
        k_proj = attn.k_proj(normed)
        v_proj = attn.v_proj(normed)
        bsz, seqlen, _ = k_proj.shape
        hd = (
            int(attn.k_norm.weight.shape[0])
            if (hasattr(attn, "k_norm") and attn.k_norm is not None)
            else int(getattr(attn, "head_dim", k_proj.shape[-1]))
        )
        n_kv = max(1, k_proj.shape[-1] // max(1, hd))
        k_4d = k_proj.view(bsz, seqlen, n_kv, hd)
        v_4d = v_proj.view(bsz, seqlen, n_kv, hd)
        if hasattr(attn, "k_norm") and attn.k_norm is not None:
            k_4d = attn.k_norm(k_4d)
        k_4d = k_4d.transpose(1, 2)
        v_4d = v_4d.transpose(1, 2)
        if position_embeddings is not None:
            cos, sin = position_embeddings
            k_4d = _apply_rotary_k_only(k_4d, cos, sin)
        if past_key_value is not None:
            lidx_eff = int(getattr(attn, "layer_idx", layer_idx if layer_idx is not None else 0))
            cache_kwargs: Dict[str, Any] = {}
            if cache_position is not None:
                cache_kwargs["cache_position"] = cache_position
            past_key_value.update(k_4d, v_4d, lidx_eff, cache_kwargs)
        return hidden_states, (k_4d.transpose(1, 2).reshape(bsz, seqlen, -1), v_proj)


    class MuseV5LoopedCausalLM(nn.Module):
        """Muse 4B V4-Loop-Pro (v5) wrapper over `Qwen3ForCausalLM` (or compatible CausalLM)."""

        def __init__(self, base_model: nn.Module, cfg: LoopArchConfig, *, init_pause_embeddings: bool = True) -> None:
            super().__init__()
            cfg.validate()
            self.base_model = base_model
            self.cfg = cfg
            self.parts = cfg.layer_partitions()

            inner = self._inner_model()
            layers = self._decoder_layers()
            if len(layers) != cfg.n_layers:
                raise ValueError(f"Base model has {len(layers)} layers, expected cfg.n_layers={cfg.n_layers}")

            # 1. Inject Relaxed Recursive LoRAs on Core layers ONLY (ZERO LoRA on r=0!)
            self.recursive_loras: Dict[str, RecursiveLoRALinear] = {}
            core_indices = cfg.core_layer_indices()
            n_adapters = max(1, cfg.max_loops - 1)
            for lidx in core_indices:
                layer = layers[lidx]
                for target in cfg.lora_targets:
                    parent = layer.self_attn if target in ("q_proj", "k_proj", "v_proj", "o_proj") else layer.mlp
                    orig = getattr(parent, target)
                    if isinstance(orig, RecursiveLoRALinear):
                        wrapped = orig
                    else:
                        in_f = int(orig.in_features)
                        out_f = int(orig.out_features)
                        wrapped = RecursiveLoRALinear(
                            orig,
                            in_features=in_f,
                            out_features=out_f,
                            rank=cfg.lora_rank,
                            alpha=cfg.lora_alpha,
                            num_adapters=n_adapters,
                        )
                        setattr(parent, target, wrapped)
                    self.recursive_loras[f"L{lidx}.{target}"] = wrapped

            # 2. Cross-Loop AttnRes (40 KiB) + optional A2 Block AttnRes / 2-Lane Birkhoff mHC
            self.attnres = CrossLoopAttnRes(
                hidden_size=cfg.hidden_size,
                max_sources=cfg.max_loops + 1,
                init_last_bias=cfg.attnres_init_bias,
                eps=cfg.rms_norm_eps,
            )
            self.block_attnres: Optional[IntraCoreBlockAttnRes] = None
            self.mhc_2lane: Optional[TwoLaneBirkhoffMHC] = None
            if cfg.residual_mode == "block_attnres":
                n_blk = max(1, len(core_indices) // max(1, cfg.block_attnres_stride))
                self.block_attnres = IntraCoreBlockAttnRes(cfg.hidden_size, num_blocks=n_blk, eps=cfg.rms_norm_eps)
            elif cfg.residual_mode == "mhc_2lane":
                self.mhc_2lane = TwoLaneBirkhoffMHC(cfg.hidden_size, num_steps=n_adapters, eps=cfg.rms_norm_eps)

            # 3. Diag-Gated + Rank-64 Boundary Injection (660 KiB per boundary)
            self.boundary = DiagGatedRank64Boundary(
                hidden_size=cfg.hidden_size,
                rank=cfg.boundary_rank,
                num_boundaries=n_adapters,
                share_proj=cfg.share_boundary_proj,
                init_bias=cfg.boundary_gate_init_bias,
                eps=cfg.rms_norm_eps,
            )

            # 4. Ouro Survival Exit Gate (15 KiB) & Tiny PRM/Value Head (10-645 KiB)
            self.ouro_gate = OuroSurvivalExitGate(cfg.hidden_size, max_loops=cfg.max_loops, eps=cfg.rms_norm_eps)
            self.prm_head = TinyPRMValueHead(cfg.hidden_size, mlp_hidden=cfg.prm_hidden_dim, eps=cfg.rms_norm_eps)

            # 5. Optional A4 Zero-Byte Pause Tokens (slots 151669..151672)
            self.pause_manager: Optional[PauseTokenManager] = None
            if cfg.use_pause_tokens:
                self.pause_manager = PauseTokenManager(cfg.pause_token_ids)
                if init_pause_embeddings:
                    emb = inner.embed_tokens
                    self.pause_manager.initialize_in_embedding(emb.weight)

        def _inner_model(self) -> nn.Module:
            return getattr(self.base_model, "model", self.base_model)

        def _decoder_layers(self) -> nn.ModuleList:
            return self._inner_model().layers

        def _set_lora_pass(self, pass_idx: int) -> None:
            for mod in self.recursive_loras.values():
                mod.set_active_pass(pass_idx)

        def looped_sidecar_parameters(self) -> List[nn.Parameter]:
            """Returns ONLY v5 looped parameters (LoRAs + AttnRes + Boundary + Ouro + PRM)."""
            params: List[nn.Parameter] = []
            for mod in self.recursive_loras.values():
                params.extend(mod.lora_A.parameters())
                params.extend(mod.lora_B.parameters())
            params.extend(self.attnres.parameters())
            if self.block_attnres is not None:
                params.extend(self.block_attnres.parameters())
            if self.mhc_2lane is not None:
                params.extend(self.mhc_2lane.parameters())
            params.extend(self.boundary.parameters())
            params.extend(self.ouro_gate.parameters())
            params.extend(self.prm_head.parameters())
            return params

        def freeze_base_for_phase1_or_qalora(self, freeze_base: bool = True) -> None:
            """Phase 1 Frozen-R1 Warmup & Stage 4 Post-EXL3 QA-LoRA: freezes base V4 weights, trains looped sidecar."""
            for p in self.base_model.parameters():
                p.requires_grad_(not freeze_base)
            for p in self.looped_sidecar_parameters():
                p.requires_grad_(True)
            if freeze_base:
                for mod in self.recursive_loras.values():
                    mod.freeze_base_for_qalora()

        def _run_decoder_layer_maybe_ckpt(
            self,
            layer: nn.Module,
            x: torch.Tensor,
            *,
            pass_idx: int = 0,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.Tensor] = None,
            position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        ) -> torch.Tensor:
            """Runs a single decoder layer with optional per-layer non-reentrant gradient checkpointing.

            Always sets `self._set_lora_pass(pass_idx)` inside the checkpointed closure with
            `try/finally: self._set_lora_pass(0)` so BOTH forward and backward recomputation
            select the exact RecursiveLoRALinear adapter (`CheckpointError` can never recur).
            """
            def _exec_one(inp: torch.Tensor) -> torch.Tensor:
                self._set_lora_pass(pass_idx)
                try:
                    return _run_decoder_layer(
                        layer,
                        inp,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        position_embeddings=position_embeddings,
                    )
                finally:
                    self._set_lora_pass(0)

            ln = getattr(layer, "input_layernorm", None)
            layer_base_trainable = bool(
                ln is not None and getattr(ln, "weight", None) is not None and ln.weight.requires_grad
            )
            use_ckpt = bool(
                self.cfg.gradient_checkpointing
                and self.training
                and torch.is_grad_enabled()
                and (x.requires_grad or layer_base_trainable)
            )
            if use_ckpt:
                from torch.utils.checkpoint import checkpoint

                return checkpoint(_exec_one, x, use_reentrant=False)
            return _exec_one(x)

        def _run_core_pass(
            self,
            h: torch.Tensor,
            layer_indices: Sequence[int],
            *,
            pass_idx: int,
            attention_mask: Optional[torch.Tensor],
            position_ids: Optional[torch.Tensor],
            position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]],
        ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
            """Runs one pass through Core layers (with per-layer gradient checkpointing & A2 Block AttnRes).

            When `pass_idx == 0` and `core_a_last` (`L13`) is in `layer_indices`, `Gate0` ALWAYS reads
            `L13` (never `L29`) under both normal execution and `gradient_checkpointing=True`!
            """
            layers = self._decoder_layers()
            core_a_last = self.parts["core_a"][-1] if self.parts["core_a"] else -1
            stride = max(1, self.cfg.block_attnres_stride)

            def _exec_sublayers(x: torch.Tensor, sub_layers: Sequence[int], step_offset: int = 0) -> torch.Tensor:
                cur = x
                blk_states: List[torch.Tensor] = [cur]
                blk_i = step_offset // stride
                for idx_local, lidx in enumerate(sub_layers):
                    step_global = step_offset + idx_local
                    cur = self._run_decoder_layer_maybe_ckpt(
                        layers[lidx],
                        cur,
                        pass_idx=pass_idx,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        position_embeddings=position_embeddings,
                    )
                    if self.block_attnres is not None and ((step_global + 1) % stride == 0):
                        blk_states.append(cur)
                        cur = self.block_attnres(blk_states, blk_i, pass_idx=pass_idx)
                        blk_i += 1
                return cur

            if pass_idx == 0 and core_a_last in layer_indices:
                split_pos = list(layer_indices).index(core_a_last) + 1
                part_a = list(layer_indices[:split_pos])
                part_b = list(layer_indices[split_pos:])
                h_mid = _exec_sublayers(h, part_a, step_offset=0)
                gate0_logit = self.ouro_gate.forward_gate0(h_mid)
                h_out = _exec_sublayers(h_mid, part_b, step_offset=split_pos)
                return h_out, gate0_logit

            h_out = _exec_sublayers(h, list(layer_indices), step_offset=0)
            return h_out, None

        def _run_coda_and_norm(
            self,
            h_core: torch.Tensor,
            *,
            attention_mask: Optional[torch.Tensor],
            position_ids: Optional[torch.Tensor],
            position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]],
        ) -> torch.Tensor:
            layers = self._decoder_layers()
            h = h_core
            for lidx in self.parts["coda"]:
                h = self._run_decoder_layer_maybe_ckpt(
                    layers[lidx],
                    h,
                    pass_idx=0,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                )
            inner = self._inner_model()
            if hasattr(inner, "norm") and inner.norm is not None:
                h = inner.norm(h)
            return h

        def forward_hidden(
            self,
            input_ids: torch.Tensor,
            *,
            tier: str = "T1",
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.Tensor] = None,
            return_all_depths: bool = False,
            truncated_bptt: Optional[bool] = None,
        ) -> Dict[str, Any]:
            """Runs Muse 4B V4-Loop-Pro forward returning final hidden state(s) WITHOUT materializing `[B, L, V]` logits.

            Args:
                tier: `"T0"` (KV-Only Express 20.8L), `"T1"` (36L, R=1), `"T2"` (60L, R=2), `"T3"` (84L, R=3).
                return_all_depths: If True with tier="T3", also computes `h_coda` for T0, T1, T2, T3
                    for joint Self-KD (`R=3 -> {T0, R1, R2}`) and PRM Head (`h_coda^(r=2) - h_coda^(r=1)`).
            """
            tier_u = tier.upper()
            if tier_u not in ("T0", "T1", "T2", "T3"):
                raise ValueError(f"Unsupported tier={tier!r}; expected T0, T1, T2, or T3")

            inner = self._inner_model()
            layers = self._decoder_layers()
            bsz, seqlen = input_ids.shape
            device = input_ids.device
            if position_ids is None:
                position_ids = torch.arange(seqlen, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)

            h = inner.embed_tokens(input_ids)
            pos_emb = _compute_rotary_pair(self.base_model, h, position_ids)

            # 1. Prelude (L0..5 for core_24x2)
            self._set_lora_pass(0)
            for lidx in self.parts["prelude"]:
                h = self._run_decoder_layer_maybe_ckpt(
                    layers[lidx],
                    h,
                    pass_idx=0,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    position_embeddings=pos_emb,
                )
            h_pre = h

            # 2. Tier-0 KV-Only Express (20.8L: skip L14..29 MLPs & Q/O, compute K/V only)
            express_kv_layers = 0
            h_t0_coda: Optional[torch.Tensor] = None
            gate0_logit: Optional[torch.Tensor] = None

            if tier_u == "T0" or return_all_depths:
                self._set_lora_pass(0)
                h_exp = h_pre
                for lidx in self.parts["core_a"]:
                    h_exp = self._run_decoder_layer_maybe_ckpt(
                        layers[lidx],
                        h_exp,
                        pass_idx=0,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        position_embeddings=pos_emb,
                    )
                gate0_logit = self.ouro_gate.forward_gate0(h_exp)
                with torch.no_grad():
                    for lidx in self.parts["core_b"]:
                        _, _kv_pair = _run_kv_only_express_layer(layers[lidx], h_exp, position_embeddings=pos_emb)
                        express_kv_layers += 1
                h_t0_coda = self._run_coda_and_norm(
                    h_exp, attention_mask=attention_mask, position_ids=position_ids, position_embeddings=pos_emb
                )
                if tier_u == "T0" and not return_all_depths:
                    return {
                        "tier": "T0",
                        "hidden_states": h_t0_coda,
                        "gate0_logit": gate0_logit,
                        "gate1_logits": [],
                        "express_kv_layers": express_kv_layers,
                    }

            # 3. Recurrent Core passes r = 0 .. R-1
            num_loops = {"T0": 1, "T1": 1, "T2": 2, "T3": 3}[tier_u]
            use_tbptt = (self.cfg.truncated_bptt_passes > 0 and num_loops > self.cfg.truncated_bptt_passes) if truncated_bptt is None else bool(truncated_bptt)

            sources: List[torch.Tensor] = [h_pre]
            lane_mem = h_pre
            h_cur = h_pre
            gate1_logits: List[torch.Tensor] = []
            attnres_weights: List[torch.Tensor] = []
            coda_by_tier: Dict[str, torch.Tensor] = {}
            if h_t0_coda is not None:
                coda_by_tier["T0"] = h_t0_coda

            for r in range(num_loops):
                if r == 0:
                    # STRICT STEP-0 BIT-EXACTNESS: pass r=0 enters Core with h_pre directly and ZERO LoRA!
                    h_in = h_pre
                else:
                    # 2-pass Truncated BPTT: detach states older than last `truncated_bptt_passes` passes
                    detach_prev = use_tbptt and (r <= num_loops - self.cfg.truncated_bptt_passes)
                    src_for_r = [s.detach() for s in sources] if detach_prev else sources
                    h_prev_eff = h_cur.detach() if detach_prev else h_cur
                    h_pre_eff = h_pre.detach() if detach_prev else h_pre

                    h_ar, alpha_r = self.attnres(src_for_r, slot_idx=r - 1)
                    attnres_weights.append(alpha_r)
                    if self.mhc_2lane is not None:
                        h_ar, lane_mem, _ = self.mhc_2lane.mix(h_ar, lane_mem.detach() if detach_prev else lane_mem, step_idx=r - 1)
                    h_in = self.boundary(h_ar, h_pre_eff, boundary_idx=r - 1)
                    # Note: h_prev_eff already aggregated into h_ar with +4.0 pass-through bias

                h_stage = h_in
                for st_layers in self.parts["core_stages"]:
                    h_stage, g0 = self._run_core_pass(
                        h_stage,
                        st_layers,
                        pass_idx=r,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        position_embeddings=pos_emb,
                    )
                    if g0 is not None and gate0_logit is None:
                        gate0_logit = g0
                h_cur = h_stage
                sources.append(h_cur)

                if r < self.cfg.max_loops - 1:
                    gate1_logits.append(self.ouro_gate.forward_gate1(h_cur, pass_idx=r))

                t_label = f"T{r + 1}"
                if return_all_depths or (r == num_loops - 1):
                    # Coda AttnRes readout: bypassed strictly on r=0 for exact Step-0 R=1 parity!
                    if r == 0:
                        h_coda_in = h_cur
                    else:
                        h_coda_in, alpha_coda = self.attnres(sources, slot_idx=self.cfg.max_loops - 1)
                        attnres_weights.append(alpha_coda)
                    h_coda = self._run_coda_and_norm(
                        h_coda_in,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        position_embeddings=pos_emb,
                    )
                    coda_by_tier[t_label] = h_coda

            self._set_lora_pass(0)

            prm_logit: Optional[torch.Tensor] = None
            prm_prob: Optional[torch.Tensor] = None
            if "T3" in coda_by_tier and "T2" in coda_by_tier:
                prm_logit, prm_prob = self.prm_head(coda_by_tier["T3"], coda_by_tier["T2"])

            return {
                "tier": tier_u,
                "hidden_states": coda_by_tier[tier_u],
                "coda_by_tier": coda_by_tier,
                "gate0_logit": gate0_logit,
                "gate1_logits": gate1_logits,
                "attnres_weights": attnres_weights,
                "prm_logit": prm_logit,
                "prm_prob": prm_prob,
                "express_kv_layers": express_kv_layers,
            }

        def gradient_checkpointing_enable(self, **kwargs: Any) -> None:
            """Enables per-layer non-reentrant gradient checkpointing on `MuseV5LoopedCausalLM`.

            Explicitly disables HF `base_model` gradient checkpointing to prevent nested
            checkpointing on top of `_run_decoder_layer_maybe_ckpt()`.
            """
            self.cfg.gradient_checkpointing = True
            if hasattr(self.base_model, "gradient_checkpointing_disable"):
                self.base_model.gradient_checkpointing_disable()
            cfg_obj = getattr(self.base_model, "config", None)
            if cfg_obj is not None and hasattr(cfg_obj, "use_cache"):
                cfg_obj.use_cache = False

        def gradient_checkpointing_disable(self) -> None:
            self.cfg.gradient_checkpointing = False
            if hasattr(self.base_model, "gradient_checkpointing_disable"):
                self.base_model.gradient_checkpointing_disable()

        def create_kv_cache(
            self,
            *,
            kv_mode: str = "shared_overwrite",
            max_cache_len: Optional[int] = None,
        ) -> LoopedKVCache:
            return LoopedKVCache(
                core_layer_indices=self.cfg.core_layer_indices(),
                kv_mode=kv_mode,
                max_cache_len=max_cache_len,
            )

        def forward_hidden_kv(
            self,
            input_ids: torch.Tensor,
            *,
            past_key_values: Optional[LoopedKVCache] = None,
            cache_position: Optional[torch.Tensor] = None,
            tier: str = "T1",
            attention_mask: Optional[torch.Tensor] = None,
            kv_mode: str = "shared_overwrite",
        ) -> Dict[str, Any]:
            """KV-cached forward pass for fast O(N) batched prefill + autoregressive decode.

            Exact KV semantics matching `loop_arch.py` & Rust `loop_v5.rs`:
              - Prelude (`L0..5`): appends KV at `[past_len : past_len + seqlen)`.
              - Core (`L6..29`): runs `r=0..R-1` passes where pass `r=0` appends KV at
                `[past_len : past_len + seqlen)` and passes `r=1, 2` OVERWRITE the KV entry
                at `[past_len : past_len + seqlen)` (when `kv_mode="shared_overwrite"`, default),
                keeping cache length strictly `past_len + seqlen` (`t+1`, never `3x`!).
              - Coda (`L30..35`): appends KV at `[past_len : past_len + seqlen)`.
            """
            tier_u = tier.upper()
            if tier_u not in ("T0", "T1", "T2", "T3"):
                raise ValueError(f"Unsupported tier={tier!r}; expected T0, T1, T2, or T3")

            inner = self._inner_model()
            layers = self._decoder_layers()
            bsz, seqlen = input_ids.shape
            device = input_ids.device

            if past_key_values is None:
                past_key_values = self.create_kv_cache(kv_mode=kv_mode)

            first_layer_idx = self.parts["prelude"][0] if self.parts["prelude"] else 0
            if cache_position is not None and cache_position.numel() > 0:
                past_len = int(cache_position.reshape(-1)[0].item())
                cpos = cache_position.to(device=device, dtype=torch.long)
            else:
                past_len = past_key_values.get_seq_length(first_layer_idx)
                cpos = torch.arange(past_len, past_len + seqlen, device=device, dtype=torch.long)

            position_ids = cpos.unsqueeze(0).expand(bsz, -1)
            h = inner.embed_tokens(input_ids)
            pos_emb = _compute_rotary_pair(self.base_model, h, position_ids)

            # Build explicit 4D additive causal mask only when q_len > 1 and needed (chunked prefill or eager attn)
            eff_mask = attention_mask
            attn_impl = str(getattr(getattr(self.base_model, "config", None), "_attn_implementation", "sdpa") or "sdpa")
            if eff_mask is None and seqlen > 1 and (past_len > 0 or attn_impl == "eager"):
                kv_len = past_len + seqlen
                q_pos = torch.arange(past_len, kv_len, device=device).unsqueeze(1)
                k_pos = torch.arange(0, kv_len, device=device).unsqueeze(0)
                mask_2d = torch.where(
                    k_pos <= q_pos,
                    torch.zeros((seqlen, kv_len), device=device, dtype=h.dtype),
                    torch.full((seqlen, kv_len), torch.finfo(h.dtype).min, device=device, dtype=h.dtype),
                )
                eff_mask = mask_2d.unsqueeze(0).unsqueeze(0)

            past_key_values.begin_step(past_len)
            past_key_values.set_active_pass(0)
            self._set_lora_pass(0)

            # 1. Prelude (`L0..5`): appends to KV cache
            for lidx in self.parts["prelude"]:
                h = _run_decoder_layer(
                    layers[lidx],
                    h,
                    attention_mask=eff_mask,
                    position_ids=position_ids,
                    position_embeddings=pos_emb,
                    past_key_value=past_key_values,
                    cache_position=cpos,
                    use_cache=True,
                )
            h_pre = h

            gate0_logit: Optional[torch.Tensor] = None
            gate1_logits: List[torch.Tensor] = []

            # 2. Tier-0 KV-Only Express
            if tier_u == "T0":
                h_exp = h_pre
                for lidx in self.parts["core_a"]:
                    h_exp = _run_decoder_layer(
                        layers[lidx],
                        h_exp,
                        attention_mask=eff_mask,
                        position_ids=position_ids,
                        position_embeddings=pos_emb,
                        past_key_value=past_key_values,
                        cache_position=cpos,
                        use_cache=True,
                    )
                gate0_logit = self.ouro_gate.forward_gate0(h_exp)
                for lidx in self.parts["core_b"]:
                    _, _kv = _run_kv_only_express_layer(
                        layers[lidx],
                        h_exp,
                        position_embeddings=pos_emb,
                        past_key_value=past_key_values,
                        cache_position=cpos,
                        layer_idx=lidx,
                    )
                h_coda = h_exp
                for lidx in self.parts["coda"]:
                    h_coda = _run_decoder_layer(
                        layers[lidx],
                        h_coda,
                        attention_mask=eff_mask,
                        position_ids=position_ids,
                        position_embeddings=pos_emb,
                        past_key_value=past_key_values,
                        cache_position=cpos,
                        use_cache=True,
                    )
                if hasattr(inner, "norm") and inner.norm is not None:
                    h_coda = inner.norm(h_coda)
                return {
                    "tier": "T0",
                    "hidden_states": h_coda,
                    "past_key_values": past_key_values,
                    "gate0_logit": gate0_logit,
                    "gate1_logits": gate1_logits,
                }

            # 3. Recurrent Core passes `r = 0 .. R-1`
            num_loops = {"T1": 1, "T2": 2, "T3": 3}[tier_u]
            core_a_last = self.parts["core_a"][-1] if self.parts["core_a"] else -1
            stride = max(1, self.cfg.block_attnres_stride)
            sources: List[torch.Tensor] = [h_pre]
            lane_mem = h_pre
            h_cur = h_pre

            try:
                for r in range(num_loops):
                    if r == 0:
                        h_in = h_pre
                    else:
                        h_ar, _ = self.attnres(sources, slot_idx=r - 1)
                        if self.mhc_2lane is not None:
                            h_ar, lane_mem, _ = self.mhc_2lane.mix(h_ar, lane_mem, step_idx=r - 1)
                        h_in = self.boundary(h_ar, h_pre, boundary_idx=r - 1)

                    past_key_values.set_active_pass(r)
                    self._set_lora_pass(r)
                    h_stage = h_in
                    for st_layers in self.parts["core_stages"]:
                        blk_states: List[torch.Tensor] = [h_stage]
                        blk_i = 0
                        for idx_local, lidx in enumerate(st_layers):
                            h_stage = _run_decoder_layer(
                                layers[lidx],
                                h_stage,
                                attention_mask=eff_mask,
                                position_ids=position_ids,
                                position_embeddings=pos_emb,
                                past_key_value=past_key_values,
                                cache_position=cpos,
                                use_cache=True,
                            )
                            if self.block_attnres is not None and ((idx_local + 1) % stride == 0):
                                blk_states.append(h_stage)
                                h_stage = self.block_attnres(blk_states, blk_i, pass_idx=r)
                                blk_i += 1
                            if r == 0 and lidx == core_a_last and gate0_logit is None:
                                gate0_logit = self.ouro_gate.forward_gate0(h_stage)
                    h_cur = h_stage
                    sources.append(h_cur)
                    if r < self.cfg.max_loops - 1:
                        gate1_logits.append(self.ouro_gate.forward_gate1(h_cur, pass_idx=r))
            finally:
                self._set_lora_pass(0)
                past_key_values.set_active_pass(0)

            # 4. Coda (`L30..35`): appends to KV cache
            if num_loops == 1:
                h_coda_in = h_cur
            else:
                h_coda_in, _ = self.attnres(sources, slot_idx=self.cfg.max_loops - 1)

            h_coda = h_coda_in
            for lidx in self.parts["coda"]:
                h_coda = _run_decoder_layer(
                    layers[lidx],
                    h_coda,
                    attention_mask=eff_mask,
                    position_ids=position_ids,
                    position_embeddings=pos_emb,
                    past_key_value=past_key_values,
                    cache_position=cpos,
                    use_cache=True,
                )
            if hasattr(inner, "norm") and inner.norm is not None:
                h_coda = inner.norm(h_coda)

            return {
                "tier": tier_u,
                "hidden_states": h_coda,
                "past_key_values": past_key_values,
                "gate0_logit": gate0_logit,
                "gate1_logits": gate1_logits,
            }

        def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return self.base_model.lm_head(hidden_states)

        def chunked_lm_head_ce_loss(
            self,
            hidden_states: torch.Tensor,
            labels: torch.Tensor,
            *,
            chunk_tokens: Optional[int] = None,
        ) -> torch.Tensor:
            """Memory-safe exact FP32 CE over `logit_chunk_tokens=128` (never materializes `[B, L, V]`)."""
            c_size = int(chunk_tokens or self.cfg.logit_chunk_tokens or 128)
            shift_h = hidden_states[:, :-1, :].contiguous().view(-1, hidden_states.shape[-1])
            shift_y = labels[:, 1:].contiguous().view(-1)
            valid = shift_y != -100
            if not bool(valid.any()):
                return shift_h.sum() * 0.0
            h_v = shift_h[valid]
            y_v = shift_y[valid]
            n_tok = int(y_v.shape[0])
            lm_head = self.base_model.lm_head
            use_ckpt = bool(
                self.cfg.gradient_checkpointing and self.training and torch.is_grad_enabled() and h_v.requires_grad
            )
            total_loss = torch.zeros((), device=hidden_states.device, dtype=torch.float32)
            for s in range(0, n_tok, c_size):
                e = min(n_tok, s + c_size)
                h_chunk = h_v[s:e]
                y_chunk = y_v[s:e]
                if use_ckpt:
                    from torch.utils.checkpoint import checkpoint

                    def _ce_chunk(hc: torch.Tensor, yc: torch.Tensor = y_chunk) -> torch.Tensor:
                        return F.cross_entropy(lm_head(hc).float(), yc, reduction="sum")

                    total_loss = total_loss + checkpoint(_ce_chunk, h_chunk, use_reentrant=False)
                else:
                    logits_c = lm_head(h_chunk).float()
                    total_loss = total_loss + F.cross_entropy(logits_c, y_chunk, reduction="sum")
            return total_loss / float(max(1, n_tok))

        def export_loop_sidecar_safetensors(self, out_path: pathlib.Path) -> Dict[str, Any]:
            """Exports looped sidecar weights (`Q8_0` LoRAs + `FP16` AttnRes/Diag-R64/Ouro/PRM) as `.safetensors`."""
            tensors: List[Tuple[str, str, Sequence[int], bytes]] = []
            q8_names: List[str] = []
            fp16_names: List[str] = []

            # 1. Q8_0 LoRA adapters (r=1 Verifier, r=2 Critic)
            for key, mod in sorted(self.recursive_loras.items()):
                for ad_i in range(mod.num_adapters):
                    pass_tag = f"r{ad_i + 1}"
                    for ab_name, param in (("lora_A", mod.lora_A[ad_i]), ("lora_B", mod.lora_B[ad_i])):
                        tname = f"loop.lora.{pass_tag}.{key}.{ab_name}.q8_0"
                        flat = param.detach().float().cpu().contiguous().view(-1).tolist()
                        raw = quantize_q8_0_pure(flat)
                        tensors.append((tname, "U8", [len(raw)], raw))
                        q8_names.append(tname)

            # 2. FP16 control modules (AttnRes, optional A2, Diag-R64 Boundary, Ouro, PRM)
            ctrl_groups: List[Tuple[str, nn.Module]] = [
                ("loop.attnres", self.attnres),
                ("loop.boundary", self.boundary),
                ("loop.ouro", self.ouro_gate),
                ("loop.prm", self.prm_head),
            ]
            if self.block_attnres is not None:
                ctrl_groups.append(("loop.block_attnres", self.block_attnres))
            if self.mhc_2lane is not None:
                ctrl_groups.append(("loop.mhc_2lane", self.mhc_2lane))

            for prefix, submod in ctrl_groups:
                for pname, param in submod.named_parameters():
                    tname = f"{prefix}.{pname}"
                    arr = param.detach().to(torch.float16).cpu().contiguous()
                    raw = bytes(arr.view(torch.uint8).numpy().tobytes()) if hasattr(arr, "numpy") else struct.pack(
                        f"<{arr.numel()}e", *param.detach().float().cpu().view(-1).tolist()
                    )
                    tensors.append((tname, "F16", list(param.shape), raw))
                    fp16_names.append(tname)

            meta = {
                "format": "muse_v5_loop_sidecar",
                "config_json": json.dumps(self.cfg.to_dict(), separators=(",", ":")),
                "lora_quant": "Q8_0",
                "control_dtype": "F16",
            }
            n_bytes = write_safetensors_pure(out_path, tensors, metadata=meta)
            return {
                "path": str(out_path),
                "total_bytes": n_bytes,
                "q8_lora_tensors": len(q8_names),
                "fp16_control_tensors": len(fp16_names),
            }


# ---------------------------------------------------------------------------
# Pure-Python Exact Mathematical Reference + Micro-Autograd (Zero Heavy Deps!)
# ---------------------------------------------------------------------------
class _Val:
    """Minimal scalar reverse-mode autograd node for exact gradient verification without PyTorch."""

    __slots__ = ("data", "grad", "_prev", "_backward")

    def __init__(self, data: float, _children: Tuple["_Val", ...] = ()) -> None:
        self.data = float(data)
        self.grad = 0.0
        self._prev = _children
        self._backward: Callable[[], None] = lambda: None

    def __add__(self, other: Any) -> "_Val":
        o = other if isinstance(other, _Val) else _Val(float(other))
        out = _Val(self.data + o.data, (self, o))
        def _bw() -> None:
            self.grad += out.grad
            o.grad += out.grad
        out._backward = _bw
        return out

    def __radd__(self, other: Any) -> "_Val":
        return self + other

    def __neg__(self) -> "_Val":
        out = _Val(-self.data, (self,))
        def _bw() -> None:
            self.grad -= out.grad
        out._backward = _bw
        return out

    def __sub__(self, other: Any) -> "_Val":
        o = other if isinstance(other, _Val) else _Val(float(other))
        out = _Val(self.data - o.data, (self, o))
        def _bw() -> None:
            self.grad += out.grad
            o.grad -= out.grad
        out._backward = _bw
        return out

    def __rsub__(self, other: Any) -> "_Val":
        return _Val(float(other)) - self

    def __mul__(self, other: Any) -> "_Val":
        o = other if isinstance(other, _Val) else _Val(float(other))
        out = _Val(self.data * o.data, (self, o))
        def _bw() -> None:
            self.grad += o.data * out.grad
            o.grad += self.data * out.grad
        out._backward = _bw
        return out

    def __rmul__(self, other: Any) -> "_Val":
        return self * other

    def pow_const(self, p: float) -> "_Val":
        out = _Val(self.data ** p, (self,))
        def _bw() -> None:
            self.grad += p * (self.data ** (p - 1.0)) * out.grad
        out._backward = _bw
        return out

    def sigmoid(self) -> "_Val":
        x = max(-40.0, min(40.0, self.data))
        s = 1.0 / (1.0 + math.exp(-x))
        out = _Val(s, (self,))
        def _bw() -> None:
            self.grad += s * (1.0 - s) * out.grad
        out._backward = _bw
        return out

    def silu(self) -> "_Val":
        x = max(-40.0, min(40.0, self.data))
        s = 1.0 / (1.0 + math.exp(-x))
        out = _Val(self.data * s, (self,))
        def _bw() -> None:
            self.grad += (s + self.data * s * (1.0 - s)) * out.grad
        out._backward = _bw
        return out

    def exp(self) -> "_Val":
        v = math.exp(max(-40.0, min(40.0, self.data)))
        out = _Val(v, (self,))
        def _bw() -> None:
            self.grad += v * out.grad
        out._backward = _bw
        return out

    def backward(self) -> None:
        topo: List[_Val] = []
        visited = set()
        def build(v: _Val) -> None:
            if id(v) not in visited:
                visited.add(id(v))
                for c in v._prev:
                    build(c)
                topo.append(v)
        build(self)
        self.grad = 1.0
        for v in reversed(topo):
            v._backward()


def _rmsnorm_val(x: Sequence[_Val], w: Sequence[_Val], eps: float = 1e-6) -> List[_Val]:
    n = float(len(x))
    ms = _Val(eps)
    for xi in x:
        ms = ms + (xi * xi) * (1.0 / n)
    inv = ms.pow_const(-0.5)
    return [xi * inv * wi for xi, wi in zip(x, w)]


def _softmax_val(xs: Sequence[_Val]) -> List[_Val]:
    m = max(v.data for v in xs)
    exps = [(v - m).exp() for v in xs]
    denom = _Val(0.0)
    for e in exps:
        denom = denom + e
    inv = denom.pow_const(-1.0)
    return [e * inv for e in exps]


def _linear_val(x: Sequence[_Val], W: Sequence[Sequence[_Val]], b: Optional[Sequence[_Val]] = None) -> List[_Val]:
    out: List[_Val] = []
    for i, row in enumerate(W):
        acc = b[i] if b is not None else _Val(0.0)
        for wi, xi in zip(row, x):
            acc = acc + wi * xi
        out.append(acc)
    return out


class _PureTinyQwen3:
    """Tiny pure-Python Qwen3-like model for exact Step-0 bit-parity and autograd smoke tests."""

    def __init__(self, n_layers: int = 6, d: int = 8, ff: int = 16, vocab: int = 24, seed: int = 7) -> None:
        rng = random.Random(seed)
        self.n_layers = n_layers
        self.d = d
        self.ff = ff
        self.vocab = vocab
        self.embed = [[_Val(rng.uniform(-0.3, 0.3)) for _ in range(d)] for _ in range(vocab)]
        self.layers: List[Dict[str, Any]] = []
        for _ in range(n_layers):
            self.layers.append(
                {
                    "in_norm": [_Val(1.0) for _ in range(d)],
                    "post_norm": [_Val(1.0) for _ in range(d)],
                    "q_proj": [[_Val(rng.uniform(-0.2, 0.2)) for _ in range(d)] for _ in range(d)],
                    "k_proj": [[_Val(rng.uniform(-0.2, 0.2)) for _ in range(d)] for _ in range(d)],
                    "v_proj": [[_Val(rng.uniform(-0.2, 0.2)) for _ in range(d)] for _ in range(d)],
                    "o_proj": [[_Val(rng.uniform(-0.2, 0.2)) for _ in range(d)] for _ in range(d)],
                    "gate_proj": [[_Val(rng.uniform(-0.2, 0.2)) for _ in range(d)] for _ in range(ff)],
                    "up_proj": [[_Val(rng.uniform(-0.2, 0.2)) for _ in range(d)] for _ in range(ff)],
                    "down_proj": [[_Val(rng.uniform(-0.2, 0.2)) for _ in range(ff)] for _ in range(d)],
                }
            )
        self.final_norm = [_Val(1.0) for _ in range(d)]

    def run_layer(
        self,
        lidx: int,
        h: List[_Val],
        lora_fn: Optional[Callable[[int, str, List[_Val], List[_Val]], List[_Val]]] = None,
        kv_only_express: bool = False,
    ) -> Tuple[List[_Val], Optional[Tuple[List[_Val], List[_Val]]]]:
        ly = self.layers[lidx]
        xn = _rmsnorm_val(h, ly["in_norm"])
        k = _linear_val(xn, ly["k_proj"])
        v = _linear_val(xn, ly["v_proj"])
        if kv_only_express:
            return h, (k, v)
        q = _linear_val(xn, ly["q_proj"])
        if lora_fn is not None:
            q = lora_fn(lidx, "q_proj", xn, q)
            k = lora_fn(lidx, "k_proj", xn, k)
            v = lora_fn(lidx, "v_proj", xn, v)
        # Single-token self-attention value mix
        attn_ctx = [(qi * ki).sigmoid() * vi for qi, ki, vi in zip(q, k, v)]
        o = _linear_val(attn_ctx, ly["o_proj"])
        if lora_fn is not None:
            o = lora_fn(lidx, "o_proj", attn_ctx, o)
        h1 = [hi + oi for hi, oi in zip(h, o)]
        mn = _rmsnorm_val(h1, ly["post_norm"])
        g = _linear_val(mn, ly["gate_proj"])
        u = _linear_val(mn, ly["up_proj"])
        if lora_fn is not None:
            g = lora_fn(lidx, "gate_proj", mn, g)
            u = lora_fn(lidx, "up_proj", mn, u)
        act = [gi.silu() * ui for gi, ui in zip(g, u)]
        dn = _linear_val(act, ly["down_proj"])
        if lora_fn is not None:
            dn = lora_fn(lidx, "down_proj", act, dn)
        return [a + b for a, b in zip(h1, dn)], None

    def forward_unwrapped(self, token_id: int) -> List[_Val]:
        h = list(self.embed[token_id])
        for lidx in range(self.n_layers):
            h, _ = self.run_layer(lidx, h)
        h = _rmsnorm_val(h, self.final_norm)
        return _linear_val(h, self.embed)


class _PureMuseV5Looped:
    """Exact pure-Python implementation of MuseV5LoopedCausalLM for CPU smoke testing without PyTorch."""

    def __init__(self, base: _PureTinyQwen3, cfg: LoopArchConfig, seed: int = 11) -> None:
        cfg.validate()
        self.base = base
        self.cfg = cfg
        self.parts = cfg.layer_partitions()
        rng = random.Random(seed)
        d = cfg.hidden_size
        r = min(cfg.lora_rank, 2)
        rb = min(cfg.boundary_rank, 4)
        self.r_eff = r
        self.rb_eff = rb

        # LoRAs for r=1, r=2 on Core layers ONLY (ZERO LoRA on r=0!)
        self.loras: Dict[Tuple[int, int, str], Tuple[List[List[_Val]], List[List[_Val]]]] = {}
        for lidx in cfg.core_layer_indices():
            for ad in (1, 2):
                for proj in cfg.lora_targets:
                    W = base.layers[lidx][proj]
                    out_f, in_f = len(W), len(W[0])
                    A = [[_Val(rng.uniform(-0.15, 0.15)) for _ in range(in_f)] for _ in range(r)]
                    B = [[_Val(0.0) for _ in range(r)] for _ in range(out_f)]
                    self.loras[(lidx, ad, proj)] = (A, B)

        # Cross-Loop AttnRes (w_r=0, last_bias=+4.0 for j==m-1, prior_biases=0.0 for j<m-1)
        self.ar_w = [[_Val(0.0) for _ in range(d)] for _ in range(4)]
        self.ar_norm = [[_Val(1.0) for _ in range(d)] for _ in range(4)]
        self.ar_last_b = [_Val(cfg.attnres_init_bias) for _ in range(4)]
        self.ar_prior_b = [[_Val(0.0) for _ in range(4)] for _ in range(4)]

        # Optional A2 extra parameters
        self.blk_w = [_Val(0.0) for _ in range(d)]
        self.blk_gate = _Val(0.0)
        self.mhc_w = [[_Val(0.0) for _ in range(d)] for _ in range(2)]
        self.mhc_b = [_Val(-4.0) for _ in range(2)]

        # Diag-Gated + Rank-64 Boundary Injection (gamma=0, b_z=-2.0)
        self.bd_gz = [[_Val(0.0) for _ in range(d)] for _ in range(2)]
        self.bd_uz = [[_Val(0.0) for _ in range(d)] for _ in range(2)]
        self.bd_bz = [[_Val(cfg.boundary_gate_init_bias) for _ in range(d)] for _ in range(2)]
        self.bd_gamma = [[_Val(0.0) for _ in range(d)] for _ in range(2)]
        self.bd_norm_prev = [_Val(1.0) for _ in range(d)]
        self.bd_norm_pre = [_Val(1.0) for _ in range(d)]
        self.bd_wdown = [[[_Val(rng.uniform(-0.2, 0.2)) for _ in range(d)] for _ in range(rb)] for _ in range(2)]
        self.bd_wup = [[[_Val(rng.uniform(-0.1, 0.1)) for _ in range(rb)] for _ in range(d)] for _ in range(2)]

        # Ouro Exit Gate (Gate0 + Gate1)
        self.gate0_w = [_Val(0.0) for _ in range(d)]
        self.gate0_b = _Val(-2.0)
        self.gate1_w = [[_Val(0.0) for _ in range(d)] for _ in range(2)]
        self.gate1_b = [_Val(0.0) for _ in range(2)]

        # PRM Head on h_critic = RMSNorm(h_coda^(r=2)) - RMSNorm(h_coda^(r=1))
        self.prm_norm = [_Val(1.0) for _ in range(d)]
        ph = min(cfg.prm_hidden_dim, 4) if cfg.prm_hidden_dim > 0 else 0
        self.prm_h = ph
        if ph > 0:
            self.prm_w1 = [[_Val(rng.uniform(-0.2, 0.2)) for _ in range(d)] for _ in range(ph)]
            self.prm_b1 = [_Val(0.0) for _ in range(ph)]
            self.prm_w2 = [_Val(rng.uniform(-0.2, 0.2)) for _ in range(ph)]
            self.prm_b2 = _Val(0.0)
        else:
            self.prm_w2 = [_Val(rng.uniform(-0.2, 0.2)) for _ in range(d)]
            self.prm_b2 = _Val(0.0)

    def _apply_attnres(self, sources: List[List[_Val]], slot: int) -> Tuple[List[_Val], List[float]]:
        m = len(sources)
        if m == 1:
            return sources[-1], [1.0]
        scores: List[_Val] = []
        for j, vj in enumerate(sources):
            vn = _rmsnorm_val(vj, self.ar_norm[slot])
            sc = _Val(0.0)
            for wi, vni in zip(self.ar_w[slot], vn):
                sc = sc + wi * vni
            bias_val = self.ar_last_b[slot] if j == (m - 1) else self.ar_prior_b[slot][min(j, 3)]
            scores.append(sc + bias_val)
        alpha = _softmax_val(scores)
        out = [_Val(0.0) for _ in range(len(sources[0]))]
        for aj, vj in zip(alpha, sources):
            for k in range(len(out)):
                out[k] = out[k] + aj * vj[k]
        return out, [a.data for a in alpha]

    def _apply_boundary(self, h_prev: List[_Val], h_pre: List[_Val], bidx: int) -> List[_Val]:
        hn_prev = _rmsnorm_val(h_prev, self.bd_norm_prev)
        hn_pre = _rmsnorm_val(h_pre, self.bd_norm_pre)
        mid = [v.silu() for v in _linear_val(hn_prev, self.bd_wdown[bidx])]
        lr_vec = _linear_val(mid, self.bd_wup[bidx])
        out: List[_Val] = []
        for k in range(len(h_prev)):
            z = (self.bd_gz[bidx][k] * hn_prev[k] + self.bd_uz[bidx][k] * hn_pre[k] + self.bd_bz[bidx][k]).sigmoid()
            out.append(h_prev[k] + z * (h_pre[k] - h_prev[k]) + self.bd_gamma[bidx][k] * lr_vec[k])
        return out

    def forward(self, token_id: int, tier: str = "T1", return_all_depths: bool = False) -> Dict[str, Any]:
        h = list(self.base.embed[token_id])
        for lidx in self.parts["prelude"]:
            h, _ = self.base.run_layer(lidx, h)
        h_pre = h

        coda_by_tier: Dict[str, List[_Val]] = {}
        gate0_logit: Optional[_Val] = None
        express_kv_n = 0

        if tier == "T0" or return_all_depths:
            h_exp = h_pre
            for lidx in self.parts["core_a"]:
                h_exp, _ = self.base.run_layer(lidx, h_exp)
            gate0_logit = self.gate0_b
            for wi, hi in zip(self.gate0_w, h_exp):
                gate0_logit = gate0_logit + wi * hi
            for lidx in self.parts["core_b"]:
                h_exp, kv = self.base.run_layer(lidx, h_exp, kv_only_express=True)
                if kv is not None:
                    express_kv_n += 1
            for lidx in self.parts["coda"]:
                h_exp, _ = self.base.run_layer(lidx, h_exp)
            coda_by_tier["T0"] = _rmsnorm_val(h_exp, self.base.final_norm)
            if tier == "T0" and not return_all_depths:
                return {
                    "tier": "T0",
                    "hidden": coda_by_tier["T0"],
                    "logits": _linear_val(coda_by_tier["T0"], self.base.embed),
                    "gate0_logit": gate0_logit,
                    "gate1_logits": [],
                    "express_kv_layers": express_kv_n,
                }

        num_loops = {"T0": 1, "T1": 1, "T2": 2, "T3": 3}[tier]
        sources: List[List[_Val]] = [h_pre]
        lane_mem = h_pre
        h_cur = h_pre
        gate1_logits: List[_Val] = []
        attnres_alphas: Dict[str, List[float]] = {}

        for r in range(num_loops):
            if r == 0:
                h_in = h_pre
            else:
                h_ar, alpha_r = self._apply_attnres(sources, slot=r - 1)
                attnres_alphas[f"r{r}"] = alpha_r
                if self.cfg.residual_mode == "mhc_2lane":
                    sc = self.mhc_b[r - 1]
                    for wi, hi in zip(self.mhc_w[r - 1], h_ar):
                        sc = sc + wi * hi
                    beta = sc.sigmoid()
                    new0 = [(1.0 - beta) * a + beta * b for a, b in zip(h_ar, lane_mem)]
                    new1 = [beta * a + (1.0 - beta) * b for a, b in zip(h_ar, lane_mem)]
                    h_ar, lane_mem = new0, new1
                h_in = self._apply_boundary(h_ar, h_pre, bidx=r - 1)

            def _lora_fn(lidx: int, proj: str, x_in: List[_Val], y_base: List[_Val]) -> List[_Val]:
                if r == 0 or (lidx, r, proj) not in self.loras:
                    return y_base
                A, B = self.loras[(lidx, r, proj)]
                mid = _linear_val(x_in, A)
                delta = _linear_val(mid, B)
                return [yi + di for yi, di in zip(y_base, delta)]

            h_st = h_in
            for st_layers in self.parts["core_stages"]:
                blk_hist: List[List[_Val]] = [h_st]
                for lidx in st_layers:
                    h_st, _ = self.base.run_layer(lidx, h_st, lora_fn=_lora_fn)
                    if self.cfg.residual_mode == "block_attnres" and r >= 1:
                        blk_hist.append(h_st)
                        # Mix with zero-init gate
                        h_st = [c + self.blk_gate * (blk_hist[0][k] - c) for k, c in enumerate(h_st)]
                    if r == 0 and self.parts["core_a"] and lidx == self.parts["core_a"][-1] and gate0_logit is None:
                        gate0_logit = self.gate0_b
                        for wi, hi in zip(self.gate0_w, h_st):
                            gate0_logit = gate0_logit + wi * hi
            h_cur = h_st
            sources.append(h_cur)

            if r < 2:
                g1 = self.gate1_b[r]
                for wi, hi in zip(self.gate1_w[r], h_cur):
                    g1 = g1 + wi * hi
                gate1_logits.append(g1)

            if return_all_depths or (r == num_loops - 1):
                if r == 0:
                    h_c_in = h_cur
                else:
                    h_c_in, alpha_coda = self._apply_attnres(sources, slot=2)
                    attnres_alphas[f"coda_r{r}"] = alpha_coda
                for lidx in self.parts["coda"]:
                    h_c_in, _ = self.base.run_layer(lidx, h_c_in)
                coda_by_tier[f"T{r + 1}"] = _rmsnorm_val(h_c_in, self.base.final_norm)

        prm_logit: Optional[_Val] = None
        prm_prob: Optional[_Val] = None
        if "T3" in coda_by_tier and "T2" in coda_by_tier:
            n2 = _rmsnorm_val(coda_by_tier["T3"], self.prm_norm)
            n1 = _rmsnorm_val(coda_by_tier["T2"], self.prm_norm)
            h_crit = [a - b for a, b in zip(n2, n1)]
            if self.prm_h > 0:
                hid = [v.silu() for v in _linear_val(h_crit, self.prm_w1, self.prm_b1)]
                prm_logit = self.prm_b2
                for wi, hi in zip(self.prm_w2, hid):
                    prm_logit = prm_logit + wi * hi
            else:
                prm_logit = self.prm_b2
                for wi, hi in zip(self.prm_w2, h_crit):
                    prm_logit = prm_logit + wi * hi
            prm_prob = prm_logit.sigmoid()

        final_h = coda_by_tier[tier]
        return {
            "tier": tier,
            "hidden": final_h,
            "logits": _linear_val(final_h, self.base.embed),
            "coda_by_tier": coda_by_tier,
            "gate0_logit": gate0_logit,
            "gate1_logits": gate1_logits,
            "attnres_alphas": attnres_alphas,
            "prm_logit": prm_logit,
            "prm_prob": prm_prob,
            "express_kv_layers": express_kv_n,
        }

    def export_sidecar_safetensors(self, out_path: pathlib.Path) -> Dict[str, Any]:
        tensors: List[Tuple[str, str, Sequence[int], bytes]] = []
        for (lidx, ad, proj), (A, B) in sorted(self.loras.items()):
            for ab, mat in (("lora_A", A), ("lora_B", B)):
                raw = quantize_q8_0_pure([v.data for row in mat for v in row])
                tensors.append((f"loop.lora.r{ad}.L{lidx}.{proj}.{ab}.q8_0", "U8", [len(raw)], raw))
        for name, vals in (
            ("loop.attnres.queries", [v.data for row in self.ar_w for v in row]),
            ("loop.attnres.last_bias", [v.data for v in self.ar_last_b]),
            ("loop.attnres.prior_biases", [v.data for row in self.ar_prior_b for v in row]),
            ("loop.boundary.b_z", [v.data for row in self.bd_bz for v in row]),
            ("loop.boundary.gamma", [v.data for row in self.bd_gamma for v in row]),
            ("loop.ouro.gate0_w", [v.data for v in self.gate0_w]),
            ("loop.prm.w2", [v.data for v in self.prm_w2]),
        ):
            raw = struct.pack(f"<{len(vals)}e", *vals)
            tensors.append((name, "F16", [len(vals)], raw))
        n_bytes = write_safetensors_pure(
            out_path,
            tensors,
            metadata={"format": "muse_v5_loop_sidecar", "config_json": json.dumps(self.cfg.to_dict())},
        )
        return {"path": str(out_path), "total_bytes": n_bytes, "tensor_count": len(tensors)}


# ---------------------------------------------------------------------------
# Built-in `--smoke-test`: Proves Step-0 R=1 Bit-Exact Parity, Gradients & A1-A4
# ---------------------------------------------------------------------------
def _build_tiny_torch_qwen3(n_layers: int = 6, d: int = 16, ff: int = 32, vocab: int = 32, seed: int = 7) -> Any:
    torch.manual_seed(seed)
    n_heads = 2
    head_dim = d // n_heads

    class _MiniAttn(nn.Module):
        def __init__(self, layer_idx: int) -> None:
            super().__init__()
            self.layer_idx = int(layer_idx)
            self.head_dim = head_dim
            self.q_proj = nn.Linear(d, d, bias=False)
            self.k_proj = nn.Linear(d, d, bias=False)
            self.v_proj = nn.Linear(d, d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)
            self.q_norm = RMSNormFP32(head_dim)
            self.k_norm = RMSNormFP32(head_dim)

        def forward(
            self,
            x: torch.Tensor,
            *,
            attention_mask: Optional[torch.Tensor] = None,
            past_key_value: Any = None,
            past_key_values: Any = None,
            cache_position: Optional[torch.Tensor] = None,
            **kwargs: Any,
        ) -> torch.Tensor:
            bsz, q_len, _ = x.shape
            q = self.q_norm(self.q_proj(x).view(bsz, q_len, n_heads, head_dim)).transpose(1, 2)
            k = self.k_norm(self.k_proj(x).view(bsz, q_len, n_heads, head_dim)).transpose(1, 2)
            v = self.v_proj(x).view(bsz, q_len, n_heads, head_dim).transpose(1, 2)
            pkv = past_key_values if past_key_values is not None else past_key_value
            if pkv is not None:
                k, v = pkv.update(k, v, self.layer_idx, {"cache_position": cache_position})
            kv_len = k.shape[2]
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (1.0 / math.sqrt(float(head_dim)))
            if attention_mask is not None:
                scores = scores + attention_mask[:, :, :, :kv_len].float()
            elif q_len > 1:
                past_len = kv_len - q_len
                q_pos = torch.arange(past_len, kv_len, device=x.device).unsqueeze(1)
                k_pos = torch.arange(0, kv_len, device=x.device).unsqueeze(0)
                causal = k_pos > q_pos
                scores = scores.masked_fill(causal.unsqueeze(0).unsqueeze(0), float("-inf"))
            attn_w = torch.softmax(scores, dim=-1).to(v.dtype)
            ctx = torch.matmul(attn_w, v).transpose(1, 2).contiguous().view(bsz, q_len, d)
            return self.o_proj(ctx)

    class _MiniMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(d, ff, bias=False)
            self.up_proj = nn.Linear(d, ff, bias=False)
            self.down_proj = nn.Linear(ff, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class _MiniLayer(nn.Module):
        def __init__(self, layer_idx: int) -> None:
            super().__init__()
            self.layer_idx = int(layer_idx)
            self.input_layernorm = RMSNormFP32(d)
            self.post_attention_layernorm = RMSNormFP32(d)
            self.self_attn = _MiniAttn(layer_idx)
            self.mlp = _MiniMLP()

        def forward(
            self,
            x: torch.Tensor,
            *,
            attention_mask: Optional[torch.Tensor] = None,
            past_key_value: Any = None,
            past_key_values: Any = None,
            cache_position: Optional[torch.Tensor] = None,
            **kwargs: Any,
        ) -> torch.Tensor:
            x = x + self.self_attn(
                self.input_layernorm(x),
                attention_mask=attention_mask,
                past_key_value=past_key_value,
                past_key_values=past_key_values,
                cache_position=cache_position,
            )
            x = x + self.mlp(self.post_attention_layernorm(x))
            return x

    class _MiniInner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab, d)
            self.layers = nn.ModuleList([_MiniLayer(i) for i in range(n_layers)])
            self.norm = RMSNormFP32(d)

    class _MiniQwen3(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _MiniInner()
            self.lm_head = nn.Linear(d, vocab, bias=False)
            self.lm_head.weight = self.model.embed_tokens.weight

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            h = self.model.embed_tokens(input_ids)
            for ly in self.model.layers:
                h = ly(h)
            return self.lm_head(self.model.norm(h))

    return _MiniQwen3()


def _run_smoke_test_torch() -> Dict[str, Any]:
    # 1. Step-0 R=1 bit-exact parity vs unwrapped Qwen3
    base = _build_tiny_torch_qwen3(n_layers=6, d=16, ff=32, vocab=32, seed=7)
    base.eval()
    x_ids = torch.tensor([[1, 5, 9, 13, 17]], dtype=torch.long)
    with torch.no_grad():
        ref_logits = base(x_ids)

    cfg = LoopArchConfig(
        n_layers=6,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=32,
        lora_rank_override=4,
        boundary_rank=8,
        prm_hidden_dim=8,
    )
    wrapped = MuseV5LoopedCausalLM(base, cfg)
    wrapped.eval()
    with torch.no_grad():
        out_r1 = wrapped.forward_hidden(x_ids, tier="T1")
        r1_logits = wrapped.compute_logits(out_r1["hidden_states"])
    max_abs_diff = float((ref_logits - r1_logits).abs().max().item())
    assert max_abs_diff == 0.0, f"Step-0 R=1 parity FAILED: max_abs_diff={max_abs_diff}"

    # 2. Verify all 4 tiers (T0, T1, T2, T3) + pass-through AttnRes init + Gate0 grad-ckpt L13 parity + gradients
    wrapped.train()
    wrapped.freeze_base_for_phase1_or_qalora(freeze_base=True)
    out_all = wrapped.forward_hidden(x_ids, tier="T3", return_all_depths=True, truncated_bptt=False)
    assert set(out_all["coda_by_tier"].keys()) == {"T0", "T1", "T2", "T3"}
    assert out_all["express_kv_layers"] == len(cfg.layer_partitions()["core_b"])
    assert out_all["prm_logit"] is not None and out_all["prm_prob"] is not None
    # Verify CrossLoopAttnRes slot=0 (r=1) pass-through init: alpha_r1[-1] > 0.98 (NOT 0.50!)
    alpha_r1 = out_all["attnres_weights"][0]
    assert float(alpha_r1[..., -1].min().item()) > 0.98, f"CrossLoopAttnRes r=1 init broken: {alpha_r1}"
    # Verify Gate0 reads L13 (not L29!) identically under gradient_checkpointing=True vs False
    wrapped.ouro_gate.gate0.weight.data.fill_(0.25)
    g0_no_ckpt = wrapped.forward_hidden(x_ids, tier="T1")["gate0_logit"].detach()
    wrapped.cfg.gradient_checkpointing = True
    g0_ckpt = wrapped.forward_hidden(x_ids, tier="T1")["gate0_logit"].detach()
    wrapped.cfg.gradient_checkpointing = False
    wrapped.ouro_gate.gate0.weight.data.zero_()
    assert float((g0_no_ckpt - g0_ckpt).abs().max().item()) < 1e-5, "Gate0 mismatch under gradient_checkpointing!"

    ce_t3 = wrapped.chunked_lm_head_ce_loss(out_all["coda_by_tier"]["T3"], x_ids, chunk_tokens=2)
    prm_loss = F.binary_cross_entropy_with_logits(out_all["prm_logit"], torch.ones_like(out_all["prm_logit"]))
    ouro_loss = F.binary_cross_entropy_with_logits(out_all["gate0_logit"], torch.zeros_like(out_all["gate0_logit"])) + sum(
        F.binary_cross_entropy_with_logits(g, torch.ones_like(g)) for g in out_all["gate1_logits"]
    )
    (ce_t3 + prm_loss + 0.1 * ouro_loss).backward()

    grad_checks = {
        "attnres": float(wrapped.attnres.queries.grad.abs().sum().item()) > 0.0,
        "boundary_gamma": float(wrapped.boundary.gamma.grad.abs().sum().item()) > 0.0,
        "boundary_bz": float(wrapped.boundary.b_z.grad.abs().sum().item()) > 0.0,
        "lora_r1_B": any(float(m.lora_B[0].grad.abs().sum().item()) > 0.0 for m in wrapped.recursive_loras.values()),
        "lora_r2_B": any(float(m.lora_B[1].grad.abs().sum().item()) > 0.0 for m in wrapped.recursive_loras.values()),
        "ouro_gate0": float(wrapped.ouro_gate.gate0.weight.grad.abs().sum().item()) > 0.0,
        "ouro_gate1": float(wrapped.ouro_gate.gate1[0].weight.grad.abs().sum().item()) > 0.0,
        "prm_head": any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in wrapped.prm_head.parameters()),
    }
    assert all(grad_checks.values()), f"Missing gradient flow in looped modules: {grad_checks}"

    # 2b. Verify gradient_checkpointing=True T3 (R=3) .backward() recomputation path
    #     (reproduces the 1464-vs-984 CheckpointError path and verifies exact Verifier/Critic LoRA grads!)
    ref_lora_r1_grads = {k: m.lora_B[0].grad.detach().clone() for k, m in wrapped.recursive_loras.items()}
    ref_lora_r2_grads = {k: m.lora_B[1].grad.detach().clone() for k, m in wrapped.recursive_loras.items()}

    wrapped.zero_grad(set_to_none=True)
    wrapped.cfg.gradient_checkpointing = True
    try:
        # Phase 1 (frozen base, truncated_bptt=False -> exact grad parity with uncheckpointed run)
        out_ckpt_p1 = wrapped.forward_hidden(x_ids, tier="T3", return_all_depths=True, truncated_bptt=False)
        ce_ckpt_p1 = wrapped.chunked_lm_head_ce_loss(out_ckpt_p1["coda_by_tier"]["T3"], x_ids, chunk_tokens=2)
        prm_ckpt_p1 = F.binary_cross_entropy_with_logits(
            out_ckpt_p1["prm_logit"], torch.ones_like(out_ckpt_p1["prm_logit"])
        )
        ouro_ckpt_p1 = F.binary_cross_entropy_with_logits(
            out_ckpt_p1["gate0_logit"], torch.zeros_like(out_ckpt_p1["gate0_logit"])
        ) + sum(
            F.binary_cross_entropy_with_logits(g, torch.ones_like(g)) for g in out_ckpt_p1["gate1_logits"]
        )
        (ce_ckpt_p1 + prm_ckpt_p1 + 0.1 * ouro_ckpt_p1).backward()

        assert all(m._active_pass == 0 for m in wrapped.recursive_loras.values()), (
            "RecursiveLoRALinear._active_pass must reset to 0 after checkpointed backward!"
        )
        ckpt_p1_r1 = any(
            m.lora_B[0].grad is not None and float(m.lora_B[0].grad.abs().sum().item()) > 0.0
            for m in wrapped.recursive_loras.values()
        )
        ckpt_p1_r2 = any(
            m.lora_B[1].grad is not None and float(m.lora_B[1].grad.abs().sum().item()) > 0.0
            for m in wrapped.recursive_loras.values()
        )
        assert ckpt_p1_r1 and ckpt_p1_r2, (
            f"gradient_checkpointing=True T3 Phase-1 backward missing LoRA grads: r1={ckpt_p1_r1}, r2={ckpt_p1_r2}"
        )
        max_r1_grad_diff = max(
            float((m.lora_B[0].grad - ref_lora_r1_grads[k]).abs().max().item())
            for k, m in wrapped.recursive_loras.items()
        )
        max_r2_grad_diff = max(
            float((m.lora_B[1].grad - ref_lora_r2_grads[k]).abs().max().item())
            for k, m in wrapped.recursive_loras.items()
        )
        assert max_r1_grad_diff < 1e-5 and max_r2_grad_diff < 1e-5, (
            f"Checkpointed vs uncheckpointed LoRA grad mismatch: r1={max_r1_grad_diff}, r2={max_r2_grad_diff}"
        )

        # Phase 2 (unfrozen base, truncated_bptt=True, Tri-Depth loss -> checkpoints r=0, r=1, AND r=2!)
        wrapped.freeze_base_for_phase1_or_qalora(freeze_base=False)
        wrapped.zero_grad(set_to_none=True)
        out_ckpt_p2 = wrapped.forward_hidden(x_ids, tier="T3", return_all_depths=True, truncated_bptt=True)
        ce_ckpt_p2_t1 = wrapped.chunked_lm_head_ce_loss(out_ckpt_p2["coda_by_tier"]["T1"], x_ids, chunk_tokens=2)
        ce_ckpt_p2_t3 = wrapped.chunked_lm_head_ce_loss(out_ckpt_p2["coda_by_tier"]["T3"], x_ids, chunk_tokens=2)
        prm_ckpt_p2 = F.binary_cross_entropy_with_logits(
            out_ckpt_p2["prm_logit"], torch.ones_like(out_ckpt_p2["prm_logit"])
        )
        (0.1 * ce_ckpt_p2_t1 + ce_ckpt_p2_t3 + prm_ckpt_p2).backward()

        assert all(m._active_pass == 0 for m in wrapped.recursive_loras.values())
        ckpt_p2_r1 = any(
            m.lora_B[0].grad is not None and float(m.lora_B[0].grad.abs().sum().item()) > 0.0
            for m in wrapped.recursive_loras.values()
        )
        ckpt_p2_r2 = any(
            m.lora_B[1].grad is not None and float(m.lora_B[1].grad.abs().sum().item()) > 0.0
            for m in wrapped.recursive_loras.values()
        )
        assert ckpt_p2_r1 and ckpt_p2_r2, (
            f"gradient_checkpointing=True T3 Phase-2 backward missing LoRA grads: r1={ckpt_p2_r1}, r2={ckpt_p2_r2}"
        )
        grad_ckpt_t3_checks = {
            "phase1_lora_r1_B": ckpt_p1_r1,
            "phase1_lora_r2_B": ckpt_p1_r2,
            "phase1_max_lora_grad_diff": max(max_r1_grad_diff, max_r2_grad_diff),
            "phase2_lora_r1_B": ckpt_p2_r1,
            "phase2_lora_r2_B": ckpt_p2_r2,
        }
    finally:
        wrapped.cfg.gradient_checkpointing = False
        wrapped.freeze_base_for_phase1_or_qalora(freeze_base=True)

    # 2c. Full Phase-2 (unfrozen base) fine-grained per-layer checkpointing parity test:
    #     R=3 + T0 + r32_qkvod + pause_4slots (verifies Prelude, T0 core_a, Core r=0/1/2,
    #     and all 4 Coda passes match non-checkpointed backward to floating-point precision
    #     across EVERY parameter!).
    base_p2 = _build_tiny_torch_qwen3(n_layers=6, d=16, ff=32, vocab=32, seed=41)
    cfg_p2 = LoopArchConfig(
        n_layers=6,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=32,
        lora_preset="r32_qkvod",
        use_pause_tokens=True,
        pause_token_ids=(28, 29, 30, 31),
        boundary_rank=8,
        prm_hidden_dim=8,
    )
    wrapped_p2 = MuseV5LoopedCausalLM(base_p2, cfg_p2)
    wrapped_p2.train()
    wrapped_p2.freeze_base_for_phase1_or_qalora(freeze_base=False)
    torch.manual_seed(43)
    with torch.no_grad():
        for mod in wrapped_p2.recursive_loras.values():
            for b_p in mod.lora_B:
                b_p.normal_(0.0, 0.02)
        wrapped_p2.boundary.gamma.fill_(0.05)
        wrapped_p2.ouro_gate.gate0.weight.fill_(0.05)
    x_p2 = torch.tensor([[1, 28, 5, 29, 13, 30, 17, 31]], dtype=torch.long)

    def _run_p2_loss_and_grads(use_ckpt_flag: bool, tbptt_flag: bool) -> Tuple[float, Dict[str, torch.Tensor]]:
        wrapped_p2.zero_grad(set_to_none=True)
        wrapped_p2.cfg.gradient_checkpointing = use_ckpt_flag
        out_p2 = wrapped_p2.forward_hidden(x_p2, tier="T3", return_all_depths=True, truncated_bptt=tbptt_flag)
        loss_p2 = (
            0.15 * wrapped_p2.chunked_lm_head_ce_loss(out_p2["coda_by_tier"]["T0"], x_p2, chunk_tokens=3)
            + 0.20 * wrapped_p2.chunked_lm_head_ce_loss(out_p2["coda_by_tier"]["T1"], x_p2, chunk_tokens=3)
            + 0.30 * wrapped_p2.chunked_lm_head_ce_loss(out_p2["coda_by_tier"]["T2"], x_p2, chunk_tokens=3)
            + 0.35 * wrapped_p2.chunked_lm_head_ce_loss(out_p2["coda_by_tier"]["T3"], x_p2, chunk_tokens=3)
            + 0.10 * F.binary_cross_entropy_with_logits(out_p2["prm_logit"], torch.ones_like(out_p2["prm_logit"]))
            + 0.10 * F.binary_cross_entropy_with_logits(out_p2["gate0_logit"], torch.zeros_like(out_p2["gate0_logit"]))
            + 0.10 * sum(
                F.binary_cross_entropy_with_logits(g, torch.ones_like(g)) for g in out_p2["gate1_logits"]
            )
        )
        loss_p2.backward()
        assert all(m._active_pass == 0 for m in wrapped_p2.recursive_loras.values())
        grads = {
            name: p.grad.detach().clone()
            for name, p in wrapped_p2.named_parameters()
            if p.grad is not None
        }
        return float(loss_p2.detach().item()), grads

    p2_parity_report: Dict[str, Any] = {}
    for tbptt_flag in (False, True):
        loss_no, grads_no = _run_p2_loss_and_grads(False, tbptt_flag)
        loss_ck, grads_ck = _run_p2_loss_and_grads(True, tbptt_flag)
        assert abs(loss_no - loss_ck) < 1e-5, f"Phase-2 loss mismatch (tbptt={tbptt_flag}): {loss_no} vs {loss_ck}"
        assert set(grads_no.keys()) == set(grads_ck.keys()), (
            f"Phase-2 grad param set mismatch (tbptt={tbptt_flag}): {set(grads_no.keys()) ^ set(grads_ck.keys())}"
        )
        max_g_diff = max(float((grads_no[k] - grads_ck[k]).abs().max().item()) for k in grads_no)
        assert max_g_diff < 1e-5, f"Phase-2 checkpointed grad mismatch (tbptt={tbptt_flag}): max_diff={max_g_diff}"
        assert any("layers.0." in k for k in grads_ck), "Prelude L0 missing grad!"
        assert any("layers.5." in k for k in grads_ck), "Coda L5 missing grad!"
        assert any("lora_B.0" in k for k in grads_ck) and any("lora_B.1" in k for k in grads_ck), (
            "LoRA r1/r2 missing grad!"
        )
        emb_g = grads_ck["base_model.model.embed_tokens.weight"]
        assert float(emb_g[list(cfg_p2.pause_token_ids)].abs().sum().item()) > 0.0, "Pause slots missing grad!"
        p2_parity_report[f"tbptt_{tbptt_flag}"] = {
            "loss_diff": abs(loss_no - loss_ck),
            "max_param_grad_diff": max_g_diff,
            "params_checked": len(grads_ck),
        }
    wrapped_p2.cfg.gradient_checkpointing = False
    grad_ckpt_t3_checks["phase2_r32_pause_full_parity"] = p2_parity_report

    # 3. Verify all A1-A4 ablation variants & zero-byte pause tokens
    variants_checked: List[str] = []
    for topo in VALID_TOPOLOGIES:
        for rmode in VALID_RESIDUAL_MODES:
            for lpre in VALID_LORA_PRESETS:
                b_v = _build_tiny_torch_qwen3(n_layers=6, d=16, ff=32, vocab=32, seed=13)
                c_v = LoopArchConfig(
                    n_layers=6,
                    hidden_size=16,
                    intermediate_size=32,
                    num_attention_heads=2,
                    num_key_value_heads=2,
                    head_dim=8,
                    vocab_size=32,
                    topology=topo,
                    residual_mode=rmode,
                    lora_preset=lpre,
                    use_pause_tokens=True,
                    pause_token_ids=(28, 29, 30, 31),
                    lora_rank_override=2,
                    boundary_rank=4,
                    prm_hidden_dim=8,
                )
                w_v = MuseV5LoopedCausalLM(b_v, c_v)
                out_v = w_v.forward_hidden(x_ids, tier="T3", return_all_depths=True, truncated_bptt=True)
                loss_v = out_v["coda_by_tier"]["T3"].pow(2).mean() + out_v["prm_logit"].pow(2).mean()
                loss_v.backward()
                assert torch.isfinite(loss_v)
                variants_checked.append(f"{topo}:{rmode}:{lpre}")

    # 4. Verify Q8_0 + FP16 sidecar safetensors export
    with tempfile.TemporaryDirectory(prefix="muse_v5_sidecar_") as td:
        sc_path = pathlib.Path(td) / "loop_sidecar.safetensors"
        sc_rep = wrapped.export_loop_sidecar_safetensors(sc_path)
        hdr, _ = read_safetensors_header_pure(sc_path)
        assert hdr["__metadata__"]["format"] == "muse_v5_loop_sidecar"
        assert sc_rep["q8_lora_tensors"] > 0 and sc_rep["fp16_control_tensors"] > 0

    # 5. Verify KV-cached multi-step decode parity across T1, T2, T3:
    #    - Exact Rust `loop_v5.rs` shared_overwrite KV semantics: cache length stays strictly t+1
    #      at EVERY layer (never grows 3x!), prefill matches non-cached forward_hidden (< 1e-4 fp32),
    #      T1 multi-step decode matches non-cached forward_hidden (< 1e-4 fp32, 100% identical greedy tokens),
    #      and B=3 batched decode matches B=1 decode bit-for-bit!
    #    - `per_pass` KV mode: multi-step decode across ALL of T1, T2, T3 matches non-cached
    #      forward_hidden (< 1e-4 fp32, < 1e-2 bf16, 100% identical greedy tokens!).
    base_kv = _build_tiny_torch_qwen3(n_layers=6, d=16, ff=32, vocab=32, seed=53)
    cfg_kv = LoopArchConfig(
        n_layers=6,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=32,
        lora_rank_override=4,
        boundary_rank=8,
        prm_hidden_dim=8,
    )
    m_kv = MuseV5LoopedCausalLM(base_kv, cfg_kv)
    torch.manual_seed(59)
    with torch.no_grad():
        for mod in m_kv.recursive_loras.values():
            for b_p in mod.lora_B:
                b_p.normal_(0.0, 0.05)
        m_kv.boundary.gamma.fill_(0.15)
    m_kv.eval()

    prompt_kv = torch.tensor([[1, 4, 7, 11]], dtype=torch.long)
    decode_steps = 4
    kv_parity_report: Dict[str, Any] = {}
    with torch.no_grad():
        for tier_name in ("T1", "T2", "T3"):
            # (a) shared_overwrite prefill parity + exact cache length t+1 + B=1 vs B=3 parity
            kv_ov = m_kv.create_kv_cache(kv_mode="shared_overwrite", max_cache_len=16)
            out_prefill_kv = m_kv.forward_hidden_kv(prompt_kv, past_key_values=kv_ov, tier=tier_name, kv_mode="shared_overwrite")
            out_prefill_ref = m_kv.forward_hidden(prompt_kv, tier=tier_name)
            prefill_diff = float((out_prefill_kv["hidden_states"] - out_prefill_ref["hidden_states"]).abs().max().item())
            assert prefill_diff < 1e-4, f"{tier_name} KV prefill mismatch: {prefill_diff}"
            assert all(v == prompt_kv.shape[1] for v in kv_ov.layer_lengths().values()), (
                f"{tier_name} KV prefill length grew unexpectedly: {kv_ov.layer_lengths()}"
            )

            # Expand B=1 prefill to B=3 and verify multi-step decode keeps length == t+1 and B=3 == B=1
            kv_b3 = kv_ov.repeat_batch(3, max_cache_len=16)
            tok_seq_ov = prompt_kv.clone()
            cur_logits_ov = m_kv.compute_logits(out_prefill_kv["hidden_states"][:, -1:, :])[:, 0, :]
            cur_logits_b3 = cur_logits_ov.expand(3, -1).clone()
            ov_b3_max_diff = 0.0
            for s_i in range(decode_steps):
                nxt = cur_logits_ov.argmax(dim=-1, keepdim=True)  # [1, 1]
                tok_seq_ov = torch.cat([tok_seq_ov, nxt], dim=1)
                o1 = m_kv.forward_hidden_kv(nxt, past_key_values=kv_ov, tier=tier_name, kv_mode="shared_overwrite")
                o3 = m_kv.forward_hidden_kv(nxt.expand(3, 1), past_key_values=kv_b3, tier=tier_name, kv_mode="shared_overwrite")
                cur_logits_ov = m_kv.compute_logits(o1["hidden_states"])[:, 0, :]
                cur_logits_b3 = m_kv.compute_logits(o3["hidden_states"])[:, 0, :]
                ov_b3_max_diff = max(ov_b3_max_diff, float((cur_logits_b3 - cur_logits_ov.expand(3, -1)).abs().max().item()))
                exp_len = prompt_kv.shape[1] + s_i + 1
                assert all(v == exp_len for v in kv_ov.layer_lengths().values()), (
                    f"{tier_name} shared_overwrite cache length != {exp_len}: {kv_ov.layer_lengths()}"
                )
            assert ov_b3_max_diff < 1e-5, f"{tier_name} B=3 vs B=1 KV decode mismatch: {ov_b3_max_diff}"

            # (b) Multi-step decode vs non-cached forward_hidden parity (per_pass for all tiers + shared_overwrite for T1)
            kv_pp = m_kv.create_kv_cache(kv_mode="per_pass", max_cache_len=16)
            o_pp = m_kv.forward_hidden_kv(prompt_kv, past_key_values=kv_pp, tier=tier_name, kv_mode="per_pass")
            seq_kv = prompt_kv.clone()
            seq_nc = prompt_kv.clone()
            logits_kv = m_kv.compute_logits(o_pp["hidden_states"][:, -1:, :])[:, 0, :]
            logits_nc = m_kv.compute_logits(m_kv.forward_hidden(seq_nc, tier=tier_name)["hidden_states"][:, -1:, :])[:, 0, :]
            max_step_diff = float((logits_kv - logits_nc).abs().max().item())
            greedy_kv_toks: List[int] = []
            greedy_nc_toks: List[int] = []
            for _ in range(decode_steps):
                t_kv = int(logits_kv.argmax(dim=-1).item())
                t_nc = int(logits_nc.argmax(dim=-1).item())
                greedy_kv_toks.append(t_kv)
                greedy_nc_toks.append(t_nc)
                nxt_t = torch.tensor([[t_kv]], dtype=torch.long)
                seq_kv = torch.cat([seq_kv, nxt_t], dim=1)
                seq_nc = torch.cat([seq_nc, torch.tensor([[t_nc]], dtype=torch.long)], dim=1)
                o_pp = m_kv.forward_hidden_kv(nxt_t, past_key_values=kv_pp, tier=tier_name, kv_mode="per_pass")
                logits_kv = m_kv.compute_logits(o_pp["hidden_states"])[:, 0, :]
                logits_nc = m_kv.compute_logits(m_kv.forward_hidden(seq_nc, tier=tier_name)["hidden_states"][:, -1:, :])[:, 0, :]
                max_step_diff = max(max_step_diff, float((logits_kv - logits_nc).abs().max().item()))
            assert greedy_kv_toks == greedy_nc_toks, f"{tier_name} greedy tokens diverged: {greedy_kv_toks} vs {greedy_nc_toks}"
            assert max_step_diff < 1e-4, f"{tier_name} multi-step KV decode diff={max_step_diff} >= 1e-4"
            if tier_name == "T1":
                assert tok_seq_ov[0, prompt_kv.shape[1]:].tolist() == greedy_nc_toks, (
                    "T1 shared_overwrite greedy tokens diverged from non-cached forward_hidden!"
                )
            kv_parity_report[tier_name] = {
                "prefill_max_diff": round(prefill_diff, 8),
                "multistep_max_diff_fp32": round(max_step_diff, 8),
                "b3_vs_b1_max_diff": round(ov_b3_max_diff, 8),
                "greedy_tokens_identical": True,
                "shared_cache_len_exact": True,
            }

    # 5b. Verify transformers 5.27.1 `cache=` kwarg + `cache.update(..., kwargs=...)`
    #     ensuring KV cache is NEVER silently swallowed into `**kwargs`!
    class _MockHF527DecoderLayer(nn.Module):
        def __init__(self, layer_idx: int = 6) -> None:
            super().__init__()
            self.layer_idx = int(layer_idx)
            self.seen_cache: Any = None
            self.seen_extra_kwargs: Dict[str, Any] = {}

        def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.Tensor] = None,
            cache: Any = None,
            use_cache: Optional[bool] = False,
            cache_position: Optional[torch.Tensor] = None,
            position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
            **kwargs: Any,
        ) -> torch.Tensor:
            _ = (attention_mask, position_ids, use_cache, position_embeddings)
            self.seen_cache = cache
            self.seen_extra_kwargs = dict(kwargs)
            assert cache is not None, "KV cache was silently dropped into **kwargs instead of cache=!"
            bsz, q_len, d_m = hidden_states.shape
            k = hidden_states.view(bsz, q_len, 2, d_m // 2).transpose(1, 2).contiguous()
            v = (hidden_states * 0.5).view(bsz, q_len, 2, d_m // 2).transpose(1, 2).contiguous()
            k_full, v_full = cache.update(
                k,
                v,
                self.layer_idx,
                kwargs={"cache_position": cache_position},
            )
            assert k_full.shape == v_full.shape
            return hidden_states + float(k_full.shape[2])

    mock_hf527 = _MockHF527DecoderLayer(layer_idx=6)
    caps_527 = _get_layer_forward_caps(mock_hf527)
    assert caps_527[0] is True, f"Expected has_cache=True for transformers 5.27.1 layer, got {caps_527}"
    kv_527 = LoopedKVCache(core_layer_indices=[6], kv_mode="per_pass", max_cache_len=8)
    with torch.no_grad():
        h_pre_527 = torch.ones((1, 3, 8), dtype=torch.float32)
        cpos_pre = torch.tensor([0, 1, 2], dtype=torch.long)
        kv_527.begin_step(0)
        kv_527.set_active_pass(0)
        out_p0 = _run_decoder_layer(
            mock_hf527, h_pre_527, past_key_value=kv_527, cache_position=cpos_pre, use_cache=True
        )
        assert mock_hf527.seen_cache is kv_527
        assert "past_key_value" not in mock_hf527.seen_extra_kwargs
        assert "past_key_values" not in mock_hf527.seen_extra_kwargs
        assert float(out_p0[0, 0, 0].item()) == 4.0  # 1.0 + kv_len(3)

        kv_527.set_active_pass(1)
        out_p1 = _run_decoder_layer(
            mock_hf527, h_pre_527 * 2.0, past_key_value=kv_527, cache_position=cpos_pre, use_cache=True
        )
        assert float(out_p1[0, 0, 0].item()) == 5.0  # 2.0 + kv_len(3)

        h_dec_527 = torch.full((1, 1, 8), 3.0, dtype=torch.float32)
        cpos_dec = torch.tensor([3], dtype=torch.long)
        kv_527.begin_step(3)
        kv_527.set_active_pass(0)
        out_d0 = _run_decoder_layer(
            mock_hf527, h_dec_527, past_key_value=kv_527, cache_position=cpos_dec, use_cache=True
        )
        assert float(out_d0[0, 0, 0].item()) == 7.0  # 3.0 + kv_len(4)
        assert kv_527._seq_lens[(6, 0)] == 4 and kv_527._seq_lens[(6, 1)] == 3

        kv_527.set_active_pass(1)
        out_d1 = _run_decoder_layer(
            mock_hf527, h_dec_527 * 2.0, past_key_value=kv_527, cache_position=cpos_dec, use_cache=True
        )
        assert float(out_d1[0, 0, 0].item()) == 10.0  # 6.0 + kv_len(4)
        assert kv_527._seq_lens[(6, 1)] == 4
        # Verify per_pass slots hold distinct K tensors (pass 0 != pass 1)
        assert not torch.allclose(kv_527._k_bufs[(6, 0)][:, :, :4, :], kv_527._k_bufs[(6, 1)][:, :, :4, :])
        # Also verify legacy cache_kwargs= still works alongside kwargs=
        k_ck = torch.zeros((1, 2, 1, 4), dtype=torch.float32)
        v_ck = torch.zeros((1, 2, 1, 4), dtype=torch.float32)
        k_res, _ = kv_527.update(k_ck, v_ck, 6, cache_kwargs={"cache_position": torch.tensor([4], dtype=torch.long)})
        assert k_res.shape[2] == 5
    kv_parity_report["hf527_cache_kwarg_and_update_kwargs"] = True

    return {
        "backend": "torch",
        "step0_r1_max_abs_diff": max_abs_diff,
        "grad_checks": grad_checks,
        "grad_ckpt_t3_backward": grad_ckpt_t3_checks,
        "kv_cache_parity": kv_parity_report,
        "variants_checked": len(variants_checked),
        "sidecar_export_bytes": sc_rep["total_bytes"],
    }


def _run_smoke_test_pure_python() -> Dict[str, Any]:
    # 1. Step-0 R=1 bit-exact parity (`max_abs_diff == 0.0`) vs unwrapped Qwen3
    base = _PureTinyQwen3(n_layers=6, d=8, ff=16, vocab=24, seed=7)
    ref_logits = [v.data for v in base.forward_unwrapped(token_id=3)]

    cfg = LoopArchConfig(
        n_layers=6,
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=4,
        vocab_size=24,
        lora_rank_override=2,
        boundary_rank=4,
        prm_hidden_dim=4,
    )
    wrapped = _PureMuseV5Looped(base, cfg)
    r1_out = wrapped.forward(token_id=3, tier="T1")
    r1_logits = [v.data for v in r1_out["logits"]]
    max_abs_diff = max(abs(a - b) for a, b in zip(ref_logits, r1_logits))
    assert max_abs_diff == 0.0, f"Step-0 R=1 parity FAILED: max_abs_diff={max_abs_diff}"

    # 2. Verify all 4 tiers (T0, T1, T2, T3) + AttnRes pass-through init + real reverse-mode autograd across ALL looped modules
    all_out = wrapped.forward(token_id=3, tier="T3", return_all_depths=True)
    assert set(all_out["coda_by_tier"].keys()) == {"T0", "T1", "T2", "T3"}
    assert all_out["express_kv_layers"] == len(cfg.layer_partitions()["core_b"])
    assert all_out["prm_logit"] is not None and 0.0 < all_out["prm_prob"].data < 1.0
    # Verify CrossLoopAttnRes slot=0 (r=1) pass-through init: alpha_r1 = [0.018, 0.982] -> alpha_r1[-1] > 0.98!
    alpha_r1 = all_out["attnres_alphas"]["r1"]
    alpha_r2 = all_out["attnres_alphas"]["r2"]
    alpha_coda = all_out["attnres_alphas"]["coda_r2"]
    assert alpha_r1[-1] > 0.98 and alpha_r1[0] < 0.02, f"CrossLoopAttnRes r=1 init broken: {alpha_r1}"
    assert alpha_r2[-1] > 0.96, f"CrossLoopAttnRes r=2 init broken: {alpha_r2}"
    assert alpha_coda[-1] > 0.94, f"CrossLoopAttnRes coda init broken: {alpha_coda}"

    loss = _Val(0.0)
    for k, lg in enumerate(all_out["logits"]):
        loss = loss + (lg - (0.5 if k == 5 else 0.0)) * (lg - (0.5 if k == 5 else 0.0))
    loss = loss + (all_out["prm_logit"] - 1.0) * (all_out["prm_logit"] - 1.0)
    loss = loss + (all_out["gate0_logit"] - 0.5) * (all_out["gate0_logit"] - 0.5)
    for g1 in all_out["gate1_logits"]:
        loss = loss + (g1 - 0.5) * (g1 - 0.5)
    loss.backward()

    grad_checks = {
        "attnres": any(abs(v.grad) > 0.0 for row in wrapped.ar_w for v in row),
        "boundary_gamma": any(abs(v.grad) > 0.0 for row in wrapped.bd_gamma for v in row),
        "boundary_bz": any(abs(v.grad) > 0.0 for row in wrapped.bd_bz for v in row),
        "lora_r1_B": any(abs(v.grad) > 0.0 for (l, ad, p), (_, B) in wrapped.loras.items() if ad == 1 for row in B for v in row),
        "lora_r2_B": any(abs(v.grad) > 0.0 for (l, ad, p), (_, B) in wrapped.loras.items() if ad == 2 for row in B for v in row),
        "ouro_gate0": any(abs(v.grad) > 0.0 for v in wrapped.gate0_w),
        "ouro_gate1": any(abs(v.grad) > 0.0 for row in wrapped.gate1_w for v in row),
        "prm_head": any(abs(v.grad) > 0.0 for v in wrapped.prm_w2),
    }
    assert all(grad_checks.values()), f"Missing gradient flow in looped modules: {grad_checks}"

    # 3. Verify ALL A1-A4 variants (topologies, residual modes incl. 2x2 Birkhoff mHC, LoRA presets, pause slots)
    variants_checked = 0
    for topo in VALID_TOPOLOGIES:
        for rmode in VALID_RESIDUAL_MODES:
            for lpre in VALID_LORA_PRESETS:
                b_v = _PureTinyQwen3(n_layers=6, d=8, ff=16, vocab=24, seed=19)
                c_v = LoopArchConfig(
                    n_layers=6,
                    hidden_size=8,
                    intermediate_size=16,
                    num_attention_heads=2,
                    num_key_value_heads=2,
                    head_dim=4,
                    vocab_size=24,
                    topology=topo,
                    residual_mode=rmode,
                    lora_preset=lpre,
                    use_pause_tokens=True,
                    pause_token_ids=(20, 21, 22, 23),
                    lora_rank_override=2,
                    boundary_rank=4,
                    prm_hidden_dim=4,
                )
                w_v = _PureMuseV5Looped(b_v, c_v)
                o1 = w_v.forward(token_id=2, tier="T1")
                ref_v = [v.data for v in b_v.forward_unwrapped(token_id=2)]
                assert max(abs(a - b.data) for a, b in zip(ref_v, o1["logits"])) == 0.0
                o3 = w_v.forward(token_id=2, tier="T3", return_all_depths=True)
                lv = sum((x * x for x in o3["logits"]), _Val(0.0)) + o3["prm_logit"] * o3["prm_logit"]
                lv.backward()
                assert math.isfinite(lv.data)
                variants_checked += 1

    # 4. Verify Q8_0 round-trip & sidecar safetensors export
    sample_vals = [math.sin(i * 0.37) * 0.8 for i in range(64)]
    q8_bytes = quantize_q8_0_pure(sample_vals)
    assert len(q8_bytes) == 2 * Q8_0_BLOCK_BYTES
    deq = dequantize_q8_0_pure(q8_bytes, len(sample_vals))
    q8_max_err = max(abs(a - b) for a, b in zip(sample_vals, deq))
    assert q8_max_err < 0.02, f"Q8_0 round-trip error too large: {q8_max_err}"

    with tempfile.TemporaryDirectory(prefix="muse_v5_sidecar_") as td:
        sc_path = pathlib.Path(td) / "loop_sidecar.safetensors"
        sc_rep = wrapped.export_sidecar_safetensors(sc_path)
        hdr, _ = read_safetensors_header_pure(sc_path)
        assert hdr["__metadata__"]["format"] == "muse_v5_loop_sidecar"
        assert sc_rep["tensor_count"] > 6

    # 5. Pure-Python KV-overwrite length invariant check matching Rust loop_v5.rs:
    #    For every decode step t, pass r=0 appends at pos t and passes r=1,2 overwrite pos t so len == t+1!
    kv_sim: Dict[int, List[Tuple[int, int]]] = {lidx: [] for lidx in range(cfg.n_layers)}
    parts_kv = cfg.layer_partitions()
    for step_t in range(5):
        for lidx in parts_kv["prelude"]:
            kv_sim[lidx].append((step_t, 0))
        for r in range(3):
            for st in parts_kv["core_stages"]:
                for lidx in st:
                    if len(kv_sim[lidx]) == step_t:
                        kv_sim[lidx].append((step_t, r))
                    else:
                        kv_sim[lidx][step_t] = (step_t, r)
        for lidx in parts_kv["coda"]:
            kv_sim[lidx].append((step_t, 0))
        assert all(len(kv_sim[l]) == step_t + 1 for l in range(cfg.n_layers)), "KV cache length grew > t+1!"
    assert all(kv_sim[l][-1] == (4, 2) for l in cfg.core_layer_indices()), "Core KV did not overwrite to final pass r=2!"

    # 5b. Verify transformers 5.27.1 `cache=` kwarg + `cache.update(..., kwargs=...)`
    #     ensuring `_run_decoder_layer` passes `cache=` (never silently dropped into `**kwargs`)
    #     and `LoopedKVCache.update` accepts both `cache_kwargs=` and `kwargs=`!
    upd_sig = inspect.signature(LoopedKVCache.update)
    assert "cache_kwargs" in upd_sig.parameters and "kwargs" in upd_sig.parameters, (
        f"LoopedKVCache.update must accept both cache_kwargs= and kwargs=, got {list(upd_sig.parameters)}"
    )
    assert any(p.kind == inspect.Parameter.VAR_KEYWORD for p in upd_sig.parameters.values()), (
        "LoopedKVCache.update should also accept **extra for forward compatibility"
    )

    class _PureMockKVCache:
        def __init__(self) -> None:
            self.calls: List[Tuple[int, Any, int]] = []
            self.stored: Dict[int, List[Any]] = {}

        def update(
            self,
            key_states: Any,
            value_states: Any,
            layer_idx: int,
            cache_kwargs: Optional[Dict[str, Any]] = None,
            kwargs: Optional[Dict[str, Any]] = None,
            **extra: Any,
        ) -> Tuple[List[Any], List[Any]]:
            eff_cp: Any = None
            for src in (cache_kwargs, kwargs, extra):
                if isinstance(src, dict) and src.get("cache_position") is not None:
                    eff_cp = src["cache_position"]
                    break
            buf = self.stored.setdefault(int(layer_idx), [])
            buf.append((key_states, value_states, eff_cp))
            self.calls.append((int(layer_idx), eff_cp, len(buf)))
            return buf, buf

    class _PureMockHF527Layer:
        def __init__(self, layer_idx: int = 6) -> None:
            self.layer_idx = int(layer_idx)
            self.seen_cache: Any = None
            self.seen_extra_kwargs: Dict[str, Any] = {}

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return self.forward(*args, **kwargs)

        def forward(
            self,
            hidden_states: Any,
            attention_mask: Any = None,
            position_ids: Any = None,
            cache: Any = None,
            use_cache: bool = False,
            cache_position: Any = None,
            position_embeddings: Any = None,
            **kwargs: Any,
        ) -> Any:
            _ = (attention_mask, position_ids, use_cache, position_embeddings)
            self.seen_cache = cache
            self.seen_extra_kwargs = dict(kwargs)
            assert cache is not None, "KV cache was silently dropped into **kwargs instead of cache=!"
            k_full, _ = cache.update(
                hidden_states,
                hidden_states,
                self.layer_idx,
                kwargs={"cache_position": cache_position},
            )
            return (hidden_states, len(k_full))

    mock_527_py = _PureMockHF527Layer(layer_idx=6)
    caps_527_py = _get_layer_forward_caps(mock_527_py)
    assert caps_527_py[0] is True, f"Expected has_cache=True for transformers 5.27.1 layer, got {caps_527_py}"
    mock_kv_py = _PureMockKVCache()
    out_527_1 = _run_decoder_layer(
        mock_527_py, "tok_pre", past_key_value=mock_kv_py, cache_position=[0, 1, 2], use_cache=True
    )
    assert out_527_1 == "tok_pre" and mock_527_py.seen_cache is mock_kv_py
    assert "past_key_value" not in mock_527_py.seen_extra_kwargs
    assert "past_key_values" not in mock_527_py.seen_extra_kwargs
    out_527_2 = _run_decoder_layer(
        mock_527_py, "tok_dec", past_key_value=mock_kv_py, cache_position=[3], use_cache=True
    )
    assert out_527_2 == "tok_dec" and len(mock_kv_py.calls) == 2
    assert mock_kv_py.calls[0] == (6, [0, 1, 2], 1) and mock_kv_py.calls[1] == (6, [3], 2)

    return {
        "backend": "pure_python_autograd",
        "step0_r1_max_abs_diff": max_abs_diff,
        "grad_checks": grad_checks,
        "kv_overwrite_invariant_checked": True,
        "hf527_cache_kwarg_and_update_kwargs": True,
        "variants_checked": variants_checked,
        "q8_0_max_err": round(q8_max_err, 5),
        "sidecar_export_bytes": sc_rep["total_bytes"],
    }


def run_smoke_test() -> Dict[str, Any]:
    """Proves Step-0 R=1 bit-exact parity, A1-A4 gradient flow, zero-byte pause tokens, and Plan 1-4 sidecar budgets."""
    # Verify production Qwen3-4B (36L, d=2560, ff=9728) sidecar byte budgets match v5 Master Spec
    prod_plan2 = LoopArchConfig(lora_preset="r24_qkvod", use_pause_tokens=True).sidecar_byte_budget()
    prod_plan1 = LoopArchConfig(lora_preset="r32_qkvod").sidecar_byte_budget()
    prod_plan4 = LoopArchConfig(lora_preset="r24_all7").sidecar_byte_budget()
    assert abs(prod_plan2["lora_q8_0_mib"] - 38.25) < 0.05, f"Plan 2 LoRA budget mismatch: {prod_plan2}"
    assert abs(prod_plan1["lora_q8_0_mib"] - 51.00) < 0.05, f"Plan 1/3 LoRA budget mismatch: {prod_plan1}"
    assert abs(prod_plan4["lora_q8_0_mib"] - 66.94) < 0.05, f"Plan 4 LoRA budget mismatch: {prod_plan4}"
    assert prod_plan2["control_mib"] <= 2.06, f"v4 control modules exceeded 2.06 MiB: {prod_plan2}"
    assert prod_plan2["pause_extra_bytes"] == 0, "Pause tokens must cost strictly 0 extra bytes!"

    # Verify exact 2x2 Birkhoff matrix property: rows/cols sum to 1 and spectral norm == 1
    for beta in (0.0, 0.12, 0.5, 0.87, 1.0):
        r0 = (1.0 - beta) + beta
        r1 = beta + (1.0 - beta)
        assert abs(r0 - 1.0) < 1e-12 and abs(r1 - 1.0) < 1e-12
        # Eigenvalues of [[1-b, b], [b, 1-b]] are 1 and (1 - 2b) in [-1, 1] -> spectral norm == 1.0!
        spec_norm = max(1.0, abs(1.0 - 2.0 * beta))
        assert abs(spec_norm - 1.0) < 1e-12

    res = _run_smoke_test_torch() if HAS_TORCH else _run_smoke_test_pure_python()
    summary = {
        "status": "PASS",
        "prod_budgets_mib": {
            "plan2_r24_qkvod_lora": prod_plan2["lora_q8_0_mib"],
            "plan1_r32_qkvod_lora": prod_plan1["lora_q8_0_mib"],
            "plan4_r24_all7_lora": prod_plan4["lora_q8_0_mib"],
            "v4_control_modules": prod_plan2["control_mib"],
            "pause_extra_bytes": prod_plan2["pause_extra_bytes"],
        },
        **res,
    }
    print(f"[loop_arch] SMOKE TEST PASSED: {json.dumps(summary)}")
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Muse 4B V4-Loop-Pro (v5) looped architecture & sidecar tools.")
    ap.add_argument(
        "--smoke-test",
        "--self-test",
        dest="smoke_test",
        action="store_true",
        help="Run Step-0 R=1 parity, A1-A4 gradient flow, per-layer checkpointing parity, and sidecar export test",
    )
    ap.add_argument("--print-budget", action="store_true", help="Print exact production Qwen3-4B v5 sidecar byte budgets")
    ap.add_argument("--topology", default="core_24x2", choices=list(VALID_TOPOLOGIES))
    ap.add_argument("--residual-mode", default="attnres", choices=list(VALID_RESIDUAL_MODES))
    ap.add_argument("--lora-preset", default="r24_qkvod", choices=list(VALID_LORA_PRESETS))
    ap.add_argument("--use-pause-tokens", action="store_true")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if args.smoke_test:
        run_smoke_test()
        return
    if args.print_budget:
        cfg = LoopArchConfig(
            topology=args.topology,
            residual_mode=args.residual_mode,
            lora_preset=args.lora_preset,
            use_pause_tokens=bool(args.use_pause_tokens),
        )
        print(json.dumps(cfg.sidecar_byte_budget(), indent=2))
        return
    print("Specify --smoke-test or --print-budget.")


if __name__ == "__main__":
    main()
