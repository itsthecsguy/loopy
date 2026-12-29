#!/usr/bin/env python3
"""Stage 4: Train a 2L/3L DFlash-2 drafter & export directly to a valid loopy GGUF v3 file.

Matches `crates/loopy-core/src/dflash2_config.rs`, `crates/loopy-core/src/dflash2_cpu_ref.rs`,
and `crates/loopy-engine/src/glimmer_weights.rs` 100% verbatim:

Metadata keys:
  - general.architecture = "dflash"
  - general.name
  - dflash.block_count = 2 (or 3)
  - dflash.context_length
  - dflash.embedding_length = target hidden_size (2560 for Qwen3-4B, 2048 for Qwen3-1.7B)
  - dflash.feed_forward_length (e.g. 6144; divisible by 512 for Q4qIlv4Pair!)
  - dflash.attention.head_count = 16
  - dflash.attention.head_count_kv = 4
  - dflash.attention.key_length = 128
  - dflash.attention.value_length = 128
  - dflash.attention.causal = false
  - dflash.attention.layer_norm_rms_epsilon = 1e-6
  - dflash.rope.freq_base = 1000000.0
  - dflash.rope.dimension_count = 128
  - dflash.block_size = 16
  - dflash.conv_kernel_size = 4
  - dflash.conv_group_size = 128
  - dflash.selector_rank = 64 (or 128)
  - dflash.selector_top_k = 16
  - dflash.target_layers = [t0, t1, t2, t3] (4 taps, I32 array)
  - dflash.attention.sliding_window = 0
  - dflash.logit_scale = 0.0
  - dflash.final_logit_softcapping = 0.0
  - dflash.selector_softcap_after_correction = false
  - tokenizer.ggml.mask_token_id = <u32>

Tensors (6 global + 15 per layer = 36 tensors for 2L, 51 tensors for 3L; GGML dims `[cols, rows]`):
  Global:
    fc.weight                      [len(target_layers)*d, d]   (F16 / BF16)
    enc.output_norm.weight         [d]                         (F32)
    output_norm.weight             [d]                         (F32)
    selector_hidden.weight         [d, selector_rank]          (BF16 / F16)
    selector_predecessor.weight    [selector_rank, vocab]      (BF16 / F16)
    selector_successor.weight      [selector_rank, vocab]      (BF16 / F16)
  Per layer il in 0..n_layers:
    blk.{il}.attn_norm.weight      [d]                         (F32)
    blk.{il}.ffn_norm.weight       [d]                         (F32)
    blk.{il}.attn_q_norm.weight    [head_dim]                  (F32)
    blk.{il}.attn_k_norm.weight    [head_dim]                  (F32)
    blk.{il}.attn_q.weight         [d, n_heads*head_dim]       (F16 / BF16)
    blk.{il}.attn_k.weight         [d, n_kv_heads*head_dim]    (F16 / BF16)
    blk.{il}.attn_v.weight         [d, n_kv_heads*head_dim]    (F16 / BF16)
    blk.{il}.attn_output.weight    [n_heads*head_dim, d]       (F16 / BF16)
    blk.{il}.ffn_gate.weight       [d, ff_dim]                 (F16 / BF16)
    blk.{il}.ffn_up.weight         [d, ff_dim]                 (F16 / BF16)
    blk.{il}.ffn_down.weight       [ff_dim, d]                 (F16 / BF16)
    blk.{il}.attn_conv_base        [d, conv_kernel, 2]         (F32, 3D — NO .weight suffix!)
    blk.{il}.attn_conv_proj.weight [d, 2*conv_kernel*groups]   (BF16 / F16)
    blk.{il}.ffn_conv_base         [d, conv_kernel, 2]         (F32, 3D — NO .weight suffix!)
    blk.{il}.ffn_conv_proj.weight  [d, 2*conv_kernel*groups]   (BF16 / F16)
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import struct
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Exact GGUF v3 binary constants (matching crates/loopy-gguf/src/gguf.rs & quant.rs)
# ---------------------------------------------------------------------------
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# enum gguf_metadata_value_type
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

# enum ggml_type (crates/loopy-gguf/src/quant.rs)
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_BF16 = 30


@dataclass
class DFlash2Spec:
    model_name: str = "dflash-Muse-Distill-2L"
    n_layers: int = 2
    context_length: int = 40960
    hidden_size: int = 2560
    ff_dim: int = 6144
    n_heads: int = 16
    n_kv_heads: int = 4
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    rope_dim: int = 128
    block_size: int = 16
    conv_kernel: int = 4
    conv_group_size: int = 128
    selector_rank: int = 64
    selector_top_k: int = 16
    target_layers: List[int] = field(default_factory=lambda: [6, 15, 24, 33])
    sliding_window: int = 0
    logit_scale: float = 0.0
    final_logit_softcap: float = 0.0
    softcap_after_correction: bool = False
    vocab_size: int = 151936
    mask_token_id: int = 151669

    def validate(self) -> None:
        if self.n_layers <= 0 or self.hidden_size <= 0 or self.ff_dim <= 0 or self.head_dim <= 0:
            raise ValueError("Invalid non-positive DFlash-2 dimension")
        if self.n_kv_heads <= 0 or self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"head_count {self.n_heads} must be a multiple of head_count_kv {self.n_kv_heads}")
        if self.block_size < 2:
            raise ValueError(f"block_size {self.block_size} must be >= 2")
        if self.conv_kernel <= 0 or self.conv_group_size <= 0 or self.hidden_size % self.conv_group_size != 0:
            raise ValueError(
                f"hidden_size {self.hidden_size} must be divisible by conv_group_size {self.conv_group_size}"
            )
        if self.selector_rank <= 0 or self.selector_top_k <= 0 or self.selector_top_k > self.vocab_size:
            raise ValueError("Invalid selector_rank / selector_top_k")
        if not self.target_layers:
            raise ValueError("target_layers must be non-empty")
        if self.rope_dim <= 0 or self.rope_dim > self.head_dim or self.rope_dim % 2 != 0:
            raise ValueError(f"rope_dim {self.rope_dim} must be even and <= head_dim {self.head_dim}")
        if not (0 <= self.mask_token_id < self.vocab_size):
            raise ValueError(f"mask_token_id {self.mask_token_id} out of vocab range {self.vocab_size}")

    @property
    def q_dim(self) -> int:
        return self.n_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def fc_in(self) -> int:
        return len(self.target_layers) * self.hidden_size

    @property
    def conv_groups(self) -> int:
        return self.hidden_size // self.conv_group_size

    @property
    def conv_proj_dim(self) -> int:
        return 2 * self.conv_kernel * self.conv_groups


def sample_dflash2_block_window(
    seq: Sequence[int],
    ctx_len_now: int,
    block_size: int,
) -> Tuple[List[int], int, List[int], List[int], List[int]]:
    """Slices `(ctx_ids, anchor_id, gt_tokens, ctx_positions, blk_positions)` matching `dflash2_cpu_ref.rs`.

    Context holds positions `0 .. n-1` (`ctx_ids = seq[:n]`).
    Block slot 0 sits at position `n` with `anchor = seq[n]`.
    Block slots `1 .. block_size-1` sit at positions `n+1 .. n+block_size-1` and predict
    `gt_tokens = seq[n+1 : n+block_size]`.
    """
    n = int(ctx_len_now)
    if n < 1 or n + block_size > len(seq):
        raise ValueError(f"Invalid DFlash-2 window: n={n}, block_size={block_size}, len(seq)={len(seq)}")
    ctx_ids = list(seq[:n])
    anchor_id = int(seq[n])
    gt_tokens = list(seq[n + 1 : n + block_size])
    ctx_positions = list(range(0, n))
    blk_positions = list(range(n, n + block_size))
    return ctx_ids, anchor_id, gt_tokens, ctx_positions, blk_positions


def build_selector_predecessors(anchor_id: int, sel_target: Sequence[int]) -> List[int]:
    """Builds exact predecessor tokens `[anchor_id, sel_target[0], ..., sel_target[K-2]]`.

    Ensures slot `i` (`1..block_size-1`) always conditions on the exact target greedy
    predecessor from slot `i - 1`, eliminating predecessor mismatch when `gt_tokens != t_argmax`.
    """
    if not sel_target:
        return []
    return [int(anchor_id)] + [int(t) for t in sel_target[:-1]]


def sample_window_anchors(
    seq_len: int,
    block_size: int,
    windows_per_seq: int,
    min_anchor: int = 16,
    rng: Optional[random.Random] = None,
    deterministic: bool = False,
) -> List[int]:
    """Selects sorted, unique anchor positions in `[lo, seq_len - block_size]`.

    Prefers anchoring inside the assistant response (`>= min_anchor`), falling back to
    `16` (or `1`) only if the sequence is too short after `min_anchor`.
    """
    max_ctx = seq_len - block_size
    if max_ctx < 1:
        raise ValueError(f"Sequence too short (len={seq_len}) for block_size={block_size}")
    lo = int(min_anchor)
    if lo > max_ctx:
        lo = min(16, max_ctx)
    lo = max(1, lo)

    span = max_ctx - lo
    # Cap windows so anchors stay well-spread across the available span
    max_possible = span + 1
    n_win = min(max(1, int(windows_per_seq)), max_possible)
    if n_win == 1:
        if deterministic or rng is None:
            return [(lo + max_ctx) // 2]
        return [rng.randint(lo, max_ctx)]

    anchors: List[int] = []
    seen = set()
    for wi in range(n_win):
        seg_lo = lo + (wi * (span + 1)) // n_win
        seg_hi = lo + ((wi + 1) * (span + 1)) // n_win - 1
        seg_hi = max(seg_lo, min(seg_hi, max_ctx))
        if deterministic or rng is None:
            pos = (seg_lo + seg_hi) // 2
        else:
            pos = rng.randint(seg_lo, seg_hi)
        if pos not in seen:
            seen.add(pos)
            anchors.append(pos)
    anchors.sort()
    return anchors


def format_dataset_row_parts(obj: Dict[str, Any]) -> Tuple[str, str]:
    """Returns `(prompt_prefix, assistant_completion)` matching Qwen3 ChatML."""
    sys_txt = str(obj.get("system") or "").strip()
    prompt_txt = str(obj.get("prompt") or "").strip()
    asst_txt = str(obj.get("assistant_text") or "").strip()
    if not asst_txt:
        if obj.get("thinking") and obj.get("answer"):
            asst_txt = f"<think>\n{str(obj['thinking']).strip()}\n</think>\n\n{str(obj['answer']).strip()}"
        else:
            asst_txt = str(obj.get("answer") or "").strip()
    if sys_txt:
        prefix = (
            f"<|im_start|>system\n{sys_txt}<|im_end|>\n"
            f"<|im_start|>user\n{prompt_txt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
    else:
        prefix = f"<|im_start|>user\n{prompt_txt}<|im_end|>\n<|im_start|>assistant\n"
    completion = f"{asst_txt}<|im_end|>\n"
    return prefix, completion


def split_train_eval_sequences(
    sequences: Sequence[Tuple[List[int], int]],
    eval_samples: int,
) -> Tuple[List[Tuple[List[int], int]], List[Tuple[List[int], int]]]:
    """Deterministically holds out the tail `eval_samples` sequences with zero train/eval overlap."""
    n = len(sequences)
    if eval_samples <= 0 or n < 4:
        return list(sequences), []
    n_eval = min(eval_samples, max(1, n // 10))
    return list(sequences[:-n_eval]), list(sequences[-n_eval:])


def default_target_layers(n_target_layers: int, n_taps: int = 4) -> List[int]:
    """Selects 4 evenly spaced target layer tap indices in `[1, n_target_layers - 1]`."""
    if n_target_layers <= n_taps:
        return list(range(1, n_target_layers + 1))[:n_taps]
    # Matches Qwen3-4B (36L -> [6, 15, 24, 33]) and Qwen3-1.7B (28L -> [5, 12, 19, 26])
    step = (n_target_layers - 1) / float(n_taps)
    taps = [max(1, min(n_target_layers - 1, int(round(step * (i + 0.7))))) for i in range(n_taps)]
    # Ensure strictly increasing
    for i in range(1, len(taps)):
        if taps[i] <= taps[i - 1]:
            taps[i] = min(n_target_layers, taps[i - 1] + 1)
    return taps


# ---------------------------------------------------------------------------
# Zero-dependency GGUF v3 binary writer (works with PyTorch OR plain floats)
# ---------------------------------------------------------------------------
def _encode_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _encode_f32_bytes(values: Any) -> bytes:
    if hasattr(values, "detach"):  # torch.Tensor
        import torch

        t = values.detach().to(device="cpu", dtype=torch.float32).contiguous()
        return t.numpy().tobytes()
    if hasattr(values, "astype"):  # numpy.ndarray
        import numpy as np  # type: ignore

        return np.ascontiguousarray(values, dtype=np.float32).tobytes()
    flat = list(values)
    return struct.pack(f"<{len(flat)}f", *flat)


def _encode_f16_bytes(values: Any) -> bytes:
    if hasattr(values, "detach"):
        import torch

        t = values.detach().to(device="cpu", dtype=torch.float16).contiguous()
        return t.numpy().tobytes()
    if hasattr(values, "astype"):
        import numpy as np  # type: ignore

        return np.ascontiguousarray(values, dtype=np.float16).tobytes()
    flat = list(values)
    return struct.pack(f"<{len(flat)}e", *flat)


def _f32_to_bf16_u16_round_even(v: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", float(v)))[0]
    exp = bits & 0x7F800000
    if exp == 0x7F800000:
        # Inf or NaN
        return (bits >> 16) | (1 if (bits & 0x007FFFFF) else 0)
    # Round-to-nearest-even
    rounding_bias = 0x7FFF + ((bits >> 16) & 1)
    return ((bits + rounding_bias) >> 16) & 0xFFFF


def _encode_bf16_bytes(values: Any) -> bytes:
    if hasattr(values, "detach"):
        import torch

        t = values.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        return t.view(torch.uint16).numpy().tobytes()
    flat = list(values)
    u16s = [_f32_to_bf16_u16_round_even(v) for v in flat]
    return struct.pack(f"<{len(u16s)}H", *u16s)


def _align_up(n: int, align: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    rem = n % align
    return n if rem == 0 else n + (align - rem)


class GgufV3Writer:
    """Minimal, spec-exact GGUF v3 binary writer verified against `loopy-gguf`."""

    def __init__(self) -> None:
        self._kvs: List[Tuple[str, int, bytes]] = []
        self._tensors: List[Tuple[str, Tuple[int, ...], int, bytes]] = []

    def add_str(self, key: str, val: str) -> None:
        self._kvs.append((key, GGUF_TYPE_STRING, _encode_gguf_str(val)))

    def add_u32(self, key: str, val: int) -> None:
        self._kvs.append((key, GGUF_TYPE_UINT32, struct.pack("<I", int(val))))

    def add_i32(self, key: str, val: int) -> None:
        self._kvs.append((key, GGUF_TYPE_INT32, struct.pack("<i", int(val))))

    def add_f32(self, key: str, val: float) -> None:
        self._kvs.append((key, GGUF_TYPE_FLOAT32, struct.pack("<f", float(val))))

    def add_bool(self, key: str, val: bool) -> None:
        self._kvs.append((key, GGUF_TYPE_BOOL, struct.pack("<B", 1 if val else 0)))

    def add_i32_array(self, key: str, vals: Sequence[int]) -> None:
        payload = struct.pack("<IQ", GGUF_TYPE_INT32, len(vals)) + struct.pack(
            f"<{len(vals)}i", *(int(v) for v in vals)
        )
        self._kvs.append((key, GGUF_TYPE_ARRAY, payload))

    def add_bool_array(self, key: str, vals: Sequence[bool]) -> None:
        payload = struct.pack("<IQ", GGUF_TYPE_BOOL, len(vals)) + struct.pack(
            f"<{len(vals)}B", *(1 if v else 0 for v in vals)
        )
        self._kvs.append((key, GGUF_TYPE_ARRAY, payload))

    def add_tensor(self, name: str, ggml_dims: Sequence[int], ggml_type: int, raw_bytes: bytes) -> None:
        nelem = 1
        for d in ggml_dims:
            nelem *= int(d)
        elem_bytes = {GGML_TYPE_F32: 4, GGML_TYPE_F16: 2, GGML_TYPE_BF16: 2}[ggml_type]
        if len(raw_bytes) != nelem * elem_bytes:
            raise ValueError(
                f"Tensor {name}: expected {nelem * elem_bytes} bytes for dims={ggml_dims} type={ggml_type}, got {len(raw_bytes)}"
            )
        self._tensors.append((name, tuple(int(d) for d in ggml_dims), int(ggml_type), raw_bytes))

    def write(self, path: pathlib.Path) -> int:
        path.parent.mkdir(parents=True, exist_ok=True)
        header = bytearray()
        header += GGUF_MAGIC
        header += struct.pack("<IQQ", GGUF_VERSION, len(self._tensors), len(self._kvs))

        for key, vtype, vbytes in self._kvs:
            header += _encode_gguf_str(key)
            header += struct.pack("<I", vtype)
            header += vbytes

        # Compute aligned offsets relative to the tensor data section
        offsets: List[int] = []
        cursor = 0
        for _, _, _, raw in self._tensors:
            cursor = _align_up(cursor, GGUF_DEFAULT_ALIGNMENT)
            offsets.append(cursor)
            cursor += len(raw)

        for (name, dims, gtype, _), off in zip(self._tensors, offsets):
            header += _encode_gguf_str(name)
            header += struct.pack("<I", len(dims))
            for d in dims:
                header += struct.pack("<Q", d)
            header += struct.pack("<IQ", gtype, off)

        data_start = _align_up(len(header), GGUF_DEFAULT_ALIGNMENT)
        header_pad = data_start - len(header)

        with path.open("wb") as f:
            f.write(header)
            if header_pad:
                f.write(b"\x00" * header_pad)
            written_data = 0
            for (_, _, _, raw), off in zip(self._tensors, offsets):
                if off > written_data:
                    f.write(b"\x00" * (off - written_data))
                    written_data = off
                f.write(raw)
                written_data += len(raw)
            total_bytes = data_start + written_data
        return total_bytes


def expected_dflash2_tensors(spec: DFlash2Spec) -> List[Tuple[str, Tuple[int, ...], str]]:
    """Returns canonical `(name, ggml_dims, kind)` list matching `glimmer_weights.rs` & `dflash2_cpu_ref.rs`."""
    d = spec.hidden_size
    hd = spec.head_dim
    q_dim = spec.q_dim
    kv_dim = spec.kv_dim
    ff = spec.ff_dim
    rank = spec.selector_rank
    vocab = spec.vocab_size
    proj_dim = spec.conv_proj_dim

    out: List[Tuple[str, Tuple[int, ...], str]] = [
        ("selector_hidden.weight", (d, rank), "selector"),
        ("selector_predecessor.weight", (rank, vocab), "selector"),
        ("selector_successor.weight", (rank, vocab), "selector"),
        ("fc.weight", (spec.fc_in, d), "mat"),
        ("enc.output_norm.weight", (d,), "f32"),
    ]
    for il in range(spec.n_layers):
        p = f"blk.{il}"
        out.extend(
            [
                (f"{p}.attn_conv_base", (d, spec.conv_kernel, 2), "f32"),
                (f"{p}.attn_conv_proj.weight", (d, proj_dim), "selector"),
                (f"{p}.ffn_conv_base", (d, spec.conv_kernel, 2), "f32"),
                (f"{p}.ffn_conv_proj.weight", (d, proj_dim), "selector"),
                (f"{p}.attn_q.weight", (d, q_dim), "mat"),
                (f"{p}.attn_k.weight", (d, kv_dim), "mat"),
                (f"{p}.attn_v.weight", (d, kv_dim), "mat"),
                (f"{p}.attn_output.weight", (q_dim, d), "mat"),
                (f"{p}.ffn_gate.weight", (d, ff), "mat"),
                (f"{p}.ffn_up.weight", (d, ff), "mat"),
                (f"{p}.ffn_down.weight", (ff, d), "mat"),
                (f"{p}.attn_norm.weight", (d,), "f32"),
                (f"{p}.ffn_norm.weight", (d,), "f32"),
                (f"{p}.attn_q_norm.weight", (hd,), "f32"),
                (f"{p}.attn_k_norm.weight", (hd,), "f32"),
            ]
        )
    out.append(("output_norm.weight", (d,), "f32"))
    return out


def write_dflash2_gguf(
    output_path: pathlib.Path,
    spec: DFlash2Spec,
    tensors: Dict[str, Any],
    mat_dtype: str = "f16",
    selector_dtype: str = "bf16",
) -> int:
    """Writes a complete, validated DFlash-2 GGUF v3 file parseable by `loopy-gguf` & `DFlash2Config`."""
    spec.validate()
    w = GgufV3Writer()

    # Exact metadata keys required by crates/loopy-core/src/dflash2_config.rs
    w.add_str("general.architecture", "dflash")
    w.add_str("general.name", spec.model_name)
    w.add_u32("general.file_type", 1 if mat_dtype == "f16" else 30)
    w.add_u32("dflash.block_count", spec.n_layers)
    w.add_u32("dflash.context_length", spec.context_length)
    w.add_u32("dflash.embedding_length", spec.hidden_size)
    w.add_u32("dflash.feed_forward_length", spec.ff_dim)
    w.add_u32("dflash.attention.head_count", spec.n_heads)
    w.add_u32("dflash.attention.head_count_kv", spec.n_kv_heads)
    w.add_bool("dflash.attention.causal", False)
    w.add_f32("dflash.rope.freq_base", spec.rope_theta)
    w.add_u32("dflash.rope.dimension_count", spec.rope_dim)
    w.add_f32("dflash.attention.layer_norm_rms_epsilon", spec.rms_norm_eps)
    w.add_u32("dflash.attention.key_length", spec.head_dim)
    w.add_u32("dflash.attention.value_length", spec.head_dim)
    w.add_u32("dflash.block_size", spec.block_size)
    w.add_u32("dflash.conv_kernel_size", spec.conv_kernel)
    w.add_u32("dflash.conv_group_size", spec.conv_group_size)
    w.add_u32("dflash.selector_rank", spec.selector_rank)
    w.add_u32("dflash.selector_top_k", spec.selector_top_k)
    w.add_i32_array("dflash.target_layers", spec.target_layers)
    w.add_u32("dflash.attention.sliding_window", spec.sliding_window)
    if spec.sliding_window > 0:
        w.add_bool_array("dflash.attention.sliding_window_pattern", [True] * spec.n_layers)
    w.add_f32("dflash.logit_scale", spec.logit_scale)
    w.add_f32("dflash.final_logit_softcapping", spec.final_logit_softcap)
    w.add_bool("dflash.selector_softcap_after_correction", spec.softcap_after_correction)
    w.add_u32("tokenizer.ggml.mask_token_id", spec.mask_token_id)

    mat_gtype = GGML_TYPE_F16 if mat_dtype == "f16" else GGML_TYPE_BF16
    sel_gtype = GGML_TYPE_BF16 if selector_dtype == "bf16" else GGML_TYPE_F16

    expected = expected_dflash2_tensors(spec)
    missing = [name for name, _, _ in expected if name not in tensors]
    if missing:
        raise KeyError(f"Missing DFlash-2 tensors for export: {missing}")

    for name, ggml_dims, kind in expected:
        arr = tensors[name]
        if kind == "f32":
            w.add_tensor(name, ggml_dims, GGML_TYPE_F32, _encode_f32_bytes(arr))
        elif kind == "selector":
            raw = _encode_bf16_bytes(arr) if sel_gtype == GGML_TYPE_BF16 else _encode_f16_bytes(arr)
            w.add_tensor(name, ggml_dims, sel_gtype, raw)
        else:
            raw = _encode_f16_bytes(arr) if mat_gtype == GGML_TYPE_F16 else _encode_bf16_bytes(arr)
            w.add_tensor(name, ggml_dims, mat_gtype, raw)

    return w.write(output_path)


# ---------------------------------------------------------------------------
# PyTorch 2L/3L DFlash-2 Drafter Architecture (1:1 with dflash2_cpu_ref.rs)
# ---------------------------------------------------------------------------
def build_torch_dflash2_model(spec: DFlash2Spec):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig = x.dtype
            xf = x.to(torch.float32)
            inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (xf * inv * self.weight).to(orig)

    def apply_rope_neox(x: torch.Tensor, positions: torch.Tensor, theta: float, rope_dim: int) -> torch.Tensor:
        """Rotate-half NeoX RoPE matching `rope_neox_inplace` in `crates/loopy-core/src/ops.rs`.
        x: [B, T, H, D], positions: [T] or [B, T]
        """
        orig = x.dtype
        half = rope_dim // 2
        inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) * 2.0 / rope_dim))
        pos_f = positions.to(torch.float32)
        if pos_f.ndim == 1:
            ang = torch.outer(pos_f, inv_freq)[None, :, None, :]  # [1, T, 1, half]
        else:
            ang = (pos_f.unsqueeze(-1) * inv_freq[None, None, :]).unsqueeze(2)  # [B, T, 1, half]
        cos = ang.cos()
        sin = ang.sin()
        x_rot = x[..., :rope_dim].to(torch.float32)
        a, b = x_rot[..., :half], x_rot[..., half:]
        y_rot = torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1).to(orig)
        if rope_dim < x.shape[-1]:
            return torch.cat([y_rot, x[..., rope_dim:]], dim=-1)
        return y_rot

    class DFlash2Layer(nn.Module):
        def __init__(self, s: DFlash2Spec) -> None:
            super().__init__()
            self.spec = s
            d = s.hidden_size
            hd = s.head_dim
            self.attn_norm = RMSNorm(d, s.rms_norm_eps)
            self.ffn_norm = RMSNorm(d, s.rms_norm_eps)
            self.attn_q_norm = RMSNorm(hd, s.rms_norm_eps)
            self.attn_k_norm = RMSNorm(hd, s.rms_norm_eps)

            self.attn_q = nn.Linear(d, s.q_dim, bias=False)
            self.attn_k = nn.Linear(d, s.kv_dim, bias=False)
            self.attn_v = nn.Linear(d, s.kv_dim, bias=False)
            self.attn_output = nn.Linear(s.q_dim, d, bias=False)

            self.ffn_gate = nn.Linear(d, s.ff_dim, bias=False)
            self.ffn_up = nn.Linear(d, s.ff_dim, bias=False)
            self.ffn_down = nn.Linear(s.ff_dim, d, bias=False)

            # [2, conv_kernel, d] in PyTorch == GGML [d, conv_kernel, 2]
            base_init = torch.zeros(2, s.conv_kernel, d, dtype=torch.float32)
            base_init[:, 0, :] = 1.0  # identity at tap=0
            self.attn_conv_base = nn.Parameter(base_init.clone())
            self.attn_conv_proj = nn.Linear(d, s.conv_proj_dim, bias=False)
            nn.init.zeros_(self.attn_conv_proj.weight)

            self.ffn_conv_base = nn.Parameter(base_init.clone())
            self.ffn_conv_proj = nn.Linear(d, s.conv_proj_dim, bias=False)
            nn.init.zeros_(self.ffn_conv_proj.weight)

        def _dyn_conv(
            self, x: torch.Tensor, dyn: torch.Tensor, base: torch.Tensor, side: int
        ) -> torch.Tensor:
            """Exact out-of-place dynamic block convolution matching `CpuDFlash2Drafter::conv`."""
            # x: [B, T, d], dyn: [B, T, 2 * kernel * groups], base: [2, kernel, d]
            bsz, tlen, _ = x.shape
            k = self.spec.conv_kernel
            g = self.spec.conv_groups
            gs = self.spec.conv_group_size
            # dyn reshaped: [B, T, 2, k, g]
            dyn_s = dyn.view(bsz, tlen, 2, k, g)[:, :, side]  # [B, T, k, g]
            n_taps = min(k, tlen)
            acc: Optional[torch.Tensor] = None
            for tap in range(n_taps):
                c_dyn = dyn_s[:, tap:, tap, :].repeat_interleave(gs, dim=-1)  # [B, T-tap, d]
                c_base = base[side, tap, :].to(x.dtype)[None, None, :]
                term = (c_dyn + c_base) * x[:, : tlen - tap, :]
                if tap > 0:
                    term = F.pad(term, (0, 0, tap, 0))
                acc = term if acc is None else (acc + term)
            return acc if acc is not None else torch.zeros_like(x)

        def _ffn_block(self, f: torch.Tensor) -> torch.Tensor:
            hf = self.ffn_norm(f)
            dyn_f = self.ffn_conv_proj(hf)
            cf = self._dyn_conv(hf, dyn_f, self.ffn_conv_base, side=0)
            ffn_out = self.ffn_down(F.silu(self.ffn_gate(cf)) * self.ffn_up(cf))
            ffn_out = self._dyn_conv(ffn_out, dyn_f, self.ffn_conv_base, side=1)
            return f + ffn_out

        def forward(
            self,
            x: torch.Tensor,
            ctx_g: torch.Tensor,
            ctx_positions: torch.Tensor,
            blk_positions: torch.Tensor,
        ) -> torch.Tensor:
            s = self.spec
            bsz, n_blk, _ = x.shape
            n_ctx = ctx_g.shape[1]

            # 1. Attention block with input/output dynamic convolution
            h = self.attn_norm(x)
            dyn_a = self.attn_conv_proj(h)
            c_in = self._dyn_conv(h, dyn_a, self.attn_conv_base, side=0)

            q = self.attn_q(c_in).view(bsz, n_blk, s.n_heads, s.head_dim)
            k_blk = self.attn_k(c_in).view(bsz, n_blk, s.n_kv_heads, s.head_dim)
            v_blk = self.attn_v(c_in).view(bsz, n_blk, s.n_kv_heads, s.head_dim)

            k_ctx = self.attn_k(ctx_g).view(bsz, n_ctx, s.n_kv_heads, s.head_dim)
            v_ctx = self.attn_v(ctx_g).view(bsz, n_ctx, s.n_kv_heads, s.head_dim)

            q = apply_rope_neox(self.attn_q_norm(q), blk_positions, s.rope_theta, s.rope_dim)
            k_blk = apply_rope_neox(self.attn_k_norm(k_blk), blk_positions, s.rope_theta, s.rope_dim)
            k_ctx = apply_rope_neox(self.attn_k_norm(k_ctx), ctx_positions, s.rope_theta, s.rope_dim)

            k_all = torch.cat([k_ctx, k_blk], dim=1)  # [B, n_ctx + n_blk, n_kv, hd]
            v_all = torch.cat([v_ctx, v_blk], dim=1)

            # GQA expand KV -> Q heads
            rep = s.n_heads // s.n_kv_heads
            k_all = k_all.repeat_interleave(rep, dim=2).transpose(1, 2)  # [B, nh, S, hd]
            v_all = v_all.repeat_interleave(rep, dim=2).transpose(1, 2)
            q_t = q.transpose(1, 2)  # [B, nh, n_blk, hd]

            # Non-causal attention over [context, whole block]
            attn_out = F.scaled_dot_product_attention(q_t, k_all, v_all, is_causal=False)
            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, n_blk, s.q_dim)
            y = self.attn_output(attn_out)
            y = self._dyn_conv(y, dyn_a, self.attn_conv_base, side=1)
            return self._ffn_block(x + y)

        def forward_batched_shared_ctx(
            self,
            x: torch.Tensor,
            ctx_g_full: torch.Tensor,
            ctx_positions: torch.Tensor,
            blk_positions: torch.Tensor,
            attn_mask: torch.Tensor,
        ) -> torch.Tensor:
            """Batched forward for W block windows sharing one target context prefix.

            x:             [W, n_blk, d]
            ctx_g_full:    [1, max_n, d]
            ctx_positions: [max_n]
            blk_positions: [W, n_blk]
            attn_mask:     [W, 1, 1 or n_blk, max_n + n_blk] bool (True = attend)
            """
            s = self.spec
            w_cnt, n_blk, _ = x.shape
            max_n = ctx_g_full.shape[1]

            # 1. Batched attention input norm + dynamic conv across all W windows
            h = self.attn_norm(x)
            dyn_a = self.attn_conv_proj(h)
            c_in = self._dyn_conv(h, dyn_a, self.attn_conv_base, side=0)

            q = self.attn_q(c_in).view(w_cnt, n_blk, s.n_heads, s.head_dim)
            k_blk = self.attn_k(c_in).view(w_cnt, n_blk, s.n_kv_heads, s.head_dim)
            v_blk = self.attn_v(c_in).view(w_cnt, n_blk, s.n_kv_heads, s.head_dim)

            # Shared context K/V projected ONCE for 0..max_n-1
            k_ctx = self.attn_k(ctx_g_full).view(1, max_n, s.n_kv_heads, s.head_dim)
            v_ctx = self.attn_v(ctx_g_full).view(1, max_n, s.n_kv_heads, s.head_dim)

            q = apply_rope_neox(self.attn_q_norm(q), blk_positions, s.rope_theta, s.rope_dim)
            k_blk = apply_rope_neox(self.attn_k_norm(k_blk), blk_positions, s.rope_theta, s.rope_dim)
            k_ctx = apply_rope_neox(self.attn_k_norm(k_ctx), ctx_positions, s.rope_theta, s.rope_dim)

            rep = s.n_heads // s.n_kv_heads
            k_ctx_t = k_ctx.transpose(1, 2)  # [1, n_kv, max_n, hd]
            v_ctx_t = v_ctx.transpose(1, 2)
            k_blk_t = k_blk.transpose(1, 2)  # [W, n_kv, n_blk, hd]
            v_blk_t = v_blk.transpose(1, 2)

            if rep > 1:
                k_ctx_t = k_ctx_t.unsqueeze(2).expand(1, s.n_kv_heads, rep, max_n, s.head_dim).reshape(
                    1, s.n_heads, max_n, s.head_dim
                )
                v_ctx_t = v_ctx_t.unsqueeze(2).expand(1, s.n_kv_heads, rep, max_n, s.head_dim).reshape(
                    1, s.n_heads, max_n, s.head_dim
                )
                k_blk_t = k_blk_t.unsqueeze(2).expand(w_cnt, s.n_kv_heads, rep, n_blk, s.head_dim).reshape(
                    w_cnt, s.n_heads, n_blk, s.head_dim
                )
                v_blk_t = v_blk_t.unsqueeze(2).expand(w_cnt, s.n_kv_heads, rep, n_blk, s.head_dim).reshape(
                    w_cnt, s.n_heads, n_blk, s.head_dim
                )

            k_all = torch.cat([k_ctx_t.expand(w_cnt, s.n_heads, max_n, s.head_dim), k_blk_t], dim=2)
            v_all = torch.cat([v_ctx_t.expand(w_cnt, s.n_heads, max_n, s.head_dim), v_blk_t], dim=2)
            q_t = q.transpose(1, 2)  # [W, nh, n_blk, hd]

            attn_out = F.scaled_dot_product_attention(q_t, k_all, v_all, attn_mask=attn_mask, is_causal=False)
            attn_out = attn_out.transpose(1, 2).contiguous().view(w_cnt, n_blk, s.q_dim)
            y = self.attn_output(attn_out)
            y = self._dyn_conv(y, dyn_a, self.attn_conv_base, side=1)
            return self._ffn_block(x + y)

    class DFlash2Drafter(nn.Module):
        def __init__(self, s: DFlash2Spec) -> None:
            super().__init__()
            self.spec = s
            self.fc = nn.Linear(s.fc_in, s.hidden_size, bias=False)
            self.enc_norm = RMSNorm(s.hidden_size, s.rms_norm_eps)
            self.layers = nn.ModuleList([DFlash2Layer(s) for _ in range(s.n_layers)])
            self.output_norm = RMSNorm(s.hidden_size, s.rms_norm_eps)
            self.selector_hidden = nn.Linear(s.hidden_size, s.selector_rank, bias=False)
            self.selector_predecessor = nn.Embedding(s.vocab_size, s.selector_rank)
            self.selector_successor = nn.Embedding(s.vocab_size, s.selector_rank)
            nn.init.normal_(self.selector_predecessor.weight, std=0.02)
            nn.init.normal_(self.selector_successor.weight, std=0.02)

        def forward(
            self,
            taps_cat: torch.Tensor,
            block_embeds: torch.Tensor,
            ctx_positions: torch.Tensor,
            blk_positions: torch.Tensor,
        ) -> torch.Tensor:
            ctx_g = self.enc_norm(self.fc(taps_cat))
            x = block_embeds
            for layer in self.layers:
                x = layer(x, ctx_g, ctx_positions, blk_positions)
            return self.output_norm(x)

        def forward_multi_window(
            self,
            taps_full: torch.Tensor,
            block_embeds: torch.Tensor,
            anchor_positions: torch.Tensor,
        ) -> torch.Tensor:
            """Exact batched forward for W block windows sharing one target context prefix.

            taps_full:        [1, max_n, fc_in]
            block_embeds:     [W, block_size, d]
            anchor_positions: [W] context lengths n_w (1 <= n_w <= max_n)
            Returns:          [W, block_size, d]
            """
            w_cnt, n_blk, _ = block_embeds.shape
            max_n = taps_full.shape[1]
            device = block_embeds.device

            ctx_g_full = self.enc_norm(self.fc(taps_full))  # [1, max_n, d]
            ctx_positions = torch.arange(max_n, device=device, dtype=torch.long)
            blk_offsets = torch.arange(n_blk, device=device, dtype=torch.long)
            blk_positions = anchor_positions.unsqueeze(1) + blk_offsets.unsqueeze(0)  # [W, n_blk]

            if self.spec.sliding_window > 0:
                sw = self.spec.sliding_window
                first_vis = (blk_positions - sw + 1).clamp_min(0)  # [W, n_blk]
                ctx_vis = (ctx_positions[None, None, :] < anchor_positions[:, None, None]) & (
                    ctx_positions[None, None, :] >= first_vis.unsqueeze(-1)
                )  # [W, n_blk, max_n]
                blk_vis = (blk_offsets[:, None] < blk_offsets[None, :]) | (
                    (blk_offsets[:, None] - blk_offsets[None, :]) < sw
                )  # [n_blk, n_blk]
                attn_mask = torch.cat(
                    [ctx_vis, blk_vis.unsqueeze(0).expand(w_cnt, n_blk, n_blk)], dim=-1
                ).unsqueeze(1)  # [W, 1, n_blk, max_n + n_blk]
            else:
                ctx_vis = ctx_positions.unsqueeze(0) < anchor_positions.unsqueeze(1)  # [W, max_n]
                blk_vis = torch.ones((w_cnt, n_blk), device=device, dtype=torch.bool)
                attn_mask = torch.cat([ctx_vis, blk_vis], dim=1)[:, None, None, :]  # [W, 1, 1, max_n + n_blk]

            x = block_embeds
            for layer in self.layers:
                x = layer.forward_batched_shared_ctx(x, ctx_g_full, ctx_positions, blk_positions, attn_mask)
            return self.output_norm(x)

        def export_gguf_tensors(self) -> Dict[str, Any]:
            sd: Dict[str, Any] = {
                "fc.weight": self.fc.weight,
                "enc.output_norm.weight": self.enc_norm.weight,
                "output_norm.weight": self.output_norm.weight,
                "selector_hidden.weight": self.selector_hidden.weight,
                "selector_predecessor.weight": self.selector_predecessor.weight,
                "selector_successor.weight": self.selector_successor.weight,
            }
            for il, layer in enumerate(self.layers):
                p = f"blk.{il}"
                sd[f"{p}.attn_norm.weight"] = layer.attn_norm.weight
                sd[f"{p}.ffn_norm.weight"] = layer.ffn_norm.weight
                sd[f"{p}.attn_q_norm.weight"] = layer.attn_q_norm.weight
                sd[f"{p}.attn_k_norm.weight"] = layer.attn_k_norm.weight
                sd[f"{p}.attn_q.weight"] = layer.attn_q.weight
                sd[f"{p}.attn_k.weight"] = layer.attn_k.weight
                sd[f"{p}.attn_v.weight"] = layer.attn_v.weight
                sd[f"{p}.attn_output.weight"] = layer.attn_output.weight
                sd[f"{p}.ffn_gate.weight"] = layer.ffn_gate.weight
                sd[f"{p}.ffn_up.weight"] = layer.ffn_up.weight
                sd[f"{p}.ffn_down.weight"] = layer.ffn_down.weight
                sd[f"{p}.attn_conv_base"] = layer.attn_conv_base
                sd[f"{p}.attn_conv_proj.weight"] = layer.attn_conv_proj.weight
                sd[f"{p}.ffn_conv_base"] = layer.ffn_conv_base
                sd[f"{p}.ffn_conv_proj.weight"] = layer.ffn_conv_proj.weight
            return sd

    return DFlash2Drafter(spec)


# ---------------------------------------------------------------------------
# Dataset loading & Target feature/logit extraction helpers
# ---------------------------------------------------------------------------
def _load_tokenized_jsonl(
    path: pathlib.Path,
    tokenizer: Any,
    min_len: int,
    max_seq_len: int,
    label: str,
) -> List[Tuple[List[int], int]]:
    """Loads `(token_ids, min_anchor)` pairs from a JSONL file.

    When a row contains pre-tokenized `token_ids` (from `04a_gen_onpolicy_rollouts.py`),
    uses those exact IDs verbatim with zero BPE round-trip drift!
    """
    seqs: List[Tuple[List[int], int]] = []
    exact_id_rows = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            raw_ids = obj.get("token_ids")
            if isinstance(raw_ids, list) and raw_ids and isinstance(raw_ids[0], int):
                ids = [int(t) for t in raw_ids[:max_seq_len]]
                prompt_len = int(obj.get("prompt_len", 16))
                exact_id_rows += 1
            else:
                prefix, completion = format_dataset_row_parts(obj)
                p_ids = tokenizer.encode(prefix, add_special_tokens=False)
                a_ids = tokenizer.encode(completion, add_special_tokens=False)
                ids = (p_ids + a_ids)[:max_seq_len]
                prompt_len = len(p_ids)
            if len(ids) >= min_len:
                seqs.append((ids, max(16, prompt_len)))
    print(
        f"[04_train_dflash2] Loaded {len(seqs)} {label} sequences from {path} "
        f"(exact_token_ids={exact_id_rows})."
    )
    return seqs


def _extract_target_taps_and_slot_logits(
    target: Any,
    full_ids: Any,
    max_n: int,
    anchors: Sequence[int],
    spec: DFlash2Spec,
    use_fast_sliced_head: bool,
) -> Tuple[Any, Any]:
    """Runs one frozen target forward pass and returns `(taps_full, t_slot_logits)`.

    taps_full:     [1, max_n, fc_in] (BF16)
    t_slot_logits: [W, K, vocab_size] (FP32) where K = block_size - 1
    """
    import torch

    k_slots = spec.block_size - 1
    w_cnt = len(anchors)
    slot_pos = torch.tensor(
        [[n + s for s in range(k_slots)] for n in anchors],
        device=full_ids.device,
        dtype=torch.long,
    )  # [W, K]

    with torch.no_grad():
        if use_fast_sliced_head:
            base_out = target.model(input_ids=full_ids, output_hidden_states=True, use_cache=False)
            taps_full = torch.cat(
                [base_out.hidden_states[l][:, :max_n, :] for l in spec.target_layers], dim=-1
            ).to(torch.bfloat16)
            slot_hidden = base_out.last_hidden_state[:, slot_pos.reshape(-1), :]  # [1, W*K, d]
            t_slot_logits = target.lm_head(slot_hidden)[0].to(torch.float32).view(w_cnt, k_slots, -1)
        else:
            t_out = target(input_ids=full_ids, output_hidden_states=True, use_cache=False)
            taps_full = torch.cat(
                [t_out.hidden_states[l][:, :max_n, :] for l in spec.target_layers], dim=-1
            ).to(torch.bfloat16)
            t_slot_logits = t_out.logits[0][slot_pos.reshape(-1)].to(torch.float32).view(w_cnt, k_slots, -1)
    return taps_full, t_slot_logits


def _evaluate_drafter_acceptance(
    drafter: Any,
    drafter_fn: Callable[..., Any],
    target: Any,
    eval_sequences: Sequence[Tuple[List[int], int]],
    spec: DFlash2Spec,
    embed_weight: Any,
    lm_head_weight: Any,
    device: Any,
    eval_windows_per_seq: int,
    use_fast_sliced_head: bool,
) -> Dict[str, float]:
    """True simulated DFlash-2 inference-time greedy walk evaluation on held-out sequences.

    Matches `CpuDFlash2Drafter::walk()` in `crates/loopy-core/src/dflash2_cpu_ref.rs` verbatim:
    each slot `s` conditions on the drafter's OWN chosen predecessor from slot `s - 1` (NOT
    teacher-forced), and counts exact prefix acceptance length against `target` greedy argmax.
    """
    import torch
    import torch.nn.functional as F

    k_slots = spec.block_size - 1
    top_k = spec.selector_top_k

    was_training = drafter.training
    drafter.eval()

    total_acc = 0.0
    total_unary_acc = 0.0
    total_onpolicy_agree = 0.0
    slot_prefix_hits = torch.zeros(k_slots, device=device, dtype=torch.float64)
    total_windows = 0

    with torch.no_grad():
        for seq, min_anchor in eval_sequences:
            anchors = sample_window_anchors(
                len(seq),
                spec.block_size,
                eval_windows_per_seq,
                min_anchor=min_anchor,
                deterministic=True,
            )
            w_cnt = len(anchors)
            max_n = anchors[-1]
            need_len = max_n + spec.block_size
            full_ids = torch.tensor([seq[:need_len]], device=device, dtype=torch.long)

            taps_full, t_slot_logits = _extract_target_taps_and_slot_logits(
                target=target,
                full_ids=full_ids,
                max_n=max_n,
                anchors=anchors,
                spec=spec,
                use_fast_sliced_head=use_fast_sliced_head,
            )
            t_argmax = t_slot_logits.argmax(dim=-1)  # [W, K]

            anchor_ids = torch.tensor([seq[n] for n in anchors], device=device, dtype=torch.long)
            gt_t = torch.tensor([seq[n + 1 : n + spec.block_size] for n in anchors], device=device, dtype=torch.long)
            blk_ids = torch.full((w_cnt, spec.block_size), spec.mask_token_id, device=device, dtype=torch.long)
            blk_ids[:, 0] = anchor_ids
            blk_embeds = F.embedding(blk_ids, embed_weight).to(torch.bfloat16)
            anchor_pos_t = torch.tensor(anchors, device=device, dtype=torch.long)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                h_out = drafter_fn(taps_full, blk_embeds, anchor_pos_t)  # [W, block_size, d]
                h_slots = h_out[:, 1:, :]  # [W, K, d]
                logits = F.linear(h_slots.to(lm_head_weight.dtype), lm_head_weight).to(torch.float32)  # [W, K, V]

            unary_top, cand_ids = torch.topk(logits, k=top_k, dim=-1)  # [W, K, top_k]
            gates = drafter.selector_hidden(h_slots.to(drafter.selector_hidden.weight.dtype)).to(torch.float32)  # [W, K, rank]

            # Sequential greedy walk matching CpuDFlash2Drafter::walk()
            row_idx = torch.arange(w_cnt, device=device)
            prev_tok = anchor_ids
            drafted_slots: List[Any] = []
            for s in range(k_slots):
                prev_vec = drafter.selector_predecessor(prev_tok).to(torch.float32) * gates[:, s, :]  # [W, rank]
                succ_vecs = drafter.selector_successor(cand_ids[:, s, :]).to(torch.float32)  # [W, top_k, rank]
                scores_s = unary_top[:, s, :] + (succ_vecs * prev_vec.unsqueeze(1)).sum(dim=-1)  # [W, top_k]
                best_idx = scores_s.argmax(dim=-1)  # [W]
                chosen = cand_ids[row_idx, s, best_idx]  # [W]
                drafted_slots.append(chosen)
                prev_tok = chosen
            drafted = torch.stack(drafted_slots, dim=1)  # [W, K]

            matches = drafted == t_argmax
            prefix_ok = torch.cumprod(matches.to(torch.int64), dim=1)  # [W, K]
            total_acc += float(prefix_ok.sum().item())
            slot_prefix_hits += prefix_ok.sum(dim=0).to(torch.float64)

            unary_matches = cand_ids[:, :, 0] == t_argmax
            unary_prefix_ok = torch.cumprod(unary_matches.to(torch.int64), dim=1)
            total_unary_acc += float(unary_prefix_ok.sum().item())

            total_onpolicy_agree += float((gt_t == t_argmax).to(torch.float32).mean().item()) * w_cnt
            total_windows += w_cnt

    if was_training:
        drafter.train()

    denom = max(1, total_windows)
    mean_acc = total_acc / denom
    unary_mean_acc = total_unary_acc / denom
    surv = (slot_prefix_hits / denom).detach().cpu().tolist()
    metrics: Dict[str, float] = {
        "mean_acc_len": mean_acc,
        "tok_per_step": 1.0 + mean_acc,
        "unary_tok_per_step": 1.0 + unary_mean_acc,
        "onpolicy_agree": total_onpolicy_agree / denom,
        "n_windows": float(total_windows),
    }
    for s_idx in (1, 2, 4, 8, k_slots):
        if 1 <= s_idx <= len(surv):
            metrics[f"p@{s_idx}"] = float(surv[s_idx - 1])
    return metrics


def _clean_state_dict(sd: Dict[str, Any]) -> Dict[str, Any]:
    return {k.replace("_orig_mod.", ""): v for k, v in sd.items()}


# ---------------------------------------------------------------------------
# Training Loop
# ---------------------------------------------------------------------------
def train_dflash2(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not args.dataset and not args.onpolicy_dataset:
        raise ValueError("Provide at least one of --dataset or --onpolicy-dataset")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    work_dir = pathlib.Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_gguf = pathlib.Path(args.output_gguf)
    out_gguf.parent.mkdir(parents=True, exist_ok=True)

    print(f"[04_train_dflash2] Loading frozen target student: {args.target_model} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.target_model, trust_remote_code=True)
    target = AutoModelForCausalLM.from_pretrained(
        args.target_model,
        torch_dtype=torch.bfloat16,
        device_map={"": f"cuda:{device.index or 0}" if device.type == "cuda" else "cpu"},
        trust_remote_code=True,
    )
    target.eval()
    for p in target.parameters():
        p.requires_grad_(False)

    tcfg = target.config
    n_target_layers = int(tcfg.num_hidden_layers)
    hidden_size = int(tcfg.hidden_size)
    vocab_size = int(tcfg.vocab_size)
    rope_theta = float(getattr(tcfg, "rope_theta", 1_000_000.0))
    rms_eps = float(getattr(tcfg, "rms_norm_eps", 1e-6))
    ctx_len = int(getattr(tcfg, "max_position_embeddings", 40960))

    # Only slice lm_head when target has standard `.model` + `.lm_head` with no custom logit softcap/scale
    use_fast_sliced_head = (
        hasattr(target, "model")
        and hasattr(target, "lm_head")
        and not getattr(tcfg, "final_logit_softcapping", None)
        and not getattr(tcfg, "logit_scale", None)
    )

    if args.target_layers:
        tap_layers = [int(x) for x in args.target_layers.split(",") if x.strip()]
    else:
        tap_layers = default_target_layers(n_target_layers, n_taps=4)

    mask_tok = args.mask_token_id
    if mask_tok < 0:
        # Qwen3 unused special token slot 151669 (< 151936); fallback to vocab_size - 2
        mask_tok = 151669 if vocab_size > 151669 else max(0, vocab_size - 2)

    conv_group = args.conv_group_size
    if hidden_size % conv_group != 0:
        for g in (128, 64, 32, 16):
            if hidden_size % g == 0:
                conv_group = g
                break

    spec = DFlash2Spec(
        model_name=args.model_name or f"dflash-{pathlib.Path(args.target_model).name}-{args.n_layers}L",
        n_layers=args.n_layers,
        context_length=ctx_len,
        hidden_size=hidden_size,
        ff_dim=args.ff_dim,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        head_dim=args.head_dim,
        rms_norm_eps=rms_eps,
        rope_theta=rope_theta,
        rope_dim=args.head_dim,
        block_size=args.block_size,
        conv_kernel=args.conv_kernel,
        conv_group_size=conv_group,
        selector_rank=args.selector_rank,
        selector_top_k=args.selector_top_k,
        target_layers=tap_layers,
        sliding_window=0,
        vocab_size=vocab_size,
        mask_token_id=mask_tok,
    )
    spec.validate()
    print(
        f"[04_train_dflash2] Spec: {spec.n_layers}L, d={spec.hidden_size}, ff={spec.ff_dim}, "
        f"GQA {spec.n_heads}Q/{spec.n_kv_heads}KV hd={spec.head_dim}, block={spec.block_size}, "
        f"taps={spec.target_layers}, rank={spec.selector_rank}, mask_id={spec.mask_token_id}, "
        f"fast_sliced_head={use_fast_sliced_head}"
    )

    drafter = build_torch_dflash2_model(spec).to(device=device, dtype=torch.bfloat16)
    # Keep norms and conv_base in FP32 for numerical stability (matching GGUF F32 storage)
    for name, param in drafter.named_parameters():
        if "norm" in name or "conv_base" in name:
            param.data = param.data.to(torch.float32)

    optimizer = torch.optim.AdamW(drafter.parameters(), lr=args.lr, weight_decay=0.01)

    # Load datasets (on-policy rollouts and/or off-policy CoT dataset) with strict train/eval holdout
    min_seq_len = spec.block_size + 32
    onpolicy_seqs: List[Tuple[List[int], int]] = []
    offpolicy_seqs: List[Tuple[List[int], int]] = []

    if args.onpolicy_dataset:
        onpolicy_seqs = _load_tokenized_jsonl(
            pathlib.Path(args.onpolicy_dataset), tokenizer, min_seq_len, args.max_seq_len, label="on-policy"
        )
    if args.dataset:
        offpolicy_seqs = _load_tokenized_jsonl(
            pathlib.Path(args.dataset), tokenizer, min_seq_len, args.max_seq_len, label="off-policy"
        )

    eval_seqs: List[Tuple[List[int], int]] = []
    if args.eval_every > 0 and args.eval_samples > 0:
        if onpolicy_seqs:
            onpolicy_seqs, eval_seqs = split_train_eval_sequences(onpolicy_seqs, args.eval_samples)
            eval_source = "on-policy"
        else:
            offpolicy_seqs, eval_seqs = split_train_eval_sequences(offpolicy_seqs, args.eval_samples)
            eval_source = "off-policy"
        print(
            f"[04_train_dflash2] Held out {len(eval_seqs)} {eval_source} sequences for greedy-walk acceptance eval "
            f"(train onpolicy={len(onpolicy_seqs)}, offpolicy={len(offpolicy_seqs)})."
        )

    if not onpolicy_seqs and not offpolicy_seqs:
        raise RuntimeError(f"No training sequences of length >= {min_seq_len} found in provided datasets.")

    onpolicy_ratio = max(0.0, min(1.0, float(args.onpolicy_ratio)))
    if onpolicy_seqs and not offpolicy_seqs:
        onpolicy_ratio = 1.0
    elif offpolicy_seqs and not onpolicy_seqs:
        onpolicy_ratio = 0.0
    print(
        f"[04_train_dflash2] Training mix: onpolicy_ratio={onpolicy_ratio:.2f} "
        f"(onpolicy={len(onpolicy_seqs)}, offpolicy={len(offpolicy_seqs)}), "
        f"windows_per_seq={args.windows_per_seq}, grad_accum={args.grad_accum}, kl_top_k={args.kl_top_k}"
    )

    embed_weight = target.get_input_embeddings().weight
    lm_head_weight = target.get_output_embeddings().weight

    # Exponential slot weight decay for block positions 1..block_size-1
    k_slots = spec.block_size - 1
    slot_weights = torch.tensor(
        [args.slot_decay ** i for i in range(k_slots)],
        device=device,
        dtype=torch.float32,
    )
    slot_weights = slot_weights / slot_weights.sum()

    # Resume checkpoint or warm-start weights if present
    ckpt_pt = work_dir / "dflash2_latest.pt"
    best_pt = work_dir / "dflash2_best.pt"
    start_step = 0
    best_tok_per_step = 0.0
    if ckpt_pt.is_file() and not args.no_resume:
        saved = torch.load(ckpt_pt, map_location=device)
        drafter.load_state_dict(_clean_state_dict(saved["model"]))
        optimizer.load_state_dict(saved["optimizer"])
        start_step = int(saved.get("step", 0))
        best_tok_per_step = float(saved.get("best_tok_per_step", 0.0))
        print(f"[04_train_dflash2] Resumed from {ckpt_pt} at step={start_step} (best_tok/step={best_tok_per_step:.2f})")
    elif args.init_from and pathlib.Path(args.init_from).is_file():
        saved = torch.load(args.init_from, map_location=device)
        drafter.load_state_dict(_clean_state_dict(saved["model"]))
        print(f"[04_train_dflash2] Warm-started weights from {args.init_from} (fresh optimizer, step=0)")

    # Optional torch.compile on batched multi-window forward with safe runtime fallback
    eager_fn = drafter.forward_multi_window
    drafter_fn = eager_fn
    compile_active = False
    if args.use_compile and hasattr(torch, "compile"):
        try:
            drafter_fn = torch.compile(eager_fn, dynamic=True)
            compile_active = True
            print("[04_train_dflash2] Enabled torch.compile(dynamic=True) on forward_multi_window.")
        except Exception as exc:
            print(f"[04_train_dflash2] WARN: torch.compile setup failed ({exc}); running eager.")
            drafter_fn = eager_fn

    def _run_drafter_multi(taps_full: Any, blk_embeds: Any, anchor_pos_t: Any) -> Any:
        nonlocal drafter_fn, compile_active
        try:
            return drafter_fn(taps_full, blk_embeds, anchor_pos_t)
        except Exception as exc:
            if compile_active:
                print(f"[04_train_dflash2] WARN: torch.compile runtime failed ({exc}); falling back to eager.")
                compile_active = False
                drafter_fn = eager_fn
                return eager_fn(taps_full, blk_embeds, anchor_pos_t)
            raise

    drafter.train()
    t0 = time.monotonic()
    rng = random.Random(args.seed + start_step)
    windows_per_seq = max(1, args.windows_per_seq)
    kl_weight = max(0.0, min(1.0, args.kl_weight))
    kl_temp = max(0.1, args.kl_temp)
    kl_top_k = max(8, min(args.kl_top_k, vocab_size))
    top_k = spec.selector_top_k
    total_windows_done = 0

    for step in range(start_step + 1, args.steps + 1):
        # Cosine LR schedule
        warmup = max(1, int(args.steps * 0.05))
        if step <= warmup:
            lr_now = args.lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, args.steps - warmup)
            lr_now = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_acc_len = 0.0
        total_windows = 0

        for _ in range(args.grad_accum):
            if onpolicy_seqs and (not offpolicy_seqs or rng.random() < onpolicy_ratio):
                seq, min_anchor = rng.choice(onpolicy_seqs)
            else:
                seq, min_anchor = rng.choice(offpolicy_seqs)

            anchors = sample_window_anchors(
                len(seq),
                spec.block_size,
                windows_per_seq,
                min_anchor=min_anchor,
                rng=rng,
                deterministic=False,
            )
            w_cnt = len(anchors)
            max_n = anchors[-1]
            need_len = max_n + spec.block_size
            full_ids = torch.tensor([seq[:need_len]], device=device, dtype=torch.long)

            taps_full, t_slot_logits = _extract_target_taps_and_slot_logits(
                target=target,
                full_ids=full_ids,
                max_n=max_n,
                anchors=anchors,
                spec=spec,
                use_fast_sliced_head=use_fast_sliced_head,
            )

            with torch.no_grad():
                t_top_vals, t_top_ids = torch.topk(t_slot_logits, k=kl_top_k, dim=-1)  # [W, K, kl_top_k]
                t_top_probs = F.softmax(t_top_vals / kl_temp, dim=-1)  # [W, K, kl_top_k]
                t_argmax = t_top_ids[:, :, 0]  # [W, K] exact target greedy token per slot

            anchor_ids = torch.tensor([seq[n] for n in anchors], device=device, dtype=torch.long)  # [W]
            gt_t = torch.tensor(
                [seq[n + 1 : n + spec.block_size] for n in anchors], device=device, dtype=torch.long
            )  # [W, K]
            blk_ids = torch.full((w_cnt, spec.block_size), spec.mask_token_id, device=device, dtype=torch.long)
            blk_ids[:, 0] = anchor_ids
            blk_embeds = F.embedding(blk_ids, embed_weight).to(torch.bfloat16)  # [W, block_size, d]
            anchor_pos_t = torch.tensor(anchors, device=device, dtype=torch.long)  # [W]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                h_out = _run_drafter_multi(taps_full, blk_embeds, anchor_pos_t)  # [W, block_size, d]
                h_slots = h_out[:, 1:, :]  # [W, K, d]
                logits = F.linear(h_slots.to(lm_head_weight.dtype), lm_head_weight).to(torch.float32)  # [W, K, V]

                if kl_weight > 0.0:
                    log_q = F.log_softmax(logits / kl_temp, dim=-1)  # [W, K, V]
                    log_q_top = torch.gather(log_q, -1, t_top_ids)  # [W, K, kl_top_k]
                    log_p_top = torch.log(t_top_probs.clamp_min(1e-12))
                    kl_per_slot = (t_top_probs * (log_p_top - log_q_top)).sum(dim=-1) * (kl_temp * kl_temp)  # [W, K]
                    loss_kl = (kl_per_slot * slot_weights[None, :]).sum(dim=-1).mean()
                    if kl_weight < 1.0:
                        ce_per_slot = F.cross_entropy(
                            logits.reshape(w_cnt * k_slots, vocab_size),
                            gt_t.reshape(w_cnt * k_slots),
                            reduction="none",
                        ).view(w_cnt, k_slots)
                        loss_ce = (ce_per_slot * slot_weights[None, :]).sum(dim=-1).mean()
                        loss_unary = kl_weight * loss_kl + (1.0 - kl_weight) * loss_ce
                    else:
                        loss_unary = loss_kl
                else:
                    ce_per_slot = F.cross_entropy(
                        logits.reshape(w_cnt * k_slots, vocab_size),
                        gt_t.reshape(w_cnt * k_slots),
                        reduction="none",
                    ).view(w_cnt, k_slots)
                    loss_unary = (ce_per_slot * slot_weights[None, :]).sum(dim=-1).mean()

                # Selector pairwise loss over top-k unary candidates targeting target's exact greedy argmax
                sel_target = t_argmax if kl_weight > 0.0 else gt_t  # [W, K]
                _, cand_ids = torch.topk(logits.detach(), k=top_k, dim=-1)  # [W, K, top_k]
                tgt_col = sel_target.unsqueeze(-1)  # [W, K, 1]
                in_topk = (cand_ids == tgt_col).any(dim=-1)  # [W, K]
                cand_ids = cand_ids.clone()
                cand_ids[~in_topk, -1] = sel_target[~in_topk]
                target_cand_idx = (cand_ids == tgt_col).long().argmax(dim=-1)  # [W, K]

                # Exact target greedy predecessor per slot: [anchor_id, sel_target[0], ..., sel_target[K-2]]
                prev_toks = torch.cat([anchor_ids.unsqueeze(1), sel_target[:, :-1]], dim=1)  # [W, K]
                gates = drafter.selector_hidden(h_slots).to(torch.float32)  # [W, K, rank]
                prev_emb = drafter.selector_predecessor(prev_toks).to(torch.float32)  # [W, K, rank]
                succ_emb = drafter.selector_successor(cand_ids).to(torch.float32)  # [W, K, top_k, rank]
                unary_cand = torch.gather(logits, -1, cand_ids)  # [W, K, top_k]
                pairwise = (succ_emb * (gates * prev_emb).unsqueeze(2)).sum(dim=-1)  # [W, K, top_k]
                sel_scores = unary_cand + pairwise  # [W, K, top_k]
                loss_sel_per_slot = F.cross_entropy(
                    sel_scores.reshape(w_cnt * k_slots, top_k),
                    target_cand_idx.reshape(w_cnt * k_slots),
                    reduction="none",
                ).view(w_cnt, k_slots)
                loss_sel = (loss_sel_per_slot * slot_weights[None, :]).sum(dim=-1).mean()

                total_loss = (loss_unary + args.selector_loss_weight * loss_sel) / args.grad_accum

            total_loss.backward()
            step_loss += float(total_loss.detach().cpu())
            total_windows += w_cnt

            # Track teacher-forced training prefix acceptance across all W windows
            with torch.no_grad():
                best_cand = sel_scores.argmax(dim=-1)  # [W, K]
                preds = torch.gather(cand_ids, -1, best_cand.unsqueeze(-1)).squeeze(-1)  # [W, K]
                prefix_ok = torch.cumprod((preds == sel_target).to(torch.int64), dim=1)
                step_acc_len += float(prefix_ok.sum().item())

        step_acc_len /= max(1, total_windows)
        total_windows_done += total_windows
        torch.nn.utils.clip_grad_norm_(drafter.parameters(), 1.0)
        optimizer.step()

        if step % args.log_every == 0 or step == 1:
            dt = max(1e-3, time.monotonic() - t0)
            steps_done = max(1, step - start_step)
            win_s = total_windows_done / dt
            print(
                f"[04_train_dflash2] step={step}/{args.steps} loss={step_loss:.4f} "
                f"train_tok/step={1.0 + step_acc_len:.2f} (acc={step_acc_len:.2f}/{k_slots}) "
                f"lr={lr_now:.2e} ({steps_done / dt:.2f} step/s, {win_s:.1f} win/s)",
                flush=True,
            )

        if eval_seqs and args.eval_every > 0 and (step % args.eval_every == 0 or step == args.steps):
            ev = _evaluate_drafter_acceptance(
                drafter=drafter,
                drafter_fn=_run_drafter_multi,
                target=target,
                eval_sequences=eval_seqs,
                spec=spec,
                embed_weight=embed_weight,
                lm_head_weight=lm_head_weight,
                device=device,
                eval_windows_per_seq=args.eval_windows_per_seq,
                use_fast_sliced_head=use_fast_sliced_head,
            )
            p_str = " ".join(f"p@{s}={ev[f'p@{s}']:.2f}" for s in (1, 2, 4, 8) if f"p@{s}" in ev)
            is_best = ev["tok_per_step"] > best_tok_per_step
            if is_best:
                best_tok_per_step = ev["tok_per_step"]
                torch.save(
                    {
                        "step": step,
                        "model": _clean_state_dict(drafter.state_dict()),
                        "eval": ev,
                        "best_tok_per_step": best_tok_per_step,
                    },
                    best_pt,
                )
            print(
                f"[04_train_dflash2] [EVAL step={step}] tok/step={ev['tok_per_step']:.2f} "
                f"(acc={ev['mean_acc_len']:.2f}/{k_slots}, unary={ev['unary_tok_per_step']:.2f}) "
                f"{p_str} onpolicy_agree={100.0 * ev['onpolicy_agree']:.1f}% "
                f"(n_win={int(ev['n_windows'])}{', NEW BEST' if is_best else ''})",
                flush=True,
            )

        if step % args.save_every == 0 or step == args.steps:
            torch.save(
                {
                    "step": step,
                    "model": _clean_state_dict(drafter.state_dict()),
                    "optimizer": optimizer.state_dict(),
                    "best_tok_per_step": best_tok_per_step,
                },
                ckpt_pt,
            )

    if args.export_best and best_pt.is_file():
        best_saved = torch.load(best_pt, map_location=device)
        drafter.load_state_dict(_clean_state_dict(best_saved["model"]))
        print(
            f"[04_train_dflash2] Loaded best held-out checkpoint from step={best_saved.get('step')} "
            f"(tok/step={best_saved.get('best_tok_per_step', 0.0):.2f}) for GGUF export."
        )

    print(f"[04_train_dflash2] Exporting GGUF v3 -> {out_gguf} ...")
    n_bytes = write_dflash2_gguf(
        output_path=out_gguf,
        spec=spec,
        tensors=drafter.export_gguf_tensors(),
        mat_dtype=args.export_dtype,
        selector_dtype="bf16",
    )
    (work_dir / "dflash2_spec.json").write_text(json.dumps(spec.__dict__, indent=2) + "\n")
    print(
        f"[04_train_dflash2] Wrote {out_gguf} ({n_bytes / (1024**2):.1f} MiB, "
        f"{len(expected_dflash2_tensors(spec))} tensors, best_eval_tok/step={best_tok_per_step:.2f})"
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train a 2L/3L DFlash-2 drafter & export valid GGUF v3 for loopy.")
    ap.add_argument("--target-model", required=True, help="Frozen distilled+WSP BF16 HF student directory")
    ap.add_argument("--dataset", default="", help="Off-policy CoT JSONL path (optional if --onpolicy-dataset is set)")
    ap.add_argument(
        "--onpolicy-dataset",
        default="",
        help="On-policy student greedy rollouts JSONL from 04a_gen_onpolicy_rollouts.py",
    )
    ap.add_argument(
        "--onpolicy-ratio",
        type=float,
        default=0.85,
        help="Sampling fraction from --onpolicy-dataset when both datasets are provided (default: 0.85)",
    )
    ap.add_argument("--output-gguf", required=True, help="Output F16/BF16 DFlash-2 GGUF path")
    ap.add_argument("--work-dir", required=True, help="Checkpoint & spec directory")
    ap.add_argument("--model-name", default="", help="Optional general.name metadata value")
    ap.add_argument("--n-layers", type=int, default=2, help="Drafter layers (2 or 3)")
    ap.add_argument("--ff-dim", type=int, default=6144, help="Drafter SwiGLU width (divisible by 512 for Q4qIlv4Pair)")
    ap.add_argument("--n-heads", type=int, default=16)
    ap.add_argument("--n-kv-heads", type=int, default=4)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--conv-kernel", type=int, default=4)
    ap.add_argument("--conv-group-size", type=int, default=128)
    ap.add_argument("--selector-rank", type=int, default=64, help="Pairwise selector rank (64 or 128)")
    ap.add_argument("--selector-top-k", type=int, default=16)
    ap.add_argument("--target-layers", default="", help="Comma-separated 4 tap layer IDs (empty = auto)")
    ap.add_argument("--mask-token-id", type=int, default=-1, help="Mask token ID (-1 = 151669 for Qwen3)")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--windows-per-seq", type=int, default=12, help="Batched block windows per target forward pass")
    ap.add_argument("--kl-weight", type=float, default=0.85, help="Weight on target top-K KL distillation (0=hard CE)")
    ap.add_argument("--kl-top-k", type=int, default=128, help="Top-K target logits for soft KL distillation")
    ap.add_argument("--kl-temp", type=float, default=1.0, help="Temperature for KL distillation")
    ap.add_argument("--init-from", default="", help="Warm-start drafter weights from a checkpoint .pt with fresh optimizer")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--slot-decay", type=float, default=0.92)
    ap.add_argument("--selector-loss-weight", type=float, default=0.5)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--eval-every", type=int, default=250, help="Run held-out greedy-walk acceptance eval every N steps (0=off)")
    ap.add_argument("--eval-samples", type=int, default=64, help="Held-out sequences reserved for acceptance eval")
    ap.add_argument("--eval-windows-per-seq", type=int, default=4, help="Windows per held-out sequence during eval")
    ap.add_argument("--export-best", action="store_true", help="Export best held-out tok/step checkpoint instead of final")
    ap.add_argument("--use-compile", action="store_true", help="Optional torch.compile(dynamic=True) with safe fallback")
    ap.add_argument("--export-dtype", default="f16", choices=["f16", "bf16"])
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    train_dflash2(args)


if __name__ == "__main__":
    main()
