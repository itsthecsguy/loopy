#!/usr/bin/env python3
"""Fast CPU dry-run smoke test suite for `scripts/muse_distill/`.

Verifies without needing a GPU or PyTorch:
  (a) `01_generate_cot.py`: deterministic 2-way sharding, Glimmer greedy-only payload,
      multi-format response parsing (OpenAI reasoning_content, <think>, Muse Glimmer
      `to=self`/`to=user`), strict rejection filters, and resumable checkpoint ID tracking.
  (b) `02_train_student.py`: Qwen3 `<think>` chat formatting, assistant-only `-100` loss
      masking, and sequence packing with per-sample position_id reset.
  (c) `03_wsp_bake.py`: contrastive direction recovery, Gram-Schmidt orthogonalization,
      exact closed-form rank-1 orthogonal weight projection (`r_hat^T W' == 0` at alpha=1,
      exact orthogonal-complement preservation), and held-out PPL guard logic.
  (d) `04_train_dflash2.py`: full Qwen3-4B & Qwen3-1.7B `Q4qIlv4Pair` alignment checks,
      GGUF v3 binary export, strict independent GGUF v3 binary parse-back, source-level
      audit against `dflash2_config.rs` & `glimmer_weights.rs`, AND live Rust `loopy-gguf`
      + `DFlash2Config::from_gguf` + `CpuDFlash2Drafter::from_gguf` + `inject`/`draft`
      execution (when `cargo` is available).
  (e) `02c_train_grpo.py`: strict MATH-500/GSM8K/HumanEval/MBPP/Rust-10/Instruction-30
      contamination guards, balanced 40/35/15/10 Math/Python/Rust/Instruction sampling,
      Crisp-Budget reward shaping (`<= 550` think tokens `+0.15`, `unclosed_think_truncated`
      `-0.35`, repetition `-0.30`), V2-safe defaults (`--no-rslora, r=64, alpha=64, beta_kl=0.04`),
      Dr.GRPO/DAPO math, and 2-step synthetic tiny model GRPO training pass.
  (f) `06_quant_exl3_student.py`: Ora-calibrated mixed-rate EXL3 allocation including V3
      `4b-2.00g-v3` (`<= 2.02 GiB`, ZERO `K1.5`, `253/253 K4`), `exllamav3 1.7.6` top-level
      `head_bits:` recipe YAML, packed `.safetensors` `input_ids` for `-cd`, FWHT-128 parity,
      and Loopy Native EXL3 + `HAD128_IQ2_XXS` checkpoint emission & strict verification.
  (g) `02d_train_v3_kd_rlvr.py`: exact 151,936 same-tokenizer parity checks, Stage A offline
      Top-K (`K=64`) teacher logit caching (`exllamav3` & `hf` backends), and Stage B chunked
      FP32 `(K+1)` Generalized JSD & Reverse-KL + CE gradient flow.
"""

from __future__ import annotations

import argparse
import importlib.util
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
from typing import Any, Dict, List, Tuple


SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent


def _load_module(name: str, filename: str):
    path = SCRIPT_DIR / filename
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None, f"Failed to load {path}"
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# (a) 01_generate_cot.py: sharding, parsing, rejection filtering, checkpointing
# ---------------------------------------------------------------------------
def test_01_generate_cot() -> None:
    m = _load_module("muse_01_cot", "01_generate_cot.py")

    seeds = m.build_seed_prompts()
    assert len(seeds) >= 40, f"expected >= 40 built-in seed prompts, got {len(seeds)}"

    # 1. Deterministic 2-way sharding (disjoint, complete, order-stable)
    s0 = m.deduplicate_and_shard(seeds, shard_id=0, num_shards=2, seed=123)
    s1 = m.deduplicate_and_shard(seeds, shard_id=1, num_shards=2, seed=123)
    s0_again = m.deduplicate_and_shard(seeds, shard_id=0, num_shards=2, seed=123)
    assert [x.id for x in s0] == [x.id for x in s0_again], "sharding must be deterministic"
    ids0, ids1 = {x.id for x in s0}, {x.id for x in s1}
    assert ids0.isdisjoint(ids1), "shards 0 and 1 must be strictly disjoint"
    assert ids0 | ids1 == {x.id for x in seeds}, "shards 0 and 1 must cover all unique seeds"

    # 2. Greedy-only loopy serve payload check (required by ModelArch::Glimmer)
    payload = m.build_chat_payload(
        seeds[0], model_id="Muse-Glimmer-1.5-30B-Ora-2.5bpw", max_tokens=2048, reasoning_effort="high", temperature=0.0
    )
    assert payload["temperature"] == 0.0
    for forbidden in ("presence_penalty", "frequency_penalty", "repetition_penalty", "top_p", "top_k"):
        assert forbidden not in payload, f"Glimmer greedy payload must omit {forbidden}"

    # 3. Multi-format teacher output extraction (OpenAI reasoning_content, <think>, Glimmer to=self/to=user)
    t1, a1, e1 = m.extract_thinking_and_answer("Final answer is \\boxed{8003}.", "Sum multiples of 3 and 5 minus 15...")
    assert e1 is None and "8003" in a1 and "multiples" in t1

    t2, a2, e2 = m.extract_thinking_and_answer(
        "<think>First compute 3*(66*67/2) = 6633, plus 5*(40*41/2) = 4100, minus 2*15*(13*14/2) = 2730.</think>\nThe answer is \\boxed{8003}."
    )
    assert e2 is None and "6633" in t2 and "8003" in a2

    glimmer_raw = (
        " to=self<|message|>Let's compute multiples of 3 up to 200 (66 terms -> 6633), "
        "multiples of 5 (40 terms -> 4100), and subtract twice multiples of 15 (13 terms -> 2730). "
        "6633 + 4100 - 2730 = 8003.<|eom|>"
        "<|start|>assistant to=user<|message|>The sum is \\boxed{8003}.<|eot|>"
    )
    t3, a3, e3 = m.extract_thinking_and_answer(glimmer_raw)
    assert e3 is None and "<|message|>" not in t3 and "<|eot|>" not in a3 and "8003" in a3

    # Live loopy serve stripped-special-token Glimmer format (no <|message|> / <|eom|> / <|start|>)
    glimmer_stripped_live = (
        "to=selfWhat is 17 * 23? End with \\boxed{answer}.\n\n"
        "Compute: 17*23 = 391. Double check: 17*20=340, 17*3=51, sum=391.Probably just that."
        "assistant to=user17 * 23 = 391\n\n\\boxed{391}"
    )
    t4, a4, e4 = m.extract_thinking_and_answer(glimmer_stripped_live)
    assert e4 is None and t4.startswith("What is 17 * 23?") and "assistant to=user" not in t4
    assert a4 == "17 * 23 = 391\n\n\\boxed{391}"

    # Multi-segment stripped Glimmer format with no punctuation before `assistant to=...`
    glimmer_multi_stripped = (
        "to=selfStep 1 compute 6633+4100=10733assistant to=commentaryVerifying inclusion-exclusion"
        "assistant to=selfStep 2 subtract 2*1365=2730 giving 8003assistant to=userFinal answer: \\boxed{8003}"
    )
    t5, a5, e5 = m.extract_thinking_and_answer(glimmer_multi_stripped)
    assert e5 is None and "Step 1" in t5 and "Step 2" in t5 and a5 == "Final answer: \\boxed{8003}"
    res_stripped = m.filter_cot_sample(seeds[0], glimmer_multi_stripped)
    assert res_stripped.accepted, f"stripped live Glimmer sample rejected: {res_stripped.reason}"

    # 4. Rejection filtering tests
    math_item = seeds[0]
    assert math_item.expected_answer == "8003"
    ok_res = m.filter_cot_sample(
        math_item,
        "<think>We sum multiples of 3 up to 200 (6633) and multiples of 5 up to 200 (4100), then subtract 2*1365 = 2730 cleanly.</think>\n"
        "Therefore the required sum is \\boxed{8003}.",
    )
    assert ok_res.accepted, f"valid math sample rejected: {ok_res.reason}"
    assert ok_res.assistant_text.startswith("<think>\n") and "</think>\n\n" in ok_res.assistant_text

    # Wrong ground-truth numeric answer must be rejected
    bad_num = m.filter_cot_sample(
        math_item,
        "<think>We add up a bunch of numbers carefully step by step and check our arithmetic twice.</think>\n"
        "Therefore the final answer is \\boxed{9999}.",
    )
    assert not bad_num.accepted and "numeric_mismatch" in bad_num.reason

    # Unclosed <think> tag must be rejected
    bad_tag = m.filter_cot_sample(math_item, "<think>Never closed reasoning with 8003")
    assert not bad_tag.accepted and "unclosed" in bad_tag.reason

    # Degenerate n-gram loop must be rejected
    loop_think = " ".join(["we check the next step carefully and verify"] * 8)
    bad_loop = m.filter_cot_sample(math_item, f"<think>{loop_think}</think>\nFinal answer \\boxed{{8003}}.")
    assert not bad_loop.accepted and "loop" in bad_loop.reason or "ngram" in bad_loop.reason

    # Missing fenced code block on require_code=True prompt must be rejected
    code_item = next(x for x in seeds if x.require_code)
    bad_code = m.filter_cot_sample(
        code_item,
        "<think>Sort intervals by start coordinate then scan linearly merging overlapping ranges.</think>\n"
        "Just sort the intervals and merge them in a single pass.",
    )
    assert not bad_code.accepted and bad_code.reason == "missing_code_block"

    # 5. Resumable JSONL checkpointing skips completed & rejected IDs
    with tempfile.TemporaryDirectory() as td:
        p_ok = pathlib.Path(td) / "ok.jsonl"
        p_rej = pathlib.Path(td) / "rej.jsonl"
        p_ok.write_text(json.dumps({"id": s0[0].id}) + "\n", encoding="utf-8")
        p_rej.write_text(json.dumps({"id": s0[1].id, "reason": "test"}) + "\n", encoding="utf-8")
        seen = m.load_seen_ids(p_ok, p_rej)
        assert seen == {s0[0].id, s0[1].id}

    # 6. smol-magpie-ultra first user turn extraction (handles leading system turn) & category routing
    magpie_row = {
        "messages": [
            {"role": "system", "content": "Be helpful."},
            {"role": "user", "content": "Compare lock-free queues and mutex-backed queues under contention."},
            {"role": "assistant", "content": "..."},
        ],
        "category": "information-seeking",
    }
    assert m._extract_first_user_turn(magpie_row).startswith("Compare lock-free queues")
    assert m._classify_magpie_category("information-seeking") == "analysis"
    assert m._classify_magpie_category("creative-writing") == "creative_muse"

    # 7. V3 crisp-budget multi-domain seeds & V4 Knowledge/Factual + Muse Identity curated traces
    v3_rep = m.run_smoke_test()
    assert v3_rep["status"] == "PASS"
    assert v3_rep["v3_seed_counts"]["rust"] >= 15 and v3_rep["v3_seed_counts"]["python"] >= 12
    assert v3_rep["v4_seed_counts"]["specialist_mcq"] >= 12 and v3_rep["v4_seed_counts"]["cold_facts"] >= 20
    assert v3_rep["v4_identity_trace_count"] >= 135

    # Verify --emit-identity-jsonl writes clean ce_only=True, domain='identity' JSONL (~140 Muse+iPhone traces)
    with tempfile.TemporaryDirectory() as td_id:
        id_out = pathlib.Path(td_id) / "muse_identity.jsonl"
        m.main(["--emit-identity-jsonl", str(id_out)])
        lines = [json.loads(ln) for ln in id_out.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) >= 135
        assert all(r["domain"] == "identity" and r["ce_only"] is True for r in lines)
        assert any(r["system"] == "" for r in lines)
        assert any(r["system"] == m.MUSE_IDENTITY_SYSTEM_PROMPT for r in lines)
        assert any("Runtime:" in r["system"] for r in lines)

    print("[PASS] (a) 01_generate_cot.py sharding, Glimmer/CoT parsing, V3/V4 Knowledge+Factual & Muse identity traces")


# ---------------------------------------------------------------------------
# (b) 02_train_student.py: Qwen3 formatting, assistant-only masking & packing
# ---------------------------------------------------------------------------
def test_02_train_student() -> None:
    m = _load_module("muse_02_train", "02_train_student.py")

    def fake_encode(s: str) -> List[int]:
        return [ord(ch) % 250 + 1 for ch in s]

    asst = "<think>\nStep 1: 2 + 2 = 4.\n</think>\n\nThe answer is 4."
    ex = m.build_masked_token_example(fake_encode, "System prompt.", "What is 2+2?", asst, max_seq_len=512)
    assert ex is not None
    prefix, completion = m.format_qwen3_chat_parts("System prompt.", "What is 2+2?", asst)
    assert "<|im_start|>assistant\n" in prefix and completion.startswith("<think>\n")
    n_prompt = len(fake_encode(prefix))
    assert all(lbl == -100 for lbl in ex["labels"][:n_prompt]), "prompt tokens must be masked to -100"
    assert ex["labels"][n_prompt:] == ex["input_ids"][n_prompt:], "assistant tokens must be supervised"

    # Packing multiple sequences preserves -100 prompt masks and resets position_ids
    ex2 = m.build_masked_token_example(fake_encode, "Sys", "Q2", "<think>\nA\n</think>\n\nB", max_seq_len=512)
    assert ex2 is not None
    packed = m.pack_tokenized_examples([ex, ex2], seq_len=512, pad_token_id=0)
    assert len(packed) == 1
    row = packed[0]
    assert len(row["input_ids"]) == 512 and len(row["labels"]) == 512
    len1 = len(ex["input_ids"])
    assert row["position_ids"][0] == 0 and row["position_ids"][len1] == 0, "position_ids must reset at packed boundary"
    total_valid = len1 + len(ex2["input_ids"])
    assert all(lbl == -100 for lbl in row["labels"][total_valid:]), "trailing pad tokens must be masked to -100"
    assert all(am == 0 for am in row["attention_mask"][total_valid:]), "trailing pad attention_mask must be 0"
    # Also verify splitting into 2 chunks when combined length exceeds seq_len
    packed_split = m.pack_tokenized_examples([ex, ex2], seq_len=max(len1, len(ex2["input_ids"])) + 4, pad_token_id=0)
    assert len(packed_split) == 2

    print("[PASS] (b) 02_train_student.py Qwen3 assistant-only loss masking & sequence packing")


# ---------------------------------------------------------------------------
# (c) 03_wsp_bake.py: closed-form WSP orthogonal projection & PPL guard math
# ---------------------------------------------------------------------------
def test_03_wsp_bake() -> None:
    m = _load_module("muse_03_wsp", "03_wsp_bake.py")

    rng = random.Random(2026)
    d_out, d_in = 32, 48

    # Plant a ground-truth unit steering direction r_true
    raw_r = [rng.gauss(0.0, 1.0) for _ in range(d_out)]
    r_norm = math.sqrt(sum(x * x for x in raw_r))
    r_true = [x / r_norm for x in raw_r]

    # Build synthetic positive vs baseline activations separated along r_true
    pos_acts = [[4.0 * r_true[i] + rng.gauss(0.0, 0.05) for i in range(d_out)] for _ in range(24)]
    neg_acts = [[rng.gauss(0.0, 0.05) for i in range(d_out)] for _ in range(24)]
    r_est, snr = m.compute_contrastive_direction_pure(pos_acts, neg_acts)
    cos_sim = sum(a * b for a, b in zip(r_est, r_true))
    assert cos_sim > 0.999, f"expected cosine similarity > 0.999, got {cos_sim}"
    assert snr > 20.0, f"expected high separability SNR, got {snr}"

    # Construct orthogonal companion vector via Gram-Schmidt
    v_rand = [rng.gauss(0.0, 1.0) for _ in range(d_out)]
    v_perp = m.gram_schmidt_orthogonalize_pure(v_rand, [r_est])
    assert abs(sum(a * b for a, b in zip(v_perp, r_est))) < 1e-12
    assert abs(math.sqrt(sum(x * x for x in v_perp)) - 1.0) < 1e-12

    # Apply exact closed-form rank-1 orthogonal projection W' = W - alpha * r_hat (r_hat^T W)
    W = [[rng.gauss(0.0, 0.5) for _ in range(d_in)] for _ in range(d_out)]

    # 1. alpha = 1.0 => exact zero projection along r_est AND zero change along v_perp
    W_full = m.apply_rank1_orthogonal_projection_pure(W, r_est, alpha=1.0)
    proj_after = [sum(r_est[i] * W_full[i][j] for i in range(d_out)) for j in range(d_in)]
    max_resid = max(abs(x) for x in proj_after)
    assert max_resid < 1e-12, f"expected exact orthogonalization (<1e-12), got {max_resid}"

    perp_before = [sum(v_perp[i] * W[i][j] for i in range(d_out)) for j in range(d_in)]
    perp_after = [sum(v_perp[i] * W_full[i][j] for i in range(d_out)) for j in range(d_in)]
    max_perp_err = max(abs(a - b) for a, b in zip(perp_before, perp_after))
    assert max_perp_err < 1e-12, f"orthogonal complement drifted by {max_perp_err}"

    # 2. alpha = 0.5 => exact 50% attenuation along r_est
    W_half = m.apply_rank1_orthogonal_projection_pure(W, r_est, alpha=0.5)
    proj_before = [sum(r_est[i] * W[i][j] for i in range(d_out)) for j in range(d_in)]
    proj_half = [sum(r_est[i] * W_half[i][j] for i in range(d_out)) for j in range(d_in)]
    max_half_err = max(abs(ph - 0.5 * pb) for ph, pb in zip(proj_half, proj_before))
    assert max_half_err < 1e-12, f"fractional alpha=0.5 mismatch: {max_half_err}"

    # 3. Held-out PPL guard checks
    ok, rel = m.evaluate_ppl_guard(10.0, 10.25, max_rel_delta=0.03)
    assert ok and abs(rel - 0.025) < 1e-9
    bad, rel2 = m.evaluate_ppl_guard(10.0, 10.50, max_rel_delta=0.03)
    assert not bad and abs(rel2 - 0.05) < 1e-9
    bad_nan, _ = m.evaluate_ppl_guard(10.0, float("nan"), max_rel_delta=0.03)
    assert not bad_nan

    print("[PASS] (c) 03_wsp_bake.py contrastive direction, rank-1 orthogonalization, PPL guard")


# ---------------------------------------------------------------------------
# Strict independent GGUF v3 binary parser (for cross-verifying 04_train_dflash2.py)
# ---------------------------------------------------------------------------
def _parse_gguf_v3(path: pathlib.Path) -> Tuple[Dict[str, Any], Dict[str, Tuple[Tuple[int, ...], int, int]], int]:
    data = path.read_bytes()
    pos = 0

    def read(n: int) -> bytes:
        nonlocal pos
        out = data[pos : pos + n]
        assert len(out) == n, "unexpected EOF"
        pos += n
        return out

    def read_str() -> str:
        n = struct.unpack("<Q", read(8))[0]
        return read(n).decode("utf-8")

    def read_val(vtype: int) -> Any:
        if vtype == 0:
            return struct.unpack("<B", read(1))[0]
        if vtype == 1:
            return struct.unpack("<b", read(1))[0]
        if vtype == 2:
            return struct.unpack("<H", read(2))[0]
        if vtype == 3:
            return struct.unpack("<h", read(2))[0]
        if vtype == 4:
            return struct.unpack("<I", read(4))[0]
        if vtype == 5:
            return struct.unpack("<i", read(4))[0]
        if vtype == 6:
            return struct.unpack("<f", read(4))[0]
        if vtype == 7:
            return struct.unpack("<B", read(1))[0] != 0
        if vtype == 8:
            return read_str()
        if vtype == 9:
            elem_ty, count = struct.unpack("<IQ", read(12))
            return [read_val(elem_ty) for _ in range(count)]
        if vtype == 10:
            return struct.unpack("<Q", read(8))[0]
        if vtype == 11:
            return struct.unpack("<q", read(8))[0]
        if vtype == 12:
            return struct.unpack("<d", read(8))[0]
        raise AssertionError(f"Unknown GGUF value type {vtype}")

    assert read(4) == b"GGUF", "bad GGUF magic"
    ver, n_tensors, n_kv = struct.unpack("<IQQ", read(20))
    assert ver == 3, f"expected GGUF v3, got v{ver}"

    kvs: Dict[str, Any] = {}
    for _ in range(n_kv):
        k = read_str()
        vt = struct.unpack("<I", read(4))[0]
        kvs[k] = read_val(vt)

    tensors: Dict[str, Tuple[Tuple[int, ...], int, int]] = {}
    for _ in range(n_tensors):
        name = read_str()
        ndims = struct.unpack("<I", read(4))[0]
        dims = tuple(struct.unpack(f"<{ndims}Q", read(8 * ndims)))
        gtype, offset = struct.unpack("<IQ", read(12))
        tensors[name] = (dims, gtype, offset)

    data_offset = (pos + 31) & ~31
    assert data_offset <= len(data)
    return kvs, tensors, data_offset


# ---------------------------------------------------------------------------
# (d) 04_train_dflash2.py: GGUF v3 export + Rust loopy-gguf/DFlash2Config check
# ---------------------------------------------------------------------------
def _verify_with_rust_loopy(gguf_path: pathlib.Path, spec: Any) -> None:
    """Compiles & runs a tiny ephemeral Rust harness in /tmp against `loopy-gguf` + `loopy-core`."""
    cargo = shutil.which("cargo")
    if cargo is None:
        home_cargo = pathlib.Path.home() / ".cargo" / "bin" / "cargo"
        if home_cargo.is_file():
            cargo = str(home_cargo)
    if cargo is None:
        print("[SKIP] Rust live check skipped (cargo not found in PATH)")
        return

    with tempfile.TemporaryDirectory(prefix="muse_dflash2_rust_verify_") as td:
        td_path = pathlib.Path(td)
        (td_path / "src").mkdir()
        (td_path / "Cargo.toml").write_text(
            f"""[package]
name = "muse_dflash2_verify"
version = "0.1.0"
edition = "2021"

[dependencies]
loopy-gguf = {{ path = "{(REPO_ROOT / 'crates/loopy-gguf').as_posix()}", features = ["test-utils"] }}
loopy-core = {{ path = "{(REPO_ROOT / 'crates/loopy-core').as_posix()}" }}
""",
            encoding="utf-8",
        )
        taps_rust = ", ".join(str(x) for x in spec.target_layers)
        (td_path / "src" / "main.rs").write_text(
            f"""use std::sync::Arc;
use loopy_core::{{CpuDFlash2Drafter, DFlash2Config}};
use loopy_gguf::{{build_mini_glimmer_gguf, GgufFile, MiniGlimmerSpec}};

fn main() {{
    let path = std::env::args().nth(1).expect("gguf path");
    let gguf = Arc::new(GgufFile::open(&path).expect("loopy-gguf failed to open exported DFlash-2 GGUF"));
    assert!(DFlash2Config::matches(&gguf), "DFlash2Config::matches returned false");
    let cfg = DFlash2Config::from_gguf(&gguf).expect("DFlash2Config::from_gguf failed");
    assert_eq!(cfg.n_layers, {spec.n_layers});
    assert_eq!(cfg.hidden_size, {spec.hidden_size});
    assert_eq!(cfg.ff_dim, {spec.ff_dim});
    assert_eq!(cfg.n_heads, {spec.n_heads});
    assert_eq!(cfg.n_kv_heads, {spec.n_kv_heads});
    assert_eq!(cfg.head_dim, {spec.head_dim});
    assert_eq!(cfg.block_size, {spec.block_size});
    assert_eq!(cfg.conv_kernel, {spec.conv_kernel});
    assert_eq!(cfg.conv_group_size, {spec.conv_group_size});
    assert_eq!(cfg.selector_rank, {spec.selector_rank});
    assert_eq!(cfg.selector_top_k, {spec.selector_top_k});
    assert_eq!(cfg.target_layers, vec![{taps_rust}]);
    assert_eq!(cfg.mask_token_id, {spec.mask_token_id});
    assert_eq!(gguf.tensors().len(), 6 + 15 * {spec.n_layers});

    // Build a matching synthetic target GGUF and verify CpuDFlash2Drafter loads EVERY tensor and runs inject()+draft()!
    let tspec = MiniGlimmerSpec {{
        hidden_size: {spec.hidden_size},
        vocab_size: {spec.vocab_size},
        n_layers: 8,
        ..MiniGlimmerSpec::default()
    }};
    let target = Arc::new(GgufFile::from_bytes(build_mini_glimmer_gguf(&tspec)).expect("target gguf"));
    let drafter = CpuDFlash2Drafter::from_gguf(Arc::clone(&gguf), target)
        .expect("CpuDFlash2Drafter::from_gguf rejected exported tensors/shapes");
    let mut state = drafter.new_state();
    let feat = vec![0.1f32; {spec.hidden_size}];
    let feat_refs: Vec<&[f32]> = (0..cfg.target_layers.len()).map(|_| feat.as_slice()).collect();
    drafter.inject(&mut state, 0, &feat_refs).expect("drafter.inject failed");
    let draft = drafter.draft(&state, 1, 4).expect("drafter.draft failed");
    assert_eq!(draft.tokens.len(), 4);
    println!(
        "RUST_VERIFY_OK: tensors={{}} n_layers={{}} block_size={{}} draft_tokens={{:?}}",
        gguf.tensors().len(),
        cfg.n_layers,
        cfg.block_size,
        draft.tokens
    );
}}
""",
            encoding="utf-8",
        )
        # Reuse repo target dir if present so compilation is fast and never pollutes the repo
        env = dict(os.environ)
        env["CARGO_TARGET_DIR"] = str(pathlib.Path(tempfile.gettempdir()) / "muse_distill_rust_verify_target")
        cmd = [cargo, "run", "--offline", "--quiet", "--", str(gguf_path)]
        proc = subprocess.run(cmd, cwd=str(td_path), env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise AssertionError(
                f"Rust loopy-gguf/DFlash2Config verification FAILED (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        assert "RUST_VERIFY_OK:" in proc.stdout, f"unexpected rust verifier output: {proc.stdout}"
        print(f"  -> {proc.stdout.strip()}")


def test_04_dflash2_gguf(verify_rust: bool = True) -> None:
    m = _load_module("muse_04_dflash2", "04_train_dflash2.py")

    # 0. Verify exact DFlash-2 anchor/target/position alignment matching dflash2_cpu_ref.rs:
    #    ctx = seq[0..n], anchor = seq[n] at pos n, gt_tokens = seq[n+1..n+block_size] at pos n+1..n+block_size-1
    seq = list(range(100, 140))
    ctx_ids, anchor_id, gt_tokens, ctx_pos, blk_pos = m.sample_dflash2_block_window(seq, ctx_len_now=12, block_size=16)
    assert ctx_ids == seq[:12] and ctx_pos == list(range(0, 12))
    assert anchor_id == seq[12] and anchor_id not in ctx_ids, "anchor must be seq[n], not duplicated seq[n-1]"
    assert gt_tokens == seq[13:28] and len(gt_tokens) == 15
    assert blk_pos == list(range(12, 28)) and blk_pos[0] == len(ctx_ids)

    # 1. Verify production Qwen3-4B & Qwen3-1.7B specs have Q4qIlv4Pair-compatible dims (cols % 512 == 0)
    for label, d_model, n_target_layers in [("Qwen3-4B", 2560, 36), ("Qwen3-1.7B", 2048, 28)]:
        taps = m.default_target_layers(n_target_layers, n_taps=4)
        assert len(taps) == 4 and taps == sorted(set(taps)) and all(1 <= t < n_target_layers for t in taps)
        prod_spec = m.DFlash2Spec(
            model_name=f"dflash-{label}-2L",
            n_layers=2,
            hidden_size=d_model,
            ff_dim=6144,
            n_heads=16,
            n_kv_heads=4,
            head_dim=128,
            block_size=16,
            conv_kernel=4,
            conv_group_size=128,
            selector_rank=64,
            selector_top_k=16,
            target_layers=taps,
            vocab_size=151936,
            mask_token_id=151669,
        )
        prod_spec.validate()
        expected = m.expected_dflash2_tensors(prod_spec)
        assert len(expected) == 6 + 15 * 2 == 36
        for name, dims, kind in expected:
            if kind == "mat":
                assert dims[0] % 512 == 0, f"{label} tensor {name} cols={dims[0]} not divisible by 512 for Q4qIlv4Pair"

    # 2. Audit tensor names directly against crates/loopy-engine/src/glimmer_weights.rs
    gw_src = (REPO_ROOT / "crates/loopy-engine/src/glimmer_weights.rs").read_text(encoding="utf-8")
    for req_tok in [
        "fc.weight",
        "enc.output_norm.weight",
        "output_norm.weight",
        "selector_hidden.weight",
        "selector_predecessor.weight",
        "selector_successor.weight",
        "attn_conv_base",
        "ffn_conv_base",
        "attn_conv_proj",
        "ffn_conv_proj",
    ]:
        assert req_tok in gw_src, f"Expected tensor token {req_tok!r} not found in glimmer_weights.rs"

    # 3. Export a compact synthetic 2L DFlash-2 GGUF with full GQA-4 (16Q/4KV), block_size=16, rank=64, 4 taps
    spec = m.DFlash2Spec(
        model_name="dflash-Muse-Distill-Smoke-2L",
        n_layers=2,
        context_length=4096,
        hidden_size=256,
        ff_dim=512,
        n_heads=16,
        n_kv_heads=4,
        head_dim=32,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        rope_dim=32,
        block_size=16,
        conv_kernel=4,
        conv_group_size=16,
        selector_rank=64,
        selector_top_k=16,
        target_layers=[1, 3, 5, 7],
        sliding_window=0,
        vocab_size=320,
        mask_token_id=318,
    )
    spec.validate()

    rng = random.Random(77)
    tensors: Dict[str, List[float]] = {}
    for name, dims, kind in m.expected_dflash2_tensors(spec):
        n = 1
        for dim in dims:
            n *= dim
        if name.endswith("_norm.weight"):
            tensors[name] = [1.0] * n
        elif name.endswith("_conv_base"):
            # [d, conv_kernel, 2] -> identity on tap 0
            vals = []
            for _side in range(2):
                for tap in range(spec.conv_kernel):
                    vals.extend([1.0 if tap == 0 else 0.0] * spec.hidden_size)
            tensors[name] = vals
        else:
            tensors[name] = [rng.uniform(-0.05, 0.05) for _ in range(n)]

    with tempfile.TemporaryDirectory() as td:
        out_gguf = pathlib.Path(td) / "smoke_dflash2.gguf"
        n_bytes = m.write_dflash2_gguf(out_gguf, spec, tensors, mat_dtype="f16", selector_dtype="bf16")
        assert n_bytes == out_gguf.stat().st_size

        # Parse back with independent strict GGUF v3 parser
        kvs, parsed_tensors, data_off = _parse_gguf_v3(out_gguf)
        assert data_off % 32 == 0
        assert kvs["general.architecture"] == "dflash"
        assert kvs["dflash.block_count"] == 2
        assert kvs["dflash.block_size"] == 16
        assert kvs["dflash.attention.head_count"] == 16
        assert kvs["dflash.attention.head_count_kv"] == 4
        assert kvs["dflash.attention.causal"] is False
        assert kvs["dflash.selector_rank"] == 64
        assert kvs["dflash.target_layers"] == [1, 3, 5, 7]
        assert kvs["tokenizer.ggml.mask_token_id"] == 318
        assert len(parsed_tensors) == 36
        assert parsed_tensors["blk.0.attn_conv_base"][0] == (256, 4, 2)
        assert parsed_tensors["blk.0.attn_conv_base"][1] == m.GGML_TYPE_F32
        assert parsed_tensors["fc.weight"][0] == (4 * 256, 256)
        assert parsed_tensors["selector_predecessor.weight"][0] == (64, 320)
        assert parsed_tensors["selector_successor.weight"][0] == (64, 320)

        if verify_rust:
            _verify_with_rust_loopy(out_gguf, spec)

    print("[PASS] (d) 04_train_dflash2.py GGUF v3 export & loopy-gguf / DFlash2Config / CpuDFlash2Drafter parity")


# ---------------------------------------------------------------------------
# (e) 02c_train_grpo.py: RLVR/Dr.GRPO/DAPO math, sandboxes, contamination guard
# ---------------------------------------------------------------------------
def test_02c_train_grpo() -> None:
    m = _load_module("muse_02c_grpo", "02c_train_grpo.py")

    # 1. Built-in end-to-end smoke test (V3 4-domain + V4 6-domain 25/25/15/15/10/10, calibration rewards, sandboxes, Dr.GRPO, DAPO, 2-step pass)
    rep = m.run_smoke_test()
    assert rep["status"] == "PASS"
    assert rep["python_sandbox_checked"] is True
    assert rep["instruction_verifier_checked"] is True
    assert rep["domain_sample_100"] == {"math": 40, "python": 35, "rust": 15, "instruction": 10}
    assert rep["v4_domain_sample_100"] == {
        "specialist_mcq": 25,
        "cold_facts": 25,
        "math": 15,
        "python": 15,
        "rust": 10,
        "instruction": 10,
    }
    assert rep["train_smoke"]["weight_delta"] > 0.0
    assert all(math.isfinite(x) for x in rep["train_smoke"]["losses"])

    # 2. Custom JSONL exclusion & verifiable prompt pool contamination blocking across BOTH V3 and V4 eval suites
    with tempfile.TemporaryDirectory(prefix="muse_grpo_smoke_") as td:
        td_p = pathlib.Path(td)
        excl_p = td_p / "eval_holdout.jsonl"
        excl_prompt = "Compute the exact remainder when 19^42 is divided by 23."
        excl_p.write_text(json.dumps({"prompt": excl_prompt, "expected_answer": "1"}) + "\n", encoding="utf-8")

        ev_mod = _load_module("muse_eval_suite_check", "eval_suite.py")
        v4_leak_fact = ev_mod.BUILTIN_COLD_FACTS_FALLBACK[1][2]
        v4_leak_mcq = ev_mod.BUILTIN_MMLU_PRO_FALLBACK[1][2]

        train_p = td_p / "train_mix.jsonl"
        train_rows = [
            {"id": "leak_1", "task_type": "math", "prompt": excl_prompt, "expected_answer": "1", "split": "train"},
            {"id": "leak_2", "task_type": "math", "prompt": "Fresh question with test split", "expected_answer": "5", "split": "test"},
            {"id": "leak_v4_fact", "task_type": "cold_facts", "prompt": ev_mod.format_cold_fact_prompt(v4_leak_fact), "expected_answer": "Alexander Fleming", "split": "train"},
            {"id": "leak_v4_mcq", "task_type": "specialist_mcq", "prompt": v4_leak_mcq, "expected_answer": "D", "split": "train"},
            {"id": "clean_1", "task_type": "math", "prompt": "Compute 13 * 17 + 19. End with \\boxed{answer}.", "expected_answer": "240", "split": "train"},
        ]
        train_p.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")

        guard = m.ContaminationGuard()
        guard.load_builtin_eval_fallbacks()
        guard.load_jsonl_exclusions([excl_p])
        prompts, stats = m.load_verifiable_prompts(
            guard=guard,
            prompts_jsonl=[train_p],
            use_hf_datasets=False,
            include_v4_knowledge=True,
            offline=True,
        )
        ids = {p.id for p in prompts}
        assert "leak_1" not in ids and "leak_2" not in ids, "Contaminated V3 prompts leaked into GRPO pool"
        assert "leak_v4_fact" not in ids and "leak_v4_mcq" not in ids, "Contaminated V4 knowledge/fact prompts leaked into GRPO pool"
        assert "clean_1" in ids and stats["blocked_contaminated"] >= 4

    print("[PASS] (e) 02c_train_grpo.py V3/V4 6-domain Dr.GRPO/DAPO, anti-hallucination calibration & 540-prompt contamination guard")


# ---------------------------------------------------------------------------
# (f) 06_quant_exl3_student.py: mixed-rate EXL3 planner, recipe & Loopy verifier
# ---------------------------------------------------------------------------
def test_06_quant_exl3_student() -> None:
    m = _load_module("muse_06_exl3", "06_quant_exl3_student.py")

    # 1. Built-in smoke test (4B/8B/9B size caps, V4 Tied EXL3 4B & 8B, FWHT128, recipe YAML, synthetic EXL3 export, dead BF16 embed strip)
    rep = m.run_smoke_test()
    assert rep["status"] == "PASS" and rep["synthetic_ckpt_valid"] is True
    assert rep["synthetic_tied_4b_valid"] is True and rep["synthetic_tied_8b_valid"] is True
    assert rep["dead_bf16_embed_bytes_reclaimed"] >= 131072

    # 2. Verify V3 `4b-2.00g-v3` + V4 `4b-1.89g-v4-tied`, `8b-2.00g-v4-tied`, `8b-2.00g-v4-untied` budgets & strict negative Tied EXL3 checks
    spec_4b = m.KNOWN_STUDENT_SPECS["Qwen/Qwen3-4B-Thinking-2507"]
    spec_8b = m.KNOWN_STUDENT_SPECS["Qwen/Qwen3-8B"]
    plan_v3 = m.plan_mixed_rate_exl3(spec_4b, profile="4b-2.00g-v3", embed_mode="had128-iq2-xxs")
    assert plan_v3.total_disk_bytes <= int(2.02 * m.GIB)
    assert "K1.5" not in plan_v3.rate_histogram and plan_v3.rate_histogram.get("K4") == 253
    rcp_v3 = m.render_exllamav3_recipe_yaml(plan_v3)
    assert "head_bits: 4" in rcp_v3 and '"lm_head":' not in rcp_v3

    plan_v4_4b = m.plan_mixed_rate_exl3(spec_4b, profile="4b-1.89g-v4-tied")
    assert plan_v4_4b.embed_mode == "tied-exl3" and plan_v4_4b.embed_bytes == 0
    assert plan_v4_4b.total_disk_bytes <= int(2.02 * m.GIB) and plan_v4_4b.rate_histogram == {"K4": 253}

    for int_only in (False, True):
        plan_v4_8b = m.plan_mixed_rate_exl3(spec_8b, profile="8b-2.00g-v4-tied", integer_rates_only=int_only)
        assert plan_v4_8b.embed_mode == "tied-exl3" and plan_v4_8b.embed_bytes == 0
        assert plan_v4_8b.total_disk_bytes <= int(2.02 * m.GIB)
        assert "K1.5" not in plan_v4_8b.rate_histogram
        rcp_8b = m.render_exllamav3_recipe_yaml(plan_v4_8b)
        assert "head_bits: 3" in rcp_8b and '"lm_head":' not in rcp_8b

    plan_v4_8b_un = m.plan_mixed_rate_exl3(spec_8b, profile="8b-2.00g-v4-untied")
    assert plan_v4_8b_un.embed_mode == "had128-iq2-xxs" and "K1.5" not in plan_v4_8b_un.rate_histogram
    assert plan_v4_8b_un.total_disk_bytes <= int(2.02 * m.GIB)

    plan_k4_emb = m.plan_mixed_rate_exl3(spec_4b, profile="qwen3-4b-1.85g", size_cap_gib=1.95, embed_mode="exl3-k4")
    assert plan_k4_emb.total_disk_bytes <= int(1.95 * m.GIB)

    with tempfile.TemporaryDirectory(prefix="muse_exl3_neg_") as td:
        ckpt_dir = pathlib.Path(td) / "bad_exl3"
        _, ok_rep = m.build_synthetic_qwen3_exl3_checkpoint(ckpt_dir)
        assert ok_rep["valid"] is True

        # Cap enforcement must fail when size_cap_gib is set below actual checkpoint size
        tiny_cap_rep = m.verify_loopy_exl3_checkpoint(ckpt_dir, size_cap_gib=1e-6)
        assert not tiny_cap_rep["valid"] and any("exceeds cap" in e for e in tiny_cap_rep["errors"])

        # Tied EXL3 negative verifier check: stale gguf_embeddings MUST fail strict verification!
        tied_neg = pathlib.Path(td) / "bad_tied_exl3"
        _, _, ok_tied = m.build_synthetic_qwen3_tied_exl3_checkpoint(tied_neg, profile="4b-1.89g-v4-tied")
        assert ok_tied["valid"] is True and ok_tied["embed_kind"] == "tied_exl3"
        cfg_p = tied_neg / "config.json"
        cfg_obj = json.loads(cfg_p.read_text(encoding="utf-8"))
        cfg_obj["quantization_config"]["gguf_embeddings"] = {"stale": True}
        cfg_p.write_text(json.dumps(cfg_obj, indent=2) + "\n", encoding="utf-8")
        bad_tied = m.verify_loopy_exl3_checkpoint(tied_neg, require_tied_exl3=True)
        assert not bad_tied["valid"] and any("gguf_embeddings" in e for e in bad_tied["errors"])

        # Corrupting mul1 magic bytes must be caught by strict verifier
        sf_path = ckpt_dir / "model.safetensors"
        raw = bytearray(sf_path.read_bytes())
        magic = struct.pack("<I", m.EXL3_MUL1_MULT)
        pos = raw.find(magic)
        assert pos != -1
        raw[pos : pos + 4] = b"\x00\x00\x00\x00"
        sf_path.write_bytes(bytes(raw))
        bad_mul1_rep = m.verify_loopy_exl3_checkpoint(ckpt_dir)
        assert not bad_mul1_rep["valid"] and any("mul1 magic" in e for e in bad_mul1_rep["errors"])

    print("[PASS] (f) 06_quant_exl3_student.py V3/V4 Tied EXL3 (4B & 8B <= 2.02 GiB, ZERO K1.5) & strict verifier")


# ---------------------------------------------------------------------------
# (g) 02d_train_v3_kd_rlvr.py: same-tokenizer Top-K sparse logit KD + Identity pure-CE
# ---------------------------------------------------------------------------
def test_02d_train_v3_kd_rlvr() -> None:
    m = _load_module("muse_02d_v3_kd", "02d_train_v3_kd_rlvr.py")

    rep = m.run_smoke_test()
    assert rep["status"] == "PASS"
    assert rep["tokenizer_parity_verified"] is True
    assert rep["kd_smoke"]["identity_ce_only_verified"] is True
    curves = rep["kd_smoke"]["loss_curves"]
    assert curves["jsd"][-1] < curves["jsd"][0], f"JSD loss did not decrease: {curves['jsd']}"
    assert curves["reverse_kl"][-1] < curves["reverse_kl"][0], f"Reverse-KL loss did not decrease: {curves['reverse_kl']}"

    # Verify domain=='identity' / ce_only==True strictly forces alpha=0.0 (zero Qwen3 teacher logit KL/JSD!)
    assert m.resolve_sample_kd_alpha(0.7, domain="identity") == 0.0
    assert m.resolve_sample_kd_alpha(0.7, ce_only=True) == 0.0
    assert m.resolve_sample_kd_alpha(0.7, domain="cold_facts", ce_only=False) == 0.7

    # Verify load_cot_jsonl_with_meta preserves identity & ce_only flags from 01_generate_cot.py traces
    cot_mod = _load_module("muse_01_cot", "01_generate_cot.py")
    with tempfile.TemporaryDirectory() as td:
        p_mix = pathlib.Path(td) / "v4_mix.jsonl"
        id_recs = cot_mod.build_v4_identity_traces()[:3]
        normal_rec = {
            "id": "norm_1",
            "category": "cold_facts",
            "system": cot_mod.V4_KNOWLEDGE_SYSTEM_PROMPT,
            "prompt": "What is the capital of Japan?",
            "assistant_text": "<think>\nTokyo.\n</think>\n\nTokyo",
        }
        p_mix.write_text("\n".join(json.dumps(r) for r in id_recs + [normal_rec]) + "\n", encoding="utf-8")
        loaded = m.load_cot_jsonl_with_meta(p_mix)
        assert len(loaded) == 4
        assert sum(1 for r in loaded if r["ce_only"] and r["domain"] == "identity") == 3
        assert sum(1 for r in loaded if not r["ce_only"]) == 1

    # Verify auto-backend resolution picks exllamav3 for EXL3 checkpoints and hf for standard HF repos
    assert m._resolve_teacher_backend("async0x42/Qwen3-30B-A3B-Thinking-2507-exl3_4.5bpw", "auto") == "exllamav3"
    assert m._resolve_teacher_backend("Qwen/Qwen3-32B", "auto") == "hf"
    assert m._resolve_teacher_backend("Qwen/Qwen3-32B", "exllamav3") == "exllamav3"

    # Verify V2-safe defaults locked on Stage B
    def_args = m.parse_args([])
    assert def_args.top_k == 64 and def_args.expected_vocab_size == 151936
    assert def_args.use_rslora is False and def_args.lora_r == 64 and def_args.lora_alpha == 64

    print("[PASS] (g) 02d_train_v3_kd_rlvr.py 151,936 parity, Stage A/B JSD/Reverse-KL & Muse identity pure-CE override")


# ---------------------------------------------------------------------------
# (h) eval_suite.py: V3 290-prompt invariance + V4 250-prompt Knowledge/Factual + EXL3 detect
# ---------------------------------------------------------------------------
def test_eval_suite_v4() -> None:
    ev = _load_module("muse_eval_suite_v4", "eval_suite.py")
    # Default CLI preserves exact 290-prompt V3 suite unchanged
    assert ev._resolve_active_suites(ev.parse_args([])) == list(ev.V3_SUITES)
    assert ev._resolve_active_suites(ev.parse_args(["--knowledge-suite"])) == list(ev.KNOWLEDGE_SUITES)
    assert ev._resolve_active_suites(ev.parse_args(["--all-suites"])) == list(ev.ALL_SUITES)
    assert ev._resolve_active_suites(ev.parse_args(["--suites", "mmlu_pro,specialist_stem,cold_facts"])) == [
        "mmlu_pro",
        "specialist_qa",
        "cold_facts",
    ]
    # Auto-detects EXL3 backend on Tied EXL3 directory
    exl_mod = _load_module("muse_06_exl3", "06_quant_exl3_student.py")
    with tempfile.TemporaryDirectory(prefix="muse_eval_exl3_detect_") as td:
        tdir = pathlib.Path(td) / "tied_ckpt"
        exl_mod.build_synthetic_qwen3_tied_exl3_checkpoint(tdir, profile="4b-1.89g-v4-tied")
        assert ev.detect_backend(str(tdir), "auto") == "exl3"

    # Run full built-in eval_suite --self-test (all 7 stages!)
    ev.run_self_tests()
    print("[PASS] (h) eval_suite.py V3 invariance, V4 Knowledge/Factual calibration graders & EXL3 auto-detect")


# ---------------------------------------------------------------------------
# (i) loop_arch.py & (j) 07_train_loop_v5.py: Muse 4B V4-Loop-Pro (v5)
# ---------------------------------------------------------------------------
def test_v5_loop_arch_and_trainer() -> None:
    la = _load_module("muse_v5_loop_arch_test", "loop_arch.py")
    la_rep = la.run_smoke_test()
    assert la_rep["status"] == "PASS"
    assert la_rep["step0_r1_max_abs_diff"] == 0.0
    assert all(la_rep["grad_checks"].values())
    assert la_rep["variants_checked"] == 27
    assert la_rep["prod_budgets_mib"]["pause_extra_bytes"] == 0
    print("[PASS] (i) loop_arch.py Step-0 R=1 bit-exact parity, A1-A4 gradient flow & Q8_0 sidecar export")

    tr = _load_module("muse_v5_loop_trainer_test", "07_train_loop_v5.py")
    tr_rep = tr.run_smoke_test()
    assert tr_rep["status"] == "PASS"
    assert tr_rep["conf_gate_clamped_below_015"] is True
    assert tr_rep["identity_pure_ce_all_depths"] is True
    assert tr_rep["factual_anchor_kl_checked"] is True
    assert tr_rep["stage0_slice_prompts"] == 150
    assert tr_rep["stage1a_quotas_total"] == 12000
    print("[PASS] (j) 07_train_loop_v5.py Conf-Gated alpha_tok(t), Self-KD, PRM BCE, Ouro, Stage 0/1a/4")


def main() -> None:
    ap = argparse.ArgumentParser(description="CPU smoke test suite for scripts/muse_distill/")
    ap.add_argument("--skip-rust", action="store_true", help="Skip live Rust loopy-gguf/DFlash2Config verification")
    args = ap.parse_args()

    test_01_generate_cot()
    test_02_train_student()
    test_03_wsp_bake()
    test_04_dflash2_gguf(verify_rust=not args.skip_rust)
    test_02c_train_grpo()
    test_06_quant_exl3_student()
    test_02d_train_v3_kd_rlvr()
    test_eval_suite_v4()
    test_v5_loop_arch_and_trainer()
    print("\nALL MUSE-DISTILL PIPELINE SMOKE TESTS PASSED!")


if __name__ == "__main__":
    main()
