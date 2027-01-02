#!/usr/bin/env bash
# Stage 5: Convert BF16 HF student -> F16 GGUF -> llama-imatrix -> Ora/RCO mixed-precision
# quantization + 2L DFlash-2 mixed-precision quantization -> Q4qIlv4Pair .lpack -> E2E Eval.
#
# Target footprints:
#   - ora-4b-1.6g    : Muse-Distill-4B  ~1.56-1.65 GiB (IQ3_XXS base + IQ3_S sensitive + Q4_K/Q6_K emb/out)
#   - ora-4b-1.7g    : Muse-Distill-4B  ~1.68-1.72 GiB (IQ3_S base + Q4_K/Q6_K emb/out)
#   - ora-4b-1.8g    : Muse-Distill-4B  ~1.75-1.83 GiB total w/ drafter (IQ3_S base + IQ4_XS attn/down + Q5_K/Q6_K emb/v/down)
#   - ora-1.7b-1.0g  : Muse-Distill-1.7B ~0.99 GiB     (Q4_K base + Q5_K attn_v/out + Q4_K emb)
#   - ora-1.7b-1.15g : Muse-Distill-1.7B ~1.10-1.12 GiB total w/ drafter (Q4_K/Q5_K/Q6_K hybrid)
#   - 2L/3L DFlash-2 : Q3_K_S base + Q3_K fc.weight + BF16 selector_hidden + Q5_0 selector_{predecessor,successor}
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"

MODEL_DIR=""
DFLASH_F16=""
NAME="Muse-Distill-4B"
PROFILE="ora-4b-1.6g"
OUT_DIR=""
EVAL_DIR=""
COT_JSONL=""
CALIB_FILE=""
VENV_DIR="${MUSE_VENV_DIR:-$HOME/.venvs/muse_distill}"
LLAMA_DIR="${MUSE_LLAMA_DIR:-$HOME/llama.cpp-muse-distill}"
LOOPY_BIN="${LOOPY_BIN:-$REPO_ROOT/target/release/loopy}"
IMATRIX_CHUNKS="${MUSE_IMATRIX_CHUNKS:-120}"
SKIP_EVAL=0
SKIP_PACK=0

usage() {
    cat <<EOF
Usage: $(basename "$0") --model-dir <hf_bf16_dir> --out-dir <dir> [options]
  --model-dir <path>      Distilled+WSP BF16 HuggingFace checkpoint directory
  --dflash-f16 <path>     Optional 2L DFlash-2 F16/BF16 GGUF from 04_train_dflash2.py
  --name <str>            Output artifact stem (default: $NAME)
  --profile <str>         Quant profile: ora-4b-1.6g | ora-4b-1.7g | ora-4b-1.8g | ora-1.7b-1.0g | ora-1.7b-1.15g
  --out-dir <path>        Directory for GGUF & .lpack artifacts
  --eval-dir <path>       Directory for PPL, parity, and bench reports
  --cot-jsonl <path>      Optional CoT JSONL to enrich imatrix calibration text
  --calib-file <path>     Explicit calibration text file (overrides auto-generated mix)
  --imatrix-chunks <N>    Number of 512-token imatrix chunks (default: $IMATRIX_CHUNKS)
  --venv-dir <path>       Python venv for convert_hf_to_gguf.py (default: $VENV_DIR)
  --llama-dir <path>      llama.cpp directory (default: $LLAMA_DIR)
  --skip-pack             Skip loopy pack (.lpack Q4qIlv4Pair build)
  --skip-eval             Skip PPL / parity / throughput eval
  -h, --help              Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model-dir) MODEL_DIR="$2"; shift 2 ;;
        --dflash-f16) DFLASH_F16="$2"; shift 2 ;;
        --name) NAME="$2"; shift 2 ;;
        --profile) PROFILE="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --eval-dir) EVAL_DIR="$2"; shift 2 ;;
        --cot-jsonl) COT_JSONL="$2"; shift 2 ;;
        --calib-file) CALIB_FILE="$2"; shift 2 ;;
        --imatrix-chunks) IMATRIX_CHUNKS="$2"; shift 2 ;;
        --venv-dir) VENV_DIR="$2"; shift 2 ;;
        --llama-dir) LLAMA_DIR="$2"; shift 2 ;;
        --skip-pack) SKIP_PACK=1; shift ;;
        --skip-eval) SKIP_EVAL=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "ERROR: unknown argument: $1" >&2; usage; exit 1 ;;
    esac
done

if [[ -z "$MODEL_DIR" || -z "$OUT_DIR" ]]; then
    echo "ERROR: --model-dir and --out-dir are required." >&2
    usage
    exit 1
fi
EVAL_DIR="${EVAL_DIR:-$OUT_DIR/eval}"

mkdir -p "$OUT_DIR" "$EVAL_DIR"

PYTHON_BIN="$VENV_DIR/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
    PYTHON_BIN="python3"
fi

LLAMA_BIN="$LLAMA_DIR/build/bin"
CONVERT_PY="$LLAMA_DIR/convert_hf_to_gguf.py"
QUANTIZE_BIN="$LLAMA_BIN/llama-quantize"
IMATRIX_BIN="$LLAMA_BIN/llama-imatrix"
PPL_BIN="$LLAMA_BIN/llama-perplexity"

log() { echo "[05_quant_pack_eval] $*"; }

for req in "$CONVERT_PY" "$QUANTIZE_BIN" "$IMATRIX_BIN"; do
    if [[ ! -e "$req" ]]; then
        echo "ERROR: required llama.cpp tool missing: $req (run 00_setup_5090.sh first)" >&2
        exit 1
    fi
done

# -----------------------------------------------------------------------------
# 1. Convert BF16 HF student -> F16 GGUF
# -----------------------------------------------------------------------------
F16_GGUF="$OUT_DIR/${NAME}-F16.gguf"
if [[ ! -f "$F16_GGUF" ]]; then
    log "Converting $MODEL_DIR -> $F16_GGUF ..."
    "$PYTHON_BIN" "$CONVERT_PY" "$MODEL_DIR" \
        --outfile "$F16_GGUF" \
        --outtype f16
else
    log "Reusing existing F16 GGUF: $F16_GGUF"
fi

# -----------------------------------------------------------------------------
# 2. Build diverse calibration + eval text corpus & compute llama-imatrix
# -----------------------------------------------------------------------------
if [[ -z "$CALIB_FILE" ]]; then
    CALIB_FILE="$OUT_DIR/calibration_mix.txt"
    EVAL_TEXT="$EVAL_DIR/eval_heldout.txt"
    log "Building diverse calibration & held-out PPL corpus..."
    "$PYTHON_BIN" - "$CALIB_FILE" "$EVAL_TEXT" "${COT_JSONL:-}" <<'PY'
import json, pathlib, sys

calib_path = pathlib.Path(sys.argv[1])
eval_path = pathlib.Path(sys.argv[2])
cot_path = sys.argv[3]

# Built-in diverse multi-domain seed calibration passages (math, code, systems, prose)
seed_passages = [
    (
        "Theorem (Spectral Decomposition of Symmetric Matrices): Every real symmetric matrix A in R^{n x n} "
        "admits an orthogonal eigenbasis Q such that A = Q Lambda Q^T. For rank-1 orthogonal projection "
        "P = I - r r^T with ||r||_2 = 1, P^2 = P, P^T = P, and the subspace orthogonal to r is preserved identically."
    ),
    (
        "fn binary_search_first<T: Ord>(xs: &[T], target: &T) -> usize {\n"
        "    let (mut lo, mut hi) = (0usize, xs.len());\n"
        "    while lo < hi {\n"
        "        let mid = lo + (hi - lo) / 2;\n"
        "        if &xs[mid] < target { lo = mid + 1; } else { hi = mid; }\n"
        "    }\n"
        "    lo\n"
        "}\n"
    ),
    (
        "def dijkstra(graph: dict[int, list[tuple[int, float]]], src: int) -> dict[int, float]:\n"
        "    import heapq\n"
        "    dist = {src: 0.0}\n"
        "    pq = [(0.0, src)]\n"
        "    while pq:\n"
        "        d, u = heapq.heappop(pq)\n"
        "        if d > dist.get(u, float('inf')): continue\n"
        "        for v, w in graph.get(u, ()):\n"
        "            nd = d + w\n"
        "            if nd < dist.get(v, float('inf')):\n"
        "                dist[v] = nd\n"
        "                heapq.heappush(pq, (nd, v))\n"
        "    return dist\n"
    ),
    (
        "On unified-memory Apple Silicon and discrete Blackwell GPUs, decode latency is dominated by weight "
        "bandwidth rather than floating-point throughput. Packing pairs of 256-weight superblocks into a "
        "16-byte-aligned 4-row interleaved layout (Q4qIlv4Pair) eliminates padding overhead while maximizing "
        "coalesced warp loads across IQ2_S, IQ3_XXS, IQ3_S, and Q4_K weights."
    ),
    (
        "Speculative decoding with a lightweight non-causal DFlash-2 drafter predicts up to 15 mask slots "
        "conditioned on fused multi-layer hidden states from the target model. A low-rank bilinear selector "
        "scores pairwise transitions over top-k unary candidates so the target verifies an entire block in "
        "one forward pass with mathematically identical greedy output."
    ),
    (
        "Let p be an odd prime and let a be an integer not divisible by p. By Euler's criterion, "
        "a^((p-1)/2) is congruent to 1 mod p if and only if a is a quadratic residue modulo p, and "
        "congruent to -1 mod p otherwise. Combining this with Gauss's lemma yields quadratic reciprocity."
    ),
]

calib_lines = []
eval_lines = []
if cot_path and pathlib.Path(cot_path).is_file():
    with open(cot_path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    # Hold out last 5% (min 32, max 128) for PPL evaluation, sample up to 600 for imatrix calibration
    n_eval = min(128, max(16, len(rows) // 20)) if len(rows) >= 40 else 0
    eval_rows = rows[-n_eval:] if n_eval else []
    train_rows = rows[:-n_eval] if n_eval else rows
    step = max(1, len(train_rows) // 600)
    for r in train_rows[::step][:600]:
        calib_lines.append(f"User: {r.get('prompt', '')}\nAssistant: {r.get('assistant_text', r.get('answer', ''))}\n")
    for r in eval_rows:
        eval_lines.append(f"User: {r.get('prompt', '')}\nAssistant: {r.get('assistant_text', r.get('answer', ''))}\n")

# Always include diverse technical seed passages so imatrix sees code + math + systems prose
for _ in range(max(1, 40 - len(calib_lines) // 10)):
    calib_lines.extend(seed_passages)
if not eval_lines:
    eval_lines = seed_passages * 8

calib_path.write_text("\n\n".join(calib_lines), encoding="utf-8")
eval_path.write_text("\n\n".join(eval_lines), encoding="utf-8")
print(f"[05_quant_pack_eval] Wrote calibration ({calib_path.stat().st_size} B) & eval ({eval_path.stat().st_size} B)")
PY
else
    EVAL_TEXT="$CALIB_FILE"
fi

IMATRIX_DAT="$OUT_DIR/${NAME}.imatrix.dat"
if [[ ! -f "$IMATRIX_DAT" ]]; then
    log "Computing importance matrix ($IMATRIX_CHUNKS chunks) -> $IMATRIX_DAT ..."
    "$IMATRIX_BIN" \
        -m "$F16_GGUF" \
        -f "$CALIB_FILE" \
        -o "$IMATRIX_DAT" \
        --chunk 512 \
        --chunks "$IMATRIX_CHUNKS" \
        -ngl 99
else
    log "Reusing existing imatrix: $IMATRIX_DAT"
fi

# -----------------------------------------------------------------------------
# 3. Ora/RCO Mixed-Precision Student Quantization
# -----------------------------------------------------------------------------
QUANT_ARGS=(--imatrix "$IMATRIX_DAT")
case "$PROFILE" in
    ora-4b-1.6g)
        # Target: ~1.56-1.65 GiB for Qwen3-4B (IQ3_XXS base + IQ3_S sensitive attn/early/late + Q4_K emb/out)
        BASE_QUANT="IQ3_XXS"
        OUT_GGUF="$OUT_DIR/${NAME}-Ora-IQ3_XXS.gguf"
        QUANT_ARGS+=(
            --token-embedding-type Q4_K
            --output-tensor-type Q6_K
            --tensor-type 'blk\.(0|1|2|33|34|35)\.attn_(q|k|v|output)\.weight=iq3_s'
            --tensor-type 'blk\.(0|1|34|35)\.ffn_down\.weight=iq3_s'
            --tensor-type 'attn_v\.weight=q5_k'
            --tensor-type 'attn_output\.weight=iq3_s'
        )
        ;;
    ora-4b-1.7g)
        # Target: ~1.68-1.72 GiB for Qwen3-4B (IQ3_S base + Q4_K emb + Q6_K out)
        BASE_QUANT="IQ3_S"
        OUT_GGUF="$OUT_DIR/${NAME}-Ora-IQ3_S.gguf"
        QUANT_ARGS+=(
            --token-embedding-type Q4_K
            --output-tensor-type Q6_K
            --tensor-type 'attn_v\.weight=q5_k'
        )
        ;;
    ora-4b-1.8g)
        # Target: ~1.76 GiB student (~1.82-1.84 GiB total incl. 2L/3L drafter, < 2.0 GiB!)
        # IQ3_S base + IQ4_XS edge attn/ffn_down + Q5_K emb/attn_v/outer-down + Q6_K out
        BASE_QUANT="IQ3_S"
        OUT_GGUF="$OUT_DIR/${NAME}-Ora-IQ3_S-1.8g.gguf"
        QUANT_ARGS+=(
            --token-embedding-type Q5_K
            --output-tensor-type Q6_K
            --tensor-type 'attn_v\.weight=q5_k'
            --tensor-type 'blk\.(0|1|2|33|34|35)\.attn_(q|k|output)\.weight=iq4_xs'
            --tensor-type 'blk\.(0|35)\.ffn_down\.weight=q5_k'
            --tensor-type 'blk\.(1|2|33|34)\.ffn_down\.weight=iq4_xs'
        )
        ;;
    ora-1.7b-1.0g)
        # Target: ~0.99 GiB for Qwen3-1.7B (Q4_K base + Q5_K attn_v/out + Q4_K emb)
        BASE_QUANT="Q4_K"
        OUT_GGUF="$OUT_DIR/${NAME}-Ora-Q4_K.gguf"
        QUANT_ARGS+=(
            --token-embedding-type Q4_K
            --output-tensor-type Q5_K
            --tensor-type 'attn_v\.weight=q5_k'
            --tensor-type 'blk\.(0|27)\.ffn_down\.weight=q5_k'
        )
        ;;
    ora-1.7b-1.15g)
        # Target: ~1.04-1.06 GiB student (~1.10-1.12 GiB total incl. drafter)
        # Q4_K base + Q5_K emb/all-attn/mid-down/edge-gate-up + Q6_K edge-down/out
        BASE_QUANT="Q4_K"
        OUT_GGUF="$OUT_DIR/${NAME}-Ora-Q4_K-1.15g.gguf"
        QUANT_ARGS+=(
            --token-embedding-type Q5_K
            --output-tensor-type Q6_K
            --tensor-type 'attn_(q|k|v|output)\.weight=q5_k'
            --tensor-type 'blk\.(0|1|2|25|26|27)\.ffn_down\.weight=q6_k'
            --tensor-type 'blk\.([3-9]|1[0-9]|2[0-4])\.ffn_down\.weight=q5_k'
            --tensor-type 'blk\.(0|1|26|27)\.ffn_(gate|up)\.weight=q5_k'
        )
        ;;
    *)
        echo "ERROR: unknown --profile '$PROFILE' (expected ora-4b-1.6g | ora-4b-1.7g | ora-4b-1.8g | ora-1.7b-1.0g | ora-1.7b-1.15g)" >&2
        exit 1
        ;;
esac

log "Quantizing student ($PROFILE -> $BASE_QUANT) -> $OUT_GGUF ..."
"$QUANTIZE_BIN" "${QUANT_ARGS[@]}" "$F16_GGUF" "$OUT_GGUF" "$BASE_QUANT"

STUDENT_BYTES="$(stat -c%s "$OUT_GGUF" 2>/dev/null || stat -f%z "$OUT_GGUF")"
STUDENT_GIB="$(python3 -c "print(f'{$STUDENT_BYTES / (1024**3):.3f}')")"
log "Student quantized GGUF: $OUT_GGUF ($STUDENT_GIB GiB)"

# -----------------------------------------------------------------------------
# 4. Quantize 2L DFlash-2 Drafter (IQ2_S + Q3_K fc + BF16 selector_hidden + Q5_0 CPU selectors)
#    NOTE: selector_hidden.weight is loaded on GPU (glimmer_weights.rs:2595) where Metal
#    QuantType does NOT support Q5_0; keep it BF16 (~320 KiB) while CPU-only predecessor/successor use Q5_0.
# -----------------------------------------------------------------------------
DFLASH_QUANT=""
if [[ -n "$DFLASH_F16" && -f "$DFLASH_F16" ]]; then
    DFLASH_LAYERS_TAG="2L"
    if [[ "$DFLASH_F16" == *3L* || "$DFLASH_F16" == *3l* ]]; then
        DFLASH_LAYERS_TAG="3L"
    fi
    DFLASH_QUANT="$OUT_DIR/dflash-${NAME}-${DFLASH_LAYERS_TAG}-Q3_K-MIX.gguf"
    log "Quantizing ${DFLASH_LAYERS_TAG} DFlash-2 drafter -> $DFLASH_QUANT ..."
    "$QUANTIZE_BIN" \
        --allow-requantize \
        --tensor-type 'fc\.weight=q3_k' \
        --tensor-type 'selector_hidden\.weight=bf16' \
        --tensor-type 'selector_predecessor\.weight=q5_0' \
        --tensor-type 'selector_successor\.weight=q5_0' \
        "$DFLASH_F16" "$DFLASH_QUANT" Q3_K_S
    DFL_BYTES="$(stat -c%s "$DFLASH_QUANT" 2>/dev/null || stat -f%z "$DFLASH_QUANT")"
    DFL_MIB="$(python3 -c "print(f'{$DFL_BYTES / (1024**2):.1f}')")"
    log "Drafter quantized GGUF: $DFLASH_QUANT ($DFL_MIB MiB)"
fi

# -----------------------------------------------------------------------------
# 5. Build Zero-Padding Q4qIlv4Pair .lpack Caches via `loopy pack`
# -----------------------------------------------------------------------------
if [[ "$SKIP_PACK" -eq 0 && -x "$LOOPY_BIN" ]]; then
    log "Building Q4qIlv4Pair .lpack for $OUT_GGUF ..."
    "$LOOPY_BIN" pack "$OUT_GGUF" -o "${OUT_GGUF%.gguf}.lpack" --force --json \
        > "$EVAL_DIR/pack_student.json" || log "WARNING: loopy pack on student exited non-zero (architecture may require loopy Qwen3 engine support)"
    if [[ -n "$DFLASH_QUANT" && -f "$DFLASH_QUANT" ]]; then
        log "Building Q4qIlv4Pair .lpack for $DFLASH_QUANT ..."
        "$LOOPY_BIN" pack "$DFLASH_QUANT" -o "${DFLASH_QUANT%.gguf}.lpack" --force --json \
            > "$EVAL_DIR/pack_drafter.json" || log "WARNING: loopy pack on drafter exited non-zero"
    fi
fi

# -----------------------------------------------------------------------------
# 6. End-to-End Evaluation (PPL + Math/Code/Chat + Greedy DFlash Parity + tok/s)
# -----------------------------------------------------------------------------
if [[ "$SKIP_EVAL" -eq 0 ]]; then
    log "Running end-to-end evaluation -> $EVAL_DIR ..."

    # 6a. Held-out perplexity via llama-perplexity
    if [[ -x "$PPL_BIN" && -f "$EVAL_TEXT" ]]; then
        log "Measuring held-out PPL on $EVAL_TEXT ..."
        "$PPL_BIN" -m "$OUT_GGUF" -f "$EVAL_TEXT" -c 2048 --chunks 32 -ngl 99 \
            > "$EVAL_DIR/perplexity.txt" 2>&1 || true
        grep -E "Final estimate|PPL" "$EVAL_DIR/perplexity.txt" | tail -n 5 || true
    fi

    # 6b. loopy inspect + smoke prompts + greedy DFlash-2 parity + tok/s bench
    if [[ -x "$LOOPY_BIN" ]]; then
        "$LOOPY_BIN" inspect "$OUT_GGUF" --json > "$EVAL_DIR/inspect.json" 2>&1 || true

        # Math / Code / Chat prompts + exact greedy parity check
        PARITY_PROMPT="Solve step by step: what is the sum of all integers from 1 to 100, and write a 3-line Python function verifying it?"
        PLAIN_JSON="$EVAL_DIR/parity_plain.json"
        SPEC_JSON="$EVAL_DIR/parity_dflash.json"

        log "Running plain greedy smoke generation..."
        "$LOOPY_BIN" run "$OUT_GGUF" \
            --chat-template \
            -p "$PARITY_PROMPT" \
            --max-tokens 192 \
            --temp 0.0 \
            --spec off \
            --dump-tokens-json "$PLAIN_JSON" \
            > "$EVAL_DIR/sample_plain.txt" 2>&1 || true

        if [[ -n "$DFLASH_QUANT" && -f "$DFLASH_QUANT" ]]; then
            log "Running DFlash-2 greedy speculative generation & parity check..."
            "$LOOPY_BIN" run "$OUT_GGUF" \
                --assistant "$DFLASH_QUANT" \
                --chat-template \
                -p "$PARITY_PROMPT" \
                --max-tokens 192 \
                --temp 0.0 \
                --spec mtp \
                --draft-len 15 \
                --dump-tokens-json "$SPEC_JSON" \
                > "$EVAL_DIR/sample_dflash.txt" 2>&1 || true

            if [[ -f "$PLAIN_JSON" && -f "$SPEC_JSON" ]]; then
                python3 - "$PLAIN_JSON" "$SPEC_JSON" "$EVAL_DIR/parity_report.json" <<'PY'
import json, pathlib, sys
p = json.loads(pathlib.Path(sys.argv[1]).read_text())
s = json.loads(pathlib.Path(sys.argv[2]).read_text())
pt = p.get("generated_tokens", p.get("tokens", p.get("output_tokens", [])))
st = s.get("generated_tokens", s.get("tokens", s.get("output_tokens", [])))
match = (pt == st) and len(pt) > 0
report = {"exact_greedy_parity": match, "plain_len": len(pt), "dflash_len": len(st)}
pathlib.Path(sys.argv[3]).write_text(json.dumps(report, indent=2))
print(f"[05_quant_pack_eval] Greedy DFlash-2 parity: {'PASS' if match else 'MISMATCH'} (len={len(pt)} vs {len(st)})")
if not match:
    sys.exit(2)
PY
            fi

            log "Benchmarking decode tok/s with DFlash-2..."
            "$LOOPY_BIN" bench -m "$OUT_GGUF" --assistant "$DFLASH_QUANT" --spec mtp --json \
                > "$EVAL_DIR/bench_dflash.json" 2>&1 || true
        else
            log "Benchmarking plain decode tok/s..."
            "$LOOPY_BIN" bench -m "$OUT_GGUF" --spec off --json \
                > "$EVAL_DIR/bench_plain.json" 2>&1 || true
        fi
    fi

    # 6c. Write consolidated summary JSON
    python3 - "$EVAL_DIR/summary.json" "$NAME" "$PROFILE" "$OUT_GGUF" "$STUDENT_BYTES" "${DFLASH_QUANT:-}" "$EVAL_DIR" <<'PY'
import json, pathlib, sys
out, name, profile, gguf_path, n_bytes, dfl_path, eval_dir = sys.argv[1:8]
eval_p = pathlib.Path(eval_dir)
dfl_bytes = pathlib.Path(dfl_path).stat().st_size if dfl_path and pathlib.Path(dfl_path).is_file() else 0
summary = {
    "name": name,
    "profile": profile,
    "student_gguf": gguf_path,
    "student_bytes": int(n_bytes),
    "student_gib": round(int(n_bytes) / (1024**3), 4),
    "dflash_gguf": dfl_path or None,
    "dflash_mib": round(dfl_bytes / (1024**2), 2) if dfl_bytes else None,
    "total_gib": round((int(n_bytes) + dfl_bytes) / (1024**3), 4),
}
parity_f = eval_p / "parity_report.json"
if parity_f.is_file():
    summary["parity"] = json.loads(parity_f.read_text())
ppl_f = eval_p / "perplexity.txt"
if ppl_f.is_file():
    for line in ppl_f.read_text(errors="replace").splitlines():
        if "Final estimate" in line:
            summary["ppl_line"] = line.strip()
pathlib.Path(out).write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY
fi

log "Stage 5 complete for $NAME."
