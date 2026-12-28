#!/usr/bin/env bash
# One-command orchestrator for the 2x RTX 5090 Muse-Distill pipeline.
# Supports BOTH topologies:
#   1) --topology single-2gpu : 1 box with 2x RTX 5090 (CUDA_VISIBLE_DEVICES=0 & 1)
#        - CoT gen: 2 parallel `loopy serve` instances (shard 0 on GPU 0, shard 1 on GPU 1)
#        - Train:   --train-mode parallel (4B QLoRA r=64 on GPU 0 + 1.7B full-BF16 on GPU 1)
#                   OR --train-mode fsdp2 (2-GPU FSDP2 full-BF16 for 4B, then 1.7B)
#   2) --topology two-box     : 2 separate 1-GPU RTX 5090 boxes (--box-id 0 or --box-id 1)
#        - Box 0 owns CoT shard 0/2 + Muse-Distill-4B (QLoRA r=64 -> BF16 -> WSP -> DFlash-2 -> Ora/RCO)
#        - Box 1 owns CoT shard 1/2 + Muse-Distill-1.7B (full-BF16 -> WSP -> DFlash-2 -> Ora/RCO)
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"

TOPOLOGY="single-2gpu"
BOX_ID=0
TRAIN_MODE="parallel"
MODELS="4b,1.7b"
WORK_DIR="${MUSE_WORK_DIR:-$HOME/muse_distill_work}"
VENV_DIR="${MUSE_VENV_DIR:-$HOME/.venvs/muse_distill}"
LLAMA_DIR="${MUSE_LLAMA_DIR:-$HOME/llama.cpp-muse-distill}"
CACHE_DIR="${LOOPY_MODEL_DIR:-$HOME/.cache/loopy/models}"
LOOPY_BIN="${LOOPY_BIN:-$REPO_ROOT/target/release/loopy}"

TEACHER_GGUF="${MUSE_TEACHER_GGUF:-$CACHE_DIR/Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf}"
TEACHER_DRAFTER="${MUSE_TEACHER_DRAFTER:-$CACHE_DIR/dflash-Muse-Glimmer-1.5-30B-Q2_K_S-MIX.gguf}"

NUM_PROMPTS="${MUSE_NUM_PROMPTS:-12000}"
BATCH_SIZE="${MUSE_BATCH_SIZE:-32}"
REASONING_EFFORT="${MUSE_REASONING_EFFORT:-high}"
BASE_PORT="${MUSE_SERVE_PORT:-18080}"
WSP_ALPHA="${MUSE_WSP_ALPHA:-0.85}"
DFLASH_STEPS="${MUSE_DFLASH_STEPS:-2000}"
QUANT_4B_PROFILE="${MUSE_QUANT_4B_PROFILE:-ora-4b-1.6g}"
QUANT_1P7B_PROFILE="${MUSE_QUANT_1P7B_PROFILE:-ora-1.7b-1.0g}"

FROM_STEP=0
TO_STEP=5
ONLY_STEP=""
SKIP_SETUP=0
DRY_RUN=0

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]
  --topology <single-2gpu|two-box>  Cluster topology (default: $TOPOLOGY)
  --box-id <0|1>                    Box index for --topology two-box (default: $BOX_ID)
  --train-mode <parallel|fsdp2>     Training mode for single-2gpu (default: $TRAIN_MODE)
  --models <4b,1.7b|4b|1.7b>        Which student models to build (default: $MODELS)
  --work-dir <path>                 Workspace for CoT, checkpoints, GGUFs (default: $WORK_DIR)
  --venv-dir <path>                 Python venv path (default: $VENV_DIR)
  --llama-dir <path>                llama.cpp checkout path (default: $LLAMA_DIR)
  --teacher-gguf <path>             Teacher GGUF path (default: $TEACHER_GGUF)
  --num-prompts <N>                 Total CoT prompts across both shards (default: $NUM_PROMPTS)
  --batch-size <B>                  loopy serve --parallel & async concurrency (default: $BATCH_SIZE)
  --reasoning-effort <lvl>          Teacher reasoning effort (low|high|xhigh, default: $REASONING_EFFORT)
  --wsp-alpha <f>                   WSP ablation strength (default: $WSP_ALPHA)
  --dflash-steps <N>                DFlash-2 training steps (default: $DFLASH_STEPS)
  --quant-4b-profile <p>            4B quant profile: ora-4b-1.6g | ora-4b-1.7g (default: $QUANT_4B_PROFILE)
  --from-step <0..5>                Start at pipeline step N (default: 0)
  --to-step <0..5>                  Stop after pipeline step N (default: 5)
  --only-step <0..5>                Run only step N
  --skip-setup                      Skip step 0 (00_setup_5090.sh)
  --dry-run                         Print commands without executing
  -h, --help                        Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --topology) TOPOLOGY="$2"; shift 2 ;;
        --box-id) BOX_ID="$2"; shift 2 ;;
        --train-mode) TRAIN_MODE="$2"; shift 2 ;;
        --models) MODELS="$2"; shift 2 ;;
        --work-dir) WORK_DIR="$2"; shift 2 ;;
        --venv-dir) VENV_DIR="$2"; shift 2 ;;
        --llama-dir) LLAMA_DIR="$2"; shift 2 ;;
        --teacher-gguf) TEACHER_GGUF="$2"; shift 2 ;;
        --teacher-drafter) TEACHER_DRAFTER="$2"; shift 2 ;;
        --num-prompts) NUM_PROMPTS="$2"; shift 2 ;;
        --batch-size) BATCH_SIZE="$2"; shift 2 ;;
        --reasoning-effort) REASONING_EFFORT="$2"; shift 2 ;;
        --wsp-alpha) WSP_ALPHA="$2"; shift 2 ;;
        --dflash-steps) DFLASH_STEPS="$2"; shift 2 ;;
        --quant-4b-profile) QUANT_4B_PROFILE="$2"; shift 2 ;;
        --from-step) FROM_STEP="$2"; shift 2 ;;
        --to-step) TO_STEP="$2"; shift 2 ;;
        --only-step) ONLY_STEP="$2"; shift 2 ;;
        --skip-setup) SKIP_SETUP=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "ERROR: unknown argument: $1" >&2; usage; exit 1 ;;
    esac
done

if [[ -n "$ONLY_STEP" ]]; then
    FROM_STEP="$ONLY_STEP"
    TO_STEP="$ONLY_STEP"
fi

if [[ "$TOPOLOGY" != "single-2gpu" && "$TOPOLOGY" != "two-box" ]]; then
    echo "ERROR: --topology must be 'single-2gpu' or 'two-box' (got '$TOPOLOGY')" >&2
    exit 1
fi
if [[ "$TOPOLOGY" == "two-box" && "$BOX_ID" != "0" && "$BOX_ID" != "1" ]]; then
    echo "ERROR: --box-id must be 0 or 1 (got '$BOX_ID')" >&2
    exit 1
fi
if [[ "$TRAIN_MODE" != "parallel" && "$TRAIN_MODE" != "fsdp2" ]]; then
    echo "ERROR: --train-mode must be 'parallel' or 'fsdp2' (got '$TRAIN_MODE')" >&2
    exit 1
fi

log() { echo "[run_all] $*"; }

run_cmd() {
    log "+ $*"
    if [[ "$DRY_RUN" -eq 0 ]]; then
        "$@"
    fi
}

should_run() {
    local step="$1"
    [[ "$step" -ge "$FROM_STEP" && "$step" -le "$TO_STEP" ]]
}

want_model() {
    local tag="$1"
    if [[ "$TOPOLOGY" == "two-box" ]]; then
        if [[ "$BOX_ID" -eq 0 && "$tag" != "4b" ]]; then return 1; fi
        if [[ "$BOX_ID" -eq 1 && "$tag" != "1.7b" ]]; then return 1; fi
    fi
    [[ ",$MODELS," == *",$tag,"* ]]
}

SERVE_PIDS=()
cleanup_servers() {
    for pid in "${SERVE_PIDS[@]:-}"; do
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
            log "Stopping background loopy serve PID $pid..."
            kill "$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
        fi
    done
    SERVE_PIDS=()
}
trap cleanup_servers EXIT INT TERM

wait_for_health() {
    local url="$1"
    local timeout_s="${2:-240}"
    local start_ts
    start_ts="$(date +%s)"
    while true; do
        if curl -fsS "${url}/health" 2>/dev/null | grep -Eq '"ready"[[:space:]]*:[[:space:]]*true'; then
            log "Server healthy at $url"
            return 0
        fi
        local now_ts
        now_ts="$(date +%s)"
        if (( now_ts - start_ts >= timeout_s )); then
            echo "ERROR: timed out waiting for loopy serve at $url after ${timeout_s}s" >&2
            return 1
        fi
        sleep 2
    done
}

start_loopy_teacher() {
    local gpu_id="$1"
    local port="$2"
    local logfile="$3"
    log "Starting loopy serve on GPU $gpu_id port $port (parallel=$BATCH_SIZE) -> $logfile"
    if [[ "$DRY_RUN" -eq 1 ]]; then
        log "+ CUDA_VISIBLE_DEVICES=$gpu_id $LOOPY_BIN serve $TEACHER_GGUF --host 127.0.0.1 --port $port --parallel $BATCH_SIZE --ctx-size 8192 --max-queue 256 --timeout-secs 600 --default-reasoning-effort $REASONING_EFFORT --no-ui"
        return 0
    fi
    CUDA_VISIBLE_DEVICES="$gpu_id" "$LOOPY_BIN" serve "$TEACHER_GGUF" \
        --host 127.0.0.1 \
        --port "$port" \
        --parallel "$BATCH_SIZE" \
        --ctx-size 8192 \
        --max-queue 256 \
        --timeout-secs 600 \
        --default-reasoning-effort "$REASONING_EFFORT" \
        --no-ui \
        >"$logfile" 2>&1 &
    local pid=$!
    SERVE_PIDS+=("$pid")
    wait_for_health "http://127.0.0.1:$port" 300
}

mkdir -p "$WORK_DIR"/{logs,cot,checkpoints,wsp,dflash2,gguf,eval}

PYTHON_BIN="$VENV_DIR/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
    PYTHON_BIN="python3"
fi

# -----------------------------------------------------------------------------
# Step 0: Setup
# -----------------------------------------------------------------------------
if should_run 0 && [[ "$SKIP_SETUP" -eq 0 ]]; then
    log "=== Step 0: RTX 5090 environment & binary setup ==="
    run_cmd bash "$SCRIPT_DIR/00_setup_5090.sh" \
        --venv-dir "$VENV_DIR" \
        --llama-dir "$LLAMA_DIR" \
        --cache-dir "$CACHE_DIR"
    if [[ -x "$VENV_DIR/bin/python" ]]; then
        PYTHON_BIN="$VENV_DIR/bin/python"
    fi
fi

COT_MERGED="$WORK_DIR/cot/cot_merged.jsonl"

# -----------------------------------------------------------------------------
# Step 1: High-throughput CoT generation (2-way sharded)
# -----------------------------------------------------------------------------
if should_run 1; then
    log "=== Step 1: Async CoT distillation generation via loopy serve ==="
    if [[ "$TOPOLOGY" == "single-2gpu" ]]; then
        PORT0="$BASE_PORT"
        PORT1="$((BASE_PORT + 1))"
        start_loopy_teacher 0 "$PORT0" "$WORK_DIR/logs/serve_gpu0.log"
        start_loopy_teacher 1 "$PORT1" "$WORK_DIR/logs/serve_gpu1.log"

        SHARD0="$WORK_DIR/cot/cot_shard_0.jsonl"
        SHARD1="$WORK_DIR/cot/cot_shard_1.jsonl"
        if [[ "$DRY_RUN" -eq 1 ]]; then
            run_cmd "$PYTHON_BIN" "$SCRIPT_DIR/01_generate_cot.py" \
                --base-url "http://127.0.0.1:$PORT0" --concurrency "$BATCH_SIZE" \
                --shard-id 0 --num-shards 2 --num-prompts "$NUM_PROMPTS" \
                --reasoning-effort "$REASONING_EFFORT" --output "$SHARD0" \
                --rejected-out "$WORK_DIR/cot/rejected_shard_0.jsonl"
            run_cmd "$PYTHON_BIN" "$SCRIPT_DIR/01_generate_cot.py" \
                --base-url "http://127.0.0.1:$PORT1" --concurrency "$BATCH_SIZE" \
                --shard-id 1 --num-shards 2 --num-prompts "$NUM_PROMPTS" \
                --reasoning-effort "$REASONING_EFFORT" --output "$SHARD1" \
                --rejected-out "$WORK_DIR/cot/rejected_shard_1.jsonl"
        else
            "$PYTHON_BIN" "$SCRIPT_DIR/01_generate_cot.py" \
                --base-url "http://127.0.0.1:$PORT0" --concurrency "$BATCH_SIZE" \
                --shard-id 0 --num-shards 2 --num-prompts "$NUM_PROMPTS" \
                --reasoning-effort "$REASONING_EFFORT" --output "$SHARD0" \
                --rejected-out "$WORK_DIR/cot/rejected_shard_0.jsonl" \
                >"$WORK_DIR/logs/cot_shard_0.log" 2>&1 &
            PID_G0=$!
            "$PYTHON_BIN" "$SCRIPT_DIR/01_generate_cot.py" \
                --base-url "http://127.0.0.1:$PORT1" --concurrency "$BATCH_SIZE" \
                --shard-id 1 --num-shards 2 --num-prompts "$NUM_PROMPTS" \
                --reasoning-effort "$REASONING_EFFORT" --output "$SHARD1" \
                --rejected-out "$WORK_DIR/cot/rejected_shard_1.jsonl" \
                >"$WORK_DIR/logs/cot_shard_1.log" 2>&1 &
            PID_G1=$!
            log "Generating shards 0 & 1 in parallel (PIDs $PID_G0, $PID_G1)..."
            wait "$PID_G0"
            wait "$PID_G1"
            cat "$SHARD0" "$SHARD1" > "$COT_MERGED"
            log "Merged CoT dataset: $COT_MERGED ($(wc -l < "$COT_MERGED") rows)"
        fi
        cleanup_servers
    else
        # two-box topology: this box runs shard $BOX_ID of 2
        PORT="$BASE_PORT"
        start_loopy_teacher 0 "$PORT" "$WORK_DIR/logs/serve_box${BOX_ID}.log"
        SHARD_OUT="$WORK_DIR/cot/cot_shard_${BOX_ID}.jsonl"
        run_cmd "$PYTHON_BIN" "$SCRIPT_DIR/01_generate_cot.py" \
            --base-url "http://127.0.0.1:$PORT" --concurrency "$BATCH_SIZE" \
            --shard-id "$BOX_ID" --num-shards 2 --num-prompts "$NUM_PROMPTS" \
            --reasoning-effort "$REASONING_EFFORT" --output "$SHARD_OUT" \
            --rejected-out "$WORK_DIR/cot/rejected_shard_${BOX_ID}.jsonl"
        cleanup_servers
        log "Box $BOX_ID shard complete: $SHARD_OUT"
        if [[ "$DRY_RUN" -eq 0 && "$TO_STEP" -gt 1 && ! -f "$COT_MERGED" ]]; then
            echo "NOTE: Merge cot_shard_0.jsonl and cot_shard_1.jsonl into $COT_MERGED before running step 2+." >&2
            exit 0
        fi
    fi
fi

# -----------------------------------------------------------------------------
# Step 2: Student Distillation Training (Qwen3-4B & Qwen3-1.7B)
# -----------------------------------------------------------------------------
CKPT_4B="$WORK_DIR/checkpoints/muse-distill-4b-bf16"
CKPT_1P7B="$WORK_DIR/checkpoints/muse-distill-1.7b-bf16"

if should_run 2; then
    log "=== Step 2: Student SFT Distillation ==="
    if [[ "$DRY_RUN" -eq 0 && ! -s "$COT_MERGED" ]]; then
        echo "ERROR: merged CoT dataset not found or empty at $COT_MERGED" >&2
        exit 1
    fi

    if [[ "$TOPOLOGY" == "single-2gpu" && "$TRAIN_MODE" == "parallel" ]] && want_model "4b" && want_model "1.7b"; then
        log "Launching parallel training: GPU 0 = Qwen3-4B (QLoRA r=64), GPU 1 = Qwen3-1.7B (full-BF16)"
        if [[ "$DRY_RUN" -eq 1 ]]; then
            run_cmd env CUDA_VISIBLE_DEVICES=0 "$PYTHON_BIN" "$SCRIPT_DIR/02_train_student.py" \
                --model-id Qwen/Qwen3-4B --mode qlora --lora-r 64 --lora-alpha 128 \
                --dataset "$COT_MERGED" --output-dir "$CKPT_4B" --seq-len 4096
            run_cmd env CUDA_VISIBLE_DEVICES=1 "$PYTHON_BIN" "$SCRIPT_DIR/02_train_student.py" \
                --model-id Qwen/Qwen3-1.7B --mode full-bf16 \
                --dataset "$COT_MERGED" --output-dir "$CKPT_1P7B" --seq-len 4096
        else
            CUDA_VISIBLE_DEVICES=0 "$PYTHON_BIN" "$SCRIPT_DIR/02_train_student.py" \
                --model-id Qwen/Qwen3-4B --mode qlora --lora-r 64 --lora-alpha 128 \
                --dataset "$COT_MERGED" --output-dir "$CKPT_4B" --seq-len 4096 \
                >"$WORK_DIR/logs/train_4b.log" 2>&1 &
            PID_T0=$!
            CUDA_VISIBLE_DEVICES=1 "$PYTHON_BIN" "$SCRIPT_DIR/02_train_student.py" \
                --model-id Qwen/Qwen3-1.7B --mode full-bf16 \
                --dataset "$COT_MERGED" --output-dir "$CKPT_1P7B" --seq-len 4096 \
                >"$WORK_DIR/logs/train_1.7b.log" 2>&1 &
            PID_T1=$!
            log "Training 4B (PID $PID_T0) & 1.7B (PID $PID_T1) in parallel..."
            wait "$PID_T0"
            wait "$PID_T1"
        fi
    else
        if want_model "4b"; then
            if [[ "$TOPOLOGY" == "single-2gpu" && "$TRAIN_MODE" == "fsdp2" ]]; then
                log "Training Qwen3-4B with 2-GPU FSDP2 full-BF16..."
                run_cmd "$VENV_DIR/bin/torchrun" --nproc_per_node=2 --master_port=29501 \
                    "$SCRIPT_DIR/02_train_student.py" \
                    --model-id Qwen/Qwen3-4B --mode fsdp2 \
                    --dataset "$COT_MERGED" --output-dir "$CKPT_4B" --seq-len 4096
            else
                log "Training Qwen3-4B with single-GPU QLoRA r=64 + BF16 merge..."
                run_cmd env CUDA_VISIBLE_DEVICES=0 "$PYTHON_BIN" "$SCRIPT_DIR/02_train_student.py" \
                    --model-id Qwen/Qwen3-4B --mode qlora --lora-r 64 --lora-alpha 128 \
                    --dataset "$COT_MERGED" --output-dir "$CKPT_4B" --seq-len 4096
            fi
        fi
        if want_model "1.7b"; then
            log "Training Qwen3-1.7B with full-BF16..."
            run_cmd env CUDA_VISIBLE_DEVICES=0 "$PYTHON_BIN" "$SCRIPT_DIR/02_train_student.py" \
                --model-id Qwen/Qwen3-1.7B --mode full-bf16 \
                --dataset "$COT_MERGED" --output-dir "$CKPT_1P7B" --seq-len 4096
        fi
    fi
fi

# -----------------------------------------------------------------------------
# Step 3: Weight Space Programming (WSP) Closed-Form Bake
# -----------------------------------------------------------------------------
WSP_4B="$WORK_DIR/wsp/muse-distill-4b-wsp-bf16"
WSP_1P7B="$WORK_DIR/wsp/muse-distill-1.7b-wsp-bf16"

if should_run 3; then
    log "=== Step 3: Closed-form Weight Space Programming (WSP) bake ==="
    if [[ "$TOPOLOGY" == "single-2gpu" ]] && want_model "4b" && want_model "1.7b" && [[ "$DRY_RUN" -eq 0 ]]; then
        CUDA_VISIBLE_DEVICES=0 "$PYTHON_BIN" "$SCRIPT_DIR/03_wsp_bake.py" \
            --model-dir "$CKPT_4B" --output-dir "$WSP_4B" --alpha "$WSP_ALPHA" \
            >"$WORK_DIR/logs/wsp_4b.log" 2>&1 &
        PID_W0=$!
        CUDA_VISIBLE_DEVICES=1 "$PYTHON_BIN" "$SCRIPT_DIR/03_wsp_bake.py" \
            --model-dir "$CKPT_1P7B" --output-dir "$WSP_1P7B" --alpha "$WSP_ALPHA" \
            >"$WORK_DIR/logs/wsp_1.7b.log" 2>&1 &
        PID_W1=$!
        wait "$PID_W0"
        wait "$PID_W1"
    else
        if want_model "4b"; then
            run_cmd env CUDA_VISIBLE_DEVICES=0 "$PYTHON_BIN" "$SCRIPT_DIR/03_wsp_bake.py" \
                --model-dir "$CKPT_4B" --output-dir "$WSP_4B" --alpha "$WSP_ALPHA"
        fi
        if want_model "1.7b"; then
            run_cmd env CUDA_VISIBLE_DEVICES=0 "$PYTHON_BIN" "$SCRIPT_DIR/03_wsp_bake.py" \
                --model-dir "$CKPT_1P7B" --output-dir "$WSP_1P7B" --alpha "$WSP_ALPHA"
        fi
    fi
fi

# -----------------------------------------------------------------------------
# Step 4: 2L DFlash-2 Speculative Drafter Training & GGUF Export
# -----------------------------------------------------------------------------
DFL_4B_F16="$WORK_DIR/dflash2/dflash-Muse-Distill-4B-2L-F16.gguf"
DFL_1P7B_F16="$WORK_DIR/dflash2/dflash-Muse-Distill-1.7B-2L-F16.gguf"

if should_run 4; then
    log "=== Step 4: 2L DFlash-2 drafter training & direct GGUF v3 export ==="
    if [[ "$TOPOLOGY" == "single-2gpu" ]] && want_model "4b" && want_model "1.7b" && [[ "$DRY_RUN" -eq 0 ]]; then
        CUDA_VISIBLE_DEVICES=0 "$PYTHON_BIN" "$SCRIPT_DIR/04_train_dflash2.py" \
            --target-model "$WSP_4B" --dataset "$COT_MERGED" \
            --output-gguf "$DFL_4B_F16" --work-dir "$WORK_DIR/dflash2/run_4b" \
            --n-layers 2 --block-size 16 --n-heads 16 --n-kv-heads 4 --head-dim 128 \
            --selector-rank 64 --steps "$DFLASH_STEPS" \
            >"$WORK_DIR/logs/dflash2_4b.log" 2>&1 &
        PID_D0=$!
        CUDA_VISIBLE_DEVICES=1 "$PYTHON_BIN" "$SCRIPT_DIR/04_train_dflash2.py" \
            --target-model "$WSP_1P7B" --dataset "$COT_MERGED" \
            --output-gguf "$DFL_1P7B_F16" --work-dir "$WORK_DIR/dflash2/run_1.7b" \
            --n-layers 2 --block-size 16 --n-heads 16 --n-kv-heads 4 --head-dim 128 \
            --selector-rank 64 --steps "$DFLASH_STEPS" \
            >"$WORK_DIR/logs/dflash2_1.7b.log" 2>&1 &
        PID_D1=$!
        wait "$PID_D0"
        wait "$PID_D1"
    else
        if want_model "4b"; then
            run_cmd env CUDA_VISIBLE_DEVICES=0 "$PYTHON_BIN" "$SCRIPT_DIR/04_train_dflash2.py" \
                --target-model "$WSP_4B" --dataset "$COT_MERGED" \
                --output-gguf "$DFL_4B_F16" --work-dir "$WORK_DIR/dflash2/run_4b" \
                --n-layers 2 --block-size 16 --n-heads 16 --n-kv-heads 4 --head-dim 128 \
                --selector-rank 64 --steps "$DFLASH_STEPS"
        fi
        if want_model "1.7b"; then
            run_cmd env CUDA_VISIBLE_DEVICES=0 "$PYTHON_BIN" "$SCRIPT_DIR/04_train_dflash2.py" \
                --target-model "$WSP_1P7B" --dataset "$COT_MERGED" \
                --output-gguf "$DFL_1P7B_F16" --work-dir "$WORK_DIR/dflash2/run_1.7b" \
                --n-layers 2 --block-size 16 --n-heads 16 --n-kv-heads 4 --head-dim 128 \
                --selector-rank 64 --steps "$DFLASH_STEPS"
        fi
    fi
fi

# -----------------------------------------------------------------------------
# Step 5: Ora/RCO Mixed-Precision Quantization + Q4qIlv4Pair Pack + End-to-End Eval
# -----------------------------------------------------------------------------
if should_run 5; then
    log "=== Step 5: Ora/RCO quantization, Q4qIlv4Pair pack & end-to-end eval ==="
    if want_model "4b"; then
        run_cmd env CUDA_VISIBLE_DEVICES=0 bash "$SCRIPT_DIR/05_quant_pack_eval.sh" \
            --model-dir "$WSP_4B" \
            --dflash-f16 "$DFL_4B_F16" \
            --name "Muse-Distill-4B" \
            --profile "$QUANT_4B_PROFILE" \
            --out-dir "$WORK_DIR/gguf/4b" \
            --eval-dir "$WORK_DIR/eval/4b" \
            --cot-jsonl "$COT_MERGED" \
            --venv-dir "$VENV_DIR" \
            --llama-dir "$LLAMA_DIR"
    fi
    if want_model "1.7b"; then
        local_gpu=0
        if [[ "$TOPOLOGY" == "single-2gpu" ]]; then
            local_gpu=1
        fi
        run_cmd env CUDA_VISIBLE_DEVICES="$local_gpu" bash "$SCRIPT_DIR/05_quant_pack_eval.sh" \
            --model-dir "$WSP_1P7B" \
            --dflash-f16 "$DFL_1P7B_F16" \
            --name "Muse-Distill-1.7B" \
            --profile "$QUANT_1P7B_PROFILE" \
            --out-dir "$WORK_DIR/gguf/1.7b" \
            --eval-dir "$WORK_DIR/eval/1.7b" \
            --cot-jsonl "$COT_MERGED" \
            --venv-dir "$VENV_DIR" \
            --llama-dir "$LLAMA_DIR"
    fi
fi

log "Pipeline finished cleanly (steps $FROM_STEP..$TO_STEP)."
