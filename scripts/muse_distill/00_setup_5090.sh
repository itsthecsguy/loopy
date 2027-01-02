#!/usr/bin/env bash
# Idempotent RTX 5090 (sm_120 Blackwell) setup for the Muse-Distill pipeline.
# - Creates/updates a uv Python venv with PyTorch CUDA 12.8 + HF training & GGUF deps
# - Builds release `loopy` CUDA CLI binary
# - Clones & builds `llama.cpp` (`llama-quantize`, `llama-imatrix`, `llama-perplexity`, `llama-cli`, `llama-bench`)
# - Downloads & SHA-256 verifies teacher GGUF + DFlash-2 drafter if not cached
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"

VENV_DIR="${MUSE_VENV_DIR:-$HOME/.venvs/muse_distill}"
LLAMA_DIR="${MUSE_LLAMA_DIR:-$HOME/llama.cpp-muse-distill}"
# Pinned llama.cpp commit with muse-glimmer + dflash2 + qwen3 support (override with MUSE_LLAMA_COMMIT=master if desired)
LLAMA_COMMIT="${MUSE_LLAMA_COMMIT:-e922afc6eaafefa3aafe1ef5a806643171b46841}"
CACHE_DIR="${LOOPY_MODEL_DIR:-$HOME/.cache/loopy/models}"
CUDA_ARCH="${MUSE_CUDA_ARCH:-120}"
PYTHON_VERSION="${MUSE_PYTHON_VERSION:-3.12}"

# Exact pinned teacher files (matching ios/LoopyGlimmerApp/ModelStore.swift)
TEACHER_FILE="Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf"
TEACHER_BYTES=8878685888
TEACHER_SHA256="4d89510f733a0d9ef08eda22157f7ac7df6e1fdd0c3c3186085c9bb68a6567f8"
TEACHER_URL="${MUSE_TEACHER_URL:-https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF/resolve/58f7004c2a7fec4c466aa8ea4522209f01e1b626/$TEACHER_FILE}"

DRAFTER_FILE="dflash-Muse-Glimmer-1.5-30B-Q2_K_S-MIX.gguf"
DRAFTER_BYTES=930578688
DRAFTER_SHA256="119463eefd2066e19f1869dd7f10d89cae71f3a0ae9598b1cfe6bebb3fc0109a"
DRAFTER_URL="${MUSE_DRAFTER_URL:-https://huggingface.co/prakharprasad/Muse-Glimmer-1.5-30B-DFlash2-Q2_K_S-MIX-GGUF/resolve/5b446eed53fd6feff4dbba4136fed7ef65015035/$DRAFTER_FILE}"

SKIP_VENV=0
SKIP_LOOPY=0
SKIP_LLAMA=0
SKIP_MODELS=0

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]
  --venv-dir <path>    Python venv path (default: $VENV_DIR)
  --llama-dir <path>   llama.cpp checkout path (default: $LLAMA_DIR)
  --cache-dir <path>   Model cache directory (default: $CACHE_DIR)
  --cuda-arch <arch>   CUDA SM arch for llama.cpp (default: $CUDA_ARCH)
  --skip-venv          Skip Python/uv venv setup
  --skip-loopy         Skip building loopy CLI
  --skip-llama         Skip building llama.cpp tools
  --skip-models        Skip downloading teacher GGUF + DFlash-2 drafter
  -h, --help           Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --venv-dir) VENV_DIR="$2"; shift 2 ;;
        --llama-dir) LLAMA_DIR="$2"; shift 2 ;;
        --cache-dir) CACHE_DIR="$2"; shift 2 ;;
        --cuda-arch) CUDA_ARCH="$2"; shift 2 ;;
        --skip-venv) SKIP_VENV=1; shift ;;
        --skip-loopy) SKIP_LOOPY=1; shift ;;
        --skip-llama) SKIP_LLAMA=1; shift ;;
        --skip-models) SKIP_MODELS=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "ERROR: unknown argument: $1" >&2; usage; exit 1 ;;
    esac
done

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"

log() { echo "[00_setup_5090] $*"; }

run_apt() {
    if ! command -v apt-get >/dev/null 2>&1; then
        return 0
    fi
    if [[ "$(id -u)" -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
        sudo apt-get update -qq && sudo apt-get install -y -qq "$@"
    else
        apt-get update -qq && apt-get install -y -qq "$@"
    fi
}

file_size() {
    stat -c%s "$1" 2>/dev/null || stat -f%z "$1"
}

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d' ' -f1
    else
        shasum -a 256 "$1" | cut -d' ' -f1
    fi
}

# 1. Hardware & system prerequisites
log "Checking GPU, CUDA toolchain, and disk space..."
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader || nvidia-smi
else
    log "WARNING: nvidia-smi not found (continuing, but RTX 5090 Linux is required for GPU stages)"
fi

MISSING_PKGS=()
for cmd_pkg in "cmake:cmake" "ninja:ninja-build" "git:git" "curl:curl" "g++:build-essential" "pkg-config:pkg-config"; do
    cmd="${cmd_pkg%%:*}"
    pkg="${cmd_pkg##*:}"
    if ! command -v "$cmd" >/dev/null 2>&1; then
        MISSING_PKGS+=("$pkg")
    fi
done
if [[ "${#MISSING_PKGS[@]}" -gt 0 ]]; then
    log "Installing system packages: ${MISSING_PKGS[*]} libssl-dev libcurl4-openssl-dev"
    run_apt "${MISSING_PKGS[@]}" libssl-dev libcurl4-openssl-dev
fi

# 2. Rust toolchain
if ! command -v cargo >/dev/null 2>&1; then
    log "Installing rustup (stable)..."
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
    export PATH="$HOME/.cargo/bin:$PATH"
fi
log "Rust: $(rustc --version) / $(cargo --version)"

# 3. uv + Python venv with PyTorch CUDA 12.8 (Blackwell sm_120)
if [[ "$SKIP_VENV" -eq 0 ]]; then
    if ! command -v uv >/dev/null 2>&1; then
        log "Installing uv..."
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="$HOME/.local/bin:$PATH"
    fi
    if [[ ! -x "$VENV_DIR/bin/python" ]]; then
        log "Creating uv venv at $VENV_DIR (Python $PYTHON_VERSION)..."
        mkdir -p "$(dirname "$VENV_DIR")"
        uv venv --python "$PYTHON_VERSION" "$VENV_DIR"
    else
        log "Using existing venv at $VENV_DIR"
    fi

    log "Installing PyTorch CUDA 12.8 (Blackwell sm_120)..."
    uv pip install --python "$VENV_DIR/bin/python" --upgrade \
        --index-url https://download.pytorch.org/whl/cu128 \
        torch torchvision

    log "Installing distillation, training, WSP, and GGUF packages..."
    uv pip install --python "$VENV_DIR/bin/python" --upgrade \
        "transformers>=4.51.0" \
        "datasets>=3.0.0" \
        "accelerate>=1.4.0" \
        "peft>=0.14.0" \
        "bitsandbytes>=0.45.0" \
        "safetensors>=0.4.5" \
        "gguf>=0.14.0" \
        "httpx>=0.27.0" \
        "huggingface_hub>=0.28.0" \
        "sentencepiece>=0.2.0" \
        "protobuf>=4.25.0" \
        "scipy>=1.13.0" \
        "numpy>=1.26.0" \
        "tqdm>=4.66.0"

    "$VENV_DIR/bin/python" - <<'PY'
import torch
print(f"[00_setup_5090] PyTorch {torch.__version__} | CUDA compiled: {torch.version.cuda} | available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {p.name} | VRAM {p.total_memory / (1024**3):.1f} GiB | sm_{p.major}{p.minor}")
PY
fi

# 4. Build loopy CUDA CLI binary
if [[ "$SKIP_LOOPY" -eq 0 ]]; then
    log "Building loopy release CLI binary in $REPO_ROOT..."
    (
        cd "$REPO_ROOT"
        cargo build --release -p loopy-cli
    )
    log "Built: $REPO_ROOT/target/release/loopy"
fi

# 5. Build llama.cpp (llama-quantize, llama-imatrix, llama-perplexity, llama-cli, llama-bench)
if [[ "$SKIP_LLAMA" -eq 0 ]]; then
    if [[ ! -d "$LLAMA_DIR/.git" ]]; then
        log "Initializing llama.cpp at $LLAMA_DIR..."
        git init -q "$LLAMA_DIR"
        git -C "$LLAMA_DIR" remote add origin https://github.com/ggml-org/llama.cpp.git
    fi
    CUR_HEAD="$(git -C "$LLAMA_DIR" rev-parse HEAD 2>/dev/null || true)"
    if [[ "$CUR_HEAD" != "$LLAMA_COMMIT" ]]; then
        log "Checking out llama.cpp commit $LLAMA_COMMIT..."
        git -C "$LLAMA_DIR" fetch --depth 1 origin "$LLAMA_COMMIT"
        git -C "$LLAMA_DIR" reset --hard FETCH_HEAD
        rm -rf "$LLAMA_DIR/build"
    fi
    NEED_BUILD=0
    for bin in llama-quantize llama-imatrix llama-perplexity llama-cli llama-bench; do
        if [[ ! -x "$LLAMA_DIR/build/bin/$bin" ]]; then
            NEED_BUILD=1
            break
        fi
    done
    if [[ "$NEED_BUILD" -eq 1 ]]; then
        log "Building llama.cpp CUDA (sm_$CUDA_ARCH) tools..."
        cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -G Ninja \
            -DCMAKE_BUILD_TYPE=Release \
            -DGGML_CUDA=ON \
            -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH"
        cmake --build "$LLAMA_DIR/build" \
            --target llama-quantize llama-imatrix llama-perplexity llama-cli llama-bench \
            -j"$(nproc 2>/dev/null || sysctl -n hw.ncpu)"
    else
        log "llama.cpp tools already built at $LLAMA_DIR/build/bin"
    fi
fi

# 6. Download & verify teacher GGUF + DFlash-2 drafter if not cached
fetch_gguf() {
    local file="$1" bytes="$2" sha="$3" url="$4" arch="$5"
    local path="$CACHE_DIR/$file"
    local stamp="$path.sha256-ok"
    mkdir -p "$CACHE_DIR"

    local have=0
    if [[ -f "$path" ]]; then
        have="$(file_size "$path")"
    fi
    if [[ "$have" -gt "$bytes" ]]; then
        log "Existing $path ($have B > expected $bytes B); removing before re-download."
        rm -f "$path" "$stamp"
        have=0
    fi
    if [[ "$have" -ne "$bytes" ]]; then
        rm -f "$stamp"
        log "Downloading $file ($((bytes / 1048576)) MiB)..."
        curl -fL -C - --retry 5 --retry-delay 3 --progress-bar -o "$path" "$url"
    fi
    have="$(file_size "$path")"
    if [[ "$have" -ne "$bytes" ]]; then
        echo "ERROR: size mismatch for $path: got $have, expected $bytes" >&2
        return 1
    fi
    python3 - "$path" "$arch" <<'PY'
import struct, sys
path, arch = sys.argv[1], sys.argv[2].encode()
with open(path, "rb") as f:
    magic = f.read(4)
    ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
    assert magic == b"GGUF", f"bad GGUF magic: {magic!r}"
    header = f.read(65536)
    assert arch in header, f"GGUF header missing expected architecture {arch.decode()}"
print(f"[00_setup_5090] GGUF OK: {path} (v{ver}, {n_tensors} tensors, {n_kv} KVs)")
PY
    if [[ ! -f "$stamp" ]]; then
        log "Verifying SHA-256 of $file..."
        local actual
        actual="$(sha256_of "$path")"
        if [[ "$actual" != "$sha" ]]; then
            echo "ERROR: SHA-256 mismatch for $path: got $actual, expected $sha" >&2
            return 1
        fi
        printf '%s\n' "$actual" > "$stamp"
    fi
    log "Cached & verified: $path"
}

if [[ "$SKIP_MODELS" -eq 0 ]]; then
    fetch_gguf "$TEACHER_FILE" "$TEACHER_BYTES" "$TEACHER_SHA256" "$TEACHER_URL" "muse-glimmer"
    fetch_gguf "$DRAFTER_FILE" "$DRAFTER_BYTES" "$DRAFTER_SHA256" "$DRAFTER_URL" "dflash"
fi

log "Setup complete."
log "  VENV:   $VENV_DIR"
log "  LOOPY:  $REPO_ROOT/target/release/loopy"
log "  LLAMA:  $LLAMA_DIR/build/bin"
log "  MODELS: $CACHE_DIR"
