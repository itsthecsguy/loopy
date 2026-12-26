#!/bin/bash
# usage: build_nax_metallibs.sh <output folder>
# Compiles the matmuls and the attention for the GPU neural accelerators (A19 and later). They need
# the iOS 26 SDK with Metal Performance Primitives, and the engine runs without them, so a failure
# here only prints a warning.
set -uo pipefail
out_dir="$1"
shaders_dir="$(cd "$(dirname "$0")/.." && pwd)/crates/loopy-metal/shaders"
work_dir="$(mktemp -d)"
trap 'rm -rf "$work_dir"' EXIT

compile() {
    local stem="$1" min_ios="$2" source="$3"
    shift 3
    rm -f "${out_dir}/${stem}.metallib"
    if ! xcrun -sdk iphoneos metal -std=metal4.0 "-mios-version-min=${min_ios}" -ffast-math -O2 \
            "$@" -c "$source" -o "${work_dir}/${stem}.air" 2>"${work_dir}/log" ||
        ! xcrun -sdk iphoneos metallib "${work_dir}/${stem}.air" -o "${out_dir}/${stem}.metallib" 2>>"${work_dir}/log"; then
        rm -f "${out_dir}/${stem}.metallib"
        echo "warning: ${stem}.metallib was not built, this app will not use the neural accelerators for it: $(grep -m1 'error' "${work_dir}/log")" >&2
    fi
}

for f in common.metal qwen4_quant.metal q4q_nax.metal; do
    cat "${shaders_dir}/${f}"
    echo
done > "${work_dir}/q4q_nax.metal"
compile q4q_nax_tile 26.0 "${work_dir}/q4q_nax.metal" -DLOOPY_DECODE_ONLY=1
compile q4q_nax_reg 26.2 "${work_dir}/q4q_nax.metal" -DLOOPY_DECODE_ONLY=1 -DLOOPY_NAX_REG=1
compile glimmer_nax 26.0 "${shaders_dir}/glimmer_nax.metal"
exit 0
