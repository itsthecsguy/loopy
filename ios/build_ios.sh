#!/usr/bin/env bash
set -euo pipefail

# Builds LoopyEngine.xcframework (aarch64-apple-ios) and AOT-compiled *.metallib
# shader libraries for Muse Glimmer 1.5 on iPhone 17 Pro / 18 Pro (iOS 18+, Metal 3.2).

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${ROOT}/ios/build"
METALLIB_DIR="${OUT_DIR}/metallibs"
SHADERS_DIR="${ROOT}/crates/loopy-metal/shaders"

mkdir -p "${OUT_DIR}" "${METALLIB_DIR}"

echo "==> [1/3] Building libloopy_ffi.a for aarch64-apple-ios (release)"
rustup target add aarch64-apple-ios >/dev/null 2>&1 || true
cargo build --manifest-path "${ROOT}/Cargo.toml" \
    -p loopy-ffi --release --target aarch64-apple-ios

LIB_IOS="${ROOT}/target/aarch64-apple-ios/release/libloopy_ffi.a"
HDR_DIR="${ROOT}/crates/loopy-ffi/include"

if xcrun -sdk iphoneos metal --version >/dev/null 2>&1; then
    echo "==> [2/3] AOT-compiling Metal 3.2 shaders for iphoneos -> ${METALLIB_DIR}"
    compile_suite() {
        local stem="$1"
        local math_flag="$2"
        shift 2
        local tmp_metal="${OUT_DIR}/${stem}.combined.metal"
        local tmp_air="${OUT_DIR}/${stem}.air"
        : > "${tmp_metal}"
        for f in "$@"; do
            cat "${SHADERS_DIR}/${f}" >> "${tmp_metal}"
            printf '\n' >> "${tmp_metal}"
        done
        xcrun -sdk iphoneos metal -std=metal3.2 -mios-version-min=18.0 "${math_flag}" -O2 \
            -c "${tmp_metal}" -o "${tmp_air}"
        xcrun -sdk iphoneos metallib "${tmp_air}" -o "${METALLIB_DIR}/${stem}.metallib"
        rm -f "${tmp_metal}" "${tmp_air}"
    }

    compile_suite qwen4_quant     -fno-fast-math common.metal qwen4_quant.metal
    compile_suite inkling2_quant  -fno-fast-math common.metal inkling2_quant.metal
    compile_suite exl3_trellis    -fno-fast-math common.metal exl3_trellis.metal
    compile_suite glimmer_ops     -ffast-math    common.metal glimmer_ops.metal
    compile_suite glimmer_dflash2 -ffast-math    common.metal glimmer_dflash2.metal
    compile_suite quant           -ffast-math    common.metal quant.metal
    compile_suite prefill         -ffast-math    common.metal quant.metal prefill.metal
    "${ROOT}/ios/build_nax_metallibs.sh" "${METALLIB_DIR}"
else
    echo "==> [2/3] Full Xcode iphoneos SDK not found; skipping AOT .metallib build (runtime shader compile fallback remains active)."
fi

if command -v xcodebuild >/dev/null 2>&1 && xcodebuild -version >/dev/null 2>&1; then
    echo "==> [3/3] Creating ${OUT_DIR}/LoopyEngine.xcframework"
    rm -rf "${OUT_DIR}/LoopyEngine.xcframework"
    xcodebuild -create-xcframework \
        -library "${LIB_IOS}" -headers "${HDR_DIR}" \
        -output "${OUT_DIR}/LoopyEngine.xcframework"
    echo "Done! Add ${OUT_DIR}/LoopyEngine.xcframework and ${METALLIB_DIR}/*.metallib to your Xcode iOS target."
else
    echo "==> [3/3] xcodebuild unavailable; static library ready at ${LIB_IOS} with headers at ${HDR_DIR}."
fi
