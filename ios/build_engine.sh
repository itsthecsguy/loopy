#!/bin/bash
# Called by Xcode before linking: builds libloopy_ffi.a and AOT-compiled *.metallib shaders for iOS.
# `env -i` keeps Xcode's iPhone SDK settings away from cargo build scripts, which run on the Mac.
set -euo pipefail
cd "$(dirname "$0")/.."

sdk="${PLATFORM_NAME:-iphoneos}"
target=aarch64-apple-ios
min_ver_flag="-mios-version-min=18.0"
if [ "$sdk" = iphonesimulator ]; then
    target=aarch64-apple-ios-sim
    min_ver_flag="-mios-simulator-version-min=18.0"
fi

env -i HOME="$HOME" PATH="$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin" \
    ${DEVELOPER_DIR:+DEVELOPER_DIR="$DEVELOPER_DIR"} IPHONEOS_DEPLOYMENT_TARGET=18.0 \
    cargo build --locked -p loopy-ffi --release --target "$target"

# Bundle precompiled Metal libraries into the app so the iPhone never runs the 374 KB shader
# compiler (~1 GB peak RSS, ~19s) on-device at model load time.
if [ -n "${TARGET_BUILD_DIR:-}" ] && [ -n "${UNLOCALIZED_RESOURCES_FOLDER_PATH:-}" ]; then
    if ! xcrun -sdk "$sdk" metal --version >/dev/null 2>&1; then
        echo "error: Apple Metal Toolchain is required to compile iOS .metallib files. Run: xcodebuild -downloadComponent MetalToolchain" >&2
        exit 1
    fi
    res_dir="${TARGET_BUILD_DIR}/${UNLOCALIZED_RESOURCES_FOLDER_PATH}"
    shaders_dir="crates/loopy-metal/shaders"
    work_dir="${TARGET_TEMP_DIR:-target/ios-metallibs}/${sdk}"
    mkdir -p "$res_dir" "$work_dir"

    compile_suite() {
        local stem="$1"
        local math_flag="$2"
        shift 2
        local out_lib="${res_dir}/${stem}.metallib"
        local tmp_metal="${work_dir}/${stem}.combined.metal"
        local tmp_air="${work_dir}/${stem}.air"
        : > "$tmp_metal"
        for f in "$@"; do
            cat "${shaders_dir}/${f}" >> "$tmp_metal"
            printf '\n' >> "$tmp_metal"
        done
        xcrun -sdk "$sdk" metal -std=metal3.2 "$min_ver_flag" "$math_flag" -O2 \
            -c "$tmp_metal" -o "$tmp_air"
        xcrun -sdk "$sdk" metallib "$tmp_air" -o "$out_lib"
        rm -f "$tmp_metal" "$tmp_air"
        if [ ! -s "$out_lib" ]; then
            echo "error: failed to produce ${out_lib}" >&2
            exit 1
        fi
    }

    compile_suite qwen4_quant     -fno-fast-math common.metal qwen4_quant.metal
    compile_suite inkling2_quant  -fno-fast-math common.metal inkling2_quant.metal
    compile_suite exl3_trellis    -fno-fast-math common.metal exl3_trellis.metal
    compile_suite glimmer_ops     -ffast-math    common.metal glimmer_ops.metal
    compile_suite glimmer_dflash2 -ffast-math    common.metal glimmer_dflash2.metal
    compile_suite quant           -ffast-math    common.metal quant.metal
    compile_suite prefill         -ffast-math    common.metal quant.metal prefill.metal
    if [ "$sdk" = iphoneos ]; then
        ios/build_nax_metallibs.sh "$res_dir"
    fi
fi
