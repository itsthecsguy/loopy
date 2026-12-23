#!/bin/bash
# Called by Xcode before linking: builds libloopy_ffi.a for iPhone.
# `env -i` keeps Xcode's iPhone SDK settings away from the build scripts, which run on the Mac.
set -euo pipefail
cd "$(dirname "$0")/.."
target=aarch64-apple-ios
[ "${PLATFORM_NAME:-iphoneos}" = iphonesimulator ] && target=aarch64-apple-ios-sim
exec env -i HOME="$HOME" PATH="$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin" \
    ${DEVELOPER_DIR:+DEVELOPER_DIR="$DEVELOPER_DIR"} IPHONEOS_DEPLOYMENT_TARGET=18.0 \
    cargo build --locked -p loopy-ffi --release --target "$target"
