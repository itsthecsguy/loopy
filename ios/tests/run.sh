#!/bin/bash
# Tests RangeDownload.swift on a Mac against a local server that misbehaves. Needs Xcode, no simulator or phone.
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
server=
trap '[ -z "$server" ] || { kill "$server"; wait "$server" 2>/dev/null || true; }; rm -rf "$tmp"' EXIT

sdk=$(xcrun --sdk macosx --show-sdk-path)
xcrun --sdk macosx swiftc -swift-version 5 -target "$(uname -m)-apple-ios18.0-macabi" \
  -Fsystem "$sdk/System/iOSSupport/System/Library/Frameworks" -I "$sdk/System/iOSSupport/usr/lib/swift" \
  -parse-as-library "${RANGE_DOWNLOAD:-../LoopyGlimmerApp/RangeDownload.swift}" RangeDownloadTests.swift -o "$tmp/tests"

python3 server.py > "$tmp/port" &
server=$!
for _ in $(seq 100); do [ -s "$tmp/port" ] && break; sleep 0.1; done
export PORT=$(cat "$tmp/port") ROOT="$tmp/data"

# This run ends itself in the middle of a download, as if iOS had killed the app.
"$tmp/tests" kill && exit 1 || [ $? = 9 ]
"$tmp/tests" "$@"
