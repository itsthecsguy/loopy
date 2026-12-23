# Loopy iOS: Muse Glimmer 1.5 30B (experimental)

> **Status: experimental and untested on a physical iPhone.** The Rust engine cross-compiles for
> `aarch64-apple-ios`, and the memory-saving options below run on Apple Silicon Macs. No speed,
> memory or thermal numbers have been measured on an iPhone yet.

The target is a 12 GB iPhone Pro. The working assumption is that iOS lets one app use about 8.2 GiB
with the increased-memory entitlement. That limit still has to be confirmed on a device.

## How it fits

- **All layers in memory.** For quants small enough to fit. On an Apple M6 Mac, `Ora-2.5bpw` used
  7.89 GiB of GPU memory with all 52 layers resident (no drafter, 4K context, packed weights).
  Embeddings are read from disk. The LM head keeps a 1-bit coarse copy in memory and reads the exact
  rows it needs from disk. The KV cache is FP16 for the 13 global layers and INT8 for the 39
  sliding-window layers.
- **Some layers streamed.** For larger quants. As many layers as fit stay in memory and the rest are
  read from storage with `MTLIOCommandQueue`. This is much slower than keeping every layer resident.

## Build

Requires macOS, full Xcode 16 or later and Rust with the iPhone target (`rustup target add aarch64-apple-ios`).

1. Create `ios/Local.xcconfig` (ignored by git) with your team and bundle ID:
   ```
   DEVELOPMENT_TEAM = ABCDE12345
   PRODUCT_BUNDLE_IDENTIFIER = com.yourname.loopy
   ```
2. Open `ios/LoopyGlimmer.xcodeproj`, choose your iPhone and press Run. Xcode builds the Rust engine first.

`ios/build_ios.sh` is only needed to use the engine in another app: it makes `LoopyEngine.xcframework` and
precompiled Metal libraries. The sample app compiles its shaders on the phone.

## Getting the model onto the phone

Tap **Download model**. The app:

1. downloads `Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf` (8.9 GB, Wi-Fi only) from
   [oracomputing on Hugging Face](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF),
   also while it is in the background,
2. checks it against a fixed SHA-256,
3. builds the packed copy (`.lpack`, 9.1 GB) that the faster kernels need.

It wants about 19 GB of free storage. The GGUF can also be copied into the app's Documents folder from
Finder; the app then skips the download.

## What the sample app does

- Sends each prompt as a new conversation in Muse Glimmer's chat format, with low reasoning strength.
  Set `reasoning_strength` or `raw_prompt` in `LoopyGlimmerConfig` to change that.
- Shows the model's thinking in small grey text above the answer. A reply is capped at 1024 tokens,
  thinking included.
- Runs without the DFlash-2 drafter. On the Mac it raised memory use to 8.78 GiB, over the assumed limit.
- **Copy test report** in the menu copies the memory limit iOS gave the app, the lowest free memory, speed
  and heat. If the app was closed while loading or generating, it says so on the next launch.

`LoopyBridge.swift` and the C API have been run on a Mac against `Ora-2.5bpw` with packed weights. They
have not been run on an iPhone.

## Try the memory settings on a Mac

This uses the same memory options on an Apple Silicon Mac. It does not reproduce iPhone speed, heat or
the iOS memory limit.

```bash
LOOPY_GLIMMER_HEAD_DISK_REFINE=1 \
LOOPY_GLIMMER_KV_Q8=1 \
LOOPY_GLIMMER_PREAD=1 \
LOOPY_MEM_BUDGET_MB=8200 \
cargo run --release -p loopy-cli -- ...
```
