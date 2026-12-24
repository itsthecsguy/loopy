# Loopy iOS: Muse Glimmer 1.5 30B (experimental)

> **Status: experimental.** Build 1 loaded and ran on an iPhone 17 Pro, but kept only part of the model in
> memory. No speed or thermal numbers have been measured with all layers in memory yet.

The target is a 12 GB iPhone Pro. iOS closes an app for its dirty memory. The weights are clean pages of a
mapped file, which do not count: with all layers loaded, the footprint on a Mac was 0.4 GiB. What limits the
weights is how much the GPU may keep in memory, about 8 GiB on a 12 GB iPhone.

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

- Loads the model by itself once it is on the phone and shows a chat. The conversation is kept on the phone.
- Uses Muse Glimmer's chat format with low reasoning strength (`reasoning_strength` in
  `LoopyGlimmerConfig`). The thinking is folded away above each answer. A reply is capped at 2048 tokens,
  thinking included.
- Reuses the context of earlier turns. When a chat outgrows the 4K context, its oldest turns are left out.
- Keeps all 52 layers in memory. If that fails or iOS closes the app, it tries 44, 36 and then 28.
- Stops replying when it goes to the background, where iOS does not allow GPU work.
- Runs without the DFlash-2 drafter. On the Mac it raised memory use to 8.78 GiB, over what the GPU may keep in memory.
- **Copy test report** in the menu copies the memory limit iOS gave the app, the lowest free memory, speed
  and heat, and whether iOS closed the app while it was loading or replying.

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
