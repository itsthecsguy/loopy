# Loopy iOS: Muse Glimmer 1.5 30B (experimental)

> **Status: experimental.** Build 3 targets a 12 GB iPhone Pro with halved on-device storage (~9.2 GB for
> the target model, +0.9 GB for the optional DFlash-2 drafter), fast cached disk-head refinement,
> speculative decoding (DFlash-2 + SAM copy-lookup), and non-blocking 120 FPS UI updates.

The target is a 12 GB iPhone Pro. iOS closes an app for its dirty memory. The weights are clean pages of a
mapped file, which do not count: with all layers loaded, dirty memory stays low while the GPU working set
holds the active weights (~7.82 GiB target-only, ~8.66 GiB with DFlash-2 on an Apple Silicon Mac).

## How it fits and runs fast

- **Halved storage (~9.2 GB vs ~18 GB).** After downloading and verifying `Ora-2.5bpw` (8.9 GB), the app
  builds a lean `.lpack` (layer weights only, ~8.0 GB), a prebuilt 1-bit coarse head (`.head1b`, 0.16 GB),
  and a slim `.slim.gguf` (tokenizer + embeddings + `output.weight` only, ~0.96 GB), then deletes the
  original 8.9 GB GGUF. Upgrading from Build 2 migrates automatically without re-downloading.
- **Fast cached disk-backed LM head (0 extra GPU RAM, exact parity).** Keeps a 1-bit coarse LM head in GPU
  memory, shortlists the global top-64 candidates, caches decoded rows in a small 10 MiB host LRU, and
  evaluates exact `IQ3_XXS` dot products in parallel on CPU directly from shared activations — eliminating
  the per-token 1,024 random `pread`s and second Metal command-buffer sync from Build 2.
- **Speculative decoding (zero quality loss).** Automatically downloads the compact 0.9 GB DFlash-2
  drafter (`Q2_K_S-MIX`) in the background and verifies draft blocks against the exact target model. If
  iOS closes the app under memory pressure or the drafter is disabled, the app falls back to all 52 target
  layers (~7.82 GiB) with target-only SAM copy-lookup self-speculation (0 extra RAM) before ever streaming
  layers from storage.
- **Memory diet.** SWA layers (39/52 target layers + all 5 DFlash-2 layers) use ring-buffer KV caches
  capped to `sliding_window`, with hybrid FP16 global / INT8 SWA KV and `max_tok = 64` scratch buffers.
- **Smooth UI.** On iOS, resident layer passes flush command buffers every 9 layers so CoreAnimation can
  composite frames between chunks; streamed tokens coalesce at ~30 Hz and render plain `Text` while
  streaming, switching to full `MarkdownView` once complete.

## Build

Requires macOS, full Xcode 16 or later and Rust with the iPhone target (`rustup target add aarch64-apple-ios`).

1. Create `ios/Local.xcconfig` (ignored by git) with your team and bundle ID:
   ```
   DEVELOPMENT_TEAM = ABCDE12345
   PRODUCT_BUNDLE_IDENTIFIER = com.yourname.loopy
   ```
2. Open `ios/LoopyGlimmer.xcodeproj`, choose your iPhone and press Run. Xcode builds the Rust engine first.

`ios/build_engine.sh` compiles `libloopy_ffi.a` and bundles the four precompiled Metal 3.2
`.metallib` libraries into the app (requires Apple's Metal Toolchain:
`xcodebuild -downloadComponent MetalToolchain`), so the iPhone skips on-device shader compilation.
`ios/build_ios.sh` is only needed to package `LoopyEngine.xcframework` for another app.

## Getting the model onto the phone

Tap **Download model**. The app:

1. downloads `Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf` (8.9 GB, Wi-Fi only) from
   [oracomputing on Hugging Face](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF),
   also while it is in the background,
2. checks it against a fixed SHA-256,
3. builds the lean `.lpack` + `.head1b` + `.slim.gguf` and deletes the 8.9 GB full GGUF (~9.2 GB kept),
4. downloads and slims the 0.9 GB DFlash-2 drafter in the background (~10.1 GB total).

First-time setup needs about 18.5 GB free transiently while converting, dropping to ~9.2–10.1 GB afterward.

## What the sample app does

- Loads the model by itself once it is on the phone and shows a chat. The conversation is kept on the phone.
- Uses Muse Glimmer's chat format with low reasoning strength (`reasoning_strength` in
  `LoopyGlimmerConfig`). The thinking is folded away above each answer. A reply is capped at 2048 tokens,
  thinking included.
- Reuses the context of earlier turns. When a chat outgrows the 4K context, its oldest turns are left out.
- Memory ladder: tries all 52 layers + DFlash-2, then 52 layers target-only (with SAM lookup), then 44, 36,
  and 28 resident layers. DFlash-2 can also be toggled from the **⋯** menu.
- Stops replying when it goes to the background, where iOS does not allow GPU work.
- **Copy test report** in the menu copies the memory limit iOS gave the app, the lowest free memory, speed,
  whether DFlash-2 is active, heat, and whether iOS closed the app while it was loading or replying.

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
