# Loopy iOS: Muse Glimmer 1.5 30B (experimental)

> **Status: experimental.** Build 6 targets a 12 GB iPhone Pro with halved storage (~9.24 GB for the
> target model, +0.93 GB for the optional DFlash-2 drafter), shared target/drafter scratch, lazy KV
> growth, fixed Metal residency sets, cached disk-head/selector/embedding rows, speculative decoding
> (DFlash-2 + SAM copy-lookup), per-step on-device speed/speculation diagnostics, and non-blocking 120 FPS UI updates.

The target is a 12 GB iPhone Pro. iOS closes an app for its dirty memory. The weights are clean pages of a
mapped file, which do not count: with all layers loaded, dirty memory stays low while the GPU working set
holds the active weights (~7.74 GiB target-only / ~8.53 GiB with DFlash-2 at startup, growing lazily up to
~7.82 GiB / ~8.63 GiB at full 4K context on an Apple Silicon Mac).

## How it fits and runs fast

- **Halved storage (~9.24 GB target + ~0.93 GB drafter vs ~18+ GB raw).** After downloading and verifying
  `Ora-2.5bpw` (8.9 GB), the app builds a 16-byte-aligned lean `.lpack` (layers only, ~8.1 GB), a prebuilt
  1-bit coarse head (`.head1b`, 0.17 GB), and a slim `.slim.gguf` (tokenizer + embeddings + `output.weight`,
  ~0.97 GB), then deletes the original 8.9 GB GGUF. The drafter `.slim.gguf` strips unused tokenizer tables
  and duplicated tensors while keeping exact `Q8_0` selector tables. Upgrading from Build 4 reuses the
  existing `.lpack` directly without re-downloading or copying 8 GB.
- **Fast cached disk-backed LM head, selectors & embeddings (0 extra GPU RAM, exact parity).** Keeps a
  1-bit coarse LM head in GPU memory, shortlists the global top candidates, caches hot rows in clock-LRU
  host caches (`output.weight`, `selector_predecessor`/`selector_successor`, and `token_embd`), and
  evaluates exact `IQ3_XXS` dot products directly on CPU from shared activations.
- **Speculative decoding (zero quality loss).** Automatically downloads the compact 0.9 GB DFlash-2
  drafter (`Q2_K_S-MIX`) in the background and verifies draft blocks against the exact target model. If
  iOS closes the app under memory pressure or the drafter is disabled, the app falls back to all 52 target
  layers (~7.74 GiB) with target-only SAM copy-lookup self-speculation (0 extra RAM) before ever streaming
  layers from storage.
- **Memory diet.** Target and drafter share working scratch buffers (~26 MiB saved), SWA layers (39/52
  target + all 5 DFlash-2 layers) use ring-buffer KV caches capped to `sliding_window` with hybrid FP16
  global / INT8 SWA KV (and INT8 DFlash-2 context KV, saving ~20 MiB at 4K), and single-stream KV caches
  grow lazily from 512 tokens on demand (-108 MiB at startup).
- **Smooth UI.** On iOS, resident layer passes flush command buffers periodically so CoreAnimation can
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
With Xcode 26.2 or later it also adds two libraries for the GPU neural accelerators of the A19 and
later. An older Xcode skips them with a warning, and the app then uses the other kernels.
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
- **Copy test report** in the menu copies the memory limit iOS gave the app, the lowest free memory,
  layer residency (`52/52 RAM · DFlash-2` or `44/52 (8 streamed)`), decode/prefill speed with per-step
  speculation ratio and draft/target latency (`ms`), heat, and whether iOS closed the app while it was
  loading or replying. Each reply footer also shows `tok/s` (plus `· X.X tok/step` when speculation is active).

## GPU neural accelerators

On an A19 or later with iOS 26, prompts are read on the neural accelerators inside the GPU cores.
While the weights load, the engine multiplies a small matrix of each weight type on them and compares
the result with the CPU. A type that fails, an older phone or an older iOS uses the usual kernels.
The kernel line of the test report shows both times (`m4` / `mmh` against `na`), or `na off` and the
reason. iOS 26.0 and 26.1 have one of the two kernels, for windows of 17 tokens and more.

Set `LOOPY_GLIMMER_NAX_ATTN=1` in the scheme to try accelerated attention as well. It is off by
default because half-precision rounding can change greedy replies. After a weight kernel passes,
the engine compares a wrapped sliding window and a short draft tree with the usual attention
kernels for both INT8 and half-precision caches. The kernel line adds `attn` or `attn off` and a
reason. A missing or failed `glimmer_nax.metallib` leaves the weight kernels available. Batch
steps, windows above 64 tokens and cache capacities that are not multiples of 64 use the usual
attention kernels.

Weight and attention checks run one at a time and have separate retry limits. If the app
closes during the attention check, the next launch skips that check and can still accelerate
the weights. An interrupted weight check skips both on the next launch, since attention
requires working weight kernels. Each interrupted check gets one retry after the skipped
launch. Another interruption disables that check until the app build or OS version changes.
The kernel line shows the reason. If the app cannot write a check’s marker in Application
Support, it skips that check. A normal return clears only that marker, including on failure.

`LOOPY_GLIMMER_NAX=0` disables all accelerator kernels. `LOOPY_GLIMMER_NAX=tile` keeps only the
iOS 26.0 weight kernel. Both override the attention experiment. `LOOPY_GLIMMER_FLASH_ATTN=0`
also disables accelerated attention. These settings also work with `loopy` on an M5 or later
with macOS 26.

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
