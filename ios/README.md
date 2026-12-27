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
- Reuses the context of earlier turns, and the system prompt after **New chat**. When a chat outgrows the 4K
  context, its oldest turns are left out. If one message is so long that hardly anything would remain, the middle
  of that message is left out instead.
- Memory ladder: DFlash-2 with 44 layers in RAM or all 52 (see below), then 52 layers target-only (with SAM
  lookup), then 44, 36, and 28 resident layers. DFlash-2 can also be toggled from the **⋯** menu.
- All 52 layers and DFlash-2 are a little above the 8 GiB GPU limit of a 12 GB iPhone. The first load
  therefore times a few passes with 44 and with 52 layers, keeps the faster setup and remembers it. The app
  says so while it does. If the GPU runs out of memory, iOS closes the app with 52 layers, or three replies in
  a row are clearly slower than 44 layers were (heat and low power mode do not count), it goes back to 44. The
  "Memory choice" line of the test report shows both times.
- When even the faster of the two takes longer per step than plain decoding would for the 3.36 tokens a step
  brings on average, the first load also times 52 layers without DFlash-2, and leaves DFlash-2 out if that is at
  least 10% faster per token. The report then says "drafter turned off because it was slower". The menu item
  "Test fast drafter again" repeats the measurement.
- Above the GPU limit most weights sit in one Metal residency set that target and drafter passes both use, and
  the rest in small sets that only the passes reading them use. `LOOPY_GLIMMER_RESIDENCY=whole` goes back to
  one set with all target weights, `off` to none.
- Stops replying when it goes to the background, where iOS does not allow GPU work.
- **Copy test report** in the menu copies the memory limit iOS gave the app, the lowest free memory,
  layer residency (`52/52 RAM · DFlash-2` or `44/52 (8 streamed)`), decode/prefill speed with per-step
  speculation ratio and draft/target latency (`ms`), heat, and whether iOS closed the app while it was
  loading or replying. It starts with where the median and slowest target pass of the last reply spent
  their time: page-ins, first commit to GPU start, GPU time, storage wait and GPU memory. Memory around each
  reply follows, with its prompt tokens, how many of them were reused, and how many tokens the sliding window
  layers can hold (`KV ring`, 4096 when long chats keep their context). GPU time per layer group and cold
  storage reads come last. Their probes take at most 3 s after the first reply and stop when you send a
  message or leave the app. Each reply footer also shows
  `tok/s` (plus `· X.X tok/step` when speculation is active).

## GPU neural accelerators

On an A19 or later with iOS 26, prompts are read on the neural accelerators inside the GPU cores.
While the weights load, the engine multiplies a small matrix of each weight type on them and compares
the result with the CPU. A type that fails, an older phone or an older iOS uses the usual kernels.
The kernel line of the test report shows both times (`m4` / `mmh` against `na`), or `na off` and the
reason. iOS 26.0 and 26.1 have one of the two kernels, for windows of 17 tokens and more.

If the app closes during the accelerator check, it skips the check on the next launch and
uses the usual kernels. It retries once on the following launch. A second interruption
disables the accelerators until the app build or OS version changes. The kernel line shows
the reason. If the app cannot write the marker in Application Support, it skips the check.
The marker is cleared when the check returns, including a normal failure.

`LOOPY_GLIMMER_NAX=0` in the scheme's environment turns them off, `LOOPY_GLIMMER_NAX=tile` keeps only
the iOS 26.0 kernel. Both also work with `loopy` on a Mac with an M5 or later and macOS 26.

## Experimental draft sizing

The app uses T8 draft trees and lookup by default. To try adaptive sizing with DFlash-2 and
all target layers in RAM, set `LOOPY_GLIMMER_MEASURED_SIZES=1` in the scheme environment or when
running `loopy` on a Mac. If any layers stream from storage, the flag has no effect on draft trees,
copy lookup, timing or temperature. This also applies after a memory fallback.

With the experiment active, the engine times 8- and 16-token passes and chooses the size with the
higher estimated token rate. At heat level 2 or above, draft trees stay at 8 tokens or fewer.
The target scratch limit always applies.

When the app checks whether keeping all layers in RAM has become slower, draft trees are capped at
8 tokens until the reply has eight comparable samples or its context passes 1,024 tokens. At nominal
temperature, the same cap applies to copies. Only full 8-token passes count toward the median.

When the reply repeats earlier text, the engine can verify up to 63 copied tokens instead of drafting.
It learns how long copies last within the chat, so it copies less from logs with many similar lines.
A new chat clears that history and keeps the device timings.

After a reply, the kernel line may end with `pass 114/107/192/316 dr 16 -> T16`. The four times
are milliseconds for 8, 16, 32 and 64 tokens (`-` for an unmeasured size), followed by draft time
and the preferred tree size. Thermal and memory limits can reduce the actual size.

`LOOPY_GLIMMER_TREE_MAX=7` caps draft trees at 8 tokens. `LOOPY_GLIMMER_TREE_MIN_K=15` requests
16 where available. `LOOPY_GLIMMER_LOOKUP=0` stops copying and `LOOPY_GLIMMER_TREE_TEMP` controls
how widely trees branch (1.75 with adaptive sizing, 1 by default).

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
