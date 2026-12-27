# Loopy iOS: Muse Glimmer 1.5 30B (experimental)

## Build 17

This update keeps the existing model choices and installed files. Chat history is saved off the main
thread. If the app closes while answering, reopen it to see the last saved portion and tap Continue.
On a follow-up after relaunch, the engine can restore a matching local context. If the file is unavailable
or incompatible, the engine reads the prompt again. New chat clears the current conversation and its context.

For a restore check, send a few messages, let the last answer finish, wait a few seconds, then relaunch and
ask a follow-up. Open **••• → Copy test report** after the answer. Look for the context file status, tokens
reused, and the chat cache and memory choice lines. The first reply after upgrading creates a new cache.

## Choosing a model in Builds 16 and 17

Open **••• → Use WSP IQ3 → Download model** to try [the merged WSP v4 IQ3 checkpoint](https://huggingface.co/jstarks/Muse-Glimmer-1.5-30B-Weight-Space-Programming/blob/59a53ebf63cf89ebc9b6332a69c8a6a05d0cfebe/Muse-Glimmer-1.5-30B-Uncensored-IQ3_S_RCO-WSP-v4-Baked.gguf).
This experimental model uses the uncensored AtomicChat base. It changes answers and may reduce
unfinished reasoning. The 11.35 GB download requires about 23.5 GB of free space during conversion.
Keep the app open during verification and preparation. It retains roughly 11.6 GB plus the shared
0.9 GB drafter. Each target has its own download, packed files and memory settings.

Ora remains the initial selection. Switch back with **••• → Use Ora**. Switching keeps your chats
and both installed targets. Deleting the selected target retains the other and its drafter.
For comparisons, start a new conversation after switching and copy the test report from the menu.
The larger WSP weights require more layer streaming on an 8 GiB GPU working set. Phone speed and
answer quality can differ from desktop tests.

## Ora model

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
  context, its oldest turns are left out. With `shorten_long_messages` (off by default) and one very long message, the middle
  of that message is left out instead.
- Memory ladder: DFlash-2 with 44 layers in RAM or all 52 (see below), then 52 layers target-only (with SAM
  lookup), then 44, 36, and 28 resident layers. DFlash-2 can also be toggled from the **⋯** menu.
- All 52 layers and DFlash-2 are a little above the 8 GiB GPU limit of a 12 GB iPhone. The first load
  therefore times a few passes with 44 and with 52 layers, keeps the faster setup and remembers it. The app
  says so while it does. In low power mode or heat this waits for a later load. If the GPU runs out of memory,
  iOS closes the app with 52 layers, or three replies in a row are clearly slower than 44 layers were (heat and
  low power mode do not count), it goes back to 44. The "Memory choice" line of the test report shows both times.
- When even the faster of the two takes longer per step than plain decoding would for the 3.36 tokens a step
  brings on average, the first load also times 52 layers without DFlash-2, and leaves DFlash-2 out if that is at
  least 10% faster per token. The report then says "drafter turned off because it was slower". The menu item
  "Test fast drafter again" repeats the measurement.
- Above the GPU limit most weights sit in one Metal residency set that target and drafter passes both use, and
  the rest in small sets that only the passes reading them use. `LOOPY_GLIMMER_RESIDENCY=whole` goes back to
  one set with all target weights, `off` to none.
- Keeps what the model has read of the chat in one file (about 110 MB for a 4K chat), so that the chat goes on
  without being read again after iOS closed the app. The file is written a few seconds after a reply and when the
  app goes to the background. The cache directory is excluded from backups and uses the saved chat's file
  protection. **New chat** clears the conversation and cache. Deleting the model files also deletes the cache
  and leaves the conversation intact. The app checks the model, settings, app version and all messages from
  the saved request before reusing its date or shortened text. Saving requires at least 500 MiB of free space
  after the write and a valid background task if the app is in the background. Memory warnings and loss of
  access to protected data interrupt cache reads and writes. An interrupted restore falls back to the messages.
- Memory ladder: tries all 52 layers + DFlash-2, then 52 layers target-only (with SAM lookup), then 44, 36,
  and 28 resident layers. DFlash-2 can also be toggled from the **⋯** menu.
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
The app times both paths on one layer, alternating which goes first. A gain must exceed 5% by
the median time ratio. At 8 tokens the accelerators must also win at least four of five pairs.
At 16 and 64 tokens the app takes four extra samples if the first three pairs show too little gain.
A command failure immediately rules out that path and appears as `inf` in the report. A slow or
failed 16-token check disables the register kernel, including the 8-token path. A slow or failed
64-token check disables all weight acceleration until the next load.

The kernel line of the test report shows both times (`m4` / `mmh` against `na`), or `na off` and the
reason. iOS 26.0 and 26.1 have one of the two kernels, for windows of 17 tokens and more.

If the app closes during the accelerator check, it uses the usual kernels on the next launch.
For a foreground load interrupted during that first check on this app build and OS, it keeps
the same memory setup if it still fits and postpones any new timing trial. Reply times from
this recovery launch do not count toward changing the saved setup. A second failure,
an interruption during a memory trial or reply, and GPU out-of-memory errors still trigger
the usual memory fallback. The test report keeps the previous interruption and the kernel line
shows why the accelerators are off.

The check gets one retry on the following launch. Another interruption during that check
disables the accelerators until the app build or OS version changes. The app skips the check
if it cannot write the marker in Application Support. The marker is cleared when the check
returns, including a normal failure.

`LOOPY_GLIMMER_NAX=0` in the scheme's environment turns them off, `LOOPY_GLIMMER_NAX=tile` keeps only
the iOS 26.0 kernel. Both also work with `loopy` on a Mac with an M5 or later and macOS 26.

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
