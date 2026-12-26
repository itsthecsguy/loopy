10WH (10x Win Hunt)

Muse Glimmer reads prompts 2.1x to 2.4x faster on an M6 by running the layer matmuls on the neural accelerators inside the GPU cores (A19, M5 and later). A 16-token pass now takes as long as an 8-token pass.

## What changes

- Two new kernels decode the GGUF and interleaved blocks for `matmul2d` of Metal Performance Primitives, for all nine weight types of the model and drafter (IQ1_S to IQ4_XS, Q4_K, Q5_K).
  - `q4q_nax_tile`: windows of 17 tokens and more, iOS / macOS 26.0.
  - `q4q_nax_reg`: windows of 9 to 16 tokens, short remainders and small matrices, iOS / macOS 26.2.
- Windows of 1 to 8 tokens keep today's kernels. The iOS autotuner also times the accelerators at 8 tokens and uses them there only if they are at least 5% faster on that device.
- The kernels sit in their own two libraries. The engine loads them only on Apple10 GPUs with OS 26, and only after a small matrix of each weight type matched the CPU decoder. This runs on a thread while the weights load.
- The result is kept for the life of the engine, not on disk, because an OS update can change the tensor layout. The check adds no measurable load time after the first launch.
- The kernel line of the test report gains the T16 and T64 times, for example ` | T8 na 1.7 | T16 m4 3.1 na 1.8, T64 mmh 10.8 na 4.2, na types 9/9`. The whole line is 181 of the 256 characters the app reads.
- The iOS build compiles the two libraries with the 26.2 SDK. With an older SDK it prints a warning and leaves them out. The default tree size does not change.

## Numbers

M6 with 12 GPU cores, 16 GB, macOS 27.0, Ora 2.5 bpw model, phone-like settings (Q8 KV, disk head, 64-token chunks). Usual and new kernels alternate in one process, 5 rounds, median [min..max]. Other work was running on the machine, but only one GPU job at a time.

| Prompt | Before, tok/s | After, tok/s | Gain |
|---|---|---|---|
| 64 tokens | 91.3 [89.4..91.8] | 212.9 [209.2..214.2] | 2.33x |
| 500 tokens | 88.1 [87.3..88.2] | 201.0 [197.5..203.5] | 2.28x |
| 3,000 tokens | 82.3 [80.8..82.8] | 171.2 [169.6..174.7] | 2.08x |
| 500 tokens, 8 of 52 layers streamed | 87.0 [86.8..87.0] | 203.6 [197.3..204.9] | 2.34x |

| Full pass | Before, ms | After, ms |
|---|---|---|
| 8 tokens (same kernels) | 112.3 [110.2..122.6] | 114.4 [110.1..119.0] |
| 16 tokens | 211.6 [205.1..221.9] | 107.0 [105.1..109.4] |
| 32 tokens | 380.4 [379.3..394.8] | 191.7 [186.0..200.5] |
| 64 tokens | 714.9 [712.1..728.0] | 315.9 [312.5..321.0] |

Decoding with the drafter, geometric mean in tok/s. The 4 bench prompts ran 5 rounds, the 15 chat prompts once, 64 new tokens each:

| Verify tree | Bench, before | Bench, after | Chat, before | Chat, after |
|---|---|---|---|---|
| 8 tokens (default on iOS) | 30.8 [29.9..31.7] | 37.5 [36.7..37.7] | 28.0 | 30.2 |
| 16 tokens, fixed | 26.3 [25.4..26.6] | 45.9 [42.8..46.5] | 20.8 | 34.2 |
| Up to 16 tokens, adaptive | 32.8 [32.4..32.9] | 43.5 [40.8..44.9] | 27.9 | 34.6 |

- The gain with the default tree comes from passes that copied text makes longer than 8 tokens.
- A 16-token tree is worth a separate change: with these kernels it beats today's default by 49% on the bench prompts and 22% on the chat prompts on this Mac. The adaptive "after" row uses a latency curve for the new kernels, which this PR does not include.
- Decoding one token at a time does not change: 79 to 80 ms per token both ways, 6 rounds.
- Load, 6 rounds each: 199 ms [164..217] before, 200 ms [199..209] after. Peak memory footprint: 277 MB before, 275 MB after.
- First launch, when Metal compiles everything from source: 18.9 s [18.9..19.2] before, 19.8 s [19.7..21.7] after, 3 rounds.

**Expected on an iPhone 17 Pro (computed, not measured):** prompts from 30 to about 70 tok/s. This scales the measured Mac gain by the kernel times from the phone's test report. The new report line will show the real kernel times.

## Quality

- Per-layer error against the usual kernels, last layer: 1.8e-2 at 64 tokens and 4.8e-2 at 16. The usual kernels differ from each other by 2.0e-2 to 4.7e-2 at the same place.
- Greedy text, 4 bench prompts and 34 others, 96 new tokens each: 30 of 38 replies are identical to the usual kernels. Reading the prompt with the usual kernels in chunks of 32 instead of 64 gives 27 of 38. At each of the 8 differences the best two tokens were 0.061 logits apart or less.
- Same text fed to both, 5,238 positions, agreement of the top token with the usual 16-token kernel:

| | 8 tokens | 16 tokens | 32 tokens | 64 tokens |
|---|---|---|---|---|
| Usual kernels | 99.71% | reference | 99.77% | 99.62% |
| Accelerators | - | 99.64% | 99.64% | 99.60% |

The largest gap between the best two tokens at a disagreement was 0.157 logits with the accelerators and 0.462 among the usual kernels.

## Bad conditions tested

- **Heat:** 154 s of prompt reading without a pause went from 204 to 193 tok/s. The usual kernels stayed at 89.
- **Tight memory:** 44 of 52 layers in memory and 8 streamed, on a machine with 5.7 GB of swap in use. Gains are in the first table.
- **Failed check:** wrong numbers forced in the real engine. It reported `Q4K is off by 4e-2`, used the usual kernels and gave the same token.
- **Broken library:** a damaged 26.0 library turns the accelerators off. A damaged 26.2 library turns off only that kernel. The engine loads and answers in both cases.
- **OS 26.0 path:** only one OS version was available, so I forced the 26.0 kernel alone on macOS 27.0: 2.33x at 64 tokens and 2.26x at 500.
- **Other targets:** iPhone, iOS simulator and Intel Mac compile (`cargo check`).

Clippy and the full test suite pass. New tests compare every weight type and window from 3 to 128 tokens with the usual kernels, and cover failed checks, damaged libraries, the off switch and tree verification.

## Risk: medium

- **Not run on an iPhone.** The A19 is a different GPU family from the M6, and Apple leaves the layout that the 26.2 kernel relies on to each GPU. If it differs, the check fails and that kernel stays off.
- **The iOS libraries have not been compiled.** This machine has no Xcode, so the first Xcode build must confirm that `q4q_nax_tile.metallib` and `q4q_nax_reg.metallib` are in the app. If not, the build shows a warning and the report line shows `na off`.
- **First launch on the phone** compiles the pipelines for each weight type. That time is not measured there.
- **Exact text can change** where two tokens are nearly tied, as shown above.
- **Heat and battery** on the phone are unknown.

## How to turn it off

Set `LOOPY_GLIMMER_NAX=0`, or leave the two `.metallib` files out of the app. `LOOPY_GLIMMER_NAX=tile` keeps only the 26.0 kernel. With the switch off, a test confirms that the results are identical to an engine that never loaded them.
