10WH (10x Win Hunt)

Lets a 12 GB iPhone keep all 52 layers in RAM next to the DFlash-2 drafter instead of streaming 8 of them, if a short measurement on the phone shows that this is faster. **The gain is measured on a Mac only. It is unproven on the phone.**

## What changes

- **Residency sets.** With 52 layers and the drafter, the weights are about 0.5 GiB above the 8 GiB GPU limit. Today one Metal residency set holds the target weights. Drafter passes evict it, and the next target pass waits until it is wired again. Now, when weights plus a 0.75 GiB margin exceed the limit, most weights go into one pinned set that target and drafter passes share. Each remaining buffer gets a small set that only the passes reading it use. Below the limit nothing changes.
- **Choice on the device.** The first load with the drafter times a few real passes with 44 and with 52 layers in RAM. It keeps 52 only if a step is at least 10% faster, and remembers the answer for this device, GPU limit and model. The app shows "Finding the fastest setup for this iPhone (once)…" while it does. A trial that is cut short three times is not repeated.
- **Third option: no drafter.** If even the faster setup needs more ms per step than plain decoding needs for 3.36 tokens (the mean per step over 37 prompts), the trial also times all 52 layers without the drafter. It leaves the drafter out if that is at least 10% faster per token. The report then says `drafter turned off because it was slower`, and the menu offers "Test fast drafter again". The app's own drafter switch still wins: when it is off, nothing is measured.
- **Fallback.** A GPU out-of-memory error, or iOS closing the app while it works, rules out 52 layers and the app reloads with 44. The stored file names the setup that is running, so a crash with 44 layers is not blamed on 52. Three replies in a row with a target pass at least 25% slower than the 44-layer time also rule out 52 layers. Only 8-token passes early in a chat are compared, and replies in heat or low power mode do not count. Little free memory at launch or a hot phone means no trial. 8 GB phones never try.
- **Silent errors.** Out-of-memory errors in command buffers in the middle of a pass were ignored before. They are now reported.
- **One shared I/O queue.** Metal never frees an `MTLIOCommandQueue`, and loads on the 9th one of a process hang until the GPU times out. Every load that streams layers made a new one, and the trial loads more than once. Now all loads share one. A read that a failed pass left waiting would block that queue for the next engine, so an engine that goes away now lets it run.
- **Idle.** On a memory warning or in the background the app gives up its residency request, so iOS may unwire the weights.

## Numbers

Apple M6 Mac, real engine and model (2.5 bpw target, Q2_K_S-MIX drafter), INT8 KV, disk head. The phone's 8.0 GiB GPU limit is simulated by filling the rest of the GPU budget. Other jobs shared the machine between runs.

**Before/after with the final code**, order alternating, 6 rounds, median [min-max]. "Tight" means 512 MiB of RAM locked away.

| | 44+8, today's set | 52, this PR |
|---|---|---|
| 8-token target pass, ms | 140 [138-198] | **112** [110-187] |
| same, tight | 348 [137-413] | **111** [110-138] |
| decode `short_qa`, tok/s | 26.9 [12.3-27.2] | **28.9** [28.4-29.1] |
| decode `story_gen`, tok/s | 33.1 [17.3-33.3] | **33.7** [29.5-34.1] |
| decode `short_qa`, tight | 13.4 [9.6-27.9] | **29.8** [29.2-30.6] |
| decode `story_gen`, tight | 18.0 [12.6-34.3] | **35.1** [34.7-35.5] |

The old setup has two states: about 140 ms while the streamed layers are still in the page cache, and 300-400 ms when they are read again. In 2 of the 6 tight rounds its passes stayed at about 139 ms. So the win is 20% per pass and 2-7% in tok/s in the good state, and about 2x in tok/s in the bad one.

**All setups**, 5 rounds, ms per 8-token pass:

| Layers in RAM | Sets | normal | tight |
|---|---|---|---|
| 44 | today | 164 [139-414] | 395 [141-435] |
| 44 | pinned | 146 [144-154] | 162 [144-278] |
| 44 | none | 187 [166-715] | 254 [172-962] |
| 48 | today | 128 [125-132] | 128 [124-133] |
| 48 | pinned | 133 [126-231] | 130 [126-702] |
| 50 | today | 114 [112-116] | 295 [235-468], 3 rounds |
| 50 | pinned | 115 [112-117] | 115 [113-128], 4 rounds |
| 52 | today | 232 [110-337] | 283 [236-438] |
| 52 | none | 145 [136-175] | 149 [134-208] |
| **52** | **pinned** | **111 [110-113]** | **111 [110-167]** |

**48 layers with today's set is a much simpler change that gets most of the gain on this Mac.** It is worth trying if 52 does not work out on the phone.

- **Tokens:** identical in every completed decode of every setup (2 prompts, 64 tokens each, greedy).
- **Choice:** 6 of 6 trials picked 52 layers (44: 172-361 ms per draft and verify step, 52: 143-150 ms). A trial took 5-7.5 s, the first one with a cold cache 24 s.
- **More prompts:** 16 prompts, 64 tokens each, passes capped at 8 tokens as on the phone. Median 16.7 tok/s with 44 layers and today's set (3 runs), 17.7-18.3 with 52 (3 runs), so 6-10% more. Tokens are identical in all 16 prompts, at both kernel widths the engine can pick.
- **Through the app's own calls**, same 8-token cap, 4 prompts, two loads, diagnostics on, one run per setup and not alternating: 11.2-19.7 tok/s with 44 layers, 16.8-24.2 with 52. Same tokens in all 8 replies. The first load with the trial took 11-29 s, depending on what was cached, and the second one 2.2 s without a trial.
- **Memory given back:** after the engine is destroyed, 0.01 GiB stay allocated on the GPU, so the old setup is gone before the smaller one loads.
- **No-drafter setup, forced on the Mac:** 12-13 tok/s. It loses clearly here (81 ms per token), and the trial correctly did not try it.
- **Turning the drafter off can change the answer:** 2 of 16 prompts got other tokens than with the drafter. Both are near ties, 0.01 and 0.16 logits apart. The app's existing drafter switch has the same effect, because the fast kernels and the 1-bit head round differently for single tokens. With exact kernels and an exact head, all 60 prompts of the small test model match.
- **Without the drafter, new sets against today's:** no difference (110 ms, 3 rounds).

## Expected gain on the phone

Unproven. If the phone behaves like the Mac, a target pass gets at least 20% shorter, and more if it re-reads streamed layers today. To check, copy the test report:

- `Memory choice: 52 layers in RAM (44L ... ms, 52L ... ms)` shows both times measured on that phone.
- `target ... ms` in the `Last reply` line, compared with the current build on the same prompt.
- `Memory choice: 44 layers in RAM` means the phone rejected 52 layers.
- `Memory choice: drafter turned off because it was slower` means plain decoding won. The line also shows its ms per token.

## Bad conditions tested

- RAM shortage: see "tight". A guard stops a run when free memory falls below 10%. It ended 10 runs with locked RAM early, 3 of them with 52 layers in the before/after test, so their missing rounds are left out.
- Idle and back: the first pass after a pause takes 290-550 ms, with or without the new call. macOS often unwired the weights by itself, so the call made a clear difference in only some rounds.
- Out of memory on the GPU: a test forces a real one in a command buffer in the middle of a batch and checks that the caller gets the error. It passed 3 of 3 times. It is ignored by default because it can push out the GPU memory of other apps: `cargo test -p loopy-metal --test out_of_memory -- --ignored`.
- Reloading: 14 streaming loads in one process, each leaving a stuck read behind, take 0.3 s. Without the shared queue the 9th load fails with a GPU timeout. Without releasing the stuck reads the same test takes 65-83 s.
- The engine's reaction to out of memory, crash during the trial, broken or unwritable state file, heat, low memory, other errors during the trial: unit tests with a simulated engine, not real failures.

Full test suite passes. Clippy reports nothing new.

## Risk: medium

- **Not run on an iPhone.** The Swift changes were only type-checked against a stub, because no Xcode was available. Please build the app before merging.
- 52 layers use more wired memory than 44. iOS may close the app. The next launch then uses 44.
- The first load with the drafter takes longer because it loads the model two to four times. With about 27 s per load that is 1-2 minutes on the phone, once.
- The 280 ms per plain token that help decide whether a no-drafter trial is worth a load come from one iPhone 17 Pro. The final decision uses only times measured on the device.
- Once the drafter is turned off, the app does not turn it on again by itself. The menu item does.
- iOS closing the app during the no-drafter trial rules out 52 layers with the drafter too. The app then stays at 44 layers.
- 44+8 on the phone also uses the pinned sets now, because it is within the margin of the limit.

## How to turn it off

`LOOPY_GLIMMER_RESIDENCY=whole` restores the single set and `off` uses none. To always stay with 44 layers, have the app call `loopy_glimmer_create` instead of `loopy_glimmer_create_measured`.
