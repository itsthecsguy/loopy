10WH (10x Win Hunt)

Once a chat passed about 2,100 tokens, the iOS app read all of it again before every reply. Now it reads only what is new. On the Mac, a follow-up in a 3,000-token chat starts after 0.83 s instead of 35 s.

## What changes

**Cause.** 39 of the 52 layers, and the drafter, only store the newest 2,048 positions plus 64 spare ones, in a ring. Every turn removes the last reply from the context, because its thinking is not sent again. Past 2,112 tokens, going back more than 64 positions needs entries the ring has already overwritten, so the whole context was thrown away.

1. **Longer rings, only when needed.** When a chat passes 2,048 tokens, the rings grow to the context length (4,096) and keep their contents. Nothing changes at load or in shorter chats.
2. **Fallback.** The rings keep today's size if less than 256 MiB would stay free, or if an allocation fails. A memory warning returns them to today's size without losing the context, and they stay there until a new chat.
3. **Safe rollback check.** The old check compared with the current length only. After two rollbacks in a row, or a rejected draft and then a rollback, it could reuse overwritten entries. In the small test model that moved scores by up to 4.2. The engine now tracks the oldest position that every ring still holds.

Only the iOS bindings turn the longer rings on. The CLI and server keep today's memory use and get the safer check. Batch mode never uses longer rings.

## Before and after

Apple M6 Mac, 16 GB, real 30B model with drafter, 44 of 52 layers in memory, phone-like settings. The base commit and this branch alternated for 4 rounds. Median (range).

Time to the first token of a follow-up. The last reply is 200 tokens, or 1,000 in the last row, and the new message is 60 tokens:

| Context when the message is sent | Before | After |
|---|---|---|
| 500 | 0.73 s (0.73-0.73) | 0.73 s (0.72-0.79) |
| 2,000 | 0.81 s (0.80-0.82) | 0.80 s (0.80-0.89) |
| 2,200 | 25.0 s (24.6-27.6) | **0.91 s** (0.82-1.02) |
| 3,000 | 35.4 s (35.0-40.3) | **0.83 s** (0.82-0.87) |
| 3,900 | 36.3 s (36.2-38.0) | **0.83 s** (0.82-0.83) |

A real chat with 10 turns, one run each: turns 2 to 10 read 1,872-2,977 tokens before and 10-225 after. The first text came after 22-39 s before and 0.4-3.4 s after.

**Decode speed is unchanged.** Same position (3,900), same process, ring switched between 2,112 and 4,096, 3 rounds:

| Tokens per pass | Short ring | Long ring |
|---|---|---|
| 1 | 117.5 ms | 118.0 ms |
| 8 | 158.3 ms | 158.9 ms |
| 16 | 255.5 ms | 254.7 ms |

Other programs disturbed round 2 of these. In the other two rounds the long ring was level or slightly faster. In the follow-up test, some drafted replies took one draft round more (3,000 tokens) or three fewer (2,200), because the cache was read in other chunk sizes. That moved their speed from 16.9 to 16.1 tok/s and from 13.1 to 14.7.

**Memory, measured with Metal's own counter:**

| | Before | After |
|---|---|---|
| Up to 2,048 tokens | 7,991 MiB | 7,991 MiB |
| Past 2,048 tokens | 8,019 MiB | 8,077 MiB (**+58 MiB**) |

Peak process footprint in the same runs: 793 MiB (767-810) before, 777 MiB (762-789) after. That peak comes from loading.

In shorter chats the drafter's buffer can grow a few tokens earlier than before (5 MiB at 524 tokens, equal again by 2,000).

**No visible stall.** The 64-token pass that grows the rings took 841 ms; the ones after it took 824-828 ms.

Rounds 1 to 3 and the 10-turn comparison ran before the last commit, which only changes what happens after a memory warning. Round 4, the memory tests, the ring-speed test and the output checks ran with it, except the replies crossing 2,048 and the chained drafts.

## What the phone should gain (computed, not measured)

At the 15-30 tok/s prompt speed the phone reported, a follow-up past 2,112 tokens now waits about **69-138 s** just to read the chat again. Reading 60-200 new tokens takes about 2-13 s. No phone was available. In the phone report, cached tokens should stay close to prompt tokens in long chats.

## Is the output the same?

Real model, checked on the 256 next tokens of a known text at position 2,432, against a fresh read. **Every token and every best score is identical** after:

- one rollback, and two in a row
- a rejected 64-token draft, then a rollback
- replies with copied drafts, and with chained drafts (the chained run was compared with the state it started from)
- stopping 150, 1,100 and 2,300 ms into reading, and 600, 1,500 and 3,000 ms into a reply
- a memory warning, which correctly led to a fresh read

Replies that cross 2,048 and 2,112 tokens with drafts equal plain greedy decoding for 250 of 250 tokens, from three starting points.

**Near-ties.** Reading the same text in other chunk sizes rounds slightly differently. That is already true today for every reused cache below 2,112 tokens; it now applies to longer chats too. In a chat of short follow-ups, greedy replies matched a fresh read up to these points:

| Turn | Equal tokens | Scores of the two choices there | Fresh read in 48-token chunks |
|---|---|---|---|
| 2 (1,954 tokens) | 73 of 200 | 16.109 and 16.127 | all equal |
| 4 (2,047 tokens) | 111 of 200 | 16.956 and 16.979 | parts at the same token |
| 6 (2,133 tokens) | 156 of 195 | 13.555 and 13.696 | all equal |

The first two are clear near-ties. The third gap, 0.14, is wider, but within the largest change (0.58) that chunk size alone caused in the test above. At 2,200 tokens in the benchmark, 51 of 64 tokens matched. At the other four lengths all 64 did.

## Bad conditions tested

- **Too little memory** (free memory set to 200 MB by a test switch): 10 turns gave the same token counts and memory as before this change, and no errors. Real memory exhaustion on a phone was not tested.
- **Memory warning in a long chat:** 58 MiB freed at once. That chat then reads everything each turn, as today.
- **10 follow-ups** up to 2,765 tokens. The app drops old turns at about 3,056.
- **8 quick stops, then resend,** at 2,884 tokens: stops returned within 0.9 s, and the resend read 1 token instead of 2,884.
- **"Continue from where you left off."** twice in the 10-turn chat.
- **Crossing 2,048** while reading and in the middle of a drafted reply.

Full test suite and clippy pass on the Mac. `loopy-ffi` type-checks for iOS. The engine and CLI type-check for Linux with CUDA, using a stand-in for the CUDA compiler; no file they compile has changed. New tests: 5 for the rings, 1 for the copy ranges, 1 for a long chat through the iOS bindings.

## Together with `10wh/turn-start`

**Merge this one first.** The two branches merge without a conflict, and the FFI, prompt and tokenizer tests pass on the result.

The guard in its `new_chat`, which reads the system prompt again once `written` passes the sliding window, can go: this check catches overwritten entries by itself. Without the guard, New chat after a long chat also keeps the system prompt. I tried that, and all tests passed after two expectations that ask for the second read were updated.

## Risk: low to medium

- **58 MiB more in long chats.** The phone is already close to its memory limit. The free-memory check, the fallback and the memory warning limit this, but the phone has not confirmed them.
- **The check looks at the app's memory limit, not at the GPU's recommended working set.** The phone is within 0.3 GiB of that value, so checking it could have switched this off without anyone noticing. If long chats decode more slowly on the phone, look here first.
- **The code that grows the KV buffers was rewritten** for all chats. Tests compare growing and shrinking with never resizing, and the results are identical to the bit.

## How to turn it off

Set `LOOPY_GLIMMER_RING_ROLLBACK=0`, or remove the `ring_rollback` lines in `loopy_glimmer_create`. The safer rollback check stays on.
