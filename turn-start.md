10WH (10x Win Hunt)

Four things made the start of a turn slow or wrong in the iOS bindings. This fixes them, plus a slow case in the tokenizer.

## What changes

1. **Long chats.** Send tokenized the whole remaining chat again for every old turn it dropped. It now counts from the newest message back and stops when the context is full. The "already fits" check still comes first, and the kept turns are the same as before.
2. **The turn after a very long message.** That message and its reply were dropped, so the model saw only the new line. Now the middle of the long message is left out instead, with a note in its place. Of a question, the first 3/4 of the kept text comes from its start, which can still be in the cache. Of a reply, 3/4 comes from its end. This only happens if nothing but the newest question would remain, or less than a quarter of the context. Otherwise turns are dropped as before.
3. **New chat** keeps the system prompt in the KV cache.
4. **The date** in the prompt is the local date of the chat's first message and stays for that chat. It used to be the UTC date, and the cache of the whole chat was lost when it changed. After an app restart a chat gets the new date; its cache is empty then anyway.
5. **Runs without word breaks** (spaces, `====`, Chinese without punctuation) took quadratic time in the tokenizer. Words of more than 64 symbols are now merged with a heap.

## Before and after

Apple M6 Mac, 16 GB. Old and new alternated, 3 rounds, median (range).

CPU only, choosing and tokenizing the prompt with the real vocabulary:

| Chat | Before | After |
|---|---|---|
| 11 messages, 6.6 KB | 0.24 ms (0.23-0.34) | 0.27 ms (0.27-0.29) |
| 101 short messages | 81 ms (76-89) | 0.54 ms (0.47-0.54) |
| 1,001 short messages | 7.9 s (7.7-7.9) | 0.54 ms (0.51-0.55) |
| 3,001 short messages | 70 s (70-73) | 0.56 ms (0.55-0.57) |
| 601 messages, 1 MB | 5.1 s (5.0-5.1) | 0.36 ms (0.34-0.38) |
| 5,001 messages, 1 MB | 46.7 s (45.1-47.0) | 0.43 ms (0.39-0.64) |
| 601 messages, 10 MB | 50 s (49-65) | 3.3 ms (3.1-3.7), shortens a message |
| 5,001 messages, 10 MB | 439 s (431-443) | 0.68 ms (0.64-0.84) |
| 20,000 spaces, tokenizer alone | 1,876 ms (1,825-1,925) | 4.1 ms (4.1-4.2) |

Real 30B model with drafter, 44 of 52 layers in memory, phone-like settings:

| Case | Before | After |
|---|---|---|
| New chat, reading the first message (9 samples) | 1.98 s (1.97-2.72), 164 tokens | 0.375 s (0.374-0.386), 18 tokens |
| New chat, first text (9 samples) | 2.21 s (2.20-3.28) | 0.61 s (0.60-0.62) |
| Next turn after the date changed, 1,563-token chat | 18.1 s (18.1-18.3), 1,524 tokens | 0.41 s (0.41-0.41), 23 tokens |
| 1 MB chat, before reading starts | 7.6 s (7.4-7.8) | 1.2 ms (0.5-3.0) |
| 1 MB chat, first text | 28.9 s (28.9-31.7) | 21.4 s (21.3-22.7) |
| **Turn after a 4,012-token message** | 2.0 s (2.0-2.2), 166 tokens, **message forgotten** | **24.6 s (24.6-24.8)**, 2,042 tokens, message known |

**The last row gets slower on purpose.** Asked about the document it had just read, the old build answered "I don't have a document to look at in this conversation"; the new build described it correctly (one run each).

Most of that time is the sliding-window cache, which cannot roll back this far. With a prototype of the long-chat cache change, the same turn takes **4.9-5.0 s** (n=3), reading 383 tokens. Without it, the turn after that can be slow too: it re-read 2,131 tokens in 25.7 s in one run. **Merge the long-chat cache change first.**

## What the phone should gain (computed, not measured)

Token counts above at the 15.3-30.6 tok/s prompt speed the phone reported:

- New chat: about 5-10 s sooner.
- Date change in a 1,500-token chat: about 50-100 s sooner.
- Very long chats: the CPU time above disappears. The phone's CPU time was not measured.
- Turn after a very long message: about 65-135 s instead of 5-11 s, but with the message. About 13-25 s together with the long-chat cache change.

The phone report should show prompt tokens and cached tokens after New chat: 146 cached is right.

## Bad conditions tested

- 8,000 random chats compared with the old code (6,000 with the real vocabulary): Unicode, emoji sequences, code, special-token text, empty messages, consecutive messages from one side, messages longer than the context. Prompts are identical unless a message was shortened. In those 998 chats the newest turns are still identical.
- 101, 1,001 and 3,001 short messages, three different chats each: exactly the old tokens.
- A 20 MB message is refused without tokenizing it, and the next question still works.
- New chat gives the same reply text as the first chat after loading (9 of 9). After a chat longer than the sliding window, the system prompt is read again.
- Heap and scan merging give the same tokens on random merge tables and the cached real vocabularies.
- Time zones 26 hours apart, and a date change during a chat.

Full workspace suite: 371 passed, 12 ignored. After it ran, only a benchmark was added, and the prompt tests were run again. Clippy is clean and the iOS target type-checks. Not tested on a phone.

## Risk: low to medium

- Low for counting, New chat and the date: outputs are compared directly with the old code.
- Medium for shortened messages: what the model sees changes, and that turn is slower until the long-chat cache change is in.
- The tokenizer change also reaches the other GPT-2 style and Gemma models, but only for words above 64 symbols.
- A chat left open for days keeps its first date.

`new_chat` re-reads the system prompt after a chat longer than the sliding window, because the current rollback check can miss overwritten entries. Once the long-chat cache change fixes that check, this guard can go.

Saving the chat in the app also grows with its length, but takes only 3.6 ms at 1 MB and 25-34 ms at 10 MB on the Mac, so the app is unchanged.
