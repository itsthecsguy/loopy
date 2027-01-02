#ifndef LOOPY_IOS_H
#define LOOPY_IOS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LoopyGlimmerHandle LoopyGlimmerHandle;

typedef struct LoopyGlimmerConfig {
    /** Maximum context length (e.g. 2048, 4096, or 8192). 0 uses default (4096 for Glimmer 30B, 8192 for Qwen3). */
    uint32_t ctx_len;
    /** Maximum tokens per forward chunk. 0 (default) = automatic: 128 with the memory-saving options, else 512. */
    uint32_t max_tok;
    /** 1 = keep only 160 MiB 1-bit coarse head in GPU RAM and pread Stage-2 refine (~551 MiB saved). */
    uint8_t head_disk_refine;
    /** 1 = store KV cache in per-head symmetric INT8 (halves KV RAM: ~104 MiB at 4K). */
    uint8_t kv_q8;
    /** Optional GPU resident weight budget in MiB. 0 = auto. */
    uint32_t max_resident_mb;
    /** Optional explicit resident layer count (-1 = automatic). */
    int32_t resident_layers_override;
    /** Optional directory containing AOT-compiled *.metallib files (NULL = runtime compile). */
    const char* metallib_dir;
    /** Writable directory holding the model's `.lpack` files (NULL = $HOME/.cache/loopy/packs). */
    const char* pack_dir;
    /** Reasoning strength of the chat prompt: 8 = low, 32 = medium, 256 = high, 512 = xhigh. 0 = low. */
    uint32_t reasoning_strength;
    /** 1 = send the prompt as raw text instead of Muse Glimmer's chat format. */
    uint8_t raw_prompt;
    /**
     * 0 = a very long message is dropped like any other when the chat outgrows the context, even if
     * hardly anything remains. 1 (default) = the middle of it is left out instead. The model then still sees part of it,
     * but up to half the context is read again.
     */
    uint8_t shorten_long_messages;
    /**
     * Optional runtime environment line injected into the system prompt (both Qwen3 and Glimmer)
     * and hashed into the context-save digest so KV reuse stays valid across turns. NULL = none.
     */
    const char* runtime_context;
} LoopyGlimmerConfig;

typedef struct LoopyGlimmerStats {
    uint64_t device_bytes;
    uint32_t n_resident_layers;
    uint32_t n_streamed_layers;
    uint8_t kv_q8;
    uint8_t head_disk_refine;
    /** 1 = a matching `.lpack` was found. 0 = unpacked weights, which are slower. */
    uint8_t packed_weights;
    uint32_t prompt_tokens;
    uint32_t generated_tokens;
    double prefill_ms;
    double decode_ms;
    double prefill_tok_s;
    double decode_tok_s;
    /** Prompt tokens reused from the previous call. */
    uint32_t cached_tokens;
    /** 0 = finished, 1 = length limit reached, 2 = cancelled by the callback. */
    uint32_t finish_reason;
    /** Average committed decode tokens per target step (1.0 when plain, >1.0 with speculation). */
    double spec_tok_per_step;
    /** Mean DFlash-2 drafter latency per speculative step in milliseconds (0 when no drafter ran). */
    double avg_draft_ms;
    /** Mean target forward pass latency per decode step in milliseconds. */
    double avg_target_ms;
    /** Mean tokens verified per speculative target step (0 when plain decode). */
    double avg_verify_tokens;
    /** Mean CPU disk-head + selector refinement latency per speculative step in milliseconds. */
    double avg_draft_head_ms;
    /** Mean CPU disk-head refinement latency per decode step in milliseconds. */
    double avg_target_head_ms;
    /** Total `output.weight` disk row cache misses during the last reply. */
    uint32_t head_cache_misses;
    /** Total DFlash-2 selector disk row cache misses during the last reply. */
    uint32_t selector_cache_misses;
    /** 1 = MTLIOCommandQueue hardware DMA streaming is active, 0 = CPU fallback or all resident. */
    uint8_t hw_io_streaming;
    /** Resident-layers wall time (ms) on one warm streamed verify pass (0 when all resident). */
    double target_res_ms;
    /** Streamed-layers (+ head GPU) wall time (ms) on one warm streamed verify pass (0 when all resident). */
    double target_io_ms;
    /** Mean recurrent core passes per token for Muse v5 looped models (0 when unlooped). */
    double loop_avg_passes;
    /** Per-tier token counts `[T0, T1, T2, T3]` during the last reply (all zero when unlooped). */
    uint32_t loop_tier_counts[4];
} LoopyGlimmerStats;

typedef struct LoopyChatMessage {
    /** true = written by the user, false = an earlier answer of the model (without its thinking). */
    bool from_user;
    const char* text;
} LoopyChatMessage;

/**
 * Streaming text callback. `is_reasoning` is true for the model's thinking and false for the answer.
 * Return `true` to continue generating or `false` to cancel. It is also called with an empty piece
 * while a long prompt is being read, so that this can be cancelled too.
 */
typedef bool (*LoopyTokenCallback)(const char* utf8_piece, bool is_reasoning, void* user_data);

/** Returns default iOS-optimized configuration (head_disk_refine=1, kv_q8=1, ctx_len=0 [auto 4096/8192], shorten_long_messages=1). */
LoopyGlimmerConfig loopy_glimmer_default_config(void);

/** Returns live available Jetsam memory in bytes on iOS (or Metal recommended working set on macOS). */
uint64_t loopy_ios_available_memory_bytes(void);

/** Progress callback, called from several threads. Return `false` to cancel. */
typedef bool (*LoopyProgressCallback)(uint64_t done_bytes, uint64_t total_bytes, void* user_data);

/**
 * Builds the packed copy of the model (`<fingerprint>.lpack`, about as large as the GGUF) in `pack_dir`,
 * which must be writable. Does nothing if a matching pack is already there. Needed once per model.
 * Returns 0 on success, non-zero on error or cancellation.
 */
int32_t loopy_glimmer_prepare(
    const char* model_path,
    const char* pack_dir,
    LoopyProgressCallback on_progress,
    void* user_data,
    char* err_buf,
    size_t err_buf_len
);

/**
 * Builds a lean `.lpack` (skipping CPU/disk-only tensors), pre-builds `.head1b` (for target models),
 * and writes a slim GGUF at `slim_out_path` holding only metadata/tokenizer + CPU/disk-only tensors.
 * Allows deleting the full GGUF afterward to halve on-device storage (~18 GB -> ~9 GB).
 */
int32_t loopy_glimmer_prepare_slim(
    const char* model_path,
    const char* pack_dir,
    const char* slim_out_path,
    bool is_drafter,
    LoopyProgressCallback on_progress,
    void* user_data,
    char* err_buf,
    size_t err_buf_len
);

/**
 * Writes the 32-character hex `.lpack` fingerprint of `gguf_path` into `out_hex` (NUL-terminated).
 * Returns 0 on success, non-zero on error or if `out_len < 33`.
 */
int32_t loopy_glimmer_pack_fingerprint(
    const char* gguf_path,
    char* out_hex,
    size_t out_len
);

/**
 * Returns true if an existing slim GGUF + `.lpack` pair needs in-place migration (currently
 * stripping unused tokenizer tables and duplicated tensors from Build 4 drafter `.slim.gguf`).
 */
bool loopy_glimmer_needs_migration(
    const char* slim_path,
    const char* pack_dir,
    bool is_drafter
);

/**
 * Migrates an existing Build 4 drafter `.slim.gguf` in-place (strips unused tokenizer metadata
 * and duplicated tensors while keeping exact Q8_0 selector tables) without re-downloading the
 * full GGUF. No-op for target models or already-migrated files.
 */
int32_t loopy_glimmer_migrate_slim(
    const char* slim_path,
    const char* pack_dir,
    bool is_drafter,
    LoopyProgressCallback on_progress,
    void* user_data,
    char* err_buf,
    size_t err_buf_len
);

/** Returns true if a DFlash-2 speculative drafter is loaded on `handle`. */
bool loopy_glimmer_has_drafter(const LoopyGlimmerHandle* handle);

/**
 * Loads Muse Glimmer 1.5 target GGUF (and optional DFlash-2 drafter GGUF; pass NULL for plain decode).
 * Returns NULL on error and writes a NUL-terminated message into `err_buf`.
 */
LoopyGlimmerHandle* loopy_glimmer_create(
    const char* model_path,
    const char* drafter_path,
    const LoopyGlimmerConfig* cfg,
    char* err_buf,
    size_t err_buf_len
);

/** The one-time measurement of `loopy_glimmer_create_measured` starts. */
typedef void (*LoopyTrialCallback)(void* user_data);

/**
 * `loopy_glimmer_create` plus `loopy_glimmer_warm_up`, for a phone where all layers may or may not fit in
 * RAM next to the drafter. `cfg->resident_layers_override` is the setup known to be safe. The first load
 * times a few real passes with it and with all layers in RAM, keeps the faster one and remembers it in the
 * file `state_path` for this device and model. If the GPU runs out of memory it stays with the safe setup.
 * If both are so slow that the drafter may cost more than it brings, it also times all layers without the
 * drafter, and leaves the drafter out if that is faster (see `loopy_glimmer_has_drafter`).
 * Pass `may_measure` = false to put the measurement off, for example while the phone is hot or in low power mode.
 * `on_trial` (may be NULL) is called on the calling thread when the measurement starts. It loads the model
 * one to three more times. If it is cut short three times, the safe setup stays.
 */
LoopyGlimmerHandle* loopy_glimmer_create_measured(
    const char* model_path,
    const char* drafter_path,
    const LoopyGlimmerConfig* cfg,
    const char* state_path,
    bool may_measure,
    LoopyTrialCallback on_trial,
    void* user_data,
    char* err_buf,
    size_t err_buf_len
);

/**
 * Call at launch before loading, even after a clean exit. True once if the first accelerator check
 * was interrupted on this iOS build and OS version. All loads skip the check this launch. Only a
 * simultaneous load interruption can use this to defer memory fallback. Always false on macOS.
 */
bool loopy_glimmer_take_interrupted_check(void);

/**
 * Call after iOS closed the app while it was working, or when a call returned -6 (GPU out of memory).
 * Returns true if more layers than the safe setup has were in use: they are ruled out from now on, so
 * `loopy_glimmer_create_measured` is worth another try. Returns false if there was nothing to give up.
 */
bool loopy_glimmer_memory_step_down(const char* state_path);

/**
 * Call after every reply, on the thread that ran it. `hot` = heat or low power mode may have slowed it down,
 * so it does not count. Timings during temporary accelerator recovery are also ignored.
 * Returns true if target passes with all layers in RAM were clearly slower than
 * measured with the safe setup in several replies in a row: the next load then uses the safe setup.
 */
bool loopy_glimmer_note_reply(LoopyGlimmerHandle* handle, const char* state_path, bool hot);

/** Copies one line about the remembered choice into `out_buf`. Returns its length, 0 if there is none. */
int32_t loopy_glimmer_memory_choice(const char* state_path, char* out_buf, size_t out_len);

/**
 * Call with false when the app goes to the background, so that iOS may unwire the weights, and with true when
 * it is back. A reply does the latter by itself.
 */
void loopy_glimmer_set_active(LoopyGlimmerHandle* handle, bool active);

/** Releases all GPU buffers, Metal IO handles, and engine state. */
void loopy_glimmer_destroy(LoopyGlimmerHandle* handle);

/** Populates `out_stats` with current memory footprint and resident/streamed layer counts. */
void loopy_glimmer_info(const LoopyGlimmerHandle* handle, LoopyGlimmerStats* out_stats);

/**
 * Copies the startup kernel autotune summary string (if any) into `out_buf` (NUL-terminated).
 * Returns the length written, or 0 if no profile was recorded.
 */
int32_t loopy_glimmer_kernel_profile(const LoopyGlimmerHandle* handle, char* out_buf, size_t out_len);

/**
 * Describes how much of a long chat the next turn can take back without reading it again, and why it is
 * not more: low memory, a failed allocation or a memory warning. Same result as above.
 */
int32_t loopy_glimmer_ring_report(const LoopyGlimmerHandle* handle, char* out_buf, size_t out_len);

/**
 * Answers `prompt_utf8` as a new single-turn conversation, invoking `on_token` for each decoded UTF-8
 * chunk. `max_new_tokens` counts thinking and answer, and is capped to the context left after the
 * prompt. Returns 0 on success, non-zero on error.
 */
int32_t loopy_glimmer_generate(
    LoopyGlimmerHandle* handle,
    const char* prompt_utf8,
    uint32_t max_new_tokens,
    LoopyTokenCallback on_token,
    void* user_data,
    LoopyGlimmerStats* out_stats,
    char* err_buf,
    size_t err_buf_len
);

/**
 * Answers the last message of a conversation, oldest message first. The part of the context shared with the
 * previous call is reused. When the conversation outgrows the context, its oldest turns are left out. With
 * `shorten_long_messages`, the middle of a very long message may be left out instead.
 * The date in the system prompt is the local date of the first call; it stays until `loopy_glimmer_reset`,
 * which must be called before starting a different conversation. Otherwise like `loopy_glimmer_generate`.
 * Returns -5 when the message is too long and -6 when the GPU ran out of memory.
 */
int32_t loopy_glimmer_chat(
    LoopyGlimmerHandle* handle,
    const LoopyChatMessage* messages,
    size_t n_messages,
    uint32_t max_new_tokens,
    LoopyTokenCallback on_token,
    void* user_data,
    LoopyGlimmerStats* out_stats,
    char* err_buf,
    size_t err_buf_len
);

/**
 * Like loopy_glimmer_chat, with an optional synchronous check before opening the saved context and
 * between reads. Returning false abandons the restore and answers from the messages as usual.
 * Both callbacks receive the same user_data and must not call back into this handle.
 */
int32_t loopy_glimmer_chat_with_restore_check(
    LoopyGlimmerHandle* handle,
    const LoopyChatMessage* messages,
    size_t n_messages,
    uint32_t max_new_tokens,
    LoopyTokenCallback on_token,
    bool (*keep_restoring)(void* user_data),
    void* user_data,
    LoopyGlimmerStats* out_stats,
    char* err_buf,
    size_t err_buf_len
);

/**
 * Optional, after loading: runs the start of every conversation once. The first reply is faster, and a model
 * that does not fit fails here. Returns 0 on success, non-zero on error.
 */
int32_t loopy_glimmer_warm_up(LoopyGlimmerHandle* handle, char* err_buf, size_t err_buf_len);

/**
 * Measurements for the test report, taken once in the idle time after a reply (at most about 3 s of GPU
 * and storage work). Keeps the conversation. `loopy_glimmer_cancel` from another thread ends it at the
 * next command buffer. Returns 1 when everything was measured, 0 when it ended early.
 */
int32_t loopy_glimmer_probe(LoopyGlimmerHandle* handle);

/**
 * Writes all measurements so far as plain text into `out_buf` (NUL-terminated, cut to `out_len`): time
 * per target pass, memory, page-ins and the probes. Contains no chat text. Returns the full length, or 0
 * when measuring is off (it is on by default on iOS only, see `LOOPY_GLIMMER_DIAG`).
 */
size_t loopy_glimmer_diagnostics(const LoopyGlimmerHandle* handle, char* out_buf, size_t out_len);

/**
 * Starts a new conversation: forgets the messages and their KV cache. The system prompt stays in the KV cache
 * if it is still complete there, so that the first reply does not have to read it again. Also deletes the
 * context file.
 */
void loopy_glimmer_reset(LoopyGlimmerHandle* handle);

/**
 * Optional, after loading: keeps the KV cache of the conversation in the file `path`, so that a chat goes on
 * without being read again after the app was closed. The first `loopy_glimmer_chat` uses the file if it was
 * written by the same `app_version` with the same model and settings, is undamaged and belongs to these
 * messages. The roles and text of every message in the saved request must match, including dropped turns.
 * Later turns may be appended. Otherwise the messages are read as usual. Use a private directory and reserve
 * both `path` and `path.part` for this cache. Both can contain chat data. Changing paths discards any pending
 * save. NULL turns this off and leaves the file alone.
 */
void loopy_glimmer_set_context_file(LoopyGlimmerHandle* handle, const char* path, const char* app_version);

/**
 * Writes the context file after a `loopy_glimmer_chat`, about 44 KB per token up to 2,100 tokens and 13 KB per
 * token after that. Needs no GPU, so it may run in the background. The old file is kept until the new one is
 * complete. `keep_going` runs before writing the header (done = 0), between pieces of at most
 * 1 MiB, and before publishing the file (done = total). Returning false stops the save.
 * Returns 0 if saved, 1 if there is nothing new or useful to save or the disk is nearly full, 2 if stopped,
 * negative on error. Like all calls without "thread-safe" it must not run at the same time as another one.
 */
int32_t loopy_glimmer_save_context(LoopyGlimmerHandle* handle, LoopyProgressCallback keep_going, void* user_data);

/** Copies what happened to the context file last into `out_buf`, for a test report. Holds no part of the chat. */
void loopy_glimmer_context_report(const LoopyGlimmerHandle* handle, char* out_buf, size_t out_len);

/**
 * Thread-safe cancellation signal: aborts an in-flight prefill or decode pass at the next
 * command-buffer boundary (~20 ms on iOS) while keeping the existing KV cache intact.
 */
void loopy_glimmer_cancel(LoopyGlimmerHandle* handle);

/** Call from UIApplication.didReceiveMemoryWarningNotification to release caches and let iOS unwire the weights. */
void loopy_glimmer_memory_warning(LoopyGlimmerHandle* handle);

/**
 * Thread-safe: every handle gives back its longer context rings before its next pass, also while a prompt
 * or reply is running, which would otherwise go on taking memory until it is done. Call this first, then
 * loopy_glimmer_memory_warning once the handle is idle.
 */
void loopy_glimmer_signal_memory_warning(void);

/**
 * Thread-safe: call when ProcessInfo.processInfo.thermalState changes, even while a reply is running:
 * 0 = nominal, 1 = fair, 2 = serious, 3 = critical.
 */
void loopy_glimmer_set_thermal_state(LoopyGlimmerHandle* handle, uint32_t thermal_state);

/**
 * Thread-safe: call when the user or thermal governor changes reasoning effort, even while a reply is running:
 * 0 or 8 = Auto (low), 32 = Deep (medium), 256 = Max (high), 512 = Ultra (xhigh).
 */
void loopy_glimmer_set_reasoning_strength(LoopyGlimmerHandle* handle, uint32_t reasoning_strength);

#ifdef __cplusplus
}
#endif

#endif /* LOOPY_IOS_H */
