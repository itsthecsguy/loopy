//! C-ABI bindings for running Loopy's Muse Glimmer 1.5 Metal engine natively on iOS and macOS.

#![cfg(any(target_os = "macos", target_os = "ios"))]
#![allow(clippy::missing_safety_doc)]

use std::ffi::{c_char, c_void, CStr, CString};
use std::sync::Arc;

use loopy_core::GlimmerConfig;
use loopy_engine::glimmer::KernelChoice;
use loopy_engine::glimmer_memory_choice::{load_best, MemoryChoice, Setup, Setups, StepTime, MIN_AVAILABLE_BYTES};
use loopy_engine::glimmer_residency::gpu_limit;
use loopy_engine::{
    prebuild_glimmer_head_1b, GlimmerHeadMode, GlimmerMetalOptions, GlimmerRunStats, MetalGlimmerEngine,
};
use loopy_gguf::{
    glimmer_reasoning_strength, ChatMessage, ChatRole, GgufFile, LoopyPack, TokenStreamDecoder, Tokenizer,
    GLIMMER_DEFAULT_REASONING_STRENGTH,
};
use loopy_metal::{sysmem::MemSnapshot, MetalDevice};

mod prompt;
use prompt::ChatPrompt;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LoopyGlimmerConfig {
    pub ctx_len: u32,
    pub max_tok: u32,
    pub head_disk_refine: u8,
    pub kv_q8: u8,
    pub max_resident_mb: u32,
    pub resident_layers_override: i32,
    pub metallib_dir: *const c_char,
    pub pack_dir: *const c_char,
    pub reasoning_strength: u32,
    pub raw_prompt: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct LoopyGlimmerStats {
    pub device_bytes: u64,
    pub n_resident_layers: u32,
    pub n_streamed_layers: u32,
    pub kv_q8: u8,
    pub head_disk_refine: u8,
    pub packed_weights: u8,
    pub prompt_tokens: u32,
    pub generated_tokens: u32,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    pub cached_tokens: u32,
    pub finish_reason: u32,
    pub spec_tok_per_step: f64,
    pub avg_draft_ms: f64,
    pub avg_target_ms: f64,
    pub avg_verify_tokens: f64,
    pub avg_draft_head_ms: f64,
    pub avg_target_head_ms: f64,
    pub head_cache_misses: u32,
    pub selector_cache_misses: u32,
    pub hw_io_streaming: u8,
    pub target_res_ms: f64,
    pub target_io_ms: f64,
}

const FINISH_DONE: u32 = 0;
const FINISH_LENGTH: u32 = 1;
const FINISH_CANCELLED: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LoopyChatMessage {
    pub from_user: bool,
    pub text: *const c_char,
}

/// `(utf8_piece, is_reasoning, user_data)`; return `false` to stop generating.
pub type LoopyTokenCallback = Option<unsafe extern "C" fn(*const c_char, bool, *mut c_void) -> bool>;

pub struct LoopyGlimmerHandle {
    engine: MetalGlimmerEngine,
    prompt: ChatPrompt,
    /// First token of the batches prepared from the last visible answer, until the next Send.
    answer_prefill: Option<usize>,
    stop_ids: Vec<u32>,
    raw_prompt: bool,
    /// Lock-free cancellation flag checked at command-buffer chunk boundaries (~20 ms on iOS).
    cancel: Arc<std::sync::atomic::AtomicBool>,
    /// Memory state just before the model was loaded, for the test report.
    before_load: MemSnapshot,
}

impl LoopyGlimmerHandle {
    /// The start that all conversations share.
    fn start_ids(&self) -> Result<Vec<u32>, (i32, String)> {
        self.prompt.chat_ids(&[], false)
    }

    fn autotune(&mut self) {
        if cfg!(target_os = "ios") || std::env::var("LOOPY_GLIMMER_AUTOTUNE").as_deref() == Ok("1") {
            let _ = self.engine.autotune_small_batch_kernel();
        }
    }

    fn warm_up(&mut self, ids: &[u32]) -> Result<(), loopy_engine::EngineError> {
        self.answer_prefill = None;
        let engine = &mut self.engine;
        let run = engine.reset().and_then(|()| {
            let tok = engine.prefill(ids)?;
            // Warm up T=1 decode pipelines (gemv_wide, decode GQA flash attention, KV read) and
            // rewind the dummy step so the first user turn still reuses the system-prompt KV.
            if ids.len() < engine.options().ctx_len {
                let _ = engine.forward_slot(0, &[tok], GlimmerHeadMode::Last)?;
                engine.truncate(ids.len())?;
            }
            if engine.max_draft() > 0 {
                let _ = engine.draft(tok, engine.max_draft().min(7), 0.0)?;
            }
            Ok(())
        });
        if run.is_err() {
            let _ = engine.reset();
        }
        run
    }

    /// Empties the context except for the system prompt, which starts the next conversation too. After a
    /// long chat it is only kept if the sliding-window layers still hold all of it.
    fn new_chat(&mut self) {
        self.answer_prefill = None;
        self.prompt.new_chat();
        if let Ok(mut ids) = self.start_ids() {
            // `reuse_prefix` always leaves the last token to be read.
            ids.push(0);
            if self.engine.reuse_prefix(&ids).is_ok() {
                return;
            }
        }
        let _ = self.engine.reset();
    }

    /// Answers `ids`, reusing the part of the context they share with the previous call.
    unsafe fn run(
        &mut self,
        ids: &[u32],
        max_new_tokens: u32,
        on_token: LoopyTokenCallback,
        user_data: *mut c_void,
        out_stats: *mut LoopyGlimmerStats,
    ) -> Result<(), (i32, String)> {
        let ctx_len = self.engine.options().ctx_len;
        let room = ctx_len.saturating_sub(ids.len() + SPARE_TOKENS);
        if room == 0 {
            let msg = format!("prompt is {} tokens, too long for the {ctx_len}-token context", ids.len());
            return Err((-5, msg));
        }
        let limit = (max_new_tokens as usize).min(room);
        self.engine.diag_reply_begins();
        let res = self.run_inner(ids, limit, on_token, user_data, out_stats);
        // The flag was meant for this reply. From here on it stops the probes.
        self.cancel.store(false, std::sync::atomic::Ordering::Relaxed);
        self.engine.diag_replied();
        res.map_err(|e| {
            // A failed pass leaves the context half written.
            let _ = self.engine.reset();
            (error_code(&e), format!("generate failed: {e}"))
        })
    }

    unsafe fn run_inner(
        &mut self,
        ids: &[u32],
        limit: usize,
        on_token: LoopyTokenCallback,
        user_data: *mut c_void,
        out_stats: *mut LoopyGlimmerStats,
    ) -> Result<(), loopy_engine::EngineError> {
        let emit = |piece: Option<(String, bool)>| -> bool {
            let (Some(cb), Some((text, reasoning))) = (on_token, piece) else {
                return true;
            };
            match CString::new(text) {
                Ok(cs) => cb(cs.as_ptr(), reasoning, user_data),
                Err(_) => true,
            }
        };

        self.cancel.store(false, std::sync::atomic::Ordering::Relaxed);
        self.engine.set_active(true);
        let chunk = self.engine.options().max_tok;
        let mut cached = self.engine.reuse_prefix(ids)?;
        if let Some(start) = self.answer_prefill.take() {
            // A paste can cause fit to shorten the prepared answer in the middle of a batch.
            // Keep only whole batches after the original match, so Send uses the same kernels.
            let partial = cached.saturating_sub(start) % chunk;
            if partial != 0 {
                cached -= partial;
                self.engine.truncate(cached)?;
            }
        }
        self.engine.diag_prompt(ids.len(), cached);
        let mut rest = &ids[cached..];
        let t0 = std::time::Instant::now();
        let mut cancelled = !emit(Some((String::new(), false)))
            || self.cancel.load(std::sync::atomic::Ordering::Relaxed);
        while !cancelled && rest.len() > chunk {
            match self.engine.feed(&rest[..chunk]) {
                Ok(()) => {}
                Err(loopy_engine::EngineError::Cancelled) => {
                    cancelled = true;
                    break;
                }
                Err(e) => return Err(e),
            }
            rest = &rest[chunk..];
            cancelled = !emit(Some((String::new(), false)))
                || self.cancel.load(std::sync::atomic::Ordering::Relaxed);
        }
        let feed_secs = t0.elapsed().as_secs_f64();

        // On iOS (6-core A19 Pro), cap draft_len at 7 (n_block=8) so both DFlash-2 and target
        // stay on the RT=1 deferred-scale MMA path and halve disk-head / selector refinement rows.
        let draft_len = if cfg!(target_os = "ios") {
            self.engine.max_draft().min(7)
        } else {
            self.engine.max_draft()
        };
        let mut stats = GlimmerRunStats::default();
        let mut finish = FINISH_CANCELLED;
        if !cancelled {
            let mut reply = ReplyStream::new(&self.prompt.tokenizer, self.raw_prompt);
            match self.engine.generate_until(rest, limit, &self.stop_ids, draft_len, |tok| {
                let go_on = emit(reply.push(tok))
                    && !self.cancel.load(std::sync::atomic::Ordering::Relaxed);
                cancelled |= !go_on;
                go_on
            }) {
                Ok((tokens, st)) => {
                    emit(reply.finish());
                    stats = st;
                    if !cancelled {
                        let stopped = tokens.last().is_some_and(|t| self.stop_ids.contains(t));
                        finish = if stopped { FINISH_DONE } else { FINISH_LENGTH };
                    }
                }
                Err(loopy_engine::EngineError::Cancelled) => {
                    emit(reply.finish());
                    finish = FINISH_CANCELLED;
                }
                Err(e) => return Err(e),
            }
        }

        if !out_stats.is_null() {
            loopy_glimmer_info(self, out_stats);
            let st = &mut *out_stats;
            let prefill_secs = feed_secs + stats.prefill_secs;
            let decode_toks = stats.generated.saturating_sub(1);
            let spec_toks = stats.spec.accepted + stats.spec.steps;
            let plain_steps = decode_toks.saturating_sub(spec_toks);
            let total_steps = stats.spec.steps + plain_steps;
            st.prompt_tokens = ids.len() as u32;
            st.cached_tokens = cached as u32;
            st.generated_tokens = stats.generated as u32;
            st.finish_reason = finish;
            st.prefill_ms = prefill_secs * 1e3;
            st.decode_ms = stats.decode_secs * 1e3;
            st.prefill_tok_s = (ids.len() - cached) as f64 / prefill_secs.max(1e-9);
            st.decode_tok_s = stats.decode_tok_per_sec();
            st.spec_tok_per_step = if total_steps > 0 {
                decode_toks as f64 / total_steps as f64
            } else {
                0.0
            };
            st.avg_draft_ms = if stats.spec.steps > 0 {
                (stats.draft_secs * 1e3) / stats.spec.steps as f64
            } else {
                0.0
            };
            st.avg_target_ms = if total_steps > 0 {
                (stats.target_secs * 1e3) / total_steps as f64
            } else {
                0.0
            };
            st.avg_verify_tokens = if stats.spec.steps > 0 {
                stats.pass_tokens as f64 / stats.spec.steps as f64
            } else {
                0.0
            };
            st.avg_draft_head_ms = if stats.spec.steps > 0 {
                (stats.draft_head_secs * 1e3) / stats.spec.steps as f64
            } else {
                0.0
            };
            st.avg_target_head_ms = if total_steps > 0 {
                (stats.target_head_secs * 1e3) / total_steps as f64
            } else {
                0.0
            };
            st.head_cache_misses = stats.head_cache_misses.min(u32::MAX as usize) as u32;
            st.selector_cache_misses = stats.selector_cache_misses.min(u32::MAX as usize) as u32;
            st.target_res_ms = stats.target_res_ms;
            st.target_io_ms = stats.target_io_ms;
        }
        Ok(())
    }
}

/// -6 when the GPU ran out of memory, -4 for every other failure of the engine.
fn error_code(e: &loopy_engine::EngineError) -> i32 {
    if e.is_out_of_memory() { -6 } else { -4 }
}

/// A verify pass may run a full block past the last kept token.
const SPARE_TOKENS: usize = 16;

/// Turns the token stream of one assistant turn into `(text, is_reasoning)` pieces.
///
/// Streaming counterpart of `split_glimmer_response`: headers such as ` to=self` are consumed,
/// bodies addressed to `self` are reasoning, `user` and `commentary` bodies are the answer and
/// anything else is dropped. A reply without a `<|message|>` marker is delivered as the answer.
struct ReplyStream<'a> {
    start: Option<u32>,
    message: Option<u32>,
    ends: [Option<u32>; 2],
    decoder: TokenStreamDecoder<'a>,
    /// Text of the header being read, `None` inside a body.
    header: Option<String>,
    /// `Some(is_reasoning)` when the current body is delivered.
    body: Option<bool>,
    seen_message: bool,
}

impl<'a> ReplyStream<'a> {
    /// `raw` skips the header handling and delivers all text as the answer.
    fn new(tokenizer: &'a Tokenizer, raw: bool) -> Self {
        let id = |t: &str| if raw { None } else { tokenizer.token_to_id(t) };
        Self {
            start: id("<|start|>"),
            message: id("<|message|>"),
            ends: [id("<|eom|>"), id("<|eot|>")],
            decoder: tokenizer.stream_decoder(true),
            header: (!raw).then(String::new),
            body: raw.then_some(false),
            seen_message: raw,
        }
    }

    /// Text still held back by the UTF-8 decoder, for the body or header it belongs to.
    fn flush(&mut self) -> Option<(String, bool)> {
        let tail = self.decoder.finish();
        self.deliver(tail)
    }

    fn deliver(&mut self, text: String) -> Option<(String, bool)> {
        if let Some(h) = self.header.as_mut() {
            h.push_str(&text);
            return None;
        }
        self.body.filter(|_| !text.is_empty()).map(|reasoning| (text, reasoning))
    }

    fn push(&mut self, tok: u32) -> Option<(String, bool)> {
        let is = |id: Option<u32>| id == Some(tok);
        if is(self.message) {
            let tail = self.flush();
            let header = self.header.take().unwrap_or_default();
            let to = header.split_whitespace().find_map(|w| w.strip_prefix("to=")).unwrap_or("user");
            self.body = match to {
                "self" => Some(true),
                "user" | "commentary" => Some(false),
                _ => None,
            };
            self.seen_message = true;
            return tail;
        }
        if is(self.start) || is(self.ends[0]) || is(self.ends[1]) {
            let tail = self.flush();
            // Text before the first `<|message|>` is kept: it is the answer if none ever comes.
            if self.seen_message {
                self.header = Some(String::new());
                self.body = None;
            }
            return tail;
        }
        let text = self.decoder.push(tok);
        self.deliver(text)
    }

    fn finish(mut self) -> Option<(String, bool)> {
        let tail = self.flush();
        if self.seen_message {
            return tail;
        }
        self.header.take().filter(|h| !h.is_empty()).map(|h| (h, false))
    }
}

fn write_err(err_buf: *mut c_char, err_buf_len: usize, msg: &str) {
    if err_buf.is_null() || err_buf_len == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(err_buf_len - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), err_buf.cast::<u8>(), n);
        *err_buf.add(n) = 0;
    }
}

unsafe fn cstr_to_str<'a>(ptr: *const c_char) -> Option<&'a str> {
    if ptr.is_null() {
        return None;
    }
    CStr::from_ptr(ptr).to_str().ok()
}

#[no_mangle]
pub extern "C" fn loopy_glimmer_default_config() -> LoopyGlimmerConfig {
    LoopyGlimmerConfig {
        ctx_len: 4096,
        max_tok: 0,
        head_disk_refine: 1,
        kv_q8: 1,
        max_resident_mb: 0,
        resident_layers_override: -1,
        metallib_dir: std::ptr::null(),
        pack_dir: std::ptr::null(),
        reasoning_strength: 0,
        raw_prompt: 0,
    }
}

#[no_mangle]
pub extern "C" fn loopy_ios_available_memory_bytes() -> u64 {
    MetalDevice::system_default()
        .map(|d| d.available_memory_bytes() as u64)
        .unwrap_or(0)
}

/// `(done_bytes, total_bytes, user_data)`; return `false` to cancel. Called from several threads.
pub type LoopyProgressCallback = Option<unsafe extern "C" fn(u64, u64, *mut c_void) -> bool>;

/// Builds a lean `.lpack` (omitting CPU/disk-only tensors), pre-builds `.head1b` for target
/// models, and writes a slim GGUF at `slim_out_path` containing only metadata/tokenizer + the
/// CPU/disk-only tensors. Cuts on-device disk storage roughly in half (~18 GB -> ~9 GB) with
/// zero quality or speed loss.
#[no_mangle]
pub unsafe extern "C" fn loopy_glimmer_prepare_slim(
    model_path: *const c_char,
    pack_dir: *const c_char,
    slim_out_path: *const c_char,
    is_drafter: bool,
    on_progress: LoopyProgressCallback,
    user_data: *mut c_void,
    err_buf: *mut c_char,
    err_buf_len: usize,
) -> i32 {
    let (Some(mpath), Some(dir), Some(slim_path)) = (
        cstr_to_str(model_path),
        cstr_to_str(pack_dir),
        cstr_to_str(slim_out_path),
    ) else {
        write_err(err_buf, err_buf_len, "model_path, pack_dir or slim_out_path is null or invalid UTF-8");
        return -1;
    };
    let build = || -> Result<(), String> {
        let gguf = GgufFile::open(mpath).map_err(|e| format!("failed to open model: {e}"))?;
        let dir_path = std::path::Path::new(dir);
        let slim_p = std::path::Path::new(slim_path);
        let fp = LoopyPack::effective_fingerprint(&gguf);
        let fp_hex = LoopyPack::fingerprint_hex(&fp);
        let pack_out = dir_path.join(format!("{fp_hex}.lpack"));

        // Keep only tensors excluded from `.lpack` in `.slim.gguf` (zero duplication!).
        // All norms and `selector_hidden.weight` are already stored in the lean `.lpack`.
        let keep: &[&str] = if is_drafter {
            &["selector_predecessor.weight", "selector_successor.weight"]
        } else {
            &["token_embd.weight", "output.weight"]
        };
        let exclude: std::collections::HashSet<&str> = if is_drafter {
            ["selector_predecessor.weight", "selector_successor.weight"].into_iter().collect()
        } else {
            ["token_embd.weight", "output.weight"].into_iter().collect()
        };

        let pack_ready = LoopyPack::open(&pack_out).is_ok_and(|p| p.source_fingerprint() == fp);
        let user_data = user_data as usize;
        if !pack_ready {
            // Map pack building to 0..85% of total progress.
            LoopyPack::build_to_path_low_memory_excluding(&gguf, &pack_out, &exclude, &|done, total| {
                let scaled_total = total.max(1) * 100 / 85;
                on_progress.is_none_or(|cb| cb(done, scaled_total, user_data as *mut c_void))
            })
            .map_err(|e| format!("failed to pack model: {e}"))?;
        }
        if let Some(cb) = on_progress {
            if !cb(85, 100, user_data as *mut c_void) {
                return Err("cancelled".into());
            }
        }
        if !is_drafter {
            prebuild_glimmer_head_1b(&gguf, dir_path, fp)
                .map_err(|e| format!("failed to build 1-bit head cache: {e}"))?;
        }
        if let Some(cb) = on_progress {
            if !cb(92, 100, user_data as *mut c_void) {
                return Err("cancelled".into());
            }
        }
        if !slim_p.exists() || gguf.get_str("loopy.pack.fingerprint").is_none() {
            if is_drafter {
                // Drafter only reads `tokenizer.ggml.mask_token_id` (not the 12.5 MiB vocab/merges).
                // Keep exact Q8_0 selector tables so DFlash-2 draft acceptance is unaffected.
                gguf.write_slim_with_options(slim_p, keep, &fp_hex, DRAFTER_STRIP_KV, &[])
                    .map_err(|e| format!("failed to write slim drafter GGUF: {e}"))?;
            } else {
                gguf.write_slim(slim_p, keep, &fp_hex)
                    .map_err(|e| format!("failed to write slim GGUF: {e}"))?;
            }
        }
        if let Some(cb) = on_progress {
            let _ = cb(100, 100, user_data as *mut c_void);
        }
        Ok(())
    };
    match build() {
        Ok(()) => 0,
        Err(e) => {
            write_err(err_buf, err_buf_len, &e);
            -4
        }
    }
}

/// Writes the 32-character hex `.lpack` fingerprint of `gguf_path` into `out_hex` (NUL-terminated).
/// Returns 0 on success, non-zero if the file cannot be opened or `out_len < 33`.
#[no_mangle]
pub unsafe extern "C" fn loopy_glimmer_pack_fingerprint(
    gguf_path: *const c_char,
    out_hex: *mut c_char,
    out_len: usize,
) -> i32 {
    let Some(path) = cstr_to_str(gguf_path) else {
        return -1;
    };
    if out_hex.is_null() || out_len < 33 {
        return -2;
    }
    let Ok(gguf) = GgufFile::open(path) else {
        return -3;
    };
    let hex = LoopyPack::fingerprint_hex(&LoopyPack::effective_fingerprint(&gguf));
    write_err(out_hex, out_len, &hex);
    0
}

const DRAFTER_STRIP_KV: &[&str] = &[
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.merges",
    "tokenizer.ggml.token_type",
    "tokenizer.ggml.scores",
    "tokenizer.chat_template",
];

fn drafter_slim_needs_upgrade(gguf: &GgufFile) -> bool {
    gguf.tensor("selector_hidden.weight").is_some()
        || gguf.get_metadata("tokenizer.ggml.tokens").is_some()
}

/// Returns `true` when an existing slim GGUF + `.lpack` pair (e.g. from Build 4) needs in-place
/// migration (currently only stripping unused tokenizer KV / duplicated tensors from Build 4
/// drafter `.slim.gguf`).
#[no_mangle]
pub unsafe extern "C" fn loopy_glimmer_needs_migration(
    slim_path: *const c_char,
    pack_dir: *const c_char,
    is_drafter: bool,
) -> bool {
    let (Some(spath), Some(_dir)) = (cstr_to_str(slim_path), cstr_to_str(pack_dir)) else {
        return false;
    };
    if !is_drafter {
        return false;
    }
    let Ok(gguf) = GgufFile::open(spath) else {
        return false;
    };
    drafter_slim_needs_upgrade(&gguf)
}

/// Migrates an existing Build 4 drafter `.slim.gguf` in-place (strips unused 12.5 MiB tokenizer
/// arrays and duplicated `selector_hidden.weight`/norms while preserving exact Q8_0 selector
/// tables). No-op for target models or already-migrated files.
#[no_mangle]
pub unsafe extern "C" fn loopy_glimmer_migrate_slim(
    slim_path: *const c_char,
    pack_dir: *const c_char,
    is_drafter: bool,
    on_progress: LoopyProgressCallback,
    user_data: *mut c_void,
    err_buf: *mut c_char,
    err_buf_len: usize,
) -> i32 {
    let (Some(spath), Some(_dir)) = (cstr_to_str(slim_path), cstr_to_str(pack_dir)) else {
        write_err(err_buf, err_buf_len, "slim_path or pack_dir is null or invalid UTF-8");
        return -1;
    };
    let run = || -> Result<(), String> {
        let gguf = GgufFile::open(spath).map_err(|e| format!("failed to open slim GGUF: {e}"))?;
        let fp = LoopyPack::effective_fingerprint(&gguf);
        let fp_hex = LoopyPack::fingerprint_hex(&fp);
        let user_data = user_data as usize;

        if is_drafter && drafter_slim_needs_upgrade(&gguf) {
            if let Some(cb) = on_progress {
                if !cb(20, 100, user_data as *mut c_void) {
                    return Err("cancelled".into());
                }
            }
            let keep = ["selector_predecessor.weight", "selector_successor.weight"];
            gguf.write_slim_with_options(spath, &keep, &fp_hex, DRAFTER_STRIP_KV, &[])
                .map_err(|e| format!("failed to slim drafter GGUF: {e}"))?;
        }
        if let Some(cb) = on_progress {
            let _ = cb(100, 100, user_data as *mut c_void);
        }
        Ok(())
    };
    match run() {
        Ok(()) => 0,
        Err(e) => {
            write_err(err_buf, err_buf_len, &e);
            -4
        }
    }
}

/// Returns `true` when the engine has a DFlash-2 speculative drafter attached.
#[no_mangle]
pub unsafe extern "C" fn loopy_glimmer_has_drafter(handle: *const LoopyGlimmerHandle) -> bool {
    if handle.is_null() {
        return false;
    }
    (*handle).engine.drafter_config().is_some()
}

/// Builds the model's `.lpack` in `pack_dir` unless a matching one is already there.
#[no_mangle]
pub unsafe extern "C" fn loopy_glimmer_prepare(
    model_path: *const c_char,
    pack_dir: *const c_char,
    on_progress: LoopyProgressCallback,
    user_data: *mut c_void,
    err_buf: *mut c_char,
    err_buf_len: usize,
) -> i32 {
    let (Some(mpath), Some(dir)) = (cstr_to_str(model_path), cstr_to_str(pack_dir)) else {
        write_err(err_buf, err_buf_len, "model_path or pack_dir is null or invalid UTF-8");
        return -1;
    };
    let build = || -> Result<(), loopy_gguf::GgufError> {
        let gguf = GgufFile::open(mpath)?;
        let fp = LoopyPack::fingerprint_gguf(&gguf);
        let out = std::path::Path::new(dir).join(format!("{}.lpack", LoopyPack::fingerprint_hex(&fp)));
        if LoopyPack::open(&out).is_ok_and(|p| p.source_fingerprint() == fp) {
            return Ok(());
        }
        // The address is only handed back to the caller's callback.
        let user_data = user_data as usize;
        LoopyPack::build_to_path_low_memory(&gguf, &out, &|done, total| {
            on_progress.is_none_or(|cb| cb(done, total, user_data as *mut c_void))
        })
    };
    match build() {
        Ok(()) => 0,
        Err(e) => {
            write_err(err_buf, err_buf_len, &format!("failed to prepare the model: {e}"));
            -4
        }
    }
}

/// The opened files, from which engines with different layer counts can be made.
struct GlimmerFiles {
    device: MetalDevice,
    target: Arc<GgufFile>,
    drafter: Option<Arc<GgufFile>>,
    tokenizer: Arc<Tokenizer>,
    opts: GlimmerMetalOptions,
    cfg: LoopyGlimmerConfig,
    before_load: MemSnapshot,
}

impl GlimmerFiles {
    unsafe fn open(
        model_path: *const c_char,
        drafter_path: *const c_char,
        cfg: *const LoopyGlimmerConfig,
    ) -> Result<Self, String> {
        let before_load = MemSnapshot::now();
        let mpath = cstr_to_str(model_path).ok_or("model_path is null or invalid UTF-8")?;
        let dpath = cstr_to_str(drafter_path).filter(|s| !s.is_empty());
        let c = if cfg.is_null() {
            loopy_glimmer_default_config()
        } else {
            *cfg
        };

        if let Some(mdir) = cstr_to_str(c.metallib_dir).filter(|s| !s.is_empty()) {
            std::env::set_var("LOOPY_METALLIB_DIR", mdir);
        }
        if let Some(pdir) = cstr_to_str(c.pack_dir).filter(|s| !s.is_empty()) {
            std::env::set_var("LOOPY_PACK_DIR", pdir);
        }

        let device = MetalDevice::system_default().map_err(|e| format!("Metal init failed: {e}"))?;
        let target = GgufFile::open(mpath).map_err(|e| format!("failed to open model GGUF: {e}"))?;
        let tokenizer = Tokenizer::from_gguf(&target).map_err(|e| format!("failed to load tokenizer: {e}"))?;

        // `max_tok == 0` keeps the engine default, which drops to 128 in the memory-saving modes.
        let mut opts = GlimmerMetalOptions::from_env(if c.ctx_len > 0 { c.ctx_len as usize } else { 4096 });
        if c.max_tok > 0 {
            opts.max_tok = c.max_tok as usize;
        }
        opts.head_disk_refine = c.head_disk_refine != 0;
        opts.kv_q8 = c.kv_q8 != 0;
        // Every chat turn takes back the previous reply to drop its thinking. Without room for that in
        // the sliding-window rings, long chats are read again from the start.
        if std::env::var_os("LOOPY_GLIMMER_RING_ROLLBACK").is_none() {
            opts.ring_rollback = opts.ctx_len;
        }
        if c.max_resident_mb > 0 {
            opts.max_resident_bytes = Some((c.max_resident_mb as usize) << 20);
        }
        if c.resident_layers_override >= 0 {
            opts.resident_layers_override = Some(c.resident_layers_override as usize);
        }

        let drafter = match dpath {
            Some(dp) => {
                let g = GgufFile::open(dp).map_err(|e| format!("failed to open drafter GGUF: {e}"))?;
                Some(Arc::new(g))
            }
            None => None,
        };
        Ok(Self { device, target: Arc::new(target), drafter, tokenizer: Arc::new(tokenizer), opts, cfg: c, before_load })
    }

    fn load(&self, opts: GlimmerMetalOptions, drafter: bool) -> loopy_engine::Result<LoopyGlimmerHandle> {
        let (device, target) = (self.device.clone(), self.target.clone());
        let mut engine = match self.drafter.as_ref().filter(|_| drafter) {
            Some(d) => MetalGlimmerEngine::load_with_drafter(device, target, d.clone(), opts)?,
            None => MetalGlimmerEngine::load(device, target, opts, &[])?,
        };
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        engine.set_cancel_flag(Some(cancel.clone()));

        // `<|eom|>` only ends one message of the turn (reasoning), so it must not stop generation.
        let tokenizer = self.tokenizer.clone();
        let eom = tokenizer.token_to_id("<|eom|>");
        let mut stop_ids = tokenizer.stop_token_ids().to_vec();
        for &id in tokenizer.eog_token_ids() {
            if !stop_ids.contains(&id) {
                stop_ids.push(id);
            }
        }
        stop_ids.extend(tokenizer.token_to_id("<|eot|>").filter(|id| !stop_ids.contains(id)));
        stop_ids.retain(|&id| Some(id) != eom);

        let reasoning_strength = if self.cfg.reasoning_strength > 0 {
            self.cfg.reasoning_strength
        } else {
            glimmer_reasoning_strength("low").unwrap_or(GLIMMER_DEFAULT_REASONING_STRENGTH)
        };
        Ok(LoopyGlimmerHandle {
            engine,
            prompt: ChatPrompt::new(tokenizer, reasoning_strength),
            answer_prefill: None,
            stop_ids,
            raw_prompt: self.cfg.raw_prompt != 0,
            cancel,
            before_load: self.before_load,
        })
    }

    /// The setup a stored memory choice is valid for. The number goes up when the engine's memory use changes.
    fn choice_key(&self) -> String {
        let fp = |g: &GgufFile| LoopyPack::fingerprint_hex(&LoopyPack::effective_fingerprint(g));
        format!(
            "1/{}/{}/{}/{}",
            self.device.name(),
            gpu_limit(&self.device) >> 20,
            fp(&self.target),
            self.drafter.as_ref().map_or_else(String::new, |d| fp(d)),
        )
    }

    fn load_measured(
        &self,
        state: &std::path::Path,
        may_measure: bool,
        on_trial: &mut dyn FnMut(),
    ) -> Result<LoopyGlimmerHandle, String> {
        let failed = |e| format!("failed to initialize Glimmer engine: {e}");
        let all = GlimmerConfig::from_gguf(&self.target).map_err(|e| failed(e.into()))?.n_layers;
        // Without a drafter there is nothing to choose.
        let base = if self.drafter.is_some() { self.opts.resident_layers_override } else { None };
        let base = base.unwrap_or(all).min(all);
        let mut choice = MemoryChoice::load(state, &self.choice_key(), base);
        let enough_memory = self.device.available_memory_bytes() >= MIN_AVAILABLE_BYTES;
        let mut setups = PhoneSetups { files: self, state, on_trial, kernel: None };
        let h = load_best(&mut choice, all, enough_memory, may_measure, &mut setups).map_err(failed)?;
        // Counts everything since before the first engine, the trial included.
        h.engine.diag_loaded(h.before_load);
        Ok(h)
    }
}

struct PhoneSetups<'a> {
    files: &'a GlimmerFiles,
    state: &'a std::path::Path,
    on_trial: &'a mut dyn FnMut(),
    /// What the first engine found out. Saves time, and both setups are timed with the same kernel.
    kernel: Option<KernelChoice>,
}

impl Setups for PhoneSetups<'_> {
    type Engine = LoopyGlimmerHandle;

    fn load(&mut self, setup: Setup) -> loopy_engine::Result<LoopyGlimmerHandle> {
        let mut opts = self.files.opts.clone();
        opts.resident_layers_override = Some(setup.layers);
        opts.kernels = self.kernel.clone();
        let mut h = self.files.load(opts, setup.drafter)?;
        if self.kernel.is_none() {
            h.autotune();
            self.kernel = Some(h.engine.kernel_choice());
        }
        let ids = h.start_ids().map_err(|(_, e)| loopy_engine::EngineError::InvalidArgument(e))?;
        h.warm_up(&ids)?;
        Ok(h)
    }

    fn worth_trying(&self, small: &LoopyGlimmerHandle) -> bool {
        small.engine.all_layers_worth_trying()
    }

    fn trial_begins(&mut self) {
        (self.on_trial)();
    }

    fn measure(&mut self, h: &mut LoopyGlimmerHandle) -> loopy_engine::Result<StepTime> {
        h.engine.measure_step()
    }

    fn save(&mut self, choice: &MemoryChoice) -> bool {
        choice.save(self.state).is_ok()
    }
}

fn handle_or_null(
    res: Result<LoopyGlimmerHandle, String>,
    err_buf: *mut c_char,
    err_buf_len: usize,
) -> *mut LoopyGlimmerHandle {
    match res {
        Ok(h) => Box::into_raw(Box::new(h)),
        Err(e) => {
            write_err(err_buf, err_buf_len, &e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn loopy_glimmer_create(
    model_path: *const c_char,
    drafter_path: *const c_char,
    cfg: *const LoopyGlimmerConfig,
    err_buf: *mut c_char,
    err_buf_len: usize,
) -> *mut LoopyGlimmerHandle {
    let res = GlimmerFiles::open(model_path, drafter_path, cfg).and_then(|f| {
        f.load(f.opts.clone(), true).map_err(|e| format!("failed to initialize Glimmer engine: {e}"))
    });
    handle_or_null(res, err_buf, err_buf_len)
}

/// `(user_data)`; the one-time measurement of `loopy_glimmer_create_measured` starts.
pub type LoopyTrialCallback = Option<unsafe extern "C" fn(*mut c_void)>;

/// `loopy_glimmer_create` and `loopy_glimmer_warm_up` with the faster of `cfg.resident_layers_override`
/// and all layers in RAM, as measured on this device and remembered in the file `state_path`.
#[no_mangle]
pub unsafe extern "C" fn loopy_glimmer_create_measured(
    model_path: *const c_char,
    drafter_path: *const c_char,
    cfg: *const LoopyGlimmerConfig,
    state_path: *const c_char,
    may_measure: bool,
    on_trial: LoopyTrialCallback,
    user_data: *mut c_void,
    err_buf: *mut c_char,
    err_buf_len: usize,
) -> *mut LoopyGlimmerHandle {
    let res = cstr_to_str(state_path)
        .ok_or_else(|| "state_path is null or invalid UTF-8".to_string())
        .and_then(|state| {
            let mut on_trial = || {
                if let Some(cb) = on_trial {
                    cb(user_data);
                }
            };
            GlimmerFiles::open(model_path, drafter_path, cfg)?.load_measured(state.as_ref(), may_measure, &mut on_trial)
        });
    handle_or_null(res, err_buf, err_buf_len)
}

/// Call after the system closed the app or a call returned -6. Returns true if more than the safe number
/// of layers was in RAM: this is now ruled out, and `loopy_glimmer_create_measured` uses the safe setup.
#[no_mangle]
pub unsafe extern "C" fn loopy_glimmer_memory_step_down(state_path: *const c_char) -> bool {
    cstr_to_str(state_path).is_some_and(|p| MemoryChoice::step_down(p.as_ref()))
}

/// Call after every reply. `hot` says that heat or low power mode may have slowed it down. Returns true if
/// all layers in RAM were clearly slower than the safe setup several times in a row: the next load uses
/// the safe one.
#[no_mangle]
pub unsafe extern "C" fn loopy_glimmer_note_reply(
    handle: *mut LoopyGlimmerHandle,
    state_path: *const c_char,
    hot: bool,
) -> bool {
    let (false, Some(path)) = (handle.is_null(), cstr_to_str(state_path)) else { return false };
    let engine = &mut (*handle).engine;
    let layers = engine.n_resident_layers();
    engine.take_verify_median_ms().is_some_and(|ms| MemoryChoice::note_reply(path.as_ref(), layers, ms, hot))
}

/// Copies one line about the stored choice into `out_buf` and returns its length, 0 if there is none.
#[no_mangle]
pub unsafe extern "C" fn loopy_glimmer_memory_choice(
    state_path: *const c_char,
    out_buf: *mut c_char,
    out_len: usize,
) -> i32 {
    let Some(choice) = cstr_to_str(state_path).and_then(|p| MemoryChoice::read(p.as_ref())) else {
        return 0;
    };
    let text = choice.summary();
    if out_buf.is_null() || out_len == 0 {
        return 0;
    }
    write_err(out_buf, out_len, &text);
    text.len().min(out_len - 1) as i32
}

/// Call with false when the app goes to the background and with true when it is back.
#[no_mangle]
pub unsafe extern "C" fn loopy_glimmer_set_active(handle: *mut LoopyGlimmerHandle, active: bool) {
    if !handle.is_null() {
        (*handle).engine.set_active(active);
    }
}

#[no_mangle]
pub unsafe extern "C" fn loopy_glimmer_destroy(handle: *mut LoopyGlimmerHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

#[no_mangle]
pub unsafe extern "C" fn loopy_glimmer_info(
    handle: *const LoopyGlimmerHandle,
    out_stats: *mut LoopyGlimmerStats,
) {
    if handle.is_null() || out_stats.is_null() {
        return;
    }
    let h = &*handle;
    let st = &mut *out_stats;
    st.device_bytes = h.engine.device_bytes().unwrap_or(0);
    st.n_resident_layers = h.engine.n_resident_layers() as u32;
    st.n_streamed_layers = h.engine.n_streamed_layers() as u32;
    st.kv_q8 = u8::from(h.engine.kv_q8_enabled());
    st.head_disk_refine = u8::from(h.engine.head_disk_refine_enabled());
    st.packed_weights = u8::from(h.engine.packed_weights());
    st.hw_io_streaming = u8::from(h.engine.hw_io_streaming());
}

#[no_mangle]
pub unsafe extern "C" fn loopy_glimmer_kernel_profile(
    handle: *const LoopyGlimmerHandle,
    out_buf: *mut c_char,
    out_len: usize,
) -> i32 {
    if handle.is_null() || out_buf.is_null() || out_len == 0 {
        return 0;
    }
    let prof = (*handle).engine.kernel_profile();
    if prof.is_empty() {
        *out_buf = 0;
        return 0;
    }
    write_err(out_buf, out_len, prof);
    prof.len().min(out_len.saturating_sub(1)) as i32
}

#[no_mangle]
pub unsafe extern "C" fn loopy_glimmer_generate(
    handle: *mut LoopyGlimmerHandle,
    prompt_utf8: *const c_char,
    max_new_tokens: u32,
    on_token: LoopyTokenCallback,
    user_data: *mut c_void,
    out_stats: *mut LoopyGlimmerStats,
    err_buf: *mut c_char,
    err_buf_len: usize,
) -> i32 {
    if handle.is_null() {
        write_err(err_buf, err_buf_len, "handle is null");
        return -1;
    }
    let Some(prompt_str) = cstr_to_str(prompt_utf8) else {
        write_err(err_buf, err_buf_len, "prompt_utf8 is null or invalid UTF-8");
        return -2;
    };
    let h = &mut *handle;
    let ids = if h.raw_prompt {
        h.prompt.encode(prompt_str)
    } else {
        h.prompt.chat_ids(&[ChatMessage::user(prompt_str)], true)
    };
    // Every call is a complete conversation, so start from an empty KV cache.
    let res = ids.and_then(|ids| {
        h.engine.reset().map_err(|e| (-4, format!("reset failed: {e}")))?;
        h.run(&ids, max_new_tokens, on_token, user_data, out_stats)
    });
    finish_call(res, err_buf, err_buf_len)
}

fn finish_call(res: Result<(), (i32, String)>, err_buf: *mut c_char, err_buf_len: usize) -> i32 {
    match res {
        Ok(()) => 0,
        Err((code, msg)) => {
            write_err(err_buf, err_buf_len, &msg);
            code
        }
    }
}

/// Runs the start of every conversation once, so that problems show up now and the first reply is faster.
#[no_mangle]
pub unsafe extern "C" fn loopy_glimmer_warm_up(
    handle: *mut LoopyGlimmerHandle,
    err_buf: *mut c_char,
    err_buf_len: usize,
) -> i32 {
    if handle.is_null() {
        write_err(err_buf, err_buf_len, "handle is null");
        return -1;
    }
    let h = &mut *handle;
    h.autotune();
    let res = h.start_ids().and_then(|ids| {
        h.warm_up(&ids).map_err(|e| (error_code(&e), format!("warm-up failed: {e}")))
    });
    h.engine.diag_loaded(h.before_load);
    finish_call(res, err_buf, err_buf_len)
}

#[no_mangle]
pub unsafe extern "C" fn loopy_glimmer_chat(
    handle: *mut LoopyGlimmerHandle,
    messages: *const LoopyChatMessage,
    n_messages: usize,
    max_new_tokens: u32,
    on_token: LoopyTokenCallback,
    user_data: *mut c_void,
    out_stats: *mut LoopyGlimmerStats,
    err_buf: *mut c_char,
    err_buf_len: usize,
) -> i32 {
    if handle.is_null() || messages.is_null() || n_messages == 0 {
        write_err(err_buf, err_buf_len, "handle or messages missing");
        return -1;
    }
    let Some(chat) = chat_messages(std::slice::from_raw_parts(messages, n_messages)) else {
        write_err(err_buf, err_buf_len, "message text is null or invalid UTF-8");
        return -2;
    };
    let h = &mut *handle;
    let res = h
        .prompt
        .fit(&chat, h.engine.options().ctx_len)
        .and_then(|ids| h.run(&ids, max_new_tokens, on_token, user_data, out_stats));
    finish_call(res, err_buf, err_buf_len)
}

unsafe fn chat_messages(messages: &[LoopyChatMessage]) -> Option<Vec<(ChatRole, &str)>> {
    messages.iter().map(|m| {
        let role = if m.from_user { ChatRole::User } else { ChatRole::Assistant };
        Some((role, cstr_to_str(m.text)?))
    }).collect()
}

/// Optional idle work after a reply. The only result kept is ordinary KV history. On send,
/// `run_inner` checks the common token prefix and ring coverage against the real `fit` result.
#[no_mangle]
pub unsafe extern "C" fn loopy_glimmer_read_ahead(
    handle: *mut LoopyGlimmerHandle,
    messages: *const LoopyChatMessage,
    n_messages: usize,
) -> usize {
    if handle.is_null() || messages.is_null() || !(2..=1024).contains(&n_messages) {
        return 0;
    }
    // Don't clear a cancellation that arrived while waiting for the engine queue.
    let cancel = &(*handle).cancel;
    let stopped = || cancel.load(std::sync::atomic::Ordering::Relaxed);
    let engine = &mut (*handle).engine;
    let capacity = engine.idle_prefill_capacity();
    if capacity == 0 || stopped() || (*handle).answer_prefill.is_some() {
        return 0;
    }
    let Some(chat) = chat_messages(std::slice::from_raw_parts(messages, n_messages)) else { return 0 };
    if chat.iter().map(|(_, s)| s.len()).sum::<usize>() > 64 * 1024 {
        return 0;
    }
    let Some(plan) = (*handle).prompt.read_ahead_prefix(chat, engine.options().ctx_len) else { return 0 };
    let ids = plan.ids;
    let chunk = engine.options().max_tok;
    let cached = engine.reusable_prefix_len(&ids);
    let mut end = ids.len().min(capacity);
    if let Some(start) = plan.answer_start {
        // Skip a stale conversation and bound wasted work if typing is abandoned.
        if cached < start {
            return 0;
        }
        end = end.min(cached + 512);
    }
    // Check cancellation after comparing the tokens and rings, just before discarding any KV.
    // A broken ring or less than one batch of new work can wait for Send.
    if cached == 0 || end.saturating_sub(cached) < chunk || stopped() {
        return 0;
    }
    if engine.truncate(cached).is_err() {
        return 0;
    }
    // Keep the same batch boundaries (and kernels) as a normal send, even after cancellation.
    let start = std::time::Instant::now();
    for batch in ids[cached..end].chunks_exact(chunk) {
        if stopped() || start.elapsed().as_secs() >= 15 {
            break;
        }
        match engine.feed(batch) {
            Ok(()) => {}
            Err(loopy_engine::EngineError::Cancelled) => break,
            Err(_) => {
                let _ = engine.reset();
                return 0;
            }
        }
    }
    let read = engine.seq_len() - cached;
    if read > 0 && plan.answer_start.is_some() {
        (*handle).answer_prefill = Some(cached);
    }
    read
}

/// Runs the one-off probes for the test report. Returns 1 when all ran, 0 when `loopy_glimmer_cancel`
/// or the time limit ended them early.
#[no_mangle]
pub unsafe extern "C" fn loopy_glimmer_probe(handle: *mut LoopyGlimmerHandle) -> i32 {
    if handle.is_null() {
        return 0;
    }
    i32::from((*handle).engine.diag_probe(PROBE_BUDGET))
}

/// Limit for all probes together. The last step may run a little past it.
const PROBE_BUDGET: std::time::Duration = std::time::Duration::from_millis(2700);

/// Writes the measurements for the test report into `out_buf` (NUL-terminated) and returns their
/// full length, 0 when measuring is off.
#[no_mangle]
pub unsafe extern "C" fn loopy_glimmer_diagnostics(
    handle: *const LoopyGlimmerHandle,
    out_buf: *mut c_char,
    out_len: usize,
) -> usize {
    if handle.is_null() {
        return 0;
    }
    let text = (*handle).engine.diag_report();
    write_err(out_buf, out_len, &text);
    text.len()
}

#[no_mangle]
pub unsafe extern "C" fn loopy_glimmer_reset(handle: *mut LoopyGlimmerHandle) {
    if !handle.is_null() {
        (*handle).new_chat();
    }
}

#[no_mangle]
pub unsafe extern "C" fn loopy_glimmer_cancel(handle: *mut LoopyGlimmerHandle) {
    if !handle.is_null() {
        (*handle).cancel.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

#[no_mangle]
pub unsafe extern "C" fn loopy_glimmer_memory_warning(handle: *mut LoopyGlimmerHandle) {
    if !handle.is_null() {
        (*handle).engine.handle_memory_warning();
    }
}

#[no_mangle]
pub unsafe extern "C" fn loopy_glimmer_set_thermal_state(
    handle: *mut LoopyGlimmerHandle,
    thermal_state: u32,
) {
    if !handle.is_null() {
        (*handle).engine.set_thermal_level(thermal_state);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `LoopyGlimmerConfig::pack_dir` ends up in an environment variable, which all tests share.
    static PACK_DIR: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn reply(raw: &str, raw_mode: bool) -> (String, String) {
        let gguf = GgufFile::from_bytes(build_mini_glimmer_gguf(&MiniGlimmerSpec::default())).unwrap();
        let tok = Tokenizer::from_gguf(&gguf).unwrap();
        let mut stream = ReplyStream::new(&tok, raw_mode);
        let (mut reasoning, mut answer) = (String::new(), String::new());
        let mut put = |p: Option<(String, bool)>| {
            if let Some((t, r)) = p {
                if r { reasoning.push_str(&t) } else { answer.push_str(&t) }
            }
        };
        for id in tok.encode(raw, false).unwrap() {
            put(stream.push(id));
        }
        put(stream.finish());
        (reasoning, answer)
    }

    #[test]
    fn reply_stream_matches_split_glimmer_response() {
        for raw in [
            " to=self<|message|>think<|eom|><|start|>assistant to=user<|message|>h\u{e9}llo \u{1f600}<|eot|>",
            " to=self<|message|>cut off",
            "<|eom|><|start|>assistant to=user<|message|>code<|eot|>",
            " to=commentary<|message|>working. <|eom|><|start|>assistant to=user<|message|>done",
            " to=browser<|message|>hidden<|eom|><|start|>assistant to=user<|message|>shown",
            "plain text",
        ] {
            assert_eq!(reply(raw, false), loopy_gguf::split_glimmer_response(raw), "{raw}");
        }
        assert_eq!(reply(" to=self<|message|>x", true), (String::new(), " to=selfx".to_string()));
    }
    use loopy_gguf::synthetic::{
        build_mini_dflash2_gguf, build_mini_glimmer_gguf, MiniDFlash2Spec, MiniGlimmerSpec,
    };
    use std::io::Write;

    #[test]
    fn ffi_c_abi_roundtrip_with_ios_mode() {
        let model_path =
            std::env::temp_dir().join(format!("loopy_ffi_target_{}.gguf", std::process::id()));
        let draft_path =
            std::env::temp_dir().join(format!("loopy_ffi_draft_{}.gguf", std::process::id()));
        std::fs::File::create(&model_path)
            .unwrap()
            .write_all(&build_mini_glimmer_gguf(&MiniGlimmerSpec::default()))
            .unwrap();
        std::fs::File::create(&draft_path)
            .unwrap()
            .write_all(&build_mini_dflash2_gguf(&MiniDFlash2Spec::default()))
            .unwrap();

        let m_c = CString::new(model_path.to_str().unwrap()).unwrap();
        let d_c = CString::new(draft_path.to_str().unwrap()).unwrap();
        let mut cfg = loopy_glimmer_default_config();
        cfg.ctx_len = 128;
        cfg.raw_prompt = 1;
        cfg.max_tok = 64;
        cfg.resident_layers_override = 4;
        let mut err = [0 as c_char; 512];

        unsafe {
            assert!(loopy_ios_available_memory_bytes() > 0);
            let h = loopy_glimmer_create(m_c.as_ptr(), d_c.as_ptr(), &cfg, err.as_mut_ptr(), err.len());
            assert!(
                !h.is_null(),
                "loopy_glimmer_create failed: {}",
                CStr::from_ptr(err.as_ptr()).to_string_lossy()
            );

            let mut info = LoopyGlimmerStats::default();
            loopy_glimmer_info(h, &mut info);
            assert_eq!(info.n_resident_layers, 4);
            assert_eq!(info.n_streamed_layers, 4);
            assert_eq!(info.kv_q8, 1);
            assert_eq!(info.head_disk_refine, 1);
            assert!(info.device_bytes > 0);

            extern "C" fn collect(piece: *const c_char, _reasoning: bool, ud: *mut c_void) -> bool {
                unsafe {
                    let s = &mut *(ud as *mut String);
                    s.push_str(&CStr::from_ptr(piece).to_string_lossy());
                }
                true
            }
            let mut out = String::new();
            let prompt = CString::new("Hello iPhone!").unwrap();
            let mut stats = LoopyGlimmerStats::default();
            let rc = loopy_glimmer_generate(
                h,
                prompt.as_ptr(),
                8,
                Some(collect),
                (&mut out as *mut String).cast::<c_void>(),
                &mut stats,
                err.as_mut_ptr(),
                err.len(),
            );
            assert_eq!(rc, 0, "generate error: {}", CStr::from_ptr(err.as_ptr()).to_string_lossy());
            assert_eq!(stats.generated_tokens, 8);
            assert!(stats.spec_tok_per_step >= 1.0, "expected spec_tok_per_step >= 1.0, got {}", stats.spec_tok_per_step);
            assert!(stats.avg_draft_ms > 0.0, "expected avg_draft_ms > 0.0, got {}", stats.avg_draft_ms);
            assert!(stats.avg_target_ms > 0.0, "expected avg_target_ms > 0.0, got {}", stats.avg_target_ms);

            let first = std::mem::take(&mut out);
            let rc = loopy_glimmer_generate(
                h,
                prompt.as_ptr(),
                8,
                Some(collect),
                (&mut out as *mut String).cast::<c_void>(),
                &mut stats,
                err.as_mut_ptr(),
                err.len(),
            );
            assert_eq!(rc, 0);
            assert_eq!(out, first, "a second call must start from an empty context");

            loopy_glimmer_memory_warning(h);
            loopy_glimmer_set_thermal_state(h, 2);
            loopy_glimmer_reset(h);
            loopy_glimmer_destroy(h);
        }

        let _ = std::fs::remove_file(&model_path);
        let _ = std::fs::remove_file(&draft_path);
    }

    #[test]
    fn diagnostics_add_up_and_probes_keep_the_conversation() {
        std::env::set_var("LOOPY_GLIMMER_DIAG", "1");
        let tmp = |tag: &str| std::env::temp_dir().join(format!("loopy_ffi_diag_{tag}_{}.gguf", std::process::id()));
        let (model, draft) = (tmp("target"), tmp("draft"));
        std::fs::write(&model, build_mini_glimmer_gguf(&MiniGlimmerSpec::default())).unwrap();
        std::fs::write(&draft, build_mini_dflash2_gguf(&MiniDFlash2Spec::default())).unwrap();
        let c_path = |p: &std::path::Path| CString::new(p.to_str().unwrap()).unwrap();
        let mut cfg = loopy_glimmer_default_config();
        cfg.ctx_len = 1024;
        cfg.resident_layers_override = 4;
        let mut err = [0 as c_char; 512];

        extern "C" fn collect(piece: *const c_char, _: bool, ud: *mut c_void) -> bool {
            unsafe { (*(ud as *mut String)).push_str(&CStr::from_ptr(piece).to_string_lossy()) };
            true
        }
        unsafe fn report(h: *const LoopyGlimmerHandle) -> String {
            let mut buf = [0 as c_char; 8192];
            let n = loopy_glimmer_diagnostics(h, buf.as_mut_ptr(), buf.len());
            let text = CStr::from_ptr(buf.as_ptr()).to_str().unwrap().to_string();
            assert_eq!(text.len(), n);
            text
        }

        unsafe {
            let (m, d) = (c_path(&model), c_path(&draft));
            let h = loopy_glimmer_create(m.as_ptr(), d.as_ptr(), &cfg, err.as_mut_ptr(), err.len());
            assert!(!h.is_null(), "{}", CStr::from_ptr(err.as_ptr()).to_string_lossy());
            assert_eq!(loopy_glimmer_warm_up(h, err.as_mut_ptr(), err.len()), 0);
            assert!(report(h).contains("Probes: not run yet"));

            let mut chat = |turns: &[&str]| {
                let texts: Vec<CString> = turns.iter().map(|t| CString::new(*t).unwrap()).collect();
                let msgs: Vec<_> = texts
                    .iter()
                    .enumerate()
                    .map(|(i, t)| LoopyChatMessage { from_user: i % 2 == 0, text: t.as_ptr() })
                    .collect();
                let (mut out, mut st) = (String::new(), LoopyGlimmerStats::default());
                let ud = (&mut out as *mut String).cast::<c_void>();
                let rc = loopy_glimmer_chat(h, msgs.as_ptr(), msgs.len(), 24, Some(collect), ud, &mut st, err.as_mut_ptr(), err.len());
                assert_eq!(rc, 0);
                out
            };
            let turns = ["secretword", "two", "three"];
            chat(&turns[..1]);
            let expected = chat(&turns);
            loopy_glimmer_reset(h);
            chat(&turns[..1]);

            // A cancel ends the probes, but does not touch the next reply.
            loopy_glimmer_cancel(h);
            assert_eq!(loopy_glimmer_probe(h), 0);
            assert!(report(h).contains("Probes: stopped"));
            let len = (*h).engine.seq_len();
            (*h).cancel.store(false, std::sync::atomic::Ordering::Relaxed);
            assert_eq!(loopy_glimmer_probe(h), 1, "{}", report(h));
            assert_eq!((*h).engine.seq_len(), len);
            assert_eq!(chat(&turns), expected, "probes must not change the next reply");

            let text = report(h);
            for part in [" T>1 (", "GPU memory", "T>1 slowest", "after load", "after reply 3 (", " prompt tokens, ", " reused, KV ring ", "Traced pass", "Storage", "Probes: done"] {
                assert!(text.contains(part), "{part} missing in\n{text}");
            }
            assert!(!text.contains("secretword"));
            for line in text.lines().filter(|l| l.contains(" = gpu ")) {
                let (wall, parts) = line.split(';').next().unwrap().split_once(" = ").unwrap();
                let last_number = |s: &str| s.split(' ').next_back().unwrap().parse::<f64>().unwrap();
                let sum: f64 = parts.split(" + ").map(last_number).sum();
                assert!((sum - last_number(wall)).abs() < 0.6, "{line}");
            }
            loopy_glimmer_destroy(h);
        }
        let _ = std::fs::remove_file(&model);
        let _ = std::fs::remove_file(&draft);
    }

    #[test]
    fn measured_create_remembers_and_steps_down() {
        let dir = std::env::temp_dir().join(format!("loopy_ffi_measured_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = |name: &str| dir.join(name);
        std::fs::write(file("t.gguf"), build_mini_glimmer_gguf(&MiniGlimmerSpec::default())).unwrap();
        std::fs::write(file("d.gguf"), build_mini_dflash2_gguf(&MiniDFlash2Spec::default())).unwrap();
        let c = |name: &str| CString::new(file(name).to_str().unwrap()).unwrap();
        let (model, drafter, state) = (c("t.gguf"), c("d.gguf"), c("choice.json"));
        let mut cfg = loopy_glimmer_default_config();
        cfg.ctx_len = 2048;
        cfg.resident_layers_override = 4;
        let mut err = [0 as c_char; 512];
        std::env::set_var("LOOPY_GLIMMER_DIAG", "1");

        extern "C" fn count(ud: *mut c_void) {
            unsafe { *(ud as *mut u32) += 1 };
        }
        let mut trials = 0u32;
        // Of the first load, which measures nothing.
        let mut warm_up_passes = None;
        // Loads, answers one message and returns the layers in RAM and the answer.
        let mut load = |drafter: Option<&CStr>, may_measure: bool, trials: &mut u32| unsafe {
            let h = loopy_glimmer_create_measured(
                model.as_ptr(),
                drafter.map_or(std::ptr::null(), CStr::as_ptr),
                &cfg,
                state.as_ptr(),
                may_measure,
                Some(count),
                (trials as *mut u32).cast::<c_void>(),
                err.as_mut_ptr(),
                err.len(),
            );
            assert!(!h.is_null(), "{}", CStr::from_ptr(err.as_ptr()).to_string_lossy());
            assert!((*h).engine.seq_len() > 0, "must be warmed up");
            let report = (*h).engine.diag_report();
            let passes = report.split("T>1 (").nth(1).and_then(|r| r.split(')').next()).unwrap().to_owned();
            assert_eq!(*warm_up_passes.get_or_insert(passes.clone()), passes, "trial passes must not count:\n{report}");
            for part in ["before load", "after load", "Probes: not run yet"] {
                assert!(report.contains(part), "{part} missing in\n{report}");
            }
            // In the background and back, with and without the call for coming back.
            loopy_glimmer_set_active(h, false);
            loopy_glimmer_set_active(h, true);
            loopy_glimmer_memory_warning(h);
            extern "C" fn collect(piece: *const c_char, _: bool, ud: *mut c_void) -> bool {
                unsafe { (*(ud as *mut String)).push_str(&CStr::from_ptr(piece).to_string_lossy()) };
                true
            }
            let (text, mut out) = (CString::new("one").unwrap(), String::new());
            let msg = LoopyChatMessage { from_user: true, text: text.as_ptr() };
            let ud = (&mut out as *mut String).cast::<c_void>();
            let mut st = LoopyGlimmerStats::default();
            let rc = loopy_glimmer_chat(h, &msg, 1, 16, Some(collect), ud, &mut st, err.as_mut_ptr(), err.len());
            assert_eq!(rc, 0, "{}", CStr::from_ptr(err.as_ptr()).to_string_lossy());
            // Far fewer passes than a verdict needs.
            assert!(!loopy_glimmer_note_reply(h, state.as_ptr(), false));
            loopy_glimmer_destroy(h);
            (st.n_resident_layers, out)
        };
        let line = || unsafe {
            let mut buf = [0 as c_char; 256];
            let n = loopy_glimmer_memory_choice(state.as_ptr(), buf.as_mut_ptr(), buf.len());
            let s = CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned();
            assert_eq!(s.len(), n as usize);
            s
        };

        // Without a drafter there is no choice to make, and nothing is stored.
        let plain_answer = load(None, true, &mut trials).1;
        assert_eq!((line().as_str(), trials), ("", 0));
        let mut run = |may_measure: bool, trials: &mut u32| load(Some(&drafter), may_measure, trials);
        let (n, answer) = run(false, &mut trials);
        assert_eq!((n, line().as_str(), trials), (4, "4 layers in RAM, not measured", 0));
        let (n, out) = run(true, &mut trials);
        assert_eq!(trials, 1, "the app must be told");
        assert!(n == 4 || n == 8);
        assert_eq!(out, answer, "the choice must not change the answer");
        let c = MemoryChoice::read(&file("choice.json")).unwrap();
        let setup = if c.no_drafter {
            "drafter turned off because it was slower, all layers in RAM".into()
        } else {
            format!("{n} layers in RAM")
        };
        assert!(line().starts_with(&format!("{setup} (4L ")), "{}", line());
        assert_eq!(run(true, &mut trials).0, n, "remembered");
        assert_eq!(trials, 1);

        assert_eq!(MemoryChoice::load(&file("choice.json"), "", 4).layers, None, "not for another setup");
        let mut c = MemoryChoice::read(&file("choice.json")).unwrap();
        c.layers = Some(8);
        for no_drafter in [true, false] {
            c.no_drafter = no_drafter;
            c.save(&file("choice.json")).unwrap();
            // The fast approximate kernels and the 1-bit head work differently on single tokens, which shows
            // with random weights. So without the drafter the reference is an engine that never had one.
            let want = if no_drafter { plain_answer.clone() } else { answer.clone() };
            assert_eq!(run(true, &mut trials), (8, want), "no drafter: {no_drafter}");
        }
        unsafe {
            assert!(loopy_glimmer_memory_step_down(state.as_ptr()));
            assert!(!loopy_glimmer_memory_step_down(state.as_ptr()));
        }
        assert_eq!(run(true, &mut trials), (4, answer));
        assert_eq!(trials, 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_chat_longer_than_the_window_keeps_its_context() {
        let dir = std::env::temp_dir().join(format!("loopy_ffi_long_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let c_path = |name: &str| CString::new(dir.join(name).to_str().unwrap()).unwrap();
        let (model, draft, state) = (c_path("t.gguf"), c_path("d.gguf"), c_path("choice.json"));
        let spec = MiniGlimmerSpec { sliding_window: 64, ..Default::default() };
        let dspec = MiniDFlash2Spec { sliding_window: 64, ..Default::default() };
        std::fs::write(dir.join("t.gguf"), build_mini_glimmer_gguf(&spec)).unwrap();
        std::fs::write(dir.join("d.gguf"), build_mini_dflash2_gguf(&dspec)).unwrap();
        let mut cfg = loopy_glimmer_default_config();
        cfg.ctx_len = 2048;
        cfg.resident_layers_override = 4;
        let mut err = [0 as c_char; 512];
        // Loaded directly, with the one-time measurement and with the remembered choice.
        for how in ["plain", "trial", "remembered"] {
            let null = std::ptr::null_mut();
            let (m, d, e, n) = (model.as_ptr(), draft.as_ptr(), err.as_mut_ptr(), err.len());
            let h = match how {
                "plain" => unsafe { loopy_glimmer_create(m, std::ptr::null(), &cfg, e, n) },
                _ => unsafe { loopy_glimmer_create_measured(m, d, &cfg, state.as_ptr(), true, None, null, e, n) },
            };
            assert!(!h.is_null(), "{how}: {}", unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy());
            let mut chat = |turns: &[&CStr], max: u32| unsafe {
                let msgs: Vec<LoopyChatMessage> =
                    turns.iter().enumerate().map(|(i, t)| LoopyChatMessage { from_user: i % 2 == 0, text: t.as_ptr() }).collect();
                let mut st = LoopyGlimmerStats::default();
                assert_eq!(loopy_glimmer_chat(h, msgs.as_ptr(), msgs.len(), max, None, null, &mut st, err.as_mut_ptr(), err.len()), 0);
                st
            };
            let long = CString::new("word ".repeat(40)).unwrap();
            let first = chat(&[&long], 8);
            // This drops more than the 64 spare positions of a normal ring.
            let next = chat(&[c"one"], 8);
            assert!(first.prompt_tokens > next.prompt_tokens + 100, "{} {}", first.prompt_tokens, next.prompt_tokens);
            assert!(next.cached_tokens + 30 > next.prompt_tokens, "{how}: {} of {}", next.cached_tokens, next.prompt_tokens);
            unsafe { loopy_glimmer_destroy(h) };
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn chat_reuses_the_context_and_drops_the_oldest_turns() {
        let path = std::env::temp_dir().join(format!("loopy_ffi_chat_{}.gguf", std::process::id()));
        std::fs::write(&path, build_mini_glimmer_gguf(&MiniGlimmerSpec::default())).unwrap();
        let path_c = CString::new(path.to_str().unwrap()).unwrap();
        let mut cfg = loopy_glimmer_default_config();
        cfg.ctx_len = 2048;
        cfg.resident_layers_override = 8;
        let mut err = [0 as c_char; 512];

        extern "C" fn collect(piece: *const c_char, _: bool, ud: *mut c_void) -> bool {
            unsafe { (*(ud as *mut String)).push_str(&CStr::from_ptr(piece).to_string_lossy()) };
            true
        }
        extern "C" fn refuse(_: *const c_char, _: bool, _: *mut c_void) -> bool {
            false
        }

        unsafe {
            let h = loopy_glimmer_create(path_c.as_ptr(), std::ptr::null(), &cfg, err.as_mut_ptr(), err.len());
            assert!(!h.is_null(), "{}", CStr::from_ptr(err.as_ptr()).to_string_lossy());
            assert_eq!(
                loopy_glimmer_warm_up(h, err.as_mut_ptr(), err.len()),
                0,
                "warm_up failed: {}",
                CStr::from_ptr(err.as_ptr()).to_string_lossy()
            );
            let warm = (*h).engine.seq_len() as u32;
            assert!(warm > 0);

            let mut chat = |turns: &[&str], cb: LoopyTokenCallback| {
                let texts: Vec<CString> = turns.iter().map(|t| CString::new(*t).unwrap()).collect();
                let msgs: Vec<LoopyChatMessage> = texts
                    .iter()
                    .enumerate()
                    .map(|(i, t)| LoopyChatMessage { from_user: i % 2 == 0, text: t.as_ptr() })
                    .collect();
                let (mut out, mut st) = (String::new(), LoopyGlimmerStats::default());
                let ud = (&mut out as *mut String).cast::<c_void>();
                let rc = loopy_glimmer_chat(h, msgs.as_ptr(), msgs.len(), 8, cb, ud, &mut st, err.as_mut_ptr(), err.len());
                (rc, out, st)
            };

            let (rc, _, first) = chat(&["one"], Some(collect));
            assert_eq!(rc, 0);
            assert_eq!(first.cached_tokens, warm, "the warm-up must be reused");
            assert!(first.spec_tok_per_step >= 1.0, "plain decode spec_tok_per_step={}", first.spec_tok_per_step);
            assert_eq!(first.avg_draft_ms, 0.0, "plain decode should have 0 draft ms");
            assert!(first.avg_target_ms > 0.0, "plain decode should measure target step ms");
            let (rc, reused, second) = chat(&["one", "two", "three"], Some(collect));
            assert_eq!(rc, 0);
            assert!(second.cached_tokens > warm, "the first turn must be reused");
            (*h).engine.reset().unwrap();
            let (_, fresh, st) = chat(&["one", "two", "three"], Some(collect));
            assert_eq!((st.cached_tokens, &fresh), (0, &reused), "reuse must not change the answer");
            loopy_glimmer_reset(h);
            let (_, again, st) = chat(&["one", "two", "three"], Some(collect));
            assert_eq!((st.cached_tokens, &again), (warm, &reused), "a new chat keeps the system prompt");

            let (rc, out, st) = chat(&["one"], Some(refuse));
            assert_eq!((rc, out.as_str(), st.finish_reason, st.generated_tokens), (0, "", FINISH_CANCELLED, 0));
            assert_eq!((st.spec_tok_per_step, st.avg_draft_ms, st.avg_target_ms), (0.0, 0.0, 0.0));

            // Verify `loopy_glimmer_cancel` aborts generation cleanly and preserves KV cache.
            extern "C" fn cancel_via_flag(_: *const c_char, _: bool, ud: *mut c_void) -> bool {
                let h = ud as *mut LoopyGlimmerHandle;
                unsafe { loopy_glimmer_cancel(h) };
                true
            }
            let c_turns = [CString::new("one").unwrap(), CString::new("two").unwrap(), CString::new("three").unwrap()];
            let c_msgs: Vec<LoopyChatMessage> = c_turns
                .iter()
                .enumerate()
                .map(|(i, t)| LoopyChatMessage { from_user: i % 2 == 0, text: t.as_ptr() })
                .collect();
            let mut st_cancel = LoopyGlimmerStats::default();
            let mut c_err = [0 as c_char; 512];
            let rc_cancel = loopy_glimmer_chat(
                h,
                c_msgs.as_ptr(),
                c_msgs.len(),
                8,
                Some(cancel_via_flag),
                h.cast::<c_void>(),
                &mut st_cancel,
                c_err.as_mut_ptr(),
                c_err.len(),
            );
            assert_eq!((rc_cancel, st_cancel.finish_reason), (0, FINISH_CANCELLED));
            assert!(st_cancel.cached_tokens > 0, "expected KV reuse before cancel");
            let (rc_after, _, st_after) = chat(&["one", "two", "three"], Some(collect));
            assert_eq!(rc_after, 0);
            assert_ne!(st_after.finish_reason, FINISH_CANCELLED);
            assert!(st_after.cached_tokens > 0, "KV cache must survive loopy_glimmer_cancel");

            let long = "word ".repeat(20);
            let mut turns = vec![long.as_str(); 5];
            let mut lens = Vec::new();
            while lens.len() < 16 {
                let (rc, _, st) = chat(&turns, Some(collect));
                assert_eq!(rc, 0);
                lens.push(st.prompt_tokens);
                turns.extend([long.as_str(); 2]);
            }
            assert!(lens.iter().all(|&n| n + 512 <= 2048), "{lens:?}");
            assert!(lens.windows(2).any(|w| w[1] < w[0]), "old turns must be dropped: {lens:?}");
            assert!(lens.windows(2).any(|w| w[1] > w[0]), "and not at every turn: {lens:?}");

            assert_eq!(chat(&["word ".repeat(3000).as_str()], Some(collect)).0, -5);
            assert_eq!(chat(&["one"], Some(collect)).0, 0, "usable after an error");
            loopy_glimmer_destroy(h);
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_new_chat_keeps_the_system_prompt_and_a_chat_keeps_its_date() {
        extern "C" fn collect(piece: *const c_char, _: bool, ud: *mut c_void) -> bool {
            unsafe { (*(ud as *mut String)).push_str(&CStr::from_ptr(piece).to_string_lossy()) };
            true
        }
        let dir = std::env::temp_dir().join(format!("loopy_ffi_new_chat_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let c_path = |name: &str, bytes: Vec<u8>| {
            let path = dir.join(name);
            std::fs::write(&path, bytes).unwrap();
            CString::new(path.to_str().unwrap()).unwrap()
        };
        let sliding_window = 1024;
        let model = c_path("m.gguf", build_mini_glimmer_gguf(&MiniGlimmerSpec { sliding_window, ..Default::default() }));
        let draft = c_path("d.gguf", build_mini_dflash2_gguf(&MiniDFlash2Spec { sliding_window, ..Default::default() }));
        let mut cfg = loopy_glimmer_default_config();
        cfg.ctx_len = 4096;
        cfg.resident_layers_override = 8;

        for drafter in [std::ptr::null(), draft.as_ptr()] {
            let mut err = [0 as c_char; 512];
            let h = unsafe { loopy_glimmer_create(model.as_ptr(), drafter, &cfg, err.as_mut_ptr(), err.len()) };
            assert!(!h.is_null(), "{}", unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy());
            let ask = move |turns: &[&str]| unsafe {
                let texts: Vec<CString> = turns.iter().map(|t| CString::new(*t).unwrap()).collect();
                let msgs: Vec<LoopyChatMessage> = texts
                    .iter()
                    .enumerate()
                    .map(|(i, t)| LoopyChatMessage { from_user: i % 2 == 0, text: t.as_ptr() })
                    .collect();
                let (mut out, mut st, mut err) = (String::new(), LoopyGlimmerStats::default(), [0 as c_char; 512]);
                let ud = (&mut out as *mut String).cast::<c_void>();
                let rc = loopy_glimmer_chat(h, msgs.as_ptr(), msgs.len(), 8, Some(collect), ud, &mut st, err.as_mut_ptr(), 512);
                assert_eq!(rc, 0, "{}", CStr::from_ptr(err.as_ptr()).to_string_lossy());
                (out, st)
            };
            let seq_len = move || unsafe { (*h).engine.seq_len() };

            unsafe { loopy_glimmer_reset(h) };
            assert_eq!(seq_len(), 0, "nothing to keep yet");
            assert_eq!(unsafe { loopy_glimmer_warm_up(h, std::ptr::null_mut(), 0) }, 0);
            let system = seq_len();
            let (first, st) = ask(&["one"]);
            assert_eq!(st.cached_tokens as usize, system);

            // The same answer as right after loading, in the same number of passes.
            for _ in 0..2 {
                ask(&["one", "two", "three"]);
                unsafe { loopy_glimmer_reset(h) };
                assert_eq!(seq_len(), system, "only the system prompt may be left");
                let (again, st) = ask(&["one"]);
                assert_eq!((again.as_str(), st.cached_tokens as usize), (first.as_str(), system));
            }

            // Also after a chat that went past the sliding window: the longer rings still hold it.
            let long = "word ".repeat(300);
            let (_, st) = ask(&[&long]);
            assert!(st.prompt_tokens as usize > sliding_window);
            unsafe { loopy_glimmer_reset(h) };
            assert_eq!(seq_len(), system);
            let (again, st) = ask(&["one"]);
            assert_eq!((again.as_str(), st.cached_tokens as usize), (first.as_str(), system));

            // A chat that began on another day keeps its date, and with it the cache.
            unsafe {
                loopy_glimmer_reset(h);
                (*h).prompt.date = Some("2001-01-01".into());
            }
            let (_, day1) = ask(&["one"]);
            assert!((day1.cached_tokens as usize) < system, "the date is part of the system prompt");
            let (_, day2) = ask(&["one", "two", "three"]);
            assert!(day2.cached_tokens as usize > system, "{} of {system}", day2.cached_tokens);
            // A new chat has today's date and still reuses what stands before it.
            unsafe { loopy_glimmer_reset(h) };
            assert_eq!(seq_len(), day1.cached_tokens as usize);
            assert_eq!(ask(&["one"]).0, first);
            check_read_ahead(h, ask);
            unsafe { loopy_glimmer_destroy(h) };
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Exercise the same 4K chat with and without a drafter.
    fn check_read_ahead(h: *mut LoopyGlimmerHandle, ask: impl Fn(&[&str]) -> (String, LoopyGlimmerStats)) {
        let (old, recent) = ("x".repeat(1900), "y".repeat(1050));
        let mut turns = ["first", &old, "second", &recent, "why?"];
        let texts: Vec<_> = turns[..4].iter().map(|s| CString::new(*s).unwrap()).collect();
        let history: Vec<_> = texts.iter().enumerate()
            .map(|(i, t)| LoopyChatMessage { from_user: i % 2 == 0, text: t.as_ptr() })
            .collect();
        let prepare = || unsafe { loopy_glimmer_read_ahead(h, history.as_ptr(), history.len()) };
        let reset = || unsafe { loopy_glimmer_reset(h) };
        let tokens = || unsafe { (*h).engine.token_history().to_vec() };
        let bytes = || unsafe { (*h).engine.device_bytes().unwrap() };

        let longer = "z".repeat(1300);
        for question in ["why?", &longer] {
            turns[4] = question;
            reset();
            ask(&turns[..3]);
            let (answer, normal) = ask(&turns);
            let expected = tokens();
            reset();
            ask(&turns[..3]);
            let before = bytes();
            let read = prepare();
            assert!(read > 0 && read.is_multiple_of(64));
            assert_eq!(bytes(), before);
            let prefix = tokens();
            let (again, actual) = ask(&turns);
            assert_eq!((actual.prompt_tokens, again), (normal.prompt_tokens, answer));
            assert_eq!(tokens(), expected);
            let common = prefix.iter().zip(&expected).take_while(|(a, b)| a == b).count();
            assert_eq!(actual.cached_tokens as usize, common);
            assert_eq!(prefix.len() == common, question == "why?");
        }

        reset();
        ask(&turns[..3]);
        let before = tokens();
        unsafe { loopy_glimmer_cancel(h) };
        assert_eq!(prepare(), 0);
        assert_eq!(tokens(), before);
        assert_ne!(ask(&turns[..3]).1.finish_reason, FINISH_CANCELLED);
        assert!(prepare() > 0);
        reset();
        assert_eq!(prepare(), 0);
        let system = tokens().len();
        assert_eq!(ask(&["another conversation"]).1.cached_tokens as usize, system);
        check_answer_prefill(h, ask);
        unsafe { loopy_glimmer_memory_warning(h) };
        assert_eq!(prepare(), 0);
    }

    fn check_answer_prefill(h: *mut LoopyGlimmerHandle, ask: impl Fn(&[&str]) -> (String, LoopyGlimmerStats)) {
        let reset = || unsafe { loopy_glimmer_reset(h) };
        let tokens = || unsafe { (*h).engine.token_history().to_vec() };
        let prepare = |q: &str, a: &str| unsafe {
            let (q, a) = (CString::new(q).unwrap(), CString::new(a).unwrap());
            let history = [
                LoopyChatMessage { from_user: true, text: q.as_ptr() },
                LoopyChatMessage { from_user: false, text: a.as_ptr() },
            ];
            loopy_glimmer_read_ahead(h, history.as_ptr(), history.len())
        };

        let answer = "x".repeat(1900);
        let paste = "y".repeat(1600);
        for question in ["again", &paste] {
            let turns = ["again", &answer, question];
            reset();
            ask(&turns[..1]);
            let (reply, normal) = ask(&turns);
            let expected = tokens();

            reset();
            ask(&turns[..1]);
            let before = tokens();
            assert_eq!(prepare("again", "short"), 0);
            assert_eq!(prepare("stale", &answer), 0);
            assert_eq!(tokens(), before);
            let bytes = unsafe { (*h).engine.device_bytes().unwrap() };
            assert_eq!(prepare("again", &answer), 512);
            assert_eq!(prepare("again", &answer), 0);
            assert_eq!(unsafe { (*h).engine.device_bytes().unwrap() }, bytes);
            let prepared = tokens();
            let (again, actual) = ask(&turns);
            assert_eq!((again, actual.prompt_tokens), (reply, normal.prompt_tokens));
            assert_eq!(tokens(), expected);
            let common = prepared.iter().zip(&expected).take_while(|(a, b)| a == b).count();
            assert_eq!((actual.cached_tokens - normal.cached_tokens) % 64, 0);
            if question == "again" {
                assert_eq!(actual.cached_tokens, normal.cached_tokens + 512);
            } else {
                // The pasted question cuts the answer inside a batch.
                assert!(common > actual.cached_tokens as usize && common - (actual.cached_tokens as usize) < 64);
            }
        }

        reset();
        ask(&["again"]);
        let before = tokens();
        unsafe { loopy_glimmer_cancel(h) };
        assert_eq!(prepare("again", &answer), 0);
        assert_eq!(tokens(), before);
        assert_ne!(ask(&["again"]).1.finish_reason, FINISH_CANCELLED);
        assert_eq!(prepare("again", &answer), 512);
        reset();
        assert_eq!(prepare("again", &answer), 0);
        ask(&["again"]);
        unsafe { loopy_glimmer_memory_warning(h) };
        assert_eq!(prepare("again", &answer), 0);
    }

    #[test]
    fn slim_prepare_halves_disk_and_matches_full_gguf() {
        let _only_one = PACK_DIR.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("loopy_ffi_slim_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let full_target = dir.join("target.gguf");
        let slim_target = dir.join("target.slim.gguf");
        let full_draft = dir.join("draft.gguf");
        let slim_draft = dir.join("draft.slim.gguf");
        std::fs::write(&full_target, build_mini_glimmer_gguf(&MiniGlimmerSpec::default())).unwrap();
        std::fs::write(&full_draft, build_mini_dflash2_gguf(&MiniDFlash2Spec::default())).unwrap();

        let full_t_size = std::fs::metadata(&full_target).unwrap().len();
        let full_d_size = std::fs::metadata(&full_draft).unwrap().len();

        let ft_c = CString::new(full_target.to_str().unwrap()).unwrap();
        let st_c = CString::new(slim_target.to_str().unwrap()).unwrap();
        let fd_c = CString::new(full_draft.to_str().unwrap()).unwrap();
        let sd_c = CString::new(slim_draft.to_str().unwrap()).unwrap();
        let dir_c = CString::new(dir.to_str().unwrap()).unwrap();
        let mut err = [0 as c_char; 512];

        extern "C" fn collect(piece: *const c_char, _: bool, ud: *mut c_void) -> bool {
            unsafe { (*(ud as *mut String)).push_str(&CStr::from_ptr(piece).to_string_lossy()) };
            true
        }

        unsafe {
            // Reference run from full GGUFs
            let mut cfg = loopy_glimmer_default_config();
            cfg.ctx_len = 128;
            cfg.raw_prompt = 1;
            cfg.max_tok = 64;
            cfg.pack_dir = dir_c.as_ptr();
            let h_full = loopy_glimmer_create(ft_c.as_ptr(), fd_c.as_ptr(), &cfg, err.as_mut_ptr(), err.len());
            assert!(!h_full.is_null(), "{}", CStr::from_ptr(err.as_ptr()).to_string_lossy());
            assert!(loopy_glimmer_has_drafter(h_full));
            let prompt = CString::new("Hello slim!").unwrap();
            let mut ref_out = String::new();
            let mut st_ref = LoopyGlimmerStats::default();
            assert_eq!(
                loopy_glimmer_generate(
                    h_full,
                    prompt.as_ptr(),
                    10,
                    Some(collect),
                    (&mut ref_out as *mut String).cast::<c_void>(),
                    &mut st_ref,
                    err.as_mut_ptr(),
                    err.len(),
                ),
                0
            );
            loopy_glimmer_destroy(h_full);

            // Slim-prepare target & drafter, then DELETE both original full GGUFs!
            let rc1 = loopy_glimmer_prepare_slim(
                ft_c.as_ptr(),
                dir_c.as_ptr(),
                st_c.as_ptr(),
                false,
                None,
                std::ptr::null_mut(),
                err.as_mut_ptr(),
                err.len(),
            );
            assert_eq!(rc1, 0, "prepare_slim target: {}", CStr::from_ptr(err.as_ptr()).to_string_lossy());
            let rc2 = loopy_glimmer_prepare_slim(
                fd_c.as_ptr(),
                dir_c.as_ptr(),
                sd_c.as_ptr(),
                true,
                None,
                std::ptr::null_mut(),
                err.as_mut_ptr(),
                err.len(),
            );
            assert_eq!(rc2, 0, "prepare_slim draft: {}", CStr::from_ptr(err.as_ptr()).to_string_lossy());

            std::fs::remove_file(&full_target).unwrap();
            std::fs::remove_file(&full_draft).unwrap();

            let slim_t_size = std::fs::metadata(&slim_target).unwrap().len();
            let slim_d_size = std::fs::metadata(&slim_draft).unwrap().len();
            assert!(slim_t_size < full_t_size, "slim target {slim_t_size} should be < full {full_t_size}");
            assert!(slim_d_size < full_d_size, "slim draft {slim_d_size} should be < full {full_d_size}");

            // Load from slim GGUFs + lean packs and verify exact match!
            let h_slim = loopy_glimmer_create(st_c.as_ptr(), sd_c.as_ptr(), &cfg, err.as_mut_ptr(), err.len());
            assert!(!h_slim.is_null(), "{}", CStr::from_ptr(err.as_ptr()).to_string_lossy());
            assert!(loopy_glimmer_has_drafter(h_slim));
            let mut info = LoopyGlimmerStats::default();
            loopy_glimmer_info(h_slim, &mut info);
            assert_eq!(info.packed_weights, 1);

            let mut slim_out = String::new();
            let mut st_slim = LoopyGlimmerStats::default();
            assert_eq!(
                loopy_glimmer_generate(
                    h_slim,
                    prompt.as_ptr(),
                    10,
                    Some(collect),
                    (&mut slim_out as *mut String).cast::<c_void>(),
                    &mut st_slim,
                    err.as_mut_ptr(),
                    err.len(),
                ),
                0
            );
            assert_eq!(slim_out, ref_out, "slim GGUF + lean pack diverged from full GGUF!");
            loopy_glimmer_destroy(h_slim);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn migrate_build4_legacy_slim_and_lpack_in_place() {
        let _only_one = PACK_DIR.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("loopy_ffi_migrate_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let full_draft = dir.join("draft.gguf");
        let slim_draft = dir.join("draft.slim.gguf");
        let full_target = dir.join("target.gguf");
        let slim_target = dir.join("target.slim.gguf");
        std::fs::write(&full_target, build_mini_glimmer_gguf(&MiniGlimmerSpec::default())).unwrap();
        std::fs::write(&full_draft, build_mini_dflash2_gguf(&MiniDFlash2Spec::default())).unwrap();

        let ft_c = CString::new(full_target.to_str().unwrap()).unwrap();
        let st_c = CString::new(slim_target.to_str().unwrap()).unwrap();
        let sd_c = CString::new(slim_draft.to_str().unwrap()).unwrap();
        let dir_c = CString::new(dir.to_str().unwrap()).unwrap();
        let mut err = [0 as c_char; 512];

        // Simulate Build 4 drafter `.slim.gguf` (keeps `selector_hidden.weight` + `tokenizer.*` + raw selectors)
        // alongside its lean `.lpack`.
        let dg = GgufFile::open(&full_draft).unwrap();
        let dfp = LoopyPack::effective_fingerprint(&dg);
        let dfp_hex = LoopyPack::fingerprint_hex(&dfp);
        let dpack_out = dir.join(format!("{dfp_hex}.lpack"));
        let excl: std::collections::HashSet<&str> =
            ["selector_predecessor.weight", "selector_successor.weight"].into_iter().collect();
        LoopyPack::build_to_path_low_memory_excluding(&dg, &dpack_out, &excl, &|_, _| true).unwrap();
        dg.write_slim(
            &slim_draft,
            &[
                "selector_hidden.weight",
                "selector_predecessor.weight",
                "selector_successor.weight",
                "enc.output_norm.weight",
                "output_norm.weight",
            ],
            &dfp_hex,
        )
        .unwrap();
        std::fs::remove_file(&full_draft).unwrap();

        let before_size = std::fs::metadata(&slim_draft).unwrap().len();
        unsafe {
            assert_eq!(
                loopy_glimmer_prepare_slim(
                    ft_c.as_ptr(),
                    dir_c.as_ptr(),
                    st_c.as_ptr(),
                    false,
                    None,
                    std::ptr::null_mut(),
                    err.as_mut_ptr(),
                    err.len(),
                ),
                0
            );
            std::fs::remove_file(&full_target).unwrap();

            // Fingerprint helper matches expected hex.
            let mut fp_buf = [0 as c_char; 40];
            assert_eq!(loopy_glimmer_pack_fingerprint(sd_c.as_ptr(), fp_buf.as_mut_ptr(), fp_buf.len()), 0);
            assert_eq!(CStr::from_ptr(fp_buf.as_ptr()).to_str().unwrap(), dfp_hex);

            assert!(loopy_glimmer_needs_migration(sd_c.as_ptr(), dir_c.as_ptr(), true));
            assert!(!loopy_glimmer_needs_migration(st_c.as_ptr(), dir_c.as_ptr(), false));
            let rc = loopy_glimmer_migrate_slim(
                sd_c.as_ptr(),
                dir_c.as_ptr(),
                true,
                None,
                std::ptr::null_mut(),
                err.as_mut_ptr(),
                err.len(),
            );
            assert_eq!(rc, 0, "migrate_slim: {}", CStr::from_ptr(err.as_ptr()).to_string_lossy());
            assert!(!loopy_glimmer_needs_migration(sd_c.as_ptr(), dir_c.as_ptr(), true));

            let after_size = std::fs::metadata(&slim_draft).unwrap().len();
            assert!(after_size < before_size, "migrated drafter slim {after_size} should be < {before_size}");

            // Migrated slim target + drafter load and warm up cleanly.
            let mut cfg = loopy_glimmer_default_config();
            cfg.ctx_len = 1024;
            cfg.raw_prompt = 1;
            cfg.max_tok = 64;
            cfg.pack_dir = dir_c.as_ptr();
            let h = loopy_glimmer_create(st_c.as_ptr(), sd_c.as_ptr(), &cfg, err.as_mut_ptr(), err.len());
            assert!(!h.is_null(), "{}", CStr::from_ptr(err.as_ptr()).to_string_lossy());
            assert!(loopy_glimmer_has_drafter(h));
            assert_eq!(
                loopy_glimmer_warm_up(h, err.as_mut_ptr(), err.len()),
                0,
                "warm_up failed: {}",
                CStr::from_ptr(err.as_ptr()).to_string_lossy()
            );
            loopy_glimmer_destroy(h);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
