//! C-ABI bindings for running Loopy's Muse Glimmer 1.5 Metal engine natively on iOS and macOS.

#![cfg(any(target_os = "macos", target_os = "ios"))]
#![allow(clippy::missing_safety_doc)]

use std::ffi::{c_char, c_void, CStr, CString};
use std::path::PathBuf;
use std::sync::Arc;

mod drafter_slim;

use loopy_core::GlimmerConfig;
use loopy_engine::glimmer::KernelChoice;
use loopy_engine::glimmer_memory_choice::{load_best, MemoryChoice, Setup, Setups, StepTime, MIN_AVAILABLE_BYTES};
use loopy_engine::glimmer_residency::gpu_limit;
use loopy_engine::{
    glimmer_config_from_exl3, prebuild_glimmer_head_1b, remove_saved_context,
    remove_unfinished_context, GlimmerHeadMode, GlimmerMetalOptions, GlimmerRunStats,
    LoopEffortMode, MetalGlimmerEngine,
};
use loopy_gguf::{
    glimmer_reasoning_strength, ChatMessage, ChatRole, DFlash2CompactPreset, Exl3Checkpoint,
    GgmlType, GgufFile, LoopyPack, TokenStreamDecoder, Tokenizer,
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
    pub shorten_long_messages: u8,
    pub runtime_context: *const c_char,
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
    pub loop_avg_passes: f64,
    pub loop_tier_counts: [u32; 4],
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
    stop_ids: Vec<u32>,
    raw_prompt: bool,
    /// Where the context is kept while the app is closed, and the version of the app that may read it.
    context_file: Option<(PathBuf, String)>,
    /// The file has not been looked at since loading.
    restore_pending: bool,
    /// Length and note from the same successful chat call. A subsequent failed fit may change
    /// the live prompt state. The reply is sent again without its thinking on the next turn.
    unsaved: Option<(usize, Vec<u8>)>,
    context_report: String,
    /// Lock-free cancellation flag checked at command-buffer chunk boundaries (~20 ms on iOS).
    cancel: Arc<std::sync::atomic::AtomicBool>,
    /// Lock-free thermal state (0=nominal..3=critical), updated concurrently from iOS notifications.
    thermal_level: Arc<std::sync::atomic::AtomicU32>,
    /// Last thermal state synced into `engine.set_thermal_level(...)`.
    applied_thermal_level: u32,
    /// Lock-free reasoning strength (0 = low / 8, 32 = deep, 256 = max, 512 = ultra), updated
    /// concurrently from iOS UI / thermal state without blocking inference.
    reasoning_strength: Arc<std::sync::atomic::AtomicU32>,
    /// Last resolved reasoning strength synced into `engine.set_loop_effort(...)` and `prompt`.
    last_reasoning_strength: u32,
    /// Memory state just before the model was loaded, for the test report.
    before_load: MemSnapshot,
}

fn resolve_reasoning_strength(reasoning_strength: u32) -> u32 {
    if reasoning_strength > 0 {
        reasoning_strength
    } else {
        glimmer_reasoning_strength("low").unwrap_or(GLIMMER_DEFAULT_REASONING_STRENGTH)
    }
}

impl LoopyGlimmerHandle {
    /// Applies any lock-free thermal update posted via `loopy_glimmer_set_thermal_state`.
    fn sync_thermal_level(&mut self) -> u32 {
        let level = self.thermal_level.load(std::sync::atomic::Ordering::Acquire);
        if level != self.applied_thermal_level {
            self.engine.set_thermal_level(level);
            self.applied_thermal_level = level;
        }
        level
    }

    /// Applies any lock-free reasoning-strength update posted via `loopy_glimmer_set_reasoning_strength`.
    fn sync_reasoning_strength(&mut self) -> u32 {
        let effective_rs = resolve_reasoning_strength(
            self.reasoning_strength.load(std::sync::atomic::Ordering::Acquire),
        );
        if effective_rs != self.last_reasoning_strength {
            self.engine
                .set_loop_effort(LoopEffortMode::from_reasoning_strength(effective_rs));
            self.prompt.set_reasoning_strength(effective_rs);
            self.last_reasoning_strength = effective_rs;
        }
        effective_rs
    }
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
        self.sync_thermal_level();
        self.sync_reasoning_strength();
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
                let d_len = engine.recommended_draft_len();
                let _ = engine.draft(tok, d_len, 0.0)?;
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
        self.sync_reasoning_strength();
        self.prompt.new_chat();
        if let Ok(mut ids) = self.start_ids() {
            // `reuse_prefix` always leaves the last token to be read.
            ids.push(0);
            if self.engine.reuse_prefix(&ids).is_ok_and(|kept| kept > 0) {
                return;
            }
        }
        let _ = self.engine.reset();
    }

    /// Prompt for the conversation. The first one after loading goes on with the saved context if that belongs
    /// to this conversation.
    fn chat_prompt(&mut self, chat: &[(ChatRole, &str)], keep_restoring: impl FnMut() -> bool) -> Result<Vec<u32>, (i32, String)> {
        let ctx = self.engine.options().ctx_len;
        if std::mem::take(&mut self.restore_pending) {
            let start = std::time::Instant::now();
            let fresh = self.prompt.state();
            match self.restore(chat, ctx, keep_restoring) {
                Ok(ids) => {
                    let ms = start.elapsed().as_secs_f64() * 1e3;
                    self.context_report = format!("restored {} tokens in {ms:.0} ms", self.engine.seq_len());
                    return Ok(ids);
                }
                Err(why) => {
                    self.context_report = why;
                    self.prompt.restore_state(&fresh);
                }
            }
        }
        self.prompt.fit(chat, ctx)
    }

    /// The error says why the file is not used. The context is then as before or empty.
    fn restore(&mut self, chat: &[(ChatRole, &str)], ctx: usize, mut keep_restoring: impl FnMut() -> bool) -> Result<Vec<u32>, String> {
        if !keep_restoring() {
            return Err("restore skipped".into());
        }
        let (path, version) = self.context_file.as_ref().ok_or("no context file")?;
        let saved = self.engine.open_context(path, version).map_err(|e| e.to_string())?.ok_or("nothing saved")?;
        if !self.prompt.restore_note(saved.note(), chat) {
            return Err("saved context is of another chat or has invalid state".into());
        }
        let ids = self.prompt.fit(chat, ctx).map_err(|e| e.1)?;
        // The warm-up has read the system prompt, and any two chats share a few tokens more.
        let have = self.engine.token_history().iter().zip(&ids).take_while(|(a, b)| a == b).count();
        if saved.reusable(&ids) <= have + SPARE_TOKENS {
            return Err("saved context has too few reusable tokens".into());
        }
        self.engine.restore_context_while(saved, keep_restoring).map_err(|e| e.to_string())?;
        Ok(ids)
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
        self.sync_thermal_level();
        self.sync_reasoning_strength();
        self.engine.set_active(true);
        self.unsaved = None;
        let cached = self.engine.reuse_prefix(ids)?;
        self.engine.diag_prompt(ids.len(), cached);
        let mut rest = &ids[cached..];
        let chunk = self.engine.options().max_tok;
        let t0 = std::time::Instant::now();
        let mut cancelled = !emit(Some((String::new(), false)))
            || self.cancel.load(std::sync::atomic::Ordering::Relaxed);
        while !cancelled && rest.len() > chunk {
            self.sync_thermal_level();
            self.sync_reasoning_strength();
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

        // Apply any mid-prefill thermal escalation or effort change before choosing the speculative draft width.
        self.sync_thermal_level();
        self.sync_reasoning_strength();
        // On iOS with active Metal 4 NAX (`q4q_nax_reg`, `NAX_M=16`), draft the full 15-token
        // DFlash-2 block (`T=16`); without NAX `reg`, cap at 7 (`T=8`) for RT=1 `q4q_mma`.
        let draft_len = self.engine.recommended_draft_len();
        let mut stats = GlimmerRunStats::default();
        let mut finish = FINISH_CANCELLED;
        if !cancelled {
            let is_qwen3 = self.engine.config().is_qwen3();
            let mut reply = ReplyStream::new_for_arch(&self.prompt.tokenizer, self.raw_prompt, is_qwen3);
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
            st.loop_avg_passes = stats.loop_avg_passes;
            st.loop_tier_counts = stats.loop_tier_counts;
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
    think_start: Option<u32>,
    think_end: Option<u32>,
    is_qwen3: bool,
    decoder: TokenStreamDecoder<'a>,
    /// Text of the header being read, `None` inside a body.
    header: Option<String>,
    /// `Some(is_reasoning)` when the current body is delivered.
    body: Option<bool>,
    seen_message: bool,
}

impl<'a> ReplyStream<'a> {
    /// `raw` skips the header handling and delivers all text as the answer.
    #[cfg(test)]
    fn new(tokenizer: &'a Tokenizer, raw: bool) -> Self {
        Self::new_for_arch(tokenizer, raw, false)
    }

    fn new_for_arch(tokenizer: &'a Tokenizer, raw: bool, is_qwen3: bool) -> Self {
        let id = |t: &str| if raw { None } else { tokenizer.token_to_id(t) };
        if is_qwen3 {
            let think_start = id("<think>");
            let think_end = id("</think>");
            // Qwen3 ChatML prompts open with `<think>`, so tokens start as reasoning until `</think>`
            // (when `</think>` exists in the tokenizer and `!raw`).
            let initial_reasoning = !raw && think_end.is_some();
            return Self {
                start: None,
                message: None,
                ends: [None, None],
                think_start,
                think_end,
                is_qwen3: true,
                decoder: tokenizer.stream_decoder(true),
                header: None,
                body: Some(initial_reasoning),
                seen_message: true,
            };
        }
        Self {
            start: id("<|start|>"),
            message: id("<|message|>"),
            ends: [id("<|eom|>"), id("<|eot|>")],
            think_start: None,
            think_end: None,
            is_qwen3: false,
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
        if self.is_qwen3 {
            if is(self.think_start) {
                let tail = self.flush();
                self.body = Some(true);
                return tail;
            }
            if is(self.think_end) {
                let tail = self.flush();
                self.body = Some(false);
                return tail;
            }
            let text = self.decoder.push(tok);
            return self.deliver(text);
        }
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
        ctx_len: 0,
        max_tok: 0,
        head_disk_refine: 1,
        kv_q8: 1,
        max_resident_mb: 0,
        resident_layers_override: -1,
        metallib_dir: std::ptr::null(),
        pack_dir: std::ptr::null(),
        reasoning_strength: 0,
        raw_prompt: 0,
        shorten_long_messages: 1,
        runtime_context: std::ptr::null(),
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
        let dir_path = std::path::Path::new(dir);
        let user_data = user_data as usize;
        if !is_drafter && Exl3Checkpoint::is_exl3_dir(mpath) {
            let ckpt = Exl3Checkpoint::open(mpath)
                .map_err(|e| format!("failed to open EXL3 checkpoint: {e}"))?;
            let fp = ckpt.fingerprint();
            let fp_hex = LoopyPack::fingerprint_hex(&fp);
            let pack_out = dir_path.join(format!("{fp_hex}.lpack"));
            let pack_ready = LoopyPack::open(&pack_out).is_ok_and(|p| p.source_fingerprint() == fp);
            if !pack_ready {
                LoopyPack::build_exl3_to_path_low_memory(&ckpt, &pack_out, &|done, total| {
                    let scaled_total = total.max(1) * 100 / 95;
                    on_progress.is_none_or(|cb| cb(done, scaled_total, user_data as *mut c_void))
                })
                .map_err(|e| format!("failed to pack EXL3 model: {e}"))?;
            }
            Exl3Checkpoint::write_slim_manifest(ckpt.dir(), fp)
                .map_err(|e| format!("failed to write EXL3 slim manifest: {e}"))?;
            Exl3Checkpoint::remove_weight_shards(ckpt.dir())
                .map_err(|e| format!("failed to clean EXL3 weight shards: {e}"))?;
            if let Some(cb) = on_progress {
                let _ = cb(100, 100, user_data as *mut c_void);
            }
            return Ok(());
        }
        let gguf = GgufFile::open(mpath).map_err(|e| format!("failed to open model: {e}"))?;
        let slim_p = std::path::Path::new(slim_path);
        let fp = LoopyPack::effective_fingerprint(&gguf);
        let fp_hex = LoopyPack::fingerprint_hex(&fp);
        let pack_out = dir_path.join(format!("{fp_hex}.lpack"));

        // Keep only tensors excluded from `.lpack` in `.slim.gguf` (zero duplication!).
        // For DFlash-2 drafters, requantize Q4_K `fc.weight` -> Q3_K (-28.05 MiB GPU RAM & disk)
        // in `.slim.gguf` (excluding it from `.lpack`) and requantize Q8_0 selector tables -> Q5_0
        // (-37.00 MiB disk, cos=0.9985), opt-out via LOOPY_GLIMMER_DFL_FC_Q3K=0 / _SEL_Q5=0.
        let fc_q3k = is_drafter
            && !matches!(
                std::env::var("LOOPY_GLIMMER_DFL_FC_Q3K").ok().as_deref().map(str::trim),
                Some("0" | "false" | "FALSE" | "off")
            )
            && gguf
                .tensor("fc.weight")
                .is_some_and(|t| t.ggml_type == GgmlType::Q4_K && t.dims[0].is_multiple_of(256));
        let sel_q5 = is_drafter
            && !matches!(
                std::env::var("LOOPY_GLIMMER_DFL_SEL_Q5").ok().as_deref().map(str::trim),
                Some("0" | "false" | "FALSE" | "off")
            );

        let keep: &[&str] = if is_drafter {
            if fc_q3k {
                &["fc.weight", "selector_predecessor.weight", "selector_successor.weight"]
            } else {
                &["selector_predecessor.weight", "selector_successor.weight"]
            }
        } else {
            &["token_embd.weight", "output.weight"]
        };
        let exclude: std::collections::HashSet<&str> = keep.iter().copied().collect();

        let pack_ready = LoopyPack::open(&pack_out).is_ok_and(|p| p.source_fingerprint() == fp);
        if !pack_ready {
            // Map pack building to 0..85% of total progress.
            LoopyPack::build_to_path_low_memory_excluding(&gguf, &pack_out, &exclude, &|done, total| {
                let scaled_total = total.max(1) * 100 / 85;
                on_progress.is_none_or(|cb| cb(done, scaled_total, user_data as *mut c_void))
            })
            .map_err(|e| format!("failed to pack model: {e}"))?;
        } else if LoopyPack::inspect_ilv4_pair_upgrade_savings(&pack_out).is_ok_and(|s| s > 0) {
            LoopyPack::upgrade_ilv4_to_pair(&pack_out, &|done, total| {
                let scaled_total = total.max(1) * 100 / 85;
                on_progress.is_none_or(|cb| cb(done, scaled_total, user_data as *mut c_void))
            })
            .map_err(|e| format!("failed to upgrade pack: {e}"))?;
        }
        if let Some(cb) = on_progress {
            if !cb(85, 100, user_data as *mut c_void) {
                return Err("cancelled".into());
            }
        }
        let is_qwen3_gguf = GlimmerConfig::from_gguf(&gguf).is_ok_and(|cfg| cfg.is_qwen3());
        if !is_drafter && !is_qwen3_gguf {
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
                let mut requant: Vec<(&str, GgmlType)> = Vec::new();
                if fc_q3k {
                    requant.push(("fc.weight", GgmlType::Q3_K));
                }
                if sel_q5 {
                    requant.push(("selector_predecessor.weight", GgmlType::Q5_0));
                    requant.push(("selector_successor.weight", GgmlType::Q5_0));
                }
                drafter_slim::write_slim_requantized(
                    &gguf,
                    slim_p,
                    keep,
                    &fp_hex,
                    DRAFTER_STRIP_KV,
                    &requant,
                )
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
    if Exl3Checkpoint::is_exl3_dir(path) {
        let Ok(ckpt) = Exl3Checkpoint::open(path) else {
            return -3;
        };
        let hex = LoopyPack::fingerprint_hex(&ckpt.fingerprint());
        write_err(out_hex, out_len, &hex);
        return 0;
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
    let sel_q5 = !matches!(
        std::env::var("LOOPY_GLIMMER_DFL_SEL_Q5").ok().as_deref().map(str::trim),
        Some("0" | "false" | "FALSE" | "off")
    );
    let legacy_q8_selectors = sel_q5
        && ["selector_predecessor.weight", "selector_successor.weight"]
            .into_iter()
            .any(|name| {
                gguf.tensor(name).is_some_and(|t| {
                    t.ggml_type == GgmlType::Q8_0 && t.dims[0].is_multiple_of(32)
                })
            });
    gguf.tensor("selector_hidden.weight").is_some()
        || gguf.get_metadata("tokenizer.ggml.tokens").is_some()
        || legacy_q8_selectors
}

/// Optional opt-in compact DFlash-2 requantization preset (`LOOPY_GLIMMER_DFL_COMPACT`).
/// Automatic migration stays strictly lossless on `.lpack` (`Q4qIlv4 -> Q4qIlv4Pair`, `-204 MiB`)
/// plus `fc=Q3_K` and `sel=Q5_0` on drafter `.slim.gguf`.
fn dflash2_compact_preset_from_env() -> Option<DFlash2CompactPreset> {
    match std::env::var("LOOPY_GLIMMER_DFL_COMPACT")
        .ok()
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("1" | "true" | "on" | "compact" | "iq1s_ffn" | "compact_iq1s_ffn") => {
            Some(DFlash2CompactPreset::CompactIq1sFfn)
        }
        Some("balanced" | "iq2_xxs" | "balanced_iq2xxs") => {
            Some(DFlash2CompactPreset::BalancedIq2xxs)
        }
        Some("ultra" | "ultra_iq1s" | "iq1s") => Some(DFlash2CompactPreset::UltraIq1s),
        _ => None,
    }
}

fn pack_path_for(gguf: &GgufFile, pack_dir: &str) -> PathBuf {
    let fp = LoopyPack::effective_fingerprint(gguf);
    let fp_hex = LoopyPack::fingerprint_hex(&fp);
    std::path::Path::new(pack_dir).join(format!("{fp_hex}.lpack"))
}

/// Returns `true` when an existing slim GGUF + `.lpack` pair needs in-place migration:
/// - Target or drafter `.lpack` still uses legacy `Q4qIlv4` padding (lossless upgrade to
///   `Q4qIlv4Pair`, reclaiming ~186 MiB target + ~18 MiB drafter = ~204 MiB GPU RAM & disk).
/// - Legacy drafter `.slim.gguf` still carries tokenizer KV / duplicated tensors / Q8_0 selectors.
/// - Opt-in `LOOPY_GLIMMER_DFL_COMPACT` preset is requested for the drafter `.lpack`.
#[no_mangle]
pub unsafe extern "C" fn loopy_glimmer_needs_migration(
    slim_path: *const c_char,
    pack_dir: *const c_char,
    is_drafter: bool,
) -> bool {
    let (Some(spath), Some(dir)) = (cstr_to_str(slim_path), cstr_to_str(pack_dir)) else {
        return false;
    };
    if Exl3Checkpoint::is_exl3_dir(spath) {
        return false;
    }
    let Ok(gguf) = GgufFile::open(spath) else {
        return false;
    };
    let pack_path = pack_path_for(&gguf, dir);
    let pack_needs_ilv4_pair =
        LoopyPack::inspect_ilv4_pair_upgrade_savings(&pack_path).is_ok_and(|saved| saved > 0);
    if !is_drafter {
        return pack_needs_ilv4_pair;
    }
    let pack_needs_compact = dflash2_compact_preset_from_env().is_some_and(|preset| {
        LoopyPack::inspect_dflash2_compact_savings(&pack_path, preset).is_ok_and(|saved| saved > 0)
    });
    drafter_slim_needs_upgrade(&gguf) || pack_needs_ilv4_pair || pack_needs_compact
}

/// Migrates an existing slim GGUF + `.lpack` pair in-place atomically:
/// - Upgrades legacy `Q4qIlv4` `.lpack` files (both target and drafter) to zero-padding
///   `Q4qIlv4Pair` (100% bit-exact lossless, `fsync` + atomic rename, cancel-safe).
/// - Optionally applies `LOOPY_GLIMMER_DFL_COMPACT` requantization on drafter `.lpack`.
/// - Slims legacy drafter `.slim.gguf` (strips tokenizer KV / duplicated tensors, requantizes
///   Q8_0 selectors -> Q5_0).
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
    let (Some(spath), Some(dir)) = (cstr_to_str(slim_path), cstr_to_str(pack_dir)) else {
        write_err(err_buf, err_buf_len, "slim_path or pack_dir is null or invalid UTF-8");
        return -1;
    };
    let run = || -> Result<(), String> {
        let gguf = GgufFile::open(spath).map_err(|e| format!("failed to open slim GGUF: {e}"))?;
        let fp = LoopyPack::effective_fingerprint(&gguf);
        let fp_hex = LoopyPack::fingerprint_hex(&fp);
        let pack_path = std::path::Path::new(dir).join(format!("{fp_hex}.lpack"));
        let user_data = user_data as usize;

        let slim_upgrade = is_drafter && drafter_slim_needs_upgrade(&gguf);
        let compact_preset = is_drafter
            .then(dflash2_compact_preset_from_env)
            .flatten()
            .filter(|&preset| {
                LoopyPack::inspect_dflash2_compact_savings(&pack_path, preset)
                    .is_ok_and(|saved| saved > 0)
            });
        let ilv4_upgrade = compact_preset.is_none()
            && LoopyPack::inspect_ilv4_pair_upgrade_savings(&pack_path)
                .is_ok_and(|saved| saved > 0);
        let did_pack = compact_preset.is_some() || ilv4_upgrade;

        // Map pack upgrade to 0..80% when slim GGUF also needs upgrading, else 0..100%.
        let pack_progress = |done: u64, total: u64| -> bool {
            let scaled_total = if slim_upgrade {
                total.max(1) * 100 / 80
            } else {
                total.max(1)
            };
            on_progress.is_none_or(|cb| cb(done, scaled_total, user_data as *mut c_void))
        };

        if let Some(preset) = compact_preset {
            LoopyPack::upgrade_dflash2_compact(&pack_path, preset, &pack_progress)
                .map_err(|e| format!("failed to upgrade drafter pack: {e}"))?;
        } else if ilv4_upgrade {
            LoopyPack::upgrade_ilv4_to_pair(&pack_path, &pack_progress)
                .map_err(|e| format!("failed to upgrade pack: {e}"))?;
        }

        if slim_upgrade {
            if let Some(cb) = on_progress {
                let pct = if did_pack { 85 } else { 20 };
                if !cb(pct, 100, user_data as *mut c_void) {
                    return Err("cancelled".into());
                }
            }
            let mut keep = vec!["selector_predecessor.weight", "selector_successor.weight"];
            if gguf.tensor("fc.weight").is_some() {
                keep.insert(0, "fc.weight");
            }
            let sel_q5 = !matches!(
                std::env::var("LOOPY_GLIMMER_DFL_SEL_Q5").ok().as_deref().map(str::trim),
                Some("0" | "false" | "FALSE" | "off")
            );
            let requant: &[(&str, GgmlType)] = if sel_q5 {
                &[
                    ("selector_predecessor.weight", GgmlType::Q5_0),
                    ("selector_successor.weight", GgmlType::Q5_0),
                ]
            } else {
                &[]
            };
            drafter_slim::write_slim_requantized(
                &gguf,
                std::path::Path::new(spath),
                &keep,
                &fp_hex,
                DRAFTER_STRIP_KV,
                requant,
            )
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
        let user_data = user_data as usize;
        if Exl3Checkpoint::is_exl3_dir(mpath) {
            let ckpt = Exl3Checkpoint::open(mpath)?;
            let fp = ckpt.fingerprint();
            let out = std::path::Path::new(dir).join(format!("{}.lpack", LoopyPack::fingerprint_hex(&fp)));
            if LoopyPack::open(&out).is_ok_and(|p| p.source_fingerprint() == fp) {
                return Ok(());
            }
            return LoopyPack::build_exl3_to_path_low_memory(&ckpt, &out, &|done, total| {
                on_progress.is_none_or(|cb| cb(done, total, user_data as *mut c_void))
            });
        }
        let gguf = GgufFile::open(mpath)?;
        let fp = LoopyPack::fingerprint_gguf(&gguf);
        let out = std::path::Path::new(dir).join(format!("{}.lpack", LoopyPack::fingerprint_hex(&fp)));
        if LoopyPack::open(&out).is_ok_and(|p| p.source_fingerprint() == fp) {
            return Ok(());
        }
        // The address is only handed back to the caller's callback.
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

enum GlimmerTargetFile {
    Gguf(Arc<GgufFile>),
    Exl3(Arc<Exl3Checkpoint>),
}

impl GlimmerTargetFile {
    fn fingerprint(&self) -> [u8; 16] {
        match self {
            Self::Gguf(g) => LoopyPack::effective_fingerprint(g),
            Self::Exl3(c) => c.fingerprint(),
        }
    }

    fn glimmer_config(&self) -> loopy_engine::Result<GlimmerConfig> {
        match self {
            Self::Gguf(g) => Ok(GlimmerConfig::from_gguf(g)?),
            Self::Exl3(c) => glimmer_config_from_exl3(c),
        }
    }
}

/// The opened files, from which engines with different layer counts can be made.
struct GlimmerFiles {
    device: MetalDevice,
    target: GlimmerTargetFile,
    drafter: Option<Arc<GgufFile>>,
    tokenizer: Arc<Tokenizer>,
    opts: GlimmerMetalOptions,
    cfg: LoopyGlimmerConfig,
    runtime_context: Option<String>,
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
        let (target, tokenizer) = if Exl3Checkpoint::is_exl3_dir(mpath) {
            let ckpt = Exl3Checkpoint::open(mpath)
                .map_err(|e| format!("failed to open EXL3 checkpoint: {e}"))?;
            let tok = Tokenizer::from_hf_dir(ckpt.dir())
                .map_err(|e| format!("failed to load HF tokenizer: {e}"))?;
            (GlimmerTargetFile::Exl3(Arc::new(ckpt)), tok)
        } else {
            let gguf =
                GgufFile::open(mpath).map_err(|e| format!("failed to open model GGUF: {e}"))?;
            let tok = Tokenizer::from_gguf(&gguf)
                .map_err(|e| format!("failed to load tokenizer: {e}"))?;
            (GlimmerTargetFile::Gguf(Arc::new(gguf)), tok)
        };

        let runtime_context = cstr_to_str(c.runtime_context)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from);

        // Compact Qwen3 models (1.7B/4B) fit their full `lm_head` comfortably in GPU RAM
        // and default to an 8192-token context; 30B Glimmer models default to 4096.
        let is_qwen3_target = match &target {
            GlimmerTargetFile::Exl3(ckpt) => ckpt.config().is_qwen3(),
            GlimmerTargetFile::Gguf(gguf) => {
                GlimmerConfig::from_gguf(gguf).is_ok_and(|cfg| cfg.is_qwen3())
            }
        };
        let default_ctx = if is_qwen3_target { 8192 } else { 4096 };
        // `max_tok == 0` keeps the engine default, which drops to 128 in the memory-saving modes.
        let mut opts = GlimmerMetalOptions::from_env(if c.ctx_len > 0 { c.ctx_len as usize } else { default_ctx });
        if c.max_tok > 0 {
            opts.max_tok = c.max_tok as usize;
        }
        opts.head_disk_refine = c.head_disk_refine != 0 && !is_qwen3_target;
        opts.kv_q8 = c.kv_q8 != 0;
        // Every chat turn takes back the previous reply to drop its thinking. Without room for that in
        // the sliding-window rings, long chats are read again from the start.
        if std::env::var_os("LOOPY_GLIMMER_RING_ROLLBACK").is_none() {
            opts.ring_rollback = opts.ctx_len;
        }
        // Saving a chat in the background must not submit GPU work.
        if std::env::var_os("LOOPY_GLIMMER_SHARED_KV").is_none() {
            opts.shared_kv = true;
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
        Ok(Self {
            device,
            target,
            drafter,
            tokenizer: Arc::new(tokenizer),
            opts,
            cfg: c,
            runtime_context,
            before_load,
        })
    }

    fn load(&self, opts: GlimmerMetalOptions, drafter: bool) -> loopy_engine::Result<LoopyGlimmerHandle> {
        let device = self.device.clone();
        let mut engine = match (&self.target, self.drafter.as_ref().filter(|_| drafter)) {
            (GlimmerTargetFile::Gguf(t), Some(d)) => {
                MetalGlimmerEngine::load_with_drafter(device, t.clone(), d.clone(), opts)?
            }
            (GlimmerTargetFile::Gguf(t), None) => MetalGlimmerEngine::load(device, t.clone(), opts, &[])?,
            (GlimmerTargetFile::Exl3(c), Some(d)) => {
                MetalGlimmerEngine::load_exl3_with_drafter(device, c.clone(), d.clone(), opts)?
            }
            (GlimmerTargetFile::Exl3(c), None) => {
                MetalGlimmerEngine::load_exl3(device, c.clone(), opts, &[])?
            }
        };
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        engine.set_cancel_flag(Some(cancel.clone()));
        let thermal_level = engine.thermal_level_handle();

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

        let reasoning_strength = resolve_reasoning_strength(self.cfg.reasoning_strength);
        engine.set_loop_effort(LoopEffortMode::from_reasoning_strength(reasoning_strength));
        let mut prompt = ChatPrompt::new_for_arch(tokenizer, reasoning_strength, engine.config().is_qwen3());
        prompt.shorten_long = self.cfg.shorten_long_messages != 0;
        prompt.set_runtime_context(self.runtime_context.clone());
        Ok(LoopyGlimmerHandle {
            engine,
            prompt,
            stop_ids,
            raw_prompt: self.cfg.raw_prompt != 0,
            context_file: None,
            restore_pending: false,
            unsaved: None,
            context_report: String::new(),
            cancel,
            thermal_level,
            applied_thermal_level: 0,
            reasoning_strength: Arc::new(std::sync::atomic::AtomicU32::new(reasoning_strength)),
            last_reasoning_strength: reasoning_strength,
            before_load: self.before_load,
        })
    }

    /// The setup a stored memory choice is valid for. The number goes up when the engine's memory use changes.
    fn choice_key(&self) -> String {
        let fp = |g: &GgufFile| LoopyPack::fingerprint_hex(&LoopyPack::effective_fingerprint(g));
        format!(
            "3/{}/{}/{}/{}",
            self.device.name(),
            gpu_limit(&self.device) >> 20,
            LoopyPack::fingerprint_hex(&self.target.fingerprint()),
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
        let all = self.target.glimmer_config().map_err(failed)?.n_layers;
        // Without a drafter there is nothing to choose.
        let base = if self.drafter.is_some() { self.opts.resident_layers_override } else { None };
        let base = base.unwrap_or(all).min(all);
        let mut choice = MemoryChoice::load(state, &self.choice_key(), base);
        let enough_memory = self.device.available_memory_bytes() >= MIN_AVAILABLE_BYTES;
        // Avoid tuning for a temporary kernel choice, or promoting a load that
        // was using the safe setup. A tighter memory limit still wins.
        #[cfg(target_os = "ios")]
        let (enough_memory, may_measure) = if loopy_metal::q4q_nax::skipping_interrupted_check() {
            (enough_memory && choice.running.is_some_and(|s| s.layers > base), false)
        } else {
            (enough_memory, may_measure)
        };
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

/// Consume the first interrupted accelerator check before applying crash recovery.
#[no_mangle]
pub extern "C" fn loopy_glimmer_take_interrupted_check() -> bool {
    #[cfg(target_os = "ios")]
    {
        loopy_metal::q4q_nax::take_interrupted_check()
    }
    #[cfg(not(target_os = "ios"))]
    {
        false
    }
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
    // A recovery launch uses temporary kernels. Keep its timings out of the stored comparison.
    #[cfg(target_os = "ios")]
    let hot = hot || loopy_metal::q4q_nax::skipping_interrupted_check();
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
pub unsafe extern "C" fn loopy_glimmer_ring_report(
    handle: *const LoopyGlimmerHandle,
    out_buf: *mut c_char,
    out_len: usize,
) -> i32 {
    if handle.is_null() || out_buf.is_null() || out_len == 0 {
        return 0;
    }
    let report = (*handle).engine.ring_report();
    write_err(out_buf, out_len, &report);
    report.len().min(out_len - 1) as i32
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
    h.sync_reasoning_strength();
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
    h.sync_reasoning_strength();
    h.unsaved = None;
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
    loopy_glimmer_chat_with_restore_check(
        handle, messages, n_messages, max_new_tokens, on_token, None, user_data, out_stats, err_buf, err_buf_len,
    )
}

#[no_mangle]
pub unsafe extern "C" fn loopy_glimmer_chat_with_restore_check(
    handle: *mut LoopyGlimmerHandle,
    messages: *const LoopyChatMessage,
    n_messages: usize,
    max_new_tokens: u32,
    on_token: LoopyTokenCallback,
    keep_restoring: Option<unsafe extern "C" fn(*mut c_void) -> bool>,
    user_data: *mut c_void,
    out_stats: *mut LoopyGlimmerStats,
    err_buf: *mut c_char,
    err_buf_len: usize,
) -> i32 {
    if handle.is_null() || messages.is_null() || n_messages == 0 {
        write_err(err_buf, err_buf_len, "handle or messages missing");
        return -1;
    }
    let mut chat = Vec::with_capacity(n_messages);
    for m in std::slice::from_raw_parts(messages, n_messages) {
        let Some(text) = cstr_to_str(m.text) else {
            write_err(err_buf, err_buf_len, "message text is null or invalid UTF-8");
            return -2;
        };
        let role = if m.from_user { ChatRole::User } else { ChatRole::Assistant };
        chat.push((role, text));
    }
    let h = &mut *handle;
    h.sync_reasoning_strength();
    let check = || keep_restoring.is_none_or(|cb| cb(user_data));
    let res = h.chat_prompt(&chat, check).and_then(|ids| {
        h.run(&ids, max_new_tokens, on_token, user_data, out_stats)?;
        h.unsaved = h.context_file.as_ref().map(|_| (ids.len(), h.prompt.context_note(&chat)));
        Ok(())
    });
    finish_call(res, err_buf, err_buf_len)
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
        let h = &mut *handle;
        h.new_chat();
        h.unsaved = None;
        h.restore_pending = false;
        h.context_report.clear();
        if let Some((path, _)) = &h.context_file {
            remove_saved_context(path);
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn loopy_glimmer_set_context_file(
    handle: *mut LoopyGlimmerHandle,
    path: *const c_char,
    app_version: *const c_char,
) {
    if handle.is_null() {
        return;
    }
    let h = &mut *handle;
    let file = cstr_to_str(path).filter(|p| !p.is_empty()).map(|p| {
        (p.into(), cstr_to_str(app_version).unwrap_or_default().into())
    });
    if h.context_file != file {
        // Never write a pending save into a newly selected file.
        h.unsaved = None;
        h.context_report.clear();
        h.context_file = file;
        h.restore_pending = h.context_file.is_some();
        if let Some((path, _)) = &h.context_file {
            // Left over if the app was closed while it saved.
            remove_unfinished_context(path);
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn loopy_glimmer_save_context(
    handle: *mut LoopyGlimmerHandle,
    keep_going: LoopyProgressCallback,
    user_data: *mut c_void,
) -> i32 {
    if handle.is_null() {
        return -1;
    }
    let h = &mut *handle;
    let (Some((path, version)), Some((keep, note))) = (&h.context_file, &h.unsaved) else {
        return 1;
    };
    let start = std::time::Instant::now();
    let go_on = |done, total| keep_going.is_none_or(|cb| cb(done, total, user_data));
    let (code, report) = match h.engine.save_context(path, *keep, version, note, go_on) {
        Ok(Some(bytes)) => {
            let ms = start.elapsed().as_secs_f64() * 1e3;
            (0, format!("saved {keep} tokens, {:.0} MB in {ms:.0} ms", bytes as f64 / 1e6))
        }
        Ok(None) => (1, "not saved: no use for the next turn, or the disk is nearly full".into()),
        Err(loopy_engine::EngineError::Cancelled) => (2, "saving was cancelled".into()),
        Err(e) => (-4, e.to_string()),
    };
    if code == 0 {
        h.unsaved = None;
    }
    h.context_report = report;
    code
}

#[no_mangle]
pub unsafe extern "C" fn loopy_glimmer_context_report(
    handle: *const LoopyGlimmerHandle,
    out_buf: *mut c_char,
    out_len: usize,
) {
    if !handle.is_null() {
        write_err(out_buf, out_len, &(*handle).context_report);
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
pub extern "C" fn loopy_glimmer_signal_memory_warning() {
    loopy_engine::glimmer::signal_memory_warning();
}

#[no_mangle]
pub unsafe extern "C" fn loopy_glimmer_set_thermal_state(
    handle: *mut LoopyGlimmerHandle,
    thermal_state: u32,
) {
    if !handle.is_null() {
        (*handle)
            .thermal_level
            .store(thermal_state, std::sync::atomic::Ordering::Release);
    }
}

#[no_mangle]
pub unsafe extern "C" fn loopy_glimmer_set_reasoning_strength(
    handle: *mut LoopyGlimmerHandle,
    reasoning_strength: u32,
) {
    if !handle.is_null() {
        (*handle).reasoning_strength.store(
            resolve_reasoning_strength(reasoning_strength),
            std::sync::atomic::Ordering::Release,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `LoopyGlimmerConfig::pack_dir` mutates the process-wide `LOOPY_PACK_DIR` env var, which
    /// every `loopy_glimmer_create` call reads when resolving `.lpack` / `.head1b` sidecars.
    /// Tests with `pack_dir == null` take a shared read lock (running concurrently with each other);
    /// tests that set `pack_dir` take an exclusive write lock and restore `LOOPY_PACK_DIR` on drop.
    static PACK_DIR: std::sync::RwLock<()> = std::sync::RwLock::new(());

    struct PackDirExclusiveGuard {
        _guard: std::sync::RwLockWriteGuard<'static, ()>,
        prev: Option<std::ffi::OsString>,
    }

    impl Drop for PackDirExclusiveGuard {
        fn drop(&mut self) {
            match self.prev.take() {
                Some(v) => std::env::set_var("LOOPY_PACK_DIR", v),
                None => std::env::remove_var("LOOPY_PACK_DIR"),
            }
        }
    }

    fn lock_pack_dir_exclusive() -> PackDirExclusiveGuard {
        let guard = PACK_DIR.write().unwrap_or_else(|e| e.into_inner());
        let prev = std::env::var_os("LOOPY_PACK_DIR");
        PackDirExclusiveGuard { _guard: guard, prev }
    }

    fn lock_pack_dir_shared() -> std::sync::RwLockReadGuard<'static, ()> {
        PACK_DIR.read().unwrap_or_else(|e| e.into_inner())
    }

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

    /// The random weights would end a reply after a few tokens.
    fn never_stop(h: *mut LoopyGlimmerHandle) {
        unsafe { (*h).stop_ids.clear() };
    }

    #[test]
    fn the_ring_report_says_why_a_chat_is_read_again() {
        let _pack_rd = lock_pack_dir_shared();
        let path = std::env::temp_dir().join(format!("loopy_ffi_rings_{}.gguf", std::process::id()));
        let spec = MiniGlimmerSpec { sliding_window: 64, ..Default::default() };
        std::fs::write(&path, build_mini_glimmer_gguf(&spec)).unwrap();
        let path_c = CString::new(path.to_str().unwrap()).unwrap();
        let mut cfg = loopy_glimmer_default_config();
        cfg.ctx_len = 2048;
        cfg.resident_layers_override = 8;
        let mut err = [0 as c_char; 512];
        let h = unsafe { loopy_glimmer_create(path_c.as_ptr(), std::ptr::null(), &cfg, err.as_mut_ptr(), err.len()) };
        assert!(!h.is_null(), "{}", unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy());
        never_stop(h);
        let long = CString::new("word ".repeat(40)).unwrap();
        let mut ask = |max: u32| unsafe {
            let msg = LoopyChatMessage { from_user: true, text: long.as_ptr() };
            let (mut st, null) = (LoopyGlimmerStats::default(), std::ptr::null_mut());
            assert_eq!(loopy_glimmer_chat(h, &msg, 1, max, None, null, &mut st, err.as_mut_ptr(), err.len()), 0);
            st.cached_tokens
        };
        let report = || {
            let mut buf = [0 as c_char; 256];
            let len = unsafe { loopy_glimmer_ring_report(h, buf.as_mut_ptr(), buf.len()) };
            let text = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned();
            assert_eq!(len as usize, text.len());
            text
        };
        ask(100);
        assert!(ask(8) > 0 && !report().contains("held back"), "{}", report());
        // For this engine only: the signal would reach those of the tests that run at the same time.
        unsafe { loopy_glimmer_memory_warning(h) };
        ask(100);
        assert_eq!(ask(8), 0);
        assert!(report().contains("held back (memory warning), turns read again: 1"), "{}", report());
        unsafe { loopy_glimmer_reset(h) };
        ask(100);
        assert!(ask(8) > 0 && !report().contains("held back"), "{}", report());
        unsafe { loopy_glimmer_destroy(h) };
        let _ = std::fs::remove_file(&path);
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
        let _pack_rd = lock_pack_dir_shared();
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
            assert_eq!((*h).thermal_level.load(std::sync::atomic::Ordering::Acquire), 2);
            assert_eq!(
                (*h).engine.thermal_level(),
                2,
                "loopy_glimmer_set_thermal_state must update engine thermal level lock-free before sync_thermal_level"
            );
            assert_eq!((*h).sync_thermal_level(), 2);
            assert_eq!((*h).applied_thermal_level, 2);
            loopy_glimmer_set_thermal_state(h, 3);
            assert_eq!((*h).engine.thermal_level(), 3);
            // Concurrent thread-safe atomic update mirrors loopy_glimmer_cancel.
            let h_addr = h as usize;
            std::thread::spawn(move || {
                loopy_glimmer_set_thermal_state(h_addr as *mut LoopyGlimmerHandle, 1);
            })
            .join()
            .unwrap();
            assert_eq!((*h).thermal_level.load(std::sync::atomic::Ordering::Acquire), 1);
            assert_eq!((*h).engine.thermal_level(), 1);
            loopy_glimmer_reset(h);
            loopy_glimmer_destroy(h);
        }

        let _ = std::fs::remove_file(&model_path);
        let _ = std::fs::remove_file(&draft_path);
    }

    #[test]
    fn diagnostics_add_up_and_probes_keep_the_conversation() {
        let _pack_rd = lock_pack_dir_shared();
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
        let _pack_rd = lock_pack_dir_shared();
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
    fn only_verified_replies_can_trigger_a_persisted_fallback() {
        let _pack_rd = lock_pack_dir_shared();
        let dir = std::env::temp_dir().join(format!("loopy_ffi_fallback_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("t.gguf"), build_mini_glimmer_gguf(&Default::default())).unwrap();
        std::fs::write(dir.join("d.gguf"), build_mini_dflash2_gguf(&Default::default())).unwrap();
        let c = |name: &str| CString::new(dir.join(name).to_str().unwrap()).unwrap();
        let (model, draft, state) = (c("t.gguf"), c("d.gguf"), c("choice.json"));
        let path = dir.join("choice.json");
        let mut cfg = loopy_glimmer_default_config();
        cfg.ctx_len = 2048;
        cfg.resident_layers_override = 4;
        cfg.max_tok = 8; // Prompt chunks are as wide as the passes measured for fallback.
        let mut files = unsafe { GlimmerFiles::open(model.as_ptr(), draft.as_ptr(), &cfg) }.unwrap();
        files.opts.tree_nodes = 7;
        let mut choice = MemoryChoice::load(&path, &files.choice_key(), 4);
        choice.layers = Some(8);
        // A fast reference makes every actual mini-model verification unambiguously slow.
        choice.measured = vec![(4, StepTime { target: 0.01, ..Default::default() })];
        choice.save(&path).unwrap();
        let load = || {
            let mut h = files.load_measured(&path, true, &mut || panic!("already measured")).unwrap();
            h.stop_ids.clear();
            h
        };

        extern "C" fn progress(_: *const c_char, _: bool, ud: *mut c_void) -> bool {
            let remaining = unsafe { &mut *ud.cast::<usize>() };
            *remaining -= 1;
            *remaining > 0
        }
        let reply = |h: &mut LoopyGlimmerHandle, limit, hot, cancel, streak| {
            h.new_chat();
            let text = CString::new(if cancel || limit == 1 { "a".repeat(128) } else { "one".into() }).unwrap();
            let msg = LoopyChatMessage { from_user: true, text: text.as_ptr() };
            let mut st = LoopyGlimmerStats::default();
            let mut err = [0 as c_char; 512];
            let mut remaining = if cancel { 10 } else { usize::MAX };
            let ud = (&mut remaining as *mut usize).cast();
            let rc = unsafe { loopy_glimmer_chat(h, &msg, 1, limit, Some(progress), ud, &mut st, err.as_mut_ptr(), err.len()) };
            assert_eq!(rc, 0, "{}", unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy());
            let expected = if cancel { (FINISH_CANCELLED, 0) } else { (FINISH_LENGTH, limit) };
            assert_eq!((st.finish_reason, st.generated_tokens), expected);
            assert!(st.avg_verify_tokens <= 8.0);
            let switched = unsafe { loopy_glimmer_note_reply(h, state.as_ptr(), hot) };
            assert_eq!(switched, streak == 3 && st.n_resident_layers == 8);
            let c = MemoryChoice::read(&path).unwrap();
            assert_eq!(c.slow_replies, streak);
            assert_eq!(c.layers, Some(if streak == 3 { 4 } else { 8 }));
        };
        let mut h = load();
        reply(&mut h, 1, false, false, 0);
        reply(&mut h, 40, false, false, 1);
        reply(&mut h, 40, true, false, 1);
        reply(&mut h, 3, false, false, 1);
        reply(&mut h, 40, false, false, 2);
        reply(&mut h, 40, false, true, 2);
        reply(&mut h, 40, false, false, 3);
        assert_eq!(h.engine.n_resident_layers(), 8);
        drop(h);
        let mut h = load();
        assert_eq!(h.engine.n_streamed_layers(), 4);
        reply(&mut h, 40, false, false, 3);
        drop(h);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_chat_longer_than_the_window_keeps_its_context() {
        let _pack_rd = lock_pack_dir_shared();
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
            never_stop(h);
            assert_eq!(chat(&[c"one"], 100).generated_tokens, 100);
            // Asking again takes back more than the 64 spare positions of a normal ring.
            let next = chat(&[c"one"], 8);
            assert!(first.prompt_tokens > next.prompt_tokens + 100, "{} {}", first.prompt_tokens, next.prompt_tokens);
            assert!(next.cached_tokens + 30 > next.prompt_tokens, "{how}: {} of {}", next.cached_tokens, next.prompt_tokens);
            unsafe { loopy_glimmer_destroy(h) };
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn chat_reuses_the_context_and_drops_the_oldest_turns() {
        let _pack_rd = lock_pack_dir_shared();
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
        let _pack_rd = lock_pack_dir_shared();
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

            // Once a prompt has gone past the sliding window, the system prompt is read again.
            let long = "word ".repeat(300);
            let (_, st) = ask(&[&long]);
            assert!(st.prompt_tokens as usize > sliding_window);
            unsafe { loopy_glimmer_reset(h) };
            assert_eq!(seq_len(), 0);
            let (again, st) = ask(&["one"]);
            assert_eq!((again.as_str(), st.cached_tokens as usize), (first.as_str(), 0));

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
            unsafe { loopy_glimmer_destroy(h) };
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Writes a small model with a drafter to `dir`.
    fn mini_models(dir: &std::path::Path, sliding_window: usize) -> [CString; 2] {
        let model = build_mini_glimmer_gguf(&MiniGlimmerSpec { sliding_window, ..Default::default() });
        let draft = build_mini_dflash2_gguf(&MiniDFlash2Spec { sliding_window, ..Default::default() });
        std::fs::create_dir_all(dir).unwrap();
        [("m.gguf", model), ("d.gguf", draft)].map(|(name, bytes)| {
            std::fs::write(dir.join(name), bytes).unwrap();
            CString::new(dir.join(name).to_str().unwrap()).unwrap()
        })
    }

    /// The app from launch to exit, with its context file.
    struct App(*mut LoopyGlimmerHandle);

    impl App {
        fn launch(dir: &std::path::Path, models: &[CString; 2], drafter: bool, version: &CStr) -> Self {
            Self::launch_configured(dir, models, drafter, version, false)
        }

        fn launch_configured(dir: &std::path::Path, models: &[CString; 2], drafter: bool, version: &CStr, shorten: bool) -> Self {
            let _pack_rd = lock_pack_dir_shared();
            let mut cfg = loopy_glimmer_default_config();
            cfg.ctx_len = 2048;
            cfg.resident_layers_override = 8;
            assert_eq!(cfg.shorten_long_messages, 1);
            cfg.shorten_long_messages = u8::from(shorten);
            let mut err = [0 as c_char; 512];
            let draft = if drafter { models[1].as_ptr() } else { std::ptr::null() };
            let file = CString::new(dir.join("chat.ctx").to_str().unwrap()).unwrap();
            unsafe {
                let h = loopy_glimmer_create(models[0].as_ptr(), draft, &cfg, err.as_mut_ptr(), err.len());
                assert!(!h.is_null(), "{}", CStr::from_ptr(err.as_ptr()).to_string_lossy());
                assert_eq!(loopy_glimmer_warm_up(h, std::ptr::null_mut(), 0), 0);
                loopy_glimmer_set_context_file(h, file.as_ptr(), version.as_ptr());
                Self(h)
            }
        }

        fn ask(&self, turns: &[&str]) -> (String, LoopyGlimmerStats) {
            self.ask_with_check(turns, None)
        }

        fn ask_with_check(
            &self, turns: &[&str], check: Option<unsafe extern "C" fn(*mut c_void) -> bool>,
        ) -> (String, LoopyGlimmerStats) {
            extern "C" fn collect(piece: *const c_char, _: bool, ud: *mut c_void) -> bool {
                unsafe { (*(ud as *mut String)).push_str(&CStr::from_ptr(piece).to_string_lossy()) };
                true
            }
            let texts: Vec<CString> = turns.iter().map(|t| CString::new(*t).unwrap()).collect();
            let message = |(i, t): (usize, &CString)| LoopyChatMessage { from_user: i % 2 == 0, text: t.as_ptr() };
            let msgs: Vec<_> = texts.iter().enumerate().map(message).collect();
            let (mut out, mut st, mut err) = (String::new(), LoopyGlimmerStats::default(), [0 as c_char; 512]);
            let ud = (&mut out as *mut String).cast::<c_void>();
            let rc = unsafe {
                loopy_glimmer_chat_with_restore_check(
                    self.0, msgs.as_ptr(), msgs.len(), 8, Some(collect), check, ud, &mut st, err.as_mut_ptr(), 512,
                )
            };
            assert_eq!(rc, 0, "{}", unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy());
            (out, st)
        }

        fn save(&self) -> i32 {
            unsafe { loopy_glimmer_save_context(self.0, None, std::ptr::null_mut()) }
        }

        fn report(&self) -> String {
            let mut buf = [0 as c_char; 256];
            unsafe {
                loopy_glimmer_context_report(self.0, buf.as_mut_ptr(), buf.len());
                CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned()
            }
        }
    }

    impl Drop for App {
        fn drop(&mut self) {
            unsafe { loopy_glimmer_destroy(self.0) };
        }
    }

    #[test]
    fn a_chat_goes_on_after_a_relaunch() {
        let dir = std::env::temp_dir().join(format!("loopy_ffi_relaunch_{}", std::process::id()));
        let (long, huge) = ("word ".repeat(60), "word ".repeat(300));
        let mut many = vec!["word word word"; 45];
        many.push("two");
        many.push("three");
        // Short, longer than the window, with dropped turns and with a shortened message.
        let chats = [&["one", "two", "three"][..], &[&long, "two", "three"], &many, &["one", "two", &huge, "four", "five", "six", "seven"]];
        let mut kinds = [0; 3];
        for window in [64, 1024] {
            let models = mini_models(&dir, window);
            // Exercise the longest exchange both with the default and with shortening enabled.
            let cases = chats.map(|c| (c, false)).into_iter().chain([(chats[3], true)]);
            for (drafter, (turns, shorten)) in [true, false].into_iter().flat_map(|d| cases.clone().map(move |c| (d, c))) {
                let launch = || App::launch_configured(&dir, &models, drafter, c"1", shorten);
                let app = launch();
                unsafe { (*app.0).prompt.date = Some("2001-01-01".into()) };
                for n in (1..turns.len()).step_by(2).skip(turns.len().saturating_sub(5) / 2) {
                    app.ask(&turns[..n]);
                }
                assert_eq!((app.save(), app.save()), (0, 1), "saved once: {}", app.report());
                assert!(app.report().starts_with("saved"), "{}", app.report());
                // What the app shows without a relaunch, and after it on the next day.
                let (want, st) = app.ask(turns);
                assert!(st.cached_tokens > st.prompt_tokens / 2, "{} of {}", st.cached_tokens, st.prompt_tokens);
                let state = unsafe { (*app.0).prompt.state() };
                drop(app);
                let app = launch();
                let (got, again) = app.ask(turns);
                assert_eq!(state, unsafe { (*app.0).prompt.state() });
                assert!(app.report().starts_with("restored"), "{}", app.report());
                assert_eq!((got, again.cached_tokens, again.prompt_tokens), (want, st.cached_tokens, st.prompt_tokens));
                assert_eq!(app.save(), 0, "the next turn is saved again");
                // The date, the number of dropped messages and three numbers per shortened one.
                let numbers = state.split(|&b| b == b' ').count();
                assert_eq!(numbers > 2, shorten, "shortening should require explicit opt-in");
                kinds[if numbers > 2 { 2 } else { usize::from(!state.ends_with(b" 0")) }] += 1;
            }
        }
        assert!(kinds.iter().all(|&n| n > 0), "whole, dropped, shortened: {kinds:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_old_chat_with_the_same_first_turn_cannot_change_todays_prompt() {
        let dir = std::env::temp_dir().join(format!("loopy_ffi_next_day_{}", std::process::id()));
        let models = mini_models(&dir, 1024);
        let launch = || App::launch(&dir, &models, true, c"1");
        let shared = "an identical first question that is longer than the spare token count";
        let app = launch();
        unsafe { (*app.0).prompt.date = Some("2001-01-01".into()) };
        app.ask(&[shared, "old answer", "old question"]);
        assert_eq!(app.save(), 0);
        drop(app);

        for first in [shared, "a completely different first message"] {
            let app = launch();
            let turns = [first, "new answer", "new question"];
            let (got, stats) = app.ask(&turns);
            assert!(app.report().contains("another chat"), "{}", app.report());
            let state = unsafe { (*app.0).prompt.state() };
            drop(app);
            let fresh = launch();
            unsafe { loopy_glimmer_set_context_file(fresh.0, std::ptr::null(), std::ptr::null()) };
            let (want, expected) = fresh.ask(&turns);
            assert_eq!(state, unsafe { (*fresh.0).prompt.state() });
            assert_eq!((got, stats.prompt_tokens, stats.cached_tokens), (want, expected.prompt_tokens, expected.cached_tokens));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_context_file_is_only_used_for_its_own_chat() {
        let dir = std::env::temp_dir().join(format!("loopy_ffi_own_chat_{}", std::process::id()));
        let models = mini_models(&dir, 1024);
        let file = dir.join("chat.ctx");
        let launch = |version: &CStr| App::launch(&dir, &models, true, version);
        let app = launch(c"1");
        assert_eq!(app.save(), 1, "nothing was asked yet");
        app.ask(&["one", "two", "three"]);
        assert_eq!(app.save(), 0);
        let saved = std::fs::read(&file).unwrap();
        let next = ["one", "two", "three", "four", "five"];
        let other = ["another chat that is a good deal longer", "two", "three"];
        unsafe { loopy_glimmer_reset(app.0) };
        assert!(!file.exists(), "a new chat deletes the file");
        assert_eq!(app.report(), "");
        assert_eq!(app.save(), 1, "and nothing brings it back");
        assert!(!file.exists());
        let ((want_next, _), (want_other, _)) = (app.ask(&next), { unsafe { loopy_glimmer_reset(app.0) }; app.ask(&other) });
        drop(app);

        // Stop only the disk read after the first KV piece. The normal reply and next save still work.
        static POLLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        extern "C" fn interrupt(_: *mut c_void) -> bool {
            POLLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 3
        }
        std::fs::write(&file, &saved).unwrap();
        let interrupted = launch(c"1");
        assert_eq!(interrupted.ask_with_check(&next, Some(interrupt)).0, want_next);
        assert_eq!(POLLS.load(std::sync::atomic::Ordering::Relaxed), 4);
        assert!(!interrupted.report().starts_with("restored"));
        assert_eq!(std::fs::read(&file).unwrap(), saved);
        assert_eq!(interrupted.save(), 0);
        drop(interrupted);

        let mut damaged = saved.clone();
        *damaged.last_mut().unwrap() ^= 1;
        let cut = &saved[..saved.len() / 2];
        // File, app version, messages, right answer and what the report says.
        for (bytes, version, turns, want, why) in [
            (&saved[..], c"1", &next[..], &want_next, "restored"),
            (&saved, c"1", &other, &want_other, "another chat"),
            (&saved, c"2", &next, &want_next, "app version"),
            (&damaged, c"1", &next, &want_next, "damaged"),
            (cut, c"1", &next, &want_next, "size"),
            (b"", c"1", &next, &want_next, "not a context file"),
        ] {
            std::fs::write(&file, bytes).unwrap();
            // Left by an app that was closed while it saved.
            std::fs::write(file.with_extension("ctx.part"), cut).unwrap();
            let app = launch(version);
            assert!(!file.with_extension("ctx.part").exists());
            assert_eq!(&app.ask(turns).0, want, "{why}");
            assert!(app.report().contains(why), "{why}: {}", app.report());
            assert_eq!(app.save(), 0, "and the file is replaced");
            assert_ne!(std::fs::read(&file).unwrap(), bytes);
        }
        // Cleared before anything was asked.
        let app = launch(c"1");
        unsafe { loopy_glimmer_reset(app.0) };
        assert!(!file.exists());
        app.ask(&next);
        assert_eq!(app.report(), "");
        let switched = dir.join("other.ctx");
        let path = CString::new(switched.to_str().unwrap()).unwrap();
        unsafe { loopy_glimmer_set_context_file(app.0, path.as_ptr(), c"1".as_ptr()) };
        assert_eq!(app.save(), 1);
        assert!(!switched.exists(), "a pending save belongs to its original file");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn slim_prepare_halves_disk_and_matches_full_gguf() {
        check_slim_roundtrip(false);
    }

    #[test]
    fn slim_q8_head_matches_full_gguf_with_drafter() {
        check_slim_roundtrip(true);
    }

    fn check_slim_roundtrip(q8_head: bool) {
        let _only_one = lock_pack_dir_exclusive();
        let dir = std::env::temp_dir().join(format!("loopy_ffi_slim_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let full_target = dir.join("target.gguf");
        let slim_target = dir.join("target.slim.gguf");
        let full_draft = dir.join("draft.gguf");
        let slim_draft = dir.join("draft.slim.gguf");
        std::fs::write(&full_target, build_mini_glimmer_gguf(&MiniGlimmerSpec { q8_head, ..Default::default() })).unwrap();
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
            if q8_head {
                assert!(std::fs::read_dir(&dir).unwrap().flatten()
                    .any(|f| f.path().extension().is_some_and(|ext| ext == "head1b")));
            }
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
            assert!((*h_slim).engine.head_disk_refine_enabled());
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
        let _only_one = lock_pack_dir_exclusive();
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

    #[test]
    fn slim_drafter_requantizes_fc_q3k_and_selectors_q5_0_with_exact_parity() {
        let _only_one = lock_pack_dir_exclusive();
        let dir = std::env::temp_dir().join(format!("loopy_ffi_slim_rq_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let full_target = dir.join("target.gguf");
        let slim_target = dir.join("target.slim.gguf");
        let full_draft = dir.join("draft.gguf");
        let slim_draft = dir.join("draft.slim.gguf");

        let dspec = MiniDFlash2Spec {
            selector_rank: 32,
            ..MiniDFlash2Spec::default()
        };
        std::fs::write(&full_target, build_mini_glimmer_gguf(&MiniGlimmerSpec::default())).unwrap();
        std::fs::write(&full_draft, build_mini_dflash2_gguf(&dspec)).unwrap();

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
            let mut cfg = loopy_glimmer_default_config();
            cfg.ctx_len = 128;
            cfg.raw_prompt = 1;
            cfg.max_tok = 64;
            cfg.pack_dir = dir_c.as_ptr();
            let prompt = CString::new("Hello requant!").unwrap();

            // Reference output from full un-requantized GGUFs.
            let h_full = loopy_glimmer_create(ft_c.as_ptr(), fd_c.as_ptr(), &cfg, err.as_mut_ptr(), err.len());
            assert!(!h_full.is_null(), "{}", CStr::from_ptr(err.as_ptr()).to_string_lossy());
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

            // Prepare slim target & drafter (requantizes fc -> Q3_K and selectors -> Q5_0).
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
            assert_eq!(
                loopy_glimmer_prepare_slim(
                    fd_c.as_ptr(),
                    dir_c.as_ptr(),
                    sd_c.as_ptr(),
                    true,
                    None,
                    std::ptr::null_mut(),
                    err.as_mut_ptr(),
                    err.len(),
                ),
                0
            );
            std::fs::remove_file(&full_target).unwrap();
            std::fs::remove_file(&full_draft).unwrap();

            // Verify requantized tensor types in drafter `.slim.gguf` and absence of `fc.weight` in `.lpack`.
            let sg = GgufFile::open(&slim_draft).unwrap();
            assert_eq!(sg.tensor("fc.weight").unwrap().ggml_type, GgmlType::Q3_K);
            assert_eq!(sg.tensor("selector_predecessor.weight").unwrap().ggml_type, GgmlType::Q5_0);
            assert_eq!(sg.tensor("selector_successor.weight").unwrap().ggml_type, GgmlType::Q5_0);
            let fp_hex = LoopyPack::fingerprint_hex(&LoopyPack::effective_fingerprint(&sg));
            let dpack = LoopyPack::open(dir.join(format!("{fp_hex}.lpack"))).unwrap();
            assert!(dpack.entry("fc.weight").is_none(), "fc.weight must not be duplicated in .lpack");

            // 1. Load & run with resident drafter (`fc.weight` mapped zero-copy from `.slim.gguf`).
            let h_res = loopy_glimmer_create(st_c.as_ptr(), sd_c.as_ptr(), &cfg, err.as_mut_ptr(), err.len());
            assert!(!h_res.is_null(), "{}", CStr::from_ptr(err.as_ptr()).to_string_lossy());
            let mut out_res = String::new();
            let mut st_res = LoopyGlimmerStats::default();
            assert_eq!(
                loopy_glimmer_generate(
                    h_res,
                    prompt.as_ptr(),
                    10,
                    Some(collect),
                    (&mut out_res as *mut String).cast::<c_void>(),
                    &mut st_res,
                    err.as_mut_ptr(),
                    err.len(),
                ),
                0
            );
            assert_eq!(out_res, ref_out, "requantized slim drafter (resident) diverged from target!");
            loopy_glimmer_destroy(h_res);

            // 2. Load & run with streamed drafter (`fc.weight` streamed via MTLIO from `.slim.gguf`
            //    while `blk.*` stream from `.lpack`!).
            std::env::set_var("LOOPY_GLIMMER_STREAM_DRAFTER", "1");
            let h_str = loopy_glimmer_create(st_c.as_ptr(), sd_c.as_ptr(), &cfg, err.as_mut_ptr(), err.len());
            std::env::remove_var("LOOPY_GLIMMER_STREAM_DRAFTER");
            assert!(!h_str.is_null(), "{}", CStr::from_ptr(err.as_ptr()).to_string_lossy());
            let mut out_str = String::new();
            let mut st_str = LoopyGlimmerStats::default();
            assert_eq!(
                loopy_glimmer_generate(
                    h_str,
                    prompt.as_ptr(),
                    10,
                    Some(collect),
                    (&mut out_str as *mut String).cast::<c_void>(),
                    &mut st_str,
                    err.as_mut_ptr(),
                    err.len(),
                ),
                0
            );
            assert_eq!(out_str, ref_out, "requantized slim drafter (streamed) diverged from target!");
            loopy_glimmer_destroy(h_str);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn migrate_legacy_q4q_ilv4_packs_atomically_for_target_and_drafter() {
        use loopy_gguf::{
            q4q_ilv4_words, PackedLayout, LOOPY_PACK_MAGIC, LOOPY_PACK_PAGE_ALIGN,
            LOOPY_PACK_TENSOR_ALIGN, LOOPY_PACK_VERSION,
        };
        let _only_one = lock_pack_dir_exclusive();
        let dir = std::env::temp_dir().join(format!("loopy_ffi_ilv4_mig_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Rewrite a `Q4qIlv4Pair` `.lpack` into a genuine legacy `Q4qIlv4` `.lpack` (inverse
        // packing of every `Q4qIlv4Pair` entry while preserving `Raw` entries & fingerprint).
        fn rewrite_pair_pack_as_legacy_ilv4(pack_path: &std::path::Path) -> usize {
            let pack = LoopyPack::open(pack_path).unwrap();
            let fp = pack.source_fingerprint();
            let fp_hex = LoopyPack::fingerprint_hex(&fp);
            let src_raw = std::fs::read(pack_path).unwrap();
            let src_file_len = u64::from_le_bytes(src_raw[56..64].try_into().unwrap()) as usize;
            let align_up = |v: usize, a: usize| (v + a - 1) & !(a - 1);

            let mut data = Vec::<u8>::new();
            let mut entries_json = Vec::<String>::new();
            let mut n_converted = 0usize;

            for e in pack.entries() {
                match &e.layout {
                    &PackedLayout::Q4qIlv4Pair {
                        ggml_type,
                        n_rows,
                        n_cols,
                        offset,
                        byte_size,
                    } => {
                        let words = q4q_ilv4_words(ggml_type).unwrap();
                        let payload_words = words - 1;
                        let n_blocks = n_cols / 256;
                        let n_groups = n_rows / 4;
                        let src_bytes = &pack.data_slice()[offset..offset + byte_size];
                        let new_off = align_up(data.len(), LOOPY_PACK_TENSOR_ALIGN);
                        data.resize(new_off, 0);
                        let legacy_size = n_groups * n_blocks * words * 16;
                        let mut legacy = vec![0u8; legacy_size];
                        let pair_stride = 16 + 2 * payload_words * 16;
                        let blk_stride = words * 16;
                        for g in 0..n_groups {
                            for p in 0..(n_blocks / 2) {
                                let pair_in = &src_bytes[(g * (n_blocks / 2) + p) * pair_stride..];
                                let b0 = g * n_blocks + 2 * p;
                                let b1 = b0 + 1;
                                for r in 0..4 {
                                    let d0 = u16::from_le_bytes([pair_in[4 * r], pair_in[4 * r + 1]]);
                                    let d1 = u16::from_le_bytes([pair_in[4 * r + 2], pair_in[4 * r + 3]]);
                                    legacy[b0 * blk_stride + 4 * r..b0 * blk_stride + 4 * r + 4]
                                        .copy_from_slice(&(d0 as u32).to_le_bytes());
                                    legacy[b1 * blk_stride + 4 * r..b1 * blk_stride + 4 * r + 4]
                                        .copy_from_slice(&(d1 as u32).to_le_bytes());
                                }
                                let p_bytes = payload_words * 16;
                                legacy[b0 * blk_stride + 16..b0 * blk_stride + 16 + p_bytes]
                                    .copy_from_slice(&pair_in[16..16 + p_bytes]);
                                legacy[b1 * blk_stride + 16..b1 * blk_stride + 16 + p_bytes]
                                    .copy_from_slice(&pair_in[16 + p_bytes..16 + 2 * p_bytes]);
                            }
                        }
                        data.extend_from_slice(&legacy);
                        entries_json.push(format!(
                            "{{\"name\":\"{}\",\"layout\":{{\"Q4qIlv4\":{{\"ggml_type\":\"{:?}\",\"n_rows\":{},\"n_cols\":{},\"words\":{},\"offset\":{},\"byte_size\":{}}}}}}}",
                            e.name, ggml_type, n_rows, n_cols, words, new_off, legacy_size
                        ));
                        n_converted += 1;
                    }
                    &PackedLayout::Raw {
                        ggml_type,
                        dims,
                        ndims,
                        offset,
                        byte_size,
                    } => {
                        let new_off = align_up(data.len(), LOOPY_PACK_TENSOR_ALIGN);
                        data.resize(new_off, 0);
                        data.extend_from_slice(&pack.data_slice()[offset..offset + byte_size]);
                        entries_json.push(format!(
                            "{{\"name\":\"{}\",\"layout\":{{\"Raw\":{{\"ggml_type\":\"{:?}\",\"dims\":[{},{},{},{}],\"ndims\":{},\"offset\":{},\"byte_size\":{}}}}}}}",
                            e.name, ggml_type, dims[0], dims[1], dims[2], dims[3], ndims, new_off, byte_size
                        ));
                    }
                    other => panic!("unexpected layout in mini pack: {other:?}"),
                }
            }
            let data_len = align_up(data.len(), LOOPY_PACK_PAGE_ALIGN);
            data.resize(data_len, 0);
            let manifest = format!(
                "{{\"version\":{},\"source_file_len\":{},\"source_fingerprint\":\"{}\",\"entries\":[{}]}}",
                LOOPY_PACK_VERSION,
                src_file_len,
                fp_hex,
                entries_json.join(",")
            );
            let manifest_bytes = manifest.as_bytes();
            let data_offset = align_up(64 + manifest_bytes.len(), LOOPY_PACK_PAGE_ALIGN);
            let mut out = vec![0u8; data_offset + data_len];
            out[0..4].copy_from_slice(&LOOPY_PACK_MAGIC);
            out[4..8].copy_from_slice(&LOOPY_PACK_VERSION.to_le_bytes());
            out[8..12].copy_from_slice(&(LOOPY_PACK_PAGE_ALIGN as u32).to_le_bytes());
            out[12..16].copy_from_slice(&(entries_json.len() as u32).to_le_bytes());
            out[16..32].copy_from_slice(&fp);
            out[32..40].copy_from_slice(&(manifest_bytes.len() as u64).to_le_bytes());
            out[40..48].copy_from_slice(&(data_offset as u64).to_le_bytes());
            out[48..56].copy_from_slice(&(data_len as u64).to_le_bytes());
            out[56..64].copy_from_slice(&(src_file_len as u64).to_le_bytes());
            out[64..64 + manifest_bytes.len()].copy_from_slice(manifest_bytes);
            out[data_offset..].copy_from_slice(&data);
            drop(pack);
            std::fs::write(pack_path, &out).unwrap();
            n_converted
        }

        let full_target = dir.join("target.gguf");
        let slim_target = dir.join("target.slim.gguf");
        let full_draft = dir.join("draft.gguf");
        let slim_draft = dir.join("draft.slim.gguf");

        let tspec = MiniGlimmerSpec {
            hidden_size: 512,
            ff_dim: 512,
            ..MiniGlimmerSpec::default()
        };
        let dspec = MiniDFlash2Spec {
            hidden_size: 512,
            ff_dim: 512,
            selector_rank: 32,
            ..MiniDFlash2Spec::default()
        };
        std::fs::write(&full_target, build_mini_glimmer_gguf(&tspec)).unwrap();
        std::fs::write(&full_draft, build_mini_dflash2_gguf(&dspec)).unwrap();

        let ft_c = CString::new(full_target.to_str().unwrap()).unwrap();
        let st_c = CString::new(slim_target.to_str().unwrap()).unwrap();
        let fd_c = CString::new(full_draft.to_str().unwrap()).unwrap();
        let sd_c = CString::new(slim_draft.to_str().unwrap()).unwrap();
        let dir_c = CString::new(dir.to_str().unwrap()).unwrap();
        let mut err = [0 as c_char; 512];

        unsafe {
            assert_eq!(
                loopy_glimmer_prepare_slim(
                    ft_c.as_ptr(), dir_c.as_ptr(), st_c.as_ptr(), false,
                    None, std::ptr::null_mut(), err.as_mut_ptr(), err.len(),
                ),
                0
            );
            assert_eq!(
                loopy_glimmer_prepare_slim(
                    fd_c.as_ptr(), dir_c.as_ptr(), sd_c.as_ptr(), true,
                    None, std::ptr::null_mut(), err.as_mut_ptr(), err.len(),
                ),
                0
            );
        }

        // Rebuild target & drafter packs with `IQ2_XXS` FFN tensors, then rewrite them into
        // legacy `Q4qIlv4` layout (simulating pre-pair on-device `.lpack` installs).
        let tg_full = GgufFile::open(&full_target).unwrap();
        let tfp_hex = LoopyPack::fingerprint_hex(&LoopyPack::effective_fingerprint(&tg_full));
        let tpack_path = dir.join(format!("{tfp_hex}.lpack"));
        let mut t_req = std::collections::HashMap::new();
        t_req.insert("blk.0.ffn_gate.weight", GgmlType::IQ2_XXS);
        t_req.insert("blk.0.ffn_up.weight", GgmlType::IQ2_XXS);
        let t_excl: std::collections::HashSet<&str> =
            ["token_embd.weight", "output.weight"].into_iter().collect();
        LoopyPack::build_to_path_low_memory_with_requant(&tg_full, &tpack_path, &t_excl, &t_req, &|_, _| true).unwrap();
        assert_eq!(rewrite_pair_pack_as_legacy_ilv4(&tpack_path), 2);

        let dg_full = GgufFile::open(&full_draft).unwrap();
        let dfp_hex = LoopyPack::fingerprint_hex(&LoopyPack::effective_fingerprint(&dg_full));
        let dpack_path = dir.join(format!("{dfp_hex}.lpack"));
        let mut d_req = std::collections::HashMap::new();
        d_req.insert("blk.0.ffn_gate.weight", GgmlType::IQ2_XXS);
        d_req.insert("blk.0.ffn_up.weight", GgmlType::IQ2_XXS);
        let d_excl: std::collections::HashSet<&str> =
            ["fc.weight", "selector_predecessor.weight", "selector_successor.weight"].into_iter().collect();
        LoopyPack::build_to_path_low_memory_with_requant(&dg_full, &dpack_path, &d_excl, &d_req, &|_, _| true).unwrap();
        assert_eq!(rewrite_pair_pack_as_legacy_ilv4(&dpack_path), 2);

        std::fs::remove_file(&full_target).unwrap();
        std::fs::remove_file(&full_draft).unwrap();

        let t_saved_expected = LoopyPack::inspect_ilv4_pair_upgrade_savings(&tpack_path).unwrap();
        let d_saved_expected = LoopyPack::inspect_ilv4_pair_upgrade_savings(&dpack_path).unwrap();
        assert!(t_saved_expected > 0 && d_saved_expected > 0);
        let t_bytes_before = std::fs::read(&tpack_path).unwrap();
        let own_dir_files = |d: &std::path::Path| -> Vec<String> {
            let mut names: Vec<String> = std::fs::read_dir(d)
                .unwrap()
                .filter_map(|e| e.ok())
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|name| {
                    // Ignore any foreign `.head1b` sidecar fingerprints not belonging to this test.
                    !name.ends_with(".head1b")
                        || name.starts_with(&tfp_hex)
                        || name.starts_with(&dfp_hex)
                })
                .collect();
            names.sort();
            names
        };
        let dir_files_before = own_dir_files(&dir);

        extern "C" fn collect(piece: *const c_char, _: bool, ud: *mut c_void) -> bool {
            unsafe { (*(ud as *mut String)).push_str(&CStr::from_ptr(piece).to_string_lossy()) };
            true
        }
        extern "C" fn cancel_progress(_done: u64, _total: u64, _ud: *mut c_void) -> bool {
            false
        }
        extern "C" fn track_progress(done: u64, total: u64, ud: *mut c_void) -> bool {
            let cnt = unsafe { &*(ud as *const std::sync::atomic::AtomicUsize) };
            if done <= total {
                cnt.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            true
        }

        unsafe {
            // 1. Both legacy packs are detected by `loopy_glimmer_needs_migration`.
            assert!(loopy_glimmer_needs_migration(st_c.as_ptr(), dir_c.as_ptr(), false));
            assert!(loopy_glimmer_needs_migration(sd_c.as_ptr(), dir_c.as_ptr(), true));

            // 2. Reference generation before migration.
            let mut cfg = loopy_glimmer_default_config();
            cfg.ctx_len = 128;
            cfg.raw_prompt = 1;
            cfg.max_tok = 64;
            cfg.pack_dir = dir_c.as_ptr();
            let prompt = CString::new("Hello ilv4 pair!").unwrap();
            let h_before = loopy_glimmer_create(st_c.as_ptr(), sd_c.as_ptr(), &cfg, err.as_mut_ptr(), err.len());
            assert!(!h_before.is_null(), "{}", CStr::from_ptr(err.as_ptr()).to_string_lossy());
            let mut out_before = String::new();
            let mut st_before = LoopyGlimmerStats::default();
            assert_eq!(
                loopy_glimmer_generate(
                    h_before, prompt.as_ptr(), 10, Some(collect),
                    (&mut out_before as *mut String).cast::<c_void>(), &mut st_before,
                    err.as_mut_ptr(), err.len(),
                ),
                0
            );
            loopy_glimmer_destroy(h_before);

            // 3. Cancellation leaves the original target pack untouched with zero temp files.
            let rc_cancel = loopy_glimmer_migrate_slim(
                st_c.as_ptr(), dir_c.as_ptr(), false,
                Some(cancel_progress), std::ptr::null_mut(), err.as_mut_ptr(), err.len(),
            );
            assert_ne!(rc_cancel, 0);
            assert_eq!(std::fs::read(&tpack_path).unwrap(), t_bytes_before);
            assert_eq!(own_dir_files(&dir), dir_files_before);
            assert!(loopy_glimmer_needs_migration(st_c.as_ptr(), dir_c.as_ptr(), false));

            // 4. Atomic migration upgrades both target and drafter packs cleanly.
            let progress_calls = std::sync::atomic::AtomicUsize::new(0);
            let rc_t = loopy_glimmer_migrate_slim(
                st_c.as_ptr(), dir_c.as_ptr(), false,
                Some(track_progress), (&progress_calls as *const std::sync::atomic::AtomicUsize) as *mut c_void,
                err.as_mut_ptr(), err.len(),
            );
            assert_eq!(rc_t, 0, "target migrate: {}", CStr::from_ptr(err.as_ptr()).to_string_lossy());
            assert!(progress_calls.load(std::sync::atomic::Ordering::Relaxed) >= 2);
            assert!(!loopy_glimmer_needs_migration(st_c.as_ptr(), dir_c.as_ptr(), false));
            assert_eq!(LoopyPack::inspect_ilv4_pair_upgrade_savings(&tpack_path).unwrap(), 0);

            let rc_d = loopy_glimmer_migrate_slim(
                sd_c.as_ptr(), dir_c.as_ptr(), true,
                Some(track_progress), (&progress_calls as *const std::sync::atomic::AtomicUsize) as *mut c_void,
                err.as_mut_ptr(), err.len(),
            );
            assert_eq!(rc_d, 0, "drafter migrate: {}", CStr::from_ptr(err.as_ptr()).to_string_lossy());
            assert!(!loopy_glimmer_needs_migration(sd_c.as_ptr(), dir_c.as_ptr(), true));
            assert_eq!(LoopyPack::inspect_ilv4_pair_upgrade_savings(&dpack_path).unwrap(), 0);
            assert_eq!(own_dir_files(&dir), dir_files_before);

            // Verify upgraded layouts are `Q4qIlv4Pair`.
            let tp = LoopyPack::open(&tpack_path).unwrap();
            assert!(matches!(tp.entry("blk.0.ffn_gate.weight").unwrap().layout, PackedLayout::Q4qIlv4Pair { .. }));
            let dp = LoopyPack::open(&dpack_path).unwrap();
            assert!(matches!(dp.entry("blk.0.ffn_gate.weight").unwrap().layout, PackedLayout::Q4qIlv4Pair { .. }));

            // 5. Post-migration inference produces bit-exact output!
            let h_after = loopy_glimmer_create(st_c.as_ptr(), sd_c.as_ptr(), &cfg, err.as_mut_ptr(), err.len());
            assert!(!h_after.is_null(), "{}", CStr::from_ptr(err.as_ptr()).to_string_lossy());
            let mut out_after = String::new();
            let mut st_after = LoopyGlimmerStats::default();
            assert_eq!(
                loopy_glimmer_generate(
                    h_after, prompt.as_ptr(), 10, Some(collect),
                    (&mut out_after as *mut String).cast::<c_void>(), &mut st_after,
                    err.as_mut_ptr(), err.len(),
                ),
                0
            );
            assert_eq!(out_after, out_before, "Q4qIlv4 -> Q4qIlv4Pair migration changed output!");
            loopy_glimmer_destroy(h_after);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn qwen3_reply_stream_splits_think_blocks() {
        let mut tokens: Vec<String> = (0..128).map(|i| format!("{}", char::from(i as u8))).collect();
        let mut token_types = vec![1i32; tokens.len()];
        tokens.push("<think>".into());
        token_types.push(3);
        tokens.push("</think>".into());
        token_types.push(3);
        let mut b = loopy_gguf::GgufBuilder::new()
            .kv_str("general.architecture", "qwen3")
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_array("tokenizer.ggml.tokens", loopy_gguf::GgufArray::String(tokens))
            .kv_array("tokenizer.ggml.token_type", loopy_gguf::GgufArray::I32(token_types));
        b.add_f32_tensor("output_norm.weight", &[4], &[1.0; 4]);
        let g = GgufFile::from_bytes(b.build()).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();

        let mut stream = ReplyStream::new_for_arch(&tok, false, true);
        let (mut reasoning, mut answer) = (String::new(), String::new());
        let mut put = |p: Option<(String, bool)>| {
            if let Some((t, r)) = p {
                if r { reasoning.push_str(&t) } else { answer.push_str(&t) }
            }
        };
        for id in tok.encode("step1</think>final", false).unwrap() {
            put(stream.push(id));
        }
        put(stream.finish());
        assert_eq!(reasoning, "step1");
        assert_eq!(answer, "final");
    }

    #[test]
    fn exl3_ffi_prepare_fingerprint_and_generate() {
        use std::ffi::{CStr, CString};
        use loopy_gguf::{had128_iq2_xxs_row_bytes, quantize_row_iq2_xxs, Exl3Rate};

        let dir = std::env::temp_dir().join(format!("loopy_ffi_exl3_{}", std::process::id()));
        let model_dir = dir.join("model");
        let pack_dir = dir.join("packs");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::create_dir_all(&pack_dir).unwrap();

        let d = 256usize;
        let ff = 512usize;
        let vocab_logical = 128usize;
        let vocab_padded = 128usize;
        let row_bytes = had128_iq2_xxs_row_bytes(d).unwrap();

        let mut emb_table = Vec::with_capacity(vocab_logical * row_bytes);
        for r in 0..vocab_logical {
            let row: Vec<f32> = (0..d)
                .map(|c| (((r * 131 + c * 17) % 19) as f32 - 9.0) * 0.02)
                .collect();
            emb_table.extend_from_slice(&quantize_row_iq2_xxs(&row).unwrap());
        }
        let ones_f16 = |n: usize| -> Vec<u8> {
            let mut v = Vec::with_capacity(n * 2);
            for _ in 0..n {
                v.extend_from_slice(&0x3c00u16.to_le_bytes()); // 1.0f16
            }
            v
        };
        let scale_f16 = |n: usize| -> Vec<u8> {
            let mut v = Vec::with_capacity(n * 2);
            for _ in 0..n {
                v.extend_from_slice(&0x2e66u16.to_le_bytes()); // ~0.1f16
            }
            v
        };
        let zeros_bf16 = vec![0u8; d * 2];
        let ones_bf16 = {
            let mut v = Vec::with_capacity(d * 2);
            for _ in 0..d {
                v.extend_from_slice(&0x3f80u16.to_le_bytes()); // 1.0bf16
            }
            v
        };

        let mut tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = vec![
            ("model.language_model.embed_tokens.weight".into(), "U8", vec![vocab_logical, row_bytes], emb_table),
            ("model.language_model.embed_tokens.had128_su".into(), "F16", vec![d], ones_f16(d)),
            ("model.language_model.layers.0.input_layernorm.weight".into(), "BF16", vec![d], zeros_bf16.clone()),
            ("model.language_model.layers.0.post_attention_layernorm.weight".into(), "BF16", vec![d], zeros_bf16.clone()),
            ("model.language_model.layers.0.pre_feedforward_layernorm.weight".into(), "BF16", vec![d], zeros_bf16.clone()),
            ("model.language_model.layers.0.post_feedforward_layernorm.weight".into(), "BF16", vec![d], zeros_bf16),
            ("model.language_model.norm.weight".into(), "BF16", vec![d], ones_bf16),
        ];
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut add_k2 = |prefix: &str, rows: usize, cols: usize| {
            let n_u32 = (cols / 16) * (rows * Exl3Rate::K2.k2() / 4);
            let mut ora = Vec::with_capacity(n_u32 * 4);
            for _ in 0..n_u32 {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                ora.extend_from_slice(&((seed >> 32) as u32).to_le_bytes());
            }
            tensors.push((format!("{prefix}.weight"), "I32", vec![cols / 16, (rows * Exl3Rate::K2.k2()) / 4], ora));
            tensors.push((format!("{prefix}.qtip_su"), "F16", vec![cols], ones_f16(cols)));
            tensors.push((format!("{prefix}.qtip_sv"), "F16", vec![rows], scale_f16(rows)));
            tensors.push((format!("{prefix}.weight_scale"), "F16", vec![rows, 1], ones_f16(rows)));
        };
        add_k2("model.language_model.layers.0.self_attn.q_proj", d, d);
        add_k2("model.language_model.layers.0.self_attn.k_proj", d, d);
        add_k2("model.language_model.layers.0.self_attn.v_proj", d, d);
        add_k2("model.language_model.layers.0.self_attn.gate_proj", d, d);
        add_k2("model.language_model.layers.0.self_attn.o_proj", d, d);
        add_k2("model.language_model.layers.0.mlp.gate_proj", ff, d);
        add_k2("model.language_model.layers.0.mlp.up_proj", ff, d);
        add_k2("model.language_model.layers.0.mlp.down_proj", d, ff);
        add_k2("lm_head", vocab_padded, d);

        // Write safetensors header manually (no serde_json dependency in loopy-ffi).
        let mut hdr = String::from("{");
        let mut off = 0usize;
        for (i, (name, dt, shape, data)) in tensors.iter().enumerate() {
            if i > 0 {
                hdr.push(',');
            }
            let end = off + data.len();
            let sh: Vec<String> = shape.iter().map(|s| s.to_string()).collect();
            hdr.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"{dt}\",\"shape\":[{}],\"data_offsets\":[{off},{end}]}}",
                sh.join(",")
            ));
            off = end;
        }
        hdr.push('}');
        let hdr_bytes = hdr.as_bytes();
        let mut st = Vec::with_capacity(8 + hdr_bytes.len() + off);
        st.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        st.extend_from_slice(hdr_bytes);
        for (_, _, _, data) in &tensors {
            st.extend_from_slice(data);
        }
        std::fs::write(model_dir.join("model.safetensors"), st).unwrap();

        let cfg_json = format!(
            "{{\"model_type\":\"muse_glimmer\",\"text_config\":{{\"model_type\":\"muse_glimmer_text\",\"num_hidden_layers\":1,\"hidden_size\":{d},\"intermediate_size\":{ff},\"num_attention_heads\":2,\"num_key_value_heads\":2,\"head_dim\":128,\"vocab_size\":{vocab_logical},\"max_position_embeddings\":128,\"sliding_window\":16,\"rms_norm_eps\":1e-5,\"post_norm_eps\":1e-8,\"qk_scale_factor\":3.87,\"output_multiplier\":0.2,\"final_logit_softcapping\":20.0,\"layer_types\":[\"sliding_attention\"],\"layer_rope_theta\":[500000.0]}},\"quantization_config\":{{\"quant_method\":\"ora\",\"use_qtip_trellis\":true,\"qtip_codebook\":\"mul1\",\"qtip_hadamard_block\":128,\"dynamic\":{{}},\"gguf_embeddings\":{{\"model.embed_tokens\":{{\"ggml_type\":16,\"ggml_type_name\":\"HAD128_IQ2_XXS\",\"had128\":true,\"su_tensor\":\"model.language_model.embed_tokens.had128_su\",\"vocab_size\":{vocab_logical},\"hidden_size\":{d},\"row_bytes\":{row_bytes}}}}},\"lm_head_trellis\":{{\"logical_vocab_size\":{vocab_logical},\"padded_vocab_size\":{vocab_padded},\"padding_rows\":0,\"hidden_size\":{d},\"rate\":2,\"codebook\":\"mul1\"}}}}}}"
        );
        std::fs::write(model_dir.join("config.json"), cfg_json).unwrap();

        // Minimal valid HF BPE tokenizer.json with 128 ASCII tokens so `Tokenizer::from_hf_dir` loads.
        let mut vocab_entries = Vec::with_capacity(vocab_logical);
        for i in 0..vocab_logical {
            let ch = if (32..127).contains(&i) {
                match i as u8 as char {
                    '"' => "\\\"".to_string(),
                    '\\' => "\\\\".to_string(),
                    c => c.to_string(),
                }
            } else {
                format!("<tok_{i}>")
            };
            vocab_entries.push(format!("\"{ch}\":{i}"));
        }
        let tok_json = format!(
            "{{\"version\":\"1.0\",\"added_tokens\":[],\"model\":{{\"type\":\"BPE\",\"vocab\":{{{}}},\"merges\":[]}}}}",
            vocab_entries.join(",")
        );
        std::fs::write(model_dir.join("tokenizer.json"), tok_json).unwrap();
        std::fs::write(model_dir.join("tokenizer_config.json"), "{}").unwrap();

        let m_c = CString::new(model_dir.to_str().unwrap()).unwrap();
        let p_c = CString::new(pack_dir.to_str().unwrap()).unwrap();
        let mut err = [0i8; 512];
        let mut fp_hex = [0i8; 64];

        unsafe extern "C" fn collect_tok(
            text: *const c_char,
            _is_reasoning: bool,
            ud: *mut c_void,
        ) -> bool {
            let out = &mut *ud.cast::<String>();
            if !text.is_null() {
                out.push_str(&CStr::from_ptr(text).to_string_lossy());
            }
            true
        }

        unsafe {
            assert_eq!(loopy_glimmer_pack_fingerprint(m_c.as_ptr(), fp_hex.as_mut_ptr(), fp_hex.len()), 0);
            let fp_str = CStr::from_ptr(fp_hex.as_ptr()).to_str().unwrap();
            assert_eq!(fp_str.len(), 32);

            assert!(!loopy_glimmer_needs_migration(m_c.as_ptr(), p_c.as_ptr(), false));
            assert_eq!(
                loopy_glimmer_prepare(
                    m_c.as_ptr(),
                    p_c.as_ptr(),
                    None,
                    std::ptr::null_mut(),
                    err.as_mut_ptr(),
                    err.len(),
                ),
                0,
                "prepare failed: {}",
                CStr::from_ptr(err.as_ptr()).to_string_lossy()
            );
            assert!(pack_dir.join(format!("{fp_str}.lpack")).exists());

            let mut cfg = loopy_glimmer_default_config();
            cfg.ctx_len = 64;
            cfg.max_tok = 32;
            cfg.raw_prompt = 1;
            cfg.pack_dir = p_c.as_ptr();
            let h = loopy_glimmer_create(m_c.as_ptr(), std::ptr::null(), &cfg, err.as_mut_ptr(), err.len());
            assert!(!h.is_null(), "create failed: {}", CStr::from_ptr(err.as_ptr()).to_string_lossy());
            let prompt = CString::new("hello").unwrap();
            let mut out = String::new();
            let mut stats = LoopyGlimmerStats::default();
            assert_eq!(
                loopy_glimmer_generate(
                    h,
                    prompt.as_ptr(),
                    4,
                    Some(collect_tok),
                    (&mut out as *mut String).cast::<c_void>(),
                    &mut stats,
                    err.as_mut_ptr(),
                    err.len(),
                ),
                0,
                "generate failed: {}",
                CStr::from_ptr(err.as_ptr()).to_string_lossy()
            );
            assert_eq!(stats.generated_tokens, 4);
            loopy_glimmer_destroy(h);

            // Now test mobile slimming: `loopy_glimmer_prepare_slim` writes `loopy_exl3_slim.json`,
            // deletes `model.safetensors`, preserves the exact fingerprint, and reloads cleanly
            // from the slim directory + `.lpack` with bit-identical generation!
            assert_eq!(
                loopy_glimmer_prepare_slim(
                    m_c.as_ptr(),
                    p_c.as_ptr(),
                    m_c.as_ptr(),
                    false,
                    None,
                    std::ptr::null_mut(),
                    err.as_mut_ptr(),
                    err.len(),
                ),
                0,
                "prepare_slim failed: {}",
                CStr::from_ptr(err.as_ptr()).to_string_lossy()
            );
            assert!(!model_dir.join("model.safetensors").exists());
            assert!(model_dir.join(loopy_gguf::EXL3_SLIM_MANIFEST).exists());
            assert!(Exl3Checkpoint::is_exl3_dir(&model_dir));
            assert!(!loopy_glimmer_needs_migration(m_c.as_ptr(), p_c.as_ptr(), false));

            let mut slim_fp_hex = [0i8; 64];
            assert_eq!(
                loopy_glimmer_pack_fingerprint(m_c.as_ptr(), slim_fp_hex.as_mut_ptr(), slim_fp_hex.len()),
                0
            );
            assert_eq!(CStr::from_ptr(slim_fp_hex.as_ptr()).to_str().unwrap(), fp_str);

            let h_slim =
                loopy_glimmer_create(m_c.as_ptr(), std::ptr::null(), &cfg, err.as_mut_ptr(), err.len());
            assert!(
                !h_slim.is_null(),
                "slim EXL3 create failed: {}",
                CStr::from_ptr(err.as_ptr()).to_string_lossy()
            );
            let mut out_slim = String::new();
            let mut stats_slim = LoopyGlimmerStats::default();
            assert_eq!(
                loopy_glimmer_generate(
                    h_slim,
                    prompt.as_ptr(),
                    4,
                    Some(collect_tok),
                    (&mut out_slim as *mut String).cast::<c_void>(),
                    &mut stats_slim,
                    err.as_mut_ptr(),
                    err.len(),
                ),
                0,
                "slim generate failed: {}",
                CStr::from_ptr(err.as_ptr()).to_string_lossy()
            );
            assert_eq!(stats_slim.generated_tokens, 4);
            assert_eq!(stats_slim.head_disk_refine, 0);
            assert_eq!(out_slim, out);
            assert_eq!(stats_slim.loop_tier_counts, [0, 0, 0, 0]);
            assert_eq!(stats_slim.loop_avg_passes, 0.0);
            loopy_glimmer_destroy(h_slim);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn exl3_looped_v5_slim_prepare_preserves_sidecar_and_matches_full() {
        let _pack_wr = lock_pack_dir_exclusive();
        let dir = std::env::temp_dir().join(format!("loopy_ffi_exl3_v5_slim_{}", std::process::id()));
        let model_dir = dir.join("model");
        let pack_dir = dir.join("packs");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::create_dir_all(&pack_dir).unwrap();

        let n_layers = 6usize;
        let d = 256usize;
        let hd = 128usize;
        let n_heads = 2usize;
        let n_kv_heads = 2usize;
        let ff = 256usize;
        let vocab = 128usize;
        let mul1 = loopy_gguf::EXL3_MUL1_MULT.to_le_bytes().to_vec();

        let st_rng = std::cell::Cell::new(0x51DE_F00Du64);
        let next_u64 = || {
            let mut x = st_rng.get();
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            st_rng.set(x);
            x
        };
        let make_bf16 = |len: usize, base: f32, amp: f32| -> Vec<u8> {
            (0..len)
                .flat_map(|_| {
                    let u = ((next_u64() >> 40) as f32) / ((1u64 << 24) as f32);
                    let v = base + (u * 2.0 - 1.0) * amp;
                    ((v.to_bits() >> 16) as u16).to_le_bytes()
                })
                .collect()
        };

        let mut tensors: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
        for il in 0..n_layers {
            for (hf_name, r, c) in [
                (format!("model.layers.{il}.self_attn.q_proj"), d, d),
                (format!("model.layers.{il}.self_attn.k_proj"), d, d),
                (format!("model.layers.{il}.self_attn.v_proj"), d, d),
                (format!("model.layers.{il}.self_attn.o_proj"), d, d),
                (format!("model.layers.{il}.mlp.gate_proj"), ff, d),
                (format!("model.layers.{il}.mlp.up_proj"), ff, d),
                (format!("model.layers.{il}.mlp.down_proj"), d, ff),
            ] {
                let rate = loopy_gguf::Exl3Rate::K2;
                let n_words = (c / 16) * (r / 16) * 8 * rate.k2();
                let trellis: Vec<u8> = (0..n_words)
                    .flat_map(|_| ((next_u64() as i16) & 0x0FFF).to_le_bytes())
                    .collect();
                let su = loopy_gguf::quantize_row_f16(&vec![1.0f32; c]);
                let sv = loopy_gguf::quantize_row_f16(&vec![0.05f32; r]);
                tensors.push((format!("{hf_name}.trellis"), "I16", vec![c / 16, r / 16, 8 * rate.k2()], trellis));
                tensors.push((format!("{hf_name}.suh"), "F16", vec![c], su));
                tensors.push((format!("{hf_name}.svh"), "F16", vec![r], sv));
                tensors.push((format!("{hf_name}.mul1"), "I32", vec![], mul1.clone()));
            }
            tensors.push((format!("model.layers.{il}.input_layernorm.weight"), "BF16", vec![d], make_bf16(d, 1.0, 0.05)));
            tensors.push((format!("model.layers.{il}.post_attention_layernorm.weight"), "BF16", vec![d], make_bf16(d, 1.0, 0.05)));
            tensors.push((format!("model.layers.{il}.self_attn.q_norm.weight"), "BF16", vec![hd], make_bf16(hd, 1.0, 0.05)));
            tensors.push((format!("model.layers.{il}.self_attn.k_norm.weight"), "BF16", vec![hd], make_bf16(hd, 1.0, 0.05)));
        }
        tensors.push(("model.norm.weight".into(), "BF16", vec![d], make_bf16(d, 1.0, 0.05)));
        tensors.push(("model.embed_tokens.weight".into(), "BF16", vec![vocab, d], make_bf16(vocab * d, 0.0, 0.2)));

        let write_st = |path: &std::path::Path, meta: Option<&str>, ts: &[(String, &str, Vec<usize>, Vec<u8>)]| {
            let mut hdr = String::from("{");
            let mut first = true;
            if let Some(m) = meta {
                hdr.push_str("\"__metadata__\":");
                hdr.push_str(m);
                first = false;
            }
            let mut off = 0usize;
            for (name, dt, sh, data) in ts {
                if !first {
                    hdr.push(',');
                }
                first = false;
                let end = off + data.len();
                let sh_s: Vec<String> = sh.iter().map(|s| s.to_string()).collect();
                hdr.push_str(&format!(
                    "\"{name}\":{{\"dtype\":\"{dt}\",\"shape\":[{}],\"data_offsets\":[{off},{end}]}}",
                    sh_s.join(",")
                ));
                off = end;
            }
            hdr.push('}');
            while !hdr.len().is_multiple_of(8) {
                hdr.push(' ');
            }
            let mut out = Vec::with_capacity(8 + hdr.len() + off);
            out.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
            out.extend_from_slice(hdr.as_bytes());
            for (_, _, _, data) in ts {
                out.extend_from_slice(data);
            }
            std::fs::write(path, out).unwrap();
        };

        write_st(&model_dir.join("model.safetensors"), None, &tensors);

        // Build minimal valid loop_sidecar.safetensors (r32_qkvod, core L1..L5, Ouro forcing T2/T3)
        let f16_bytes = |n: usize, val: f32| -> Vec<u8> {
            loopy_gguf::quantize_row_f16(&vec![val; n])
        };
        let q8_scale = loopy_gguf::quantize_row_f16(&[0.01f32]);
        let q8_bytes = |rows: usize, cols: usize| -> Vec<u8> {
            let n_blk = (rows * cols).div_ceil(32);
            let mut out = Vec::with_capacity(n_blk * 34);
            for _ in 0..n_blk {
                out.extend_from_slice(&q8_scale);
                out.extend_from_slice(&[5u8; 32]);
            }
            out
        };
        let mut sc_tensors: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
        for il in 1..5usize {
            for (proj, of, inf) in [
                ("q_proj", d, d),
                ("k_proj", d, d),
                ("v_proj", d, d),
                ("o_proj", d, d),
                ("down_proj", d, ff),
            ] {
                for ad in 1..=2usize {
                    let ra = q8_bytes(32, inf);
                    let rb = q8_bytes(of, 32);
                    sc_tensors.push((format!("loop.lora.r{ad}.L{il}.{proj}.lora_A.q8_0"), "U8", vec![ra.len()], ra));
                    sc_tensors.push((format!("loop.lora.r{ad}.L{il}.{proj}.lora_B.q8_0"), "U8", vec![rb.len()], rb));
                }
            }
        }
        sc_tensors.push(("loop.attnres.queries".into(), "F16", vec![4, d], f16_bytes(4 * d, 0.0)));
        for s in 0..4 {
            sc_tensors.push((format!("loop.attnres.norms.{s}.weight"), "F16", vec![d], f16_bytes(d, 1.0)));
        }
        sc_tensors.push(("loop.attnres.last_bias".into(), "F16", vec![4], f16_bytes(4, 2.0)));
        sc_tensors.push(("loop.attnres.prior_biases".into(), "F16", vec![4, 4], f16_bytes(16, 0.0)));
        sc_tensors.push(("loop.boundary.norm_prev.weight".into(), "F16", vec![d], f16_bytes(d, 1.0)));
        sc_tensors.push(("loop.boundary.norm_pre.weight".into(), "F16", vec![d], f16_bytes(d, 1.0)));
        sc_tensors.push(("loop.boundary.g_z".into(), "F16", vec![2, d], f16_bytes(2 * d, 0.0)));
        sc_tensors.push(("loop.boundary.u_z".into(), "F16", vec![2, d], f16_bytes(2 * d, 0.0)));
        sc_tensors.push(("loop.boundary.b_z".into(), "F16", vec![2, d], f16_bytes(2 * d, -2.0)));
        sc_tensors.push(("loop.boundary.gamma".into(), "F16", vec![2, d], f16_bytes(2 * d, 0.1)));
        for p in 0..2 {
            sc_tensors.push((format!("loop.boundary.w_down.{p}.weight"), "F16", vec![16, d], f16_bytes(16 * d, 0.05)));
            sc_tensors.push((format!("loop.boundary.w_up.{p}.weight"), "F16", vec![d, 16], f16_bytes(d * 16, 0.05)));
        }
        sc_tensors.push(("loop.ouro.norm0.weight".into(), "F16", vec![d], f16_bytes(d, 1.0)));
        sc_tensors.push(("loop.ouro.norm1.weight".into(), "F16", vec![d], f16_bytes(d, 1.0)));
        sc_tensors.push(("loop.ouro.gate0.weight".into(), "F16", vec![1, d], f16_bytes(d, 0.0)));
        sc_tensors.push(("loop.ouro.gate0.bias".into(), "F16", vec![1], f16_bytes(1, -4.0)));
        for i in 0..2 {
            sc_tensors.push((format!("loop.ouro.gate1.{i}.weight"), "F16", vec![1, d], f16_bytes(d, 0.0)));
            sc_tensors.push((format!("loop.ouro.gate1.{i}.bias"), "F16", vec![1], f16_bytes(1, -4.0)));
        }
        let cfg_inner = format!(
            "{{\\\"n_layers\\\":{n_layers},\\\"hidden_size\\\":{d},\\\"intermediate_size\\\":{ff},\\\"num_attention_heads\\\":{n_heads},\\\"num_key_value_heads\\\":{n_kv_heads},\\\"head_dim\\\":{hd},\\\"vocab_size\\\":{vocab},\\\"topology\\\":\\\"core_24x2\\\",\\\"residual_mode\\\":\\\"attnres\\\",\\\"lora_preset\\\":\\\"r32_qkvod\\\",\\\"max_loops\\\":3,\\\"boundary_rank\\\":16,\\\"prm_hidden_dim\\\":0}}"
        );
        let sidecar_meta = format!(
            "{{\"format\":\"muse_v5_loop_sidecar\",\"config_json\":\"{cfg_inner}\",\"lora_quant\":\"Q8_0\",\"control_dtype\":\"F16\"}}"
        );
        let sidecar_path = model_dir.join(loopy_gguf::LOOP_SIDECAR_FILENAME);
        write_st(&sidecar_path, Some(&sidecar_meta), &sc_tensors);

        let cfg_json = format!(
            "{{\"model_type\":\"qwen3\",\"num_hidden_layers\":{n_layers},\"hidden_size\":{d},\"intermediate_size\":{ff},\"num_attention_heads\":{n_heads},\"num_key_value_heads\":{n_kv_heads},\"head_dim\":{hd},\"vocab_size\":{vocab},\"tie_word_embeddings\":true,\"quantization_config\":{{\"quant_method\":\"exl3\",\"codebook\":\"mul1\"}}}}"
        );
        std::fs::write(model_dir.join("config.json"), cfg_json).unwrap();

        let mut vocab_entries = Vec::with_capacity(vocab);
        for i in 0..vocab {
            let ch = if (32..127).contains(&i) {
                match i as u8 as char {
                    '"' => "\\\"".to_string(),
                    '\\' => "\\\\".to_string(),
                    c => c.to_string(),
                }
            } else {
                format!("<tok_{i}>")
            };
            vocab_entries.push(format!("\"{ch}\":{i}"));
        }
        std::fs::write(
            model_dir.join("tokenizer.json"),
            format!(
                "{{\"version\":\"1.0\",\"added_tokens\":[],\"model\":{{\"type\":\"BPE\",\"vocab\":{{{}}},\"merges\":[]}}}}",
                vocab_entries.join(",")
            ),
        )
        .unwrap();
        std::fs::write(model_dir.join("tokenizer_config.json"), "{}").unwrap();

        let m_c = CString::new(model_dir.to_str().unwrap()).unwrap();
        let p_c = CString::new(pack_dir.to_str().unwrap()).unwrap();
        let mut err = [0i8; 512];

        unsafe extern "C" fn collect_tok(text: *const c_char, _r: bool, ud: *mut c_void) -> bool {
            let out = &mut *ud.cast::<String>();
            if !text.is_null() {
                out.push_str(&CStr::from_ptr(text).to_string_lossy());
            }
            true
        }

        unsafe {
            let mut cfg = loopy_glimmer_default_config();
            cfg.ctx_len = 64;
            cfg.max_tok = 16;
            cfg.raw_prompt = 1;
            cfg.reasoning_strength = 256; // EffortMode::Max -> allows T3!
            cfg.pack_dir = p_c.as_ptr();

            let h = loopy_glimmer_create(m_c.as_ptr(), std::ptr::null(), &cfg, err.as_mut_ptr(), err.len());
            assert!(!h.is_null(), "create failed: {}", CStr::from_ptr(err.as_ptr()).to_string_lossy());
            assert!((*h).engine.is_looped_v5(), "EXL3 dir with loop_sidecar must auto-enable looped v5");
            let prompt = CString::new("hi").unwrap();
            let mut out = String::new();
            let mut st = LoopyGlimmerStats::default();
            assert_eq!(
                loopy_glimmer_generate(
                    h,
                    prompt.as_ptr(),
                    3,
                    Some(collect_tok),
                    (&mut out as *mut String).cast::<c_void>(),
                    &mut st,
                    err.as_mut_ptr(),
                    err.len(),
                ),
                0,
                "generate failed: {}",
                CStr::from_ptr(err.as_ptr()).to_string_lossy()
            );
            assert_eq!(st.generated_tokens, 3);
            assert!(st.loop_tier_counts[3] > 0, "EffortMode::Max with negative gate1 bias should reach T3, got {:?}", st.loop_tier_counts);
            assert!((st.loop_avg_passes - 3.0).abs() < 1e-6);
            loopy_glimmer_destroy(h);

            // Slim EXL3 conversion MUST delete model.safetensors and PRESERVE loop_sidecar.safetensors!
            assert_eq!(
                loopy_glimmer_prepare_slim(
                    m_c.as_ptr(),
                    p_c.as_ptr(),
                    m_c.as_ptr(),
                    false,
                    None,
                    std::ptr::null_mut(),
                    err.as_mut_ptr(),
                    err.len(),
                ),
                0,
                "prepare_slim failed: {}",
                CStr::from_ptr(err.as_ptr()).to_string_lossy()
            );
            assert!(!model_dir.join("model.safetensors").exists());
            assert!(sidecar_path.is_file(), "loop_sidecar.safetensors MUST survive prepare_slim!");

            let h_slim = loopy_glimmer_create(m_c.as_ptr(), std::ptr::null(), &cfg, err.as_mut_ptr(), err.len());
            assert!(!h_slim.is_null(), "slim create failed: {}", CStr::from_ptr(err.as_ptr()).to_string_lossy());
            assert!((*h_slim).engine.is_looped_v5(), "slim EXL3 must still auto-load loop_sidecar.safetensors!");
            let mut out_slim = String::new();
            let mut st_slim = LoopyGlimmerStats::default();
            assert_eq!(
                loopy_glimmer_generate(
                    h_slim,
                    prompt.as_ptr(),
                    3,
                    Some(collect_tok),
                    (&mut out_slim as *mut String).cast::<c_void>(),
                    &mut st_slim,
                    err.as_mut_ptr(),
                    err.len(),
                ),
                0
            );
            assert_eq!(out_slim, out, "slim looped EXL3 output must match full looped EXL3 bit-for-bit");
            assert_eq!(st_slim.loop_tier_counts, st.loop_tier_counts);
            assert!((st_slim.loop_avg_passes - st.loop_avg_passes).abs() < 1e-6);

            // Live effort switching on the same looped v5 handle must change loop depth immediately
            // without recreating the handle (Max 3.00 -> Deep 2.00 -> Ultra 3.00).
            loopy_glimmer_set_reasoning_strength(h_slim, 32);
            let mut out_deep = String::new();
            let mut st_deep = LoopyGlimmerStats::default();
            assert_eq!(
                loopy_glimmer_generate(
                    h_slim,
                    prompt.as_ptr(),
                    3,
                    Some(collect_tok),
                    (&mut out_deep as *mut String).cast::<c_void>(),
                    &mut st_deep,
                    err.as_mut_ptr(),
                    err.len(),
                ),
                0
            );
            assert_eq!((*h_slim).engine.loop_effort(), LoopEffortMode::Deep);
            assert!(st_deep.loop_tier_counts[2] > 0 && st_deep.loop_tier_counts[3] == 0, "Deep must run T2 (2.00 passes), got {:?}", st_deep.loop_tier_counts);
            assert!((st_deep.loop_avg_passes - 2.0).abs() < 1e-6);

            loopy_glimmer_set_reasoning_strength(h_slim, 512);
            let mut out_ultra = String::new();
            let mut st_ultra = LoopyGlimmerStats::default();
            assert_eq!(
                loopy_glimmer_generate(
                    h_slim,
                    prompt.as_ptr(),
                    3,
                    Some(collect_tok),
                    (&mut out_ultra as *mut String).cast::<c_void>(),
                    &mut st_ultra,
                    err.as_mut_ptr(),
                    err.len(),
                ),
                0
            );
            assert_eq!((*h_slim).engine.loop_effort(), LoopEffortMode::Ultra);
            assert!(st_ultra.loop_tier_counts[3] > 0, "Ultra must run T3 (3.00 passes), got {:?}", st_ultra.loop_tier_counts);
            assert!((st_ultra.loop_avg_passes - 3.0).abs() < 1e-6);
            loopy_glimmer_destroy(h_slim);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Live E2E verification of a Qwen3 GGUF (e.g. Muse-Distill-1.7B-Ora-Q4_K.gguf) through the
    /// exact iOS slim-prepare + `loopy_glimmer_default_config()` + `loopy_glimmer_chat` C-ABI path.
    #[test]
    #[ignore = "requires local Muse-Distill-1.7B GGUF at LOOPY_TEST_MUSE17B"]
    fn live_qwen3_gguf_ios_default_config_answers_visibly() {
        let _lock = lock_pack_dir_exclusive();
        let src = PathBuf::from(
            std::env::var("LOOPY_TEST_MUSE17B")
                .expect("set LOOPY_TEST_MUSE17B to Muse-Distill-1.7B-Ora-Q4_K.gguf"),
        );
        let dir = std::env::temp_dir().join(format!("loopy_ffi_m17b_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let slim = dir.join("m17b.slim.gguf");
        let src_c = CString::new(src.to_string_lossy().as_ref()).unwrap();
        let dir_c = CString::new(dir.to_string_lossy().as_ref()).unwrap();
        let slim_c = CString::new(slim.to_string_lossy().as_ref()).unwrap();
        let mut err = [0i8; 1024];

        unsafe extern "C" fn collect_split(
            piece: *const c_char,
            is_reasoning: bool,
            ud: *mut c_void,
        ) -> bool {
            let (think, ans) = &mut *(ud as *mut (String, String));
            let s = CStr::from_ptr(piece).to_string_lossy();
            if is_reasoning {
                think.push_str(&s);
            } else {
                ans.push_str(&s);
            }
            true
        }

        unsafe {
            assert_eq!(
                loopy_glimmer_prepare_slim(
                    src_c.as_ptr(),
                    dir_c.as_ptr(),
                    slim_c.as_ptr(),
                    false,
                    None,
                    std::ptr::null_mut(),
                    err.as_mut_ptr(),
                    err.len(),
                ),
                0,
                "prepare_slim: {}",
                CStr::from_ptr(err.as_ptr()).to_string_lossy()
            );
            // Qwen3 GGUF skips unused 1-bit head cache.
            let has_head1b = std::fs::read_dir(&dir)
                .unwrap()
                .flatten()
                .any(|e| e.path().extension().is_some_and(|ext| ext == "head1b"));
            assert!(!has_head1b, "Qwen3 GGUF should not create unused .head1b sidecar");

            let mut cfg = loopy_glimmer_default_config();
            assert_eq!(cfg.head_disk_refine, 1);
            cfg.pack_dir = dir_c.as_ptr();
            let h = loopy_glimmer_create(
                slim_c.as_ptr(),
                std::ptr::null(),
                &cfg,
                err.as_mut_ptr(),
                err.len(),
            );
            assert!(!h.is_null(), "create: {}", CStr::from_ptr(err.as_ptr()).to_string_lossy());

            let mut info = LoopyGlimmerStats::default();
            loopy_glimmer_info(h, &mut info);
            assert_eq!(info.head_disk_refine, 0, "Qwen3 GGUF must force GPU lm_head");

            for (q, expected) in [
                ("What is the capital of France?", "Paris"),
                ("What is 15 * 16?", "240"),
            ] {
                loopy_glimmer_reset(h);
                let q_c = CString::new(q).unwrap();
                let msg = LoopyChatMessage { from_user: true, text: q_c.as_ptr() };
                let mut acc = (String::new(), String::new());
                let mut stats = LoopyGlimmerStats::default();
                assert_eq!(
                    loopy_glimmer_chat(
                        h,
                        &msg,
                        1,
                        512,
                        Some(collect_split),
                        (&mut acc as *mut (String, String)).cast::<c_void>(),
                        &mut stats,
                        err.as_mut_ptr(),
                        err.len(),
                    ),
                    0,
                    "chat({q}): {}",
                    CStr::from_ptr(err.as_ptr()).to_string_lossy()
                );
                assert_eq!(stats.finish_reason, FINISH_DONE, "prompt '{q}' hit length limit; ans={:?}", acc.1);
                assert!(
                    acc.1.contains(expected),
                    "prompt '{q}' missing '{expected}' in visible answer: {:?}",
                    acc.1
                );
            }
            loopy_glimmer_destroy(h);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn runtime_context_flows_through_c_abi_config_and_survives_reset() {
        let _pack_rd = lock_pack_dir_shared();
        let path = std::env::temp_dir().join(format!("loopy_ffi_rtctx_{}.gguf", std::process::id()));
        std::fs::write(&path, build_mini_glimmer_gguf(&MiniGlimmerSpec::default())).unwrap();
        let path_c = CString::new(path.to_str().unwrap()).unwrap();
        let rt_str = "Runtime: 100% local & offline on iPhone 17 Pro · Apple A19 Pro GPU · iOS 26 in Loopy (Muse 4B V4, 1.9 GB resident).";
        let rt_c = CString::new(rt_str).unwrap();
        let mut cfg = loopy_glimmer_default_config();
        cfg.ctx_len = 256;
        cfg.resident_layers_override = 4;
        cfg.runtime_context = rt_c.as_ptr();
        let mut err = [0 as c_char; 512];
        unsafe {
            let h = loopy_glimmer_create(path_c.as_ptr(), std::ptr::null(), &cfg, err.as_mut_ptr(), err.len());
            assert!(!h.is_null(), "{}", CStr::from_ptr(err.as_ptr()).to_string_lossy());
            assert_eq!((*h).prompt.runtime_context.as_deref(), Some(rt_str));
            let ids = (*h).start_ids().unwrap();
            let decoded = (*h).prompt.tokenizer.decode(&ids, false).unwrap();
            assert!(decoded.contains(rt_str), "start_ids missing runtime_context: {decoded:?}");
            loopy_glimmer_reset(h);
            assert_eq!((*h).prompt.runtime_context.as_deref(), Some(rt_str));
            loopy_glimmer_destroy(h);
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn live_reasoning_strength_updates_loop_effort_prompt_and_digest_without_recreate() {
        let _pack_rd = lock_pack_dir_shared();
        let path = std::env::temp_dir().join(format!("loopy_ffi_effort_live_{}.gguf", std::process::id()));
        std::fs::write(&path, build_mini_glimmer_gguf(&MiniGlimmerSpec::default())).unwrap();
        let path_c = CString::new(path.to_str().unwrap()).unwrap();
        let mut cfg = loopy_glimmer_default_config();
        cfg.ctx_len = 2048;
        cfg.resident_layers_override = 4;
        // 0 must resolve to low (8 -> LoopEffortMode::Auto).
        cfg.reasoning_strength = 0;
        let mut err = [0 as c_char; 512];
        let chat = [(ChatRole::User, "Solve 2 + 2.")];
        let user_msg = CString::new("Solve 2 + 2.").unwrap();

        unsafe {
            // Null handle is a safe no-op.
            loopy_glimmer_set_reasoning_strength(std::ptr::null_mut(), 32);

            let h = loopy_glimmer_create(path_c.as_ptr(), std::ptr::null(), &cfg, err.as_mut_ptr(), err.len());
            assert!(!h.is_null(), "{}", CStr::from_ptr(err.as_ptr()).to_string_lossy());

            let default_low = glimmer_reasoning_strength("low").unwrap_or(GLIMMER_DEFAULT_REASONING_STRENGTH);
            assert_eq!(default_low, 8);
            assert_eq!((*h).engine.loop_effort(), LoopEffortMode::Auto);
            assert_eq!((*h).prompt.reasoning_strength(), 8);
            let auto_digest = (*h).prompt.chat_digest(&chat);
            let auto_note = (*h).prompt.context_note(&chat);

            let mut seen_digests = vec![auto_digest];
            for (raw_rs, expected_rs, expected_effort) in [
                (32u32, 32u32, LoopEffortMode::Deep),
                (256u32, 256u32, LoopEffortMode::Max),
                (512u32, 512u32, LoopEffortMode::Ultra),
            ] {
                // Concurrent cross-thread lock-free store mirrors iOS MainActor calls.
                let h_addr = h as usize;
                std::thread::spawn(move || {
                    loopy_glimmer_set_reasoning_strength(h_addr as *mut LoopyGlimmerHandle, raw_rs);
                })
                .join()
                .unwrap();

                // Running a chat turn automatically syncs effort + prompt before tokenizing & decoding.
                let msg = LoopyChatMessage { from_user: true, text: user_msg.as_ptr() };
                let mut st = LoopyGlimmerStats::default();
                let rc = loopy_glimmer_chat(
                    h,
                    &msg,
                    1,
                    2,
                    None,
                    std::ptr::null_mut(),
                    &mut st,
                    err.as_mut_ptr(),
                    err.len(),
                );
                assert_eq!(rc, 0, "{}", CStr::from_ptr(err.as_ptr()).to_string_lossy());
                assert_eq!((*h).engine.loop_effort(), expected_effort);
                assert_eq!((*h).prompt.reasoning_strength(), expected_rs);
                assert_eq!((*h).last_reasoning_strength, expected_rs);

                let digest = (*h).prompt.chat_digest(&chat);
                assert!(
                    !seen_digests.contains(&digest),
                    "chat_digest must change for reasoning_strength={expected_rs}"
                );
                seen_digests.push(digest);
                assert!(
                    !(*h).prompt.restore_note(&auto_note, &chat),
                    "saved context note from Auto must not restore under reasoning_strength={expected_rs}"
                );
                let start_text = (*h)
                    .prompt
                    .tokenizer
                    .decode(&(*h).start_ids().unwrap(), false)
                    .unwrap();
                assert!(
                    start_text.contains(&format!("Reasoning strength: {expected_rs}.")),
                    "prompt missing updated reasoning strength {expected_rs}: {start_text:?}"
                );
            }

            // Switching back to Auto via 0 must resolve identically to 8 and restore the Auto digest.
            loopy_glimmer_set_reasoning_strength(h, 0);
            assert_eq!((*h).sync_reasoning_strength(), 8);
            assert_eq!((*h).engine.loop_effort(), LoopEffortMode::Auto);
            assert_eq!((*h).prompt.reasoning_strength(), 8);
            assert_eq!((*h).prompt.chat_digest(&chat), auto_digest);
            assert!((*h).prompt.restore_note(&auto_note, &chat));

            // Explicit 8 also keeps Auto.
            loopy_glimmer_set_reasoning_strength(h, 8);
            assert_eq!((*h).sync_reasoning_strength(), 8);
            assert_eq!((*h).engine.loop_effort(), LoopEffortMode::Auto);
            assert_eq!((*h).prompt.chat_digest(&chat), auto_digest);

            loopy_glimmer_destroy(h);
        }
        let _ = std::fs::remove_file(&path);
    }
}
