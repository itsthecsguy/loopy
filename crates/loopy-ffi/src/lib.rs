//! C-ABI bindings for running Loopy's Muse Glimmer 1.5 Metal engine natively on iOS and macOS.

#![cfg(any(target_os = "macos", target_os = "ios"))]
#![allow(clippy::missing_safety_doc)]

use std::ffi::{c_char, c_void, CStr, CString};
use std::sync::Arc;

use loopy_engine::{GlimmerMetalOptions, MetalGlimmerEngine};
use loopy_gguf::{
    format_glimmer_chat_with, glimmer_reasoning_strength, utc_date_today, ChatFormatOptions, ChatMessage,
    GgufFile, LoopyPack, TokenStreamDecoder, Tokenizer, GLIMMER_DEFAULT_REASONING_STRENGTH,
};
use loopy_metal::MetalDevice;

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
}

/// `(utf8_piece, is_reasoning, user_data)`; return `false` to stop generating.
pub type LoopyTokenCallback = Option<unsafe extern "C" fn(*const c_char, bool, *mut c_void) -> bool>;

pub struct LoopyGlimmerHandle {
    engine: MetalGlimmerEngine,
    tokenizer: Tokenizer,
    stop_ids: Vec<u32>,
    reasoning_strength: u32,
    raw_prompt: bool,
}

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

#[no_mangle]
pub unsafe extern "C" fn loopy_glimmer_create(
    model_path: *const c_char,
    drafter_path: *const c_char,
    cfg: *const LoopyGlimmerConfig,
    err_buf: *mut c_char,
    err_buf_len: usize,
) -> *mut LoopyGlimmerHandle {
    let Some(mpath) = cstr_to_str(model_path) else {
        write_err(err_buf, err_buf_len, "model_path is null or invalid UTF-8");
        return std::ptr::null_mut();
    };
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

    let device = match MetalDevice::system_default() {
        Ok(d) => d,
        Err(e) => {
            write_err(err_buf, err_buf_len, &format!("Metal init failed: {e}"));
            return std::ptr::null_mut();
        }
    };

    let gguf = match GgufFile::open(mpath) {
        Ok(g) => Arc::new(g),
        Err(e) => {
            write_err(err_buf, err_buf_len, &format!("failed to open model GGUF: {e}"));
            return std::ptr::null_mut();
        }
    };

    let tokenizer = match Tokenizer::from_gguf(&gguf) {
        Ok(t) => t,
        Err(e) => {
            write_err(err_buf, err_buf_len, &format!("failed to load tokenizer: {e}"));
            return std::ptr::null_mut();
        }
    };

    // `max_tok == 0` keeps the engine default, which drops to 128 in the memory-saving modes.
    let mut opts = GlimmerMetalOptions::from_env(if c.ctx_len > 0 { c.ctx_len as usize } else { 4096 });
    if c.max_tok > 0 {
        opts.max_tok = c.max_tok as usize;
    }
    opts.head_disk_refine = c.head_disk_refine != 0;
    opts.kv_q8 = c.kv_q8 != 0;
    if c.max_resident_mb > 0 {
        opts.max_resident_bytes = Some((c.max_resident_mb as usize) << 20);
    }
    if c.resident_layers_override >= 0 {
        opts.resident_layers_override = Some(c.resident_layers_override as usize);
    }

    let engine = match dpath {
        Some(dp) => match GgufFile::open(dp) {
            Ok(dg) => MetalGlimmerEngine::load_with_drafter(device, gguf, Arc::new(dg), opts),
            Err(e) => {
                write_err(err_buf, err_buf_len, &format!("failed to open drafter GGUF: {e}"));
                return std::ptr::null_mut();
            }
        },
        None => MetalGlimmerEngine::load(device, gguf, opts, &[]),
    };

    let engine = match engine {
        Ok(e) => e,
        Err(e) => {
            write_err(err_buf, err_buf_len, &format!("failed to initialize Glimmer engine: {e}"));
            return std::ptr::null_mut();
        }
    };

    // `<|eom|>` only ends one message of the turn (reasoning), so it must not stop generation.
    let eom = tokenizer.token_to_id("<|eom|>");
    let mut stop_ids = tokenizer.stop_token_ids().to_vec();
    for &id in tokenizer.eog_token_ids() {
        if !stop_ids.contains(&id) {
            stop_ids.push(id);
        }
    }
    stop_ids.extend(tokenizer.token_to_id("<|eot|>").filter(|id| !stop_ids.contains(id)));
    stop_ids.retain(|&id| Some(id) != eom);

    Box::into_raw(Box::new(LoopyGlimmerHandle {
        engine,
        tokenizer,
        stop_ids,
        reasoning_strength: if c.reasoning_strength > 0 {
            c.reasoning_strength
        } else {
            glimmer_reasoning_strength("low").unwrap_or(GLIMMER_DEFAULT_REASONING_STRENGTH)
        },
        raw_prompt: c.raw_prompt != 0,
    }))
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
    let text = if h.raw_prompt {
        prompt_str.to_string()
    } else {
        format_glimmer_chat_with(
            &[ChatMessage::user(prompt_str)],
            ChatFormatOptions::default(),
            h.reasoning_strength,
            Some(&utc_date_today()),
        )
    };
    let prompt_ids = match h.tokenizer.encode(&text, h.tokenizer.add_bos_token()) {
        Ok(ids) if !ids.is_empty() => ids,
        Ok(_) => {
            write_err(err_buf, err_buf_len, "prompt tokenized to 0 tokens");
            return -3;
        }
        Err(e) => {
            write_err(err_buf, err_buf_len, &format!("tokenize failed: {e}"));
            return -3;
        }
    };

    let ctx_len = h.engine.options().ctx_len;
    // A verify pass may run a full block past the last kept token.
    let room = ctx_len.saturating_sub(prompt_ids.len() + 16);
    if room == 0 {
        write_err(
            err_buf,
            err_buf_len,
            &format!("prompt is {} tokens, too long for the {ctx_len}-token context", prompt_ids.len()),
        );
        return -5;
    }
    // Every call is a complete conversation, so start from an empty KV cache.
    if let Err(e) = h.engine.reset() {
        write_err(err_buf, err_buf_len, &format!("reset failed: {e}"));
        return -4;
    }

    let draft_len = h.engine.max_draft();
    let mut reply = ReplyStream::new(&h.tokenizer, h.raw_prompt);
    let emit = |piece: Option<(String, bool)>| -> bool {
        let (Some(cb), Some((text, reasoning))) = (on_token, piece) else {
            return true;
        };
        match CString::new(text) {
            Ok(cs) => cb(cs.as_ptr(), reasoning, user_data),
            Err(_) => true,
        }
    };

    let res = h.engine.generate_until(
        &prompt_ids,
        (max_new_tokens as usize).min(room),
        &h.stop_ids,
        draft_len,
        |tok| emit(reply.push(tok)),
    );

    match res {
        Ok((_tokens, stats)) => {
            emit(reply.finish());
            if !out_stats.is_null() {
                let st = &mut *out_stats;
                st.device_bytes = h.engine.device_bytes().unwrap_or(0);
                st.n_resident_layers = h.engine.n_resident_layers() as u32;
                st.n_streamed_layers = h.engine.n_streamed_layers() as u32;
                st.kv_q8 = u8::from(h.engine.kv_q8_enabled());
                st.head_disk_refine = u8::from(h.engine.head_disk_refine_enabled());
                st.packed_weights = u8::from(h.engine.packed_weights());
                st.prompt_tokens = stats.prompt_tokens as u32;
                st.generated_tokens = stats.generated as u32;
                st.prefill_ms = stats.prefill_secs * 1e3;
                st.decode_ms = stats.decode_secs * 1e3;
                st.prefill_tok_s = stats.prefill_tok_per_sec();
                st.decode_tok_s = stats.decode_tok_per_sec();
            }
            0
        }
        Err(e) => {
            write_err(err_buf, err_buf_len, &format!("generate failed: {e}"));
            -4
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn loopy_glimmer_reset(handle: *mut LoopyGlimmerHandle) {
    if !handle.is_null() {
        let _ = (*handle).engine.reset();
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
}
