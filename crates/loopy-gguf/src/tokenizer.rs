use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::path::Path;

use crate::error::{GgufError, Result};
use crate::gguf::GgufFile;
use crate::unicode_tables::{
    is_decimal_digit, is_letter_or_mark, is_llama_letter, is_llama_mark, is_llama_number,
    is_llama_whitespace,
};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TokenizerKind {
    Gemma4Bpe,
    SentencePiece,
    Gpt2Bpe,
}

/// Which pre-tokenizer splits text into words before byte-level BPE runs.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum BpePreTokenizer {
    /// `LLAMA_VOCAB_PRE_TYPE_QWEN35` splitter (also the fallback for unknown pre-types).
    Qwen4,
    /// `LLAMA_VOCAB_PRE_TYPE_GPT4O` splitter (`inkling2`, `gpt-4o`, `llama4`, `kanana2`, `talkie`).
    Gpt4o,
}

const GPT2_BYTE_TO_CHAR: [char; 256] = {
    let mut table = ['\0'; 256];
    let mut n = 0u32;
    let mut b = 0usize;
    while b < 256 {
        let direct =
            (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        let cp = if direct {
            b as u32
        } else {
            let c = 256 + n;
            n += 1;
            c
        };
        table[b] = match char::from_u32(cp) {
            Some(ch) => ch,
            None => '\0',
        };
        b += 1;
    }
    table
};

const GPT2_CHAR_TO_BYTE: [i16; 324] = {
    let mut table = [-1i16; 324];
    let mut b = 0usize;
    while b < 256 {
        let cp = GPT2_BYTE_TO_CHAR[b] as usize;
        table[cp] = b as i16;
        b += 1;
    }
    table
};

/// Maps a raw UTF-8 byte to its canonical GPT-2 byte-level BPE Unicode character.
#[inline]
pub fn gpt2_byte_to_char(b: u8) -> char {
    GPT2_BYTE_TO_CHAR[b as usize]
}

/// Maps a GPT-2 byte-level BPE Unicode character back to its original raw byte.
#[inline]
pub fn gpt2_char_to_byte(ch: char) -> Option<u8> {
    let cp = ch as usize;
    if cp < GPT2_CHAR_TO_BYTE.len() {
        let v = GPT2_CHAR_TO_BYTE[cp];
        if v >= 0 {
            return Some(v as u8);
        }
    }
    None
}

/// Encodes raw bytes into a GPT-2 byte-level BPE Unicode string.
pub fn gpt2_bytes_to_unicode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(gpt2_byte_to_char(b));
    }
    out
}

/// Decodes a GPT-2 byte-level BPE Unicode string back into raw bytes.
pub fn gpt2_unicode_to_bytes(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len());
    let mut utf8_buf = [0u8; 4];
    for ch in s.chars() {
        if let Some(b) = gpt2_char_to_byte(ch) {
            out.push(b);
        } else {
            out.extend_from_slice(ch.encode_utf8(&mut utf8_buf).as_bytes());
        }
    }
    out
}

pub struct Tokenizer {
    kind: TokenizerKind,
    tokens: Vec<String>,
    scores: Vec<f32>,
    token_types: Vec<i32>,
    token_to_id: HashMap<String, u32>,
    char_to_id: HashMap<char, u32>,
    byte_tokens: [Option<u32>; 256],
    /// Maps `((left_id as u64) << 32) | (right_id as u64)` -> `(rank, merged_id)`.
    merge_ranks: HashMap<u64, (u32, u32)>,
    /// `(token_str, token_id)` sorted by descending byte length for longest-first matching.
    special_tokens: Vec<(String, u32)>,
    /// Byte trie over `special_tokens`. It finds the special token at a text position
    /// without scanning the whole list.
    special_trie: SpecialTrie,
    bos_token_id: u32,
    eos_token_id: u32,
    unk_token_id: u32,
    pad_token_id: u32,
    turn_start_id: Option<u32>,
    turn_end_id: Option<u32>,
    stop_token_ids: Vec<u32>,
    eog_token_ids: Vec<u32>,
    add_bos_token: bool,
    add_space_prefix: bool,
    ignore_merges: bool,
    has_chat_template: bool,
    pre_type: Option<String>,
    bpe_pre: BpePreTokenizer,
}

impl Tokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let tokens = gguf
            .require_metadata("tokenizer.ggml.tokens")?
            .as_str_slice()
            .ok_or_else(|| GgufError::MetadataTypeMismatch {
                key: "tokenizer.ggml.tokens".into(),
                expected: "string array",
            })?
            .to_vec();

        let n_vocab = tokens.len();
        if n_vocab == 0 {
            return Err(GgufError::TokenizerError("empty vocabulary".into()));
        }

        let scores = match gguf.get_metadata("tokenizer.ggml.scores") {
            Some(v) => v
                .as_f32_slice()
                .ok_or_else(|| GgufError::MetadataTypeMismatch {
                    key: "tokenizer.ggml.scores".into(),
                    expected: "f32 array",
                })?
                .to_vec(),
            None => vec![0.0; n_vocab],
        };

        let token_types = match gguf.get_metadata("tokenizer.ggml.token_type") {
            Some(v) => v
                .as_i32_vec()
                .ok_or_else(|| GgufError::MetadataTypeMismatch {
                    key: "tokenizer.ggml.token_type".into(),
                    expected: "i32 array",
                })?,
            None => vec![1; n_vocab],
        };

        let merges = match gguf.get_metadata("tokenizer.ggml.merges") {
            Some(v) => v
                .as_str_slice()
                .ok_or_else(|| GgufError::MetadataTypeMismatch {
                    key: "tokenizer.ggml.merges".into(),
                    expected: "string array",
                })?,
            None => &[],
        };

        let model_kind = gguf.get_str("tokenizer.ggml.model").unwrap_or("gemma4");
        let pre_type = gguf.get_str("tokenizer.ggml.pre").map(ToOwned::to_owned);
        let kind = if model_kind == "gpt2" {
            TokenizerKind::Gpt2Bpe
        } else if !merges.is_empty() || model_kind == "gemma4" {
            TokenizerKind::Gemma4Bpe
        } else {
            TokenizerKind::SentencePiece
        };

        let ignore_merges = matches!(kind, TokenizerKind::Gpt2Bpe)
            && matches!(pre_type.as_deref(), Some("qwen4" | "qwen35" | "inkling2"));
        let bpe_pre = match pre_type.as_deref() {
            Some("inkling2" | "gpt-4o" | "llama4" | "kanana2" | "talkie") => BpePreTokenizer::Gpt4o,
            _ => BpePreTokenizer::Qwen4,
        };
        // llama.cpp clears the BOS id for `inkling2`. A BOS is only added when the GGUF names
        // one and also sets `add_bos_token`.
        let is_inkling2 = matches!(kind, TokenizerKind::Gpt2Bpe)
            && pre_type.as_deref() == Some("inkling2");

        let pad_token_id_opt = gguf.get_u32("tokenizer.ggml.padding_token_id");
        let pad_token_id = pad_token_id_opt.unwrap_or(0);
        let eos_token_id = gguf.get_u32("tokenizer.ggml.eos_token_id").unwrap_or(1);
        let bos_token_id = gguf
            .get_u32("tokenizer.ggml.bos_token_id")
            .unwrap_or(if matches!(kind, TokenizerKind::Gpt2Bpe) {
                pad_token_id
            } else {
                2
            });
        let unk_token_id = gguf
            .get_u32("tokenizer.ggml.unknown_token_id")
            .unwrap_or(if matches!(kind, TokenizerKind::Gpt2Bpe) {
                pad_token_id
            } else {
                3
            });
        let has_chat_template = gguf
            .get_str("tokenizer.chat_template")
            .is_some_and(|s| !s.trim().is_empty());
        let default_add_bos = !matches!(kind, TokenizerKind::Gpt2Bpe);
        let add_bos_token = gguf
            .get_bool("tokenizer.ggml.add_bos_token")
            .unwrap_or(default_add_bos)
            && !(is_inkling2 && gguf.get_u32("tokenizer.ggml.bos_token_id").is_none());
        let add_space_prefix = gguf
            .get_bool("tokenizer.ggml.add_space_prefix")
            .unwrap_or(false);

        let mut token_to_id = HashMap::with_capacity(n_vocab);
        let mut char_to_id = HashMap::new();
        let mut byte_tokens = [None; 256];
        let mut special_tokens = Vec::new();

        for (idx, tok) in tokens.iter().enumerate() {
            let id = idx as u32;
            let ty = token_types.get(idx).copied().unwrap_or(1);
            token_to_id.insert(tok.clone(), id);

            if ty == 6 || (tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>')) {
                if let Some(b) = parse_byte_token(tok) {
                    byte_tokens[b as usize] = Some(id);
                }
            } else if ty == 3 || ty == 4 {
                if !tok.is_empty() {
                    special_tokens.push((tok.clone(), id));
                }
            } else {
                let mut chars = tok.chars();
                if let (Some(ch), None) = (chars.next(), chars.next()) {
                    char_to_id.insert(ch, id);
                }
            }
        }

        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));
        let special_trie = SpecialTrie::build(&special_tokens);

        let mut merge_ranks = HashMap::with_capacity(merges.len());
        for (rank, m) in merges.iter().enumerate() {
            if let Some((left, right)) = m.split_once(' ') {
                if let (Some(&lid), Some(&rid)) = (token_to_id.get(left), token_to_id.get(right)) {
                    let mut combined = String::with_capacity(left.len() + right.len());
                    combined.push_str(left);
                    combined.push_str(right);
                    if let Some(&mid) = token_to_id.get(&combined) {
                        let key = ((lid as u64) << 32) | (rid as u64);
                        merge_ranks.entry(key).or_insert((rank as u32, mid));
                    }
                }
            }
        }

        let turn_start_id = token_to_id.get("<|turn>").copied();
        let turn_end_id = token_to_id.get("<turn|>").copied();
        let tool_resp_id = token_to_id.get("<|tool_response>").copied();

        let mut stop_token_ids = vec![eos_token_id];
        let push_unique = |vec: &mut Vec<u32>, tid: u32| {
            if !vec.contains(&tid) {
                vec.push(tid);
            }
        };
        if let Some(tid) = turn_end_id {
            push_unique(&mut stop_token_ids, tid);
        }
        if matches!(kind, TokenizerKind::Gpt2Bpe) {
            if let Some(pid) = pad_token_id_opt {
                push_unique(&mut stop_token_ids, pid);
            }
            if let Some(eot) = gguf.get_u32("tokenizer.ggml.eot_token_id") {
                push_unique(&mut stop_token_ids, eot);
            }
            if let Some(&tid) = token_to_id.get("<|im_end|>") {
                push_unique(&mut stop_token_ids, tid);
            }
            if let Some(&tid) = token_to_id.get("<|endoftext|>") {
                push_unique(&mut stop_token_ids, tid);
            }
        }

        let mut eog_token_ids = stop_token_ids.clone();
        if let Some(tid) = tool_resp_id {
            push_unique(&mut eog_token_ids, tid);
        }

        Ok(Self {
            kind,
            tokens,
            scores,
            token_types,
            token_to_id,
            char_to_id,
            byte_tokens,
            merge_ranks,
            special_tokens,
            special_trie,
            bos_token_id,
            eos_token_id,
            unk_token_id,
            pad_token_id,
            turn_start_id,
            turn_end_id,
            stop_token_ids,
            eog_token_ids,
            add_bos_token,
            add_space_prefix,
            ignore_merges,
            has_chat_template,
            pre_type,
            bpe_pre,
        })
    }

    /// Loads a HuggingFace `tokenizers` BPE tokenizer from a model directory containing
    /// `tokenizer.json` (and optionally `tokenizer_config.json` and `chat_template.jinja`).
    pub fn from_hf_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let tok_json = dir.join("tokenizer.json");
        let cfg_json = dir.join("tokenizer_config.json");
        let jinja = dir.join("chat_template.jinja");
        Self::from_hf_files(
            &tok_json,
            cfg_json.is_file().then_some(cfg_json.as_path()),
            jinja.is_file().then_some(jinja.as_path()),
        )
    }

    /// Loads a HuggingFace `tokenizers` BPE tokenizer from explicit file paths.
    pub fn from_hf_files(
        tokenizer_json: &Path,
        tokenizer_config_json: Option<&Path>,
        chat_template_jinja: Option<&Path>,
    ) -> Result<Self> {
        let raw_tok = std::fs::read_to_string(tokenizer_json)?;
        let tok_val: serde_json::Value = serde_json::from_str(&raw_tok).map_err(|e| {
            GgufError::TokenizerError(format!("invalid {}: {e}", tokenizer_json.display()))
        })?;
        let cfg_val: Option<serde_json::Value> = match tokenizer_config_json {
            Some(p) => {
                let s = std::fs::read_to_string(p)?;
                Some(serde_json::from_str(&s).map_err(|e| {
                    GgufError::TokenizerError(format!("invalid {}: {e}", p.display()))
                })?)
            }
            None => None,
        };

        let model = tok_val
            .get("model")
            .and_then(|v| v.as_object())
            .ok_or_else(|| GgufError::TokenizerError("missing 'model' object in tokenizer.json".into()))?;
        let vocab_obj = model
            .get("vocab")
            .and_then(|v| v.as_object())
            .ok_or_else(|| GgufError::TokenizerError("missing 'model.vocab' in tokenizer.json".into()))?;

        let mut max_id = 0usize;
        for v in vocab_obj.values() {
            if let Some(id) = v.as_u64() {
                max_id = max_id.max(id as usize);
            }
        }
        let added = tok_val
            .get("added_tokens")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        for entry in &added {
            if let Some(id) = entry.get("id").and_then(|v| v.as_u64()) {
                max_id = max_id.max(id as usize);
            }
        }
        let n_vocab = max_id + 1;
        if vocab_obj.is_empty() && added.is_empty() {
            return Err(GgufError::TokenizerError("empty HF vocabulary".into()));
        }

        let mut tokens = vec![String::new(); n_vocab];
        let mut token_types = vec![1i32; n_vocab];
        for (tok, id_val) in vocab_obj {
            if let Some(id) = id_val.as_u64() {
                let idx = id as usize;
                if idx < n_vocab {
                    tokens[idx] = tok.clone();
                }
            }
        }
        for entry in &added {
            let Some(id) = entry.get("id").and_then(|v| v.as_u64()) else {
                continue;
            };
            let Some(content) = entry.get("content").and_then(|v| v.as_str()) else {
                continue;
            };
            let idx = id as usize;
            if idx < n_vocab {
                tokens[idx] = content.to_string();
                let is_special = entry
                    .get("special")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                token_types[idx] = if is_special { 3 } else { 4 };
            }
        }

        let mut token_to_id = HashMap::with_capacity(n_vocab);
        let mut char_to_id = HashMap::new();
        let mut byte_tokens = [None; 256];
        let mut special_tokens = Vec::new();
        for (idx, tok) in tokens.iter().enumerate() {
            let id = idx as u32;
            let ty = token_types[idx];
            if !tok.is_empty() {
                token_to_id.insert(tok.clone(), id);
            }
            if ty == 3 || ty == 4 {
                if !tok.is_empty() {
                    special_tokens.push((tok.clone(), id));
                }
            } else if !tok.is_empty() {
                let mut chars = tok.chars();
                if let (Some(ch), None) = (chars.next(), chars.next()) {
                    char_to_id.insert(ch, id);
                }
                if let Some(b) = parse_byte_token(tok) {
                    byte_tokens[b as usize] = Some(id);
                }
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));
        let special_trie = SpecialTrie::build(&special_tokens);

        let merges_arr = model
            .get("merges")
            .and_then(|v| v.as_array())
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let mut merge_ranks = HashMap::with_capacity(merges_arr.len());
        for (rank, m) in merges_arr.iter().enumerate() {
            let pair: Option<(&str, &str)> = if let Some(arr) = m.as_array() {
                if arr.len() == 2 {
                    arr[0].as_str().zip(arr[1].as_str())
                } else {
                    None
                }
            } else if let Some(s) = m.as_str() {
                s.split_once(' ')
            } else {
                None
            };
            if let Some((left, right)) = pair {
                if let (Some(&lid), Some(&rid)) = (token_to_id.get(left), token_to_id.get(right)) {
                    let mut combined = String::with_capacity(left.len() + right.len());
                    combined.push_str(left);
                    combined.push_str(right);
                    if let Some(&mid) = token_to_id.get(&combined) {
                        let key = ((lid as u64) << 32) | (rid as u64);
                        merge_ranks.entry(key).or_insert((rank as u32, mid));
                    }
                }
            }
        }

        fn extract_tok_str(val: Option<&serde_json::Value>) -> Option<&str> {
            let v = val?;
            if let Some(s) = v.as_str() {
                Some(s)
            } else {
                v.get("content").and_then(|c| c.as_str())
            }
        }
        let cfg_token_id = |key: &str| -> Option<u32> {
            let s = extract_tok_str(cfg_val.as_ref().and_then(|c| c.get(key)))?;
            token_to_id.get(s).copied()
        };

        let pad_token_id_opt = cfg_token_id("pad_token")
            .or_else(|| token_to_id.get("<|finetune_right_pad|>").copied());
        let pad_token_id = pad_token_id_opt.unwrap_or(0);
        let eos_token_id = cfg_token_id("eos_token")
            .or_else(|| token_to_id.get("<|end_of_text|>").copied())
            .or_else(|| token_to_id.get("<|endoftext|>").copied())
            .or_else(|| token_to_id.get("<|im_end|>").copied())
            .unwrap_or(1);
        let bos_token_id = cfg_token_id("bos_token")
            .or_else(|| token_to_id.get("<|begin_of_text|>").copied())
            .unwrap_or(pad_token_id);
        let unk_token_id = cfg_token_id("unk_token").unwrap_or(pad_token_id);

        // Detect GPT-4o / Llama-4 pre-tokenizer pattern from tokenizer.json.
        let pre_str = tok_val
            .get("pre_tokenizer")
            .map(|v| v.to_string())
            .unwrap_or_default();
        let is_gpt4o = pre_str.contains(r"\p{N}{1,3}") || pre_str.contains(r"\p{Lu}");
        let bpe_pre = if is_gpt4o {
            BpePreTokenizer::Gpt4o
        } else {
            BpePreTokenizer::Qwen4
        };
        let pre_type = Some(if is_gpt4o { "gpt-4o" } else { "qwen4" }.to_string());

        let ignore_merges = model
            .get("ignore_merges")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let post_adds_bos = tok_val
            .get("post_processor")
            .and_then(|p| p.get("single"))
            .and_then(|s| s.as_array())
            .and_then(|arr| arr.first())
            .and_then(|first| first.get("SpecialToken"))
            .is_some();
        let add_bos_token = cfg_val
            .as_ref()
            .and_then(|c| c.get("add_bos_token"))
            .and_then(|v| v.as_bool())
            .unwrap_or(post_adds_bos);

        let has_cfg_template = cfg_val
            .as_ref()
            .and_then(|c| c.get("chat_template"))
            .and_then(|v| v.as_str())
            .is_some_and(|s| !s.trim().is_empty());
        let has_jinja = chat_template_jinja
            .and_then(|p| std::fs::read_to_string(p).ok())
            .is_some_and(|s| !s.trim().is_empty());
        let has_chat_template = has_cfg_template || has_jinja;

        let turn_start_id = token_to_id.get("<|turn>").copied();
        let turn_end_id = token_to_id.get("<turn|>").copied();
        let tool_resp_id = token_to_id.get("<|tool_response>").copied();

        let mut stop_token_ids = vec![eos_token_id];
        let push_unique = |vec: &mut Vec<u32>, tid: u32| {
            if !vec.contains(&tid) {
                vec.push(tid);
            }
        };
        if let Some(tid) = turn_end_id {
            push_unique(&mut stop_token_ids, tid);
        }
        if let Some(pid) = pad_token_id_opt {
            push_unique(&mut stop_token_ids, pid);
        }
        for tok_name in ["<|eot|>", "<|im_end|>", "<|endoftext|>"] {
            if let Some(&tid) = token_to_id.get(tok_name) {
                push_unique(&mut stop_token_ids, tid);
            }
        }

        let mut eog_token_ids = stop_token_ids.clone();
        if let Some(tid) = tool_resp_id {
            push_unique(&mut eog_token_ids, tid);
        }

        Ok(Self {
            kind: TokenizerKind::Gpt2Bpe,
            tokens,
            scores: vec![0.0; n_vocab],
            token_types,
            token_to_id,
            char_to_id,
            byte_tokens,
            merge_ranks,
            special_tokens,
            special_trie,
            bos_token_id,
            eos_token_id,
            unk_token_id,
            pad_token_id,
            turn_start_id,
            turn_end_id,
            stop_token_ids,
            eog_token_ids,
            add_bos_token,
            add_space_prefix: false,
            ignore_merges,
            has_chat_template,
            pre_type,
            bpe_pre,
        })
    }

    pub fn kind(&self) -> TokenizerKind {
        self.kind
    }

    pub fn has_chat_template(&self) -> bool {
        self.has_chat_template
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn bos_token_id(&self) -> u32 {
        self.bos_token_id
    }

    pub fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    pub fn unk_token_id(&self) -> u32 {
        self.unk_token_id
    }

    pub fn pad_token_id(&self) -> u32 {
        self.pad_token_id
    }

    pub fn turn_start_id(&self) -> Option<u32> {
        self.turn_start_id
    }

    pub fn turn_end_id(&self) -> Option<u32> {
        self.turn_end_id
    }

    pub fn stop_token_ids(&self) -> &[u32] {
        &self.stop_token_ids
    }

    pub fn eog_token_ids(&self) -> &[u32] {
        &self.eog_token_ids
    }

    #[inline]
    pub fn is_stop_token(&self, id: u32) -> bool {
        self.stop_token_ids.contains(&id)
    }

    #[inline]
    pub fn is_eog_token(&self, id: u32) -> bool {
        self.eog_token_ids.contains(&id)
    }

    pub fn add_bos_token(&self) -> bool {
        self.add_bos_token
    }

    pub fn add_space_prefix(&self) -> bool {
        self.add_space_prefix
    }

    pub fn ignore_merges(&self) -> bool {
        self.ignore_merges
    }

    pub fn pre_type(&self) -> Option<&str> {
        self.pre_type.as_deref()
    }

    pub fn token_str(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }

    pub fn token_type(&self, id: u32) -> Option<i32> {
        self.token_types.get(id as usize).copied()
    }

    pub fn token_score(&self, id: u32) -> Option<f32> {
        self.scores.get(id as usize).copied()
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    pub fn is_special_token(&self, id: u32) -> bool {
        matches!(self.token_type(id), Some(3 | 4))
    }

    pub fn encode(&self, text: &str, add_bos: bool) -> Result<Vec<u32>> {
        self.encode_with_options(text, add_bos, true)
    }

    pub fn encode_with_options(
        &self,
        text: &str,
        add_bos: bool,
        parse_special: bool,
    ) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        if add_bos {
            out.push(self.bos_token_id);
        }
        if text.is_empty() {
            return Ok(out);
        }

        if !parse_special || self.special_tokens.is_empty() {
            self.encode_segment(text, true, &mut out);
            return Ok(out);
        }

        self.split_special(text, |piece| match piece {
            SpecialPiece::Special(sid) => out.push(sid),
            SpecialPiece::Text { start, end } => {
                self.encode_segment(&text[start..end], start == 0, &mut out);
            }
        });
        Ok(out)
    }

    /// Splits `text` into special tokens and the plain text between them, left to right.
    ///
    /// At each position the longest special token that starts there wins. Two special
    /// tokens with the same text resolve to the lower id. This is the order of
    /// `special_tokens`. Every byte is visited once and each visit walks the trie for at
    /// most the length of the longest special token.
    fn split_special(&self, text: &str, mut emit: impl FnMut(SpecialPiece)) {
        let bytes = text.as_bytes();
        let mut seg_start = 0usize;
        let mut pos = 0usize;
        while pos < bytes.len() {
            let Some(idx) = self.special_trie.match_at(bytes, pos) else {
                pos += 1;
                continue;
            };
            if seg_start < pos {
                emit(SpecialPiece::Text { start: seg_start, end: pos });
            }
            let (sp, sid) = &self.special_tokens[idx];
            emit(SpecialPiece::Special(*sid));
            pos += sp.len();
            seg_start = pos;
        }
        if seg_start < bytes.len() {
            emit(SpecialPiece::Text { start: seg_start, end: bytes.len() });
        }
    }

    /// The scan `split_special` replaced. It searches the rest of the text for every
    /// special token at each segment, so it is quadratic. Tests use it as the reference.
    #[cfg(test)]
    fn split_special_reference(&self, text: &str, mut emit: impl FnMut(SpecialPiece)) {
        let mut pos = 0usize;
        while pos < text.len() {
            let rest = &text[pos..];
            if let Some((_, sid)) = self
                .special_tokens
                .iter()
                .find(|(sp, _)| rest.starts_with(sp.as_str()))
            {
                let sp_len = self.tokens[*sid as usize].len();
                emit(SpecialPiece::Special(*sid));
                pos += sp_len;
                continue;
            }

            let mut next_special = text.len();
            for (sp, _) in &self.special_tokens {
                if let Some(rel) = rest.find(sp.as_str()) {
                    let abs = pos + rel;
                    if abs < next_special {
                        next_special = abs;
                    }
                }
            }
            emit(SpecialPiece::Text { start: pos, end: next_special });
            pos = next_special;
        }
    }

    /// `encode_with_options` built on the reference scan, for tests.
    #[cfg(test)]
    fn encode_with_options_reference(
        &self,
        text: &str,
        add_bos: bool,
        parse_special: bool,
    ) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos {
            out.push(self.bos_token_id);
        }
        if text.is_empty() {
            return out;
        }
        if !parse_special || self.special_tokens.is_empty() {
            self.encode_segment(text, true, &mut out);
            return out;
        }
        let mut is_first_seg = true;
        self.split_special_reference(text, |piece| {
            match piece {
                SpecialPiece::Special(sid) => out.push(sid),
                SpecialPiece::Text { start, end } => {
                    self.encode_segment(&text[start..end], is_first_seg, &mut out);
                }
            }
            is_first_seg = false;
        });
        out
    }

    fn encode_segment(&self, seg: &str, is_first: bool, out: &mut Vec<u32>) {
        if seg.is_empty() {
            return;
        }
        if self.kind == TokenizerKind::Gpt2Bpe {
            self.encode_gpt2_bpe(seg, out);
            return;
        }

        let mut normalized = String::with_capacity(seg.len() + 4);
        if self.add_space_prefix && is_first && !seg.starts_with(' ') && !seg.starts_with('▁') {
            normalized.push('▁');
        }
        for ch in seg.chars() {
            if ch == ' ' {
                normalized.push('▁');
            } else {
                normalized.push(ch);
            }
        }

        match self.kind {
            TokenizerKind::Gemma4Bpe if !self.merge_ranks.is_empty() => {
                self.encode_gemma4_bpe(&normalized, out);
            }
            _ => {
                self.encode_sentencepiece_dp(&normalized, out);
            }
        }
    }

    /// Applies the merge with the lowest rank, the leftmost one on ties, until none is left.
    fn merge_word(&self, syms: &mut Vec<Symbol>) {
        while syms.len() > 1 {
            let mut best_idx = usize::MAX;
            let mut best_rank = u32::MAX;
            let mut best_merged = 0u32;

            for idx in 0..(syms.len() - 1) {
                if let (Symbol::Tok(a), Symbol::Tok(b)) = (syms[idx], syms[idx + 1]) {
                    let key = ((a as u64) << 32) | (b as u64);
                    if let Some(&(rank, merged)) = self.merge_ranks.get(&key) {
                        if rank < best_rank {
                            best_rank = rank;
                            best_idx = idx;
                            best_merged = merged;
                        }
                    }
                }
            }

            if best_idx == usize::MAX {
                break;
            }
            syms[best_idx] = Symbol::Tok(best_merged);
            syms.remove(best_idx + 1);
        }
    }

    /// The same as `merge_word`. That one scans the whole word for every merge, which takes seconds for a run
    /// of 20,000 spaces, equals signs or Chinese characters.
    fn merge_long_word(&self, syms: &mut Vec<Symbol>) {
        let n = syms.len();
        // Neighbors of each symbol that is still there. A symbol merged into its left neighbor is `None`.
        let mut word: Vec<Option<Symbol>> = syms.iter().copied().map(Some).collect();
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut next: Vec<usize> = (1..=n).collect();
        // `(rank, left index, left id, right id, merged id)`, lowest rank first, then leftmost.
        let mut heap = BinaryHeap::new();
        let push = |heap: &mut BinaryHeap<_>, word: &[Option<Symbol>], i: usize, j: usize| {
            if let (Some(Some(Symbol::Tok(a))), Some(Some(Symbol::Tok(b)))) = (word.get(i), word.get(j)) {
                let key = ((*a as u64) << 32) | (*b as u64);
                if let Some(&(rank, merged)) = self.merge_ranks.get(&key) {
                    heap.push(Reverse((rank, i, *a, *b, merged)));
                }
            }
        };
        for i in 1..n {
            push(&mut heap, &word, i - 1, i);
        }
        while let Some(Reverse((_, i, a, b, merged))) = heap.pop() {
            let is = |at: usize, id: u32| matches!(word.get(at), Some(Some(Symbol::Tok(t))) if *t == id);
            let j = next[i];
            // An earlier merge may have replaced one of the two.
            if !is(i, a) || !is(j, b) {
                continue;
            }
            word[i] = Some(Symbol::Tok(merged));
            word[j] = None;
            next[i] = next[j];
            if next[i] < n {
                prev[next[i]] = i;
            }
            push(&mut heap, &word, prev[i], i);
            push(&mut heap, &word, i, next[i]);
        }
        syms.clear();
        syms.extend(word.into_iter().flatten());
    }

    fn encode_gpt2_bpe(&self, seg: &str, out: &mut Vec<u32>) {
        let mut syms: Vec<Symbol> = Vec::with_capacity(32);
        let mut word = String::with_capacity(64);
        let mut encode_chunk = |chunk: &str| {
            word.clear();
            for &b in chunk.as_bytes() {
                word.push(gpt2_byte_to_char(b));
            }
            if self.ignore_merges {
                if let Some(&id) = self.token_to_id.get(&word) {
                    out.push(id);
                    return;
                }
            }

            syms.clear();
            for ch in word.chars() {
                if let Some(&id) = self.char_to_id.get(&ch) {
                    syms.push(Symbol::Tok(id));
                } else {
                    syms.push(Symbol::FallbackChar(ch));
                }
            }

            if syms.len() > LONG_WORD {
                self.merge_long_word(&mut syms);
            } else {
                self.merge_word(&mut syms);
            }

            for sym in &syms {
                match *sym {
                    Symbol::Tok(id) => out.push(id),
                    Symbol::FallbackChar(_) => out.push(self.unk_token_id),
                }
            }
        };
        match self.bpe_pre {
            BpePreTokenizer::Qwen4 => for_each_qwen4_chunk(seg, &mut encode_chunk),
            BpePreTokenizer::Gpt4o => for_each_gpt4o_chunk(seg, &mut encode_chunk),
        }
    }

    fn encode_gemma4_bpe(&self, normalized: &str, out: &mut Vec<u32>) {
        let mut syms: Vec<Symbol> = Vec::with_capacity(32);
        for_each_gemma4_chunk(normalized, |chunk| {
            syms.clear();
            for ch in chunk.chars() {
                if let Some(&id) = self.char_to_id.get(&ch) {
                    syms.push(Symbol::Tok(id));
                } else {
                    syms.push(Symbol::FallbackChar(ch));
                }
            }

            if syms.len() > LONG_WORD {
                self.merge_long_word(&mut syms);
            } else {
                self.merge_word(&mut syms);
            }

            for sym in &syms {
                match *sym {
                    Symbol::Tok(id) => out.push(id),
                    Symbol::FallbackChar(ch) => self.push_char_fallback(ch, out),
                }
            }
        });
    }

    fn encode_sentencepiece_dp(&self, normalized: &str, out: &mut Vec<u32>) {
        let n = normalized.len();
        let mut best_score = vec![f32::NEG_INFINITY; n + 1];
        let mut prev_pos = vec![0usize; n + 1];
        let mut prev_tok = vec![self.unk_token_id; n + 1];
        best_score[0] = 0.0;

        for start in 0..n {
            if !normalized.is_char_boundary(start) || best_score[start] == f32::NEG_INFINITY {
                continue;
            }
            let first_ch = normalized[start..].chars().next().unwrap();
            let first_end = start + first_ch.len_utf8();

            let mut matched_any = false;
            let mut end = first_end;
            while end <= n {
                if normalized.is_char_boundary(end) {
                    let sub = &normalized[start..end];
                    if let Some(&id) = self.token_to_id.get(sub) {
                        let ty = self.token_types.get(id as usize).copied().unwrap_or(1);
                        if ty != 3 && ty != 4 {
                            let sc = self.scores.get(id as usize).copied().unwrap_or(0.0);
                            let cand = best_score[start] + sc;
                            if cand > best_score[end] {
                                best_score[end] = cand;
                                prev_pos[end] = start;
                                prev_tok[end] = id;
                            }
                            if end == first_end {
                                matched_any = true;
                            }
                        }
                    }
                }
                if end == n {
                    break;
                }
                end += normalized[end..].chars().next().unwrap().len_utf8();
            }

            if !matched_any {
                let cand = best_score[start] - 100.0;
                if cand > best_score[first_end] {
                    best_score[first_end] = cand;
                    prev_pos[first_end] = start;
                    prev_tok[first_end] = u32::MAX; // sentinel: fallback char bytes
                }
            }
        }

        let mut rev = Vec::new();
        let mut cur = n;
        while cur > 0 {
            let p = prev_pos[cur];
            let tid = prev_tok[cur];
            rev.push((p, cur, tid));
            cur = p;
        }
        for &(start, end, tid) in rev.iter().rev() {
            if tid == u32::MAX {
                for ch in normalized[start..end].chars() {
                    self.push_char_fallback(ch, out);
                }
            } else {
                out.push(tid);
            }
        }
    }

    fn push_char_fallback(&self, ch: char, out: &mut Vec<u32>) {
        let mut buf = [0u8; 4];
        let encoded = ch.encode_utf8(&mut buf);
        for &b in encoded.as_bytes() {
            if let Some(btid) = self.byte_tokens[b as usize] {
                out.push(btid);
            } else {
                out.push(self.unk_token_id);
            }
        }
    }

    pub fn token_to_bytes(&self, id: u32, skip_special: bool) -> Vec<u8> {
        let idx = id as usize;
        if idx >= self.tokens.len() {
            return Vec::new();
        }
        let ty = self.token_types.get(idx).copied().unwrap_or(1);
        let tok = &self.tokens[idx];

        if skip_special && (ty == 3 || ty == 4) {
            return Vec::new();
        }
        if self.kind == TokenizerKind::Gpt2Bpe {
            if ty == 3 || ty == 4 {
                return tok.as_bytes().to_vec();
            }
            return gpt2_unicode_to_bytes(tok);
        }
        if ty == 6 || (tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>')) {
            if let Some(b) = parse_byte_token(tok) {
                return vec![b];
            }
        }
        if !tok.contains('▁') {
            return tok.as_bytes().to_vec();
        }
        let mut s = String::with_capacity(tok.len());
        for ch in tok.chars() {
            if ch == '▁' {
                s.push(' ');
            } else {
                s.push(ch);
            }
        }
        s.into_bytes()
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> Result<String> {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            bytes.extend_from_slice(&self.token_to_bytes(id, skip_special));
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    pub fn stream_decoder(&self, skip_special: bool) -> TokenStreamDecoder<'_> {
        TokenStreamDecoder {
            tokenizer: self,
            skip_special,
            preserved_special_ids: Vec::new(),
            pending: Vec::with_capacity(8),
        }
    }

    /// Streams tokens with special tokens skipped except for explicit control tags such as `<think>` or `<tool_call>`.
    pub fn stream_decoder_preserving(&self, preserve_tags: &[&str]) -> TokenStreamDecoder<'_> {
        let mut preserved_special_ids = Vec::with_capacity(preserve_tags.len());
        for tag in preserve_tags {
            if let Some(id) = self.token_to_id(tag) {
                if !preserved_special_ids.contains(&id) {
                    preserved_special_ids.push(id);
                }
            }
        }
        TokenStreamDecoder {
            tokenizer: self,
            skip_special: true,
            preserved_special_ids,
            pending: Vec::with_capacity(8),
        }
    }
}

/// Incremental UTF-8 decoder that holds incomplete multi-byte sequences (e.g. `<0xXX>` byte
/// fallback tokens or split emojis) until complete UTF-8 characters can be emitted.
pub struct TokenStreamDecoder<'a> {
    tokenizer: &'a Tokenizer,
    skip_special: bool,
    preserved_special_ids: Vec<u32>,
    pending: Vec<u8>,
}

impl<'a> TokenStreamDecoder<'a> {
    pub fn push(&mut self, id: u32) -> String {
        let skip = if self.preserved_special_ids.contains(&id) {
            false
        } else {
            self.skip_special
        };
        let piece = self.tokenizer.token_to_bytes(id, skip);
        if piece.is_empty() {
            return String::new();
        }
        self.pending.extend_from_slice(&piece);
        self.drain_valid_utf8()
    }

    pub fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let out = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        out
    }

    fn drain_valid_utf8(&mut self) -> String {
        match std::str::from_utf8(&self.pending) {
            Ok(valid) => {
                let s = valid.to_owned();
                self.pending.clear();
                s
            }
            Err(err) => {
                let valid_up_to = err.valid_up_to();
                if err.error_len().is_none() {
                    // Incomplete trailing UTF-8 sequence; emit prefix and retain tail.
                    let prefix = std::str::from_utf8(&self.pending[..valid_up_to])
                        .unwrap_or("")
                        .to_owned();
                    self.pending.drain(..valid_up_to);
                    prefix
                } else {
                    // Invalid byte sequence; emit lossily up through invalid bytes and continue.
                    let up_to = valid_up_to + err.error_len().unwrap_or(1);
                    let prefix = String::from_utf8_lossy(&self.pending[..up_to]).into_owned();
                    self.pending.drain(..up_to);
                    let mut out = prefix;
                    out.push_str(&self.drain_valid_utf8());
                    out
                }
            }
        }
    }
}

/// Words with more symbols than this are merged with a heap. Below it, scanning is faster.
const LONG_WORD: usize = 64;

#[derive(Copy, Clone, Debug, PartialEq)]
enum Symbol {
    Tok(u32),
    FallbackChar(char),
}

/// One piece of text after splitting on special tokens.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SpecialPiece {
    /// A special token id.
    Special(u32),
    /// Plain text at byte range `start..end`.
    Text { start: usize, end: usize },
}

const SPECIAL_TRIE_NONE: u32 = u32::MAX;

struct SpecialTrieNode {
    /// `(byte, child node index)`, sorted by byte.
    children: Vec<(u8, u32)>,
    /// Index into `special_tokens` of the token that ends at this node.
    token: u32,
}

/// Byte trie over the special tokens.
struct SpecialTrie {
    /// Node for each first byte. `SPECIAL_TRIE_NONE` when no special token starts with it.
    first: [u32; 256],
    nodes: Vec<SpecialTrieNode>,
}

impl SpecialTrie {
    /// `specials` must be in match priority order. When two entries have the same text
    /// the earlier one is kept.
    fn build(specials: &[(String, u32)]) -> Self {
        let mut trie = Self {
            first: [SPECIAL_TRIE_NONE; 256],
            nodes: Vec::new(),
        };
        for (idx, (text, _)) in specials.iter().enumerate() {
            let bytes = text.as_bytes();
            let Some((&b0, tail)) = bytes.split_first() else {
                continue;
            };
            let mut node = trie.first[b0 as usize];
            if node == SPECIAL_TRIE_NONE {
                node = trie.push_node();
                trie.first[b0 as usize] = node;
            }
            for &b in tail {
                let found = trie.nodes[node as usize]
                    .children
                    .binary_search_by_key(&b, |&(cb, _)| cb);
                node = match found {
                    Ok(i) => trie.nodes[node as usize].children[i].1,
                    Err(i) => {
                        let child = trie.push_node();
                        trie.nodes[node as usize].children.insert(i, (b, child));
                        child
                    }
                };
            }
            let slot = &mut trie.nodes[node as usize].token;
            if *slot == SPECIAL_TRIE_NONE {
                *slot = idx as u32;
            }
        }
        trie
    }

    fn push_node(&mut self) -> u32 {
        self.nodes.push(SpecialTrieNode {
            children: Vec::new(),
            token: SPECIAL_TRIE_NONE,
        });
        (self.nodes.len() - 1) as u32
    }

    /// Returns the index of the longest special token that starts at `bytes[pos]`.
    #[inline]
    fn match_at(&self, bytes: &[u8], pos: usize) -> Option<usize> {
        let mut node = self.first[bytes[pos] as usize];
        if node == SPECIAL_TRIE_NONE {
            return None;
        }
        let mut best = SPECIAL_TRIE_NONE;
        let mut i = pos + 1;
        loop {
            let n = &self.nodes[node as usize];
            if n.token != SPECIAL_TRIE_NONE {
                best = n.token;
            }
            let Some(&b) = bytes.get(i) else {
                break;
            };
            match n.children.binary_search_by_key(&b, |&(cb, _)| cb) {
                Ok(c) => node = n.children[c].1,
                Err(_) => break,
            }
            i += 1;
        }
        if best == SPECIAL_TRIE_NONE {
            None
        } else {
            Some(best as usize)
        }
    }
}

fn parse_byte_token(tok: &str) -> Option<u8> {
    let inner = tok.strip_prefix("<0x")?.strip_suffix('>')?;
    if inner.len() != 2 {
        return None;
    }
    u8::from_str_radix(inner, 16).ok()
}

#[inline]
fn is_gemma4_other(ch: char) -> bool {
    ch != '▁' && !is_letter_or_mark(ch) && !is_decimal_digit(ch) && !ch.is_whitespace()
}

/// Exact Gemma 4 pre-tokenizer splitter operating on the space->`▁` normalized string.
fn for_each_gemma4_chunk<'a>(s: &'a str, mut f: impl FnMut(&'a str)) {
    let mut i = 0usize;
    let n = s.len();
    while i < n {
        let mut iter = s[i..].chars();
        let c = iter.next().unwrap();
        let c_end = i + c.len_utf8();

        // 1. Two or more '▁' stay together (not attached to following word/punctuation).
        if c == '▁' {
            if let Some('▁') = iter.next() {
                let mut j = c_end + '▁'.len_utf8();
                while j < n {
                    let nxt = s[j..].chars().next().unwrap();
                    if nxt == '▁' {
                        j += nxt.len_utf8();
                    } else {
                        break;
                    }
                }
                f(&s[i..j]);
                i = j;
                continue;
            }
        }

        // 2. Optional single '▁' followed by 1+ Unicode letters/marks (L | M).
        if c == '▁' {
            if let Some(nxt) = s[c_end..].chars().next() {
                if is_letter_or_mark(nxt) {
                    let mut j = c_end + nxt.len_utf8();
                    while j < n {
                        let ch = s[j..].chars().next().unwrap();
                        if is_letter_or_mark(ch) {
                            j += ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    f(&s[i..j]);
                    i = j;
                    continue;
                }
            }
        }
        if is_letter_or_mark(c) {
            let mut j = c_end;
            while j < n {
                let ch = s[j..].chars().next().unwrap();
                if is_letter_or_mark(ch) {
                    j += ch.len_utf8();
                } else {
                    break;
                }
            }
            f(&s[i..j]);
            i = j;
            continue;
        }

        // 3. Single decimal digit (\p{Nd}).
        if is_decimal_digit(c) {
            f(&s[i..c_end]);
            i = c_end;
            continue;
        }

        // 4. Optional single '▁' followed by 1+ punctuation/symbol/other non-ws chars.
        if c == '▁' {
            if let Some(nxt) = s[c_end..].chars().next() {
                if is_gemma4_other(nxt) {
                    let mut j = c_end + nxt.len_utf8();
                    while j < n {
                        let ch = s[j..].chars().next().unwrap();
                        if is_gemma4_other(ch) {
                            j += ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    f(&s[i..j]);
                    i = j;
                    continue;
                }
            }
        }
        if is_gemma4_other(c) {
            let mut j = c_end;
            while j < n {
                let ch = s[j..].chars().next().unwrap();
                if is_gemma4_other(ch) {
                    j += ch.len_utf8();
                } else {
                    break;
                }
            }
            f(&s[i..j]);
            i = j;
            continue;
        }

        // 5. Consecutive newlines (\n+).
        if c == '\n' {
            let mut j = c_end;
            while j < n && s.as_bytes()[j] == b'\n' {
                j += 1;
            }
            f(&s[i..j]);
            i = j;
            continue;
        }

        // 6. Consecutive tabs (\t+).
        if c == '\t' {
            let mut j = c_end;
            while j < n && s.as_bytes()[j] == b'\t' {
                j += 1;
            }
            f(&s[i..j]);
            i = j;
            continue;
        }

        // 7. Single character fallback (\r, single '▁' before digit/newline/EOF, etc.).
        f(&s[i..c_end]);
        i = c_end;
    }
}

#[inline]
fn is_qwen4_punct_other(ch: char) -> bool {
    !ch.is_whitespace() && !is_letter_or_mark(ch) && !ch.is_numeric()
}

#[inline]
fn match_qwen4_contraction(rest: &[u8]) -> Option<usize> {
    if rest.len() < 2 || rest[0] != b'\'' {
        return None;
    }
    match rest[1] {
        b's' | b'S' | b't' | b'T' | b'm' | b'M' | b'd' | b'D' => Some(2),
        b'r' | b'R' if rest.len() >= 3 && matches!(rest[2], b'e' | b'E') => Some(3),
        b'v' | b'V' if rest.len() >= 3 && matches!(rest[2], b'e' | b'E') => Some(3),
        b'l' | b'L' if rest.len() >= 3 && matches!(rest[2], b'l' | b'L') => Some(3),
        _ => None,
    }
}

/// Exact Qwen4 / `LLAMA_VOCAB_PRE_TYPE_QWEN35` pre-tokenizer splitter implementing:
/// `(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
pub(crate) fn for_each_qwen4_chunk<'a>(s: &'a str, mut f: impl FnMut(&'a str)) {
    let bytes = s.as_bytes();
    let n = s.len();
    let mut i = 0usize;

    while i < n {
        // 1. English contractions: (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
        if let Some(len) = match_qwen4_contraction(&bytes[i..]) {
            f(&s[i..i + len]);
            i += len;
            continue;
        }

        let c = s[i..].chars().next().unwrap();
        let c_end = i + c.len_utf8();

        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if is_letter_or_mark(c) {
            let mut j = c_end;
            while j < n {
                let ch = s[j..].chars().next().unwrap();
                if is_letter_or_mark(ch) {
                    j += ch.len_utf8();
                } else {
                    break;
                }
            }
            f(&s[i..j]);
            i = j;
            continue;
        }
        if c != '\r' && c != '\n' && !c.is_numeric() {
            if let Some(nxt) = s[c_end..].chars().next() {
                if is_letter_or_mark(nxt) {
                    let mut j = c_end + nxt.len_utf8();
                    while j < n {
                        let ch = s[j..].chars().next().unwrap();
                        if is_letter_or_mark(ch) {
                            j += ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    f(&s[i..j]);
                    i = j;
                    continue;
                }
            }
        }

        // 3. Single Unicode numeric character (\p{N}).
        if c.is_numeric() {
            f(&s[i..c_end]);
            i = c_end;
            continue;
        }

        // 4. Optional ASCII space followed by 1+ non-ws/letter/mark/number chars, plus trailing [\r\n]*.
        if c == ' ' {
            if let Some(nxt) = s[c_end..].chars().next() {
                if is_qwen4_punct_other(nxt) {
                    let mut j = c_end + nxt.len_utf8();
                    while j < n {
                        let ch = s[j..].chars().next().unwrap();
                        if is_qwen4_punct_other(ch) {
                            j += ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    while j < n && matches!(bytes[j], b'\r' | b'\n') {
                        j += 1;
                    }
                    f(&s[i..j]);
                    i = j;
                    continue;
                }
            }
        }
        if is_qwen4_punct_other(c) {
            let mut j = c_end;
            while j < n {
                let ch = s[j..].chars().next().unwrap();
                if is_qwen4_punct_other(ch) {
                    j += ch.len_utf8();
                } else {
                    break;
                }
            }
            while j < n && matches!(bytes[j], b'\r' | b'\n') {
                j += 1;
            }
            f(&s[i..j]);
            i = j;
            continue;
        }

        // 5, 6, 7. Whitespace runs: \s*[\r\n]+ | \s+(?!\S) | \s+
        if c.is_whitespace() {
            let mut ws_end = c_end;
            let mut prev_ws_end = i;
            let mut last_rn_end = if c == '\r' || c == '\n' { c_end } else { 0 };
            while ws_end < n {
                let ch = s[ws_end..].chars().next().unwrap();
                if ch.is_whitespace() {
                    prev_ws_end = ws_end;
                    ws_end += ch.len_utf8();
                    if ch == '\r' || ch == '\n' {
                        last_rn_end = ws_end;
                    }
                } else {
                    break;
                }
            }

            if last_rn_end > i {
                // Branch 5: \s*[\r\n]+
                f(&s[i..last_rn_end]);
                i = last_rn_end;
            } else if ws_end == n {
                // Branch 6 at end of segment: \s+(?!\S) consumes entire run
                f(&s[i..ws_end]);
                i = ws_end;
            } else if prev_ws_end > i {
                // Branch 6 before \S: \s+(?!\S) consumes all but the final whitespace char
                f(&s[i..prev_ws_end]);
                i = prev_ws_end;
            } else {
                // Branch 7: single whitespace char before \S
                f(&s[i..ws_end]);
                i = ws_end;
            }
            continue;
        }

        // Safety fallback (unreachable for well-formed Unicode since branches 2-7 partition all chars).
        f(&s[i..c_end]);
        i = c_end;
    }
}

/// Character classes the GPT-4o splitter tells apart. Non-ASCII codepoints use llama.cpp's
/// category table so the split matches what llama.cpp produces for the same text.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Gpt4oClass {
    /// `\r` or `\n`.
    Newline,
    /// Any other whitespace.
    Space,
    /// ASCII `A-Z`.
    AsciiUpper,
    /// ASCII `a-z`.
    AsciiLower,
    /// Non-ASCII letter of any case.
    WideLetter,
    /// Combining mark.
    Mark,
    Number,
    /// Punctuation, symbols, controls and everything else.
    Other,
}

impl Gpt4oClass {
    fn of(c: char) -> Self {
        if c.is_ascii() {
            return match c {
                '\r' | '\n' => Self::Newline,
                ' ' | '\t' | '\x0B' | '\x0C' => Self::Space,
                'A'..='Z' => Self::AsciiUpper,
                'a'..='z' => Self::AsciiLower,
                '0'..='9' => Self::Number,
                _ => Self::Other,
            };
        }
        if is_llama_whitespace(c) {
            Self::Space
        } else if is_llama_letter(c) {
            Self::WideLetter
        } else if is_llama_mark(c) {
            Self::Mark
        } else if is_llama_number(c) {
            Self::Number
        } else {
            Self::Other
        }
    }

    /// `(?=[\p{L}\p{M}])[^a-z]`: a letter or mark that is not ASCII lower case.
    #[inline]
    fn is_upperish(self) -> bool {
        matches!(self, Self::AsciiUpper | Self::WideLetter | Self::Mark)
    }

    /// `(?=[\p{L}\p{M}])[^A-Z]`: a letter or mark that is not ASCII upper case.
    #[inline]
    fn is_lowerish(self) -> bool {
        matches!(self, Self::AsciiLower | Self::WideLetter | Self::Mark)
    }

    /// `[^\r\n\p{L}\p{N}]`, the optional single character in front of a word.
    #[inline]
    fn is_word_prefix(self) -> bool {
        matches!(self, Self::Space | Self::Mark | Self::Other)
    }

    /// `[^\s\p{L}\p{N}]`.
    #[inline]
    fn is_symbolic(self) -> bool {
        matches!(self, Self::Mark | Self::Other)
    }

    #[inline]
    fn is_whitespace(self) -> bool {
        matches!(self, Self::Newline | Self::Space)
    }
}

/// `((?=[\p{L}\p{M}])[^a-z])*((?=[\p{L}\p{M}])[^A-Z])+` starting at index `p`, with the
/// backtracking of an ECMAScript regex engine: the first group gives characters back until the
/// second group can take at least one. Returns the end index of the match.
fn gpt4o_word_lower_tail(cls: &[Gpt4oClass], p: usize) -> Option<usize> {
    let n = cls.len();
    let mut u = p;
    while u < n && cls[u].is_upperish() {
        u += 1;
    }
    let mut start = u;
    loop {
        if start < n && cls[start].is_lowerish() {
            let mut w = start + 1;
            while w < n && cls[w].is_lowerish() {
                w += 1;
            }
            return Some(w);
        }
        if start == p {
            return None;
        }
        start -= 1;
    }
}

/// `((?=[\p{L}\p{M}])[^a-z])+((?=[\p{L}\p{M}])[^A-Z])*` starting at index `p`.
fn gpt4o_word_upper_head(cls: &[Gpt4oClass], p: usize) -> Option<usize> {
    let n = cls.len();
    let mut u = p;
    while u < n && cls[u].is_upperish() {
        u += 1;
    }
    if u == p {
        return None;
    }
    while u < n && cls[u].is_lowerish() {
        u += 1;
    }
    Some(u)
}

/// GPT-4o pre-tokenizer splitter (`LLAMA_VOCAB_PRE_TYPE_GPT4O`), used by `inkling2`. It
/// implements the regex llama.cpp runs for this pre-type:
///
/// `[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+`
///
/// llama.cpp evaluates it on a "collapsed" copy of the text where `[^a-z]` and `[^A-Z]` only
/// exclude ASCII letters, so a non-ASCII letter of either case fits both word groups. This
/// splitter follows that behavior, not the original tokenizer.json regex, because llama.cpp is
/// what the GGUF is checked against. The two differ only on words that mix non-ASCII letters
/// with ASCII capitals (for example `ÉCOLE` splits into `É` and `COLE` here).
pub(crate) fn for_each_gpt4o_chunk<'a>(s: &'a str, mut f: impl FnMut(&'a str)) {
    let bytes = s.as_bytes();
    let mut offs: Vec<usize> = Vec::with_capacity(s.len() + 1);
    let mut cls: Vec<Gpt4oClass> = Vec::with_capacity(s.len());
    for (off, ch) in s.char_indices() {
        offs.push(off);
        cls.push(Gpt4oClass::of(ch));
    }
    offs.push(s.len());
    let n = cls.len();

    let mut i = 0usize;
    'outer: while i < n {
        let c = cls[i];

        // Alternatives 1 and 2: optional prefix character, a cased word, optional contraction.
        // The prefix is greedy, so each alternative tries with it first and then without.
        type WordMatcher = fn(&[Gpt4oClass], usize) -> Option<usize>;
        let word_matchers: [WordMatcher; 2] =
            [gpt4o_word_lower_tail, gpt4o_word_upper_head];
        for matcher in word_matchers {
            let mut end = None;
            if c.is_word_prefix() {
                end = matcher(&cls, i + 1);
            }
            if end.is_none() {
                end = matcher(&cls, i);
            }
            if let Some(e) = end {
                let mut byte_end = offs[e];
                if let Some(len) = match_qwen4_contraction(&bytes[byte_end..]) {
                    byte_end += len;
                }
                f(&s[offs[i]..byte_end]);
                // The contraction is ASCII, so bytes and characters advance together.
                i = e + (byte_end - offs[e]);
                continue 'outer;
            }
        }

        // Alternative 3: \p{N}{1,3}
        if c == Gpt4oClass::Number {
            let mut j = i + 1;
            while j < n && j < i + 3 && cls[j] == Gpt4oClass::Number {
                j += 1;
            }
            f(&s[offs[i]..offs[j]]);
            i = j;
            continue;
        }

        // Alternative 4: ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
        let sym_start = if bytes[offs[i]] == b' ' && i + 1 < n && cls[i + 1].is_symbolic() {
            Some(i + 1)
        } else if c.is_symbolic() {
            Some(i)
        } else {
            None
        };
        if let Some(start) = sym_start {
            let mut j = start + 1;
            while j < n && cls[j].is_symbolic() {
                j += 1;
            }
            while j < n && matches!(bytes[offs[j]], b'\r' | b'\n' | b'/') {
                j += 1;
            }
            f(&s[offs[i]..offs[j]]);
            i = j;
            continue;
        }

        // Alternatives 5, 6, 7: `\s*[\r\n]+`, `\s+(?!\S)`, `\s+`
        if c.is_whitespace() {
            let mut run_end = i;
            let mut last_newline = None;
            while run_end < n && cls[run_end].is_whitespace() {
                if cls[run_end] == Gpt4oClass::Newline {
                    last_newline = Some(run_end);
                }
                run_end += 1;
            }
            let end = match last_newline {
                // Through the last line break of the run.
                Some(nl) => nl + 1,
                // A run at the end of the segment is taken whole.
                None if run_end == n => run_end,
                // Before a visible character the run keeps its last whitespace for the next word.
                None if run_end - i >= 2 => run_end - 1,
                None => run_end,
            };
            f(&s[offs[i]..offs[end]]);
            i = end;
            continue;
        }

        // Not reachable: the alternatives above cover every class.
        f(&s[offs[i]..offs[i + 1]]);
        i += 1;
    }
}

#[cfg(test)]
mod special_split_tests {
    use super::*;
    use crate::gguf::GgufArray;
    use crate::synthetic::GgufBuilder;

    /// Special tokens that are prefixes of each other, overlap, repeat, or hold
    /// multi-byte characters. The two `<|a|>` entries have different ids.
    const TRICKY_SPECIALS: &[&str] = &[
        "<|a|>", "<|a", "|>", "<|ab|>", "<|a|>", "ab", "bc", "abcab", "<", "é<", "日本", "> ",
        "<|a|><|a|>",
    ];

    const ALPHABET: &[&str] = &["a", "b", "c", "<", "|", ">", " ", "\n", "é", "日", "本", "😀"];

    /// GPT-2 byte-level tokenizer: 256 byte tokens, then the special tokens.
    fn gpt2_tokenizer(specials: &[&str]) -> Tokenizer {
        let mut tokens = Vec::new();
        let mut ttypes = Vec::new();
        for b in 0u8..=255u8 {
            tokens.push(gpt2_byte_to_char(b).to_string());
            ttypes.push(1i32);
        }
        for (i, sp) in specials.iter().enumerate() {
            tokens.push(sp.to_string());
            ttypes.push(if i % 2 == 0 { 3 } else { 4 });
        }
        let bytes = GgufBuilder::new()
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_str("tokenizer.ggml.pre", "qwen4")
            .kv_array("tokenizer.ggml.tokens", GgufArray::String(tokens))
            .kv_array("tokenizer.ggml.token_type", GgufArray::I32(ttypes))
            .kv_u32("tokenizer.ggml.eos_token_id", 0)
            .kv_u32("tokenizer.ggml.padding_token_id", 0)
            .kv_bool("tokenizer.ggml.add_bos_token", false)
            .build();
        Tokenizer::from_gguf(&GgufFile::from_bytes(bytes).unwrap()).unwrap()
    }

    /// SentencePiece tokenizer with `add_space_prefix`, so the first-segment flag matters.
    fn sentencepiece_tokenizer(specials: &[&str]) -> Tokenizer {
        let mut tokens: Vec<String> = Vec::new();
        let mut ttypes = Vec::new();
        let mut scores = Vec::new();
        for (tok, ty) in [("<pad>", 3), ("<eos>", 3), ("<bos>", 3), ("<unk>", 2)] {
            tokens.push(tok.to_string());
            ttypes.push(ty);
            scores.push(0.0f32);
        }
        for (i, tok) in ["▁", "a", "b", "c", "▁a", "ab", "<", "|", ">", "é", "\n"]
            .iter()
            .enumerate()
        {
            tokens.push(tok.to_string());
            ttypes.push(1);
            scores.push(-1.0 - i as f32 * 0.25);
        }
        for (i, sp) in specials.iter().enumerate() {
            tokens.push(sp.to_string());
            ttypes.push(if i % 2 == 0 { 3 } else { 4 });
            scores.push(0.0);
        }
        let bytes = GgufBuilder::new()
            .kv_str("tokenizer.ggml.model", "llama")
            .kv_array("tokenizer.ggml.tokens", GgufArray::String(tokens))
            .kv_array("tokenizer.ggml.scores", GgufArray::F32(scores))
            .kv_array("tokenizer.ggml.token_type", GgufArray::I32(ttypes))
            .kv_u32("tokenizer.ggml.bos_token_id", 2)
            .kv_u32("tokenizer.ggml.eos_token_id", 1)
            .kv_u32("tokenizer.ggml.unknown_token_id", 3)
            .kv_u32("tokenizer.ggml.padding_token_id", 0)
            .kv_bool("tokenizer.ggml.add_space_prefix", true)
            .build();
        let tok = Tokenizer::from_gguf(&GgufFile::from_bytes(bytes).unwrap()).unwrap();
        assert_eq!(tok.kind(), TokenizerKind::SentencePiece);
        assert!(tok.add_space_prefix());
        tok
    }

    fn pieces(tok: &Tokenizer, text: &str) -> Vec<SpecialPiece> {
        let mut v = Vec::new();
        tok.split_special(text, |p| v.push(p));
        v
    }

    fn reference_pieces(tok: &Tokenizer, text: &str) -> Vec<SpecialPiece> {
        let mut v = Vec::new();
        tok.split_special_reference(text, |p| v.push(p));
        v
    }

    /// Checks the split and the final token ids against the old scan.
    fn assert_same_as_reference(tok: &Tokenizer, text: &str) {
        let new = pieces(tok, text);
        let old = reference_pieces(tok, text);
        assert_eq!(new, old, "split differs for {text:?}");

        // The pieces must cover the text in order with no gaps.
        let mut pos = 0usize;
        for p in &new {
            match *p {
                SpecialPiece::Text { start, end } => {
                    assert_eq!(start, pos, "gap in {text:?}");
                    assert!(start < end);
                    pos = end;
                }
                SpecialPiece::Special(sid) => {
                    let sp = tok.token_str(sid).unwrap();
                    assert!(text[pos..].starts_with(sp), "bad special in {text:?}");
                    pos += sp.len();
                }
            }
        }
        assert_eq!(pos, text.len(), "split does not cover {text:?}");

        for add_bos in [false, true] {
            for parse_special in [false, true] {
                assert_eq!(
                    tok.encode_with_options(text, add_bos, parse_special).unwrap(),
                    tok.encode_with_options_reference(text, add_bos, parse_special),
                    "token ids differ for {text:?} add_bos={add_bos} parse_special={parse_special}"
                );
            }
        }
    }

    /// xorshift64. The tests need repeatable input, not good randomness.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    #[test]
    fn special_split_matches_reference_on_fixed_cases() {
        let cases: &[&str] = &[
            "",
            "a",
            "plain text with no special tokens at all",
            "<|a|>",
            "<|a|><|a|>",
            "<|a|><|a|><|a|>",
            "<|a|><|ab|><|a|>",
            "<|a|>x<|ab|>",
            "x<|a|>",
            "<|a|>x",
            "x<|a|>y<|ab|>z",
            "<|a",
            "<|a|",
            "<|ab",
            "<|ab|",
            "<|abc|>",
            "<<<<",
            "<|<|a|>",
            "|>|>",
            "ab",
            "abc",
            "abcab",
            "abcabc",
            "abcabcab",
            "xabcab",
            "aab",
            "abab",
            "bcbc",
            "cabcabx",
            "é<",
            "éé<|a|>é",
            "é<|a|>",
            "<|a|>é",
            "日本",
            "日本日本",
            "日<|a|>本",
            "日日本本",
            "本日本",
            "😀<|a|>😀",
            "😀日本😀",
            "> ",
            ">  > ",
            "a > b",
            " leading space",
            " <|a|> ",
            "<|a|> a",
            "a b<|a|>a b",
            "\n<|a|>\n",
        ];
        for tok in [
            gpt2_tokenizer(TRICKY_SPECIALS),
            sentencepiece_tokenizer(TRICKY_SPECIALS),
        ] {
            for text in cases {
                assert_same_as_reference(&tok, text);
            }
        }
    }

    #[test]
    fn special_split_picks_longest_then_lowest_id() {
        let tok = gpt2_tokenizer(TRICKY_SPECIALS);
        let id = |i: usize| 256 + i as u32;

        // `<|a|><|a|>` (index 12) beats `<|a|>` at position 0.
        assert_eq!(pieces(&tok, "<|a|><|a|>"), vec![SpecialPiece::Special(id(12))]);
        // Two tokens share the text `<|a|>` (index 0 and 4). The lower id wins.
        assert_eq!(
            pieces(&tok, "<|a|>x"),
            vec![SpecialPiece::Special(id(0)), SpecialPiece::Text { start: 5, end: 6 }]
        );
        // `<|a` (index 1) matches when the longer tokens do not, then `|` is text.
        assert_eq!(
            pieces(&tok, "<|a|"),
            vec![SpecialPiece::Special(id(1)), SpecialPiece::Text { start: 3, end: 4 }]
        );
        // `ab` at 0 wins over `bc` at 1 because the scan goes left to right.
        assert_eq!(
            pieces(&tok, "abc"),
            vec![SpecialPiece::Special(id(5)), SpecialPiece::Text { start: 2, end: 3 }]
        );
        // Multi-byte text before a special token keeps its byte offsets.
        assert_eq!(
            pieces(&tok, "😀日本"),
            vec![SpecialPiece::Text { start: 0, end: 4 }, SpecialPiece::Special(id(10))]
        );
    }

    #[test]
    fn special_split_matches_reference_on_random_strings() {
        let toks = [
            gpt2_tokenizer(TRICKY_SPECIALS),
            sentencepiece_tokenizer(TRICKY_SPECIALS),
        ];
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let mut with_special = 0usize;
        for _ in 0..4000 {
            let n = rng.below(24);
            let mut text = String::new();
            for _ in 0..n {
                match rng.below(10) {
                    0..=5 => text.push_str(ALPHABET[rng.below(ALPHABET.len())]),
                    6..=8 => text.push_str(TRICKY_SPECIALS[rng.below(TRICKY_SPECIALS.len())]),
                    _ => {
                        // A special token cut short at a character boundary.
                        let sp = TRICKY_SPECIALS[rng.below(TRICKY_SPECIALS.len())];
                        let keep = rng.below(sp.chars().count());
                        text.extend(sp.chars().take(keep));
                    }
                }
            }
            for tok in &toks {
                assert_same_as_reference(tok, &text);
            }
            if pieces(&toks[0], &text)
                .iter()
                .any(|p| matches!(p, SpecialPiece::Special(_)))
            {
                with_special += 1;
            }
        }
        // Most random strings should exercise the special path.
        assert!(with_special > 2000, "only {with_special} strings held a special token");
    }

    #[test]
    fn special_split_matches_reference_with_real_style_tokens() {
        let specials: Vec<String> = (0..25).map(|i| format!("<|special_{i}|>")).collect();
        let refs: Vec<&str> = specials.iter().map(String::as_str).collect();
        let tok = gpt2_tokenizer(&refs);
        let mut rng = Rng(0xD1B5_4A32_D192_ED03);
        let parts = ["a", " ", "<", "<|", "<|special_", "|>", "1", "2", "é", "\n"];
        for _ in 0..1500 {
            let n = rng.below(16);
            let mut text = String::new();
            for _ in 0..n {
                if rng.below(3) == 0 {
                    text.push_str(refs[rng.below(refs.len())]);
                } else {
                    text.push_str(parts[rng.below(parts.len())]);
                }
            }
            assert_same_as_reference(&tok, &text);
        }
    }

    /// Both ways to merge a word give the same symbols, for random merge tables and for real ones.
    #[test]
    fn long_words_merge_like_short_ones() {
        let mut rng = Rng(0x2545_F491_4F6C_DD1D);
        for round in 0..3000 {
            let mut tok = gpt2_tokenizer(&[]);
            let ids = 2 + rng.below(6);
            for rank in 0..rng.below(40) {
                let pair = (rng.below(ids + rank) as u64) << 32 | rng.below(ids + rank) as u64;
                // Several pairs may share a rank or a result.
                tok.merge_ranks.entry(pair).or_insert((rng.below(30) as u32, rng.below(ids + rank + 1) as u32));
            }
            let word: Vec<Symbol> = (0..rng.below(if round % 10 == 0 { 400 } else { 40 }))
                .map(|_| if rng.below(30) == 0 { Symbol::FallbackChar('x') } else { Symbol::Tok(rng.below(ids) as u32) })
                .collect();
            let (mut a, mut b) = (word.clone(), word);
            tok.merge_word(&mut a);
            tok.merge_long_word(&mut b);
            assert_eq!(a, b);
        }
        let parts = ["a", " ", "=", "日本語", "が", "\n", "ab", "the", "-", "é", "0", "ACGT", "👩‍👧"];
        for path in cached_ggufs() {
            let Some(tok) = GgufFile::open(&path).ok().and_then(|g| Tokenizer::from_gguf(&g).ok()) else {
                continue;
            };
            for _ in 0..300 {
                let kinds = 1 + rng.below(3);
                let picks: Vec<&str> = (0..kinds).map(|_| parts[rng.below(parts.len())]).collect();
                let text: String = (0..rng.below(300)).map(|_| picks[rng.below(kinds)]).collect();
                let word = gpt2_bytes_to_unicode(text.as_bytes());
                let word: Vec<Symbol> =
                    word.chars().map(|c| tok.char_to_id.get(&c).map_or(Symbol::FallbackChar(c), |&id| Symbol::Tok(id))).collect();
                let (mut a, mut b) = (word.clone(), word);
                tok.merge_word(&mut a);
                tok.merge_long_word(&mut b);
                assert_eq!(a, b, "{text:?}");
            }
        }
    }

    #[test]
    fn a_long_run_of_one_character_takes_no_time() {
        let mut tok = gpt2_tokenizer(&[]);
        tok.merge_ranks.insert(0x61_0000_0061, (0, 0x62));
        let start = std::time::Instant::now();
        let ids = tok.encode(&"a".repeat(200_001), false).unwrap();
        assert!(ids[..100_000].iter().all(|&id| id == 0x62) && ids[100_000..] == [0x61]);
        // A scan per merge would take minutes.
        assert!(start.elapsed() < std::time::Duration::from_secs(5), "{:?}", start.elapsed());
    }

    /// GGUF files in the local model cache. Empty on a machine without downloaded models.
    fn cached_ggufs() -> Vec<std::path::PathBuf> {
        let base = ["LOOPY_MODELS_DIR", "LOOPY_MODEL_DIR"]
            .into_iter()
            .find_map(std::env::var_os)
            .filter(|v| !v.is_empty())
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME")
                    .or_else(|| std::env::var_os("USERPROFILE"))
                    .map(|h| std::path::PathBuf::from(h).join(".cache").join("loopy").join("models"))
            });
        let Some(base) = base else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for dir in [base.clone(), base.join("MTP")] {
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().is_some_and(|e| e == "gguf") && path.is_file() {
                    out.push(path);
                }
            }
        }
        out.sort();
        out
    }

    /// Runs the old and new scans over text built from each cached model's own special
    /// tokens. Skips itself when no model is cached.
    #[test]
    fn special_split_matches_reference_on_real_vocabs_if_present() {
        let plain = [
            "Hello, world!", " ", "\n", "\n\n", "<", "<|", "|>", ">", "</", "user", "model",
            "1 + 1 = 2", "é", "日本語", "😀", "    indented", "\t",
        ];
        for path in cached_ggufs() {
            let Ok(gguf) = GgufFile::open(&path) else {
                continue;
            };
            let Ok(tok) = Tokenizer::from_gguf(&gguf) else {
                continue;
            };
            let n = tok.special_tokens.len();
            if n == 0 {
                continue;
            }
            // The longest tokens, the shortest ones, and a spread in between.
            let mut picks: Vec<&str> = Vec::new();
            for i in (0..n.min(12)).chain(n.saturating_sub(12)..n) {
                picks.push(tok.special_tokens[i].0.as_str());
            }
            for i in 0..24 {
                picks.push(tok.special_tokens[i * n / 24].0.as_str());
            }

            let mut rng = Rng(0xA076_1D64_78BD_642F);
            let mut checked = 0usize;
            let mut with_special = 0usize;
            for _ in 0..80 {
                let mut text = String::new();
                for _ in 0..rng.below(14) {
                    match rng.below(8) {
                        0..=3 => text.push_str(plain[rng.below(plain.len())]),
                        4..=6 => text.push_str(picks[rng.below(picks.len())]),
                        _ => {
                            let sp = picks[rng.below(picks.len())];
                            let keep = rng.below(sp.chars().count().max(1));
                            text.extend(sp.chars().take(keep));
                        }
                    }
                }
                assert_same_as_reference(&tok, &text);
                checked += 1;
                if pieces(&tok, &text).iter().any(|p| matches!(p, SpecialPiece::Special(_))) {
                    with_special += 1;
                }
            }
            println!(
                "{}: {n} special tokens, {checked} strings match the reference, {with_special} with a special token",
                path.display()
            );
        }
    }

    #[test]
    fn special_split_is_linear_on_adversarial_input() {
        let specials: Vec<String> = (0..25).map(|i| format!("<|special_{i}|>")).collect();
        let refs: Vec<&str> = specials.iter().map(String::as_str).collect();
        let tok = gpt2_tokenizer(&refs);

        let unit = "a<|special_0|>";
        let reps = (1usize << 20).div_ceil(unit.len());
        let text = unit.repeat(reps);
        assert!(text.len() >= 1 << 20);

        let start = std::time::Instant::now();
        let ids = tok.encode(&text, false).unwrap();
        let elapsed = start.elapsed();

        assert_eq!(ids.len(), reps * 2);
        let a_id = b'a' as u32;
        let special_id = 256u32;
        assert!(ids.chunks(2).all(|c| c == [a_id, special_id]));
        // The old scan needed minutes for this input. A debug build of the new one takes
        // well under a second, so 5 s leaves room for a slow or busy machine.
        assert!(
            elapsed < std::time::Duration::from_secs(5),
            "1 MiB adversarial input took {elapsed:?}"
        );
    }

    #[test]
    fn from_hf_dir_parses_gpt4o_bpe_and_added_tokens() {
        let dir = std::env::temp_dir().join(format!(
            "loopy_hf_tok_test_{}_{}",
            std::process::id(),
            line!()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut vocab = serde_json::Map::new();
        for b in 0u8..=255 {
            vocab.insert(gpt2_byte_to_char(b).to_string(), serde_json::json!(b as u32));
        }
        vocab.insert("hi".to_string(), serde_json::json!(256));

        let tok_json = serde_json::json!({
            "version": "1.0",
            "added_tokens": [
                {"id": 257, "content": "<|begin_of_text|>", "special": true},
                {"id": 258, "content": "<|end_of_text|>", "special": true},
                {"id": 259, "content": "<|eot|>", "special": true},
                {"id": 260, "content": "<|finetune_right_pad|>", "special": true}
            ],
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|\p{N}{1,3}"}},
                    {"type": "ByteLevel", "add_prefix_space": false}
                ]
            },
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                    {"SpecialToken": {"id": "<|begin_of_text|>", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}}
                ]
            },
            "model": {
                "type": "BPE",
                "ignore_merges": false,
                "vocab": vocab,
                "merges": [["h", "i"]]
            }
        });
        std::fs::write(dir.join("tokenizer.json"), tok_json.to_string()).unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::json!({
                "bos_token": "<|begin_of_text|>",
                "eos_token": "<|end_of_text|>",
                "pad_token": "<|finetune_right_pad|>"
            })
            .to_string(),
        )
        .unwrap();
        std::fs::write(dir.join("chat_template.jinja"), "{{ messages }}").unwrap();

        let tok = Tokenizer::from_hf_dir(&dir).unwrap();
        assert_eq!(tok.kind(), TokenizerKind::Gpt2Bpe);
        assert_eq!(tok.vocab_size(), 261);
        assert_eq!(tok.bos_token_id(), 257);
        assert_eq!(tok.eos_token_id(), 258);
        assert_eq!(tok.pad_token_id(), 260);
        assert!(tok.has_chat_template());
        assert!(tok.stop_token_ids().contains(&258));
        assert!(tok.stop_token_ids().contains(&259));

        let ids = tok.encode("hi<|eot|>", true).unwrap();
        assert_eq!(ids, vec![257, 256, 259]);
        let decoded = tok.decode(&[256], true).unwrap();
        assert_eq!(decoded, "hi");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
