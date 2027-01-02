//! Turns the conversation into prompt tokens that fit the context.

use std::borrow::Cow;
use std::sync::Arc;

use loopy_gguf::{
    format_glimmer_chat_with, format_glimmer_message, format_qwen4_chat_with_options,
    ChatFormatOptions, ChatMessage, ChatRole, Tokenizer,
};
use sha2::{Digest, Sha256};

use crate::SPARE_TOKENS;

type Result<T> = std::result::Result<T, (i32, String)>;

/// Stands in for the middle of a shortened message.
const CUT_MARK: &str = "\n\n[... the middle of this message was left out ...]\n\n";

/// A message of which only the first `head` and the last `tail` bytes are sent.
#[derive(Debug)]
struct Cut {
    index: usize,
    head: usize,
    tail: usize,
}

impl Cut {
    /// Keeps about `bytes` bytes of `text`. Most of a question is kept from the start, because that part is
    /// still in the KV cache, and most of an answer from the end, where the conversation goes on.
    fn new(index: usize, role: ChatRole, text: &str, bytes: usize) -> Self {
        let head = if role == ChatRole::User { bytes / 4 * 3 } else { bytes / 4 };
        let (mut head, mut start) = (head.min(text.len()), text.len().saturating_sub(bytes - head));
        while !text.is_char_boundary(head) {
            head -= 1;
        }
        while !text.is_char_boundary(start) {
            start += 1;
        }
        Self { index, head, tail: text.len() - start }
    }

    /// `None` if this cut does not belong to `text`.
    fn apply(&self, text: &str) -> Option<String> {
        let start = text.len().checked_sub(self.tail).filter(|&s| s >= self.head)?;
        Some([text.get(..self.head)?, CUT_MARK, text.get(start..)?].concat())
    }
}

/// The conversation as the model sees it. Everything here stays the same from turn to turn where it can, so
/// that the KV cache of the previous turn can be reused.
pub(crate) struct ChatPrompt {
    pub(crate) tokenizer: Arc<Tokenizer>,
    reasoning_strength: u32,
    is_qwen3: bool,
    /// Bytes of the longest token. A text of `n` bytes has at least `n / longest_token` tokens.
    longest_token: usize,
    /// Shortens a very long message instead of dropping it. Off by default, because it changes what the model
    /// sees and how much is read again.
    pub(crate) shorten_long: bool,
    /// Oldest chat messages that no longer fit the context.
    dropped: usize,
    /// Shortened messages, all in the oldest exchange that is still sent.
    cuts: Vec<Cut>,
    /// Date in the system prompt, fixed by the first message of the conversation.
    pub(crate) date: Option<String>,
    /// Optional device/runtime line injected into the system prompt and hashed into `chat_digest`.
    pub(crate) runtime_context: Option<String>,
}

impl ChatPrompt {
    #[cfg(test)]
    pub(crate) fn new(tokenizer: impl Into<Arc<Tokenizer>>, reasoning_strength: u32) -> Self {
        Self::new_for_arch(tokenizer, reasoning_strength, false)
    }

    pub(crate) fn new_for_arch(
        tokenizer: impl Into<Arc<Tokenizer>>,
        reasoning_strength: u32,
        is_qwen3: bool,
    ) -> Self {
        let tokenizer = tokenizer.into();
        let ids = 0..tokenizer.vocab_size() as u32;
        let longest_token = ids.filter_map(|id| tokenizer.token_str(id)).map(str::len).max().unwrap_or(1).max(1);
        Self {
            tokenizer,
            reasoning_strength,
            is_qwen3,
            longest_token,
            shorten_long: false,
            dropped: 0,
            cuts: Vec::new(),
            date: None,
            runtime_context: None,
        }
    }

    pub(crate) fn set_reasoning_strength(&mut self, reasoning_strength: u32) {
        self.reasoning_strength = reasoning_strength;
    }

    #[cfg(test)]
    pub(crate) fn reasoning_strength(&self) -> u32 {
        self.reasoning_strength
    }

    pub(crate) fn set_runtime_context(&mut self, ctx: Option<String>) {
        self.runtime_context = ctx.and_then(|s| {
            let trimmed = s.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_string())
        });
    }

    /// Forgets the conversation. The next one gets the date of its first message.
    pub(crate) fn new_chat(&mut self) {
        self.dropped = 0;
        self.cuts.clear();
        self.date = None;
    }

    /// Bind the decisions in `state` to all the original messages, even the parts that no longer
    /// fit in the prompt. A new turn may append messages but cannot change any of these.
    pub(crate) fn chat_digest(&self, messages: &[(ChatRole, &str)]) -> [u8; 32] {
        let mut digest = Sha256::new();
        digest.update(self.reasoning_strength.to_le_bytes());
        if let Some(ctx) = self.runtime_context.as_deref().filter(|s| !s.is_empty()) {
            digest.update([0xFF]);
            digest.update((ctx.len() as u64).to_le_bytes());
            digest.update(ctx.as_bytes());
        }
        for &(role, text) in messages {
            digest.update([u8::from(role == ChatRole::User)]);
            digest.update((text.len() as u64).to_le_bytes());
            digest.update(text.as_bytes());
        }
        digest.finalize().into()
    }

    pub(crate) fn context_note(&self, messages: &[(ChatRole, &str)]) -> Vec<u8> {
        let mut note = (messages.len() as u64).to_le_bytes().to_vec();
        note.extend(self.chat_digest(messages));
        note.extend(self.state());
        note
    }

    pub(crate) fn restore_note(&mut self, note: &[u8], messages: &[(ChatRole, &str)]) -> bool {
        let Some((count, rest)) = note.split_first_chunk::<8>() else { return false };
        let Some((digest, state)) = rest.split_first_chunk::<32>() else { return false };
        let n = u64::from_le_bytes(*count) as usize;
        n > 0 && n <= messages.len() && *digest == self.chat_digest(&messages[..n]) && self.restore_state(state)
    }

    /// What `fit` decided so far for this conversation, for `restore_state`.
    pub(crate) fn state(&self) -> Vec<u8> {
        let mut out = format!("{} {}", self.date.as_deref().unwrap_or("-"), self.dropped);
        for c in &self.cuts {
            out += &format!(" {} {} {}", c.index, c.head, c.tail);
        }
        out.into_bytes()
    }

    /// Goes on with a conversation from `state`. Changes nothing and returns `false` if it is not valid.
    pub(crate) fn restore_state(&mut self, state: &[u8]) -> bool {
        let parse = || {
            let mut words = std::str::from_utf8(state).ok()?.split(' ');
            let date = words.next().filter(|&d| d != "-").map(String::from);
            let numbers = words.map(|w| w.parse().ok()).collect::<Option<Vec<usize>>>()?;
            let (&dropped, cuts) = numbers.split_first()?;
            let (cuts, rest) = cuts.as_chunks::<3>();
            let cuts = cuts.iter().map(|&[index, head, tail]| Cut { index, head, tail }).collect();
            rest.is_empty().then_some((date, dropped, cuts))
        };
        let state = parse();
        let valid = state.is_some();
        if let Some(state) = state {
            (self.date, self.dropped, self.cuts) = state;
        }
        valid
    }

    pub(crate) fn encode(&self, text: &str) -> Result<Vec<u32>> {
        match self.tokenizer.encode(text, self.tokenizer.add_bos_token()) {
            Ok(ids) if !ids.is_empty() => Ok(ids),
            Ok(_) => Err((-3, "prompt tokenized to 0 tokens".into())),
            Err(e) => Err((-3, format!("tokenize failed: {e}"))),
        }
    }

    /// Tokens of a conversation that starts today, with the start of a reply if `reply`.
    pub(crate) fn chat_ids(&self, messages: &[ChatMessage], reply: bool) -> Result<Vec<u32>> {
        self.dated_ids(messages, reply, &local_date_today())
    }

    fn dated_ids(&self, messages: &[ChatMessage], reply: bool, date: &str) -> Result<Vec<u32>> {
        let runtime_ctx = self.runtime_context.as_deref().filter(|s| !s.is_empty());
        if self.is_qwen3 {
            let mut full = Vec::with_capacity(messages.len() + 1);
            let system = match runtime_ctx {
                Some(ctx) => format!(
                    "You are Muse, a helpful on-device AI assistant distilled from Muse Glimmer 1.5. Today's date is {date}.\n{ctx}"
                ),
                None => format!(
                    "You are Muse, a helpful on-device AI assistant distilled from Muse Glimmer 1.5. Today's date is {date}."
                ),
            };
            full.push(ChatMessage::system(system));
            full.extend_from_slice(messages);
            let opts = ChatFormatOptions {
                add_generation_prompt: reply,
                enable_thinking: self.reasoning_strength > 0,
                include_bos_token: false,
            };
            return self.encode(&format_qwen4_chat_with_options(&full, opts));
        }
        let opts = ChatFormatOptions { add_generation_prompt: reply, ..Default::default() };
        if let Some(ctx) = runtime_ctx {
            let mut full = Vec::with_capacity(messages.len() + 1);
            match messages.first() {
                Some(first) if matches!(first.role, ChatRole::System | ChatRole::Developer) => {
                    full.push(ChatMessage::new(first.role, format!("{}\n\n{ctx}", first.content)));
                    full.extend_from_slice(&messages[1..]);
                }
                _ => {
                    full.push(ChatMessage::system(ctx));
                    full.extend_from_slice(messages);
                }
            }
            return self.encode(&format_glimmer_chat_with(&full, opts, self.reasoning_strength, Some(date)));
        }
        self.encode(&format_glimmer_chat_with(messages, opts, self.reasoning_strength, Some(date)))
    }

    /// Tokens of one message as it stands in the prompt, `None` if there are more than `max`.
    fn message_ids(&self, (role, text): (ChatRole, &str), cut: Option<&Cut>, max: usize) -> Result<Option<Vec<u32>>> {
        let text = cut.and_then(|c| c.apply(text)).map_or(Cow::Borrowed(text), Cow::Owned);
        let text = if self.is_qwen3 {
            format!("<|im_start|>{}\n{text}<|im_end|>\n", role.qwen4_turn_name())
        } else {
            format_glimmer_message(role, &text)
        };
        // Tells without tokenizing that a huge message is too long.
        if text.len() / self.longest_token > max {
            return Ok(None);
        }
        let ids = self.tokenizer.encode(&text, false).map_err(|e| (-3, format!("tokenize failed: {e}")))?;
        Ok((ids.len() <= max).then_some(ids))
    }

    /// Prompt for the conversation, which holds user and assistant messages only. Once it leaves too little
    /// room for a reply, the oldest turns are dropped until half the context is free, so that the turns after
    /// that can reuse the cache again.
    ///
    /// Messages are tokenized from the newest back and only as far as the context reaches. That gives the same
    /// tokens as the whole text would, because every message starts and ends with a special token.
    pub(crate) fn fit(&mut self, messages: &[(ChatRole, &str)], ctx: usize) -> Result<Vec<u32>> {
        let is_user = |i: &usize| messages[*i].0 == ChatRole::User;
        if self.dropped >= messages.len() {
            self.dropped = 0;
            self.cuts.clear();
        }
        // Only messages before the newest question are ever cut.
        let next = (self.dropped + 1..messages.len()).find(is_user);
        if !self.cuts.is_empty() && (next.is_none() || !self.shorten_long) {
            self.cuts.clear();
            // Cut while the option was on. Without it, this exchange would have been dropped.
            self.dropped = next.unwrap_or(self.dropped);
        }
        let date = self.date.get_or_insert_with(local_date_today).clone();
        let system = self.dated_ids(&[], false, &date)?;
        let mut ids = self.dated_ids(&[], true, &date)?;
        let reply = ids.split_off(system.len());

        let limit = ctx.saturating_sub(1024.min(ctx / 4) + SPARE_TOKENS).max(ctx / 2);
        // Newest message first.
        let mut parts: Vec<Vec<u32>> = Vec::new();
        let mut total = system.len() + reply.len();
        let mut start = None;
        let fits = loop {
            let i = messages.len() - parts.len();
            if i == self.dropped {
                break true;
            }
            let i = i - 1;
            let Some(part) = self.message_ids(messages[i], self.cuts.iter().find(|c| c.index == i), ctx)? else {
                break false;
            };
            total += part.len();
            parts.push(part);
            if total > limit {
                break false;
            }
            if total <= ctx / 2 && i > self.dropped && is_user(&i) {
                start = Some(i);
            }
        };
        if !fits {
            let last = (self.dropped + 1..messages.len()).rev().find(is_user);
            if let Some(start) = start.or(last) {
                let oldest = std::mem::replace(&mut self.dropped, start);
                self.cuts.clear();
                parts.truncate(messages.len() - start);
                // If almost nothing is left, a very long message was dropped. The option puts part of it back.
                let kept = system.len() + reply.len() + parts.iter().map(Vec::len).sum::<usize>();
                let fits = parts.len() == messages.len() - start;
                if self.shorten_long && fits && (Some(start) == last || kept < ctx / 4) {
                    let room = (ctx / 2).max(kept + ctx / 8).min(limit).saturating_sub(kept);
                    if let Some(from) = (oldest..start).rev().find(is_user) {
                        self.shorten(messages, from, room, &mut parts)?;
                    }
                }
            }
        }
        while parts.len() < messages.len() - self.dropped {
            let i = messages.len() - parts.len() - 1;
            let Some(part) = self.message_ids(messages[i], None, ctx)? else {
                return Err((-5, format!("prompt is too long for the {ctx}-token context")));
            };
            parts.push(part);
        }
        ids.extend(parts.into_iter().rev().flatten());
        ids.extend(reply);
        Ok(ids)
    }

    /// Keeps the exchange `from..self.dropped`, which is too long, by leaving out the middle of its messages so
    /// that they take at most `room` tokens. Without this, one long message would erase everything before the
    /// newest turn, including itself.
    fn shorten(
        &mut self,
        messages: &[(ChatRole, &str)],
        from: usize,
        mut room: usize,
        parts: &mut Vec<Vec<u32>>,
    ) -> Result<()> {
        const MIN_TOKENS: usize = 64;
        let range = from..self.dropped;
        if room < MIN_TOKENS * range.len() {
            return Ok(());
        }
        let mut whole = Vec::new();
        for i in range.clone() {
            whole.push(self.message_ids(messages[i], None, room)?);
        }
        for i in range.rev() {
            let ids = whole.pop().flatten();
            // An equal share, or more if the older messages need less than theirs.
            let older: usize = whole.iter().map(|w| w.as_ref().map_or(room, Vec::len)).sum();
            let share = (room / (whole.len() + 1)).max(room.saturating_sub(older));
            let ids = match ids.filter(|ids| ids.len() <= share) {
                Some(ids) => ids,
                None => {
                    let (cut, ids) = self.cut_to(messages[i], i, share)?;
                    self.cuts.push(cut);
                    ids
                }
            };
            room -= ids.len().min(room);
            parts.push(ids);
        }
        self.dropped = from;
        Ok(())
    }

    /// The largest cut of a message that takes at most `max` tokens, to within a few words.
    fn cut_to(&self, message: (ChatRole, &str), index: usize, max: usize) -> Result<(Cut, Vec<u32>)> {
        let (role, text) = message;
        let mut best = (Cut { index, head: 0, tail: 0 }, Vec::new());
        // Doubles the size until it is too large, then halves the interval.
        let (mut low, mut high, mut found) = (0, text.len(), false);
        let mut size = (max * 2).min(high);
        while high - low > 32 {
            let cut = Cut::new(index, role, text, size);
            match self.message_ids(message, Some(&cut), max)? {
                Some(ids) => (low, best) = (size, (cut, ids)),
                None => (high, found) = (size, true),
            }
            size = if found { low + (high - low) / 2 } else { (size * 2).min(low + (high - low).div_ceil(2)) };
        }
        if best.1.is_empty() {
            best.1 = self.message_ids(message, Some(&best.0), usize::MAX)?.unwrap_or_default();
        }
        Ok(best)
    }
}

/// Today's date as `YYYY-MM-DD` in the time zone of the device.
fn local_date_today() -> String {
    // SAFETY: both calls only touch the two values passed to them.
    let tm = unsafe {
        let now = libc::time(std::ptr::null_mut());
        let mut tm: libc::tm = std::mem::zeroed();
        if libc::localtime_r(&now, &mut tm).is_null() {
            return loopy_gguf::utc_date_today();
        }
        tm
    };
    format!("{:04}-{:02}-{:02}", tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday)
}

#[cfg(test)]
mod tests {
    use super::*;
    use loopy_gguf::synthetic::{build_mini_glimmer_gguf, MiniGlimmerSpec};
    use loopy_gguf::GgufFile;
    use std::time::Instant;

    type Msg = (ChatRole, String);

    /// The counting `fit` replaced: tokenizes the whole conversation again for every turn it drops.
    fn reference(p: &ChatPrompt, messages: &[Msg], mut dropped: usize, ctx: usize) -> (usize, Vec<u32>) {
        let chat: Vec<ChatMessage> = messages.iter().map(|(r, t)| ChatMessage::new(*r, t.as_str())).collect();
        if dropped >= chat.len() {
            dropped = 0;
        }
        let mut ids = p.dated_ids(&chat[dropped..], true, DATE).unwrap();
        if ids.len() + 1024.min(ctx / 4) + SPARE_TOKENS > ctx {
            while ids.len() > ctx / 2 {
                let next = (dropped + 1..chat.len()).find(|&i| chat[i].role == ChatRole::User);
                let Some(next) = next else { break };
                dropped = next;
                ids = p.dated_ids(&chat[next..], true, DATE).unwrap();
            }
        }
        (dropped, ids)
    }

    const DATE: &str = "2026-12-25";

    fn refs(messages: &[Msg]) -> Vec<(ChatRole, &str)> {
        messages.iter().map(|(r, t)| (*r, t.as_str())).collect()
    }

    fn prompt(tokenizer: Tokenizer) -> ChatPrompt {
        ChatPrompt { date: Some(DATE.into()), ..ChatPrompt::new(tokenizer, 8) }
    }

    fn mini() -> ChatPrompt {
        let gguf = GgufFile::from_bytes(build_mini_glimmer_gguf(&MiniGlimmerSpec::default())).unwrap();
        prompt(Tokenizer::from_gguf(&gguf).unwrap())
    }

    #[test]
    fn restoring_a_note_checks_even_dropped_and_shortened_messages() {
        use ChatRole::{Assistant, User};
        let chat = [(User, "old"), (Assistant, "reply"), (User, "start middle end"), (Assistant, "ok"), (User, "more")];
        let mut original = mini();
        original.dropped = 2;
        original.cuts.push(Cut { index: 2, head: 5, tail: 3 });
        let note = original.context_note(&chat);
        let mut today = mini();
        today.date = Some("2026-12-26".into());
        let fresh = today.state();
        for (index, changed) in [(0, (User, "new")), (1, (User, "reply")), (2, (User, "start edited end")), (4, (User, "more!"))] {
            let mut other = chat;
            other[index] = changed;
            assert!(!today.restore_note(&note, &other));
            assert_eq!(today.state(), fresh);
        }
        assert!(!today.restore_note(&note, &chat[..4]));
        assert!(!today.restore_note(&original.state(), &chat), "old notes have no chat identity");
        assert_eq!(today.state(), fresh);
        let mut next = chat.to_vec();
        next.extend([(Assistant, "answer"), (User, "follow-up")]);
        assert!(today.restore_note(&note, &next));
        assert_eq!(today.state(), original.state());
        assert_eq!(today.fit(&next, 2048), original.fit(&next, 2048));
    }

    /// The tokenizer of the real model if it is in the model cache.
    fn real() -> Option<ChatPrompt> {
        let dir = std::env::var_os("LOOPY_MODELS_DIR").map(std::path::PathBuf::from);
        let dir = dir.or_else(|| Some(std::path::PathBuf::from(std::env::var_os("HOME")?).join(".cache/loopy/models")))?;
        let is_model = |p: &std::path::PathBuf| {
            p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("Muse-Glimmer")) && p.extension().is_some_and(|e| e == "gguf")
        };
        let path = std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path()).find(is_model)?;
        Some(prompt(Tokenizer::from_gguf(&GgufFile::open(path).ok()?).ok()?))
    }

    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % n as u64) as usize
        }

        fn text(&mut self, bytes: usize) -> String {
            const PIECES: &[&str] = &[
                "the quick brown fox ", "Hello, world! ", "\n\n", "\n", "    ", "\t", "  ", "1234567 ", "naïve Füße ",
                "日本語の文章です。", "Привет, мир ", "👩‍👩‍👧‍👦", "e\u{301}", "\u{200d}", "नमस्ते ", "مرحبا ", "fn main() { println!(\"{}\", x); }\n",
                "if (a <= b && c != d) return a[i]++;\n", "https://example.com/a?b=c&d=%20 ", "<|", "|>", "<|eot|>", "<|start|>user<|message|>",
                "<image>", "don't ", "I'LL ", "\r\n", "——", "a", " ", "$x^2$ ", "```rust\n", "\u{0}",
            ];
            let mut out = String::new();
            while out.len() < bytes {
                out.push_str(PIECES[self.below(PIECES.len())]);
            }
            out
        }

        /// A conversation with mostly short, some long, some huge and some empty messages.
        fn chat(&mut self, max_messages: usize, ctx: usize) -> Vec<Msg> {
            let strict = self.below(3) > 0;
            let scale = [ctx / 40, ctx / 10, ctx / 2, ctx * 3][self.below(4)].max(2);
            (0..1 + self.below(max_messages))
                .map(|i| {
                    let user = if strict { i % 2 == 0 } else { self.below(2) == 0 };
                    let bytes = match self.below(12) {
                        0 => 0,
                        1 => self.below(ctx * 2),
                        2 if self.below(4) == 0 => ctx * 3 + self.below(ctx * 4),
                        _ => self.below(scale),
                    };
                    (if user { ChatRole::User } else { ChatRole::Assistant }, self.text(bytes))
                })
                .collect()
        }
    }

    /// Checks one call against the reference, which it must match exactly by default. With the option, shortened
    /// messages may only come on top of what the reference returns. Then the result is true.
    fn check(p: &mut ChatPrompt, chat: &[Msg], dropped: usize, ctx: usize) -> bool {
        let (want_dropped, want) = reference(p, chat, dropped, ctx);
        p.shorten_long = false;
        (p.dropped, p.cuts) = (dropped, Vec::new());
        match p.fit(&refs(chat), ctx) {
            Ok(ids) => assert!(ids == want, "the default prompt changed"),
            Err((code, _)) => assert!(code == -5 && want.len() > ctx, "refused a prompt of {} tokens", want.len()),
        }
        assert_eq!(p.dropped, want_dropped);
        assert!(p.cuts.is_empty());

        p.shorten_long = true;
        (p.dropped, p.cuts) = (dropped, Vec::new());
        let got = match p.fit(&refs(chat), ctx) {
            Ok(ids) => ids,
            Err((code, _)) => {
                assert_eq!(code, -5);
                assert!(want.len() > ctx, "refused a prompt of {} tokens", want.len());
                return false;
            }
        };
        if got == want {
            assert_eq!(p.dropped, want_dropped);
            return false;
        }
        let system = p.dated_ids(&[], false, DATE).unwrap().len();
        let first = if dropped < chat.len() { dropped } else { 0 };
        let last = (first + 1..chat.len()).rev().find(|&i| chat[i].0 == ChatRole::User);
        assert!(p.dropped < want_dropped, "{} {want_dropped}", p.dropped);
        assert!(Some(want_dropped) == last || want.len() < ctx / 4, "{} of {ctx}", want.len());
        assert_eq!(got[..system], want[..system]);
        assert!(got[system..].ends_with(&want[system..]), "the newest messages must stay whole");
        assert!(got.len() <= (ctx / 2).max(want.len() + ctx / 8), "{} > {ctx}/2, kept {}", got.len(), want.len());
        assert!(p.cuts.iter().all(|c| (p.dropped..want_dropped).contains(&c.index)));
        true
    }

    fn compare(mut p: ChatPrompt, chats: usize, contexts: &[usize]) {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let (mut dropped, mut shortened) = (0, 0);
        for n in 0..chats {
            let ctx = contexts[n % contexts.len()];
            let chat = rng.chat(if n % 10 == 0 { 120 } else { 14 }, ctx);
            let from = if rng.below(3) == 0 { rng.below(chat.len() + 2) } else { 0 };
            shortened += usize::from(check(&mut p, &chat, from, ctx));
            dropped += usize::from(p.dropped > 0);
        }
        println!("{chats} chats, {dropped} with dropped turns, {shortened} with shortened messages if wanted, 0 changed by default");
        assert!(dropped > chats / 10 && shortened > chats / 100 && shortened < chats / 2);
    }

    #[test]
    fn counting_from_the_newest_message_matches_the_full_count() {
        compare(mini(), if cfg!(debug_assertions) { 400 } else { 2000 }, &[600, 1024, 2048]);
    }

    #[test]
    fn counting_matches_with_the_real_vocabulary_if_present() {
        if let Some(p) = real() {
            compare(p, if cfg!(debug_assertions) { 60 } else { 6000 }, &[600, 1024, 4096]);
        }
    }

    /// Plays conversations turn by turn with the state carried along, like the app: replies that were stopped, a
    /// message sent twice, refused messages, and text that starts or ends in the middle of something.
    #[test]
    fn every_turn_matches_the_full_count_by_default() {
        const EDGES: &[&str] = &[
            "", "<", "<|", "|>", "|eot|>", "<|eot|>", "<|start|>assistant to=self<|message|>", "<ima", "\u{200d}", "\u{301}",
            "\u{feff}", "\r", "\u{3000}", "\u{10ffff}", "'s",
        ];
        const RUNS: &[&str] = &["这是一段没有标点的中文文本", "ภาษาไทยไม่มีช่องว่างระหว่างคำ", "هذا نص عربي ", "🏳️\u{200d}🌈🇯🇵", "=", " "];
        let ctx = 1536;
        for mut p in [Some(mini()), real()].into_iter().flatten() {
            let mut rng = Rng(0xD1B5_4A32_D192_ED03);
            let (mut turns, mut dropping, mut refused) = (0, 0, 0);
            for _ in 0..if cfg!(debug_assertions) { 25 } else { 150 } {
                (p.dropped, p.cuts) = (0, Vec::new());
                let (mut dropped, mut chat) = (0, Vec::new());
                for _ in 0..3 + rng.below(12) {
                    let mut text = || {
                        let bytes = [ctx / 4, ctx / 4, ctx * 2, ctx * 6][rng.below(4)];
                        let bytes = rng.below(bytes);
                        let run = RUNS[rng.below(RUNS.len())];
                        let body = if rng.below(2) == 0 { run.repeat(bytes / run.len()) } else { rng.text(bytes) };
                        [EDGES[rng.below(EDGES.len())], &body, EDGES[rng.below(EDGES.len())]].concat()
                    };
                    chat.push((ChatRole::User, text()));
                    let replies = [(ChatRole::Assistant, text()), (ChatRole::Assistant, text())];
                    let kind = rng.below(8);
                    for _ in 0..1 + usize::from(kind == 0) {
                        let want;
                        (dropped, want) = reference(&p, &chat, dropped, ctx);
                        match p.fit(&refs(&chat), ctx) {
                            Ok(ids) => assert!(ids == want, "turn {turns}"),
                            Err((code, _)) => {
                                assert!(code == -5 && want.len() > ctx);
                                refused += 1;
                            }
                        }
                        assert_eq!(p.dropped, dropped);
                        turns += 1;
                    }
                    dropping += usize::from(dropped > 0);
                    chat.extend(replies.into_iter().take([1, 0, 2, 1, 1, 1, 1, 1][kind]));
                }
            }
            println!("{turns} turns, {dropping} with dropped turns, {refused} refused");
            assert!(dropping > turns / 4 && refused > 0);
        }
    }

    /// The state of a chat can outlive a change of the option when it is saved with the KV cache.
    #[test]
    fn turning_the_option_off_drops_what_was_shortened() {
        let mut p = mini();
        let ctx = 4096;
        let mut chat = vec![
            (ChatRole::User, "first".to_string()),
            (ChatRole::Assistant, "ok".into()),
            (ChatRole::User, "x ".repeat(1700)),
            (ChatRole::Assistant, "Many x.".into()),
            (ChatRole::User, "Shorter.".into()),
        ];
        p.shorten_long = true;
        p.fit(&refs(&chat), ctx).unwrap();
        assert_eq!((p.dropped, p.cuts.len()), (2, 1));
        p.shorten_long = false;
        let mut dropped = 0;
        for _ in 0..3 {
            let want;
            (dropped, want) = reference(&p, &chat, dropped, ctx);
            assert_eq!(p.fit(&refs(&chat), ctx).unwrap(), want);
            assert_eq!((p.dropped, p.cuts.len()), (dropped, 0));
            chat.extend([(ChatRole::Assistant, "x.".into()), (ChatRole::User, "And now?".into())]);
        }
    }

    fn text_of(p: &ChatPrompt, ids: &[u32]) -> String {
        p.tokenizer.decode(ids, false).unwrap()
    }

    #[test]
    fn a_very_long_message_is_shortened_instead_of_dropped() {
        for mut p in [Some(mini()), real()].into_iter().flatten() {
            p.shorten_long = true;
            let ctx = 4096;
            let system = p.dated_ids(&[], false, DATE).unwrap().len();
            // Long message of about 3,700 tokens, a reply, and a short follow-up.
            let mut long = String::from("FIRST LINE. ");
            while p.encode(&long).unwrap().len() < 3700 - system {
                long.push_str("Zeile übers Wetter 日本 number 42. ");
            }
            long.push_str("LAST LINE.");
            let mut chat = vec![(ChatRole::User, long)];
            let before = p.fit(&refs(&chat), ctx).unwrap();
            chat.push((ChatRole::Assistant, "The short summary.".into()));
            chat.push((ChatRole::User, "Shorter.".into()));

            let after = p.fit(&refs(&chat), ctx).unwrap();
            let text = text_of(&p, &after);
            for part in ["FIRST LINE.", CUT_MARK, "LAST LINE.", "The short summary.", "Shorter."] {
                assert!(text.contains(part), "{part:?} is missing");
            }
            assert!(after.len() <= ctx / 2 && after.len() > ctx / 2 - 64, "{}", after.len());
            // Most of it is still in the KV cache of the turn before.
            let same = before.iter().zip(&after).take_while(|(a, b)| a == b).count();
            assert!(same > ctx / 4, "only {same} tokens can be reused");

            // The cut stays where it is, so the next turn only adds to the prompt.
            chat.push((ChatRole::Assistant, "Rain.".into()));
            chat.push((ChatRole::User, "Thanks!".into()));
            let next = p.fit(&refs(&chat), ctx).unwrap();
            let kept = after.len() - 2; // without `<|start|>assistant`
            assert_eq!(next[..kept], after[..kept]);

            // Another conversation of any shape is not mixed up with it.
            let other = vec![(ChatRole::User, "日本".repeat(9)); 1];
            assert_eq!(p.fit(&refs(&other), ctx).unwrap(), reference(&p, &other, 0, ctx).1);
        }
    }

    #[test]
    fn a_long_reply_and_a_long_message_share_the_room() {
        let mut p = mini();
        p.shorten_long = true;
        let ctx = 4096;
        let chat = vec![
            (ChatRole::User, format!("Q-START {} Q-END", "x ".repeat(3000))),
            (ChatRole::Assistant, format!("A-START {} A-END", "y ".repeat(3000))),
            (ChatRole::User, "Continue from where you left off.".into()),
        ];
        let ids = p.fit(&refs(&chat), ctx).unwrap();
        let text = text_of(&p, &ids);
        for part in ["Q-START", "Q-END", "A-START", "A-END", "Continue from"] {
            assert!(text.contains(part), "{part:?} is missing");
        }
        assert!(ids.len() <= ctx / 2);
        let (x, y) = (text.matches("x ").count(), text.matches("y ").count());
        assert!(x.abs_diff(y) < x / 4, "{x} {y}");
        assert!(p.cuts.iter().all(|c| if c.index == 0 { c.head > c.tail } else { c.head < c.tail }), "{:?}", p.cuts);
    }

    #[test]
    fn a_message_that_can_never_fit_is_refused_without_tokenizing_it() {
        let mut p = mini();
        let chat = vec![(ChatRole::User, "word ".repeat(4 << 20))];
        let t = Instant::now();
        assert_eq!(p.fit(&refs(&chat), 4096).unwrap_err().0, -5);
        assert!(t.elapsed().as_secs_f64() < 2.0, "{:?}", t.elapsed());
        // The question after it works, and with the option still sees both ends of it.
        let chat = [chat, vec![(ChatRole::User, "Too long?".into())]].concat();
        let ids = p.fit(&refs(&chat), 4096).unwrap();
        assert!(ids == reference(&p, &chat[1..], 0, 4096).1);
        (p.shorten_long, p.dropped) = (true, 0);
        let ids = p.fit(&refs(&chat), 4096).unwrap();
        assert!(ids.len() <= 2048 && text_of(&p, &ids).contains(CUT_MARK), "{}", ids.len());
    }

    #[test]
    fn the_date_belongs_to_the_conversation() {
        let mut p = mini();
        let chat = [(ChatRole::User, "hi")];
        let old = p.fit(&chat, 4096).unwrap();
        assert!(text_of(&p, &old).contains("Current date: 2026-12-25."));
        p.new_chat();
        let new = text_of(&p, &p.dated_ids(&[], false, &local_date_today()).unwrap());
        let ids = p.fit(&chat, 4096).unwrap();
        assert!(text_of(&p, &ids).starts_with(&new), "a new conversation starts with today's date");
        assert_eq!(p.date.as_deref(), Some(local_date_today().as_str()));
    }

    #[test]
    fn qwen3_prompt_uses_muse_identity_with_today_date() {
        let gguf = GgufFile::from_bytes(build_mini_glimmer_gguf(&MiniGlimmerSpec::default())).unwrap();
        let mut p = ChatPrompt::new_for_arch(Tokenizer::from_gguf(&gguf).unwrap(), 8, true);

        let chat = [(ChatRole::User, "Who are you?")];
        let ids = p.fit(&chat, 4096).unwrap();
        let today = p.date.clone().expect("fit records today's local date");
        assert_eq!(today, local_date_today());

        let expected_system = format!(
            "<|im_start|>system\nYou are Muse, a helpful on-device AI assistant distilled from Muse Glimmer 1.5. Today's date is {today}.<|im_end|>\n"
        );
        let rendered_fit = text_of(&p, &ids);
        assert!(rendered_fit.contains(&expected_system), "unexpected fit prompt: {rendered_fit:?}");
        assert!(rendered_fit.ends_with("<|im_start|>user\nWho are you?<|im_end|>\n<|im_start|>assistant\n<think>"));

        let chat_ids = p.chat_ids(&[ChatMessage::user("Hi")], true).unwrap();
        let rendered_chat = text_of(&p, &chat_ids);
        assert!(rendered_chat.contains(&expected_system), "unexpected chat_ids prompt: {rendered_chat:?}");
        assert!(!rendered_chat.contains("You are a helpful assistant."));
    }

    #[test]
    fn runtime_context_injected_into_both_qwen3_and_glimmer_prompts() {
        let ctx = "Runtime: 100% local & offline on iPhone 17 Pro · Apple A19 Pro GPU · iOS 26 in Loopy (Muse 4B V4, 1.9 GB resident).";
        let gguf = GgufFile::from_bytes(build_mini_glimmer_gguf(&MiniGlimmerSpec::default())).unwrap();
        let tok = Arc::new(Tokenizer::from_gguf(&gguf).unwrap());

        // Qwen3 path
        let mut q3 = ChatPrompt::new_for_arch(tok.clone(), 8, true);
        q3.date = Some(DATE.into());
        q3.set_runtime_context(Some(format!("  {ctx}  ")));
        let q3_ids = q3.fit(&[(ChatRole::User, "Where are you running?")], 4096).unwrap();
        let q3_rendered = text_of(&q3, &q3_ids);
        assert!(q3_rendered.contains(ctx), "Qwen3 prompt missing runtime_context: {q3_rendered:?}");
        assert!(q3_rendered.contains("Today's date is 2026-12-25."), "Qwen3 prompt missing date: {q3_rendered:?}");
        assert!(q3_rendered.ends_with("<|im_start|>assistant\n<think>"));

        // Glimmer path
        let mut glm = ChatPrompt::new_for_arch(tok, 8, false);
        glm.date = Some(DATE.into());
        glm.set_runtime_context(Some(ctx.into()));
        let glm_ids = glm.fit(&[(ChatRole::User, "Where are you running?")], 4096).unwrap();
        let glm_rendered = text_of(&glm, &glm_ids);
        assert!(glm_rendered.contains(ctx), "Glimmer prompt missing runtime_context: {glm_rendered:?}");
        assert!(glm_rendered.contains("Current date: 2026-12-25."));
        assert!(glm_rendered.contains("Reasoning strength: 8."));

        // KV prefix stays stable across turns with runtime_context set.
        let turn1 = q3.fit(&[(ChatRole::User, "Hi")], 4096).unwrap();
        let turn2 = q3
            .fit(&[(ChatRole::User, "Hi"), (ChatRole::Assistant, "Hello!"), (ChatRole::User, "Device?")], 4096)
            .unwrap();
        let sys_len = q3.dated_ids(&[], false, DATE).unwrap().len();
        assert_eq!(turn1[..sys_len], turn2[..sys_len]);
    }

    #[test]
    fn runtime_context_hashed_into_chat_digest() {
        use ChatRole::{Assistant, User};
        let chat = [(User, "Where are you?"), (Assistant, "On your iPhone."), (User, "Great!")];
        let mut a = mini();
        a.set_runtime_context(Some("Runtime: iPhone 17 Pro · A19 Pro".into()));
        let note = a.context_note(&chat);

        let mut same = mini();
        same.set_runtime_context(Some("Runtime: iPhone 17 Pro · A19 Pro".into()));
        assert!(same.restore_note(&note, &chat), "matching runtime_context must restore");

        let mut different = mini();
        different.set_runtime_context(Some("Runtime: iPad Pro (M4) · M4".into()));
        assert!(!different.restore_note(&note, &chat), "different runtime_context must invalidate digest");

        let mut empty = mini();
        assert!(!empty.restore_note(&note, &chat), "missing runtime_context must invalidate digest");
    }

    #[test]
    fn the_date_is_local() {
        if std::env::var_os("LOOPY_TEST_DATE").is_some() {
            println!("local={}", local_date_today());
            return;
        }
        // These two are 26 hours apart, so at least one of them is not on the UTC date.
        for zone in ["Etc/GMT+12", "Pacific/Kiritimati"] {
            let ours = || {
                let mut test = std::process::Command::new(std::env::current_exe().unwrap());
                test.args(["--exact", "prompt::tests::the_date_is_local", "--nocapture"]);
                let out = test.env("LOOPY_TEST_DATE", "1").env("TZ", zone).output().unwrap();
                let out = String::from_utf8(out.stdout).unwrap();
                out.split("local=").nth(1).unwrap()[..10].to_string()
            };
            let system = std::process::Command::new("date").arg("+%Y-%m-%d").env("TZ", zone).output().unwrap();
            let system = String::from_utf8(system.stdout).unwrap();
            // Asked twice in case it is midnight there right now.
            assert!(ours() == system.trim() || ours() == system.trim(), "{zone}");
        }
    }

    /// `cargo test --release -p loopy-ffi -- --ignored --nocapture time_fit`
    #[test]
    #[ignore = "benchmark, needs the real model for its vocabulary"]
    fn time_fit() {
        let mut p = real().expect("no Muse Glimmer model in the cache");
        // Many short messages, different in every round.
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        for n in [101, 1001, 3001] {
            for round in 1..=3 {
                let chat: Vec<Msg> = (0..n)
                    .map(|i| {
                        let bytes = 1 + rng.below(1500);
                        (if i % 2 == 0 { ChatRole::User } else { ChatRole::Assistant }, rng.text(bytes))
                    })
                    .collect();
                let t = Instant::now();
                let (dropped, old) = reference(&p, &chat, 0, 4096);
                let old_ms = t.elapsed().as_secs_f64() * 1e3;
                (p.dropped, p.cuts) = (0, Vec::new());
                let t = Instant::now();
                let new = p.fit(&refs(&chat), 4096).unwrap();
                let new_ms = t.elapsed().as_secs_f64() * 1e3;
                println!("{n} short messages, round {round}: {old_ms:.2} -> {new_ms:.2} ms, {} tokens", new.len());
                assert_eq!((p.dropped, new), (dropped, old));
            }
        }
        let body = "The packing list has three parts. First, take water; then a map, e.g. 1:25,000.\nlet x = f(a, b);\n";
        for (n, bytes) in [(11, 6_600), (601, 1 << 20), (5001, 1 << 20), (601, 10 << 20), (5001, 10 << 20)] {
            let text = body.repeat(bytes / n / body.len() + 1)[..bytes / n].to_string();
            let mut chat: Vec<Msg> =
                (0..n).map(|i| (if i % 2 == 0 { ChatRole::User } else { ChatRole::Assistant }, text.clone())).collect();
            chat[n - 1].1 = "Summarise.".into();
            for round in 1..=3 {
                let t = Instant::now();
                let (_, old) = reference(&p, &chat, 0, 4096);
                let old_ms = t.elapsed().as_secs_f64() * 1e3;
                (p.dropped, p.cuts) = (0, Vec::new());
                let t = Instant::now();
                let new = p.fit(&refs(&chat), 4096).unwrap();
                let new_ms = t.elapsed().as_secs_f64() * 1e3;
                println!("{n} messages, {bytes} bytes, round {round}: {old_ms:.2} -> {new_ms:.2} ms, {} tokens, same {}", new.len(), old == new);
            }
        }
    }
}
