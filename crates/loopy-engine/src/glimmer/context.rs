//! Keeps the slot 0 context (tokens and KV) in a file, so that a chat need not be read again after the
//! app was closed. Reading the KV back gives the same bits as before; anything that does not fit this
//! model, these options and this file format is refused before the engine is touched.
use std::fs::File;
use std::io::{ErrorKind, Read, Write};
use std::ops::Range;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use loopy_gguf::LoopyPack;

use super::*;

const MAGIC: &[u8; 8] = b"LOOPYCTX";
/// Current saved-context format version (`2`: supports FP16, INT8, and Asym INT4 KV + FP16 sinks).
const FORMAT: u32 = 2;
/// Legacy saved-context format version (`1`: FP16 and INT8 KV) accepted backward-safely on open.
const LEGACY_FORMAT_V1: u32 = 1;
/// Positions kept below the window, as in a ring of the normal size, so that the next prompt may differ
/// in its last few tokens.
const SLACK: usize = GLM_MAX_TREE;
/// Free space that saving must leave on the disk.
const FREE_DISK_RESERVE: u64 = 500 << 20;
/// Largest piece written or read between two calls of `keep_going`.
const PIECE: usize = 1 << 20;
const MAX_HEAD: usize = 1 << 20;

/// A file from `save_context` whose start was read and fits the engine.
pub struct SavedContext {
    file: File,
    path: PathBuf,
    stamp: FileStamp,
    app_version: String,
    identity: Vec<u8>,
    drafter_identity: Vec<u8>,
    tokens: Vec<u32>,
    note: Vec<u8>,
    swa_start: usize,
    window: usize,
}

impl SavedContext {
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Tokens of `prompt` that `reuse_prefix` would keep after `restore_context`.
    pub fn reusable(&self, prompt: &[u32]) -> usize {
        let common = self.tokens.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        let common = common.min(prompt.len().saturating_sub(1));
        if common.saturating_sub(self.window) < self.swa_start { 0 } else { common }
    }

    /// What the caller passed to `save_context`.
    pub fn note(&self) -> &[u8] {
        &self.note
    }
}

/// One KV buffer: bytes per position, positions it holds and the part of them that is saved.
struct Section<'a> {
    buf: &'a MetalBuffer,
    row: usize,
    cap: usize,
    keep: Range<usize>,
}

impl Section<'_> {
    fn bytes(&self) -> usize {
        self.keep.len() * self.row
    }

    /// Byte ranges in position order. The file layout is independent of where each ring wraps.
    fn pieces(&self) -> impl Iterator<Item = Range<usize>> {
        let row = self.row;
        let rows = (PIECE / row).max(1);
        ring_runs(self.cap, usize::MAX, self.keep.clone()).into_iter().flat_map(move |(at, _, n)| {
            (at..at + n).step_by(rows).map(move |first| first * row..(first + rows).min(at + n) * row)
        })
    }
}

/// The buffers of one layer: K, V and optional scales (`f16` for INT8, per-32-dim `half`/`half2` for Hybrid K-Q8/V-Q4).
fn layer_sections(
    bufs: [Option<&Arc<MetalBuffer>>; 4],
    kv_dim: usize,
    heads: usize,
    cap: usize,
    keep: Range<usize>,
    is_q4: bool,
) -> impl Iterator<Item = Section<'_>> {
    let rows = if is_q4 {
        let n_groups = kv_dim / GLM_KV_Q4_GROUP;
        [kv_dim, kv_dim / 2, n_groups * 2, n_groups * 4]
    } else if bufs[2].is_some() {
        [kv_dim, kv_dim, 2 * heads, 2 * heads]
    } else {
        [2 * kv_dim, 2 * kv_dim, 0, 0]
    };
    bufs.into_iter().zip(rows).filter_map(move |(buf, row)| Some(Section { buf: buf?, row, cap, keep: keep.clone() }))
}

/// Finds damaged files. It is no protection against somebody who changes the file on purpose.
struct Checksum {
    lanes: [u64; 4],
    len: u64,
    /// The last `len % 32` bytes, which wait for a full block.
    rest: [u8; 32],
}

impl Checksum {
    fn new(seed: u64) -> Self {
        let lanes = [1, 2, 3, 4].map(|i| (seed + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(i * 13));
        Self { lanes, len: 0, rest: [0; 32] }
    }

    fn block(&mut self, block: &[u8; 32]) {
        for (lane, word) in self.lanes.iter_mut().zip(block.as_chunks::<8>().0) {
            *lane = (*lane ^ u64::from_le_bytes(*word)).wrapping_mul(0xBF58_476D_1CE4_E5B9).rotate_left(29);
        }
    }

    /// Where the data is cut does not matter: rings of another size wrap at another place.
    fn add(&mut self, mut bytes: &[u8]) {
        let held = self.len as usize % 32;
        self.len += bytes.len() as u64;
        if held > 0 {
            let (first, more) = bytes.split_at(bytes.len().min(32 - held));
            self.rest[held..held + first.len()].copy_from_slice(first);
            if held + first.len() < 32 {
                return;
            }
            self.block(&{ self.rest });
            bytes = more;
        }
        let (blocks, rest) = bytes.as_chunks::<32>();
        for block in blocks {
            self.block(block);
        }
        self.rest[..rest.len()].copy_from_slice(rest);
    }

    fn finish(mut self) -> u64 {
        let held = self.len as usize % 32;
        self.rest[held..].fill(0);
        self.block(&{ self.rest });
        self.lanes.iter().fold(self.len, |h, &l| (h ^ l ^ (l >> 31)).wrapping_mul(0x94D0_49BB_1331_11EB).rotate_left(27))
    }
}

fn io_err(what: &str, e: std::io::Error) -> EngineError {
    EngineError::InvalidArgument(format!("{what}: {e}"))
}

fn refuse<T>(why: &str) -> Result<T> {
    Err(EngineError::InvalidArgument(format!("saved context not used: {why}")))
}

/// Keeps this large file out of the page cache, where it would push out the weights.
fn no_cache(file: &File) {
    // Safety: only sets a flag on an open descriptor. It is a hint, so a failure does not matter.
    unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) };
}

fn free_disk_bytes(dir: &Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let path = std::ffi::CString::new(dir.as_os_str().as_bytes()).ok()?;
    // Safety: `path` is NUL-terminated and `st` is written before it is read.
    unsafe {
        let mut st: libc::statvfs = std::mem::zeroed();
        (libc::statvfs(path.as_ptr(), &mut st) == 0).then(|| st.f_bavail as u64 * st.f_frsize)
    }
}

fn directory(path: &Path) -> &Path {
    path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."))
}

fn cache_directory(path: &Path) -> bool {
    directory(path).symlink_metadata().is_ok_and(|m| m.is_dir())
}

/// The app serializes changes in a private directory. Check that a file hasn't been moved,
/// deleted or replaced while the caller was deciding to restore it or writing a new one.
#[derive(PartialEq)]
struct FileStamp {
    device: u64,
    inode: u64,
    len: u64,
    modified: (i64, i64),
}

impl FileStamp {
    fn from_metadata(m: std::fs::Metadata) -> Result<Self> {
        if !m.is_file() || m.nlink() != 1 {
            return refuse("expected a regular file with one link");
        }
        Ok(Self { device: m.dev(), inode: m.ino(), len: m.len(), modified: (m.mtime(), m.mtime_nsec()) })
    }

    fn at(path: &Path) -> Result<Option<Self>> {
        if !cache_directory(path) {
            return refuse("invalid context directory");
        }
        match path.symlink_metadata() {
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
            m => Self::from_metadata(m.map_err(|e| io_err("could not check context file", e))?).map(Some),
        }
    }

    fn check(&self, path: &Path, file: &File) -> Result<()> {
        let m = file.metadata().map_err(|e| io_err("could not check open file", e))?;
        if Self::from_metadata(m)? != *self || Self::at(path)?.as_ref() != Some(self) {
            return refuse("context file changed");
        }
        Ok(())
    }
}

/// Append to the whole name, even if the live file is itself named `*.part`.
fn part_path(path: &Path) -> PathBuf {
    let mut part = path.as_os_str().to_owned();
    part.push(".part");
    part.into()
}

/// Deletes what is left if saving to `path` was cut off.
pub fn remove_unfinished_context(path: &Path) {
    if cache_directory(path) {
        let _ = std::fs::remove_file(part_path(path));
    }
}

/// Deletes a saved context, finished or not.
pub fn remove_saved_context(path: &Path) {
    if cache_directory(path) {
        let _ = std::fs::remove_file(path);
        remove_unfinished_context(path);
    }
}

fn put(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend((bytes.len() as u32).to_le_bytes());
    out.extend(bytes);
}

fn take<'a>(at: &mut &'a [u8]) -> Option<&'a [u8]> {
    let (len, rest) = at.split_first_chunk::<4>()?;
    let (bytes, rest) = rest.split_at_checked(u32::from_le_bytes(*len) as usize)?;
    *at = rest;
    Some(bytes)
}

impl MetalGlimmerEngine {
    /// Everything that gives the saved target KV its meaning.
    fn context_identity(&self, app_version: &str) -> Vec<u8> {
        let cfg = self.weights.config();
        let mut id = Vec::new();
        put(&mut id, app_version.as_bytes());
        put(&mut id, env!("CARGO_PKG_VERSION").as_bytes());
        put(&mut id, &self.weights.fingerprint());
        for n in [self.opts.ctx_len, cfg.n_layers, cfg.kv_dim(), cfg.n_kv_heads, cfg.sliding_window] {
            id.extend((n as u64).to_le_bytes());
        }
        id.extend(
            self.scratch
                .kv_q8_layer
                .iter()
                .zip(&self.scratch.kv_q4_layer)
                .zip(&cfg.layer_is_swa)
                .map(|((&q8, &q4), &swa)| {
                    if q4 {
                        // Tag 8 = Hybrid K-Q8 / V-Q4 per-32-dim layout (distinct from legacy tag 4).
                        8u8 + 2 * swa as u8
                    } else {
                        q8 as u8 + 2 * swa as u8
                    }
                }),
        );
        if let Some(lsc) = &self.loop_scratch {
            put(&mut id, b"loop_v5_per_pass_kv");
            for n in [lsc.core_start, lsc.core_end, lsc.extra_passes()] {
                id.extend((n as u64).to_le_bytes());
            }
        }
        id
    }

    fn drafter_identity(&self) -> Vec<u8> {
        let mut id = Vec::new();
        if let Some(d) = &self.drafter {
            let cfg = d.weights.config();
            put(&mut id, &LoopyPack::effective_fingerprint(d.weights.gguf()));
            for n in [cfg.n_layers, cfg.kv_dim(), cfg.n_kv_heads, cfg.sliding_window, d.ctx_kv_q8 as usize] {
                id.extend((n as u64).to_le_bytes());
            }
        }
        id
    }

    /// The saved KV of `n` positions, target first. Sliding-window layers start at `swa_start`.
    fn context_sections(&self, n: usize, swa_start: usize, drafter: bool) -> Vec<Section<'_>> {
        let (cfg, sc) = (self.weights.config(), &self.scratch);
        let mut out = Vec::new();
        for il in 0..cfg.n_layers {
            let start = if cfg.layer_is_swa[il] { swa_start } else { 0 };
            let bufs = [Some(&sc.kv_k[il]), Some(&sc.kv_v[il]), sc.kv_ks[il].as_ref(), sc.kv_vs[il].as_ref()];
            out.extend(layer_sections(bufs, cfg.kv_dim(), cfg.n_kv_heads, sc.kv_cap_layer[il], start..n, sc.kv_q4_layer[il]));
            if sc.kv_q4_layer[il] {
                let sink_keep = 0..n.min(GLM_KV_Q4_SINKS as usize);
                if let (Some(sk), Some(sv)) = (sc.kv_sink_k[il].as_ref(), sc.kv_sink_v[il].as_ref()) {
                    out.push(Section { buf: sk, row: 2 * cfg.kv_dim(), cap: GLM_KV_Q4_SINKS as usize, keep: sink_keep.clone() });
                    out.push(Section { buf: sv, row: 2 * cfg.kv_dim(), cap: GLM_KV_Q4_SINKS as usize, keep: sink_keep });
                }
            }
        }
        if let Some(lsc) = &self.loop_scratch {
            for pass_kv in &lsc.per_pass_kv {
                for il in lsc.core_start..lsc.core_end {
                    let c = il - lsc.core_start;
                    let start = if cfg.layer_is_swa[il] { swa_start } else { 0 };
                    let bufs = [
                        Some(&pass_kv.kv_k[c]),
                        Some(&pass_kv.kv_v[c]),
                        pass_kv.kv_ks[c].as_ref(),
                        pass_kv.kv_vs[c].as_ref(),
                    ];
                    out.extend(layer_sections(
                        bufs,
                        cfg.kv_dim(),
                        cfg.n_kv_heads,
                        sc.kv_cap_layer[il],
                        start..n,
                        sc.kv_q4_layer[il],
                    ));
                    if sc.kv_q4_layer[il] {
                        let sink_keep = 0..n.min(GLM_KV_Q4_SINKS as usize);
                        if let (Some(sk), Some(sv)) = (pass_kv.kv_sink_k[c].as_ref(), pass_kv.kv_sink_v[c].as_ref()) {
                            out.push(Section { buf: sk, row: 2 * cfg.kv_dim(), cap: GLM_KV_Q4_SINKS as usize, keep: sink_keep.clone() });
                            out.push(Section { buf: sv, row: 2 * cfg.kv_dim(), cap: GLM_KV_Q4_SINKS as usize, keep: sink_keep });
                        }
                    }
                }
            }
        }
        if let Some(d) = self.drafter.as_ref().filter(|_| drafter) {
            let cfg = d.weights.config();
            for il in 0..cfg.n_layers {
                let bufs = [Some(&d.ctx_k[il]), Some(&d.ctx_v[il]), d.ctx_ks[il].as_ref(), d.ctx_vs[il].as_ref()];
                out.extend(layer_sections(bufs, cfg.kv_dim(), cfg.n_kv_heads, d.ctx_cap_layer[il], swa_start..n, false));
            }
        }
        out
    }

    /// Sliding window that the target and the drafter share, or the context length without one.
    fn context_window(&self) -> Option<usize> {
        let all = |w: usize| if w == 0 { self.opts.ctx_len } else { w };
        let window = all(self.weights.config().sliding_window);
        let same = self.drafter.as_ref().is_none_or(|d| all(d.weights.config().sliding_window) == window);
        (same && self.opts.shared_kv && self.max_batch == 1).then_some(window)
    }

    /// Target rings always have room for SLACK. A drafter with a smaller pass can have less,
    /// especially after a memory warning when longer rings are disabled.
    fn saved_rows(&self, window: usize) -> usize {
        let cap = self.drafter.as_ref().and_then(|d| d.ctx_max_cap_layer.iter().min());
        cap.map_or(window + SLACK, |&cap| cap.min(window + SLACK))
    }

    /// Writes the first `keep` positions of the context to `path`, with `note` for the caller. The old
    /// file is only replaced by a complete one. Returns the size, or `None` if there is nothing to save,
    /// the sliding-window layers no longer hold what the next turn needs, or the disk is nearly full.
    ///
    /// Needs no GPU, so it also works in the background. `keep_going(done, total)` runs before every
    /// piece of at most 1 MiB and before publication. Returning `false` ends with `EngineError::Cancelled`.
    pub fn save_context(
        &self,
        path: &Path,
        keep: usize,
        app_version: &str,
        note: &[u8],
        mut keep_going: impl FnMut(u64, u64) -> bool,
    ) -> Result<Option<u64>> {
        let Some(window) = self.context_window() else { return Ok(None) };
        let ends = [Some(self.slot_seq_len[0]), Some(self.history.len()), self.drafter.as_ref().map(|d| d.n_ctx)];
        let n = ends.into_iter().flatten().fold(keep, usize::min);
        let low = self.kv_low.max(self.drafter.as_ref().map_or(0, |d| d.ctx_low));
        if n == 0 || low > n.saturating_sub(window) {
            return Ok(None);
        }
        let swa_start = low.max(n.saturating_sub(self.saved_rows(window)));
        let sections = self.context_sections(n, swa_start, true);

        let mut head = Vec::new();
        put(&mut head, &self.context_identity(app_version));
        put(&mut head, &self.drafter_identity());
        put(&mut head, note);
        head.extend((swa_start as u32).to_le_bytes());
        head.extend(self.history[..n].iter().flat_map(|t| t.to_le_bytes()));
        let mut start = Vec::with_capacity(head.len() + 32);
        start.extend(MAGIC);
        start.extend(FORMAT.to_le_bytes());
        put(&mut start, &head);
        let mut sum = Checksum::new(0);
        sum.add(&start);
        start.extend(sum.finish().to_le_bytes());

        let total = (start.len() + sections.iter().map(|s| s.bytes() + 8).sum::<usize>()) as u64;
        if head.len() > MAX_HEAD || free_disk_bytes(directory(path)).is_none_or(|free| free < total + FREE_DISK_RESERVE) {
            return Ok(None);
        }

        let previous = FileStamp::at(path)?;
        let part = part_path(path);
        let io = |e| io_err("could not save the context", e);
        // Never follow a symlink or truncate an existing hard link to the live file.
        let mut file = File::options().write(true).create_new(true).mode(0o600).open(&part).map_err(io)?;
        let mut write = |keep_going: &mut dyn FnMut(u64, u64) -> bool| -> Result<()> {
            no_cache(&file);
            if !keep_going(0, total) {
                return Err(EngineError::Cancelled);
            }
            let mut done = start.len() as u64;
            file.write_all(&start).map_err(io)?;
            for (i, s) in sections.iter().enumerate() {
                let mut sum = Checksum::new(i as u64 + 1);
                for range in s.pieces() {
                    if !keep_going(done, total) {
                        return Err(EngineError::Cancelled);
                    }
                    // Safety: context_window requires shared KV and all GPU writes have completed.
                    // Another save from the callback may read this buffer too.
                    let bytes = &unsafe { s.buf.as_slice::<u8>() }[range];
                    sum.add(bytes);
                    file.write_all(bytes).map_err(io)?;
                    done += bytes.len() as u64;
                }
                file.write_all(&sum.finish().to_le_bytes()).map_err(io)?;
                done += 8;
            }
            if !keep_going(done, total) {
                return Err(EngineError::Cancelled);
            }
            let written = FileStamp::from_metadata(file.metadata().map_err(io)?)?;
            if written.len != total || FileStamp::at(&part)? != Some(written) || FileStamp::at(path)? != previous {
                return refuse("context file changed during save");
            }
            // Without a flush to the disk: the checksums find a file that a power cut left incomplete.
            std::fs::rename(&part, path).map_err(io)
        };
        let res = write(&mut keep_going);
        if res.is_err() && cache_directory(path) {
            if let (Ok(ours), Ok(current)) = (file.metadata(), part.symlink_metadata()) {
                if (ours.dev(), ours.ino()) == (current.dev(), current.ino()) {
                    let _ = std::fs::remove_file(&part);
                }
            }
        }
        res.map(|()| Some(total))
    }

    /// Reads the start of a file from `save_context`. `Ok(None)` if there is none, an error if it does not
    /// fit this engine or is damaged. The engine is not changed.
    pub fn open_context(&self, path: &Path, app_version: &str) -> Result<Option<SavedContext>> {
        let Some(window) = self.context_window() else { return Ok(None) };
        let Some(stamp) = FileStamp::at(path)? else { return Ok(None) };
        let mut file = File::options()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(path)
            .map_err(|e| io_err("could not open the saved context", e))?;
        stamp.check(path, &file)?;
        no_cache(&file);
        let mut start = vec![0u8; 16];
        if file.read_exact(&mut start).is_err() || &start[..8] != MAGIC {
            return refuse("not a context file");
        }
        let fmt = u32::from_le_bytes(start[8..12].try_into().unwrap());
        if fmt != FORMAT && fmt != LEGACY_FORMAT_V1 {
            return refuse("other file format");
        }
        if fmt == LEGACY_FORMAT_V1 && self.scratch.kv_q4 {
            return refuse("other file format");
        }
        let head_len = u32::from_le_bytes(start[12..16].try_into().unwrap()) as usize;
        if head_len > MAX_HEAD {
            return refuse("damaged");
        }
        start.resize(16 + head_len, 0);
        let mut sum = [0u8; 8];
        if file.read_exact(&mut start[16..]).and_then(|()| file.read_exact(&mut sum)).is_err() {
            return refuse("too short");
        }
        let mut want = Checksum::new(0);
        want.add(&start);
        if want.finish().to_le_bytes() != sum {
            return refuse("damaged");
        }
        let mut at = &start[16..];
        let (Some(identity), Some(drafter), Some(note)) = (take(&mut at), take(&mut at), take(&mut at)) else {
            return refuse("damaged");
        };
        if identity != self.context_identity(app_version) {
            return refuse("other model, settings or app version");
        }
        // A context that was read without the drafter has nothing for it to draft from.
        let drafter_identity = self.drafter_identity();
        if self.drafter.is_some() && drafter != drafter_identity {
            return refuse("other drafter");
        }
        let (words, []) = at.as_chunks::<4>() else { return refuse("damaged") };
        let words: Vec<u32> = words.iter().map(|b| u32::from_le_bytes(*b)).collect();
        let Some((&swa_start, tokens)) = words.split_first() else { return refuse("damaged") };
        let (swa_start, n) = (swa_start as usize, tokens.len());
        if n == 0 || n > self.opts.ctx_len || swa_start > n.saturating_sub(window) || n - swa_start > window + SLACK {
            return refuse("damaged");
        }
        if n - swa_start > self.saved_rows(window) {
            return refuse("drafter ring too short");
        }
        let has_drafter = !drafter.is_empty();
        let kv: usize = self.context_sections(n, swa_start, self.drafter.is_some()).iter().map(|s| s.bytes() + 8).sum();
        let (size, want) = (stamp.len, (start.len() + 8 + kv) as u64);
        // The part of a drafter that is not loaded now stays unread.
        if size < want || (size > want && (self.drafter.is_some() || !has_drafter)) {
            return refuse("wrong size");
        }
        Ok(Some(SavedContext {
            file,
            path: path.to_owned(),
            stamp,
            app_version: app_version.to_owned(),
            identity: identity.to_vec(),
            drafter_identity,
            tokens: tokens.to_vec(),
            note: note.to_vec(),
            swa_start,
            window,
        }))
    }

    /// An incompatible engine keeps its context. Once reading starts, an error leaves it empty.
    pub fn restore_context(&mut self, saved: SavedContext) -> Result<()> {
        self.restore_context_while(saved, || true)
    }

    /// Polls before resetting, between pieces of KV and before making the result visible.
    pub fn restore_context_while(&mut self, saved: SavedContext, mut keep_going: impl FnMut() -> bool) -> Result<()> {
        let n = saved.tokens.len();
        // SavedContext can come from a different engine. In particular, a private Metal buffer
        // cannot be accessed through the CPU pointer used by Section::each.
        if self.context_window() != Some(saved.window)
            || self.context_identity(&saved.app_version) != saved.identity
            || self.drafter_identity() != saved.drafter_identity
            || n - saved.swa_start > self.saved_rows(saved.window)
        {
            return refuse("incompatible receiving engine");
        }
        if !keep_going() {
            return Err(EngineError::Cancelled);
        }
        saved.stamp.check(&saved.path, &saved.file)?;
        self.reset_all_slots();
        self.ensure_kv_capacity(n)?;
        let mut file = &saved.file;
        for (i, s) in self.context_sections(n, saved.swa_start, true).iter().enumerate() {
            let io = |e| io_err("could not read the saved context", e);
            let mut sum = Checksum::new(i as u64 + 1);
            for range in s.pieces() {
                if !keep_going() {
                    return Err(EngineError::Cancelled);
                }
                assert!(range.end <= s.buf.len());
                // Safety: only restore holds the engine mutably. These shared KV buffers
                // have no GPU work in flight and no other reader during the restore.
                let bytes = unsafe { std::slice::from_raw_parts_mut(s.buf.contents_ptr().add(range.start), range.len()) };
                file.read_exact(bytes).map_err(io)?;
                sum.add(bytes);
            }
            let mut want = [0u8; 8];
            file.read_exact(&mut want).map_err(io)?;
            if sum.finish().to_le_bytes() != want {
                return refuse("damaged");
            }
        }
        if !keep_going() {
            return Err(EngineError::Cancelled);
        }
        saved.stamp.check(&saved.path, &saved.file)?;
        self.slot_seq_len[0] = n;
        self.history = saved.tokens;
        self.kv_low = saved.swa_start;
        if let Some(d) = self.drafter.as_mut() {
            d.n_ctx = n;
            d.ctx_low = saved.swa_start;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checksum_does_not_depend_on_the_cuts() {
        let data: Vec<u8> = (0..500u32).map(|i| (i * 7 + i / 9) as u8).collect();
        let sum = |cuts: &[usize], data: &[u8]| {
            let (mut sum, mut at) = (Checksum::new(3), 0);
            for &c in cuts.iter().chain([&data.len()]) {
                sum.add(&data[at..c]);
                at = c;
            }
            sum.finish()
        };
        let want = sum(&[], &data);
        for cuts in [&[4][..], &[32, 64], &[1, 2, 3, 40, 41, 100, 100, 497], &[31, 33, 480]] {
            assert_eq!(sum(cuts, &data), want, "{cuts:?}");
        }
        for i in 0..data.len() {
            let mut bad = data.clone();
            bad[i] ^= 1;
            assert_ne!(sum(&[], &bad), want);
        }
        assert_ne!(sum(&[], &data[..499]), want);
        assert_ne!(sum(&[], &[&data[..], &[0]].concat()), want);
    }
}
