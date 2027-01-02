//! Measurements for the iPhone test report: where each target pass spends its wall time, page-ins,
//! memory, and a few one-off probes after the first reply. On by default on iOS only.

use std::cell::{Cell, RefCell};
use std::fmt::Write;
use std::time::{Duration, Instant};

use loopy_metal::sysmem::{self, MemSnapshot, PageIns};
use loopy_metal::qwen4_quant::Qwen4QuantKernels;
use loopy_metal::{BufferView, CommandBatch, CommandTiming, LayerSpan, PassSplit, PassTrace};

use super::{full_view, MetalGlimmerEngine};
use crate::error::Result;
use crate::glimmer_weights::GlimmerLayerWeights;

/// A reply is at most 2048 tokens on the phone, so this is only a memory limit for other callers.
const MAX_PASSES: usize = 4096;
/// Pages looked up per weight matrix when estimating how much of a layer is in RAM.
const PAGE_SAMPLES: usize = 4;
/// Layers per command buffer in the traced pass, as in normal iPhone passes.
const TRACE_CHUNK: usize = 8;
/// Streamed layers that the storage probe reads.
const STORAGE_LAYERS: usize = 4;

#[derive(Clone, Copy, Debug, Default)]
struct PassSample {
    n_tok: usize,
    split: PassSplit,
    /// CPU re-scoring of the head shortlist, part of `split.tail`.
    head: f64,
    page_ins: PageIns,
}

/// `(in RAM, looked up)` weight pages.
type PageCount = (usize, usize);

#[derive(Clone, Debug)]
struct MemLine {
    label: String,
    mem: MemSnapshot,
    /// `MTLDevice.currentAllocatedSize`
    gpu_allocated: usize,
    weights: PageCount,
    /// Pages read while loading or during the reply.
    page_ins: PageIns,
}

#[derive(Clone, Debug)]
struct TracedPass {
    n_tok: usize,
    ms: f64,
    /// Layer groups, with the pages that were in RAM before the pass.
    groups: Vec<(LayerSpan, PageCount)>,
}

#[derive(Clone, Debug, Default)]
struct StorageReads {
    /// How much was in the page cache before the probe dropped it.
    cached: PageCount,
    /// `(layer, bytes, ms)`
    cold: Vec<(usize, usize, f64)>,
    /// The last of those layers read a second time.
    again: Option<f64>,
}

#[derive(Clone, Debug, Default)]
struct Probes {
    /// First pass over one layer's FFN after the reply, the same again, and once more after a full pass.
    ffn: Vec<(&'static str, CommandTiming)>,
    traced: Option<TracedPass>,
    storage: Option<StorageReads>,
    stopped: bool,
    ms: f64,
}

#[derive(Default)]
pub(super) struct Diag {
    pub(super) on: bool,
    pub(super) trace: PassTrace,
    passes: RefCell<Vec<PassSample>>,
    mem: RefCell<Vec<MemLine>>,
    n_replies: Cell<usize>,
    /// Prompt tokens of the current reply, and how many of them were still in memory.
    prompt: Cell<(usize, usize)>,
    /// The mid-layer FFN probe while loading: the very first run and a warm one.
    pub(super) load_ffn: Cell<Option<(CommandTiming, CommandTiming)>>,
    probes: RefCell<Option<Probes>>,
    /// Command buffers of the last traced probe pass.
    spans: RefCell<Vec<LayerSpan>>,
    /// Page-ins when loading or the current reply began.
    page_base: Cell<PageIns>,
    /// Ends the probes when they take too long.
    deadline: Cell<Option<Instant>>,
}

impl Diag {
    pub(super) fn from_env() -> Self {
        let on = match std::env::var("LOOPY_GLIMMER_DIAG").as_deref().map(str::trim) {
            Ok("0") => false,
            Ok("1") => true,
            _ => cfg!(target_os = "ios"),
        };
        Self { on, ..Default::default() }
    }

    pub(super) fn past_deadline(&self) -> bool {
        self.deadline.get().is_some_and(|d| Instant::now() >= d)
    }

    pub(super) fn trace_chunk(&self) -> Option<usize> {
        self.deadline.get().map(|_| TRACE_CHUNK)
    }

    pub(super) fn decode_begins(&self) {
        self.passes.borrow_mut().clear();
    }

    pub(super) fn begin_pass(&self) -> Option<PageIns> {
        if !self.on {
            return None;
        }
        let page_ins = sysmem::page_ins();
        self.trace.begin();
        Some(page_ins)
    }

    /// `head_ms` is the CPU head time inside this pass.
    pub(super) fn end_pass(&self, before: PageIns, n_tok: usize, head_ms: f64, ok: bool) {
        let (split, layers) = self.trace.finish();
        if self.deadline.get().is_some() {
            *self.spans.borrow_mut() = layers;
            return;
        }
        let mut passes = self.passes.borrow_mut();
        if ok && passes.len() < MAX_PASSES {
            passes.push(PassSample {
                n_tok,
                split,
                head: head_ms.min(split.tail),
                page_ins: sysmem::page_ins().since(before),
            });
        }
    }
}

fn add(a: PageCount, b: PageCount) -> PageCount {
    (a.0 + b.0, a.1 + b.1)
}

fn percent((hit, seen): PageCount) -> String {
    match seen {
        0 => "?".into(),
        _ => format!("{:.0}%", hit as f64 * 100.0 / seen as f64),
    }
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

fn view_pages(v: &BufferView, samples: usize) -> PageCount {
    if !v.buffer.is_shared() {
        return (0, 0);
    }
    // Safety: the view lies inside its live buffer.
    unsafe { sysmem::pages_in_core(v.buffer.contents_ptr().add(v.offset), v.len, samples) }
}

fn layer_pages(l: &GlimmerLayerWeights) -> PageCount {
    [
        Some(&l.wq),
        Some(&l.wk),
        Some(&l.wv),
        l.w_gate.as_ref(),
        Some(&l.wo),
        Some(&l.ffn_gate),
        Some(&l.ffn_up),
        Some(&l.ffn_down),
    ]
    .into_iter()
    .flatten()
    .fold((0, 0), |n, m| add(n, view_pages(&m.view, PAGE_SAMPLES)))
}

fn pass_line(name: &str, p: &PassSample) -> String {
    let s = &p.split;
    format!(
        " {name} {:.1} = gpu {:.1} + storage wait {:.1} + driver {:.1} + cpu encode {:.1} + before start {:.1} \
         + gpu idle {:.1} + head {:.1} + rest {:.1}; driver in all {:.1}; page-ins app {}, system {}\n",
        s.wall, s.gpu, s.storage, s.driver, s.cpu_encode, s.before_start, s.gpu_idle, p.head,
        s.wall - s.gpu - s.storage - s.driver - s.cpu_encode - s.before_start - s.gpu_idle - p.head,
        s.driver_total, p.page_ins.app, p.page_ins.system,
    )
}

fn page_gib(pages: u64) -> f64 {
    gib(pages * sysmem::page_size() as u64)
}

/// `streamed` is what one pass reads from storage on purpose. Those reads count as system page-ins, but
/// not as app page-ins, whenever the file cache does not have the data.
fn write_passes(out: &mut String, when: &str, passes: &[PassSample], streamed: usize, gpu_allocated: usize, gpu_limit: usize) {
    let _ = writeln!(out, "Target pass, {when}, median pass / slowest pass:");
    let mut parts = String::new();
    for (name, single) in [("T>1", false), ("T=1", true)] {
        let mut group: Vec<_> = passes.iter().filter(|p| (p.n_tok == 1) == single).collect();
        if group.is_empty() {
            continue;
        }
        group.sort_by(|a, b| a.split.wall.total_cmp(&b.split.wall));
        let n = group.len();
        // Whole passes, not a median of each part, so that every line adds up.
        let (med, max) = (group[(n - 1) / 2], group[n - 1]);
        let mean_t = group.iter().map(|p| p.n_tok).sum::<usize>() as f64 / n as f64;
        let size = if single { String::new() } else { format!(", mean T {mean_t:.1}") };
        let _ = writeln!(
            out,
            " {name} ({n} passes{size}): {:.0} / {:.0} ms; page-ins {:.2} / {:.2} GiB; first commit to GPU start \
             {:.0} / {:.0} ms; GPU sum {:.0} / {:.0} ms; storage wait {:.0} / {:.0} ms",
            med.split.wall, max.split.wall,
            page_gib(med.page_ins.system), page_gib(max.page_ins.system),
            med.split.first_start, max.split.first_start,
            med.split.gpu_sum, max.split.gpu_sum,
            med.split.storage, max.split.storage,
        );
        parts.push_str(&pass_line(&format!("{name} median"), med));
        parts.push_str(&pass_line(&format!("{name} slowest"), max));
    }
    if streamed > 0 {
        let _ = writeln!(out, " Up to {:.2} GiB of the page-ins per pass are the streamed layers", gib(streamed as u64));
    }
    let _ = writeln!(out, " GPU memory: {:.2} GiB allocated, limit {:.2} GiB", gib(gpu_allocated as u64), gib(gpu_limit as u64));
    if !parts.is_empty() {
        out.push_str("Wall time of these passes in parts, ms:\n");
        out.push_str(&parts);
    }
}

fn write_memory(out: &mut String, lines: &[MemLine]) {
    if lines.is_empty() {
        return;
    }
    out.push_str("Memory in GiB (app may still use / app footprint / system free / system file pages / system wired / GPU allocated):\n");
    for l in lines {
        let m = &l.mem;
        let _ = write!(
            out,
            " {}: {:.2} / {:.2} / {:.2} / {:.2} / {:.2} / {:.2}",
            l.label, gib(m.available), gib(m.footprint), gib(m.system_free), gib(m.system_file_backed), gib(m.system_wired),
            gib(l.gpu_allocated as u64),
        );
        if l.weights.1 > 0 {
            let _ = write!(out, ", resident weights in RAM {}", percent(l.weights));
        }
        if l.page_ins != PageIns::default() {
            let _ = write!(
                out,
                ", page-ins app {}, system {} ({:.2} GiB)",
                l.page_ins.app, l.page_ins.system, page_gib(l.page_ins.system),
            );
        }
        out.push('\n');
    }
}

fn write_probes(out: &mut String, load_ffn: Option<(CommandTiming, CommandTiming)>, p: Option<&Probes>, layer: usize) {
    let mut ffn = Vec::new();
    if let Some((cold, warm)) = load_ffn {
        ffn.extend([("load cold", cold), ("load warm", warm)]);
    }
    ffn.extend(p.iter().flat_map(|p| p.ffn.iter().copied()));
    if !ffn.is_empty() {
        let runs: Vec<_> =
            ffn.iter().map(|(n, t)| format!("{n} {:.1}/{:.1}/{:.1}", t.wall_ms, t.gpu_ms, t.kernel_ms)).collect();
        let _ = writeln!(out, "Layer {layer} FFN at T=1, ms wall/gpu/driver: {}", runs.join(", "));
    }
    let Some(p) = p else {
        out.push_str("Probes: not run yet, they follow the first full reply\n");
        return;
    };
    if let Some(TracedPass { n_tok, ms, groups }) = &p.traced {
        let _ = write!(out, "Traced pass T={n_tok}, {ms:.0} ms, layers: gpu ms per layer/driver ms/in RAM before:");
        for (s, pages) in groups {
            let n = s.end - s.first;
            if n == 0 {
                let _ = write!(out, " head {:.1}/{:.1}", s.gpu, s.driver);
            } else {
                let _ = write!(out, " {}-{} {:.1}/{:.1}/{}", s.first, s.end - 1, s.gpu / n as f64, s.driver, percent(*pages));
                if s.storage > 0.0 {
                    let _ = write!(out, " (storage wait {:.0})", s.storage);
                }
                out.push(',');
            }
        }
        out.push('\n');
    }
    if let Some(StorageReads { cached, cold, again }) = &p.storage {
        let _ = write!(out, "Storage, {} of these layers in RAM before, cold reads:", percent(*cached));
        for (il, bytes, ms) in cold {
            let _ = write!(out, " L{il} {:.0} MB {ms:.1} ms,", *bytes as f64 / 1e6);
        }
        if let Some(ms) = again {
            let _ = write!(out, " last one again {ms:.1} ms,");
        }
        let (bytes, ms) = cold.iter().fold((0, 0.0), |t, c| (t.0 + c.1, t.1 + c.2));
        if ms > 0.0 {
            let _ = write!(out, " cold {:.2} GB/s", bytes as f64 / 1e6 / ms);
        }
        out.push('\n');
    }
    let _ = writeln!(out, "Probes: {} after {:.1} s", if p.stopped { "stopped" } else { "done" }, p.ms / 1e3);
}

/// Joins the per-layer buffers of streamed layers into one group.
fn group_spans(spans: &[LayerSpan], n_resident: usize) -> Vec<LayerSpan> {
    let mut out: Vec<LayerSpan> = Vec::new();
    for s in spans {
        match out.last_mut() {
            Some(l) if l.first >= n_resident && s.end > s.first => {
                l.end = s.end;
                l.gpu += s.gpu;
                l.driver += s.driver;
                l.storage += s.storage;
            }
            _ => out.push(*s),
        }
    }
    out
}

impl MetalGlimmerEngine {
    /// Records memory and page-ins under `label`, e.g. after loading.
    fn diag_memory(&self, label: String, mem: MemSnapshot) {
        let mut lines = self.diag.mem.borrow_mut();
        let page_ins = mem.page_ins.since(self.diag.page_base.get());
        let weights = self.weights.layers.iter().fold((0, 0), |n, l| add(n, layer_pages(l)));
        lines.push(MemLine { label, mem, gpu_allocated: self.gpu_allocated(), weights, page_ins });
        // Before load, after load, the first reply and the last three.
        if lines.len() > 6 {
            lines.remove(3);
        }
    }

    fn gpu_allocated(&self) -> usize {
        self.weights.device().current_allocated_size()
    }

    /// Call after loading, with the memory state from before.
    pub fn diag_loaded(&self, before: MemSnapshot) {
        if self.diag.on {
            let line = MemLine {
                label: "before load".into(),
                mem: before,
                gpu_allocated: 0,
                weights: (0, 0),
                page_ins: PageIns::default(),
            };
            *self.diag.mem.borrow_mut() = vec![line];
            self.diag.page_base.set(before.page_ins);
            self.diag_memory("after load".into(), MemSnapshot::now());
        }
    }

    /// Call before every reply.
    pub fn diag_reply_begins(&self) {
        if self.diag.on {
            self.diag.page_base.set(sysmem::page_ins());
        }
    }

    /// Call once it is known how many of a reply's prompt tokens are `reused`.
    pub fn diag_prompt(&self, tokens: usize, reused: usize) {
        self.diag.prompt.set((tokens, reused));
    }

    /// Call after every reply.
    pub fn diag_replied(&self) {
        if self.diag.on {
            let n = self.diag.n_replies.get() + 1;
            self.diag.n_replies.set(n);
            let (tokens, reused) = self.diag.prompt.take();
            let ring = self.ring_capacity();
            let label = format!("after reply {n} ({tokens} prompt tokens, {reused} reused, KV ring {ring})");
            self.diag_memory(label, MemSnapshot::now());
        }
    }

    /// One-off probes for the test report, meant for the idle time after the first reply. Stops at the
    /// next command buffer once the cancel flag is set or `budget` is used up. Leaves the context as it
    /// was. Returns whether all probes ran.
    pub fn diag_probe(&mut self, budget: Duration) -> bool {
        if !self.diag.on || self.weights.layers.is_empty() || self.history.is_empty() {
            return true;
        }
        let t0 = Instant::now();
        self.diag.deadline.set(Some(t0 + budget));
        let mut p = Probes::default();
        // An error here is most likely iOS taking the GPU away in the background.
        let finished = self.run_probes(&mut p).unwrap_or(false);
        self.diag.trace.set_step_by_step(false);
        self.diag.deadline.set(None);
        self.tree_pending_n = 0;
        p.stopped = !finished;
        p.ms = t0.elapsed().as_secs_f64() * 1e3;
        *self.diag.probes.borrow_mut() = Some(p);
        finished
    }

    fn run_probes(&mut self, p: &mut Probes) -> Result<bool> {
        for name in ["after reply", "again"] {
            if self.is_cancelled() {
                return Ok(false);
            }
            p.ffn.push((name, self.ffn_probe(&self.q4q, "auto", 1, self.mma_nsg)?));
        }
        self.trace_full_pass(p)?;
        if self.is_cancelled() {
            return Ok(false);
        }
        p.ffn.push(("after full pass", self.ffn_probe(&self.q4q, "auto", 1, self.mma_nsg)?));
        self.storage_probe(p)
    }

    /// A tree pass writes no context, so it can be thrown away.
    fn trace_full_pass(&mut self, p: &mut Probes) -> Result<()> {
        let n = if self.max_draft() > 0 { self.verify_tokens() } else { 1 }
            .min(self.scratch.max_head_tok)
            .min(self.opts.max_tok);
        if self.slot_seq_len[0] + n > self.opts.ctx_len {
            return Ok(());
        }
        // Tokens the reply just used, so that the row caches keep their contents.
        let tail = &self.history[self.history.len().saturating_sub(n)..];
        let tokens: Vec<u32> = tail.iter().copied().cycle().take(n).collect();
        let parents: Vec<u8> = (0..n).map(|i| i.saturating_sub(1) as u8).collect();
        let pages: Vec<PageCount> = self.weights.layers.iter().map(layer_pages).collect();
        self.diag.trace.set_step_by_step(true);
        let t0 = Instant::now();
        let res = self.forward_tree(&tokens, &parents);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        self.diag.trace.set_step_by_step(false);
        res?;
        let groups = group_spans(&self.diag.spans.take(), self.weights.n_resident_layers())
            .into_iter()
            .map(|s| (s, pages.iter().take(s.end).skip(s.first).fold((0, 0), |a, &b| add(a, b))))
            .collect();
        p.traced = Some(TracedPass { n_tok: n, ms, groups });
        Ok(())
    }

    /// Bytes of streamed layer `s` in the mapped weight file, one slice per matrix.
    fn streamed_slices(&self, s: usize) -> Vec<&[u8]> {
        let data = self.weights.raw_data_slice();
        let layers = self.weights.streamer().map_or(&[][..], |st| &st.layers);
        let mats = layers.get(s).into_iter().flat_map(|l| l.all_mats());
        mats.filter_map(|m| data.get(m.data_offset..m.data_offset + m.byte_size)).collect()
    }

    /// Reads several streamed layers from storage after dropping them from the page cache, and the last
    /// of them once more.
    fn storage_probe(&self, p: &mut Probes) -> Result<bool> {
        let Some(st) = self.weights.streamer().filter(|st| st.has_hw_io() && !st.layers.is_empty()) else {
            return Ok(true);
        };
        let ns = st.layers.len();
        let picks: Vec<usize> = (0..ns).step_by(ns.div_ceil(STORAGE_LAYERS)).collect();
        // Safety: the slices lie inside the live, read-only file mapping of the weights.
        let in_ram = |s: usize| {
            self.streamed_slices(s)
                .iter()
                .fold((0, 0), |n, d| add(n, unsafe { sysmem::pages_in_core(d.as_ptr(), d.len(), PAGE_SAMPLES) }))
        };
        let cached = picks.iter().fold((0, 0), |n, &s| add(n, in_ram(s)));
        let reads = p.storage.insert(StorageReads { cached, ..Default::default() });
        for &s in &picks {
            if self.is_cancelled() {
                return Ok(false);
            }
            let slices = self.streamed_slices(s);
            for d in &slices {
                // Safety: only the staging buffers of streamed layers are used by the GPU, not the mapping.
                unsafe { sysmem::evict_file_pages(d.as_ptr(), d.len()) };
            }
            let bytes = slices.iter().map(|d| d.len()).sum();
            reads.cold.push((st.n_resident_layers + s, bytes, self.io_probe(s)?));
        }
        if self.is_cancelled() {
            return Ok(false);
        }
        reads.again = Some(self.io_probe(picks[picks.len() - 1])?);
        Ok(true)
    }

    /// The measurements so far as plain text for the test report. Holds numbers only, no chat text.
    pub fn diag_report(&self) -> String {
        if !self.diag.on {
            return String::new();
        }
        let mut out = String::new();
        let gpu_limit = self.weights.device().recommended_max_working_set_size();
        let streamed = (0..self.weights.n_streamed_layers()).flat_map(|s| self.streamed_slices(s)).map(<[u8]>::len).sum();
        let when = if self.diag.n_replies.get() == 0 { "warm-up" } else { "last reply" };
        write_passes(&mut out, when, &self.diag.passes.borrow(), streamed, self.gpu_allocated(), gpu_limit);
        let _ = writeln!(out, "GPU kernel: {}/{}", self.mat_mode, self.mma_nsg);
        if let Some((tile, reg)) = self.q4q.nax.as_ref().map(|n| n.n_types()) {
            let (check, wait) = self.nax_check_ms;
            let _ = writeln!(
                out,
                "Neural accelerators: {tile}/{reg} weight types, also at T=8: {}, check {check:.0} ms, loading waited {wait:.0} ms for it",
                if self.q4q.nax.as_ref().is_some_and(|n| n.short_windows()) { "yes" } else { "no" },
            );
        }
        write_memory(&mut out, &self.diag.mem.borrow());
        write_probes(&mut out, self.diag.load_ffn.get(), self.diag.probes.borrow().as_ref(), self.weights.layers.len() / 2);
        out.truncate(out.trim_end().len());
        out
    }

    /// Reads streamed layer `s` into a staging buffer and waits for it. Returns ms.
    pub(super) fn io_probe(&self, s: usize) -> Result<f64> {
        let st = self.weights.streamer().expect("streamed layers");
        let io_ev = st.io_done_event().expect("hardware I/O");
        let v = st.next_event_value();
        let t0 = Instant::now();
        st.enqueue_hw_load(s, 0, None, v);
        let mut cmd = CommandBatch::begin(self.weights.device(), None, Some("glm_io_probe"))?;
        cmd.encode_wait_event(io_ev, v)?;
        cmd.commit_and_wait()?;
        Ok(t0.elapsed().as_secs_f64() * 1e3)
    }

    /// Runs the FFN projections of the middle resident layer once on whatever is in the scratch buffers.
    pub(super) fn ffn_probe(&self, q4q: &Qwen4QuantKernels, mode: &str, n_tok: u32, nsg: u32) -> Result<CommandTiming> {
        self.ffn_probe_layer(self.weights.layers.len() / 2, q4q, mode, n_tok, nsg)
    }

    /// Runs the FFN projections of resident layer `l_idx` once on whatever is in the scratch buffers.
    pub(super) fn ffn_probe_layer(
        &self,
        l_idx: usize,
        q4q: &Qwen4QuantKernels,
        mode: &str,
        n_tok: u32,
        nsg: u32,
    ) -> Result<CommandTiming> {
        let lm = &self.weights.layers[l_idx];
        let cfg = self.weights.config();
        let (d, ff) = (cfg.hidden_size as u32, cfg.ff_dim as u32);
        let xh_v = full_view(&self.scratch.xh);
        let h_v = full_view(&self.scratch.h);
        let out_v = full_view(&self.scratch.x);
        let attn_part_v = full_view(&self.scratch.attn_part);
        let exl3_x_rot_v = full_view(&self.scratch.exl3_x_rot);
        let cmd = CommandBatch::begin(self.weights.device(), self.weights.residency(), Some("glm_autotune"))?;
        Self::encode_ffn(
            &self.ops,
            q4q,
            &self.ink2q,
            &self.exl3,
            &exl3_x_rot_v,
            &cmd,
            &lm.ffn_gate,
            &lm.ffn_up,
            &lm.ffn_down,
            &h_v,
            &xh_v,
            false,
            &self.scratch.ff_gate,
            &self.scratch.ff_up,
            &self.scratch.ff_mid,
            &attn_part_v,
            &out_v,
            d,
            ff,
            n_tok,
            0,
            mode,
            nsg,
        )?;
        Ok(cmd.commit_and_wait()?.0)
    }
}
