//! Timeline of one forward pass that spans several command buffers.
//!
//! A [`PassTrace`] set on a `CommandBatch` keeps every command buffer the batch commits. Once the GPU
//! is done, [`PassTrace::finish`] reads their GPU and kernel times and assigns each moment of the pass
//! to one cause. Storage waits need the time an I/O event fired, which a shared-event listener records.

use std::cell::{Cell, OnceCell, RefCell};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use block2::RcBlock;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLCommandBuffer, MTLSharedEvent, MTLSharedEventListener};

use crate::io::MetalSharedEvent;
use crate::sysmem::host_time;

/// Where the wall time of a pass went, in ms. `gpu` to `cpu_encode` never overlap, and
/// `wall == gpu + storage + driver + cpu_encode + before_start + gpu_idle + tail`.
#[derive(Clone, Copy, Debug, Default)]
pub struct PassSplit {
    pub wall: f64,
    /// Command buffers running on the GPU, storage waits inside them excluded.
    pub gpu: f64,
    /// The GPU had finished everything before a layer that was still being read.
    pub storage: f64,
    /// GPU empty while the kernel scheduled a command buffer (`kernelStartTime` to `kernelEndTime`),
    /// which includes wiring its memory.
    pub driver: f64,
    /// GPU empty while the CPU prepared the pass or encoded commands.
    pub cpu_encode: f64,
    /// Any other time before the GPU started.
    pub before_start: f64,
    /// Any other time between two command buffers.
    pub gpu_idle: f64,
    /// From the last GPU end to the end of the pass.
    pub tail: f64,
    /// All kernel scheduling time except event waits, also where the GPU was busy with earlier work.
    pub driver_total: f64,
    /// From the first commit to the first GPU start, whatever the reason.
    pub first_start: f64,
    /// GPU time of all command buffers added up, without storage waits.
    pub gpu_sum: f64,
}

/// GPU, driver and storage time of the layers `first..end` that shared one command buffer.
/// The buffer after the last layer has `first == end`.
#[derive(Clone, Copy, Debug, Default)]
pub struct LayerSpan {
    pub first: usize,
    pub end: usize,
    pub gpu: f64,
    pub driver: f64,
    pub storage: f64,
}

#[derive(Clone, Copy, Debug, Default)]
struct CbTimes {
    commit: f64,
    kernel: (f64, f64),
    gpu: (f64, f64),
    /// When the data this buffer waits for had arrived, 0 when it waits for none.
    io_done: f64,
    layers_end: usize,
}

struct TracedCb {
    cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    commit: f64,
    io_done: Option<Arc<AtomicU64>>,
    layers_end: usize,
}

#[derive(Default)]
pub struct PassTrace {
    active: Cell<bool>,
    step_by_step: Cell<bool>,
    start: Cell<f64>,
    cpu_from: Cell<f64>,
    has_work: Cell<bool>,
    layers_end: Cell<usize>,
    io_done: RefCell<Option<Arc<AtomicU64>>>,
    cbs: RefCell<Vec<TracedCb>>,
    cpu: RefCell<Vec<(f64, f64)>>,
    listener: OnceCell<Retained<MTLSharedEventListener>>,
}

// Safety: command buffers may be used from any thread, and the cells are only touched by the one
// thread that owns the engine.
unsafe impl Send for PassTrace {}

impl PassTrace {
    pub fn begin(&self) {
        let now = host_time();
        self.cbs.borrow_mut().clear();
        self.cpu.borrow_mut().clear();
        self.io_done.borrow_mut().take();
        self.has_work.set(false);
        self.layers_end.set(0);
        self.start.set(now);
        self.cpu_from.set(now);
        self.active.set(true);
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.active.get()
    }

    /// Makes every traced command buffer finish before the next one is encoded. Slower, but each
    /// buffer then runs alone and the caller can stop the pass between two of them.
    pub fn set_step_by_step(&self, on: bool) {
        self.step_by_step.set(on);
    }

    #[inline]
    pub(crate) fn step_by_step(&self) -> bool {
        self.step_by_step.get()
    }

    /// Call after encoding layer `il`.
    #[inline]
    pub fn layer_encoded(&self, il: usize) {
        self.layers_end.set(il + 1);
    }

    #[inline]
    pub(crate) fn note_dispatch(&self) {
        self.has_work.set(true);
    }

    #[inline]
    pub(crate) fn has_work(&self) -> bool {
        self.has_work.get()
    }

    /// Records when `event` reaches `value`. The next committed command buffer waits for it.
    pub(crate) fn watch_event(&self, event: &MetalSharedEvent, value: u64) {
        let slot = self.io_done.borrow_mut().get_or_insert_with(Arc::default).clone();
        let block = RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLSharedEvent>>, _: u64| {
            // Positive floats sort like their bits, so the latest event wins.
            slot.fetch_max(host_time().to_bits(), Ordering::Relaxed);
        });
        let listener = self.listener.get_or_init(MTLSharedEventListener::new);
        // Safety: Metal copies the block.
        unsafe { event.raw().notifyListener_atValue_block(listener, value, RcBlock::as_ptr(&block)) };
    }

    /// Call right after `cb.commit()`, with the time just before it.
    pub(crate) fn committed(&self, cb: &Retained<ProtocolObject<dyn MTLCommandBuffer>>, commit: f64) {
        self.cbs.borrow_mut().push(TracedCb {
            cb: cb.clone(),
            commit,
            io_done: self.io_done.borrow_mut().take(),
            layers_end: self.layers_end.get(),
        });
        self.has_work.set(false);
        let now = host_time();
        self.cpu.borrow_mut().push((self.cpu_from.replace(now), now));
    }

    /// Call when the CPU has waited for the GPU and continues.
    pub(crate) fn cpu_resumed(&self) {
        self.cpu_from.set(host_time());
    }

    /// Ends the pass. Every traced command buffer must have completed.
    pub fn finish(&self) -> (PassSplit, Vec<LayerSpan>) {
        self.active.set(false);
        let end = host_time();
        let cbs: Vec<CbTimes> = self
            .cbs
            .borrow_mut()
            .drain(..)
            .map(|t| CbTimes {
                commit: t.commit,
                kernel: (t.cb.kernelStartTime(), t.cb.kernelEndTime()),
                gpu: (t.cb.GPUStartTime(), t.cb.GPUEndTime()),
                io_done: t.io_done.map_or(0.0, |v| f64::from_bits(v.load(Ordering::Relaxed))),
                layers_end: t.layers_end,
            })
            .collect();
        split_pass(self.start.get(), end, &cbs, &self.cpu.borrow())
    }
}

fn split_pass(start: f64, end: f64, cbs: &[CbTimes], cpu: &[(f64, f64)]) -> (PassSplit, Vec<LayerSpan>) {
    // `(from, to)` of the time the GPU stood still for storage, per command buffer.
    let mut waits = Vec::with_capacity(cbs.len());
    let mut gpu_free = start;
    for c in cbs {
        let from = gpu_free.max(c.commit);
        // The listener runs on a CPU thread and can be late. The kernel ends scheduling a waiting buffer
        // when the event fires, and the GPU starts after that when the wait is the buffer's first command.
        let to = c.io_done.min(c.kernel.1.max(c.gpu.0));
        waits.push((from, to.max(from)));
        gpu_free = gpu_free.max(c.gpu.1);
    }

    // The kernel also counts the time a buffer waits for an event as scheduling.
    let drivers: Vec<_> = cbs.iter().map(|c| (c.kernel.0.max(c.io_done.min(c.kernel.1)), c.kernel.1)).collect();

    let mut cuts = vec![start, end];
    let spans = cbs.iter().map(|c| c.gpu).chain([&waits, &drivers].into_iter().flatten().chain(cpu).copied());
    cuts.extend(spans.flat_map(|(a, b)| [a, b]).filter(|&t| t > start && t < end));
    cuts.sort_by(f64::total_cmp);

    let gpu_start = cbs.iter().map(|c| c.gpu.0).fold(f64::INFINITY, f64::min);
    let gpu_end = cbs.iter().map(|c| c.gpu.1).fold(start, f64::max);
    let overlap = |a: (f64, f64), b: (f64, f64)| (a.1.min(b.1) - a.0.max(b.0)).max(0.0) * 1e3;

    let mut s = PassSplit { wall: (end - start) * 1e3, ..Default::default() };
    s.first_start = cbs.first().map_or(0.0, |c| (gpu_start - c.commit).max(0.0) * 1e3);
    for w in cuts.windows(2) {
        let (mid, ms) = ((w[0] + w[1]) / 2.0, (w[1] - w[0]) * 1e3);
        let within = |(a, b): (f64, f64)| a <= mid && mid < b;
        let part = if waits.iter().any(|&x| within(x)) {
            &mut s.storage
        } else if cbs.iter().any(|c| within(c.gpu)) {
            &mut s.gpu
        } else if drivers.iter().any(|&x| within(x)) {
            &mut s.driver
        } else if cpu.iter().any(|&x| within(x)) {
            &mut s.cpu_encode
        } else if mid < gpu_start {
            &mut s.before_start
        } else if mid < gpu_end {
            &mut s.gpu_idle
        } else {
            &mut s.tail
        };
        *part += ms;
    }

    let mut layers = Vec::with_capacity(cbs.len());
    let mut first = 0;
    for ((c, &wait), &(from, to)) in cbs.iter().zip(&waits).zip(&drivers) {
        let driver = (to - from).max(0.0) * 1e3;
        let gpu = (c.gpu.1 - c.gpu.0).max(0.0) * 1e3 - overlap(c.gpu, wait);
        s.driver_total += driver;
        s.gpu_sum += gpu;
        layers.push(LayerSpan {
            first,
            end: c.layers_end,
            gpu,
            driver,
            storage: (wait.1 - wait.0) * 1e3,
        });
        first = c.layers_end;
    }
    (s, layers)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cb(commit: f64, kernel: (f64, f64), gpu: (f64, f64), io_done: f64, layers_end: usize) -> CbTimes {
        CbTimes { commit, kernel, gpu, io_done, layers_end }
    }

    fn close(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-6, "{a} != {b}");
    }

    #[test]
    fn every_moment_is_counted_once() {
        // Seconds. The second buffer waits after its first command, so its GPU time includes the wait.
        // The third waits first and starts right after. Both listeners are late.
        let cbs = [
            cb(1.010, (1.011, 1.031), (1.035, 1.100), 0.0, 8),
            cb(1.012, (1.012, 1.180), (1.100, 1.250), 1.190, 9),
            cb(1.014, (1.014, 1.300), (1.300, 1.350), 1.320, 10),
            cb(1.016, (1.360, 1.390), (1.400, 1.410), 0.0, 10),
        ];
        let cpu = [(1.000, 1.010), (1.010, 1.012), (1.012, 1.014), (1.014, 1.016)];
        let (s, layers) = split_pass(1.0, 1.430, &cbs, &cpu);
        close(s.wall, 430.0);
        close(s.storage, 80.0 + 50.0);
        close(s.gpu, 65.0 + 70.0 + 50.0 + 10.0);
        close(s.driver, 20.0 + 30.0);
        close(s.cpu_encode, 11.0);
        close(s.before_start, 4.0);
        close(s.gpu_idle, 20.0);
        close(s.tail, 20.0);
        close(s.driver_total, 50.0);
        close(s.first_start, 25.0);
        close(s.gpu_sum, s.gpu);
        close(
            s.wall,
            s.gpu + s.storage + s.driver + s.cpu_encode + s.before_start + s.gpu_idle + s.tail,
        );
        let ranges: Vec<_> = layers.iter().map(|l| (l.first, l.end)).collect();
        assert_eq!(ranges, [(0, 8), (8, 9), (9, 10), (10, 10)]);
        close(layers[1].gpu, 70.0);
        close(layers[1].storage, 80.0);
    }

    #[test]
    fn data_that_was_ready_costs_no_wait() {
        let cbs = [
            cb(1.0, (1.0, 1.0), (1.0, 1.1), 0.0, 1),
            cb(1.0, (1.0, 1.0), (1.1, 1.2), 1.05, 2),
        ];
        let (s, _) = split_pass(1.0, 1.2, &cbs, &[]);
        close(s.storage, 0.0);
        close(s.gpu, 200.0);
    }

    #[test]
    fn a_pass_without_gpu_work_still_adds_up() {
        let (s, layers) = split_pass(1.0, 1.5, &[], &[]);
        close(s.wall, 500.0);
        assert!(layers.is_empty());
        close(s.before_start + s.tail, 500.0);
    }
}
