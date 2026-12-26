//! Metal 3/4 asynchronous direct-storage I/O (`MTLIOCommandQueue` + `MTLSharedEvent`).
//!
//! Streams layers from NVMe into a ring of staging buffers while the GPU computes.
//!
//! These reads go through the OS file page cache: after a cold load the whole range is cached
//! (checked with `mincore`), and a second load of the same range is about twice as fast. The cached
//! pages are clean, so they do not count against the iOS Jetsam limit, but they do compete for free
//! RAM. Time a read of data that was not read recently to learn the storage speed.

use std::fs::File;
use std::path::Path;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use block2::RcBlock;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSString, NSURL};
use objc2_metal::{
    MTLDevice, MTLEvent, MTLIOCommandBuffer, MTLIOCommandQueue, MTLIOCommandQueueDescriptor,
    MTLIOCommandQueueType, MTLIOFileHandle, MTLIOPriority, MTLIOStatus, MTLSharedEvent,
};

use crate::buffer::MetalBuffer;
use crate::device::MetalDevice;
use crate::error::MetalError;

/// Hardware-synchronized `MTLSharedEvent` bridging `MTLIOCommandQueue` and `MTLCommandQueue`.
pub struct MetalSharedEvent {
    raw: Retained<ProtocolObject<dyn MTLSharedEvent>>,
}

unsafe impl Send for MetalSharedEvent {}
unsafe impl Sync for MetalSharedEvent {}

impl MetalSharedEvent {
    pub fn new(device: &MetalDevice, label: Option<&str>) -> Result<Self, MetalError> {
        let raw = device
            .raw()
            .newSharedEvent()
            .ok_or(MetalError::CommandBufferCreation)?;
        if let Some(l) = label {
            let s = NSString::from_str(l);
            raw.setLabel(Some(&s));
        }
        Ok(Self { raw })
    }

    #[inline]
    pub fn raw(&self) -> &ProtocolObject<dyn MTLSharedEvent> {
        &self.raw
    }

    pub(crate) fn retained(&self) -> Retained<ProtocolObject<dyn MTLSharedEvent>> {
        self.raw.clone()
    }

    #[inline]
    pub fn as_event(&self) -> &ProtocolObject<dyn MTLEvent> {
        ProtocolObject::from_ref(&*self.raw)
    }

    #[inline]
    pub fn signaled_value(&self) -> u64 {
        self.raw.signaledValue()
    }

    /// Signals `value` from the CPU unless the event is already there or past it.
    pub fn signal_at_least(&self, value: u64) {
        signal_at_least(&self.raw, value);
    }
}

fn signal_at_least(event: &ProtocolObject<dyn MTLSharedEvent>, value: u64) {
    if event.signaledValue() < value {
        event.setSignaledValue(value);
    }
}

/// What the completion handlers of a chain of command buffers saw. Every buffer of the chain
/// signals one event value. A buffer that fails never reaches its own signal, so the handler signals
/// for it: the other queue goes on, and the owner finds the failure here instead of hanging.
#[derive(Clone, Default)]
pub struct EventChain {
    inner: Arc<ChainState>,
}

#[derive(Default)]
struct ChainState {
    completed: AtomicU64,
    failed: Mutex<Vec<(u64, String)>>,
}

impl EventChain {
    /// Called by the completion handler of the command buffer that signals `value`.
    pub(crate) fn complete(
        &self,
        event: &ProtocolObject<dyn MTLSharedEvent>,
        value: u64,
        error: Option<String>,
    ) {
        // Signalling under the lock keeps the event from ending up behind: if it went back because
        // the GPU signalled in between, the handler of that later buffer comes next and repairs it.
        let mut failed = self.inner.failed.lock().unwrap();
        failed.extend(error.map(|e| (value, e)));
        signal_at_least(event, value);
        drop(failed);
        self.inner.completed.fetch_max(value, Ordering::Release);
    }

    /// Waits until the handler for `value` has run. Returns `false` after `timeout_ms`.
    pub fn wait_completed(&self, value: u64, timeout_ms: u64) -> bool {
        let t0 = std::time::Instant::now();
        while self.inner.completed.load(Ordering::Acquire) < value {
            if t0.elapsed().as_millis() as u64 >= timeout_ms {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_micros(20));
        }
        true
    }

    /// Error of the command buffer that signals `value`, if it failed.
    pub fn failure(&self, value: u64) -> Option<String> {
        self.inner.failed.lock().unwrap().iter().find(|(v, _)| *v == value).map(|(_, e)| e.clone())
    }

    /// Records a failure of the command buffer that signals `value`.
    pub fn fail(&self, value: u64, error: &str) {
        self.inner.failed.lock().unwrap().push((value, error.into()));
    }

    pub fn any_failure(&self) -> Option<String> {
        self.inner.failed.lock().unwrap().first().map(|(_, e)| e.clone())
    }

    pub fn clear_failures(&self) {
        self.inner.failed.lock().unwrap().clear();
    }
}

/// Wrapper around `MTLIOCommandQueue` for direct NVMe -> `MTLBuffer` DMA loads.
pub struct MetalIoQueue {
    raw: Retained<ProtocolObject<dyn MTLIOCommandQueue>>,
}

unsafe impl Send for MetalIoQueue {}
unsafe impl Sync for MetalIoQueue {}

impl MetalIoQueue {
    pub fn new(device: &MetalDevice, label: Option<&str>) -> Result<Self, MetalError> {
        let desc = MTLIOCommandQueueDescriptor::new();
        unsafe {
            desc.setMaxCommandBufferCount(64);
            desc.setMaxCommandsInFlight(32);
        }
        desc.setPriority(MTLIOPriority::High);
        desc.setType(MTLIOCommandQueueType::Serial);
        let raw = device
            .raw()
            .newIOCommandQueueWithDescriptor_error(&desc)
            .map_err(|e| MetalError::CommandExecution {
                status: usize::MAX,
                message: format!("MTLIOCommandQueue: {}", e.localizedDescription()),
            })?;
        if let Some(l) = label {
            let s = NSString::from_str(l);
            raw.setLabel(Some(&s));
        }
        Ok(Self { raw })
    }

    /// The one serial queue that all streamers of the process use. Metal does not free an
    /// `MTLIOCommandQueue` when its last reference goes away, and loads on the 9th queue of this size
    /// never run, so an app that reloads its model must not create a queue each time.
    pub fn shared(device: &MetalDevice) -> Result<Arc<Self>, MetalError> {
        static SHARED: Mutex<Option<Arc<MetalIoQueue>>> = Mutex::new(None);
        let mut q = SHARED.lock().unwrap();
        if q.is_none() {
            *q = Some(Arc::new(Self::new(device, Some("loopy_io_queue"))?));
        }
        Ok(q.as_ref().unwrap().clone())
    }

    pub fn begin_batch(&self) -> MetalIoBatch {
        MetalIoBatch {
            cb: self.raw.commandBuffer(),
        }
    }
}

/// Wrapper around `MTLIOFileHandle` for a read-only weight file (GGUF or `.lpack`).
pub struct MetalIoFileHandle {
    raw: Retained<ProtocolObject<dyn MTLIOFileHandle>>,
    file: File,
    len: u64,
}

unsafe impl Send for MetalIoFileHandle {}
unsafe impl Sync for MetalIoFileHandle {}

impl MetalIoFileHandle {
    pub fn open(device: &MetalDevice, path: &Path) -> Result<Self, MetalError> {
        let err = |e: String| MetalError::CommandExecution {
            status: usize::MAX,
            message: format!("MTLIOFileHandle({}): {e}", path.display()),
        };
        let file = File::open(path).map_err(|e| err(e.to_string()))?;
        let len = file.metadata().map_err(|e| err(e.to_string()))?.len();
        let ns_path = NSString::from_str(&path.to_string_lossy());
        let url = NSURL::fileURLWithPath(&ns_path);
        let raw = device
            .raw()
            .newIOFileHandleWithURL_error(&url)
            .map_err(|e| err(e.localizedDescription().to_string()))?;
        Ok(Self { raw, file, len })
    }

    /// Whether the file is shorter than when it was opened. Metal completes a read past the end of a
    /// file without an error and leaves the old bytes in the buffer, so its status does not show this.
    pub fn is_truncated(&self) -> bool {
        self.file.metadata().map_or(true, |m| m.len() < self.len)
    }

    #[inline]
    pub fn raw(&self) -> &ProtocolObject<dyn MTLIOFileHandle> {
        &self.raw
    }
}

/// One `MTLIOCommandBuffer` encoding one or more async DMA reads into GPU staging buffers.
pub struct MetalIoBatch {
    cb: Retained<ProtocolObject<dyn MTLIOCommandBuffer>>,
}

impl MetalIoBatch {
    pub fn wait_event(&self, event: &MetalSharedEvent, value: u64) {
        self.cb.waitForEvent_value(event.raw(), value);
    }

    pub fn load_buffer(
        &self,
        dst: &MetalBuffer,
        dst_offset: usize,
        size: usize,
        file: &MetalIoFileHandle,
        file_offset: usize,
    ) {
        unsafe {
            self.cb
                .loadBuffer_offset_size_sourceHandle_sourceHandleOffset(
                    dst.raw(),
                    dst_offset,
                    size,
                    file.raw(),
                    file_offset,
                );
        }
    }

    pub fn signal_event(&self, event: &MetalSharedEvent, value: u64) {
        self.cb.signalEvent_value(event.raw(), value);
    }

    pub fn commit(&self) {
        self.cb.commit();
    }

    /// Commits a batch that ends with `signal_event(event, value)` and reports its result to `chain`.
    pub fn commit_chained(&self, event: &MetalSharedEvent, value: u64, chain: &EventChain) {
        let (event, chain) = (event.raw.clone(), chain.clone());
        let done = RcBlock::new(move |cb: NonNull<ProtocolObject<dyn MTLIOCommandBuffer>>| {
            // Safety: Metal passes the live command buffer that completed.
            let cb = unsafe { cb.as_ref() };
            let error = (cb.status() != MTLIOStatus::Complete).then(|| {
                cb.error().map_or_else(|| "read failed".into(), |e| e.localizedDescription().to_string())
            });
            chain.complete(&event, value, error);
        });
        unsafe { self.cb.addCompletedHandler(RcBlock::as_ptr(&done)) };
        self.cb.commit();
    }

    pub fn commit_and_wait(&self) -> Result<(), MetalError> {
        self.cb.commit();
        self.cb.waitUntilCompleted();
        let st = self.cb.status();
        if st != MTLIOStatus::Complete {
            let msg = self
                .cb
                .error()
                .map(|e| e.localizedDescription().to_string())
                .unwrap_or_default();
            return Err(MetalError::CommandExecution {
                status: st.0 as usize,
                message: format!("MTLIOCommandBuffer failed: {msg}"),
            });
        }
        Ok(())
    }
}
