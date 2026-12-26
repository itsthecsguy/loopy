//! Metal 3/4 asynchronous direct-storage I/O (`MTLIOCommandQueue` + `MTLSharedEvent`).
//!
//! Enables double-buffered NVMe -> GPU DMA layer streaming overlapped with GPU compute
//! without polluting the OS file page cache (critical for staying inside iOS Jetsam limits).

use std::path::Path;
use std::sync::{Arc, Mutex};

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
        if self.raw.signaledValue() < value {
            self.raw.setSignaledValue(value);
        }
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
}

unsafe impl Send for MetalIoFileHandle {}
unsafe impl Sync for MetalIoFileHandle {}

impl MetalIoFileHandle {
    pub fn open(device: &MetalDevice, path: &Path) -> Result<Self, MetalError> {
        let ns_path = NSString::from_str(&path.to_string_lossy());
        let url = NSURL::fileURLWithPath(&ns_path);
        let raw = device
            .raw()
            .newIOFileHandleWithURL_error(&url)
            .map_err(|e| MetalError::CommandExecution {
                status: usize::MAX,
                message: format!("MTLIOFileHandle({}): {}", path.display(), e.localizedDescription()),
            })?;
        Ok(Self { raw })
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
