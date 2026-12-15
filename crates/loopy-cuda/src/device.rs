use std::ffi::CStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::buffer::{CudaBuffer, PinnedHostBuffer};
use crate::error::{CudaError, Result};
use crate::ffi;

#[derive(Clone, Debug)]
pub struct CudaDeviceInfo {
    pub device_id: i32,
    pub major: i32,
    pub minor: i32,
    pub sm_count: i32,
    pub memory_clock_khz: i32,
    pub memory_bus_width_bits: i32,
    pub total_global_mem_bytes: usize,
    pub l2_cache_bytes: usize,
    pub name: String,
}

// A successful stream synchronization retires every host transfer in the
// current epoch. Serialize host submissions with that boundary. Kernel launches
// and graph replay stay on their existing lock-free paths.
#[derive(Default)]
struct HostTransfers {
    epoch: u64,
    uploads: Vec<Box<[u8]>>,
    bytes: usize,
}

struct StreamInner {
    handle: u64,
    transfers: Mutex<HostTransfers>,
}

impl StreamInner {
    fn finish(&self, pending: &mut HostTransfers) -> Result<()> {
        ffi::check_cuda(unsafe { ffi::loopy_cuda_stream_synchronize(self.handle) })?;
        pending.epoch = pending.epoch.wrapping_add(1);
        pending.uploads.clear();
        pending.bytes = 0;
        Ok(())
    }
}

pub(crate) struct PendingCopy {
    stream: Arc<StreamInner>,
    epoch: u64,
}

impl PendingCopy {
    pub(crate) fn on(&self, stream: &CudaStream) -> bool {
        Arc::ptr_eq(&self.stream, &stream.inner)
    }

    pub(crate) fn wait(&self) -> Result<()> {
        let mut pending = self.stream.transfers.lock().unwrap();
        if self.epoch == pending.epoch {
            self.stream.finish(&mut pending)?;
        }
        Ok(())
    }
}

pub struct CudaStream {
    inner: Arc<StreamInner>,
}

impl CudaStream {
    pub fn new() -> Result<Self> {
        let mut handle = 0u64;
        ffi::check_cuda(unsafe { ffi::loopy_cuda_stream_create(&mut handle) })?;
        Ok(Self {
            inner: Arc::new(StreamInner {
                handle,
                transfers: Mutex::default(),
            }),
        })
    }

    #[inline]
    pub fn raw(&self) -> u64 {
        self.inner.handle
    }

    pub fn synchronize(&self) -> Result<()> {
        self.inner.finish(&mut self.inner.transfers.lock().unwrap())
    }

    pub(crate) fn enqueue_pinned(
        &self,
        enqueue: impl FnOnce() -> Result<()>,
    ) -> Result<PendingCopy> {
        let pending = self.inner.transfers.lock().unwrap();
        enqueue()?;
        Ok(PendingCopy {
            stream: Arc::clone(&self.inner),
            epoch: pending.epoch,
        })
    }

    // Ordinary Rust slices can be overwritten or dropped immediately after
    // upload_async returns. Keep a stable copy through the next synchronization.
    pub(crate) fn upload_owned(&self, dst: u64, data: &[u8]) -> Result<()> {
        const MAX_STAGING: usize = 64 * 1024 * 1024;
        let mut pending = self.inner.transfers.lock().unwrap();
        if pending.bytes.saturating_add(data.len()) > MAX_STAGING && pending.bytes != 0 {
            self.inner.finish(&mut pending)?;
        }
        pending.uploads.push(data.into());
        pending.bytes += data.len();
        let src = pending.uploads.last().unwrap().as_ptr();
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_memcpy_h2d(dst, src.cast(), data.len() as u64, self.raw())
        })
    }

    // Keep graph capture and event dependencies from intervening between a
    // borrowed host copy and the wait that ends its borrow.
    pub(crate) fn copy_sync(&self, enqueue: impl FnOnce() -> Result<()>) -> Result<()> {
        let mut pending = self.inner.transfers.lock().unwrap();
        enqueue()?;
        self.inner.finish(&mut pending)
    }

    pub(crate) fn begin_capture(&self) -> Result<()> {
        let _pending = self.inner.transfers.lock().unwrap();
        ffi::check_cuda(unsafe { ffi::loopy_cuda_graph_begin_capture(self.raw()) })
    }

    pub fn wait_event(&self, event: &CudaEvent) -> Result<()> {
        let _pending = self.inner.transfers.lock().unwrap();
        ffi::check_cuda(unsafe { ffi::loopy_cuda_stream_wait_event(self.raw(), event.raw()) })
    }

    pub fn set_l2_persist(&self, base_ptr: u64, num_bytes: u64, hit_ratio: f32) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_stream_set_l2_persist(self.raw(), base_ptr, num_bytes, hit_ratio)
        })
    }
}

impl Drop for StreamInner {
    fn drop(&mut self) {
        let pending = self.transfers.get_mut().unwrap_or_else(|e| e.into_inner());
        if !pending.uploads.is_empty()
            && unsafe { ffi::loopy_cuda_stream_synchronize(self.handle) } != 0
        {
            // A failed sync cannot establish that the driver released these addresses.
            std::mem::forget(std::mem::take(&mut pending.uploads));
        }
        if self.handle != 0 {
            unsafe {
                let _ = ffi::loopy_cuda_stream_destroy(self.handle);
            }
        }
    }
}

pub struct CudaEvent {
    handle: u64,
}

impl CudaEvent {
    pub fn new() -> Result<Self> {
        let mut handle = 0u64;
        ffi::check_cuda(unsafe { ffi::loopy_cuda_event_create(&mut handle) })?;
        Ok(Self { handle })
    }

    #[inline]
    pub fn raw(&self) -> u64 {
        self.handle
    }

    pub fn record(&self, stream: &CudaStream) -> Result<()> {
        ffi::check_cuda(unsafe { ffi::loopy_cuda_event_record(self.handle, stream.raw()) })
    }

    /// Blocks the host until all work captured by the last `record` has finished.
    pub fn synchronize(&self) -> Result<()> {
        ffi::check_cuda(unsafe { ffi::loopy_cuda_event_synchronize(self.handle) })
    }

    pub fn elapsed_ms(start: &CudaEvent, end: &CudaEvent) -> Result<f64> {
        let mut ms = 0.0f32;
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_event_elapsed_ms(start.raw(), end.raw(), &mut ms)
        })?;
        Ok(ms as f64)
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if self.handle != 0 {
            unsafe {
                let _ = ffi::loopy_cuda_event_destroy(self.handle);
            }
        }
    }
}

struct CudaDeviceInner {
    info: CudaDeviceInfo,
    stream: CudaStream,
    allocated_bytes: AtomicU64,
    staging: Mutex<Option<PinnedHostBuffer>>,
}

#[derive(Clone)]
pub struct CudaDevice {
    inner: Arc<CudaDeviceInner>,
}

impl CudaDevice {
    pub fn system_default() -> Result<Self> {
        let mut count = 0i32;
        ffi::check_cuda(unsafe { ffi::loopy_cuda_device_count(&mut count) })?;
        if count <= 0 {
            return Err(CudaError::DeviceNotFound);
        }
        let dev_id = std::env::var("LOOPY_CUDA_DEVICE")
            .ok()
            .and_then(|s| s.trim().parse::<i32>().ok())
            .filter(|&id| id >= 0 && id < count)
            .unwrap_or(0);
        Self::new(dev_id)
    }

    pub fn new(device_id: i32) -> Result<Self> {
        ffi::check_cuda(unsafe { ffi::loopy_cuda_set_device(device_id) })?;
        let mut raw = ffi::LoopyCudaDeviceInfo::default();
        ffi::check_cuda(unsafe { ffi::loopy_cuda_device_info(device_id, &mut raw) })?;
        let name = unsafe { CStr::from_ptr(raw.name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let info = CudaDeviceInfo {
            device_id: raw.device_id,
            major: raw.major,
            minor: raw.minor,
            sm_count: raw.sm_count,
            memory_clock_khz: raw.memory_clock_khz,
            memory_bus_width_bits: raw.memory_bus_width_bits,
            total_global_mem_bytes: raw.total_global_mem_bytes as usize,
            l2_cache_bytes: raw.l2_cache_bytes as usize,
            name,
        };
        let stream = CudaStream::new()?;
        Ok(Self {
            inner: Arc::new(CudaDeviceInner {
                info,
                stream,
                allocated_bytes: AtomicU64::new(0),
                staging: Mutex::new(None),
            }),
        })
    }

    pub fn info(&self) -> &CudaDeviceInfo {
        &self.inner.info
    }

    pub fn default_stream(&self) -> &CudaStream {
        &self.inner.stream
    }

    pub fn set_l2_persist_limit(&self, bytes: u64) -> Result<u64> {
        let mut applied = 0u64;
        ffi::check_cuda(unsafe { ffi::loopy_cuda_ctx_set_l2_persist_limit(bytes, &mut applied) })?;
        Ok(applied)
    }

    pub fn synchronize(&self) -> Result<()> {
        self.inner.stream.synchronize()
    }

    pub fn allocated_bytes(&self) -> u64 {
        self.inner.allocated_bytes.load(Ordering::Relaxed)
    }

    pub(crate) fn add_allocated(&self, bytes: u64) {
        self.inner
            .allocated_bytes
            .fetch_add(bytes, Ordering::Relaxed);
    }

    pub(crate) fn sub_allocated(&self, bytes: u64) {
        self.inner
            .allocated_bytes
            .fetch_sub(bytes, Ordering::Relaxed);
    }

    pub fn alloc_uninit(&self, bytes: usize, _label: Option<&str>) -> Result<Arc<CudaBuffer>> {
        CudaBuffer::alloc_uninit(self.clone(), bytes)
    }

    pub fn alloc_zeroed(&self, bytes: usize, _label: Option<&str>) -> Result<Arc<CudaBuffer>> {
        let buf = CudaBuffer::alloc_uninit(self.clone(), bytes)?;
        buf.zero_async(&self.inner.stream)?;
        self.inner.stream.synchronize()?;
        Ok(buf)
    }

    pub fn alloc_shared_zeroed(
        &self,
        bytes: usize,
        label: Option<&str>,
    ) -> Result<Arc<CudaBuffer>> {
        self.alloc_zeroed(bytes, label)
    }

    pub fn alloc_shared_init(&self, data: &[u8], _label: Option<&str>) -> Result<Arc<CudaBuffer>> {
        let buf = CudaBuffer::alloc_uninit(self.clone(), data.len())?;
        if !data.is_empty() {
            buf.upload_sync(&self.inner.stream, data)?;
        }
        Ok(buf)
    }

    pub fn alloc_f32_init(&self, data: &[f32], label: Option<&str>) -> Result<Arc<CudaBuffer>> {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
        };
        self.alloc_shared_init(bytes, label)
    }

    pub fn ensure_staging_upload(&self, dst: &CudaBuffer, data: &[u8]) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        if data.len() > dst.len() {
            return Err(CudaError::OutOfBounds(format!(
                "staging upload of {} bytes exceeds buffer {}",
                data.len(),
                dst.len()
            )));
        }
        let chunk = data.len().min(64 * 1024 * 1024);
        let mut guard = self.inner.staging.lock().unwrap();
        if guard.as_ref().is_none_or(|b| b.len() < chunk) {
            *guard = Some(PinnedHostBuffer::alloc(
                chunk.next_power_of_two().max(4096),
            )?);
        }
        let pinned = guard.as_mut().unwrap();
        for (i, part) in data.chunks(chunk).enumerate() {
            pinned.write_pod(part)?;
            dst.upload_pinned_at(&self.inner.stream, i * chunk, pinned, part.len())?;
            self.inner.stream.synchronize()?;
        }
        Ok(())
    }
}

/// Brackets a region for `nsys --capture-range=cudaProfilerApi`. No-op cost outside a profiler.
pub fn profiler_start() {
    unsafe {
        let _ = crate::ffi::loopy_cuda_profiler_start();
    }
}

pub fn profiler_stop() {
    unsafe {
        let _ = crate::ffi::loopy_cuda_profiler_stop();
    }
}
