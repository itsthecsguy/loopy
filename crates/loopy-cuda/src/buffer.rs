use std::sync::{Arc, Mutex};

use zerocopy::{FromBytes, Immutable, IntoBytes};

use crate::device::{CudaDevice, CudaStream, PendingCopy};
use crate::error::{CudaError, Result};
use crate::ffi;

/// Page-locked host storage. A queued copy retains its stream until this
/// buffer is accessed by the CPU, used on a different stream, or dropped.
pub struct PinnedHostBuffer {
    pending: Mutex<Option<PendingCopy>>,
    ptr: u64,
    len: usize,
}

unsafe impl Send for PinnedHostBuffer {}
unsafe impl Sync for PinnedHostBuffer {}

impl PinnedHostBuffer {
    pub fn alloc(bytes: usize) -> Result<Self> {
        let alloc_bytes = bytes.max(16);
        if alloc_bytes > isize::MAX as usize {
            return Err(CudaError::OutOfBounds("pinned allocation too large".into()));
        }
        let mut ptr = 0u64;
        ffi::check_cuda(unsafe { ffi::loopy_cuda_malloc_host(alloc_bytes as u64, &mut ptr) })?;
        // cudaMallocHost returns uninitialized memory. Initialize even the
        // padding, but expose only the requested logical length.
        unsafe { std::ptr::write_bytes(ptr as *mut u8, 0, alloc_bytes) };
        Ok(Self {
            pending: Mutex::default(),
            ptr,
            len: bytes,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub(crate) fn enqueue(
        &self,
        stream: &CudaStream,
        copy: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        let mut pending = self.pending.lock().unwrap();
        // Copies on one stream are ordered and share a single completion point.
        if let Some(prev) = pending.as_ref() {
            if !prev.on(stream) {
                prev.wait()?;
            }
        }
        *pending = Some(stream.enqueue_pinned(copy)?);
        Ok(())
    }

    pub fn wait(&self) -> Result<()> {
        let mut pending = self.pending.lock().unwrap();
        if let Some(copy) = pending.as_ref() {
            copy.wait()?;
            *pending = None;
        }
        Ok(())
    }

    fn try_slice(&self) -> Result<&[u8]> {
        self.wait()?;
        Ok(unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) })
    }

    fn try_mut_slice(&mut self) -> Result<&mut [u8]> {
        self.wait()?;
        Ok(unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u8, self.len) })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        self.try_slice().expect("pinned host copy failed")
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        self.try_mut_slice().expect("pinned host copy failed")
    }

    /// Raw access does not wait for, or track, transfers. Synchronize before dereferencing.
    #[inline]
    pub fn raw_ptr(&self) -> *const libc::c_void {
        self.ptr as *const libc::c_void
    }

    /// Raw access does not wait for, or track, transfers. Synchronize before dereferencing.
    #[inline]
    pub fn raw_mut_ptr(&mut self) -> *mut libc::c_void {
        self.ptr as *mut libc::c_void
    }

    pub fn write_pod<T: IntoBytes + Immutable>(&mut self, slice: &[T]) -> Result<usize> {
        let bytes = std::mem::size_of_val(slice);
        if bytes > self.len {
            return Err(CudaError::OutOfBounds(format!(
                "pinned write {bytes} bytes exceeds buffer {}",
                self.len
            )));
        }
        self.try_mut_slice()?[..bytes].copy_from_slice(slice.as_bytes());
        Ok(bytes)
    }

    pub fn read_pod<T: Copy + FromBytes>(&self) -> Result<T> {
        let bytes = std::mem::size_of::<T>();
        if bytes > self.len {
            return Err(CudaError::OutOfBounds(format!(
                "pinned read {bytes} bytes exceeds buffer {}",
                self.len
            )));
        }
        Ok(T::read_from_bytes(&self.try_slice()?[..bytes]).expect("checked POD size"))
    }

    pub fn read_pod_vec<T: Copy + FromBytes + IntoBytes>(&self, count: usize) -> Result<Vec<T>> {
        let bytes = count
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| CudaError::OutOfBounds(format!("pinned read overflow count={count}")))?;
        if bytes > self.len {
            return Err(CudaError::OutOfBounds(format!(
                "pinned read {bytes} bytes exceeds buffer {}",
                self.len
            )));
        }
        let mut out = T::new_vec_zeroed(count).expect("checked POD allocation");
        out.as_mut_bytes()
            .copy_from_slice(&self.try_slice()?[..bytes]);
        Ok(out)
    }
}

impl Drop for PinnedHostBuffer {
    fn drop(&mut self) {
        // A failed wait cannot prove it is safe to free the DMA target.
        if self.ptr != 0 && self.wait().is_ok() {
            unsafe {
                let _ = ffi::loopy_cuda_free_host(self.ptr);
            }
        }
    }
}

pub struct CudaBuffer {
    device: CudaDevice,
    dev_ptr: u64,
    len: usize,
    alloc_bytes: usize,
}

unsafe impl Send for CudaBuffer {}
unsafe impl Sync for CudaBuffer {}

impl CudaBuffer {
    pub fn alloc_uninit(device: CudaDevice, bytes: usize) -> Result<Arc<Self>> {
        let alloc_bytes = bytes
            .max(16)
            .checked_next_multiple_of(16)
            .ok_or_else(|| CudaError::OutOfBounds("device allocation overflow".into()))?;
        let mut dev_ptr = 0u64;
        ffi::check_cuda(unsafe { ffi::loopy_cuda_malloc(alloc_bytes as u64, &mut dev_ptr) })?;
        device.add_allocated(alloc_bytes as u64);
        Ok(Arc::new(Self {
            device,
            dev_ptr,
            len: bytes,
            alloc_bytes,
        }))
    }

    #[inline]
    pub fn dev_ptr(&self) -> u64 {
        self.dev_ptr
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn full_view(self: &Arc<Self>) -> CudaBufferView {
        CudaBufferView {
            buffer: Arc::clone(self),
            offset: 0,
            len: self.len,
        }
    }

    pub fn view(self: &Arc<Self>, offset: usize, len: usize) -> Result<CudaBufferView> {
        let end = offset.checked_add(len).ok_or_else(|| {
            CudaError::OutOfBounds(format!("buffer view overflow {offset} + {len}"))
        })?;
        if end > self.len {
            return Err(CudaError::OutOfBounds(format!(
                "buffer view {offset}..{end} exceeds length {}",
                self.len
            )));
        }
        Ok(CudaBufferView {
            buffer: Arc::clone(self),
            offset,
            len,
        })
    }

    pub fn zero_async(&self, stream: &CudaStream) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_memset_async(self.dev_ptr, 0, self.alloc_bytes as u64, stream.raw())
        })
    }

    pub fn copy_d2d_async(
        &self,
        dst_offset: usize,
        src_dev_ptr: u64,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let end = dst_offset.checked_add(bytes).ok_or_else(|| {
            CudaError::OutOfBounds(format!("d2d overflow {dst_offset} + {bytes}"))
        })?;
        if end > self.len {
            return Err(CudaError::OutOfBounds(format!(
                "d2d copy {dst_offset}..{end} exceeds length {}",
                self.len
            )));
        }
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_memcpy_d2d(
                self.dev_ptr + dst_offset as u64,
                src_dev_ptr,
                bytes as u64,
                stream.raw(),
            )
        })
    }

    pub fn upload_async(&self, stream: &CudaStream, data: &[u8]) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        if data.len() > self.len {
            return Err(CudaError::OutOfBounds(format!(
                "upload {} bytes exceeds buffer {}",
                data.len(),
                self.len
            )));
        }
        stream.upload_owned(self.dev_ptr, data)
    }

    pub fn upload_sync(&self, stream: &CudaStream, data: &[u8]) -> Result<()> {
        if data.len() > self.len {
            return Err(CudaError::OutOfBounds(format!(
                "upload {} bytes exceeds buffer {}",
                data.len(),
                self.len
            )));
        }
        if data.is_empty() {
            return stream.synchronize();
        }
        stream.copy_sync(|| {
            ffi::check_cuda(unsafe {
                ffi::loopy_cuda_memcpy_h2d(
                    self.dev_ptr,
                    data.as_ptr().cast(),
                    data.len() as u64,
                    stream.raw(),
                )
            })
        })
    }

    pub fn download_sync(&self, stream: &CudaStream, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        if dst.len() > self.len {
            return Err(CudaError::OutOfBounds(format!(
                "download {} bytes exceeds buffer {}",
                dst.len(),
                self.len
            )));
        }
        stream.copy_sync(|| {
            ffi::check_cuda(unsafe {
                ffi::loopy_cuda_memcpy_d2h(
                    dst.as_mut_ptr().cast(),
                    self.dev_ptr,
                    dst.len() as u64,
                    stream.raw(),
                )
            })
        })
    }

    pub fn upload_pod_async<T: IntoBytes + Immutable>(
        &self,
        stream: &CudaStream,
        slice: &[T],
    ) -> Result<()> {
        self.upload_async(stream, slice.as_bytes())
    }

    pub fn upload_from_pinned_async(
        &self,
        stream: &CudaStream,
        pinned: &PinnedHostBuffer,
        bytes: usize,
    ) -> Result<()> {
        self.upload_pinned_at(stream, 0, pinned, bytes)
    }

    pub(crate) fn upload_pinned_at(
        &self,
        stream: &CudaStream,
        offset: usize,
        pinned: &PinnedHostBuffer,
        bytes: usize,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        if offset.checked_add(bytes).is_none_or(|end| end > self.len) || bytes > pinned.len() {
            return Err(CudaError::OutOfBounds(format!(
                "pinned H2D {bytes} bytes at {offset} exceeds dev={} or host={}",
                self.len,
                pinned.len()
            )));
        }
        pinned.enqueue(stream, || {
            ffi::check_cuda(unsafe {
                ffi::loopy_cuda_memcpy_h2d(
                    self.dev_ptr + offset as u64,
                    pinned.raw_ptr(),
                    bytes as u64,
                    stream.raw(),
                )
            })
        })
    }

    pub fn download_to_pinned_async(
        &self,
        stream: &CudaStream,
        pinned: &mut PinnedHostBuffer,
        bytes: usize,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        if bytes > self.len || bytes > pinned.len() {
            return Err(CudaError::OutOfBounds(format!(
                "pinned D2H {bytes} bytes exceeds dev={} or host={}",
                self.len,
                pinned.len()
            )));
        }
        let dst = pinned.raw_mut_ptr();
        pinned.enqueue(stream, || {
            ffi::check_cuda(unsafe {
                ffi::loopy_cuda_memcpy_d2h(dst, self.dev_ptr, bytes as u64, stream.raw())
            })
        })
    }

    fn read_words<T: Copy + FromBytes + IntoBytes>(
        &self,
        stream: &CudaStream,
        count: usize,
    ) -> Result<Vec<T>> {
        if count > self.len / std::mem::size_of::<T>() {
            return Err(CudaError::OutOfBounds(format!(
                "read {count} words exceeds buffer {}",
                self.len
            )));
        }
        let mut out = T::new_vec_zeroed(count).expect("checked POD allocation");
        self.download_sync(stream, out.as_mut_bytes())?;
        Ok(out)
    }

    pub fn read_f32(&self, stream: &CudaStream, count: usize) -> Result<Vec<f32>> {
        self.read_words(stream, count)
    }

    pub fn read_u32(&self, stream: &CudaStream, count: usize) -> Result<Vec<u32>> {
        self.read_words(stream, count)
    }

    pub fn read_pod<T: Copy + FromBytes + IntoBytes>(&self, stream: &CudaStream) -> Result<T> {
        let mut val = T::new_zeroed();
        self.download_sync(stream, val.as_mut_bytes())?;
        Ok(val)
    }
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        if self.dev_ptr != 0 {
            unsafe {
                let _ = ffi::loopy_cuda_free(self.dev_ptr);
            }
            self.device.sub_allocated(self.alloc_bytes as u64);
        }
    }
}

#[derive(Clone)]
pub struct CudaBufferView {
    pub buffer: Arc<CudaBuffer>,
    pub offset: usize,
    pub len: usize,
}

impl std::fmt::Debug for CudaBufferView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaBufferView")
            .field("dev_ptr", &self.dev_ptr())
            .field("offset", &self.offset)
            .field("len", &self.len)
            .finish()
    }
}

impl CudaBufferView {
    fn validate(&self) -> Result<()> {
        if self
            .offset
            .checked_add(self.len)
            .is_none_or(|end| end > self.buffer.len())
        {
            return Err(CudaError::OutOfBounds("invalid CUDA buffer view".into()));
        }
        Ok(())
    }

    #[inline]
    pub fn dev_ptr(&self) -> u64 {
        self.validate().expect("invalid CUDA buffer view");
        self.buffer.dev_ptr() + self.offset as u64
    }

    pub fn zero_async(&self, stream: &CudaStream) -> Result<()> {
        self.validate()?;
        if self.len == 0 {
            return Ok(());
        }
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_memset_async(self.dev_ptr(), 0, self.len as u64, stream.raw())
        })
    }

    pub fn copy_d2d_async(
        &self,
        dst_offset: usize,
        src_dev_ptr: u64,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        self.validate()?;
        if bytes == 0 {
            return Ok(());
        }
        let end = dst_offset.checked_add(bytes).ok_or_else(|| {
            CudaError::OutOfBounds(format!("view d2d overflow {dst_offset} + {bytes}"))
        })?;
        if end > self.len {
            return Err(CudaError::OutOfBounds(format!(
                "view d2d copy {dst_offset}..{end} exceeds view len {}",
                self.len
            )));
        }
        self.buffer
            .copy_d2d_async(self.offset + dst_offset, src_dev_ptr, bytes, stream)
    }

    pub fn slice(&self, rel_off: usize, len: usize) -> Result<Self> {
        self.validate()?;
        let end = rel_off.checked_add(len).ok_or_else(|| {
            CudaError::OutOfBounds(format!("view slice overflow {rel_off} + {len}"))
        })?;
        if end > self.len {
            return Err(CudaError::OutOfBounds(format!(
                "view slice {rel_off}..{end} exceeds view len {}",
                self.len
            )));
        }
        Ok(Self {
            buffer: Arc::clone(&self.buffer),
            offset: self.offset + rel_off,
            len,
        })
    }
}

/// Page-locked, device-mapped alias of existing read-only host memory, such as a table inside
/// an mmap'd GGUF file. Pinning keeps the pages resident and lets kernels read them zero-copy.
pub struct HostRegistration {
    ptr: usize,
    dev_ptr: u64,
    len: usize,
}

unsafe impl Send for HostRegistration {}
unsafe impl Sync for HostRegistration {}

impl HostRegistration {
    /// Registers `[ptr, ptr + len)` read-only.
    ///
    /// # Safety
    /// The memory must stay mapped and unmodified until this value is dropped.
    pub unsafe fn register_readonly(ptr: *const u8, len: usize) -> Result<Self> {
        let mut dev_ptr = 0u64;
        ffi::check_cuda(ffi::loopy_cuda_host_register_readonly(
            ptr as *const libc::c_void,
            len as u64,
            &mut dev_ptr,
        ))?;
        Ok(Self {
            ptr: ptr as usize,
            dev_ptr,
            len,
        })
    }

    /// Device address aliasing the first registered byte.
    pub fn dev_ptr(&self) -> u64 {
        self.dev_ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for HostRegistration {
    fn drop(&mut self) {
        unsafe {
            let _ = ffi::loopy_cuda_host_unregister(self.ptr as *const libc::c_void);
        }
    }
}
