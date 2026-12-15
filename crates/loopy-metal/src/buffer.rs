use std::any::Any;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use zerocopy::{FromBytes, Immutable, IntoBytes};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{MTLAllocation, MTLBuffer, MTLResource};

use crate::device::MetalDevice;
use crate::error::MetalError;

#[inline]
pub fn align_up(val: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    val.checked_next_multiple_of(align).expect("alignment overflow")
}

#[inline]
pub fn align_down(val: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    val & !(align - 1)
}

/// Safe wrapper around an `MTLBuffer` that optionally retains a backing owner (e.g., an `Mmap`)
/// so `newBufferWithBytesNoCopy` mappings never outlive their underlying memory.
pub struct MetalBuffer {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    len: usize,
    is_shared: bool,
    read_only: bool,
    cpu_access: Mutex<()>,
    _owner: Option<Arc<dyn Any + Send + Sync>>,
}

unsafe impl Send for MetalBuffer {}
unsafe impl Sync for MetalBuffer {}

impl std::fmt::Debug for MetalBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalBuffer")
            .field("len", &self.len)
            .field("is_shared", &self.is_shared)
            .finish()
    }
}

impl MetalBuffer {
    pub(crate) fn new(
        raw: Retained<ProtocolObject<dyn MTLBuffer>>,
        len: usize,
        is_shared: bool,
        read_only: bool,
        owner: Option<Arc<dyn Any + Send + Sync>>,
    ) -> Self {
        Self {
            raw,
            len,
            is_shared,
            read_only,
            cpu_access: Mutex::new(()),
            _owner: owner,
        }
    }

    pub fn set_label(&self, label: &str) {
        let s = NSString::from_str(label);
        self.raw.setLabel(Some(&s));
    }

    #[inline]
    pub fn raw(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.raw
    }

    #[inline]
    pub fn as_allocation(&self) -> &ProtocolObject<dyn MTLAllocation> {
        ProtocolObject::from_ref(&*self.raw)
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
    pub fn is_shared(&self) -> bool {
        self.is_shared
    }

    #[inline]
    pub fn gpu_address(&self) -> u64 {
        self.raw.gpuAddress()
    }

    pub fn contents_ptr(&self) -> *mut u8 {
        assert!(self.is_shared, "cannot access CPU pointer on private MTLBuffer");
        self.raw.contents().as_ptr().cast::<u8>()
    }

    /// View contents as a typed slice.
    ///
    /// # Safety
    /// The caller must prevent all CPU and GPU writes for the lifetime of the slice.
    pub unsafe fn as_slice<T: Copy + FromBytes>(&self) -> &[T] {
        let ptr = self.contents_ptr().cast::<T>();
        assert!(ptr.is_aligned());
        std::slice::from_raw_parts(ptr, self.len / std::mem::size_of::<T>())
    }

    /// View contents as a mutable typed slice.
    ///
    /// # Safety
    /// The caller must ensure exclusive CPU and GPU access for the lifetime of the slice.
    pub unsafe fn as_mut_slice<T: Copy + FromBytes + IntoBytes>(&mut self) -> &mut [T] {
        assert!(!self.read_only, "cannot modify a read-only mapping");
        let ptr = self.contents_ptr().cast::<T>();
        assert!(ptr.is_aligned());
        std::slice::from_raw_parts_mut(ptr, self.len / std::mem::size_of::<T>())
    }

    /// Finish GPU writes before reading shared storage.
    pub fn read_vec<T: Copy + FromBytes + IntoBytes>(&self, count: usize) -> Vec<T> {
        let bytes = count.checked_mul(std::mem::size_of::<T>()).expect("read size overflow");
        assert!(bytes <= self.len);
        let mut out = T::new_vec_zeroed(count).expect("checked POD allocation");
        let _access = self.cpu_access.lock().unwrap();
        // Copy bytes into aligned storage even when the source has lesser alignment.
        let src = unsafe { std::slice::from_raw_parts(self.contents_ptr(), bytes) };
        out.as_mut_bytes().copy_from_slice(src);
        out
    }

    /// Finish GPU accesses before writing shared storage.
    pub fn write_slice<T: IntoBytes + Immutable>(&self, offset_bytes: usize, data: &[T]) {
        assert!(!self.read_only, "cannot modify a read-only mapping");
        let bytes = data.as_bytes();
        assert!(offset_bytes.checked_add(bytes.len()).is_some_and(|end| end <= self.len));
        let _access = self.cpu_access.lock().unwrap();
        unsafe {
            let dst = self.contents_ptr().add(offset_bytes);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
        }
    }

    pub fn zero(&self) {
        if self.is_shared && self.len > 0 {
            assert!(!self.read_only, "cannot modify a read-only mapping");
            let _access = self.cpu_access.lock().unwrap();
            unsafe { std::ptr::write_bytes(self.contents_ptr(), 0, self.len) };
        }
    }

    pub fn view(self: &Arc<Self>, offset: usize, len: usize) -> BufferView {
        assert!(offset.checked_add(len).is_some_and(|end| end <= self.len));
        BufferView {
            buffer: Arc::clone(self),
            offset,
            len,
        }
    }

    pub fn full_view(self: &Arc<Self>) -> BufferView {
        BufferView {
            buffer: Arc::clone(self),
            offset: 0,
            len: self.len,
        }
    }
}

/// Non-owning offset view into an `Arc<MetalBuffer>`.
#[derive(Clone, Debug)]
pub struct BufferView {
    pub buffer: Arc<MetalBuffer>,
    pub offset: usize,
    pub len: usize,
}

impl BufferView {
    pub fn slice(&self, rel_offset: usize, len: usize) -> Self {
        assert!(rel_offset.checked_add(len).is_some_and(|end| end <= self.len));
        let start = self.offset.checked_add(rel_offset).expect("view offset overflow");
        self.buffer.view(start, len)
    }
}

/// Page-cache hint for a read-only file mapping.
#[derive(Clone, Copy, Debug)]
pub enum MmapAdvice {
    /// Start reading the range in the background (`MADV_WILLNEED`).
    WillNeed,
    /// Random access: no readahead around faults (`MADV_RANDOM`).
    Random,
}

/// `madvise` on the pages covering `ptr..ptr + len`. Advice only: errors are ignored.
///
/// # Safety
/// The range must lie inside one live mapping.
pub unsafe fn mmap_advise(ptr: *const u8, len: usize, advice: MmapAdvice) {
    let page = 16384usize;
    let start = align_down(ptr as usize, page);
    let end = align_up(ptr as usize + len, page);
    let adv = match advice {
        MmapAdvice::WillNeed => libc::MADV_WILLNEED,
        MmapAdvice::Random => libc::MADV_RANDOM,
    };
    let _ = libc::madvise(start as *mut libc::c_void, end - start, adv);
}

/// Zero-copy page-aligned `mmap` backing manager that handles files both smaller and larger than
/// `device.maxBufferLength()`.
#[derive(Debug)]
pub struct MmapWeightBacking {
    device: MetalDevice,
    base_ptr: NonNull<u8>,
    total_len: usize,
    page_size: usize,
    max_buf_len: usize,
    owner: Arc<dyn Any + Send + Sync>,
    chunks: Vec<MappedChunk>,
}

#[derive(Debug)]
struct MappedChunk {
    start_offset: usize,
    byte_len: usize,
    buffer: Arc<MetalBuffer>,
}

unsafe impl Send for MmapWeightBacking {}
unsafe impl Sync for MmapWeightBacking {}

/// Upper bound on one no-copy weight buffer; the mapping stays one page under it. The paravirtual
/// GPU of a macOS VM reports an 8 GiB `maxBufferLength`, but a no-copy buffer of exactly that size
/// reads as zeros in a kernel there.
const MAX_NOCOPY_CHUNK: usize = 8 << 30;

impl MmapWeightBacking {
    /// Wrap a page-aligned `mmap` region starting at `base_ptr` (`total_len` bytes).
    /// If `total_len` fits `max_buffer_length` and `MAX_NOCOPY_CHUNK`, maps the entire region as one `MetalBuffer`.
    /// Otherwise, maps page-aligned windows on demand via view_range.
    ///
    /// # Safety
    /// The owner must keep this immutable, page-backed range mapped for its entire lifetime.
    pub unsafe fn new(
        device: MetalDevice,
        base_ptr: *const u8,
        total_len: usize,
        owner: Arc<dyn Any + Send + Sync>,
        label: Option<&str>,
    ) -> Result<Self, MetalError> {
        let page = device.page_size();
        let max_buf_len = align_down(device.max_buffer_length().min(MAX_NOCOPY_CHUNK), page).saturating_sub(page);
        Self::new_with_max_buf(device, base_ptr, total_len, max_buf_len, owner, label)
    }

    #[doc(hidden)]
    /// # Safety
    /// The same mapping and ownership requirements as in Self::new apply.
    pub unsafe fn new_with_max_buf(
        device: MetalDevice,
        base_ptr: *const u8,
        total_len: usize,
        max_buf_len: usize,
        owner: Arc<dyn Any + Send + Sync>,
        label: Option<&str>,
    ) -> Result<Self, MetalError> {
        let page_size = device.page_size();
        let addr = base_ptr as usize;
        if !addr.is_multiple_of(page_size) {
            return Err(MetalError::Alignment { addr, page_size });
        }
        let non_null = NonNull::new(base_ptr as *mut u8).ok_or(MetalError::Alignment { addr, page_size })?;
        let max_buf_len = align_down(max_buf_len.max(page_size), page_size);
        let mut backing = Self {
            device,
            base_ptr: non_null,
            total_len,
            page_size,
            max_buf_len,
            owner,
            chunks: Vec::new(),
        };

        if total_len > 0 && total_len <= max_buf_len {
            let buf = unsafe {
                backing.device.wrap_bytes_nocopy_raw(
                    non_null.as_ptr(),
                    total_len,
                    Some(Arc::clone(&backing.owner)),
                    label,
                )?
            };
            backing.chunks.push(MappedChunk {
                start_offset: 0,
                byte_len: total_len,
                buffer: buf,
            });
        }
        Ok(backing)
    }

    /// Maps chunks that cover the byte ranges in `spans` and share at most a boundary page, so
    /// `view_range` finds every span in one of them and never adds a window that overlaps another
    /// buffer by a whole tensor. Does nothing when the region is already one buffer.
    pub fn map_spans(&mut self, spans: &[(usize, usize)]) -> Result<(), MetalError> {
        if !self.chunks.is_empty() {
            return Ok(());
        }
        let page = self.page_size;
        let mut spans: Vec<(usize, usize)> = spans.iter().copied().filter(|&(s, e)| s < e).collect();
        spans.sort_unstable();
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for (s, e) in spans {
            if e > self.total_len {
                return Err(MetalError::RangeOutOfBounds {
                    offset: s,
                    end: e,
                    total_len: self.total_len,
                    max_buffer_len: self.max_buf_len,
                });
            }
            match ranges.last_mut() {
                Some((cs, ce)) if align_up(e, page) - align_down(*cs, page) <= self.max_buf_len => {
                    *ce = (*ce).max(e);
                }
                _ => ranges.push((s, e)),
            }
        }
        for (i, (s, e)) in ranges.into_iter().enumerate() {
            let start = align_down(s, page);
            let len = align_up(e, page).min(self.total_len) - start;
            let label = format!("loopy_mmap_span_{i}");
            // Safety: the mapping is read-only and lives as long as `owner`.
            let buffer = unsafe {
                self.device.wrap_bytes_nocopy_raw(
                    self.base_ptr.as_ptr().add(start),
                    len,
                    Some(Arc::clone(&self.owner)),
                    Some(&label),
                )?
            };
            self.chunks.push(MappedChunk { start_offset: start, byte_len: len, buffer });
        }
        Ok(())
    }

    /// Return a `BufferView` for `[abs_offset .. abs_offset + len)` with zero copy.
    /// Automatically creates a page-aligned `MetalBuffer` chunk if the file exceeded `maxBufferLength`.
    pub fn view_range(&mut self, abs_offset: usize, len: usize) -> Result<BufferView, MetalError> {
        let end = abs_offset.checked_add(len).ok_or(MetalError::RangeOutOfBounds {
            offset: abs_offset,
            end: usize::MAX,
            total_len: self.total_len,
            max_buffer_len: self.max_buf_len,
        })?;
        if end > self.total_len {
            return Err(MetalError::RangeOutOfBounds {
                offset: abs_offset,
                end,
                total_len: self.total_len,
                max_buffer_len: self.max_buf_len,
            });
        }

        for chunk in &self.chunks {
            if abs_offset >= chunk.start_offset && end <= chunk.start_offset + chunk.byte_len {
                return Ok(BufferView {
                    buffer: Arc::clone(&chunk.buffer),
                    offset: abs_offset - chunk.start_offset,
                    len,
                });
            }
        }

        let start_page = align_down(abs_offset, self.page_size);
        let needed_len = align_up(end - start_page, self.page_size);
        if needed_len > self.max_buf_len {
            return Err(MetalError::RangeOutOfBounds {
                offset: abs_offset,
                end,
                total_len: self.total_len,
                max_buffer_len: self.max_buf_len,
            });
        }

        let chunk_len = (self.total_len - start_page).min(self.max_buf_len);
        let ptr = unsafe { self.base_ptr.as_ptr().add(start_page) };
        let label = format!("loopy_mmap_chunk_{start_page}");
        let buf = unsafe {
            self.device.wrap_bytes_nocopy_raw(
                ptr,
                chunk_len,
                Some(Arc::clone(&self.owner)),
                Some(&label),
            )?
        };
        self.chunks.push(MappedChunk {
            start_offset: start_page,
            byte_len: chunk_len,
            buffer: Arc::clone(&buf),
        });
        Ok(BufferView {
            buffer: buf,
            offset: abs_offset - start_page,
            len,
        })
    }

    pub fn buffers(&self) -> Vec<Arc<MetalBuffer>> {
        self.chunks.iter().map(|c| Arc::clone(&c.buffer)).collect()
    }

    pub fn total_len(&self) -> usize {
        self.total_len
    }
}
