use std::any::Any;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Arc;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLAllocation, MTLCommandQueue, MTLCreateSystemDefaultDevice, MTLDevice, MTLResidencySet,
    MTLResidencySetDescriptor, MTLResourceOptions,
};

use crate::buffer::MetalBuffer;
use crate::error::MetalError;

#[derive(Clone)]
pub struct MetalDevice {
    raw: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    name: String,
    max_buffer_length: usize,
    recommended_max_working_set: usize,
    page_size: usize,
}

unsafe impl Send for MetalDevice {}
unsafe impl Sync for MetalDevice {}

impl std::fmt::Debug for MetalDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalDevice")
            .field("name", &self.name)
            .field("max_buffer_length", &self.max_buffer_length)
            .field("recommended_max_working_set", &self.recommended_max_working_set)
            .field("page_size", &self.page_size)
            .finish()
    }
}

impl MetalDevice {
    pub fn system_default() -> Result<Self, MetalError> {
        let raw = MTLCreateSystemDefaultDevice().ok_or(MetalError::NoDevice)?;
        let queue = raw
            .newCommandQueueWithMaxCommandBufferCount(64)
            .or_else(|| raw.newCommandQueue())
            .ok_or(MetalError::CommandQueueCreation)?;
        let name = raw.name().to_string();
        let max_buffer_length = raw.maxBufferLength() as usize;
        let recommended_max_working_set = raw.recommendedMaxWorkingSetSize() as usize;
        let raw_ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let page_size = if raw_ps > 0 { raw_ps as usize } else { 16384 };
        Ok(Self {
            raw,
            queue,
            name,
            max_buffer_length,
            recommended_max_working_set,
            page_size,
        })
    }

    #[inline]
    pub fn raw(&self) -> &ProtocolObject<dyn MTLDevice> {
        &self.raw
    }

    #[inline]
    pub fn queue(&self) -> &ProtocolObject<dyn MTLCommandQueue> {
        &self.queue
    }

    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[inline]
    pub fn max_buffer_length(&self) -> usize {
        self.max_buffer_length
    }

    #[inline]
    pub fn recommended_max_working_set_size(&self) -> usize {
        self.recommended_max_working_set
    }

    #[inline]
    pub fn page_size(&self) -> usize {
        self.page_size
    }

    pub fn alloc_shared(&self, size: usize, label: Option<&str>) -> Result<Arc<MetalBuffer>, MetalError> {
        let alloc_size = size.max(16);
        let opts = MTLResourceOptions::StorageModeShared;
        let raw = self
            .raw
            .newBufferWithLength_options(alloc_size, opts)
            .ok_or(MetalError::BufferAllocation { size: alloc_size })?;
        let buf = Arc::new(MetalBuffer::new(raw, size, true, false, None));
        if let Some(l) = label {
            buf.set_label(l);
        }
        Ok(buf)
    }

    pub fn alloc_shared_zeroed(
        &self,
        size: usize,
        label: Option<&str>,
    ) -> Result<Arc<MetalBuffer>, MetalError> {
        let buf = self.alloc_shared(size, label)?;
        buf.zero();
        Ok(buf)
    }

    pub fn alloc_shared_init<T: zerocopy::IntoBytes + zerocopy::Immutable>(
        &self,
        data: &[T],
        label: Option<&str>,
    ) -> Result<Arc<MetalBuffer>, MetalError> {
        let byte_len = std::mem::size_of_val(data);
        if byte_len == 0 {
            return self.alloc_shared_zeroed(16, label);
        }
        let opts = MTLResourceOptions::StorageModeShared;
        let ptr = NonNull::new(data.as_ptr() as *mut c_void).unwrap();
        let raw = unsafe { self.raw.newBufferWithBytes_length_options(ptr, byte_len, opts) }
            .ok_or(MetalError::BufferAllocation { size: byte_len })?;
        let buf = Arc::new(MetalBuffer::new(raw, byte_len, true, false, None));
        if let Some(l) = label {
            buf.set_label(l);
        }
        Ok(buf)
    }

    pub fn alloc_private(&self, size: usize, label: Option<&str>) -> Result<Arc<MetalBuffer>, MetalError> {
        let alloc_size = size.max(16);
        let opts = MTLResourceOptions::StorageModePrivate;
        let raw = self
            .raw
            .newBufferWithLength_options(alloc_size, opts)
            .ok_or(MetalError::BufferAllocation { size: alloc_size })?;
        let buf = Arc::new(MetalBuffer::new(raw, size, false, false, None));
        if let Some(l) = label {
            buf.set_label(l);
        }
        Ok(buf)
    }

    /// Wrap an already page-aligned external memory region (e.g. `mmap`) with zero copy via
    /// `newBufferWithBytesNoCopy`. The `owner` keeps the backing memory alive for the buffer's lifetime.
    ///
    /// # Safety
    /// `ptr..ptr + len` must remain valid and immutable (for weights) until all GPU buffers referencing it drop.
    pub unsafe fn wrap_bytes_nocopy_raw(
        &self,
        ptr: *const u8,
        len: usize,
        owner: Option<Arc<dyn Any + Send + Sync>>,
        label: Option<&str>,
    ) -> Result<Arc<MetalBuffer>, MetalError> {
        let addr = ptr as usize;
        if !addr.is_multiple_of(self.page_size) {
            return Err(MetalError::Alignment {
                addr,
                page_size: self.page_size,
            });
        }
        let nn = NonNull::new(ptr as *mut c_void).ok_or(MetalError::Alignment {
            addr,
            page_size: self.page_size,
        })?;
        let mapped_len = len.max(self.page_size).checked_next_multiple_of(self.page_size)
            .ok_or(MetalError::BufferAllocation { size: len })?;
        let opts = MTLResourceOptions::StorageModeShared;
        let raw = self
            .raw
            .newBufferWithBytesNoCopy_length_options_deallocator(nn, mapped_len, opts, None)
            .ok_or(MetalError::BufferAllocation { size: mapped_len })?;
        let buf = Arc::new(MetalBuffer::new(raw, len, true, true, owner));
        if let Some(l) = label {
            buf.set_label(l);
        }
        Ok(buf)
    }

    pub fn new_residency_set(
        &self,
        initial_capacity: usize,
        label: Option<&str>,
    ) -> Result<ResidencySet, MetalError> {
        let desc = MTLResidencySetDescriptor::new();
        unsafe {
            desc.setInitialCapacity(initial_capacity);
        }
        if let Some(l) = label {
            let s = NSString::from_str(l);
            desc.setLabel(Some(&s));
        }
        let raw = self
            .raw
            .newResidencySetWithDescriptor_error(&desc)
            .map_err(|e| MetalError::ResidencySet {
                message: e.localizedDescription().to_string(),
            })?;
        Ok(ResidencySet { raw: Some(raw) })
    }

    /// `new_residency_set`, or an empty set whose methods do nothing when the device cannot
    /// create one (the paravirtual GPU of a macOS VM returns an error).
    pub fn new_residency_set_or_null(&self, initial_capacity: usize, label: Option<&str>) -> ResidencySet {
        match self.new_residency_set(initial_capacity, label) {
            Ok(set) => set,
            Err(e) => {
                static WARNED: std::sync::Once = std::sync::Once::new();
                WARNED.call_once(|| eprintln!("[loopy] residency sets unavailable ({e}), running without"));
                ResidencySet { raw: None }
            }
        }
    }

    pub fn attach_residency_set(&self, set: &ResidencySet) {
        if let Some(raw) = set.raw() {
            self.queue.addResidencySet(raw);
        }
    }

    pub fn detach_residency_set(&self, set: &ResidencySet) {
        if let Some(raw) = set.raw() {
            self.queue.removeResidencySet(raw);
        }
    }
}

/// Wrapper around `MTLResidencySet` (macOS 15+) to pin model weight buffers in unified memory.
/// A set from `new_residency_set_or_null` may be empty: then every method is a no-op.
#[derive(Clone)]
pub struct ResidencySet {
    raw: Option<Retained<ProtocolObject<dyn MTLResidencySet>>>,
}

unsafe impl Send for ResidencySet {}
unsafe impl Sync for ResidencySet {}

impl ResidencySet {
    #[inline]
    pub fn raw(&self) -> Option<&ProtocolObject<dyn MTLResidencySet>> {
        self.raw.as_deref()
    }

    pub fn add_buffer(&self, buffer: &MetalBuffer) {
        if let Some(raw) = &self.raw {
            raw.addAllocation(buffer.as_allocation());
        }
    }

    pub fn add_buffers<'a>(&self, buffers: impl IntoIterator<Item = &'a MetalBuffer>) {
        let Some(raw) = &self.raw else { return };
        let mut ptrs: Vec<NonNull<ProtocolObject<dyn MTLAllocation>>> = buffers
            .into_iter()
            .map(|b| NonNull::from(b.as_allocation()))
            .collect();
        if !ptrs.is_empty() {
            unsafe {
                raw.addAllocations_count(NonNull::new_unchecked(ptrs.as_mut_ptr()), ptrs.len());
            }
        }
    }

    pub fn commit(&self) {
        if let Some(raw) = &self.raw {
            raw.commit();
        }
    }

    pub fn request_residency(&self) {
        if let Some(raw) = &self.raw {
            raw.requestResidency();
        }
    }

    pub fn commit_and_pin(&self) {
        if let Some(raw) = &self.raw {
            raw.commit();
            raw.requestResidency();
        }
    }

    pub fn end_residency(&self) {
        if let Some(raw) = &self.raw {
            raw.endResidency();
        }
    }

    pub fn allocated_size(&self) -> u64 {
        self.raw.as_ref().map_or(0, |raw| raw.allocatedSize())
    }

    pub fn allocation_count(&self) -> usize {
        self.raw.as_ref().map_or(0, |raw| raw.allocationCount())
    }
}
