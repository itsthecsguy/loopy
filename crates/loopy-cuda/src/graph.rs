use crate::device::CudaStream;
use crate::error::Result;
use crate::ffi;

pub struct CudaGraphExec {
    handle: u64,
}

unsafe impl Send for CudaGraphExec {}
unsafe impl Sync for CudaGraphExec {}

impl CudaGraphExec {
    #[inline]
    pub fn launch(&self, stream: &CudaStream) -> Result<()> {
        ffi::check_cuda(unsafe { ffi::loopy_cuda_graph_launch(self.handle, stream.raw()) })
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if self.handle != 0 {
            unsafe {
                let _ = ffi::loopy_cuda_graph_destroy(self.handle);
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum CudaCondType {
    If = 0,
    While = 1,
    Switch = 2,
}

#[derive(Debug, Clone, Copy)]
pub struct CudaCondHandle(u64);

impl CudaCondHandle {
    #[inline]
    pub fn raw(self) -> u64 {
        self.0
    }
}

pub struct CudaGraph {
    handle: u64,
    owned: bool,
}

unsafe impl Send for CudaGraph {}
unsafe impl Sync for CudaGraph {}

impl CudaGraph {
    pub fn create() -> Result<Self> {
        let mut handle = 0u64;
        ffi::check_cuda(unsafe { ffi::loopy_cuda_graph_create(&mut handle) })?;
        Ok(Self {
            handle,
            owned: true,
        })
    }

    #[inline]
    pub fn raw(&self) -> u64 {
        self.handle
    }

    pub fn instantiate(&self) -> Result<CudaGraphExec> {
        let mut exec = 0u64;
        ffi::check_cuda(unsafe { ffi::loopy_cuda_graph_instantiate(self.handle, &mut exec) })?;
        Ok(CudaGraphExec { handle: exec })
    }

    pub fn add_child_node(&self, child: &CudaGraph, deps: &[u64]) -> Result<u64> {
        let mut node = 0u64;
        let dep_ptr = if deps.is_empty() {
            std::ptr::null()
        } else {
            deps.as_ptr()
        };
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_graph_add_child_node(
                self.handle,
                child.handle,
                dep_ptr,
                deps.len() as u32,
                &mut node,
            )
        })?;
        Ok(node)
    }

    pub fn create_cond_handle(
        &self,
        default_val: u32,
        assign_default: bool,
    ) -> Result<CudaCondHandle> {
        let mut handle = 0u64;
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_graph_cond_handle_create(
                self.handle,
                default_val,
                u32::from(assign_default),
                &mut handle,
            )
        })?;
        Ok(CudaCondHandle(handle))
    }

    pub fn add_cond_node(
        &self,
        handle: CudaCondHandle,
        cond_type: CudaCondType,
        n_bodies: usize,
        deps: &[u64],
    ) -> Result<(u64, Vec<CudaGraph>)> {
        let mut node = 0u64;
        let mut body_raw = vec![0u64; n_bodies];
        let dep_ptr = if deps.is_empty() {
            std::ptr::null()
        } else {
            deps.as_ptr()
        };
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_graph_add_cond_node(
                self.handle,
                handle.0,
                cond_type as i32,
                n_bodies as u32,
                dep_ptr,
                deps.len() as u32,
                &mut node,
                body_raw.as_mut_ptr(),
            )
        })?;
        let bodies = body_raw
            .into_iter()
            .map(|h| CudaGraph {
                handle: h,
                owned: false,
            })
            .collect();
        Ok((node, bodies))
    }
}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        if self.owned && self.handle != 0 {
            unsafe {
                let _ = ffi::loopy_cuda_graph_destroy_raw(self.handle);
            }
        }
    }
}

pub struct GraphCapture;

impl GraphCapture {
    pub fn begin(stream: &CudaStream) -> Result<()> {
        stream.begin_capture()
    }

    pub fn end_instantiate(stream: &CudaStream) -> Result<CudaGraphExec> {
        let mut handle = 0u64;
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_graph_end_capture_instantiate(stream.raw(), &mut handle)
        })?;
        Ok(CudaGraphExec { handle })
    }

    pub fn end_raw(stream: &CudaStream) -> Result<CudaGraph> {
        let mut handle = 0u64;
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_graph_end_capture_raw(stream.raw(), &mut handle)
        })?;
        Ok(CudaGraph {
            handle,
            owned: true,
        })
    }
}
