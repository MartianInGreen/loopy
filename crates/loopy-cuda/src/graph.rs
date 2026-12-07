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

pub struct GraphCapture;

impl GraphCapture {
    pub fn begin(stream: &CudaStream) -> Result<()> {
        ffi::check_cuda(unsafe { ffi::loopy_cuda_graph_begin_capture(stream.raw()) })
    }

    pub fn end_instantiate(stream: &CudaStream) -> Result<CudaGraphExec> {
        let mut handle = 0u64;
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_graph_end_capture_instantiate(stream.raw(), &mut handle)
        })?;
        Ok(CudaGraphExec { handle })
    }
}
