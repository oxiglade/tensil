use super::*;

pub(crate) struct Allocation {
    context: Context,
    pub(super) ptr: DevPtr,
    pub(crate) bytes: usize,
}

// SAFETY: The primary context is retained and pushed on each calling thread.
unsafe impl Send for Allocation {}

impl Allocation {
    pub(crate) fn new(bytes: usize) -> Result<Self> {
        let context = Context::retain()?;
        let _current = context.push()?;
        let mut ptr = 0;
        if bytes != 0 {
            check(
                unsafe { (context.api.alloc)(&mut ptr, bytes) },
                "cuMemAlloc",
            )?;
        }
        Ok(Self {
            context,
            ptr,
            bytes,
        })
    }

    pub(crate) fn upload(&self, data: &[u8]) -> Result<()> {
        self.upload_at(0, data)
    }

    pub(crate) fn upload_at(&self, offset: usize, data: &[u8]) -> Result<()> {
        if offset
            .checked_add(data.len())
            .is_none_or(|end| end > self.bytes)
        {
            return Err(Error::Invalid("CUDA upload exceeds allocation"));
        }
        if data.is_empty() {
            return Ok(());
        }
        let dst = self
            .ptr
            .checked_add(offset as u64)
            .ok_or(Error::Invalid("CUDA upload address overflow"))?;
        let _current = self.context.push()?;
        let api = self.context.api;
        let upload = check(
            unsafe { (api.upload_bytes)(dst, data.as_ptr().cast(), data.len()) },
            "cuMemcpyHtoD",
        );
        // Pageable upload can return after staging, before device completion.
        require(
            unsafe { (api.synchronize)(null_mut()) },
            "cuStreamSynchronize upload",
        );
        upload
    }

    pub(crate) fn download(&self, dst: &mut [u8]) -> Result<()> {
        if dst.len() > self.bytes {
            return Err(Error::Invalid("CUDA download exceeds allocation"));
        }
        if dst.is_empty() {
            return Ok(());
        }
        let _current = self.context.push()?;
        check(
            unsafe {
                (self.context.api.download_bytes)(dst.as_mut_ptr().cast(), self.ptr, dst.len())
            },
            "cuMemcpyDtoH",
        )
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        if self.ptr != 0 {
            let _current = self
                .context
                .push()
                .unwrap_or_else(|_| std::process::abort());
            require(unsafe { (self.context.api.free)(self.ptr) }, "cuMemFree");
        }
    }
}

const COPY_PTX: &CStr = ptx(concat!(include_str!("copy.ptx"), "\0"));

pub(crate) struct Workspace {
    pub(super) context: Context,
    pub(super) stream: Handle,
    #[cfg(tensil_p32_down)]
    pub(super) partials: Option<Allocation>,
    pub(super) fast: bool,
    blas: std::cell::OnceCell<Option<blas::Blas>>,
    pub(super) gated: std::cell::RefCell<Option<[Allocation; 2]>>,
    pub(super) index_status: Option<IndexStatus>,
}

pub(crate) struct IndexStatus {
    pub(super) device: Allocation,
    pub(super) host: Handle,
}

// SAFETY: The workspace owns the stream and retains its primary context.
unsafe impl Send for Workspace {}

/// A passive snapshot. `None` means no result is latched, including during initialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaStatus {
    pub card: Option<CudaCard>,
    pub compiler: Option<CudaCompilerStatus>,
    pub blas_open: Option<bool>,
}

impl CudaStatus {
    fn read(blas: &std::cell::OnceCell<Option<blas::Blas>>) -> Self {
        Self {
            card: select::latched_card(),
            compiler: nvrtc::latched_compiler(),
            blas_open: blas.get().map(Option::is_some),
        }
    }
}

impl crate::Workspace {
    /// Reads process card and compiler state and this workspace's cuBLAS state without probing.
    #[doc(hidden)]
    pub fn cuda_status(&self) -> Option<CudaStatus> {
        match &self.0 {
            crate::Queue::Cuda(ws) => Some(CudaStatus::read(&ws.blas)),
            _ => None,
        }
    }
}

#[test]
fn status_does_not_initialize_cuda() {
    const CHILD: &str = "TENSIL_TEST_CUDA_STATUS_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "cuda::storage::status_does_not_initialize_cuda"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success() && stdout.contains("test result: ok. 1 passed;"),
            "{stdout}{}",
            String::from_utf8_lossy(&out.stderr)
        );
        return;
    }
    assert_eq!(
        crate::Device::Scalar.workspace().unwrap().cuda_status(),
        None
    );
    let blas = std::cell::OnceCell::new();
    let empty = CudaStatus {
        card: None,
        compiler: None,
        blas_open: None,
    };
    assert_eq!(CudaStatus::read(&blas), empty);
    assert_eq!(CudaStatus::read(&blas), empty);
    assert!(blas.set(None).is_ok());
    assert_eq!(CudaStatus::read(&blas).blas_open, Some(false));
}

impl Workspace {
    pub(crate) fn new() -> Result<Self> {
        let context = Context::retain()?;
        let fast = cfg!(tensil_sm75_fast) && sm75_fast(context.capability()?);
        let _current = context.push()?;
        let mut stream = null_mut();
        check(
            unsafe { (context.api.stream_create)(&mut stream, 1) },
            "cuStreamCreate copy",
        )?;
        Ok(Self {
            context,
            stream,
            fast,
            #[cfg(tensil_p32_down)]
            partials: None,
            index_status: None,
            blas: Default::default(),
            gated: Default::default(),
        })
    }

    pub(super) fn reserve_blas(&mut self, bytes: usize) -> Result<()> {
        if self.blas.get().is_none() {
            let _current = self.context.push()?;
            let value = if self.fast || self.context.is_sm61()? {
                blas::Blas::open(self.stream)?
            } else {
                None
            };
            let _ = self.blas.set(value);
        }
        if let Some(b) = self.blas.get_mut().unwrap() {
            b.reserve(bytes)?;
        }
        Ok(())
    }
    pub(super) fn blas(&self) -> Option<&blas::Blas> {
        self.blas.get().and_then(Option::as_ref)
    }

    pub(super) fn blas_for(&self, matched: bool) -> Result<Option<&blas::Blas>> {
        if !self.fast {
            return Ok(self.blas());
        }
        if !matched {
            return Ok(None);
        }
        self.blas()
            .map(Some)
            .ok_or(Error::Device("sm_75 P512 requires cuBLAS 12"))
    }

    pub(crate) fn reserve_index_status(&mut self) -> Result<()> {
        if self.index_status.is_none() {
            let device = Allocation::new(size_of::<u32>())?;
            let _current = self.context.push()?;
            let mut host = null_mut();
            check(
                unsafe { (self.context.api.alloc_host)(&mut host, size_of::<u32>()) },
                "cuMemAllocHost index status",
            )?;
            self.index_status = Some(IndexStatus { device, host });
        }
        Ok(())
    }

    pub(crate) fn index_status(&self, checked: bool) -> Result<Option<&IndexStatus>> {
        checked
            .then(|| {
                self.index_status
                    .as_ref()
                    .ok_or(Error::Invalid("CUDA index status not reserved"))
            })
            .transpose()
    }

    pub(super) fn drain(&self) {
        require(
            unsafe { (self.context.api.synchronize)(self.stream) },
            "cuStreamSynchronize workspace",
        );
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        let _current = self
            .context
            .push()
            .unwrap_or_else(|_| std::process::abort());
        drop(self.blas.take());
        require(
            unsafe { (self.context.api.stream_destroy)(self.stream) },
            "cuStreamDestroy copy",
        );
        if let Some(status) = &self.index_status {
            require(
                unsafe { (self.context.api.free_host)(status.host) },
                "cuMemFreeHost index status",
            );
        }
    }
}

pub(crate) struct CopyPlan {
    metadata: Allocation,
    module: Handle,
    kernel: Handle,
    _generated: Option<Arc<BatchKernel>>,
    rank: u32,
    offset: u64,
    input_width: u32,
    output_width: u32,
    input_dtype: u32,
    output_dtype: u32,
    numeric_cast: u32,
    count: u32,
    input_bytes: usize,
    row_width: u32,
    row_stride_bytes: usize,
}

// SAFETY: The plan owns immutable metadata and its module. Each run fences its workspace stream.
unsafe impl Send for CopyPlan {}

// SAFETY: cuLaunchKernel supports concurrent launches of the same function. The plan only
// reads metadata, and each run borrows its own workspace and output until the fence completes.
unsafe impl Sync for CopyPlan {}

impl CopyPlan {
    pub(crate) fn new(
        shape: &[u32],
        strides: &[i64],
        offset: u64,
        input_dtype: u32,
        output_dtype: u32,
        numeric_cast: u32,
    ) -> Result<Self> {
        let invalid = Error::Invalid("invalid CUDA copy layout");
        let widths = [4u32, 4, 4, 2, 1];
        let input_width = *widths.get(input_dtype as usize).ok_or(invalid)?;
        let output_width = *widths.get(output_dtype as usize).ok_or(invalid)?;
        if shape.len() != strides.len()
            || numeric_cast > 1
            || (numeric_cast == 0 && input_width != output_width)
        {
            return Err(invalid);
        }
        let rank = u32::try_from(shape.len()).map_err(|_| invalid)?;
        let mut count = 1u32;
        let (mut low, mut high) = (i128::from(offset), i128::from(offset));
        let mut bytes = Vec::new();
        for (&n, &stride) in shape.iter().zip(strides).rev() {
            count = count.checked_mul(n).filter(|&n| n != 0).ok_or(invalid)?;
            let delta = i128::from(n - 1) * i128::from(stride);
            low = low.checked_add(delta.min(0)).ok_or(invalid)?;
            high = high.checked_add(delta.max(0)).ok_or(invalid)?;
            bytes.extend_from_slice(&u64::from(n).to_le_bytes());
            bytes.extend_from_slice(&stride.to_le_bytes());
        }
        if low < 0 {
            return Err(invalid);
        }
        let input_bytes =
            usize::try_from((high + 1) * i128::from(input_width)).map_err(|_| invalid)?;
        let metadata = Allocation::new(bytes.len())?;
        metadata.upload(&bytes)?;
        let mut plan = Self {
            metadata,
            module: null_mut(),
            kernel: null_mut(),
            _generated: None,
            rank,
            offset,
            input_width,
            output_width,
            input_dtype,
            output_dtype,
            numeric_cast: if input_dtype == output_dtype {
                0
            } else {
                numeric_cast
            },
            count,
            input_bytes,
            row_width: count / shape.first().copied().unwrap_or(1),
            row_stride_bytes: if shape.first().is_some_and(|&n| n > 1) {
                strides[0].max(0) as usize * input_width as usize
            } else {
                0
            },
        };
        #[cfg(tensil_cubecl)]
        if select::EXPERIMENT && !super::strided::stock() {
            let generated = super::strided::copy_kernel()?;
            plan.kernel = generated.function;
            plan._generated = Some(generated);
            return Ok(plan);
        }
        let _current = plan.metadata.context.push()?;
        let api = plan.metadata.context.api;
        unsafe {
            check(
                (api.module_load)(&mut plan.module, COPY_PTX.as_ptr().cast()),
                "cuModuleLoadData copy",
            )?;
            check(
                (api.get_function)(&mut plan.kernel, plan.module, c"strided_copy".as_ptr()),
                "cuModuleGetFunction copy",
            )?;
        }
        Ok(plan)
    }

    pub(crate) fn run(
        &self,
        ws: &mut Workspace,
        input: &Allocation,
        output: &mut Allocation,
        count: u32,
    ) -> Result<()> {
        let _current = ws.context.push()?;
        let result = unsafe { self.enqueue(ws, input, output, count) };
        ws.drain();
        result
    }

    // Requires the current workspace context and a fence before releasing device borrows.
    pub(super) unsafe fn enqueue(
        &self,
        ws: &Workspace,
        input: &Allocation,
        output: &mut Allocation,
        count: u32,
    ) -> Result<()> {
        let needed = count as usize * self.output_width as usize;
        if count > self.count || output.bytes < needed {
            return Err(Error::Invalid("CUDA copy exceeds layout or allocation"));
        }
        if count == 0 {
            return Ok(());
        }
        let unused_rows = (self.count - count) / self.row_width;
        if input.bytes < self.input_bytes - unused_rows as usize * self.row_stride_bytes {
            return Err(Error::Invalid("CUDA copy exceeds layout or allocation"));
        }
        let api = ws.context.api;
        let mut pointers = [input.ptr, output.ptr, self.metadata.ptr, self.offset];
        let mut dims = [
            self.rank,
            self.input_width,
            self.output_width,
            count,
            self.input_dtype,
            self.output_dtype,
            self.numeric_cast,
        ];
        let [input, output, metadata, offset] =
            pointers.each_mut().map(|p| ptr::from_mut(p).cast());
        let [rank, input_width, output_width, count_arg, input_dtype, output_dtype, numeric_cast] =
            dims.each_mut().map(|p| ptr::from_mut(p).cast());
        let mut params = [
            input,
            output,
            metadata,
            offset,
            rank,
            input_width,
            output_width,
            count_arg,
            input_dtype,
            output_dtype,
            numeric_cast,
        ];
        check(
            unsafe {
                (api.launch)(
                    self.kernel,
                    count.div_ceil(128),
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    ws.stream,
                    params.as_mut_ptr(),
                    null_mut(),
                )
            },
            "cuLaunchKernel copy",
        )
    }
}

impl Drop for CopyPlan {
    fn drop(&mut self) {
        let _current = self
            .metadata
            .context
            .push()
            .unwrap_or_else(|_| std::process::abort());
        let api = self.metadata.context.api;
        unsafe {
            if !self.module.is_null() {
                require((api.module_unload)(self.module), "cuModuleUnload copy");
            }
        }
    }
}
