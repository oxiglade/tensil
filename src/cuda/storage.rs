use super::*;

pub(crate) struct Allocation {
    context: Context,
    ptr: DevPtr,
    bytes: usize,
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

    pub(crate) fn upload(&mut self, data: &[u8]) -> Result<()> {
        if data.len() > self.bytes {
            return Err(Error::Invalid("CUDA upload exceeds allocation"));
        }
        if data.is_empty() {
            return Ok(());
        }
        let _current = self.context.push()?;
        let api = self.context.api;
        check(
            unsafe { (api.upload_bytes)(self.ptr, data.as_ptr().cast(), data.len()) },
            "cuMemcpyHtoD",
        )?;
        // Pageable upload can return after staging, before device completion.
        check(
            unsafe { (api.synchronize)(null_mut()) },
            "cuStreamSynchronize upload",
        )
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

pub(crate) struct CopyPlan {
    metadata: Allocation,
    stream: Handle,
    module: Handle,
    kernel: Handle,
    rank: u32,
    offset: u64,
    element_bytes: u32,
    count: u32,
    input_bytes: usize,
}

// SAFETY: The plan owns its stream and module; run requires exclusive access and fences that stream.
unsafe impl Send for CopyPlan {}

impl CopyPlan {
    pub(crate) fn new(
        shape: &[u32],
        strides: &[i64],
        offset: u64,
        element_bytes: u32,
    ) -> Result<Self> {
        let invalid = Error::Invalid("invalid CUDA copy layout");
        if shape.len() != strides.len() || !matches!(element_bytes, 1 | 4) {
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
            usize::try_from((high + 1) * i128::from(element_bytes)).map_err(|_| invalid)?;
        let mut metadata = Allocation::new(bytes.len())?;
        metadata.upload(&bytes)?;
        let mut plan = Self {
            metadata,
            stream: null_mut(),
            module: null_mut(),
            kernel: null_mut(),
            rank,
            offset,
            element_bytes,
            count,
            input_bytes,
        };
        let _current = plan.metadata.context.push()?;
        let api = plan.metadata.context.api;
        unsafe {
            check(
                (api.stream_create)(&mut plan.stream, 1),
                "cuStreamCreate copy",
            )?;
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
        &mut self,
        input: &Allocation,
        output: &mut Allocation,
        count: u32,
    ) -> Result<()> {
        let needed = count as usize * self.element_bytes as usize;
        if count > self.count || input.bytes < self.input_bytes || output.bytes < needed {
            return Err(Error::Invalid("CUDA copy exceeds layout or allocation"));
        }
        if count == 0 {
            return Ok(());
        }
        let _current = self.metadata.context.push()?;
        let api = self.metadata.context.api;
        let mut pointers = [input.ptr, output.ptr, self.metadata.ptr, self.offset];
        let mut dims = [self.rank, self.element_bytes, count];
        let [input, output, metadata, offset] =
            pointers.each_mut().map(|p| ptr::from_mut(p).cast());
        let [rank, width, count_arg] = dims.each_mut().map(|p| ptr::from_mut(p).cast());
        let mut params = [input, output, metadata, offset, rank, width, count_arg];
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
                    self.stream,
                    params.as_mut_ptr(),
                    null_mut(),
                )
            },
            "cuLaunchKernel copy",
        )?;
        check(
            unsafe { (api.synchronize)(self.stream) },
            "cuStreamSynchronize copy",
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
            if !self.stream.is_null() {
                require((api.stream_destroy)(self.stream), "cuStreamDestroy copy");
            }
        }
    }
}
