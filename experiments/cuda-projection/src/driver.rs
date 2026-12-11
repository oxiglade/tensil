use std::ptr;
use std::slice;
use tensil::Error;

type Result<T> = std::result::Result<T, Error>;
include!("../../../src/cuda/api.rs");
cuda_api! {
    upload = "cuMemcpyHtoDAsync_v2"(DevPtr, *const c_void, usize, Handle);
    download = "cuMemcpyDtoHAsync_v2"(Handle, DevPtr, usize, Handle);
    device_attribute = "cuDeviceGetAttribute"(*mut c_int, c_int, Device);
    get_current = "cuCtxGetCurrent"(*mut Handle);
    create_context = "cuCtxCreate_v2"(*mut Handle, c_uint, Device);
    destroy_context = "cuCtxDestroy_v2"(Handle);
    alloc_managed = "cuMemAllocManaged"(*mut DevPtr, usize, c_uint);
}

/// Opaque thread-local context identity: compare before/after; zero means none.
pub fn current_context() -> Result<usize> {
    let api = Api::open()?;
    let mut context = null_mut();
    check(
        unsafe { (api.get_current)(&mut context) },
        "cuCtxGetCurrent",
    )?;
    Ok(context as usize)
}

pub fn with_worker_context<T>(run: impl FnOnce() -> Result<T>) -> Result<T> {
    let api = Api::open()?;
    let mut device = 0;
    let mut ctx = null_mut();
    check(unsafe { (api.device_get)(&mut device, 0) }, "cuDeviceGet")?;
    check(
        unsafe { (api.create_context)(&mut ctx, 0, device) },
        "cuCtxCreate",
    )?;
    let result = run();
    assert_eq!(current_context()?, ctx as usize);
    require(unsafe { (api.destroy_context)(ctx) }, "cuCtxDestroy");
    result
}

#[derive(Clone, Copy)]
pub enum Memory {
    Managed,
    Pinned,
}

struct Buffer {
    host: *mut f32,
    device: DevPtr,
    len: usize,
}

impl Buffer {
    fn empty(len: usize) -> Self {
        Self {
            host: null_mut(),
            device: 0,
            len,
        }
    }

    fn bytes(&self) -> usize {
        self.len * size_of::<f32>()
    }

    fn allocate(&mut self, api: &Api, memory: Memory) -> Result<()> {
        let bytes = self.bytes();
        unsafe {
            match memory {
                Memory::Managed => {
                    const CU_MEM_ATTACH_GLOBAL: c_uint = 1;
                    let status = (api.alloc_managed)(&mut self.device, bytes, CU_MEM_ATTACH_GLOBAL);
                    if status == 801 {
                        return Err(Error::Unsupported("CUDA managed allocation is unavailable"));
                    }
                    check(status, "cuMemAllocManaged")?;
                    self.host = self.device as usize as *mut f32;
                }
                Memory::Pinned => {
                    let mut host = null_mut();
                    check((api.alloc_host)(&mut host, bytes), "cuMemAllocHost")?;
                    self.host = host.cast();
                    check((api.alloc)(&mut self.device, bytes), "cuMemAlloc")?;
                }
            }
            // Every public slice, including the inactive tail, starts initialized.
            self.host.write_bytes(0, self.len);
        }
        Ok(())
    }

    fn free(&mut self, api: &Api, memory: Memory) {
        unsafe {
            if self.device != 0 {
                require((api.free)(self.device), "cuMemFree");
            }
            if matches!(memory, Memory::Pinned) && !self.host.is_null() {
                require((api.free_host)(self.host.cast()), "cuMemFreeHost");
            }
        }
    }

    fn as_slice(&self) -> &[f32] {
        unsafe { slice::from_raw_parts(self.host, self.len) }
    }

    fn as_mut_slice(&mut self) -> &mut [f32] {
        unsafe { slice::from_raw_parts_mut(self.host, self.len) }
    }

    fn upload(&self, api: &Api, stream: Handle, len: usize, bytes: &mut usize) -> Result<()> {
        let n = len * size_of::<f32>();
        check(
            unsafe { (api.upload)(self.device, self.host.cast(), n, stream) },
            "cuMemcpyHtoDAsync",
        )?;
        *bytes = bytes.saturating_add(n);
        Ok(())
    }

    fn download(&self, api: &Api, stream: Handle, len: usize, bytes: &mut usize) -> Result<()> {
        let n = len * size_of::<f32>();
        check(
            unsafe { (api.download)(self.host.cast(), self.device, n, stream) },
            "cuMemcpyDtoHAsync",
        )?;
        *bytes = bytes.saturating_add(n);
        Ok(())
    }
}

pub struct DeviceRows<'a> {
    plan: &'a mut Plan,
    rows: usize,
    host_current: bool,
}

impl DeviceRows<'_> {
    pub fn read(&mut self) -> Result<&[f32]> {
        let len = self.rows * self.plan.outputs;
        if !self.host_current {
            self.plan.read_output(len)?;
            self.host_current = true;
        }
        Ok(&self.plan.output.as_slice()[..len])
    }
}

#[derive(Clone, Copy)]
pub enum Source<'a> {
    Host(usize),
    Resident(&'a DeviceRows<'a>),
}

#[derive(Clone, Copy, PartialEq)]
enum Finish {
    Host,
    Resident,
    InvalidLaunch,
}

thread_local! { static FENCES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }
pub fn fences() -> usize {
    FENCES.get()
}

struct Fence(unsafe extern "C" fn(Handle) -> Status, Handle);

impl Drop for Fence {
    fn drop(&mut self) {
        // Neither errors nor unwinding may release a host or peer borrow before completion.
        require(unsafe { (self.0)(self.1) }, "cuStreamSynchronize");
        FENCES.set(FENCES.get().wrapping_add(1));
    }
}

pub struct Plan {
    api: &'static Api,
    device: Device,
    context: Handle,
    stream: Handle,
    module: Handle,
    kernel: Handle,
    weights: DevPtr,
    memory: Memory,
    inputs: usize,
    outputs: usize,
    capacity: usize,
    input: Buffer,
    residual: Buffer,
    output: Buffer,
    copy_bytes: [usize; 2],
}

// SAFETY: The plan owns all its buffers and a primary-context retain. A move is
// exclusive, calls push/pop on the calling thread, and a run cannot return until
// its stream is drained. No raw handles are lent out, and Plan is not Sync.
unsafe impl Send for Plan {}

impl Plan {
    pub fn new(
        weights: &[f32],
        inputs: usize,
        outputs: usize,
        capacity: usize,
        memory: Memory,
    ) -> Result<Self> {
        if inputs == 0
            || outputs == 0
            || capacity == 0
            || inputs.checked_mul(outputs) != Some(weights.len())
        {
            return Err(Error::Invalid("invalid CUDA projection dimensions"));
        }
        let elements = |width: usize| {
            capacity
                .checked_mul(width)
                .filter(|&n| n <= u32::MAX as usize && n <= isize::MAX as usize / size_of::<f32>())
                .ok_or(Error::Invalid("CUDA buffer exceeds index or slice limit"))
        };
        let input_len = elements(inputs)?;
        let output_len = elements(outputs)?;
        let api = Api::open()?;
        let mut device = 0;
        check(unsafe { (api.device_get)(&mut device, 0) }, "cuDeviceGet")?;
        if matches!(memory, Memory::Managed) {
            const CONCURRENT_MANAGED_ACCESS: c_int = 89;
            let mut supported = 0;
            check(
                unsafe {
                    (api.device_attribute)(&mut supported, CONCURRENT_MANAGED_ACCESS, device)
                },
                "cuDeviceGetAttribute",
            )?;
            if supported == 0 {
                return Err(Error::Unsupported(
                    "CUDA device lacks concurrent managed access",
                ));
            }
        }
        let mut context = null_mut();
        check(
            unsafe { (api.retain)(&mut context, device) },
            "cuDevicePrimaryCtxRetain",
        )?;
        let mut plan = Self {
            api,
            device,
            context,
            stream: null_mut(),
            module: null_mut(),
            kernel: null_mut(),
            weights: 0,
            memory,
            inputs,
            outputs,
            capacity,
            input: Buffer::empty(input_len),
            residual: Buffer::empty(output_len),
            output: Buffer::empty(output_len),
            copy_bytes: [0; 2],
        };
        plan.prepare(weights)?;
        Ok(plan)
    }

    fn prepare(&mut self, weights: &[f32]) -> Result<()> {
        const CU_STREAM_NON_BLOCKING: c_uint = 1;
        let _current = Current::push(self.api, self.context)?;
        let api = &self.api;
        unsafe {
            check(
                (api.stream_create)(&mut self.stream, CU_STREAM_NON_BLOCKING),
                "cuStreamCreate",
            )?;
            check(
                (api.module_load)(&mut self.module, DENSE_PTX.as_ptr().cast()),
                "cuModuleLoadData",
            )?;
            check(
                (api.get_function)(&mut self.kernel, self.module, c"dense".as_ptr()),
                "cuModuleGetFunction",
            )?;
            self.input.allocate(api, self.memory)?;
            self.residual.allocate(api, self.memory)?;
            self.output.allocate(api, self.memory)?;
            let bytes = size_of_val(weights);
            check((api.alloc)(&mut self.weights, bytes), "cuMemAlloc weights")?;
            let mut staging = null_mut();
            check(
                (api.alloc_host)(&mut staging, bytes),
                "cuMemAllocHost weights",
            )?;
            ptr::copy_nonoverlapping(weights.as_ptr(), staging.cast::<f32>(), weights.len());
            let result = check(
                (api.upload)(self.weights, staging, bytes, self.stream),
                "cuMemcpyHtoDAsync weights",
            );
            let result = result.and_then(|()| {
                if matches!(self.memory, Memory::Pinned) {
                    let out = &self.output;
                    check(
                        (api.upload)(out.device, out.host.cast(), out.bytes(), self.stream),
                        "cuMemcpyHtoDAsync output",
                    )
                } else {
                    Ok(())
                }
            });
            self.drain();
            require((api.free_host)(staging), "cuMemFreeHost weights");
            result
        }
    }

    pub fn input_mut(&mut self) -> &mut [f32] {
        self.input.as_mut_slice()
    }
    pub fn residual_mut(&mut self) -> &mut [f32] {
        self.residual.as_mut_slice()
    }
    pub fn take_copy_bytes(&mut self) -> [usize; 2] {
        std::mem::take(&mut self.copy_bytes)
    }

    pub fn prime_output(&mut self, value: f32) -> Result<()> {
        self.output.as_mut_slice().fill(value);
        if matches!(self.memory, Memory::Pinned) {
            let _current = Current::push(self.api, self.context)?;
            let result = self.output.upload(
                self.api,
                self.stream,
                self.output.len,
                &mut self.copy_bytes[0],
            );
            self.drain();
            result?;
        }
        Ok(())
    }

    pub fn read_full_output(&mut self) -> Result<&[f32]> {
        self.read_output(self.output.len)
    }

    fn read_output(&mut self, len: usize) -> Result<&[f32]> {
        if matches!(self.memory, Memory::Pinned) {
            let _current = Current::push(self.api, self.context)?;
            let result = self
                .output
                .download(self.api, self.stream, len, &mut self.copy_bytes[1]);
            self.drain();
            result?;
        }
        Ok(&self.output.as_slice()[..len])
    }

    pub fn run(&mut self, input: Source<'_>, fused: bool) -> Result<&[f32]> {
        let rows = self.run_inner(input, fused, Finish::Host)?;
        Ok(&self.output.as_slice()[..rows * self.outputs])
    }

    pub fn run_device(&mut self, input: Source<'_>, fused: bool) -> Result<DeviceRows<'_>> {
        let rows = self.run_inner(input, fused, Finish::Resident)?;
        Ok(DeviceRows {
            plan: self,
            rows,
            host_current: false,
        })
    }

    pub fn run_mirrored(&mut self, input: Source<'_>, fused: bool) -> Result<DeviceRows<'_>> {
        let rows = self.run_inner(input, fused, Finish::Host)?;
        Ok(DeviceRows {
            plan: self,
            rows,
            host_current: true,
        })
    }

    pub fn run_pair(&mut self, first: &mut Plan, rows: usize) -> Result<&[f32]> {
        self.accepts(first)?;
        self.check_rows(rows)?;
        first.check_rows(rows)?;
        {
            let _current = Current::push(self.api, self.context)?;
            let stream = first.stream;
            let _fence = Fence(self.api.synchronize, stream);
            first.enqueue(stream, rows, None, false, Finish::Resident)?;
            self.enqueue(stream, rows, Some(first.output.device), true, Finish::Host)?;
        }
        Ok(&self.output.as_slice()[..rows * self.outputs])
    }

    fn accepts(&self, first: &Plan) -> Result<()> {
        if first.context != self.context || first.outputs != self.inputs {
            return Err(Error::Invalid("CUDA input context or width mismatch"));
        }
        Ok(())
    }

    /// Enqueue normal input copies (pinned mode), then submit a zero-width grid.
    /// Returns Ok only if CUDA rejected the launch with CUDA_ERROR_INVALID_VALUE.
    pub fn probe_invalid_launch(&mut self, rows: usize, fused: bool) -> Result<()> {
        self.run_inner(Source::Host(rows), fused, Finish::InvalidLaunch)
            .map(|_| ())
    }

    fn run_inner(&mut self, input: Source<'_>, fused: bool, finish: Finish) -> Result<usize> {
        let (rows, input_device) = match input {
            Source::Host(rows) => (rows, None),
            Source::Resident(mid) => {
                self.accepts(mid.plan)?;
                (mid.rows, Some(mid.plan.output.device))
            }
        };
        self.check_rows(rows)?;
        let _current = Current::push(self.api, self.context)?;
        let _fence = Fence(self.api.synchronize, self.stream);
        self.enqueue(self.stream, rows, input_device, fused, finish)?;
        Ok(rows)
    }

    fn check_rows(&self, rows: usize) -> Result<()> {
        if !(1..=self.capacity).contains(&rows) {
            return Err(Error::Rows {
                rows,
                min: 1,
                max: self.capacity,
            });
        }
        Ok(())
    }

    fn drain(&self) {
        drop(Fence(self.api.synchronize, self.stream));
    }

    fn enqueue(
        &mut self,
        stream: Handle,
        rows: usize,
        input_device: Option<DevPtr>,
        fused: bool,
        finish: Finish,
    ) -> Result<()> {
        let api = &self.api;
        let pinned = matches!(self.memory, Memory::Pinned);
        let count = (rows * self.outputs) as u32;
        const THREADS: u32 = 128;
        let grid = if finish == Finish::InvalidLaunch {
            0
        } else {
            count.div_ceil(THREADS)
        };
        unsafe {
            if pinned {
                if input_device.is_none() {
                    self.input
                        .upload(api, stream, rows * self.inputs, &mut self.copy_bytes[0])?;
                }
                if fused {
                    self.residual
                        .upload(api, stream, count as usize, &mut self.copy_bytes[0])?;
                }
            }
            let status = api.launch_projection(
                stream,
                (self.kernel, 0),
                grid,
                THREADS,
                [
                    self.weights,
                    input_device.unwrap_or(self.input.device),
                    self.residual.device,
                    self.output.device,
                ],
                [
                    self.inputs as u32,
                    self.outputs as u32,
                    count,
                    u32::from(fused),
                ],
            );
            if finish == Finish::InvalidLaunch {
                const CUDA_ERROR_INVALID_VALUE: Status = 1;
                return if status == CUDA_ERROR_INVALID_VALUE {
                    Ok(())
                } else {
                    Err(Error::Device(
                        "zero-grid launch did not report CUDA_ERROR_INVALID_VALUE",
                    ))
                };
            }
            check(status, "cuLaunchKernel")?;
            if pinned && finish == Finish::Host {
                self.output
                    .download(api, stream, count as usize, &mut self.copy_bytes[1])?;
            }
        }
        Ok(())
    }
}

impl Drop for Plan {
    fn drop(&mut self) {
        let api = &self.api;
        unsafe {
            if !self.stream.is_null() || !self.module.is_null() {
                require((api.push)(self.context), "cuCtxPushCurrent during cleanup");
                let _current = Current {
                    context: self.context,
                    pop: api.pop,
                };
                self.output.free(api, self.memory);
                self.residual.free(api, self.memory);
                self.input.free(api, self.memory);
                if self.weights != 0 {
                    require((api.free)(self.weights), "cuMemFree weights");
                }
                if !self.module.is_null() {
                    require((api.module_unload)(self.module), "cuModuleUnload");
                }
                if !self.stream.is_null() {
                    require((api.stream_destroy)(self.stream), "cuStreamDestroy");
                }
            }
            require((api.release)(self.device), "cuDevicePrimaryCtxRelease");
        }
    }
}
