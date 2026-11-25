use super::{Error, Linear, Result, Weights};
use std::cell::Cell;
use std::{ptr, slice};

include!("cuda/api.rs");
cuda_api! {
    upload_bytes = "cuMemcpyHtoD_v2"(DevPtr, *const c_void, usize);
    download_bytes = "cuMemcpyDtoH_v2"(Handle, DevPtr, usize);
}

mod storage;
pub(super) use storage::{Allocation, CopyPlan, Workspace};

const FP4_PTX: &CStr = ptx(concat!(include_str!("cuda/fp4.ptx"), "\0"));
const PACKED_INT_PTX: &CStr = ptx(concat!(include_str!("cuda/packed_int.ptx"), "\0"));
const FP4_NV: u32 = 2;

struct Context {
    api: &'static Api,
    device: Device,
    handle: Handle,
}

impl Context {
    fn retain() -> Result<Self> {
        let api = Api::open()?;
        let mut device = 0;
        let mut handle = null_mut();
        check(unsafe { (api.device_get)(&mut device, 0) }, "cuDeviceGet")?;
        check(
            unsafe { (api.retain)(&mut handle, device) },
            "cuDevicePrimaryCtxRetain",
        )?;
        Ok(Self {
            api,
            device,
            handle,
        })
    }

    fn push(&self) -> Result<Current> {
        Current::push(self.api, self.handle)
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        require(
            unsafe { (self.api.release)(self.device) },
            "cuDevicePrimaryCtxRelease",
        );
    }
}

pub(super) struct Buffer {
    context: Context,
    host: *mut f32,
    device: DevPtr,
    len: usize,
    // In elements: only this prefix is known to match the host mirror.
    current: Cell<usize>,
}

// SAFETY: Ownership includes a primary-context retain. Host writes are exclusive,
// shared input bindings only read host memory, and every DMA group blocks before
// releasing its borrows. The Cell prevents sharing a buffer between threads.
unsafe impl Send for Buffer {}

impl Buffer {
    pub(super) fn new(len: usize) -> Result<Self> {
        let mut buffer = Self {
            context: Context::retain()?,
            host: null_mut(),
            device: 0,
            len,
            current: Cell::new(0),
        };
        let _current = buffer.context.push()?;
        let api = buffer.context.api;
        let bytes = len * size_of::<f32>();
        let mut host = null_mut();
        unsafe {
            check((api.alloc_host)(&mut host, bytes), "cuMemAllocHost")?;
            buffer.host = host.cast();
            buffer.host.write_bytes(0, len);
            let mut device = 0;
            check((api.alloc)(&mut device, bytes), "cuMemAlloc")?;
            buffer.device = device;
        }
        Ok(buffer)
    }

    pub(super) fn as_slice(&self) -> &[f32] {
        unsafe { slice::from_raw_parts(self.host, self.len) }
    }

    pub(super) fn as_mut_slice(&mut self) -> &mut [f32] {
        self.current.set(0);
        unsafe { slice::from_raw_parts_mut(self.host, self.len) }
    }

    unsafe fn upload_suffix(&self, api: &Api, stream: Handle, needed: usize) -> Result<()> {
        let start = self.current.get();
        if start < needed {
            check(
                unsafe {
                    (api.upload)(
                        self.device + (start * size_of::<f32>()) as u64,
                        self.host.add(start).cast(),
                        (needed - start) * size_of::<f32>(),
                        stream,
                    )
                },
                "cuMemcpyHtoDAsync input",
            )?;
        }
        Ok(())
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if self.host.is_null() {
            return;
        }
        let _current = self
            .context
            .push()
            .unwrap_or_else(|_| std::process::abort());
        let api = self.context.api;
        unsafe {
            if self.device != 0 {
                require((api.free)(self.device), "cuMemFree");
            }
            require((api.free_host)(self.host.cast()), "cuMemFreeHost");
        }
    }
}

pub(super) struct Plan {
    context: Context,
    stream: Handle,
    module: Handle,
    kernel: Handle,
    weights: DevPtr,
    inputs: usize,
    outputs: usize,
    flags: u32,
}

// SAFETY: The owning thread pushes the retained context on each operation and
// drains the plan's private stream before returning. No raw handles escape.
unsafe impl Send for Plan {}

impl Plan {
    pub(super) fn new(layer: &Linear) -> Result<Self> {
        let shape = layer.widths();
        match layer.0.as_ref() {
            Weights::Dense { data, .. } => Self::prepare(data, &[], shape, DENSE_PTX, c"dense", 0),
            Weights::DenseBf16 { .. } => {
                Err(Error::Unsupported("CUDA does not support dense BF16"))
            }
            Weights::Mx(w) => {
                if !w.0.scales.iter().all(|s| (2..=252).contains(s)) {
                    return Err(Error::Unsupported("CUDA requires MXFP4 scales in 2..=252"));
                }
                Self::prepare(&[], &[&w.0.codes, &w.0.scales], shape, FP4_PTX, c"fp4", 0)
            }
            Weights::Nv(w) => Self::prepare(
                &w.scale_table(),
                &[&w.blocks.codes, &w.blocks.scales],
                shape,
                FP4_PTX,
                c"fp4",
                FP4_NV,
            ),
            Weights::Int(w) => {
                let (codes, scales) = w.parts();
                Self::prepare(
                    scales,
                    &[codes],
                    shape,
                    PACKED_INT_PTX,
                    c"packed_int",
                    u32::from(w.bits) << 1,
                )
            }
        }
    }

    fn prepare(
        prefix: &[f32],
        suffix: &[&[u8]],
        (inputs, outputs): (usize, usize),
        ptx: &CStr,
        entry: &CStr,
        flags: u32,
    ) -> Result<Self> {
        let prefix_bytes = size_of_val(prefix);
        let bytes = suffix
            .iter()
            .try_fold(prefix_bytes, |len, part| len.checked_add(part.len()))
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or(Error::Unsupported("CUDA weight payload too large"))?;
        let mut plan = Self {
            context: Context::retain()?,
            stream: null_mut(),
            module: null_mut(),
            kernel: null_mut(),
            weights: 0,
            inputs,
            outputs,
            flags,
        };
        let _current = plan.context.push()?;
        let api = plan.context.api;
        unsafe {
            const NON_BLOCKING: c_uint = 1;
            let mut stream = null_mut();
            check(
                (api.stream_create)(&mut stream, NON_BLOCKING),
                "cuStreamCreate",
            )?;
            plan.stream = stream;
            let mut module = null_mut();
            check(
                (api.module_load)(&mut module, ptx.as_ptr().cast()),
                "cuModuleLoadData",
            )?;
            plan.module = module;
            check(
                (api.get_function)(&mut plan.kernel, module, entry.as_ptr()),
                "cuModuleGetFunction",
            )?;
            let mut device = 0;
            check((api.alloc)(&mut device, bytes), "cuMemAlloc weights")?;
            plan.weights = device;
            let mut staging = null_mut();
            check(
                (api.alloc_host)(&mut staging, bytes),
                "cuMemAllocHost weights",
            )?;
            ptr::copy_nonoverlapping(prefix.as_ptr(), staging.cast(), prefix.len());
            let mut offset = prefix_bytes;
            for part in suffix {
                ptr::copy_nonoverlapping(
                    part.as_ptr(),
                    staging.cast::<u8>().add(offset),
                    part.len(),
                );
                offset += part.len();
            }
            let status = (api.upload)(device, staging, bytes, stream);
            plan.drain();
            require((api.free_host)(staging), "cuMemFreeHost weights");
            check(status, "cuMemcpyHtoDAsync weights")?;
        }
        Ok(plan)
    }

    pub(super) fn run(
        &mut self,
        x: &Buffer,
        r: Option<&Buffer>,
        out: &mut Buffer,
        rows: usize,
    ) -> Result<()> {
        let ctx = self.context.handle;
        if x.context.handle != ctx
            || out.context.handle != ctx
            || r.is_some_and(|r| r.context.handle != ctx)
        {
            return Err(Error::Invalid("CUDA context mismatch"));
        }
        let x_len = rows * self.inputs;
        let y_len = rows * self.outputs;
        out.current.set(0);
        let _current = self.context.push()?;
        let api = self.context.api;
        let result = (|| unsafe {
            x.upload_suffix(api, self.stream, x_len)?;
            if let Some(r) = r {
                if !ptr::eq(x, r) {
                    r.upload_suffix(api, self.stream, y_len)?;
                }
            }
            let active = y_len as u32;
            check(
                api.launch_projection(
                    self.stream,
                    self.kernel,
                    active.div_ceil(128),
                    [
                        self.weights,
                        x.device,
                        r.map_or(0, |r| r.device),
                        out.device,
                    ],
                    [
                        self.inputs as u32,
                        self.outputs as u32,
                        active,
                        self.flags | u32::from(r.is_some()),
                    ],
                ),
                "cuLaunchKernel",
            )?;
            check(
                (api.download)(
                    out.host.cast(),
                    out.device,
                    y_len * size_of::<f32>(),
                    self.stream,
                ),
                "cuMemcpyDtoHAsync output",
            )
        })();
        self.drain();
        result?;
        x.current.set(x.current.get().max(x_len));
        if let Some(r) = r {
            r.current.set(r.current.get().max(y_len));
        }
        out.current.set(y_len);
        Ok(())
    }

    fn drain(&self) {
        // A failed fence cannot establish that the pinned host borrows are safe to release.
        require(
            unsafe { (self.context.api.synchronize)(self.stream) },
            "cuStreamSynchronize",
        );
    }
}

impl Drop for Plan {
    fn drop(&mut self) {
        if self.stream.is_null() {
            return;
        }
        let _current = self
            .context
            .push()
            .unwrap_or_else(|_| std::process::abort());
        let api = self.context.api;
        unsafe {
            if self.weights != 0 {
                require((api.free)(self.weights), "cuMemFree weights");
            }
            if !self.module.is_null() {
                require((api.module_unload)(self.module), "cuModuleUnload");
            }
            require((api.stream_destroy)(self.stream), "cuStreamDestroy");
        }
    }
}
