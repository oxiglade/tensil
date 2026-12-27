use super::{Error, Linear, Result, Weights};
use std::ptr;
use std::sync::{Arc, Mutex, Weak};

include!("cuda/api.rs");
cuda_api! {
    upload_bytes = "cuMemcpyHtoD_v2"(DevPtr, *const c_void, usize);
    download_bytes = "cuMemcpyDtoH_v2"(Handle, DevPtr, usize);
    copy_async = "cuMemcpyDtoDAsync_v2"(DevPtr, DevPtr, usize, Handle);
    clear_word = "cuMemsetD32Async"(DevPtr, c_uint, usize, Handle);
    download_async = "cuMemcpyDtoHAsync_v2"(Handle, DevPtr, usize, Handle);
}

mod bank;
mod blas;
mod gated;
pub(crate) use gated::Gated;
#[cfg(tensil_cubecl)]
mod conv;
#[cfg(tensil_cubecl)]
mod dense;
#[cfg(tensil_cubecl)]
mod dense_f32;
#[cfg(tensil_cubecl)]
mod embedding;
#[cfg(tensil_cubecl)]
mod fp4;
mod index;
mod matmul;
#[cfg(tensil_cubecl)]
mod mx;
#[cfg(tensil_cubecl)]
mod nvrtc;
pub use nvrtc::cuda_compiler_status;
#[cfg(tensil_sm75_fast)]
mod p32_dense;
#[cfg(tensil_p32_down)]
mod p32_down;
#[cfg(tensil_sm75_fast)]
mod p32_gated;
#[cfg(tensil_cubecl)]
mod packed_int;
#[cfg(tensil_cubecl)]
mod pair;
mod pointwise;
#[cfg(tensil_cubecl)]
mod rms;
mod scan;
#[cfg(tensil_cubecl)]
mod select;
#[cfg(tensil_cubecl)]
use select::{Card, Entry};
#[cfg(all(test, tensil_p32_down))]
mod sm75_tests;
#[cfg(tensil_cubecl)]
mod softmax;
mod storage;
#[cfg(tensil_cubecl)]
mod strided;
mod view;
pub(super) use bank::BankPlan;
pub(super) use index::IndexPlan;
pub(super) use matmul::MatmulPlan;
pub use nvrtc::CudaCompilerStatus;
pub(super) use pointwise::PointPlan;
pub(super) use scan::ScanPlan;
pub use select::Card as CudaCard;
pub use storage::CudaStatus;
pub(super) use storage::{Allocation, CopyPlan, Workspace};
pub(super) use view::ViewPlan;

const BF16_PTX: &CStr = ptx(concat!(include_str!("cuda/bf16.ptx"), "\0"));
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
        let context = Self {
            api,
            device,
            handle,
        };
        #[cfg(tensil_cubecl)]
        select::init(&context);
        Ok(context)
    }

    fn push(&self) -> Result<Current> {
        Current::push(self.api, self.handle)
    }

    fn is_sm61(&self) -> Result<bool> {
        Ok(self.capability()? == (6, 1))
    }

    #[cfg(tensil_sm75_fast)]
    fn fast(&self) -> Result<bool> {
        Ok(sm75_fast(self.capability()?))
    }

    fn capability(&self) -> Result<(i32, i32)> {
        let mut major = 0;
        let mut minor = 0;
        for (p, attr) in [(&mut major, 75), (&mut minor, 76)] {
            check(
                unsafe { (self.api.attribute)(p, attr, self.device) },
                "cuDeviceGetAttribute",
            )?;
        }
        Ok((major, minor))
    }
}

fn sm75_fast(capability: (i32, i32)) -> bool {
    cfg!(tensil_sm75_fast) && capability == (7, 5)
}

#[cfg(any(test, tensil_p32_down))]
fn split_down(capability: (i32, i32)) -> bool {
    sm75_fast(capability)
        || (cfg!(all(tensil_p32_down, feature = "cuda-sm61-split")) && capability == (6, 1))
}

#[test]
fn split_down_requires_the_matching_opt_in() {
    assert_eq!(
        split_down((6, 1)),
        cfg!(all(feature = "cubecl", feature = "cuda-sm61-split"))
    );
    assert_eq!(split_down((7, 5)), sm75_fast((7, 5)));
    for cc in [(6, 0), (6, 2), (7, 0), (8, 0)] {
        assert!(!split_down(cc));
    }
}

#[test]
fn fast_requires_cubecl_and_exact_sm75() {
    assert_eq!(
        sm75_fast((7, 5)),
        cfg!(all(feature = "cubecl", feature = "cuda-sm75-fast"))
    );
    for cc in [(6, 1), (7, 0), (7, 6), (8, 0)] {
        assert!(!sm75_fast(cc));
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

pub(super) struct BatchKernel {
    context: Context,
    module: Handle,
    function: Handle,
}

// SAFETY: The module is immutable and retains device 0's primary context. Each
// launch uses local parameters and borrows its workspace through the batch fence.
unsafe impl Send for BatchKernel {}
unsafe impl Sync for BatchKernel {}

impl BatchKernel {
    fn get(cache: &Mutex<Weak<Self>>, source: &CStr, entry: &CStr) -> Result<Arc<Self>> {
        Self::get_or_load(cache, || Self::load(source, entry))
    }

    fn get_or_load(
        cache: &Mutex<Weak<Self>>,
        load: impl FnOnce() -> Result<Arc<Self>>,
    ) -> Result<Arc<Self>> {
        let mut cached = cache.lock().unwrap();
        if let Some(kernel) = cached.upgrade() {
            return Ok(kernel);
        }
        let kernel = load()?;
        *cached = Arc::downgrade(&kernel);
        Ok(kernel)
    }

    fn load(source: &CStr, entry: &CStr) -> Result<Arc<Self>> {
        let mut kernel = Self {
            context: Context::retain()?,
            module: null_mut(),
            function: null_mut(),
        };
        {
            let _current = kernel.context.push()?;
            let api = kernel.context.api;
            unsafe {
                check(
                    (api.module_load)(&mut kernel.module, source.as_ptr().cast()),
                    "cuModuleLoadData batch kernel",
                )?;
                check(
                    (api.get_function)(&mut kernel.function, kernel.module, entry.as_ptr()),
                    "cuModuleGetFunction batch kernel",
                )?;
            }
        }
        Ok(Arc::new(kernel))
    }
}

impl Drop for BatchKernel {
    fn drop(&mut self) {
        if !self.module.is_null() {
            let _current = self
                .context
                .push()
                .unwrap_or_else(|_| std::process::abort());
            require(
                unsafe { (self.context.api.module_unload)(self.module) },
                "cuModuleUnload batch kernel",
            );
        }
    }
}

pub(super) struct DeviceWeights(Allocation);

// SAFETY: Preparation completes all uploads before sharing the read-only allocation.
unsafe impl Sync for DeviceWeights {}

impl DeviceWeights {
    pub(super) fn new(layer: &Linear) -> Result<Self> {
        let (_, codes, scales) = layer.encoded_parts();
        let table;
        let parts = match &layer.0.host {
            Weights::Int(_) => [scales, codes, &[][..]],
            Weights::Nv(w) => {
                table = w.scale_table();
                [crate::rows::bytes(&table), codes, scales]
            }
            Weights::Mx(_) if !scales.iter().all(|s| (2..=252).contains(s)) => {
                return Err(Error::Unsupported("CUDA requires MXFP4 scales in 2..=252"));
            }
            _ => [codes, scales, &[][..]],
        };
        let bytes = parts
            .iter()
            .try_fold(0usize, |n, p| n.checked_add(p.len()))
            .ok_or(Error::Unsupported("CUDA weight payload too large"))?;
        let device = Allocation::new(bytes)?;
        let mut offset = 0;
        for part in parts {
            device.upload_at(offset, part)?;
            offset += part.len();
        }
        Ok(Self(device))
    }
}

pub(super) struct Plan {
    context: Context,
    module: Handle,
    kernel: Handle,
    prefill: Handle,
    decode: Handle,
    #[cfg(tensil_sm75_fast)]
    q4: Option<Arc<BatchKernel>>,
    #[cfg(tensil_p32_down)]
    down: Option<p32_down::Down>,
    #[cfg(tensil_cubecl)]
    mx_one: Option<Arc<BatchKernel>>,
    parallel_decode: bool,
    pub(crate) allow_workspace_gemm: bool,
    wide: Handle,
    native_wide: Handle,
    gateup: Handle,
    // Dynamic shared memory bytes of prefill, decode, gateup and wide: zero for the stock kernels.
    shared: [u32; 4],
    #[cfg(tensil_cubecl)]
    dense: Vec<Arc<BatchKernel>>,
    weights: Arc<DeviceWeights>,
    inputs: usize,
    outputs: usize,
    flags: u32,
}

// SAFETY: The plan retains its primary context, and run drains its borrowed workspace.
unsafe impl Send for Plan {}
// SAFETY: Weights are immutable, and concurrent cuLaunchKernel calls use distinct borrowed
// workspaces and outputs. The terminal fence completes before those borrows end.
unsafe impl Sync for Plan {}

pub(super) enum BatchStep {
    Gated(Box<Gated>),
    Softmax(Arc<BatchKernel>, f32, u32),
    Skip,
    Copy(CopyPlan, u32),
    Append,
    View(ViewPlan),
    #[cfg(tensil_cubecl)]
    RelativeBias(Arc<BatchKernel>),
    Concat(Arc<BatchKernel>, u32, [u32; 2]),
    Projection(Plan),
    Embedding(Arc<BatchKernel>, Arc<DeviceWeights>, [u32; 3]),
    Matmul(MatmulPlan, u32),
    Conv2d(Arc<BatchKernel>, crate::conv::ConvSpec, u32),
    Point(PointPlan),
    Scan(ScanPlan),
    Index(IndexPlan),
    Indexed(BankPlan),
}

impl BatchStep {
    pub(super) fn embedding(w: &Linear) -> Result<Self> {
        static K: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());
        let (width, vocab) = w.widths();
        let dims = [
            width as u32,
            vocab
                .try_into()
                .map_err(|_| Error::Unsupported("CUDA vocabulary exceeds 32 bits"))?,
            w.encoded_parts().0,
        ];
        #[cfg(tensil_cubecl)]
        if !embedding::stock() && Entry::Embedding.enabled() {
            return Ok(Self::Embedding(
                embedding::load()?,
                w.device_weights()?,
                dims,
            ));
        }
        Ok(Self::Embedding(
            BatchKernel::get(
                &K,
                ptx(concat!(include_str!("cuda/embedding.ptx"), "\0")),
                c"embedding",
            )?,
            w.device_weights()?,
            dims,
        ))
    }

    pub(super) fn conv2d(spec: crate::conv::ConvSpec, rhs: u32) -> Result<Self> {
        static K: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());
        #[cfg(tensil_cubecl)]
        if select::OPT_IN && !conv::stock() {
            return Ok(Self::Conv2d(conv::load()?, spec, rhs));
        }
        Ok(Self::Conv2d(
            BatchKernel::get(
                &K,
                ptx(concat!(include_str!("cuda/conv2d.ptx"), "\0")),
                c"conv2d",
            )?,
            spec,
            rhs,
        ))
    }

    pub(super) fn softmax(scale: f32) -> Result<Self> {
        static K: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());
        #[cfg(tensil_cubecl)]
        if !softmax::stock() && Entry::Softmax.enabled() {
            let (kernel, shared) = softmax::load()?;
            return Ok(Self::Softmax(kernel, scale, shared));
        }
        Ok(Self::Softmax(
            BatchKernel::get(
                &K,
                ptx(concat!(include_str!("cuda/softmax.ptx"), "\0")),
                c"causal_softmax",
            )?,
            scale,
            0,
        ))
    }
}
struct Constant(Allocation);

// SAFETY: Only preparation writes this allocation, and upload fences before returning.
unsafe impl Sync for Constant {}

pub(super) struct Batch {
    steps: Box<[(BatchStep, u32, u32)]>,
    constants: Box<[Constant]>,
}

impl Batch {
    #[cfg(all(test, tensil_cubecl))]
    pub(crate) fn single_point_generated(&self) -> Option<bool> {
        match self.steps.as_ref() {
            [(BatchStep::Point(p), _, _)] => Some(p.generated_add),
            _ => None,
        }
    }

    pub(crate) fn reserve(
        &self,
        ws: &mut Workspace,
        maxima: impl Iterator<Item = usize>,
    ) -> Result<()> {
        for ((step, _, _), max) in self.steps.iter().zip(maxima) {
            match step {
                BatchStep::Gated(_) => Gated::reserve(ws, max)?,
                BatchStep::Projection(p) => p.reserve(ws, max)?,
                BatchStep::Matmul(p, _) if p.allow_blas && max >= 512 * 128 => {
                    ws.reserve_blas(0)?
                }
                _ => (),
            }
        }
        Ok(())
    }
    pub(super) fn new<'a>(
        steps: Box<[(BatchStep, u32, u32)]>,
        data: impl Iterator<Item = &'a [u8]>,
    ) -> Result<Self> {
        let constants = data
            .map(|bytes| {
                let allocation = Allocation::new(bytes.len())?;
                allocation.upload(bytes)?;
                Ok(Constant(allocation))
            })
            .collect::<Result<_>>()?;
        Ok(Self { steps, constants })
    }
}

pub(super) fn run_batch(
    ws: &Workspace,
    batch: &Batch,
    scratch: &mut [Allocation],
    outputs: &mut [&mut Allocation],
    sizes: &[crate::rows::StageRun],
    args: &[&Allocation],
    status: Option<&storage::IndexStatus>,
) -> Result<()> {
    if batch.steps.is_empty() {
        return Err(Error::Invalid("empty CUDA batch"));
    }
    if sizes.len() != batch.steps.len() {
        return Err(Error::Invalid("CUDA batch needs one size per step"));
    }
    let output_start = args.len() + batch.constants.len();
    let status_ptr = status.map_or(0, |s| s.device.ptr);
    let _current = ws.context.push()?;
    let result = (|| {
        if let Some(status) = status {
            check(
                unsafe { (ws.context.api.clear_word)(status.device.ptr, 0, 1, ws.stream) },
                "cuMemsetD32Async index status",
            )?;
        }
        for ((step, src, dst), run) in batch.steps.iter().zip(sizes) {
            let size = &run.size;
            if matches!(step, BatchStep::Skip) {
                continue;
            }
            let rows = size.rows;
            let id = (*dst as usize)
                .checked_sub(output_start)
                .ok_or(Error::Invalid("invalid CUDA batch destination"))?;
            let output_count = outputs.len();
            let (out_before, out_after, tmp_before, tmp_after, dst) = if id < output_count {
                let (before, rest) = outputs.split_at_mut(id);
                let (dst, after) = rest.split_first_mut().unwrap();
                (&*before, &*after, &scratch[..], &scratch[0..0], &mut **dst)
            } else {
                let index = id - output_count;
                if index >= scratch.len() {
                    return Err(Error::Invalid("invalid CUDA batch destination"));
                }
                let (before, rest) = scratch.split_at_mut(index);
                let (dst, after) = rest.split_first_mut().unwrap();
                (&outputs[..], &outputs[0..0], &*before, &*after, dst)
            };
            let resolve = |source: u32| {
                if source == u32::MAX {
                    return None;
                }
                let source = source as usize;
                if source < args.len() {
                    return args.get(source).copied();
                }
                if source < output_start {
                    return Some(&batch.constants[source - args.len()].0);
                }
                let index = source - output_start;
                if index == id {
                    return None;
                }
                let index = index - usize::from(index > id);
                let live_outputs = out_before.len() + out_after.len();
                if index < out_before.len() {
                    out_before.get(index).map(|a| &**a)
                } else if index < live_outputs {
                    out_after.get(index - out_before.len()).map(|a| &**a)
                } else {
                    let index = index - live_outputs;
                    if index < tmp_before.len() {
                        tmp_before.get(index)
                    } else {
                        tmp_after.get(index - tmp_before.len())
                    }
                }
            };
            let src = resolve(*src).ok_or(Error::Invalid("invalid CUDA batch source"))?;
            // All buffers stay borrowed through the fence; reuses are ordered on this stream.
            unsafe {
                match step {
                    BatchStep::Skip => unreachable!(),
                    BatchStep::Gated(plan) => plan.enqueue(ws, src, dst, rows)?,
                    BatchStep::Softmax(kernel, scale, shared) => {
                        let width = size.width;
                        let queries = size.shape[0];
                        if rows == 0 || width == 0 {
                            continue;
                        }
                        if queries == 0
                            || queries > width
                            || width > 768
                            || (rows as u64) * (width as u64) * 4 > src.bytes.min(dst.bytes) as u64
                        {
                            return Err(Error::Invalid("invalid CUDA softmax extent"));
                        }
                        let mut params = [
                            &raw const src.ptr as Handle,
                            &raw const dst.ptr as Handle,
                            &raw const width as Handle,
                            &raw const queries as Handle,
                            ptr::from_ref(scale) as Handle,
                        ];
                        check(
                            (ws.context.api.launch)(
                                kernel.function,
                                rows,
                                1,
                                1,
                                256,
                                1,
                                1,
                                *shared,
                                ws.stream,
                                params.as_mut_ptr(),
                                null_mut(),
                            ),
                            "cuLaunchKernel softmax",
                        )?;
                    }
                    BatchStep::Copy(plan, width) => {
                        let count = rows
                            .checked_mul(*width)
                            .ok_or(Error::Invalid("CUDA batch copy count overflow"))?;
                        plan.enqueue(ws, src, dst, count)?;
                    }
                    BatchStep::Append => {
                        if rows == 0 {
                            continue;
                        }
                        let bytes = rows as usize * size_of::<f32>();
                        let offset = size.width as usize * size_of::<f32>();
                        if bytes > src.bytes || offset + bytes > dst.bytes {
                            return Err(Error::Invalid("CUDA append exceeds allocation"));
                        }
                        check(
                            (ws.context.api.copy_async)(
                                dst.ptr + offset as u64,
                                src.ptr,
                                bytes,
                                ws.stream,
                            ),
                            "cuMemcpyDtoDAsync append",
                        )?;
                    }
                    BatchStep::View(plan) => plan.enqueue(ws, src, dst, size)?,
                    #[cfg(tensil_cubecl)]
                    BatchStep::RelativeBias(kernel) => {
                        use crate::relative_bias::THREADS;
                        let [q, k, ..] = size.shape;
                        if u64::from(rows / k) * u64::from(size.width) > (src.bytes / 4) as u64
                            || rows as usize > dst.bytes / 4
                        {
                            return Err(Error::Invalid("CUDA relative bias exceeds allocation"));
                        }
                        let mut params = [
                            &raw const src.ptr as Handle,
                            &raw const dst.ptr as Handle,
                            &raw const rows as Handle,
                            &raw const q as Handle,
                            &raw const k as Handle,
                            &raw const size.width as Handle,
                        ];
                        check(
                            (ws.context.api.launch)(
                                kernel.function,
                                rows.div_ceil(THREADS),
                                1,
                                1,
                                THREADS,
                                1,
                                1,
                                0,
                                ws.stream,
                                params.as_mut_ptr(),
                                null_mut(),
                            ),
                            "cuLaunchKernel relative bias",
                        )?;
                    }
                    BatchStep::Concat(kernel, bytes, sides) => {
                        let sources = [Some(src), resolve(sides[0]), resolve(sides[1])];
                        let groups = rows / size.width;
                        for (src, &width) in sources.iter().zip(&size.strides) {
                            if u64::from(groups) * u64::from(width) * u64::from(*bytes)
                                > src.map_or(0, |a| a.bytes as u64)
                            {
                                return Err(Error::Invalid("CUDA concat exceeds input"));
                            }
                        }
                        if u64::from(rows) * u64::from(*bytes) > dst.bytes as u64 {
                            return Err(Error::Invalid("CUDA concat exceeds destination"));
                        }
                        let mut ptrs = sources.map(|a| a.map_or(0, |a| a.ptr));
                        let [a, b, c] = ptrs.each_mut().map(|p| ptr::from_mut(p).cast());
                        let mut params = [
                            a,
                            b,
                            c,
                            &raw const dst.ptr as Handle,
                            ptr::from_ref(size) as Handle,
                            ptr::from_ref(bytes) as Handle,
                        ];
                        check(
                            (ws.context.api.launch)(
                                kernel.function,
                                rows.div_ceil(128),
                                1,
                                1,
                                128,
                                1,
                                1,
                                0,
                                ws.stream,
                                params.as_mut_ptr(),
                                null_mut(),
                            ),
                            "cuLaunchKernel concat",
                        )?;
                        #[cfg(all(test, tensil_cubecl))]
                        strided::note_concat(kernel);
                    }
                    BatchStep::Projection(plan) => {
                        plan.enqueue(ws, src, None, dst, rows as usize)?
                    }
                    BatchStep::Embedding(kernel, weights, dims) => {
                        let count = rows
                            .checked_mul(dims[0])
                            .ok_or(Error::Invalid("CUDA embedding size overflow"))?;
                        if count == 0 {
                            continue;
                        }
                        if rows as usize > src.bytes / 4 || count as usize > dst.bytes / 4 {
                            return Err(Error::Invalid("invalid CUDA embedding buffers"));
                        }
                        let error = if status_ptr == 0 { dst.ptr } else { status_ptr };
                        let mut params = [
                            &raw const src.ptr as Handle,
                            &raw const weights.0.ptr as Handle,
                            &raw const dst.ptr as Handle,
                            &raw const error as Handle,
                            ptr::from_ref(dims) as Handle,
                            &raw const count as Handle,
                        ];
                        check(
                            (ws.context.api.launch)(
                                kernel.function,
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
                            ),
                            "cuLaunchKernel embedding",
                        )?;
                    }
                    BatchStep::Matmul(plan, rhs) => {
                        let rhs = resolve(*rhs).ok_or(Error::Invalid("missing CUDA matmul rhs"))?;
                        plan.enqueue(ws, src, rhs, dst, size, run.rhs_offset)?;
                    }
                    BatchStep::Conv2d(kernel, spec, rhs) => {
                        let rhs =
                            resolve(*rhs).ok_or(Error::Invalid("missing CUDA conv2d weights"))?;
                        let mut params = [
                            &raw const src.ptr as Handle,
                            &raw const rhs.ptr as Handle,
                            &raw const dst.ptr as Handle,
                            ptr::from_ref(spec) as Handle,
                            &raw const rows as Handle,
                        ];
                        check(
                            (ws.context.api.launch)(
                                kernel.function,
                                rows.div_ceil(128),
                                1,
                                1,
                                128,
                                1,
                                1,
                                0,
                                ws.stream,
                                params.as_mut_ptr(),
                                null_mut(),
                            ),
                            "cuLaunchKernel conv2d",
                        )?;
                    }
                    BatchStep::Point(plan) => plan.enqueue(ws, src, dst, size, resolve)?,
                    BatchStep::Scan(plan) => plan.enqueue(ws, src, dst, rows, size.width)?,
                    BatchStep::Index(plan) => {
                        plan.enqueue(ws, src, dst, size, resolve, status_ptr)?
                    }
                    BatchStep::Indexed(plan) => {
                        plan.enqueue(ws, src, dst, rows, resolve, status_ptr)?
                    }
                }
            }
        }
        if let Some(status) = status {
            check(
                unsafe {
                    (ws.context.api.download_async)(
                        status.host,
                        status.device.ptr,
                        size_of::<u32>(),
                        ws.stream,
                    )
                },
                "cuMemcpyDtoHAsync index status",
            )?;
        }
        Ok(())
    })();
    ws.drain();
    result?;
    if let Some(status) = status {
        if unsafe { *status.host.cast::<u32>() } != 0 {
            return Err(crate::rows::CHECKED_INDEX_ERROR);
        }
    }
    Ok(())
}

impl Plan {
    pub(crate) fn reserve(&self, ws: &mut Workspace, max: usize) -> Result<()> {
        #[cfg(tensil_p32_down)]
        if self.down.is_some() && self.allow_workspace_gemm && max >= 32 {
            if ws.partials.is_none() {
                ws.partials = Some(Allocation::new(p32_down::BYTES)?);
            }
            if max < 512 {
                return Ok(());
            }
        }
        if self.allow_workspace_gemm
            && !self.prefill.is_null()
            && !(ws.fast && self.outputs == 8960)
            && matches!(
                (self.inputs, self.outputs),
                (1536, 8960) | (8960, 1536) | (1536, 1536) | (1536, 256)
            )
            && (max >= 512 || self.inputs == 8960 && max >= 32)
        {
            ws.reserve_blas(self.inputs * self.outputs * 4)?;
        }
        Ok(())
    }
    #[cfg_attr(not(tensil_cubecl), allow(unused_variables))]
    pub(super) fn new(layer: &Linear, raw_one_row: bool) -> Result<Self> {
        let (inputs, outputs) = layer.widths();
        let (ptx, entry, flags) = match &layer.0.host {
            Weights::Dense { .. } => (DENSE_PTX, c"dense", 0),
            Weights::DenseBf16 { .. } => (BF16_PTX, c"dense_prefill", 2),
            Weights::Mx(_) => (FP4_PTX, c"fp4", 0),
            Weights::Nv(_) => (FP4_PTX, c"fp4", FP4_NV),
            Weights::Int(w) => (PACKED_INT_PTX, c"packed_int", u32::from(w.bits) << 1),
        };
        let mut plan = Self {
            weights: layer.device_weights()?,
            context: Context::retain()?,
            module: null_mut(),
            kernel: null_mut(),
            prefill: null_mut(),
            decode: null_mut(),
            #[cfg(tensil_sm75_fast)]
            q4: None,
            #[cfg(tensil_p32_down)]
            down: None,
            #[cfg(tensil_cubecl)]
            mx_one: None,
            parallel_decode: false,
            allow_workspace_gemm: true,
            wide: null_mut(),
            native_wide: null_mut(),
            gateup: null_mut(),
            shared: [0; 4],
            #[cfg(tensil_cubecl)]
            dense: Vec::new(),
            inputs,
            outputs,
            flags,
        };
        let _current = plan.context.push()?;
        let api = plan.context.api;
        #[cfg(tensil_cubecl)]
        if select::OPT_IN
            && raw_one_row
            && matches!(layer.0.host, Weights::Mx(_))
            && matches!((inputs, outputs), (2880, 2880 | 5760))
            && plan.context.is_sm61()?
        {
            let source = mx::source(inputs as u32 / 32, outputs as u32)?;
            plan.mx_one = Some(nvrtc::load(&source, c"mx_raw_row")?);
        }
        #[cfg(tensil_cubecl)]
        if let Some(loaded) = match &layer.0.host {
            _ if !select::OPT_IN => None,
            Weights::Dense { .. } if !dense_f32::stock() => Some(dense_f32::load()?),
            Weights::Mx(_) | Weights::Nv(_) if !fp4::stock() => Some(fp4::load()?),
            Weights::Int(_) if !packed_int::stock() => Some(packed_int::load()?),
            _ => None,
        } {
            #[cfg(test)]
            assert!(plan.module.is_null());
            plan.kernel = loaded.function;
            plan.dense.push(loaded);
            return Ok(plan);
        }
        let bf16 = entry == c"dense_prefill";
        plan.parallel_decode = bf16 && inputs.is_multiple_of(2);
        let gateup = matches!((inputs, outputs), (1536, 8960) | (8960, 1536));
        let wide = inputs.is_multiple_of(32) && outputs.is_multiple_of(16);
        #[cfg(tensil_cubecl)]
        if bf16 && select::EXPERIMENT && !dense::stock() {
            use dense::Kernel;
            let decode = if plan.parallel_decode {
                Kernel::DecodeK
            } else {
                Kernel::Decode
            };
            #[cfg(tensil_p32_down)]
            let decode = match (inputs, outputs) {
                (8960, 1536) => {
                    if split_down(plan.context.capability()?) {
                        plan.down = Some(p32_down::Down::load()?);
                    }
                    decode
                }
                #[cfg(tensil_sm75_fast)]
                _ if plan.context.fast()? && inputs == 1536 => {
                    if outputs == 1536 {
                        plan.q4 = Some(dense::load(Kernel::Q4)?.0);
                    }
                    Kernel::Decode1536
                }
                _ => decode,
            };
            for (i, (handle, kernel)) in [
                (&mut plan.prefill, Some(Kernel::Prefill)),
                (&mut plan.decode, Some(decode)),
                (&mut plan.gateup, gateup.then_some(Kernel::Prefill32x64)),
                (&mut plan.wide, wide.then_some(Kernel::Prefill16)),
            ]
            .into_iter()
            .enumerate()
            {
                if let Some(kernel) = kernel {
                    let (loaded, bytes) = dense::load(kernel)?;
                    *handle = loaded.function;
                    plan.shared[i] = bytes;
                    plan.dense.push(loaded);
                }
            }
            return Ok(plan);
        }
        #[cfg(all(test, tensil_cubecl))]
        assert!(plan.dense.is_empty());
        unsafe {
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
            if bf16 {
                check(
                    (api.get_function)(&mut plan.prefill, module, c"dense_prefill".as_ptr()),
                    "cuModuleGetFunction dense_prefill",
                )?;
                let decode = if plan.parallel_decode {
                    c"dense_decode_k"
                } else {
                    c"dense_decode"
                };
                check(
                    (api.get_function)(&mut plan.decode, module, decode.as_ptr()),
                    "cuModuleGetFunction dense_decode",
                )?;
                if gateup {
                    check(
                        (api.get_function)(&mut plan.gateup, module, c"prefill32x64".as_ptr()),
                        "cuModuleGetFunction prefill32x64",
                    )?;
                }
                if wide {
                    check(
                        (api.get_function)(&mut plan.wide, module, c"dense_prefill16".as_ptr()),
                        "cuModuleGetFunction dense_prefill16",
                    )?;
                }
            }
        }
        #[cfg(tensil_cubecl)]
        if bf16 && !dense::stock() {
            if wide && Entry::Prefill16.enabled() {
                let (kernel, bytes) = dense::load(dense::Kernel::Prefill16)?;
                if select::card() == Card::Gtx {
                    plan.native_wide = plan.wide;
                }
                plan.wide = kernel.function;
                plan.shared[3] = bytes;
                plan.dense.push(kernel);
            }
            if gateup && Entry::Prefill32x64.enabled() {
                let (kernel, bytes) = dense::load(dense::Kernel::Prefill32x64)?;
                plan.gateup = kernel.function;
                plan.shared[2] = bytes;
                plan.dense.push(kernel);
            }
        }
        Ok(plan)
    }

    // Requires the current workspace context and a fence before releasing device borrows.
    unsafe fn enqueue(
        &self,
        ws: &Workspace,
        x: &Allocation,
        r: Option<&Allocation>,
        out: &mut Allocation,
        rows: usize,
    ) -> Result<()> {
        let shape = Error::Invalid("unsupported CUDA projection shape");
        let x_len = rows.checked_mul(self.inputs).ok_or(shape)?;
        let y_len = rows.checked_mul(self.outputs).ok_or(shape)?;
        let active = u32::try_from(y_len).map_err(|_| shape)?;
        for (allocation, needed) in [(Some(x), x_len), (r, y_len), (Some(&*out), y_len)] {
            if let Some(allocation) = allocation {
                let available = allocation.bytes / size_of::<f32>();
                if available < needed {
                    return Err(Error::Capacity { needed, available });
                }
            }
        }
        if active == 0 {
            return Ok(());
        }
        #[cfg(tensil_cubecl)]
        if let (1, None, Some(one)) = (rows, r, &self.mx_one) {
            let mut params = [
                &raw const self.weights.0.ptr as Handle,
                &raw const x.ptr as Handle,
                &raw const out.ptr as Handle,
            ];
            return check(
                unsafe {
                    (ws.context.api.launch)(
                        one.function,
                        active.div_ceil(mx::THREADS),
                        1,
                        1,
                        mx::THREADS,
                        1,
                        1,
                        0,
                        ws.stream,
                        params.as_mut_ptr(),
                        null_mut(),
                    )
                },
                "cuLaunchKernel mx_raw_row",
            );
        }
        let projection = !self.prefill.is_null()
            && matches!(
                (self.inputs, self.outputs),
                (1536, 8960) | (8960, 1536) | (1536, 1536) | (1536, 256)
            )
            && (rows == 512 || (rows == 32 && self.inputs == 8960));
        if projection && self.allow_workspace_gemm && r.is_none() {
            #[cfg(tensil_p32_down)]
            if rows == 32 {
                if let Some(down) = &self.down {
                    if down.run(ws, x, &self.weights.0, out)? {
                        return Ok(());
                    }
                }
            }
            if let Some(b) = ws.blas_for(rows == 512 && self.outputs != 8960)? {
                if b.projection(
                    ws,
                    self.weights.0.ptr,
                    x.ptr,
                    out.ptr,
                    [self.inputs as u32, self.outputs as u32, rows as u32],
                )? {
                    return Ok(());
                }
            }
        }
        let api = ws.context.api;
        #[cfg(tensil_sm75_fast)]
        let q4 = self.q4.as_ref().filter(|_| {
            p32_dense::supports(rows, self.inputs, self.outputs, self.weights.0.ptr, x.ptr)
        });
        #[cfg(not(tensil_sm75_fast))]
        let q4: Option<&Arc<BatchKernel>> = None;
        check(
            unsafe {
                let kernel = if let Some(q4) = q4 {
                    (q4.function, 0)
                } else if self.prefill.is_null() {
                    (self.kernel, 0)
                } else if rows == 1 {
                    (self.decode, self.shared[1])
                } else if !self.gateup.is_null() && rows.is_multiple_of(32) {
                    (self.gateup, self.shared[2])
                } else if !self.wide.is_null() && rows.is_multiple_of(16) {
                    if projection && !self.native_wide.is_null() {
                        (self.native_wide, 0)
                    } else {
                        (self.wide, self.shared[3])
                    }
                } else {
                    (self.prefill, self.shared[0])
                };
                api.launch_projection(
                    ws.stream,
                    kernel,
                    if self.parallel_decode && rows == 1 {
                        active
                    } else if self.prefill.is_null() || rows == 1 {
                        active.div_ceil(128)
                    } else if !self.gateup.is_null() && rows.is_multiple_of(32) {
                        active / 2048
                    } else if !self.wide.is_null() && rows.is_multiple_of(16) {
                        active / 256
                    } else {
                        (rows.div_ceil(8) * self.outputs.div_ceil(16)) as u32
                    },
                    if q4.is_some() {
                        64
                    } else if self.parallel_decode && rows == 1 {
                        256
                    } else {
                        128
                    },
                    [self.weights.0.ptr, x.ptr, r.map_or(0, |r| r.ptr), out.ptr],
                    [
                        self.inputs as u32,
                        self.outputs as u32,
                        active,
                        self.flags | u32::from(r.is_some()),
                    ],
                )
            },
            "cuLaunchKernel",
        )
    }
}

impl Drop for Plan {
    fn drop(&mut self) {
        if self.module.is_null() {
            return;
        }
        let _current = self
            .context
            .push()
            .unwrap_or_else(|_| std::process::abort());
        let api = self.context.api;
        unsafe {
            require((api.module_unload)(self.module), "cuModuleUnload");
        }
    }
}
