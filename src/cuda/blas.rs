use super::*;

static WIDEN: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());
static TRANSPOSE: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());
static FT: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());
static GT: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());
const PTX: &CStr = ptx(concat!(include_str!("widen.ptx"), "\0"));

type Gemm = unsafe extern "C" fn(
    Handle,
    i32,
    i32,
    i32,
    i32,
    i32,
    *const f32,
    DevPtr,
    i32,
    i32,
    DevPtr,
    i32,
    i32,
    *const f32,
    DevPtr,
    i32,
    i32,
    i32,
    i32,
) -> i32;
type BatchGemm = unsafe extern "C" fn(
    Handle,
    i32,
    i32,
    i32,
    i32,
    i32,
    *const f32,
    DevPtr,
    i32,
    i64,
    DevPtr,
    i32,
    i64,
    *const f32,
    DevPtr,
    i32,
    i64,
    i32,
) -> i32;

pub(super) struct Blas {
    handle: Handle,
    destroy: unsafe extern "C" fn(Handle) -> i32,
    gemm: Gemm,
    batched: BatchGemm,
    widen: Arc<BatchKernel>,
    transpose: Arc<BatchKernel>,
    float_t: Arc<BatchKernel>,
    glu_t: Arc<BatchKernel>,
    scratch: Option<Allocation>,
    workspace: Allocation,
}

impl Blas {
    pub(super) fn open(stream: Handle) -> Result<Option<Self>> {
        static LIB: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let lib = *LIB.get_or_init(|| unsafe { dlopen(c"libcublas.so.12".as_ptr(), 2) as usize })
            as Handle;
        if lib.is_null() {
            return Ok(None);
        }
        macro_rules! symbol {
            ($name:literal, $ty:ty) => {{
                let p = unsafe { dlsym(lib, concat!($name, "\0").as_ptr().cast()) };
                if p.is_null() {
                    return Ok(None);
                }
                unsafe { std::mem::transmute::<Handle, $ty>(p) }
            }};
        }
        let create = symbol!("cublasCreate_v2", unsafe extern "C" fn(*mut Handle) -> i32);
        let set_stream = symbol!(
            "cublasSetStream_v2",
            unsafe extern "C" fn(Handle, Handle) -> i32
        );
        let set_workspace = symbol!(
            "cublasSetWorkspace_v2",
            unsafe extern "C" fn(Handle, DevPtr, usize) -> i32
        );
        let mut blas = Self {
            handle: null_mut(),
            destroy: symbol!("cublasDestroy_v2", unsafe extern "C" fn(Handle) -> i32),
            gemm: symbol!("cublasGemmEx", Gemm),
            batched: symbol!("cublasSgemmStridedBatched", BatchGemm),
            widen: BatchKernel::get(&WIDEN, PTX, c"widen")?,
            transpose: BatchKernel::get(&TRANSPOSE, PTX, c"widet")?,
            float_t: BatchKernel::get(&FT, PTX, c"transpose_f32")?,
            glu_t: BatchKernel::get(&GT, PTX, c"gated_t")?,
            scratch: None,
            workspace: Allocation::new(4 * 1024 * 1024)?,
        };
        if unsafe { create(&mut blas.handle) } != 0
            || unsafe { set_stream(blas.handle, stream) } != 0
            || unsafe { set_workspace(blas.handle, blas.workspace.ptr, blas.workspace.bytes) } != 0
        {
            return Ok(None);
        }
        Ok(Some(blas))
    }

    pub(super) fn reserve(&mut self, bytes: usize) -> Result<()> {
        if bytes > 0 && self.scratch.as_ref().is_none_or(|s| s.bytes < bytes) {
            self.scratch = Some(Allocation::new(bytes)?);
        }
        Ok(())
    }

    pub(super) fn projection(
        &self,
        ws: &Workspace,
        weights: DevPtr,
        x: DevPtr,
        y: DevPtr,
        [k, n, m]: [u32; 3],
    ) -> Result<bool> {
        let bytes = k as usize * n as usize * 4;
        let Some(tmp) = self
            .scratch
            .as_ref()
            .filter(|a| a.bytes >= bytes)
            .map(|a| a.ptr)
        else {
            return Ok(false);
        };
        let args = [&raw const weights as Handle, &raw const tmp as Handle];
        let count = (k * n) / 4;
        let transpose = m == 512 && n != 8960;
        let mut params = [
            args[0],
            args[1],
            if transpose {
                &raw const k as Handle
            } else {
                &raw const count as Handle
            },
            &raw const n as Handle,
        ];
        let (kernel, gx, gy, bx, by) = if transpose {
            (self.transpose.function, k / 32, n / 32, 32, 8)
        } else {
            (self.widen.function, 256, 1, 256, 1)
        };
        check(
            unsafe {
                (ws.context.api.launch)(
                    kernel,
                    gx,
                    gy,
                    1,
                    bx,
                    by,
                    1,
                    0,
                    ws.stream,
                    params.as_mut_ptr(),
                    null_mut(),
                )
            },
            "cuLaunchKernel widen",
        )?;
        let alg = match (m, n, k) {
            (512, _, 8960) => 11,
            (512, 256, _) => 10,
            (512, 1536, _) => 5,
            (512, 8960, _) => 12,
            _ => -1,
        };
        let status = unsafe {
            (self.gemm)(
                self.handle,
                i32::from(!transpose),
                0,
                n as i32,
                m as i32,
                k as i32,
                &1.,
                tmp,
                0,
                if transpose { n } else { k } as i32,
                x,
                0,
                k as i32,
                &0.,
                y,
                0,
                n as i32,
                68,
                alg,
            )
        };
        if status == 0 {
            Ok(true)
        } else {
            Err(Error::Device("cublasSgemm"))
        }
    }

    pub(super) fn gated_long(
        &self,
        ws: &Workspace,
        x: DevPtr,
        weights: [DevPtr; 2],
        outputs: [DevPtr; 2],
        dst: DevPtr,
    ) -> Result<()> {
        let (m, k, n) = (512u32, 1536u32, 8960u32);
        let bytes = (k * (n + m) * 4) as usize;
        let wt = self
            .scratch
            .as_ref()
            .filter(|a| a.bytes >= bytes)
            .ok_or(Error::Invalid("CUDA GEMM scratch not reserved"))?
            .ptr;
        let xt = wt + u64::from(k * n * 4);
        let transpose = |entry: Handle, a: DevPtr, b: DevPtr, k: u32, n: u32| {
            let mut args = [
                &raw const a as Handle,
                &raw const b as Handle,
                &raw const k as Handle,
                &raw const n as Handle,
            ];
            check(
                unsafe {
                    (ws.context.api.launch)(
                        entry,
                        k / 32,
                        n / 32,
                        1,
                        32,
                        8,
                        1,
                        0,
                        ws.stream,
                        args.as_mut_ptr(),
                        null_mut(),
                    )
                },
                "cuLaunchKernel transpose",
            )
        };
        transpose(self.float_t.function, x, xt, k, m)?;
        for (w, y) in weights.into_iter().zip(outputs) {
            transpose(self.transpose.function, w, wt, k, n)?;
            if unsafe {
                (self.gemm)(
                    self.handle,
                    0,
                    1,
                    m as i32,
                    n as i32,
                    k as i32,
                    &1.,
                    xt,
                    0,
                    m as i32,
                    wt,
                    0,
                    n as i32,
                    &0.,
                    y,
                    0,
                    m as i32,
                    68,
                    6,
                )
            } != 0
            {
                return Err(Error::Device("cublasGemmEx gated projection"));
            }
        }
        let [g, u] = outputs;
        let mut args = [
            &raw const g as Handle,
            &raw const u as Handle,
            &raw const dst as Handle,
        ];
        check(
            unsafe {
                (ws.context.api.launch)(
                    self.glu_t.function,
                    16,
                    280,
                    1,
                    32,
                    8,
                    1,
                    0,
                    ws.stream,
                    args.as_mut_ptr(),
                    null_mut(),
                )
            },
            "cuLaunchKernel transposed gated activation",
        )
    }
    pub(super) fn attention(
        &self,
        x: DevPtr,
        w: DevPtr,
        y: DevPtr,
        size: &crate::rows::RunSize,
    ) -> Result<bool> {
        let [groups, heads, m, n] = size.shape[..4] else {
            unreachable!()
        };
        let k = size.width;
        if size.rank != 4 || m != 512 || !matches!((n, k), (512, 128) | (128, 512)) {
            return Ok(false);
        }
        let xs = &size.strides;
        let ws = &size.rhs_strides;
        let (xa, ldx) = if xs[3] == 1 && xs[2] >= k {
            (0, xs[2])
        } else if xs[2] == 1 && xs[3] >= m {
            (1, xs[3])
        } else {
            return Ok(false);
        };
        let (wa, ldw) = if ws[3] == 1 && ws[2] >= n {
            (0, ws[2])
        } else if ws[2] == 1 && ws[3] >= k {
            (1, ws[3])
        } else {
            return Ok(false);
        };
        if [heads, ldx, ldw].iter().any(|v| *v > i32::MAX as u32) {
            return Ok(false);
        }
        for i in 0..u64::from(groups) {
            let status = unsafe {
                (self.batched)(
                    self.handle,
                    wa,
                    xa,
                    n as i32,
                    m as i32,
                    k as i32,
                    &1.,
                    w + 4 * i * u64::from(ws[0]),
                    ldw as i32,
                    ws[1].into(),
                    x + 4 * i * u64::from(xs[0]),
                    ldx as i32,
                    xs[1].into(),
                    &0.,
                    y + 4 * i * u64::from(heads) * u64::from(m * n),
                    n as i32,
                    (m * n).into(),
                    heads as i32,
                )
            };
            if status != 0 {
                return Err(Error::Device("cublasSgemmStridedBatched"));
            }
        }
        Ok(true)
    }
}

impl Drop for Blas {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            require(unsafe { (self.destroy)(self.handle) }, "cublasDestroy");
        }
    }
}
