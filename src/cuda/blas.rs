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
    unjoined: Arc<BatchKernel>,
    transpose: Arc<BatchKernel>,
    float_t: Arc<BatchKernel>,
    glu_t: Arc<BatchKernel>,
    // Dynamic shared memory bytes for the three tile launches: generated tiles declare it at launch,
    // stock's are static.
    tile_shared: u32,
    scratch: Option<Allocation>,
    // Owned so cuBLAS keeps its workspace for the handle's lifetime.
    _workspace: Allocation,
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
        let destroy = symbol!("cublasDestroy_v2", unsafe extern "C" fn(Handle) -> i32);
        let gemm = symbol!("cublasGemmEx", Gemm);
        let batched = symbol!("cublasSgemmStridedBatched", BatchGemm);
        let workspace = Allocation::new(4 * 1024 * 1024)?;
        let mut handle = null_mut();
        if unsafe { create(&mut handle) } != 0 {
            return Ok(None);
        }
        // Kernels load only once cuBLAS is usable, so a host without it compiles nothing; a failed
        // load is an error, never a fall back to the hand kernels.
        let kernels = if unsafe { set_stream(handle, stream) } != 0
            || unsafe { set_workspace(handle, workspace.ptr, workspace.bytes) } != 0
        {
            Ok(None)
        } else {
            Self::kernels().map(Some)
        };
        let Ok(Some(([widen, unjoined, transpose, float_t, glu_t], tile_shared))) = kernels else {
            require(unsafe { destroy(handle) }, "cublasDestroy");
            return kernels.map(|_| None);
        };
        Ok(Some(Self {
            handle,
            destroy,
            gemm,
            batched,
            widen,
            unjoined,
            transpose,
            float_t,
            glu_t,
            tile_shared,
            scratch: None,
            _workspace: workspace,
        }))
    }

    fn kernels() -> Result<([Arc<BatchKernel>; 5], u32)> {
        let native = || BatchKernel::get(&WIDEN, PTX, c"widen");
        let widen = if !generated::stock() && Entry::Widen.enabled() {
            generated::load(generated::Helper::Widen)?.0
        } else {
            native()?
        };
        let unjoined = if select::EXPERIMENT {
            widen.clone()
        } else {
            native()?
        };
        if !generated::stock() && Entry::Tiles.enabled() {
            use generated::{load, Helper};
            let tiles = [
                load(Helper::Widet)?,
                load(Helper::TransposeF32)?,
                load(Helper::GatedT)?,
            ];
            let shared = tiles.iter().map(|t| t.1).max().unwrap();
            let [t, f, g] = tiles.map(|t| t.0);
            return Ok(([widen, unjoined, t, f, g], shared));
        }
        Ok((
            [
                widen,
                unjoined,
                BatchKernel::get(&TRANSPOSE, PTX, c"widet")?,
                BatchKernel::get(&FT, PTX, c"transpose_f32")?,
                BatchKernel::get(&GT, PTX, c"gated_t")?,
            ],
            0,
        ))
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
        let (kernel, gx, gy, bx, by, shared) = if transpose {
            (
                self.transpose.function,
                k / 32,
                n / 32,
                32,
                8,
                self.tile_shared,
            )
        } else {
            let kernel = if m == 512 {
                &self.unjoined
            } else {
                &self.widen
            };
            (kernel.function, 256, 1, 256, 1, 0)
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
                    shared,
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
                        self.tile_shared,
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
                    self.tile_shared,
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

// The four helper kernels of widen.cu, generated at `reserve_blas` in place of widen.ptx.
#[cfg(tensil_cubecl)]
mod generated {
    use super::BatchKernel;
    use crate::{Error, Result};
    use cubecl::ir::FuncOpExt;
    use cubecl_core::{self as cubecl, prelude::*, Compiler};
    use cubecl_cpp::{shared::CppCompiler, target::Cuda};
    use std::ffi::{CStr, CString};
    use std::sync::Arc;

    // Stock `widen`: each BF16 of four per step becomes its f32 bits, grid-stride over `count` steps, loading
    // and storing the four as one vector like stock's `ushort4` and `uint4`.
    #[cube(no_debug_symbols)]
    fn widen(src: &[Vector<u16, Const<4>>], dst: &mut [Vector<u32, Const<4>>], count: u32) {
        let mut i = CUBE_POS_X * 256 + UNIT_POS_X;
        while i < count {
            dst[i as usize] =
                Vector::<u32, Const<4>>::cast_from(src[i as usize]) << Vector::new(16u32);
            i += CUBE_COUNT_X * 256;
        }
    }

    // Stock `widet`: BF16 widened through a 32x32 tile in shared memory padded to 33, written transposed.
    #[cube(no_debug_symbols)]
    fn widet(w: &[u16], y: &mut [f32], k: u32, n: u32) {
        let mut tile = Shared::<[f32]>::new_slice(32 * 33usize);
        let (tx, ty) = (UNIT_POS_X, UNIT_POS_Y);
        let ix = CUBE_POS_X * 32 + tx;
        let iy = CUBE_POS_Y * 32 + ty;
        #[unroll]
        for i in 0..4u32 {
            tile[((ty + i * 8) * 33 + tx) as usize] =
                f32::reinterpret(u32::cast_from(w[((iy + i * 8) * k + ix) as usize]) << 16);
        }
        sync_cube();
        let ox = CUBE_POS_Y * 32 + tx;
        let oy = CUBE_POS_X * 32 + ty;
        #[unroll]
        for i in 0..4u32 {
            y[((oy + i * 8) * n + ox) as usize] = tile[(tx * 33 + ty + i * 8) as usize];
        }
    }

    // Stock `transpose_f32`: the same tile without widening.
    #[cube(no_debug_symbols)]
    fn transpose_f32(w: &[f32], y: &mut [f32], k: u32, n: u32) {
        let mut tile = Shared::<[f32]>::new_slice(32 * 33usize);
        let (tx, ty) = (UNIT_POS_X, UNIT_POS_Y);
        let ix = CUBE_POS_X * 32 + tx;
        let iy = CUBE_POS_Y * 32 + ty;
        #[unroll]
        for i in 0..4u32 {
            tile[((ty + i * 8) * 33 + tx) as usize] = w[((iy + i * 8) * k + ix) as usize];
        }
        sync_cube();
        let ox = CUBE_POS_Y * 32 + tx;
        let oy = CUBE_POS_X * 32 + ty;
        #[unroll]
        for i in 0..4u32 {
            y[((oy + i * 8) * n + ox) as usize] = tile[(tx * 33 + ty + i * 8) as usize];
        }
    }

    // Stock `gated_t`: SiLU of g times u for the fixed 512x8960 shape, written transposed.
    #[cube(no_debug_symbols)]
    fn gated_t(g: &[f32], u: &[f32], y: &mut [f32]) {
        let mut tile = Shared::<[f32]>::new_slice(32 * 33usize);
        let (tx, ty) = (UNIT_POS_X, UNIT_POS_Y);
        let ix = CUBE_POS_X * 32 + tx;
        let iy = CUBE_POS_Y * 32 + ty;
        #[unroll]
        for i in 0..4u32 {
            let j = ((iy + i * 8) * 512 + ix) as usize;
            let a = g[j];
            let e = f32::exp(-f32::abs(a));
            tile[((ty + i * 8) * 33 + tx) as usize] =
                (a * (select(a < 0.0f32, e, 1.0f32) / (1.0f32 + e))) * u[j];
        }
        sync_cube();
        let ox = CUBE_POS_Y * 32 + tx;
        let oy = CUBE_POS_X * 32 + ty;
        #[unroll]
        for i in 0..4u32 {
            y[((oy + i * 8) * 8960 + ox) as usize] = tile[(tx * 33 + ty + i * 8) as usize];
        }
    }

    macro_rules! slice {
        ($s:expr, $ty:ty, $binding:expr) => {{
            let s = $s;
            let p = s.global($binding, None, <$ty>::__expand_as_type(s));
            slice::from_raw_parts::<$ty>(s, p, 0usize.into_expand(s), usize::MAX.into_expand(s))
        }};
    }

    fn u32_arg(s: &Scope) -> NativeExpand<u32> {
        let id = s
            .state()
            .entry_func
            .push_argument(s.ctx(), u32::__expand_as_type(s));
        s.kernel_arg(id).into()
    }

    #[derive(Clone, Copy, Debug)]
    pub(super) enum Helper {
        Widen,
        Widet,
        TransposeF32,
        GatedT,
    }

    impl Helper {
        fn entry(self) -> &'static CStr {
            match self {
                Helper::Widen => c"widen",
                Helper::Widet => c"widet",
                Helper::TransposeF32 => c"transpose_f32",
                Helper::GatedT => c"gated_t",
            }
        }
    }

    // The text of one entry with stock's parameters in stock's order, and the dynamic shared memory bytes
    // its launch must pass.
    pub(super) fn source(helper: Helper) -> Result<(CString, u32)> {
        #[cfg(test)]
        LOWERED.set(LOWERED.get() + 1);
        let dim = match helper {
            Helper::Widen => CubeDim::new_1d(256),
            _ => CubeDim::new_2d(32, 8),
        };
        let b = KernelBuilder::new(
            KernelSettings::new(dim.into(), ExecutionMode::Unchecked, AddressType::U64)
                .no_contraction()
                .no_debug_info()
                .kernel_name(helper.entry().to_str().unwrap()),
        );
        let s = &b.scope;
        match helper {
            Helper::Widen => {
                let (src, mut dst) = (
                    slice!(s, Vector<u16, Const<4>>, 0),
                    slice!(s, Vector<u32, Const<4>>, 1),
                );
                widen::expand(s, &src, &mut dst, u32_arg(s));
            }
            Helper::Widet => {
                let (w, mut y) = (slice!(s, u16, 0), slice!(s, f32, 1));
                let (k, n) = (u32_arg(s), u32_arg(s));
                widet::expand(s, &w, &mut y, k, n);
            }
            Helper::TransposeF32 => {
                let (w, mut y) = (slice!(s, f32, 0), slice!(s, f32, 1));
                let (k, n) = (u32_arg(s), u32_arg(s));
                transpose_f32::expand(s, &w, &mut y, k, n);
            }
            Helper::GatedT => {
                let (g, u, mut y) = (slice!(s, f32, 0), slice!(s, f32, 1), slice!(s, f32, 2));
                gated_t::expand(s, &g, &u, &mut y);
            }
        }
        let lowered = CppCompiler::<Cuda>::default()
            .compile(b.build(), &Default::default())
            .map_err(|_| Error::Device("could not lower a CUDA BLAS helper"))?;
        let shared = lowered.shared_memory_size as u32;
        let source = CString::new(lowered.source)
            .map_err(|_| Error::Invalid("invalid CUDA BLAS helper source"))?;
        Ok((source, shared))
    }

    pub(super) fn load(helper: Helper) -> Result<(Arc<BatchKernel>, u32)> {
        let (source, shared) =
            source(helper).inspect_err(super::super::nvrtc::diagnostic(helper.entry(), "lower"))?;
        Ok((super::super::nvrtc::load(&source, helper.entry())?, shared))
    }

    #[cfg(test)]
    thread_local!(pub(in super::super) static LOWERED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) });

    #[cfg(test)]
    thread_local!(pub(in super::super) static STOCK_BLAS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

    pub(super) fn stock() -> bool {
        #[cfg(test)]
        return STOCK_BLAS.get();
        #[cfg(not(test))]
        false
    }
}

// The tile launches pass these bytes, so each must cover stock's static 32x33 f32 tile.
#[cfg(all(test, tensil_cubecl))]
#[test]
fn blas_helpers_lower_with_the_stock_shared_memory() -> Result<()> {
    use generated::{source, Helper};
    for (helper, bytes) in [
        (Helper::Widen, 0),
        (Helper::Widet, 4224),
        (Helper::TransposeF32, 4224),
        (Helper::GatedT, 4224),
    ] {
        assert_eq!(source(helper)?.1, bytes, "{helper:?}");
    }
    Ok(())
}

// Generated against stock `widen.cu` in the same process, bit for bit, through every helper: widen past one
// grid stride (98,304 groups for 65,536 threads), widet at m = 512 on two tile counts, and gated_long's
// transposes and gated activation. The widened scratch must equal the shifted (and for widet, transposed)
// BF16 words, with -0 and a subnormal on both sides of the first stride; it is prefilled with other bits.
// Both arms request the same cuBLAS algorithm per GEMM, including the default (-1).
#[cfg(all(test, tensil_cubecl))]
#[test]
#[ignore = "requires cuBLAS 12 on sm_61 or opt-in sm_75"]
fn generated_blas_helpers_match_the_stock_kernels() -> Result<()> {
    use generated::{LOWERED, STOCK_BLAS};
    let value = |i: usize, seed: usize| {
        (((i * 2654435761 + seed * 40503) % 4093) as f32 / 1536. - 1.33) * [1e-3, 1., 40.][i % 3]
    };
    let words = |n: usize, seed: usize| -> Vec<u16> {
        (0..n)
            .map(|i| match i {
                7 | 300_001 => 0x0001,
                11 | 300_002 => 0x8000,
                _ => (value(i, seed).to_bits() >> 16) as u16,
            })
            .collect()
    };
    let bf16 = |n: usize, seed: usize| -> Vec<u8> {
        words(n, seed)
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect()
    };
    let f32s = |n: usize, seed: usize| -> Vec<u8> {
        (0..n).flat_map(|i| value(i, seed).to_le_bytes()).collect()
    };
    let upload = |data: Vec<u8>| -> Result<Allocation> {
        let a = Allocation::new(data.len())?;
        a.upload(&data)?;
        Ok(a)
    };
    let read = |a: &Allocation| -> Result<Vec<u8>> {
        let mut v = vec![0; a.bytes];
        a.download(&mut v)?;
        Ok(v)
    };
    let filled = |bytes: usize| -> Result<Allocation> { upload(vec![0x5a; bytes]) };
    let (m, k, n) = (512usize, 1536usize, 8960usize);
    let mut runs = Vec::new();
    // Held until both passes ran, so the generated pass cannot reuse the stock pass's memory and results.
    let (mut workspaces, mut kept) = (Vec::new(), Vec::new());
    for stock in [true, false] {
        STOCK_BLAS.set(stock);
        let before = LOWERED.get();
        let opened = Workspace::new().and_then(|mut ws| {
            ws.reserve_blas(k * (n + m) * 4)?;
            Ok(ws)
        });
        STOCK_BLAS.set(false);
        workspaces.push(opened?);
        let ws = workspaces.last().unwrap();
        assert_eq!(LOWERED.get() - before, if stock { 0 } else { 4 });
        let blas = ws.blas_for(true)?.expect("cuBLAS 12 on a supported device");
        let _current = ws.context.push()?;
        let mut bits = Vec::new();
        let scratch = blas.scratch.as_ref().unwrap();
        for [k, n, m] in [
            [1536u32, 256, 7],
            [1536, 256, 512],
            [64, 96, 512],
            [1536, 1536, 512],
            [8960, 1536, 512],
        ] {
            let (k, n, m) = (k as usize, n as usize, m as usize);
            let source = words(k * n, 3);
            let want: Vec<u8> = (0..k * n)
                .flat_map(|i| {
                    let at = if m == 512 { i % n * k + i / n } else { i };
                    (u32::from(source[at]) << 16).to_le_bytes()
                })
                .collect();
            scratch.upload(&[0xa5; 4].repeat(k * n))?;
            let w = upload(bf16(k * n, 3))?;
            let x = upload(f32s(m * k, 5))?;
            let y = upload(vec![if stock { 0xa5 } else { 0x5a }; m * n * 4])?;
            assert!(blas.projection(ws, w.ptr, x.ptr, y.ptr, [k as u32, n as u32, m as u32])?);
            ws.drain();
            let mut widened = vec![0; k * n * 4];
            scratch.download(&mut widened)?;
            assert!(widened == want, "stock {stock}, {k}x{n}x{m} scratch");
            bits.push(read(&y)?);
            kept.extend([w, x, y]);
        }
        let x = upload(f32s(m * k, 13))?;
        let w = [upload(bf16(n * k, 17))?, upload(bf16(n * k, 19))?];
        let out = [filled(m * n * 4)?, filled(m * n * 4)?];
        let dst = filled(m * n * 4)?;
        scratch.upload(&vec![0x5a; scratch.bytes])?;
        blas.gated_long(
            ws,
            x.ptr,
            [w[0].ptr, w[1].ptr],
            [out[0].ptr, out[1].ptr],
            dst.ptr,
        )?;
        ws.drain();
        bits.extend([read(&out[0])?, read(&out[1])?, read(&dst)?]);
        runs.push(bits);
        kept.extend([x, dst]);
        kept.extend(w.into_iter().chain(out));
    }
    for (i, (want, got)) in runs[0].iter().zip(&runs[1]).enumerate() {
        assert!(want == got, "output {i}");
    }
    Ok(())
}
