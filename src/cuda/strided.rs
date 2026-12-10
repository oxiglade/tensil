use super::BatchKernel;
use crate::rows::RunSize;
use crate::{Error, Result};
use cubecl::ir::types::{PointerType, RuntimeArrayType};
use cubecl::ir::{AddressSpace, FuncOpExt};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Cuda};
use std::ffi::{CStr, CString};
use std::sync::{Arc, Mutex, Weak};

// The kernels take `RunSize` by value as stock's 204-byte `.param`, so the launch passes the same pointer.
const _: () = {
    assert!(size_of::<RunSize>() == 204 && align_of::<RunSize>() == 4);
    assert!(std::mem::offset_of!(RunSize, rows) == 0);
    assert!(std::mem::offset_of!(RunSize, width) == 4);
    assert!(std::mem::offset_of!(RunSize, rank) == 8);
    assert!(std::mem::offset_of!(RunSize, shape) == 12);
    assert!(std::mem::offset_of!(RunSize, strides) == 76);
    assert!(std::mem::offset_of!(RunSize, rhs_strides) == 140);
};

#[cube(no_debug_symbols)]
fn thread() -> u32 {
    CUBE_POS_X * 128 + UNIT_POS_X
}

// The stock `matmul`: one output per thread, the contraction split into even and odd partial sums.
#[cube(no_debug_symbols)]
fn matmul(lhs: &[f32], rhs: &[f32], out: &mut [f32], s: RunSize) {
    let i = thread();
    if i < s.rows {
        let m_axis = s.rank - 2;
        let n_axis = s.rank - 1;
        let n = s.shape[n_axis as usize];
        let m = s.shape[m_axis as usize];
        let row = i / n;
        let mut batch = row / m;
        let mut left = u64::cast_from(row % m) * u64::cast_from(s.strides[m_axis as usize]);
        let mut right = u64::cast_from(i % n) * u64::cast_from(s.rhs_strides[n_axis as usize]);
        let mut axis = m_axis;
        while axis > 0 {
            let extent = s.shape[(axis - 1) as usize];
            let coord = batch % extent;
            left += u64::cast_from(coord) * u64::cast_from(s.strides[(axis - 1) as usize]);
            right += u64::cast_from(coord) * u64::cast_from(s.rhs_strides[(axis - 1) as usize]);
            batch /= extent;
            axis -= 1;
        }
        let ls = u64::cast_from(s.strides[n_axis as usize]);
        let rs = u64::cast_from(s.rhs_strides[m_axis as usize]);
        let mut even = 0.0f32;
        let mut odd = 0.0f32;
        let mut t = 0u32;
        while t < s.width {
            let p = lhs[(left + u64::cast_from(t) * ls) as usize]
                * rhs[(right + u64::cast_from(t) * rs) as usize];
            if t & 1 == 0 {
                even += p;
            } else {
                odd += p;
            }
            t += 1;
        }
        out[i as usize] = even + odd;
    }
}

// The stock `view_copy`: gathers one element of 1, 2 or 4 bytes per thread through the view's strides.
#[allow(clippy::too_many_arguments)]
#[cube(no_debug_symbols)]
fn view_copy(
    in8: &[u8],
    in16: &[u16],
    in32: &[u32],
    out8: &mut [u8],
    out16: &mut [u16],
    out32: &mut [u32],
    s: RunSize,
    bytes: u32,
) {
    let i = thread();
    if i < s.rows {
        let mut source = 0u64;
        let mut index = i;
        let mut axis = s.rank;
        while axis > 0 {
            let n = s.shape[(axis - 1) as usize];
            source += u64::cast_from(index % n) * u64::cast_from(s.strides[(axis - 1) as usize]);
            index /= n;
            axis -= 1;
        }
        if bytes == 1 {
            out8[i as usize] = in8[source as usize];
        } else if bytes == 2 {
            out16[i as usize] = in16[source as usize];
        } else {
            out32[i as usize] = in32[source as usize];
        }
    }
}

// The stock `concat_rows`: each output row is a row of a, then of b, then of c, widths strides[0..3].
#[allow(clippy::too_many_arguments)]
#[cube(no_debug_symbols)]
fn concat_rows(
    a8: &[u8],
    a16: &[u16],
    a32: &[u32],
    b8: &[u8],
    b16: &[u16],
    b32: &[u32],
    c8: &[u8],
    c16: &[u16],
    c32: &[u32],
    out8: &mut [u8],
    out16: &mut [u16],
    out32: &mut [u32],
    s: RunSize,
    bytes: u32,
) {
    let i = thread();
    if i < s.rows {
        let mut col = i % s.width;
        let row = i / s.width;
        let mut width = s.strides[0];
        let mut side = 0u32;
        if col >= width {
            col -= width;
            width = s.strides[1];
            side = 1;
            if col >= width {
                col -= width;
                width = s.strides[2];
                side = 2;
            }
        }
        let j = (row * width + col) as usize;
        let at = i as usize;
        if bytes == 4 {
            out32[at] = if side == 0 {
                a32[j]
            } else if side == 1 {
                b32[j]
            } else {
                c32[j]
            };
        } else if bytes == 2 {
            out16[at] = if side == 0 {
                a16[j]
            } else if side == 1 {
                b16[j]
            } else {
                c16[j]
            };
        } else {
            out8[at] = if side == 0 {
                a8[j]
            } else if side == 1 {
                b8[j]
            } else {
                c8[j]
            };
        }
    }
}

fn builder(name: &str) -> KernelBuilder {
    KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(128).into(),
            ExecutionMode::Unchecked,
            AddressType::U64,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name(name),
    )
}

// `slice!(s, T, ptr)` views a pointer as an unbounded slice; `words!(s, b)` views binding b as u8, u16
// and u32, each cast naming that binding so a written buffer does not make a read-only one mutable.
macro_rules! slice {
    ($s:expr, $ty:ty, $ptr:expr) => {
        slice::from_raw_parts::<$ty>($s, $ptr, 0usize.into_expand($s), usize::MAX.into_expand($s))
    };
}
macro_rules! words {
    ($s:expr, $binding:expr) => {{
        let s = $s;
        let raw = s.global($binding, None, u8::__expand_as_type(s));
        let cast = |elem| {
            let ctx = s.ctx_mut();
            let array = RuntimeArrayType::get(ctx, elem);
            let ptr = PointerType::get(ctx, array.into(), AddressSpace::Global($binding));
            reinterpret_value(s, raw, ptr.to_handle())
        };
        (
            slice!(s, u8, raw),
            slice!(s, u16, cast(u16::__expand_as_type(s))),
            slice!(s, u32, cast(u32::__expand_as_type(s))),
        )
    }};
}

fn size_arg(s: &Scope) -> <RunSize as CubeType>::ExpandType {
    let arg = s
        .state()
        .entry_func
        .push_argument(s.ctx(), RunSize::__expand_as_type(s));
    // Fields are read through a pointer, so the by-value argument is copied to a local first.
    let local = s.create_local_mut(RunSize::__expand_as_type(s), None);
    s.register(&cubecl::ir::dialect::memory::StoreOp::new(
        s.ctx_mut(),
        local,
        s.kernel_arg(arg),
    ));
    <RunSize as HostShareable>::__expand_runtime_place(s, local.into())
}

fn u32_arg(s: &Scope) -> NativeExpand<u32> {
    let id = s
        .state()
        .entry_func
        .push_argument(s.ctx(), u32::__expand_as_type(s));
    s.kernel_arg(id).into()
}

fn lower(b: KernelBuilder, what: &'static str) -> Result<CString> {
    #[cfg(test)]
    LOWERED.set(LOWERED.get() + 1);
    let lowered = CppCompiler::<Cuda>::default()
        .compile(b.build(), &Default::default())
        .map_err(|_| Error::Device(what))?;
    CString::new(lowered.source).map_err(|_| Error::Invalid(what))
}

// Stock's four parameters (lhs, rhs, output, size).
fn matmul_source() -> Result<CString> {
    let b = builder("matmul");
    let s = &b.scope;
    let lhs = slice!(s, f32, s.global(0, None, f32::__expand_as_type(s)));
    let rhs = slice!(s, f32, s.global(1, None, f32::__expand_as_type(s)));
    let mut out = slice!(s, f32, s.global(2, None, f32::__expand_as_type(s)));
    let size = size_arg(s);
    matmul::expand(s, &lhs, &rhs, &mut out, size);
    lower(b, "could not lower CUDA matmul")
}

// Stock's four parameters (input, output, size, element_bytes).
fn view_source() -> Result<CString> {
    let b = builder("view_copy");
    let s = &b.scope;
    let x = words!(s, 0);
    let mut y = words!(s, 1);
    let size = size_arg(s);
    let bytes = u32_arg(s);
    view_copy::expand(
        s, &x.0, &x.1, &x.2, &mut y.0, &mut y.1, &mut y.2, size, bytes,
    );
    lower(b, "could not lower CUDA view_copy")
}

// Stock's six parameters (a, b, c, out, size, bytes).
fn concat_source() -> Result<CString> {
    let k = builder("concat_rows");
    let s = &k.scope;
    let (a, b, c) = (words!(s, 0), words!(s, 1), words!(s, 2));
    let mut y = words!(s, 3);
    let size = size_arg(s);
    let bytes = u32_arg(s);
    concat_rows::expand(
        s, &a.0, &a.1, &a.2, &b.0, &b.1, &b.2, &c.0, &c.1, &c.2, &mut y.0, &mut y.1, &mut y.2,
        size, bytes,
    );
    lower(k, "could not lower CUDA concat_rows")
}

#[cfg(test)]
thread_local!(pub(super) static LOWERED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) });

#[cfg(test)]
thread_local!(pub(super) static STOCK_STRIDED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

pub(super) fn stock() -> bool {
    #[cfg(test)]
    return STOCK_STRIDED.get();
    #[cfg(not(test))]
    false
}

// One module per kernel while any plan holds it; the text depends on nothing.
fn load(
    cache: &Mutex<Weak<BatchKernel>>,
    source: fn() -> Result<CString>,
    entry: &CStr,
) -> Result<Arc<BatchKernel>> {
    let mut cached = cache.lock().unwrap();
    if let Some(loaded) = cached.upgrade() {
        return Ok(loaded);
    }
    let loaded = super::nvrtc::load(&source()?, entry)?;
    *cached = Arc::downgrade(&loaded);
    Ok(loaded)
}

pub(super) fn matmul_kernel() -> Result<Arc<BatchKernel>> {
    static CACHE: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());
    load(&CACHE, matmul_source, c"matmul")
}

pub(super) fn view_kernel() -> Result<Arc<BatchKernel>> {
    static CACHE: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());
    load(&CACHE, view_source, c"view_copy")
}

pub(super) fn concat_kernel() -> Result<Arc<BatchKernel>> {
    static CACHE: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());
    load(&CACHE, concat_source, c"concat_rows")
}

// matmul, view_copy and concat_rows against the stock kernels in the same process, bit for bit: matmul at rank 2
// with a row count that is not a multiple of 128, a broadcast (zero-stride) batch and rank 16; views of 1, 2 and 4
// bytes through a permutation, an offset narrow and rank 16; concat of unequal widths at each element size.
#[cfg(test)]
#[test]
#[ignore = "requires CUDA and a Pascal-capable NVRTC"]
fn generated_strided_matches_the_stock_kernels() -> Result<()> {
    use crate::{Device, Dim, Input, Outputs, Tensor};
    let device = Device::Cuda;
    let value = |i: usize| f32::from_bits((i as u32).wrapping_mul(0x9e37_79b1) & 0xbf7f_ffff);
    macro_rules! case {
        ($what:expr, [$($input:ident / $buf:ident: $ty:ty = $shape:expr),*], $out:expr, $key:expr, $runs:expr) => {{
            let mut got = Vec::new();
            for stock in [true, false] {
                STOCK_STRIDED.set(stock);
                let before = LOWERED.get();
                let mut ws = device.workspace()?;
                let mut outputs = Outputs::new();
                let y = outputs.request(&$out);
                let plan = outputs.prepare(&mut ws);
                STOCK_STRIDED.set(false);
                let plan = plan?;
                assert_eq!(LOWERED.get() > before, !stock, "{}: generated kernels lowered", $what);
                let mut yb = y.reserve(device)?;
                let mut bits = Vec::new();
                for n in $runs {
                    // Each input gets its own salt, so reading one input's data from another changes bits.
                    let mut salt = 0;
                    $(salt += 7919;
                    let mut $buf = $input.reserve(device)?;
                    $buf.fill($shape(n), |i| <$ty>::from_value(value(i + salt)))?;)*
                    yb.poison(if stock { 0xa5 } else { 0x5a })?;
                    plan.run(&mut ws, [$($input.bind(&$buf)),*], [y.bind(&mut yb)])?;
                    bits.push(yb.read()?.iter().map($key).collect::<Vec<u32>>());
                }
                got.push(bits);
            }
            assert_eq!(got[0], got[1], "{}", $what);
        }};
    }
    trait FromValue {
        fn from_value(v: f32) -> Self;
    }
    impl FromValue for f32 {
        fn from_value(v: f32) -> Self {
            v
        }
    }
    impl FromValue for u16 {
        fn from_value(v: f32) -> Self {
            (v.to_bits() >> 16) as u16
        }
    }
    impl FromValue for u8 {
        fn from_value(v: f32) -> Self {
            (v.to_bits() >> 24) as u8
        }
    }
    let f = |v: &f32| v.to_bits();

    let rows = Dim::dynamic(1..=300)?;
    let (a, b) = (Input::new((rows, 7))?, Input::new((7, 5))?);
    case!("matmul rank 2", [a / ab: f32 = |n| [n, 7], b / bb: f32 = |_| [7, 5]],
        Tensor::input(&a).matmul(&Tensor::input(&b))?, f, [300, 1, 129]);
    let (a, b) = (
        Input::new((2, 3, Dim::dynamic(1..=9)?, 4))?,
        Input::new((1, 3, 4, 6))?,
    );
    case!("matmul broadcast batch", [a / ab: f32 = |n| [2, 3, n, 4], b / bb: f32 = |_| [1, 3, 4, 6]],
        Tensor::input(&a).matmul(&Tensor::input(&b))?, f, [9, 2]);
    let mut ls = [1usize; 16];
    ls[12..].copy_from_slice(&[2, 2, 3, 5]);
    let mut rs = [1usize; 16];
    rs[13..].copy_from_slice(&[2, 5, 3]);
    let (a, b) = (Input::<16>::new(ls)?, Input::<16>::new(rs)?);
    case!("matmul rank 16", [a / ab: f32 = |_| ls, b / bb: f32 = |_| rs],
        Tensor::input(&a).matmul(&Tensor::input(&b))?, f, [0]);

    let x = Input::<3, f32>::new((Dim::dynamic(1..=40)?, 3, 5))?;
    case!("view f32 permute", [x / xb: f32 = |n| [n, 3, 5]],
        Tensor::input(&x).permute([2, 0, 1])?, f, [40, 1, 17]);
    case!("view f32 narrow", [x / xb: f32 = |n| [n, 3, 5]],
        Tensor::input(&x).narrow(2, 2, 3)?.permute([1, 0, 2])?, f, [40, 3]);
    let x = Input::<3, u16>::new((Dim::dynamic(1..=40)?, 3, 5))?;
    case!("view u16 permute", [x / xb: u16 = |n| [n, 3, 5]],
        Tensor::input(&x).narrow(1, 1, 2)?.permute([2, 1, 0])?, |&v: &u16| u32::from(v), [40, 7]);
    let x = Input::<3, u8>::new((Dim::dynamic(1..=40)?, 3, 5))?;
    case!("view u8 permute", [x / xb: u8 = |n| [n, 3, 5]],
        Tensor::input(&x).permute([1, 2, 0])?, |&v: &u8| u32::from(v), [40, 5]);
    let mut shape = [1usize; 16];
    shape[..4].copy_from_slice(&[2, 3, 2, 4]);
    let mut axes: [usize; 16] = std::array::from_fn(|i| i);
    axes[..4].copy_from_slice(&[3, 1, 0, 2]);
    let x = Input::<16, f32>::new(shape)?;
    case!("view rank 16", [x / xb: f32 = |_| shape], Tensor::input(&x).permute(axes)?, f, [0]);

    macro_rules! joined {
        ($ty:ty, $key:expr) => {{
            let n = Dim::dynamic(1..=33)?;
            let (a, b, c) = (
                Input::<3, $ty>::new((2, 1, n))?,
                Input::<3, $ty>::new((2, 2, n))?,
                Input::<3, $ty>::new((2, 3, n))?,
            );
            let (x, y, z) = (Tensor::input(&a), Tensor::input(&b), Tensor::input(&c));
            case!(concat!("concat ", stringify!($ty)),
                [a / ab: $ty = |n| [2, 1, n], b / bb: $ty = |n| [2, 2, n], c / cb: $ty = |n| [2, 3, n]],
                Tensor::concat(&[&x, &y, &z], 1)?, $key, [33, 1, 20]);
        }};
    }
    let n = Dim::dynamic(1..=33)?;
    let (a, b) = (
        Input::<3, f32>::new((2, 2, n))?,
        Input::<3, f32>::new((2, 1, n))?,
    );
    case!(
        "concat of two",
        [a / ab: f32 = |n| [2, 2, n], b / bb: f32 = |n| [2, 1, n]],
        Tensor::concat(&[&Tensor::input(&a), &Tensor::input(&b)], 1)?,
        f,
        [33, 1]
    );
    joined!(f32, f);
    joined!(u16, |&v: &u16| u32::from(v));
    joined!(u8, |&v: &u8| u32::from(v));
    Ok(())
}

// The launches pass stock's parameter arrays, so the generated entries must keep stock's signatures.
#[cfg(test)]
#[test]
fn generated_strided_entries_take_stock_parameters() -> Result<()> {
    for (source, want) in [
        (
            matmul_source()?,
            &["float const*", "float const*", "float *", "struct_"][..],
        ),
        (
            view_source()?,
            &["uint8_t const*", "uint8_t *", "struct_", "uint32_t const"],
        ),
        (
            concat_source()?,
            &[
                "uint8_t const*",
                "uint8_t const*",
                "uint8_t const*",
                "uint8_t *",
                "struct_",
                "uint32_t const",
            ],
        ),
    ] {
        let text = source.to_str().unwrap();
        let entry = text.lines().find(|l| l.contains("__global__")).unwrap();
        let params = &entry[entry.rfind('(').unwrap() + 1..entry.rfind(')').unwrap()];
        let got: Vec<&str> = params.split(", ").collect();
        assert_eq!(got.len(), want.len(), "{entry}");
        for (p, w) in got.iter().zip(want) {
            // RunSize and the byte width go by value, as stock's launch passes them.
            let by_value = !w.ends_with('*');
            assert!(
                p.starts_with(w) && !(by_value && p.contains(['*', '&'])),
                "{entry}"
            );
        }
    }
    Ok(())
}
