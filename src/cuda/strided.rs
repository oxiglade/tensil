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

#[cfg(tensil_sm75_fast)]
#[cube(no_debug_symbols)]
fn score128(q: &[f32], k: &[f32], out: &mut [f32], s: RunSize) {
    let t = UNIT_POS_X;
    let n = s.shape[3usize];
    let first = CUBE_POS_X / 6 * 32;
    let pair = CUBE_POS_X % 6;
    let query = pair * 2 + t / 64;
    // Two padding columns put the even and odd lanes in different banks.
    let mut keys = Shared::<[f32]>::new_slice(32 * 130usize);
    let mut j = 0u32;
    while j < 32 && first + j < n {
        let offset = u64::cast_from(first + j) * 256 + u64::cast_from(pair / 3 * 128 + t);
        keys[(j * 130 + t) as usize] = k[offset as usize];
        j += 1;
    }
    sync_cube();
    let key = t / 2 % 32;
    let parity = t % 2;
    let mut sum = 0.0f32;
    if first + key < n {
        #[unroll]
        for i in 0..64u32 {
            let col = i * 2 + parity;
            sum += q[(query * 128 + col) as usize] * keys[(key * 130 + col) as usize];
        }
    }
    let odd = plane_shuffle_down(sum, 1u32);
    if parity == 0 && first + key < n {
        out[(query * n + first + key) as usize] = sum + odd;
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

// Stock `strided_copy`'s conversion between element codes F32 0, U32 1, I32 2, U16 3 and U8 4: F32 to an
// integer truncates and saturates, NaN to 0; an integer to F32 rounds; integer to integer keeps the bits.
#[cube(no_debug_symbols)]
fn cast_bits(value: u32, from: u32, to: u32) -> u32 {
    let mut out = value;
    if from == 0 {
        let f = f32::reinterpret(value);
        if f.is_nan() {
            out = 0u32;
        } else if to == 2 {
            out = if f <= f32::reinterpret(0xcf000000u32) {
                0x80000000u32
            } else if f >= f32::reinterpret(0x4f000000u32) {
                0x7fffffffu32
            } else {
                u32::reinterpret(i32::cast_from(f))
            };
        } else if f <= 0.0 {
            out = 0u32;
        } else if to == 1 && f >= f32::reinterpret(0x4f800000u32) {
            out = 0xffffffffu32;
        } else if to == 3 && f >= 65536.0 {
            out = 65535u32;
        } else if to == 4 && f >= 256.0 {
            out = 255u32;
        } else {
            out = u32::cast_from(f);
        }
    } else if to == 0 {
        out = if from == 2 {
            u32::reinterpret(f32::cast_from(i32::reinterpret(value)))
        } else {
            u32::reinterpret(f32::cast_from(value))
        };
    }
    out
}

// The stock `strided_copy`: element i of the view at `offset`, through `rank` (extent, stride) pairs
// innermost first, each stride a two's-complement word, loaded and stored at its element's width.
#[allow(clippy::too_many_arguments)]
#[cube(no_debug_symbols)]
fn strided_copy(
    in8: &[u8],
    in16: &[u16],
    in32: &[u32],
    out8: &mut [u8],
    out16: &mut [u16],
    out32: &mut [u32],
    metadata: &[u64],
    offset: u64,
    rank: u32,
    input_width: u32,
    output_width: u32,
    count: u32,
    input_dtype: u32,
    output_dtype: u32,
    numeric_cast: u32,
) {
    let i = thread();
    if i < count {
        let mut src = offset;
        let mut row = i;
        let mut axis = 0u32;
        while axis < rank {
            let pair = 2 * u64::cast_from(axis);
            let extent = u32::cast_from(metadata[pair as usize]);
            src += u64::cast_from(row % extent) * metadata[(pair + 1) as usize];
            row /= extent;
            axis += 1;
        }
        let at = src as usize;
        let mut value = if input_width == 1 {
            u32::cast_from(in8[at])
        } else if input_width == 2 {
            u32::cast_from(in16[at])
        } else {
            in32[at]
        };
        if numeric_cast != 0 {
            value = cast_bits(value, input_dtype, output_dtype);
        }
        let j = i as usize;
        if output_width == 1 {
            out8[j] = u8::cast_from(value);
        } else if output_width == 2 {
            out16[j] = u16::cast_from(value);
        } else {
            out32[j] = value;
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

fn arg<T: CubePrimitive>(s: &Scope) -> NativeExpand<T> {
    let id = s
        .state()
        .entry_func
        .push_argument(s.ctx(), T::__expand_as_type(s));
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
#[cfg(tensil_sm75_fast)]
pub(super) fn score_source() -> Result<(CString, u32)> {
    let b = builder("score128");
    let s = &b.scope;
    let lhs = slice!(s, f32, s.global(0, None, f32::__expand_as_type(s)));
    let rhs = slice!(s, f32, s.global(1, None, f32::__expand_as_type(s)));
    let mut out = slice!(s, f32, s.global(2, None, f32::__expand_as_type(s)));
    score128::expand(s, &lhs, &rhs, &mut out, size_arg(s));
    let lowered = CppCompiler::<Cuda>::default()
        .compile(b.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower CUDA score128"))?;
    let text =
        CString::new(lowered.source).map_err(|_| Error::Invalid("invalid CUDA score128 source"))?;
    Ok((text, lowered.shared_memory_size as u32))
}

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
    let bytes = arg::<u32>(s);
    view_copy::expand(
        s, &x.0, &x.1, &x.2, &mut y.0, &mut y.1, &mut y.2, size, bytes,
    );
    lower(b, "could not lower CUDA view_copy")
}

#[cube(no_debug_symbols)]
fn fixed_concat<T: Numeric>(a: &[T], b: &[T], c: &[T], out: &mut [T], #[comptime] w: [u32; 3]) {
    let i = thread();
    let width = comptime!(w[0] + w[1] + w[2]);
    let row = i / width;
    let col = i % width;
    if col < w[0] {
        out[i as usize] = a[(row * w[0] + col) as usize];
    } else if col < w[0] + w[1] {
        out[i as usize] = b[(row * w[1] + col - w[0]) as usize];
    } else {
        out[i as usize] = c[(row * w[2] + col - w[0] - w[1]) as usize];
    }
}

fn fixed_source<T: Numeric>(widths: [u32; 3]) -> Result<CString> {
    // Both grids have 512 rows, so every 128-thread block is full. The launch still passes size and bytes.
    let k = builder("concat_fixed");
    let s = &k.scope;
    let buf = |i| slice!(s, T, s.global(i, None, T::__expand_as_type(s)));
    let (a, b, c, mut out) = (buf(0), buf(1), buf(2), buf(3));
    size_arg(s);
    arg::<u32>(s);
    fixed_concat::expand::<T>(s, &a, &b, &c, &mut out, widths);
    lower(k, "could not lower CUDA concat_fixed")
}

// Stock's six parameters (a, b, c, out, size, bytes).
fn concat_source() -> Result<CString> {
    let k = builder("concat_rows");
    let s = &k.scope;
    let (a, b, c) = (words!(s, 0), words!(s, 1), words!(s, 2));
    let mut y = words!(s, 3);
    let size = size_arg(s);
    let bytes = arg::<u32>(s);
    concat_rows::expand(
        s, &a.0, &a.1, &a.2, &b.0, &b.1, &b.2, &c.0, &c.1, &c.2, &mut y.0, &mut y.1, &mut y.2,
        size, bytes,
    );
    lower(k, "could not lower CUDA concat_rows")
}

// Stock's eleven parameters (input, output, metadata, offset, rank, input_width, output_width, count,
// input_dtype, output_dtype, numeric_cast).
fn copy_source() -> Result<CString> {
    let b = builder("strided_copy");
    let s = &b.scope;
    let x = words!(s, 0);
    let mut y = words!(s, 1);
    let metadata = slice!(s, u64, s.global(2, None, u64::__expand_as_type(s)));
    let offset = arg::<u64>(s);
    let [rank, input_width, output_width, count, input_dtype, output_dtype, numeric_cast] =
        [(); 7].map(|_| arg::<u32>(s));
    strided_copy::expand(
        s,
        &x.0,
        &x.1,
        &x.2,
        &mut y.0,
        &mut y.1,
        &mut y.2,
        &metadata,
        offset,
        rank,
        input_width,
        output_width,
        count,
        input_dtype,
        output_dtype,
        numeric_cast,
    );
    lower(b, "could not lower CUDA strided_copy")
}

#[cfg(test)]
thread_local!(pub(super) static LOWERED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) });

// Generated copy plans prepared on this thread; a cached module needs no new lowering.
#[cfg(test)]
thread_local!(static COPIES: std::cell::Cell<u32> = const { std::cell::Cell::new(0) });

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

#[cfg(test)]
thread_local! {
    static EXPECTED: std::cell::Cell<(usize, &'static str)> = const { std::cell::Cell::new((0, "")) };
    static DISPATCHES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static LAUNCHES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn expect_concat(kernel: &BatchKernel, route: &'static str) {
    EXPECTED.set((kernel.function as usize, route));
}

#[cfg(test)]
pub(super) fn note_concat(kernel: &BatchKernel) {
    LAUNCHES.set(LAUNCHES.get() + 1);
    if EXPECTED.get().0 == kernel.function as usize {
        DISPATCHES.set(DISPATCHES.get() + 1);
    }
}

pub(super) fn concat_kernel(bytes: u32, fixed: Option<[u32; 3]>) -> Result<Arc<BatchKernel>> {
    static CACHE: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());
    static BYTE: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());
    static WORD: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());
    if let Some(w) = fixed {
        let cache = if bytes == 2 { &WORD } else { &BYTE };
        let kernel = BatchKernel::get_or_load(cache, || {
            let source = if bytes == 2 {
                fixed_source::<u16>(w)?
            } else {
                fixed_source::<u8>(w)?
            };
            super::nvrtc::load(&source, c"concat_fixed")
        })?;
        #[cfg(test)]
        expect_concat(&kernel, "fixed");
        return Ok(kernel);
    }
    let kernel = load(&CACHE, concat_source, c"concat_rows")?;
    #[cfg(test)]
    expect_concat(&kernel, "generic");
    Ok(kernel)
}

#[cfg(test)]
#[path = "../concat_race.rs"]
mod concat_race;

pub(super) fn copy_kernel() -> Result<Arc<BatchKernel>> {
    #[cfg(test)]
    COPIES.set(COPIES.get() + 1);
    static CACHE: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());
    load(&CACHE, copy_source, c"strided_copy")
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
    let byte_concat = &[
        "uint8_t const*",
        "uint8_t const*",
        "uint8_t const*",
        "uint8_t *",
        "struct_",
        "uint32_t const",
    ][..];
    for (source, want) in [
        (
            matmul_source()?,
            &["float const*", "float const*", "float *", "struct_"][..],
        ),
        (
            view_source()?,
            &["uint8_t const*", "uint8_t *", "struct_", "uint32_t const"],
        ),
        (concat_source()?, byte_concat),
        (fixed_source::<u8>([3001, 7, 1021])?, byte_concat),
        (
            fixed_source::<u16>([1024, 768, 64])?,
            &[
                "uint16_t const*",
                "uint16_t const*",
                "uint16_t const*",
                "uint16_t *",
                "struct_",
                "uint32_t const",
            ],
        ),
        (
            copy_source()?,
            &[
                "uint8_t const*",
                "uint8_t *",
                "uint64_t const*",
                "uint64_t const",
                "uint32_t const",
                "uint32_t const",
                "uint32_t const",
                "uint32_t const",
                "uint32_t const",
                "uint32_t const",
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

// strided_copy against the stock kernel in the same process, bit for bit: every cast between the five element
// types through a row program at 40, 1 and 17 rows, then casts and plain copies through a permuted, reversed and
// narrowed view and through a zero-stride, negative-stride, offset view. F32 sources hold NaN, ±inf, -0, values
// past each integer range and fractions.
#[cfg(test)]
#[test]
#[ignore = "requires CUDA and a Pascal-capable NVRTC"]
fn generated_strided_copy_matches_the_stock_kernel() -> Result<()> {
    use crate::{Device, Dim, Element, Input, Layout, Outputs, Tensor};
    fn casts<T: Element>(value: impl Fn(u32) -> T) -> Result<()> {
        let device = Device::Cuda;
        let x = Input::<2, T>::new((Dim::dynamic(1..=40)?, 3))?;
        let views = [
            Layout::contiguous([4, 5, 6])?
                .permute([2, 0, 1])?
                .slice(1, 3, 4, -1)?
                .narrow(2, 1, 3)?,
            Layout::strided(120, [2, 25, 3], [0, 4, -1], 9)?,
        ];
        let mut runs = Vec::new();
        for stock in [true, false] {
            STOCK_STRIDED.set(stock);
            let before = COPIES.get();
            let got = (|| -> Result<Vec<Vec<u32>>> {
                let mut ws = device.workspace()?;
                let mut outputs = Outputs::new();
                let t = Tensor::input(&x);
                let ys = (
                    outputs.request(&t.cast::<f32>()),
                    outputs.request(&t.cast::<u32>()),
                    outputs.request(&t.cast::<i32>()),
                    outputs.request(&t.cast::<u16>()),
                    outputs.request(&t.cast::<u8>()),
                );
                let plan = outputs.prepare(&mut ws)?;
                let mut xb = x.reserve(device)?;
                let mut bufs = (
                    ys.0.reserve(device)?,
                    ys.1.reserve(device)?,
                    ys.2.reserve(device)?,
                    ys.3.reserve(device)?,
                    ys.4.reserve(device)?,
                );
                let mut got = Vec::new();
                for n in [40usize, 1, 17] {
                    xb.fill([n, 3], |i| value((i + 5 * n) as u32))?;
                    let byte = if stock { 0xa5 } else { 0x5a };
                    bufs.0.poison(byte)?;
                    bufs.1.poison(byte)?;
                    bufs.2.poison(byte)?;
                    bufs.3.poison(byte)?;
                    bufs.4.poison(byte)?;
                    plan.run(
                        &mut ws,
                        [x.bind(&xb)],
                        [
                            ys.0.bind(&mut bufs.0),
                            ys.1.bind(&mut bufs.1),
                            ys.2.bind(&mut bufs.2),
                            ys.3.bind(&mut bufs.3),
                            ys.4.bind(&mut bufs.4),
                        ],
                    )?;
                    got.push(bufs.0.read()?.iter().map(|v| v.to_bits()).collect());
                    got.push(bufs.1.read()?.to_vec());
                    got.push(bufs.2.read()?.iter().map(|&v| v as u32).collect());
                    got.push(bufs.3.read()?.iter().map(|&v| v.into()).collect());
                    got.push(bufs.4.read()?.iter().map(|&v| v.into()).collect());
                }
                let mut src = device.reserve_io::<T>(120)?;
                src.fill([120], |i| value(i as u32 * 3 + 1))?;
                macro_rules! through {
                    ($view:expr, $plan:expr, $u:ty, $key:expr) => {{
                        let plan = $plan;
                        let mut out = device.reserve_io::<$u>($view.numel())?;
                        out.poison(if stock { 0xa5 } else { 0x5a })?;
                        plan.run_into(&mut ws, &src, &mut out)?;
                        got.push(out.read()?.iter().map($key).collect());
                    }};
                }
                for view in views {
                    through!(view, device.prepare_cast::<3, T, f32>(view)?, f32, |v| v
                        .to_bits());
                    through!(view, device.prepare_cast::<3, T, u32>(view)?, u32, |&v| v);
                    through!(view, device.prepare_cast::<3, T, i32>(view)?, i32, |&v| v
                        as u32);
                    through!(view, device.prepare_cast::<3, T, u16>(view)?, u16, |&v| v
                        .into());
                    through!(view, device.prepare_cast::<3, T, u8>(view)?, u8, |&v| v
                        .into());
                    through!(view, device.prepare_copy::<3, T>(view)?, T, |&v| v.bits());
                }
                Ok(got)
            })();
            STOCK_STRIDED.set(false);
            runs.push(got?);
            assert_eq!(COPIES.get() > before, !stock, "generated copy selected");
        }
        assert_eq!(runs[0], runs[1], "from {}", std::any::type_name::<T>());
        Ok(())
    }
    let floats = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.,
        0.5,
        -0.5,
        255.9,
        256.,
        65535.5,
        65536.,
        -2147483904.,
        2147483648.,
        4294967296.,
        3e9,
        -3e9,
        1e-40,
        7.75,
        -7.75,
        123456.7,
    ];
    casts(|i| floats[i as usize % floats.len()])?;
    casts(|i| i.wrapping_mul(2654435761))?;
    casts(|i| i.wrapping_mul(2654435761) as i32)?;
    casts(|i| i.wrapping_mul(40503) as u16)?;
    casts(|i| i.wrapping_mul(157) as u8)
}
