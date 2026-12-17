use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use std::ffi::CString;

// Words of the run's sizes: rows, width, rank, then shape, strides and rhs_strides, 16 each.
const SHAPE: u32 = 3;
const STRIDES: u32 = 19;
const RHS_STRIDES: u32 = 35;
// Outputs per thread along each of matmul_tiled's last two axes; backend.mm dispatches with the same value.
const TILE: u32 = 4;

// The stock `copy_view` for one element type: element i of the strided view, `width` elements in.
#[cube(no_debug_symbols)]
fn copy_view<E: Numeric>(src: &[E], dst: &mut [E], s: &[u32]) {
    let i = ABSOLUTE_POS_X;
    let mut offset = u64::cast_from(s[1]);
    let mut rest = i;
    let mut axis = s[2];
    while axis > 0 {
        let extent = s[(SHAPE + axis - 1) as usize];
        offset += u64::cast_from(rest % extent) * u64::cast_from(s[(STRIDES + axis - 1) as usize]);
        rest /= extent;
        axis -= 1;
    }
    dst[i as usize] = src[offset as usize];
}

// The stock `matmul_dense`: one output per thread, the dot of `width` products summed alternately into
// two partials, the odd last product into the even one.
#[cube(no_debug_symbols)]
fn matmul(lhs: &[f32], dst: &mut [f32], s: &[u32], rhs: &[f32]) {
    let i = ABSOLUTE_POS_X;
    let rank = s[2];
    let m_axis = rank - 2;
    let n_axis = rank - 1;
    let mut rest = i;
    let mut left = 0u64;
    let mut right = 0u64;
    let mut axis = rank;
    while axis > 0 {
        let d = axis - 1;
        let extent = s[(SHAPE + d) as usize];
        let coord = rest % extent;
        rest /= extent;
        if d != n_axis {
            left += u64::cast_from(coord) * u64::cast_from(s[(STRIDES + d) as usize]);
        }
        if d != m_axis {
            right += u64::cast_from(coord) * u64::cast_from(s[(RHS_STRIDES + d) as usize]);
        }
        axis -= 1;
    }
    let step_left = u64::cast_from(s[(STRIDES + n_axis) as usize]);
    let step_right = u64::cast_from(s[(RHS_STRIDES + m_axis) as usize]);
    let width = s[1];
    let mut even = 0.0f32;
    let mut odd = 0.0f32;
    for _ in 0..width / 2 {
        even += lhs[left as usize] * rhs[right as usize];
        left += step_left;
        right += step_right;
        odd += lhs[left as usize] * rhs[right as usize];
        left += step_left;
        right += step_right;
    }
    if width & 1 != 0 {
        even += lhs[left as usize] * rhs[right as usize];
    }
    dst[i as usize] = even + odd;
}

// matmul_dense with each thread computing a TILE×TILE block of the last two axes. Every output keeps stock's
// even/odd partials and order; rows and columns past the edge repeat the last one and are not stored.
#[cube(no_debug_symbols)]
fn matmul_tiled(lhs: &[f32], dst: &mut [f32], s: &[u32], rhs: &[f32]) {
    let rank = s[2];
    let m_axis = rank - 2;
    let n_axis = rank - 1;
    let m = s[(SHAPE + m_axis) as usize];
    let n = s[(SHAPE + n_axis) as usize];
    let across = (n + TILE - 1) / TILE;
    let tiles = (m + TILE - 1) / TILE * across;
    let tile = ABSOLUTE_POS_X % tiles;
    let batch = ABSOLUTE_POS_X / tiles;
    let m0 = tile / across * TILE;
    let n0 = tile % across * TILE;
    let mut rest = batch;
    let mut left = 0u64;
    let mut right = 0u64;
    let mut axis = m_axis;
    while axis > 0 {
        let d = axis - 1;
        let extent = s[(SHAPE + d) as usize];
        let coord = rest % extent;
        rest /= extent;
        left += u64::cast_from(coord) * u64::cast_from(s[(STRIDES + d) as usize]);
        right += u64::cast_from(coord) * u64::cast_from(s[(RHS_STRIDES + d) as usize]);
        axis -= 1;
    }
    let mut rows = Array::<u64>::new(TILE as usize);
    let mut cols = Array::<u64>::new(TILE as usize);
    #[unroll]
    for t in 0..TILE {
        let row = u64::cast_from(select(m0 + t < m, m0 + t, m - 1));
        let col = u64::cast_from(select(n0 + t < n, n0 + t, n - 1));
        rows[t as usize] = left + row * u64::cast_from(s[(STRIDES + m_axis) as usize]);
        cols[t as usize] = right + col * u64::cast_from(s[(RHS_STRIDES + n_axis) as usize]);
    }
    let step_left = u64::cast_from(s[(STRIDES + n_axis) as usize]);
    let step_right = u64::cast_from(s[(RHS_STRIDES + m_axis) as usize]);
    let mut even = Array::<f32>::new((TILE * TILE) as usize);
    let mut odd = Array::<f32>::new((TILE * TILE) as usize);
    #[unroll]
    for e in 0..TILE * TILE {
        even[e as usize] = 0.0f32;
        odd[e as usize] = 0.0f32;
    }
    let mut a = Array::<f32>::new(TILE as usize);
    let mut b = Array::<f32>::new(TILE as usize);
    let mut k_left = 0u64;
    let mut k_right = 0u64;
    let width = s[1];
    for _ in 0..width / 2 {
        products(
            lhs, rhs, &rows, &cols, k_left, k_right, &mut a, &mut b, &mut even,
        );
        k_left += step_left;
        k_right += step_right;
        products(
            lhs, rhs, &rows, &cols, k_left, k_right, &mut a, &mut b, &mut odd,
        );
        k_left += step_left;
        k_right += step_right;
    }
    if width & 1 != 0 {
        products(
            lhs, rhs, &rows, &cols, k_left, k_right, &mut a, &mut b, &mut even,
        );
    }
    let out = u64::cast_from(batch) * u64::cast_from(m) * u64::cast_from(n);
    #[unroll]
    for i in 0..TILE {
        #[unroll]
        for j in 0..TILE {
            if m0 + i < m && n0 + j < n {
                let at = out + u64::cast_from(m0 + i) * u64::cast_from(n) + u64::cast_from(n0 + j);
                dst[at as usize] = even[(i * TILE + j) as usize] + odd[(i * TILE + j) as usize];
            }
        }
    }
}

#[cube(no_debug_symbols)]
#[allow(clippy::too_many_arguments)]
fn products(
    lhs: &[f32],
    rhs: &[f32],
    rows: &Array<u64>,
    cols: &Array<u64>,
    k_left: u64,
    k_right: u64,
    a: &mut Array<f32>,
    b: &mut Array<f32>,
    sums: &mut Array<f32>,
) {
    #[unroll]
    for t in 0..TILE {
        a[t as usize] = lhs[(rows[t as usize] + k_left) as usize];
        b[t as usize] = rhs[(cols[t as usize] + k_right) as usize];
    }
    #[unroll]
    for i in 0..TILE {
        #[unroll]
        for j in 0..TILE {
            sums[(i * TILE + j) as usize] += a[i as usize] * b[j as usize];
        }
    }
}

/// `bytes` 0 lowers matmul_dense; 1, 2 or 4 lowers copy_view for elements of that size; 5 lowers matmul_tiled.
pub(super) fn source(bytes: u32) -> Result<CString> {
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(32).into(),
            ExecutionMode::Unchecked,
            AddressType::U64,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name(match bytes {
            0 => "matmul_dense",
            5 => "matmul_tiled",
            _ => "copy_view",
        }),
    );
    let scope = &builder.scope;
    macro_rules! buffer {
        ($ty:ty, $slot:literal) => {
            slice::from_raw_parts::<$ty>(
                scope,
                scope.global($slot, None, <$ty>::__expand_as_type(scope)),
                0usize.into_expand(scope),
                usize::MAX.into_expand(scope),
            )
        };
    }
    let size = buffer!(u32, 2);
    macro_rules! view {
        ($ty:ty) => {{
            let mut dst = buffer!($ty, 1);
            copy_view::expand::<$ty>(scope, &buffer!($ty, 0), &mut dst, &size)
        }};
    }
    match bytes {
        0 => {
            let mut dst = buffer!(f32, 1);
            matmul::expand(scope, &buffer!(f32, 0), &mut dst, &size, &buffer!(f32, 3))
        }
        5 => {
            let mut dst = buffer!(f32, 1);
            matmul_tiled::expand(scope, &buffer!(f32, 0), &mut dst, &size, &buffer!(f32, 3))
        }
        1 => view!(u8),
        2 => view!(u16),
        4 => view!(u32),
        _ => return Err(Error::Unsupported("Metal view element size")),
    }
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal view"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal view source"))
}
