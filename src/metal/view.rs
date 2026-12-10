use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use std::ffi::CString;

// Words of the run's sizes: rows, width, rank, then shape, strides and rhs_strides, 16 each.
const SHAPE: u32 = 3;
const STRIDES: u32 = 19;
const RHS_STRIDES: u32 = 35;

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

/// `bytes` 0 lowers matmul_dense; 1, 2 or 4 lowers copy_view for elements of that size.
pub(super) fn source(bytes: u32) -> Result<CString> {
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(32).into(),
            ExecutionMode::Unchecked,
            AddressType::U64,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name(if bytes == 0 {
            "matmul_dense"
        } else {
            "copy_view"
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
