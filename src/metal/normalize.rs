use super::fp::scale_small;
use super::reduce::{center, norm_largest, norm_scale, norm_shift, norm_value, squares, Center};
use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use std::ffi::CString;

// The stock `normalize_rows` for one `kind`: 0 RMSNorm, 1 layer norm, 2 L2 norm, over each group of d[1]
// values in a row of d[0], with the epsilon's bits in d[3].
#[cube(no_debug_symbols)]
fn normalize(src: &[f32], dst: &mut [f32], d: &[u32], #[comptime] kind: u32) {
    let n = d[1];
    let eps = f32::reinterpret(d[3]);
    let base = u64::cast_from(ABSOLUTE_POS_X) * u64::cast_from(d[0])
        + u64::cast_from(ABSOLUTE_POS_Y) * u64::cast_from(n);
    let largest = norm_largest(src, base, n);
    if largest == 0 || largest >= 0x7f800000 {
        for i in 0..n {
            let at = (base + u64::cast_from(i)) as usize;
            dst[at] = if largest == 0 {
                src[at]
            } else if comptime![kind == 1] || largest > 0x7f800000 {
                f32::reinterpret(0x7fc00000u32)
            } else {
                src[at] / f32::reinterpret(0x7f800000u32)
            };
        }
    } else {
        let floor = if comptime![kind == 2] {
            eps
        } else if d[3] < 0x00800000 {
            f32::sqrt(scale_small(eps)) * f32::reinterpret(0x39800000u32)
        } else {
            f32::sqrt(eps)
        };
        let shift = norm_shift(largest.max(u32::reinterpret(floor)));
        let zero = f32::reinterpret(0u32);
        let c = if comptime![kind == 1] {
            center(src, base, n, shift)
        } else {
            Center {
                anchor: zero,
                hi: zero,
                lo: zero,
            }
        };
        let squares = squares(src, base, n, shift, c.clone(), kind == 1);
        let limit = norm_scale(floor, shift);
        let den = if comptime![kind == 2] {
            f32::sqrt(squares).max(limit)
        } else {
            f32::sqrt(squares / f32::cast_from(n) + limit * limit)
        };
        for i in 0..n {
            let at = (base + u64::cast_from(i)) as usize;
            let x = norm_value(src[at], shift, c.clone(), kind == 1);
            dst[at] = if den == 0.0 { x } else { x / den };
        }
    }
}

pub(super) fn source(kind: u32) -> Result<CString> {
    if kind > 2 {
        return Err(Error::Unsupported("Metal row normalization"));
    }
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(32).into(),
            ExecutionMode::Unchecked,
            AddressType::U64,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("normalize_rows"),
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
    let mut dst = buffer!(f32, 1);
    normalize::expand(scope, &buffer!(f32, 0), &mut dst, &buffer!(u32, 2), kind);
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal row normalization"))?;
    CString::new(kernel.source)
        .map_err(|_| Error::Invalid("invalid Metal row normalization source"))
}
