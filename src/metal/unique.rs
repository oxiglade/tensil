use super::fp::order_key;
use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use std::ffi::CString;

// The two zero signs share a group, but even identical NaNs are distinct.
#[cube(no_debug_symbols)]
fn starts_group(x: f32, prev: f32) -> bool {
    x.is_nan() || order_key(x) != order_key(prev)
}

// One plane per sorted row.
#[cube(no_debug_symbols)]
fn unique_count(src: &[f32], dst: &mut [u32], d: &[u32]) {
    let width = u64::cast_from(d[0]);
    let base = u64::cast_from(CUBE_POS_X) * width;
    let mut i = u64::cast_from(UNIT_POS_PLANE) + 1;
    let mut changes = 0u32;
    while i < width {
        let at = (base + i) as usize;
        changes += u32::cast_from(starts_group(src[at], src[at - 1]));
        i += u64::cast_from(PLANE_DIM);
    }
    let total = plane_sum(changes);
    if UNIT_POS_PLANE == 0 {
        dst[CUBE_POS_X as usize] = total + u32::cast_from(width != 0);
    }
}

#[cube(no_debug_symbols)]
fn unique(src: &[f32], dst: &mut [u32], d: &[u32]) {
    let row = u64::cast_from(ABSOLUTE_POS_X);
    let width = d[0];
    let capacity = d[1];
    let base = row * u64::cast_from(width);
    let out = row * u64::cast_from(capacity);
    let mut found = 0u32;
    let mut prev = f32::reinterpret(0u32);
    let mut i = 0u32;
    while i < width && found < capacity {
        let x = src[(base + u64::cast_from(i)) as usize];
        if i == 0 || starts_group(x, prev) {
            dst[(out + u64::cast_from(found)) as usize] = u32::reinterpret(x);
            found += 1;
        }
        prev = x;
        i += 1;
    }
    while found < capacity {
        dst[(out + u64::cast_from(found)) as usize] = d[2];
        found += 1;
    }
}

pub(super) fn source(count: bool) -> Result<CString> {
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(32).into(),
            ExecutionMode::Unchecked,
            AddressType::U64,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("unique_rows"),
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
    let mut dst = buffer!(u32, 1);
    let src = buffer!(f32, 0);
    let dims = buffer!(u32, 2);
    if count {
        unique_count::expand(scope, &src, &mut dst, &dims);
    } else {
        unique::expand(scope, &src, &mut dst, &dims);
    }
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal unique"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal unique source"))
}
