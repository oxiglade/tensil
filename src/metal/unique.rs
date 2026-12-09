use super::fp::order_key;
use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use std::ffi::CString;

// The stock `unique_rows` on a sorted row of d[0]: either the distinct values' bits, at most d[1] of them,
// padded with the fill bits d[2], or (`count`) how many there are. Either zero sign is one group and
// each NaN its own.
#[cube(no_debug_symbols)]
fn unique(src: &[f32], dst: &mut [u32], d: &[u32], #[comptime] count: bool) {
    let row = u64::cast_from(ABSOLUTE_POS_X);
    let width = d[0];
    let capacity = d[1];
    let base = row * u64::cast_from(width);
    let out = if comptime![count] {
        row
    } else {
        row * u64::cast_from(capacity)
    };
    let mut found = 0u32;
    let mut prev = f32::reinterpret(0u32);
    let mut i = 0u32;
    while i < width && (comptime![count] || found < capacity) {
        let x = src[(base + u64::cast_from(i)) as usize];
        if i == 0 || x.is_nan() || order_key(x) != order_key(prev) {
            if comptime![!count] {
                dst[(out + u64::cast_from(found)) as usize] = u32::reinterpret(x);
            }
            found += 1;
        }
        prev = x;
        i += 1;
    }
    if comptime![count] {
        dst[out as usize] = found;
    } else {
        while found < capacity {
            dst[(out + u64::cast_from(found)) as usize] = d[2];
            found += 1;
        }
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
    unique::expand(scope, &buffer!(f32, 0), &mut dst, &buffer!(u32, 2), count);
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal unique"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal unique source"))
}
