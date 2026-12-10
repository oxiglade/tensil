use super::fp::{add, log_add_exp, maximum, minimum, multiply};
use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use std::ffi::CString;

#[cube(no_debug_symbols)]
pub(super) fn combine(acc: f32, x: f32, #[comptime] op: u32) -> f32 {
    if comptime![op == 0] {
        add(acc, x)
    } else if comptime![op == 1] {
        multiply(acc, x)
    } else if comptime![op == 2] {
        minimum(x, acc)
    } else if comptime![op == 3] {
        maximum(acc, x)
    } else {
        log_add_exp(acc, x)
    }
}

// The stock `scan_rows` for one operation: one thread per row of d[0], reversed by d[2], inclusive by d[3].
#[cube(no_debug_symbols)]
fn scan(src: &[f32], dst: &mut [f32], d: &[u32], #[comptime] op: u32) {
    let row = ABSOLUTE_POS_X;
    let width = d[0];
    if width != 0 {
        let reverse = d[2] != 0;
        let inclusive = d[3] != 0;
        let base = u64::cast_from(row) * u64::cast_from(width);
        let mut start = 0u32;
        let mut acc = if comptime![op == 0] {
            f32::reinterpret(0u32)
        } else if comptime![op == 1] {
            f32::reinterpret(0x3f800000u32)
        } else if comptime![op == 2] {
            f32::reinterpret(0x7f800000u32)
        } else {
            f32::reinterpret(0xff800000u32)
        };
        if inclusive {
            let first = base + u64::cast_from(select(reverse, width - 1, 0u32));
            acc = src[first as usize];
            dst[first as usize] = acc;
            start = 1;
        }
        let mut step = start;
        while step < width {
            let i = base + u64::cast_from(select(reverse, width - 1 - step, step));
            let x = src[i as usize];
            if !inclusive {
                dst[i as usize] = acc;
            }
            acc = combine(acc, x, op);
            if inclusive {
                dst[i as usize] = acc;
            }
            step += 1;
        }
    }
}

pub(super) fn source(op: u32) -> Result<CString> {
    if op > 4 {
        return Err(Error::Unsupported("Metal scan operation"));
    }
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(32).into(),
            ExecutionMode::Unchecked,
            AddressType::U64,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("scan_rows"),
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
    scan::expand(scope, &buffer!(f32, 0), &mut dst, &buffer!(u32, 2), op);
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal scan"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal scan source"))
}
