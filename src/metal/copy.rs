use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use std::ffi::CString;

// The stock `append_f32`: copies the new rows after the `width` floats already held, the second word of
// the run's sizes. The offset is 64-bit, as stock's ulong.
#[cube(no_debug_symbols)]
fn append(src: &[u32], dst: &mut [u32], size: &[u32]) {
    let i = ABSOLUTE_POS_X;
    dst[(u64::cast_from(size[1]) + u64::cast_from(i)) as usize] = src[i as usize];
}

// The stock `concat_part` for one element type: part `src`, rows of `s[0]` elements, lands `s[2]` elements
// into rows of `s[1]`, in 32-bit index arithmetic as stock.
#[cube(no_debug_symbols)]
fn concat<E: Numeric>(src: &[E], dst: &mut [E], s: &[u32]) {
    let i = ABSOLUTE_POS_X;
    let j = i / s[0] * s[1] + s[2] + i % s[0];
    dst[j as usize] = src[i as usize];
}

/// `bytes` 0 lowers append; 1, 2 or 4 lowers concat for elements of that size.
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
            "append_f32"
        } else {
            "concat_part"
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
    macro_rules! concat {
        ($ty:ty) => {{
            let mut dst = buffer!($ty, 1);
            concat::expand::<$ty>(scope, &buffer!($ty, 0), &mut dst, &size)
        }};
    }
    match bytes {
        0 => {
            let mut dst = buffer!(u32, 1);
            append::expand(scope, &buffer!(u32, 0), &mut dst, &size)
        }
        1 => concat!(u8),
        2 => concat!(u16),
        4 => concat!(u32),
        _ => return Err(Error::Unsupported("Metal concat element size")),
    }
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal copy"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal copy source"))
}
