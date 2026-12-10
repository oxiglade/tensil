use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use std::ffi::CString;

// Element codes, as `Primitive::CODE`: F32, U32, I32, U16, U8.
const F32: u32 = 0;
const U32: u32 = 1;
const I32: u32 = 2;
const U16: u32 = 3;
const U8: u32 = 4;

// Stock `cast_bits`: F32 to an integer truncates and saturates, NaN to 0; an integer to F32 rounds.
// Integer to integer keeps the bits, and the store truncates them.
#[cube(no_debug_symbols)]
fn cast_bits(value: u32, #[comptime] from: u32, #[comptime] to: u32) -> u32 {
    if comptime![from == to] {
        value
    } else if comptime![from == F32] {
        let f = f32::reinterpret(value);
        if f.is_nan() {
            0u32
        } else if comptime![to == I32] {
            if f <= f32::reinterpret(0xcf000000u32) {
                0x80000000u32
            } else if f >= f32::reinterpret(0x4f000000u32) {
                0x7fffffffu32
            } else {
                u32::reinterpret(i32::cast_from(f))
            }
        } else if f <= 0.0 {
            0u32
        } else if comptime![to == U32] && f >= f32::reinterpret(0x4f800000u32) {
            0xffffffffu32
        } else if comptime![to == U16] && f >= 65536.0 {
            65535u32
        } else if comptime![to == U8] && f >= 256.0 {
            255u32
        } else {
            u32::cast_from(f)
        }
    } else if comptime![to == F32] {
        if comptime![from == I32] {
            u32::reinterpret(f32::cast_from(i32::reinterpret(value)))
        } else {
            u32::reinterpret(f32::cast_from(value))
        }
    } else {
        value
    }
}

// The stock `strided_copy` for one pair of element types: element i of the strided view at layout[0],
// with layout[1] axes of (extent, stride) from layout[5], each stride a two's-complement 64-bit word.
// The stock `strided_copy` for one pair of element types, read and written as the unsigned word of their
// width: element i of the strided view at layout[0], with layout[1] axes of (extent, stride) from layout[5],
// each stride a two's-complement 64-bit word.
#[cube(no_debug_symbols)]
fn strided<I: Int, O: Int>(
    input: &[I],
    out: &mut [O],
    layout: &[u64],
    #[comptime] from: u32,
    #[comptime] to: u32,
    #[comptime] numeric: bool,
) {
    let i = ABSOLUTE_POS_X;
    let mut src = layout[0];
    let mut row = i;
    let mut axis = u32::cast_from(layout[1]);
    while axis > 0 {
        let base = 5 + 2 * u64::cast_from(axis - 1);
        let extent = u32::cast_from(layout[base as usize]);
        src += u64::cast_from(row % extent) * layout[(base + 1) as usize];
        row /= extent;
        axis -= 1;
    }
    let mut value = u32::cast_from(input[src as usize]);
    if comptime![numeric] {
        value = cast_bits(value, from, to);
    }
    out[i as usize] = O::cast_from(value);
}

pub(super) fn source(from: u32, to: u32, numeric: bool) -> Result<CString> {
    if from > U8 || to > U8 {
        return Err(Error::Unsupported("Metal copy element type"));
    }
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(32).into(),
            ExecutionMode::Unchecked,
            AddressType::U64,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("strided_copy"),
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
    let layout = buffer!(u64, 2);
    macro_rules! copy {
        ($i:ty, $o:ty) => {{
            let mut out = buffer!($o, 1);
            strided::expand::<$i, $o>(scope, &buffer!($i, 0), &mut out, &layout, from, to, numeric)
        }};
    }
    macro_rules! to {
        ($i:ty) => {
            match to {
                U8 => copy!($i, u8),
                U16 => copy!($i, u16),
                _ => copy!($i, u32),
            }
        };
    }
    match from {
        U8 => to!(u8),
        U16 => to!(u16),
        _ => to!(u32),
    }
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal copy"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal copy source"))
}
