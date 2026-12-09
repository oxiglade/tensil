use crate::{Error, Result};
use cubecl_core::{
    self as cubecl,
    ir::{attributes::FuncInterface, FuncOpExt},
    prelude::*,
    Compiler,
};
use cubecl_cpp::{
    metal::{signature::ATTR_BUILTIN_ATTRIBUTE, BuiltInAttr},
    shared::CppCompiler,
    target::Metal,
};
use std::ffi::CString;

const WIDTH: u32 = 1536;

// Powers of two are written as bits so the lowered text carries them exactly.
#[cube(no_debug_symbols)]
fn scale_small(x: f32) -> f32 {
    let bits = u32::reinterpret(x);
    let magnitude = bits & 0x7fffffff;
    let scaled = f32::reinterpret(
        u32::reinterpret(f32::cast_from(magnitude) * f32::reinterpret(0x01000000u32))
            | (bits & 0x80000000),
    );
    select(
        magnitude < 0x00800000,
        scaled,
        x * f32::reinterpret(0x4b800000u32),
    )
}

#[cube(no_debug_symbols)]
fn norm_scale(x: f32, shift: i32) -> f32 {
    let small = (u32::reinterpret(x) & 0x7fffffff) < 0x00800000;
    select(small, scale_small(x).ldexp(shift - 24), x.ldexp(shift))
}

// The stock `rms_ordered`: one simdgroup per 1536-wide row, the squares staged in threadgroup memory
// and summed in order by lane 0 with a compensated sum.
#[cube(no_debug_symbols)]
fn rms(src: &[f32], dst: &mut [f32], dims: &[u32], lane: u32) {
    let base = CUBE_POS_X * WIDTH;
    let mut largest = 0u32;
    let mut i = lane;
    while i < WIDTH {
        largest = largest.max(u32::reinterpret(src[(base + i) as usize]) & 0x7fffffff);
        i += 32;
    }
    largest = plane_max(largest);
    if largest == 0 || largest >= 0x7f800000 {
        let mut i = lane;
        while i < WIDTH {
            let x = src[(base + i) as usize];
            let special = select(
                largest > 0x7f800000,
                f32::reinterpret(0x7fc00000u32),
                x / f32::reinterpret(0x7f800000u32),
            );
            dst[(base + i) as usize] = select(largest == 0, x, special);
            i += 32;
        }
    } else {
        let bits = dims[3];
        let eps = f32::reinterpret(bits);
        let floor = select(
            bits < 0x00800000,
            f32::sqrt(scale_small(eps)) * f32::reinterpret(0x39800000u32),
            f32::sqrt(eps),
        );
        let scale_bits = largest.max(u32::reinterpret(floor));
        let shift = select(
            scale_bits < 0x00800000,
            i32::cast_from(scale_bits.leading_zeros()) + 118,
            127 - i32::cast_from(scale_bits >> 23),
        );
        let mut squares = Shared::<[f32]>::new_slice(WIDTH as usize);
        let mut i = lane;
        while i < WIDTH {
            let x = norm_scale(src[(base + i) as usize], shift);
            squares[i as usize] = x * x;
            i += 32;
        }
        sync_plane();
        let mut den = 0.0f32;
        if lane == 0 {
            let mut sum = 0.0f32;
            let mut correction = 0.0f32;
            for j in 0..WIDTH {
                let y = squares[j as usize] - correction;
                let next = sum + y;
                correction = (next - sum) - y;
                sum = next;
            }
            let limit = norm_scale(floor, shift);
            den = f32::sqrt(limit * limit + sum / 1536.0);
        }
        den = plane_broadcast(den, 0u32);
        let mut i = lane;
        while i < WIDTH {
            let x = norm_scale(src[(base + i) as usize], shift);
            dst[(base + i) as usize] = select(den == 0.0, x, x / den);
            i += 32;
        }
    }
}

// The stock one-row `rms_single`: 32 lanes each keep a compensated sum of their strided squares, then
// one `simd_sum`.
#[cube(no_debug_symbols)]
fn single(src: &[f32], dst: &mut [f32], dims: &[u32], lane: u32) {
    let mut largest = 0u32;
    let mut i = lane;
    while i < WIDTH {
        largest = largest.max(u32::reinterpret(src[i as usize]) & 0x7fffffff);
        i += 32;
    }
    largest = plane_max(largest);
    if largest == 0 || largest >= 0x7f800000 {
        let mut i = lane;
        while i < WIDTH {
            let x = src[i as usize];
            let special = select(
                largest > 0x7f800000,
                f32::reinterpret(0x7fc00000u32),
                x / f32::reinterpret(0x7f800000u32),
            );
            dst[i as usize] = select(largest == 0, x, special);
            i += 32;
        }
    } else {
        let bits = dims[3];
        let eps = f32::reinterpret(bits);
        let floor = select(
            bits < 0x00800000,
            f32::sqrt(scale_small(eps)) * f32::reinterpret(0x39800000u32),
            f32::sqrt(eps),
        );
        let scale_bits = largest.max(u32::reinterpret(floor));
        let shift = select(
            scale_bits < 0x00800000,
            i32::cast_from(scale_bits.leading_zeros()) + 118,
            127 - i32::cast_from(scale_bits >> 23),
        );
        let mut sum = 0.0f32;
        let mut correction = 0.0f32;
        let mut i = lane;
        while i < WIDTH {
            let x = norm_scale(src[i as usize], shift);
            let y = x * x - correction;
            let next = sum + y;
            correction = (next - sum) - y;
            sum = next;
            i += 32;
        }
        let limit = norm_scale(floor, shift);
        let den = f32::sqrt(plane_sum(sum) / 1536.0 + limit * limit);
        let mut i = lane;
        while i < WIDTH {
            dst[i as usize] = norm_scale(src[i as usize], shift) / den;
            i += 32;
        }
    }
}

pub(super) fn source(one_row: bool) -> Result<CString> {
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(32).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name(if one_row { "rms_single" } else { "rms_ordered" }),
    );
    let scope = &builder.scope;
    macro_rules! buffer {
        ($ty:ty, $slot:literal, $len:expr) => {
            slice::from_raw_parts::<$ty>(
                scope,
                scope.global($slot, None, <$ty>::__expand_as_type(scope)),
                0usize.into_expand(scope),
                (($len) as usize).into_expand(scope),
            )
        };
    }
    let src = buffer!(f32, 0, u32::MAX);
    let mut dst = buffer!(f32, 1, u32::MAX);
    let dims = buffer!(u32, 2, 4);
    let attr = BuiltInAttr::ThreadIndexInSIMDgroup;
    let func = scope.state().entry_func;
    let id = func.push_argument(scope.ctx(), attr.ty(scope.ctx()));
    func.set_arg_attr(scope.ctx(), id, &ATTR_BUILTIN_ATTRIBUTE, Box::new(attr));
    let lane = scope.kernel_arg(id).into();
    if one_row {
        single::expand(scope, &src, &mut dst, &dims, lane);
    } else {
        rms::expand(scope, &src, &mut dst, &dims, lane);
    }
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal RMSNorm"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal RMSNorm source"))
}

#[cfg(test)]
#[test]
fn lowers_to_the_checked_in_source() -> Result<()> {
    let text = include_str!("../../tests/generated/rms-1536.metal");
    crate::broadcast_binary::assert_source(&source(false)?, text);
    Ok(())
}
