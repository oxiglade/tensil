use super::fp::multiply;
#[cfg(tensil_cubecl)]
use super::gemm::put;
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
// and summed in order by lane 0 with a compensated sum. With `gained` it is `rms_ordered_gain`, which
// multiplies each output by its gain.
#[cube(no_debug_symbols)]
fn rms(
    src: &[f32],
    dst: &mut [f32],
    dims: &[u32],
    gain: &[f32],
    lane: u32,
    #[comptime] gained: bool,
) {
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
            if comptime![gained] {
                dst[(base + i) as usize] =
                    multiply(select(largest == 0, x, special), gain[i as usize]);
            } else {
                dst[(base + i) as usize] = select(largest == 0, x, special);
            }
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
            if comptime![gained] {
                dst[(base + i) as usize] =
                    multiply(select(den == 0.0, x, x / den), gain[i as usize]);
            } else {
                dst[(base + i) as usize] = select(den == 0.0, x, x / den);
            }
            i += 32;
        }
    }
}

// The rest of `lanes` for a row whose values each scale exactly by multiplying by `power`.
#[cube(no_debug_symbols)]
fn lanes_fast(
    dst: &mut [f32],
    gain: &[f32],
    v: &Array<f32>,
    base: u32,
    lane: u32,
    power: f32,
    limit: f32,
    #[comptime] gained: bool,
) {
    let mut sum = 0.0f32;
    let mut correction = 0.0f32;
    #[unroll]
    for j in 0..WIDTH / 32 {
        let x = v[j as usize] * power;
        let y = x * x - correction;
        let next = sum + y;
        correction = (next - sum) - y;
        sum = next;
    }
    let den = f32::sqrt(plane_sum(sum) / 1536.0 + limit * limit);
    #[unroll]
    for j in 0..WIDTH / 32 {
        let x = v[j as usize] * power;
        let out = select(den == 0.0, x, x / den);
        if comptime![gained] {
            dst[(base + 32 * j) as usize] = multiply(out, gain[(lane + 32 * j) as usize]);
        } else {
            dst[(base + 32 * j) as usize] = out;
        }
    }
}

// The rest of `lanes` for any other row. It rereads the row in rolled loops; unrolled beside
// lanes_fast, a second copy of norm_scale per value made the kernel slower on every row.
#[cube(no_debug_symbols)]
fn lanes_slow(
    src: &[f32],
    dst: &mut [f32],
    gain: &[f32],
    base: u32,
    lane: u32,
    shift: i32,
    limit: f32,
    #[comptime] gained: bool,
) {
    let mut sum = 0.0f32;
    let mut correction = 0.0f32;
    let mut j = 0u32;
    while j < WIDTH / 32 {
        let x = norm_scale(src[(base + 32 * j) as usize], shift);
        let y = x * x - correction;
        let next = sum + y;
        correction = (next - sum) - y;
        sum = next;
        j += 1;
    }
    let den = f32::sqrt(plane_sum(sum) / 1536.0 + limit * limit);
    let mut j = 0u32;
    while j < WIDTH / 32 {
        let x = norm_scale(src[(base + 32 * j) as usize], shift);
        let out = select(den == 0.0, x, x / den);
        if comptime![gained] {
            dst[(base + 32 * j) as usize] = multiply(out, gain[(lane + 32 * j) as usize]);
        } else {
            dst[(base + 32 * j) as usize] = out;
        }
        j += 1;
    }
}

// Multi-row `rms_lanes`: each row summed as `rms_single` sums its one row, with each lane's 48 values
// read into registers, and read again only by lanes_slow. With `gained` it is `rms_lanes_gain`.
#[cube(no_debug_symbols)]
#[allow(clippy::manual_range_contains)]
fn lanes(
    src: &[f32],
    dst: &mut [f32],
    dims: &[u32],
    gain: &[f32],
    lane: u32,
    #[comptime] gained: bool,
) {
    let base = CUBE_POS_X * WIDTH + lane;
    let mut v = Array::<f32>::new(comptime![(WIDTH / 32) as usize]);
    let mut largest = 0u32;
    let mut smallest = 0xffffffffu32;
    #[unroll]
    for j in 0..WIDTH / 32 {
        let x = src[(base + 32 * j) as usize];
        v[j as usize] = x;
        let magnitude = u32::reinterpret(x) & 0x7fffffff;
        largest = largest.max(magnitude);
        smallest = smallest.min(select(magnitude == 0, 0xffffffffu32, magnitude));
    }
    largest = plane_max(largest);
    smallest = plane_min(smallest);
    if largest == 0 || largest >= 0x7f800000 {
        #[unroll]
        for j in 0..WIDTH / 32 {
            let x = v[j as usize];
            let special = select(
                largest > 0x7f800000,
                f32::reinterpret(0x7fc00000u32),
                x / f32::reinterpret(0x7f800000u32),
            );
            let out = select(largest == 0, x, special);
            if comptime![gained] {
                dst[(base + 32 * j) as usize] = multiply(out, gain[(lane + 32 * j) as usize]);
            } else {
                dst[(base + 32 * j) as usize] = out;
            }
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
        let limit = norm_scale(floor, shift);
        // Multiplying by 2^shift gives norm_scale's bits when 2^shift is normal and every nonzero value
        // is normal and stays normal.
        let exact = smallest >= 0x00800000
            && shift >= -126
            && shift <= 127
            && i32::cast_from(smallest >> 23) + shift >= 1;
        if exact {
            let power = f32::reinterpret(u32::cast_from(shift + 127) << 23);
            lanes_fast(dst, gain, &v, base, lane, power, limit, gained);
        } else {
            lanes_slow(src, dst, gain, base, lane, shift, limit, gained);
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

// The stock `rms_single_staged`: rms_single's arithmetic for one 1536-wide row with the row staged by a
// threadgroup of 512, whose simdgroups' peaks give the maximum, and simdgroup 0's lanes each summing
// elements lane, lane + 32, ... with a compensated sum before one `simd_sum`.
#[cube(no_debug_symbols)]
fn staged(src: &[f32], dst: &mut [f32], dims: &[u32]) {
    let mut row = Shared::<[f32]>::new_slice(WIDTH as usize);
    let mut peaks = Shared::<[u32]>::new_slice(32usize);
    let mut den_shared = Shared::<[f32]>::new_slice(1usize);
    let t = UNIT_POS;
    let (lane, group) = (t % 32, t / 32);
    let mut peak = 0u32;
    let mut i = t;
    while i < WIDTH {
        row[i as usize] = src[i as usize];
        peak = peak.max(u32::reinterpret(row[i as usize]) & 0x7fffffff);
        i += 512;
    }
    peak = plane_max(peak);
    if lane == 0 {
        peaks[group as usize] = peak;
    }
    sync_cube();
    let mut largest = 0u32;
    for g in 0..16u32 {
        largest = largest.max(peaks[g as usize]);
    }
    if largest == 0 || largest >= 0x7f800000 {
        let mut i = t;
        while i < WIDTH {
            let x = row[i as usize];
            let special = select(
                largest > 0x7f800000,
                f32::reinterpret(0x7fc00000u32),
                x / f32::reinterpret(0x7f800000u32),
            );
            dst[i as usize] = select(largest == 0, x, special);
            i += 512;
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
        if group == 0 {
            let mut sum = 0.0f32;
            let mut correction = 0.0f32;
            for j in 0..48u32 {
                let x = norm_scale(row[(lane + 32 * j) as usize], shift);
                let y = x * x - correction;
                let next = sum + y;
                correction = (next - sum) - y;
                sum = next;
            }
            let limit = norm_scale(floor, shift);
            let total = plane_sum(sum);
            if lane == 0 {
                den_shared[0] = f32::sqrt(total / f32::cast_from(dims[1]) + limit * limit);
            }
        }
        sync_cube();
        let den = den_shared[0];
        let mut i = t;
        while i < WIDTH {
            dst[i as usize] = norm_scale(row[i as usize], shift) / den;
            i += 512;
        }
    }
}

// rms_single_staged.
#[cfg(tensil_cubecl)]
pub(super) fn staged_source() -> Result<CString> {
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(512).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("rms_single_staged"),
    );
    let scope = &builder.scope;
    macro_rules! view {
        ($ty:ty, $slot:literal) => {
            slice::from_raw_parts::<$ty>(
                scope,
                scope.global($slot, None, <$ty>::__expand_as_type(scope)),
                0usize.into_expand(scope),
                usize::MAX.into_expand(scope),
            )
        };
    }
    let (src, mut dst, dims) = (view!(f32, 0), view!(f32, 1), view!(u32, 2));
    staged::expand(scope, &src, &mut dst, &dims);
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal staged RMSNorm"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal RMSNorm source"))
}

// rms_ordered, or with `one_row` rms_single, or with `gained` rms_ordered_gain.
// rms_ordered, or with `one_row` rms_single, or with `lanes` rms_lanes, each row summed as rms_single
// sums it; with `gained` rms_ordered_gain or rms_lanes_gain.
pub(super) fn source(one_row: bool, gained: bool, lanes: bool) -> Result<CString> {
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(32).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name(match (one_row, gained, lanes) {
            (true, ..) => "rms_single",
            (false, false, false) => "rms_ordered",
            (false, true, false) => "rms_ordered_gain",
            (false, false, true) => "rms_lanes",
            (false, true, true) => "rms_lanes_gain",
        }),
    );
    let scope = &builder.scope;
    macro_rules! view {
        ($ty:ty, $global:expr, $len:expr) => {
            slice::from_raw_parts::<$ty>(
                scope,
                $global,
                0usize.into_expand(scope),
                (($len) as usize).into_expand(scope),
            )
        };
    }
    let global = |slot| scope.global(slot, None, <f32>::__expand_as_type(scope));
    let src = view!(f32, global(0), u32::MAX);
    let mut dst = view!(f32, global(1), u32::MAX);
    let dims = view!(
        u32,
        scope.global(2, None, <u32>::__expand_as_type(scope)),
        4
    );
    let attr = BuiltInAttr::ThreadIndexInSIMDgroup;
    let func = scope.state().entry_func;
    let id = func.push_argument(scope.ctx(), attr.ty(scope.ctx()));
    func.set_arg_attr(scope.ctx(), id, &ATTR_BUILTIN_ATTRIBUTE, Box::new(attr));
    let lane = scope.kernel_arg(id).into();
    if one_row {
        single::expand(scope, &src, &mut dst, &dims, lane);
    } else if gained {
        let gain = view!(f32, global(3), u32::MAX);
        if lanes {
            lanes::expand(scope, &src, &mut dst, &dims, &gain, lane, true);
        } else {
            rms::expand(scope, &src, &mut dst, &dims, &gain, lane, true);
        }
    } else if lanes {
        // The kernel never reads the gain without `gained`.
        lanes::expand(scope, &src, &mut dst, &dims, &src, lane, false);
    } else {
        rms::expand(scope, &src, &mut dst, &dims, &src, lane, false);
    }
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal RMSNorm"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal RMSNorm source"))
}

// The stock BF16-input `rms_gain`: one simdgroup per row of `dims[0]` floats, x * gain / sqrt(mean(x²) +
// eps) by float4, eps in dims[3]. `out16` writes BF16.
#[cfg(tensil_cubecl)]
#[cube(no_debug_symbols)]
fn gain_bf16(src: &[f32], dst: &mut [u32], dims: &[u32], gain: &[f32], #[comptime] out16: bool) {
    let n = dims[0] / 4;
    let (row, lane) = (CUBE_POS_X, UNIT_POS);
    let base = row * n * 4;
    let mut sum = 0.0f32;
    let mut i = lane;
    while i < n {
        let mut x = Vector::<f32, Const<4>>::empty();
        #[unroll]
        for e in 0..4usize {
            x.insert(e, src[(base + 4 * i) as usize + e]);
        }
        sum += x.dot(x);
        i += 32;
    }
    sum = plane_sum(sum);
    let inv = 1.0f32 / f32::sqrt(sum / f32::cast_from(dims[0]) + f32::reinterpret(dims[3]));
    i = lane;
    while i < n {
        let at = base + 4 * i;
        let mut y = Array::<f32>::new(4usize);
        #[unroll]
        for e in 0..4u32 {
            y[e as usize] = src[(at + e) as usize] * inv * gain[(4 * i + e) as usize];
        }
        put(dst, at, y[0], y[1], out16);
        put(dst, at + 2, y[2], y[3], out16);
        i += 32;
    }
}

// rms_gain_bf16, or with `out16` rms_gain_bf16_out.
#[cfg(tensil_cubecl)]
pub(super) fn gain_bf16_source(out16: bool) -> Result<CString> {
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(32).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_debug_info()
        .kernel_name(if out16 {
            "rms_gain_bf16_out"
        } else {
            "rms_gain_bf16"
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
    let (src, dims, gain) = (buffer!(f32, 0), buffer!(u32, 2), buffer!(f32, 3));
    let mut dst = buffer!(u32, 1);
    gain_bf16::expand(scope, &src, &mut dst, &dims, &gain, out16);
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal BF16 RMSNorm"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal BF16 RMSNorm source"))
}

#[cfg(all(test, tensil_cubecl))]
#[test]
fn lowers_to_the_checked_in_source() -> Result<()> {
    let text = include_str!("../../tests/generated/rms-1536.metal");
    crate::broadcast_binary::assert_source(&source(false, false, false)?, text);
    Ok(())
}
