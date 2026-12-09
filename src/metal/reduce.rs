use super::fp::{add, multiply, order_key, scale_small};
use super::scan::combine;
use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use std::ffi::CString;

#[cube(no_debug_symbols)]
fn finite(x: f32) -> bool {
    !(x.is_nan() || x.is_inf())
}

#[cube(no_debug_symbols)]
fn sign(x: f32) -> u32 {
    u32::reinterpret(x) >> 31
}

// Metal `ilogb` of a finite nonzero float.
#[cube(no_debug_symbols)]
fn ilogb(x: f32) -> i32 {
    let bits = u32::reinterpret(x) & 0x7fffffff;
    select(
        bits < 0x00800000,
        -118i32 - i32::cast_from(bits.leading_zeros()),
        i32::cast_from(bits >> 23) - 127,
    )
}

#[cube(no_debug_symbols)]
pub(super) fn norm_scale(x: f32, shift: i32) -> f32 {
    let small = (u32::reinterpret(x) & 0x7fffffff) < 0x00800000;
    select(small, scale_small(x).ldexp(shift - 24), x.ldexp(shift))
}

#[cube(no_debug_symbols)]
fn norm_delta(x: f32, anchor: f32, shift: i32) -> f32 {
    let delta = add(x, -anchor);
    select(
        finite(delta),
        norm_scale(delta, shift),
        norm_scale(x, shift) - norm_scale(anchor, shift),
    )
}

#[cube(no_debug_symbols)]
pub(super) fn norm_largest(src: &[f32], base: u64, width: u32) -> u32 {
    let mut largest = 0u32;
    for i in 0..width {
        largest =
            largest.max(u32::reinterpret(src[(base + u64::cast_from(i)) as usize]) & 0x7fffffff);
    }
    largest
}

#[cube(no_debug_symbols)]
pub(super) fn norm_shift(bits: u32) -> i32 {
    select(
        bits < 0x00800000,
        i32::cast_from(bits.leading_zeros()) + 118i32,
        127i32 - i32::cast_from(bits >> 23),
    )
}

// Stock `norm_center`: the anchor, kept only when every scaled value lies within a factor of two of it
// on its side of zero, and the compensated mean of the deltas from it as `hi` plus `lo`.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub(super) struct Center {
    pub(super) anchor: f32,
    pub(super) hi: f32,
    pub(super) lo: f32,
}

#[cube(no_debug_symbols)]
pub(super) fn center(src: &[f32], base: u64, width: u32, shift: i32) -> Center {
    let mut anchor = src[base as usize];
    let scaled_anchor = norm_scale(anchor, shift);
    let mut i = 1u32;
    while i < width {
        let x = norm_scale(src[(base + u64::cast_from(i)) as usize], shift);
        if sign(x) != sign(scaled_anchor)
            || f32::abs(x) * 2.0 < f32::abs(scaled_anchor)
            || f32::abs(x) > f32::abs(scaled_anchor) * 2.0
        {
            anchor = f32::reinterpret(0u32);
            i = width;
        } else {
            i += 1;
        }
    }
    let mut sum = f32::reinterpret(0u32);
    let mut correction = f32::reinterpret(0u32);
    for i in 0..width {
        let x = norm_delta(src[(base + u64::cast_from(i)) as usize], anchor, shift);
        let next = sum + x;
        correction += select(
            f32::abs(sum) >= f32::abs(x),
            (sum - next) + x,
            (x - next) + sum,
        );
        sum = next;
    }
    let count = f32::cast_from(width);
    let hi = sum / count;
    Center {
        anchor,
        hi,
        lo: (fma(-hi, count, sum) + correction) / count,
    }
}

// Stock `norm_centered` when `centered`, else `norm_scale`.
#[cube(no_debug_symbols)]
pub(super) fn norm_value(x: f32, shift: i32, c: Center, #[comptime] centered: bool) -> f32 {
    if comptime![centered] {
        (norm_delta(x, c.anchor, shift) - c.hi) - c.lo
    } else {
        norm_scale(x, shift)
    }
}

// Stock `norm_squares`: the squares summed in order with a compensated sum.
#[cube(no_debug_symbols)]
pub(super) fn squares(
    src: &[f32],
    base: u64,
    width: u32,
    shift: i32,
    c: Center,
    #[comptime] centered: bool,
) -> f32 {
    let mut squares = f32::reinterpret(0u32);
    let mut correction = f32::reinterpret(0u32);
    for i in 0..width {
        let x = norm_value(
            src[(base + u64::cast_from(i)) as usize],
            shift,
            c.clone(),
            centered,
        );
        let y = x * x - correction;
        let next = squares + y;
        correction = (next - squares) - y;
        squares = next;
    }
    squares
}

// Stock `row_dispersion`: variance or standard deviation of the row at `base`, scaled by the largest
// magnitude, centred on a compensated mean, its squares summed with a compensated sum.
#[cube(no_debug_symbols)]
fn dispersion(src: &[f32], base: u64, width: u32, #[comptime] stddev: bool) -> f32 {
    let largest = norm_largest(src, base, width);
    let mut result = f32::reinterpret(0x7fc00000u32);
    if largest == 0 {
        result = f32::reinterpret(0u32);
    } else if largest < 0x7f800000 {
        let shift = norm_shift(largest);
        let c = center(src, base, width, shift);
        let scaled = squares(src, base, width, shift, c.clone(), true) / f32::cast_from(width);
        let value = if comptime![stddev] {
            f32::sqrt(scaled)
        } else {
            scaled
        };
        let restore = if comptime![stddev] {
            0i32 - shift
        } else {
            0i32 - shift - shift
        };
        result = if value != 0.0 && ilogb(value) + restore < -126i32 {
            f32::reinterpret(u32::cast_from(value.ldexp(restore + 149i32).round()))
        } else {
            value.ldexp(restore)
        };
    }
    result
}

#[cube(no_debug_symbols)]
fn median(src: &[f32], base: u64, width: u32) -> f32 {
    let top = src[(base + u64::cast_from(width - 1)) as usize];
    let b = src[(base + u64::cast_from(width / 2)) as usize];
    let mut result = b;
    if top.is_nan() {
        result = top;
    } else if width & 1 == 0 {
        let a = src[(base + u64::cast_from(width / 2 - 1)) as usize];
        let sum = add(a, b);
        result = select(
            sum.is_inf() && finite(a) && finite(b),
            a * 0.5 + b * 0.5,
            multiply(sum, 0.5),
        );
    }
    result
}

// Any (9) or all (8) of a row of bytes, by d[1].
#[cube(no_debug_symbols)]
fn logic(src: &[u8], dst: &mut [u8], d: &[u32]) {
    let row = ABSOLUTE_POS_X;
    let width = d[0];
    let all = d[1] == 8;
    let base = u64::cast_from(row) * u64::cast_from(width);
    let mut result = all;
    let mut i = 0u32;
    while i < width {
        if (src[(base + u64::cast_from(i)) as usize] != 0) != all {
            result = !all;
            i = width;
        } else {
            i += 1;
        }
    }
    dst[row as usize] = u8::cast_from(result);
}

// Argmin (6), argmax (7) and the count of nonzeros (12): a u32 per row. NaN wins argmin and argmax.
#[cube(no_debug_symbols)]
fn index(src: &[f32], dst: &mut [u32], d: &[u32], #[comptime] op: u32) {
    let row = ABSOLUTE_POS_X;
    let width = d[0];
    let base = u64::cast_from(row) * u64::cast_from(width);
    if comptime![op == 12] {
        let mut count = 0u32;
        for i in 0..width {
            count += u32::cast_from(order_key(src[(base + u64::cast_from(i)) as usize]) != 0);
        }
        dst[row as usize] = count;
    } else {
        let mut best = 0u32;
        let mut acc = src[base as usize];
        let mut i = 1u32;
        while i < width && !acc.is_nan() {
            let x = src[(base + u64::cast_from(i)) as usize];
            let better = if comptime![op == 6] {
                order_key(x) < order_key(acc)
            } else {
                order_key(x) > order_key(acc)
            };
            if x.is_nan() || better {
                best = i;
                acc = x;
            }
            i += 1;
        }
        dst[row as usize] = best;
    }
}

// Sum (0), product (1), min (2), max (3), log-sum-exp (4), mean (5), variance (10), standard deviation
// (11) and the median of a sorted row (13): an f32 per row.
#[cube(no_debug_symbols)]
fn value(src: &[f32], dst: &mut [f32], d: &[u32], #[comptime] op: u32) {
    let row = ABSOLUTE_POS_X;
    let width = d[0];
    let base = u64::cast_from(row) * u64::cast_from(width);
    if comptime![op == 13] {
        dst[row as usize] = median(src, base, width);
    } else if comptime![op == 10 || op == 11] {
        dst[row as usize] = dispersion(src, base, width, op == 11);
    } else {
        let copy_first = comptime![(2..=4).contains(&op)];
        let mut acc = if comptime![copy_first] {
            src[base as usize]
        } else if comptime![op == 1] {
            f32::reinterpret(0x3f800000u32)
        } else {
            f32::reinterpret(0u32)
        };
        let mut i = comptime![u32::from(copy_first)].runtime();
        while i < width {
            acc = combine(
                acc,
                src[(base + u64::cast_from(i)) as usize],
                comptime![if op == 5 { 0 } else { op }],
            );
            i += 1;
        }
        dst[row as usize] = if comptime![op == 5] {
            acc / f32::cast_from(width)
        } else {
            acc
        };
    }
}

pub(super) fn source(op: u32) -> Result<CString> {
    if op > 13 {
        return Err(Error::Unsupported("Metal reduction"));
    }
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(32).into(),
            ExecutionMode::Unchecked,
            AddressType::U64,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("reduce_rows"),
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
    let d = buffer!(u32, 2);
    match op {
        8 | 9 => {
            let mut dst = buffer!(u8, 1);
            logic::expand(scope, &buffer!(u8, 0), &mut dst, &d)
        }
        6 | 7 | 12 => {
            let mut dst = buffer!(u32, 1);
            index::expand(scope, &buffer!(f32, 0), &mut dst, &d, op)
        }
        _ => {
            let mut dst = buffer!(f32, 1);
            value::expand(scope, &buffer!(f32, 0), &mut dst, &d, op)
        }
    }
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal reduction"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal reduction source"))
}
