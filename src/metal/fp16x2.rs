use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use half::f16;
use std::ffi::CString;

// Metal `ilogb` of a positive float: its unbiased exponent, subnormals counted from their leading bit,
// INT_MAX for Inf.
#[cube(no_debug_symbols)]
fn ilogb(m: f32) -> i32 {
    let bits = u32::reinterpret(m);
    let biased = bits >> 23;
    let mut e = i32::cast_from(biased) - 127;
    if biased == 0 {
        e = 31 - i32::cast_from(u32::leading_zeros(bits)) - 149;
    }
    if biased == 255 {
        e = 0x7fffffffi32;
    }
    e
}

// The row exponent of the threadgroup's largest magnitude `m`, less 14, through `part`.
#[cube(no_debug_symbols)]
fn exponent(m: f32, part: &mut Shared<[f32]>, lane: u32, group: u32) -> i32 {
    let peak = plane_max(m);
    if lane == 0 {
        part[group as usize] = peak;
    }
    sync_cube();
    let mut all = part[0];
    for i in 1..8u32 {
        all = f32::max(all, part[i as usize]);
    }
    sync_cube();
    select(all > 0.0f32, ilogb(all) - 14, 0i32)
}

// The stock `fp16x2_split`: one threadgroup per row of x, split into hi = fp16(x*2^-e)*2^e and lo, the
// same rounding of x - hi with its own exponent, both planes and exponents written, and the row flagged
// when an element is not below 0x1.ffep127.
#[cube(no_debug_symbols)]
fn split(x: &[f32], planes: &mut [f16], exps: &mut [i32], d: &[u32], bad: &mut [u32]) {
    let mut part = Shared::<[f32]>::new_slice(8usize);
    let mut flags = Shared::<[u32]>::new_slice(8usize);
    let row = CUBE_POS_X;
    let t = UNIT_POS;
    let (lane, group) = (t % 32, t / 32);
    let (k, rows) = (d[0], d[1]);
    let src = row * k;
    let (hi, lo) = (row * k, (rows + row) * k);
    let limit = f32::reinterpret(0x7f7ff000u32);
    let mut m = 0.0f32;
    let mut nonfinite = false;
    let mut i = t;
    while i < k {
        let a = f32::abs(x[(src + i) as usize]);
        m = f32::max(m, a);
        nonfinite = nonfinite || a >= limit || a.is_nan();
        i += 256;
    }
    nonfinite = plane_any(nonfinite);
    if lane == 0 {
        flags[group as usize] = select(nonfinite, 1u32, 0u32);
    }
    let e = exponent(m, &mut part, lane, group);
    m = 0.0f32;
    i = t;
    while i < k {
        let v = x[(src + i) as usize];
        let h = f16::cast_from(v.ldexp(-e));
        planes[(hi + i) as usize] = h;
        m = f32::max(m, f32::abs(v - f32::cast_from(h).ldexp(e)));
        i += 256;
    }
    let f = exponent(m, &mut part, lane, group);
    i = t;
    while i < k {
        let v = x[(src + i) as usize];
        let h = f32::cast_from(planes[(hi + i) as usize]);
        planes[(lo + i) as usize] = f16::cast_from((v - h.ldexp(e)).ldexp(-f));
        i += 256;
    }
    if t == 0 {
        exps[row as usize] = e;
        exps[(rows + row) as usize] = f;
        let mut any = 0u32;
        for g in 0..8u32 {
            any |= flags[g as usize];
        }
        bad[row as usize] = any;
    }
}

// fp16x2_split. Its float contraction and functions stay as Metal compiles the stock text.
pub(super) fn split_source() -> Result<CString> {
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(256).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_debug_info()
        .kernel_name("fp16x2_split"),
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
    let (x, d) = (buffer!(f32, 0), buffer!(u32, 3));
    let (mut planes, mut exps, mut bad) = (buffer!(f16, 1), buffer!(i32, 2), buffer!(u32, 4));
    split::expand(scope, &x, &mut planes, &mut exps, &d, &mut bad);
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal FP16 split"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal FP16 split source"))
}
