use super::fp::{
    add, exp_tail, log_add_exp, log_one_plus, maximum, minimum, multiply, order_key, with_sign,
};
use super::gate::{gated, sigmoid};
use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use std::ffi::CString;

const WIDTH: usize = 1;
const QUERIES: usize = 2;
const B: usize = 3;
const BR: usize = 5;
const BC: usize = 6;
const CR: usize = 7;
const CC: usize = 8;
const P: usize = 9;
const Q: usize = 10;
const R: usize = 11;
const T: usize = 12;

// The stock literals as their FP32 bits, so the lowered text cannot round them again.
const SIXTH: u32 = 0x3e2aaaab;
const TWENTY_FOURTH: u32 = 0x3d2aaaab;
const ONE_TWENTIETH: u32 = 0x3c088889;
const ERF_SCALE: u32 = 0x3f906ebb;
const MINUS_THIRD: u32 = 0xbeaaaaab;
const TENTH: u32 = 0x3dcccccd;
const MINUS_FORTY_SECOND: u32 = 0xbcc30c31;
const TWO_SIXTEENTH: u32 = 0x3b97b426;
const ERFC: [u32; 10] = [
    0x3fa1fc4e, 0x3f8000c7, 0x3ebf88fb, 0x3dc636c9, 0xbe3ec24c, 0x3e8ec7cc, 0xbf914e5d, 0x3fbe87b0,
    0xbf527892, 0x3e2ef945,
];
const ERFINV_LOW: [u32; 9] = [
    0x32f16588, 0x34b84b36, 0xb66c7357, 0xb6935ac1, 0x396532db, 0xbaa45408, 0xbb88e4ef, 0x3e7c8f63,
    0x3fc02e2f,
];
const ERFINV_HIGH: [u32; 9] = [
    0xb951f09b, 0x38d3b56b, 0x3ab0dc72, 0xbb70bde7, 0x3bbc127b, 0xbbf9c5d7, 0x3c1aa57e, 0x3f8036db,
    0x40354f7e,
];
const SQRT_HALF: u32 = 0x3f3504f3;
const GELU_TANH: u32 = 0x3f4c422a;
const GELU_CUBE: u32 = 0x3d372713;
const QUICK_GELU: u32 = 0x3fd9db23;
const NAN: u32 = 0x7fc00000;
const INF: u32 = 0x7f800000;
const NEG_INF: u32 = 0xff800000;

#[cube(no_debug_symbols)]
fn k(#[comptime] bits: u32) -> f32 {
    f32::reinterpret(bits)
}

#[cube(no_debug_symbols)]
fn finite(x: f32) -> bool {
    !(x.is_nan() || x.is_inf())
}

#[cube(no_debug_symbols)]
fn exp_minus_one(x: f32) -> f32 {
    let mut result = f32::exp(x) - 1.0f32;
    if !(f32::abs(x) >= 0.125f32 || x.is_nan()) {
        let inner = k(SIXTH) + x * (k(TWENTY_FOURTH) + x * (k(ONE_TWENTIETH) + x / 720.0f32));
        result = x * (1.0f32 + x * (0.5f32 + x * inner));
    }
    result
}

#[cube(no_debug_symbols)]
fn erf_small(x: f32) -> f32 {
    let z = x * x;
    let inner = k(MINUS_FORTY_SECOND) + z * (k(TWO_SIXTEENTH) - z / 1320.0f32);
    k(ERF_SCALE) * x * (1.0f32 + z * (k(MINUS_THIRD) + z * (k(TENTH) + z * inner)))
}

#[cube(no_debug_symbols)]
fn erfc_positive(x: f32) -> f32 {
    let mut result = 1.0f32 - erf_small(x);
    if x > 0.5f32 || x.is_nan() {
        let t = 1.0f32 / (1.0f32 + 0.5f32 * x);
        let mut p = k(ERFC[9]);
        p = k(ERFC[8]) + t * p;
        p = k(ERFC[7]) + t * p;
        p = k(ERFC[6]) + t * p;
        p = k(ERFC[5]) + t * p;
        p = k(ERFC[4]) + t * p;
        p = k(ERFC[3]) + t * p;
        p = k(ERFC[2]) + t * p;
        p = k(ERFC[1]) + t * p;
        result = t * f32::exp(-x * x - k(ERFC[0]) + t * p);
    }
    result
}

#[cube(no_debug_symbols)]
fn erf_value(x: f32) -> f32 {
    let a = f32::abs(x);
    select(
        a <= 0.5f32,
        erf_small(x),
        with_sign(1.0f32 - erfc_positive(a), u32::reinterpret(x) & 0x80000000),
    )
}

#[cube(no_debug_symbols)]
fn erf_inverse(x: f32) -> f32 {
    let a = f32::abs(x);
    let mut result = k(NAN);
    if a == 1.0f32 {
        result = with_sign(k(INF), u32::reinterpret(x) & 0x80000000);
    } else if a < 1.0f32 {
        let mut w = -log_one_plus(-a * a);
        let mut y = k(ERFINV_LOW[0]);
        if w < 5.0f32 {
            w -= 2.5f32;
            y = k(ERFINV_LOW[1]) + y * w;
            y = k(ERFINV_LOW[2]) + y * w;
            y = k(ERFINV_LOW[3]) + y * w;
            y = k(ERFINV_LOW[4]) + y * w;
            y = k(ERFINV_LOW[5]) + y * w;
            y = k(ERFINV_LOW[6]) + y * w;
            y = k(ERFINV_LOW[7]) + y * w;
            y = k(ERFINV_LOW[8]) + y * w;
        } else {
            w = f32::sqrt(-f32::ln((1.0f32 - a) * (1.0f32 + a))) - 3.0f32;
            y = k(ERFINV_HIGH[0]);
            y = k(ERFINV_HIGH[1]) + y * w;
            y = k(ERFINV_HIGH[2]) + y * w;
            y = k(ERFINV_HIGH[3]) + y * w;
            y = k(ERFINV_HIGH[4]) + y * w;
            y = k(ERFINV_HIGH[5]) + y * w;
            y = k(ERFINV_HIGH[6]) + y * w;
            y = k(ERFINV_HIGH[7]) + y * w;
            y = k(ERFINV_HIGH[8]) + y * w;
        }
        result = x * y;
    }
    result
}

#[cube(no_debug_symbols)]
fn power(a: f32, b: f32) -> f32 {
    let mut result = f32::powf(a, b);
    if b == 0.0f32 || a == 1.0f32 || (a == -1.0f32 && b.is_inf()) {
        result = 1.0f32;
    } else if a.is_nan() || b.is_nan() {
        result = k(NAN);
    } else if u32::reinterpret(a) >> 31 != 0 {
        let integral = f32::trunc(b) == b;
        if finite(a) && a != 0.0f32 && finite(b) && !integral {
            result = k(NAN);
        } else {
            let value = f32::powf(f32::abs(a), b);
            result = select(integral && f32::abs(b) % 2.0f32 == 1.0f32, -value, value);
        }
    }
    result
}

#[cube(no_debug_symbols)]
fn param(s: &[u32], #[comptime] at: usize) -> f32 {
    f32::reinterpret(s[at])
}

// The stock `unary` for one op; ops it does not name give NaN.
#[cube(no_debug_symbols)]
fn unary(x: f32, s: &[u32], #[comptime] op: u32) -> f32 {
    let key = order_key(x);
    let positive = !x.is_nan() && key > 0;
    let negative = !x.is_nan() && key < 0;
    let mut v = k(NAN);
    if comptime![op == 0] {
        v = select(x < -80.0f32, exp_tail(x, 1.0f32), f32::exp(x));
    }
    if comptime![op == 1] {
        v = f32::sin(x);
    }
    if comptime![op == 2] {
        v = f32::cos(x);
    }
    if comptime![op == 3] {
        v = gated(x, x);
    }
    if comptime![op == 4] {
        let tail = erfc_positive(f32::abs(x) * k(SQRT_HALF));
        v = 0.5f32 * x * select(x < 0.0f32, tail, 2.0f32 - tail);
    }
    if comptime![op == 5] {
        v = f32::abs(x);
    }
    if comptime![op == 6] {
        v = select(key > 0 && key < 0x00800000, 1.0f32, f32::ceil(x));
    }
    if comptime![op == 7] {
        v = select(key < 0 && key > -0x00800000, -1.0f32, f32::floor(x));
    }
    if comptime![op == 8] {
        v = f32::round(x);
    }
    if comptime![op == 9] {
        v = f32::trunc(x);
    }
    if comptime![op == 10] {
        let sign = i32::cast_from(key > 0) - i32::cast_from(key < 0);
        v = select(x.is_nan(), 0.0f32, f32::cast_from(sign));
    }
    if comptime![op == 11] {
        v = -x;
    }
    if comptime![op == 12] {
        v = 1.0f32 / x;
    }
    if comptime![op == 13] {
        v = f32::sqrt(x);
    }
    if comptime![op == 14] {
        v = 1.0f32 / f32::sqrt(x);
    }
    if comptime![op == 15] {
        v = x * x;
    }
    if comptime![op == 16] {
        v = exp_minus_one(x);
    }
    if comptime![op == 17] {
        v = f32::ln(x);
    }
    if comptime![op == 18] {
        v = log_one_plus(x);
    }
    if comptime![op == 19] {
        v = f32::tan(x);
    }
    if comptime![op == 20] {
        v = f32::sinh(x);
    }
    if comptime![op == 21] {
        v = f32::cosh(x);
    }
    if comptime![op == 22] {
        v = f32::tanh(x);
    }
    if comptime![op == 23] {
        v = f32::asin(x);
    }
    if comptime![op == 24] {
        v = f32::acos(x);
    }
    if comptime![op == 25] {
        v = select(x == 0.0f32, x, f32::atan(x));
    }
    if comptime![op == 26] {
        v = select(x == 0.0f32, x, f32::asinh(x));
    }
    if comptime![op == 27] {
        v = f32::acosh(x);
    }
    if comptime![op == 28] {
        v = select(x == 0.0f32, x, f32::atanh(x));
    }
    if comptime![op == 29] {
        v = erf_value(x);
    }
    if comptime![op == 30] {
        v = erf_inverse(x);
    }
    if comptime![op == 31] {
        v = sigmoid(x);
    }
    if comptime![op == 32] {
        v = select(
            x.is_nan(),
            param(s, P),
            select(x.is_inf(), select(x > 0.0f32, param(s, Q), param(s, R)), x),
        );
    }
    if comptime![op == 33] {
        v = select(negative, 0.0f32, x);
    }
    if comptime![op == 34] {
        let cube = k(GELU_CUBE) * x * x * x;
        v = 0.5f32 * x * (1.0f32 + f32::tanh(k(GELU_TANH) * (x + cube)));
    }
    if comptime![op == 35] {
        v = gated(x, k(QUICK_GELU) * x);
    }
    if comptime![op == 36] {
        v = select(positive, 1.0f32, 0.0f32);
    }
    if comptime![op == 37] {
        v = select(positive, x, exp_minus_one(x));
    }
    if comptime![op == 38] {
        v = minimum(maximum((x + 3.0f32) / 6.0f32, 0.0f32), 1.0f32);
    }
    if comptime![op == 39] {
        v = x * minimum(maximum((x + 3.0f32) / 6.0f32, 0.0f32), 1.0f32);
    }
    if comptime![op == 40] {
        v = maximum(x, 0.0f32) + log_one_plus(f32::exp(-f32::abs(x)));
    }
    if comptime![op == 41] {
        v = select(negative, multiply(param(s, P), x), x);
    }
    if comptime![op == 42] {
        let (p, q, r) = (param(s, P), param(s, Q), param(s, R));
        v = select(
            positive,
            q * x * x + r * x,
            (exp_minus_one(minimum(x, param(s, T))) - x) * p + r * x,
        );
    }
    if comptime![op == 43] {
        v = multiply(x, param(s, P));
    }
    v
}

// Stock `close`: within q + p·|b| in order-key units, NaNs equal when r is set.
#[cube(no_debug_symbols)]
fn close(a: f32, b: f32, s: &[u32]) -> bool {
    let (ak, bk) = (order_key(a), order_key(b));
    let mut result = false;
    if a.is_nan() || b.is_nan() {
        result = param(s, R) != 0.0f32 && a.is_nan() && b.is_nan();
    } else if ak == bk {
        result = true;
    } else if finite(a)
        && finite(b)
        && !(order_key(param(s, P)) == 0 && order_key(param(s, Q)) == 0)
    {
        result = i32::abs(order_key(add(a, -b)))
            <= order_key(add(param(s, Q), multiply(param(s, P), f32::abs(b))));
    }
    result
}

#[cube(no_debug_symbols)]
fn rhs_at(s: &[u32]) -> usize {
    (u64::cast_from(ABSOLUTE_POS_Y) * u64::cast_from(s[BR])
        + u64::cast_from(ABSOLUTE_POS_X) * u64::cast_from(s[BC])) as usize
}

#[cube(no_debug_symbols)]
fn third_at(s: &[u32]) -> usize {
    (u64::cast_from(ABSOLUTE_POS_Y) * u64::cast_from(s[CR])
        + u64::cast_from(ABSOLUTE_POS_X) * u64::cast_from(s[CC])) as usize
}

#[cube(no_debug_symbols)]
fn at(s: &[u32]) -> usize {
    (u64::cast_from(ABSOLUTE_POS_Y) * u64::cast_from(s[WIDTH]) + u64::cast_from(ABSOLUTE_POS_X))
        as usize
}

// Ops 0..=79 on FP32: unary, the causal masks 44 and 45, and binary from 64.
#[cube(no_debug_symbols)]
fn float(src: &[f32], dst: &mut [f32], b: &[f32], c: &[f32], s: &[u32], #[comptime] op: u32) {
    let i = at(s);
    let a = src[i];
    let mut rhs = 0.0f32;
    if s[B] != 0xffffffff {
        rhs = b[rhs_at(s)];
    }
    let mut v = k(NAN);
    if comptime![op == 44 || op == 45] {
        let last = s[WIDTH] - s[QUERIES] + ABSOLUTE_POS_Y % s[QUERIES];
        let mut keep = ABSOLUTE_POS_X <= last;
        if comptime![op == 45] {
            keep = keep && last - ABSOLUTE_POS_X < u32::cast_from(param(s, P));
        }
        v = select(keep, a, k(NEG_INF));
    } else if comptime![op < 64] {
        v = unary(a, s, op);
    }
    if comptime![op == 64] {
        v = a + rhs;
    }
    if comptime![op == 65] {
        v = a - rhs;
    }
    if comptime![op == 66] {
        v = multiply(a, rhs);
    }
    if comptime![op == 67] {
        v = a / rhs;
    }
    if comptime![op == 68] {
        v = f32::floor(a / rhs);
    }
    if comptime![op == 69] {
        v = a % rhs;
        if v != 0.0f32 && (u32::reinterpret(v) >> 31) != (u32::reinterpret(rhs) >> 31) {
            v += rhs;
        }
    }
    if comptime![op == 70] {
        v = power(a, rhs);
    }
    if comptime![op == 71] {
        v = maximum(a, rhs);
    }
    if comptime![op == 72] {
        v = minimum(a, rhs);
    }
    if comptime![op == 73] {
        v = f32::atan2(a, rhs);
    }
    if comptime![op == 74] {
        v = log_add_exp(a, rhs);
    }
    if comptime![op == 75] {
        v = minimum(maximum(a, rhs), c[third_at(s)]);
    }
    if comptime![op == 76] {
        let p = param(s, P);
        let gate = minimum(a, p);
        let up = minimum(maximum(rhs, -p), p);
        v = multiply(gated(gate, param(s, Q) * gate), up + param(s, R));
    }
    dst[i] = v;
}

// Ops 80..=95: FP32 comparisons and classes to bytes.
#[cube(no_debug_symbols)]
fn compare(src: &[f32], dst: &mut [u8], b: &[f32], s: &[u32], #[comptime] op: u32) {
    let i = at(s);
    let a = src[i];
    let mut rhs = 0.0f32;
    if s[B] != 0xffffffff {
        rhs = b[rhs_at(s)];
    }
    let (ak, bk) = (order_key(a), order_key(rhs));
    let ordered = !a.is_nan() && !rhs.is_nan();
    let mut value = a == k(INF);
    if comptime![op == 80] {
        value = ordered && ak == bk;
    }
    if comptime![op == 81] {
        value = !ordered || ak != bk;
    }
    if comptime![op == 82] {
        value = ordered && ak < bk;
    }
    if comptime![op == 83] {
        value = ordered && ak <= bk;
    }
    if comptime![op == 84] {
        value = ordered && ak > bk;
    }
    if comptime![op == 85] {
        value = ordered && ak >= bk;
    }
    if comptime![op == 86] {
        value = close(a, rhs, s);
    }
    if comptime![op == 87] {
        value = a.is_nan();
    }
    if comptime![op == 88] {
        value = a.is_inf();
    }
    if comptime![op == 89] {
        value = finite(a);
    }
    if comptime![op == 90] {
        value = a == k(NEG_INF);
    }
    dst[i] = select(value, 1u8, 0u8);
}

// Ops 96..=99: logic on bytes.
#[cube(no_debug_symbols)]
fn logic(src: &[u8], dst: &mut [u8], b: &[u8], s: &[u32], #[comptime] op: u32) {
    let i = at(s);
    let a = src[i] != 0;
    let mut rhs = false;
    if s[B] != 0xffffffff {
        rhs = b[rhs_at(s)] != 0;
    }
    let mut value = !a;
    if comptime![op == 96] {
        value = a && rhs;
    }
    if comptime![op == 97] {
        value = a || rhs;
    }
    if comptime![op == 98] {
        value = a != rhs;
    }
    dst[i] = select(value, 1u8, 0u8);
}

// Ops 100..=111: bitwise and shifts on 32-bit words.
#[cube(no_debug_symbols)]
fn bits(src: &[u32], dst: &mut [u32], b: &[u32], s: &[u32], #[comptime] op: u32) {
    let i = at(s);
    let a = src[i];
    let mut rhs = 0u32;
    if s[B] != 0xffffffff {
        rhs = b[rhs_at(s)];
    }
    let mut value = 0u32;
    if comptime![op == 100] {
        value = a & rhs;
    } else if comptime![op == 101] {
        value = a | rhs;
    } else if comptime![op == 102] {
        value = a ^ rhs;
    } else if comptime![op == 103] {
        value = a ^ 0xffffffff;
    } else if rhs < 32 {
        value = if comptime![op == 104] {
            a << rhs
        } else {
            a >> rhs
        };
    }
    dst[i] = value;
}

// Ops from 112: pick each element from b or c by the byte mask.
#[cube(no_debug_symbols)]
fn choose<E: CubePrimitive>(src: &[u8], dst: &mut [E], b: &[E], c: &[E], s: &[u32]) {
    let i = at(s);
    if src[i] != 0 {
        dst[i] = b[rhs_at(s)];
    } else {
        dst[i] = c[third_at(s)];
    }
}

pub(super) fn source(op: u32) -> Result<CString> {
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(32).into(),
            ExecutionMode::Unchecked,
            AddressType::U64,
        )
        .no_contraction()
        .no_debug_info()
        .kernel_name("pointwise"),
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
    let s = buffer!(u32, 4);
    macro_rules! choose {
        ($ty:ty) => {{
            let mut dst = buffer!($ty, 1);
            let (b, c) = (buffer!($ty, 2), buffer!($ty, 3));
            choose::expand::<$ty>(scope, &buffer!(u8, 0), &mut dst, &b, &c, &s)
        }};
    }
    match op {
        116 => choose!(u8),
        115 => choose!(u16),
        112.. => choose!(u32),
        100.. => {
            let mut dst = buffer!(u32, 1);
            bits::expand(scope, &buffer!(u32, 0), &mut dst, &buffer!(u32, 2), &s, op)
        }
        96.. => {
            let mut dst = buffer!(u8, 1);
            logic::expand(scope, &buffer!(u8, 0), &mut dst, &buffer!(u8, 2), &s, op)
        }
        80.. => {
            let mut dst = buffer!(u8, 1);
            compare::expand(scope, &buffer!(f32, 0), &mut dst, &buffer!(f32, 2), &s, op)
        }
        _ => {
            let mut dst = buffer!(f32, 1);
            let (src, b, c) = (buffer!(f32, 0), buffer!(f32, 2), buffer!(f32, 3));
            float::expand(scope, &src, &mut dst, &b, &c, &s, op)
        }
    }
    let kernel = CppCompiler::<Metal>::default()
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower Metal pointwise"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid Metal pointwise source"))
}
