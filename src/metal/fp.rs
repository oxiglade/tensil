// The stock point-shader float helpers. Metal compares and arithmetic can treat subnormals as zero, so
// these order by bits and rebuild subnormal results by hand, exactly as the stock text does.
use cubecl_core::{self as cubecl, prelude::*};

#[cube(no_debug_symbols)]
pub fn order_key(x: f32) -> i32 {
    let bits = u32::reinterpret(x);
    let magnitude = i32::reinterpret(bits & 0x7fffffff);
    select(bits >> 31 != 0, -magnitude, magnitude)
}

#[cube(no_debug_symbols)]
pub fn maximum(a: f32, b: f32) -> f32 {
    select(
        a.is_nan() || (!b.is_nan() && order_key(a) > order_key(b)),
        a,
        b,
    )
}

#[cube(no_debug_symbols)]
pub fn minimum(a: f32, b: f32) -> f32 {
    select(
        a.is_nan() || (!b.is_nan() && order_key(a) < order_key(b)),
        a,
        b,
    )
}

#[cube(no_debug_symbols)]
pub fn with_sign(magnitude: f32, sign: u32) -> f32 {
    f32::reinterpret((u32::reinterpret(magnitude) & 0x7fffffff) | sign)
}

// Metal `frexp` of a positive normal float: the mantissa in [0.5, 1) and its exponent.
#[cube(no_debug_symbols)]
fn mantissa(x: f32) -> f32 {
    f32::reinterpret((u32::reinterpret(x) & 0x007fffff) | 0x3f000000)
}

#[cube(no_debug_symbols)]
fn exponent(x: f32) -> i32 {
    i32::cast_from(u32::reinterpret(x) >> 23) - 126
}

#[cube(no_debug_symbols)]
pub fn multiply(a: f32, b: f32) -> f32 {
    let aa = u32::reinterpret(a) & 0x7fffffff;
    let bb = u32::reinterpret(b) & 0x7fffffff;
    let mut result = a * b;
    if aa != 0
        && bb != 0
        && !(aa >= 0x00800000 && bb >= 0x00800000 && (aa >> 23) + (bb >> 23) >= 128)
    {
        let sign = (u32::reinterpret(a) ^ u32::reinterpret(b)) & 0x80000000;
        if a.is_nan() || b.is_nan() {
            result = f32::reinterpret(0x7fc00000u32);
        } else if a.is_inf() || b.is_inf() {
            result = f32::reinterpret(sign | 0x7f800000);
        } else {
            let fa = select(aa < 0x00800000, f32::cast_from(aa), f32::abs(a));
            let fb = select(bb < 0x00800000, f32::cast_from(bb), f32::abs(b));
            let ma = mantissa(fa);
            let mb = mantissa(fb);
            let e = exponent(fa) + exponent(fb)
                - select(aa < 0x00800000, 149i32, 0i32)
                - select(bb < 0x00800000, 149i32, 0i32);
            let product = ma * mb;
            if e > -125 {
                result = f32::reinterpret(sign | u32::reinterpret(product.ldexp(e)));
            } else {
                let units = product.ldexp(e + 149);
                let mut rounded = units.round();
                if f32::abs(units - rounded) == 0.5 {
                    let error = fma(ma, mb, -product);
                    if error != 0.0 {
                        rounded = units.floor() + select(error > 0.0, 1.0f32, 0.0f32);
                    }
                }
                result = f32::reinterpret(sign | u32::cast_from(rounded));
            }
        }
    }
    result
}

#[cube(no_debug_symbols)]
pub fn scale_small(x: f32) -> f32 {
    let magnitude = u32::reinterpret(x) & 0x7fffffff;
    select(
        magnitude < 0x00800000,
        with_sign(
            f32::cast_from(magnitude) * f32::reinterpret(0x01000000u32),
            u32::reinterpret(x) & 0x80000000,
        ),
        x * f32::reinterpret(0x4b800000u32),
    )
}

#[cube(no_debug_symbols)]
pub fn add(a: f32, b: f32) -> f32 {
    let limit = order_key(f32::reinterpret(0x0d800000u32));
    let mut result = a + b;
    if i32::max(i32::abs(order_key(a)), i32::abs(order_key(b))) < limit {
        let sum = scale_small(a) + scale_small(b);
        result = if f32::abs(sum) >= f32::reinterpret(0x0c800000u32) {
            sum * f32::reinterpret(0x33800000u32)
        } else {
            let sign = u32::reinterpret(sum) & 0x80000000;
            f32::reinterpret(sign | u32::cast_from(f32::abs(sum) * f32::reinterpret(0x7e000000u32)))
        };
    }
    result
}

#[cube(no_debug_symbols)]
pub fn exp_tail(x: f32, scale: f32) -> f32 {
    let scaled = f32::exp(x + f32::reinterpret(0x42b17218u32)) * f32::abs(scale);
    let sign = u32::reinterpret(scale) & 0x80000000;
    select(
        scaled >= 4.0,
        with_sign(
            (scaled * f32::reinterpret(0x1f800000u32)) * f32::reinterpret(0x1f800000u32),
            sign,
        ),
        f32::reinterpret(sign | u32::cast_from((scaled * f32::reinterpret(0x4a000000u32)).round())),
    )
}

#[cube(no_debug_symbols)]
pub fn log_one_plus(x: f32) -> f32 {
    let u = 1.0 + x;
    let mut result = f32::ln(u) * (x / (u - 1.0));
    if u == 1.0 {
        result = x;
    } else if u <= 0.0 || u.is_nan() || u.is_inf() {
        result = f32::ln(u);
    }
    result
}

#[cube(no_debug_symbols)]
pub fn log_add_exp(a: f32, b: f32) -> f32 {
    let neg_inf = f32::reinterpret(0xff800000u32);
    let m = maximum(a, b);
    let mut result = m;
    if a == neg_inf {
        result = b;
    } else if b == neg_inf {
        result = a;
    } else if !(m.is_nan() || m.is_inf()) {
        let d = -f32::abs(a - b);
        result = if d < f32::reinterpret(0xc2a00000u32) {
            add(m, exp_tail(d, 1.0))
        } else {
            m + log_one_plus(f32::exp(d))
        };
    }
    result
}
