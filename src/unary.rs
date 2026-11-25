/// Elementwise FP32 functions. `Round` breaks ties to even; `Sign` returns zero for NaN.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Unary {
    Exp,
    Sin,
    Cos,
    Silu,
    /// `x * Φ(x)`. The scalar path uses Abramowitz & Stegun 7.1.26.
    Gelu,
    Abs,
    Ceil,
    Floor,
    Round,
    Trunc,
    Sign,
    Neg,
    Reciprocal,
    Sqrt,
    Rsqrt,
    Square,
    Expm1,
    Log,
    Log1p,
    Tan,
    Sinh,
    Cosh,
    Tanh,
    Asin,
    Acos,
    Atan,
    Asinh,
    Acosh,
    Atanh,
    Erf,
    ErfInv,
    Sigmoid,
    /// Replace NaN with zero and infinities with the nearest finite FP32 value.
    NanToNum,
    Relu,
    GeluTanh,
    GeluQuick,
    Step,
    Elu,
    HardSigmoid,
    HardSwish,
    Softplus,
}

impl Unary {
    pub(crate) fn apply(self, x: f32) -> f32 {
        match self {
            Self::Exp => x.exp(),
            Self::Sin => x.sin(),
            Self::Cos => x.cos(),
            Self::Silu => silu(x),
            Self::Gelu => {
                let z = f64::from(x.abs()) * std::f64::consts::FRAC_1_SQRT_2;
                let t = 1. / (1. + 0.3275911 * z);
                let poly =
                    ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
                        + 0.254829592)
                        * t;
                let tail = 0.5 * poly * (-z * z).exp();
                (f64::from(x) * if x < 0. { tail } else { 1. - tail }) as f32
            }
            Self::Abs => x.abs(),
            Self::Ceil => x.ceil(),
            Self::Floor => x.floor(),
            Self::Round => x.round_ties_even(),
            Self::Trunc => x.trunc(),
            Self::Sign => (x > 0.) as i32 as f32 - (x < 0.) as i32 as f32,
            Self::Neg => -x,
            Self::Reciprocal => x.recip(),
            Self::Sqrt => x.sqrt(),
            Self::Rsqrt => x.sqrt().recip(),
            Self::Square => x * x,
            Self::Expm1 => x.exp_m1(),
            Self::Log => x.ln(),
            Self::Log1p => x.ln_1p(),
            Self::Tan => x.tan(),
            Self::Sinh => x.sinh(),
            Self::Cosh => x.cosh(),
            Self::Tanh => x.tanh(),
            Self::Asin => x.asin(),
            Self::Acos => x.acos(),
            Self::Atan => x.atan(),
            Self::Asinh => x.asinh(),
            Self::Acosh => x.acosh(),
            Self::Atanh => x.atanh(),
            Self::Erf => erf(f64::from(x)) as f32,
            Self::ErfInv => erf_inv(x),
            Self::Sigmoid => sigmoid(x),
            Self::NanToNum if x.is_nan() => 0.,
            Self::NanToNum => x.clamp(f32::MIN, f32::MAX),
            Self::Relu if x < 0. => 0.,
            Self::Relu => x,
            Self::GeluTanh => 0.5 * x * (1. + (0.7978846 * (x + 0.044715 * x * x * x)).tanh()),
            Self::GeluQuick => x * sigmoid(1.702 * x),
            Self::Step => u8::from(x > 0.) as f32,
            Self::Elu if x > 0. => x,
            Self::Elu => x.exp_m1(),
            Self::HardSigmoid => ((x + 3.) / 6.).clamp(0., 1.),
            Self::HardSwish => x * Self::HardSigmoid.apply(x),
            Self::Softplus => x.max(0.) + (-x.abs()).exp().ln_1p(),
        }
    }
}

pub(crate) fn sigmoid(x: f32) -> f32 {
    let e = (-x.abs()).exp();
    (if x < 0. { e } else { 1. }) / (1. + e)
}

pub(crate) fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn erf(x: f64) -> f64 {
    if x.is_nan() || x.abs() >= 6. {
        return x.signum();
    }
    // The series for exp(x²) erf(x) has no cancellation.
    let z = x * x;
    let (mut sum, mut term) = (1., 1.);
    for n in 1.. {
        term *= 2. * z / f64::from(2 * n + 1);
        sum += term;
        if term <= f64::EPSILON * sum {
            break;
        }
    }
    x * std::f64::consts::FRAC_2_SQRT_PI * (-z).exp() * sum
}

fn erf_inv(x: f32) -> f32 {
    if x.abs() == 1. {
        return f32::INFINITY.copysign(x);
    }
    if x.is_nan() || x.abs() > 1. || x == 0. {
        return if x == 0. { x } else { f32::NAN };
    }
    // Winitzki's seed, refined against the forward function in f64.
    let a = f64::from(x.abs());
    let log = (-a * a).ln_1p();
    let t = 2. / (std::f64::consts::PI * 0.147) + 0.5 * log;
    let mut y = (-log / (0.147 * ((t * t - log / 0.147).sqrt() + t))).sqrt();
    for _ in 0..3 {
        y -= (erf(y) - a) * (y * y).exp() / std::f64::consts::FRAC_2_SQRT_PI;
    }
    (y as f32).copysign(x)
}
