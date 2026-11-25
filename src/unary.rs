/// Elementwise FP32 functions on host tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Unary {
    Exp,
    Sin,
    Cos,
    Silu,
    /// `x * Φ(x)`, using the erf approximation in Abramowitz & Stegun 7.1.26.
    Gelu,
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
        }
    }
}

pub(crate) fn silu(x: f32) -> f32 {
    let e = (-x.abs()).exp();
    let sigmoid = if x < 0. { e } else { 1. } / (1. + e);
    x * sigmoid
}
