use crate::rows::{elements, elements_mut};
use crate::{Binary, Error, Result, Tensor};

impl<const R: usize> Tensor<R> {
    /// Scale each vector along `axis` by `min(1, max_norm * (sqrt(sum(x²)) + eps)⁻¹)`.
    /// `max_norm` and `eps` must be finite and positive. If the FP32 sum of squares
    /// overflows for a finite vector, the result is a vector of zeros.
    pub fn clip_norm(&self, axis: usize, max_norm: f32, eps: f32) -> Result<Self> {
        if !(max_norm.is_finite() && max_norm > 0. && eps.is_finite() && eps > 0.) {
            return Err(Error::Invalid(
                "max_norm and epsilon must be finite and positive",
            ));
        }
        let norm = self.square().sum(axis)?.sqrt();
        let factor = (&(&norm + eps).reciprocal() * max_norm).clamp(f32::NEG_INFINITY, 1.)?;
        self.mul(&factor)
    }
}

/// Ordered FP32 reductions. Extrema propagate NaNs; minimum keeps the first tie,
/// maximum the last. LogSumExp folds pairs without exponentiating unshifted inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Reduce {
    Sum,
    Product,
    Minimum,
    Maximum,
    LogSumExp,
    Mean,
    /// Population variance (divisor N). Empty or nonfinite inputs produce NaN.
    Variance,
    /// Population standard deviation, without first narrowing the variance to FP32.
    StdDev,
}

pub(crate) fn moments(xs: impl ExactSizeIterator<Item = f32> + Clone) -> (f64, f64) {
    let n = xs.len() as f64;
    let (mut sum, mut low) = (0f64, 0.);
    for x in xs.clone().map(f64::from) {
        let next = sum + x;
        low += if sum.abs() >= x.abs() {
            (sum - next) + x
        } else {
            (x - next) + sum
        };
        sum = next;
    }
    let mean = (sum + low) / n;
    let variance = xs.map(|x| (f64::from(x) - mean).powi(2)).sum::<f64>() / n;
    (mean, variance)
}

impl Reduce {
    pub(crate) fn fold(self, xs: impl ExactSizeIterator<Item = f32> + Clone) -> f32 {
        match self {
            Self::Variance => moments(xs).1 as f32,
            Self::StdDev => moments(xs).1.sqrt() as f32,
            Self::Sum => xs.fold(0., |a, b| a + b),
            Self::Mean => {
                let n = xs.len();
                xs.fold(0., |a, b| a + b) / n as f32
            }
            Self::Product => xs.product(),
            Self::Minimum => xs
                .reduce(|a, b| Binary::Minimum.apply(b, a))
                .unwrap_or(f32::INFINITY),
            Self::Maximum => xs
                .reduce(|a, b| Binary::Maximum.apply(a, b))
                .unwrap_or(f32::NEG_INFINITY),
            Self::LogSumExp => xs
                .reduce(|a, b| Binary::LogAddExp.apply(a, b))
                .unwrap_or(f32::NEG_INFINITY),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Reduction {
    Float(Reduce),
    ArgMin,
    ArgMax,
    All,
    Any,
    CountNonzero,
    SortedMedian,
}

impl Reduction {
    #[cfg(any(tensil_metal, tensil_cuda))]
    pub(crate) fn opcode(self) -> u32 {
        match self {
            Self::Float(Reduce::Sum) => 0,
            Self::Float(Reduce::Product) => 1,
            Self::Float(Reduce::Minimum) => 2,
            Self::Float(Reduce::Maximum) => 3,
            Self::Float(Reduce::LogSumExp) => 4,
            Self::Float(Reduce::Mean) => 5,
            Self::ArgMin => 6,
            Self::ArgMax => 7,
            Self::All => 8,
            Self::Any => 9,
            Self::Float(Reduce::Variance) => 10,
            Self::Float(Reduce::StdDev) => 11,
            Self::CountNonzero => 12,
            Self::SortedMedian => 13,
        }
    }
    pub(crate) fn rows(self, width: usize, input: &[u8], out: &mut [u8]) {
        match self {
            Self::CountNonzero => {
                for (row, y) in elements::<f32>(input)
                    .chunks_exact(width)
                    .zip(elements_mut::<u32>(out))
                {
                    *y = row.iter().filter(|&&v| v != 0.).count() as u32;
                }
            }
            Self::SortedMedian => {
                for (row, y) in elements::<f32>(input)
                    .chunks_exact(width)
                    .zip(elements_mut::<f32>(out))
                {
                    let mid = width / 2;
                    *y = if row[width - 1].is_nan() {
                        f32::NAN
                    } else if width.is_multiple_of(2) {
                        ((f64::from(row[mid - 1]) + f64::from(row[mid])) * 0.5) as f32
                    } else {
                        row[mid]
                    };
                }
            }
            Self::Float(op) => {
                for (row, y) in elements::<f32>(input)
                    .chunks_exact(width)
                    .zip(elements_mut::<f32>(out))
                {
                    *y = op.fold(row.iter().copied());
                }
            }
            Self::ArgMin | Self::ArgMax => {
                for (row, y) in elements::<f32>(input)
                    .chunks_exact(width)
                    .zip(elements_mut::<u32>(out))
                {
                    let mut best = 0;
                    for (i, &v) in row.iter().enumerate().skip(1) {
                        if row[best].is_nan() {
                            break;
                        }
                        if v.is_nan()
                            || if matches!(self, Self::ArgMin) {
                                v < row[best]
                            } else {
                                v > row[best]
                            }
                        {
                            best = i;
                        }
                    }
                    *y = best as u32;
                }
            }
            Self::All | Self::Any => {
                for (row, y) in input.chunks_exact(width).zip(out) {
                    *y = u8::from(if matches!(self, Self::All) {
                        row.iter().all(|&v| v != 0)
                    } else {
                        row.iter().any(|&v| v != 0)
                    });
                }
            }
        }
    }
}
