use crate::rows::{elements, elements_mut};
use crate::Binary;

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
}

impl Reduce {
    pub(crate) fn fold(self, xs: impl ExactSizeIterator<Item = f32>) -> f32 {
        match self {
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
        }
    }
    pub(crate) fn rows(self, width: usize, input: &[u8], out: &mut [u8]) {
        match self {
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
