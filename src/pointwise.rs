use crate::rows::{elements, elements_mut};
use crate::{Comparison, Element, Unary};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Binary {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    /// Nonzero results follow the divisor's sign; exact zeros keep the dividend's sign.
    Remainder,
    Pow,
    /// Propagate NaNs and choose the right operand on a tie (including ±0).
    Maximum,
    /// The same NaN and tie rules as [`Self::Maximum`].
    Minimum,
    Atan2,
    LogAddExp,
}

fn maximum(a: f32, b: f32) -> f32 {
    if a.is_nan() || a > b {
        a
    } else {
        b
    }
}

fn minimum(a: f32, b: f32) -> f32 {
    if a.is_nan() || a < b {
        a
    } else {
        b
    }
}

impl Binary {
    pub(crate) fn apply(self, a: f32, b: f32) -> f32 {
        match self {
            Self::Add => a + b,
            Self::Sub => a - b,
            Self::Mul => a * b,
            Self::Div => a / b,
            Self::FloorDiv => (a / b).floor(),
            Self::Remainder => {
                let m = a % b;
                if m != 0. && (m < 0.) != (b < 0.) {
                    m + b
                } else {
                    m
                }
            }
            Self::Pow => a.powf(b),
            Self::Maximum => maximum(a, b),
            Self::Minimum => minimum(a, b),
            Self::Atan2 => a.atan2(b),
            Self::LogAddExp => {
                let hi = maximum(a, b);
                let lo = minimum(a, b);
                if lo == f32::NEG_INFINITY || hi == f32::INFINITY {
                    hi
                } else {
                    hi + (lo - hi).exp().ln_1p()
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Classify {
    IsNan,
    IsInf,
    IsFinite,
    IsNegInf,
    IsPosInf,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Logical {
    And,
    Or,
    Xor,
}

/// Unsigned 32-bit operations. A shift count of 32 or greater produces zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Bitwise {
    And,
    Or,
    Xor,
    LeftShift,
    RightShift,
}

#[derive(Clone, Copy)]
pub(crate) enum Op {
    Unary(Unary),
    Scale(f32),
    MaskCausal,
    MaskWindow(u32),
    NanToNum([f32; 3]),
    LeakyRelu(f32),
    Xielu([f32; 4]),
    ClampedSwiGlu([f32; 3]),
    Binary(Binary),
    Clip,
    Compare(Comparison),
    Close([f32; 3]),
    Classify(Classify),
    Logical(Logical),
    Not,
    Bitwise(Bitwise),
    Invert,
    Select(u32),
}

#[derive(Clone, Copy)]
pub(crate) struct Arg {
    pub slot: u32,
    pub row: u32,
    pub col: u32,
}

impl Arg {
    pub const NONE: Self = Self {
        slot: u32::MAX,
        row: 0,
        col: 0,
    };

    fn index(self, i: usize, width: usize) -> usize {
        i / width * self.row as usize + i % width * self.col as usize
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Point {
    pub op: Op,
    pub width: usize,
    pub b: Arg,
    pub c: Arg,
}

#[cfg(any(tensil_cuda, tensil_metal))]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct PointSpec {
    pub op: u32,
    pub width: u32,
    pub queries: u32,
    pub b: u32,
    pub c: u32,
    pub br: u32,
    pub bc: u32,
    pub cr: u32,
    pub cc: u32,
    pub p: f32,
    pub q: f32,
    pub r: f32,
    pub t: f32,
}

impl Point {
    pub(crate) fn element_size(&self) -> usize {
        match self.op {
            Op::Compare(_) | Op::Close(_) | Op::Classify(_) | Op::Logical(_) | Op::Not => 1,
            Op::Select(3) => 2,
            Op::Select(4) => 1,
            _ => 4,
        }
    }

    #[cfg(any(tensil_cuda, tensil_metal))]
    pub(crate) fn spec(&self) -> PointSpec {
        // The MSL and checked-in PTX consume these opcodes, not Rust enum discriminants.
        let op = match self.op {
            Op::Unary(Unary::Exp) => 0,
            Op::Unary(Unary::Sin) => 1,
            Op::Unary(Unary::Cos) => 2,
            Op::Unary(Unary::Silu) => 3,
            Op::Unary(Unary::Gelu) => 4,
            Op::Unary(Unary::Abs) => 5,
            Op::Unary(Unary::Ceil) => 6,
            Op::Unary(Unary::Floor) => 7,
            Op::Unary(Unary::Round) => 8,
            Op::Unary(Unary::Trunc) => 9,
            Op::Unary(Unary::Sign) => 10,
            Op::Unary(Unary::Neg) => 11,
            Op::Unary(Unary::Reciprocal) => 12,
            Op::Unary(Unary::Sqrt) => 13,
            Op::Unary(Unary::Rsqrt) => 14,
            Op::Unary(Unary::Square) => 15,
            Op::Unary(Unary::Expm1) => 16,
            Op::Unary(Unary::Log) => 17,
            Op::Unary(Unary::Log1p) => 18,
            Op::Unary(Unary::Tan) => 19,
            Op::Unary(Unary::Sinh) => 20,
            Op::Unary(Unary::Cosh) => 21,
            Op::Unary(Unary::Tanh) => 22,
            Op::Unary(Unary::Asin) => 23,
            Op::Unary(Unary::Acos) => 24,
            Op::Unary(Unary::Atan) => 25,
            Op::Unary(Unary::Asinh) => 26,
            Op::Unary(Unary::Acosh) => 27,
            Op::Unary(Unary::Atanh) => 28,
            Op::Unary(Unary::Erf) => 29,
            Op::Unary(Unary::ErfInv) => 30,
            Op::Unary(Unary::Sigmoid) => 31,
            Op::Unary(Unary::NanToNum) | Op::NanToNum(_) => 32,
            Op::Unary(Unary::Relu) => 33,
            Op::Unary(Unary::GeluTanh) => 34,
            Op::Unary(Unary::GeluQuick) => 35,
            Op::Unary(Unary::Step) => 36,
            Op::Unary(Unary::Elu) => 37,
            Op::Unary(Unary::HardSigmoid) => 38,
            Op::Unary(Unary::HardSwish) => 39,
            Op::Unary(Unary::Softplus) => 40,
            Op::LeakyRelu(_) => 41,
            Op::Xielu(_) => 42,
            Op::Scale(_) => 43,
            Op::MaskCausal => 44,
            Op::MaskWindow(_) => 45,
            Op::Binary(Binary::Add) => 64,
            Op::Binary(Binary::Sub) => 65,
            Op::Binary(Binary::Mul) => 66,
            Op::Binary(Binary::Div) => 67,
            Op::Binary(Binary::FloorDiv) => 68,
            Op::Binary(Binary::Remainder) => 69,
            Op::Binary(Binary::Pow) => 70,
            Op::Binary(Binary::Maximum) => 71,
            Op::Binary(Binary::Minimum) => 72,
            Op::Binary(Binary::Atan2) => 73,
            Op::Binary(Binary::LogAddExp) => 74,
            Op::Clip => 75,
            Op::ClampedSwiGlu(_) => 76,
            Op::Compare(Comparison::Equal) => 80,
            Op::Compare(Comparison::NotEqual) => 81,
            Op::Compare(Comparison::Less) => 82,
            Op::Compare(Comparison::LessEqual) => 83,
            Op::Compare(Comparison::Greater) => 84,
            Op::Compare(Comparison::GreaterEqual) => 85,
            Op::Close(_) => 86,
            Op::Classify(Classify::IsNan) => 87,
            Op::Classify(Classify::IsInf) => 88,
            Op::Classify(Classify::IsFinite) => 89,
            Op::Classify(Classify::IsNegInf) => 90,
            Op::Classify(Classify::IsPosInf) => 91,
            Op::Logical(Logical::And) => 96,
            Op::Logical(Logical::Or) => 97,
            Op::Logical(Logical::Xor) => 98,
            Op::Not => 99,
            Op::Bitwise(Bitwise::And) => 100,
            Op::Bitwise(Bitwise::Or) => 101,
            Op::Bitwise(Bitwise::Xor) => 102,
            Op::Invert => 103,
            Op::Bitwise(Bitwise::LeftShift) => 104,
            Op::Bitwise(Bitwise::RightShift) => 105,
            Op::Select(dtype) => 112 + dtype,
        };
        let [p, q, r, t] = match self.op {
            Op::NanToNum([p, q, r]) | Op::Close([p, q, r]) | Op::ClampedSwiGlu([p, q, r]) => {
                [p, q, r, 0.]
            }
            Op::Xielu(params) => params,
            Op::LeakyRelu(slope) | Op::Scale(slope) => [slope, 0., 0., 0.],
            Op::MaskWindow(window) => [window as f32, 0., 0., 0.],
            Op::Unary(Unary::NanToNum) => [0., f32::MAX, f32::MIN, 0.],
            _ => [0.; 4],
        };
        PointSpec {
            op,
            width: self.width as u32,
            queries: 0,
            b: self.b.slot,
            c: self.c.slot,
            br: self.b.row,
            bc: self.b.col,
            cr: self.c.row,
            cc: self.c.col,
            p,
            q,
            r,
            t,
        }
    }

    pub(crate) fn scalar<'a>(
        &self,
        input: &[u8],
        out: &mut [u8],
        queries: usize,
        arg: impl Fn(Arg) -> &'a [u8],
    ) {
        fn map<A: Element, B: Element>(x: &[u8], y: &mut [u8], f: impl Fn(usize, A) -> B) {
            for (i, (&a, dst)) in elements::<A>(x)
                .iter()
                .zip(elements_mut::<B>(y))
                .enumerate()
            {
                *dst = f(i, a);
            }
        }
        let index = |a: Arg, i| a.index(i, self.width);
        let b = self.b;
        let c = self.c;
        match self.op {
            Op::Unary(op) => map(input, out, |_, a| op.apply(a)),
            Op::Scale(scale) => map(input, out, |_, x: f32| x * scale),
            Op::MaskCausal => map(input, out, |i, x: f32| {
                if i % self.width <= self.width - queries + (i / self.width) % queries {
                    x
                } else {
                    f32::NEG_INFINITY
                }
            }),
            Op::MaskWindow(window) => map(input, out, |i, x: f32| {
                let last = self.width - queries + (i / self.width) % queries;
                if i % self.width <= last && last - i % self.width < window as usize {
                    x
                } else {
                    f32::NEG_INFINITY
                }
            }),
            Op::LeakyRelu(slope) => map(input, out, |_, x: f32| if x < 0. { slope * x } else { x }),
            Op::Xielu([an, ap, beta, eps]) => map(input, out, |_, x: f32| {
                if x > 0. {
                    ap * x * x + beta * x
                } else {
                    (x.min(eps).exp_m1() - x) * an + beta * x
                }
            }),
            Op::ClampedSwiGlu([limit, slope, offset]) => {
                let up = elements::<f32>(arg(b));
                map(input, out, |i, x: f32| {
                    let gate = minimum(x, limit);
                    (gate * crate::unary::sigmoid(slope * gate))
                        * (up[index(b, i)].clamp(-limit, limit) + offset)
                });
            }
            Op::NanToNum([nan, pos, neg]) => map(input, out, |_, a: f32| {
                if a.is_nan() {
                    nan
                } else if a == f32::INFINITY {
                    pos
                } else if a == f32::NEG_INFINITY {
                    neg
                } else {
                    a
                }
            }),
            Op::Binary(op) => {
                let y = elements::<f32>(arg(b));
                map(input, out, |i, a| op.apply(a, y[index(b, i)]));
            }
            Op::Clip => {
                let lo = elements::<f32>(arg(b));
                let hi = elements::<f32>(arg(c));
                map(input, out, |i, a| {
                    minimum(maximum(a, lo[index(b, i)]), hi[index(c, i)])
                });
            }
            Op::Compare(op) => {
                let y = elements::<f32>(arg(b));
                map(input, out, |i, a| u8::from(op.apply(a, y[index(b, i)])));
            }
            Op::Close([rtol, atol, equal_nan]) => {
                let y = elements::<f32>(arg(b));
                map(input, out, |i, a: f32| {
                    let b = y[index(b, i)];
                    u8::from(
                        a == b
                            || (a.is_finite()
                                && b.is_finite()
                                && (a - b).abs() <= atol + rtol * b.abs())
                            || (equal_nan != 0. && a.is_nan() && b.is_nan()),
                    )
                });
            }
            Op::Classify(op) => map(input, out, |_, a: f32| {
                u8::from(match op {
                    Classify::IsNan => a.is_nan(),
                    Classify::IsInf => a.is_infinite(),
                    Classify::IsFinite => a.is_finite(),
                    Classify::IsNegInf => a == f32::NEG_INFINITY,
                    Classify::IsPosInf => a == f32::INFINITY,
                })
            }),
            Op::Logical(op) => map(input, out, |i, a: u8| {
                let y = arg(b)[index(b, i)] != 0;
                u8::from(match op {
                    Logical::And => a != 0 && y,
                    Logical::Or => a != 0 || y,
                    Logical::Xor => (a != 0) != y,
                })
            }),
            Op::Not => map(input, out, |_, a: u8| u8::from(a == 0)),
            Op::Bitwise(op) => {
                let y = elements::<u32>(arg(b));
                map(input, out, |i, a: u32| {
                    let b = y[index(b, i)];
                    match op {
                        Bitwise::And => a & b,
                        Bitwise::Or => a | b,
                        Bitwise::Xor => a ^ b,
                        Bitwise::LeftShift => a.checked_shl(b).unwrap_or(0),
                        Bitwise::RightShift => a.checked_shr(b).unwrap_or(0),
                    }
                });
            }
            Op::Invert => map(input, out, |_, a: u32| !a),
            Op::Select(_) => {
                let size = self.element_size();
                for (i, (&mask, dst)) in input.iter().zip(out.chunks_exact_mut(size)).enumerate() {
                    let a = if mask != 0 { b } else { c };
                    let start = size * index(a, i);
                    dst.copy_from_slice(&arg(a)[start..start + size]);
                }
            }
        }
    }
}
