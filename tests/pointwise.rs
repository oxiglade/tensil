use std::fmt::Debug;
use tensil::{
    Binary, Bitwise, Classify, Comparison, Device, Element, Error, IoBuffer, Logical, RowInput,
    RowProgram, Unary, Workspace,
};

type TestResult<T = ()> = Result<T, Error>;
const INF: f32 = f32::INFINITY;
const NAN: f32 = f32::NAN;

fn filled<T: Element>(device: Device, values: &[T]) -> TestResult<IoBuffer<1, T>> {
    let mut buffer = device.reserve_io(values.len())?;
    buffer.fill(values.len(), |i| values[i])?;
    Ok(buffer)
}

fn one<T: Element, U: Element>(
    device: Device,
    ws: &mut Workspace,
    values: &[T],
    build: impl FnOnce(&RowInput) -> TestResult<RowProgram<U, T>>,
) -> TestResult<Vec<U>> {
    let slot = RowInput::matrix(1..=1, values.len())?;
    let plan = build(&slot)?.prepare(ws, 0)?;
    let a = filled(device, values)?;
    let mut out = device.reserve_io(values.len())?;
    plan.run_into(ws, &a, &mut out)?;
    Ok(out.read()?.to_vec())
}

fn pair<T: Element, U: Element>(
    device: Device,
    ws: &mut Workspace,
    x: &[T],
    y: &[T],
    build: impl FnOnce(&RowInput, &RowInput) -> TestResult<RowProgram<U, T>>,
) -> TestResult<Vec<U>> {
    assert_eq!(x.len(), y.len());
    let primary = RowInput::matrix(1..=1, x.len())?;
    let rhs = RowInput::matrix(1..=1, y.len())?;
    let plan = build(&primary, &rhs)?.prepare(ws, 0)?;
    let a = filled(device, x)?;
    let b = filled(device, y)?;
    let mut out = device.reserve_io(x.len())?;
    plan.run_bound_into(ws, [rhs.bind_arg(&b), primary.bind_arg(&a)], &mut out)?;
    Ok(out.read()?.to_vec())
}

fn floats(
    label: impl Debug,
    actual: &[f32],
    expected: impl ExactSizeIterator<Item = f32>,
    rtol: f64,
) {
    assert_eq!(actual.len(), expected.len(), "{label:?}");
    for (i, (&got, want)) in actual.iter().zip(expected).enumerate() {
        let matches = if want.is_nan() {
            got.is_nan()
        } else if rtol == 0. || want == 0. || want.is_infinite() {
            got.to_bits() == want.to_bits()
        } else {
            // At -95, SiLU multiplies a sigmoid already rounded to a subnormal.
            let rel = if want.is_subnormal() {
                rtol.max(0.0002)
            } else {
                rtol
            };
            (f64::from(got) - f64::from(want)).abs() <= rel * f64::from(want).abs()
        };
        assert!(
            matches,
            "{label:?}[{i}]: got {got:?} ({:08x}), expected {want:?} ({:08x})",
            got.to_bits(),
            want.to_bits()
        );
    }
}

fn unary_math(device: Device, ws: &mut Workspace) -> TestResult {
    use Unary::*;
    type Oracle = fn(f64) -> f64;
    let x = [
        -INF, -95., -8., -2.5, -1.5, -1., -0.75, -0.5, -1e-8, -0., 0., 1e-8, 0.5, 0.75, 1., 1.5,
        2.5, 8., 95., INF, NAN,
    ];
    let exact: &[(Unary, Oracle)] = &[
        (Abs, f64::abs),
        (Ceil, f64::ceil),
        (Floor, f64::floor),
        (Round, f64::round_ties_even),
        (Trunc, f64::trunc),
        (Sign, |x| {
            if x > 0. {
                1.
            } else if x < 0. {
                -1.
            } else {
                0.
            }
        }),
        (Neg, |x| -x),
        (Square, |x| x * x),
        (NanToNum, |x| {
            if x.is_nan() {
                0.
            } else {
                x.clamp(f64::from(f32::MIN), f64::from(f32::MAX))
            }
        }),
    ];
    let approx: &[(Unary, Oracle)] = &[
        (Exp, f64::exp),
        (Expm1, f64::exp_m1),
        (Log, f64::ln),
        (Log1p, f64::ln_1p),
        (Reciprocal, f64::recip),
        (Sqrt, f64::sqrt),
        (Rsqrt, |x| 1. / x.sqrt()),
        (Sin, f64::sin),
        (Cos, f64::cos),
        (Tan, f64::tan),
        (Sinh, f64::sinh),
        (Cosh, f64::cosh),
        (Tanh, f64::tanh),
        (Asin, f64::asin),
        (Acos, f64::acos),
        (Atan, f64::atan),
        (Asinh, f64::asinh),
        (Acosh, f64::acosh),
        (Atanh, f64::atanh),
        (Sigmoid, |x| 1. / (1. + (-x).exp())),
        (Silu, |x| x / (1. + (-x).exp())),
    ];
    for (ops, rtol) in [(exact, 0.), (approx, 5e-6)] {
        for &(op, oracle) in ops {
            let out = one(device, ws, &x, |s| Ok(RowProgram::new(s)?.unary(op)))?;
            floats(
                op,
                &out,
                x.iter().map(|&v| oracle(f64::from(v)) as f32),
                rtol,
            );
        }
    }

    let out = one(device, ws, &x, |s| {
        Ok(RowProgram::new(s)?.nan_to_num(3., -4., 5.))
    })?;
    floats(
        "explicit nan_to_num",
        &out,
        x.into_iter().map(|v| match v {
            INF => -4.,
            v if v == -INF => 5.,
            v if v.is_nan() => 3.,
            v => v,
        }),
        0.,
    );

    let tiny = f32::from_bits(1);
    for (op, expected) in [
        (Sign, [-1., 1.]),
        (Step, [0., 1.]),
        (Relu, [0., tiny]),
        (Floor, [-1., 0.]),
        (Ceil, [-0., 1.]),
        (Trunc, [-0., 0.]),
        (Round, [-0., 0.]),
    ] {
        let y = one(device, ws, &[-tiny, tiny], |s| {
            Ok(RowProgram::new(s)?.unary(op))
        })?;
        floats(op, &y, expected.into_iter(), 0.);
    }

    // erfc, erf, and NormalDist.inv_cdf((1+x)/2)/sqrt(2) from Python's stdlib.
    let goldens: &[(Unary, &[f32], &[f32], f64)] = &[
        (
            Gelu,
            &[-INF, -2., -0.5, -0., 0., 0.25, 1., 1.5, 3.2, INF, NAN],
            &[
                NAN,
                -0.045500264,
                -0.15426877,
                -0.,
                0.,
                0.14967658,
                0.8413447,
                1.3997892,
                3.197_801,
                INF,
                NAN,
            ],
            6e-6,
        ),
        // The legacy Gaussian CDF approximation has ~1% relative error this far into the tail.
        (Gelu, &[-8., -4.], &[-4.9767685e-15, -0.00012668497], 0.012),
        (
            Erf,
            &[-INF, -2., -0.5, -0., 0., 0.25, 1.5, INF, NAN],
            &[
                -1., -0.9953223, -0.5204999, -0., 0., 0.2763264, 0.96610516, 1., NAN,
            ],
            5e-6,
        ),
        (
            ErfInv,
            &[
                -2., -1., -0.75, -0.5, -0., 0., 0.125, 0.75, 0.99, 1., 2., NAN,
            ],
            &[
                NAN,
                -INF,
                -0.8134198,
                -0.47693628,
                -0.,
                0.,
                0.111235455,
                0.8134198,
                1.8213866,
                INF,
                NAN,
                NAN,
            ],
            4e-5,
        ),
        (
            ErfInv,
            &[-0.99999994, 0.99999994],
            &[-3.832_507, 3.832_507],
            0.001,
        ),
        (
            Relu,
            &[-INF, -2., 0., 2., INF, NAN],
            &[0., 0., 0., 2., INF, NAN],
            0.,
        ),
    ];
    for &(op, input, expected, rtol) in goldens {
        let out = one(device, ws, input, |s| Ok(RowProgram::new(s)?.unary(op)))?;
        floats(op, &out, expected.iter().copied(), rtol);
    }

    let x = [-2.5f32, -1., -0.5, -0., 0., 0.5, 1.5, 3., INF, NAN];
    let out = one(device, ws, &x, |s| Ok(RowProgram::new(s)?.unary(GeluTanh)))?;
    floats(
        GeluTanh,
        &out,
        x.into_iter().map(|v| {
            let x = f64::from(v);
            let z = (2. / std::f64::consts::PI).sqrt() * (x + 0.044715 * x.powi(3));
            (0.5 * x * (1. + z.tanh())) as f32
        }),
        1e-5,
    );
    let x = [-52.5f32, -2., -0., 0., 1.5, 3., INF, NAN];
    let out = one(device, ws, &x, |s| Ok(RowProgram::new(s)?.unary(GeluQuick)))?;
    floats(
        GeluQuick,
        &out,
        x.into_iter().map(|v| {
            let x = f64::from(v);
            (x / (1. + (-1.702 * x).exp())) as f32
        }),
        6e-6,
    );
    Ok(())
}

fn binary_math(device: Device, ws: &mut Workspace) -> TestResult {
    use Binary::*;
    type Oracle = fn(f64, f64) -> f64;
    let x = [-7.5, 7.25, -2., -4., 0.25, 3., NAN, 4.];
    let y = [2., -2., 3., 0.5, 2., 0., 3., NAN];
    let ops: &[(Binary, Oracle, f64)] = &[
        (Add, |a, b| a + b, 0.),
        (Sub, |a, b| a - b, 0.),
        (Mul, |a, b| a * b, 0.),
        (Div, |a, b| a / b, 2e-6),
        (FloorDiv, |a, b| (a / b).floor(), 0.),
        (Pow, f64::powf, 5e-6),
        (Atan2, f64::atan2, 5e-6),
        (LogAddExp, |a, b| (a.exp() + b.exp()).ln(), 5e-6),
    ];
    for &(op, oracle, rtol) in ops {
        let out = pair(device, ws, &x, &y, |s, b| RowProgram::new(s)?.binary(op, b))?;
        floats(
            op,
            &out,
            x.into_iter()
                .zip(y)
                .map(|(a, b)| oracle(f64::from(a), f64::from(b)) as f32),
            rtol,
        );
    }
    // Nonzero remainders follow the divisor, exact zeros keep the dividend's sign.
    let x = [-7.5, 7.25, -2., -4., 4., -0., 0., 3., NAN, 4., INF];
    let y = [2., -2., 3., 0.5, -0.5, 2., -2., 0., 3., NAN, 2.];
    let expected = [0.5, -0.75, 1., -0., 0., -0., 0., NAN, NAN, NAN, NAN];
    let out = pair(device, ws, &x, &y, |s, b| {
        RowProgram::new(s)?.binary(Remainder, b)
    })?;
    floats(Remainder, &out, expected.into_iter(), 0.);
    let x = [-0., 0., NAN, 7., -INF, 8., 2., 3.];
    let y = [0., -0., 7., NAN, INF, -INF, 3., 2.];
    for (op, expected) in [
        (Maximum, [0., -0., NAN, NAN, INF, 8., 3., 3.]),
        (Minimum, [0., -0., NAN, NAN, -INF, -INF, 2., 2.]),
    ] {
        let out = pair(device, ws, &x, &y, |s, b| RowProgram::new(s)?.binary(op, b))?;
        floats(op, &out, expected.into_iter(), 0.);
    }
    let x = [1000., -1000., 0., -40., -INF, INF, 2., -INF, NAN];
    let y = [1000., -1000., -40., 0., -INF, INF, -INF, INF, 1.];
    let expected = [
        1000.6932,
        -999.3068,
        4.248354e-18,
        4.248354e-18,
        -INF,
        INF,
        2.,
        INF,
        NAN,
    ];
    let out = pair(device, ws, &x, &y, |s, b| {
        RowProgram::new(s)?.binary(LogAddExp, b)
    })?;
    floats(LogAddExp, &out, expected.into_iter(), 5e-6);
    let x = [-0., 0., -0., 0.];
    let y = [-0., -0., 0., 0.];
    let out = pair(device, ws, &x, &y, |s, b| {
        RowProgram::new(s)?.binary(Atan2, b)
    })?;
    floats(
        Atan2,
        &out,
        [-std::f32::consts::PI, std::f32::consts::PI, -0., 0.].into_iter(),
        5e-6,
    );
    Ok(())
}

fn masks(device: Device, ws: &mut Workspace) -> TestResult {
    use Classify::*;
    use Comparison::*;
    let x = [-0., 0., 2., -1., NAN, 2., INF, -INF, f32::from_bits(1)];
    let y = [0., -0., 1., 1., 2., NAN, INF, INF, 0.];
    for (op, expected) in [
        (Equal, [1, 1, 0, 0, 0, 0, 1, 0, 0]),
        (NotEqual, [0, 0, 1, 1, 1, 1, 0, 1, 1]),
        (Less, [0, 0, 0, 1, 0, 0, 0, 1, 0]),
        (LessEqual, [1, 1, 0, 1, 0, 0, 1, 1, 0]),
        (Greater, [0, 0, 1, 0, 0, 0, 0, 0, 1]),
        (GreaterEqual, [1, 1, 1, 0, 0, 0, 1, 0, 1]),
    ] {
        let out = pair(device, ws, &x, &y, |s, b| {
            RowProgram::new(s)?.compare(op, b)
        })?;
        assert_eq!(out, expected, "{op:?}");
    }
    for (op, expected) in [
        (IsNan, [0, 0, 0, 0, 1, 0, 0, 0, 0]),
        (IsInf, [0, 0, 0, 0, 0, 0, 1, 1, 0]),
        (IsFinite, [1, 1, 1, 1, 0, 1, 0, 0, 1]),
        (IsNegInf, [0, 0, 0, 0, 0, 0, 0, 1, 0]),
        (IsPosInf, [0, 0, 0, 0, 0, 0, 1, 0, 0]),
    ] {
        let out = one(device, ws, &x, |s| Ok(RowProgram::new(s)?.classify(op)))?;
        assert_eq!(out, expected, "{op:?}");
    }
    let x = [
        6.75, 8., 0.25, -0.2501, -6.75, 0., INF, -INF, INF, 3., -INF, NAN, NAN, 1.,
    ];
    let y = [
        8., 6.75, 0., 0., -8., -0., INF, -INF, -INF, INF, 2., NAN, 1., NAN,
    ];
    for equal_nan in [false, true] {
        let out = pair(device, ws, &x, &y, |s, b| {
            RowProgram::new(s)?.is_close(b, 0.125, 0.25, equal_nan)
        })?;
        assert_eq!(
            out,
            [1, 0, 1, 0, 1, 1, 1, 1, 0, 0, 0, u8::from(equal_nan), 0, 0]
        );
    }
    let tiny = f32::from_bits(1);
    let x = [tiny, -tiny, 0., f32::MIN_POSITIVE];
    let y = [
        0.,
        tiny,
        -0.,
        f32::from_bits(f32::MIN_POSITIVE.to_bits() - 1),
    ];
    for (atol, expected) in [(0., [0, 0, 1, 0]), (tiny, [1, 0, 1, 1])] {
        let out = pair(device, ws, &x, &y, |s, b| {
            RowProgram::new(s)?.is_close(b, 0., atol, false)
        })?;
        assert_eq!(out, expected);
    }
    let x = [f32::from_bits(2), f32::from_bits(3)];
    let y = [tiny, tiny];
    for (rtol, expected) in [(0.5, [0, 0]), (0.75, [1, 0])] {
        let out = pair(device, ws, &x, &y, |s, b| {
            RowProgram::new(s)?.is_close(b, rtol, 0., false)
        })?;
        assert_eq!(out, expected);
    }
    let out = pair(device, ws, &[1., 1.], &[tiny, 0.], |s, b| {
        RowProgram::new(s)?.is_close(b, f32::MAX, f32::from_bits(1f32.to_bits() - 1), false)
    })?;
    assert_eq!(out, [1, 0]);
    // A second rounding of the subnormal tolerance would raise it by one ULP.
    let (a, b, rtol) = (0x0072_20d4, 0x00c2_d05e, 0x3ed4_0dd3);
    for (atol, expected) in [(0., 0), (tiny, 1)] {
        let out = pair(
            device,
            ws,
            &[f32::from_bits(a)],
            &[f32::from_bits(b)],
            |s, b| RowProgram::new(s)?.is_close(b, f32::from_bits(rtol), atol, false),
        )?;
        assert_eq!(out, [expected]);
    }
    let x = [0u8, 3, 128, 0, 255, 1];
    let y = [0u8, 2, 0, 7, 0, 2];
    for (op, expected) in [
        (Logical::And, [0, 1, 0, 0, 0, 1]),
        (Logical::Or, [0, 1, 1, 1, 1, 1]),
        (Logical::Xor, [0, 0, 1, 1, 1, 0]),
    ] {
        let out = pair(device, ws, &x, &y, |s, b| {
            RowProgram::<u8>::typed(s)?.logical(op, b)
        })?;
        assert_eq!(out, expected, "{op:?}");
    }
    let out = one(device, ws, &x, |s| {
        Ok(RowProgram::<u8>::typed(s)?.logical_not())
    })?;
    assert_eq!(out, [1, 0, 0, 1, 0, 0]);
    Ok(())
}

fn bits(device: Device, ws: &mut Workspace) -> TestResult {
    use Bitwise::*;
    let x = [
        0xffff_ffffu32,
        0x8000_0001,
        0x0123_4567,
        0xcafe_f00d,
        1,
        0xdead_beef,
        0,
    ];
    let y = [31, 1, 0, 32, 33, u32::MAX, 0xaaaa_aaaa];
    for op in [And, Or, Xor, LeftShift, RightShift] {
        let out = pair(device, ws, &x, &y, |s, b| {
            RowProgram::<u32>::typed(s)?.bitwise(op, b)
        })?;
        let expected = std::array::from_fn::<_, 7, _>(|i| match op {
            And => x[i] & y[i],
            Or => x[i] | y[i],
            Xor => x[i] ^ y[i],
            LeftShift => x[i].checked_shl(y[i]).unwrap_or(0),
            RightShift => x[i].checked_shr(y[i]).unwrap_or(0),
            _ => unreachable!(),
        });
        assert_eq!(out, expected, "{op:?}");
    }
    let out = one(device, ws, &x, |s| {
        Ok(RowProgram::<u32>::typed(s)?.bitwise_not())
    })?;
    assert_eq!(out, x.map(|a| !a));
    Ok(())
}

fn clip(device: Device, ws: &mut Workspace) -> TestResult {
    let primary = RowInput::matrix(1..=3, 5)?;
    let low = RowInput::matrix(1..=3, 1)?;
    let high = RowInput::matrix(1..=1, 5)?;
    let plan = RowProgram::new(&primary)?
        .clip(&low, &high)?
        .prepare(ws, 0)?;
    let x = filled(
        device,
        &[
            -3., NAN, INF, -0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11.,
        ],
    )?;
    let lo = filled(device, &[-0., 4., NAN])?;
    let hi = filled(device, &[3., INF, 8., 0., NAN])?;
    let mut out = device.reserve_io(15)?;
    plan.run_bound_into(
        ws,
        [high.bind_arg(&hi), primary.bind_arg(&x), low.bind_arg(&lo)],
        &mut out,
    )?;
    let expected = [
        -0., NAN, 8., 0., NAN, 3., 4., 4., 0., NAN, NAN, NAN, NAN, NAN, NAN,
    ];
    floats("clip", out.read()?, expected.into_iter(), 0.);
    Ok(())
}

fn select<T: Element>(
    device: Device,
    ws: &mut Workspace,
    yes: [T; 3],
    no: [T; 5],
    bits: impl Fn(T) -> u32,
) -> TestResult {
    let mask = RowInput::matrix(1..=3, 5)?;
    let yes_slot = RowInput::matrix(1..=3, 1)?;
    let no_slot = RowInput::matrix(1..=1, 5)?;
    let plan = RowProgram::<u8>::typed(&mask)?
        .select::<T>(&yes_slot, &no_slot)?
        .prepare(ws, 0)?;
    let pattern = [0u8, 1, 0, 255, 0, 2, 0, 3, 0, 4, 0, 0, 1, 1, 1];
    let m = filled(device, &pattern)?;
    let a = filled(device, &yes)?;
    let b = filled(device, &no)?;
    let mut out = device.reserve_io(pattern.len())?;
    plan.run_bound_into(
        ws,
        [
            no_slot.bind_arg(&b),
            yes_slot.bind_arg(&a),
            mask.bind_arg(&m),
        ],
        &mut out,
    )?;
    let got = out.read()?;
    assert_eq!(got.len(), pattern.len());
    for (i, &value) in got.iter().enumerate() {
        assert_eq!(
            bits(value),
            bits(if pattern[i] == 0 {
                no[i % 5]
            } else {
                yes[i / 5]
            }),
            "select<{}>[{i}]",
            std::any::type_name::<T>()
        );
    }
    Ok(())
}

fn swiglu(device: Device, ws: &mut Workspace) -> TestResult {
    const WIDTH: usize = 257;
    let gate = RowInput::matrix(1..=5, WIDTH)?;
    let up = RowInput::matrix(1..=1, WIDTH)?;
    let plan = RowProgram::new(&gate)?
        .unary(Unary::Silu)
        .binary(Binary::Mul, &up)?
        .prepare(ws, 5 * WIDTH * 4)?;
    let mut a = device.reserve_io(5 * WIDTH)?;
    let weights = std::array::from_fn::<_, WIDTH, _>(|i| (i % 11) as f32 * 0.5 - 2.75);
    let b = filled(device, &weights)?;
    let mut out = device.reserve_io(5 * WIDTH)?;
    for rows in [3, 1, 5, 2] {
        let gate_value = |i| match (i + rows) % 41 {
            0 => -95.,
            1 => -0.,
            2 => 95.,
            k => (k as f32 - 17.) * 0.25,
        };
        a.fill(rows * WIDTH, gate_value)?;
        plan.run_bound_into(ws, [up.bind_arg(&b), gate.bind_arg(&a)], &mut out)?;
        let expected = (0..rows * WIDTH).map(|i| {
            let x = f64::from(gate_value(i));
            (x * f64::from(weights[i % WIDTH]) / (1. + (-x).exp())) as f32
        });
        floats(("SwiGLU", rows), out.read()?, expected, 5e-6);
    }
    Ok(())
}

fn pointwise(device: Device) -> TestResult {
    let mut ws = device.workspace()?;
    unary_math(device, &mut ws)?;
    activations(device, &mut ws)?;
    binary_math(device, &mut ws)?;
    masks(device, &mut ws)?;
    bits(device, &mut ws)?;
    clip(device, &mut ws)?;
    select(
        device,
        &mut ws,
        [-0., f32::from_bits(0x7fa1_2345), 0.],
        [
            f32::from_bits(0xffc0_abcd),
            f32::from_bits(1),
            -INF,
            -0.,
            1.25,
        ],
        f32::to_bits,
    )?;
    select(
        device,
        &mut ws,
        [0xdead_beef, 0xffff_fffe, 7],
        [9, 8, 0x8000_0001, 4, 11],
        |x: u32| x,
    )?;
    select(
        device,
        &mut ws,
        [i32::MIN, -16777217, 0],
        [-2, 5, i32::MAX, -4, 1],
        |x| x as u32,
    )?;
    select(
        device,
        &mut ws,
        [u16::MAX, 0, 32769],
        [3, 256, 41, 77, 65534],
        u32::from,
    )?;
    select(
        device,
        &mut ws,
        [u8::MAX, 0, 128],
        [3, 17, 2, 99, 254],
        u32::from,
    )?;
    swiglu(device, &mut ws)
}

fn activations(device: Device, ws: &mut Workspace) -> TestResult {
    use Unary::*;
    let x = [-INF, -21., -4., -3., -0.5, -0., 0., 0.25, 3., 21., INF, NAN];
    type Oracle = fn(f64) -> f64;
    let ops: &[(Unary, Oracle)] = &[
        (Step, |a| u8::from(a > 0.) as f64),
        (Elu, |a| if a > 0. { a } else { a.exp_m1() }),
        (HardSigmoid, |a| ((a + 3.) / 6.).clamp(0., 1.)),
        (HardSwish, |a| a * ((a + 3.) / 6.).clamp(0., 1.)),
        (Softplus, |a| a.exp().ln_1p()),
        (Relu, |a| if a < 0. { 0. } else { a }),
    ];
    for &(op, f) in ops {
        let y = one(device, ws, &x, |s| Ok(RowProgram::new(s)?.unary(op)))?;
        floats(op, &y, x.into_iter().map(|a| f(a.into()) as f32), 5e-6);
    }
    let y = one(device, ws, &x, |s| {
        Ok(RowProgram::new(s)?.leaky_relu(-0.125))
    })?;
    floats(
        "leaky_relu",
        &y,
        x.into_iter().map(|a| if a < 0. { -0.125 * a } else { a }),
        0.,
    );
    let v = [-2., -0.125, -0., 0., 0.5, 5., NAN];
    let y = one(device, ws, &v, |s| {
        Ok(RowProgram::new(s)?.xielu(-1., 2., 0.375, -0.25))
    })?;
    floats(
        "xielu",
        &y,
        v.into_iter().map(|a| {
            let a = f64::from(a);
            (if a > 0. {
                2f64.exp().ln_1p() * a * a + 0.375 * a
            } else {
                ((a.min(-0.25).exp() - 1.) - a) * (0.375 + (-1f64).exp().ln_1p()) + 0.375 * a
            }) as f32
        }),
        5e-6,
    );
    let gate = [-14., 14., -1., 3., -0., NAN, 2.];
    let up = [-8., 8., -2., 1., 5., 2., NAN];
    for (slope, offset) in [(1., 0.), (1.702, 1.)] {
        let y = pair(device, ws, &gate, &up, |a, b| {
            RowProgram::new(a)?.clamped_swiglu(b, 7., slope, offset)
        })?;
        floats(
            "clamped_swiglu",
            &y,
            gate.into_iter().zip(up).map(|(g, u)| {
                if g.is_nan() {
                    return NAN;
                }
                let g = f64::from(g.min(7.));
                (g / (1. + (-f64::from(slope) * g).exp()) * f64::from(u.clamp(-7., 7.) + offset))
                    as f32
            }),
            5e-6,
        );
    }
    Ok(())
}

#[test]
fn scalar_pointwise() -> TestResult {
    pointwise(Device::Scalar)
}

#[cfg(tensil_metal)]
#[test]
fn metal_pointwise() -> TestResult {
    pointwise(Device::Metal)
}

#[cfg(tensil_cuda)]
#[test]
#[ignore = "requires a physical CUDA device"]
fn cuda_pointwise() -> TestResult {
    pointwise(Device::Cuda)
}
