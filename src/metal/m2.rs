use super::{tensil_metal_m2, tensil_metal_test_m2_fail, M2_DEFAULTS};
use crate::{Device, Dim, Input, Linear, Outputs, Result, RowInput, RowProgram, Tensor};

unsafe extern "C" {
    safe fn tensil_metal_test_down(expected: u32, generated: u32) -> bool;
    safe fn tensil_metal_test_argsort(stock: bool) -> bool;
}

#[test]
#[ignore = "requires a base M2 without route overrides"]
fn physical_defaults() -> Result<()> {
    assert!(unsafe { tensil_metal_m2() });
    check_defaults(None)
}

#[test]
#[ignore = "requires TENSIL_METAL_ROUTE=m1 for the stock singleDown kernels"]
fn dispatch_matches_stock() -> Result<()> {
    check_defaults(Some(true))
}

fn check_defaults(subject: Option<bool>) -> Result<()> {
    let device = Device::Metal;
    let modes = |eligible| {
        [(Some(false), false), (subject, false), (subject, true)]
            .into_iter()
            .filter(move |&(_, fail)| !fail || eligible)
    };
    let sample = |i: usize| ((i * 2654435761 % 4093) as f32 - 2046.) / 1536.;
    for (inputs, width, eligible) in [
        (8960, 1536, true),
        (4096, 1024, true),
        (4128, 1024, false),
        (8960, 1472, false),
    ] {
        let x = Input::new((Dim::dynamic(1..=2)?, inputs))?;
        let layer = Linear::dense_bf16(
            [width, inputs],
            (0..width * inputs)
                .map(|i| ((sample(i) / 16.).to_bits() >> 16) as u16)
                .collect(),
        )?;
        let mut stock = Vec::new();
        for (enabled, fail) in modes(eligible) {
            let mut ws = device.workspace()?;
            let mut outputs = Outputs::new();
            let y = outputs.request(&Tensor::input(&x).project(&layer)?);
            M2_DEFAULTS.set(enabled);
            tensil_metal_test_m2_fail(fail);
            let plan = outputs.prepare(&mut ws)?;
            assert!(!tensil_metal_test_m2_fail(false));
            M2_DEFAULTS.set(None);
            let (mut xb, mut yb) = (x.reserve(device)?, y.reserve(device)?);
            for n in [1, 2] {
                xb.fill([n, inputs], |i| sample(i + 7))?;
                plan.run(&mut ws, [x.bind(&xb)], [y.bind(&mut yb)])?;
                let generated = n == 1 && eligible && enabled != Some(false) && !fail;
                assert!(
                    tensil_metal_test_down((n == 1).into(), generated.into()),
                    "{n}x{inputs}->{width}, generated={generated}"
                );
                let bits = yb.read()?.iter().map(|v| v.to_bits());
                if enabled == Some(false) {
                    stock.push(bits.collect::<Vec<_>>());
                } else {
                    assert!(
                        bits.eq(stock[n - 1].iter().copied()),
                        "{n}x{inputs}->{width}"
                    );
                }
            }
        }
    }
    let values = [
        f32::NAN,
        -0.,
        0.,
        1.,
        1.,
        -1e-40,
        1e-40,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    for width in [7, 8, 17, 32, 33, 257, 1024, 1025] {
        let x = Input::new([3, width])?;
        let mut xb = x.reserve(device)?;
        xb.fill([3, width], |i| values[(i + i / width) % values.len()])?;
        let eligible = (8..=1024).contains(&width);
        for desc in [false, true] {
            let mut stock = Vec::new();
            for (enabled, fail) in modes(eligible) {
                let mut ws = device.workspace()?;
                let mut outputs = Outputs::new();
                let y = outputs.request(&Tensor::input(&x).argsort(1, desc)?);
                M2_DEFAULTS.set(enabled);
                tensil_metal_test_m2_fail(fail);
                let plan = outputs.prepare(&mut ws)?;
                assert!(!tensil_metal_test_m2_fail(false));
                M2_DEFAULTS.set(None);
                let mut yb = y.reserve(device)?;
                plan.run(&mut ws, [x.bind(&xb)], [y.bind(&mut yb)])?;
                let generated = eligible && enabled != Some(false) && !fail;
                assert!(
                    tensil_metal_test_argsort(!generated),
                    "{width}, generated={generated}"
                );
                if enabled == Some(false) {
                    stock.extend_from_slice(yb.read()?);
                } else {
                    assert_eq!(yb.read()?, stock, "{width}, descending={desc}");
                }
            }
        }
    }
    for width in [32, 33] {
        let slot = RowInput::matrix(1..=3, width)?;
        let row = RowProgram::new(&slot)?;
        let (unique, count) = row.unique(width, -9.)?;
        let mut x = device.reserve_io(3 * width)?;
        x.fill(3 * width, |i| values[(i + i / width) % values.len()])?;
        let mut runs = Vec::new();
        for enabled in [Some(false), subject] {
            let mut ws = device.workspace()?;
            let mut floats = device.reserve_io(3 * width)?;
            let mut ids = device.reserve_io(3 * width)?;
            let mut bits = Vec::new();
            M2_DEFAULTS.set(enabled);
            for op in [&unique, &row.median()?] {
                op.prepare(&mut ws, usize::MAX)?
                    .run_into(&mut ws, &x, &mut floats)?;
                bits.extend(floats.read()?.iter().map(|v| v.to_bits()));
            }
            for op in [&count, &row.topk_indices(3)?] {
                op.prepare(&mut ws, usize::MAX)?
                    .run_into(&mut ws, &x, &mut ids)?;
                bits.extend_from_slice(ids.read()?);
            }
            M2_DEFAULTS.set(None);
            runs.push(bits);
        }
        assert_eq!(runs[0], runs[1], "width {width}");
    }
    Ok(())
}
