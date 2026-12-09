#![cfg(all(feature = "metal", target_os = "macos"))]

use tensil::{Device, Dim, Input, Outputs, Tensor};

// TENSIL_DECODE_RMS is read when a plan is prepared, so one process prepares a plan with it unset
// and one with it set to staged, and the one-row 1536-wide RMSNorm of each must agree bit for bit.
// Both are checked with an ordinary eps and one below the smallest normal float, which takes the
// small-eps floor. This binary holds only this test because it sets switches. A route that forces Apple7 families
// keeps the kernels available on GPUs that report none.
#[test]
fn staged_rms_matches_single() -> Result<(), tensil::Error> {
    let route = std::env::var("TENSIL_METAL_ROUTE").unwrap_or_default();
    if !route
        .split('+')
        .any(|p| ["m5max", "m1max", "m1", "generic"].contains(&p))
    {
        std::env::set_var("TENSIL_METAL_ROUTE", "m1");
    }
    let device = Device::Metal;
    let x = Input::new((Dim::dynamic(1..=8)?, 1536))?;
    let mut plans = Vec::new();
    for (eps, staged) in [(1e-6, false), (1e-6, true), (1e-40, false), (1e-40, true)] {
        if staged {
            std::env::set_var("TENSIL_DECODE_RMS", "staged");
        } else {
            std::env::remove_var("TENSIL_DECODE_RMS");
        }
        let mut ws = device.workspace()?;
        let mut outputs = Outputs::new();
        let y = outputs.request(&Tensor::input(&x).rms_norm(1, eps)?);
        plans.push((outputs.prepare(&mut ws)?, ws, y, eps));
    }

    let sample = |i: usize| ((i * 2654435761 % 4093) as f32 - 2046.) / 512.;
    let mut input = x.reserve(device)?;
    let rows = [
        "ordinary",
        "tiny",
        "subnormal",
        "large",
        "zero",
        "+inf",
        "-inf",
        "nan",
    ];
    for name in rows {
        input.fill([1, 1536], |i| match name {
            "tiny" => sample(i) * 1e-30,
            "subnormal" => sample(i) * 1e-40,
            "large" => sample(i) * 1e30,
            "zero" => 0.,
            "+inf" if i == 700 => f32::INFINITY,
            "-inf" if i == 3 => f32::NEG_INFINITY,
            "nan" if i == 1535 => f32::NAN,
            _ => sample(i),
        })?;
        let mut bits = Vec::new();
        let kernels = ["rms_single", "rms_single_staged"].iter().cycle();
        for ((plan, ws, y, _), kernel) in plans.iter_mut().zip(kernels) {
            let mut out = y.reserve(device)?;
            device.bf16_route(true);
            plan.run(ws, [x.bind(&input)], [y.bind(&mut out)])?;
            let route = device.bf16_route(true).unwrap();
            assert!(
                route.contains(&format!("\"decode_rms_fn\":\"{kernel}\"")),
                "{name}: expected {kernel} in {route}"
            );
            bits.push(out.read()?.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        }
        for (pair, (_, _, _, eps)) in bits.chunks(2).zip(plans.iter().step_by(2)) {
            assert_eq!(pair[0], pair[1], "{name} row, eps {eps}");
        }
    }
    Ok(())
}
