#![cfg(all(feature = "metal", target_os = "macos"))]

use tensil::{Device, Dim, Input, Outputs, Tensor};

// TENSIL_DECODE_RMS is read when a plan is prepared, so one process prepares a plan with it unset
// and one with it set to staged, and the one-row 1536-wide RMSNorm of each must agree bit for bit.
// Both are checked with an ordinary eps and one below the smallest normal float, which takes the
// small-eps floor. TENSIL_PREFILL_RMS=ordered gives multi-row RMSNorm rms_ordered, which must agree
// bit for bit with the generic kernel the m1 and generic routes take without it, at 32 rows and at 512
// rows times a gain. Only the M5 Max route fuses that gain into rms_ordered_gain in FP32, so the switch
// leaves the multiply separate. This binary holds only this test because it sets switches. A route
// that forces Apple7 families keeps the kernels available on GPUs that report none.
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
    let x = Input::new((Dim::dynamic(1..=512)?, 1536))?;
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

    let route = std::env::var("TENSIL_METAL_ROUTE").unwrap();
    let by_default = route
        .split('+')
        .any(|p| ["m5max", "m1max", "capability"].contains(&p));
    let gain: Vec<f32> = (0..1536).map(|i| 0.5 + (i % 5) as f32 / 4.).collect();
    for (n, gained, eps) in [
        (32, false, 1e-6),
        (32, false, 1e-40),
        (512, true, 1e-6),
        (512, true, 1e-40),
    ] {
        let mut bits = Vec::new();
        for ordered in [false, true] {
            if ordered {
                std::env::set_var("TENSIL_PREFILL_RMS", "ordered");
            } else {
                std::env::remove_var("TENSIL_PREFILL_RMS");
            }
            let mut ws = device.workspace()?;
            let mut outputs = Outputs::new();
            let normed = Tensor::input(&x).rms_norm(1, eps)?;
            let y = outputs.request(&if gained {
                (&normed * &Tensor::constant_owned([1536], gain.clone())?)?
            } else {
                normed
            });
            let plan = outputs.prepare(&mut ws)?;
            // Row r is of kind rows[r % 8].
            input.fill([n, 1536], |i| {
                let (r, i) = (i / 1536, i % 1536);
                match rows[r % 8] {
                    "tiny" => sample(i) * 1e-30,
                    "subnormal" => sample(i) * 1e-40,
                    "large" => sample(i) * 1e30,
                    "zero" => 0.,
                    "+inf" if i == 700 => f32::INFINITY,
                    "-inf" if i == 3 => f32::NEG_INFINITY,
                    "nan" if i == 1535 => f32::NAN,
                    _ => sample(i + r),
                }
            })?;
            let mut out = y.reserve(device)?;
            device.bf16_route(true);
            plan.run(&mut ws, [x.bind(&input)], [y.bind(&mut out)])?;
            let route = device.bf16_route(true).unwrap();
            let runs = usize::from(ordered || by_default);
            assert_eq!(
                counter(&route, "rms_ordered_dispatches"),
                runs,
                "{n} rows, eps {eps}, ordered {ordered}: {route}"
            );
            bits.push(out.read()?.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        }
        for (r, (a, b)) in bits[0].chunks(1536).zip(bits[1].chunks(1536)).enumerate() {
            assert_eq!(a, b, "{n} rows, eps {eps}, row {r} ({})", rows[r % 8]);
        }
    }
    Ok(())
}

fn counter(route: &str, name: &str) -> usize {
    let at = route.find(&format!("\"{name}\":")).expect(name) + name.len() + 3;
    let digits = route[at..].find(|c: char| !c.is_ascii_digit()).unwrap();
    route[at..at + digits].parse().unwrap()
}
