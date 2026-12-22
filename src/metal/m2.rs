use super::{
    set_m2, tensil_metal_gpu_cores, tensil_metal_m2, tensil_metal_m2_prefill,
    tensil_metal_test_m2_fail, DECODE_TILE, KH_INSTALL_FAIL,
};
use crate::{Device, Dim, Input, Linear, Outputs, Result, RowInput, RowProgram, Tensor};

unsafe extern "C" {
    safe fn tensil_metal_test_down(expected: u32, generated: u32) -> bool;
    safe fn tensil_metal_test_argsort(stock: bool) -> bool;
    safe fn tensil_metal_test_optional_fail(fail: bool);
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
    check_defaults(Some(true))?;
    let device = Device::Metal;
    let _guard = super::COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    for (rows, width, entry) in [
        (1, 1536, "rms_single"),
        // The prefill default replaces #265's normalize_rows here.
        (32, 1536, "rms_lanes"),
        (32, 1536, "project_tile:40"),
        (512, 1536, "pointwise"),
        (64, 4096, "reduce_rows"),
    ] {
        let x = Input::new([rows, width])?;
        let mut xb = x.reserve(device)?;
        xb.fill([rows, width], |i| (i % 7) as f32)?;
        let input = Tensor::input(&x);
        let mut outputs = Outputs::new();
        let y = outputs.request(&match entry {
            "pointwise" => input.exp(),
            "reduce_rows" => input.sum(1)?,
            "project_tile:40" => {
                input.project(&Linear::dense([width, width], vec![1.; width * width])?)?
            }
            _ => input.rms_norm(1, 1e-5)?,
        });
        let mut ws = device.workspace()?;
        set_m2(Some(true));
        let plan = outputs.prepare(&mut ws);
        set_m2(None);
        let mut yb = y.reserve(device)?;
        device.bf16_route(true);
        plan?.run(&mut ws, [x.bind(&xb)], [y.bind(&mut yb)])?;
        check_binding(entry, true);
    }
    Ok(())
}

fn check_binding(entry: &str, generated: bool) {
    let route = Device::Metal.bf16_route(true).unwrap();
    let pair = if generated { "[0,1]" } else { "[1,0]" };
    assert!(
        route.contains(&format!("\"kernel:{entry}\":{pair}")),
        "{entry}: {route}"
    );
    assert!(route.contains("\"missing_implementation\":0"));
    let reset = Device::Metal.bf16_route(false).unwrap();
    assert!(reset.contains("\"implementations\":{}"));
}

fn check_defaults(subject: Option<bool>) -> Result<()> {
    let _guard = super::COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::Metal;
    let fallbacks = || {
        let route = device.bf16_route(true).unwrap();
        let (_, counts) = route.split_once("\"implementation_fallbacks\":{").unwrap();
        counts.split_once('}').unwrap().0.to_owned()
    };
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
            let before = fallbacks();
            set_m2(enabled);
            tensil_metal_test_m2_fail(fail);
            let plan = outputs.prepare(&mut ws)?;
            assert!(!tensil_metal_test_m2_fail(false));
            set_m2(None);
            let after = fallbacks();
            assert_eq!(before != after, fail);
            assert_eq!(fallbacks(), after);
            if fail {
                assert!(after.contains("\"project_dense_vec\":"));
            }
            let (mut xb, mut yb) = (x.reserve(device)?, y.reserve(device)?);
            for n in [1, 2] {
                xb.fill([n, inputs], |i| sample(i + 7))?;
                plan.run(&mut ws, [x.bind(&xb)], [y.bind(&mut yb)])?;
                let generated = n == 1 && eligible && enabled != Some(false) && !fail;
                if n == 1 {
                    check_binding("project_dense_vec", generated);
                }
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
                set_m2(enabled);
                tensil_metal_test_m2_fail(fail);
                let plan = outputs.prepare(&mut ws)?;
                assert!(!tensil_metal_test_m2_fail(false));
                set_m2(None);
                let mut yb = y.reserve(device)?;
                device.bf16_route(true);
                plan.run(&mut ws, [x.bind(&xb)], [y.bind(&mut yb)])?;
                let generated = eligible && enabled != Some(false) && !fail;
                check_binding("argsort_rows", generated);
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
            set_m2(enabled);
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
            set_m2(None);
            runs.push(bits);
        }
        assert_eq!(runs[0], runs[1], "width {width}");
    }
    Ok(())
}

fn count(route: &str, name: &str) -> usize {
    let key = format!("\"{name}\":");
    let at = route.find(&key).expect(name) + key.len();
    let digits = route[at..].find(|c: char| !c.is_ascii_digit()).unwrap();
    route[at..at + digits].parse().unwrap()
}

// A kernel's count in the record's prefill_mlp_dispatches.
pub(super) fn mlp(route: &str, name: &str) -> usize {
    count(
        &route[route.find("\"prefill_mlp_dispatches\"").expect(route)..],
        name,
    )
}

fn sample(i: usize) -> f32 {
    ((i * 2654435761 % 4093) as f32 - 2046.) / 1536.
}

// 512 rows of 1536-wide RMSNorm, gained or not, as one plan; its rms_ordered dispatches.
fn rms_runs(gained: bool) -> Result<usize> {
    let device = Device::Metal;
    let x = Input::new((Dim::dynamic(1..=512)?, 1536))?;
    let mut ws = device.workspace()?;
    let mut outputs = Outputs::new();
    let normed = Tensor::input(&x).rms_norm(1, 1e-6)?;
    let gain = Tensor::constant_owned(
        [1536],
        (0..1536).map(|i| 0.5 + (i % 5) as f32 / 4.).collect(),
    )?;
    let y = outputs.request(&if gained { (&normed * &gain)? } else { normed });
    let plan = outputs.prepare(&mut ws)?;
    let (mut xb, mut yb) = (x.reserve(device)?, y.reserve(device)?);
    xb.fill([512, 1536], |i| sample(i + 3))?;
    device.bf16_route(true);
    plan.run(&mut ws, [x.bind(&xb)], [y.bind(&mut yb)])?;
    Ok(count(
        &device.bf16_route(true).unwrap(),
        "rms_ordered_dispatches",
    ))
}

fn attention_route(n: usize, cached: usize) -> Result<String> {
    Ok(attention_output(n, cached)?.0)
}

fn attention_output(n: usize, cached: usize) -> Result<(String, Vec<u32>)> {
    let device = Device::Metal;
    let rows = Dim::dynamic(1..=32)?;
    let keys = Dim::dynamic(1..=513.max(cached + n))?;
    let (q, k, v) = (
        Input::new((rows, 1536))?,
        Input::new((rows, 256))?,
        Input::new((rows, 256))?,
    );
    let mut ws = device.workspace()?;
    let mut outputs = Outputs::new();
    let (kc, ko) = Tensor::input(&k).append_rows(keys, &mut outputs)?;
    let (vc, vo) = Tensor::input(&v).append_rows(keys, &mut outputs)?;
    let qt = (&Tensor::input(&q) * 1.)
        .reshape((rows, 2, 6, 128))?
        .permute([1, 2, 0, 3])?;
    let kt = kc.reshape((keys, 2, 1, 128))?.permute([1, 2, 3, 0])?;
    let vt = vc.reshape((keys, 2, 1, 128))?.permute([1, 2, 0, 3])?;
    let p = (&qt.matmul(&kt)? * 0.125).mask_causal()?.softmax(3)?;
    let y = outputs.request(
        &p.matmul(&vt)?
            .permute([2, 0, 1, 3])?
            .reshape((rows, 1536))?,
    );
    let plan = outputs.prepare(&mut ws)?;
    let (mut qb, mut kb, mut vb) = (q.reserve(device)?, k.reserve(device)?, v.reserve(device)?);
    let (mut kcb, mut vcb, mut out) =
        (ko.reserve(device)?, vo.reserve(device)?, y.reserve(device)?);
    qb.fill([n, 1536], |i| sample(i + 21))?;
    kb.fill([n, 256], |i| sample(i + 17))?;
    vb.fill([n, 256], |i| sample(i + 93))?;
    if cached > 0 {
        kcb.fill([cached, 256], |i| sample(i + 3))?;
        vcb.fill([cached, 256], |i| sample(i + 5))?;
    }
    device.bf16_route(true);
    plan.run(
        &mut ws,
        [q.bind(&qb), k.bind(&kb), v.bind(&vb)],
        [ko.bind(&mut kcb), vo.bind(&mut vcb), y.bind(&mut out)],
    )?;
    Ok((
        device.bf16_route(true).unwrap(),
        out.read()?.iter().map(|x| x.to_bits()).collect(),
    ))
}

#[test]
fn generic_point_layouts() -> Result<()> {
    let _guard = super::COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::Metal;
    let mut ws = device.workspace()?;
    let value = |i: usize| match i % 23 {
        0 => -0.,
        1 => 0.,
        2 => f32::from_bits(1),
        3 => -f32::from_bits(1),
        4 => f32::from_bits(0x7fc01234),
        5 => f32::INFINITY,
        6 => f32::NEG_INFINITY,
        7 => -81.,
        8 => -99.,
        _ => sample(i),
    };
    macro_rules! check {
        ($expr:expr, $args:expr, $eligible:expr) => {{
            let mut reference = None;
            for (enabled, fail) in [(false, false), (true, true), (true, false)] {
                let mut outputs = Outputs::new();
                let out = outputs.request(&$expr);
                set_m2(Some(enabled));
                let plan = if fail && $eligible {
                    super::fail_source(c"pointwise", || outputs.prepare(&mut ws))
                } else {
                    outputs.prepare(&mut ws)
                };
                set_m2(None);
                let mut dst = out.reserve(device)?;
                super::bf16_route(true);
                plan?.run(&mut ws, $args, [out.bind(&mut dst)])?;
                let generated = enabled && !fail && $eligible;
                assert_eq!(
                    map(&route(), "implementations"),
                    if generated {
                        r#"{"kernel:pointwise":[0,1]}"#
                    } else {
                        r#"{"kernel:pointwise":[1,0]}"#
                    },
                    stringify!($expr)
                );
                let bits: Vec<_> = dst.read()?.iter().map(|x| x.to_bits()).collect();
                if let Some(want) = &reference {
                    assert!(want == &bits, "{} bits", stringify!($expr));
                } else {
                    reference = Some(bits);
                }
            }
        }};
    }
    for n in [32, 31] {
        let x = Input::new((n, 8960))?;
        let mut a = x.reserve(device)?;
        a.fill([n, 8960], value)?;
        check!(Tensor::input(&x).silu(), [x.bind(&a)], n == 32);
    }
    for n in [33, 34] {
        let x = Input::new((12, 1, n))?;
        let y = Input::new((12, 1, 1))?;
        let (mut a, mut b) = (x.reserve(device)?, y.reserve(device)?);
        a.fill([12, 1, n], value)?;
        b.fill([12, 1, 1], |i| (i + 1) as f32)?;
        let (t, u) = (Tensor::input(&x), Tensor::input(&y));
        check!(&t * (1. / 128f32.sqrt()), [x.bind(&a)], n == 33);
        check!(t.mask_causal()?, [x.bind(&a)], n == 33);
        check!(t.exp(), [x.bind(&a)], n == 33);
        check!((&t - &u)?, [x.bind(&a), y.bind(&b)], n == 33);
        check!((&t / &u)?, [x.bind(&a), y.bind(&b)], n == 33);
    }
    Ok(())
}

#[test]
fn gate_direct_bits() -> Result<()> {
    let _guard = super::COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::Metal;
    let weights = |values: &[f32]| {
        let mut w = vec![0; 8960 * 1536];
        for (i, first) in w.iter_mut().step_by(1536).enumerate() {
            *first = (values[i % values.len()].to_bits() >> 16) as u16;
        }
        Linear::dense_bf16([8960, 1536], w)
    };
    let gate = weights(&[
        -104., -99., -85., -80.5, -80., -5., -0.5, 0., 0.125, 3., 40.,
    ])?;
    let up = weights(&[1., -0.5, 4., 0.25])?;
    let x = Input::new((1, 1536))?;
    let t = Tensor::input(&x);
    let product = (&t.project(&gate)?.silu() * &t.project(&up)?)?;
    let mut a = x.reserve(device)?;
    a.fill([1, 1536], |i| if i == 0 { 1. } else { 0. })?;
    let mut runs = Vec::new();
    for fail in [true, false] {
        let mut ws = device.workspace()?;
        let mut outputs = Outputs::new();
        let y = outputs.request(&product);
        set_m2(Some(true));
        let plan = if fail {
            super::fail_source(c"gate_up_direct", || outputs.prepare(&mut ws))
        } else {
            outputs.prepare(&mut ws)
        };
        set_m2(None);
        let mut dst = y.reserve(device)?;
        super::bf16_route(true);
        plan?.run(&mut ws, [x.bind(&a)], [y.bind(&mut dst)])?;
        assert!(map(&route(), "implementations").contains(if fail {
            r#""kernel:gate_up_direct":[1,0]"#
        } else {
            r#""kernel:gate_up_direct":[0,1]"#
        }));
        runs.push(dst.read()?.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    }
    assert!(runs[0] == runs[1]);
    assert_ne!(runs[0][6], 0);
    Ok(())
}

#[test]
fn pointwise_matches_stock() -> Result<()> {
    check_pointwise(false)?;
    check_pointwise(true)
}

fn check_pointwise(m5: bool) -> Result<()> {
    let _guard = super::COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::Metal;
    let value = |i: usize| match i % 53 {
        0 => -0.,
        1 => 0.,
        2 => f32::from_bits(1),
        3 => -f32::from_bits(1),
        _ => sample(i),
    };
    let fallbacks = || {
        let record = route();
        let counts = map(&record, "implementation_fallbacks");
        if counts.contains("\"broadcast_add\":") {
            count(counts, "broadcast_add")
        } else {
            0
        }
    };
    for (mul, broadcast, width, hits) in [
        (false, true, 256, if m5 { &[][..] } else { &[1][..] }),
        (true, true, 1536, &[1, 32]),
        (false, false, 1536, &[1, 32, 512]),
        (false, true, 1536, &[1]),
        (true, false, 8960, &[32]),
        (false, false, 768, &[]),
        (true, false, 1536, &[]),
        (true, true, 256, &[]),
    ] {
        let max = if width == 1536 && !mul && !broadcast {
            513
        } else {
            33
        };
        let dim = Dim::dynamic(1..=max)?;
        let x = Input::new((dim, width))?;
        let r = Input::new((if broadcast { 1.into() } else { dim }, width))?;
        let (a, b) = (Tensor::input(&x), Tensor::input(&r));
        let mut ws = device.workspace()?;
        let (mut xb, mut rb) = (x.reserve(device)?, r.reserve(device)?);
        let mut stock = Vec::new();
        for (setting, fail) in [
            (Some(true), false),
            (None, false),
            (None, true),
            (Some(false), false),
        ] {
            if fail && (hits.is_empty() || (m5 && !mul && !broadcast && width == 1536)) {
                continue;
            }
            let mut outputs = Outputs::new();
            let y = outputs.request(&if mul { a.mul(&b)? } else { a.add(&b)? });
            let mut yb = y.reserve(device)?;
            let before = fallbacks();
            set_m2(Some(!m5));
            super::POINTWISE.set(setting);
            let previous = super::M5_RESIDUAL_ADD.replace(Some((m5 && setting != Some(true), 40)));
            let plan = if fail {
                super::fail_source(c"broadcast_add", || outputs.prepare(&mut ws))
            } else {
                outputs.prepare(&mut ws)
            };
            super::M5_RESIDUAL_ADD.set(previous);
            super::POINTWISE.set(None);
            set_m2(None);
            assert_eq!(fallbacks(), before + usize::from(fail));
            if setting == Some(false) && !hits.is_empty() {
                assert!(plan.is_err());
                continue;
            }
            let plan = plan?;
            for (i, n) in [1, 2, 31, 32, 33, 511, 512, 513]
                .into_iter()
                .filter(|&n| n <= max)
                .enumerate()
            {
                xb.fill([n, width], value)?;
                rb.fill([if broadcast { 1 } else { n }, width], |j| value(j + 53))?;
                device.bf16_route(true);
                plan.run(&mut ws, [x.bind(&xb), r.bind(&rb)], [y.bind(&mut yb)])?;
                let generated = hits.contains(&n) && setting.is_none() && !fail;
                check_binding(
                    if generated {
                        "broadcast_add"
                    } else {
                        "pointwise"
                    },
                    generated,
                );
                let bits = yb.read()?.iter().map(|v| v.to_bits());
                if setting == Some(true) {
                    stock.push(bits.collect::<Vec<_>>());
                } else {
                    assert!(
                        bits.eq(stock[i].iter().copied()),
                        "mul={mul} broadcast={broadcast} {n}x{width}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn decode_rows_match_stock() -> Result<()> {
    let _guard = super::COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let dense = || super::MatmulPlan::new(None);
    let sum = || super::ScanPlan::reduce(33, 0, false, false, true);
    set_m2(Some(false));
    super::DECODE_ROWS.set(Some(false));
    assert!(dense().is_err() && sum().is_err());
    super::DECODE_ROWS.set(None);
    set_m2(Some(true));
    assert!(super::fail_source(c"matmul_dense", dense)?.1.is_none());
    super::fail_source(c"reduce_rows", sum)?;
    super::DECODE_ROWS.set(Some(true));
    let (stock, expected) = attention_output(1, 32)?;
    super::DECODE_ROWS.set(None);
    set_m2(None);
    for name in ["matmul_dense", "reduce_rows"] {
        assert!(
            stock.contains(&format!("\"kernel:{name}\":[2,0]")),
            "{stock}"
        );
    }
    assert_eq!(expected, attention_output(1, 32)?.1);
    let run = |on, cached| {
        set_m2(Some(on));
        let result = attention_output(1, cached);
        set_m2(None);
        result
    };
    for cached in [31, 32, 33] {
        let (stock, expected) = run(false, cached)?;
        let (route, actual) = run(true, cached)?;
        for name in ["matmul_dense", "reduce_rows"] {
            let hand = format!("\"kernel:{name}\":[2,0]");
            let twin = format!("\"kernel:{name}\":[0,2]");
            assert!(stock.contains(&hand), "{stock}");
            assert!(
                route.contains(if cached == 32 { &twin } else { &hand }),
                "{route}"
            );
        }
        assert_eq!(expected, actual);
    }
    let rope = |heads, n, on| -> Result<_> {
        let device = Device::Metal;
        let mut ws = device.workspace()?;
        let x = Input::new([n, heads, 2, 64, 1])?;
        let rot = Input::new([1, 1, 64, 2, 2])?;
        let pairs = Tensor::input(&x).permute([0, 1, 3, 2, 4])?;
        let pairs = if n == 2 { pairs.tail(0, 1)? } else { pairs };
        let mut outputs = Outputs::new();
        let y = outputs.request(&Tensor::input(&rot).matmul(&pairs)?);
        set_m2(Some(on));
        let plan = outputs.prepare(&mut ws);
        set_m2(None);
        let mut xb = x.reserve(device)?;
        let mut rb = rot.reserve(device)?;
        let mut out = y.reserve(device)?;
        xb.fill([n, heads, 2, 64, 1], sample)?;
        rb.fill([1, 1, 64, 2, 2], |i| sample(i + 11))?;
        device.bf16_route(true);
        plan?.run(&mut ws, [x.bind(&xb), rot.bind(&rb)], [y.bind(&mut out)])?;
        let route = device.bf16_route(true).unwrap();
        let counts = if n == 1 && on { "[0,1]" } else { "[1,0]" };
        assert!(
            route.contains(&format!("\"kernel:matmul_dense\":{counts}")),
            "{route}"
        );
        Ok(out.read()?.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
    };
    for heads in [2, 12] {
        for n in [1, 2] {
            assert_eq!(rope(heads, n, false)?, rope(heads, n, true)?);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires TENSIL_METAL_ROUTE=m1 and a cold decode pipeline"]
fn ordered_decode_counts_fallback() -> Result<()> {
    set_m2(Some(true));
    let first = super::fail_source(c"decode_attention", || attention_route(1, 512))?;
    let second = attention_route(1, 512)?;
    set_m2(None);
    assert_eq!(count(&first, "unsplit"), 0);
    assert_eq!(count(&second, "unsplit"), 0);
    let fallbacks = map(&second, "implementation_fallbacks");
    assert_eq!(count(fallbacks, "decode_attention"), 2);
    Ok(())
}

#[test]
#[ignore = "requires TENSIL_METAL_ROUTE=m1"]
fn ordered_decode_only_at_513_keys() -> Result<()> {
    set_m2(Some(true));
    for keys in [33, 512, 513, 514] {
        let r = attention_route(1, keys - 1)?;
        assert_eq!(
            count(&r, "unsplit"),
            usize::from(keys == 513),
            "{keys}: {r}"
        );
        assert_eq!(r.contains("\"kernel:decode_attention\":[0,1]"), keys == 513);
    }
    set_m2(None);
    Ok(())
}

pub(super) fn route() -> String {
    Device::Metal.bf16_route(false).unwrap()
}

// The prefill default by dispatch in a fresh process (run it alone with --exact), with TENSIL_M2_PREFILL,
// the TENSIL_* switches it replaces and TENSIL_METAL_ROUTE unset. The 1536 -> 8960 BF16 projection runs
// mlp_k64 at 32 rows and expand16 at 512, and neither off the default; after the first
// prepare the record says the lanes and attention check chose the default; 1536-wide RMSNorm with and without
// gain runs rms_lanes at 512 rows; 32 rows of causal attention run attn_f32; and a lanes kernel that fails
// after the check fails its prepare.
#[test]
#[ignore = "requires a 10-core base M2 without route overrides or prefill switches"]
fn physical_prefill_defaults() -> Result<()> {
    assert!(unsafe { tensil_metal_m2() });
    assert_eq!(tensil_metal_gpu_cores(), 10);
    let device = Device::Metal;
    let layer = Linear::dense_bf16(
        [8960, 1536],
        (0..8960 * 1536)
            .map(|i| ((sample(i) / 16.).to_bits() >> 16) as u16)
            .collect(),
    )?;
    let x = Input::new((Dim::dynamic(1..=512)?, 1536))?;
    let mut xb = x.reserve(device)?;
    for (enabled, rows, expand16, k64) in [
        (None, 32, 0, 1),
        (None, 512, 1, 0),
        (Some(false), 32, 0, 0),
        (Some(false), 512, 0, 0),
    ] {
        set_m2(enabled);
        let mut ws = device.workspace()?;
        let mut outputs = Outputs::new();
        let y = outputs.request(&Tensor::input(&x).project(&layer)?);
        let plan = outputs.prepare(&mut ws);
        set_m2(None);
        let plan = plan?;
        let mut yb = y.reserve(device)?;
        xb.fill([rows, 1536], |i| sample(i + 7))?;
        device.bf16_route(true);
        plan.run(&mut ws, [x.bind(&xb)], [y.bind(&mut yb)])?;
        let r = route();
        let got = ["expand16", "mlp_k64"].map(|k| mlp(&r, k));
        assert_eq!(got, [expand16, k64], "{rows} rows, {enabled:?}: {r}");
    }
    for gained in [false, true] {
        assert!(rms_runs(gained)? > 0, "gain {gained}: {}", route());
    }
    assert!(
        route().contains("\"m2_prefill\":\"default\""),
        "{}",
        route()
    );
    assert_eq!(count(&attention_route(32, 0)?, "attn_f32_dispatches"), 1);
    let x = Input::new((Dim::dynamic(1..=512)?, 1536))?;
    let mut ws = device.workspace()?;
    let mut outputs = Outputs::new();
    let _y = outputs.request(&Tensor::input(&x).rms_norm(1, 1e-6)?);
    tensil_metal_test_m2_fail(true);
    let plan = outputs.prepare(&mut ws);
    assert!(!tensil_metal_test_m2_fail(false));
    assert!(
        plan.is_err(),
        "a lanes kernel failing after the check must fail its prepare"
    );
    Ok(())
}

// A failed lanes and attention check in a fresh process (run it alone with --exact): the first prepare makes
// the check fail inside its one-time decision, and the record says stock; RMSNorm with and without gain,
// causal attention, post_qkv and the MLP kernels then keep the stock route, in that prepare and in later ones
// after the failure is no longer forced.
#[test]
#[ignore = "requires a 10-core base M2 without route overrides or prefill switches"]
fn physical_prefill_check_fails() -> Result<()> {
    assert!(unsafe { tensil_metal_m2() });
    assert_eq!(tensil_metal_gpu_cores(), 10);
    std::env::set_var("TENSIL_METAL_TEST_PREFILL_FAIL", "1");
    assert_eq!(rms_runs(true)?, 0, "{}", route());
    std::env::remove_var("TENSIL_METAL_TEST_PREFILL_FAIL");
    assert!(route().contains("\"m2_prefill\":\"stock\""), "{}", route());
    assert_eq!(rms_runs(false)?, 0, "{}", route());
    assert_eq!(count(&attention_route(32, 0)?, "attn_f32_dispatches"), 0);
    assert!(!tensil_metal_m2_prefill());
    assert!(route().contains("\"m2_prefill\":\"stock\""), "{}", route());
    Ok(())
}

// The record's implementations or implementation_fallbacks map as JSON text.
fn map<'a>(route: &'a str, name: &str) -> &'a str {
    let key = format!("\"{name}\":");
    let at = route.find(&key).expect(name) + key.len();
    &route[at..at + route[at..].find('}').unwrap() + 1]
}

#[test]
fn append_decode_layouts() -> Result<()> {
    let _lock = super::COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::Metal;
    let mut ws = device.workspace()?;
    let x = Input::new((Dim::dynamic(1..=2)?, 256))?;
    let mut src = x.reserve(device)?;
    let word = |i: usize| match i % 256 {
        0 => 0x80000000,
        1 => 1,
        2 => 0x7f800000,
        3 => 0xff800123,
        _ => (i as u32).wrapping_mul(0x9e3779b1),
    };
    for (m2, fail) in [(true, true), (false, false), (true, false)] {
        let mut outputs = Outputs::new();
        let (_, y) = Tensor::input(&x).append_rows(Dim::dynamic(1..=515)?, &mut outputs)?;
        let mut dst = y.reserve(device)?;
        super::bf16_route(true);
        set_m2(Some(m2));
        super::FAIL_SOURCE.set(fail.then_some(c"append_f32"));
        let plan = outputs.prepare(&mut ws);
        set_m2(None);
        let plan = plan?;
        assert!(super::FAIL_SOURCE.replace(None).is_none());
        let counts = super::bf16_route(true);
        assert_eq!(
            count(map(&counts, "implementation_fallbacks"), "append_f32"),
            1
        );
        for (prefix, chunk) in [(32, 1), (31, 1), (32, 2), (512, 1), (511, 1)] {
            dst.fill([515, 256], |_| f32::from_bits(0xdeadbeef))?;
            dst.fill([prefix, 256], |i| f32::from_bits(word(i)))?;
            src.fill([chunk, 256], |i| f32::from_bits(word(prefix * 256 + i)))?;
            plan.run(&mut ws, [x.bind(&src)], [y.bind(&mut dst)])?;
            let generated = m2 && !fail && chunk == 1 && matches!(prefix, 32 | 512);
            assert_eq!(
                map(&super::bf16_route(true), "implementations"),
                if generated {
                    r#"{"kernel:append_f32":[0,1]}"#
                } else {
                    r#"{"kernel:append_f32":[1,0]}"#
                }
            );
            for (i, v) in dst.read_capacity()?.iter().enumerate() {
                assert_eq!(
                    v.to_bits(),
                    if i < (prefix + chunk) * 256 {
                        word(i)
                    } else {
                        0xdeadbeef
                    },
                    "{prefix}/{chunk}/{i}"
                );
            }
        }
    }
    Ok(())
}

// Kh's kernels need Apple7's route: a base M2 has it, and elsewhere TENSIL_METAL_ROUTE (such as m1 or generic)
// must supply it.
fn kh_route(test: &str) -> bool {
    let on = unsafe { tensil_metal_m2() } || std::env::var_os("TENSIL_METAL_ROUTE").is_some();
    if !on {
        // Written past libtest's capture, as rms_lanes_matches_rms_single does, so a skip shows on a pass.
        use std::io::Write;
        let line = format!("test {test}: skipped off a base M2 without TENSIL_METAL_ROUTE\n");
        std::io::stdout().write_all(line.as_bytes()).unwrap();
    }
    on
}

// As backend.mm's routeMode reads it: the last route part wins, and capability and unknown parts are not routes.
fn m1_route() -> bool {
    let route = std::env::var("TENSIL_METAL_ROUTE").unwrap_or_default();
    route
        .split('+')
        .filter(|p| ["m5max", "m1max", "m1", "generic"].contains(p))
        .last()
        == Some("m1")
}

fn bf16_weights(rows: usize, cols: usize, seed: usize) -> Result<Linear> {
    Linear::dense_bf16(
        [rows, cols],
        (0..rows * cols)
            .map(|i| ((sample(i * 3 + seed) / 16.).to_bits() >> 16) as u16)
            .collect(),
    )
}

// Kh's projections at its live shapes, BF16 weights and FP32 rows. At 32 and 512 rows the prefill default's
// generated kernel matches the hand-written one that a failed install leaves, bit for bit, each with its whole
// implementations map; only the failed install records a fallback; and the default off runs nothing generated.
// At 33 rows, which Kh didn't race, and at 1 row outside B8's one-row shapes, the default runs what a failed install
// leaves.
#[test]
fn kh_projections_match_hand_written() -> Result<()> {
    if !kh_route("kh_projections_match_hand_written") {
        return Ok(());
    }
    let _guard = super::COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::Metal;
    for (inputs, width) in [(1536, 1536), (1536, 256), (8960, 1536), (1536, 8960)] {
        let layer = bf16_weights(width, inputs, width)?;
        let x = Input::new((Dim::dynamic(1..=513)?, inputs))?;
        let mut plans = Vec::new();
        let down = (inputs, width) == (8960, 1536);
        let mut cases = vec![
            (true, false, false),
            (true, true, false),
            (false, false, false),
        ];
        if down {
            cases.push((true, false, true));
        }
        for (enabled, fail, fail_wide) in cases {
            let mut ws = device.workspace()?;
            let mut outputs = Outputs::new();
            let y = outputs.request(&Tensor::input(&x).project(&layer)?);
            let before = map(&route(), "implementation_fallbacks").to_owned();
            set_m2(Some(enabled));
            KH_INSTALL_FAIL.set(fail);
            super::EXPAND16_INSTALL_FAIL.set(fail_wide);
            let plan = outputs.prepare(&mut ws);
            super::EXPAND16_INSTALL_FAIL.set(false);
            KH_INSTALL_FAIL.set(false);
            set_m2(None);
            assert_eq!(
                map(&route(), "implementation_fallbacks") != before,
                fail || fail_wide
            );
            plans.push((plan?, ws, y));
        }
        let mut xb = x.reserve(device)?;
        for rows in [1, 32, 33, 511, 512, 513] {
            let kernel = match (inputs, width, rows) {
                (1536, 8960, 512) => "expand16",
                (1536, 8960, _) | (8960, 1536, 32) => "mlp_k64",
                _ => "project_tile:840",
            };
            let scale = |i: usize| if i.is_multiple_of(97) { 64. } else { 1. };
            xb.fill([rows, inputs], |i| sample(i * 7 + rows) * scale(i))?;
            let mut runs = Vec::new();
            for (plan, ws, y) in &mut plans {
                let mut yb = y.reserve(device)?;
                device.bf16_route(true);
                plan.run(ws, [x.bind(&xb)], [y.bind(&mut yb)])?;
                let route = route();
                assert_eq!(count(&route, "missing_implementation"), 0, "{route}");
                let bits: Vec<_> = yb.read()?.iter().map(|v| v.to_bits()).collect();
                runs.push((map(&route, "implementations").to_owned(), bits));
            }
            let at = format!("{inputs} -> {width} at {rows} rows");
            if down {
                assert!(runs[0].1 == runs[3].1, "{at}: stock Kh bits");
                if rows == 512 {
                    assert_eq!(runs[3].0, r#"{"kernel:project_tile:840":[0,1]}"#, "{at}");
                } else {
                    assert_eq!(runs[0].0, runs[3].0, "{at}");
                }
            }
            if matches!(rows, 33 | 511 | 513)
                || (rows == 1 && !matches!((inputs, width), (1536, 1536) | (1536, 256)))
            {
                assert!(runs[0] == runs[1], "{at}: {} and {}", runs[0].0, runs[1].0);
                continue;
            }
            let generated = if (inputs, width, rows) == (8960, 1536, 512) {
                "expand16"
            } else {
                kernel
            };
            assert_eq!(
                runs[0].0,
                format!("{{\"kernel:{generated}\":[0,1]}}"),
                "{at}"
            );
            assert_eq!(runs[1].0, format!("{{\"kernel:{kernel}\":[1,0]}}"), "{at}");
            assert!(runs[0].1 == runs[1].1, "{at}: bits");
            // Off the default, the M1 route runs its own 32-row gate tile for 1536 -> 8960.
            let off = if (inputs, width, rows) == (1536, 8960, 32) && m1_route() {
                r#"{"kernel:gate_p32_tile32":[1,0]}"#
            } else {
                r#"{"kernel:project_tile:840":[1,0]}"#
            };
            assert_eq!(runs[2].0, off, "{at}, default off");
        }
    }
    Ok(())
}

// B8's one-row shapes with BF16 weights, one row as decode runs them and the last row of a prefill as the final
// layer's O and the head take it. On the 10-core base M2 the default runs the generated tile and gives the bits of
// the stock tile that a failed install, TENSIL_M2_DECODE_TILE=stock and other GPUs keep; only the failed install
// counts a fallback. At 32 rows the default runs what it runs under stock.
#[test]
fn decode_tile_matches_hand_written() -> Result<()> {
    if !kh_route("decode_tile_matches_hand_written") {
        return Ok(());
    }
    let _guard = super::COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::Metal;
    for (inputs, width) in [(1536, 1536), (1536, 256), (1536, 151936)] {
        let layer = bf16_weights(width, inputs, width)?;
        for last in [false, true] {
            let x = Input::new((Dim::dynamic(1..=32)?, inputs))?;
            let mut plans = Vec::new();
            for (stock, m2, fail) in [
                (None, true, false),
                (None, true, true),
                (Some(true), true, false),
                (None, false, false),
            ] {
                let mut ws = device.workspace()?;
                let mut outputs = Outputs::new();
                let input = Tensor::input(&x);
                let input = if last { input.tail(0, 1)? } else { input };
                let y = outputs.request(&input.project(&layer)?);
                let before = map(&route(), "implementation_fallbacks").to_owned();
                set_m2(Some(m2));
                DECODE_TILE.set(Some(stock));
                KH_INSTALL_FAIL.set(fail);
                super::VIEW_STOCK.set(Some(true));
                let plan = outputs.prepare(&mut ws);
                super::VIEW_STOCK.set(None);
                KH_INSTALL_FAIL.set(false);
                DECODE_TILE.set(None);
                set_m2(None);
                assert_eq!(map(&route(), "implementation_fallbacks") != before, fail);
                plans.push((plan?, ws, y));
            }
            let mut xb = x.reserve(device)?;
            for rows in [1, 32] {
                let scale = |i: usize| if i.is_multiple_of(97) { 64. } else { 1. };
                xb.fill([rows, inputs], |i| sample(i * 7 + rows) * scale(i))?;
                let mut runs = Vec::new();
                for (plan, ws, y) in &mut plans {
                    let mut yb = y.reserve(device)?;
                    device.bf16_route(true);
                    plan.run(ws, [x.bind(&xb)], [y.bind(&mut yb)])?;
                    let route = route();
                    assert_eq!(count(&route, "missing_implementation"), 0, "{route}");
                    let bits: Vec<_> = yb.read()?.iter().map(|v| v.to_bits()).collect();
                    runs.push((map(&route, "implementations").to_owned(), bits));
                }
                let at = format!("{inputs} -> {width} at {rows} rows, last row only {last}");
                if rows == 32 && !last {
                    assert!(runs[0] == runs[2], "{at}: {} and {}", runs[0].0, runs[2].0);
                    continue;
                }
                // A prefill's last row is copied out before its projection.
                let copy = if last {
                    r#""kernel:copy_view":[1,0],"#
                } else {
                    ""
                };
                assert_eq!(
                    runs[0].0,
                    format!(r#"{{{copy}"kernel:project_tile:840":[0,1]}}"#),
                    "{at}"
                );
                for run in &runs[1..] {
                    assert_eq!(
                        run.0,
                        format!(r#"{{{copy}"kernel:project_tile:840":[1,0]}}"#),
                        "{at}"
                    );
                    assert!(run.1 == runs[0].1, "{at}: bits");
                }
            }
        }
    }
    Ok(())
}

// One-row neighbours of B8's shapes keep what they ran under TENSIL_M2_DECODE_TILE=stock, and so does a 151936-wide
// plan fixed at 32 rows, which neither reads the setting nor builds the tile: a failed install there counts nothing.
#[test]
fn decode_tile_leaves_neighbors() -> Result<()> {
    if !kh_route("decode_tile_leaves_neighbors") {
        return Ok(());
    }
    let _guard = super::COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::Metal;
    for (rows, inputs, width) in [
        (1, 1536, 512),
        (1, 1536, 8960),
        (1, 8960, 1536),
        (1, 1024, 1536),
        (32, 1536, 151936),
    ] {
        let layer = bf16_weights(width, inputs, width)?;
        let x = Input::new((Dim::dynamic(1..=rows)?, inputs))?;
        let x = if rows == 32 {
            Input::new([32, inputs])?
        } else {
            x
        };
        let mut xb = x.reserve(device)?;
        xb.fill([rows, inputs], |i| sample(i * 3 + width))?;
        let mut runs = Vec::new();
        for (stock, fail) in [
            (None, true),
            (Some(Some(true)), false),
            (Some(Some(false)), false),
        ] {
            let mut ws = device.workspace()?;
            let mut outputs = Outputs::new();
            let y = outputs.request(&Tensor::input(&x).project(&layer)?);
            let before = map(&route(), "implementation_fallbacks").to_owned();
            set_m2(Some(true));
            DECODE_TILE.set(stock);
            KH_INSTALL_FAIL.set(fail && rows == 32);
            let plan = outputs.prepare(&mut ws);
            KH_INSTALL_FAIL.set(false);
            DECODE_TILE.set(None);
            set_m2(None);
            let at = format!("{inputs} -> {width} at {rows} rows");
            assert_eq!(map(&route(), "implementation_fallbacks"), before, "{at}");
            let mut yb = y.reserve(device)?;
            device.bf16_route(true);
            plan?.run(&mut ws, [x.bind(&xb)], [y.bind(&mut yb)])?;
            let bits: Vec<_> = yb.read()?.iter().map(|v| v.to_bits()).collect();
            runs.push((map(&route(), "implementations").to_owned(), bits));
        }
        let at = format!("{inputs} -> {width} at {rows} rows");
        assert!(
            runs.iter().all(|r| *r == runs[1]),
            "{at}: {} and {}",
            runs[0].0,
            runs[1].0
        );
    }
    Ok(())
}

// Any TENSIL_M2_DECODE_TILE value but stock fails preparing B8's shapes, on the base M2 and off it.
#[test]
fn decode_tile_rejects_other_values() -> Result<()> {
    let x = Input::new((Dim::dynamic(1..=32)?, 1536))?;
    for m2 in [true, false] {
        let mut outputs = Outputs::new();
        let _y = outputs.request(&Tensor::input(&x).project(&bf16_weights(256, 1536, 3)?)?);
        let mut ws = Device::Metal.workspace()?;
        set_m2(Some(m2));
        DECODE_TILE.set(Some(Some(false)));
        let plan = outputs.prepare(&mut ws);
        DECODE_TILE.set(None);
        set_m2(None);
        assert!(
            matches!(plan, Err(crate::Error::Unsupported(m)) if m.contains("TENSIL_M2_DECODE_TILE"))
        );
    }
    Ok(())
}

#[test]
fn kh_gate_up_matches_hand_written() -> Result<()> {
    if !kh_route("kh_gate_up_matches_hand_written") {
        return Ok(());
    }
    let _guard = super::COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::Metal;
    let (gate, up) = (bf16_weights(8960, 1536, 5)?, bf16_weights(8960, 1536, 11)?);
    let x = Input::new((Dim::dynamic(1..=512)?, 1536))?;
    let input = Tensor::input(&x);
    let product = (&input.project(&gate)?.silu() * &input.project(&up)?)?;
    let mut plans = Vec::new();
    for (enabled, fail) in [(true, false), (true, true), (false, false)] {
        let mut ws = device.workspace()?;
        let mut outputs = Outputs::new();
        let y = outputs.request(&product);
        let before = map(&route(), "implementation_fallbacks").to_owned();
        set_m2(Some(enabled));
        KH_INSTALL_FAIL.set(fail);
        super::POINTWISE.set(fail.then_some(true));
        if fail {
            super::FAIL_SOURCE.set(Some(c"gate_up_direct"));
        }
        let plan = outputs.prepare(&mut ws);
        super::POINTWISE.set(None);
        KH_INSTALL_FAIL.set(false);
        set_m2(None);
        assert_eq!(map(&route(), "implementation_fallbacks") != before, fail);
        plans.push((plan?, ws, y));
    }
    let mut xb = x.reserve(device)?;
    for rows in [1, 32, 512] {
        xb.fill([rows, 1536], |i| sample(i * 5 + rows) * 4.)?;
        let mut runs = Vec::new();
        for (plan, ws, y) in &mut plans {
            let mut yb = y.reserve(device)?;
            device.bf16_route(true);
            plan.run(ws, [x.bind(&xb)], [y.bind(&mut yb)])?;
            let route = route();
            assert_eq!(count(&route, "missing_implementation"), 0, "{route}");
            let bits: Vec<_> = yb.read()?.iter().map(|v| v.to_bits()).collect();
            runs.push((map(&route, "implementations").to_owned(), bits));
        }
        let (generated, hand) = match rows {
            1 => (
                r#"{"kernel:gate_up_direct":[0,1],"kernel:project_tile:840":[0,1]}"#,
                r#"{"kernel:gate_up_direct":[1,0],"kernel:project_tile:840":[1,0]}"#,
            ),
            512 => (
                r#"{"kernel:expand16":[0,2],"kernel:gate_up_prefill":[0,1]}"#,
                r#"{"kernel:expand16":[2,0],"kernel:gate_up_prefill":[1,0]}"#,
            ),
            _ => (
                r#"{"kernel:broadcast_add":[0,1],"kernel:mlp_k64":[0,2],"kernel:pointwise":[0,1]}"#,
                r#"{"kernel:mlp_k64":[2,0],"kernel:pointwise":[1,1]}"#,
            ),
        };
        let off = if rows == 1 {
            hand
        } else if rows == 32 && m1_route() {
            r#"{"kernel:gate_p32_tile32":[2,0],"kernel:pointwise":[2,0]}"#
        } else {
            r#"{"kernel:pointwise":[2,0],"kernel:project_tile:840":[2,0]}"#
        };
        assert_eq!(runs[0].0, generated, "{rows} rows");
        assert_eq!(runs[1].0, hand, "{rows} rows, failed installs");
        assert_eq!(runs[2].0, off, "{rows} rows, default off");
        assert!(runs[0].1 == runs[1].1, "{rows} rows: bits");
    }
    Ok(())
}

// Kh's Q, K and V at its live shapes (1536 -> 1536 and 1536 -> 256 BF16 projections, bias, RoPE over 12 and 2
// heads of 128, and the K and V appends) at 32 and 512 rows: a plan whose generated post_qkv failed to build
// keeps the hand-written one and records the fallback, and gives the generated plan's bits.
#[test]
#[ignore = "requires a fresh process with cold pipeline caches"]
fn kh_post_qkv_falls_back_to_its_twin() -> Result<()> {
    if !kh_route("kh_post_qkv_falls_back_to_its_twin") {
        return Ok(());
    }
    let _guard = super::COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    const D: usize = 128;
    let device = Device::Metal;
    let tokens = Dim::dynamic(1..=512)?;
    let keys = Dim::dynamic(1..=1024)?;
    let slot = Input::new((tokens, 1536))?;
    let rot_slot = Input::new((tokens, 1, D / 2, 2, 2))?;
    let mut plans = Vec::new();
    for fail in [true, false] {
        let x = Tensor::input(&slot);
        let rope = |t: Tensor<2>, heads: usize| -> Result<Tensor<2>> {
            let pairs = t
                .reshape((tokens, heads, 2, D / 2, 1))?
                .permute([0, 1, 3, 2, 4])?;
            Tensor::input(&rot_slot)
                .matmul(&pairs)?
                .permute([0, 1, 3, 2, 4])?
                .reshape((tokens, heads * D))
        };
        let project = |width: usize, seed: usize| -> Result<Tensor<2>> {
            let bias = (0..width).map(|i| sample(i * 13 + seed)).collect();
            &x.project(&bf16_weights(width, 1536, seed)?)? + &Tensor::constant_owned([width], bias)?
        };
        let mut outputs = Outputs::new();
        let q = outputs.request(&rope(project(1536, 1)?, 12)?);
        let (_, key) = rope(project(256, 2)?, 2)?.append_rows(keys, &mut outputs)?;
        let (_, value) = project(256, 3)?.append_rows(keys, &mut outputs)?;
        let mut ws = device.workspace()?;
        let before = map(&route(), "implementation_fallbacks").to_owned();
        set_m2(Some(true));
        tensil_metal_test_optional_fail(fail);
        let plan = outputs.prepare(&mut ws);
        tensil_metal_test_optional_fail(false);
        set_m2(None);
        let after = map(&route(), "implementation_fallbacks").to_owned();
        assert_eq!(after != before, fail, "{before} -> {after}");
        assert!(after.contains("\"post_qkv\""), "{after}");
        plans.push((plan?, ws, q, key, value));
    }
    let (mut xb, mut rb) = (slot.reserve(device)?, rot_slot.reserve(device)?);
    for rows in [32, 512] {
        xb.fill([rows, 1536], |i| sample(i * 3 + rows))?;
        rb.fill([rows, 1, D / 2, 2, 2], |i| {
            if i % 5 == 0 {
                0.
            } else {
                sample(i * 11 + 1)
            }
        })?;
        let mut runs = Vec::new();
        for (plan, ws, q, key, value) in &mut plans {
            let (mut qb, mut kc, mut vc) = (
                q.reserve(device)?,
                key.reserve(device)?,
                value.reserve(device)?,
            );
            device.bf16_route(true);
            plan.run(
                ws,
                (slot.bind(&xb), rot_slot.bind(&rb)),
                [q.bind(&mut qb), key.bind(&mut kc), value.bind(&mut vc)],
            )?;
            let route = route();
            assert_eq!(count(&route, "missing_implementation"), 0, "{route}");
            assert_eq!(
                count(&route, "post_qkv_dispatches"),
                3,
                "{rows} rows: {route}"
            );
            let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            let implementations = map(&route, "implementations").to_owned();
            runs.push((
                implementations,
                bits(qb.read()?),
                bits(kc.read()?),
                bits(vc.read()?),
            ));
        }
        // Q, K and V each run Kh's generated tile and then post_qkv.
        let projections = r#""kernel:project_tile:840":[0,3]"#;
        let twin = format!(r#"{{"kernel:post_qkv":[3,0],{projections}}}"#);
        assert_eq!(runs[0].0, twin, "{rows} rows, failed build");
        let generated = format!(r#"{{"kernel:post_qkv":[0,3],{projections}}}"#);
        assert_eq!(runs[1].0, generated, "{rows} rows");
        assert!(runs[0].1 == runs[1].1, "{rows} rows: Q bits");
        assert!(runs[0].2 == runs[1].2, "{rows} rows: K bits");
        assert!(runs[0].3 == runs[1].3, "{rows} rows: V bits");
    }
    Ok(())
}
