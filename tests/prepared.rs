use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use tensil::{dot, Device, Error, Linear, NvFp4, PackedInt, RowInput, TensorView};

#[path = "prepared/expert_check.rs"]
mod expert_check;

#[test]
fn working_precision_names() -> Result<(), Error> {
    use tensil::WorkingPrecision;
    let precision = WorkingPrecision::default();
    assert_eq!(precision.to_string(), "fp32");
    assert_eq!("fp32".parse(), Ok(precision));
    assert!(matches!(
        "bf16".parse::<WorkingPrecision>(),
        Err(Error::Unsupported(_))
    ));
    let inputs = "bf16-inputs".parse::<WorkingPrecision>()?;
    assert_eq!(inputs.to_string(), "bf16-inputs");
    assert!(matches!(
        Device::Scalar.workspace_with(inputs),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        "bf61".parse::<WorkingPrecision>(),
        Err(Error::Invalid(_))
    ));
    Ok(())
}

// The BF16 route receipt counts dispatches process-wide, so tests that read it run one at a time, as do
// tests whose BF16-weight projections TENSIL_FP32_GEMM=mma counts there.
#[cfg(tensil_metal)]
static ROUTE: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(tensil_metal)]
#[test]
fn bf16_working_precision_rounds_prefill_projection_inputs() -> Result<(), Error> {
    use tensil::{Dim, Input, Outputs, Tensor, WorkingPrecision};
    let _route = ROUTE.lock().unwrap_or_else(|e| e.into_inner());

    const H: usize = 1536;
    const M: usize = 8960;
    let device = Device::Metal;
    let mut ws = device.workspace_with(WorkingPrecision::Bf16Inputs)?;
    let slot = Input::new((Dim::dynamic(1..=64)?, H))?;
    let x = Tensor::input(&slot);
    let one_hot = |lane| {
        let mut data = vec![0; M * H];
        data.as_chunks_mut::<H>()
            .0
            .iter_mut()
            .for_each(|row| row[lane] = 0x3f80);
        Linear::dense_bf16([M, H], data)
    };
    let gate = x.project(&one_hot(0)?)?;
    let product = (&gate.silu() * &x.project(&one_hot(1)?)?)?;
    let mut outputs = Outputs::new();
    let g = outputs.request(&gate);
    let projected = outputs.prepare(&mut ws)?;
    let mut outputs = Outputs::new();
    let p = outputs.request(&product);
    let fused = outputs.prepare(&mut ws)?;
    let (mut input, mut gb, mut pb) = (
        slot.reserve(device)?,
        g.reserve(device)?,
        p.reserve(device)?,
    );
    // Row r carries 1 + r/256 in lane 0, halfway between BF16 neighbours when r is odd.
    let lane0 = |r: usize| 1. + r as f64 / 256.;
    let rounded = |r: usize| {
        let q = r / 2;
        1. + (q + (r % 2) * (q % 2)) as f64 / 128.
    };
    for rows in [32, 31, 33, 1] {
        let first = if rows == 1 { 3 } else { 0 };
        device.bf16_route(true);
        input.fill([rows, H], |i| match i % H {
            0 => lane0(first + i / H) as f32,
            1 => 2.,
            _ => 0.,
        })?;
        projected.run(&mut ws, [slot.bind(&input)], [g.bind(&mut gb)])?;
        fused.run(&mut ws, [slot.bind(&input)], [p.bind(&mut pb)])?;
        let (gates, products) = (gb.read()?, pb.read()?);
        for i in 0..rows * M {
            let r = first + i / M;
            // Calls under 32 rows, including decode, keep FP32 inputs.
            let want = if rows < 32 { lane0(r) } else { rounded(r) };
            assert_eq!(gates[i] as f64, want, "gate {i}");
            let swiglu = 2. * want / (1. + (-want).exp());
            assert!(
                (products[i] as f64 - swiglu).abs() <= 1e-6 * swiglu,
                "product {i}"
            );
        }
        let route = device.bf16_route(false).unwrap();
        let bf16_gemms = if rows < 32 { 0 } else { 2 };
        assert!(route.contains("\"fp32_projections\":0,"), "{route}");
        assert_eq!(
            route.matches("\"dispatches\":1,").count(),
            bf16_gemms,
            "{route}"
        );
    }
    Ok(())
}

const DEVICES: &[Device] = &[
    Device::Scalar,
    #[cfg(tensil_metal)]
    Device::Metal,
];

#[cfg(tensil_metal)]
#[test]
fn joined_bf16_gate_up_preserves_materialized_contract() -> Result<(), Error> {
    use tensil::{Dim, Input, Outputs, Tensor};

    const H: usize = 1536;
    const M: usize = 8960;
    const CAP: usize = 12;
    const MATERIALIZED: usize = 2 * CAP * M * size_of::<f32>();
    const JOINED: usize = 2 * M * size_of::<f32>();
    let slot = Input::new((Dim::dynamic(1..=CAP)?, H))?;
    let x = Tensor::input(&slot);
    let weights = |lane, even, odd| {
        let mut data = vec![0; M * H];
        for (i, row) in data.chunks_exact_mut(H).enumerate() {
            row[lane] = if i % 2 == 0 { even } else { odd };
            if lane == 1 {
                row[0] = 0x3f00;
            }
        }
        Linear::dense_bf16([M, H], data)
    };
    let gw = weights(0, 0xbf80, 0x3f00)?;
    let uw = weights(1, 0x4000, 0xbf00)?;
    let gate = x.project(&gw)?;
    let up = x.project(&uw)?;
    let product = (&gate.silu() * &up)?;
    let device = Device::Metal;
    let mut ws = device.workspace()?;
    let request = || {
        let mut outputs = Outputs::new();
        let value = outputs.request(&product);
        (outputs, value)
    };
    assert_eq!(
        request()
            .0
            .prepare_with_limit(&mut ws, MATERIALIZED - 1)
            .err(),
        Some(Error::Capacity {
            needed: MATERIALIZED,
            available: MATERIALIZED - 1
        }),
    );
    let (outputs, value) = request();
    let split = outputs.prepare_with_limit(&mut ws, MATERIALIZED)?;
    let (outputs, joined_value) = request();
    let joined = outputs.prepare_with_limit(&mut ws, MATERIALIZED + JOINED)?;
    let mut observable = Outputs::new();
    let [p, g, u] = [
        observable.request(&product),
        observable.request(&gate),
        observable.request(&up),
    ];
    let observable = observable.prepare(&mut ws)?;

    let mut xb = slot.reserve(device)?;
    let mut a = value.reserve(device)?;
    let mut b = joined_value.reserve(device)?;
    let (mut pb, mut gb, mut ub) = (p.reserve(device)?, g.reserve(device)?, u.reserve(device)?);
    for rows in [1, 2, 1] {
        xb.fill([rows, H], |i| match i % H {
            0 => 0.5 + (i / H) as f32 * 0.125,
            1 => 1.5 - (i / H) as f32 * 0.0625,
            _ => 0.,
        })?;
        split.run(&mut ws, [slot.bind(&xb)], [value.bind(&mut a)])?;
        joined.run(&mut ws, [slot.bind(&xb)], [joined_value.bind(&mut b)])?;
        observable.run(
            &mut ws,
            [slot.bind(&xb)],
            [p.bind(&mut pb), g.bind(&mut gb), u.bind(&mut ub)],
        )?;
        let (a, b, products, gates, ups) =
            (a.read()?, b.read()?, pb.read()?, gb.read()?, ub.read()?);
        assert_eq!(a, b);
        assert_eq!(a, products);
        for i in 0..rows * M {
            let row = (i / M) as f64;
            let (g, u) = if i % 2 == 0 { (-1., 2.) } else { (0.5, -0.5) };
            let g = g * (0.5 + row * 0.125);
            let u = u * (1.5 - row * 0.0625) + 0.5 * (0.5 + row * 0.125);
            assert_eq!((gates[i], ups[i]), (g as f32, u as f32));
            let expected = g / (1. + (-g).exp()) * u;
            assert!((a[i] as f64 - expected).abs() < 2e-6);
        }
    }

    let fixed = Input::new((1, H))?;
    let x = Tensor::input(&fixed);
    let gate = x.project(&gw)?;
    let up = x.project(&uw)?;
    let product = (&gate.silu() * &up)?;
    let mut joined = Outputs::new();
    let j = joined.request(&product);
    let joined = joined.prepare(&mut ws)?;
    let mut split = Outputs::new();
    let [p, g] = [split.request(&product), split.request(&gate)];
    let split = split.prepare(&mut ws)?;
    let (mut xb, mut jb, mut pb, mut gb) = (
        fixed.reserve(device)?,
        j.reserve(device)?,
        p.reserve(device)?,
        g.reserve(device)?,
    );
    for edge in [100., 0., -0., f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        xb.fill([1, H], |i| match i {
            0 => edge,
            1 => 2.5,
            _ => 0.,
        })?;
        split.run(
            &mut ws,
            [fixed.bind(&xb)],
            [p.bind(&mut pb), g.bind(&mut gb)],
        )?;
        joined.run(&mut ws, [fixed.bind(&xb)], [j.bind(&mut jb)])?;
        for (&a, &b) in pb.read()?.iter().zip(jb.read()?) {
            if a.is_nan() {
                assert!(b.is_nan());
            } else {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
        if edge == 100. {
            assert_eq!(gb.read()?[0], -100.);
            assert!(jb.read()?[0].is_subnormal());
        }
    }
    Ok(())
}

// Whether the runs since the last route reset took TENSIL_M5_PREFILL_GEMM=fp16x2, which claims
// accuracy, not bits.
#[cfg(tensil_metal)]
fn fp16x2_ran(device: Device) -> bool {
    device.bf16_route(false).is_some_and(|route| {
        let count = |name: &str| {
            route
                .split(&format!("\"{name}\":"))
                .nth(1)
                .and_then(|s| s.split(|c: char| !c.is_ascii_digit()).next()?.parse().ok())
                .unwrap_or(0u32)
        };
        route.contains("\"fp16x2\":\"passed\"") && count("fp16x2_swiglu") + count("fp16x2_down") > 0
    })
}

#[cfg(any(tensil_cuda, tensil_metal))]
fn check_gate_up_prefill(
    row_counts: &[usize],
    weight_row: impl Fn(bool, usize, &mut [u16]),
    sample: impl Fn(usize, usize) -> f32,
    expected_gate: impl Fn(usize, usize) -> f32,
    inexact: bool,
) -> Result<(), Error> {
    use tensil::{Dim, Input, Outputs, Tensor};

    const H: usize = 1536;
    const M: usize = 8960;
    let device = GPU;
    let mut ws = device.workspace()?;
    let slot = Input::new((Dim::dynamic(1..=512)?, H))?;
    let x = Tensor::input(&slot);
    let weights = |up| {
        let mut data = vec![0; M * H];
        for (c, row) in data.as_chunks_mut::<H>().0.iter_mut().enumerate() {
            weight_row(up, c, row);
        }
        Linear::dense_bf16([M, H], data)
    };
    let gate = x.project(&weights(false)?)?;
    let up = x.project(&weights(true)?)?;
    let product = (&gate.silu() * &up)?;
    let mut input = slot.reserve(device)?;

    let mut outputs = Outputs::new();
    let fused_y = outputs.request(&product);
    let fused_plan = outputs.prepare(&mut ws)?;
    let mut fused = fused_y.reserve(device)?;

    let mut outputs = Outputs::new();
    let y = outputs.request(&product);
    let g = outputs.request(&gate);
    let plan = outputs.prepare(&mut ws)?;
    let (mut split, mut raw) = (y.reserve(device)?, g.reserve(device)?);
    #[cfg(tensil_metal)]
    let _route = ROUTE.lock().unwrap_or_else(|e| e.into_inner());
    for &rows in row_counts {
        input.fill([rows, H], |i| sample(i / H, i % H))?;
        #[cfg(tensil_metal)]
        device.bf16_route(true);
        fused_plan.run(&mut ws, [slot.bind(&input)], [fused_y.bind(&mut fused)])?;
        #[cfg(tensil_metal)]
        let fp16x2 = fp16x2_ran(device);
        #[cfg(not(tensil_metal))]
        let fp16x2 = false;
        plan.run(
            &mut ws,
            [slot.bind(&input)],
            [y.bind(&mut split), g.bind(&mut raw)],
        )?;
        let (fused, split, raw) = (fused.read()?, split.read()?, raw.read()?);
        assert_eq!(
            (fused.len(), split.len(), raw.len()),
            (rows * M, rows * M, rows * M)
        );
        for i in 0..rows * M {
            assert_eq!(raw[i].to_bits(), expected_gate(i / M, i % M).to_bits());
            // Only an input the two planes cannot hold leaves fp16x2's bits.
            if inexact && fp16x2 {
                let (f, s) = (f64::from(fused[i]), f64::from(split[i]));
                assert!(
                    (f - s).abs() <= s.abs() * 2f64.powi(-20),
                    "output {i}: {f:e} vs {s:e}"
                );
            } else {
                assert_eq!(fused[i].to_bits(), split[i].to_bits(), "output {i}");
            }
        }
    }
    Ok(())
}

#[cfg(any(tensil_cuda, tensil_metal))]
#[cfg_attr(tensil_cuda, ignore = "requires a physical CUDA device")]
#[test]
fn gate_up_prefill_matches_requested_gate() -> Result<(), Error> {
    // TENSIL_FP32_GEMM=mma takes the projection and sums in another order than the gate this checks.
    if cfg!(all(tensil_metal, tensil_cubecl)) && std::env::var_os("TENSIL_FP32_GEMM").is_some() {
        use std::io::Write;
        std::io::stdout()
            .write_all(
                b"test gate_up_prefill_matches_requested_gate: skipped under TENSIL_FP32_GEMM\n",
            )
            .unwrap();
        return Ok(());
    }
    const H: usize = 1536;
    let sample = |r: usize, c: usize| (((r * H + c) * 13 % 8191) as f32 - 4095.) / 4096.;
    check_gate_up_prefill(
        &[1, 7, 32, 512],
        |up, c, row| {
            row[(c + if up { 37 } else { 0 }) % H] = (((1 + c / H) as f32).to_bits() >> 16) as u16;
        },
        sample,
        |r, c| sample(r, c % H) * (1 + c / H) as f32,
        false,
    )
}

#[cfg(tensil_metal)]
fn check_gate_up_pair(values: [f32; 4], inexact: bool) -> Result<(), Error> {
    check_gate_up_prefill(
        &[512],
        |up, c, row| {
            let start = if up { row.len() - 2 } else { 0 };
            row[start..start + 2].copy_from_slice(if c % 2 == 0 {
                &[0x3f80, 0xbf80]
            } else {
                &[0xbf80, 0x3f80]
            });
        },
        |_, c| match c {
            0 | 1 => values[c],
            1534 | 1535 => values[c - 1532],
            _ => 0.,
        },
        |_, c| {
            if c % 2 == 0 {
                values[0] - values[1]
            } else {
                values[1] - values[0]
            }
        },
        inexact,
    )
}

#[cfg(tensil_metal)]
#[test]
fn gate_up_prefill_preserves_third_limb() -> Result<(), Error> {
    let (a, b) = (f32::from_bits(0x3f812345), f32::from_bits(0x3f81234b));
    check_gate_up_pair([a, b, b, a], false)
}

#[cfg(tensil_metal)]
#[test]
fn gate_up_prefill_rejects_inexact_input() -> Result<(), Error> {
    check_gate_up_pair([f32::from_bits(0x087fffff), 0., 4., 1.], true)
}

#[cfg(tensil_metal)]
#[test]
fn gate_up_prefill_down_preserves_other_readers() -> Result<(), Error> {
    use tensil::{Input, Outputs, Tensor};

    const H: usize = 1536;
    const M: usize = 8960;
    let weights = |cols, rows, stride, offset, word| {
        let mut w = vec![0; cols * rows];
        for (i, row) in w.chunks_exact_mut(cols).enumerate() {
            row[(stride * i + offset) % cols] = word;
        }
        Linear::dense_bf16([rows, cols], w)
    };
    let _route = ROUTE.lock().unwrap_or_else(|e| e.into_inner());
    let input = Input::new((512, H))?;
    let x = Tensor::input(&input);
    let x = (&x + &x)?;
    let gate = x.project(&weights(H, M, 1, 0, 0x3f80)?)?;
    let activated = gate.silu();
    let up = x.project(&weights(H, M, 3, 7, 0xbf80)?)?;
    let product = (&activated * &up)?;
    let down = product.project(&weights(M, H, 5, 3, 0x3f80)?)?;
    let device = Device::Metal;
    let mut ws = device.workspace()?;
    let mut xb = input.reserve(device)?;
    let sample = |i| ((i % 1009) as f32 - 504.) / 512.;
    xb.fill([512, H], sample)?;

    let mut outputs = Outputs::new();
    let d = outputs.request(&down);
    let plan = outputs.prepare(&mut ws)?;
    let mut observed = d.reserve(device)?;
    let before = ALLOCS.get();
    plan.run(&mut ws, [input.bind(&xb)], [d.bind(&mut observed)])?;
    assert_eq!(ALLOCS.get(), before);
    let later = (&product + &product)?;
    for (which, other) in [&gate, &activated, &up, &product, &later]
        .into_iter()
        .enumerate()
    {
        let mut outputs = Outputs::new();
        let d = outputs.request(&down);
        let o = outputs.request(other);
        let plan = outputs.prepare(&mut ws)?;
        let (mut db, mut ob) = (d.reserve(device)?, o.reserve(device)?);
        device.bf16_route(true);
        plan.run(
            &mut ws,
            [input.bind(&xb)],
            [d.bind(&mut db), o.bind(&mut ob)],
        )?;
        let fp16x2 = fp16x2_ran(device);
        for (expected, actual) in observed.read()?.iter().zip(db.read()?) {
            assert_eq!(expected.to_bits(), actual.to_bits());
        }
        for (i, &v) in ob.read()?.iter().enumerate() {
            let base = i / M * H;
            let c = i % M;
            let g = 2. * f64::from(sample(base + c % H));
            let u = -2. * f64::from(sample(base + (3 * c + 7) % H));
            let a = g / (1. + (-g).exp());
            let expected = [g, a, u, a * u, 2. * a * u][which];
            assert!(
                (f64::from(v) - expected).abs() < 1e-6 * expected.abs().max(1.),
                "reader {which}, output {i}"
            );
        }
        if which == 3 {
            let product = ob.read()?;
            for (i, &v) in db.read()?.iter().enumerate() {
                let p = product[i / H * M + 5 * (i % H) + 3];
                if fp16x2 {
                    // Two 11-bit planes keep each input to 2^-22 of its row's largest magnitude.
                    let row = &product[i / H * M..][..M];
                    let max = row.iter().fold(0f32, |m, x| m.max(x.abs()));
                    assert!((v - p).abs() <= max * 2f32.powi(-21) + p.abs() * f32::EPSILON);
                } else {
                    assert_eq!(v, p);
                }
            }
        }
    }
    Ok(())
}

struct Count;
thread_local! { static ALLOCS: Cell<usize> = const { Cell::new(0) }; }
#[global_allocator]
static ALLOCATOR: Count = Count;
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.set(ALLOCS.get() + 1);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}

fn check(device: Device) -> Result<(), Error> {
    let proj = Linear::dense([2, 3], vec![-2., 1., 3., 3., -1., 1.])?;
    let x = proj.input(1..=512);
    let mut raw = device.prepare(&proj.forward(&x))?;
    let r = RowInput::matrix(1..=512, 2)?;
    let y = proj.forward(&x).add(&r).relu();
    let mut block = device.prepare(&y)?;
    let mut ib = device.buffer_for(&x)?;
    let mut rb = device.buffer_for(&r)?;
    let mut out = block.output_buffer()?;
    out.fill_rows(..512, |_, row| row.fill(-99.))?;

    for (n, s) in [(7, 9.), (8, 2.), (7, 12.), (1, 3.), (512, 6.)] {
        let tail = out.view(..512)?.as_flat()[2 * n..].to_vec();
        let input = ib.fill_rows(..n, |i, row| row.copy_from_slice(&[i as f32, 1., -2.]))?;
        let residual = rb.fill_rows(..n, |_, row| row.copy_from_slice(&[s, 10. + s]))?;
        let before = ALLOCS.get();
        let projected = raw.run_into(x.bind(&input), &mut out)?;
        for (i, row) in projected.iter().enumerate() {
            assert_eq!(row, [-5. - 2. * i as f32, 3. * i as f32 - 3.]);
        }
        let active = block.run_into((r.bind(&residual), x.bind(&input)), &mut out)?;
        assert_eq!(ALLOCS.get(), before);
        assert_eq!(active.len(), n);
        for (i, row) in active.iter().enumerate() {
            let i = i as f32;
            assert_eq!(*row, [(s - 5. - 2. * i).max(0.), 3. * i + 7. + s]);
        }
        assert_eq!(out.view(..512)?.as_flat()[2 * n..], tail);
    }

    let before = out.view(..512)?.as_flat().to_vec();
    let input = ib.view(..7)?;
    let residual = rb.view(..8)?;
    let foreign = proj.input(1..=512);
    let short_spec = RowInput::matrix(1..=1, 2)?;
    let mut short = device.buffer_for(&short_spec)?;
    short.fill_rows(..1, |_, r| r.fill(-99.))?;
    let mut wrong_width = device.buffer_for(&proj.input(1..=1))?;
    wrong_width.fill_rows(..1, |_, r| r.fill(-99.))?;
    let start = ALLOCS.get();
    let capacity = |needed| {
        Some(Error::Capacity {
            needed,
            available: 1,
        })
    };
    assert_eq!(short.view(..2).err(), capacity(2));
    assert_eq!(
        short.fill_rows(..2, |_, _| panic!("unexpected fill")).err(),
        capacity(2)
    );
    assert_eq!(raw.run_into(x.bind(&input), &mut short).err(), capacity(7));
    assert_eq!(
        raw.run_into(x.bind(&ib.view(..0)?), &mut short).err(),
        Some(Error::Rows {
            rows: 0,
            min: 1,
            max: 512
        })
    );
    assert!(matches!(
        raw.run_into(x.bind(&input), &mut wrong_width),
        Err(Error::Invalid(_))
    ));
    assert_eq!(wrong_width.view(..1)?.as_flat(), &[-99.; 3]);
    assert!(matches!(
        block.run_into(x.bind(&input), &mut short),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        block.run_into((x.bind(&input), r.bind(&residual)), &mut short),
        Err(Error::Invalid(_))
    ));
    assert_eq!(short.view(..1)?.as_flat(), &[-99.; 2]);
    for slot in [&foreign, &x] {
        assert!(matches!(
            block.run_into((x.bind(&input), slot.bind(&input)), &mut out),
            Err(Error::Invalid(_))
        ));
    }
    assert_eq!(ALLOCS.get(), start);
    assert_eq!(out.view(..512)?.as_flat(), before);
    println!("{device:?}: 7/8/7/1/512 values and tails match; 0 Rust allocations; invalid runs leave output unchanged");
    Ok(())
}

#[test]
fn causal_attention_prefill_and_decode() -> Result<(), Error> {
    for &device in DEVICES {
        check_causal_attention(device)?;
    }
    Ok(())
}

fn check_causal_attention(device: Device) -> Result<(), Error> {
    use tensil::CausalAttention;
    let mut plan = CausalAttention::prepare(device, [4, 2], 2, 3, 5, &[0., 1., -2., 4.])?;
    let q: [f32; 48] = std::array::from_fn(|i| ((i * 7 % 19) as f32 - 8.) * 0.4);
    let k: [f32; 24] = std::array::from_fn(|i| ((i * 13 % 17) as f32 - 6.) * 0.25);
    let v: [f32; 24] = std::array::from_fn(|i| (i * i + 3 * i + 1) as f32);
    let expected: [f64; 48] = std::array::from_fn(|i| {
        let (t, h, d) = (i / 8, i % 8 / 2, i % 2);
        let mut den = [0.0_f64, 1., -2., 4.][h].exp();
        let mut num = 0.;
        for s in t.saturating_sub(2)..=t {
            let a = t * 8 + h * 2;
            let b = s * 4 + (h / 2) * 2;
            let dot = f64::from(q[a]) * f64::from(k[b]) + f64::from(q[a + 1]) * f64::from(k[b + 1]);
            let p = (dot / 2_f64.sqrt()).exp();
            den += p;
            num += p * f64::from(v[b + d]);
        }
        num / den
    });
    let mut out = [-999.; 49];
    let before = ALLOCS.get();
    for chunks in [[5, 1], [2, 4]] {
        plan.reset();
        let mut start = 0;
        for n in chunks {
            let end = start + n;
            let (qs, ks, vs) = (
                &q[start * 8..end * 8],
                &k[start * 4..end * 4],
                &v[start * 4..end * 4],
            );
            let untouched = out;
            assert!(matches!(
                plan.run_into(qs, ks, vs, &mut out[..n * 8 - 1]),
                Err(Error::Capacity { .. })
            ));
            assert!(matches!(
                plan.run_into(qs, ks, &vs[..vs.len() - 1], &mut out),
                Err(Error::Invalid(_))
            ));
            assert!(matches!(
                plan.run_into(&q, &k, &v, &mut out),
                Err(Error::Rows { rows: 6, .. })
            ));
            assert_eq!(plan.position(), start);
            assert_eq!(out, untouched);
            let y = plan.run_into(qs, ks, vs, &mut out[start * 8..])?;
            assert_eq!(y.len(), n * 8);
            for (&x, &e) in y.iter().zip(&expected[start * 8..end * 8]) {
                assert!((f64::from(x) - e).abs() < 1e-4);
            }
            assert_eq!(plan.position(), end);
            assert_eq!(out[..start * 8], untouched[..start * 8]);
            assert_eq!(out[end * 8..], untouched[end * 8..]);
            start = end;
        }
        assert_eq!(out[48], -999.);
    }
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

#[test]
#[cfg(tensil_metal)]
fn causal_attention_past_threadgroup_limit() -> Result<(), Error> {
    use tensil::CausalAttention;

    const WINDOW: usize = 8449;
    const CAP: usize = 257;
    const TOTAL: usize = WINDOW + 260;
    let sinks = [f32::NEG_INFINITY, 113., 117., 110.];
    let q = [
        1., 0.25, -0.5, 1., -0.5, 0.25, 1., 0.75, 0.25, 1., -0.25, -0.75,
    ]
    .repeat(TOTAL);
    let k: Vec<f32> = (0..TOTAL * 6)
        .map(|i| {
            let t = i / 6;
            if i % 3 == 0 {
                176. + (t / 128 % 7) as f32 + (i % 13) as f32 / 4.
            } else {
                (i % 31) as f32 / 8. - 2.
            }
        })
        .collect();
    let v: Vec<f32> = (0..TOTAL * 6)
        .map(|i| ((i * 71 % 1021) as f32 - 510.) / 128.)
        .collect();
    let mut plan = CausalAttention::prepare(Device::Metal, [4, 2], 3, WINDOW, CAP, &sinks)?;
    let mut out = vec![f32::NAN; (CAP + 1) * 12];
    let mut logits = Vec::with_capacity(WINDOW + 1);
    let mut worst = 0_f64;
    let verify = |t: usize, y: &[f32], logits: &mut Vec<f64>, worst: &mut f64| {
        let first = (t + 1).saturating_sub(WINDOW);
        for (h, y) in y.as_chunks::<3>().0.iter().enumerate() {
            let q = &q[t * 12 + h * 3..][..3];
            let kv = h / 2 * 3;
            logits.clear();
            for s in first..=t {
                logits.push(
                    q.iter()
                        .zip(&k[s * 6 + kv..][..3])
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum::<f64>()
                        / 3_f64.sqrt(),
                );
            }
            assert!(logits[0] > 90.);
            logits.push(f64::from(sinks[h]));
            let m = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            logits.iter_mut().for_each(|p| *p = (*p - m).exp());
            let z = logits.iter().sum::<f64>();
            for (d, &got) in y.iter().enumerate() {
                let expected = (first..=t)
                    .zip(logits.iter())
                    .map(|(s, p)| p * f64::from(v[s * 6 + kv + d]))
                    .sum::<f64>()
                    / z;
                let error = (expected - f64::from(got)).abs();
                assert!(error < 8e-5, "token={t} head={h} dim={d} error={error}");
                *worst = worst.max(error);
            }
        }
    };
    let mut start = 0;
    for end in (257..WINDOW - 2)
        .step_by(CAP)
        .chain([WINDOW - 2, WINDOW + 3, WINDOW + 130, TOTAL])
    {
        let n = end - start;
        out.fill(f32::NAN);
        let before = ALLOCS.get();
        let y = plan.run_into(
            &q[start * 12..end * 12],
            &k[start * 6..end * 6],
            &v[start * 6..end * 6],
            &mut out,
        )?;
        assert_eq!(ALLOCS.get(), before);
        assert_eq!(plan.position(), end);
        for (i, row) in y.as_chunks::<12>().0.iter().enumerate() {
            let t = start + i;
            if [0, 126, 127, 128, 255, 256].contains(&t) || t >= WINDOW - 4 {
                verify(t, row, &mut logits, &mut worst);
            }
        }
        assert!(out[n * 12..].iter().all(|v| v.is_nan()));
        start = end;
    }
    let before = ALLOCS.get();
    plan.reset();
    assert_eq!(plan.position(), 0);
    let y = plan.run_into(&q[..12], &k[..6], &v[..6], &mut out)?;
    assert_eq!(ALLOCS.get(), before);
    verify(0, y, &mut logits, &mut worst);
    println!("window={WINDOW} tokens={TOTAL} oracle_max_abs={worst:e}");
    Ok(())
}

// Covers flash_bf16, the any-row post-QKV kernel (bias, RoPE and cache append) and
// rms_gain_bf16. Run once per GEMM arm, with TENSIL_BF16_GEMM set to mpp and to simdgroup.
#[test]
#[cfg(tensil_metal)]
fn bf16_inputs_prefill_matches_cpu() -> Result<(), Error> {
    use tensil::{Dim, Input, Outputs, Tensor, WorkingPrecision};
    let _route = ROUTE.lock().unwrap_or_else(|e| e.into_inner());

    // Chunks of 32 and 45 rows reach 32 and 77 keys; 45 and 77 are not multiples of the
    // 32 x 16 tile. The 31-row chunk then runs without BF16 rounding.
    check_bf16_attention(2, 6, 128, &[&[32, 45, 31], &[53]])?;

    const H: usize = 1536;
    let device = Device::Metal;
    let mut ws = device.workspace_with(WorkingPrecision::Bf16Inputs)?;
    let eps = 1e-6;
    let wide = Input::new((Dim::dynamic(1..=64)?, H))?;
    let gain = dyadic(H, 9, 31, 1. / 16.);
    let mut outputs = Outputs::new();
    let normed = outputs.request(
        &(&Tensor::input(&wide).rms_norm(1, eps)? * &Tensor::constant_owned([H], gain.clone())?)?,
    );
    let rms = outputs.prepare(&mut ws)?;
    let mut input = wide.reserve(device)?;
    let mut normed_buf = normed.reserve(device)?;
    let values: Vec<f32> = (0..45 * H)
        .map(|i| ((i * 13 % 29) as f32 - 14.) * (1 + i / H) as f32 / 8.)
        .collect();
    device.bf16_route(true);
    for rows in [45, 1] {
        input.fill([rows, H], |i| values[i])?;
        rms.run(&mut ws, [wide.bind(&input)], [normed.bind(&mut normed_buf)])?;
        for (r, row) in normed_buf.read()?.chunks(H).enumerate() {
            let x = &values[r * H..][..H];
            let mean = x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / H as f64;
            let inv = 1. / (mean + f64::from(eps)).sqrt();
            for ((&got, &v), &g) in row.iter().zip(x).zip(&gain) {
                let want = f64::from(v) * inv * f64::from(g);
                assert!((f64::from(got) - want).abs() <= 4e-6 * want.abs() + 1e-7);
            }
        }
    }
    let route = device.bf16_route(false).unwrap();
    assert!(route.contains("\"rms_gain_bf16_dispatches\":2,"), "{route}");
    Ok(())
}

// Slot reuse around BF16 scratch. Without a scale, the norm reads the input directly, so the add after
// the projection finds the projection's BF16 input slot free unless that input lives until the add.
// With a scale, the gain output would reuse the scale's slot, and a BF16 row written in place
// overlaps other rows' FP32 input; that race shows on some runs only, so the graph runs eight times.
#[test]
#[cfg(tensil_metal)]
fn bf16_scratch_keeps_live_slots() -> Result<(), Error> {
    use tensil::{Dim, Input, Outputs, Tensor, WorkingPrecision};
    let _route = ROUTE.lock().unwrap_or_else(|e| e.into_inner());

    const H: usize = 1536;
    let device = Device::Metal;
    let mut ws = device.workspace_with(WorkingPrecision::Bf16Inputs)?;
    let eps = 1e-6;
    let wide = Input::new((Dim::dynamic(1..=64)?, H))?;
    let h = Tensor::input(&wide);
    let gain = dyadic(H, 5, 17, 1. / 8.);
    let weights: Vec<f32> = (0..H * H)
        .map(|i| ((i * 7 + i / H * 3) % 5) as f32 / 8. - 0.25)
        .collect();
    let layer = Linear::dense_bf16(
        [H, H],
        weights.iter().map(|w| (w.to_bits() >> 16) as u16).collect(),
    )?;
    let rows = 32;
    let values = dyadic(rows * H, 3, 23, 1. / 4.);
    let mut input = wide.reserve(device)?;
    input.fill([rows, H], |i| values[i])?;
    for scale in [1., 0.5] {
        let x = if scale == 1. {
            h.clone()
        } else {
            (&h * &Tensor::constant_owned([H], vec![scale as f32; H])?)?
        };
        let normed = (&x.rms_norm(1, eps)? * &Tensor::constant_owned([H], gain.clone())?)?;
        let sum = (&h + &normed.project(&layer)?)?;
        let mut outputs = Outputs::new();
        let out = outputs.request(&(&sum * &Tensor::constant_owned([H], vec![2.; H])?)?);
        let plan = outputs.prepare(&mut ws)?;
        let mut out_buf = out.reserve(device)?;
        for _ in 0..if scale == 1. { 1 } else { 8 } {
            device.bf16_route(true);
            plan.run(&mut ws, [wide.bind(&input)], [out.bind(&mut out_buf)])?;
            let route = device.bf16_route(false).unwrap();
            assert!(
                route.contains("\"residual_projection_dispatches\":1,"),
                "{route}"
            );
            assert!(route.contains("\"bf16_scratch_reads\":1,"), "{route}");
            for (r, row) in out_buf.read()?.chunks(H).enumerate() {
                let x: Vec<f64> = values[r * H..][..H]
                    .iter()
                    .map(|&v| f64::from(v) * scale)
                    .collect();
                let inv =
                    1. / (x.iter().map(|v| v * v).sum::<f64>() / H as f64 + f64::from(eps)).sqrt();
                let n: Vec<f64> = x
                    .iter()
                    .zip(&gain)
                    .map(|(v, &g)| v * inv * f64::from(g))
                    .collect();
                let bound = n.iter().map(|a| a.abs()).sum::<f64>() / 4. / 64. + 1e-5;
                for (o, &got) in row.iter().enumerate() {
                    let dot: f64 = n
                        .iter()
                        .zip(&weights[o * H..][..H])
                        .map(|(a, &w)| a * f64::from(w))
                        .sum();
                    let want = 2. * (f64::from(values[r * H + o]) + dot);
                    assert!(
                        (f64::from(got) - want).abs() <= bound,
                        "scale {scale} row {r} col {o}: {got} vs {want}"
                    );
                }
            }
        }
    }
    Ok(())
}

// Chunks under 32 rows keep FP32 attention. Past 513 keys, which only BF16 inputs allow,
// it runs as unfused stages.
#[test]
#[cfg(tensil_metal)]
fn bf16_inputs_short_chunks_past_513_keys() -> Result<(), Error> {
    let _route = ROUTE.lock().unwrap_or_else(|e| e.into_inner());
    let mut chunks = vec![64; 8];
    for _ in 0..10 {
        chunks.extend([8, 16, 24]);
    }
    check_bf16_attention(2, 1, 1024, &[&chunks])
}

#[cfg(tensil_metal)]
fn dyadic(n: usize, salt: usize, modulus: usize, unit: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 37 + salt) % modulus) as f32 * unit - (modulus / 2) as f32 * unit)
        .collect()
}

// Projects, rotates and appends Q/K/V, then runs causal attention in a BF16-input workspace
// and compares each chunk with an FP64 reference that rounds Q, K and V to BF16 for chunks
// of 32 rows or more.
#[cfg(tensil_metal)]
fn check_bf16_attention(
    heads: usize,
    groups: usize,
    max_keys: usize,
    chunk_sets: &[&[usize]],
) -> Result<(), Error> {
    use tensil::{Dim, Input, Outputs, Tensor, WorkingPrecision};

    const IN: usize = 64;
    const D: usize = 128;
    let (q_width, kv_width) = (heads * groups * D, heads * D);
    let total = chunk_sets
        .iter()
        .map(|c| c.iter().sum::<usize>())
        .max()
        .unwrap();
    let device = Device::Metal;
    let mut ws = device.workspace_with(WorkingPrecision::Bf16Inputs)?;
    let tokens = Dim::dynamic(1..=64)?;
    let keys = Dim::dynamic(1..=max_keys)?;
    let slot = Input::new((tokens, IN))?;
    let rot_slot = Input::new((tokens, 1, D / 2, 2, 2))?;
    let x = Tensor::input(&slot);
    let rotation = Tensor::input(&rot_slot);
    // Inputs are multiples of 1/8 in [-1, 1], weights and biases multiples of 1/16 and
    // 1/128, and RoPE entries multiples of 1/4, so every value before attention is exact
    // in FP32 and only the attention's BF16 rounding remains.
    let (wq, wk, wv) = (
        dyadic(q_width * IN, 1, 15, 1. / 16.),
        dyadic(kv_width * IN, 5, 15, 1. / 16.),
        dyadic(kv_width * IN, 11, 15, 1. / 16.),
    );
    let (bq, bk, bv) = (
        dyadic(q_width, 2, 255, 1. / 128.),
        dyadic(kv_width, 3, 255, 1. / 128.),
        dyadic(kv_width, 4, 255, 1. / 128.),
    );
    let xs: Vec<f32> = (0..total * IN)
        .map(|i| ((i * 11 % 17) as f32 - 8.) / 8.)
        .collect();
    let rope: Vec<[f32; 2]> = (0..total * D / 2)
        .map(|i| {
            [
                ((i * 7 % 9) as f32 - 4.) / 4.,
                ((i * 5 % 7) as f32 - 3.) / 4.,
            ]
        })
        .collect();
    let rotate = |p: &Tensor<2>, heads: usize| -> Result<Tensor<2>, Error> {
        let [t, width] = p.dims();
        let pairs = p
            .reshape((t, heads, 2, D / 2, 1))?
            .permute([0, 1, 3, 2, 4])?;
        rotation
            .matmul(&pairs)?
            .permute([0, 1, 3, 2, 4])?
            .reshape((t, width))
    };
    let project = |w: &[f32], b: &[f32]| -> Result<Tensor<2>, Error> {
        let rows = b.len();
        let bits = w.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
        let p = x.project(&Linear::dense_bf16([rows, IN], bits)?)?;
        &p + &Tensor::constant_owned([rows], b.to_vec())?
    };
    let mut outputs = Outputs::new();
    let q = rotate(&project(&wq, &bq)?, heads * groups)?
        .reshape((tokens, heads, groups, D))?
        .permute([1, 2, 0, 3])?;
    let (k, key) = rotate(&project(&wk, &bk)?, heads)?.append_rows(keys, &mut outputs)?;
    let (v, value) = project(&wv, &bv)?.append_rows(keys, &mut outputs)?;
    let k = k.reshape((keys, heads, 1, D))?.permute([1, 2, 3, 0])?;
    let v = v.reshape((keys, heads, 1, D))?.permute([1, 2, 0, 3])?;
    let scale = (D as f32).sqrt().recip();
    let probabilities = (&q.matmul(&k)? * scale).mask_causal()?.softmax(3)?;
    let attention = probabilities
        .matmul(&v)?
        .permute([2, 0, 1, 3])?
        .reshape((tokens, q_width))?;
    let out = outputs.request(&attention);
    let plan = outputs.prepare(&mut ws)?;

    let bf16 = |v: f64| {
        let u = (v as f32).to_bits();
        f64::from(f32::from_bits((u + 0x7fff + ((u >> 16) & 1)) & 0xffff_0000))
    };
    let reference = |w: &[f32], b: &[f32], rotated: bool| -> Vec<f64> {
        let rows = b.len();
        let p: Vec<f64> = (0..total * rows)
            .map(|i| {
                let (t, o) = (i / rows, i % rows);
                let dot = (0..IN).map(|j| f64::from(xs[t * IN + j]) * f64::from(w[o * IN + j]));
                dot.sum::<f64>() + f64::from(b[o])
            })
            .collect();
        if !rotated {
            return p;
        }
        (0..p.len())
            .map(|i| {
                let (t, j) = (i / rows, i % rows);
                let (base, pair) = (i - j % D, j % (D / 2));
                let [c, s] = rope[t * D / 2 + pair].map(f64::from);
                let (a, b) = (p[base + pair], p[base + pair + D / 2]);
                if j % D < D / 2 {
                    c * a - s * b
                } else {
                    s * a + c * b
                }
            })
            .collect()
    };
    let (pq, pk, pv) = (
        reference(&wq, &bq, true),
        reference(&wk, &bk, true),
        reference(&wv, &bv, false),
    );
    let mut x_buf = slot.reserve(device)?;
    let mut rot_buf = rot_slot.reserve(device)?;
    let mut y = out.reserve(device)?;
    for chunks in chunk_sets {
        let (mut kc, mut vc) = (key.reserve(device)?, value.reserve(device)?);
        device.bf16_route(true);
        let mut start = 0;
        for &n in *chunks {
            x_buf.fill([n, IN], |i| xs[start * IN + i])?;
            rot_buf.fill([n, 1, D / 2, 2, 2], |i| {
                let [c, s] = rope[start * D / 2 + i / 4];
                [c, -s, s, c][i % 4]
            })?;
            plan.run(
                &mut ws,
                (slot.bind(&x_buf), rot_slot.bind(&rot_buf)),
                [key.bind(&mut kc), value.bind(&mut vc), out.bind(&mut y)],
            )?;
            let got = y.read()?;
            assert_eq!(got.len(), n * q_width);
            let round = |v: f64| if n >= 32 { bf16(v) } else { v };
            let mut worst = 0_f64;
            let mut weights = Vec::with_capacity(start + n);
            for (row, g) in got.chunks(D).enumerate() {
                let (t, h) = (start + row / (q_width / D), row % (q_width / D));
                let kh = h / groups;
                weights.clear();
                weights.extend((0..=t).map(|s| {
                    (0..D)
                        .map(|e| {
                            round(pq[t * q_width + h * D + e])
                                * round(pk[s * kv_width + kh * D + e])
                        })
                        .sum::<f64>()
                        * f64::from(scale)
                }));
                let top = weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                weights.iter_mut().for_each(|w| *w = (*w - top).exp());
                let den = weights.iter().sum::<f64>();
                for (d, &g) in g.iter().enumerate() {
                    let num = (0..=t)
                        .map(|s| weights[s] * round(pv[s * kv_width + kh * D + d]))
                        .sum::<f64>();
                    let error = (f64::from(g) - num / den).abs();
                    assert!(
                        error <= 2e-5 * (1. + (num / den).abs()),
                        "token={t} head={h} dim={d} error={error}"
                    );
                    worst = worst.max(error);
                }
            }
            println!("rows={n} keys={} max_abs={worst:e}", start + n);
            start += n;
        }
        let (kr, vr) = (kc.read()?, vc.read()?);
        assert!(kr.iter().zip(&pk).all(|(&a, &b)| f64::from(a) == b));
        assert!(vr.iter().zip(&pv).all(|(&a, &b)| f64::from(a) == b));
        assert_eq!((kr.len(), vr.len()), (start * kv_width, start * kv_width));
        let route = device.bf16_route(false).unwrap();
        println!("{route}");
        let flash = chunks.iter().filter(|&&n| n >= 32).count();
        for expected in [
            format!("\"flash_bf16_dispatches\":{flash},"),
            "\"flash_bf16_declined\":0,".into(),
            "\"fp32_projections\":0,".into(),
            format!("\"post_qkv_dispatches\":{},", 3 * chunks.len()),
        ] {
            assert!(route.contains(&expected), "{expected} in {route}");
        }
        let dispatches = route
            .split("\"dispatches\":")
            .skip(1)
            .map(|s| s[..s.find(',').unwrap()].parse::<usize>().unwrap())
            .sum::<usize>();
        assert_eq!(dispatches, 3 * flash, "{route}");
    }
    Ok(())
}

#[test]
fn transformer_row_operations() -> Result<(), Error> {
    use tensil::{layer_norm_into, rms_norm_into, rope_in_place, softmax, topk_into};
    let mut out = [0., 0., 0., -99.];
    let before = ALLOCS.get();
    let row = [1_000_000., 1_000_000., 1_000_003.];
    layer_norm_into(&row, &[2., -1., 3.], &[4., 7., -2.], 2., &mut out)?;
    assert_eq!(out, [3., 7.5, 1., -99.]);
    assert!(layer_norm_into(&row, &row, &row[..1], 2., &mut out).is_err());
    assert!(layer_norm_into(&row, &row, &row, 0., &mut out).is_err());
    assert!(layer_norm_into(&row, &row, &row, 2., &mut out[..2]).is_err());
    assert_eq!(out, [3., 7.5, 1., -99.]);
    rms_norm_into(&[1., -2., 2.], &[2., 0.5, 3.], 1., &mut out)?;
    assert_eq!(out, [1., -0.5, 3., -99.]);
    rope_in_place(&mut out, &[[0., 1.], [-1., 0.]])?;
    assert_eq!(out, [-3., 0.5, 1., 99.]);
    let mut ids = [99; 3];
    let mut scores = [0.; 3];
    topk_into(&[998., -55., 1000., 999., 999.], &mut ids, &mut scores)?;
    assert_eq!(ids, [2, 3, 4]);
    softmax(&mut scores);
    let high = 1. / (1. + 2. / std::f32::consts::E);
    assert!(
        (scores[0] - high).abs() < 1e-6
            && (scores[1] - (1. - high) / 2.).abs() < 1e-6
            && scores[1] == scores[2]
    );
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

#[test]
fn interleaved_expert() -> Result<(), Error> {
    let up = Linear::from_rows(vec![[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])?;
    let down = Linear::from_rows(vec![[1., 0.], [0., 1.], [2., -0.5]])?;
    let x = up.input(1..=2);
    let p = up.forward(&x);
    let b1 = [0.5, -1., -2., 3.];
    let b2 = [0.25, -0.75, 0.5];
    let check = |i: usize, a: f32, b: f32, row: &[f32]| {
        let (a, b) = (f64::from(a) - i as f64, f64::from(b) + i as f64);
        let glu = |gate: f64, linear: f64| {
            let g = gate.min(7.);
            g / (1. + (-1.702 * g).exp()) * (1. + linear.clamp(-7., 7.))
        };
        let h = glu(a + 0.5, b - 1.);
        let j = glu(-a - 2., -b + 3.);
        for (v, want) in row.iter().zip([h + 0.25, j - 0.75, 2. * h - 0.5 * j + 0.5]) {
            assert!((f64::from(*v) - want).abs() < 2e-5);
        }
    };
    for &device in DEVICES {
        assert!(matches!(
            device.prepare_gpt_oss_expert(&p, &b1[..2], &down, &b2),
            Err(Error::Invalid(_))
        ));
        let mut expert = device.prepare_gpt_oss_expert(&p, &b1, &down, &b2)?;
        let mut input = device.buffer_for(&x)?;
        let mut output = expert.output_buffer()?;
        for (n, a, b) in [(2, 8.5, -11.), (1, -3.25, 4.5), (2, 1.5, 9.)] {
            let row = |i: usize| [a - i as f32, b + i as f32];
            let active = input.fill_rows(..n, |i, r| r.copy_from_slice(&row(i)))?;
            output.fill_rows(..2, |_, row| row.fill(-999.))?;
            let before = ALLOCS.get();
            let y = expert.run_into(x.bind(&active), &mut output)?;
            assert_eq!(ALLOCS.get(), before);
            for (i, row) in y.iter().enumerate() {
                check(i, a, b, row);
            }
            assert!(output.view(..2)?.as_flat()[n * 3..]
                .iter()
                .all(|&v| v == -999.));
            let rows: Vec<_> = (0..n).map(row).collect();
            let y = composed_expert(device, (&up, &b1), (&down, &b2), &rows)?;
            for (i, row) in y.chunks(3).enumerate() {
                check(i, a, b, row);
            }
        }
        for half in [0, 1] {
            let mut bias = b1;
            bias[half] = f32::NAN;
            let mut expert = device.prepare_gpt_oss_expert(&p, &bias, &down, &b2)?;
            let y = expert.run_into(x.bind(&input.view(..1)?), &mut output)?;
            assert!(y.as_flat()[0].is_nan());
            let y = composed_expert(device, (&up, &bias), (&down, &b2), &[[1.5, 9.]])?;
            assert!(y[0].is_nan());
        }
    }
    Ok(())
}

/// gpt-oss's expert written with public `Tensor` operations, as the README shows it.
fn composed_expert(
    device: Device,
    (up, b1): (&Linear, &[f32]),
    (down, b2): (&Linear, &[f32]),
    rows: &[[f32; 2]],
) -> Result<Vec<f32>, Error> {
    use tensil::{Dim, Input, Outputs, Tensor};
    let (k, h, width) = (2, b1.len() / 2, b2.len());
    let n = Dim::dynamic(1..=2)?;
    let x = Input::new((n, k))?;
    let pairs =
        (&Tensor::input(&x).project(up)? + &Tensor::constant([2 * h], b1)?)?.reshape((n, h, 2))?;
    let gate = pairs.narrow(2, 0, 1)?.clamp(f32::NEG_INFINITY, 7.)?;
    let linear = pairs.narrow(2, 1, 1)?.clamp(-7., 7.)?;
    let glu = (&gate * &(&gate * 1.702).sigmoid())?;
    let hidden = (&glu * &(&linear + &Tensor::constant([], &[1.])?)?)?.reshape((n, h))?;
    let mut outputs = Outputs::new();
    let y = outputs.request(&(&hidden.project(down)? + &Tensor::constant([width], b2)?)?);
    let mut ws = device.workspace()?;
    let plan = outputs.prepare(&mut ws)?;
    let (mut xb, mut yb) = (x.reserve(device)?, y.reserve(device)?);
    xb.fill([rows.len(), k], |i| rows.as_flattened()[i])?;
    plan.run(&mut ws, &xb, [y.bind(&mut yb)])?;
    Ok(yb.read()?.to_vec())
}

#[test]
fn expert_plans_reuse_workspace_across_batches_and_workers() -> Result<(), Error> {
    for &device in DEVICES {
        let run = |bias: f32| -> Result<(), Error> {
            let up = Linear::from_rows(vec![[1.], [0.]])?;
            let down = Linear::from_rows(vec![[1.]])?;
            let a = up.input(1..=2);
            let b = up.input(1..=2);
            let mut first =
                device.prepare_gpt_oss_expert_plan(&up.forward(&a), &[0., 0.], &down, &[bias])?;
            let mut second =
                device.prepare_gpt_oss_expert_plan(&up.forward(&b), &[0., 2.], &down, &[-bias])?;
            let mut ws = device.workspace()?;
            let mut x = device.reserve_io(2)?;
            let mut y = device.reserve_io(2)?;
            x.fill(2, |i| i as f32 + 1.)?;
            y.fill(2, |_| -99.)?;
            assert!(matches!(
                first.run_into(&mut ws, a.bind_io(&x)?, &mut y),
                Err(Error::Invalid(_))
            ));
            assert_eq!(y.read()?, &[-99.; 2]);
            first.reserve_workspace(&mut ws)?;
            let before = ALLOCS.get();
            for (other, rows) in [(false, 2), (true, 1), (false, 2)] {
                x.fill(rows, |i| i as f32 + 1.)?;
                let (plan, slot, scale, offset) = if other {
                    (&mut second, &b, 3., -bias)
                } else {
                    (&mut first, &a, 1., bias)
                };
                plan.run_into(&mut ws, slot.bind_io(&x)?, &mut y)?;
                let out = y.read()?;
                assert_eq!(out.len(), rows);
                for (i, &value) in out.iter().enumerate() {
                    let t = i as f64 + 1.;
                    let expected = scale * t / (1. + (-1.702 * t).exp()) + f64::from(offset);
                    assert!((f64::from(value) - expected).abs() < 2e-5);
                }
            }
            assert_eq!(ALLOCS.get(), before);
            Ok(())
        };
        std::thread::scope(|scope| {
            let a = scope.spawn(|| run(5.));
            let b = scope.spawn(|| run(-11.));
            a.join().unwrap()?;
            b.join().unwrap()
        })?;
    }
    Ok(())
}

#[test]
fn borrowed_matrix_product() -> Result<(), Error> {
    let mut out = [-99.; 9];
    let before = ALLOCS.get();
    let y = {
        let rows = [[1., 4.], [2., -1.], [3., 0.5]];
        let cols = [[2., -1., 4.], [0., 3., 2.], [-2., 1., 5.], [1., 0., -1.]];
        let a = TensorView::view_rows(&rows).transpose();
        let b = TensorView::view(cols.as_flattened(), [4, 3])?.transpose();
        assert_eq!(dot(&[1., 2., 3.], &cols[0])?, 12.);
        a.matmul_into(&b, &mut out)?
    };
    assert_eq!(y.shape(), [2, 4]);
    assert_eq!(y[[1, 0]], 11.);
    assert_eq!(ALLOCS.get(), before);
    assert_eq!(out, [12., 12., 15., -2., 11., -2., -6.5, 3.5, -99.]);
    let a = TensorView::view(&[1., 2.], [1, 2])?;
    let before = out;
    assert!(matches!(
        a.matmul_into(&a, &mut out),
        Err(Error::Invalid(_))
    ));
    assert_eq!(
        a.transpose().matmul_into(&a, &mut out[..3]).err(),
        Some(Error::Capacity {
            needed: 4,
            available: 3
        })
    );
    assert_eq!(out, before);
    assert!(dot(&[], &[1.]).is_err());
    assert!(TensorView::view(&[], [usize::MAX, 2]).is_err());
    let empty = TensorView::view(&[], [2, 0])?;
    empty.matmul_into(&empty.transpose(), &mut out)?;
    assert_eq!(out[..4], [0.; 4]);
    assert_eq!(
        TensorView::view(&[], [0, 2])?
            .matmul_into(&a.transpose(), &mut [])?
            .shape(),
        [0, 1]
    );
    Ok(())
}

#[test]
fn dense_projection_preserves_sum_order() -> Result<(), Error> {
    let weights: [[f32; 9]; 11] =
        std::array::from_fn(|j| [1e8, 1., -1e8, j as f32, 0., 0., 0., 0., 2.]);
    let inputs = [[1.; 9], [-2.; 9]];
    let layer = Linear::from_rows(weights.to_vec())?;
    let bits = weights
        .as_flattened()
        .iter()
        .map(|w| (w.to_bits() >> 16) as u16);
    let compact = Linear::dense_bf16([11, 9], bits.collect())?;
    let x = layer.input(1..=2);
    let mut plan = Device::Scalar.prepare(&layer.forward(&x))?;
    let mut bf16 = Device::Scalar.prepare(&compact.forward(&x))?;
    let mut input = Device::Scalar.buffer_for(&x)?;
    let rows = input.fill_rows(..2, |i, row| row.copy_from_slice(&inputs[i]))?;
    let mut out = plan.output_buffer()?;
    let mut compact_out = bf16.output_buffer()?;
    let mut storage = [-99.; 23];
    let before = ALLOCS.get();
    let prepared = plan.run_into(x.bind(&rows), &mut out)?;
    let projected = bf16.run_into(x.bind(&rows), &mut compact_out)?.as_tensor();
    let eager = TensorView::view_rows(&inputs)
        .matmul_into(&TensorView::view_rows(&weights).transpose(), &mut storage)?;
    assert_eq!(ALLOCS.get(), before);
    for (i, row) in prepared.iter().enumerate() {
        for (j, v) in row.iter().enumerate() {
            let expected = (j as f32 + 2.) * inputs[i][0];
            assert_eq!(v.to_bits(), expected.to_bits());
            assert_eq!(projected[[i, j]].to_bits(), expected.to_bits());
            assert_eq!(eager[[i, j]].to_bits(), expected.to_bits());
        }
    }
    assert_eq!(storage[22], -99.);
    Ok(())
}

#[test]
fn dense_bf16_matches_widened_weights() -> Result<(), Error> {
    #[cfg(tensil_metal)]
    let _route = ROUTE.lock().unwrap_or_else(|e| e.into_inner());
    assert!(Linear::dense_bf16([2, 3], vec![0; 5]).is_err());
    for &device in DEVICES {
        for [outputs, inputs] in [[67, 33], [64, 32]] {
            let bits: Vec<_> = (0..outputs * inputs)
                .map(|i| [0x3f81, 0xbf42, 0x4080, 0x8000, 0x3c01][(i * 7 + i / inputs) % 5])
                .collect();
            let wide = bits
                .iter()
                .map(|&w| f32::from_bits(u32::from(w) << 16))
                .collect();
            let bf16 = Linear::dense_bf16([outputs, inputs], bits)?;
            let fp32 = Linear::dense([outputs, inputs], wide)?;
            let x = bf16.input(1..=34);
            let skip = RowInput::matrix(1..=34, outputs)?;
            let mut ib = device.buffer_for(&x)?;
            let mut rb = device.buffer_for(&skip)?;
            let rows = ib.fill_rows(..33, |r, row| {
                for (i, x) in row.iter_mut().enumerate() {
                    *x = ((r * 11 + i * 3) % 31) as f32 / 16. - 1.;
                }
            })?;
            let residual = rb.fill_rows(..33, |_, row| row.fill(-0.5))?;
            let mut a = device.buffer_for(&skip)?;
            let mut b = device.buffer_for(&skip)?;
            for fused in [false, true] {
                let expr = |w: &Linear| {
                    let p = w.forward(&x);
                    if fused {
                        p.add(&skip).relu()
                    } else {
                        (&p).into()
                    }
                };
                let mut compact = device.prepare(expr(&bf16))?;
                let mut expanded = device.prepare(expr(&fp32))?;
                a.fill_rows(..34, |_, row| row.fill(-99.))?;
                let before = ALLOCS.get();
                let y = if fused {
                    compact.run_into((skip.bind(&residual), x.bind(&rows)), &mut a)?
                } else {
                    compact.run_into(x.bind(&rows), &mut a)?
                };
                let expected = if fused {
                    expanded.run_into((skip.bind(&residual), x.bind(&rows)), &mut b)?
                } else {
                    expanded.run_into(x.bind(&rows), &mut b)?
                };
                assert!(y
                    .as_flat()
                    .iter()
                    .map(|v| v.to_bits())
                    .eq(expected.as_flat().iter().map(|v| v.to_bits())));
                assert_eq!(ALLOCS.get(), before);
                assert!(a.view(..34)?.as_flat()[33 * outputs..]
                    .iter()
                    .all(|&v| v == -99.));
            }
        }
        let mut weights = vec![0; 128 * 32];
        for (c, row) in weights.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            row[c % 32] = 0x3f80;
            row[(c + 1) % 32] = (0x3f80 + ((c / 32) << 7)) as u16;
        }
        let w = Linear::dense_bf16([128, 32], weights)?;
        let x = w.input(1..=64);
        let mut input = device.buffer_for(&x)?;
        let mut plan = device.prepare(&w.forward(&x))?;
        let mut output = plan.output_buffer()?;
        let value = |r: usize, k: usize| 1. + (r * 32 + k + 1) as f32 / 65536.;
        for n in [32, 33, 64] {
            let rows = input.fill_rows(..n, |r, row| {
                for (k, v) in row.iter_mut().enumerate() {
                    *v = value(r, k);
                }
            })?;
            let y = plan.run_into(x.bind(&rows), &mut output)?;
            for (r, row) in y.as_flat().as_chunks::<128>().0.iter().enumerate() {
                for (c, &v) in row.iter().enumerate() {
                    let expected =
                        value(r, c % 32) + (1 << (c / 32)) as f32 * value(r, (c + 1) % 32);
                    assert_eq!(v, expected, "{device:?}: n={n} row={r} col={c}");
                }
            }
        }
        let mut weights = vec![0; 64 * 4096];
        for (c, row) in weights.as_chunks_mut::<4096>().0.iter_mut().enumerate() {
            row[c * 3] = 0xbf80;
            row[4095 - c] = 0x4000;
        }
        let w = Linear::dense_bf16([64, 4096], weights)?;
        let x = w.input(1..=2);
        let mut input = device.buffer_for(&x)?;
        let mut plan = device.prepare(&w.forward(&x))?;
        let mut output = plan.output_buffer()?;
        let value = |r: usize, k: usize| 1. + (r * 4096 + k) as f32 / 65536.;
        for n in [1, 2] {
            let rows = input.fill_rows(..n, |r, row| {
                for (k, v) in row.iter_mut().enumerate() {
                    *v = value(r, k);
                }
            })?;
            let y = plan.run_into(x.bind(&rows), &mut output)?;
            for (r, row) in y.as_flat().as_chunks::<64>().0.iter().enumerate() {
                for (c, &v) in row.iter().enumerate() {
                    assert_eq!(v, 2. * value(r, 4095 - c) - value(r, c * 3));
                }
            }
        }
    }
    Ok(())
}

#[cfg(tensil_metal)]
#[test]
fn dense_bf16_contraction_replays_live_rows() -> Result<(), Error> {
    check_bf16_live_rows(8960, 1536, 3, &[32, 33, 512, 1])
}

#[cfg(tensil_metal)]
#[test]
fn dense_bf16_expansion_replays_512_rows() -> Result<(), Error> {
    check_bf16_expansion_columns(&[512])
}

#[cfg(tensil_metal)]
#[test]
fn dense_bf16_expansion_preserves_p32_columns() -> Result<(), Error> {
    check_bf16_expansion_columns(&[32, 31, 33])
}

#[cfg(tensil_metal)]
#[test]
fn dense_bf16_expansion_preserves_decode_columns() -> Result<(), Error> {
    check_bf16_expansion_columns(&[1])
}

#[cfg(tensil_metal)]
fn check_bf16_expansion_columns(counts: &[usize]) -> Result<(), Error> {
    let _route = ROUTE.lock().unwrap_or_else(|e| e.into_inner());
    const INPUTS: usize = 1536;
    const OUTPUTS: usize = 8960;
    let mut weights = vec![0; OUTPUTS * INPUTS];
    for (c, row) in weights.chunks_exact_mut(INPUTS).enumerate() {
        row[c % (INPUTS - 1)] = 0x3f80;
        row[INPUTS - 1] = (((c / (INPUTS - 1)) as f32).to_bits() >> 16) as u16;
    }
    let layer = Linear::dense_bf16([OUTPUTS, INPUTS], weights)?;
    let cap = *counts.iter().max().unwrap();
    let x = layer.input(1..=cap);
    let mut plan = Device::Metal.prepare(&layer.forward(&x))?;
    let mut input = Device::Metal.buffer_for(&x)?;
    let mut output = plan.output_buffer()?;
    for &n in counts {
        output.fill_rows(..cap, |_, row| row.fill(-99.))?;
        let rows = input.fill_rows(..n, |r, row| {
            for (k, v) in row.iter_mut().enumerate() {
                *v = (r * OUTPUTS + k + 1) as f32;
            }
            row[INPUTS - 1] = (INPUTS - 1) as f32;
        })?;
        let before = ALLOCS.get();
        let y = plan.run_into(x.bind(&rows), &mut output)?;
        assert_eq!(ALLOCS.get(), before);
        assert_eq!(y.as_flat().len(), n * OUTPUTS);
        for (i, &v) in y.as_flat().iter().enumerate() {
            assert_eq!(v, (i + 1) as f32, "n={n} output {i}");
        }
        assert!(output.view(..cap)?.as_flat()[n * OUTPUTS..]
            .iter()
            .all(|&v| v == -99.));
    }
    Ok(())
}

#[cfg(tensil_metal)]
#[test]
fn dense_bf16_projection_replays_live_rows() -> Result<(), Error> {
    check_bf16_live_rows(1536, 256, 1, &[32, 160, 192, 416, 448, 512, 33, 1])?;
    check_bf16_live_rows(1536, 1536, 1, &[32, 192, 224, 512, 33, 1])
}

#[cfg(tensil_metal)]
fn check_bf16_live_rows(
    inputs: usize,
    outputs: usize,
    stride: usize,
    counts: &[usize],
) -> Result<(), Error> {
    let _route = ROUTE.lock().unwrap_or_else(|e| e.into_inner());
    let mut weights = vec![0; outputs * inputs];
    for (c, row) in weights.chunks_exact_mut(inputs).enumerate() {
        row[c * stride] = 0xbf80;
        row[inputs - 1 - c] = 0x4000;
    }
    let layer = Linear::dense_bf16([outputs, inputs], weights)?;
    let x = layer.input(1..=512);
    let mut input = Device::Metal.buffer_for(&x)?;
    let mut plan = Device::Metal.prepare(&layer.forward(&x))?;
    let mut output = plan.output_buffer()?;
    for &n in counts {
        output.fill_rows(..512, |_, row| row.fill(-99.))?;
        let rows = input.fill_rows(..n, |r, row| {
            for (k, v) in row.iter_mut().enumerate() {
                *v = (r * 16384 + k) as f32;
            }
        })?;
        let y = plan.run_into(x.bind(&rows), &mut output)?;
        assert_eq!(y.as_flat().len(), n * outputs);
        for (r, row) in y.as_flat().chunks_exact(outputs).enumerate() {
            for (c, &v) in row.iter().enumerate() {
                let expected = (r * 16384 + 2 * (inputs - 1)) as f32 - ((stride + 2) * c) as f32;
                assert_eq!(v, expected, "outputs={outputs} n={n} row={r} col={c}");
            }
        }
        assert!(output.view(..512)?.as_flat()[n * outputs..]
            .iter()
            .all(|&v| v == -99.));
    }
    Ok(())
}

#[test]
fn prepared_residual() -> Result<(), Error> {
    for &device in DEVICES {
        check(device)?;
        let (x, mut block) = {
            let square = Linear::from_rows(vec![[0., 2.], [-1., 0.]])?;
            let x = square.input(1..=4);
            let block = device.prepare(square.forward(&x).add(&x).relu())?;
            (x, block)
        };
        let mut input = device.buffer_for(&x)?;
        let mut out = block.output_buffer()?;
        let a = input.fill_rows(..1, |_, r| r.copy_from_slice(&[-3., 2.]))?;
        let before = ALLOCS.get();
        let y = block.run_into(x.bind(&a), &mut out)?.as_tensor();
        assert_eq!(ALLOCS.get(), before);
        assert_eq!(y.shape(), [1, 2]);
        assert_eq!([y[[0, 0]], y[[0, 1]]], [1., 5.]);
        assert!(block.run_into((x.bind(&a), x.bind(&a)), &mut out).is_err());
    }
    Ok(())
}

#[cfg(tensil_cuda)]
#[test]
#[ignore = "requires a physical CUDA device"]
fn cuda_projection() -> Result<(), Error> {
    let device = Device::Cuda;
    check(device)?;
    let down = Linear::dense_bf16([2, 3], vec![0x4000, 0xbf80, 0x4040, 0xbf80, 0x4080, 0x3f80])?;
    let up = Linear::from_rows(vec![[3., -2.]])?;
    let x = down.input(1..=4);
    let h = RowInput::matrix(1..=4, 2)?;
    let mut a = device.prepare(&down.forward(&x))?;
    let mut b = device.prepare(&up.forward(&h))?;
    let mut input = device.buffer_for(&x)?;
    let mut mid = a.output_buffer()?;
    let mut out = b.output_buffer()?;
    let foreign = Device::Scalar.buffer_for(&x)?;
    std::thread::spawn(move || -> Result<(), Error> {
        mid.fill_rows(..4, |i, r| {
            r.copy_from_slice(&[10. + i as f32, 20. + i as f32])
        })?;
        let xs = input.fill_rows(..2, |i, r| {
            r.copy_from_slice(&[[1., 2., -1.], [-2., 0., 3.]][i])
        })?;
        let before = ALLOCS.get();
        let ys = a.run_into(x.bind(&xs), &mut mid)?;
        assert_eq!(ys.as_tensor()[[1, 0]], 5.);
        assert_eq!(b.run_into(h.bind(&ys), &mut out)?.as_flat(), &[-21., 5.]);
        assert_eq!(
            b.run_into(h.bind(&mid.view(..4)?), &mut out)?.as_flat(),
            &[-21., 5., -8., -7.]
        );
        assert_eq!(ALLOCS.get(), before);
        // Leave a valid device prefix, then unwind after changing the first host row.
        a.run_into(x.bind(&xs), &mut mid)?;
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = mid.fill_rows(..2, |_, r| {
                r.copy_from_slice(&[7., 1.]);
                panic!("interrupted fill")
            });
        }))
        .is_err());
        assert_eq!(
            b.run_into(h.bind(&mid.view(..2)?), &mut out)?.as_flat(),
            &[19., 5.]
        );
        assert!(matches!(
            a.run_into(x.bind(&foreign.view(..2)?), &mut mid),
            Err(Error::Invalid(_))
        ));
        assert_eq!(
            mid.view(..4)?.as_flat(),
            &[7., 1., 5., 5., 12., 22., 13., 23.]
        );
        Ok(())
    })
    .join()
    .unwrap()?;
    Ok(())
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn prepared_worker() -> Result<(), Error> {
    for &device in DEVICES {
        let (x, projection) = {
            let layer = Linear::from_rows(vec![[2., -1., 3.], [-1., 4., 1.]])?;
            let x = layer.input(1..=4);
            let projection = layer.forward(&x);
            (x, projection)
        };
        let mut block = device.prepare(&projection)?;
        drop(projection);
        let mut input = device.buffer_for(&x)?;
        let mut out = block.output_buffer()?;

        std::thread::spawn(move || -> Result<(), Error> {
            let rows = input.fill_rows(..2, |i, row| {
                row.copy_from_slice(&[[1., 2., -1.], [-2., 0., 3.]][i])
            })?;
            let before = ALLOCS.get();
            let result = block.run_into(x.bind(&rows), &mut out)?;
            assert_eq!(ALLOCS.get(), before);
            assert_eq!(result.as_tensor().shape(), [2, 2]);
            assert_eq!(result.as_flat(), &[-3., 6., 5., 5.]);
            Ok(())
        })
        .join()
        .expect("worker panicked")?;
    }
    Ok(())
}

#[cfg(tensil_cuda)]
const GPU: Device = Device::Cuda;
#[cfg(tensil_metal)]
const GPU: Device = Device::Metal;

#[cfg(any(tensil_cuda, tensil_metal))]
fn check_gpu_rounding(layer: &Linear, outputs: usize) -> Result<(), Error> {
    let x = layer.input(1..=3);
    let h = layer.forward(&x);
    let r = RowInput::matrix(1..=3, outputs)?;
    let run = |device: Device, fused: bool| -> Result<Vec<u32>, Error> {
        let mut block = device.prepare(if fused { h.add(&r).relu() } else { (&h).into() })?;
        let mut out = block.output_buffer()?;
        let mut input = device.buffer_for(&x)?;
        let input = input.fill_rows(..2, |i, row| {
            for (k, v) in row.iter_mut().enumerate() {
                *v = (((k * 73 + i * 31) % 197) as f32 - 99.) / 17.;
            }
        })?;
        let mut skip = device.buffer_for(&r)?;
        let skip = skip.fill_rows(..2, |i, row| {
            for (j, v) in row.iter_mut().enumerate() {
                *v = (((j * 13 + i * 3) % 67) as f32 - 33.) / 11.;
            }
        })?;
        out.fill_rows(..3, |_, row| row.fill(-63.))?;
        let before = ALLOCS.get();
        let result = if fused {
            block.run_into((r.bind(&skip), x.bind(&input)), &mut out)?
        } else {
            block.run_into(x.bind(&input), &mut out)?
        };
        assert_eq!(ALLOCS.get(), before);
        let bits = result.as_flat().iter().map(|v| v.to_bits()).collect();
        assert!(out
            .view(..3)?
            .iter()
            .last()
            .unwrap()
            .iter()
            .all(|&v| v == -63.));
        Ok(bits)
    };
    for fused in [false, true] {
        let expected = run(Device::Scalar, fused)?;
        let actual = run(GPU, fused)?;
        assert_eq!(actual.len(), expected.len());
        for (i, (got, want)) in actual.iter().zip(expected).enumerate() {
            if f32::from_bits(want).is_nan() {
                assert!(f32::from_bits(*got).is_nan(), "output {i}, fused={fused}");
            } else {
                assert_eq!(*got, want, "output {i}, fused={fused}");
            }
        }
    }
    Ok(())
}

#[test]
fn signed_integer_projections() -> Result<(), Error> {
    check_signed_integers(Device::Scalar)
}

#[cfg(any(tensil_cuda, tensil_metal))]
#[test]
#[cfg_attr(tensil_cuda, ignore = "requires a physical CUDA device")]
fn gpu_signed_integers() -> Result<(), Error> {
    check_signed_integers(GPU)?;
    for bits in 2..=8u8 {
        for inputs in [1, 8, 257] {
            let outputs = 67;
            let bytes = (inputs * usize::from(bits)).div_ceil(8) * outputs;
            let codes = (0..bytes).map(|i| (i * 79 + i / 13) as u8).collect();
            let scales = (0..outputs).map(|j| (j + 1) as f32 / 29.).collect();
            let layer = Linear::from(PackedInt::from_parts(
                [outputs, inputs],
                bits,
                codes,
                scales,
            )?);
            check_gpu_rounding(&layer, outputs)?;
        }
    }
    #[cfg(tensil_metal)]
    for (s, supported) in [
        (f32::MIN_POSITIVE, true),
        (f32::from_bits(1), false),
        (f32::MAX / 8., true),
        (f32::MAX, false),
    ] {
        let layer = Linear::from(PackedInt::from_parts([1, 1], 4, vec![8], vec![s])?);
        let plan = GPU.prepare(&layer.forward(&layer.input(1..=1)));
        if supported {
            plan?;
        } else {
            assert!(matches!(plan, Err(Error::Unsupported(_))));
        }
    }
    Ok(())
}

fn check_signed_integers(device: Device) -> Result<(), Error> {
    let rows: &[&[u8]] = &[
        &[0x36, 0x7d, 0x01],
        &[0xdc, 0x91, 0x7e, 0x01],
        &[0x78, 0x0f, 0x91, 0x7f, 0x01],
        &[0xf0, 0x7d, 0x10, 0xe2, 0x7f, 0x01],
        &[0xe0, 0xf7, 0x03, 0x41, 0xf8, 0x7f, 0x01],
        &[0xc0, 0xdf, 0x1f, 0x10, 0x08, 0xfe, 0x7f, 0x01],
        &[0x80, 0x7f, 0xff, 0x00, 0x01, 0x81, 0xff, 0x7f, 0x01],
    ];
    for (i, &row) in rows.iter().enumerate() {
        let bits = 2 + i as u8;
        let mut bytes = row.repeat(2);
        if bits < 8 {
            bytes[row.len() - 1] |= u8::MAX << bits;
        }
        let layer = Linear::from(PackedInt::from_parts([2, 9], bits, bytes, vec![0.25, 0.1])?);
        let x = layer.input(1..=10);
        let h = layer.forward(&x);
        let mut p = device.prepare(&h)?;
        let mut a = device.buffer_for(&x)?;
        let mut out = p.output_buffer()?;
        out.fill_rows(..10, |_, r| r.fill(-123.))?;
        let activation = 1.62;
        let basis = a.fill_rows(..9, |k, r| {
            r.fill(0.);
            r[k] = activation;
        })?;
        let bound = (1 << (bits - 1)) as f32;
        let expected = [
            -bound,
            bound - 1.,
            -1.,
            0.,
            1.,
            1. - bound,
            -1.,
            bound - 1.,
            1.,
        ];
        let before = ALLOCS.get();
        let y = p.run_into(x.bind(&basis), &mut out)?;
        for (row, q) in y.iter().zip(expected) {
            assert_eq!(
                row,
                [(q * 0.25) * activation, (q * 0.1) * activation],
                "{bits}-bit"
            );
        }
        assert_eq!(ALLOCS.get(), before);
        assert_eq!(&out.view(..10)?.as_flat()[18..], &[-123.; 2]);
    }

    let layer = Linear::from(PackedInt::from_parts(
        [1, 5],
        4,
        vec![0x11, 0x1f, 0x81],
        vec![1.],
    )?);
    let x = layer.input(1..=1);
    let mut plan = device.prepare(&layer.forward(&x))?;
    let mut input = device.buffer_for(&x)?;
    let mut out = plan.output_buffer()?;
    let row = input.fill_rows(..1, |_, row| row.copy_from_slice(&[1e8, 1., 1e8, 1., 1.]))?;
    assert_eq!(plan.run_into(x.bind(&row), &mut out)?.as_flat(), &[2.]);
    Ok(())
}

#[test]
fn symmetric_integer_quantization() -> Result<(), Error> {
    // Scale 2: ties at -1.5, -0.5 and +2.5 produce codes -2, 0 and +2.
    let weights = PackedInt::quantize([2, 4], 3, &[-3., -1., 5., 6., 0., 0., 0., 0.])?;
    assert_eq!(weights.parts(), (&[0x86, 0x06, 0, 0][..], &[2., 1.][..]));
    for bits in 2..=8 {
        let w = PackedInt::quantize([2, 1], bits, &[f32::from_bits(1), f32::MAX])?;
        let (codes, scales) = w.parts();
        assert_eq!(f32::from(codes[0]) * scales[0], f32::from_bits(1));
        assert!((f32::from(codes[1]) * scales[1]).is_finite());
    }
    for scale in [0., -1., f32::INFINITY, f32::NAN] {
        assert!(PackedInt::from_parts([1, 3], 3, vec![0xdc, 0xff], vec![scale]).is_err());
    }
    for (shape, bits, bytes, scales) in [
        ([1, 3], 3, 1, 1),
        ([2, 3], 3, 4, 1),
        ([1, 3], 1, 1, 1),
        ([1, 1], 9, 2, 1),
        ([usize::MAX, 8], 4, 0, 0),
        ([1, usize::MAX], 7, 0, 1),
    ] {
        assert!(PackedInt::from_parts(shape, bits, vec![0; bytes], vec![1.; scales]).is_err());
    }
    assert!(PackedInt::quantize([1, 1], 4, &[f32::NAN]).is_err());
    Ok(())
}

#[test]
fn indexed_projection_preserves_route_order_and_packed_weights() -> Result<(), Error> {
    use tensil::IndexedLinear;
    let a = Linear::from_rows(vec![[1., -1., 2.], [0., 3., -2.]])?;
    let b = Linear::from(PackedInt::from_parts(
        [2, 3],
        4,
        vec![0x02, 0x0f, 0x2e, 0x01],
        vec![1., 0.5],
    )?);
    let mut bank = IndexedLinear::prepare(vec![a, b])?;
    let ids = TensorView::from_slice(&[1, 0, 0, 1, 1, 0], [3, 2])?.transpose();
    let tokens =
        TensorView::view(&[2., 3., 4., -1., 2., 3.], [2, 1, 3])?.broadcast_to([2, 3, 3])?;
    let mut out = [-99.; 13];
    let before = ALLOCS.get();
    let y = bank.run_into(&tokens, &ids, &mut out)?;
    assert_eq!(y.shape(), [2, 3, 2]);
    assert_eq!(
        out,
        [0., 3., 7., 1., 0., 3., 3., 0., -5., 4.5, 3., 0., -99.]
    );
    let routes = TensorView::view(&[1., 2., 0., 3., -2., 4.], [1, 3, 2])?.permute([0, 2, 1])?;
    let ids = TensorView::from_slice(&[1, 0], [1, 2])?;
    bank.run_into(&routes, &ids, &mut out)?;
    assert_eq!(out[..4], [4., -2., 7., 1.]);
    let saved = out;
    let invalid = TensorView::from_slice(&[1, 2], [1, 2])?;
    assert!(bank.run_into(&routes, &invalid, &mut out).is_err());
    assert!(bank.run_into(&routes, &ids, &mut out[..3]).is_err());
    assert_eq!(out, saved);
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

#[test]
fn gather_weight_rows_decodes_without_projecting() -> Result<(), Error> {
    let dense = Linear::from_rows(vec![[3., -0.], [8., -4.]])?;
    let bf16 = Linear::dense_bf16([2, 2], vec![0x4040, 0x8000, 0x4100, 0xc080])?;
    for w in [dense, bf16] {
        let mut out = [99.; 7];
        let before = ALLOCS.get();
        assert!(w.gather_rows_into(&[0, 2], &mut out).is_err());
        assert!(w.gather_rows_into(&[1, 0], &mut out[..3]).is_err());
        assert_eq!(out, [99.; 7]);
        assert_eq!(w.gather_rows_into(&[1, 0, 1], &mut out)?.shape(), [3, 2]);
        assert_eq!(
            out.map(f32::to_bits),
            [8., -4., 3., -0., 8., -4., 99.].map(f32::to_bits)
        );
        assert_eq!(ALLOCS.get(), before);
    }
    let codes = [0xb8; 32];
    let mx = Linear::from(tensil::MxFp4::from_parts(
        [2, 32],
        codes.to_vec(),
        vec![126, 129],
    )?);
    let nv = Linear::from(NvFp4::from_parts(
        [2, 32],
        codes.to_vec(),
        vec![0x38, 0x38, 0x48, 0x28],
        0.5,
    )?);
    let mut out = [99.; 33];
    for (w, halves) in [(mx, [-6., -6.]), (nv, [-3., -0.1875])] {
        w.gather_rows_into(&[1], &mut out)?;
        for (i, pair) in out[..32].as_chunks::<2>().0.iter().enumerate() {
            assert_eq!(
                pair.map(f32::to_bits),
                [(-0f32).to_bits(), f32::to_bits(halves[i / 8])]
            );
        }
        assert_eq!(out[32], 99.);
    }
    for bits in 2..=8 {
        let q = f32::from((1i16 << (bits - 1)) - 1);
        let x = [0., q * 0.25, -0.25, -q * 0.25, 0.25];
        let encoded = PackedInt::quantize([1, 5], bits, &x)?;
        let original = encoded.parts().0.to_vec();
        Linear::from(encoded).gather_rows_into(&[0], &mut out)?;
        assert_eq!(out[..5], x);
        let again = PackedInt::quantize([1, 5], bits, &out[..5])?;
        assert_eq!(again.parts(), (original.as_slice(), &[0.25][..]));
    }
    Ok(())
}

#[test]
fn nvfp4_scales_follow_sixteen_weights() -> Result<(), Error> {
    check_nv_scales(Device::Scalar)
}

#[cfg(any(tensil_cuda, tensil_metal))]
#[test]
#[cfg_attr(tensil_cuda, ignore = "requires a physical CUDA device")]
fn gpu_nvfp4() -> Result<(), Error> {
    #[cfg(tensil_cuda)]
    {
        let (n, k) = (256, 1536);
        let bf = Linear::dense_bf16([n, k], vec![0x3f80; n * k])?;
        let nv = Linear::from(NvFp4::from_parts(
            [n, k],
            vec![0x22; n * k / 2],
            vec![0x38; n * k / 16],
            2.,
        )?);
        let mut ws = GPU.workspace()?;
        let x = bf.input(1..=512);
        let mut b = GPU.prepare_projection(&bf.forward(&x))?;
        b.reserve_workspace(&mut ws)?;
        let mut input = GPU.reserve_io(512 * k)?;
        input.fill(
            512 * k,
            |i| if i % k == 0 { (1 + i / k) as f32 } else { 0. },
        )?;
        let mut out = GPU.reserve_io(512 * n)?;
        for (p, scale) in [
            (&mut b, 1.),
            (&mut GPU.prepare_projection(&nv.forward(&x))?, 2.),
        ] {
            p.run_into(&mut ws, x.bind_io(&input)?, &mut out)?;
            for (i, v) in out.read()?.iter().enumerate() {
                assert_eq!(*v, (1 + i / n) as f32 * scale);
            }
        }
    }
    check_nv_scales(GPU)?;
    let used_scale = Linear::from(NvFp4::from_parts(
        [1, 16],
        vec![0x44; 8],
        vec![0x7e],
        3.3e-39,
    )?);
    GPU.prepare(&used_scale.forward(&used_scale.input(1..=1)))?;
    let codes = [0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe].repeat(127 * 3);
    let scales: Vec<_> = (0..127)
        .flat_map(|s| [s, (s + 11) % 127, 126 - s])
        .collect();
    for tensor_scale in [0.0137, 3.3e-39, -0., 1e36] {
        let layer = Linear::from(NvFp4::from_parts(
            [127, 48],
            codes.clone(),
            scales.clone(),
            tensor_scale,
        )?);
        #[cfg(tensil_metal)]
        if tensor_scale == 3.3e-39 || tensor_scale == 1e36 {
            assert!(matches!(
                GPU.prepare(&layer.forward(&layer.input(1..=1))),
                Err(Error::Unsupported(_))
            ));
            continue;
        }
        check_gpu_rounding(&layer, 127)?;
        if tensor_scale == 1e36 {
            continue;
        }
        let x = layer.input(1..=16);
        let mut block = GPU.prepare(&layer.forward(&x))?;
        let mut input = GPU.buffer_for(&x)?;
        let mut out = block.output_buffer()?;
        let rows = input.fill_rows(..16, |i, row| row[i] = 1.)?;
        for (i, row) in block.run_into(x.bind(&rows), &mut out)?.iter().enumerate() {
            let mag = [0., 0.5, 1., 1.5, 2., 3., 4., 6.][i % 8];
            let value = if i < 8 { mag } else { -mag };
            for (s, got) in row.iter().enumerate() {
                let frac = (s % 8) as f32 / 8.;
                let scale = if s < 8 {
                    frac / 64.
                } else {
                    (1. + frac) * 2f32.powi((s / 8) as i32 - 7)
                };
                let want = 0. + value * (scale * tensor_scale);
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "code {i}, scale {s}, tensor {tensor_scale}"
                );
            }
        }
    }
    Ok(())
}

fn check_nv_scales(device: Device) -> Result<(), Error> {
    let codes = [0xe3u8, 0x95, 0xd1, 0x2f]
        .map(|pair| [pair; 8])
        .as_flattened()
        .to_vec();
    let layer = Linear::from(NvFp4::from_parts(
        [2, 32],
        codes,
        vec![1, 0x3b, 0, 0x7e],
        0.1,
    )?);
    let x = layer.input(1..=4);
    let h = layer.forward(&x);
    let mut plan = device.prepare(&h)?;
    let mut input = device.buffer_for(&x)?;
    let mut out = plan.output_buffer()?;
    out.fill_rows(..4, |_, r| r.fill(-17.))?;
    let a = input.fill_rows(..3, |i, r| {
        r.fill(0.);
        r[15 + i] = 1.;
    })?;
    let before = ALLOCS.get();
    let y = plan.run_into(x.bind(&a), &mut out)?;
    assert_eq!(ALLOCS.get(), before);
    // 3 * (1.375 * 0.1f32) rounds one ULP above (3 * 1.375) * 0.1f32.
    assert_eq!(
        y.as_flat(),
        &[
            -0.00078125,
            0.,
            f32::from_bits(0x3ed33334),
            -268.8,
            -0.06875,
            44.8
        ]
    );
    assert_eq!(&out.view(..4)?.as_flat()[6..], &[-17.; 2]);
    for (s, g) in [(0x7f, 1.), (0x81, 1.), (0, f32::NAN), (0, -1.)] {
        assert!(NvFp4::from_parts([1, 16], vec![0; 8], vec![s], g).is_err());
    }
    assert!(NvFp4::from_parts([1, 32], vec![0; 16], vec![0], 1.).is_err());
    Ok(())
}

#[test]
fn rectangular_projection_preserves_inactive_rows() -> Result<(), Error> {
    let weight = |j: usize, k: usize| ((11 * j + 5 * k + j * k) % 37) as i32 - 18;
    let layer = Linear::dense(
        [128, 96],
        (0..128 * 96)
            .map(|i| weight(i / 96, i % 96) as f32)
            .collect(),
    )?;
    let x = layer.input(1..=66);
    let h = layer.forward(&x);
    let r = RowInput::matrix(1..=66, 128)?;
    for &device in DEVICES {
        let mut raw = device.prepare(&h)?;
        let mut fused = device.prepare(h.add(&r).relu())?;
        let mut input = device.buffer_for(&x)?;
        let mut skip = device.buffer_for(&r)?;
        let mut out = raw.output_buffer()?;
        for n in [1, 4, 31, 32, 39, 65, 33] {
            let a = input.fill_rows(..n, |i, row| {
                row.fill(0.);
                row[i % 32] = 1.25;
                row[95 - i % 64] = -0.5;
            })?;
            let b = skip.fill_rows(..n, |i, row| {
                for (j, v) in row.iter_mut().enumerate() {
                    *v = (i % 7) as f32 - (j % 11) as f32;
                }
            })?;
            for add in [false, true] {
                out.fill_rows(..66, |_, row| row.fill(-99.))?;
                let before = ALLOCS.get();
                let y = if add {
                    fused.run_into((r.bind(&b), x.bind(&a)), &mut out)?
                } else {
                    raw.run_into(x.bind(&a), &mut out)?
                };
                assert_eq!(ALLOCS.get(), before);
                for (i, row) in y.iter().enumerate() {
                    for (j, &v) in row.iter().enumerate() {
                        let dot = (5 * weight(j, i % 32) - 2 * weight(j, 95 - i % 64)) as f32 / 4.;
                        let want = if add {
                            (dot + (i % 7) as f32 - (j % 11) as f32).max(0.)
                        } else {
                            dot
                        };
                        assert_eq!(v, want, "{device:?} n={n}, [{i},{j}], fused={add}");
                    }
                }
                assert!(out.view(..66)?.as_flat()[n * 128..]
                    .iter()
                    .all(|&v| v == -99.));
            }
        }
    }
    Ok(())
}
