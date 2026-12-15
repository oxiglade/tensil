#![cfg(all(feature = "metal", target_os = "macos"))]

use tensil::{Device, Dim, Input, Outputs, Tensor};

fn sample(i: usize, salt: u32) -> f32 {
    let x = (i as u32 ^ salt).wrapping_mul(0x9e3779b1);
    let x = (x ^ (x >> 16)).wrapping_mul(0x85ebca6b);
    ((x >> 20) & 4095) as f32 / 1024. - 2.
}

fn flash_runs() -> usize {
    let route = Device::Metal.bf16_route(true).unwrap_or_default();
    let name = "\"flash_f32_dispatches\":";
    let Some(at) = route.find(name).map(|at| at + name.len()) else {
        return 0;
    };
    let digits = route[at..].find(|c: char| !c.is_ascii_digit()).unwrap();
    route[at..at + digits].parse().unwrap()
}

// TENSIL_PREFILL_ATTN is read once per process, so this binary holds only this test, which sets it
// and clears TENSIL_FP32_ATTN, whose attn_f32 would take the flash site,
// and the m1 route when no route is set, whose Apple7 families keep flash_f32 on GPUs that report none.
// Fresh and appended prefill, including 40 rows after 5 keys, must match the route that observes the
// probabilities, which keeps the unfused stages. Then 32 fresh rows and 64 appended after them must give
// NaN in a row whose V holds a non-finite value at a key it cannot see, inside its block's last tile or
// past it, including key 64, the first past the appended run's first block.
#[test]
fn flash_prefill_matches_reference() -> Result<(), tensil::Error> {
    std::env::set_var("TENSIL_PREFILL_ATTN", "flash");
    std::env::remove_var("TENSIL_FP32_ATTN");
    if std::env::var_os("TENSIL_METAL_ROUTE").is_none() {
        std::env::set_var("TENSIL_METAL_ROUTE", "m1");
    }
    let device = Device::Metal;
    for chunks in [&[512][..], &[64, 448], &[32, 96, 64], &[5, 40]] {
        let cap = chunks.iter().sum::<usize>();
        let (rows, keys) = (Dim::dynamic(1..=cap)?, Dim::dynamic(1..=cap)?);
        let (x, k, v) = (
            Input::new((rows, 1536))?,
            Input::new((rows, 256))?,
            Input::new((rows, 256))?,
        );
        let run = |observe: bool| -> Result<Vec<f32>, tensil::Error> {
            let mut ws = device.workspace()?;
            let mut outputs = Outputs::new();
            let (kc, ko) = Tensor::input(&k).append_rows(keys, &mut outputs)?;
            let (vc, vo) = Tensor::input(&v).append_rows(keys, &mut outputs)?;
            let q = (&Tensor::input(&x) * 1.)
                .reshape((rows, 2, 6, 128))?
                .permute([1, 2, 0, 3])?;
            let kt = kc
                .reshape((keys, 2, 1, 128))?
                .move_axis(0, 2)?
                .swap_axes(2, 3)?;
            let vt = vc.reshape((keys, 2, 1, 128))?.permute([1, 2, 0, 3])?;
            let p = (&q.matmul(&kt)? * 0.125).mask_causal()?.softmax(3)?;
            let y = outputs.request(
                &p.matmul(&vt)?
                    .permute([2, 0, 1, 3])?
                    .reshape((rows, 1536))?,
            );
            let po = observe.then(|| outputs.request(&p));
            let plan = outputs.prepare(&mut ws)?;
            let (mut xb, mut kb, mut vb) =
                (x.reserve(device)?, k.reserve(device)?, v.reserve(device)?);
            let (mut kcb, mut vcb, mut out) =
                (ko.reserve(device)?, vo.reserve(device)?, y.reserve(device)?);
            let mut pb = po.as_ref().map(|p| p.reserve(device)).transpose()?;
            let (mut result, mut cursor) = (Vec::new(), 0);
            for &n in chunks {
                xb.fill([n, 1536], |i| sample(cursor * 1536 + i, 21))?;
                kb.fill([n, 256], |i| sample(cursor * 256 + i, 17))?;
                vb.fill([n, 256], |i| sample(cursor * 256 + i, 93))?;
                let args = [x.bind(&xb), k.bind(&kb), v.bind(&vb)];
                let [kk, vv, yy] = [ko.bind(&mut kcb), vo.bind(&mut vcb), y.bind(&mut out)];
                match (&po, &mut pb) {
                    (Some(po), Some(pb)) => plan.run(&mut ws, args, [kk, vv, yy, po.bind(pb)])?,
                    _ => plan.run(&mut ws, args, [kk, vv, yy])?,
                }
                cursor += n;
                result.extend_from_slice(out.read()?);
            }
            Ok(result)
        };
        flash_runs();
        let actual = run(false)?;
        let flash = chunks.iter().filter(|&&n| n >= 32).count();
        assert_eq!(flash_runs(), flash, "{chunks:?}");
        let reference = run(true)?;
        assert_eq!(flash_runs(), 0, "{chunks:?}");
        for (i, (&a, &b)) in actual.iter().zip(&reference).enumerate() {
            assert!((a - b).abs() <= 1e-5, "{chunks:?} {i}: {a} vs {b}");
        }
    }

    const N: usize = 96;
    let (rows, keys) = (Dim::dynamic(1..=64)?, Dim::dynamic(1..=N)?);
    let mut ws = device.workspace()?;
    let (q, k, v) = (
        Input::new((rows, 1536))?,
        Input::new((rows, 256))?,
        Input::new((rows, 256))?,
    );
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
    let (mut kb_out, mut vb_out, mut out) =
        (ko.reserve(device)?, vo.reserve(device)?, y.reserve(device)?);
    let fault = |col: usize| match col % 4 {
        0 => f32::INFINITY,
        1 => f32::NEG_INFINITY,
        2 => f32::NAN,
        _ => 1.,
    };
    let last_of = |col: usize| (col / 4 + 1) * 7 % N;
    for (cursor, n) in [(0, 32), (32, 64)] {
        qb.fill([n, 1536], |_| 0.)?;
        kb.fill([n, 256], |_| 0.)?;
        vb.fill([n, 256], |i| {
            let (key, col) = (cursor + i / 256, i % 256);
            let last = last_of(col);
            if key == last || key == last / 2 || key + 1 == last {
                fault(col)
            } else {
                1.
            }
        })?;
        plan.run(
            &mut ws,
            [q.bind(&qb), k.bind(&kb), v.bind(&vb)],
            [ko.bind(&mut kb_out), vo.bind(&mut vb_out), y.bind(&mut out)],
        )?;
        assert_eq!(flash_runs(), 1);
        for (i, &value) in out.read()?.iter().enumerate() {
            let row = cursor + i / 1536;
            let col = (i % 1536 / 768) * 128 + i % 128;
            let (last, f) = (last_of(col), fault(col));
            // Only keys already appended can hold a fault.
            let keys: Vec<usize> = [last, last / 2, last.wrapping_sub(1)]
                .into_iter()
                .filter(|&key| key < cursor + n)
                .collect();
            if f.is_finite() || keys.is_empty() {
                assert!((value - 1.).abs() < 1e-5, "{row} {col}: {value}");
            } else if f.is_nan() || keys.iter().any(|&key| key > row) {
                assert!(value.is_nan(), "{row} {col}: {value}");
            } else {
                assert_eq!(value, f, "{row} {col}");
            }
        }
    }
    Ok(())
}
