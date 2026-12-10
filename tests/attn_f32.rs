#![cfg(all(feature = "metal", feature = "cubecl", target_os = "macos"))]

use tensil::{Device, Dim, Input, Outputs, Tensor, Workspace};

fn sample(i: usize, salt: u32) -> f32 {
    let x = (i as u32 ^ salt).wrapping_mul(0x9e3779b1);
    let x = (x ^ (x >> 16)).wrapping_mul(0x85ebca6b);
    ((x >> 20) & 4095) as f32 / 1024. - 2.
}

fn attn_runs() -> usize {
    let route = Device::Metal.bf16_route(true).unwrap_or_default();
    let name = "\"attn_f32_dispatches\":";
    let at = route.find(name).expect(name) + name.len();
    let digits = route[at..].find(|c: char| !c.is_ascii_digit()).unwrap();
    route[at..at + digits].parse().unwrap()
}

// Causal attention of 32 rows prepared on `ws`; each call appends 32 keys, runs it and returns its
// attn_f32 dispatches.
fn attention(
    ws: &mut Workspace,
) -> Result<impl FnMut(&mut Workspace) -> Result<usize, tensil::Error>, tensil::Error> {
    let device = Device::Metal;
    let (rows, keys) = (Dim::dynamic(1..=32)?, Dim::dynamic(1..=96)?);
    let (x, k, v) = (
        Input::new((rows, 1536))?,
        Input::new((rows, 256))?,
        Input::new((rows, 256))?,
    );
    let mut outputs = Outputs::new();
    let (kc, ko) = Tensor::input(&k).append_rows(keys, &mut outputs)?;
    let (vc, vo) = Tensor::input(&v).append_rows(keys, &mut outputs)?;
    let q = (&Tensor::input(&x) * 1.)
        .reshape((rows, 2, 6, 128))?
        .permute([1, 2, 0, 3])?;
    let kt = kc.reshape((keys, 2, 1, 128))?.permute([1, 2, 3, 0])?;
    let vt = vc.reshape((keys, 2, 1, 128))?.permute([1, 2, 0, 3])?;
    let p = (&q.matmul(&kt)? * 0.125).mask_causal()?.softmax(3)?;
    let y = outputs.request(
        &p.matmul(&vt)?
            .permute([2, 0, 1, 3])?
            .reshape((rows, 1536))?,
    );
    let plan = outputs.prepare(ws)?;
    let (mut xb, mut kb, mut vb) = (x.reserve(device)?, k.reserve(device)?, v.reserve(device)?);
    let (mut kcb, mut vcb, mut out) =
        (ko.reserve(device)?, vo.reserve(device)?, y.reserve(device)?);
    xb.fill([32, 1536], |i| sample(i, 21))?;
    kb.fill([32, 256], |i| sample(i, 17))?;
    vb.fill([32, 256], |i| sample(i, 93))?;
    Ok(move |ws: &mut Workspace| {
        attn_runs();
        plan.run(
            ws,
            [x.bind(&xb), k.bind(&kb), v.bind(&vb)],
            [ko.bind(&mut kcb), vo.bind(&mut vcb), y.bind(&mut out)],
        )?;
        Ok(attn_runs())
    })
}

// TENSIL_FP32_ATTN applies to the plans prepared while it is set, so this binary holds only this test,
// which sets it, and the generic route when no route is set, an Apple9 GPU that no name gate admits. A
// plan prepared before it must keep prefill8 after an opted-in plan on its workspace runs, and the first
// two opted-in plans, prepared at once, must both take attn_f32. 32 and 512 fresh rows, and 96 rows appended
// after 32 keys, must take attn_f32 and stay within 2^-16 of a host FP64 causal attention of the same inputs.
#[test]
fn attn_f32_matches_fp64() -> Result<(), tensil::Error> {
    if std::env::var_os("TENSIL_METAL_ROUTE").is_none() {
        std::env::set_var("TENSIL_METAL_ROUTE", "generic");
    }
    let device = Device::Metal;
    let mut ws = device.workspace()?;
    let mut stock = attention(&mut ws)?;
    std::env::set_var("TENSIL_FP32_ATTN", "simd");
    let (start, running) = (std::sync::Barrier::new(2), std::sync::Mutex::new(()));
    let runs = std::thread::scope(|s| {
        let threads: Vec<_> = (0..2)
            .map(|_| {
                s.spawn(|| -> Result<usize, tensil::Error> {
                    let mut ws = device.workspace()?;
                    start.wait();
                    let mut run = attention(&mut ws)?;
                    let _alone = running.lock().unwrap();
                    run(&mut ws)
                })
            })
            .collect();
        threads
            .into_iter()
            .map(|t| t.join().unwrap())
            .collect::<Result<Vec<_>, _>>()
    })?;
    assert_eq!(runs, [1, 1]);
    let mut opted = attention(&mut ws)?;
    assert_eq!(
        [stock(&mut ws)?, opted(&mut ws)?, stock(&mut ws)?],
        [0, 1, 0]
    );
    for chunks in [&[32][..], &[512], &[32, 96]] {
        let cap = chunks.iter().sum::<usize>();
        let (rows, keys) = (Dim::dynamic(1..=cap)?, Dim::dynamic(1..=cap)?);
        let (x, k, v) = (
            Input::new((rows, 1536))?,
            Input::new((rows, 256))?,
            Input::new((rows, 256))?,
        );
        let mut ws = device.workspace()?;
        let mut outputs = Outputs::new();
        let (kc, ko) = Tensor::input(&k).append_rows(keys, &mut outputs)?;
        let (vc, vo) = Tensor::input(&v).append_rows(keys, &mut outputs)?;
        let q = (&Tensor::input(&x) * 1.)
            .reshape((rows, 2, 6, 128))?
            .permute([1, 2, 0, 3])?;
        let kt = kc.reshape((keys, 2, 1, 128))?.permute([1, 2, 3, 0])?;
        let vt = vc.reshape((keys, 2, 1, 128))?.permute([1, 2, 0, 3])?;
        let p = (&q.matmul(&kt)? * 0.125).mask_causal()?.softmax(3)?;
        let y = outputs.request(
            &p.matmul(&vt)?
                .permute([2, 0, 1, 3])?
                .reshape((rows, 1536))?,
        );
        let plan = outputs.prepare(&mut ws)?;
        let (mut xb, mut kb, mut vb) = (x.reserve(device)?, k.reserve(device)?, v.reserve(device)?);
        let (mut kcb, mut vcb, mut out) =
            (ko.reserve(device)?, vo.reserve(device)?, y.reserve(device)?);
        let qs: Vec<f32> = (0..cap * 1536).map(|i| sample(i, 21)).collect();
        let ks: Vec<f32> = (0..cap * 256).map(|i| sample(i, 17)).collect();
        let vs: Vec<f32> = (0..cap * 256).map(|i| sample(i, 93)).collect();
        attn_runs();
        let mut cursor = 0;
        for &n in chunks {
            xb.fill([n, 1536], |i| qs[cursor * 1536 + i])?;
            kb.fill([n, 256], |i| ks[cursor * 256 + i])?;
            vb.fill([n, 256], |i| vs[cursor * 256 + i])?;
            plan.run(
                &mut ws,
                [x.bind(&xb), k.bind(&kb), v.bind(&vb)],
                [ko.bind(&mut kcb), vo.bind(&mut vcb), y.bind(&mut out)],
            )?;
            assert_eq!(attn_runs(), 1, "{chunks:?} at {cursor}");
            let got = out.read()?;
            for r in 0..n {
                let row = cursor + r;
                for h in 0..12 {
                    let kh = h / 6;
                    let qr = &qs[row * 1536 + h * 128..][..128];
                    let scores: Vec<f64> = (0..=row)
                        .map(|t| {
                            let kr = &ks[t * 256 + kh * 128..][..128];
                            0.125
                                * qr.iter()
                                    .zip(kr)
                                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                                    .sum::<f64>()
                        })
                        .collect();
                    let peak = scores.iter().cloned().fold(f64::MIN, f64::max);
                    let weights: Vec<f64> = scores.iter().map(|s| (s - peak).exp()).collect();
                    let sum: f64 = weights.iter().sum();
                    for d in 0..128 {
                        let want = weights
                            .iter()
                            .enumerate()
                            .map(|(t, w)| w * f64::from(vs[t * 256 + kh * 128 + d]))
                            .sum::<f64>()
                            / sum;
                        let have = f64::from(got[r * 1536 + h * 128 + d]);
                        assert!(
                            (have - want).abs() <= 2f64.powi(-16),
                            "{chunks:?} row {row}, head {h}, dim {d}: {have:e} vs {want:e}"
                        );
                    }
                }
            }
            cursor += n;
        }
    }
    Ok(())
}
