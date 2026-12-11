#![cfg(all(feature = "metal", feature = "cubecl", target_os = "macos"))]

use tensil::{Device, Dim, Input, Linear, Outputs, Tensor, Workspace};

fn sample(i: usize, salt: u32) -> f32 {
    let x = (i as u32 ^ salt).wrapping_mul(0x9e3779b1);
    let x = (x ^ (x >> 16)).wrapping_mul(0x85ebca6b);
    ((x >> 20) & 4095) as f32 / 1024. - 2.
}

fn attn_runs() -> usize {
    counter(
        &Device::Metal.bf16_route(true).unwrap_or_default(),
        "attn_f32_dispatches",
    )
}

fn counter(route: &str, name: &str) -> usize {
    let key = format!("\"{name}\":");
    let at = route.find(&key).expect(name) + key.len();
    let digits = route[at..].find(|c: char| !c.is_ascii_digit()).unwrap();
    route[at..at + digits].parse().unwrap()
}

// Host FP64 causal attention of `row` for query head `h`, whose key head is h / 6: its 128 values, from
// queries `qs`, keys `ks` and V read through `v` (both 256 wide).
fn fp64_head(qs: &[f32], ks: &[f32], v: impl Fn(usize) -> f64, row: usize, h: usize) -> Vec<f64> {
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
    (0..128)
        .map(|d| {
            weights
                .iter()
                .enumerate()
                .map(|(t, w)| w * v(t * 256 + kh * 128 + d))
                .sum::<f64>()
                / sum
        })
        .collect()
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
// which clears it for its stock plan and then sets it, and the generic route when no route is set, an
// Apple9 GPU that no name gate admits, beside one that returns at once unless TENSIL_METAL_ROUTE is m5max. A
// plan prepared before it must keep prefill8 after an opted-in plan on its workspace runs, and the first
// two opted-in plans, prepared at once, must both take attn_f32. 32 and 512 fresh rows, and 96 rows appended
// after 32 keys, must take attn_f32 and stay within 2^-16 of a host FP64 causal attention of the same inputs.
// Then, as tests/prefill_flash.rs checks for flash_f32, non-finite V at keys a row cannot see must still
// reach it as NaN.
#[test]
fn attn_f32_matches_fp64() -> Result<(), tensil::Error> {
    if std::env::var_os("TENSIL_METAL_ROUTE").is_none() {
        std::env::set_var("TENSIL_METAL_ROUTE", "generic");
    }
    std::env::remove_var("TENSIL_FP32_ATTN");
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
                    let want = fp64_head(&qs, &ks, |i| f64::from(vs[i]), row, h);
                    for (d, &want) in want.iter().enumerate() {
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

    // 32 fresh rows and 64 appended after them must give NaN in a row whose V holds a non-finite value
    // at a key it cannot see, inside its block's last tile or past it, as prefill8 and flash_f32 do.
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
    // Columns 192 to 207 instead hold one ±Inf, column 192 + 4g + c at key 64 + g + 4c, past block 0's
    // last tile in the second call, so each quarter of the tail scan and each of a thread's four column
    // flags decides some output.
    let faults = |col: usize| match col {
        192..208 => {
            let (g, c) = ((col - 192) / 4, col % 4);
            (
                [64 + g + 4 * c; 3],
                [f32::INFINITY, f32::NEG_INFINITY][(g + c) % 2],
            )
        }
        _ => {
            let last = (col / 4 + 1) * 7 % N;
            ([last, last / 2, last.wrapping_sub(1)], fault(col))
        }
    };
    for (cursor, n) in [(0, 32), (32, 64)] {
        qb.fill([n, 1536], |_| 0.)?;
        kb.fill([n, 256], |_| 0.)?;
        vb.fill([n, 256], |i| {
            let (key, col) = (cursor + i / 256, i % 256);
            let (keys, f) = faults(col);
            if keys.contains(&key) {
                f
            } else {
                1.
            }
        })?;
        attn_runs();
        plan.run(
            &mut ws,
            [q.bind(&qb), k.bind(&kb), v.bind(&vb)],
            [ko.bind(&mut kb_out), vo.bind(&mut vb_out), y.bind(&mut out)],
        )?;
        assert_eq!(attn_runs(), 1);
        for (i, &value) in out.read()?.iter().enumerate() {
            let row = cursor + i / 1536;
            let col = (i % 1536 / 768) * 128 + i % 128;
            let (keys, f) = faults(col);
            let keys: Vec<usize> = keys.into_iter().filter(|&key| key < cursor + n).collect();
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

// On the M5 Max route the 512-row V projection's post_qkv writes V tags for prefill8_vtags; attn_f32 reads
// untagged V, so with TENSIL_FP32_ATTN=simd that site must stay untagged, take attn_f32 and stay within 2^-16
// of a host FP64 projection and causal attention of the same inputs. CI runs this alone with
// TENSIL_METAL_ROUTE=m5max TENSIL_FP32_ATTN=simd; without both it says so and returns at once.
#[test]
fn attn_f32_takes_the_m5max_v_tag_site() -> Result<(), tensil::Error> {
    if std::env::var("TENSIL_METAL_ROUTE").as_deref() != Ok("m5max")
        || std::env::var("TENSIL_FP32_ATTN").as_deref() != Ok("simd")
    {
        eprintln!("skipped: needs TENSIL_METAL_ROUTE=m5max TENSIL_FP32_ATTN=simd");
        return Ok(());
    }
    let device = Device::Metal;
    let mut ws = device.workspace()?;
    let rows = Dim::dynamic(1..=512)?;
    let keys = Dim::dynamic(1..=512)?;
    let (x, q, k) = (
        Input::new((rows, 1536))?,
        Input::new((rows, 1536))?,
        Input::new((rows, 256))?,
    );
    let weights: Vec<u16> = (0..256 * 1536)
        .map(|i| ((sample(i, 5) / 64.).to_bits() >> 16) as u16)
        .collect();
    let biases: Vec<f32> = (0..256).map(|i| sample(i, 6)).collect();
    let bias = Tensor::constant_owned([256], biases.clone())?;
    let mut outputs = Outputs::new();
    let (kc, ko) = Tensor::input(&k).append_rows(keys, &mut outputs)?;
    let v =
        (&Tensor::input(&x).project(&Linear::dense_bf16([256, 1536], weights.clone())?)? + &bias)?;
    let (vc, vo) = v.append_rows(keys, &mut outputs)?;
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
    let (mut xb, mut qb, mut kb) = (x.reserve(device)?, q.reserve(device)?, k.reserve(device)?);
    let (mut kcb, mut vcb, mut out) =
        (ko.reserve(device)?, vo.reserve(device)?, y.reserve(device)?);
    let xs: Vec<f32> = (0..512 * 1536).map(|i| sample(i, 21)).collect();
    let qs: Vec<f32> = (0..512 * 1536).map(|i| sample(i, 31)).collect();
    let ks: Vec<f32> = (0..512 * 256).map(|i| sample(i, 17)).collect();
    xb.fill([512, 1536], |i| xs[i])?;
    qb.fill([512, 1536], |i| qs[i])?;
    kb.fill([512, 256], |i| ks[i])?;
    device.bf16_route(true);
    plan.run(
        &mut ws,
        [x.bind(&xb), q.bind(&qb), k.bind(&kb)],
        [ko.bind(&mut kcb), vo.bind(&mut vcb), y.bind(&mut out)],
    )?;
    let got = out.read()?;
    let route = device.bf16_route(true).unwrap_or_default();
    assert!(counter(&route, "post_qkv_dispatches") > 0, "{route}");
    assert_eq!(counter(&route, "attn_f32_dispatches"), 1, "{route}");
    assert_eq!(
        [
            "post_vtags",
            "post_vtags_generated",
            "prefill8_vtags",
            "prefill8_vtags_generated"
        ]
        .map(|name| counter(&route, name)),
        [0; 4],
        "{route}"
    );
    let vs: Vec<f64> = (0..512 * 256)
        .map(|i| {
            let (t, c) = (i / 256, i % 256);
            f64::from(biases[c])
                + (0..1536)
                    .map(|j| {
                        f64::from(xs[t * 1536 + j])
                            * f64::from(f32::from_bits(u32::from(weights[c * 1536 + j]) << 16))
                    })
                    .sum::<f64>()
        })
        .collect();
    for row in 0..512 {
        for h in 0..12 {
            let want = fp64_head(&qs, &ks, |i| vs[i], row, h);
            for (d, &want) in want.iter().enumerate() {
                let have = f64::from(got[row * 1536 + h * 128 + d]);
                assert!(
                    (have - want).abs() <= 2f64.powi(-16),
                    "row {row}, head {h}, dim {d}: {have:e} vs {want:e}"
                );
            }
        }
    }
    Ok(())
}
