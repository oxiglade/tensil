#![cfg(all(feature = "metal", target_os = "macos"))]

use tensil::{Device, Dim, Input, Outputs, Tensor};

#[test]
fn d513_reads_fresh_key_and_value() -> Result<(), tensil::Error> {
    let device = Device::Metal;
    let mut ws = device.workspace()?;
    let rows = Dim::dynamic(1..=8)?;
    let keys = Dim::dynamic(1..=513)?;
    let (q, k, v) = (
        Input::new((rows, 1536))?,
        Input::new((rows, 256))?,
        Input::new((rows, 256))?,
    );
    let mut prepare = |observe: bool| -> Result<_, tensil::Error> {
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
        let po = observe.then(|| outputs.request(&p));
        Ok((outputs.prepare(&mut ws)?, ko, vo, y, po))
    };
    let (plan, ko, vo, y, _) = prepare(false)?;
    let (split, sk, sv, sy, po) = prepare(true)?;
    let (mut qb, mut kb, mut vb) = (q.reserve(device)?, k.reserve(device)?, v.reserve(device)?);
    let (mut kc, mut vc, mut yb) = (ko.reserve(device)?, vo.reserve(device)?, y.reserve(device)?);
    qb.fill([1, 1536], |i| if i % 128 == 0 { 8. } else { 0. })?;

    for cached in [255, 512] {
        for (fresh_k, fresh_v) in [([0., 0.], [2., -3.]), ([8., 6.], [-4., 5.])] {
            kc.fill([cached, 256], |_| 0.)?;
            vc.fill([cached, 256], |_| 0.)?;
            kb.fill(
                [1, 256],
                |i| if i % 128 == 0 { fresh_k[i / 128] } else { 0. },
            )?;
            vb.fill([1, 256], |i| fresh_v[i / 128])?;
            plan.run(
                &mut ws,
                [q.bind(&qb), k.bind(&kb), v.bind(&vb)],
                [ko.bind(&mut kc), vo.bind(&mut vc), y.bind(&mut yb)],
            )?;
            let out = yb.read()?;
            assert_eq!(out.len(), 1536);
            for (i, &actual) in out.iter().enumerate() {
                let group = i / 768;
                let weight = f32::exp(fresh_k[group]);
                let expected = fresh_v[group] * weight / (cached as f32 + weight);
                assert!(
                    (actual - expected).abs() < 1e-5,
                    "{cached} cached, channel {i}: {actual} vs {expected}"
                );
            }
            assert_eq!(&kc.read()?[cached * 256..], kb.read()?);
            assert_eq!(&vc.read()?[cached * 256..], vb.read()?);
        }
    }

    let po = po.unwrap();
    let (mut reference, mut probabilities) = (sy.reserve(device)?, po.reserve(device)?);
    let sample = |i: usize, salt: u32| {
        let x = (i as u32 ^ salt).wrapping_mul(0x9e3779b1);
        let x = (x ^ (x >> 16)).wrapping_mul(0x85ebca6b);
        ((x >> 20) & 255) as f32 / 256. - 0.5
    };
    qb.fill([1, 1536], |i| 0.625 + sample(i, 19))?;
    kb.fill([1, 256], |i| sample(512 * 256 + i, 57))?;
    for infinite in [false, true] {
        vb.fill([1, 256], |i| {
            if infinite && i == 128 + 63 {
                f32::INFINITY
            } else {
                sample(512 * 256 + i, 231)
            }
        })?;
        let args = || [q.bind(&qb), k.bind(&kb), v.bind(&vb)];
        kc.fill([512, 256], |i| sample(i, 57))?;
        vc.fill([512, 256], |i| sample(i, 231))?;
        plan.run(
            &mut ws,
            args(),
            [ko.bind(&mut kc), vo.bind(&mut vc), y.bind(&mut yb)],
        )?;
        kc.fill([512, 256], |i| sample(i, 57))?;
        vc.fill([512, 256], |i| sample(i, 231))?;
        split.run(
            &mut ws,
            args(),
            [
                sk.bind(&mut kc),
                sv.bind(&mut vc),
                sy.bind(&mut reference),
                po.bind(&mut probabilities),
            ],
        )?;
        let (actual, expected) = (yb.read()?, reference.read()?);
        assert_eq!((actual.len(), expected.len()), (1536, 1536));
        for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
            if infinite && i / 128 >= 6 && i % 128 == 63 {
                assert_eq!((a, b), (f32::INFINITY, f32::INFINITY), "channel {i}");
            } else {
                assert!(
                    (a - b).abs() < 1e-5,
                    "channel {i}, infinite={infinite}: {a} vs {b}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn projected_bias_rotation_appends_all_rows() -> Result<(), tensil::Error> {
    let device = Device::Metal;
    let n = Dim::dynamic(1..=512)?;
    let x = Input::new((n, 1))?;
    let r = Input::new((n, 1, 64, 2, 2))?;
    let weights: Vec<_> = (0..256).map(|i| (i % 11) as f32 - 4.).collect();
    let bias: Vec<_> = (0..256).map(|i| (i % 13) as f32 - 3.).collect();
    let p = Tensor::input(&x).project(&tensil::Linear::dense([256, 1], weights.clone())?)?;
    let b = (&p + &Tensor::constant([256], &bias)?)?;
    let pairs = b.reshape((n, 2, 2, 64, 1))?.permute([0, 1, 3, 2, 4])?;
    let rotated = Tensor::input(&r)
        .matmul(&pairs)?
        .permute([0, 1, 3, 2, 4])?
        .reshape((n, 256))?;
    let rotation = [0.93, -0.37, 0.58, 0.81];
    let mut fused = Vec::new();
    for observe_bias in [false, true] {
        let mut ws = device.workspace()?;
        let mut outputs = Outputs::new();
        let (_, cache) = rotated.append_rows(Dim::dynamic(1..=545)?, &mut outputs)?;
        let observed = observe_bias.then(|| outputs.request(&b));
        let plan = outputs.prepare(&mut ws)?;
        let (mut xb, mut rb, mut kb) = (
            x.reserve(device)?,
            r.reserve(device)?,
            cache.reserve(device)?,
        );
        for (start, count) in [(0, 1), (1, 32), (33, 512)] {
            xb.fill([count, 1], |i| (start + i + 1) as f32 / 7.)?;
            rb.fill([count, 1, 64, 2, 2], |i| rotation[i % 4])?;
            let args = [x.bind(&xb), r.bind(&rb)];
            if let Some(observed) = &observed {
                let mut data = observed.reserve(device)?;
                plan.run(
                    &mut ws,
                    args,
                    [cache.bind(&mut kb), observed.bind(&mut data)],
                )?;
                for (i, &actual) in data.read()?.iter().enumerate() {
                    assert_eq!(
                        actual,
                        (start + i / 256 + 1) as f32 / 7. * weights[i % 256] + bias[i % 256]
                    );
                }
            } else {
                plan.run(&mut ws, args, [cache.bind(&mut kb)])?;
            }
        }
        assert_eq!(kb.read()?.len(), 545 * 256);
        for (i, &actual) in kb.read()?.iter().enumerate() {
            let j = i % 256;
            let col = j / 128 * 128 + j % 64;
            let token = (i / 256 + 1) as f32 / 7.;
            let a = token * weights[col] + bias[col];
            let b = token * weights[col + 64] + bias[col + 64];
            assert_eq!(
                actual,
                if j % 128 < 64 {
                    rotation[0] * a + rotation[1] * b
                } else {
                    rotation[2] * a + rotation[3] * b
                }
            );
            if observe_bias {
                assert_eq!(actual.to_bits(), fused[i], "cache element {i}");
            } else {
                fused.push(actual.to_bits());
            }
        }
    }
    Ok(())
}

#[test]
fn softmax_partition() -> Result<(), tensil::Error> {
    for device in [Device::Scalar, Device::Metal] {
        let mut ws = device.workspace()?;
        for (n, mut outputs, partition) in [
            (8, Outputs::new(), 0),
            (8, Outputs::new(), 1),
            (8, Outputs::new(), 2),
            (7, Outputs::new().with_scratch_limit(14728), 0),
            (8, Outputs::new().with_scratch_limit(16896), 0),
            (512, Outputs::new().with_scratch_limit(6291456), 0),
        ] {
            let x = Input::new((n, 256))?;
            let key = Input::new((n, 128))?;
            let value = Input::new((n, 128))?;
            let (k, ko) = Tensor::input(&key).append_rows(n.into(), &mut outputs)?;
            let (v, vo) = Tensor::input(&value).append_rows(n.into(), &mut outputs)?;
            let q = (&Tensor::input(&x) * 0.75)
                .reshape((n, 1, 2, 128))?
                .permute([1, 2, 0, 3])?;
            let k = k.reshape((n, 1, 1, 128))?.permute([1, 2, 3, 0])?;
            let v = v.reshape((n, 1, 1, 128))?.permute([1, 2, 0, 3])?;
            let masked = (&q.matmul(&k)? * 0.125).mask_causal()?;
            let p = match partition {
                1 => masked
                    .reshape((1, 2, 1, 64))?
                    .softmax(3)?
                    .reshape((1, 2, 8, 8))?,
                2 => masked.softmax(2)?,
                _ => masked.softmax(3)?,
            };
            let yo = outputs.request(&p.matmul(&v)?.permute([2, 0, 1, 3])?.reshape((n, 256))?);
            let plan = outputs.prepare(&mut ws)?;
            if n != 8 {
                continue;
            }
            let (mut qb, mut kb, mut vb) = (
                x.reserve(device)?,
                key.reserve(device)?,
                value.reserve(device)?,
            );
            qb.fill([8, 256], |_| 0.)?;
            kb.fill([8, 128], |_| 0.)?;
            vb.fill([8, 128], |_| 1.)?;
            let (mut kc, mut vc, mut y) = (
                ko.reserve(device)?,
                vo.reserve(device)?,
                yo.reserve(device)?,
            );
            plan.run(
                &mut ws,
                [x.bind(&qb), key.bind(&kb), value.bind(&vb)],
                [ko.bind(&mut kc), vo.bind(&mut vc), yo.bind(&mut y)],
            )?;
            for (r, row) in y.read()?.as_chunks::<256>().0.iter().enumerate() {
                let expected = match partition {
                    1 => (r + 1) as f32 / 36.,
                    2 => (0..=r).map(|c| 1. / (8 - c) as f32).sum(),
                    _ => 1.,
                };
                assert!(row.iter().all(|&x| (x - expected).abs() < 1e-6));
            }
        }
    }
    Ok(())
}

#[test]
fn appended_prefill_and_requested_probabilities() -> Result<(), tensil::Error> {
    let rows = Dim::dynamic(1..=8)?;
    let keys = Dim::dynamic(1..=17)?;
    let x = Input::new((rows, 256))?;
    let key = Input::new((rows, 128))?;
    let value = Input::new((rows, 128))?;
    let device = Device::Metal;
    let mut ws = device.workspace()?;
    let mut run =
        |scale: f32, observe: bool, chunks: [usize; 3]| -> Result<Vec<f32>, tensil::Error> {
            let mut outputs = Outputs::new();
            let (k, ko) = Tensor::input(&key).append_rows(keys, &mut outputs)?;
            let (v, vo) = Tensor::input(&value).append_rows(keys, &mut outputs)?;
            let q = (&Tensor::input(&x) * 1.)
                .reshape((rows, 1, 2, 128))?
                .permute([1, 2, 0, 3])?;
            let k = k.reshape((keys, 1, 1, 128))?.permute([1, 2, 3, 0])?;
            let v = v.reshape((keys, 1, 1, 128))?.permute([1, 2, 0, 3])?;
            let p = (&q.matmul(&k)? * scale).mask_causal()?.softmax(3)?;
            let y = p.matmul(&v)?.permute([2, 0, 1, 3])?.reshape((rows, 256))?;
            let yo = outputs.request(&y);
            let po = observe.then(|| outputs.request(&p));
            let plan = outputs.prepare(&mut ws)?;
            let (mut qb, mut kb, mut vb) = (
                x.reserve(device)?,
                key.reserve(device)?,
                value.reserve(device)?,
            );
            let (mut kc, mut vc, mut yb) = (
                ko.reserve(device)?,
                vo.reserve(device)?,
                yo.reserve(device)?,
            );
            let mut pb = po.as_ref().map(|p| p.reserve(device)).transpose()?;
            let mut result = Vec::new();
            let mut cursor = 0;
            for n in chunks {
                let sample = |i: usize, salt| ((i * 37 + salt) % 251) as f32 / 257. - 0.48;
                qb.fill([n, 256], |i| sample(cursor * 256 + i, 21))?;
                kb.fill([n, 128], |i| sample(cursor * 128 + i, 17))?;
                vb.fill([n, 128], |i| {
                    if cursor * 128 + i == 7 * 128 + 127 {
                        f32::INFINITY
                    } else {
                        sample(cursor * 128 + i, 93)
                    }
                })?;
                if scale.is_subnormal() {
                    qb.fill([n, 256], |i| f32::from(i % 128 == 0))?;
                    kb.fill([n, 128], |i| {
                        if cursor == 0 && i == 0 {
                            f32::from_bits(0x7f000000)
                        } else {
                            0.
                        }
                    })?;
                    vb.fill([n, 128], |i| f32::from(cursor == 0 && i < 128))?;
                }
                let args = [x.bind(&qb), key.bind(&kb), value.bind(&vb)];
                let [k, v, y] = [ko.bind(&mut kc), vo.bind(&mut vc), yo.bind(&mut yb)];
                if let (Some(po), Some(pb)) = (&po, &mut pb) {
                    plan.run(&mut ws, args, [k, v, y, po.bind(pb)])?;
                    let width = cursor + n;
                    for (r, p) in pb.read()?.chunks_exact(width).enumerate() {
                        assert!((p.iter().sum::<f32>() - 1.).abs() < 1e-5);
                        assert!(p[cursor + r % n + 1..].iter().all(|&x| x == 0.));
                    }
                } else {
                    plan.run(&mut ws, args, [k, v, y])?;
                }
                cursor += n;
                assert_eq!(
                    (kc.read()?.len(), vc.read()?.len()),
                    (cursor * 128, cursor * 128)
                );
                result.extend_from_slice(yb.read()?);
            }
            Ok(result)
        };
    for (scale, chunks) in [
        (0.125, [8, 8, 1]),
        (0.125, [1, 8, 8]),
        (f32::from_bits(0x00400000), [8, 8, 1]),
    ] {
        let actual = run(scale, false, chunks)?;
        let reference = run(scale, true, chunks)?;
        assert_eq!(actual.len(), 17 * 256);
        for (i, (&a, &b)) in actual.iter().zip(&reference).enumerate() {
            let r = i / 256;
            if scale.is_subnormal() {
                let expected = 1f32.exp() / (1f32.exp() + r as f32);
                assert!(
                    (a - expected).abs() < 1e-5 && (b - expected).abs() < 1e-5,
                    "row {r}: {a}/{b} vs {expected}"
                );
            } else if i % 128 == 127 && (r != 0 || chunks[0] != 1) {
                if r < 7 {
                    assert!(a.is_nan() && b.is_nan());
                } else {
                    assert_eq!((a, b), (f32::INFINITY, f32::INFINITY));
                }
            } else {
                assert!((a - b).abs() < 1e-4);
            }
        }
    }
    Ok(())
}

#[test]
fn appended_grouped_decode_matches_requested_probabilities() -> Result<(), tensil::Error> {
    let device = Device::Metal;
    let rows = Dim::dynamic(1..=8)?;
    let keys = Dim::dynamic(1..=9)?;
    let x = Input::new((rows, 1536))?;
    let k = Input::new((rows, 256))?;
    let v = Input::new((rows, 256))?;
    let run = |observe: bool| -> Result<Vec<u32>, tensil::Error> {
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
        let po = observe.then(|| outputs.request(&p));
        let plan = outputs.prepare(&mut ws)?;
        let (mut xb, mut kb, mut vb) = (x.reserve(device)?, k.reserve(device)?, v.reserve(device)?);
        let (mut kc, mut vc, mut out) =
            (ko.reserve(device)?, vo.reserve(device)?, y.reserve(device)?);
        let mut pb = po.as_ref().map(|p| p.reserve(device)).transpose()?;
        for (offset, n) in [(0, 8), (8, 1)] {
            let sample = |i: usize, salt| ((i * 37 + salt) % 251) as f32 / 257. - 0.48;
            xb.fill([n, 1536], |i| sample(offset * 1536 + i, 21))?;
            kb.fill([n, 256], |i| sample(offset * 256 + i, 17))?;
            vb.fill([n, 256], |i| sample(offset * 256 + i, 93))?;
            let args = [x.bind(&xb), k.bind(&kb), v.bind(&vb)];
            let [k, v, y] = [ko.bind(&mut kc), vo.bind(&mut vc), y.bind(&mut out)];
            if let (Some(po), Some(pb)) = (&po, &mut pb) {
                plan.run(&mut ws, args, [k, v, y, po.bind(pb)])?;
            } else {
                plan.run(&mut ws, args, [k, v, y])?;
            }
        }
        let row = out.read()?;
        assert_eq!(row.len(), 1536);
        Ok(row.iter().map(|x| x.to_bits()).collect())
    };
    assert_eq!(run(false)?, run(true)?);
    Ok(())
}

#[test]
fn masked_values_across_four_key_groups() -> Result<(), tensil::Error> {
    let device = Device::Metal;
    let mut ws = device.workspace()?;
    let q = Input::new((24, 1536))?;
    let k = Input::new((24, 256))?;
    let v = Input::new((24, 256))?;
    let mut outputs = Outputs::new();
    let (kc, ko) = Tensor::input(&k).append_rows(24.into(), &mut outputs)?;
    let (vc, vo) = Tensor::input(&v).append_rows(24.into(), &mut outputs)?;
    let qt = (&Tensor::input(&q) * 1.)
        .reshape((24, 2, 6, 128))?
        .permute([1, 2, 0, 3])?;
    let kt = kc.reshape((24, 2, 1, 128))?.permute([1, 2, 3, 0])?;
    let vt = vc.reshape((24, 2, 1, 128))?.permute([1, 2, 0, 3])?;
    let p = (&qt.matmul(&kt)? * 0.125).mask_causal()?.softmax(3)?;
    let y = outputs.request(&p.matmul(&vt)?.permute([2, 0, 1, 3])?.reshape((24, 1536))?);
    let plan = outputs.prepare(&mut ws)?;
    let (mut qb, mut kb, mut vb) = (q.reserve(device)?, k.reserve(device)?, v.reserve(device)?);
    let (mut kb_out, mut vb_out, mut out) =
        (ko.reserve(device)?, vo.reserve(device)?, y.reserve(device)?);
    qb.fill([24, 1536], |_| 0.)?;
    kb.fill([24, 256], |_| 0.)?;
    let fault = |col: usize| match col % 4 {
        0 => f32::INFINITY,
        1 => f32::NEG_INFINITY,
        2 => f32::NAN,
        _ => 1.,
    };
    vb.fill([24, 256], |i| {
        let (key, col) = (i / 256, i % 256);
        let last = col / 4 % 24;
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
    let values = out.read()?;
    assert_eq!(values.len(), 24 * 1536);
    for (i, &value) in values.iter().enumerate() {
        let row = i / 1536;
        let col = (i % 1536 / 768) * 128 + i % 128;
        let last = col / 4 % 24;
        let f = fault(col);
        if f.is_finite() {
            assert!((value - 1.).abs() < 1e-5);
        } else if row < last || f.is_nan() {
            assert!(value.is_nan(), "{row} {col}: {value}");
        } else {
            assert_eq!(value, f, "{row} {col}");
        }
    }
    Ok(())
}
