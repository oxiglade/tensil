use super::{Device, Error, Linear, RowInput, ALLOCS};
use std::{env, fs};
use tensil::MxFp4;

#[cfg(tensil_metal_counters)]
fn resources() -> [u32; 4] {
    unsafe extern "C" {
        fn tensil_metal_count(index: u32) -> u32;
    }
    std::array::from_fn(|i| unsafe { tensil_metal_count(i as u32) })
}

fn check(device: Device, layer: &Linear, expected: &[f32]) -> Result<(), Error> {
    #[cfg(tensil_metal_counters)]
    let setup = resources();
    let x = layer.input(1..=512);
    let projected = layer.forward(&x);
    let width = expected.len() / 8;
    let r = RowInput::matrix(1..=512, width)?;
    let mut raw = device.prepare(&projected)?;
    let mut fused = device.prepare(projected.add(&r).relu())?;
    let mut input = device.buffer_for(&x)?;
    let mut residual = device.buffer_for(&r)?;
    let mut out = device.buffer_for(&RowInput::matrix(1..=513, width)?)?;
    assert!(matches!(
        device.prepare(projected.add(&layer.input(1..=512)).relu()),
        Err(Error::Invalid(_))
    ));
    #[cfg(tensil_metal_counters)]
    if device == Device::Metal {
        let after = resources();
        assert_eq!(after[0] - setup[0], 5);
        println!(
            "Metal prepared both plans with {} pipelines",
            after[1] - setup[1]
        );
    }
    const PRECISE: f32 = 1. + 1. / 1048576.;

    for (step, n) in [7, 8, 7, 1, 512].into_iter().enumerate() {
        let input = input.fill_rows(..n, |i, row| {
            let template = (i + step) % 7;
            if template < 5 {
                let pos = [0, 1, 31, 32, row.len() - 1][template];
                row.fill(0.);
                row[pos] = if i == 0 { PRECISE } else { 1. };
            } else {
                for (k, v) in row.iter_mut().enumerate() {
                    *v = ((k * 7 + 3) % 17) as f32 - 8.;
                    if template == 6 {
                        *v = (1 + k % 8) as f32 * if k % 11 < 6 { -1. } else { 1. };
                    }
                }
            }
            row[row.len() / 2] += (i / 7) as f32 / 8.;
        })?;
        let skip = residual.fill_rows(..n, |i, row| {
            for (j, v) in row.iter_mut().enumerate() {
                *v = ((i + j + step) % 7) as f32 - 3. + i as f32 / 16.;
            }
        })?;
        for add_relu in [false, true] {
            out.fill_rows(..513, |_, row| row.fill(-99999.))?;
            #[cfg(tensil_metal_counters)]
            let metal = resources();
            let before = ALLOCS.get();
            let active = if add_relu {
                fused.run_into((r.bind(&skip), x.bind(&input)), &mut out)?
            } else {
                raw.run_into(x.bind(&input), &mut out)?
            };
            assert_eq!(ALLOCS.get(), before);
            #[cfg(tensil_metal_counters)]
            if device == Device::Metal {
                let [b, p, c, e] = metal;
                assert_eq!(resources(), [b, p, c + 1, e + 1]);
            }
            assert_eq!(active.len(), n);
            for (i, row) in active.iter().enumerate() {
                assert_eq!(row.len(), width);
                let start = ((i + step) % 7) * width;
                for (j, &v) in row.iter().enumerate() {
                    let mut want =
                        expected[start + j] + (i / 7) as f32 / 8. * expected[7 * width + j];
                    if i == 0 {
                        want *= PRECISE;
                    }
                    if add_relu {
                        want = (want + (((i + j + step) % 7) as f32 - 3. + i as f32 / 16.)).max(0.);
                    }
                    assert_eq!(
                        v.to_bits(),
                        want.to_bits(),
                        "{device:?} {n} rows, [{i},{j}], fused={add_relu}"
                    );
                }
            }
            assert!(out.view(..513)?.as_flat()[n * width..]
                .iter()
                .all(|&v| v == -99999.));
        }
        println!("{device:?}: n={n}, raw and residual match all {width} features per row, tail unchanged, 0 Rust allocations");
    }
    out.fill_rows(..513, |_, row| row.fill(-77.))?;
    let xin = input.view(..7)?;
    #[cfg(tensil_metal_counters)]
    let before = resources();
    assert!(matches!(
        fused.run_into((x.bind(&xin), r.bind(&residual.view(..8)?)), &mut out),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        fused.run_into((x.bind(&xin), r.bind(&xin)), &mut out),
        Err(Error::Invalid(_))
    ));
    assert!(out.view(..513)?.as_flat().iter().all(|&v| v == -77.));
    #[cfg(tensil_metal_counters)]
    if device == Device::Metal {
        assert_eq!(resources(), before);
        println!("Metal: 5 buffers at setup; 0 buffers/pipelines, 1 command buffer + 1 encoder per successful run; invalid runs did not dispatch");
    }
    Ok(())
}

#[test]
fn partial_output_tile() -> Result<(), Error> {
    for (width, inputs, n) in [
        (64, 64, 3),
        (64, 64, 4),
        (3, 64, 33),
        (64, 64, 33),
        (128, 832, 33),
        (896, 832, 17),
    ] {
        let bytes = [0x12, 0xb4, 0x1c, 0xb1, 0x15, 0xb6]
            .into_iter()
            .cycle()
            .take(inputs / 32 * width)
            .flat_map(|c| {
                let mut group = [0; 16];
                group[0] = c & 15;
                group[15] = c & 0xf0;
                group
            })
            .collect();
        let scales = [127, 128, 126, 129, 128, 126]
            .into_iter()
            .cycle()
            .take(inputs / 32 * width)
            .collect();
        let layer = Linear::from(MxFp4::from_parts([width, inputs], bytes, scales)?);
        for &device in super::DEVICES {
            let x = layer.input(1..=n + 1);
            let mut raw = device.prepare(&layer.forward(&x))?;
            let mut input = device.buffer_for(&x)?;
            let mut out = raw.output_buffer()?;
            let rows = input.fill_rows(..n, |i, r| {
                r.fill(0.);
                r[0] = 1.25 * (i + 1) as f32;
                r[inputs - 1] = 0.5 * (i + 1) as f32;
            })?;
            out.fill_rows(..n + 1, |_, r| r.fill(-13.))?;
            for (i, row) in raw.run_into(x.bind(&rows), &mut out)?.iter().enumerate() {
                for (j, &v) in row.iter().enumerate() {
                    assert_eq!(v, [-0.25, -4.25, 7.125][j % 3] * (i + 1) as f32);
                }
            }
            assert!(out.view(..n + 1)?.as_flat()[n * width..]
                .iter()
                .all(|&v| v == -13.));
        }
    }
    Ok(())
}

#[test]
fn short_mx_batches() -> Result<(), Error> {
    for (inputs, width) in [(96, 67), (128, 67), (160, 67), (2080, 2052)] {
        let codes = (0..width * inputs / 2)
            .map(|i| if i % 3 == 0 { 0xb2 } else { 0x31 })
            .collect();
        let scales = (0..width * inputs / 32)
            .map(|i| if i % 3 == 1 { 126 } else { 128 })
            .collect();
        let layer = Linear::from(MxFp4::from_parts([width, inputs], codes, scales)?);
        let x = layer.input(1..=5);
        for &device in super::DEVICES {
            let mut block = device.prepare(&layer.forward(&x))?;
            let mut input = device.buffer_for(&x)?;
            let mut out = block.output_buffer()?;
            let mut first = vec![0; width];
            for n in [1, 3, 4, 3] {
                let rows = input.fill_rows(..n, |i, row| {
                    for (k, v) in row.iter_mut().enumerate() {
                        let a = ((k * 7 + 1) % 23) as f32 - 12.;
                        *v = if i == 1 { a } else { a / 11. };
                    }
                })?;
                out.fill_rows(..5, |_, row| row.fill(-999.))?;
                let active = block.run_into(x.bind(&rows), &mut out)?;
                for (i, (row, input)) in active.iter().zip(rows.iter()).enumerate() {
                    for (j, &value) in row.iter().enumerate() {
                        let want: f64 = input
                            .iter()
                            .enumerate()
                            .map(|(k, &a)| {
                                let idx = j * inputs + k;
                                let pair = if idx / 2 % 3 == 0 {
                                    [1., -1.5]
                                } else {
                                    [0.5, 1.5]
                                };
                                let scale = if idx / 32 % 3 == 1 { 0.5 } else { 2. };
                                f64::from(a) * pair[k % 2] * scale
                            })
                            .sum();
                        if i == 1 {
                            assert_eq!(f64::from(value), want);
                        } else {
                            assert!((f64::from(value) - want).abs() < 0.0001);
                            if n == 1 {
                                first[j] = value.to_bits();
                            }
                            if n == 3 {
                                assert_eq!(value.to_bits(), first[j]);
                            }
                        }
                    }
                }
                assert!(out.view(..5)?.as_flat()[n * width..]
                    .iter()
                    .all(|&v| v == -999.));
            }
        }
    }
    Ok(())
}

#[test]
fn packed_expert_batches() -> Result<(), Error> {
    let mut up = vec![0; 1600 * 128 / 2];
    for j in 0..1600 {
        up[(j * 128 + j % 128) / 2] = 2 << (4 * (j % 2));
    }
    let up = Linear::from(MxFp4::from_parts([1600, 128], up, vec![127; 1600 * 4])?);
    let mut down = vec![0; 128 * 800 / 2];
    for j in 0..128 {
        for k in [j, 288 + j, 799 - j] {
            down[(j * 800 + k) / 2] = 2 << (4 * (k % 2));
        }
    }
    let down = Linear::from(MxFp4::from_parts([128, 800], down, vec![127; 128 * 25])?);
    let x = up.input(1..=66);
    for &device in super::DEVICES {
        let mut expert =
            device.prepare_gpt_oss_expert(&up.forward(&x), &[0.; 1600], &down, &[0.125; 128])?;
        let mut input = device.buffer_for(&x)?;
        let mut output = expert.output_buffer()?;
        for n in [1, 3, 4, 65, 33, 1] {
            let rows = input.fill_rows(..n, |i, row| {
                for (k, v) in row.iter_mut().enumerate() {
                    *v = (((13 * i + 7 * k + n) % 127) as f32 - 63.) / 6.;
                }
            })?;
            output.fill_rows(..66, |_, r| r.fill(-999.))?;
            let before = ALLOCS.get();
            let y = expert.run_into(x.bind(&rows), &mut output)?;
            assert_eq!(ALLOCS.get(), before);
            for (src, dst) in rows.iter().zip(y.iter()) {
                let h = |k: usize| {
                    let g = f64::from(src[2 * k % 128]).min(7.);
                    let l = f64::from(src[2 * k % 128 + 1]).clamp(-7., 7.);
                    g * (1. + l) / (1. + (-1.702 * g).exp())
                };
                for (j, &actual) in dst.iter().enumerate() {
                    let expected = h(j) + h(288 + j) + h(799 - j) + 0.125;
                    assert!((f64::from(actual) - expected).abs() < 4e-5);
                }
            }
            assert!(output.view(..66)?.as_flat()[n * 128..]
                .iter()
                .all(|&v| v == -999.));
        }
    }
    Ok(())
}

#[test]
fn smallest_mx_scale() -> Result<(), Error> {
    let layer = Linear::from(MxFp4::from_parts([1, 32], vec![0x44; 16], vec![0])?);
    let x = layer.input(1..=1);
    let mut raw = Device::Scalar.prepare(&layer.forward(&x))?;
    let mut input = Device::Scalar.buffer_for(&x)?;
    let mut out = raw.output_buffer()?;
    let a = input.fill_rows(..1, |_, row| row[0] = 1.)?;
    assert_eq!(
        raw.run_into(x.bind(&a), &mut out)?.as_flat(),
        &[f32::MIN_POSITIVE]
    );
    #[cfg(any(tensil_cuda, tensil_metal))]
    for e in [0, 1, 253, 254] {
        let layer = Linear::from(MxFp4::from_parts([1, 32], vec![0x12; 16], vec![e])?);
        assert!(matches!(
            super::GPU.prepare(&layer.forward(&layer.input(1..=1))),
            Err(Error::Unsupported(s)) if s.ends_with("requires MXFP4 scales in 2..=252")
        ));
    }
    Ok(())
}

#[cfg(tensil_cuda)]
#[test]
#[ignore = "requires a physical CUDA device"]
fn cuda_mx_codes() -> Result<(), Error> {
    let device = Device::Cuda;
    let scales: Vec<_> = (2..=252).collect();
    let width = scales.len();
    let codes = [0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe].repeat(width * 2);
    let layer = Linear::from(MxFp4::from_parts([width, 32], codes, scales)?);
    let x = layer.input(1..=17);
    let mut raw = device.prepare(&layer.forward(&x))?;
    let mut input = device.buffer_for(&x)?;
    let mut out = raw.output_buffer()?;
    let rows = input.fill_rows(..16, |i, row| row[i] = 0.5)?;
    out.fill_rows(..17, |_, row| row.fill(-12345.))?;
    let before = ALLOCS.get();
    let y = raw.run_into(x.bind(&rows), &mut out)?;
    for (i, row) in y.iter().enumerate() {
        let mag = [0., 0.5, 1., 1.5, 2., 3., 4., 6.][i % 8];
        let signed = if i < 8 { mag } else { -mag };
        for (e, &v) in (2..=252).zip(row) {
            let want = 0.0 + (signed * f32::from_bits(e << 23)) * 0.5;
            assert_eq!(v.to_bits(), want.to_bits(), "code {i}, scale {e}");
        }
    }
    assert_eq!(ALLOCS.get(), before);
    assert!(out.view(..17)?.as_flat()[16 * width..]
        .iter()
        .all(|&v| v == -12345.));
    let r = RowInput::matrix(1..=17, width)?;
    let mut fused = device.prepare(layer.forward(&x).add(&r).relu())?;
    let mut skip = device.buffer_for(&r)?;
    let skip = skip.fill_rows(..1, |_, row| row.fill(f32::from_bits(1)))?;
    let rows = input.fill_rows(..1, |_, row| {
        row.fill(0.);
        row[2] = f32::from_bits(2);
        row[4] = f32::from_bits(1);
    })?;
    let result = fused.run_into((x.bind(&rows), r.bind(&skip)), &mut out)?;
    assert_eq!(result.as_flat()[127 - 2].to_bits(), 5);
    Ok(())
}

#[test]
fn malformed_weights() {
    assert!(Linear::dense([2, 3], vec![0.; 5]).is_err());
    for (k, code_len, scales) in [
        (33, 16, vec![127]),
        (32, 15, vec![127]),
        (64, 32, vec![127]),
        (32, 16, vec![255]),
    ] {
        assert!(MxFp4::from_parts([1, k], vec![0; code_len], scales).is_err());
    }
}

#[test]
#[ignore = "requires the pinned expert and independent oracle"]
fn checkpoint() -> Result<(), Box<dyn std::error::Error>> {
    let data = fs::read(env::var("TENSIL_EXPERT")?)?;
    assert_eq!(data.len(), 8 + 5760 * 90 * 17);
    assert_eq!(&data[..8], &[128, 22, 0, 0, 90, 0, 0, 0]);
    let (codes, scales) = data[8..].split_at(5760 * 90 * 16);
    let layer = Linear::from(MxFp4::from_parts(
        [5760, 2880],
        codes.to_vec(),
        scales.to_vec(),
    )?);
    let bytes = fs::read(env::var("TENSIL_ORACLE")?)?;
    assert_eq!(bytes.len(), 8 * 5760 * 4);
    let expected: Vec<_> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    check(Device::Scalar, &layer, &expected)?;
    #[cfg(tensil_metal)]
    check(Device::Metal, &layer, &expected)?;
    #[cfg(tensil_cuda)]
    {
        check(Device::Cuda, &layer, &expected)?;
        super::check_gpu_rounding(&layer, expected.len() / 8)?;
    }
    Ok(())
}
