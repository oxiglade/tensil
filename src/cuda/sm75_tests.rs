use super::*;
use crate::rows::bytes;

pub(super) fn sample(i: usize) -> f32 {
    let mut bits = (i as u32).wrapping_mul(2654435761);
    bits = (bits ^ (bits >> 16)).wrapping_mul(0x85ebca6b);
    let magnitude = 0.06 + (bits & 65535) as f32 * 0.000001;
    if bits >> 31 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

fn upload(values: &[f32]) -> Result<Allocation> {
    let a = Allocation::new(size_of_val(values))?;
    a.upload(bytes(values))?;
    Ok(a)
}

fn check_output(
    a: &Allocation,
    count: usize,
    mut expected: impl FnMut(usize) -> (Option<f32>, f64),
) -> Result<()> {
    assert_eq!(a.bytes, count * 4);
    let mut data = vec![0; a.bytes];
    a.download(&mut data)?;
    for (i, &chunk) in data.as_chunks::<4>().0.iter().enumerate() {
        let got = f32::from_ne_bytes(chunk);
        let (ordered, reference) = expected(i);
        assert!(
            got.is_finite() && reference.is_finite() && (got as f64 - reference).abs() <= 0.002,
            "{i}: {got} vs {reference}"
        );
        if let Some(value) = ordered {
            assert_eq!(got.to_bits(), value.to_bits(), "{i}: {got} vs {value}");
        }
    }
    Ok(())
}

fn reduce(values: &mut [f32]) -> f32 {
    let mut d = values.len() / 2;
    while d != 0 {
        for i in 0..d {
            values[i] += values[i + d];
        }
        d /= 2;
    }
    values[0]
}

fn decode(x: &[f32], w: &[f32]) -> f32 {
    let mut sums = [0f32; 256];
    for (i, (&a, &b)) in x.iter().zip(w).enumerate() {
        let lane = &mut sums[(i / 2) % 256];
        *lane = a.mul_add(b, *lane);
    }
    let mut warps = [0f32; 8];
    for (warp, lanes) in warps.iter_mut().zip(sums.as_chunks_mut::<32>().0) {
        *warp = reduce(lanes);
    }
    reduce(&mut warps)
}

pub(super) fn pattern(len: usize, seed: usize) -> Vec<u16> {
    (0..len)
        .map(|i| (sample(i + seed).to_bits() >> 16) as u16)
        .collect()
}

fn weights(k: usize, n: usize, seed: usize) -> Result<(Linear, Vec<f32>)> {
    let pattern = pattern(k * n, seed);
    let w = Linear::dense_bf16([n, k], pattern.clone())?;
    Ok((
        w,
        pattern
            .into_iter()
            .map(|b| f32::from_bits((b as u32) << 16))
            .collect(),
    ))
}

fn dot64(x: &[f32], w: &[f32]) -> f64 {
    x.iter().zip(w).map(|(&a, &b)| a as f64 * b as f64).sum()
}

#[test]
fn decode_and_score_fixtures_distinguish_reordering() {
    let x: Vec<_> = (0..1536).map(sample).collect();
    let w: Vec<_> = (0..1536)
        .map(|i| f32::from_bits(sample(i + 37).to_bits() & 0xffff0000))
        .collect();
    let chain = x.iter().zip(&w).fold(0f32, |s, (&a, &b)| a.mul_add(b, s));
    assert_ne!(decode(&x, &w).to_bits(), chain.to_bits());
    let k: Vec<_> = (0..128).map(|i| sample(i + 104)).collect();
    let sum = |p| (p..128usize).step_by(2).fold(0f32, |s, j| s + x[j] * k[j]);
    let serial = (0..128).fold(0f32, |s, j| s + x[j] * k[j]);
    assert_ne!((sum(0) + sum(1)).to_bits(), serial.to_bits());
}

#[cfg(tensil_sm75_fast)]
#[test]
#[ignore = "requires sm75 and NVRTC without cuBLAS"]
fn missing_blas_only_blocks_matched_calls() -> Result<()> {
    let mut ws = Workspace::new()?;
    let _current = ws.context.push()?;
    assert!(ws.context.fast()?);
    let (other, _) = weights(1536, 8960, 7)?;
    let other = Plan::new(&other, false)?;
    let (down, _) = weights(8960, 1536, 11)?;
    let down = Plan::new(&down, false)?;
    let input = upload(&vec![0.125; 512 * 8960])?;
    let mut output = upload(&vec![f32::NAN; 512 * 8960])?;
    other.reserve(&mut ws, 513)?;
    assert!(ws.blas().is_none());
    down.reserve(&mut ws, 31)?;
    assert!(ws.partials.is_none());
    down.reserve(&mut ws, 513)?;
    assert!(ws.blas().is_none());
    for (p, rows) in [
        (&other, 512),
        (&down, 32),
        (&down, 512),
        (&down, 33),
        (&other, 512),
    ] {
        let result = unsafe { p.enqueue(&ws, &input, None, &mut output, rows) };
        ws.drain();
        if p.inputs == 8960 && rows == 512 {
            assert!(matches!(
                result,
                Err(Error::Device("sm_75 P512 requires cuBLAS 12"))
            ));
        } else {
            result?;
        }
    }
    Ok(())
}

#[cfg(feature = "cuda-sm61-split")]
#[test]
#[ignore = "requires sm61 and NVRTC"]
fn sm61_split_down() -> Result<()> {
    let mut ws = Workspace::new()?;
    assert!(ws.context.is_sm61()?);
    let _current = ws.context.push()?;
    projections(&mut ws, &[(8960, 1536)])
}

fn projections(ws: &mut Workspace, shapes: &[(usize, usize)]) -> Result<()> {
    for &(k, n) in shapes {
        let (layer, w) = weights(k, n, 37)?;
        let plan = Plan::new(&layer, false)?;
        plan.reserve(ws, 32)?;
        for (m, residual) in [(1, false), (1, true), (32, false), (32, true)] {
            if m == 32 && n != 1536 {
                continue;
            }
            let x: Vec<_> = (0..m * k).map(sample).collect();
            let input = upload(&x)?;
            let r = upload(&vec![0.25; m * n])?;
            let mut out = upload(&vec![f32::NAN; m * n])?;
            if let Some(p) = &ws.partials {
                p.upload(bytes(&vec![f32::NAN; p.bytes / 4]))?;
            }
            unsafe {
                plan.enqueue(ws, &input, residual.then_some(&r), &mut out, m)?;
            }
            ws.drain();
            let mut refs = Vec::new();
            let mut slabs = Vec::new();
            for row in x.chunks_exact(k) {
                for col in w.chunks_exact(k) {
                    let exact = dot64(row, col);
                    let ordered = if m == 1 {
                        decode(row, col)
                    } else if k == 1536 {
                        row.iter().zip(col).fold(0f32, |s, (&a, &b)| s + a * b)
                    } else if residual {
                        row.iter()
                            .zip(col)
                            .fold(0f32, |s, (&a, &b)| a.mul_add(b, s))
                    } else {
                        let mut partials = [0f32; 8];
                        for (z, (a, b)) in row
                            .as_chunks::<1120>()
                            .0
                            .iter()
                            .zip(col.as_chunks::<1120>().0)
                            .enumerate()
                        {
                            partials[z] = a.iter().zip(b).fold(0f32, |s, (&x, &y)| x.mul_add(y, s));
                            slabs.push((Some(partials[z]), dot64(a, b)));
                        }
                        partials.into_iter().reduce(|a, b| a + b).unwrap()
                    };
                    refs.push(if residual {
                        (Some((ordered + 0.25).max(0.)), (exact + 0.25).max(0.))
                    } else {
                        (Some(ordered), exact)
                    });
                }
            }
            check_output(&out, m * n, |i| refs[i])?;
            if !slabs.is_empty() {
                check_output(ws.partials.as_ref().unwrap(), 8 * m * n, |i| {
                    slabs[i % (m * n) * 8 + i / (m * n)]
                })?;
            }
        }
    }
    Ok(())
}

#[cfg(tensil_sm75_fast)]
#[test]
#[ignore = "requires sm75 and NVRTC"]
fn projections_and_gated() -> Result<()> {
    let mut ws = Workspace::new()?;
    assert!(ws.context.fast()?);
    let _current = ws.context.push()?;
    projections(
        &mut ws,
        &[(1536, 256), (1536, 8960), (1536, 1536), (8960, 1536)],
    )?;
    let (gate, g) = weights(1536, 8960, 19)?;
    let (up, u) = weights(1536, 8960, 71)?;
    let plan = Gated::new(&gate, &up)?;
    Gated::reserve(&mut ws, 32)?;
    let x: Vec<_> = (0..32 * 1536).map(sample).collect();
    let input = upload(&x)?;
    let mut out = upload(&vec![f32::NAN; 32 * 8960])?;
    unsafe {
        plan.enqueue(&ws, &input, &mut out, 32)?;
    }
    ws.drain();
    let mut refs = Vec::new();
    for row in x.as_chunks::<1536>().0 {
        for (a, b) in g.as_chunks::<1536>().0.iter().zip(u.as_chunks::<1536>().0) {
            let v = dot64(row, a);
            refs.push(v / (1. + (-v).exp()) * dot64(row, b));
        }
    }
    check_output(&out, 32 * 8960, |i| (None, refs[i]))
}

#[cfg(tensil_sm75_fast)]
#[test]
#[ignore = "requires sm75 and NVRTC"]
fn score_tails_and_offsets() -> Result<()> {
    use crate::rows::RunSize;
    let ws = Workspace::new()?;
    assert!(ws.context.fast()?);
    let _current = ws.context.push()?;
    let plan = MatmulPlan::new(false)?;
    let q: Vec<_> = (0..1536).map(sample).collect();
    let lhs = upload(&q)?;
    for n in [1, 31, 32, 33, 513] {
        let mut size = RunSize {
            rank: 4,
            width: 128,
            rows: 12 * n,
            ..Default::default()
        };
        size.shape[..4].copy_from_slice(&[2, 6, 1, n]);
        size.strides[..4].copy_from_slice(&[768, 128, 1536, 1]);
        size.rhs_strides[..4].copy_from_slice(&[128, 0, 1, 256]);
        let offset = 7;
        let k: Vec<_> = (0..offset + n * 256)
            .map(|j| sample(j as usize + 97))
            .collect();
        let rhs = upload(&k)?;
        let mut out = upload(&vec![f32::NAN; size.rows as usize])?;
        unsafe {
            plan.enqueue(&ws, &lhs, &rhs, &mut out, &size, offset)?;
        }
        ws.drain();
        let n = n as usize;
        check_output(&out, 12 * n, |i| {
            let head = i / n;
            let a = &q[head * 128..][..128];
            let b = &k[offset as usize + i % n * 256 + head / 6 * 128..][..128];
            let sum = |p| (p..128usize).step_by(2).fold(0f32, |s, j| s + a[j] * b[j]);
            (Some(sum(0) + sum(1)), dot64(a, b))
        })?;
        assert!(unsafe { plan.enqueue(&ws, &lhs, &rhs, &mut out, &size, offset + 1) }.is_err());
    }
    Ok(())
}
