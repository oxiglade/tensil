use crate::heap::HEAP;
use crate::{Device, Dim, Input, Linear, Outputs, Result, Tensor};
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

#[cfg(tensil_metal)]
thread_local!(pub(super) static LANES: std::cell::Cell<u32> = const { std::cell::Cell::new(0) });

const H: usize = 1536;
fn weight(col: usize, j: usize) -> f32 {
    ((col * 13 + j * 7 + col * j) % 31) as f32 - 15.
}
fn bias(col: usize) -> f32 {
    (col % 5) as f32 - 2.
}
fn index(row: usize, seed: usize) -> usize {
    (row * 37 + seed * 157 + 3) % H
}
fn rotation(i: usize) -> f32 {
    let m = match (i / 4) % 4 {
        0 => [-0., 0., -0., -0.],
        1 => [1., 0., 0., 1.],
        2 => [0., -1., 1., 0.],
        _ => [0.5, 0.25, -0.25, 0.5],
    };
    m[i % 4]
}

fn expected(n: usize, width: usize, seed: usize, prefix: usize, rotate: bool) -> Vec<u32> {
    let mut out = vec![(-97f32).to_bits(); prefix * width];
    for row in 0..n {
        let value = |c| weight(c, index(row, seed)) + bias(c);
        for col in 0..width {
            let v = if rotate {
                let pair = col % 64;
                let a = col / 128 * 128 + pair;
                let m = row * 256 + pair * 4 + col % 128 / 64 * 2;
                (0. + rotation(m) * value(a)) + (0. + rotation(m + 1) * value(a + 64))
            } else {
                value(col)
            };
            out.push(v.to_bits());
        }
    }
    out
}

#[test]
#[ignore]
fn grid() -> Result<()> {
    #[cfg(tensil_metal)]
    let device = Device::Metal;
    #[cfg(not(tensil_metal))]
    let device = Device::Scalar;
    let mode = std::env::var("MODE").unwrap();
    #[cfg(tensil_metal_test_hooks)]
    if std::env::var_os("TENSIL_METAL_ROUTE").as_deref() == Some("m5max".as_ref()) {
        super::M5_RESIDUAL_ADD.set(Some((true, 40)));
    }
    let n = match std::env::var("CELL").unwrap().as_str() {
        "1" => 1,
        "2" => 512,
        "3" => 32,
        _ => panic!(),
    };
    let prefix = match mode.as_str() {
        "offset" => 17,
        _ if n == 1 => 32,
        _ => 0,
    };
    let tokens = Dim::dynamic(1..=512)?;
    let keys = Dim::dynamic(1..=1024)?;
    let x = Input::new((tokens, H))?;
    let v = Input::new((tokens, H))?;
    let rot = Input::new((tokens, 1, 64, 2, 2))?;
    let project = |slot: &Input<2>, width: usize| -> Result<Tensor<2>> {
        let w = (0..width * H)
            .map(|i| (weight(i / H, i % H).to_bits() >> 16) as u16)
            .collect();
        let p = Tensor::input(slot).project(&Linear::dense_bf16([width, H], w)?)?;
        &p + &Tensor::constant_owned([width], (0..width).map(bias).collect())?
    };
    let rotate = |width| -> Result<Tensor<2>> {
        let pairs = project(&x, width)?
            .reshape((tokens, width / 128, 2, 64, 1))?
            .swap_axes(2, 3)?;
        Tensor::input(&rot)
            .matmul(&pairs)?
            .swap_axes(2, 3)?
            .reshape((tokens, width))
    };
    let mut outputs = Outputs::new();
    let q = outputs.request(&rotate(H)?);
    let (_, k) = rotate(256)?.append_rows(keys, &mut outputs)?;
    let value = if n == 512 {
        None
    } else {
        Some(project(&v, 256)?.append_rows(keys, &mut outputs)?.1)
    };
    let mut ws = device.workspace()?;
    #[cfg(tensil_metal)]
    if mode == "failure" {
        super::FAIL_SOURCE.set(Some(c"post_qkv"));
    }
    let t = Instant::now();
    let prepared = outputs.prepare(&mut ws);
    let prep = t.elapsed().as_nanos();
    if mode == "invalid" {
        assert!(matches!(
            prepared,
            Err(crate::Error::Unsupported(
                "TENSIL_M5_POST_QKV: expected stock"
            ))
        ));
        eprintln!("invalid rejected");
        return Ok(());
    }
    let plan = prepared?;
    #[cfg(tensil_metal)]
    assert_eq!(LANES.get(), 256);
    let mut qb = q.reserve(device)?;
    let mut kb = k.reserve(device)?;
    let mut vb = value.as_ref().map(|y| y.reserve(device)).transpose()?;
    let mut rb = rot.reserve(device)?;
    rb.fill([n, 1, 64, 2, 2], rotation)?;
    let mut sets = Vec::new();
    for seed in 0..2 {
        let mut xb = x.reserve(device)?;
        let mut src = v.reserve(device)?;
        xb.fill([n, H], |i| f32::from(i % H == index(i / H, seed)))?;
        src.fill([n, H], |i| f32::from(i % H == index(i / H, seed + 2)))?;
        let want = [
            expected(n, H, seed, 0, true),
            expected(n, 256, seed, prefix, true),
            if value.is_some() {
                expected(n, 256, seed + 2, prefix, false)
            } else {
                Vec::new()
            },
        ];
        sets.push((xb, src, want));
    }
    #[cfg(tensil_metal)]
    super::bf16_route(true);
    let mut run = |i: usize| -> Result<u128> {
        let (xb, src, want) = &sets[i % 2];
        for buffer in std::iter::once(&mut kb).chain(vb.iter_mut()) {
            if prefix == 0 {
                buffer.clear();
            } else {
                buffer.fill([prefix, 256], |_| -97.)?;
            }
        }
        let heap = HEAP.load(Relaxed);
        let t = Instant::now();
        let args = (x.bind(xb), rot.bind(&rb));
        if let (Some(y), Some(buf)) = (&value, &mut vb) {
            plan.run(
                &mut ws,
                (args.0, args.1, v.bind(src)),
                [q.bind(&mut qb), k.bind(&mut kb), y.bind(buf)],
            )?;
        } else {
            plan.run(&mut ws, args, [q.bind(&mut qb), k.bind(&mut kb)])?;
        }
        let out = [
            qb.read()?,
            kb.read()?,
            match &mut vb {
                Some(buf) => buf.read()?,
                None => &[],
            },
        ];
        let ns = t.elapsed().as_nanos();
        if i >= 2 {
            assert_eq!(heap, HEAP.load(Relaxed));
        } else {
            let digest = out
                .into_iter()
                .flatten()
                .fold(0xcbf29ce484222325u64, |h, v| {
                    (h ^ v.to_bits() as u64).wrapping_mul(0x100000001b3)
                });
            eprintln!("bits {digest:016x}");
        }
        for (result, words) in out.into_iter().zip(want) {
            assert!(result.iter().map(|x| x.to_bits()).eq(words.iter().copied()));
        }
        Ok(ns)
    };
    let first = run(0)? + run(1)?;
    let (mut warm, mut warm_ns, mut begin, mut total) = (0, 0, 0, 0);
    const MAX_SAMPLES: usize = 500_000;
    let mut retained = Vec::with_capacity(MAX_SAMPLES);
    let stamp = || {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    };
    if mode == "time" {
        let seconds: u128 = std::env::var("VISIT_S").unwrap().parse().unwrap();
        assert!(matches!(seconds, 2 | 4));
        while warm_ns < 1_000_000_000 || warm % 2 != 0 {
            warm_ns += run(2 + warm)?;
            warm += 1;
        }
        begin = stamp();
        while total < seconds * 1_000_000_000 || retained.len() < 22 || retained.len() % 2 != 0 {
            assert!(retained.len() < MAX_SAMPLES);
            let ns = run(2 + retained.len())?;
            total += ns;
            retained.push(ns);
        }
    }
    let end = stamp();
    eprintln!("prepare {prep} first_pair {first} warm {warm} {warm_ns} timed {} {total} {begin} {end} heap 0",retained.len());
    #[cfg(tensil_metal)]
    {
        let route = super::bf16_route(true);
        if mode == "hosted" {
            for (kernel, enabled) in [
                ("post_qkv", super::M5_POST_QKV),
                ("decode_gemv", super::M5_DECODE_GEMV),
            ] {
                let key = format!("TENSIL_M5_{}", kernel.to_ascii_uppercase());
                let counts = if enabled && std::env::var_os(key).is_none() {
                    "[0,6]"
                } else {
                    "[6,0]"
                };
                assert!(
                    route.contains(&format!("\"kernel:{kernel}\":{counts}")),
                    "{route}"
                );
            }
            assert!(route.contains("\"implementation_fallbacks\":{}"), "{route}");
        }
        eprintln!("route {route}");
    }
    for ns in retained {
        eprintln!("{ns}");
    }
    Ok(())
}
