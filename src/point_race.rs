use crate::heap::HEAP;
use crate::{Device, Input, Outputs, Result, Tensor};
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

#[test]
#[ignore]
fn grid() -> Result<()> {
    #[cfg(tensil_metal)]
    let device = Device::Metal;
    #[cfg(not(tensil_metal))]
    let device = Device::Scalar;
    let mode = std::env::var("MODE").unwrap();
    let cell: usize = std::env::var("CELL").unwrap().parse().unwrap();
    let neighbor = mode == "neighbor";
    let n = if neighbor { 34 } else { 33 };
    let rows = if neighbor { 31 } else { 32 };
    let input = if cell == 6 {
        Input::new((1, 1, rows, 8960))?
    } else {
        Input::new((2, 6, 1, n))?
    };
    let rhs = Input::new((2, 6, 1, 1))?;
    let (x, b) = (Tensor::input(&input), Tensor::input(&rhs));
    let y = match cell {
        1 => &x * (1. / 128f32.sqrt()),
        2 => x.mask_causal()?,
        3 => (&x - &b)?,
        4 => x.exp(),
        5 => (&x / &b)?,
        6 => x.silu(),
        _ => unreachable!(),
    };
    let mut outputs = Outputs::new();
    let output = outputs.request(&y);
    let mut ws = device.workspace()?;
    #[cfg(tensil_metal)]
    match mode.as_str() {
        "source" => super::FAIL_SOURCE.set(Some(c"pointwise")),
        "cores" => super::M5_RESIDUAL_ADD.set(Some((true, 32))),
        _ => (),
    }
    let t = Instant::now();
    let prepared = outputs.prepare(&mut ws);
    let prep = t.elapsed().as_nanos();
    if mode == "invalid" {
        assert!(matches!(
            prepared,
            Err(crate::Error::Unsupported("TENSIL_M5_GENERIC_POINT"))
        ));
        eprintln!("invalid rejected");
        return Ok(());
    }
    let plan = prepared?;
    let mut dst = output.reserve(device)?;
    let mut rhs_data = rhs.reserve(device)?;
    rhs_data.fill([2, 6, 1, 1], |i| (i + 1) as f32 + 0.125)?;
    let mut sets = [input.reserve(device)?, input.reserve(device)?];
    for (j, src) in sets.iter_mut().enumerate() {
        let value = |i: usize| {
            let h = (i as u32 ^ (j as u32 + 91)).wrapping_mul(0x9e3779b1);
            if i == 0 {
                -0.
            } else {
                (h >> 8) as f32 / 1048576. - 8.
            }
        };
        if cell == 6 {
            src.fill([1, 1, rows, 8960], value)?;
        } else {
            src.fill([2, 6, 1, n], value)?;
        }
    }
    #[cfg(tensil_metal)]
    eprintln!("prepared {}", super::bf16_route(true));
    let mut bits: Vec<Vec<u32>> = Vec::new();
    let mut run = |i: usize| -> Result<u128> {
        let j = i % 2;
        let heap = HEAP.load(Relaxed);
        let t = Instant::now();
        if matches!(cell, 3 | 5) {
            plan.run(
                &mut ws,
                [input.bind(&sets[j]), rhs.bind(&rhs_data)],
                [output.bind(&mut dst)],
            )?;
        } else {
            plan.run(&mut ws, [input.bind(&sets[j])], [output.bind(&mut dst)])?;
        }
        let values = dst.read()?;
        let ns = t.elapsed().as_nanos();
        assert_eq!(values.len(), if cell == 6 { rows * 8960 } else { 12 * n });
        if i < 2 {
            assert!(values.iter().all(|v| v.is_finite()) && values.iter().any(|v| *v != 0.));
            bits.push(values.iter().map(|v| v.to_bits()).collect());
        } else {
            assert_eq!(HEAP.load(Relaxed), heap);
            assert!(values
                .iter()
                .map(|v| v.to_bits())
                .eq(bits[j].iter().copied()));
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
            let ns = run(2 + warm + retained.len())?;
            total += ns;
            retained.push(ns);
        }
    }
    let end = stamp();
    for words in bits {
        let hash = words.iter().fold(0xcbf29ce484222325u64, |h, &v| {
            (h ^ v as u64).wrapping_mul(0x100000001b3)
        });
        eprintln!("bits {hash:016x}");
        if mode != "time" {
            use std::fmt::Write;
            let mut line = String::with_capacity(8 * words.len());
            for v in words {
                write!(line, "{v:08x}").unwrap();
            }
            eprintln!("words {line}");
        }
    }
    eprintln!(
        "prepare {prep} first_pair {first} warm {warm} {warm_ns} timed {} {total} {begin} {end} heap 0",
        retained.len()
    );
    #[cfg(tensil_metal)]
    eprintln!("route {}", super::bf16_route(true));
    for ns in retained {
        eprintln!("{ns}");
    }
    Ok(())
}
