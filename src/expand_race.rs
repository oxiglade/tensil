use crate::heap::HEAP;
use crate::{Device, Dim, Input, Linear, Outputs, Result, Tensor};
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

#[cfg(tensil_metal)]
thread_local!(pub(super) static FAIL_INSTALL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });
#[cfg(tensil_metal)]
thread_local!(pub(super) static OFFSET: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

#[test]
#[ignore]
fn grid() -> Result<()> {
    #[cfg(tensil_metal)]
    let device = Device::Metal;
    #[cfg(not(tensil_metal))]
    let device = Device::Scalar;
    let mode = std::env::var("MODE").unwrap();
    let cell: usize = std::env::var("CELL").unwrap().parse().unwrap();
    let (mut rows, k, n) = [
        (32, 1536, 256),
        (32, 1536, 1536),
        (32, 1536, 8960),
        (32, 8960, 1536),
        (512, 1536, 256),
        (512, 8960, 1536),
    ][cell - 1];
    if mode == "neighbor" {
        rows = 64;
    }
    if mode == "rows" {
        rows = std::env::var("ROWS").unwrap().parse().unwrap();
        assert!(matches!(rows, 1 | 32 | 33 | 511 | 513));
    }
    let weights = |salt: u32| {
        let data = (0..n * k)
            .map(|i| {
                let a = (i as u32 ^ salt).wrapping_mul(0x9e3779b1);
                let b = (a ^ (a >> 16)).wrapping_mul(0x85ebca6b);
                ((b >> 16) as u16 & 0x81ff) | 0x3c00
            })
            .collect();
        Linear::dense_bf16([n, k], data)
    };
    let input = Input::new((Dim::dynamic(1..=rows.max(512))?, k))?;
    let x = Tensor::input(&input);
    let mut y = x.project(&weights(7)?)?;
    if mode == "offset" {
        #[cfg(tensil_metal)]
        OFFSET.set(true);
        y = (&y.silu() * &x.project(&weights(103)?)?)?;
    }
    let mut outputs = Outputs::new();
    let output = outputs.request(&y);
    let mut ws = device.workspace()?;
    #[cfg(tensil_metal)]
    match mode.as_str() {
        "source" => super::FAIL_SOURCE.set(Some(c"expand")),
        "install" => FAIL_INSTALL.set(true),
        "cores" => super::M5_RESIDUAL_ADD.set(Some((true, 32))),
        _ => (),
    }
    let t = Instant::now();
    let prepared = outputs.prepare(&mut ws);
    let prep = t.elapsed().as_nanos();
    if mode == "invalid" {
        assert!(matches!(
            prepared,
            Err(crate::Error::Unsupported(
                "TENSIL_M5_EXPAND: expected stock"
            ))
        ));
        eprintln!("invalid rejected");
        return Ok(());
    }
    let plan = prepared?;
    let mut dst = output.reserve(device)?;
    let mut sets = [input.reserve(device)?, input.reserve(device)?];
    for (j, src) in sets.iter_mut().enumerate() {
        src.fill([rows, k], |i| {
            let h = (i as u32 ^ (j as u32 + 91)).wrapping_mul(0x9e3779b1);
            (h >> 8) as f32 / 4194304. - 2.
        })?;
    }
    #[cfg(tensil_metal)]
    eprintln!("prepared {}", super::bf16_route(true));
    let mut bits: Vec<Vec<u32>> = Vec::new();
    let mut run = |i: usize| -> Result<u128> {
        let j = i % 2;
        let heap = HEAP.load(Relaxed);
        let t = Instant::now();
        plan.run(&mut ws, [input.bind(&sets[j])], [output.bind(&mut dst)])?;
        let values = dst.read()?;
        let ns = t.elapsed().as_nanos();
        assert_eq!(values.len(), rows * n);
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
