use crate::{heap::HEAP, Device, Dim, Element, Input, Outputs, Result, Tensor};
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

const WORD: [usize; 3] = [1024, 768, 64];
const BYTE: [usize; 3] = [3001, 7, 1021];

#[cfg(tensil_cuda)]
#[test]
#[ignore]
fn dump() -> Result<()> {
    for (name, source) in [
        ("word", super::fixed_source::<u16>(WORD.map(|x| x as u32))?),
        ("byte", super::fixed_source::<u8>(BYTE.map(|x| x as u32))?),
        ("generic", super::concat_source()?),
    ] {
        std::fs::write(
            std::path::Path::new(&std::env::var_os("DUMP").unwrap()).join(name),
            source.as_bytes(),
        )
        .unwrap();
    }
    Ok(())
}

fn stamp() -> u128 {
    #[cfg(tensil_cuda)]
    {
        unsafe extern "C" {
            fn clock_gettime(clock: i32, ts: *mut i64) -> i32;
        }
        let mut ts = [0; 2];
        assert_eq!(unsafe { clock_gettime(1, ts.as_mut_ptr()) }, 0);
        ts[0] as u128 * 1_000_000_000 + ts[1] as u128
    }
    #[cfg(not(tensil_cuda))]
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos()
}

fn case<T: Element + Eq>(device: Device, mut w: [usize; 3], mode: &str) -> Result<()> {
    if mode == "swap" {
        w.swap(0, 1);
    }
    let nrows = if mode == "short" { 511 } else { 512 };
    let rows = if mode == "dynamic" {
        Dim::dynamic(1..=nrows)?
    } else {
        nrows.into()
    };
    let mut ws = device.workspace()?;
    let [a, b, c] = w.map(|n| Input::<2, T>::new((rows, n)).unwrap());
    let mut outputs = Outputs::new();
    let result = outputs.request(&Tensor::concat(
        &[&Tensor::input(&a), &Tensor::input(&b), &Tensor::input(&c)],
        1,
    )?);
    #[cfg(tensil_cuda)]
    super::STOCK_STRIDED.set(mode == "ptx");
    #[cfg(tensil_metal)]
    if mode == "failure" {
        super::FAIL_SOURCE.set(Some(c"concat_part"));
    }
    let t = Instant::now();
    let prepared = outputs.prepare(&mut ws);
    let prep = t.elapsed().as_nanos();
    #[cfg(tensil_cuda)]
    {
        // Keep short controls alive until the parent has captured the loader maps.
        use std::io::Read;
        let mut go = [0];
        std::io::stdin().read_exact(&mut go).unwrap();
        assert_eq!(go, [1]);
    }
    if mode == "invalid" {
        assert!(matches!(prepared, Err(crate::Error::Unsupported(s)) if s.contains("_CONCAT:")));
        eprintln!("invalid rejected");
        return Ok(());
    }
    let plan = prepared?;
    let mut dst = result.reserve(device)?;
    let mut sets = Vec::new();
    for salt in [0u32, 0x5a5a] {
        let value = |p: usize, i: usize| {
            let x = (i as u32).wrapping_mul(2654435761);
            T::raw(x ^ (x >> 16) ^ salt ^ (p as u32 * 73))
        };
        let mut inputs = [a.reserve(device)?, b.reserve(device)?, c.reserve(device)?];
        for (p, input) in inputs.iter_mut().enumerate() {
            input.fill([nrows, w[p]], |i| value(p, i))?;
        }
        let mut expected = Vec::new();
        for row in 0..nrows {
            for (p, &n) in w.iter().enumerate() {
                expected.extend((row * n..(row + 1) * n).map(|i| value(p, i)));
            }
        }
        sets.push((inputs, expected));
    }
    #[cfg(tensil_cuda)]
    {
        super::DISPATCHES.set(0);
        super::LAUNCHES.set(0);
    }
    #[cfg(tensil_metal)]
    super::bf16_route(true);
    let mut run = |i: usize| -> Result<u128> {
        let ([x, y, z], expected) = &sets[i % 2];
        let before = HEAP.load(Relaxed);
        let t = Instant::now();
        plan.run(
            &mut ws,
            (a.bind(x), b.bind(y), c.bind(z)),
            [result.bind(&mut dst)],
        )?;
        let out = dst.read()?;
        let ns = t.elapsed().as_nanos();
        if i >= 2 {
            assert_eq!(HEAP.load(Relaxed), before);
        }
        assert!(out == expected);
        Ok(ns)
    };
    let first = run(0)? + run(1)?;
    let mut warm = 0;
    let mut warm_ns = 0;
    let mut retained = Vec::new();
    let mut total = 0;
    let mut begin = 0;
    if mode == "time" {
        retained.reserve_exact(100_000);
        while warm_ns < 1_000_000_000 || warm % 2 != 0 {
            warm_ns += run(2 + warm)?;
            warm += 1;
        }
        begin = stamp();
        while total < 2_000_000_000 || retained.len() < 22 || retained.len() % 2 != 0 {
            assert!(retained.len() < retained.capacity());
            let ns = run(2 + retained.len())?;
            total += ns;
            retained.push(ns);
        }
    }
    let end = stamp();
    eprintln!("prepare {prep} first_pair {first} warm {warm} {warm_ns} timed {} {total} {begin} {end} heap 0",retained.len());
    #[cfg(tensil_metal)]
    eprintln!("route {}", super::bf16_route(false));
    #[cfg(tensil_cuda)]
    {
        assert_eq!(super::LAUNCHES.get(), 2 + warm + retained.len());
        assert_eq!(super::LAUNCHES.get(), super::DISPATCHES.get());
        eprintln!(
            "route {} {}",
            super::EXPECTED.get().1,
            super::DISPATCHES.get()
        );
    }
    #[cfg(not(any(tensil_metal, tensil_cuda)))]
    eprintln!("route scalar");
    for n in retained {
        eprintln!("{n}");
    }
    Ok(())
}

fn cell(mode: &str) -> Result<()> {
    #[cfg(tensil_metal)]
    let device = Device::Metal;
    #[cfg(tensil_cuda)]
    let device = Device::Cuda;
    #[cfg(not(any(tensil_metal, tensil_cuda)))]
    let device = Device::Scalar;
    match std::env::var("CELL").unwrap().as_str() {
        "1" => case::<u16>(device, WORD, mode),
        "2" => case::<u8>(device, BYTE, mode),
        _ => panic!("unknown cell"),
    }
}

#[test]
#[ignore]
fn grid() -> Result<()> {
    cell(&std::env::var("MODE").unwrap())
}

#[cfg(tensil_metal)]
#[test]
#[ignore]
fn shipping_layouts() -> Result<()> {
    let _guard = super::COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let check = |mode: &str, counts: &str, fallbacks: &str| -> Result<()> {
        cell(mode)?;
        let route = super::bf16_route(true);
        assert!(
            route.contains(&format!(
                r#""implementations":{{"kernel:concat_part":{counts}}}"#
            )),
            "{route}"
        );
        assert!(
            route.contains(&format!(r#""implementation_fallbacks":{fallbacks}"#)),
            "{route}"
        );
        assert!(route.contains(r#""missing_implementation":0"#), "{route}");
        Ok(())
    };
    super::set_m2(Some(true));
    match std::env::var("TENSIL_METAL_CONCAT").as_deref() {
        Err(std::env::VarError::NotPresent) => check("fixed", "[6,0]", "{}")?,
        Ok("stock") => check("fixed", "[6,0]", "{}")?,
        Ok("generated") => {
            check("fixed", "[0,6]", "{}")?;
            for mode in ["dynamic", "short", "swap"] {
                check(mode, "[6,0]", "{}")?;
            }
            super::M2_CORES.set(Some(8));
            check("fixed", "[6,0]", "{}")?;
            super::set_m2(Some(false));
            check("fixed", "[6,0]", "{}")?;
            super::set_m2(Some(true));
            check("failure", "[6,0]", r#"{"concat_part":1}"#)?;
        }
        _ => {
            check("dynamic", "[6,0]", "{}")?;
            cell("invalid")?;
        }
    }
    Ok(())
}
