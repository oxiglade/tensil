use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::thread;
use std::time::Instant;
use tensil::{Device, Dim, Error, Input, Linear, Outputs, Tensor};

mod driver;
use driver::{Memory, Plan, Source};

struct Count;
thread_local! { static ALLOCS: Cell<usize> = const { Cell::new(0) }; }
#[global_allocator]
static ALLOCATOR: Count = Count;
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.set(ALLOCS.get() + 1);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn scalar(
    weights: Vec<f32>,
    k: usize,
    n: usize,
    xs: &[f32],
    rs: &[f32],
) -> Result<[Vec<f32>; 2], Error> {
    let rows = xs.len() / k;
    let layer = Linear::dense([n, k], weights)?;
    let dim = Dim::dynamic(1..=rows)?;
    let (x, r) = (Input::new((dim, k))?, Input::new((dim, n))?);
    let raw = Tensor::input(&x).project(&layer)?;
    let fused = raw.add(&Tensor::input(&r))?.relu();
    let mut outputs = Outputs::new();
    let (y, z) = (outputs.request(&raw), outputs.request(&fused));
    let device = Device::Scalar;
    let mut exec = outputs.prepare_in(device.workspace()?, usize::MAX)?;
    let (mut input, mut skip) = (x.reserve(device)?, r.reserve(device)?);
    let (mut out, mut sum) = (y.reserve(device)?, z.reserve(device)?);
    input.fill_with([rows, k], |dst| {
        dst.copy_from_slice(xs);
        Ok(())
    })?;
    skip.fill_with([rows, n], |dst| {
        dst.copy_from_slice(&rs[..rows * n]);
        Ok(())
    })?;
    exec.run((&input, &skip), [y.bind(&mut out), z.bind(&mut sum)])?;
    Ok([out.read()?.to_vec(), sum.read()?.to_vec()])
}

fn fixture() -> impl FnMut(usize) -> Vec<f32> {
    let mut seed = 0xa51c_929fu32;
    move |len| {
        (0..len)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                (seed as i32 % 7919) as f32 / 7919.
            })
            .collect::<Vec<_>>()
    }
}

fn check(k: usize, n: usize, batches: &[usize]) -> Result<(), Error> {
    let max = *batches.iter().max().unwrap();
    let cap = max + 1;
    let mut values = fixture();
    let w = values(k * n);
    let xs = values(k * max);
    let rs = values(n * max);
    let prior = driver::current_context()?;
    let pinned = Plan::new(&w, k, n, cap, Memory::Pinned)?;
    let managed = match Plan::new(&w, k, n, cap, Memory::Managed) {
        Ok(p) => Some(p),
        Err(Error::Unsupported(reason)) => {
            println!("managed unavailable: {reason}");
            None
        }
        Err(e) => return Err(e),
    };
    assert_eq!(driver::current_context()?, prior);
    let expected = scalar(w, k, n, &xs, &rs)?;
    for (name, mut plan) in [("pinned", Some(pinned)), ("managed", managed)]
        .into_iter()
        .filter_map(|(s, p)| p.map(|p| (s, p)))
    {
        thread::scope(|scope| -> Result<(), Error> {
            let run = scope.spawn(|| driver::with_worker_context(|| {
                let worker = driver::current_context()?;
                plan.input_mut()[..xs.len()].copy_from_slice(&xs);
                plan.residual_mut()[..rs.len()].copy_from_slice(&rs);
                plan.prime_output(-12345.)?;
                assert!(matches!(plan.run(Source::Host(cap+1), false), Err(Error::Rows { .. })));
                plan.probe_invalid_launch(1, true)?;
                assert_eq!(driver::current_context()?, worker);
                assert!(plan.read_full_output()?.iter().all(|&y| y == -12345.));
                for &rows in batches {
                    for (fused, reference) in [false,true].into_iter().zip(&expected) {
                        plan.prime_output(-12345.)?;
                        let before = ALLOCS.get();
                        plan.run(Source::Host(rows), fused)?;
                        assert_eq!(ALLOCS.get(), before);
                        assert_eq!(driver::current_context()?, worker);
                        let (active, tail) = plan.read_full_output()?.split_at(rows*n);
                        for (i, (&y, &want)) in active.iter().zip(reference).enumerate() {
                            assert_eq!(y.to_bits(), want.to_bits(), "{name} {rows} rows, fused={fused}, output {i}");
                        }
                        assert!(tail.iter().all(|&y| y == -12345.));
                    }
                    println!("{name} {k}→{n} rows={rows}: raw and fused bits, device guards and Rust allocation count passed");
                }
                if k == 2880 {
                    for rows in [1,64] {
                        let mut samples = [0.; 7];
                        for sample in &mut samples {
                            let start = Instant::now();
                            plan.input_mut()[..rows*k].copy_from_slice(&xs[..rows*k]);
                            let y = plan.run(Source::Host(rows), false)?;
                            black_box(y.iter().fold(0u32, |acc,x| acc ^ x.to_bits()));
                            *sample = start.elapsed().as_secs_f64()*1000.;
                        }
                        samples[1..].sort_by(f64::total_cmp);
                        println!("{name} {k}→{n} rows={rows}: host fill + raw projection + host read median {:.3} ms", (samples[3]+samples[4])/2.);
                    }
                }
                Ok(plan)
            }));
            let plan = run.join().expect("CUDA worker panicked")?;
            scope
                .spawn(move || {
                    driver::with_worker_context(|| {
                        drop(plan);
                        Ok(())
                    })
                })
                .join()
                .expect("CUDA drop panicked")?;
            Ok(())
        })?;
    }
    Ok(())
}

fn bits(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (&a, &b) in actual.iter().zip(expected) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

fn chain(memory: Memory, name: &str) -> Result<(), Error> {
    let (k, h, n, cap) = (93, 1025, 37, 513);
    let mut values = fixture();
    let (w1, w2, x, r) = (
        values(k * h),
        values(h * n),
        values((cap + 1) * k),
        values(cap * n),
    );
    let mut a = Plan::new(&w1, k, h, cap + 1, memory)?;
    let mut b = Plan::new(&w2, h, n, cap, memory)?;
    let [mid_ref, _] = scalar(w1, k, h, &x[..cap * k], &vec![0.; cap * h])?;
    let [_, out_ref] = scalar(w2, h, n, &mid_ref, &r)?;
    a.input_mut().copy_from_slice(&x);
    b.residual_mut().copy_from_slice(&r);
    b.prime_output(-12345.)?;
    let too_many = a.run_device(Source::Host(cap + 1), false)?;
    b.take_copy_bytes();
    assert!(
        matches!(b.run(Source::Resident(&too_many), true), Err(Error::Rows { rows, max, .. }) if rows == cap+1 && max == cap)
    );
    assert_eq!(b.take_copy_bytes(), [0; 2]);
    assert!(b.read_full_output()?.iter().all(|&y| y == -12345.));
    let wrong_width = b.run_device(Source::Host(1), false)?;
    a.prime_output(-12345.)?;
    a.take_copy_bytes();
    assert!(matches!(
        a.run(Source::Resident(&wrong_width), false),
        Err(Error::Invalid(_))
    ));
    assert_eq!(a.take_copy_bytes(), [0; 2]);
    assert!(a.read_full_output()?.iter().all(|&y| y == -12345.));

    for rows in [1, 64, 512, 7] {
        b.input_mut().fill(f32::NAN);
        a.prime_output(-12345.)?;
        b.prime_output(-12345.)?;
        let mut mid = a.run_device(Source::Host(rows), false)?;
        let out = b.run(Source::Resident(&mid), true)?;
        bits(out, &out_ref[..rows * n]);
        bits(mid.read()?, &mid_ref[..rows * h]);
        for (plan, width) in [(&mut a, h), (&mut b, n)] {
            assert!(plan.read_full_output()?[rows * width..]
                .iter()
                .all(|&y| y == -12345.));
        }
        let mut mid = a.run_mirrored(Source::Host(rows), false)?;
        let prior = driver::fences();
        bits(mid.read()?, &mid_ref[..rows * h]);
        assert_eq!(driver::fences(), prior);

        let labels = ["resident", "bounce", "mirror", "pair"];
        let mut samples = [[0.; 12]; 4];
        let mut traffic = [[0; 2]; 4];
        for round in 0..16 {
            for i in 0..labels.len() {
                let path = (round + i) % labels.len();
                a.take_copy_bytes();
                b.take_copy_bytes();
                let before = ALLOCS.get();
                let fences = driver::fences();
                let start = Instant::now();
                a.input_mut()[..rows * k].copy_from_slice(&x[..rows * k]);
                b.residual_mut()[..rows * n].copy_from_slice(&r[..rows * n]);
                let out = match path {
                    0 => {
                        let mid = a.run_device(Source::Host(rows), false)?;
                        b.run(Source::Resident(&mid), true)?
                    }
                    1 => {
                        let mid = a.run(Source::Host(rows), false)?;
                        b.input_mut()[..rows * h].copy_from_slice(mid);
                        b.run(Source::Host(rows), true)?
                    }
                    2 => {
                        let mid = a.run_mirrored(Source::Host(rows), false)?;
                        b.run(Source::Resident(&mid), true)?
                    }
                    _ => b.run_pair(&mut a, rows)?,
                };
                black_box(out.iter().fold(0u32, |acc, y| acc ^ y.to_bits()));
                let elapsed = start.elapsed().as_secs_f64() * 1e6;
                assert_eq!(before, ALLOCS.get());
                assert_eq!(driver::fences() - fences, if path == 3 { 1 } else { 2 });
                bits(out, &out_ref[..rows * n]);
                let [au, ad] = a.take_copy_bytes();
                let [bu, bd] = b.take_copy_bytes();
                traffic[path] = [au + bu, ad + bd];
                let scale = if matches!(memory, Memory::Pinned) {
                    rows * 4
                } else {
                    0
                };
                assert_eq!(
                    [au, ad, bu, bd],
                    [
                        k,
                        if path == 1 || path == 2 { h } else { 0 },
                        n + if path == 1 { h } else { 0 },
                        n
                    ]
                    .map(|w| w * scale)
                );
                if round >= 4 {
                    samples[path][round - 4] = elapsed;
                }
            }
        }
        for (path, label) in labels.into_iter().enumerate() {
            samples[path].sort_by(f64::total_cmp);
            let [up, down] = traffic[path];
            println!("chain {name} {label} {k}→{h}→{n} rows={rows}: HtoD={up} DtoH={down} bytes, {:.2} µs", (samples[path][5]+samples[path][6])/2.);
        }
    }
    Ok(())
}

fn main() -> Result<(), Error> {
    check(93, 67, &[1, 8, 7])?;
    check(2880, 5760, &[1, 7, 8, 512])?;
    driver::with_worker_context(|| {
        chain(Memory::Pinned, "pinned")?;
        match chain(Memory::Managed, "managed") {
            Err(Error::Unsupported(reason)) => {
                println!("managed unavailable: {reason}");
                Ok(())
            }
            result => result,
        }
    })
}
