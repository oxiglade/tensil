use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;
use tensil::{Device, Linear, MxFp4};

mod routed;

const K: usize = 2880;
const CAP: usize = 65;
const GUARD: f32 = -72815.;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

struct Count;
thread_local! { static ALLOCS: Cell<usize> = const { Cell::new(0) }; }
#[global_allocator]
static ALLOCATOR: Count = Count;
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.set(ALLOCS.get() + 1);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        unsafe { System.dealloc(p, layout) }
    }
}

fn layer(dir: &Path, name: &str, outputs: usize) -> Result<Linear> {
    let bytes = fs::read(dir.join(name))?;
    let (header, data) = bytes.split_at(8);
    let groups = K / 32;
    assert_eq!(header[..4], (outputs as u32).to_le_bytes());
    assert_eq!(header[4..], (groups as u32).to_le_bytes());
    let (codes, scales) = data.split_at(outputs * K / 2);
    Ok(MxFp4::from_parts([outputs, K], codes.to_vec(), scales.to_vec())?.into())
}

fn floats(dir: &Path, name: &str, count: usize) -> Result<Vec<f32>> {
    let data = fs::read(dir.join(name))?;
    assert_eq!(data.len(), 4 * count);
    Ok(data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}

fn swiglu(pair: &[f32; 2], bias: &[f32; 2]) -> f32 {
    let gate = (pair[0] + bias[0]).clamp(f32::NEG_INFINITY, 7.);
    let linear = (pair[1] + bias[1]).clamp(-7., 7.);
    (gate * (1. / (1. + (-1.702 * gate).exp()))) * (linear + 1.)
}

fn check(actual: &[f32], reference: &[f32]) -> f32 {
    let mut worst = 0f32;
    for (ys, rs) in actual
        .as_chunks::<K>()
        .0
        .iter()
        .zip(reference.as_chunks::<K>().0)
    {
        let peak = rs.iter().fold(0f32, |v, r| v.max(r.abs()));
        let mut error = 0f32;
        for (&v, &r) in ys.iter().zip(rs) {
            assert!(v.is_finite() && r.is_finite());
            error = error.max((v - r).abs());
        }
        assert!(
            error <= 1e-4 * peak,
            "max error {error}, reference peak {peak}"
        );
        worst = worst.max(error);
    }
    worst
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [backend, dir, order] = args.as_slice() else {
        return Err(
            "usage: expert-mlp BACKEND[-expert|-routed|-block|-model] FIXTURE_DIR ORDER".into(),
        );
    };
    let device = match backend
        .trim_end_matches("-expert")
        .trim_end_matches("-routed")
        .trim_end_matches("-block")
        .trim_end_matches("-model")
    {
        "scalar" => Device::Scalar,
        #[cfg(all(feature = "cuda", target_os = "linux", target_arch = "x86_64"))]
        "cuda" => Device::Cuda,
        #[cfg(all(feature = "metal", target_os = "macos"))]
        "metal" => Device::Metal,
        _ => return Err("backend not built".into()),
    };
    if backend.ends_with("-model") {
        return routed::transformer::model::bench(device, Path::new(dir), order);
    }
    if backend.ends_with("-block") {
        return routed::transformer::bench(device, Path::new(dir), order);
    }
    if backend.ends_with("-routed") {
        return routed::bench(device, Path::new(dir), order);
    }
    let rows = match order.as_str() {
        "forward" => [1, 64],
        "reverse" => [64, 1],
        _ => return Err("invalid order".into()),
    };
    let dir = Path::new(dir);
    let up = layer(dir, "mlp1.bin", 2 * K)?;
    let down = layer(dir, "mlp2.bin", K)?;
    let b1 = floats(dir, "b1.bin", 2 * K)?;
    let b2 = floats(dir, "b2.bin", K)?;
    let input = floats(dir, "input.bin", 64 * K)?;
    let reference = floats(dir, "output.bin", 64 * K)?;
    let x = up.input(1..=CAP);
    if backend.ends_with("-expert") {
        let start = Instant::now();
        let mut expert = device.prepare_gpt_oss_expert(&up.forward(&x), &b1, &down, &b2)?;
        println!(
            "device={device:?} expert_prepare_ms={:.3}",
            start.elapsed().as_secs_f64() * 1e3
        );
        drop((up, down, b1, b2));
        let mut xs = device.buffer_for(&x)?;
        let mut dst = expert.output_buffer()?;
        let mut output = vec![GUARD; CAP * K];
        for n in rows {
            let active = xs.fill_rows(..n, |i, row| row.copy_from_slice(&input[i * K..][..K]))?;
            dst.fill_rows(..CAP, |_, row| row.fill(GUARD))?;
            output.fill(GUARD);
            let warm = Instant::now();
            let mut samples = [0.; 101];
            let mut i = 0;
            let mut cold = true;
            while i < samples.len() {
                let before = ALLOCS.get();
                let start = Instant::now();
                let y = expert.run_into(x.bind(&active), &mut dst)?;
                output[..n * K].copy_from_slice(y.as_flat());
                black_box(&output[..n * K]);
                let ms = start.elapsed().as_secs_f64() * 1e3;
                assert_eq!(ALLOCS.get(), before);
                let timed = warm.elapsed().as_secs() >= 3;
                if cold || (timed && (i == 0 || i + 1 == samples.len())) {
                    let error = check(&output[..n * K], &reference[..n * K]);
                    assert!(dst.view(..CAP)?.as_flat()[n * K..]
                        .iter()
                        .all(|&v| v == GUARD));
                    assert!(output[n * K..].iter().all(|&v| v == GUARD));
                    println!("checked rows={n} max_abs_error={error:e} whole_ms={ms:.6}");
                }
                cold = false;
                if timed {
                    samples[i] = ms;
                    i += 1;
                }
            }
            println!("whole_samples_ms rows={n} {samples:?}");
            samples.sort_unstable_by(f64::total_cmp);
            println!("rows={n} whole_ms={:.6} p10_ms={:.6} p90_ms={:.6} guards=passed rust_allocations=0", samples[50],samples[10],samples[90]);
        }
        return Ok(());
    }
    let h = down.input(1..=CAP);
    let t = Instant::now();
    let mut up_plan = device.prepare(&up.forward(&x))?;
    let up_prep = t.elapsed();
    let t = Instant::now();
    let mut down_plan = device.prepare(&down.forward(&h))?;
    println!(
        "device={device:?} prep_up_ms={:.3} prep_down_ms={:.3}",
        up_prep.as_secs_f64() * 1000.,
        t.elapsed().as_secs_f64() * 1000.
    );
    drop((up, down));
    let mut xs = device.buffer_for(&x)?;
    let mut hs = device.buffer_for(&h)?;
    let mut zs = up_plan.output_buffer()?;
    let mut ds = down_plan.output_buffer()?;
    let mut output = vec![GUARD; CAP * K];
    for n in rows {
        let input_rows = xs.fill_rows(..n, |i, row| row.copy_from_slice(&input[i * K..][..K]))?;
        for buffer in [&mut hs, &mut zs, &mut ds] {
            buffer.fill_rows(..CAP, |_, row| row.fill(GUARD))?;
        }
        output.fill(GUARD);
        let mut samples = [[0.; 9]; 3];
        for rep in 0..12 {
            let before = ALLOCS.get();
            let start = Instant::now();
            let z = up_plan.run_into(x.bind(&input_rows), &mut zs)?;
            let first = start.elapsed();
            let hidden = hs.fill_rows(..n, |i, row| {
                let z = &z.as_flat()[i * 2 * K..][..2 * K];
                for ((v, pair), bias) in row
                    .iter_mut()
                    .zip(z.as_chunks::<2>().0)
                    .zip(b1.as_chunks::<2>().0)
                {
                    *v = swiglu(pair, bias);
                }
            })?;
            let t = Instant::now();
            let d = down_plan.run_into(h.bind(&hidden), &mut ds)?;
            let second = t.elapsed();
            for (src, dst) in d.iter().zip(output.as_chunks_mut::<K>().0) {
                for ((dst, v), b) in dst.iter_mut().zip(src).zip(&b2) {
                    *dst = v + b;
                }
            }
            black_box(&output[..n * K]);
            let whole = start.elapsed();
            assert_eq!(ALLOCS.get(), before, "expert call allocated Rust storage");
            let times = [whole, first, second].map(|d| d.as_secs_f64() * 1000.);
            if rep == 0 || rep == 11 {
                let worst = check(&output[..n * K], &reference[..n * K]);
                assert!(output[n * K..].iter().all(|&v| v == GUARD));
                for (buffer, width) in [(&hs, K), (&zs, 2 * K), (&ds, K)] {
                    assert!(buffer.view(..CAP)?.as_flat()[n * width..]
                        .iter()
                        .all(|&v| v == GUARD));
                }
                println!(
                    "rows={n} rep={rep} checked={} max_abs_error={worst:e} whole_ms={:.3}",
                    n * K,
                    times[0]
                );
            }
            if rep >= 3 {
                for (s, ms) in samples.iter_mut().zip(times) {
                    s[rep - 3] = ms;
                }
            }
        }
        let [whole, a, b] = samples.map(|mut s| {
            s.sort_unstable_by(f64::total_cmp);
            s[4]
        });
        println!(
            "rows={n} whole_ms={whole:.4} up_ms={a:.4} down_ms={b:.4} ratio={:.4}",
            whole / (a + b)
        );
        for (name, data) in [
            ("up", zs.view(..n)?.as_flat()),
            ("h", hs.view(..n)?.as_flat()),
            ("down", ds.view(..n)?.as_flat()),
            ("y", &output[..n * K]),
        ] {
            let bytes: Vec<_> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
            fs::write(dir.join(format!("{backend}-{n}-{name}.bin")), bytes)?;
        }
    }
    Ok(())
}
