mod step;

use safetensors::{Dtype, SafeTensors};
use serde_json::Value;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::Path;
use step::{predictions, Weights};
use tensil::{Device, Input, IoBuffer, Outputs, Tensor};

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
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn decode(bytes: &[u8]) -> Vec<f32> {
    let (words, rest) = bytes.as_chunks::<4>();
    assert!(rest.is_empty(), "incomplete FP32 value");
    words.iter().map(|&b| f32::from_le_bytes(b)).collect()
}

fn weights(path: &Path) -> Result<Weights> {
    let bytes = std::fs::read(path)?;
    let checkpoint = SafeTensors::deserialize(&bytes)?;
    checkpoint
        .iter()
        .map(|(name, tensor)| {
            if tensor.dtype() != Dtype::F32 {
                return Err(format!("{name}: expected F32 checkpoint weights").into());
            }
            Ok((
                name.to_owned(),
                (tensor.shape().to_vec(), decode(tensor.data())),
            ))
        })
        .collect()
}

fn fixture(dir: &Path, manifest: &Value, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let entry = &manifest["tensors"][name];
    assert_eq!(entry["shape"], serde_json::json!(shape), "{name}");
    assert_eq!(entry["dtype"], "little-endian float32", "{name}");
    let path = entry["file"].as_str().ok_or("missing fixture path")?;
    let data = decode(&std::fs::read(dir.join(path))?);
    assert_eq!(data.len(), shape.iter().product::<usize>(), "{name}");
    Ok(data)
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let usage =
        "usage: diffusion <unet.safetensors> <fixture-dir> <output-dir> [scalar|metal|cuda]";
    let checkpoint = args.next().ok_or(usage)?;
    let dir = args.next().ok_or(usage)?;
    let output = args.next().ok_or(usage)?;
    let device = match args.next().unwrap_or_else(|| "scalar".into()).to_str() {
        Some("scalar") => Device::Scalar,
        #[cfg(all(feature = "metal", target_os = "macos"))]
        Some("metal") => Device::Metal,
        #[cfg(all(feature = "cuda", target_os = "linux", target_arch = "x86_64"))]
        Some("cuda") => Device::Cuda,
        _ => return Err(usage.into()),
    };
    if args.next().is_some() {
        return Err(usage.into());
    }
    let (dir, output) = (Path::new(&dir), Path::new(&output));
    let manifest: Value = serde_json::from_slice(&std::fs::read(dir.join("manifest.json"))?)?;
    let shape = [1, 4, 6, 10];
    let context = [2, 7, 32];
    let latent = Input::new(shape)?;
    let text = Input::new(context)?;
    let timestep = Input::new([1])?;
    let sample = Input::new(shape)?;
    let history = Input::new(shape)?;
    let mix = Input::new([2])?;
    let scale = Input::new([2])?;
    let [u, c, guided] = predictions(
        weights(Path::new(&checkpoint))?,
        &Tensor::input(&latent),
        &Tensor::input(&text),
        &Tensor::input(&timestep),
    )?;
    let pair = |slot: &Input<1>, i| Tensor::input(slot).narrow(0, i, 1);
    let noise = guided
        .mul(&pair(&mix, 0)?)?
        .add(&Tensor::input(&history).mul(&pair(&mix, 1)?)?)?;
    let next = Tensor::input(&sample)
        .mul(&pair(&scale, 0)?)?
        .sub(&noise.mul(&pair(&scale, 1)?)?)?;
    let mut outputs = Outputs::new();
    let [u, c, g, y] = [u, c, guided, next].map(|v| outputs.request(&v));
    let mut ws = device.workspace()?;
    let plan = outputs.prepare(&mut ws)?;
    let (mut x, mut ctx) = (latent.reserve(device)?, text.reserve(device)?);
    let mut zero = history.reserve(device)?;
    zero.fill(shape, |_| 0.)?;
    let reserve = || -> Result<_> {
        Ok([
            u.reserve(device)?,
            c.reserve(device)?,
            g.reserve(device)?,
            y.reserve(device)?,
        ])
    };
    let mut states = [reserve()?, reserve()?, reserve()?];
    let parameters = |t, a: f32, b: f32, weights: [f32; 2]| -> Result<_> {
        let denom = a * (1. - b).sqrt() + (a * (1. - a) * b).sqrt();
        let scales = [(b / a).sqrt(), (b - a) / denom];
        let (mut ts, mut m, mut s) = (
            timestep.reserve(device)?,
            mix.reserve(device)?,
            scale.reserve(device)?,
        );
        ts.fill([1], |_| t)?;
        m.fill([2], |i| weights[i])?;
        s.fill([2], |i| scales[i])?;
        Ok((ts, m, s))
    };
    let (a801, a601, a401) = (0.036546495, 0.15981632, 0.4228813);
    let schedule = [
        parameters(801., a801, a601, [1., 0.])?,
        parameters(601., a801, a601, [0.5, 0.5])?,
        parameters(601., a601, a401, [1.5, -0.5])?,
    ];
    let names = [
        "prediction.unconditional",
        "prediction.conditional",
        "prediction.guided",
        "scheduler.next_latent",
    ];
    std::fs::create_dir_all(output)?;
    for prefix in ["decoy.", ""] {
        let load = |name: &str, shape: &[usize]| {
            fixture(dir, &manifest, &format!("{prefix}{name}"), shape)
        };
        let initial = load("input.latent", &shape)?;
        let embeddings = load("input.text_embeddings", &context)?;
        let before = ALLOCS.get();
        x.fill(shape, |i| initial[i])?;
        ctx.fill(context, |i| embeddings[i])?;
        for buf in states.iter_mut().flatten() {
            buf.fill(shape, |_| f32::NAN)?;
        }
        let mut run = |i: usize,
                       input: &IoBuffer<4>,
                       base: &IoBuffer<4>,
                       old: &IoBuffer<4>,
                       dest: &mut [IoBuffer<4>; 4]| {
            let (ts, m, s) = &schedule[i];
            let [ub, cb, gb, yb] = dest;
            plan.run(
                &mut ws,
                (
                    latent.bind(input),
                    sample.bind(base),
                    history.bind(old),
                    &ctx,
                    ts,
                    mix.bind(m),
                    scale.bind(s),
                ),
                [u.bind(ub), c.bind(cb), g.bind(gb), y.bind(yb)],
            )
        };
        let [first, second, third] = &mut states;
        run(0, &x, &x, &zero, first)?;
        let [_, _, g0, trial] = first;
        run(1, trial, &x, g0, second)?;
        let [_, _, _, corrected] = second;
        run(2, corrected, corrected, g0, third)?;
        let mut actual = [[&[][..]; 4]; 3];
        for (dest, buf) in actual.iter_mut().flatten().zip(states.iter_mut().flatten()) {
            *dest = buf.read()?;
        }
        let allocations = ALLOCS.get() - before;
        println!("{prefix}hot Rust allocations: {allocations}");
        assert_eq!(allocations, 0);
        for (call, row) in ["", "call2.", "call3."].into_iter().zip(actual) {
            for (name, actual) in names.into_iter().zip(row) {
                let name = format!("{call}{name}");
                let expected = load(&name, &shape)?;
                assert_eq!(actual.len(), expected.len());
                let (mut max, mut squared) = (0_f64, 0_f64);
                for (&actual, expected) in actual.iter().zip(expected) {
                    let err = (f64::from(actual) - f64::from(expected)).abs();
                    assert!(err.is_finite(), "{name}: non-finite comparison");
                    max = max.max(err);
                    squared += err.powi(2);
                }
                println!(
                    "{prefix}{name}: max_abs={max:.8e} rmse={:.8e}",
                    (squared / actual.len() as f64).sqrt()
                );
                assert!(max <= 2e-5, "{prefix}{name}: exceeds absolute tolerance");
                if prefix.is_empty() {
                    let bytes: Vec<_> = actual
                        .iter()
                        .flat_map(|value| value.to_le_bytes())
                        .collect();
                    std::fs::write(output.join(format!("{name}.f32")), bytes)?;
                }
            }
        }
    }
    Ok(())
}
