mod step;

use safetensors::{Dtype, SafeTensors};
use serde_json::Value;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::Path;
use step::{step, Weights};
use tensil::{Device, Input, Outputs, Tensor};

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
    let mut outputs = Outputs::new();
    let handles = step(
        weights(Path::new(&checkpoint))?,
        &Tensor::input(&latent),
        &Tensor::input(&text),
    )?
    .map(|v| outputs.request(&v));
    let mut ws = device.workspace()?;
    let plan = outputs.prepare(&mut ws)?;
    let (mut x, mut ctx) = (latent.reserve(device)?, text.reserve(device)?);
    let [u, c, g, y] = &handles;
    let (mut ub, mut cb, mut gb, mut yb) = (
        u.reserve(device)?,
        c.reserve(device)?,
        g.reserve(device)?,
        y.reserve(device)?,
    );
    let names = [
        "prediction.unconditional",
        "prediction.conditional",
        "prediction.guided",
        "scheduler.next_latent",
    ];
    std::fs::create_dir_all(output)?;
    for prefix in ["decoy.", ""] {
        let load =
            |name, shape: &[usize]| fixture(dir, &manifest, &format!("{prefix}{name}"), shape);
        let latent = load("input.latent", &shape)?;
        let text = load("input.text_embeddings", &context)?;
        let expected = names
            .iter()
            .map(|&name| load(name, &shape))
            .collect::<Result<Vec<_>>>()?;
        let before = ALLOCS.get();
        x.fill(shape, |i| latent[i])?;
        ctx.fill(context, |i| text[i])?;
        for buf in [&mut ub, &mut cb, &mut gb, &mut yb] {
            buf.fill(shape, |_| f32::NAN)?;
        }
        plan.run(
            &mut ws,
            (&x, &ctx),
            [
                u.bind(&mut ub),
                c.bind(&mut cb),
                g.bind(&mut gb),
                y.bind(&mut yb),
            ],
        )?;
        let actual = [ub.read()?, cb.read()?, gb.read()?, yb.read()?];
        let allocations = ALLOCS.get() - before;
        println!("{prefix}hot Rust allocations: {allocations}");
        assert_eq!(allocations, 0);
        for ((name, actual), expected) in names.into_iter().zip(actual).zip(expected) {
            assert_eq!(actual.len(), expected.len());
            let (mut max, mut squared) = (0_f32, 0_f64);
            for (&actual, expected) in actual.iter().zip(expected) {
                let err = (actual - expected).abs();
                assert!(err.is_finite(), "{name}: non-finite comparison");
                max = max.max(err);
                squared += f64::from(err).powi(2);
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
    Ok(())
}
