mod step;

use safetensors::{Dtype, SafeTensors};
use serde_json::Value;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::Path;
use step::{Step, Weights};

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
    let usage = "usage: diffusion <unet.safetensors> <fixture-dir> <output-dir>";
    let checkpoint = args.next().ok_or(usage)?;
    let dir = args.next().ok_or(usage)?;
    let output = args.next().ok_or(usage)?;
    if args.next().is_some() {
        return Err(usage.into());
    }
    let (dir, output) = (Path::new(&dir), Path::new(&output));
    let manifest: Value = serde_json::from_slice(&std::fs::read(dir.join("manifest.json"))?)?;
    let shape = [1, 4, 6, 10];
    let latent = fixture(dir, &manifest, "input.latent", &shape)?;
    let text = fixture(dir, &manifest, "input.text_embeddings", &[2, 7, 32])?;
    let names = [
        "prediction.unconditional",
        "prediction.conditional",
        "prediction.guided",
        "scheduler.next_latent",
    ];
    let expected = names
        .iter()
        .map(|name| fixture(dir, &manifest, name, &shape))
        .collect::<Result<Vec<_>>>()?;

    let mut step = Step::new(weights(Path::new(&checkpoint))?, latent, text);
    let before = ALLOCS.get();
    let actual = step.run()?;
    let allocations = ALLOCS.get() - before;
    println!("hot Rust allocations: {allocations}");
    assert_eq!(allocations, 0);

    std::fs::create_dir_all(output)?;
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
            "{name}: max_abs={max:.8e} rmse={:.8e}",
            (squared / actual.len() as f64).sqrt()
        );
        let bytes: Vec<_> = actual
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        std::fs::write(output.join(format!("{name}.f32")), bytes)?;
        assert!(max <= 2e-5, "{name}: exceeds absolute tolerance");
    }
    Ok(())
}
