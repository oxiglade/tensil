mod step;

use safetensors::{tensor::Metadata, Dtype};
use serde_json::Value;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::io::Read;
use std::path::Path;
use step::{predictions, Weights};
use tensil::{Device, Input, IoBuffer, Outputs, RowExecution, RowOutput, Tensor};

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
    let file = std::fs::File::open(path)?;
    let len = file.metadata()?.len();
    read_weights(file, len)
}

fn read_weights(mut file: impl Read, len: u64) -> Result<Weights> {
    let mut prefix = [0; 8];
    file.read_exact(&mut prefix)?;
    let size = u64::from_le_bytes(prefix);
    if size > 100_000_000 || size + 8 > len {
        return Err("invalid safetensors header length".into());
    }
    let mut header = vec![0; size as usize];
    file.read_exact(&mut header)?;
    // Metadata deserialization validates contiguous offsets and checked shape sizes.
    let metadata: Metadata = serde_json::from_slice(&header)?;
    if metadata.data_len() as u64 != len - 8 - size {
        return Err("safetensors payload length mismatch".into());
    }
    let mut weights = Weights::new();
    let mut buffer = vec![0; 64 * 1024];
    for name in metadata.offset_keys() {
        let info = metadata.info(&name).unwrap();
        if info.dtype != Dtype::F32 {
            return Err(format!("{name}: expected F32 checkpoint weights").into());
        }
        let (start, end) = info.data_offsets;
        let mut values = Vec::with_capacity((end - start) / 4);
        for offset in (start..end).step_by(buffer.len()) {
            let count = (end - offset).min(buffer.len());
            file.read_exact(&mut buffer[..count])?;
            values.extend(
                buffer[..count]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&b| f32::from_le_bytes(b)),
            );
        }
        weights.insert(name, (info.shape.clone(), values));
    }
    Ok(weights)
}

#[cfg(test)]
fn checkpoint(header: Value, payload_len: usize) -> Vec<u8> {
    let json = header.to_string();
    let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
    bytes.extend(json.as_bytes());
    bytes.resize(bytes.len() + payload_len, 0);
    bytes
}

#[test]
fn checkpoint_boundaries() -> Result<()> {
    let load = |bytes: &[u8]| read_weights(bytes, bytes.len() as u64);
    let mut bytes = checkpoint(
        serde_json::json!({
            "a": {"dtype":"F32", "shape":[1], "data_offsets":[65540,65544]},
            "z": {"dtype":"F32", "shape":[16385], "data_offsets":[0,65540]},
        }),
        65536,
    );
    bytes.extend(1.25f32.to_le_bytes());
    bytes.extend((-3.5f32).to_le_bytes());
    let weights = load(&bytes)?;
    assert_eq!(weights["z"].1[16384], 1.25);
    assert_eq!(weights["a"], (vec![1], vec![-3.5]));
    assert!(load(&u64::MAX.to_le_bytes()).is_err());
    assert!(load(&bytes[..7]).is_err());
    assert!(load(&bytes[..8]).is_err());
    assert!(load(&bytes[..bytes.len() - 1]).is_err());
    bytes.push(0);
    assert!(load(&bytes).is_err());
    Ok(())
}

#[test]
fn invalid_checkpoint_metadata() {
    for (dtype, shape, start, end) in [
        ("I32", [1, 1], 4, 8),
        ("F32", [1, 2], 4, 8),
        ("F32", [1, 1], 5, 9),
        ("F32", [1, 1], 3, 7),
        ("F32", [usize::MAX, 2], 4, 8),
    ] {
        let bytes = checkpoint(
            serde_json::json!({
                "a": {"dtype":"F32", "shape":[1], "data_offsets":[0,4]},
                "b": {"dtype":dtype, "shape":shape, "data_offsets":[start,end]},
            }),
            end,
        );
        assert!(read_weights(bytes.as_slice(), bytes.len() as u64).is_err());
    }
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

const PRIOR: [&[usize]; 6] = [&[], &[0], &[0], &[2, 0], &[3, 2, 0], &[4, 3, 2]];

struct Denoiser {
    plan: RowExecution,
    latent: Input<4>,
    text: Input<3>,
    sample: Input<4>,
    history: [Input<4>; 3],
    mix: Input<1>,
    scale: Input<1>,
    outputs: [RowOutput<4>; 4],
    schedule: [(IoBuffer<1>, IoBuffer<1>, IoBuffer<1>); 6],
    zero: IoBuffer<4>,
}

impl Denoiser {
    fn reserve(&self, device: Device) -> Result<Vec<[IoBuffer<4>; 4]>> {
        let [u, c, g, y] = &self.outputs;
        (0..6)
            .map(|_| {
                Ok([
                    u.reserve(device)?,
                    c.reserve(device)?,
                    g.reserve(device)?,
                    y.reserve(device)?,
                ])
            })
            .collect()
    }

    fn step(
        &mut self,
        i: usize,
        ctx: &IoBuffer<3>,
        input: &IoBuffer<4>,
        base: &IoBuffer<4>,
        old: [Option<&IoBuffer<4>>; 3],
        [ub, cb, gb, yb]: [&mut IoBuffer<4>; 4],
    ) -> Result<()> {
        let (ts, m, s) = &self.schedule[i];
        let [u, c, g, y] = &self.outputs;
        let old = old.map(|buf| buf.unwrap_or(&self.zero));
        self.plan.run(
            (
                self.latent.bind(input),
                self.sample.bind(base),
                self.history[0].bind(old[0]),
                self.history[1].bind(old[1]),
                self.history[2].bind(old[2]),
                self.text.bind(ctx),
                ts,
                self.mix.bind(m),
                self.scale.bind(s),
            ),
            [u.bind(ub), c.bind(cb), g.bind(gb), y.bind(yb)],
        )?;
        Ok(())
    }

    fn trajectory(
        &mut self,
        x: &IoBuffer<4>,
        ctx: &IoBuffer<3>,
        states: &mut [[IoBuffer<4>; 4]],
    ) -> Result<()> {
        for (i, calls) in PRIOR.iter().enumerate() {
            let (done, rest) = states.split_at_mut(i);
            let input = done.last().map_or(x, |last| &last[3]);
            let old = std::array::from_fn(|j| calls.get(j).map(|&k| &done[k][2]));
            self.step(
                i,
                ctx,
                input,
                if i == 1 { x } else { input },
                old,
                rest[0].each_mut(),
            )?;
        }
        Ok(())
    }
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
    let net = prepare(device, Path::new(&checkpoint), 7, [1, 4, 6, 10])?;
    compare(device, net, dir, output, &manifest)
}

fn prepare(
    device: Device,
    checkpoint: &Path,
    positions: usize,
    shape: [usize; 4],
) -> Result<Denoiser> {
    let context = [2, positions, 32];
    let latent = Input::new(shape)?;
    let text = Input::new(context)?;
    let timestep = Input::new([1])?;
    let sample = Input::new(shape)?;
    let history = [Input::new(shape)?, Input::new(shape)?, Input::new(shape)?];
    let mix = Input::new([4])?;
    let scale = Input::new([2])?;
    let [u, c, guided] = predictions(
        weights(checkpoint)?,
        &[(32, false), (64, true)],
        &Tensor::input(&latent),
        &Tensor::input(&text),
        &Tensor::input(&timestep),
    )?;
    let pair = |slot: &Input<1>, i| Tensor::input(slot).narrow(0, i, 1);
    let mut noise = guided.mul(&pair(&mix, 0)?)?;
    for (i, slot) in history.iter().enumerate() {
        noise = noise.add(&Tensor::input(slot).mul(&pair(&mix, i + 1)?)?)?;
    }
    let next = Tensor::input(&sample)
        .mul(&pair(&scale, 0)?)?
        .sub(&noise.mul(&pair(&scale, 1)?)?)?;
    let mut outputs = Outputs::new();
    let [u, c, g, y] = [u, c, guided, next].map(|v| outputs.request(&v));
    let plan = outputs.prepare_in(device.workspace()?)?;
    let mut zero = history[0].reserve(device)?;
    zero.fill(shape, |_| 0.)?;
    let parameters = |t, a: f32, b: f32, weights: [f32; 4]| -> Result<_> {
        let denom = a * (1. - b).sqrt() + (a * (1. - a) * b).sqrt();
        let scales = [(b / a).sqrt(), (b - a) / denom];
        let (mut ts, mut m, mut s) = (
            timestep.reserve(device)?,
            mix.reserve(device)?,
            scale.reserve(device)?,
        );
        ts.fill([1], |_| t)?;
        m.fill([4], |i| weights[i])?;
        s.fill([2], |i| scales[i])?;
        Ok((ts, m, s))
    };
    let (a801, a601, a401) = (0.036546495, 0.15981632, 0.4228813);
    let (a201, a1, a0) = (0.7521431, 0.998296, 0.99915);
    let four = [55. / 24., -59. / 24., 37. / 24., -9. / 24.];
    let schedule = [
        parameters(801., a801, a601, [1., 0., 0., 0.])?,
        parameters(601., a801, a601, [0.5, 0.5, 0., 0.])?,
        parameters(601., a601, a401, [1.5, -0.5, 0., 0.])?,
        parameters(401., a401, a201, [23. / 12., -16. / 12., 5. / 12., 0.])?,
        parameters(201., a201, a1, four)?,
        parameters(1., a1, a0, four)?,
    ];
    Ok(Denoiser {
        plan,
        latent,
        text,
        sample,
        history,
        mix,
        scale,
        outputs: [u, c, g, y],
        schedule,
        zero,
    })
}

fn compare(
    device: Device,
    mut net: Denoiser,
    dir: &Path,
    output: &Path,
    manifest: &Value,
) -> Result<()> {
    let shape = [1, 4, 6, 10];
    let context = [2, 7, 32];
    let (mut x, mut ctx) = (net.latent.reserve(device)?, net.text.reserve(device)?);
    let mut states = net.reserve(device)?;
    let [u, c, g, y] = &net.outputs;
    let (mut ub, mut cb) = (u.reserve(device)?, c.reserve(device)?);
    let mut guided_ring = [
        g.reserve(device)?,
        g.reserve(device)?,
        g.reserve(device)?,
        g.reserve(device)?,
    ];
    let mut latents = [y.reserve(device)?, y.reserve(device)?];
    let names = [
        "prediction.unconditional",
        "prediction.conditional",
        "prediction.guided",
        "scheduler.next_latent",
    ];
    std::fs::create_dir_all(output)?;
    let save = |name: &str, values: &[f32]| {
        let bytes: Vec<_> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(output.join(format!("{name}.f32")), bytes)
    };
    let mut passed = true;
    for prefix in ["decoy.", ""] {
        let load =
            |name: &str, shape: &[usize]| fixture(dir, manifest, &format!("{prefix}{name}"), shape);
        let initial = load("input.latent", &shape)?;
        let embeddings = load("input.text_embeddings", &context)?;
        let before = ALLOCS.get();
        x.fill(shape, |i| initial[i])?;
        ctx.fill(context, |i| embeddings[i])?;
        for buf in states.iter_mut().flatten() {
            buf.fill(shape, |_| f32::NAN)?;
        }
        net.trajectory(&x, &ctx, &mut states)?;
        let mut actual = [[&[][..]; 4]; 6];
        for (dest, buf) in actual.iter_mut().flatten().zip(states.iter_mut().flatten()) {
            *dest = buf.read()?;
        }
        let allocations = ALLOCS.get() - before;
        println!("{prefix}fresh hot Rust allocations: {allocations}");
        passed &= allocations == 0;
        for (call, row) in ["", "call2.", "call3.", "call4.", "call5.", "call6."]
            .into_iter()
            .zip(actual)
        {
            for (name, values) in names.into_iter().zip(row) {
                let name = format!("{call}{name}");
                save(&format!("{prefix}{name}"), values)?;
                let expected = load(&name, &shape)?;
                let (mut max, mut squared) = (0_f64, 0_f64);
                for (&value, &reference) in values.iter().zip(&expected) {
                    let err = (f64::from(value) - f64::from(reference)).abs();
                    max = if err.is_finite() {
                        max.max(err)
                    } else {
                        f64::INFINITY
                    };
                    squared += err.powi(2);
                }
                let ok = values.len() == expected.len() && max <= 2e-5;
                println!(
                    "{prefix}{name}: max_abs={max:.8e} rmse={:.8e} pass={ok}",
                    (squared / values.len() as f64).sqrt()
                );
                passed &= ok;
            }
        }
        let before = ALLOCS.get();
        for buf in [&mut ub, &mut cb]
            .into_iter()
            .chain(&mut latents)
            .chain(&mut guided_ring)
        {
            buf.fill(shape, |_| f32::NAN)?;
        }
        for (i, calls) in PRIOR.iter().enumerate() {
            let [prev, next] = &mut latents;
            let input = if i == 0 { &x } else { &*prev };
            let [h1, h2, h3, dest] = &mut guided_ring;
            let saved = [&*h1, &*h2, &*h3];
            let old = std::array::from_fn(|j| (j < calls.len()).then_some(saved[j]));
            net.step(
                i,
                &ctx,
                input,
                if i == 1 { &x } else { input },
                old,
                [&mut ub, &mut cb, dest, next],
            )?;
            latents.swap(0, 1);
            if i != 1 {
                guided_ring.rotate_right(1);
            }
        }
        let mut bounded = [&[][..]; 8];
        for (buf, dest) in [&mut ub, &mut cb]
            .into_iter()
            .chain(&mut latents)
            .chain(&mut guided_ring)
            .zip(&mut bounded)
        {
            *dest = buf.read()?;
        }
        let allocations = ALLOCS.get() - before;
        println!("{prefix}bounded hot Rust allocations: {allocations}");
        passed &= allocations == 0;
        for (values, (step, role)) in bounded.into_iter().zip([
            (5, 0),
            (5, 1),
            (5, 3),
            (4, 3),
            (5, 2),
            (4, 2),
            (3, 2),
            (2, 2),
        ]) {
            let name = format!("bounded.{prefix}call{}.{}", step + 1, names[role]);
            save(&name, values)?;
            let same = values
                .iter()
                .map(|v| v.to_bits())
                .eq(actual[step][role].iter().map(|v| v.to_bits()));
            println!("{name}: matches_fresh_bits={same}");
            passed &= same;
        }
    }
    if !passed {
        return Err(
            "trajectory checks failed; see allocation counts and tensor comparisons".into(),
        );
    }
    Ok(())
}
