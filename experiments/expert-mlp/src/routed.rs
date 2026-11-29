use super::{check, floats, layer, Result, ALLOCS, GUARD, K};
use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::time::{Duration, Instant};
use tensil::{Block, Buffer, Device, RowInput, IoBuffer, ProjectionPlan, Workspace};

pub(super) mod transformer;
mod workers;

const EXPERTS: usize = 32;
const TOP: usize = 4;
const MAX_TOKENS: usize = 512;

struct Batch {
    x: Vec<f32>,
    ids: Vec<u32>,
    gates: Vec<f32>,
    reference: Vec<f32>,
}

impl Batch {
    fn read(dir: &Path, n: usize) -> Result<Self> {
        let raw = fs::read(dir.join(format!("{n}-ids.bin")))?;
        assert_eq!(raw.len(), n * TOP * 4);
        let ids: Vec<u32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect();
        let gates = floats(dir, &format!("{n}-gates.bin"), n * TOP)?;
        for (experts, scores) in ids
            .as_chunks::<TOP>()
            .0
            .iter()
            .zip(gates.as_chunks::<TOP>().0)
        {
            for (i, &e) in experts.iter().enumerate() {
                assert!((e as usize) < EXPERTS && !experts[..i].contains(&e));
            }
            assert!(scores.iter().all(|v| v.is_finite() && *v >= 0.));
        }
        Ok(Self {
            x: floats(dir, &format!("{n}-x.bin"), n * K)?,
            ids,
            gates,
            reference: floats(dir, &format!("{n}-ref.bin"), n * K)?,
        })
    }
}

fn group(ids: &[u32], positions: &mut [usize]) -> [usize; EXPERTS] {
    let mut ends = [0; EXPERTS];
    for &id in ids {
        ends[id as usize] += 1;
    }
    let mut sum = 0;
    for count in &mut ends {
        let n = *count;
        *count = sum;
        sum += n;
    }
    for (slot, &id) in ids.iter().enumerate() {
        let next = &mut ends[id as usize];
        positions[*next] = slot;
        *next += 1;
    }
    ends
}

fn combine(dst: &mut [f32], parts: &[f32], gates: &[f32]) {
    for ((out, parts), &[a, b, c, d]) in dst
        .as_chunks_mut::<K>()
        .0
        .iter_mut()
        .zip(parts.as_chunks::<{ TOP * K }>().0)
        .zip(gates.as_chunks::<TOP>().0)
    {
        for j in 0..K {
            out[j] = parts[j] * a + parts[K + j] * b + parts[2 * K + j] * c + parts[3 * K + j] * d;
        }
    }
}

struct Layer {
    blocks: Vec<(RowInput, ProjectionPlan)>,
    xs: Buffer,
    ys: IoBuffer<1>,
    chunk: usize,
    positions: Vec<usize>,
    parts: Vec<f32>,
}

impl Layer {
    fn prepare(device: Device, dir: &Path, capacity: usize, chunk: usize) -> Result<Self> {
        let mut blocks = Vec::with_capacity(EXPERTS);
        for e in 0..EXPERTS {
            let path = dir.join(format!("expert-{e}"));
            let up = layer(&path, "mlp1.bin", 2 * K)?;
            let down = layer(&path, "mlp2.bin", K)?;
            let slot = up.input(1..=chunk);
            let block = device.prepare_gpt_oss_expert_plan(
                &up.forward(&slot),
                &floats(&path, "b1.bin", 2 * K)?,
                &down,
                &floats(&path, "b2.bin", K)?,
            )?;
            blocks.push((slot, block));
        }
        Ok(Self {
            xs: device.buffer_for(&blocks[0].0)?,
            ys: device.reserve_io(chunk * K)?,
            blocks,
            chunk,
            positions: vec![0; capacity * TOP],
            parts: vec![0.; capacity * TOP * K],
        })
    }

    fn run<const PROFILE: bool>(
        &mut self,
        ws: &mut Workspace,
        x: &[f32],
        ids: &[u32],
        gates: &[f32],
        dst: &mut [f32],
    ) -> Result<[Duration; 4]> {
        let stamp = || PROFILE.then(Instant::now);
        let mut phases = [Duration::ZERO; 4];
        let start = stamp();
        let ends = group(ids, &mut self.positions);
        if let Some(t) = start {
            phases[0] += t.elapsed();
        }
        let mut begin = 0;
        for ((slot, block), end) in self.blocks.iter_mut().zip(ends) {
            for positions in self.positions[begin..end].chunks(self.chunk) {
                let start = stamp();
                let x = self.xs.fill_rows(..positions.len(), |i, row| {
                    let token = positions[i] / TOP;
                    row.copy_from_slice(&x[token * K..][..K]);
                })?;
                if let Some(t) = start {
                    phases[1] += t.elapsed();
                }
                let start = stamp();
                block.run_into(ws, slot.bind(&x), &mut self.ys)?;
                let y = self.ys.read()?;
                if let Some(t) = start {
                    phases[2] += t.elapsed();
                }
                let start = stamp();
                for (&p, row) in positions.iter().zip(y.chunks_exact(K)) {
                    self.parts[p * K..][..K].copy_from_slice(row);
                }
                if let Some(t) = start {
                    phases[3] += t.elapsed();
                }
            }
            begin = end;
        }
        let start = stamp();
        combine(dst, &self.parts, gates);
        if let Some(t) = start {
            phases[3] += t.elapsed();
        }
        Ok(phases)
    }
}

fn indexed_check(device: Device, dir: &Path) -> Result<()> {
    use tensil::{Dim, IndexedLinear, Input, Linear, Outputs, Tensor};
    const CAP: usize = 32;
    let mut ws = device.workspace()?;
    let tokens = Dim::dynamic(1..=CAP)?;
    let ids = Input::new((tokens, TOP))?;
    let x = Input::new((tokens, K))?;
    let gates = Input::new((tokens, TOP))?;
    let routes = Tensor::input(&ids);
    let project = |input: Tensor<3>, name, bias, width| -> Result<_> {
        let mut weights = Vec::new();
        let mut biases = Vec::new();
        for e in 0..EXPERTS {
            let path = dir.join(format!("expert-{e}"));
            weights.push(layer(&path, name, width)?);
            biases.extend(floats(&path, bias, width)?);
        }
        let bank = IndexedLinear::prepare(weights)?;
        let bias = Linear::dense([EXPERTS, width], biases)?;
        let projected = input.indexed_project(&bank, &routes)?;
        Ok((&projected + &routes.embedding(&bias)?)?)
    };
    let shared = Tensor::input(&x).reshape((tokens, 1, K))?;
    let pairs = project(shared, "mlp1.bin", "b1.bin", 2 * K)?.reshape((tokens, TOP, K, 2))?;
    let gate = pairs.narrow(3, 0, 1)?.clamp(f32::NEG_INFINITY, 7.)?;
    let linear = pairs.narrow(3, 1, 1)?.clamp(-7., 7.)?;
    let glu = (&gate * &(&gate * 1.702).sigmoid())?;
    let shifted = (&linear + &Tensor::constant([], &[1.])?)?;
    let hidden = (&glu * &shifted)?.reshape((tokens, TOP, K))?;
    let parts = project(hidden, "mlp2.bin", "b2.bin", K)?;
    let weights = Tensor::input(&gates).reshape((tokens, 1, TOP))?;
    let mut outputs = Outputs::new();
    let result = outputs.request(&weights.matmul(&parts)?.reshape((tokens, K))?);
    let scratch = 7 * CAP * TOP * K * size_of::<f32>();
    let plan = outputs.prepare_with_limit(&mut ws, scratch)?;
    let (mut j, mut input) = (ids.reserve(device)?, x.reserve(device)?);
    let mut w = gates.reserve(device)?;
    let mut y = result.reserve(device)?;
    for n in [1, CAP, 1] {
        let batch = Batch::read(dir, n)?;
        let before = ALLOCS.get();
        j.fill([n, TOP], |i| batch.ids[i])?;
        input.fill([n, K], |i| batch.x[i])?;
        w.fill([n, TOP], |i| batch.gates[i])?;
        plan.run(&mut ws, (&input, &j, &w), [result.bind(&mut y)])?;
        assert_eq!(y.shape(), Some([n, K]));
        let row = y.read()?;
        assert_eq!(row.len(), batch.reference.len());
        let err = check(row, &batch.reference);
        assert_eq!(ALLOCS.get(), before);
        println!("indexed tokens={n} max_abs={err:e} rust_allocations=0");
    }
    Ok(())
}

pub(super) fn bench(device: Device, dir: &Path, order: &str) -> Result<()> {
    if order == "indexed-check" {
        return indexed_check(device, dir);
    }
    if matches!(order, "workers" | "workers-reverse" | "workers-check") {
        return workers::bench(device, dir, order);
    }
    let (rows, cap): (&[usize], usize) = match order {
        "forward" | "profile" | "check" => (&[1, 32, 512], MAX_TOKENS),
        "reverse" => (&[512, 32, 1], MAX_TOKENS),
        "cap32" => (&[32], 32),
        _ => return Err("invalid routed order".into()),
    };
    let chunk = std::env::var("EXPERT_CHUNK").map_or(Ok(cap), |value| value.parse())?;
    if !(1..=cap).contains(&chunk) {
        return Err("EXPERT_CHUNK must be within the batch capacity".into());
    }
    let start = Instant::now();
    let mut layer = Layer::prepare(device, dir, cap, chunk)?;
    let mut ws = device.workspace()?;
    layer.blocks[0].1.reserve_workspace(&mut ws)?;
    println!(
        "prepare_including_io_ms={:.3} capacity={cap} expert_chunk={chunk}",
        start.elapsed().as_secs_f64() * 1e3
    );
    let mut output = vec![GUARD; (cap + 1) * K];
    for &n in rows {
        let batch = Batch::read(dir, n)?;
        let mut counts = [0; EXPERTS];
        for &e in &batch.ids {
            counts[e as usize] += 1;
        }
        println!("tokens={n} expert_rows={counts:?}");
        output.fill(GUARD);
        let mut samples = [0.; 101];
        let mut timings = [[0.; 4]; 101];
        let mut i = 0;
        let warm = Instant::now();
        let mut first = true;
        while i < samples.len() {
            let before = ALLOCS.get();
            let start = Instant::now();
            let phases = if order == "profile" {
                layer.run::<true>(
                    &mut ws,
                    &batch.x,
                    &batch.ids,
                    &batch.gates,
                    &mut output[..n * K],
                )?
            } else {
                layer.run::<false>(
                    &mut ws,
                    &batch.x,
                    &batch.ids,
                    &batch.gates,
                    &mut output[..n * K],
                )?
            };
            black_box(&output[..n * K]);
            let ms = start.elapsed().as_secs_f64() * 1e3;
            assert_eq!(ALLOCS.get(), before);
            let timed = warm.elapsed().as_secs() >= 3;
            if first || (timed && (i == 0 || i == 100)) {
                let err = check(&output[..n * K], &batch.reference);
                assert!(output[n * K..].iter().all(|v| *v == GUARD));
                println!("checked tokens={n} max_abs={err:e} ms={ms:.6} rust_allocations=0");
            }
            first = false;
            if order == "check" {
                break;
            }
            if timed {
                samples[i] = ms;
                timings[i] = phases.map(|d| d.as_secs_f64() * 1e3);
                i += 1;
            }
        }
        if order != "check" {
            println!("whole_samples_ms tokens={n} {samples:?}");
        }
        if order == "profile" {
            println!("group_gather_experts_combine_ms tokens={n} {timings:?}");
        }
    }
    Ok(())
}
