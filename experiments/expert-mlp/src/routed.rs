use super::{check, floats, layer, Result, ALLOCS, GUARD, K};
use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::time::{Duration, Instant};
use tensil::{Block, Buffer, Device, ExpertWorkspace, Input};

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
    blocks: Vec<(Input, Block)>,
    xs: Buffer,
    ys: Buffer,
    chunk: usize,
    positions: Vec<usize>,
    parts: Vec<f32>,
}

impl Layer {
    fn prepare(
        device: Device,
        dir: &Path,
        capacity: usize,
        chunk: usize,
        shared: bool,
    ) -> Result<Self> {
        let prepare = if shared {
            Device::prepare_gpt_oss_expert_shared
        } else {
            Device::prepare_gpt_oss_expert
        };
        let mut blocks = Vec::with_capacity(EXPERTS);
        for e in 0..EXPERTS {
            let path = dir.join(format!("expert-{e}"));
            let up = layer(&path, "mlp1.bin", 2 * K)?;
            let down = layer(&path, "mlp2.bin", K)?;
            let slot = up.input(1..=chunk);
            let block = prepare(
                device,
                &up.forward(&slot),
                &floats(&path, "b1.bin", 2 * K)?,
                &down,
                &floats(&path, "b2.bin", K)?,
            )?;
            blocks.push((slot, block));
        }
        Ok(Self {
            xs: device.buffer_for(&blocks[0].0)?,
            ys: blocks[0].1.output_buffer()?,
            blocks,
            chunk,
            positions: vec![0; capacity * TOP],
            parts: vec![0.; capacity * TOP * K],
        })
    }

    fn expert_workspace(&self) -> Result<ExpertWorkspace> {
        Ok(self.blocks[0].1.expert_workspace()?)
    }

    fn run<const PROFILE: bool>(
        &mut self,
        x: &[f32],
        ids: &[u32],
        gates: &[f32],
        dst: &mut [f32],
        workspace: &mut ExpertWorkspace,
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
                let y = block.run_into_with_workspace(slot.bind(&x), &mut self.ys, workspace)?;
                if let Some(t) = start {
                    phases[2] += t.elapsed();
                }
                let start = stamp();
                for (&p, row) in positions.iter().zip(y.iter()) {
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

pub(super) fn bench(device: Device, dir: &Path, order: &str) -> Result<()> {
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
    let mut layer = Layer::prepare(device, dir, cap, chunk, true)?;
    let mut workspace = layer.expert_workspace()?;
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
                    &batch.x,
                    &batch.ids,
                    &batch.gates,
                    &mut output[..n * K],
                    &mut workspace,
                )?
            } else {
                layer.run::<false>(
                    &batch.x,
                    &batch.ids,
                    &batch.gates,
                    &mut output[..n * K],
                    &mut workspace,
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
