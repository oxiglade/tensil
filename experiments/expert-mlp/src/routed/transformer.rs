use super::{check, floats, Device, Layer, Result, ALLOCS, EXPERTS, GUARD, K, MAX_TOKENS, TOP};
use std::path::Path;
use std::time::Instant;
use tensil::{
    rms_norm_into, rope_in_place, softmax, topk_into, CausalAttention, Dim, Input, IoBuffer,
    Linear, Outputs, RowExecution, RowOutput, Tensor, Workspace,
};

pub(crate) mod model;

const D: usize = 64;
const Q: usize = 64 * D;
const KV: usize = 8 * D;
const EPS: f32 = 1e-5;

struct Dense {
    k: usize,
    out: RowOutput<2>,
    exec: RowExecution,
    x: IoBuffer<2>,
    y: IoBuffer<2>,
    bias: Vec<f32>,
}

impl Dense {
    fn load(
        device: Device,
        dir: &Path,
        inputs: usize,
        projections: &[(&str, usize)],
        cap: usize,
    ) -> Result<Self> {
        let width = projections.iter().map(|p| p.1).sum();
        let mut w = Vec::with_capacity(width * inputs);
        let mut bias = Vec::with_capacity(width);
        for &(name, outputs) in projections {
            w.extend(floats(
                dir,
                &format!("{name}.linear.weight.bin"),
                inputs * outputs,
            )?);
            bias.extend(floats(dir, &format!("{name}.linear.bias.bin"), outputs)?);
        }
        let weights = Linear::dense([width, inputs], w)?;
        let x = Input::new((Dim::dynamic(1..=cap)?, inputs))?;
        let mut outputs = Outputs::new();
        let out = outputs.request(&Tensor::input(&x).project(&weights)?);
        let exec = outputs.prepare_in(device.workspace()?, usize::MAX)?;
        Ok(Self {
            k: inputs,
            x: x.reserve(device)?,
            y: out.reserve(device)?,
            out,
            exec,
            bias,
        })
    }

    fn run(&mut self, n: usize, src: &[f32], dst: &mut [f32]) -> Result<()> {
        let k = self.k;
        self.x.fill_with([n, k], |row| {
            row.copy_from_slice(&src[..n * k]);
            Ok(())
        })?;
        self.exec.run(&self.x, [self.out.bind(&mut self.y)])?;
        let y = self.y.read()?;
        for (row, out) in y
            .chunks_exact(self.bias.len())
            .zip(dst.chunks_exact_mut(self.bias.len()))
        {
            for ((out, a), b) in out.iter_mut().zip(row).zip(&self.bias) {
                *out = a + b;
            }
        }
        Ok(())
    }
}

fn yarn_freqs(truncate: bool) -> [f32; D / 2] {
    let base = 150000_f64;
    let dim = |turns: f64| {
        D as f64 * (4096_f64 / (std::f64::consts::TAU * turns)).ln() / (2. * base.ln())
    };
    let (low, high) = (dim(32.), dim(1.));
    let (low, high) = if truncate {
        (low.floor(), high.ceil())
    } else {
        (low, high)
    };
    std::array::from_fn(|i| {
        let ramp = ((i as f64 - low) / (high - low)).clamp(0., 1.);
        ((1. - ramp + ramp / 32.) * base.powf(-2. * i as f64 / D as f64)) as f32
    })
}

struct Transformer {
    qkv: Dense,
    o: Dense,
    router: Dense,
    attention: CausalAttention,
    experts: Layer,
    norm1: Vec<f32>,
    norm2: Vec<f32>,
    freq: [f32; D / 2],
    normed: Vec<f32>,
    projected: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attended: Vec<f32>,
    residual: Vec<f32>,
    logits: Vec<f32>,
    ids: Vec<u32>,
    gates: Vec<f32>,
}

impl Transformer {
    fn load(
        device: Device,
        dir: &Path,
        cap: usize,
        window: usize,
        expert_cap: usize,
    ) -> Result<Self> {
        Ok(Self {
            qkv: Dense::load(
                device,
                dir,
                K,
                &[
                    ("self_attn.q_proj", Q),
                    ("self_attn.k_proj", KV),
                    ("self_attn.v_proj", KV),
                ],
                cap,
            )?,
            o: Dense::load(device, dir, Q, &[("self_attn.o_proj", K)], cap)?,
            router: Dense::load(device, dir, K, &[("mlp.router", EXPERTS)], cap)?,
            attention: CausalAttention::prepare(
                device,
                [Q / D, KV / D],
                D,
                window,
                cap,
                &floats(dir, "self_attn.sinks.bin", Q / D)?,
            )?,
            experts: Layer::prepare(device, dir, cap, expert_cap)?,
            norm1: floats(dir, "input_layernorm.weight.bin", K)?,
            norm2: floats(dir, "post_attention_layernorm.weight.bin", K)?,
            freq: yarn_freqs(false),
            normed: vec![0.; cap * K],
            projected: vec![0.; cap * (Q + 2 * KV)],
            q: vec![0.; cap * Q],
            k: vec![0.; cap * KV],
            v: vec![0.; cap * KV],
            attended: vec![0.; cap * Q],
            residual: vec![0.; cap * K],
            logits: vec![0.; cap * EXPERTS],
            ids: vec![0; cap * TOP],
            gates: vec![0.; cap * TOP],
        })
    }

    fn run(&mut self, ws: &mut Workspace, hidden: &[f32], out: &mut [f32]) -> Result<()> {
        let n = hidden.len() / K;
        assert_eq!(hidden.len(), n * K);
        let normed = &mut self.normed[..n * K];
        for (x, y) in hidden
            .as_chunks::<K>()
            .0
            .iter()
            .zip(normed.as_chunks_mut::<K>().0)
        {
            rms_norm_into(x, &self.norm1, EPS, y)?;
        }
        self.qkv.run(n, normed, &mut self.projected)?;
        let start = self.attention.position();
        let amplitude = 1. + 0.1 * 32_f32.ln();
        for i in 0..n {
            let row = &self.projected[i * (Q + 2 * KV)..][..Q + 2 * KV];
            let q = &mut self.q[i * Q..][..Q];
            let k = &mut self.k[i * KV..][..KV];
            q.copy_from_slice(&row[..Q]);
            k.copy_from_slice(&row[Q..Q + KV]);
            self.v[i * KV..][..KV].copy_from_slice(&row[Q + KV..]);
            let cs = self.freq.map(|f| {
                let (s, c) = ((start + i) as f32 * f).sin_cos();
                [c * amplitude, s * amplitude]
            });
            rope_in_place(q, &cs)?;
            rope_in_place(k, &cs)?;
        }
        let a = self.attention.run_into(
            &self.q[..n * Q],
            &self.k[..n * KV],
            &self.v[..n * KV],
            &mut self.attended,
        )?;
        self.o.run(n, a, &mut self.residual)?;
        let residual = &mut self.residual[..n * K];
        for (r, x) in residual.iter_mut().zip(hidden) {
            *r += x;
        }
        for (x, y) in residual
            .as_chunks::<K>()
            .0
            .iter()
            .zip(normed.as_chunks_mut::<K>().0)
        {
            rms_norm_into(x, &self.norm2, EPS, y)?;
        }
        self.router.run(n, normed, &mut self.logits)?;
        let ids = &mut self.ids[..n * TOP];
        let gates = &mut self.gates[..n * TOP];
        for ((logits, ids), values) in self
            .logits
            .as_chunks::<EXPERTS>()
            .0
            .iter()
            .zip(ids.as_chunks_mut::<TOP>().0)
            .zip(gates.as_chunks_mut::<TOP>().0)
        {
            topk_into(logits, ids, values)?;
            softmax(values);
        }
        let out = &mut out[..n * K];
        self.experts.run::<false>(ws, normed, ids, gates, out)?;
        for (o, r) in out.iter_mut().zip(residual) {
            *o += *r;
        }
        Ok(())
    }
}

fn check_case(
    block: &mut Transformer,
    ws: &mut Workspace,
    path: &Path,
    n: usize,
    at: usize,
    output: &mut [f32],
) -> Result<()> {
    let hidden = floats(path, "hidden.bin", n * K)?;
    output.fill(GUARD);
    let before = ALLOCS.get();
    let t = Instant::now();
    block.run(ws, &hidden, output)?;
    let ms = t.elapsed().as_secs_f64() * 1000.;
    assert_eq!(ALLOCS.get(), before);
    assert_eq!(block.attention.position(), at + n);
    assert!(output[n * K..].iter().all(|v| *v == GUARD));
    let err = check(&output[..n * K], &floats(path, "output.bin", n * K)?);
    let raw = std::fs::read(path.join("route-ids.bin"))?;
    assert_eq!(raw.len(), n * TOP * 4);
    let gates = floats(path, "route-gates.bin", n * TOP)?;
    for (i, b) in raw.as_chunks::<{ TOP * 4 }>().0.iter().enumerate() {
        for (j, id) in b.as_chunks::<4>().0.iter().enumerate() {
            let pos = block.ids[i * TOP..][..TOP]
                .iter()
                .position(|e| *e == u32::from_le_bytes(*id))
                .expect("route set differs");
            assert!((block.gates[i * TOP + pos] - gates[i * TOP + j]).abs() < 1e-4);
        }
    }
    let retained = if at == 0 { n } else { (at + n).min(128) };
    for (file, rows) in [("after-k.bin", &block.k), ("after-v.bin", &block.v)] {
        let reference = floats(path, file, retained * KV)?;
        for i in 0..n {
            for h in 0..KV / D {
                let begin = (h * retained + retained - n + i) * D;
                let r = &reference[begin..][..D];
                let y = &rows[i * KV + h * D..][..D];
                let peak = r.iter().fold(0_f32, |a, b| a.max(b.abs()));
                assert!(
                    y.iter().zip(r).all(|(a, b)| (a - b).abs() <= 1e-4 * peak),
                    "{file} token {i} head {h}"
                );
            }
        }
    }
    println!("case={} rows={n} offset={at} output_max_abs={err:e} routes=match projected_kv=match rust_allocations=0 first_ms={ms:.3}", path.display());
    Ok(())
}

pub(crate) fn bench(device: Device, dir: &Path, order: &str) -> Result<()> {
    let lens = match order {
        "check" | "forward" => [32, 512],
        "reverse" => [512, 32],
        _ => return Err("invalid transformer order".into()),
    };
    let mut block = Transformer::load(device, dir, MAX_TOKENS, 128, 128)?;
    let mut ws = device.workspace()?;
    block.experts.blocks[0].1.reserve_workspace(&mut ws)?;
    // The layer-0 fixture was recorded with mlx-lm 0.32.2, which ignores truncate=false.
    block.freq = yarn_freqs(true);
    let mut output = vec![GUARD; (MAX_TOKENS + 1) * K];
    for n in lens {
        let prefill = dir.join(format!("prefill-{n}"));
        let decode = dir.join(format!("decode-{n}"));
        block.attention.reset();
        check_case(&mut block, &mut ws, &prefill, n, 0, &mut output)?;
        check_case(&mut block, &mut ws, &decode, 1, n, &mut output)?;
        if order != "check" {
            let x = floats(&prefill, "hidden.bin", n * K)?;
            let next = floats(&decode, "hidden.bin", K)?;
            let mut samples = [[0.; 101]; 2];
            let warm = Instant::now();
            let mut i = 0;
            while i < 101 {
                block.attention.reset();
                let before = ALLOCS.get();
                for (cell, input) in samples.iter_mut().zip([x.as_slice(), &next]) {
                    let start = Instant::now();
                    block.run(&mut ws, input, &mut output)?;
                    std::hint::black_box(&output[..input.len()]);
                    cell[i] = start.elapsed().as_secs_f64() * 1000.;
                }
                assert_eq!(ALLOCS.get(), before);
                if warm.elapsed().as_secs() >= 3 {
                    i += 1;
                }
            }
            for (case, values) in ["prefill", "decode"].into_iter().zip(samples) {
                println!("case={case}-{n} whole_ms={values:?}");
            }
        }
    }
    Ok(())
}
