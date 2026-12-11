use super::{
    floats, rms_norm_into, Device, Linear, Result, RowInput, Transformer, ALLOCS, EPS, GUARD, K,
    MAX_TOKENS,
};
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;
use std::time::Instant;
use tensil::{IoBuffer, ProjectionPlan, Workspace};

const VOCAB: usize = 201088;

pub(in crate::routed) fn bf16(path: &Path, shape: [usize; 2]) -> Result<Linear> {
    let elements = shape.iter().product::<usize>();
    let mut f = File::open(path)?;
    if f.metadata()?.len() != elements as u64 * 2 {
        return Err("invalid BF16 matrix size".into());
    }
    let mut data = Vec::with_capacity(elements);
    let mut bytes = [0; 32768];
    while data.len() < elements {
        let len = (elements - data.len()).min(bytes.len() / 2) * 2;
        f.read_exact(&mut bytes[..len])?;
        data.extend(
            bytes[..len]
                .as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(u16::from_le_bytes),
        );
    }
    Ok(Linear::dense_bf16(shape, data)?)
}

struct Model {
    embeddings: Linear,
    vocab: usize,
    layers: Vec<Transformer>,
    norm: Vec<f32>,
    head: ProjectionPlan,
    workspace: Workspace,
    slot: RowInput,
    last: IoBuffer<1>,
    scores: IoBuffer<1>,
    hidden: Vec<f32>,
    next: Vec<f32>,
    context: usize,
}

impl Model {
    fn load(
        device: Device,
        dir: &Path,
        depth: usize,
        vocab: usize,
        cap: usize,
        context: usize,
    ) -> Result<Self> {
        let head = bf16(&dir.join("lm_head.bf16"), [vocab, K])?;
        let slot = head.input(1..=1);
        let plan = device.prepare_projection(&head.forward(&slot))?;
        drop(head);
        let mut layers = Vec::with_capacity(depth);
        for i in 0..depth {
            let window = if i % 2 == 0 {
                128.min(context)
            } else {
                context
            };
            layers.push(Transformer::load(
                device,
                &dir.join(format!("layer-{i}")),
                cap,
                window,
                cap.min(128),
            )?);
        }
        let mut workspace = device.workspace()?;
        layers[0].experts.blocks[0]
            .1
            .reserve_workspace(&mut workspace)?;
        Ok(Self {
            workspace,
            embeddings: bf16(&dir.join("embed_tokens.bf16"), [vocab, K])?,
            vocab,
            norm: floats(dir, "norm.weight.bin", K)?,
            layers,
            last: device.reserve_io(K)?,
            scores: device.reserve_io(vocab)?,
            slot,
            head: plan,
            hidden: vec![0.; cap * K],
            next: vec![0.; cap * K],
            context,
        })
    }

    fn reset(&mut self) {
        for b in &mut self.layers {
            b.attention.reset();
        }
    }

    fn run(&mut self, tokens: &[u32], dst: &mut [f32]) -> Result<u32> {
        let vocab = self.vocab;
        let n = tokens.len();
        if n == 0
            || n > self.hidden.len() / K
            || dst.len() < vocab
            || n > self.context - self.layers[0].attention.position()
        {
            return Err("model input, context or output outside prepared capacity".into());
        }
        self.embeddings.gather_rows_into(tokens, &mut self.hidden)?;
        for b in &mut self.layers {
            b.run(
                &mut self.workspace,
                &self.hidden[..n * K],
                &mut self.next[..n * K],
            )?;
            std::mem::swap(&mut self.hidden, &mut self.next);
        }
        self.last.fill_with(K, |row| {
            rms_norm_into(&self.hidden[(n - 1) * K..n * K], &self.norm, EPS, row)
        })?;
        self.head.run_into(
            &mut self.workspace,
            self.slot.bind_io(&self.last)?,
            &mut self.scores,
        )?;
        dst[..vocab].copy_from_slice(self.scores.read()?);
        Ok(argmax(&dst[..vocab]) as u32)
    }
}

fn argmax(x: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..x.len() {
        if x[i] > x[best] {
            best = i;
        }
    }
    best
}

fn compare(out: &[f32], reference: &[f32]) -> Result<()> {
    assert_eq!(out.len(), reference.len());
    let (mut peak, mut error, mut squared) = (0_f32, 0_f32, 0_f64);
    for (&a, &b) in out.iter().zip(reference) {
        if !a.is_finite() || !b.is_finite() {
            return Err("nonfinite model logit".into());
        }
        peak = peak.max(b.abs());
        error = error.max((a - b).abs());
        squared += (f64::from(a) - f64::from(b)).powi(2);
    }
    println!(
        "logit_max_error={error:e} reference_peak={peak:e} rmse={:e} top1={} reference_top1={}",
        (squared / out.len() as f64).sqrt(),
        argmax(out),
        argmax(reference)
    );
    if error > 1e-4 * peak || argmax(out) != argmax(reference) {
        return Err("model logits differ from reference".into());
    }
    Ok(())
}

pub(crate) fn bench(device: Device, dir: &Path, order: &str) -> Result<()> {
    let sizes = match order {
        "check" | "forward" => [32, 512],
        "reverse" => [512, 32],
        _ => return Err("invalid model order".into()),
    };
    let token_bytes = std::fs::read(dir.join("tokens.u32"))?;
    let (words, tail) = token_bytes.as_chunks::<4>();
    if !tail.is_empty() || words.len() < MAX_TOKENS {
        return Err("invalid prompt IDs".into());
    }
    let tokens: Vec<_> = words.iter().copied().map(u32::from_le_bytes).collect();
    let t = Instant::now();
    let mut model = Model::load(device, dir, 24, VOCAB, MAX_TOKENS, MAX_TOKENS + 1)?;
    println!(
        "prepare_including_io_ms={:.3}",
        t.elapsed().as_secs_f64() * 1000.
    );
    let mut out = vec![GUARD; VOCAB + 1];
    for n in sizes {
        let references = [
            floats(dir, &format!("prefill-{n}.logits.bin"), VOCAB)?,
            floats(dir, &format!("decode-{n}.logits.bin"), VOCAB)?,
        ];
        let mut times = [[0.; 21]; 2];
        let warm = Instant::now();
        let mut i = 0;
        while i < times[0].len() {
            model.reset();
            let mut next = [0];
            for (pass, reference) in references.iter().enumerate() {
                let ids = if pass == 0 { &tokens[..n] } else { &next };
                let before = ALLOCS.get();
                let start = Instant::now();
                next[0] = model.run(ids, &mut out)?;
                times[pass][i] = start.elapsed().as_secs_f64() * 1000.;
                assert_eq!(before, ALLOCS.get());
                assert_eq!(out[VOCAB], GUARD);
                assert!(model
                    .layers
                    .iter()
                    .all(|b| b.attention.position() == n + pass));
                if i == 0 || i + 1 == times[pass].len() {
                    compare(&out[..VOCAB], reference)?;
                }
                if order == "check" {
                    let case = ["prefill", "decode"][pass];
                    let mut f = BufWriter::new(File::create(
                        dir.join(format!("{case}-{n}.tensil.logits.bin")),
                    )?);
                    for value in &out[..VOCAB] {
                        f.write_all(&value.to_le_bytes())?;
                    }
                    f.flush()?;
                }
            }
            if order == "check" {
                break;
            }
            if warm.elapsed().as_secs() >= 3 {
                i += 1;
            }
        }
        if order != "check" {
            println!(
                "prompt={n} prefill_ms={:?} decode_ms={:?}",
                times[0], times[1]
            );
        }
    }
    Ok(())
}
