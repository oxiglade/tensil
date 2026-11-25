mod checkpoint;

use checkpoint::Checkpoint;
use serde::Deserialize;
use serde_json::json;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::time::{Duration, Instant};
use tensil::{
    topk_into, Device, Dim, Input, IoBuffer, Linear, Outputs, PreparedRows, RowOutput, Tensor,
    Workspace,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Deserialize)]
struct Config {
    model_type: String,
    hidden_act: String,
    hidden_size: usize,
    intermediate_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    num_hidden_layers: usize,
    vocab_size: usize,
    max_position_embeddings: usize,
    rms_norm_eps: f32,
    rope_theta: f32,
    tie_word_embeddings: bool,
    #[serde(default)]
    use_sliding_window: bool,
    rope_scaling: Option<serde_json::Value>,
}

impl Config {
    fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    fn kv_width(&self) -> usize {
        self.num_key_value_heads * self.head_dim()
    }

    fn validate(&self, context: usize, cap: usize) -> Result<()> {
        let q = self.num_attention_heads;
        let kv = self.num_key_value_heads;
        if self.model_type != "qwen2"
            || self.hidden_act != "silu"
            || !self.tie_word_embeddings
            || self.use_sliding_window
            || self.rope_scaling.is_some()
        {
            return Err("expected dense Qwen2 with tied embeddings, ordinary RoPE and full causal attention".into());
        }
        if q == 0
            || kv == 0
            || !q.is_multiple_of(kv)
            || self.hidden_size == 0
            || !self.hidden_size.is_multiple_of(q)
            || !self.head_dim().is_multiple_of(2)
            || self.intermediate_size == 0
            || self.num_hidden_layers == 0
            || self.vocab_size == 0
            || self.vocab_size > u32::MAX as usize
            || context == 0
            || context > self.max_position_embeddings
            || cap == 0
            || !self.rms_norm_eps.is_finite()
            || self.rms_norm_eps <= 0.
            || !self.rope_theta.is_finite()
            || self.rope_theta <= 0.
        {
            return Err("invalid Qwen2 dimensions, constants or context".into());
        }
        Ok(())
    }
}

struct Layer {
    qkv: PreparedRows,
    projected: [RowOutput<2>; 3],
    block: PreparedRows,
    output: RowOutput<2>,
    keys: IoBuffer<2>,
    values: IoBuffer<2>,
}

fn rotate(
    x: &Tensor<2>,
    heads: usize,
    d: usize,
    rotation: &Tensor<5>,
) -> std::result::Result<Tensor<2>, tensil::Error> {
    let [tokens, width] = x.dims();
    let pairs = x
        .reshape((tokens, heads, 2, d / 2, 1))?
        .permute([0, 1, 3, 2, 4])?;
    rotation
        .matmul(&pairs)?
        .permute([0, 1, 3, 2, 4])?
        .reshape((tokens, width))
}

struct Model {
    cfg: Config,
    cap: usize,
    context: usize,
    embedding: Linear,
    embedding_bytes: u64,
    tied_duplicate_bytes: u64,
    layers: Vec<Layer>,
    rotary: Vec<[f32; 4]>,
    head: PreparedRows,
    head_out: RowOutput<2>,
    workspace: Workspace,
    hidden_slot: Input<2>,
    query: Input<2>,
    key: Input<2>,
    value: Input<2>,
    mask_slot: Input<2>,
    rotation_slot: Input<5>,
    last_slot: Input<2>,
    hidden: IoBuffer<2>,
    next: IoBuffer<2>,
    q: IoBuffer<2>,
    k: IoBuffer<2>,
    v: IoBuffer<2>,
    rotation: IoBuffer<5>,
    mask: IoBuffer<2>,
    last: IoBuffer<2>,
    logits: IoBuffer<2>,
    position: usize,
}

impl Model {
    fn load(dir: &Path, cfg: Config, device: Device, cap: usize, context: usize) -> Result<Self> {
        let w = Checkpoint::open(dir)?;
        let h = cfg.hidden_size;
        let m = cfg.intermediate_size;
        let kv = cfg.kv_width();
        let d = cfg.head_dim();
        let mut workspace = device.workspace()?;
        let embedding_key = "model.embed_tokens.weight";
        let embedding = w.linear(embedding_key, [cfg.vocab_size, h])?;
        let embedding_bytes = w.bytes(embedding_key);
        let tied_duplicate_bytes = match device {
            Device::Scalar => 0,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Device::Metal => embedding_bytes,
        };
        let tokens = Dim::dynamic(1..=cap)?;
        let keys = Dim::dynamic(1..=context)?;
        let heads = cfg.num_key_value_heads;
        let groups = cfg.num_attention_heads / heads;
        let hidden_slot = Input::new((tokens, h))?;
        let query = Input::new((tokens, h))?;
        let key = Input::new((keys, kv))?;
        let value = Input::new((keys, kv))?;
        let mask_slot = Input::new((tokens, keys))?;
        let rotation_slot = Input::new((tokens, 1, d / 2, 2, 2))?;
        let rotation = Tensor::input(&rotation_slot);
        let x = Tensor::input(&hidden_slot);
        let q = Tensor::input(&query)
            .reshape((tokens, heads, groups, d))?
            .permute([1, 2, 0, 3])?;
        let k = Tensor::input(&key)
            .reshape((keys, heads, 1, d))?
            .permute([1, 2, 3, 0])?;
        let v = Tensor::input(&value)
            .reshape((keys, heads, 1, d))?
            .permute([1, 2, 0, 3])?;
        let scores = &q.matmul(&k)? * (d as f32).sqrt().recip();
        let probabilities = (&scores + &Tensor::input(&mask_slot))?.softmax(3)?;
        let attention = probabilities
            .matmul(&v)?
            .permute([2, 0, 1, 3])?
            .reshape((tokens, h))?;
        let last_slot = Input::new([1, h])?;
        let scaled_norm = |x: &Tensor<2>, name: &str| -> Result<Tensor<2>> {
            let weight = Tensor::constant([h], &w.vector(name, h)?)?;
            Ok((&x.rms_norm(1, cfg.rms_norm_eps)? * &weight)?)
        };
        let mut outputs = Outputs::new();
        let head_out = outputs.request(
            &scaled_norm(&Tensor::input(&last_slot), "model.norm.weight")?.project(&embedding)?,
        );
        let head = outputs.prepare(&mut workspace)?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let name = |s: &str| format!("model.layers.{i}.{s}");
            let linear = |s: &str, shape| w.linear(&name(s), shape);
            let normalized = scaled_norm(&x, &name("input_layernorm.weight"))?;
            let project = |part, width| -> Result<Tensor<2>> {
                let p = normalized.project(&linear(
                    &format!("self_attn.{part}_proj.weight"),
                    [width, h],
                )?)?;
                Ok((&p
                    + &Tensor::constant(
                        [width],
                        &w.vector(&name(&format!("self_attn.{part}_proj.bias")), width)?,
                    )?)?)
            };
            let mut outputs = Outputs::new();
            let projected = [
                outputs.request(&rotate(
                    &project("q", h)?,
                    cfg.num_attention_heads,
                    d,
                    &rotation,
                )?),
                outputs.request(&rotate(&project("k", kv)?, heads, d, &rotation)?),
                outputs.request(&project("v", kv)?),
            ];
            let qkv = outputs.prepare(&mut workspace)?;
            let residual =
                (&x + &attention.project(&linear("self_attn.o_proj.weight", [h, h])?)?)?;
            let normalized = scaled_norm(&residual, &name("post_attention_layernorm.weight"))?;
            let gate = normalized.project(&linear("mlp.gate_proj.weight", [m, h])?)?;
            let up = normalized.project(&linear("mlp.up_proj.weight", [m, h])?)?;
            let down = (&gate.silu() * &up)?.project(&linear("mlp.down_proj.weight", [h, m])?)?;
            let mut outputs = Outputs::new();
            let output = outputs.request(&(&residual + &down)?);
            layers.push(Layer {
                qkv,
                projected,
                block: outputs.prepare(&mut workspace)?,
                output,
                keys: key.reserve(device)?,
                values: value.reserve(device)?,
            });
        }
        let rotary = (0..context)
            .flat_map(|pos| {
                let theta = cfg.rope_theta;
                (0..d / 2).map(move |i| {
                    let angle = pos as f32 * theta.powf(-2. * i as f32 / d as f32);
                    let (s, c) = angle.sin_cos();
                    [c, -s, s, c]
                })
            })
            .collect();
        Ok(Self {
            logits: head_out.reserve(device)?,
            cfg,
            cap,
            context,
            embedding,
            embedding_bytes,
            tied_duplicate_bytes,
            rotary,
            hidden: hidden_slot.reserve(device)?,
            next: hidden_slot.reserve(device)?,
            q: query.reserve(device)?,
            k: layers[0].projected[1].reserve(device)?,
            v: layers[0].projected[2].reserve(device)?,
            mask: mask_slot.reserve(device)?,
            rotation: rotation_slot.reserve(device)?,
            last: last_slot.reserve(device)?,
            position: 0,
            layers,
            head,
            head_out,
            workspace,
            hidden_slot,
            query,
            key,
            value,
            mask_slot,
            rotation_slot,
            last_slot,
        })
    }

    fn run(&mut self, ids: &[u32]) -> Result<&[f32]> {
        if ids.is_empty()
            || ids.len() > self.context - self.position
            || ids.iter().any(|&id| id as usize >= self.cfg.vocab_size)
        {
            return Err("token batch outside model context or vocabulary".into());
        }
        let h = self.cfg.hidden_size;
        let half = self.cfg.head_dim() / 2;
        for chunk in ids.chunks(self.cap) {
            let n = chunk.len();
            let pos = self.position;
            let end = pos + n;
            self.rotation.fill([n, 1, half, 2, 2], |i| {
                self.rotary[pos * half + i / 4][i % 4]
            })?;
            self.mask.fill([n, end], |i| {
                if i % end <= pos + i / end {
                    0.
                } else {
                    f32::NEG_INFINITY
                }
            })?;
            self.hidden.fill_with([n, h], |dst| {
                self.embedding.gather_rows_into(chunk, dst).map(|_| ())
            })?;
            for b in &mut self.layers {
                b.qkv.run(
                    &mut self.workspace,
                    [
                        self.hidden_slot.bind(&self.hidden),
                        self.rotation_slot.bind(&self.rotation),
                    ],
                    [
                        b.projected[0].bind(&mut self.q),
                        b.projected[1].bind(&mut self.k),
                        b.projected[2].bind(&mut self.v),
                    ],
                )?;
                b.keys.write_rows(pos, &self.k.view()?)?;
                b.values.write_rows(pos, &self.v.view()?)?;
                b.block.run(
                    &mut self.workspace,
                    [
                        self.hidden_slot.bind(&self.hidden),
                        self.query.bind(&self.q),
                        self.key.bind(&b.keys),
                        self.value.bind(&b.values),
                        self.mask_slot.bind(&self.mask),
                    ],
                    [b.output.bind(&mut self.next)],
                )?;
                std::mem::swap(&mut self.hidden, &mut self.next);
            }
            self.position = end;
        }
        let hidden = self.hidden.read()?;
        self.last.fill([1, h], |i| hidden[hidden.len() - h + i])?;
        self.head.run(
            &mut self.workspace,
            [self.last_slot.bind(&self.last)],
            [self.head_out.bind(&mut self.logits)],
        )?;
        Ok(self.logits.read()?)
    }

    fn reset(&mut self) -> Result<()> {
        self.position = 0;
        for layer in &mut self.layers {
            layer
                .keys
                .fill([0, self.cfg.kv_width()], |_| unreachable!())?;
            layer
                .values
                .fill([0, self.cfg.kv_width()], |_| unreachable!())?;
        }
        Ok(())
    }

    fn host_logits(&mut self, ids: &[u32], logits: &mut [f32]) -> Result<f64> {
        let start = Instant::now();
        logits.copy_from_slice(self.run(ids)?);
        Ok(start.elapsed().as_secs_f64() * 1e3)
    }
}

#[derive(Deserialize)]
struct Request {
    prompt: Vec<u32>,
    decode_steps: usize,
    #[serde(default)]
    continuation: Vec<u32>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Requests {
    One(Request),
    Many(Vec<Request>),
}

fn time_pairs(model: &mut Model, req: &Request, logits: &mut [f32]) -> Result<()> {
    if req.decode_steps != 1 || req.continuation.len() != 1 {
        return Err("timing requires one forced continuation token per prompt".into());
    }
    let mut pair = |check: bool| -> Result<([f64; 2], [u32; 2])> {
        model.reset()?;
        let mut ms = [0.; 2];
        let mut top = [0; 2];
        for (i, ids) in [&req.prompt, &req.continuation].into_iter().enumerate() {
            ms[i] = model.host_logits(ids, logits)?;
            if check {
                if !logits.iter().all(|x| x.is_finite()) {
                    return Err("nonfinite timing logits".into());
                }
                topk_into(logits, &mut top[i..=i], &mut [0.])?;
            }
        }
        Ok((ms, top))
    };
    let (first, top1) = pair(true)?;
    let warm = Instant::now();
    let mut warm_pairs = 0;
    while warm.elapsed() < Duration::from_secs(3) {
        pair(false)?;
        warm_pairs += 1;
    }
    let mut samples = [[0.; 2]; 21];
    for (i, sample) in samples.iter_mut().enumerate() {
        let check = i == 0 || i == 20;
        let (ms, top) = pair(check)?;
        if check && top != top1 {
            return Err("timing top-1 changed from first pair".into());
        }
        *sample = ms;
    }
    let n = req.prompt.len();
    let phase = footprint();
    for (step, operation) in ["prefill", "decode"].into_iter().enumerate() {
        let raw = samples.map(|ms| ms[step]);
        let mut sorted = raw;
        sorted.sort_by(f64::total_cmp);
        println!(
            "{}",
            json!({"case": format!("{operation}-{n}"), "first_ms": first[step],
            "raw_ms": raw, "median_ms": sorted[10], "p90_ms": sorted[18],
            "chunks": if step == 0 { n.div_ceil(model.cap) } else { 1 },
            "warm_pairs": warm_pairs, "teacher_id": req.continuation[0], "argmax": top1[step],
            "position": n + step, "case_end_footprint_bytes": phase})
        );
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn footprint() -> Option<[u64; 2]> {
    unsafe extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut std::ffi::c_void) -> i32;
    }
    let mut info = [0u64; 40];
    // Darwin rusage_info_v4, indexed in u64 words including the two words of UUID.
    let status = unsafe { proc_pid_rusage(std::process::id() as i32, 4, info.as_mut_ptr().cast()) };
    (status == 0).then_some([info[9], info[30]])
}

#[cfg(not(target_os = "macos"))]
fn footprint() -> Option<[u64; 2]> {
    None
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if !(4..=5).contains(&args.len()) {
        return Err(
            "usage: qwen25-dense scalar|metal CHECKPOINT REQUEST.json ROW_CAP [LOGITS.jsonl|forward|reverse]"
                .into(),
        );
    }
    let device = match args[0].to_str() {
        Some("scalar") => Device::Scalar,
        #[cfg(all(feature = "metal", target_os = "macos"))]
        Some("metal") => Device::Metal,
        _ => return Err("expected scalar or a macOS build with --features metal".into()),
    };
    let dir = Path::new(&args[1]);
    let mut reqs = match serde_json::from_reader(BufReader::new(File::open(&args[2])?))? {
        Requests::One(req) => vec![req],
        Requests::Many(reqs) => reqs,
    };
    let mode = args.get(4).and_then(|arg| arg.to_str());
    let timed = matches!(mode, Some("forward" | "reverse"));
    if timed {
        if reqs.iter().map(|r| r.prompt.len()).collect::<Vec<_>>() != [32, 512] {
            return Err("timing expects the 32- and 512-token requests in that order".into());
        }
        if mode == Some("reverse") {
            reqs.reverse();
        }
    }
    let cfg: Config =
        serde_json::from_reader(BufReader::new(File::open(dir.join("config.json"))?))?;
    let mut context = 0;
    for req in &reqs {
        if req.prompt.is_empty()
            || (!req.continuation.is_empty() && req.continuation.len() != req.decode_steps)
            || req
                .prompt
                .iter()
                .chain(&req.continuation)
                .any(|&id| id as usize >= cfg.vocab_size)
        {
            return Err("invalid prompt or forced continuation IDs".into());
        }
        context = context.max(
            req.prompt
                .len()
                .checked_add(req.decode_steps)
                .ok_or("context overflow")?,
        );
    }
    let cap = args[3]
        .to_str()
        .ok_or("invalid row cap")?
        .parse::<usize>()?
        .min(reqs.iter().map(|r| r.prompt.len()).max().unwrap_or(0));
    cfg.validate(context, cap)?;
    let before = (args.len() == 5).then(footprint).flatten();
    let started = Instant::now();
    let mut model = Model::load(dir, cfg, device, cap, context)?;
    let load_s = started.elapsed().as_secs_f64();
    println!(
        "{}",
        json!({"load_s": load_s, "row_cap": cap, "context": context, "timing_order": mode.filter(|_| timed),
        "baseline_footprint_bytes": before, "loaded_footprint_bytes": (args.len() == 5).then(footprint).flatten(),
        "embedding_bytes": model.embedding_bytes, "tied_duplicate_bytes": model.tied_duplicate_bytes,
        "last_row_f32_bytes": model.cfg.hidden_size * size_of::<f32>(), "last_row_copy_bytes": model.cfg.hidden_size * size_of::<f32>(),
        "host_logit_copy_bytes": model.cfg.vocab_size * size_of::<f32>(),
        "joined_setup_qkv_bytes": 0,
        "kv_f32_bytes": 2 * context * model.cfg.kv_width() * model.cfg.num_hidden_layers * size_of::<f32>()})
    );
    let mut logits = vec![0.; model.cfg.vocab_size];
    if timed {
        for req in &reqs {
            time_pairs(&mut model, req, &mut logits)?;
        }
        return Ok(());
    }
    let mut capture = args.get(4).map(File::create).transpose()?;
    for (case, req) in reqs.iter().enumerate() {
        if case != 0 {
            model.reset()?;
        }
        let mut next = [0];
        for step in 0..=req.decode_steps {
            let ids = if step == 0 {
                &req.prompt[..]
            } else if req.continuation.is_empty() {
                &next
            } else {
                &req.continuation[step - 1..step]
            };
            let n = ids.len();
            let seconds = model.host_logits(ids, &mut logits)? / 1e3;
            let phase = capture.is_some().then(footprint).flatten();
            topk_into(&logits, &mut next, &mut [0.])?;
            println!(
                "{}",
                json!({"case": case, "step": step, "input_rows": n, "chunks": n.div_ceil(cap),
                    "position": model.position, "phase_footprint_bytes": phase,
                    "seconds": seconds, "argmax": next[0]})
            );
            if let Some(file) = capture.as_mut() {
                use std::io::Write;
                serde_json::to_writer(&mut *file, &logits)?;
                writeln!(file)?;
            }
        }
    }
    Ok(())
}
