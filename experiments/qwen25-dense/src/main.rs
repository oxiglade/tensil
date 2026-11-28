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
    WorkingPrecision, Workspace,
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
    block: PreparedRows,
    key: RowOutput<2>,
    value: RowOutput<2>,
    output: RowOutput<2>,
}

struct Sequence {
    cache: Vec<(IoBuffer<2>, IoBuffer<2>)>,
    position: Option<usize>,
}

impl Sequence {
    fn reset(&mut self) {
        self.position = Some(0);
        for (k, v) in &mut self.cache {
            k.clear();
            v.clear();
        }
    }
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

enum HeadOutput {
    Logits(RowOutput<2>, IoBuffer<2>),
    Token {
        token: RowOutput<2, u32>,
        id: IoBuffer<2, u32>,
        best: RowOutput<2>,
        top: IoBuffer<2>,
    },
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
    head_out: HeadOutput,
    allowed: Option<(Input<2, u8>, IoBuffer<2, u8>)>,
    workspace: Workspace,
    hidden_slot: Input<2>,
    rotation_slot: Input<5>,
    hidden: IoBuffer<2>,
    next: IoBuffer<2>,
    rotation: IoBuffer<5>,
}

impl Model {
    fn load(
        dir: &Path,
        cfg: Config,
        device: Device,
        cap: usize,
        context: usize,
        token_only: bool,
        constrained: bool,
    ) -> Result<Self> {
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
            #[cfg(all(feature = "cuda", target_os = "linux", target_arch = "x86_64"))]
            Device::Cuda => embedding_bytes,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Device::Metal => embedding_bytes,
        };
        let tokens = Dim::dynamic(1..=cap)?;
        let keys = Dim::dynamic(1..=context)?;
        let heads = cfg.num_key_value_heads;
        let groups = cfg.num_attention_heads / heads;
        let hidden_slot = Input::new((tokens, h))?;
        let rotation_slot = Input::new((tokens, 1, d / 2, 2, 2))?;
        let rotation = Tensor::input(&rotation_slot);
        let x = Tensor::input(&hidden_slot);
        let scaled_norm = |x: &Tensor<2>, name: &str| -> Result<Tensor<2>> {
            let weight = Tensor::constant([h], &w.vector(name, h)?)?;
            Ok((&x.rms_norm(1, cfg.rms_norm_eps)? * &weight)?)
        };
        let mut outputs = Outputs::new();
        let logits = scaled_norm(&x.tail(0, 1)?, "model.norm.weight")?.project(&embedding)?;
        let mut allowed = None;
        let head_out = if token_only {
            let choice = if constrained {
                let slot = Input::new([1, cfg.vocab_size])?;
                let choice = logits.argmax_where(1, &Tensor::input(&slot))?;
                let buf = slot.reserve(device)?;
                allowed = Some((slot, buf));
                choice
            } else {
                logits.argmax(1)?
            };
            let token = outputs.request(&choice);
            let best = outputs.request(&logits.max(1)?);
            HeadOutput::Token {
                id: token.reserve(device)?,
                top: best.reserve(device)?,
                token,
                best,
            }
        } else {
            let slot = outputs.request(&logits);
            let buf = slot.reserve(device)?;
            HeadOutput::Logits(slot, buf)
        };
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
            let q = rotate(&project("q", h)?, cfg.num_attention_heads, d, &rotation)?
                .reshape((tokens, heads, groups, d))?
                .permute([1, 2, 0, 3])?;
            let (k, key) =
                rotate(&project("k", kv)?, heads, d, &rotation)?.append_rows(keys, &mut outputs)?;
            let (v, value) = project("v", kv)?.append_rows(keys, &mut outputs)?;
            let k = k.reshape((keys, heads, 1, d))?.permute([1, 2, 3, 0])?;
            let v = v.reshape((keys, heads, 1, d))?.permute([1, 2, 0, 3])?;
            let scores = &q.matmul(&k)? * (d as f32).sqrt().recip();
            let probabilities = scores.mask_causal()?.softmax(3)?;
            let attention = probabilities
                .matmul(&v)?
                .permute([2, 0, 1, 3])?
                .reshape((tokens, h))?;
            let (residual_input, attention) = if i + 1 == cfg.num_hidden_layers {
                (x.tail(0, 1)?, attention.tail(0, 1)?)
            } else {
                (x.clone(), attention)
            };
            let residual = (&residual_input
                + &attention.project(&linear("self_attn.o_proj.weight", [h, h])?)?)?;
            let normalized = scaled_norm(&residual, &name("post_attention_layernorm.weight"))?;
            let gate = normalized.project(&linear("mlp.gate_proj.weight", [m, h])?)?;
            let up = normalized.project(&linear("mlp.up_proj.weight", [m, h])?)?;
            let down = (&gate.silu() * &up)?.project(&linear("mlp.down_proj.weight", [h, m])?)?;
            let output = outputs.request(&(&residual + &down)?);
            layers.push(Layer {
                block: outputs.prepare(&mut workspace)?,
                output,
                key,
                value,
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
            cfg,
            cap,
            context,
            embedding,
            embedding_bytes,
            tied_duplicate_bytes,
            rotary,
            hidden: hidden_slot.reserve(device)?,
            next: hidden_slot.reserve(device)?,
            rotation: rotation_slot.reserve(device)?,
            layers,
            head,
            head_out,
            allowed,
            workspace,
            hidden_slot,
            rotation_slot,
        })
    }

    fn sequence(&self, device: Device) -> Result<Sequence> {
        let cache = self
            .layers
            .iter()
            .map(|l| Ok((l.key.reserve(device)?, l.value.reserve(device)?)))
            .collect::<Result<_>>()?;
        Ok(Sequence {
            cache,
            position: Some(0),
        })
    }

    fn advance(&mut self, seq: &mut Sequence, ids: &[u32]) -> Result<usize> {
        let mut pos = seq.position.ok_or("reset sequence after a failed step")?;
        if ids.is_empty()
            || ids.len() > self.context - pos
            || ids.iter().any(|&id| id as usize >= self.cfg.vocab_size)
        {
            return Err("token batch outside model context or vocabulary".into());
        }
        let h = self.cfg.hidden_size;
        let half = self.cfg.head_dim() / 2;
        seq.position = None;
        for chunk in ids.chunks(self.cap) {
            let n = chunk.len();
            self.rotation.fill([n, 1, half, 2, 2], |i| {
                self.rotary[pos * half + i / 4][i % 4]
            })?;
            self.hidden.fill_with([n, h], |dst| {
                self.embedding.gather_rows_into(chunk, dst).map(|_| ())
            })?;
            for (b, (k, v)) in self.layers.iter().zip(&mut seq.cache) {
                b.block.run(
                    &mut self.workspace,
                    [
                        self.hidden_slot.bind(&self.hidden),
                        self.rotation_slot.bind(&self.rotation),
                    ],
                    [
                        b.key.bind(k),
                        b.value.bind(v),
                        b.output.bind(&mut self.next),
                    ],
                )?;
                std::mem::swap(&mut self.hidden, &mut self.next);
            }
            pos += n;
        }
        Ok(pos)
    }

    fn host_logits(&mut self, seq: &mut Sequence, ids: &[u32], logits: &mut [f32]) -> Result<f64> {
        let start = Instant::now();
        let pos = self.advance(seq, ids)?;
        let HeadOutput::Logits(slot, buf) = &mut self.head_out else {
            return Err("expected full-logit head".into());
        };
        self.head.run(
            &mut self.workspace,
            [self.hidden_slot.bind(&self.hidden)],
            [slot.bind(buf)],
        )?;
        logits.copy_from_slice(buf.read()?);
        seq.position = Some(pos);
        Ok(start.elapsed().as_secs_f64() * 1e3)
    }

    fn next_token(&mut self, seq: &mut Sequence, ids: &[u32]) -> Result<u32> {
        let pos = self.advance(seq, ids)?;
        let HeadOutput::Token {
            token,
            id,
            best,
            top,
        } = &mut self.head_out
        else {
            return Err("expected token head".into());
        };
        let hidden = self.hidden_slot.bind(&self.hidden);
        let outputs = [token.bind(id), best.bind(top)];
        if let Some((slot, mask)) = &self.allowed {
            self.head
                .run(&mut self.workspace, [hidden, slot.bind(mask)], outputs)?;
        } else {
            self.head.run(&mut self.workspace, [hidden], outputs)?;
        }
        let [value] = *top.read()? else {
            return Err("expected one maximum".into());
        };
        if value.is_nan() {
            return Err(tensil::Error::Invalid("invalid top-k input or output").into());
        }
        let [id] = *id.read()? else {
            return Err("expected one token ID".into());
        };
        if id == tensil::NO_INDEX {
            return Err("no allowed token".into());
        }
        seq.position = Some(pos);
        Ok(id)
    }
}

#[derive(Deserialize)]
struct Request {
    prompt: Vec<u32>,
    decode_steps: usize,
    #[serde(default)]
    continuation: Vec<u32>,
    allowed_tokens: Option<Vec<u32>>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Requests {
    One(Request),
    Many(Vec<Request>),
}

fn time_pairs(
    model: &mut Model,
    seq: &mut Sequence,
    req: &Request,
    logits: &mut [f32],
    precision: &str,
) -> Result<()> {
    if req.decode_steps != 1 || req.continuation.len() != 1 {
        return Err("timing requires one forced continuation token per prompt".into());
    }
    let mut pair = |check: bool| -> Result<([f64; 2], [u32; 2])> {
        seq.reset();
        let mut ms = [0.; 2];
        let mut top = [0; 2];
        for (i, ids) in [&req.prompt, &req.continuation].into_iter().enumerate() {
            ms[i] = model.host_logits(seq, ids, logits)?;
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
            "working_precision": precision,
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
    let (precision, args) = match args.as_slice() {
        [flag, value, rest @ ..] if flag == "--working-precision" => (
            value.to_str().ok_or("invalid precision name")?.parse()?,
            rest,
        ),
        rest => (WorkingPrecision::default(), rest),
    };
    if !(4..=5).contains(&args.len()) {
        return Err(
            "usage: qwen25-dense [--working-precision fp32] scalar|metal|cuda CHECKPOINT REQUEST.json ROW_CAP [LOGITS.jsonl|forward|reverse|--token-only]"
                .into(),
        );
    }
    let device = match args[0].to_str() {
        Some("scalar") => Device::Scalar,
        #[cfg(all(feature = "cuda", target_os = "linux", target_arch = "x86_64"))]
        Some("cuda") => Device::Cuda,
        #[cfg(all(feature = "metal", target_os = "macos"))]
        Some("metal") => Device::Metal,
        _ => return Err("expected scalar or a GPU backend enabled for this platform".into()),
    };
    let dir = Path::new(&args[1]);
    let mut reqs = match serde_json::from_reader(BufReader::new(File::open(&args[2])?))? {
        Requests::One(req) => vec![req],
        Requests::Many(reqs) => reqs,
    };
    let mode = args.get(4).and_then(|arg| arg.to_str());
    let token_only = mode == Some("--token-only");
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
    let constrained = reqs.iter().any(|r| r.allowed_tokens.is_some());
    if constrained && !token_only {
        return Err("allowed_tokens requires --token-only".into());
    }
    let mut context = 0;
    for req in &reqs {
        if req
            .allowed_tokens
            .iter()
            .flatten()
            .any(|&id| id as usize >= cfg.vocab_size)
        {
            return Err("allowed token outside vocabulary".into());
        }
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
    let mut model = match precision {
        WorkingPrecision::F32 => {
            Model::load(dir, cfg, device, cap, context, token_only, constrained)?
        }
    };
    let mut seq = model.sequence(device)?;
    let load_s = started.elapsed().as_secs_f64();
    let precision = precision.to_string();
    let host_logits_len = if token_only { 0 } else { model.cfg.vocab_size };
    println!(
        "{}",
        json!({"load_s": load_s, "row_cap": cap, "context": context, "timing_order": mode.filter(|_| timed),
        "working_precision": precision,
        "baseline_footprint_bytes": before, "loaded_footprint_bytes": (args.len() == 5).then(footprint).flatten(),
        "embedding_bytes": model.embedding_bytes, "tied_duplicate_bytes": model.tied_duplicate_bytes,
        "last_row_f32_bytes": model.cfg.hidden_size * size_of::<f32>(), "last_row_copy_bytes": 0,
        "host_logit_copy_bytes": host_logits_len * size_of::<f32>(),
        "joined_setup_qkv_bytes": 0,
        "kv_f32_bytes": 2 * context * model.cfg.kv_width() * model.cfg.num_hidden_layers * size_of::<f32>()})
    );
    let mut logits = vec![0.; host_logits_len];
    if timed {
        for req in &reqs {
            time_pairs(&mut model, &mut seq, req, &mut logits, &precision)?;
        }
        return Ok(());
    }
    let mut capture = args
        .get(4)
        .filter(|_| !token_only)
        .map(File::create)
        .transpose()?;
    for (case, req) in reqs.iter().enumerate() {
        if case != 0 {
            seq.reset();
        }
        if let Some((_, mask)) = &mut model.allowed {
            mask.fill_with([1, model.cfg.vocab_size], |bytes| {
                if let Some(ids) = &req.allowed_tokens {
                    for &id in ids {
                        bytes[id as usize] = 1;
                    }
                } else {
                    bytes.fill(1);
                }
                Ok(())
            })?;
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
            let seconds = if token_only {
                let start = Instant::now();
                next[0] = model.next_token(&mut seq, ids)?;
                start.elapsed().as_secs_f64()
            } else {
                let seconds = model.host_logits(&mut seq, ids, &mut logits)? / 1e3;
                topk_into(&logits, &mut next, &mut [0.])?;
                seconds
            };
            let phase = capture.is_some().then(footprint).flatten();
            println!(
                "{}",
                json!({"case": case, "step": step, "input_rows": n, "chunks": n.div_ceil(cap),
                    "working_precision": precision,
                    "position": seq.position, "phase_footprint_bytes": phase,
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
