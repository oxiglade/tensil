mod checkpoint;

use checkpoint::Checkpoint;
use serde::Deserialize;
use serde_json::json;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::time::{Duration, Instant};
use tensil::{
    rms_norm_into, rope_in_place, topk_into, CausalAttention, Device, Dim, Input, IoBuffer, Linear,
    Outputs, PreparedRows, ProjectionPlan, RowInput, RowOutput, Tensor, TensorView, Workspace,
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
    norm_attn: Vec<f32>,
    norm_mlp: IoBuffer<2>,
    q_bias: Vec<f32>,
    k_bias: Vec<f32>,
    v_bias: Vec<f32>,
    qkv: ProjectionPlan,
    o: ProjectionPlan,
    mlp: PreparedRows,
    down: RowOutput<2>,
    attention: CausalAttention,
}

fn normalized(x: &[f32], weights: &[f32], eps: f32, out: &mut IoBuffer<1>) -> Result<()> {
    let width = weights.len();
    out.fill_with(x.len(), |dst| {
        for (row, dst) in x.chunks_exact(width).zip(dst.chunks_exact_mut(width)) {
            rms_norm_into(row, weights, eps, dst)?;
        }
        Ok(())
    })?;
    Ok(())
}

fn add_bias(row: &[f32], bias: &[f32], dst: &mut [f32]) {
    for ((out, x), b) in dst.iter_mut().zip(row).zip(bias) {
        *out = x + b;
    }
}

struct Model {
    cfg: Config,
    cap: usize,
    context: usize,
    embedding: Linear,
    embedding_bytes: u64,
    tied_duplicate_bytes: u64,
    layers: Vec<Layer>,
    rotary: Vec<[f32; 2]>,
    norm: Vec<f32>,
    head: ProjectionPlan,
    workspace: Workspace,
    hidden_slot: RowInput,
    last_slot: RowInput,
    mlp_slot: Input<2>,
    norm_slot: Input<2>,
    hidden: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    hidden_in: IoBuffer<1>,
    projection_out: IoBuffer<1>,
    mlp_in: IoBuffer<2>,
    mlp_out: IoBuffer<2>,
    logits: IoBuffer<1>,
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
        let mlp_slot = Input::<2>::new((Dim::dynamic(1..=cap)?, h))?;
        let norm_slot = Input::<2>::new((1, h))?;
        let rms = Tensor::new(&mlp_slot).rms_norm(1, cfg.rms_norm_eps)?;
        let normalized_mlp = (&rms * &Tensor::new(&norm_slot))?;
        let hidden_slot = embedding.input(1..=cap);
        let last_slot = embedding.input(1..=1);
        let head = device.prepare_projection(&embedding.forward(&last_slot))?;
        let norm = w.vector("model.norm.weight", h)?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let key = |name: &str| format!("model.layers.{i}.{name}");
            let vector = |name, width| w.vector(&key(name), width);
            let linear = |name, shape| w.linear(&key(name), shape);
            let (mlp, down) = {
                let gate = normalized_mlp.project(&linear("mlp.gate_proj.weight", [m, h])?)?;
                let up = normalized_mlp.project(&linear("mlp.up_proj.weight", [m, h])?)?;
                let product = (&gate.silu() * &up)?;
                let down = product.project(&linear("mlp.down_proj.weight", [h, m])?)?;
                let mut outputs = Outputs::new();
                let down = outputs.add(&down);
                (outputs.prepare(&mut workspace)?, down)
            };
            let scale = vector("post_attention_layernorm.weight", h)?;
            let mut norm_mlp = norm_slot.reserve(device)?;
            norm_mlp.fill([1, h], |j| scale[j])?;
            let qkv = w.joined_bf16(
                &[
                    (key("self_attn.q_proj.weight"), h),
                    (key("self_attn.k_proj.weight"), kv),
                    (key("self_attn.v_proj.weight"), kv),
                ],
                h,
            )?;
            layers.push(Layer {
                norm_attn: vector("input_layernorm.weight", h)?,
                norm_mlp,
                q_bias: vector("self_attn.q_proj.bias", h)?,
                k_bias: vector("self_attn.k_proj.bias", kv)?,
                v_bias: vector("self_attn.v_proj.bias", kv)?,
                qkv: device.prepare_projection(&qkv.forward(&hidden_slot))?,
                o: device.prepare_projection(
                    &linear("self_attn.o_proj.weight", [h, h])?.forward(&hidden_slot),
                )?,
                mlp,
                down,
                attention: CausalAttention::prepare(
                    device,
                    [cfg.num_attention_heads, cfg.num_key_value_heads],
                    d,
                    context,
                    cap,
                    &[],
                )?,
            });
        }
        let rotary = (0..context)
            .flat_map(|pos| {
                let theta = cfg.rope_theta;
                (0..d / 2).map(move |i| {
                    let angle = pos as f32 * theta.powf(-2. * i as f32 / d as f32);
                    let (s, c) = angle.sin_cos();
                    [c, s]
                })
            })
            .collect();
        Ok(Self {
            logits: device.reserve_io(cfg.vocab_size)?,
            cfg,
            cap,
            context,
            embedding,
            embedding_bytes,
            tied_duplicate_bytes,
            rotary,
            norm,
            hidden: vec![0.; cap * h],
            q: vec![0.; cap * h],
            k: vec![0.; cap * kv],
            v: vec![0.; cap * kv],
            hidden_in: device.reserve_io(cap * h)?,
            projection_out: device.reserve_io(cap * (h + 2 * kv))?,
            mlp_in: mlp_slot.reserve(device)?,
            mlp_out: layers[0].down.reserve(device)?,
            layers,
            head,
            workspace,
            hidden_slot,
            mlp_slot,
            norm_slot,
            last_slot,
        })
    }

    fn run(&mut self, ids: &[u32]) -> Result<&[f32]> {
        let position = self.layers[0].attention.position();
        if ids.is_empty()
            || ids.len() > self.context - position
            || ids.iter().any(|&id| id as usize >= self.cfg.vocab_size)
        {
            return Err("token batch outside model context or vocabulary".into());
        }
        let h = self.cfg.hidden_size;
        let kv = self.cfg.kv_width();
        let half = self.cfg.head_dim() / 2;
        let eps = self.cfg.rms_norm_eps;
        for chunk in ids.chunks(self.cap) {
            let n = chunk.len();
            let x = &mut self.hidden[..n * h];
            self.embedding.gather_rows_into(chunk, x)?;
            let q = &mut self.q[..n * h];
            let k = &mut self.k[..n * kv];
            let v = &mut self.v[..n * kv];
            for b in &mut self.layers {
                normalized(x, &b.norm_attn, eps, &mut self.hidden_in)?;
                b.qkv.run_into(
                    &mut self.workspace,
                    self.hidden_slot.bind_io(&self.hidden_in)?,
                    &mut self.projection_out,
                )?;
                let pos = b.attention.position();
                for (i, row) in self
                    .projection_out
                    .read()?
                    .chunks_exact(h + 2 * kv)
                    .enumerate()
                {
                    let (qr, rest) = row.split_at(h);
                    let (kr, vr) = rest.split_at(kv);
                    let q = &mut q[i * h..][..h];
                    let k = &mut k[i * kv..][..kv];
                    add_bias(qr, &b.q_bias, q);
                    add_bias(kr, &b.k_bias, k);
                    add_bias(vr, &b.v_bias, &mut v[i * kv..][..kv]);
                    let cs = &self.rotary[(pos + i) * half..][..half];
                    rope_in_place(q, cs)?;
                    rope_in_place(k, cs)?;
                }
                self.hidden_in.fill_with(n * h, |out| {
                    b.attention.run_into(q, k, v, out)?;
                    Ok(())
                })?;
                b.o.run_into(
                    &mut self.workspace,
                    self.hidden_slot.bind_io(&self.hidden_in)?,
                    &mut self.projection_out,
                )?;
                let attn = TensorView::view(self.projection_out.read()?, [n, h])?;
                self.mlp_in.fill_with([n, h], |residual| {
                    attn.add_into(&TensorView::view(x, [n, h])?, residual)?;
                    Ok(())
                })?;
                b.mlp.run(
                    &mut self.workspace,
                    [
                        self.mlp_slot.bind(&self.mlp_in),
                        self.norm_slot.bind(&b.norm_mlp),
                    ],
                    [b.down.bind(&mut self.mlp_out)],
                )?;
                TensorView::view(self.mlp_out.read()?, [n, h])?
                    .add_into(&TensorView::view(self.mlp_in.read()?, [n, h])?, x)?;
            }
        }
        let n = (ids.len() - 1) % self.cap + 1;
        let last = &self.hidden[(n - 1) * h..n * h];
        normalized(last, &self.norm, eps, &mut self.hidden_in)?;
        self.head.run_into(
            &mut self.workspace,
            self.last_slot.bind_io(&self.hidden_in)?,
            &mut self.logits,
        )?;
        Ok(self.logits.read()?)
    }

    fn reset(&mut self) {
        for layer in &mut self.layers {
            layer.attention.reset();
        }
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
        model.reset();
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
        .min(context);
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
        "last_row_f32_bytes": model.cfg.hidden_size * size_of::<f32>(), "last_row_copy_bytes": 0,
        "host_logit_copy_bytes": model.cfg.vocab_size * size_of::<f32>(),
        "joined_setup_qkv_bytes": 2 * model.cfg.hidden_size * (model.cfg.hidden_size + 2 * model.cfg.kv_width()),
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
            model.reset();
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
                    "position": model.layers[0].attention.position(), "phase_footprint_bytes": phase,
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
