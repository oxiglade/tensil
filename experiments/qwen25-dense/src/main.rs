mod checkpoint;

use checkpoint::Checkpoint;
use serde::Deserialize;
use serde_json::json;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::time::{Duration, Instant};
use tensil::{
    topk_into, Device, Dim, Input, IoBuffer, Outputs, PreparedRows, RowBinding, RowOutput, Tensor,
    WorkingPrecision, Workspace,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Counts heap allocations so timing records can show that a warm call makes none.
struct Counting;

static ALLOCATIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

unsafe impl std::alloc::GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        unsafe { std::alloc::System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        unsafe { std::alloc::System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: std::alloc::Layout, size: usize) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        unsafe { std::alloc::System.realloc(ptr, layout, size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn allocations() -> u64 {
    ALLOCATIONS.load(std::sync::atomic::Ordering::Relaxed)
}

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
    let pairs = x.reshape((tokens, heads, 2, d / 2, 1))?.swap_axes(2, 3)?;
    rotation
        .matmul(&pairs)?
        .swap_axes(2, 3)?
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
    token_ids: IoBuffer<1, u32>,
    embedding_bytes: u64,
    layers: Vec<Layer>,
    rotary: Vec<[f32; 4]>,
    head: PreparedRows,
    head_out: HeadOutput,
    allowed: Option<IoBuffer<2, u8>>,
    workspace: Workspace,
    hidden: IoBuffer<2>,
    next: IoBuffer<2>,
    rotation: IoBuffer<5>,
}

impl Model {
    #[allow(clippy::too_many_arguments)]
    fn load(
        dir: &Path,
        cfg: Config,
        device: Device,
        precision: WorkingPrecision,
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
        let mut workspace = device.workspace_with(precision)?;
        let embedding_key = "model.embed_tokens.weight";
        let embedding = w.linear(embedding_key, [cfg.vocab_size, h])?;
        let embedding_bytes = w.bytes(embedding_key);
        let tokens = Dim::dynamic(1..=cap)?;
        let token_slot = Input::new([tokens])?;
        let keys = Dim::dynamic(1..=context)?;
        let heads = cfg.num_key_value_heads;
        let groups = cfg.num_attention_heads / heads;
        let hidden_slot = Input::new((tokens, h))?;
        let rotation_slot = Input::new((tokens, 1, d / 2, 2, 2))?;
        let rotation = Tensor::input(&rotation_slot);
        let x = Tensor::input(&hidden_slot);
        let scaled_norm = |x: &Tensor<2>, name: &str| -> Result<Tensor<2>> {
            let weight = Tensor::constant_owned([h], w.vector(name, h)?)?;
            Ok((&x.rms_norm(1, cfg.rms_norm_eps)? * &weight)?)
        };
        let mut outputs = Outputs::new();
        let logits = scaled_norm(&x.tail(0, 1)?, "model.norm.weight")?.project(&embedding)?;
        let mut allowed = None;
        let head_out = if token_only {
            let choice = if constrained {
                let slot = Input::new([1, cfg.vocab_size])?;
                let choice = logits.argmax_where(1, &Tensor::input(&slot))?;
                allowed = Some(slot.reserve(device)?);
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
            let x = if i == 0 {
                Tensor::input(&token_slot).embedding(&embedding)?
            } else {
                x.clone()
            };
            let name = |s: &str| format!("model.layers.{i}.{s}");
            let linear = |s: &str, shape| w.linear(&name(s), shape);
            let normalized = scaled_norm(&x, &name("input_layernorm.weight"))?;
            let project = |part, width| -> Result<Tensor<2>> {
                let p = normalized.project(&linear(
                    &format!("self_attn.{part}_proj.weight"),
                    [width, h],
                )?)?;
                Ok((&p
                    + &Tensor::constant_owned(
                        [width],
                        w.vector(&name(&format!("self_attn.{part}_proj.bias")), width)?,
                    )?)?)
            };
            let mut outputs = Outputs::new();
            let q = rotate(&project("q", h)?, cfg.num_attention_heads, d, &rotation)?
                .reshape((tokens, heads, groups, d))?
                .move_axis(0, 2)?;
            let (k, key) =
                rotate(&project("k", kv)?, heads, d, &rotation)?.append_rows(keys, &mut outputs)?;
            let (v, value) = project("v", kv)?.append_rows(keys, &mut outputs)?;
            let k = k.reshape((keys, heads, 1, d))?.move_axis(0, 3)?;
            let v = v.reshape((keys, heads, 1, d))?.move_axis(0, 2)?;
            let scores = &q.matmul(&k)? * (d as f32).sqrt().recip();
            let probabilities = scores.mask_causal()?.softmax(3)?;
            let attention = probabilities
                .matmul(&v)?
                .move_axis(2, 0)?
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
            token_ids: token_slot.reserve(device)?,
            embedding_bytes,
            rotary,
            hidden: hidden_slot.reserve(device)?,
            next: hidden_slot.reserve(device)?,
            rotation: rotation_slot.reserve(device)?,
            layers,
            head,
            head_out,
            allowed,
            workspace,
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
        let half = self.cfg.head_dim() / 2;
        seq.position = None;
        for chunk in ids.chunks(self.cap) {
            let n = chunk.len();
            self.rotation.fill([n, 1, half, 2, 2], |i| {
                self.rotary[pos * half + i / 4][i % 4]
            })?;
            self.token_ids.fill([n], |i| chunk[i])?;
            for (i, (b, (k, v))) in self.layers.iter().zip(&mut seq.cache).enumerate() {
                let input: RowBinding<'_> = if i == 0 {
                    (&self.token_ids).into()
                } else {
                    (&self.hidden).into()
                };
                b.block.run(
                    &mut self.workspace,
                    (input, &self.rotation),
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
        self.head
            .run(&mut self.workspace, &self.hidden, [slot.bind(buf)])?;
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
        let outputs = [token.bind(id), best.bind(top)];
        if let Some(mask) = &self.allowed {
            self.head
                .run(&mut self.workspace, (&self.hidden, mask), outputs)?;
        } else {
            self.head.run(&mut self.workspace, &self.hidden, outputs)?;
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

struct Witness {
    cold: [Vec<f32>; 2],
    comparison_ns: [u128; 2],
}

impl Witness {
    fn check(&mut self, n: usize, step: usize, call: usize, row: &[f32]) -> Result<()> {
        if call == 0 {
            self.cold[step].copy_from_slice(row);
        } else {
            let start = Instant::now();
            if !self.cold[step]
                .iter()
                .map(|x| x.to_bits())
                .eq(row.iter().map(|x| x.to_bits()))
            {
                return Err(
                    format!("logits differ at prompt {n}, step {step}, pair {call}").into(),
                );
            }
            self.comparison_ns[step] += start.elapsed().as_nanos();
        }
        Ok(())
    }
}

fn time_pairs(
    model: &mut Model,
    seq: &mut Sequence,
    req: &Request,
    logits: &mut [f32],
    precision: &str,
    device: Device,
    mut witness: Option<&mut Witness>,
) -> Result<()> {
    device.bf16_route(true);
    if req.decode_steps != 1 || req.continuation.len() != 1 {
        return Err("timing requires one forced continuation token per prompt".into());
    }
    let mut pair = |call: usize| -> Result<([f64; 2], [u32; 2])> {
        seq.reset();
        let mut ms = [0.; 2];
        let mut top = [0; 2];
        for (i, ids) in [&req.prompt, &req.continuation].into_iter().enumerate() {
            ms[i] = model.host_logits(seq, ids, logits)?;
            if let Some(w) = &mut witness {
                w.check(req.prompt.len(), i, call, logits)?;
            }
            if call == 0 {
                if !logits.iter().all(|x| x.is_finite()) {
                    return Err("nonfinite timing logits".into());
                }
                topk_into(logits, &mut top[i..=i], &mut [0.])?;
            }
        }
        Ok((ms, top))
    };
    let (first, top1) = pair(0)?;
    let warm = Instant::now();
    let mut warm_pairs = 0;
    while warm.elapsed() < Duration::from_secs(3) {
        pair(warm_pairs + 1)?;
        warm_pairs += 1;
    }
    // TENSIL_PAIR_JUDGE=KEEP,ATTEMPTS: after each timed pair, print its CLOCK_UPTIME_RAW bracket
    // and read keep or drop from stdin, until KEEP pairs are kept or ATTEMPTS have run.
    let (keep, attempts, judged) = match std::env::var("TENSIL_PAIR_JUDGE") {
        Ok(v) => match v.split_once(',').map(|(k, a)| (k.parse(), a.parse())) {
            Some((Ok(k), Ok(a))) if 0 < k && k <= a => (k, a, true),
            _ => return Err(format!("invalid TENSIL_PAIR_JUDGE={v}: expected KEEP,ATTEMPTS").into()),
        },
        Err(_) => (21, 21, false),
    };
    let mut verdict = String::new();
    // The first pair and the warm-up run before this reset; each timed call gets its own receipt.
    let warm_route = route(device, true)?;
    let mut samples: Vec<[f64; 2]> = Vec::with_capacity(keep);
    let mut routes: [Vec<Option<serde_json::Value>>; 2] = Default::default();
    let mut allocs = [0u64; 2];
    let mut attempted = 0;
    while samples.len() < keep && attempted < attempts {
        let check = attempted == 0 || samples.len() + 1 == keep;
        let start = uptime_ns()?;
        seq.reset();
        let mut sample = [0.; 2];
        let mut top = [0; 2];
        for (step, ids) in [&req.prompt, &req.continuation].into_iter().enumerate() {
            let before = allocations();
            sample[step] = model.host_logits(seq, ids, logits)?;
            allocs[step] += allocations() - before;
            if let Some(w) = &mut witness {
                w.check(req.prompt.len(), step, warm_pairs + attempted + 1, logits)?;
            }
            routes[step].push(route(device, true)?);
            if check {
                if !logits.iter().all(|x| x.is_finite()) {
                    return Err("nonfinite timing logits".into());
                }
                topk_into(logits, &mut top[step..=step], &mut [0.])?;
            }
        }
        let end = uptime_ns()?;
        if check && top != top1 {
            return Err("timing top-1 changed from first pair".into());
        }
        attempted += 1;
        if judged {
            println!(
                "{}",
                json!({"pair": attempted - 1, "prompt": req.prompt.len(), "start_ns": start, "end_ns": end, "ms": sample})
            );
            verdict.clear();
            std::io::stdin().read_line(&mut verdict)?;
            match verdict.trim() {
                "keep" => {}
                "drop" => continue,
                other => return Err(format!("expected keep or drop, got {other:?}").into()),
            }
        }
        samples.push(sample);
    }
    let n = req.prompt.len();
    let phase = footprint();
    for (step, operation) in ["prefill", "decode"].into_iter().enumerate() {
        let route = &routes[step][0];
        let same = routes[step].iter().all(|r| r == route);
        let raw: Vec<f64> = samples.iter().map(|ms| ms[step]).collect();
        let mut sorted = raw.clone();
        sorted.sort_by(f64::total_cmp);
        let at = |q: usize| sorted.get((sorted.len() * q / 20).min(sorted.len().saturating_sub(1)));
        println!(
            "{}",
            json!({"case": format!("{operation}-{n}"), "first_ms": first[step],
            "working_precision": precision, "attempted_pairs": attempted, "kept_pairs": raw.len(),
            "raw_ms": raw, "median_ms": at(10), "p90_ms": at(18),
            "chunks": if step == 0 { n.div_ceil(model.cap) } else { 1 },
            "warm_pairs": warm_pairs, "teacher_id": req.continuation[0], "argmax": top1[step],
            "position": n + step, "case_end_footprint_bytes": phase,
            "bf16_route": route, "bf16_route_same_every_pair": same,
            "warm_bf16_route": warm_route, "timed_heap_allocations": allocs[step]})
        );
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn uptime_ns() -> Result<u64> {
    unsafe extern "C" {
        fn clock_gettime_nsec_np(clock: u32) -> u64;
    }
    // CLOCK_UPTIME_RAW, which the kit's stock.py also reads for MLX pairs.
    Ok(unsafe { clock_gettime_nsec_np(8) })
}

#[cfg(not(target_os = "macos"))]
fn uptime_ns() -> Result<u64> {
    Ok(0)
}

fn route(device: Device, reset: bool) -> Result<Option<serde_json::Value>> {
    Ok(device
        .bf16_route(reset)
        .map(|r| serde_json::from_str(&r))
        .transpose()?)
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
            "usage: qwen25-dense [--working-precision fp32|bf16-inputs] scalar|metal|cuda CHECKPOINT REQUEST.json ROW_CAP [LOGITS.jsonl|forward|reverse|--token-only]"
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
    let mut model = Model::load(
        dir,
        cfg,
        device,
        precision,
        cap,
        context,
        token_only,
        constrained,
    )?;
    let mut seq = model.sequence(device)?;
    let load_s = started.elapsed().as_secs_f64();
    let precision = precision.to_string();
    let host_logits_len = if token_only { 0 } else { model.cfg.vocab_size };
    println!(
        "{}",
        json!({"load_s": load_s, "row_cap": cap, "context": context, "timing_order": mode.filter(|_| timed),
        "working_precision": precision,
        "baseline_footprint_bytes": before, "loaded_footprint_bytes": (args.len() == 5).then(footprint).flatten(),
        "embedding_bytes": model.embedding_bytes, "tied_duplicate_bytes": 0,
        "last_row_f32_bytes": model.cfg.hidden_size * size_of::<f32>(), "last_row_copy_bytes": 0,
        "host_logit_copy_bytes": host_logits_len * size_of::<f32>(),
        "joined_setup_qkv_bytes": 0,
        "kv_f32_bytes": 2 * context * model.cfg.kv_width() * model.cfg.num_hidden_layers * size_of::<f32>()})
    );
    let mut logits = vec![0.; host_logits_len];
    if timed {
        let dir = std::env::var_os("TENSIL_PAIR_WITNESS");
        let mut witnesses = dir.as_ref().map(|_| {
            std::array::from_fn::<_, 2, _>(|_| Witness {
                cold: std::array::from_fn(|_| vec![f32::NAN; host_logits_len]),
                comparison_ns: [0; 2],
            })
        });
        for (i, req) in reqs.iter().enumerate() {
            time_pairs(
                &mut model,
                &mut seq,
                req,
                &mut logits,
                &precision,
                device,
                witnesses.as_mut().map(|ws| &mut ws[i]),
            )?;
        }
        if let (Some(dir), Some(ws)) = (dir, witnesses) {
            use std::io::Write;
            for (req, w) in reqs.iter().zip(ws) {
                for (i, op) in ["prefill", "decode"].iter().enumerate() {
                    let cell = format!("{op}-{}", req.prompt.len());
                    let mut file =
                        std::io::BufWriter::new(File::create_new(Path::new(&dir).join(&cell))?);
                    for x in &w.cold[i] {
                        file.write_all(&x.to_le_bytes())?;
                    }
                    file.flush()?;
                    eprintln!("{cell} comparison_ns {}", w.comparison_ns[i]);
                }
            }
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
        if let Some(mask) = &mut model.allowed {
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
            device.bf16_route(true);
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
                    "working_precision": precision, "bf16_route": route(device, false)?,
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
