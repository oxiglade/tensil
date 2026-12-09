#![cfg(all(feature = "metal", target_os = "macos"))]

use std::io::Write;
use std::time::Duration;
use tensil::{
    Device, Dim, Input, Linear, Outputs, PreparedRows, RowOutput, Tensor, WorkingPrecision,
    Workspace,
};

// TENSIL_DECODE_ONE_CB is read once per process, so this binary holds only this test. Four layers,
// each appending K and V and attending over its cache, then a head, decode three tokens on two
// workspaces: one reads every result before the next run, so each run is its own command buffer,
// and one reads only the logits, so a token takes two: the first layer's, committed at once, and
// the rest. Both must agree bit for bit, so each layer sees the previous layer's output and the
// cache rows earlier tokens appended, and the logits read waits for the open command buffer.
// A reader of layer 0's K cache runs after the other layers, inside the same open command buffer,
// and must see the row layer 0 appended for this token.
// A run that can fail mid-encode, here a BF16 scratch plan at 32 rows, keeps its own command buffer.
// The checks run on a spawned thread, so a wait on a command buffer never committed fails the test
// after 30 s instead of hanging it.
const W: usize = 128;
const LAYERS: usize = 4;
const TOKENS: usize = 3;

struct Layer {
    plan: PreparedRows,
    key: RowOutput<2>,
    value: RowOutput<2>,
    out: RowOutput<2>,
}

struct Reader {
    plan: PreparedRows,
    cache: Input<2>,
    out: RowOutput<2>,
}

fn sample(i: usize, salt: u32) -> f32 {
    let x = (i as u32 ^ salt).wrapping_mul(0x9e3779b1);
    let x = (x ^ (x >> 16)).wrapping_mul(0x85ebca6b);
    ((x >> 20) & 4095) as f32 / 2048. - 1.
}

fn weights(rows: usize, salt: u32) -> Result<Linear, tensil::Error> {
    let bits = (0..rows * W)
        .map(|i| ((sample(i, salt) / 8.).to_bits() >> 16) as u16)
        .collect();
    Linear::dense_bf16([rows, W], bits)
}

fn build(
    ws: &mut Workspace,
    slot: &Input<2>,
) -> Result<(Vec<Layer>, Reader, PreparedRows, RowOutput<2>), tensil::Error> {
    let rows = slot.dims()[0];
    let keys = Dim::dynamic(1..=8)?;
    let mut layers = Vec::new();
    for l in 0..LAYERS as u32 {
        let h = Tensor::input(slot);
        let mut outputs = Outputs::new();
        let q = h.project(&weights(W, 4 * l)?)?;
        let (k, key) = h
            .project(&weights(W, 4 * l + 1)?)?
            .append_rows(keys, &mut outputs)?;
        let (v, value) = h
            .project(&weights(W, 4 * l + 2)?)?
            .append_rows(keys, &mut outputs)?;
        let q = q.reshape((rows, 1, 1, W))?.permute([1, 2, 0, 3])?;
        let k = k.reshape((keys, 1, 1, W))?.permute([1, 2, 3, 0])?;
        let v = v.reshape((keys, 1, 1, W))?.permute([1, 2, 0, 3])?;
        let p = (&q.matmul(&k)? * 0.25).mask_causal()?.softmax(3)?;
        let a = p.matmul(&v)?.permute([2, 0, 1, 3])?.reshape((rows, W))?;
        let out = outputs.request(&(&h + &a.project(&weights(W, 4 * l + 3)?)?)?);
        layers.push(Layer {
            plan: outputs.prepare(ws)?,
            key,
            value,
            out,
        });
    }
    let cache = Input::new((Dim::dynamic(1..=8)?, W))?;
    let mut outputs = Outputs::new();
    let out = outputs.request(&Tensor::input(&cache).project(&weights(16, 98)?)?);
    let reader = Reader {
        plan: outputs.prepare(ws)?,
        cache,
        out,
    };
    let mut outputs = Outputs::new();
    let logits = outputs.request(&Tensor::input(slot).project(&weights(64, 99)?)?);
    Ok((layers, reader, outputs.prepare(ws)?, logits))
}

#[test]
fn one_command_buffer_matches_per_run() {
    std::env::set_var("TENSIL_DECODE_ONE_CB", "1");
    let (done, finished) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let result = decode().and_then(|()| unbatched());
        let _ = done.send(result);
    });
    match finished.recv_timeout(Duration::from_secs(30)) {
        Ok(result) => result.unwrap(),
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => panic!("no result within 30 s"),
        Err(e) => panic!("check thread ended without a result: {e}"),
    }
}

fn command_buffers(device: Device) -> usize {
    let route = device.bf16_route(true).unwrap();
    let at = route.find("\"metal_command_buffers\":").unwrap() + 24;
    let digits = route[at..].find(|c: char| !c.is_ascii_digit()).unwrap();
    route[at..at + digits].parse().unwrap()
}

fn decode() -> Result<(), tensil::Error> {
    let device = Device::Metal;
    let slot = Input::new((Dim::dynamic(1..=8)?, W))?;
    let mut results = Vec::new();
    for read_each in [true, false] {
        let mut ws = device.workspace()?;
        let (layers, reader, head, logits) = build(&mut ws, &slot)?;
        let mut caches = layers
            .iter()
            .map(|l| Ok((l.key.reserve(device)?, l.value.reserve(device)?)))
            .collect::<Result<Vec<_>, tensil::Error>>()?;
        let (mut hidden, mut next) = (slot.reserve(device)?, slot.reserve(device)?);
        let (mut out, mut read) = (logits.reserve(device)?, reader.out.reserve(device)?);
        let mut tokens = Vec::new();
        for t in 0..TOKENS {
            hidden.fill([1, W], |i| sample(i, 100 + t as u32))?;
            out.fill([1, 64], |_| f32::NAN)?;
            device.bf16_route(true);
            for (layer, (k, v)) in layers.iter().zip(&mut caches) {
                layer.plan.run(
                    &mut ws,
                    &hidden,
                    [
                        layer.key.bind(k),
                        layer.value.bind(v),
                        layer.out.bind(&mut next),
                    ],
                )?;
                if read_each {
                    next.read()?;
                }
                std::mem::swap(&mut hidden, &mut next);
            }
            reader.plan.run(
                &mut ws,
                [reader.cache.bind(&caches[0].0)],
                [reader.out.bind(&mut read)],
            )?;
            head.run(&mut ws, &hidden, [logits.bind(&mut out)])?;
            let mut bits: Vec<u32> = out.read()?.iter().map(|v| v.to_bits()).collect();
            assert_eq!(read.read()?.len(), (t + 1) * 16);
            bits.extend(read.read()?.iter().map(|v| v.to_bits()));
            let route = device.bf16_route(true).unwrap();
            let expected = if read_each { LAYERS + 2 } else { 2 };
            assert!(
                route.contains(&format!("\"metal_command_buffers\":{expected},")),
                "read_each {read_each}, token {t}: expected {expected} command buffers in {route}"
            );
            tokens.push(bits);
        }
        let mut cached = Vec::new();
        for (k, v) in &mut caches {
            cached.push(k.read()?.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
            cached.push(v.read()?.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        }
        assert_eq!(cached[0].len(), TOKENS * W);
        results.push((tokens, cached));
    }
    for t in 0..TOKENS {
        assert!(results[0].0[t].iter().all(|&b| !f32::from_bits(b).is_nan()));
        assert_eq!(results[0].0[t], results[1].0[t], "logits of token {t}");
    }
    assert_eq!(results[0].1, results[1].1, "caches");
    Ok(())
}

// On a BF16-input workspace a Qwen-shaped layer keeps its normed inputs, attention output and
// SwiGLU product as BF16 scratch, any of which may fall back mid-encode at 32 rows. Between batched
// runs of a plain plan, a 32-row run must commit the open command buffer and take its own: four
// command buffers instead of two. A one-row decode run cannot fall back and joins the open one.
fn unbatched() -> Result<(), tensil::Error> {
    const H: usize = 1536;
    const KV: usize = 256;
    const M: usize = 8960;
    let device = Device::Metal;
    let mut ws = device.workspace_with(WorkingPrecision::Bf16Inputs)?;
    let small = Input::new((Dim::dynamic(1..=8)?, W))?;
    let mut outputs = Outputs::new();
    let a = outputs.request(&Tensor::input(&small).project(&weights(W, 7)?)?);
    let plain = match outputs.prepare(&mut ws) {
        Err(tensil::Error::Unsupported(why)) => {
            // Written past the test harness's capture so a passing run shows it too.
            std::io::stderr()
                .write_all(format!("BF16 scratch runs skipped: {why}\n").as_bytes())
                .unwrap();
            return Ok(());
        }
        plan => plan?,
    };

    let rows = Dim::dynamic(1..=64)?;
    let keys = Dim::dynamic(1..=64)?;
    let wide = Input::new((rows, H))?;
    let h = Tensor::input(&wide);
    let linear = |out: usize, inputs: usize, salt: u32, scale: f32| {
        let bits = (0..out * inputs)
            .map(|i| ((sample(i, salt) * scale).to_bits() >> 16) as u16)
            .collect();
        Linear::dense_bf16([out, inputs], bits)
    };
    let norm = |x: &Tensor<2>, salt: u32| -> Result<Tensor<2>, tensil::Error> {
        let gain = (0..H).map(|i| sample(i, salt) + 2.).collect();
        &x.rms_norm(1, 1e-6)? * &Tensor::constant_owned([H], gain)?
    };
    let project = |x: &Tensor<2>, out: usize, salt: u32| -> Result<Tensor<2>, tensil::Error> {
        let bias = (0..out).map(|i| sample(i, salt ^ 0x55)).collect();
        &x.project(&linear(out, H, salt, 1. / 32.)?)? + &Tensor::constant_owned([out], bias)?
    };
    let mut outputs = Outputs::new();
    let normed = norm(&h, 20)?;
    let q = project(&normed, H, 21)?
        .reshape((rows, 2, 6, 128))?
        .permute([1, 2, 0, 3])?;
    let (k, key) = project(&normed, KV, 22)?.append_rows(keys, &mut outputs)?;
    let (v, value) = project(&normed, KV, 23)?.append_rows(keys, &mut outputs)?;
    let k = k.reshape((keys, 2, 1, 128))?.permute([1, 2, 3, 0])?;
    let v = v.reshape((keys, 2, 1, 128))?.permute([1, 2, 0, 3])?;
    let p = (&q.matmul(&k)? * 0.0884).mask_causal()?.softmax(3)?;
    let attention = p.matmul(&v)?.permute([2, 0, 1, 3])?.reshape((rows, H))?;
    let x = (&h + &attention.project(&linear(H, H, 24, 1. / 32.)?)?)?;
    let z = norm(&x, 25)?;
    let gate = z.project(&linear(M, H, 26, 1. / 32.)?)?;
    let up = z.project(&linear(M, H, 27, 1. / 32.)?)?;
    let down = (&gate.silu() * &up)?.project(&linear(H, M, 28, 1. / 64.)?)?;
    let b = outputs.request(&(&x + &down)?);
    let marked = outputs.prepare(&mut ws)?;

    let (mut sb, mut ab) = (small.reserve(device)?, a.reserve(device)?);
    let (mut wb, mut bb) = (wide.reserve(device)?, b.reserve(device)?);
    sb.fill([1, W], |i| sample(i, 10))?;
    for (rows, cached, expected) in [(32, 0, 4), (1, 32, 2)] {
        wb.fill([rows, H], |i| sample(i, 11) * 4.)?;
        let caches = || -> Result<_, tensil::Error> {
            let (mut kb, mut vb) = (key.reserve(device)?, value.reserve(device)?);
            if cached > 0 {
                kb.fill([cached, KV], |i| sample(i, 12))?;
                vb.fill([cached, KV], |i| sample(i, 13))?;
            }
            Ok((kb, vb))
        };
        let (mut kb, mut vb) = caches()?;
        bb.fill([rows, H], |_| f32::NAN)?;
        ab.read()?;
        device.bf16_route(true);
        plain.run(&mut ws, [small.bind(&sb)], [a.bind(&mut ab)])?;
        if rows == 32 {
            plain.run(&mut ws, [small.bind(&sb)], [a.bind(&mut ab)])?;
        }
        marked.run(
            &mut ws,
            [wide.bind(&wb)],
            [key.bind(&mut kb), value.bind(&mut vb), b.bind(&mut bb)],
        )?;
        plain.run(&mut ws, [small.bind(&sb)], [a.bind(&mut ab)])?;
        let together: Vec<u32> = bb.read()?.iter().map(|v| v.to_bits()).collect();
        let route = device.bf16_route(false).unwrap();
        let scratch = !route.contains("\"bf16_scratch_reads\":0,");
        assert_eq!(scratch, rows == 32, "rows {rows}: {route}");
        assert_eq!(command_buffers(device), expected, "rows {rows}: {route}");
        let (mut kb, mut vb) = caches()?;
        marked.run(
            &mut ws,
            [wide.bind(&wb)],
            [key.bind(&mut kb), value.bind(&mut vb), b.bind(&mut bb)],
        )?;
        let alone: Vec<u32> = bb.read()?.iter().map(|v| v.to_bits()).collect();
        assert!(
            together.iter().all(|&v| !f32::from_bits(v).is_nan()),
            "rows {rows}"
        );
        assert_eq!(together, alone, "rows {rows}");
    }
    Ok(())
}
