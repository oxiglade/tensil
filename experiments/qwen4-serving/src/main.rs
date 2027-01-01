mod block;
mod delta;
mod gguf;
mod linear;
mod ple;
mod prefix;
mod qsa;
mod quant;
mod sample;
mod server;
mod sparse;
mod stop;
mod text;
mod tools;

use anyhow::{ensure, Result};
use prefix::Prefix;
use quant::Weights;
use sample::Sampler;
use std::{io::Write, path::Path};
use text::Text;

fn rms(x: &mut [f32], scale: &[f32]) {
    let input = x.to_vec();
    tensil::rms_norm_into(&input, scale, 1e-6, x).unwrap();
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|s| s == "--serve") {
        let [_, config, port, key, name] = args.as_slice() else {
            anyhow::bail!("expected --serve CONFIG PORT KEY_FILE MODEL_NAME");
        };
        return server::serve(config, port.parse()?, key, name);
    }
    if let [mode, first, second, output] = args.as_slice() {
        server::check_source(Some([first.as_ref(), second.as_ref()]))?;
        let w = Weights::open([first.as_ref(), second.as_ref()])?;
        let w = match mode.as_str() {
            "--check-metal" => w.with_metal(1, false)?,
            "--check-graph" => w.with_metal(1, true)?,
            "--check-cpu" => w,
            _ => anyhow::bail!("expected --check-cpu, --check-metal or --check-graph"),
        };
        let logits = Prefix::default().logits(&w, &[1])?;
        ensure!(
            logits.len() == 248320 && logits.iter().all(|v| v.is_finite()),
            "invalid logits"
        );
        let mut file = std::fs::File::create_new(output)?;
        file.write_all(
            &logits
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>(),
        )?;
        return Ok(());
    }
    let [first, second, dir, rest @ ..] = args.as_slice() else {
        anyhow::bail!("usage: qwen4-serving SHARD1 SHARD2 FP32_REFERENCE_DIR | TOKENIZER_DIR PROMPT LIMIT [TEMP TOP_P SEED]");
    };
    server::check_source((!rest.is_empty()).then_some([first.as_ref(), second.as_ref()]))?;
    let w = Weights::open([first.as_ref(), second.as_ref()])?;
    let reference = Path::new(dir);
    if let [prompt, limit, options @ ..] = rest {
        let mut sampler = match options {
            [] => Sampler::new(0., 1., 0),
            [temp, p, seed] => Sampler::new(temp.parse()?, p.parse()?, seed.parse()?),
            _ => anyhow::bail!("expected TEMP TOP_P SEED"),
        }
        .map_err(anyhow::Error::msg)?;
        let text = Text::load(
            &reference.join("tokenizer.json"),
            &reference.join("chat_template.jinja"),
        )
        .map_err(anyhow::Error::from_boxed)?;
        let mut out = std::io::stdout().lock();
        return generate(
            &w,
            &text,
            prompt,
            limit.parse()?,
            &mut sampler,
            |chunk| {
                out.write_all(chunk.as_bytes())?;
                out.flush()
            },
            |_, _| Ok(()),
        );
    }
    ensure!(rest.is_empty(), "missing output limit");
    let mut prefix = Prefix::default();
    for (phase, tokens) in [("prefill", &[1, 42, 314, 2718][..]), ("cached", &[17][..])] {
        let mut layers: [Vec<f32>; 4] = Default::default();
        prefix.forward(&w, tokens, 4, |i, row| {
            layers[i].extend_from_slice(row);
            Ok(())
        })?;
        for (i, data) in layers.iter().enumerate() {
            let file = reference.join(format!("{phase}-{i}.f32"));
            let bytes = std::fs::read(&file)?;
            ensure!(
                bytes.len() == tokens.len() * 4 * 2048 * 4 && bytes.len() == data.len() * 4,
                "wrong shape for {}",
                file.display()
            );
            let mut peak = 0_f32;
            for (actual, expected) in data.iter().zip(bytes.as_chunks::<4>().0) {
                let error = (actual - f32::from_le_bytes(*expected)).abs();
                ensure!(error.is_finite(), "nonfinite {phase} layer {i}");
                peak = peak.max(error);
            }
            println!("{phase} layer {i}: max absolute error {peak:e}");
            ensure!(
                peak <= 1e-4,
                "{phase} layer {i} differs from FP32 reference"
            );
        }
    }
    Ok(())
}

fn generate(
    w: &Weights,
    text: &Text,
    prompt: &str,
    limit: usize,
    sampler: &mut Sampler,
    mut emit: impl FnMut(&str) -> std::io::Result<()>,
    mut check: impl FnMut(u32, &[f32]) -> Result<()>,
) -> Result<()> {
    let mut prefix = Prefix::default();
    let mut ids = text.prompt(prompt).map_err(anyhow::Error::from_boxed)?;
    let mut stream = text.stream();
    for _ in 0..limit {
        let logits = prefix.logits(w, &ids)?;
        let id = sampler.sample(&logits).map_err(anyhow::Error::msg)?;
        check(id, &logits)?;
        let Some(chunk) = stream.push(id).map_err(anyhow::Error::from_boxed)? else {
            break;
        };
        emit(&chunk)?;
        ids.clear();
        ids.push(id);
    }
    emit(&stream.finish().map_err(anyhow::Error::from_boxed)?)?;
    Ok(())
}

#[test]
#[ignore = "requires complete shards, tokenizer and llama.cpp logits"]
fn greedy_chat() -> Result<()> {
    check_chat(false)
}

#[cfg(all(test, target_os = "macos"))]
#[test]
#[ignore = "requires Metal, complete shards, tokenizer and llama.cpp logits"]
fn metal_chat() -> Result<()> {
    check_chat(true)
}

#[cfg(test)]
fn check_chat(metal: bool) -> Result<()> {
    let first = std::env::var("QWEN4_FIRST")?;
    let second = std::env::var("QWEN4_SECOND")?;
    let w = Weights::open([first.as_ref(), second.as_ref()])?;
    let w = if metal { w.with_metal(64, true)? } else { w };
    let dir = std::path::PathBuf::from(std::env::var("QWEN4_TEXT")?);
    let text = Text::load(
        &dir.join("tokenizer.json"),
        &dir.join("chat_template.jinja"),
    )
    .map_err(anyhow::Error::from_boxed)?;
    assert_eq!(
        text.prompt("2+2?").unwrap(),
        [
            248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846,
            198, 17, 10, 17, 30, 248046, 198, 248045, 74455, 198, 248068, 248069
        ]
    );
    let mut stream = text.stream();
    assert_eq!(stream.push(127).unwrap().as_deref(), Some(""));
    assert_eq!(stream.push(102).unwrap().as_deref(), Some("é"));
    assert_eq!(stream.push(248044).unwrap(), None);

    let mut baseline = Vec::new();
    let mut other = Prefix::default();
    let mut separate = Prefix::default();
    let mut control = Vec::new();
    for token in [42, 314, 17] {
        control.push(separate.logits(&w, &[token])?);
    }
    let saved = separate.snapshot(3);
    separate.prefill(&w, &[19, 13], || Ok(()))?;
    separate.restore(saved);
    let edited = separate.logits(&w, &[91])?;
    assert!(edited == Prefix::default().logits(&w, &[42, 314, 17, 91])?);
    if metal {
        let mut packed = Prefix::int8();
        packed.prefill(&w, &[42, 314, 17], || Ok(()))?;
        let saved = packed.snapshot(3);
        packed.prefill(&w, &[19, 13], || Ok(()))?;
        packed.restore(saved);
        assert!(packed.logits(&w, &[91])? == Prefix::int8().logits(&w, &[42, 314, 17, 91])?);
    }
    for replay in [false, true] {
        let mut output = String::new();
        let mut steps = Vec::new();
        generate(
            &w,
            &text,
            "2+2?",
            8,
            &mut Sampler::new(0., 1., 0).unwrap(),
            |chunk| {
                output.push_str(chunk);
                Ok(())
            },
            |id, logits| {
                if replay {
                    let i = steps.len();
                    let token = [42, 314, 17][i];
                    assert!(other.logits(&w, &[token])? == control[i]);
                }
                steps.push((id, logits.to_vec()));
                Ok(())
            },
        )?;
        assert_eq!(output, "4.");
        assert_eq!(steps.len(), 3);
        assert_eq!(steps[2].0, 248046);
        if replay {
            assert!(steps == baseline);
            continue;
        }
        for (i, (id, logits)) in steps.iter().enumerate() {
            let bytes = std::fs::read(format!("oracle/.work/full/logits-{i}.f32"))?;
            assert_eq!(bytes.len(), logits.len() * 4);
            let expected: Vec<_> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            let best = expected
                .iter()
                .enumerate()
                .rev()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            let mut peak = 0_f32;
            for (a, b) in logits.iter().zip(expected) {
                assert!(a.is_finite() && b.is_finite());
                peak = peak.max((a - b).abs());
            }
            eprintln!("step={i} id={id} expected={best} peak={peak:e}");
            assert_eq!(*id as usize, best);
            assert!(peak <= 0.002);
        }
        baseline = steps;
    }
    Ok(())
}
