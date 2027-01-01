use crate::{rms, Weights};
use std::io;

#[cfg(target_os = "macos")]
pub mod hc;
#[cfg(target_os = "macos")]
pub mod routing;

const WIDTH: usize = 2048;
const STREAMS: usize = 4;
const TOP_K: usize = 8;

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub struct Mixed {
    pub input: Vec<f32>,
    pub gates: Vec<f32>,
}

pub fn mix(w: &Weights, prefix: &str, streams: &[Vec<f32>]) -> io::Result<Vec<Mixed>> {
    let scale = w.read_tensor(&format!("{prefix}_norm.weight"))?;
    let mut norm = streams.to_vec();
    for row in &mut norm {
        for (stream, gamma) in row.chunks_exact_mut(WIDTH).zip(scale.chunks_exact(WIDTH)) {
            rms(stream, gamma);
        }
    }

    let head = prefix == "output_hc";
    let down = if head { "down" } else { "down_inject" };
    let rows: Vec<_> = norm.iter().map(Vec::as_slice).collect();
    let mut low = w.multiply_batch(&format!("{prefix}_{down}.weight"), &rows)?;
    let mut mixed = Vec::with_capacity(low.len());
    for row in &mut low {
        let mut gates = if head {
            Vec::new()
        } else {
            row.split_off(row.len() - STREAMS)
        };
        for x in &mut gates {
            *x = 2.0 * sigmoid(*x / STREAMS as f32);
        }
        for x in row {
            *x /= STREAMS as f32;
            *x *= sigmoid(*x);
        }
        mixed.push(Mixed {
            input: vec![0.0; WIDTH],
            gates,
        });
    }
    let rows: Vec<_> = low.iter().map(Vec::as_slice).collect();
    let logits = w.multiply_batch(&format!("{prefix}_up.weight"), &rows)?;
    for ((dst, row), scores) in mixed.iter_mut().zip(norm).zip(logits) {
        for (i, (x, logit)) in row.into_iter().zip(scores).enumerate() {
            dst.input[i % WIDTH] += x * sigmoid(logit) / STREAMS as f32;
        }
    }
    Ok(mixed)
}

pub fn inject(streams: &mut [f32], gates: &[f32], output: &[f32]) {
    for (stream, gate) in streams.chunks_exact_mut(WIDTH).zip(gates) {
        for (x, y) in stream.iter_mut().zip(output) {
            *x += gate * y;
        }
    }
}

fn swiglu(mut gate: Vec<f32>, up: Vec<f32>) -> Vec<f32> {
    for (g, u) in gate.iter_mut().zip(up) {
        *g = *g * sigmoid(*g) * u;
    }
    gate
}

pub fn moe(w: &Weights, layer: usize, inputs: &[&[f32]]) -> io::Result<Vec<Vec<f32>>> {
    let scores = w.project_batch(layer, "ffn_gate_inp.weight", inputs)?;
    let mut routes = vec![[0; TOP_K]; inputs.len()];
    let mut weights = vec![[0.0; TOP_K]; inputs.len()];
    for ((indices, weights), mut scores) in routes.iter_mut().zip(&mut weights).zip(scores) {
        tensil::softmax(&mut scores);
        tensil::topk_into(&scores, indices, weights).map_err(io::Error::other)?;
        let sum = weights.iter().sum::<f32>();
        for weight in weights {
            *weight /= sum;
        }
    }
    let mut outputs = vec![vec![0.0; WIDTH]; inputs.len()];
    let accumulate = |out: &mut [f32], weight: f32, down: &[f32]| {
        for (y, value) in out.iter_mut().zip(down) {
            *y += weight * value;
        }
    };
    match () {
        #[cfg(target_os = "macos")]
        _ if w.gpu.is_some() => {
            let mut gpu = w.gpu.as_ref().unwrap().lock().unwrap();
            let rows = gpu.project_rows(layer, inputs, &routes)?;
            for ((out, weights), experts) in outputs.iter_mut().zip(weights).zip(rows) {
                for (weight, row) in weights.into_iter().zip(experts) {
                    accumulate(out, weight, row);
                }
            }
        }
        _ => {
            for (((out, x), indices), weights) in
                outputs.iter_mut().zip(inputs).zip(routes).zip(weights)
            {
                for (index, weight) in indices.into_iter().zip(weights) {
                    let index = index as usize;
                    let gate = w.expert(layer, "ffn_gate_exps.weight", index, x)?;
                    let up = w.expert(layer, "ffn_up_exps.weight", index, x)?;
                    let down = w.expert(layer, "ffn_down_exps.weight", index, &swiglu(gate, up))?;
                    accumulate(out, weight, &down);
                }
            }
        }
    }
    let router = w.tensor(layer, "ffn_gate_inp_shexp.weight")?;
    let gate = w.project_batch(layer, "ffn_gate_shexp.weight", inputs)?;
    let up = w.project_batch(layer, "ffn_up_shexp.weight", inputs)?;
    let hidden: Vec<_> = gate
        .into_iter()
        .zip(up)
        .map(|(g, u)| swiglu(g, u))
        .collect();
    let rows: Vec<_> = hidden.iter().map(Vec::as_slice).collect();
    let down = w.project_batch(layer, "ffn_down_shexp.weight", &rows)?;
    for ((out, x), row) in outputs.iter_mut().zip(inputs).zip(down) {
        let weight = sigmoid(tensil::dot(&router, x).map_err(io::Error::other)?);
        accumulate(out, weight, &row);
    }
    Ok(outputs)
}
