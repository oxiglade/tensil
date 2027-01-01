use crate::{delta::DeltaState, rms, Weights};
use std::io::{self, Error, ErrorKind};

#[cfg(target_os = "macos")]
pub mod metal;

const DIM: usize = 128;
const KEY_HEADS: usize = 16;
const VALUE_HEADS: usize = 32;
const KEY: usize = KEY_HEADS * DIM;
const VALUE: usize = VALUE_HEADS * DIM;
const QKV: usize = 2 * KEY + VALUE;

#[derive(Clone)]
enum State {
    Cpu(DeltaState),
    #[cfg(target_os = "macos")]
    Metal(qwen4_metal_delta::host::MetalDelta),
}

/// One Qwen4-35B-A3B linear attention layer for one sequence.
#[derive(Clone, Default)]
pub struct Attention {
    history: Vec<[f32; 3]>,
    delta: Option<State>,
}

impl Attention {
    pub fn forward(
        &mut self,
        w: &Weights,
        layer: usize,
        inputs: &[&[f32]],
    ) -> io::Result<Vec<Vec<f32>>> {
        let projections = w.project_batch(layer, "attn_qkv_gate.weight", inputs)?;
        let parameters = w.project_batch(layer, "ssm_beta_alpha.weight", inputs)?;
        let kernel = w.tensor(layer, "ssm_conv1d.weight")?;
        let norm = w.tensor(layer, "ssm_norm.weight")?;
        if projections[0].len() != QKV + VALUE
            || parameters[0].len() != 2 * VALUE_HEADS
            || kernel.len() != 4 * QKV
            || norm.len() != DIM
        {
            return Err(Error::new(
                ErrorKind::InvalidData,
                "invalid linear attention dimensions",
            ));
        }
        let delta = match &mut self.delta {
            Some(delta) => delta,
            slot @ None => {
                let rate = w.tensor(layer, "ssm_a")?;
                let bias = w.tensor(layer, "ssm_dt.bias")?;
                if rate.len() != VALUE_HEADS {
                    return Err(Error::new(ErrorKind::InvalidData, "invalid ssm_a length"));
                }
                let state = match () {
                    #[cfg(target_os = "macos")]
                    _ if w.gpu.is_some() => {
                        State::Metal(qwen4_metal_delta::host::MetalDelta::from_gguf(rate, bias)?)
                    }
                    _ => State::Cpu(
                        DeltaState::from_gguf(KEY_HEADS, DIM, DIM, rate, bias)
                            .map_err(Error::other)?,
                    ),
                };
                self.history.resize(QKV, [0.; 3]);
                slot.insert(state)
            }
        };

        let mut rows = Vec::with_capacity(inputs.len());
        for (mut qkvz, ba) in projections.into_iter().zip(parameters) {
            let (qkv, z) = qkvz.split_at_mut(QKV);
            for ((channel, history), taps) in qkv
                .iter_mut()
                .zip(&mut self.history)
                .zip(kernel.chunks_exact(4))
            {
                let [a, b, c] = *history;
                let y = a * taps[0] + b * taps[1] + c * taps[2] + *channel * taps[3];
                *history = [b, c, *channel];
                *channel = y / (1. + (-y).exp());
            }
            let mut out = match delta {
                State::Cpu(delta) => {
                    let (q, kv) = qkv.split_at(KEY);
                    let (k, v) = kv.split_at(KEY);
                    let (beta, alpha) = ba.split_at(VALUE_HEADS);
                    delta.forward(q, k, v, alpha, beta).map_err(Error::other)?
                }
                #[cfg(target_os = "macos")]
                State::Metal(delta) => delta.forward(qkv, &ba)?,
            };
            for head in out.chunks_exact_mut(DIM) {
                rms(head, &norm);
            }
            for (y, gate) in out.iter_mut().zip(z) {
                *y /= 1. + (-*gate).exp();
            }
            rows.push(out);
        }
        let values: Vec<_> = rows.iter().map(Vec::as_slice).collect();
        w.project_batch(layer, "ssm_out.weight", &values)
    }
}
