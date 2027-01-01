use crate::{gguf::Ple, rms, Weights};
use std::collections::VecDeque;
use std::io;

#[cfg(target_os = "macos")]
pub mod metal;

fn rows(p: &Ple, previous: [Option<u32>; 2], token: u32) -> [usize; 16] {
    let eos = p.eos_token_id;
    let m = &p.layer_multipliers;
    let bigram = (u64::from(token) * m[0]) ^ (u64::from(previous[0].unwrap_or(eos)) * m[1]);
    let trigram = bigram ^ (u64::from(previous[1].unwrap_or(eos)) * m[2]);
    std::array::from_fn(|i| {
        let hash = if i < 8 { bigram } else { trigram };
        (p.head_offsets[i] + hash % p.head_vocab_sizes[i]) as usize
    })
}

#[derive(Clone, Default)]
pub(crate) struct Embedding {
    previous: [Option<u32>; 2],
    history: VecDeque<Vec<f32>>,
}

impl Embedding {
    pub fn lookup(&mut self, w: &Weights, token: u32) -> io::Result<Vec<f32>> {
        let mut emb = Vec::with_capacity(2048);
        for row in rows(&w.model.ple, self.previous, token) {
            emb.extend(w.rows("per_layer_token_embd.weight", row, 1)?);
        }
        self.previous = if token == w.model.ple.eos_token_id {
            [None; 2]
        } else {
            [Some(token), self.previous[0]]
        };
        Ok(emb)
    }

    pub fn step(&mut self, w: &Weights, token: u32, streams: &mut [f32]) -> io::Result<()> {
        let emb = self.lookup(w, token)?;
        let mut key = w.project(1, "ple_key.weight", &emb)?;
        let value = w.project(1, "ple_value.weight", &emb)?;
        let mut query = streams.to_vec();
        let mut gated = vec![0.; streams.len()];
        let mut normalized = vec![0.; streams.len()];
        let kn = w.tensor(1, "ple_norm_key.weight")?;
        let qn = w.tensor(1, "ple_norm_query.weight")?;
        let cn = w.tensor(1, "ple_norm_conv.weight")?;
        for i in 0..4 {
            let r = i * 2048..(i + 1) * 2048;
            rms(&mut key[r.clone()], &kn[r.clone()]);
            rms(&mut query[r.clone()], &qn[r.clone()]);
            let s = tensil::dot(&key[r.clone()], &query[r.clone()]).unwrap() / 2048_f32.sqrt();
            let z = if s == 0. {
                0.
            } else {
                s.abs().max(1e-6).sqrt().copysign(s)
            };
            let gate = 1. / (1. + (-z).exp());
            for (dst, x) in gated[r.clone()].iter_mut().zip(&value) {
                *dst = gate * x;
            }
            tensil::rms_norm_into(&gated[r.clone()], &cn[r.clone()], 1e-6, &mut normalized[r])
                .map_err(io::Error::other)?;
        }
        let kernel = w.tensor(1, "ple_conv1d.weight")?;
        self.history.push_front(normalized);
        for (c, y) in streams.iter_mut().enumerate() {
            let mut conv = 0.;
            for (i, row) in self.history.iter().step_by(3).enumerate() {
                conv += row[c] * kernel[4 * c + 3 - i];
            }
            *y += gated[c] + conv / (1. + (-conv).exp());
        }
        self.history.truncate(9);
        Ok(())
    }
}
