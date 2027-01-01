use std::io;
use tensil::{rope_in_place, scaled_dot_product_attention_into, TensorView};

use crate::{rms, sparse::select_indices, Weights};

#[cfg(target_os = "macos")]
pub(crate) mod device;
#[cfg(target_os = "macos")]
pub(crate) mod prep;

const HEAD: usize = 256;
const INDEX: usize = 128;
const BLOCK: usize = 64;
const PAGE: usize = 256;

struct Block {
    scale: f32,
    codes: [i8; BLOCK],
}

type Packed = [Block; 2 * HEAD / BLOCK];

fn pack(row: &[f32]) -> Packed {
    std::array::from_fn(|i| {
        let x = &row[i * BLOCK..(i + 1) * BLOCK];
        let peak = x.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
        let scale = peak / 127.0;
        let codes = if scale == 0.0 {
            [0; BLOCK]
        } else {
            std::array::from_fn(|j| (x[j] / scale).round() as i8)
        };
        Block { scale, codes }
    })
}

enum Kv {
    Fp32(Vec<(Vec<f32>, Vec<f32>)>),
    Int8(Vec<Vec<(Packed, Packed)>>),
}

impl Kv {
    fn len(&self) -> usize {
        match self {
            Self::Fp32(rows) => rows.len(),
            Self::Int8(pages) => pages
                .last()
                .map_or(0, |p| (pages.len() - 1) * PAGE + p.len()),
        }
    }

    fn push(&mut self, k: Vec<f32>, v: Vec<f32>) {
        match self {
            Self::Fp32(rows) => rows.push((k, v)),
            Self::Int8(pages) => {
                if pages.last().is_none_or(|p| p.len() == PAGE) {
                    pages.push(Vec::with_capacity(PAGE));
                }
                pages.last_mut().unwrap().push((pack(&k), pack(&v)));
            }
        }
    }

    fn gather(&self, selected: &[usize], k: &[f32], v: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let pos = self.len();
        let mut keys = Vec::with_capacity(2 * selected.len() * HEAD);
        let mut values = Vec::with_capacity(2 * selected.len() * HEAD);
        for start in [0, HEAD] {
            for &i in selected {
                let (key, value) = match self {
                    _ if i == pos => (k, v),
                    Self::Fp32(rows) => (rows[i].0.as_slice(), rows[i].1.as_slice()),
                    Self::Int8(pages) => {
                        let (key, value) = &pages[i / PAGE][i % PAGE];
                        for (row, dst) in [(key, &mut keys), (value, &mut values)] {
                            for b in &row[start / BLOCK..(start + HEAD) / BLOCK] {
                                dst.extend(b.codes.iter().map(|&x| x as f32 * b.scale));
                            }
                        }
                        continue;
                    }
                };
                keys.extend_from_slice(&key[start..start + HEAD]);
                values.extend_from_slice(&value[start..start + HEAD]);
            }
        }
        (keys, values)
    }
}

impl Default for Kv {
    fn default() -> Self {
        Self::Fp32(Vec::new())
    }
}

#[derive(Default)]
pub struct Attention {
    kv: Kv,
    pooled: Vec<Vec<f32>>,
    pub(crate) pending: Vec<f32>,
    #[cfg(target_os = "macos")]
    gpu: Option<(device::State, usize)>,
}

// Text uses the same position on all IMRoPE axes, including the indexer.
fn rotation(pos: usize) -> [[f32; 2]; 32] {
    std::array::from_fn(|i| {
        let angle = pos as f32 * 10_000_000_f32.powf(-(i as f32) / 32.0);
        let (sin, cos) = angle.sin_cos();
        [cos, sin]
    })
}

fn normalize(head: &mut [f32], scale: &[f32], rot: &[[f32; 2]; 32]) -> io::Result<()> {
    rms(head, scale);
    rope_in_place(&mut head[..64], rot).map_err(io::Error::other)
}

impl Attention {
    pub fn pending(&self) -> Vec<f32> {
        self.pending.clone()
    }

    pub fn rewind(&mut self, len: usize, pending: Vec<f32>) {
        self.pending = pending;
        #[cfg(target_os = "macos")]
        if let Some((gpu, next)) = &mut self.gpu {
            gpu.rewind(len);
            *next = len;
            return;
        }
        self.pooled.truncate(len / 4);
        match &mut self.kv {
            Kv::Fp32(rows) => rows.truncate(len),
            Kv::Int8(pages) => {
                pages.truncate(len.div_ceil(PAGE));
                if let Some(last) = pages.last_mut() {
                    last.truncate((len - 1) % PAGE + 1);
                }
            }
        }
    }

    pub fn int8() -> Self {
        Self {
            kv: Kv::Int8(Vec::new()),
            ..Self::default()
        }
    }

    #[cfg(target_os = "macos")]
    pub fn device(&mut self, capacity: usize) -> io::Result<&mut (device::State, usize)> {
        if self.gpu.is_none() {
            self.gpu = Some((
                device::State::new(capacity, matches!(self.kv, Kv::Int8(_)))?,
                0,
            ));
        }
        Ok(self.gpu.as_mut().unwrap())
    }

    pub fn forward(
        &mut self,
        w: &Weights,
        layer: usize,
        inputs: &[&[f32]],
    ) -> io::Result<Vec<Vec<f32>>> {
        #[cfg(target_os = "macos")]
        if w.gpu.is_some() {
            self.device(w.capacity)?;
        }
        let start = self.kv.len();
        #[cfg(target_os = "macos")]
        let start = self.gpu.as_ref().map_or(start, |(_, pos)| *pos);
        let sums = w.project_batch(layer, "indexer.k_proj.weight", inputs)?;
        let mut iq = w.project_batch(layer, "indexer.q_proj.weight", inputs)?;
        let mut qg = w.project_batch(layer, "attn_q.weight", inputs)?;
        let mut k = w.project_batch(layer, "attn_k.weight", inputs)?;
        let v = w.project_batch(layer, "attn_v.weight", inputs)?;
        let ik_norm = w.tensor(layer, "indexer.k_norm.weight")?;
        let iq_norm = w.tensor(layer, "indexer.q_norm.weight")?;
        let q_norm = w.tensor(layer, "attn_q_norm.weight")?;
        let k_norm = w.tensor(layer, "attn_k_norm.weight")?;
        let mut pools = Vec::with_capacity(inputs.len());
        for (i, mut sum) in sums.into_iter().enumerate() {
            let pos = start + i;
            let rot = rotation(pos);
            for (s, prev) in sum.iter_mut().zip(&self.pending) {
                *s += prev;
            }
            if pos % 4 == 3 {
                for s in &mut sum {
                    *s *= 0.25;
                }
                normalize(&mut sum, &ik_norm, &rotation(pos - 3))?;
                pools.push(Some(sum));
                self.pending.clear();
            } else {
                self.pending = sum;
                pools.push(None);
            }
            for head in iq[i].chunks_exact_mut(INDEX) {
                normalize(head, &iq_norm, &rot)?;
            }
            for pair in qg[i].chunks_exact_mut(2 * HEAD) {
                normalize(&mut pair[..HEAD], &q_norm, &rot)?;
            }
            for head in k[i].chunks_exact_mut(HEAD) {
                normalize(head, &k_norm, &rot)?;
            }
        }
        #[cfg(target_os = "macos")]
        if let Some((gpu, next)) = &mut self.gpu {
            let output = gpu.batch(
                *next,
                &iq.concat(),
                &pools.into_iter().flatten().flatten().collect::<Vec<_>>(),
                &qg.concat(),
                &k.concat(),
                &v.concat(),
            )?;
            *next += inputs.len();
            return w.project_batch(
                layer,
                "attn_output.weight",
                &output.chunks_exact(4096).collect::<Vec<_>>(),
            );
        }
        let mut rows = Vec::with_capacity(inputs.len());
        for (i, (key, value)) in k.into_iter().zip(v).enumerate() {
            if let Some(pool) = pools[i].take() {
                self.pooled.push(pool);
            }
            rows.push(self.attend(&iq[i], &qg[i], key, value)?);
        }
        let values: Vec<_> = rows.iter().map(Vec::as_slice).collect();
        w.project_batch(layer, "attn_output.weight", &values)
    }

    fn attend(&mut self, iq: &[f32], qg: &[f32], k: Vec<f32>, v: Vec<f32>) -> io::Result<Vec<f32>> {
        let pos = self.kv.len();
        let mut scores = Vec::with_capacity((pos + 1) / 4);
        for pool in &self.pooled {
            let mut score = 0.0;
            for head in iq.chunks_exact(INDEX) {
                let dot: f32 = head.iter().zip(pool).map(|(q, k)| q * k).sum();
                score += dot.max(0.0) / (INDEX as f32).sqrt();
            }
            scores.push(score);
        }
        let selected = select_indices(&scores, pos + 1).map_err(io::Error::other)?;
        let n = selected.len();
        let (keys, values) = self.kv.gather(&selected, &k, &v);
        let q = TensorView::from_strides(qg, [1, 16, 1, HEAD], [0, 512, 0, 1], 0)
            .map_err(io::Error::other)?;
        let shape = [1, 2, n, HEAD];
        let mut out = vec![0.0; 16 * HEAD];
        scaled_dot_product_attention_into(
            &q,
            &TensorView::from_slice(&keys, shape).map_err(io::Error::other)?,
            &TensorView::from_slice(&values, shape).map_err(io::Error::other)?,
            1.0 / 16.0,
            None,
            &mut vec![0.0; n],
            &mut out,
        )
        .map_err(io::Error::other)?;
        for (head, pair) in out.chunks_exact_mut(HEAD).zip(qg.chunks_exact(2 * HEAD)) {
            for (y, gate) in head.iter_mut().zip(&pair[HEAD..]) {
                *y *= 1.0 / (1.0 + (-gate).exp());
            }
        }
        self.kv.push(k, v);
        Ok(out)
    }
}

#[test]
fn sparse_gather_preserves_head_order_across_pages_and_keeps_current_exact() {
    let mut compact = Attention::int8().kv;
    let mut oracle = Attention::default().kv;
    for i in 0..=PAGE {
        let k: Vec<_> = (0..2 * HEAD)
            .map(|j| i as f32 * j as f32 / 65536.0)
            .collect();
        let v: Vec<_> = k.iter().map(|x| -x * 0.01).collect();
        compact.push(k.clone(), v.clone());
        oracle.push(k, v);
    }
    let selected = [PAGE, 0, PAGE - 1, PAGE + 1];
    let current = |kv: &Kv| kv.gather(&selected, &[0.123; 2 * HEAD], &[-0.456; 2 * HEAD]);
    let (keys, values) = current(&compact);
    let (k, v) = current(&oracle);
    for (actual, expected) in [(keys, k), (values, v)] {
        assert_eq!(actual.len(), 8 * HEAD);
        for (i, (a, e)) in actual
            .chunks_exact(BLOCK)
            .zip(expected.chunks_exact(BLOCK))
            .enumerate()
        {
            if i * BLOCK / HEAD % 4 == 3 {
                assert_eq!(a, e);
            } else {
                let bound = e.iter().fold(0.0_f32, |m, x| m.max(x.abs())) / 254.0;
                assert!(a.iter().zip(e).all(|(x, y)| (x - y).abs() <= bound + 1e-6));
            }
        }
    }
}
