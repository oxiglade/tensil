use crate::{tensor::output_prefix, Device, Error, Result, Tensor, TensorView};

impl<const R: usize> Tensor<R> {
    /// Unmasked attention on queries `[..., Q, D]`, keys `[..., K, D]` and values
    /// `[..., K, V]`. Leading axes broadcast as in [`Self::matmul`]. Each query
    /// weights the values by the softmax of its key dot products times `scale`.
    pub fn scaled_dot_product_attention(
        &self,
        keys: &Self,
        values: &Self,
        scale: f32,
    ) -> Result<Self> {
        if R < 2 || !scale.is_finite() {
            return Err(Error::Invalid("incompatible attention operands"));
        }
        let scores = &self.matmul(&keys.swap_axes(R - 2, R - 1)?)? * scale;
        scores.softmax(R - 1)?.matmul(values)
    }
}

/// Stateless FP32 attention on host views `[batch, heads, sequence, features]`.
/// Consecutive query heads share a KV head. `scale` multiplies each Q·K dot.
/// A true mask entry includes the key; broadcast masks to `[B, Hq, Q, K]` first.
/// No visible keys gives a zero row. Scratch holds one FP32 value per key.
pub fn scaled_dot_product_attention_into<'out>(
    q: &TensorView<'_, 4>,
    k: &TensorView<'_, 4>,
    v: &TensorView<'_, 4>,
    scale: f32,
    mask: Option<&TensorView<'_, 4, bool>>,
    scratch: &mut [f32],
    out: &'out mut [f32],
) -> Result<TensorView<'out, 4>> {
    let [batches, heads, queries, dim] = q.shape();
    let [kb, kv_heads, keys, kd] = k.shape();
    let width = v.shape()[3];
    if kb != batches
        || dim != kd
        || dim == 0
        || kv_heads == 0
        || heads == 0
        || !heads.is_multiple_of(kv_heads)
        || v.shape() != [kb, kv_heads, keys, width]
        || !scale.is_finite()
        || mask.is_some_and(|m| m.shape() != [batches, heads, queries, keys])
    {
        return Err(Error::Invalid("incompatible attention operands"));
    }
    let shape = [batches, heads, queries, width];
    let dst = output_prefix(out, &shape)?;
    if !dst.is_empty() {
        let scores = output_prefix(scratch, &[keys])?;
        for (i, row) in dst.chunks_exact_mut(width).enumerate() {
            let (b, h, t) = (i / queries / heads, i / queries % heads, i % queries);
            let kh = h / (heads / kv_heads);
            let visible = |s| mask.is_none_or(|m| m[[b, h, t, s]]);
            let mut any = false;
            for (s, score) in scores.iter_mut().enumerate() {
                *score = if visible(s) {
                    any = true;
                    (0..dim).fold(0., |a, j| a + q[[b, h, t, j]] * k[[b, kh, s, j]]) * scale
                } else {
                    f32::NEG_INFINITY
                };
            }
            row.fill(0.);
            if any {
                crate::softmax(scores);
                for (s, &p) in scores.iter().enumerate().filter(|(s, _)| visible(*s)) {
                    for (j, y) in row.iter_mut().enumerate() {
                        *y += p * v[[b, kh, s, j]];
                    }
                }
            }
        }
    }
    Ok(TensorView::row_major(dst, shape))
}

/// Causal grouped-query attention over the most recent `window` tokens, including the query.
pub struct CausalAttention {
    q_heads: usize,
    kv_heads: usize,
    dim: usize,
    window: usize,
    max_rows: usize,
    position: usize,
    backend: Backend,
}

enum Backend {
    Scalar(Scalar),
    #[cfg(tensil_metal)]
    Metal(crate::metal::Attention),
}

struct Scalar {
    sinks: Box<[f32]>,
    keys: Vec<f32>,
    values: Vec<f32>,
    scores: Vec<f32>,
}

impl CausalAttention {
    /// Q and K arrive after rotary embedding. A sink adds one logit with zero value per query head.
    pub fn prepare(
        device: Device,
        [q_heads, kv_heads]: [usize; 2],
        dim: usize,
        window: usize,
        max_rows: usize,
        sinks: &[f32],
    ) -> Result<Self> {
        if kv_heads == 0
            || q_heads == 0
            || !q_heads.is_multiple_of(kv_heads)
            || dim == 0
            || max_rows == 0
            || window == 0
            || !(sinks.is_empty() || sinks.len() == q_heads)
        {
            return Err(Error::Invalid("invalid attention shape or sinks"));
        }
        let elements = |heads: usize, rows: usize| {
            heads
                .checked_mul(dim)
                .and_then(|w| w.checked_mul(rows))
                .filter(|&n| n <= isize::MAX as usize / size_of::<f32>())
                .ok_or(Error::Invalid("attention storage too large"))
        };
        elements(q_heads, max_rows)?;
        let len = elements(kv_heads, window)?;
        let backend = match device {
            Device::Scalar => Backend::Scalar(Scalar {
                sinks: sinks.into(),
                keys: vec![0.; len],
                values: vec![0.; len],
                scores: vec![0.; window],
            }),
            #[cfg(tensil_metal)]
            Device::Metal => Backend::Metal(crate::metal::Attention::new(
                [q_heads, kv_heads, dim, window, max_rows],
                sinks,
            )?),
            #[cfg(tensil_cuda)]
            Device::Cuda => return Err(Error::Unsupported("attention backend unavailable")),
        };
        Ok(Self {
            q_heads,
            kv_heads,
            dim,
            window,
            max_rows,
            position: 0,
            backend,
        })
    }

    /// Absolute position of the next token, including tokens no longer in the window.
    pub fn position(&self) -> usize {
        self.position
    }

    pub fn reset(&mut self) {
        #[cfg(tensil_metal)]
        if let Backend::Metal(plan) = &mut self.backend {
            plan.reset();
        }
        self.position = 0;
    }

    /// Append token-major Q/K/V rows, writing the attended rows into the prefix of `out`.
    /// Shape and capacity errors leave both the cache and output unchanged.
    pub fn run_into<'a>(
        &mut self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        out: &'a mut [f32],
    ) -> Result<&'a [f32]> {
        let qw = self.q_heads * self.dim;
        let kw = self.kv_heads * self.dim;
        let rows = q.len() / qw;
        if !q.len().is_multiple_of(qw) || k.len() != rows * kw || v.len() != k.len() {
            return Err(Error::Invalid("attention inputs have incompatible shapes"));
        }
        if rows == 0 || rows > self.max_rows {
            return Err(Error::Rows {
                rows,
                min: 1,
                max: self.max_rows,
            });
        }
        let end = self
            .position
            .checked_add(rows)
            .ok_or(Error::Invalid("attention position overflow"))?;
        if out.len() < q.len() {
            return Err(Error::Capacity {
                needed: q.len(),
                available: out.len(),
            });
        }
        #[cfg(not(tensil_metal))]
        let Backend::Scalar(scalar) = &mut self.backend;
        #[cfg(tensil_metal)]
        let scalar = match &mut self.backend {
            Backend::Scalar(scalar) => scalar,
            Backend::Metal(plan) => {
                plan.run(rows, q, k, v, out)?;
                self.position = end;
                return Ok(&out[..q.len()]);
            }
        };
        let scale = (self.dim as f32).sqrt().recip();
        for (r, (qr, dst)) in q.chunks_exact(qw).zip(out.chunks_exact_mut(qw)).enumerate() {
            let pos = self.position + r;
            let slot = (pos % self.window) * kw;
            scalar.keys[slot..slot + kw].copy_from_slice(&k[r * kw..(r + 1) * kw]);
            scalar.values[slot..slot + kw].copy_from_slice(&v[r * kw..(r + 1) * kw]);
            let len = (pos + 1).min(self.window);
            let first = pos + 1 - len;
            for (head, (qh, y)) in qr
                .chunks_exact(self.dim)
                .zip(dst.chunks_exact_mut(self.dim))
                .enumerate()
            {
                let offset = head / (self.q_heads / self.kv_heads) * self.dim;
                let sink = scalar.sinks.get(head).copied().unwrap_or(f32::NEG_INFINITY);
                let scores = &mut scalar.scores[..len];
                let mut max = sink;
                for (i, score) in scores.iter_mut().enumerate() {
                    let at = ((first + i) % self.window) * kw + offset;
                    *score = qh
                        .iter()
                        .zip(&scalar.keys[at..at + self.dim])
                        .map(|(q, k)| q * k)
                        .sum::<f32>()
                        * scale;
                    max = max.max(*score);
                }
                let mut denom = (sink - max).exp();
                y.fill(0.);
                for (i, &score) in scores.iter().enumerate() {
                    let p = (score - max).exp();
                    denom += p;
                    let at = ((first + i) % self.window) * kw + offset;
                    for (dst, v) in y.iter_mut().zip(&scalar.values[at..at + self.dim]) {
                        *dst += p * v;
                    }
                }
                for dst in y {
                    *dst /= denom;
                }
            }
        }
        self.position = end;
        Ok(&out[..q.len()])
    }
}
