use tensil::{dot, Error};

/// One layer's recurrent cache for a single sequence, indexed by [value head, key, value].
#[derive(Clone)]
pub struct DeltaState {
    key_heads: usize,
    key_dim: usize,
    value_dim: usize,
    rate: Vec<f32>,
    dt_bias: Vec<f32>,
    state: Vec<f32>,
}

impl DeltaState {
    /// GGUF stores -exp(A_log) and tiles value heads across key heads.
    pub fn from_gguf(
        key_heads: usize,
        key_dim: usize,
        value_dim: usize,
        rate: Vec<f32>,
        dt_bias: Vec<f32>,
    ) -> Result<Self, Error> {
        if key_heads == 0
            || rate.is_empty()
            || !rate.len().is_multiple_of(key_heads)
            || rate.len() != dt_bias.len()
        {
            return Err(Error::Invalid("invalid delta head counts"));
        }
        let len = rate
            .len()
            .checked_mul(key_dim)
            .and_then(|n| n.checked_mul(value_dim))
            .filter(|&n| n > 0 && n <= isize::MAX as usize / size_of::<f32>())
            .ok_or(Error::Invalid("invalid delta state dimensions"))?;
        Ok(Self {
            key_heads,
            key_dim,
            value_dim,
            rate,
            dt_bias,
            state: vec![0.; len],
        })
    }

    /// Token-major Q/K/V after causal convolution and activation, and raw A/B projections.
    /// Returns token-major value heads before gated RMSNorm and output projection.
    pub fn forward(
        &mut self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        a: &[f32],
        b: &[f32],
    ) -> Result<Vec<f32>, Error> {
        let heads = self.rate.len();
        let group = heads / self.key_heads;
        let dk = self.key_dim;
        let dv = self.value_dim;
        if !a.len().is_multiple_of(heads)
            || b.len() != a.len()
            || q.len() != k.len()
            || (a.len() / group).checked_mul(dk) != Some(q.len())
            || a.len().checked_mul(dv) != Some(v.len())
        {
            return Err(Error::Invalid("invalid delta projection lengths"));
        }

        let mut out = vec![0.; v.len()];
        let mut delta = vec![0.; dv];
        for (i, (q, k)) in q.chunks_exact(dk).zip(k.chunks_exact(dk)).enumerate() {
            let q_scale = (dot(q, q)? + 1e-6).sqrt().recip() / (dk as f32).sqrt();
            let k_scale = (dot(k, k)? + 1e-6).sqrt().recip();
            for j in 0..group {
                let t = i / self.key_heads * heads + j * self.key_heads + i % self.key_heads;
                let h = t % heads;
                let x = a[t] + self.dt_bias[h];
                let softplus = x.max(0.) + (-x.abs()).exp().ln_1p();
                let decay = (self.rate[h] * softplus).exp();
                let beta = (1. + (-b[t]).exp()).recip();
                let state = &mut self.state[h * dk * dv..(h + 1) * dk * dv];
                delta.fill(0.);
                for (row, &key) in state.chunks_exact_mut(dv).zip(k) {
                    for j in 0..dv {
                        row[j] *= decay;
                        delta[j] += (key * k_scale) * row[j];
                    }
                }
                for j in 0..dv {
                    delta[j] = (v[t * dv + j] - delta[j]) * beta;
                }
                for (r, row) in state.chunks_exact_mut(dv).enumerate() {
                    for j in 0..dv {
                        row[j] += (k[r] * k_scale) * delta[j];
                        out[t * dv + j] += (q[r] * q_scale) * row[j];
                    }
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grouped_prefill_and_cached_decode() {
        let q = [2., 1., -1., 3., 0.001, 0., 1., -1.];
        let k = [1., 2., 2., -1., 1., 1., -1., 2.];
        let v = [
            1., 2., -2., 3., 2., -1., 1., 1., 0., 2., 2., -3., -1., 1., 3., 2.,
        ];
        let a = [0., 1., 1., -2., -1., 0., 2., -1.];
        let b = [1., -1., 0., 2., -2., 1., 1., 0.];
        // FP64 fixture: read each past write as dot(query, key) times its decayed correction.
        let expected = [
            0.4135491,
            0.8270982,
            -0.304_272_4,
            0.45640864,
            -0.36975888,
            0.510_482_1,
            -0.6768695,
            -0.08569194,
            0.361_338_5,
            -0.00668438,
            0.675_474_7,
            -0.62905557,
            0.5353767,
            -0.49972807,
            -0.763_345_2,
            -0.747_660_7,
        ];
        let cache = [
            0.444_042_8,
            -0.28866054,
            -0.626_710_9,
            0.710_795_9,
            0.30826888,
            -1.508_372_2,
            1.834_959_6,
            -0.01305054,
        ];
        for ends in [&[4][..], &[1, 3, 4]] {
            let mut layer = DeltaState::from_gguf(
                1,
                2,
                2,
                vec![-(-0.5f32).exp(), -0.25f32.exp()],
                vec![0.5, -0.25],
            )
            .unwrap();
            let mut out = Vec::new();
            let mut start = 0;
            for &end in ends {
                let rows = 2 * start..2 * end;
                out.extend(
                    layer
                        .forward(
                            &q[rows.clone()],
                            &k[rows.clone()],
                            &v[4 * start..4 * end],
                            &a[rows.clone()],
                            &b[rows],
                        )
                        .unwrap(),
                );
                start = end;
            }
            assert_eq!(out.len(), expected.len());
            assert_eq!(layer.state.len(), cache.len());
            for (x, y) in out
                .iter()
                .chain(&layer.state)
                .zip(expected.into_iter().chain(cache))
            {
                assert!((x - y).abs() < 1e-6, "{x} != {y}");
            }
        }
    }
}
