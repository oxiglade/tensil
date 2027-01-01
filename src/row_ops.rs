use crate::{Error, Result, TensorView};

/// Normalization of each contiguous group of columns. Centered uses population variance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
#[repr(u32)]
pub enum Norm {
    Rms = 0,
    Centered = 1,
    L2 = 2,
}

impl Norm {
    pub(crate) fn apply(self, x: &[f32], eps: f32, out: &mut [f32]) {
        let (mean, scale) = if self == Self::Centered {
            center_scale(x, eps)
        } else {
            let sum = x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
            let denom = if self == Self::Rms {
                (sum / x.len() as f64 + f64::from(eps)).sqrt()
            } else if sum.is_nan() {
                sum
            } else {
                sum.sqrt().max(f64::from(eps))
            };
            (0., denom.recip())
        };
        for (&v, y) in x.iter().zip(out) {
            *y = ((f64::from(v) - mean) * scale) as f32;
        }
    }
}

/// Normalize one FP32 row by its root mean square, then apply per-feature weights.
pub fn rms_norm_into(input: &[f32], weights: &[f32], eps: f32, out: &mut [f32]) -> Result<()> {
    let scale = rms_scale(input, weights, eps, out.len())?;
    for ((v, &x), w) in out.iter_mut().zip(input).zip(weights) {
        *v = (f64::from(x) * scale) as f32 * w;
    }
    Ok(())
}

/// Matches [`rms_norm_into`] bit for bit without allocating. On error, `row` is unchanged.
pub fn rms_norm_in_place(row: &mut [f32], weights: &[f32], eps: f32) -> Result<()> {
    let scale = rms_scale(row, weights, eps, row.len())?;
    for (x, w) in row.iter_mut().zip(weights) {
        *x = (f64::from(*x) * scale) as f32 * w;
    }
    Ok(())
}

fn rms_scale(input: &[f32], weights: &[f32], eps: f32, available: usize) -> Result<f64> {
    if input.is_empty() || weights.len() != input.len() || !eps.is_finite() || eps <= 0. {
        return Err(Error::Invalid("invalid RMS normalization shape or epsilon"));
    }
    if available < input.len() {
        return Err(Error::Capacity {
            needed: input.len(),
            available,
        });
    }
    let sum: f64 = input.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    Ok((sum / input.len() as f64 + f64::from(eps)).sqrt().recip())
}

/// Center one FP32 row, normalize by its population variance plus `eps`, then scale and bias it.
pub fn layer_norm_into(
    input: &[f32],
    weights: &[f32],
    bias: &[f32],
    eps: f32,
    out: &mut [f32],
) -> Result<()> {
    if input.is_empty()
        || weights.len() != input.len()
        || bias.len() != input.len()
        || !eps.is_finite()
        || eps <= 0.
    {
        return Err(Error::Invalid(
            "invalid layer normalization shape or epsilon",
        ));
    }
    let dst = crate::tensor::output_prefix(out, &[input.len()])?;
    let (mean, scale) = center_scale(input, eps);
    for (((y, &x), w), b) in dst.iter_mut().zip(input).zip(weights).zip(bias) {
        *y = ((f64::from(x) - mean) * scale) as f32 * w + b;
    }
    Ok(())
}

fn center_scale(input: &[f32], eps: f32) -> (f64, f64) {
    let (mean, var) = crate::reduce::moments(input.iter().copied());
    (mean, (var + f64::from(eps)).sqrt().recip())
}

/// Normalize consecutive channel groups per batch in `[N, C, ...]`, using
/// population variance across each group's channels and all spatial positions.
pub fn group_norm_into<'out, const R: usize>(
    input: &TensorView<'_, R>,
    groups: usize,
    weights: &[f32],
    bias: &[f32],
    eps: f32,
    out: &'out mut [f32],
) -> Result<TensorView<'out, R>> {
    let shape = input.shape();
    let &[batches, channels, ..] = shape.as_slice() else {
        return Err(Error::Invalid("group norm needs batch and channel axes"));
    };
    if groups == 0
        || channels == 0
        || !channels.is_multiple_of(groups)
        || weights.len() != channels
        || bias.len() != channels
        || !eps.is_finite()
        || eps <= 0.
    {
        return Err(Error::Invalid(
            "invalid group normalization shape or epsilon",
        ));
    }
    let dst = crate::tensor::output_prefix(out, &shape)?;
    input.copy_into(dst)?;
    if !dst.is_empty() {
        let group_len = dst.len() / batches / groups;
        let per_group = channels / groups;
        let spatial = group_len / per_group;
        for (i, group) in dst.chunks_exact_mut(group_len).enumerate() {
            let (mean, scale) = center_scale(group, eps);
            let first = i % groups * per_group;
            for (c, plane) in group.chunks_exact_mut(spatial).enumerate() {
                for x in plane {
                    *x = ((f64::from(*x) - mean) * scale) as f32 * weights[first + c]
                        + bias[first + c];
                }
            }
        }
    }
    Ok(TensorView::row_major(dst, shape))
}

/// Normalize the logits of one row in place. An all-masked row produces NaNs.
pub fn softmax(row: &mut [f32]) {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.;
    for x in &mut *row {
        *x = (*x - max).exp();
        sum += *x;
    }
    for x in row {
        *x /= sum;
    }
}

/// Write the largest logits in descending order; ties favor the lower input index.
pub fn topk_into(input: &[f32], indices: &mut [u32], values: &mut [f32]) -> Result<()> {
    let k = indices.len();
    if k == 0
        || k > input.len()
        || values.len() != k
        || input.len() > u32::MAX as usize
        || input.iter().any(|x| x.is_nan())
    {
        return Err(Error::Invalid("invalid top-k input or output"));
    }
    for (i, &v) in input.iter().enumerate() {
        let used = i.min(k);
        let pos = values[..used].partition_point(|&other| other >= v);
        if pos < k {
            let end = used.min(k - 1);
            indices.copy_within(pos..end, pos + 1);
            values.copy_within(pos..end, pos + 1);
            indices[pos] = i as u32;
            values[pos] = v;
        }
    }
    Ok(())
}

/// Rotate the two halves of each head at a single position. Each pair holds (cos, sin),
/// including any amplitude multiplier from the model's rotary embedding.
pub fn rope_in_place(heads: &mut [f32], cos_sin: &[[f32; 2]]) -> Result<()> {
    let dim = cos_sin
        .len()
        .checked_mul(2)
        .filter(|&d| d != 0 && heads.len().is_multiple_of(d))
        .ok_or(Error::Invalid("invalid rotary head dimensions"))?;
    for h in heads.chunks_exact_mut(dim) {
        let (lo, hi) = h.split_at_mut(cos_sin.len());
        for ((a, b), &[c, s]) in lo.iter_mut().zip(hi).zip(cos_sin) {
            (*a, *b) = (*a * c - *b * s, *a * s + *b * c);
        }
    }
    Ok(())
}
