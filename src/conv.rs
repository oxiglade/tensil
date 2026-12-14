use crate::tensor::output_prefix;
use crate::{Error, Result, TensorView};

/// Spatial parameters for [`conv2d_into`]. Pairs are in height, width order.
#[derive(Clone, Copy, Debug)]
pub struct Conv2d {
    pub stride: [usize; 2],
    /// Zero padding as `[[top, bottom], [left, right]]`.
    pub padding: [[usize; 2]; 2],
    pub dilation: [usize; 2],
    pub groups: usize,
}

impl Default for Conv2d {
    fn default() -> Self {
        Self {
            stride: [1, 1],
            padding: [[0; 2]; 2],
            dilation: [1, 1],
            groups: 1,
        }
    }
}

/// Parameters for [`Tensor::conv1d`](crate::Tensor::conv1d).
#[derive(Clone, Copy, Debug)]
pub struct Conv1d {
    pub stride: usize,
    /// Zero padding as `[before, after]`.
    pub padding: [usize; 2],
    pub dilation: usize,
    pub groups: usize,
}

impl Default for Conv1d {
    fn default() -> Self {
        Self {
            stride: 1,
            padding: [0; 2],
            dilation: 1,
            groups: 1,
        }
    }
}

/// Sampling rule for [`Tensor::interpolate`](crate::Tensor::interpolate).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interpolation {
    /// Blend the two nearest inputs on each axis. Output centres map to input
    /// coordinates as `(o + 0.5) * input / output - 0.5`, clamped to the edges.
    /// Shrinking does not antialias.
    Bilinear,
}

/// Window for [`Tensor::avg_pool2d`](crate::Tensor::avg_pool2d). Pairs are in height, width order.
#[derive(Clone, Copy, Debug)]
pub struct Pool2d {
    pub kernel: [usize; 2],
    pub stride: [usize; 2],
}

impl Conv2d {
    pub(crate) fn spatial_output(
        self,
        [channels, h, w]: [usize; 3],
        [o, c, kh, kw]: [usize; 4],
    ) -> Result<[usize; 2]> {
        if self.groups == 0
            || c == 0
            || o == 0
            || c.checked_mul(self.groups) != Some(channels)
            || !o.is_multiple_of(self.groups)
        {
            return Err(Error::Invalid("invalid conv2d channel groups"));
        }
        Ok([
            output_len(h, kh, self.stride[0], self.padding[0], self.dilation[0])?,
            output_len(w, kw, self.stride[1], self.padding[1], self.dilation[1])?,
        ])
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct ConvSpec {
    pub input: [u32; 3],
    pub filter: [u32; 4],
    pub output: [u32; 2],
    pub groups: u32,
    pub stride: [u64; 2],
    pub padding: [u64; 2],
    pub dilation: [u64; 2],
}

/// Compute FP32 cross-correlation of strided `[N, C, H, W]` input and
/// `[O, C/groups, Kh, Kw]` weights, without flipping the filter. Groups must
/// divide both channel counts and each group uses consecutive channels.
///
/// The row-major output has shape `[N, O, Oh, Ow]`. On each spatial axis the
/// output length is `(input + before + after - (1 + (kernel - 1) * dilation)) / stride + 1`,
/// rounding down. The kernel and all channel counts, strides, dilations, and
/// group counts must be positive. The effective kernel must fit the padded input.
/// Out-of-bounds taps are skipped. Accumulation starts at +0 in input channel,
/// filter row, filter column order.
///
/// Only the active prefix of `out` is written, and errors leave it unchanged.
/// To add bias, broadcast a `[1, O, 1, 1]` tensor to the output shape and call
/// `add_into` on the returned [`TensorView`] with a separate output buffer.
pub fn conv2d_into<'out>(
    input: &TensorView<'_, 4>,
    weights: &TensorView<'_, 4>,
    params: Conv2d,
    out: &'out mut [f32],
) -> Result<TensorView<'out, 4>> {
    let [batches, channels, height, width] = input.shape();
    let output = params.spatial_output([channels, height, width], weights.shape())?;
    let shape = [batches, weights.shape()[0], output[0], output[1]];
    let active = output_prefix(out, &shape)?;
    correlate(input, weights, params, output, active);
    Ok(TensorView::row_major(active, shape))
}

/// Fill `out`, which holds exactly the `[N, O, oh, ow]` output. Only the leading padding is read:
/// trailing zeros show only in `[oh, ow]`, because taps past an edge are skipped.
pub(crate) fn correlate(
    input: &TensorView<'_, 4>,
    weights: &TensorView<'_, 4>,
    params: Conv2d,
    [oh, ow]: [usize; 2],
    out: &mut [f32],
) {
    let [_, _, height, width] = input.shape();
    let [outputs, group_channels, kh, kw] = weights.shape();
    let [sh, sw] = params.stride;
    let [[ph, _], [pw, _]] = params.padding;
    let [dh, dw] = params.dilation;
    let group_outputs = outputs / params.groups;
    let input_y = ph..ph + height;
    let input_x = pw..pw + width;
    for (i, dst) in out.iter_mut().enumerate() {
        let plane = i / ow / oh;
        let (n, o) = (plane / outputs, plane % outputs);
        let (y, x) = (i / ow % oh * sh, i % ow * sw);
        let first_channel = o / group_outputs * group_channels;
        let mut sum = 0.;
        for c in 0..group_channels {
            for ky in 0..kh {
                let iy = y + ky * dh;
                if !input_y.contains(&iy) {
                    continue;
                }
                for kx in 0..kw {
                    let ix = x + kx * dw;
                    if input_x.contains(&ix) {
                        sum += input[[n, first_channel + c, iy - ph, ix - pw]]
                            * weights[[o, c, ky, kx]];
                    }
                }
            }
        }
        *dst = sum;
    }
}

fn output_len(
    input: usize,
    kernel: usize,
    stride: usize,
    [before, after]: [usize; 2],
    dilation: usize,
) -> Result<usize> {
    if kernel == 0 || stride == 0 || dilation == 0 {
        return Err(Error::Invalid(
            "conv2d kernel, stride and dilation must be positive",
        ));
    }
    before
        .checked_add(after)
        .and_then(|p| input.checked_add(p))
        .zip(
            (kernel - 1)
                .checked_mul(dilation)
                .and_then(|k| k.checked_add(1)),
        )
        .and_then(|(padded, effective)| padded.checked_sub(effective))
        .map(|remaining| remaining / stride + 1)
        .ok_or(Error::Invalid(
            "invalid or overflowing conv2d spatial dimensions",
        ))
}
