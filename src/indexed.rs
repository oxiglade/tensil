use crate::{tensor::output_prefix, Error, Linear, Result, TensorView};
use std::sync::Arc;

/// Equal-shaped projections selected by a per-token, per-route index.
pub struct IndexedLinear {
    pub(crate) weights: Arc<[Linear]>,
    row: Vec<f32>,
    outputs: usize,
}

impl IndexedLinear {
    /// Retain the original weight formats and reserve one input row for strided views.
    pub fn prepare(weights: Vec<Linear>) -> Result<Self> {
        let first = weights
            .first()
            .ok_or(Error::Invalid("empty projection bank"))?;
        let (inputs, outputs) = first.widths();
        if weights.iter().any(|w| w.widths() != (inputs, outputs)) {
            return Err(Error::Invalid("projection bank shapes differ"));
        }
        Ok(Self {
            weights: weights.into(),
            row: vec![0.; inputs],
            outputs,
        })
    }

    /// Write `weights[ids[t,r]] × x[t,r,:]` in `[token, route, output]` order.
    /// Broadcast the route axis of `x` when a token's routes share the same input.
    /// Repeated indices are valid. All index and capacity checks precede writes.
    pub fn run_into<'out>(
        &mut self,
        x: &TensorView<'_, 3>,
        ids: &TensorView<'_, 2, u32>,
        out: &'out mut [f32],
    ) -> Result<TensorView<'out, 3>> {
        let [tokens, routes] = ids.shape();
        let inputs = self.row.len();
        if x.shape() != [tokens, routes, inputs] {
            return Err(Error::Invalid("indexed projection input shape differs"));
        }
        let shape = [tokens, routes, self.outputs];
        let dst = output_prefix(out, &shape)?;
        let id = |i: usize| ids[[i / routes, i % routes]] as usize;
        if (0..dst.len() / self.outputs).any(|i| id(i) >= self.weights.len()) {
            return Err(Error::Invalid("projection index out of range"));
        }
        for (i, y) in dst.chunks_exact_mut(self.outputs).enumerate() {
            let row = x
                .narrow(0, i / routes, 1)?
                .narrow(1, i % routes, 1)?
                .reshape([inputs])?;
            let input = match row.as_slice() {
                Some(slice) => slice,
                None => {
                    row.copy_into(&mut self.row)?;
                    &self.row
                }
            };
            self.weights[id(i)].project(input, y);
        }
        Ok(TensorView::row_major(dst, shape))
    }
}
