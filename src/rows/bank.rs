use super::*;
use crate::IndexedLinear;

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct BankSpec {
    pub inputs: u32,
    pub outputs: u32,
    pub experts: u32,
    pub routes: u32,
    pub route_stride: u32,
    pub ids: u32,
    pub id_stride: u32,
    pub checked: u32,
}

impl<I: Element> RowProgram<f32, I> {
    /// Project each route through the bank entry selected by its ID, preserving route order.
    /// Each row holds one shared input vector or a vector per route, in slot order.
    pub fn indexed_project(
        &self,
        bank: &IndexedLinear,
        ids: impl Into<RowOperand<u32>>,
    ) -> Result<Self> {
        let ids = ids.into();
        let weights = &bank.weights;
        let (k, m) = weights[0].widths();
        let invalid = Error::Invalid("indexed projection exceeds device index range");
        let dim = |n: usize| u32::try_from(n).map_err(|_| invalid);
        let routes = dim(ids.0.width)?;
        let outputs = dim(m)?;
        routes.checked_mul(outputs).ok_or(invalid)?;
        let route_stride = if self.value.width == k {
            0
        } else if k.checked_mul(ids.0.width) == Some(self.value.width) {
            dim(k)?
        } else {
            return Err(Error::Invalid("indexed projection input shape differs"));
        };
        let mut inputs = self.value.inputs.clone();
        let spec = BankSpec {
            inputs: dim(k)?,
            outputs,
            experts: dim(weights.len())?,
            routes,
            route_stride,
            ids: u32::MAX,
            id_stride: ids.bind(&mut inputs)?,
            checked: u32::from(!ids.0.index_bound.is_some_and(|n| n <= weights.len())),
        };
        Ok(Self {
            value: Value::apply(
                Stage::Indexed(weights.clone(), spec),
                [Some(self.value.node.clone()), Some(ids.0.node), None],
                inputs,
            ),
            output: PhantomData,
        })
    }
}

impl BankSpec {
    pub(super) fn scalar(
        self,
        weights: &[Linear],
        x: &[f32],
        ids: &[u32],
        out: &mut [f32],
    ) -> Result<()> {
        let k = self.inputs as usize;
        let routes = self.routes as usize;
        let stride = self.route_stride as usize;
        let width = if stride == 0 { k } else { routes * k };
        for (i, dst) in out.chunks_exact_mut(self.outputs as usize).enumerate() {
            let (token, route) = (i / routes, i % routes);
            let id = ids[token * self.id_stride as usize + route] as usize;
            let w = weights
                .get(id)
                .ok_or(Error::Invalid("row index out of bounds"))?;
            let start = token * width + route * stride;
            w.project(&x[start..][..k], dst);
        }
        Ok(())
    }
}
