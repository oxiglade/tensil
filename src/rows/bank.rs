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
        let (k, _) = bank.weights[0].widths();
        let route_stride = if self.value.width == k {
            0
        } else if k.checked_mul(ids.0.width) == Some(self.value.width) {
            k
        } else {
            return Err(Error::Invalid("indexed projection input shape differs"));
        };
        let mut inputs = self.value.inputs.clone();
        Ok(Self::flat_value(Value::apply(
            Stage::indexed(
                bank,
                ids.0.width,
                route_stride,
                ids.bind(&mut inputs)?,
                ids.0.index_bound,
            )?,
            [Some(self.value.node.clone()), Some(ids.0.node), None],
            inputs,
        )))
    }
}

impl Stage {
    pub(super) fn indexed(
        bank: &IndexedLinear,
        routes: usize,
        route_stride: usize,
        id_stride: u32,
        bound: Option<usize>,
    ) -> Result<Self> {
        let (k, m) = bank.weights[0].widths();
        let invalid = Error::Invalid("indexed projection exceeds device index range");
        let dim = |n: usize| u32::try_from(n).map_err(|_| invalid);
        let routes = dim(routes)?;
        let outputs = dim(m)?;
        routes.checked_mul(outputs).ok_or(invalid)?;
        Ok(Self::Indexed(
            bank.weights.clone(),
            BankSpec {
                inputs: dim(k)?,
                outputs,
                experts: dim(bank.weights.len())?,
                routes,
                route_stride: dim(route_stride)?,
                ids: u32::MAX,
                id_stride,
                checked: u32::from(!bound.is_some_and(|n| n <= bank.weights.len())),
            },
        ))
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
            let w = weights.get(id).ok_or(CHECKED_INDEX_ERROR)?;
            let start = token * width + route * stride;
            w.project(&x[start..][..k], dst);
        }
        Ok(())
    }
}
