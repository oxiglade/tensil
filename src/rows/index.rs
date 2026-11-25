use super::*;

/// Duplicate scatter indices are applied in column order. Replace keeps the last update.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
#[repr(u32)]
pub enum Scatter {
    Replace = 1,
    Add = 2,
    Product = 3,
    Minimum = 4,
    Maximum = 5,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct IndexSpec {
    pub op: u32,
    pub width: u32,
    pub count: u32,
    pub b: u32,
    pub c: u32,
    pub br: u32,
    pub cr: u32,
    pub size: u32,
}

impl<I: Element> RowProgram<f32, I> {
    /// Return source column indices in stable numeric order. NaNs sort last in either direction.
    pub fn argsort(&self, descending: bool) -> RowProgram<u32, I> {
        self.stage(Stage::Argsort(self.value.width, descending))
    }

    pub fn sort(&self, descending: bool) -> Result<Self> {
        self.take_along(&self.argsort(descending))
    }

    /// Return the first `k` source indices in descending order, including when `k` is the row width.
    pub fn topk_indices(&self, k: usize) -> Result<RowProgram<u32, I>> {
        if k == 0 || k > self.value.width {
            return Err(Error::Invalid("invalid top-k width"));
        }
        let ids = self.argsort(true);
        if k == self.value.width {
            Ok(ids)
        } else {
            ids.copy(Layout::contiguous([self.value.width])?.narrow(0, 0, k)?)
        }
    }

    pub fn scatter(
        &self,
        op: Scatter,
        indices: impl Into<RowOperand<u32>>,
        updates: impl Into<RowOperand<f32>>,
    ) -> Result<Self> {
        self.index(op as u32, indices.into(), Some(updates.into()))
    }
}

impl<T: Element, I: Element> RowProgram<T, I> {
    /// Gather source columns in index order, preserving bits and repeated indices.
    /// An invalid active index fails the run and leaves the output empty.
    pub fn take_along(&self, indices: impl Into<RowOperand<u32>>) -> Result<Self> {
        self.index(0, indices.into(), None)
    }

    fn index(
        &self,
        op: u32,
        ids: RowOperand<u32>,
        updates: Option<RowOperand<f32>>,
    ) -> Result<Self> {
        let mut inputs = self.value.inputs.clone();
        let br = ids.bind(&mut inputs)?;
        let count = u32::try_from(ids.0.width)
            .map_err(|_| Error::Invalid("row index count exceeds u32"))?;
        let width =
            u32::try_from(self.value.width).map_err(|_| Error::Invalid("row width exceeds u32"))?;
        let mut deps = [Some(self.value.node.clone()), Some(ids.0.node), None];
        let mut spec = IndexSpec {
            op,
            width,
            count,
            b: u32::MAX,
            c: u32::MAX,
            br,
            cr: 0,
            size: size_of::<T>() as u32,
        };
        if let Some(update) = updates {
            if update.0.width != count as usize {
                return Err(Error::Invalid("scatter update and index widths differ"));
            }
            spec.cr = update.bind(&mut inputs)?;
            deps[2] = Some(update.0.node);
        }
        Ok(Self {
            value: Value::apply(Stage::Index(spec), deps, inputs),
            output: PhantomData,
        })
    }
}

pub(super) fn argsort(width: usize, desc: bool, input: &[u8], out: &mut [u8]) {
    for (row, ids) in elements::<f32>(input)
        .chunks_exact(width)
        .zip(elements_mut::<u32>(out).chunks_exact_mut(width))
    {
        for (col, id) in ids.iter_mut().enumerate() {
            *id = col as u32;
        }
        ids.sort_unstable_by(|&a, &b| {
            let (x, y) = (row[a as usize], row[b as usize]);
            let order = match x.partial_cmp(&y) {
                Some(c) if desc => c.reverse(),
                Some(c) => c,
                None => x.is_nan().cmp(&y.is_nan()),
            };
            order.then_with(|| a.cmp(&b))
        });
    }
}

impl IndexSpec {
    pub(super) fn output_width(self) -> usize {
        if self.op == 0 {
            self.count as usize
        } else {
            self.width as usize
        }
    }

    pub(super) fn scalar<'a>(
        self,
        src: &[u8],
        out: &mut [u8],
        read: impl Fn(u32) -> &'a [u8],
    ) -> Result<()> {
        let (width, count, size) = (self.width as usize, self.count as usize, self.size as usize);
        let ids = elements::<u32>(read(self.b));
        if self.op == 0 {
            for (r, (x, y)) in src
                .chunks_exact(width * size)
                .zip(out.chunks_exact_mut(count * size))
                .enumerate()
            {
                for (&id, dst) in ids[r * self.br as usize..]
                    .iter()
                    .zip(y.chunks_exact_mut(size))
                {
                    if id >= self.width {
                        return Err(Error::Invalid("row index out of bounds"));
                    }
                    let start = id as usize * size;
                    dst.copy_from_slice(&x[start..start + size]);
                }
            }
        } else {
            out.copy_from_slice(&src[..out.len()]);
            let updates = elements::<f32>(read(self.c));
            for (r, row) in elements_mut::<f32>(out).chunks_exact_mut(width).enumerate() {
                for i in 0..count {
                    let id = ids[r * self.br as usize + i] as usize;
                    let x = row
                        .get_mut(id)
                        .ok_or(Error::Invalid("row index out of bounds"))?;
                    let v = updates[r * self.cr as usize + i];
                    *x = match self.op {
                        1 => v,
                        2 => *x + v,
                        3 => *x * v,
                        4 => Binary::Minimum.apply(*x, v),
                        5 => Binary::Maximum.apply(*x, v),
                        _ => unreachable!(),
                    };
                }
            }
        }
        Ok(())
    }
}
