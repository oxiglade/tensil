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
    pub start: u32,
    pub step: u32,
}

impl<I: Element> RowProgram<f32, I> {
    /// Return source column indices in stable numeric order. NaNs sort last in either direction.
    pub fn argsort(&self, descending: bool) -> RowProgram<u32, I> {
        self.stage(Stage::Argsort(self.value.width, descending))
    }

    pub fn sort(&self, descending: bool) -> Result<Self> {
        self.take_along(&self.argsort(descending))
    }

    /// Return source columns partitioned around the zero-based ascending rank `kth`.
    /// Only the pivot's rank is guaranteed; the current implementation fully sorts.
    pub fn argpartition(&self, kth: usize) -> Result<RowProgram<u32, I>> {
        if kth >= self.value.width {
            return Err(Error::Invalid("partition rank outside row"));
        }
        Ok(self.argsort(false))
    }

    pub fn partition(&self, kth: usize) -> Result<Self> {
        self.take_along(&self.argpartition(kth)?)
    }

    /// Insertion columns in an ascending sorted row (NaNs last). `right` inserts after ties.
    pub fn searchsorted(
        &self,
        queries: impl Into<RowOperand<f32>>,
        right: bool,
    ) -> Result<RowProgram<u32, I>> {
        self.index(6 + u32::from(right), Some(queries.into()), None, (0, 0))
    }

    /// Sorted distinct values padded with `fill`, and the untruncated count per row.
    /// Either zero sign belongs to the same group; each NaN is distinct.
    pub fn unique(&self, capacity: usize, fill: f32) -> Result<(Self, RowProgram<u32, I>)> {
        if capacity == 0 || capacity > u32::MAX as usize {
            return Err(Error::Invalid("unsupported unique capacity"));
        }
        let sorted = self.sort(false)?;
        let stage = |count| Stage::Unique {
            width: self.value.width,
            capacity: capacity as u32,
            fill,
            count,
        };
        Ok((sorted.stage(stage(false)), sorted.stage(stage(true))))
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
        let ids = indices.into();
        let updates = updates.into();
        if ids.0.width != updates.0.width {
            return Err(Error::Invalid("scatter update and index widths differ"));
        }
        self.index(op as u32, Some(ids), Some(updates), (0, 0))
    }

    /// Consume compact updates at nonzero mask columns in row order. Once a row's
    /// updates run out its remaining columns are unchanged. Extra updates are ignored.
    pub fn masked_scatter(
        &self,
        mask: impl Into<RowOperand<u8>>,
        updates: impl Into<RowOperand<f32>>,
    ) -> Result<Self> {
        let mask = mask.into();
        if mask.0.width != self.value.width {
            return Err(Error::Invalid("masked scatter mask width differs from row"));
        }
        self.index(8, Some(mask), Some(updates.into()), (0, 0))
    }

    /// Apply updates at `start + i * step` within each row. Checks the slice at setup.
    pub fn slice_update(
        &self,
        op: Scatter,
        start: usize,
        step: isize,
        updates: impl Into<RowOperand<f32>>,
    ) -> Result<Self> {
        let updates = updates.into();
        Layout::contiguous([self.value.width])?.slice(0, start, updates.0.width, step)?;
        self.index(
            op as u32 + 8,
            None::<RowOperand<u32>>,
            Some(updates),
            (start as u32, step as u32),
        )
    }
}

impl<T: Element, I: Element> RowProgram<T, I> {
    /// Gather source columns in index order, preserving bits and repeated indices.
    /// An invalid active index fails the run and leaves the output empty.
    pub fn take_along(&self, indices: impl Into<RowOperand<u32>>) -> Result<Self> {
        let indices = indices.into();
        let proven = indices.0.index_bound.is_some_and(|n| n <= self.value.width);
        self.index(if proven { 14 } else { 0 }, Some(indices), None, (0, 0))
    }

    fn index<B: Element, U: Element>(
        &self,
        op: u32,
        b: Option<RowOperand<B>>,
        updates: Option<RowOperand<f32>>,
        (start, step): (u32, u32),
    ) -> Result<RowProgram<U, I>> {
        let mut inputs = self.value.inputs.clone();
        let count = updates
            .as_ref()
            .map(|v| v.0.width)
            .unwrap_or_else(|| b.as_ref().unwrap().0.width);
        let count =
            u32::try_from(count).map_err(|_| Error::Invalid("row index count exceeds u32"))?;
        let width =
            u32::try_from(self.value.width).map_err(|_| Error::Invalid("row width exceeds u32"))?;
        let mut deps = [Some(self.value.node.clone()), None, None];
        let mut spec = IndexSpec {
            op,
            width,
            count,
            b: u32::MAX,
            c: u32::MAX,
            br: 0,
            cr: 0,
            size: size_of::<T>() as u32,
            start,
            step,
        };
        if let Some(b) = b {
            spec.br = b.bind(&mut inputs)?;
            deps[1] = Some(b.0.node);
        }
        if let Some(update) = updates {
            spec.cr = update.bind(&mut inputs)?;
            deps[2] = Some(update.0.node);
        }
        Ok(RowProgram::flat_value(Value::apply(
            Stage::Index(spec),
            deps,
            inputs,
        )))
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
    pub(crate) fn output_width(self) -> usize {
        if matches!(self.op, 0 | 6 | 7 | 14 | 15) {
            self.count as usize
        } else {
            self.width as usize
        }
    }

    pub(super) fn scalar<'a>(
        self,
        src: &[u8],
        out: &mut [u8],
        live_width: u32,
        read: impl Fn(u32) -> &'a [u8],
    ) -> Result<()> {
        let (width, count, size) = (self.width as usize, self.count as usize, self.size as usize);
        if self.op == 15 {
            let width = live_width as usize;
            for ((row, mask), dst) in elements::<f32>(src)
                .chunks_exact(width)
                .zip(read(self.b).chunks_exact(width))
                .zip(elements_mut::<u32>(out))
            {
                let mut best = crate::NO_INDEX;
                for (i, (&x, &allowed)) in row.iter().zip(mask).enumerate() {
                    if allowed == 0 {
                        continue;
                    }
                    if x.is_nan() {
                        best = i as u32;
                        break;
                    }
                    if best == crate::NO_INDEX || x > row[best as usize] {
                        best = i as u32;
                    }
                }
                *dst = best;
            }
        } else if matches!(self.op, 0 | 14) {
            let ids = elements::<u32>(read(self.b));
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
                        return Err(CHECKED_INDEX_ERROR);
                    }
                    let start = id as usize * size;
                    dst.copy_from_slice(&x[start..start + size]);
                }
            }
        } else if matches!(self.op, 6 | 7) {
            let queries = elements::<f32>(read(self.b));
            for (r, (row, result)) in elements::<f32>(src)
                .chunks_exact(width)
                .zip(elements_mut::<u32>(out).chunks_exact_mut(count))
                .enumerate()
            {
                for (&q, dst) in queries[r * self.br as usize..].iter().zip(result) {
                    *dst = row.partition_point(|&x| {
                        let cmp = x
                            .partial_cmp(&q)
                            .unwrap_or_else(|| x.is_nan().cmp(&q.is_nan()));
                        cmp.is_lt() || (self.op == 7 && cmp.is_eq())
                    }) as u32;
                }
            }
        } else {
            out.copy_from_slice(&src[..out.len()]);
            let updates = elements::<f32>(read(self.c));
            for (r, row) in elements_mut::<f32>(out).chunks_exact_mut(width).enumerate() {
                let values = &updates[r * self.cr as usize..][..count];
                if self.op == 8 {
                    let mask = &read(self.b)[r * self.br as usize..];
                    for ((dst, _), &v) in row
                        .iter_mut()
                        .zip(mask)
                        .filter(|(_, b)| **b != 0)
                        .zip(values)
                    {
                        *dst = v;
                    }
                    continue;
                }
                for (i, &v) in values.iter().enumerate() {
                    let id = if self.op >= 9 {
                        self.start.wrapping_add((i as u32).wrapping_mul(self.step))
                    } else {
                        elements::<u32>(read(self.b))[r * self.br as usize + i]
                    } as usize;
                    let x = row.get_mut(id).ok_or(CHECKED_INDEX_ERROR)?;
                    *x = match self.op & 7 {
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

pub(super) fn unique(
    width: usize,
    capacity: u32,
    fill: f32,
    count: bool,
    input: &[u8],
    out: &mut [u8],
) {
    let n = if count { 1 } else { capacity as usize };
    for (row, dst) in elements::<f32>(input)
        .chunks_exact(width)
        .zip(elements_mut::<u32>(out).chunks_exact_mut(n))
    {
        let distinct = row
            .iter()
            .enumerate()
            .filter(|&(i, x)| i == 0 || row[i - 1] != *x);
        if count {
            dst[0] = distinct.count() as u32;
        } else {
            dst.fill(fill.to_bits());
            for (slot, (_, value)) in dst.iter_mut().zip(distinct) {
                *slot = value.to_bits();
            }
        }
    }
}
