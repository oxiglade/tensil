use super::{Error, Result};
use std::ops::Index;

/// A rank-`R` view with shape, strides and an offset. For [`TensorView`], `S`
/// is a borrowed slice `&[T]`. For [`Layout`], `S` is the allocation's element
/// count (`usize`), so the view need not borrow storage.
#[derive(Clone, Copy, Debug)]
pub struct StridedView<const R: usize, S> {
    pub(crate) data: S,
    shape: [usize; R],
    pub(crate) strides: [isize; R],
    pub(crate) offset: usize,
}

/// A borrowed, strided view in CPU memory. Rank zero represents one scalar.
/// See [`StridedView`] for shape operations such as [`StridedView::broadcast_to`].
pub type TensorView<'a, const R: usize = 2, T = f32> = StridedView<R, &'a [T]>;

/// An immutable view of a logical allocation, independent of its address and device.
/// See [`StridedView`] for shape operations such as [`StridedView::slice`].
pub type Layout<const R: usize> = StridedView<R, usize>;

/// FP32 prefix operations. Minimum and maximum propagate NaNs. On a tie,
/// minimum retains the running value and maximum takes the new one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Scan {
    Sum,
    Product,
    Minimum,
    Maximum,
    LogAddExp,
}

#[cfg(any(tensil_metal, tensil_cuda))]
impl Scan {
    pub(crate) fn opcode(self) -> u32 {
        match self {
            Self::Sum => 0,
            Self::Product => 1,
            Self::Minimum => 2,
            Self::Maximum => 3,
            Self::LogAddExp => 4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Comparison {
    Equal,
    NotEqual,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
}

impl Comparison {
    pub(crate) fn apply(self, a: f32, b: f32) -> bool {
        match self {
            Self::Equal => a == b,
            Self::NotEqual => a != b,
            Self::Less => a < b,
            Self::LessEqual => a <= b,
            Self::Greater => a > b,
            Self::GreaterEqual => a >= b,
        }
    }
}

fn elements(shape: &[usize]) -> Result<usize> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape
        .iter()
        .copied()
        .try_fold(1, usize::checked_mul)
        .ok_or(Error::Invalid("tensor shape too large"))
}

pub(super) fn output_prefix<'a, T>(out: &'a mut [T], shape: &[usize]) -> Result<&'a mut [T]> {
    let needed = elements(shape)?;
    let available = out.len();
    out.get_mut(..needed)
        .ok_or(Error::Capacity { needed, available })
}

fn advance<const R: usize>(index: &mut [usize; R], shape: [usize; R]) {
    for (i, len) in index.iter_mut().zip(shape).rev() {
        *i += 1;
        if *i < len {
            break;
        }
        *i = 0;
    }
}

impl<const R: usize, S: Copy> StridedView<R, S> {
    pub(super) fn row_major(data: S, shape: [usize; R]) -> Self {
        let mut strides = [0; R];
        if !shape.contains(&0) {
            let mut stride = 1;
            for axis in (0..R).rev() {
                strides[axis] = stride as isize;
                stride *= shape[axis];
            }
        }
        Self {
            data,
            shape,
            strides,
            offset: 0,
        }
    }
}

impl<const R: usize> Layout<R> {
    /// Describe a row-major allocation without allocating storage.
    pub fn contiguous(shape: [usize; R]) -> Result<Self> {
        let count = elements(&shape)?;
        if count > isize::MAX as usize {
            return Err(Error::Invalid("tensor too large for signed strides"));
        }
        Ok(Self::row_major(count, shape))
    }

    /// Validate the entire reachable range. Strides and offset count elements.
    /// Overlap and zero strides are valid for a read-only view.
    pub fn strided(
        storage_len: usize,
        shape: [usize; R],
        strides: [isize; R],
        offset: usize,
    ) -> Result<Self> {
        if elements(&shape)? == 0 {
            if offset > storage_len {
                return Err(Error::Invalid("empty view offset outside storage"));
            }
        } else {
            let (mut low, mut high) = (offset, offset);
            for (n, step) in shape.into_iter().zip(strides) {
                let span = (n - 1)
                    .checked_mul(step.unsigned_abs())
                    .ok_or(Error::Invalid("view stride span overflow"))?;
                if step < 0 {
                    low = low
                        .checked_sub(span)
                        .ok_or(Error::Invalid("view starts before storage"))?;
                } else {
                    high = high
                        .checked_add(span)
                        .ok_or(Error::Invalid("view stride span overflow"))?;
                }
            }
            if high >= storage_len {
                return Err(Error::Invalid("view ends outside storage"));
            }
        }
        Ok(Self {
            data: storage_len,
            shape,
            strides,
            offset,
        })
    }

    /// Borrow this layout on host storage with the declared element count.
    pub fn bind<T>(self, data: &[T]) -> Result<TensorView<'_, R, T>> {
        if data.len() != self.data {
            return Err(Error::Invalid("tensor storage length differs from layout"));
        }
        Ok(TensorView {
            data,
            shape: self.shape,
            strides: self.strides,
            offset: self.offset,
        })
    }
}

impl<'a, const R: usize, T: Copy> TensorView<'a, R, T> {
    /// Borrow exactly one value per element of `shape`, in row-major order.
    pub fn from_slice(data: &'a [T], shape: [usize; R]) -> Result<Self> {
        Layout::contiguous(shape)?.bind(data)
    }

    /// Borrow a read-only view with signed strides and an offset in elements.
    pub fn from_strides(
        data: &'a [T],
        shape: [usize; R],
        strides: [isize; R],
        offset: usize,
    ) -> Result<Self> {
        Layout::strided(data.len(), shape, strides, offset)?.bind(data)
    }

    /// Borrow the logical values when they occupy a contiguous row-major slice.
    pub fn as_slice(&self) -> Option<&'a [T]> {
        if self.shape.contains(&0) {
            return Some(&self.data[..0]);
        }
        let mut len = 1;
        for (dim, stride) in self.shape.into_iter().zip(self.strides).rev() {
            if dim > 1 && stride != len as isize {
                return None;
            }
            len *= dim;
        }
        Some(&self.data[self.offset..][..len])
    }
}

fn at(offset: usize, stride: isize, index: usize) -> usize {
    // Layout construction checked both ends of the span, including negative steps.
    offset.wrapping_add(index.wrapping_mul(stride as usize))
}

impl<const R: usize, S: Copy> StridedView<R, S> {
    /// Length of each axis in the view.
    pub fn shape(&self) -> [usize; R] {
        self.shape
    }

    /// Number of logical elements, counting repeated elements in a broadcast.
    pub fn numel(&self) -> usize {
        if self.shape.contains(&0) {
            0
        } else {
            self.shape.iter().product()
        }
    }

    /// Preserve logical row-major order without copying. A new axis cannot span
    /// a break in the input strides (for example, flattening a transposed matrix).
    pub fn reshape<const N: usize>(self, shape: [usize; N]) -> Result<StridedView<N, S>> {
        let len = elements(&shape)?;
        if len != self.numel() {
            return Err(Error::Invalid("reshape changes element count"));
        }
        let mut strides = [0; N];
        if len > 1 {
            let mut axes = self
                .shape
                .into_iter()
                .zip(self.strides)
                .rev()
                .filter(|&(n, _)| n > 1)
                .peekable();
            let mut dest = N;
            while let Some((mut chunk, stride)) = axes.next() {
                while let Some(&(n, outer)) = axes.peek() {
                    if stride as i128 * chunk as i128 != outer as i128 {
                        break;
                    }
                    chunk *= n;
                    axes.next();
                }
                let mut used = 1;
                while used < chunk {
                    dest -= 1;
                    strides[dest] = stride.wrapping_mul(used as isize);
                    used *= shape[dest];
                }
                if used != chunk {
                    return Err(Error::Invalid("reshape crosses a stride break"));
                }
            }
        }
        Ok(StridedView {
            data: self.data,
            shape,
            strides,
            offset: self.offset,
        })
    }

    /// `axes[i]` selects the input axis for output axis `i`. Each must occur once.
    pub fn permute(self, axes: [usize; R]) -> Result<Self> {
        let mut seen = [false; R];
        let mut view = self;
        for (i, axis) in axes.into_iter().enumerate() {
            if axis >= R || seen[axis] {
                return Err(Error::Invalid("invalid axis permutation"));
            }
            seen[axis] = true;
            view.shape[i] = self.shape[axis];
            view.strides[i] = self.strides[axis];
        }
        Ok(view)
    }

    /// Borrow `len` consecutive positions starting at `start` along `axis`.
    pub fn narrow(self, axis: usize, start: usize, len: usize) -> Result<Self> {
        self.slice(axis, start, len, 1)
    }

    /// Take `len` positions starting at `start` with a nonzero signed step.
    pub fn slice(mut self, axis: usize, start: usize, len: usize, step: isize) -> Result<Self> {
        if axis >= R || step == 0 || start > self.shape[axis] {
            return Err(Error::Invalid("invalid slice axis, start or step"));
        }
        if len != 0 {
            let span = (len - 1).checked_mul(step.unsigned_abs());
            let end = span.and_then(|span| {
                if step < 0 {
                    start.checked_sub(span)
                } else {
                    start.checked_add(span)
                }
            });
            if start >= self.shape[axis] || end.is_none_or(|end| end >= self.shape[axis]) {
                return Err(Error::Invalid("slice outside tensor shape"));
            }
        }
        self.shape[axis] = len;
        if !self.shape.contains(&0) {
            self.offset = at(self.offset, self.strides[axis], start);
            if len > 1 {
                self.strides[axis] = self.strides[axis]
                    .checked_mul(step)
                    .ok_or(Error::Invalid("slice stride overflow"))?;
            }
        }
        Ok(self)
    }

    /// Keep the other axes in order and append the diagonal of `(a,b)` as the
    /// last axis. A positive offset starts farther along `b`.
    pub fn diagonal<const N: usize>(
        self,
        a: usize,
        b: usize,
        offset: isize,
    ) -> Result<StridedView<N, S>> {
        if a >= R || b >= R || a == b || N != R - 1 {
            return Err(Error::Invalid("invalid diagonal axes or rank"));
        }
        let (row, col) = if offset < 0 {
            (offset.unsigned_abs(), 0)
        } else {
            (0, offset as usize)
        };
        let len = self.shape[a]
            .saturating_sub(row)
            .min(self.shape[b].saturating_sub(col));
        let axes = (0..R).filter(|&axis| axis != a && axis != b);
        let mut shape = [len; N];
        let mut strides = [0; N];
        for (i, axis) in axes.enumerate() {
            shape[i] = self.shape[axis];
            strides[i] = self.strides[axis];
        }
        let mut origin = self.offset;
        if !shape.contains(&0) {
            origin = at(at(origin, self.strides[a], row), self.strides[b], col);
            if len > 1 {
                strides[N - 1] = self.strides[a]
                    .checked_add(self.strides[b])
                    .ok_or(Error::Invalid("diagonal stride overflow"))?;
            }
        }
        Ok(StridedView {
            data: self.data,
            shape,
            strides,
            offset: origin,
        })
    }

    /// Align trailing axes and repeat singleton or missing leading axes without copying.
    pub fn broadcast_to<const N: usize>(self, shape: [usize; N]) -> Result<StridedView<N, S>> {
        let leading = N
            .checked_sub(R)
            .ok_or(Error::Invalid("broadcast cannot remove axes"))?;
        elements(&shape)?;
        let mut strides = [0; N];
        for axis in 0..R {
            if self.shape[axis] == shape[leading + axis] {
                strides[leading + axis] = self.strides[axis];
            } else if self.shape[axis] != 1 {
                return Err(Error::Invalid("incompatible broadcast shape"));
            }
        }
        Ok(StridedView {
            data: self.data,
            shape,
            strides,
            offset: self.offset,
        })
    }
}

impl<const R: usize, T: Copy> TensorView<'_, R, T> {
    /// Materialize a strided view in row-major order in caller storage.
    pub fn copy_into<'out>(&self, out: &'out mut [T]) -> Result<TensorView<'out, R, T>> {
        self.map_into(out, |x| x)
    }

    pub(crate) fn map_into<'out, U>(
        &self,
        out: &'out mut [U],
        op: impl Fn(T) -> U,
    ) -> Result<TensorView<'out, R, U>> {
        let active = output_prefix(out, &self.shape)?;
        let mut index = [0; R];
        for y in active.iter_mut() {
            *y = op(self[index]);
            advance(&mut index, self.shape);
        }
        Ok(TensorView::row_major(active, self.shape))
    }

    /// Join views along one axis. Other axis lengths must match.
    pub fn concat_into<'out>(
        inputs: &[Self],
        axis: usize,
        out: &'out mut [T],
    ) -> Result<TensorView<'out, R, T>> {
        let Some(first) = inputs.first().filter(|_| axis < R) else {
            return Err(Error::Invalid("concat needs inputs and a valid axis"));
        };
        let mut shape = first.shape;
        shape[axis] = 0;
        for x in inputs {
            if x.shape[..axis] != shape[..axis] || x.shape[axis + 1..] != shape[axis + 1..] {
                return Err(Error::Invalid("concat shapes differ off the joined axis"));
            }
            shape[axis] = shape[axis]
                .checked_add(x.shape[axis])
                .ok_or(Error::Invalid("concat axis too large"))?;
        }
        let dst = output_prefix(out, &shape)?;
        if !dst.is_empty() {
            let inner: usize = shape[axis + 1..].iter().product();
            let mut offset = 0;
            for x in inputs {
                let width = x.shape[axis] * inner;
                if width == 0 {
                    continue;
                }
                let mut index = [0; R];
                for row in dst.chunks_exact_mut(shape[axis] * inner) {
                    for y in &mut row[offset..offset + width] {
                        *y = x[index];
                        advance(&mut index, x.shape);
                    }
                }
                offset += width;
            }
        }
        Ok(TensorView::row_major(dst, shape))
    }

    /// Select positions on one axis, preserving index order and duplicates.
    /// Validate every index before copying into the row-major output prefix.
    pub fn take_into<'out>(
        &self,
        axis: usize,
        indices: &[u32],
        out: &'out mut [T],
    ) -> Result<TensorView<'out, R, T>> {
        if axis >= R || indices.iter().any(|&i| i as usize >= self.shape[axis]) {
            return Err(Error::Invalid("take index or axis out of bounds"));
        }
        let mut shape = self.shape;
        shape[axis] = indices.len();
        let active = output_prefix(out, &shape)?;
        let mut dst = [0; R];
        for y in active.iter_mut() {
            let mut src = dst;
            src[axis] = indices[dst[axis]] as usize;
            *y = self[src];
            advance(&mut dst, shape);
        }
        Ok(TensorView::row_major(active, shape))
    }
}

impl<'a, const R: usize> TensorView<'a, R> {
    /// Borrow a row-major FP32 slice, including an untyped empty slice.
    pub fn view(data: &'a [f32], shape: [usize; R]) -> Result<Self> {
        Self::from_slice(data, shape)
    }

    /// Apply a scalar function to every element in logical row-major order.
    pub fn unary_into<'out>(
        &self,
        op: crate::Unary,
        out: &'out mut [f32],
    ) -> Result<TensorView<'out, R>> {
        self.map_into(out, |x| op.apply(x))
    }

    /// Write the elementwise sum in row-major order. Use [`Self::broadcast_to`]
    /// to match shapes first. Only the active prefix of `out` is written.
    pub fn add_into<'out>(
        &self,
        rhs: &TensorView<'_, R>,
        out: &'out mut [f32],
    ) -> Result<TensorView<'out, R>> {
        self.zip_into(rhs, out, |x, y| x + y)
    }

    /// Like [`Self::add_into`], but subtract `rhs` from `self`.
    pub fn sub_into<'out>(
        &self,
        rhs: &TensorView<'_, R>,
        out: &'out mut [f32],
    ) -> Result<TensorView<'out, R>> {
        self.zip_into(rhs, out, |x, y| x - y)
    }

    /// First differences along `axis`. An empty or singleton axis gives an empty result.
    pub fn diff_axis_into<'out>(
        &self,
        axis: usize,
        out: &'out mut [f32],
    ) -> Result<TensorView<'out, R>> {
        let width = *self
            .shape
            .get(axis)
            .ok_or(Error::Invalid("invalid difference axis"))?;
        let n = width.saturating_sub(1);
        self.narrow(axis, width.min(1), n)?
            .sub_into(&self.narrow(axis, 0, n)?, out)
    }

    /// Like [`Self::add_into`], but multiply each pair of elements.
    pub fn mul_into<'out>(
        &self,
        rhs: &TensorView<'_, R>,
        out: &'out mut [f32],
    ) -> Result<TensorView<'out, R>> {
        self.zip_into(rhs, out, |x, y| x * y)
    }

    /// Write `silu(self) * up` without clipping or bias. Both views must have the same shape.
    pub fn swiglu_into<'out>(
        &self,
        up: &TensorView<'_, R>,
        out: &'out mut [f32],
    ) -> Result<TensorView<'out, R>> {
        self.zip_into(up, out, |gate, up| crate::unary::silu(gate) * up)
    }

    /// Compare equal-shaped FP32 views. Only `NotEqual` is true for a NaN operand.
    pub fn compare_into<'out>(
        &self,
        rhs: &TensorView<'_, R>,
        comparison: Comparison,
        out: &'out mut [bool],
    ) -> Result<TensorView<'out, R, bool>> {
        self.zip_into(rhs, out, |x, y| comparison.apply(x, y))
    }

    fn zip_into<'out, U: Copy>(
        &self,
        rhs: &TensorView<'_, R>,
        out: &'out mut [U],
        op: impl Fn(f32, f32) -> U,
    ) -> Result<TensorView<'out, R, U>> {
        if self.shape != rhs.shape {
            return Err(Error::Invalid("elementwise shapes differ"));
        }
        let active = output_prefix(out, &self.shape)?;
        if let (Some(left), Some(right)) = (self.as_slice(), rhs.as_slice()) {
            for ((y, &x), &z) in active.iter_mut().zip(left).zip(right) {
                *y = op(x, z);
            }
            return Ok(TensorView::row_major(active, self.shape));
        }
        let mut index = [0; R];
        for y in active.iter_mut() {
            *y = op(self[index], rhs[index]);
            advance(&mut index, self.shape);
        }
        Ok(TensorView::row_major(active, self.shape))
    }

    /// Sum in increasing axis order starting at +0. The reduced axis has length
    /// one, and an empty sum is +0. Only the active prefix of `out` is written.
    pub fn sum_axis_into<'out>(
        &self,
        axis: usize,
        out: &'out mut [f32],
    ) -> Result<TensorView<'out, R>> {
        self.reduce_axis_into(axis, crate::Reduce::Sum, out)
    }

    /// Fold in increasing logical axis order, keeping that axis with length one.
    /// Empty sums are zero, products one, log-sums −∞ and means NaN. Extrema
    /// need at least one element on the reduced axis.
    pub fn reduce_axis_into<'out>(
        &self,
        axis: usize,
        op: crate::Reduce,
        out: &'out mut [f32],
    ) -> Result<TensorView<'out, R>> {
        let mut shape = self.shape;
        *shape
            .get_mut(axis)
            .ok_or(Error::Invalid("invalid reduction axis"))? = 1;
        if self.shape[axis] == 0 && matches!(op, crate::Reduce::Minimum | crate::Reduce::Maximum) {
            return Err(Error::Invalid("empty extremum axis"));
        }
        let active = output_prefix(out, &shape)?;
        let mut index = [0; R];
        for y in active.iter_mut() {
            *y = op.fold((0..self.shape[axis]).map(|i| {
                let mut src = index;
                src[axis] = i;
                self[src]
            }));
            advance(&mut index, shape);
        }
        Ok(TensorView::row_major(active, shape))
    }

    /// Scan independent lines in axis order (or from the last element when `reverse`).
    /// Exclusive scans start at the operation's identity; inclusive scans copy the
    /// first element. The result keeps the input shape.
    pub fn scan_axis_into<'out>(
        &self,
        axis: usize,
        op: Scan,
        reverse: bool,
        inclusive: bool,
        out: &'out mut [f32],
    ) -> Result<TensorView<'out, R>> {
        let mut lines = self.shape;
        let width = *lines.get(axis).ok_or(Error::Invalid("invalid scan axis"))?;
        let dst = output_prefix(out, &lines)?;
        if !dst.is_empty() {
            lines[axis] = 1;
            let stride = lines[axis + 1..].iter().product::<usize>();
            let mut index = [0; R];
            for line in 0..dst.len() / width {
                let start = line / stride * width * stride + line % stride;
                let mut acc = match op {
                    Scan::Sum => 0.,
                    Scan::Product => 1.,
                    Scan::Minimum => f32::INFINITY,
                    Scan::Maximum | Scan::LogAddExp => f32::NEG_INFINITY,
                };
                for step in 0..width {
                    let col = if reverse { width - 1 - step } else { step };
                    index[axis] = col;
                    let x = self[index];
                    let prev = acc;
                    acc = if step == 0 && inclusive {
                        x
                    } else {
                        match op {
                            Scan::Sum => acc + x,
                            Scan::Product => acc * x,
                            Scan::Minimum => crate::Binary::Minimum.apply(x, acc),
                            Scan::Maximum => crate::Binary::Maximum.apply(acc, x),
                            Scan::LogAddExp => crate::Binary::LogAddExp.apply(acc, x),
                        }
                    };
                    dst[start + col * stride] = if inclusive { acc } else { prev };
                }
                index[axis] = 0;
                advance(&mut index, lines);
            }
        }
        Ok(TensorView::row_major(dst, self.shape))
    }

    /// Write a row-major product into the active prefix of `out`. Validation errors
    /// leave it unchanged. [`Error::Capacity`] counts FP32 elements.
    ///
    /// Both operands must have the same rank of at least two. The final axes
    /// `[M, K]` and `[K, N]` produce `[M, N]`. Each leading axis stays in place:
    /// equal lengths keep their length, and a length of one repeats to match the
    /// other operand's length, including zero. Other pairs are incompatible.
    /// An empty `K` produces +0. For different ranks, first use [`Self::reshape`]
    /// or [`Self::broadcast_to`] to align the operands.
    ///
    /// ```
    /// use tensil::TensorView;
    /// let a = TensorView::view_rows(&[[2., 3., 1.], [0., -1., 4.]]);
    /// let b = TensorView::view_rows(&[[1., 2., 0.], [3., 0., -1.]]);
    /// let mut storage = [0.; 4];
    /// let y = a.matmul_into(&b.transpose(), &mut storage)?;
    /// assert_eq!(y[[1, 0]], -2.);
    /// assert_eq!(storage, [8., 5., -2., -4.]);
    /// # Ok::<(), tensil::Error>(())
    /// ```
    pub fn matmul_into<'out>(
        &self,
        rhs: &TensorView<'_, R>,
        out: &'out mut [f32],
    ) -> Result<TensorView<'out, R>> {
        let batch_rank = R
            .checked_sub(2)
            .ok_or(Error::Invalid("matmul requires rank at least two"))?;
        let (rows, inner, cols) = (self.shape[batch_rank], self.shape[R - 1], rhs.shape[R - 1]);
        if inner != rhs.shape[batch_rank] {
            return Err(Error::Invalid("matmul inner dimensions differ"));
        }
        let mut shape = self.shape;
        let mut lhs_strides = self.strides;
        let mut rhs_strides = rhs.strides;
        for (axis, dim) in shape[..batch_rank].iter_mut().enumerate() {
            let other = rhs.shape[axis];
            if *dim == other {
                continue;
            }
            if *dim == 1 {
                *dim = other;
                lhs_strides[axis] = 0;
            } else if other == 1 {
                rhs_strides[axis] = 0;
            } else {
                return Err(Error::Invalid("matmul batch dimensions are incompatible"));
            }
        }
        shape[R - 1] = cols;
        let active = output_prefix(out, &shape)?;
        if inner == 0 {
            active.fill(0.);
        } else if !active.is_empty() {
            for (mut batch, matrix) in active.chunks_exact_mut(rows * cols).enumerate() {
                let (mut lhs_offset, mut rhs_offset) = (self.offset, rhs.offset);
                for axis in (0..batch_rank).rev() {
                    let i = batch % shape[axis];
                    batch /= shape[axis];
                    lhs_offset = at(lhs_offset, lhs_strides[axis], i);
                    rhs_offset = at(rhs_offset, rhs_strides[axis], i);
                }
                let lhs = TensorView {
                    data: self.data,
                    offset: lhs_offset,
                    shape: [rows, inner],
                    strides: [lhs_strides[batch_rank], lhs_strides[R - 1]],
                };
                let rhs = TensorView {
                    data: rhs.data,
                    offset: rhs_offset,
                    shape: [inner, cols],
                    strides: [rhs_strides[batch_rank], rhs_strides[R - 1]],
                };
                lhs.matmul_matrix_into(&rhs, matrix);
            }
        }
        Ok(TensorView::row_major(active, shape))
    }
}

impl<const R: usize> TensorView<'_, R, bool> {
    /// Copy from `yes` where the mask is true, otherwise from `no`. Shapes must match.
    pub fn select_into<'out, T: Copy>(
        &self,
        yes: &TensorView<'_, R, T>,
        no: &TensorView<'_, R, T>,
        out: &'out mut [T],
    ) -> Result<TensorView<'out, R, T>> {
        if self.shape != yes.shape || self.shape != no.shape {
            return Err(Error::Invalid("select shapes differ"));
        }
        let active = output_prefix(out, &self.shape)?;
        let mut index = [0; R];
        for y in active.iter_mut() {
            *y = if self[index] { yes[index] } else { no[index] };
            advance(&mut index, self.shape);
        }
        Ok(TensorView::row_major(active, self.shape))
    }
}

impl<S> StridedView<2, S> {
    /// Swap the axes without copying the underlying slice.
    pub fn transpose(mut self) -> Self {
        self.shape.swap(0, 1);
        self.strides.swap(0, 1);
        self
    }
}

impl<T: Copy> TensorView<'_, 4, T> {
    /// Resize the two spatial axes of `[N,C,H,W]` by nearest neighbor. The
    /// source index is `floor(output_index * input_length / output_length)`.
    pub fn resize_nearest2d_into<'out>(
        &self,
        [oh, ow]: [usize; 2],
        out: &'out mut [T],
    ) -> Result<TensorView<'out, 4, T>> {
        let [n, c, h, w] = self.shape;
        let shape = [n, c, oh, ow];
        let dst = output_prefix(out, &shape)?;
        if !dst.is_empty() && (h == 0 || w == 0) {
            return Err(Error::Invalid("cannot sample empty image"));
        }
        for (i, y) in dst.iter_mut().enumerate() {
            let iy = ((i / ow % oh) as u128 * h as u128 / oh as u128) as usize;
            let ix = ((i % ow) as u128 * w as u128 / ow as u128) as usize;
            *y = self[[i / ow / oh / c, i / ow / oh % c, iy, ix]];
        }
        Ok(TensorView::row_major(dst, shape))
    }
}

impl<'a> TensorView<'a> {
    pub fn view_rows<const W: usize>(rows: &'a [[f32; W]]) -> Self {
        Self::row_major(rows.as_flattened(), [rows.len(), W])
    }

    fn matmul_matrix_into(&self, rhs: &TensorView<'_>, active: &mut [f32]) {
        let inner = self.shape[1];
        let cols = rhs.shape[1];
        if self.strides == [inner as isize, 1] && rhs.strides == [1, inner as isize] {
            let weights = &rhs.data[rhs.offset..][..cols * inner];
            for (x, y) in self.data[self.offset..]
                .chunks_exact(inner)
                .zip(active.chunks_exact_mut(cols))
            {
                project_dense(weights, x, y, |w| w);
            }
        } else {
            for (i, v) in active.iter_mut().enumerate() {
                let mut sum = 0.;
                for k in 0..inner {
                    sum += self[[i / cols, k]] * rhs[[k, i % cols]];
                }
                *v = sum;
            }
        }
    }
}

impl<const R: usize, T> Index<[usize; R]> for TensorView<'_, R, T> {
    type Output = T;
    fn index(&self, index: [usize; R]) -> &Self::Output {
        let mut offset = self.offset;
        for (axis, i) in index.into_iter().enumerate() {
            assert!(i < self.shape[axis], "tensor index out of bounds");
            offset = at(offset, self.strides[axis], i);
        }
        &self.data[offset]
    }
}

/// Eager FP32 dot product of two equal-length CPU slices.
pub fn dot(a: &[f32], b: &[f32]) -> Result<f32> {
    if a.len() != b.len() {
        return Err(Error::Invalid("dot lengths differ"));
    }
    Ok(a.iter().zip(b).fold(0., |s, (x, y)| s + x * y))
}

pub(super) fn project_dense<T: Copy>(
    weights: &[T],
    input: &[f32],
    out: &mut [f32],
    widen: impl Fn(T) -> f32,
) {
    let k = input.len();
    let mut blocks = weights.chunks_exact(8 * k);
    let (outputs, tail) = out.as_chunks_mut::<8>();
    for (block, y) in blocks.by_ref().zip(outputs) {
        let rows: [&[T]; 8] = std::array::from_fn(|r| &block[r * k..(r + 1) * k]);
        let mut sums = [0.; 8];
        for (i, &x) in input.iter().enumerate() {
            for r in 0..8 {
                sums[r] += widen(rows[r][i]) * x;
            }
        }
        *y = sums;
    }
    for (row, y) in blocks.remainder().chunks_exact(k).zip(tail) {
        *y = row
            .iter()
            .zip(input)
            .fold(0., |s, (&w, &x)| s + widen(w) * x);
    }
}
