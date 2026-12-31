use super::*;
use std::borrow::Cow;
use std::ops::{Add, Div, Mul, Sub};

/// An index reduction found no eligible element in this slice.
pub const NO_INDEX: u32 = u32::MAX;

/// Scan direction and whether each output includes its corresponding input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScanMode {
    ForwardInclusive,
    ForwardExclusive,
    ReverseInclusive,
    ReverseExclusive,
}

/// A fixed extent or a named extent shared by every axis that uses its copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Dim {
    min: usize,
    max: usize,
    id: usize,
}

impl Dim {
    /// Create a distinct dimension, even if another dimension has the same bounds.
    pub fn dynamic(range: std::ops::RangeInclusive<usize>) -> Result<Self> {
        static LAST_ID: std::sync::Mutex<usize> = std::sync::Mutex::new(0);
        let (min, max) = range.into_inner();
        if min == 0 || min > max || max > u32::MAX as usize {
            return Err(Error::Invalid("invalid dynamic dimension range"));
        }
        let mut last = LAST_ID.lock().unwrap();
        *last = last
            .checked_add(1)
            .ok_or(Error::Invalid("dynamic dimension IDs exhausted"))?;
        Ok(Self {
            min,
            max,
            id: *last,
        })
    }

    pub fn min(self) -> usize {
        self.min
    }
    pub fn max(self) -> usize {
        self.max
    }
    pub fn is_dynamic(self) -> bool {
        self.id != 0
    }
}

impl From<usize> for Dim {
    fn from(n: usize) -> Self {
        Self {
            min: n,
            max: n,
            id: 0,
        }
    }
}

impl std::fmt::Display for Dim {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_dynamic() {
            write!(f, "dim#{}({}..={})", self.id, self.min, self.max)
        } else {
            write!(f, "{}", self.max)
        }
    }
}

/// A homogeneous array or a tuple mixing fixed and dynamic extents.
pub trait IntoShape<const R: usize> {
    fn into_dims(self) -> [Dim; R];
}

impl<D: Into<Dim>, const R: usize> IntoShape<R> for [D; R] {
    fn into_dims(self) -> [Dim; R] {
        self.map(Into::into)
    }
}

impl IntoShape<0> for () {
    fn into_dims(self) -> [Dim; 0] {
        []
    }
}

macro_rules! tuple_shapes {
    ([$($t:ident:$i:tt,)*] $next:ident:$n:tt $(, $rest:ident:$j:tt)*) => {
        impl<$($t: Into<Dim>,)* $next: Into<Dim>> IntoShape<{1 + $n}> for ($($t,)* $next,) {
            fn into_dims(self) -> [Dim; 1 + $n] { [$(self.$i.into(),)* self.$n.into()] }
        }
        tuple_shapes!([$($t:$i,)* $next:$n,] $($rest:$j),*);
    };
    ([$($t:ident:$i:tt,)*]) => {};
}
tuple_shapes!([] A:0, B:1, C:2, D:3, E:4, F:5, G:6, H:7, I:8, J:9, K:10, L:11, M:12, N:13, O:14, P:15);

fn max_elements(dims: &[Dim]) -> Result<usize> {
    dims.iter().try_fold(1usize, |count, d| {
        count
            .checked_mul(d.max())
            .filter(|&n| n != 0 && n <= u32::MAX as usize && n <= isize::MAX as usize / 4)
            .ok_or(Error::Invalid("tensor size outside supported range"))
    })
}

/// An input slot. Reusing the slot in an expression needs only one binding.
#[derive(Clone)]
pub struct Input<const R: usize, T: Element = f32> {
    slot: super::Input,
    dims: [Dim; R],
    element: PhantomData<fn() -> T>,
}

impl<const R: usize, T: Element> Input<R, T> {
    pub fn new(shape: impl IntoShape<R>) -> Result<Self> {
        let dims = shape.into_dims();
        let mut slot = super::Input::matrix(1..=1, max_elements(&dims)?)?;
        slot.dims = Some(Arc::from(dims));
        Ok(Self {
            slot,
            dims,
            element: PhantomData,
        })
    }

    pub fn dims(&self) -> [Dim; R] {
        self.dims
    }

    pub fn reserve(&self, device: crate::Device) -> Result<IoBuffer<R, T>> {
        let mut buf = device.reserve_ranked(self.slot.width)?;
        buf.input_id = self.slot.id;
        Ok(buf)
    }

    pub fn bind<'a>(&self, data: &'a IoBuffer<R, T>) -> RowBinding<'a> {
        self.slot.bind_arg(data)
    }
}

type ViewAxes = (Arc<[Dim]>, Arc<[usize]>);

#[derive(Clone, Copy)]
pub(super) struct Append {
    pub chunk: Dim,
    pub prefix: Dim,
    pub columns: usize,
}

pub(super) enum Layouts {
    View(ViewAxes),
    Narrow(ViewAxes, usize, Option<usize>),
    Concat(usize, [u32; 3]),
    Matmul(ViewAxes, ViewAxes, Option<(Arc<[Dim]>, usize)>),
    RelativeBias,
}

pub(super) struct Geometry {
    pub out: Arc<[Dim]>,
    pub rows: Arc<[Dim]>,
    pub width: Box<[Dim]>,
    pub layouts: Option<Layouts>,
    pub causal_queries: Option<Dim>,
}

impl Geometry {
    pub(super) fn flat(dims: &[Dim]) -> Self {
        let out = Arc::<[Dim]>::from(dims);
        Self {
            rows: out.clone(),
            out,
            width: Box::default(),
            layouts: None,
            causal_queries: None,
        }
    }

    fn lanes(dims: &[Dim], width: Dim) -> Self {
        Self {
            out: dims.into(),
            rows: dims[..dims.len() - 1].into(),
            width: Box::new([width]),
            layouts: None,
            causal_queries: None,
        }
    }

    /// Whether its rows can multiply to exactly `n`, each dynamic dimension taking one value wherever it repeats.
    /// An append's prefix holds the destination's earlier rows, which callers may fill, plus its chunk, so it is
    /// at least the chunk's length for every append into it.
    #[cfg(tensil_metal)]
    pub(super) fn binds_rows(&self, n: usize, appends: &[Append]) -> bool {
        let mut fixed = 1;
        let mut dynamic: Vec<(Dim, u32)> = Vec::new();
        for &d in self.rows.iter() {
            if !d.is_dynamic() {
                fixed *= d.min;
            } else if let Some(seen) = dynamic.iter_mut().find(|(e, _)| e.id == d.id) {
                seen.1 += 1;
            } else {
                dynamic.push((d, 1));
            }
        }
        let value = |values: &[usize], d: Dim| match dynamic.iter().position(|(e, _)| e.id == d.id)
        {
            Some(i) if d.is_dynamic() => values[i],
            _ => d.min,
        };
        // Every append needs prefix >= chunk. Dynamic dims outside the rows start at their minima and rise
        // along those edges; a fixed dim, or one the rows assign, cannot rise.
        let fits = |values: &[usize]| {
            let mut free: Vec<(Dim, usize)> = Vec::new();
            loop {
                let mut raised = false;
                for a in appends {
                    let at = |free: &[(Dim, usize)], d: Dim| {
                        free.iter()
                            .find(|(e, _)| e.id == d.id && d.is_dynamic())
                            .map_or_else(|| value(values, d), |&(_, v)| v)
                    };
                    let (prefix, chunk) = (at(&free, a.prefix), at(&free, a.chunk));
                    if prefix >= chunk {
                        continue;
                    }
                    let assigned = dynamic.iter().any(|(e, _)| e.id == a.prefix.id);
                    if !a.prefix.is_dynamic() || assigned || chunk > a.prefix.max {
                        return false;
                    }
                    match free.iter_mut().find(|(e, _)| e.id == a.prefix.id) {
                        Some(e) => e.1 = chunk,
                        None => free.push((a.prefix, chunk)),
                    }
                    raised = true;
                }
                if !raised {
                    return true;
                }
            }
        };
        let mut values = Vec::with_capacity(dynamic.len());
        fn search(
            dims: &[(Dim, u32)],
            n: usize,
            values: &mut Vec<usize>,
            fits: &dyn Fn(&[usize]) -> bool,
        ) -> bool {
            let Some((&(d, k), rest)) = dims.split_first() else {
                return n == 1 && fits(values);
            };
            (d.min..=d.max.min(n)).any(|v| {
                v.checked_pow(k).is_some_and(|p| {
                    n.is_multiple_of(p) && {
                        values.push(v);
                        let found = search(rest, n / p, values, fits);
                        values.pop();
                        found
                    }
                })
            })
        }
        n.is_multiple_of(fixed) && search(&dynamic, n / fixed, &mut values, &fits)
    }
}

/// A value in a computation graph, with its rank known at compile time.
#[derive(Clone)]
pub struct Tensor<const R: usize, T: Element = f32> {
    pub(super) value: Value,
    pub(super) dims: [Dim; R],
    element: PhantomData<fn() -> T>,
}

impl Tensor<2> {
    /// Append these rows to a bound destination and use its new active prefix in this plan.
    /// Bind a fresh or cleared buffer to begin a sequence or its previous result to continue it.
    pub fn append_rows(
        &self,
        prefix: Dim,
        outputs: &mut RowOutputs,
    ) -> Result<(Self, RowOutput<2>)> {
        let [chunk, columns] = self.dims;
        if chunk.is_dynamic() && chunk == prefix {
            return Err(Error::Invalid(
                "append prefix must be independent of chunk length",
            ));
        }
        if columns.is_dynamic() || chunk.min() > prefix.max() {
            return Err(Error::Invalid(
                "append needs a fixed row width and a fitting prefix",
            ));
        }
        let dims = [prefix, columns];
        max_elements(&dims)?;
        let stage = self.stage(
            Stage::Append(
                Append {
                    chunk,
                    prefix,
                    columns: columns.max(),
                },
                outputs.id.clone(),
            ),
            dims,
            Geometry::flat(&dims),
        );
        let destination = outputs.request(&stage);
        Ok((stage, destination))
    }
}

impl<const R: usize, T: Element> Tensor<R, T> {
    pub fn input(input: &Input<R, T>) -> Self {
        Self::from_value(Value::input(&input.slot, T::CODE), input.dims)
    }

    /// Copy fixed-shape row-major data into the graph. Each prepared plan reads
    /// the constant on its own backend without a run-time binding.
    pub fn constant(shape: [usize; R], data: &[T]) -> Result<Self> {
        Self::constant_data(shape, Cow::Borrowed(data))
    }

    /// Take ownership of a row-major vector as a fixed graph constant without copying its elements.
    pub fn constant_owned(shape: [usize; R], data: Vec<T>) -> Result<Self> {
        Self::constant_data(shape, Cow::Owned(data))
    }

    fn constant_data(shape: [usize; R], data: Cow<'_, [T]>) -> Result<Self> {
        let dims = shape.map(Dim::from);
        let width = max_elements(&dims)?;
        if data.len() != width {
            return Err(Error::Invalid("constant length differs from shape"));
        }
        Ok(Self::from_value(
            Value {
                node: Arc::new(graph::Node::Constant(Arc::new(data.into_owned()))),
                inputs: Arc::default(),
                width,
                dims: Some(Arc::from(dims)),
                index_bound: None,
            },
            dims,
        ))
    }

    pub fn dims(&self) -> [Dim; R] {
        self.dims
    }

    fn from_value(value: Value, dims: [Dim; R]) -> Self {
        Self {
            value,
            dims,
            element: PhantomData,
        }
    }

    fn stage<const N: usize, U: Element>(
        &self,
        stage: Stage,
        dims: [Dim; N],
        size: Geometry,
    ) -> Tensor<N, U> {
        Tensor::from_value(
            Value::shaped(
                stage,
                [Some(self.value.node.clone()), None, None],
                self.value.inputs.clone(),
                size,
            ),
            dims,
        )
    }

    /// Join values in order along `axis`. Off-axis dimensions must match exactly.
    /// A single input is unchanged; joining multiple inputs needs fixed joined extents.
    pub fn concat(inputs: &[&Self], axis: usize) -> Result<Self> {
        let Some(&first) = inputs.first().filter(|_| axis < R) else {
            return Err(Error::Invalid("concat needs inputs and a valid axis"));
        };
        if inputs.len() == 1 {
            return Ok(first.clone());
        }
        if inputs.len() > 3 {
            let (left, right) = inputs.split_at(inputs.len() / 2);
            return Self::concat(
                &[&Self::concat(left, axis)?, &Self::concat(right, axis)?],
                axis,
            );
        }
        let mut dims = first.dims;
        let mut slots = first.value.inputs.clone();
        let mut deps = [None, None, None];
        let mut extents = [0u32; 3];
        let mut total = 0u32;
        for (i, x) in inputs.iter().enumerate() {
            for (j, (&left, &right)) in first.dims.iter().zip(&x.dims).enumerate() {
                if j != axis && left != right {
                    return Err(Error::Shape {
                        op: "concat",
                        axis: j,
                        left,
                        right,
                    });
                }
            }
            if x.dims[axis].is_dynamic() {
                return Err(Error::Invalid("concat needs fixed joined extents"));
            }
            extents[i] = x.dims[axis].max() as u32;
            total = total
                .checked_add(extents[i])
                .ok_or(Error::Invalid("concat axis too large"))?;
            deps[i] = Some(x.value.node.clone());
            x.value.merge_inputs(&mut slots)?;
        }
        dims[axis] = (total as usize).into();
        max_elements(&dims)?;
        let mut size = Geometry::flat(&dims);
        size.layouts = Some(Layouts::Concat(axis, extents));
        Ok(Self::from_value(
            Value::shaped(
                Stage::Concat(size_of::<T>(), [u32::MAX; 2]),
                deps,
                slots,
                size,
            ),
            dims,
        ))
    }

    /// Convert each element to `U` as Rust's `as` does: a float truncates toward zero and
    /// saturates, a NaN becomes zero, and an integer narrows by wrapping.
    pub fn cast<U: Element>(&self) -> Tensor<R, U> {
        self.stage(
            Stage::Copy(CopyRow {
                row: Layout::row_major(1, [1]),
                #[cfg(any(tensil_metal, tensil_cuda))]
                from: T::CODE,
                to: U::CODE,
                scalar: copy_rows::<T, U>,
            }),
            self.dims,
            Geometry::flat(&self.dims),
        )
    }

    /// Add `before` and `after` zeros along a fixed `axis`.
    pub fn pad(&self, axis: usize, before: usize, after: usize) -> Result<Self> {
        let extent = self
            .dims
            .get(axis)
            .ok_or(Error::Invalid("invalid pad axis"))?;
        if extent.is_dynamic() {
            return Err(Error::Invalid("pad needs a fixed axis"));
        }
        let zero = Self::constant([1; R], &[T::raw(0)])?;
        let zeros = |len: usize| {
            let mut dims = self.dims;
            dims[axis] = len.into();
            zero.broadcast_to(dims)
        };
        let mut parts = vec![self.clone()];
        if before > 0 {
            parts.insert(0, zeros(before)?);
        }
        if after > 0 {
            parts.push(zeros(after)?);
        }
        Self::concat(&parts.iter().collect::<Vec<_>>(), axis)
    }

    /// Combine consecutive fixed axes into one, including both endpoints.
    /// A single axis stays unchanged, even if dynamic. `N` is the output rank.
    pub fn flatten<const N: usize>(
        &self,
        axes: std::ops::RangeInclusive<usize>,
    ) -> Result<Tensor<N, T>> {
        if axes.is_empty() || *axes.end() >= R {
            return Err(Error::Invalid("invalid flatten axes"));
        }
        let (first, last) = axes.into_inner();
        if N != R - (last - first) {
            return Err(Error::Invalid("wrong output rank for flatten"));
        }
        let mut dims = [self.dims[first]; N];
        dims[..first].copy_from_slice(&self.dims[..first]);
        if first != last {
            dims[first] = max_elements(&self.dims[first..=last])?.into();
        }
        dims[first + 1..].copy_from_slice(&self.dims[last + 1..]);
        self.reshape(dims)
    }

    /// Replace a fixed axis with one or more axes whose sizes multiply to its extent.
    /// `N` is the output rank. Other axes keep their dimensions, including dynamic ones.
    pub fn unflatten<const N: usize>(
        &self,
        axis: usize,
        sizes: impl AsRef<[usize]>,
    ) -> Result<Tensor<N, T>> {
        let sizes = sizes.as_ref();
        if axis >= R || sizes.is_empty() || N != R - 1 + sizes.len() {
            return Err(Error::Invalid("invalid unflatten axis or output rank"));
        }
        let mut dims = [self.dims[axis]; N];
        dims[..axis].copy_from_slice(&self.dims[..axis]);
        for (i, &size) in sizes.iter().enumerate() {
            dims[axis + i] = size.into();
        }
        dims[axis + sizes.len()..].copy_from_slice(&self.dims[axis + 1..]);
        self.reshape(dims)
    }

    /// Insert a fixed axis of size one at position `0..=R`. `N` is the output rank.
    pub fn unsqueeze<const N: usize>(&self, axis: usize) -> Result<Tensor<N, T>> {
        if axis > R || N != R + 1 {
            return Err(Error::Invalid("invalid unsqueeze axis or output rank"));
        }
        let mut dims = [1.into(); N];
        dims[..axis].copy_from_slice(&self.dims[..axis]);
        dims[axis + 1..].copy_from_slice(&self.dims[axis..]);
        self.reshape(dims)
    }

    /// Remove one fixed axis of size one. `N` is the output rank.
    pub fn squeeze<const N: usize>(&self, axis: usize) -> Result<Tensor<N, T>> {
        if axis >= R || N != R - 1 {
            return Err(Error::Invalid("invalid squeeze axis or output rank"));
        }
        if self.dims[axis] != 1.into() {
            return Err(Error::Invalid("squeeze requires a fixed axis of size one"));
        }
        let mut dims = [1.into(); N];
        dims[..axis].copy_from_slice(&self.dims[..axis]);
        dims[axis..].copy_from_slice(&self.dims[axis + 1..]);
        self.reshape(dims)
    }

    /// Regroup fixed axes without moving elements across a dynamic axis.
    pub fn reshape<const N: usize>(&self, shape: impl IntoShape<N>) -> Result<Tensor<N, T>> {
        fn boundaries(dims: &[Dim]) -> impl Iterator<Item = (usize, Dim)> + '_ {
            let mut fixed = 1;
            dims.iter().filter_map(move |&d| {
                if d.is_dynamic() {
                    Some((std::mem::replace(&mut fixed, 1), d))
                } else {
                    fixed *= d.max();
                    None
                }
            })
        }
        let dims = shape.into_dims();
        if max_elements(&dims)? != max_elements(&self.dims)?
            || !boundaries(&dims).eq(boundaries(&self.dims))
        {
            return Err(Error::Invalid(
                "reshape must preserve dynamic axes and adjacent fixed products",
            ));
        }
        let mut value = self.value.clone();
        value.dims = Some(Arc::from(dims));
        Ok(Tensor::from_value(value, dims))
    }

    fn check_view_rank(rank: usize) -> Result<()> {
        if rank > 16 {
            return Err(Error::Unsupported("tensor views support at most 16 axes"));
        }
        Ok(())
    }

    fn view<const N: usize>(&self, dims: [Dim; N], axes: [usize; N]) -> Result<Tensor<N, T>> {
        if R == N && axes.iter().copied().eq(0..R) {
            return Ok(Tensor::from_value(self.value.clone(), dims));
        }
        Self::check_view_rank(N)?;
        let mut size = Geometry::flat(&dims);
        size.layouts = Some(Layouts::View((Arc::from(self.dims), Arc::from(axes))));
        Ok(self.stage(Stage::View(size_of::<T>()), dims, size))
    }

    /// Materialize a nonempty window at a fixed start. Its maximum length must
    /// fit even the shortest `axis`. A plan input or append destination must
    /// bind a dynamic length.
    pub fn narrow(&self, axis: usize, start: usize, len: impl Into<Dim>) -> Result<Self> {
        self.window(axis, Some(start), len.into())
    }

    /// Split a fixed axis into `N` equal, nonempty parts in order.
    /// `let [value, gate] = projected.split_axis(2)?;` halves the third axis.
    /// Each part keeps the rank and materializes separately like [`Self::narrow`].
    /// A single part returns the original tensor.
    pub fn split_axis<const N: usize>(&self, axis: usize) -> Result<[Self; N]> {
        let extent = self
            .dims
            .get(axis)
            .ok_or(Error::Invalid("invalid split axis"))?;
        if extent.is_dynamic() {
            return Err(Error::Invalid("split axis must be fixed"));
        }
        if N == 0 || !extent.min().is_multiple_of(N) {
            return Err(Error::Invalid("split count must evenly divide the axis"));
        }
        if N == 1 {
            return Ok(std::array::from_fn(|_| self.clone()));
        }
        Self::check_view_rank(R)?;
        let len = extent.min() / N;
        Ok(std::array::from_fn(|i| {
            self.window_view(axis, Some(i * len), len.into())
        }))
    }

    /// Materialize the last `len` elements of the live axis, keeping its rank.
    pub fn tail(&self, axis: usize, len: usize) -> Result<Self> {
        self.window(axis, None, len.into())
    }

    fn window(&self, axis: usize, start: Option<usize>, len: Dim) -> Result<Self> {
        let extent = self
            .dims
            .get(axis)
            .ok_or(Error::Invalid("invalid narrow axis"))?;
        if len.min() == 0 || len.max() > extent.min().saturating_sub(start.unwrap_or(0)) {
            return Err(Error::Invalid("narrow range outside axis"));
        }
        Self::check_view_rank(R)?;
        Ok(self.window_view(axis, start, len))
    }

    fn window_view(&self, axis: usize, start: Option<usize>, len: Dim) -> Self {
        let mut dims = self.dims;
        dims[axis] = len;
        let mut size = Geometry::flat(&dims);
        size.layouts = Some(Layouts::Narrow(
            (Arc::from(self.dims), (0..R).collect()),
            axis,
            start,
        ));
        self.stage(Stage::View(size_of::<T>()), dims, size)
    }

    fn axis_last(axis: usize) -> Result<[usize; R]> {
        Self::swapped_axes(axis, R.saturating_sub(1))
    }

    fn checked_axes(a: usize, b: usize) -> Result<[usize; R]> {
        if a >= R || b >= R {
            return Err(Error::Invalid("axis outside tensor rank"));
        }
        Ok(std::array::from_fn(|i| i))
    }

    fn swapped_axes(a: usize, b: usize) -> Result<[usize; R]> {
        let mut axes = Self::checked_axes(a, b)?;
        axes.swap(a, b);
        Ok(axes)
    }

    /// Gather `u32` indices along `axis`, preserving order, repeats and element bits.
    /// The result has the indices' shape. Both selected extents must be fixed;
    /// all other dimensions must match without broadcasting. Indices from [`Tensor::argmin`],
    /// [`Tensor::argmax`], [`Tensor::argsort`] or [`Tensor::topk_indices`] need no bounds
    /// check if their source axis fits this one at its maximum extent. Otherwise GPU plans wait
    /// to check the indices. An out-of-range index fails the run, clears ordinary
    /// outputs and preserves append prefixes.
    pub fn take_along(&self, axis: usize, indices: &Tensor<R, u32>) -> Result<Self> {
        let axes = Self::axis_last(axis)?;
        let (width, count) = (self.dims[axis], indices.dims[axis]);
        if width.is_dynamic() || count.is_dynamic() {
            return Err(Error::Invalid("take_along needs fixed selected extents"));
        }
        for (i, (&left, &right)) in self.dims.iter().zip(&indices.dims).enumerate() {
            if i != axis && left != right {
                return Err(Error::Shape {
                    op: "take_along",
                    axis: i,
                    left,
                    right,
                });
            }
        }
        let proven = indices.value.index_bound.is_some_and(|n| n <= width.max());
        let src = self.permute(axes)?;
        let ids = indices.permute(axes)?;
        let mut inputs = src.value.inputs;
        ids.value.merge_inputs(&mut inputs)?;
        let spec = IndexSpec {
            op: if proven { 14 } else { 0 },
            width: width.max() as u32,
            count: count.max() as u32,
            b: u32::MAX,
            c: u32::MAX,
            br: count.max() as u32,
            cr: 0,
            size: size_of::<T>() as u32,
            start: 0,
            step: 0,
        };
        Self::from_value(
            Value::shaped(
                Stage::Index(spec),
                [Some(src.value.node), Some(ids.value.node), None],
                inputs,
                Geometry::lanes(&ids.dims, width),
            ),
            ids.dims,
        )
        .permute(axes)
    }

    /// Output axis `i` takes source axis `axes[i]`.
    pub fn permute(&self, axes: [usize; R]) -> Result<Self> {
        let mut seen = [false; R];
        for axis in axes {
            if axis >= R || seen[axis] {
                return Err(Error::Invalid("invalid axis permutation"));
            }
            seen[axis] = true;
        }
        self.view(axes.map(|i| self.dims[i]), axes)
    }

    /// Exchange two axes of a prepared tensor. Equal in-range axes leave it unchanged.
    pub fn swap_axes(&self, a: usize, b: usize) -> Result<Self> {
        self.permute(Self::swapped_axes(a, b)?)
    }

    /// Move axis `from` to position `to` in the result, keeping the other axes in order.
    /// For adjacent axes this is equivalent to [`Tensor::swap_axes`].
    pub fn move_axis(&self, from: usize, to: usize) -> Result<Self> {
        let mut axes = Self::checked_axes(from, to)?;
        if from < to {
            axes[from..=to].rotate_left(1);
        } else {
            axes[to..=from].rotate_right(1);
        }
        self.permute(axes)
    }

    /// Repeat each element consecutively along each axis, keeping the rank.
    /// A factor of two turns `ab` into `aabb`, not `abab`. All ones return the input.
    /// Factors must be positive and dynamic axes require a factor of one.
    /// Each repeated axis adds one axis to the internal 16-axis broadcast view.
    pub fn repeat_interleave(&self, factors: [usize; R]) -> Result<Self> {
        if factors == [1; R] {
            return Ok(self.clone());
        }
        let mut dims = self.dims;
        let mut expanded = Vec::new();
        let mut axes = Vec::new();
        for (i, factor) in factors.into_iter().enumerate() {
            expanded.push(dims[i]);
            axes.push(i);
            if factor == 1 {
                continue;
            }
            if factor == 0 || dims[i].is_dynamic() {
                return Err(Error::Invalid(
                    "repeat needs positive factors on fixed axes",
                ));
            }
            dims[i] = dims[i]
                .max()
                .checked_mul(factor)
                .ok_or(Error::Invalid("repeat extent overflow"))?
                .into();
            expanded.push(factor.into());
            axes.push(usize::MAX);
        }
        Self::check_view_rank(expanded.len())?;
        max_elements(&dims)?;
        let mut size = Geometry::flat(&expanded);
        size.layouts = Some(Layouts::View((self.dims.into(), axes.into())));
        let mut result: Self = self.stage(Stage::View(size_of::<T>()), dims, size);
        result.value.dims = Some(dims.into());
        Ok(result)
    }

    /// Align trailing axes; repeat fixed singleton axes and missing leading axes.
    pub fn broadcast_to<const N: usize>(&self, shape: impl IntoShape<N>) -> Result<Tensor<N, T>> {
        let leading = N
            .checked_sub(R)
            .ok_or(Error::Invalid("broadcast cannot remove axes"))?;
        let dims = shape.into_dims();
        max_elements(&dims)?;
        let mut axes = [usize::MAX; N];
        for (i, &d) in self.dims.iter().enumerate() {
            let axis = leading + i;
            if dims[axis] == d {
                axes[axis] = i;
            } else if d != 1.into() {
                return Err(Error::Shape {
                    op: "broadcast",
                    axis,
                    left: d,
                    right: dims[axis],
                });
            }
        }
        self.view(dims, axes)
    }
}

impl<const R: usize> Tensor<R, u8> {
    /// Combine with `rhs` after broadcasting it to the rank of `self`. Any nonzero byte counts as
    /// true and the result is 1 or 0.
    pub fn logical<const S: usize>(&self, op: Logical, rhs: &Tensor<S, u8>) -> Result<Self> {
        self.zip(Op::Logical(op), "logical", rhs)
    }

    /// 1 where the byte is zero and 0 elsewhere.
    pub fn logical_not(&self) -> Self {
        self.point(Op::Not)
    }

    /// Take `yes` where the mask byte is nonzero and `no` where it is zero, keeping the chosen
    /// element's bits. Both broadcast to the mask's shape.
    pub fn select<U: Element, const A: usize, const B: usize>(
        &self,
        yes: &Tensor<A, U>,
        no: &Tensor<B, U>,
    ) -> Result<Tensor<R, U>> {
        let (yes, no) = (yes.broadcast_to(self.dims)?, no.broadcast_to(self.dims)?);
        let mut inputs = self.value.inputs.clone();
        yes.value.merge_inputs(&mut inputs)?;
        no.value.merge_inputs(&mut inputs)?;
        let each = Arg {
            row: 1,
            col: 0,
            ..Arg::NONE
        };
        Ok(Tensor::from_value(
            Value::shaped(
                Stage::Point(Point {
                    op: Op::Select(U::CODE),
                    width: 1,
                    b: each,
                    c: each,
                }),
                [
                    Some(self.value.node.clone()),
                    Some(yes.value.node),
                    Some(no.value.node),
                ],
                inputs,
                Geometry::flat(&self.dims),
            ),
            self.dims,
        ))
    }
}

impl<const R: usize, T: Element> Tensor<R, T> {
    fn point(&self, op: Op) -> Self {
        self.stage(
            Stage::Point(Point {
                op,
                width: 1,
                b: Arg::NONE,
                c: Arg::NONE,
            }),
            self.dims,
            Geometry::flat(&self.dims),
        )
    }
}

impl<const R: usize> Tensor<R> {
    /// Apply one elementwise function. Results that are not exact in FP32 depend on the backend.
    pub fn unary(&self, op: Unary) -> Self {
        self.point(Op::Unary(op))
    }

    pub fn exp(&self) -> Self {
        self.unary(Unary::Exp)
    }

    /// Natural logarithm. Negative inputs give NaN and zero gives −∞.
    pub fn log(&self) -> Self {
        self.unary(Unary::Log)
    }

    pub fn tanh(&self) -> Self {
        self.unary(Unary::Tanh)
    }

    pub fn erf(&self) -> Self {
        self.unary(Unary::Erf)
    }

    /// Negative inputs give zero; −0 stays −0.
    pub fn relu(&self) -> Self {
        self.unary(Unary::Relu)
    }

    pub fn neg(&self) -> Self {
        self.unary(Unary::Neg)
    }

    pub fn square(&self) -> Self {
        self.unary(Unary::Square)
    }

    /// `1 / x`.
    pub fn reciprocal(&self) -> Self {
        self.unary(Unary::Reciprocal)
    }

    /// `1 / sqrt(x)`.
    pub fn rsqrt(&self) -> Self {
        self.unary(Unary::Rsqrt)
    }

    /// Elementwise absolute value, with the same shape as the input.
    pub fn abs(&self) -> Self {
        self.unary(Unary::Abs)
    }

    /// Elementwise cosine in radians. Precision depends on the backend.
    pub fn cos(&self) -> Self {
        self.unary(Unary::Cos)
    }

    /// Elementwise sine in radians. Precision depends on the backend.
    pub fn sin(&self) -> Self {
        self.unary(Unary::Sin)
    }

    pub fn silu(&self) -> Self {
        self.unary(Unary::Silu)
    }

    pub fn sigmoid(&self) -> Self {
        self.unary(Unary::Sigmoid)
    }

    /// Elementwise FP32 square root. Negative inputs give NaN; subnormal handling depends on the backend.
    pub fn sqrt(&self) -> Self {
        self.unary(Unary::Sqrt)
    }

    /// Clip to ordered, non-NaN bounds, which may be infinite. An input NaN propagates.
    /// On a zero tie, take the lower bound's sign first, then the upper bound's.
    pub fn clamp(&self, min: f32, max: f32) -> Result<Self> {
        if min.is_nan() || max.is_nan() || min > max {
            return Err(Error::Invalid("invalid clamp bounds"));
        }
        let lo = Tensor::constant([], &[min])?;
        let hi = Tensor::constant([], &[max])?;
        Ok(Self::from_value(
            Value::shaped(
                Stage::Point(Point {
                    op: Op::Clip,
                    width: 1,
                    b: Arg::NONE,
                    c: Arg::NONE,
                }),
                [
                    Some(self.value.node.clone()),
                    Some(lo.value.node),
                    Some(hi.value.node),
                ],
                self.value.inputs.clone(),
                Geometry::flat(&self.dims),
            ),
            self.dims,
        ))
    }

    /// Elementwise `x * Φ(x)` (erf form, not the tanh approximation).
    /// Tail accuracy depends on the backend. At negative infinity the result is NaN.
    /// The tanh and quick forms are `unary(Unary::GeluTanh)` and `unary(Unary::GeluQuick)`.
    pub fn gelu(&self) -> Self {
        self.unary(Unary::Gelu)
    }

    /// Gather relative-position bias rows `[..., Q, R]` into `[..., Q, K]`.
    /// Entry `(i, j)` reads distance `K - Q + i - j`, or zero outside `0..R`.
    /// `keys` is the live key extent **after** appending the queries' keys. A run
    /// rejects `K < Q`, but cannot detect a stale cache that still has at least Q keys.
    /// A dynamic `keys` must also occur on a plan input or append destination.
    /// CUDA preparation requires the `cubecl` feature and NVRTC.
    pub fn gather_relative_bias(&self, keys: impl Into<Dim>) -> Result<Self> {
        let [.., queries, distances] = self.dims.as_slice() else {
            return Err(Error::Invalid(
                "relative bias needs query and distance axes",
            ));
        };
        let keys = keys.into();
        if keys.max() < queries.min() {
            return Err(Error::Invalid(
                "relative bias needs at least as many keys as queries",
            ));
        }
        let mut dims = self.dims;
        dims[R - 1] = keys;
        max_elements(&dims)?;
        let mut size = Geometry::flat(&dims);
        size.width = Box::new([*distances]);
        size.layouts = Some(Layouts::RelativeBias);
        Ok(self.stage(Stage::RelativeBias, dims, size))
    }

    /// On the trailing [Q, K] axes, replace score (i, j) with −∞ when j > K − Q + i.
    /// Requires K ≥ Q. Masking a score does not exclude its value from a later matmul.
    pub fn mask_causal(&self) -> Result<Self> {
        self.mask(Op::MaskCausal)
    }

    /// On the trailing [Q, K] axes, keep score (i, j) when 0 ≤ K − Q + i − j < `width` and
    /// replace the rest with −∞. A width of at least K is [`Self::mask_causal`]; a smaller one
    /// must be 1 to 2^24.
    pub fn mask_window(&self, width: usize) -> Result<Self> {
        if self.dims.last().is_some_and(|keys| width >= keys.max()) {
            return self.mask_causal();
        }
        match u32::try_from(width) {
            Ok(width @ 1..=0x100_0000) => self.mask(Op::MaskWindow(width)),
            _ => Err(Error::Invalid("window mask width must be 1 to 2^24")),
        }
    }

    fn mask(&self, op: Op) -> Result<Self> {
        let [.., queries, keys] = self.dims.as_slice() else {
            return Err(Error::Invalid("causal mask needs query and key axes"));
        };
        if keys.max() < queries.min() {
            return Err(Error::Invalid(
                "causal mask needs at least as many keys as queries",
            ));
        }
        let mut geometry = Geometry::lanes(&self.dims, *keys);
        geometry.causal_queries = Some(*queries);
        Ok(self.stage(
            Stage::Point(Point {
                op,
                width: keys.max(),
                b: Arg::NONE,
                c: Arg::NONE,
            }),
            self.dims,
            geometry,
        ))
    }

    /// Apply one elementwise binary operation after broadcasting `rhs` to the rank of `self`.
    pub fn binary<const S: usize>(&self, op: Binary, rhs: &Tensor<S>) -> Result<Self> {
        let name = match op {
            Binary::Add => "add",
            Binary::Sub => "sub",
            Binary::Mul => "mul",
            Binary::Div => "div",
            Binary::FloorDiv => "floor_div",
            Binary::Remainder => "remainder",
            Binary::Pow => "pow",
            Binary::Maximum => "maximum",
            Binary::Minimum => "minimum",
            Binary::Atan2 => "atan2",
            Binary::LogAddExp => "log_add_exp",
        };
        self.zip(Op::Binary(op), name, rhs)
    }

    /// Compare with `rhs` after broadcasting it to the rank of `self`. A byte is 1 where the
    /// comparison holds and 0 elsewhere; a NaN on either side holds only under `NotEqual`.
    pub fn compare<const S: usize>(
        &self,
        op: Comparison,
        rhs: &Tensor<S>,
    ) -> Result<Tensor<R, u8>> {
        self.zip(Op::Compare(op), "compare", rhs)
    }
}

impl<const R: usize, T: Element> Tensor<R, T> {
    fn zip<U: Element, const S: usize>(
        &self,
        op: Op,
        name: &'static str,
        rhs: &Tensor<S, T>,
    ) -> Result<Tensor<R, U>> {
        let leading = R.checked_sub(S).ok_or(Error::Invalid(
            "broadcast the left operand to the result rank",
        ))?;
        let mut dims = self.dims;
        let mut right = [1.into(); R];
        right[leading..].copy_from_slice(&rhs.dims);
        for (axis, &d) in right.iter().enumerate() {
            if dims[axis] == 1.into() {
                dims[axis] = d;
            } else if d != 1.into() && d != dims[axis] {
                return Err(Error::Shape {
                    op: name,
                    axis,
                    left: dims[axis],
                    right: d,
                });
            }
        }
        let lhs = self.broadcast_to(dims)?;
        let first = right.iter().position(|&d| d != 1.into()).unwrap_or(R);
        let end = right
            .iter()
            .rposition(|&d| d != 1.into())
            .map_or(0, |i| i + 1);
        let repeat = if first != 0 && right[first..] == dims[first..] {
            Some((first, 0, 1))
        } else if end < R && right[..end] == dims[..end] {
            Some((end, 1, 0))
        } else {
            None
        };
        let mut geometry = Geometry::flat(&dims);
        let (rhs_node, width, row, col) = if let Some((split, row, col)) = repeat {
            geometry.rows = dims[..split].into();
            geometry.width = dims[split..].into();
            (
                rhs.value.node.clone(),
                max_elements(&dims[split..])?,
                row,
                col,
            )
        } else {
            (rhs.broadcast_to(dims)?.value.node, 1, 1, 0)
        };
        let mut inputs = lhs.value.inputs;
        rhs.value.merge_inputs(&mut inputs)?;
        let stage = Stage::Point(Point {
            op,
            width,
            b: Arg {
                row,
                col,
                ..Arg::NONE
            },
            c: Arg::NONE,
        });
        Ok(Tensor::from_value(
            Value::shaped(
                stage,
                [Some(lhs.value.node), Some(rhs_node), None],
                inputs,
                geometry,
            ),
            dims,
        ))
    }
}

impl<const R: usize> Tensor<R> {
    fn scalar(&self, op: Binary, rhs: f32) -> Self {
        let stage = Stage::Point(Point {
            op: Op::Binary(op),
            width: 1,
            b: Arg {
                row: 0,
                col: 1,
                ..Arg::NONE
            },
            c: Arg::NONE,
        });
        let rhs = Arc::new(graph::Node::Constant(Arc::new(vec![rhs])));
        Self::from_value(
            Value::shaped(
                stage,
                [Some(self.value.node.clone()), Some(rhs), None],
                self.value.inputs.clone(),
                Geometry::flat(&self.dims),
            ),
            self.dims,
        )
    }

    /// Add values after broadcasting to the rank of `self`.
    pub fn add<const S: usize>(&self, rhs: &Tensor<S>) -> Result<Self> {
        self.binary(Binary::Add, rhs)
    }
    /// Subtract `rhs` after broadcasting to the rank of `self`.
    pub fn sub<const S: usize>(&self, rhs: &Tensor<S>) -> Result<Self> {
        self.binary(Binary::Sub, rhs)
    }
    /// Multiply values after broadcasting to the rank of `self`.
    pub fn mul<const S: usize>(&self, rhs: &Tensor<S>) -> Result<Self> {
        self.binary(Binary::Mul, rhs)
    }
    /// Divide by `rhs` after broadcasting to the rank of `self`.
    pub fn div<const S: usize>(&self, rhs: &Tensor<S>) -> Result<Self> {
        self.binary(Binary::Div, rhs)
    }
    /// Raise to the power `rhs` after broadcasting to the rank of `self`.
    pub fn pow<const S: usize>(&self, rhs: &Tensor<S>) -> Result<Self> {
        self.binary(Binary::Pow, rhs)
    }
    /// The larger value. A NaN in either operand gives NaN; a tie takes `rhs`.
    pub fn maximum<const S: usize>(&self, rhs: &Tensor<S>) -> Result<Self> {
        self.binary(Binary::Maximum, rhs)
    }
    /// The smaller value, with the NaN and tie rules of [`Self::maximum`].
    pub fn minimum<const S: usize>(&self, rhs: &Tensor<S>) -> Result<Self> {
        self.binary(Binary::Minimum, rhs)
    }

    fn matrix_operand(&self, dims: &[Dim]) -> (Arc<graph::Node>, ViewAxes) {
        let leading = dims.len() - R;
        let mut axes: [usize; R] = std::array::from_fn(|i| i);
        let mut node = &self.value.node;
        let mut shape: Option<&Arc<[Dim]>> = None;
        while let graph::Node::Apply(Stage::View(_), [Some(src), _, _], Some(g)) = &**node {
            let Some(Layouts::View((source, perm))) = &g.layouts else {
                break;
            };
            // A reshape shares the node but changes the meaning of its axes.
            if g.out.as_ref() != shape.map_or(&self.dims[..], |s| s.as_ref()) {
                break;
            }
            let broadcast = perm.contains(&usize::MAX);
            if broadcast && shape.is_some() {
                break;
            }
            axes = axes.map(|i| perm[i]);
            node = src;
            shape = Some(source);
            if broadcast {
                break;
            }
        }
        let mapped = (0..dims.len()).map(|i| {
            i.checked_sub(leading)
                .filter(|&j| self.dims[j] == dims[i])
                .map_or(usize::MAX, |j| axes[j])
        });
        let source = shape.cloned().unwrap_or_else(|| self.dims.into());
        (node.clone(), (source, mapped.collect()))
    }

    /// Multiply the trailing matrices, broadcasting leading batch axes to the left rank.
    /// FP32 accumulation order is unspecified; the same plan and device are repeatable.
    pub fn matmul<const S: usize>(&self, rhs: &Tensor<S>) -> Result<Self> {
        if R < 2 || S < 2 {
            return Err(Error::Invalid(
                "matmul requires two matrix axes; reshape vectors first",
            ));
        }
        if S > R {
            return Err(Error::Invalid(
                "reshape the left matmul operand with leading ones",
            ));
        }
        if R > 16 {
            return Err(Error::Unsupported("matmul supports at most 16 axes"));
        }
        let inner = self.dims[R - 1];
        if inner != rhs.dims[S - 2] {
            return Err(Error::Shape {
                op: "matmul contraction",
                axis: R - 1,
                left: inner,
                right: rhs.dims[S - 2],
            });
        }
        let mut dims = self.dims;
        for (i, &right) in rhs.dims[..S - 2].iter().enumerate() {
            let axis = R - S + i;
            if dims[axis] == 1.into() {
                dims[axis] = right;
            } else if right != 1.into() && right != dims[axis] {
                return Err(Error::Shape {
                    op: "matmul batch",
                    axis,
                    left: dims[axis],
                    right,
                });
            }
        }
        let (lhs, a) = self.matrix_operand(&dims);
        dims[R - 1] = rhs.dims[S - 1];
        max_elements(&dims)?;
        let mut rhs_dims = dims;
        rhs_dims[R - 2] = inner;
        let (rhs_node, b) = rhs.matrix_operand(&rhs_dims);
        let (rhs_node, tail) = match &*rhs_node {
            graph::Node::Apply(Stage::View(_), [Some(src), _, _], Some(g)) => match &g.layouts {
                Some(Layouts::Narrow((shape, _), 0, None)) => {
                    (src.clone(), Some((shape.clone(), g.out[0].max())))
                }
                _ => (rhs_node, None),
            },
            _ => (rhs_node, None),
        };
        let mut geometry = Geometry::flat(&dims);
        geometry.width = Box::new([inner]);
        geometry.layouts = Some(Layouts::Matmul(a, b, tail));
        let mut inputs = self.value.inputs.clone();
        rhs.value.merge_inputs(&mut inputs)?;
        Ok(Self::from_value(
            Value::shaped(
                Stage::Matmul(u32::MAX),
                [Some(lhs), Some(rhs_node), None],
                inputs,
                geometry,
            ),
            dims,
        ))
    }

    fn along<U: Element>(
        &self,
        axis: usize,
        f: impl FnOnce(&Self, Dim) -> Result<Tensor<R, U>>,
    ) -> Result<Tensor<R, U>> {
        let axes = Self::axis_last(axis)?;
        if axis == R - 1 {
            return f(self, self.dims[axis]);
        }
        f(&self.permute(axes)?, self.dims[axis])?.permute(axes)
    }

    fn reduce_last_as<U: Element>(&self, op: Reduction, width: Dim) -> Tensor<R, U> {
        let mut dims = self.dims;
        dims[R - 1] = 1.into();
        self.stage(
            Stage::Reduce(width.max(), op),
            dims,
            Geometry::lanes(&dims, width),
        )
    }

    fn reduce_last(&self, op: crate::Reduce, width: Dim) -> Self {
        self.reduce_last_as(Reduction::Float(op), width)
    }

    /// Scan along `axis` without changing shape. Reverse modes fold from the live
    /// end and leave each result in place. Inclusive modes include the current input;
    /// exclusive modes start with 0 for sum, 1 for product, +∞ for minimum, and
    /// −∞ for maximum or log-add-exp.
    pub fn scan(&self, axis: usize, op: Scan, mode: ScanMode) -> Result<Self> {
        let (reverse, inclusive) = match mode {
            ScanMode::ForwardInclusive => (false, true),
            ScanMode::ForwardExclusive => (false, false),
            ScanMode::ReverseInclusive => (true, true),
            ScanMode::ReverseExclusive => (true, false),
        };
        self.along(axis, |x, width| {
            Ok(x.stage(
                Stage::Scan {
                    width: width.max(),
                    op,
                    reverse,
                    inclusive,
                },
                x.dims,
                Geometry::lanes(&x.dims, width),
            ))
        })
    }

    /// Reduce the live extent of `axis`, keeping that axis with extent one.
    pub fn reduce(&self, axis: usize, op: crate::Reduce) -> Result<Self> {
        self.along(axis, |x, width| Ok(x.reduce_last(op, width)))
    }

    /// Sum along `axis`, keeping that axis with extent one.
    pub fn sum(&self, axis: usize) -> Result<Self> {
        self.reduce(axis, crate::Reduce::Sum)
    }

    fn bounded_indices_along(
        &self,
        axis: usize,
        f: impl FnOnce(&Self, Dim) -> Result<Tensor<R, u32>>,
    ) -> Result<Tensor<R, u32>> {
        let mut ids = self.along(axis, f)?;
        ids.value.index_bound = Some(self.dims[axis].max());
        Ok(ids)
    }

    /// Lowest index of a minimum along `axis`, keeping that axis at extent one.
    /// Signed zeros compare equal. If any element is NaN, returns the lowest NaN index.
    pub fn argmin(&self, axis: usize) -> Result<Tensor<R, u32>> {
        self.bounded_indices_along(axis, |x, width| {
            Ok(x.reduce_last_as(Reduction::ArgMin, width))
        })
    }

    /// Lowest index of a maximum along `axis`, keeping that axis at extent one.
    /// Signed zeros compare equal. If any element is NaN, returns the lowest NaN index.
    pub fn argmax(&self, axis: usize) -> Result<Tensor<R, u32>> {
        self.bounded_indices_along(axis, |x, width| {
            Ok(x.reduce_last_as(Reduction::ArgMax, width))
        })
    }

    /// Indices of the `k` largest values along a fixed axis, in descending order.
    /// Ties favor the lower index. NaNs sort last, so a selection can omit a NaN
    /// and `k = 1` can differ from [`Self::argmax`]. Metal sorts the entire lane
    /// using one `u32` index per element, even for small `k`.
    pub fn topk_indices(&self, axis: usize, k: usize) -> Result<Tensor<R, u32>> {
        self.ordered_indices(axis, true, Some(k))
    }

    /// Return indices in numeric order along a fixed axis. In both directions, ties
    /// keep their original order (including signed zeros) and NaNs sort last.
    pub fn argsort(&self, axis: usize, descending: bool) -> Result<Tensor<R, u32>> {
        self.ordered_indices(axis, descending, None)
    }

    /// Values in numeric order along a fixed axis, ordered as [`Self::argsort`] orders them.
    pub fn sort(&self, axis: usize, descending: bool) -> Result<Self> {
        self.take_along(axis, &self.argsort(axis, descending)?)
    }

    fn ordered_indices(
        &self,
        axis: usize,
        descending: bool,
        k: Option<usize>,
    ) -> Result<Tensor<R, u32>> {
        self.bounded_indices_along(axis, |x, width| {
            let k = k.unwrap_or(width.max());
            if width.is_dynamic() || k == 0 || k > width.max() {
                return Err(Error::Invalid("invalid sort width or dynamic axis"));
            }
            let ids = x.stage(
                Stage::Argsort(width.max(), descending),
                x.dims,
                Geometry::lanes(&x.dims, width),
            );
            if k == width.max() {
                Ok(ids)
            } else {
                ids.narrow(R - 1, 0, k)
            }
        })
    }

    /// Like [`Self::argmax`], restricted to nonzero entries of `allowed` broadcast to
    /// the scores' shape. Ignores disallowed NaNs. Returns [`NO_INDEX`] for an empty selection.
    pub fn argmax_where<const S: usize>(
        &self,
        axis: usize,
        allowed: &Tensor<S, u8>,
    ) -> Result<Tensor<R, u32>> {
        let axes = Self::axis_last(axis)?;
        let scores = self.permute(axes)?;
        let mask = allowed.broadcast_to(self.dims)?.permute(axes)?;
        let mut inputs = scores.value.inputs;
        mask.value.merge_inputs(&mut inputs)?;
        let width = self.dims[axis];
        let mut dims = scores.dims;
        dims[R - 1] = 1.into();
        let spec = IndexSpec {
            op: 15,
            width: width.max() as u32,
            count: 1,
            b: u32::MAX,
            c: u32::MAX,
            br: 0,
            cr: 0,
            size: 4,
            start: 0,
            step: 0,
        };
        Tensor::from_value(
            Value::shaped(
                Stage::Index(spec),
                [Some(scores.value.node), Some(mask.value.node), None],
                inputs,
                Geometry::lanes(&dims, width),
            ),
            dims,
        )
        .permute(axes)
    }

    /// Apply `updates` at `u32` `indices` along `axis`, keeping every other element.
    /// Indices and updates share one shape. Both selected extents must be fixed; all other
    /// dimensions must match without broadcasting. Duplicate indices apply in order along
    /// `axis`; [`Scatter::Replace`] keeps the last. An out-of-range index fails the run as in
    /// [`Tensor::take_along`].
    pub fn scatter(
        &self,
        axis: usize,
        op: Scatter,
        indices: &Tensor<R, u32>,
        updates: &Self,
    ) -> Result<Self> {
        let axes = Self::axis_last(axis)?;
        let (width, count) = (self.dims[axis], indices.dims[axis]);
        if width.is_dynamic() || count.is_dynamic() {
            return Err(Error::Invalid("scatter needs fixed selected extents"));
        }
        if indices.dims != updates.dims {
            return Err(Error::Invalid("scatter update and index shapes differ"));
        }
        for (i, (&left, &right)) in self.dims.iter().zip(&indices.dims).enumerate() {
            if i != axis && left != right {
                return Err(Error::Shape {
                    op: "scatter",
                    axis: i,
                    left,
                    right,
                });
            }
        }
        let src = self.permute(axes)?;
        let ids = indices.permute(axes)?;
        let updates = updates.permute(axes)?;
        let mut inputs = src.value.inputs;
        ids.value.merge_inputs(&mut inputs)?;
        updates.value.merge_inputs(&mut inputs)?;
        let spec = IndexSpec {
            op: op as u32,
            width: width.max() as u32,
            count: count.max() as u32,
            b: u32::MAX,
            c: u32::MAX,
            br: count.max() as u32,
            cr: count.max() as u32,
            size: 4,
            start: 0,
            step: 0,
        };
        Self::from_value(
            Value::shaped(
                Stage::Index(spec),
                [
                    Some(src.value.node),
                    Some(ids.value.node),
                    Some(updates.value.node),
                ],
                inputs,
                Geometry::lanes(&src.dims, width),
            ),
            src.dims,
        )
        .permute(axes)
    }

    /// Apply `updates` at `start + i * step` along `axis`, keeping every other element.
    /// Both selected extents must be fixed; all other dimensions must match without
    /// broadcasting. Checks the slice at setup.
    pub fn slice_update(
        &self,
        axis: usize,
        op: Scatter,
        start: usize,
        step: isize,
        updates: &Self,
    ) -> Result<Self> {
        let axes = Self::axis_last(axis)?;
        let (width, count) = (self.dims[axis], updates.dims[axis]);
        if width.is_dynamic() || count.is_dynamic() {
            return Err(Error::Invalid("slice_update needs fixed selected extents"));
        }
        for (i, (&left, &right)) in self.dims.iter().zip(&updates.dims).enumerate() {
            if i != axis && left != right {
                return Err(Error::Shape {
                    op: "slice_update",
                    axis: i,
                    left,
                    right,
                });
            }
        }
        Layout::contiguous([width.max()])?.slice(0, start, count.max(), step)?;
        let src = self.permute(axes)?;
        let updates = updates.permute(axes)?;
        let mut inputs = src.value.inputs;
        updates.value.merge_inputs(&mut inputs)?;
        let spec = IndexSpec {
            op: op as u32 + 8,
            width: width.max() as u32,
            count: count.max() as u32,
            b: u32::MAX,
            c: u32::MAX,
            br: 0,
            cr: count.max() as u32,
            size: 4,
            start: start as u32,
            step: step as u32,
        };
        Self::from_value(
            Value::shaped(
                Stage::Index(spec),
                [Some(src.value.node), None, Some(updates.value.node)],
                inputs,
                Geometry::lanes(&src.dims, width),
            ),
            src.dims,
        )
        .permute(axes)
    }

    /// Maximum along `axis`, keeping that axis at extent one. Propagates NaNs.
    /// The sign of a zero result is unspecified.
    pub fn max(&self, axis: usize) -> Result<Self> {
        self.reduce(axis, crate::Reduce::Maximum)
    }

    pub fn softmax(&self, axis: usize) -> Result<Self> {
        self.along(axis, |x, width| {
            let e = x
                .binary(Binary::Sub, &x.reduce_last(crate::Reduce::Maximum, width))?
                .exp();
            e.binary(Binary::Div, &e.reduce_last(crate::Reduce::Sum, width))
        })
    }

    /// Softmax along `axis` with one extra logit per row, `sink`, which joins the
    /// normalization but not the result: `exp(x - m) / (Σ exp(x - m) + exp(sink - m))`
    /// with `m = max(max(x), sink)`. `sink` has extent one on `axis`; on the other axes it
    /// matches `x` or has extent one. With a finite sink, a row of `-∞` logits gives zeros.
    pub fn softmax_sink(&self, axis: usize, sink: &Self) -> Result<Self> {
        let axes = Self::axis_last(axis)?;
        if sink.dims[axis] != Dim::from(1) {
            return Err(Error::Invalid(
                "sink must have extent one on the softmax axis",
            ));
        }
        if sink
            .dims
            .iter()
            .zip(&self.dims)
            .any(|(s, x)| *s != Dim::from(1) && s != x)
        {
            return Err(Error::Invalid("sink must not widen the logits"));
        }
        let sink = if axis == R - 1 {
            sink.clone()
        } else {
            sink.permute(axes)?
        };
        self.along(axis, |x, width| {
            let m = x
                .reduce_last(crate::Reduce::Maximum, width)
                .maximum(&sink)?;
            let e = x.binary(Binary::Sub, &m)?.exp();
            let total = e
                .reduce_last(crate::Reduce::Sum, width)
                .add(&sink.binary(Binary::Sub, &m)?.exp())?;
            e.binary(Binary::Div, &total)
        })
    }

    /// Normalize by the root mean square along `axis`, without affine weights.
    pub fn rms_norm(&self, axis: usize, eps: f32) -> Result<Self> {
        self.normalize(axis, eps, crate::Norm::Rms)
    }

    /// Center along `axis` and divide by `sqrt(population variance + eps)`, without affine weights.
    /// A rank-one gain or bias applied afterwards broadcasts along the final axis.
    pub fn layer_norm(&self, axis: usize, eps: f32) -> Result<Self> {
        self.normalize(axis, eps, crate::Norm::Centered)
    }

    /// Normalize equal groups of consecutive channels and their spatial positions
    /// in `[N, C, ...]`, without affine weights. Only the batch may be dynamic.
    /// `groups` must be positive and divide `C`. One group gives layer normalization
    /// over all non-batch axes; `C` groups give instance normalization.
    pub fn group_norm(&self, groups: usize, eps: f32) -> Result<Self> {
        let [batch, channels, spatial @ ..] = self.dims.as_slice() else {
            return Err(Error::Invalid("group norm needs batch and channel axes"));
        };
        let width = channels
            .max()
            .checked_div(groups)
            .ok_or(Error::Invalid("group count must be positive"))?;
        if self.dims[1..].iter().any(|d| d.is_dynamic()) {
            return Err(Error::Unsupported("group norm needs fixed non-batch axes"));
        }
        self.reshape((*batch, *channels, max_elements(spatial)?))?
            .unflatten::<4>(1, [groups, width])?
            .flatten::<3>(2..=3)?
            .layer_norm(2, eps)?
            .reshape(self.dims)
    }

    fn normalize(&self, axis: usize, eps: f32, kind: crate::Norm) -> Result<Self> {
        if !(eps.is_finite() && eps > 0.) {
            return Err(Error::Invalid("epsilon must be finite and positive"));
        }
        self.along(axis, |x, width| {
            Ok(x.stage(
                Stage::Normalize {
                    width: width.max(),
                    group: width.max(),
                    kind,
                    eps,
                },
                x.dims,
                Geometry::lanes(&x.dims, width),
            ))
        })
    }

    /// Apply the weights along the fixed final axis.
    pub fn project(&self, weights: &Linear) -> Result<Self> {
        let (input, output) = weights.widths();
        let mut dims = self.dims;
        let last = dims
            .last_mut()
            .ok_or(Error::Invalid("projection needs a contraction axis"))?;
        let width = *last;
        if width.is_dynamic() {
            return Err(Error::Invalid("projection contraction axis must be fixed"));
        }
        if width.max() != input {
            return Err(Error::Shape {
                op: "project",
                axis: R - 1,
                left: width,
                right: input.into(),
            });
        }
        *last = output.into();
        max_elements(&dims)?;
        Ok(self.stage(
            Stage::Project(weights.clone()),
            dims,
            Geometry::lanes(&dims, width),
        ))
    }
}

impl Tensor<3> {
    /// Select one bank entry per `[token, route]` ID, preserving route order.
    /// Reshape shared input to `[tokens, 1, inputs]` to reuse it without a copy.
    /// Broadcasting it to `[tokens, routes, inputs]` first materializes the repeated rows.
    pub fn indexed_project(
        &self,
        bank: &crate::IndexedLinear,
        ids: &Tensor<2, u32>,
    ) -> Result<Self> {
        let [tokens, slots, width] = self.dims;
        let [rows, routes] = ids.dims;
        let (k, m) = bank.weights[0].widths();
        if tokens != rows
            || routes.is_dynamic()
            || (slots != 1.into() && slots != routes)
            || width != k.into()
        {
            return Err(Error::Invalid("indexed projection input shape differs"));
        }
        let dims = [tokens, routes, m.into()];
        max_elements(&dims)?;
        let mut inputs = self.value.inputs.clone();
        ids.value.merge_inputs(&mut inputs)?;
        let route_stride = if slots == 1.into() { 0 } else { k };
        let mut size = Geometry::flat(&dims);
        size.rows = Arc::from([tokens]);
        Ok(Self::from_value(
            Value::shaped(
                Stage::indexed(
                    bank,
                    routes.max(),
                    route_stride,
                    routes.max() as u32,
                    ids.value.index_bound,
                )?,
                [
                    Some(self.value.node.clone()),
                    Some(ids.value.node.clone()),
                    None,
                ],
                inputs,
                size,
            ),
            dims,
        ))
    }
}

impl Tensor<1, u32> {
    /// Decodes one row of `table` to FP32 per ID, preserving order and duplicates.
    /// ID `i` selects the weights for output feature `i` of [`Tensor::project`].
    /// An out-of-range ID fails the run, clears ordinary outputs and preserves append prefixes.
    pub fn embedding(&self, table: &Linear) -> Result<Tensor<2>> {
        self.lookup(table, [self.dims[0], table.widths().0.into()])
    }
}

impl Tensor<2, u32> {
    /// Looks up each ID as in [`Tensor::<1, u32>::embedding`], appending the table width
    /// to the two ID dimensions.
    pub fn embedding(&self, table: &Linear) -> Result<Tensor<3>> {
        let [a, b] = self.dims;
        self.lookup(table, [a, b, table.widths().0.into()])
    }
}

impl<const R: usize> Tensor<R, u32> {
    fn lookup<const N: usize>(&self, table: &Linear, dims: [Dim; N]) -> Result<Tensor<N>> {
        max_elements(&dims)?;
        let checked = self.value.index_bound.is_none_or(|n| n > table.widths().1);
        Ok(self.stage(
            Stage::Embedding(table.clone(), checked),
            dims,
            Geometry::lanes(&dims, 1.into()),
        ))
    }
}

impl Tensor<4> {
    /// Cross-correlate NCHW input with OIHW filters using [`crate::Conv2d`] parameters.
    /// Only the batch extent may be dynamic. Add channel bias as `[O, 1, 1]`;
    /// rank-one bias broadcasts along width. Out-of-bounds taps are skipped.
    /// Accumulation uses FP32; its order may differ between backends.
    pub fn conv2d(&self, weight: &Self, params: crate::Conv2d) -> Result<Self> {
        let [n, c, h, w] = self.dims;
        if [c, h, w]
            .into_iter()
            .chain(weight.dims)
            .any(|d| d.is_dynamic())
        {
            return Err(Error::Invalid(
                "conv2d requires fixed channels, spatial axes and filter shape",
            ));
        }
        let input = [c, h, w].map(Dim::max);
        let filter = weight.dims.map(Dim::max);
        let output = params.spatial_output(input, filter)?;
        let dims = [n, weight.dims[0], output[0].into(), output[1].into()];
        max_elements(&dims)?;
        let spec = crate::conv::ConvSpec {
            input: input.map(|v| v as u32),
            filter: filter.map(|v| v as u32),
            output: output.map(|v| v as u32),
            groups: params.groups as u32,
            stride: params.stride.map(|v| v as u64),
            padding: params.padding.map(|[before, _]| before as u64),
            dilation: params.dilation.map(|v| v as u64),
        };
        let mut inputs = self.value.inputs.clone();
        weight.value.merge_inputs(&mut inputs)?;
        Ok(Self::from_value(
            Value::shaped(
                Stage::Conv2d(spec, u32::MAX),
                [
                    Some(self.value.node.clone()),
                    Some(weight.value.node.clone()),
                    None,
                ],
                inputs,
                Geometry::flat(&dims),
            ),
            dims,
        ))
    }

    /// Resize the spatial axes of NCHW input to `size`, given as `[height, width]`.
    /// Both input spatial extents must be fixed. Each output reads two inputs per axis and
    /// no others. An output whose source coordinate is a whole number, such as the first
    /// output of an upscaled axis or every third output at a ratio of three, multiplies its
    /// second tap by zero, so an infinity there gives NaN. An axis already at its size is
    /// not resampled.
    pub fn interpolate(&self, mode: crate::Interpolation, size: [usize; 2]) -> Result<Self> {
        let crate::Interpolation::Bilinear = mode;
        self.blend_axis(3, size[1])?.blend_axis(2, size[0])
    }

    fn blend_axis(&self, axis: usize, to: usize) -> Result<Self> {
        if self.dims[axis].is_dynamic() {
            return Err(Error::Invalid("interpolate requires fixed spatial axes"));
        }
        let from = self.dims[axis].max();
        if from == to {
            return Ok(self.clone());
        }
        let at = |o: usize| ((o as f32 + 0.5) * (from as f32 / to as f32) - 0.5).max(0.);
        let mut dims = self.dims;
        dims[axis] = to.into();
        max_elements(&dims)?;
        let mut shape = [1; 4];
        shape[axis] = to;
        let tap = |next: usize| {
            let ids = (0..to).map(|o| (at(o) as usize + next).min(from - 1) as u32);
            let mut ids =
                Tensor::<4, u32>::constant_owned(shape, ids.collect())?.broadcast_to(dims)?;
            ids.value.index_bound = Some(from);
            let weights = (0..to).map(|o| match next {
                0 => 1. - at(o).fract(),
                _ => at(o).fract(),
            });
            &self.take_along(axis, &ids)? * &Self::constant_owned(shape, weights.collect())?
        };
        &tap(0)? + &tap(1)?
    }

    /// Average each [`crate::Pool2d`] window of NCHW input: an FP32 sum divided by the
    /// window size. Windows lie inside the input; [`Self::pad`] first to count zeros
    /// around it. Only the batch extent may be dynamic.
    pub fn avg_pool2d(&self, params: crate::Pool2d) -> Result<Self> {
        let [kh, kw] = params.kernel;
        let channels = self.dims[1].max();
        let ones = Self::constant([1; 4], &[1.])?.broadcast_to([channels, 1, kh, kw])?;
        let sum = self.conv2d(
            &ones,
            crate::Conv2d {
                stride: params.stride,
                groups: channels,
                ..Default::default()
            },
        )?;
        Ok(&sum / (kh * kw) as f32)
    }
}

impl Tensor<3> {
    /// Cross-correlate NCL input with OIK filters: [`Self::conv2d`] with a height of one.
    pub fn conv1d(&self, weight: &Self, params: crate::Conv1d) -> Result<Self> {
        let [n, c, l] = self.dims;
        let [o, i, k] = weight.dims;
        let y = self.reshape([n, c, 1.into(), l])?.conv2d(
            &weight.reshape([o, i, 1.into(), k])?,
            crate::Conv2d {
                stride: [1, params.stride],
                padding: [[0; 2], params.padding],
                dilation: [1, params.dilation],
                groups: params.groups,
            },
        )?;
        let [n, o, _, l] = y.dims;
        y.reshape([n, o, l])
    }
}

impl<const R: usize, const S: usize> Add<&Tensor<S>> for &Tensor<R> {
    type Output = Result<Tensor<R>>;
    fn add(self, rhs: &Tensor<S>) -> Self::Output {
        Tensor::add(self, rhs)
    }
}

impl<const R: usize, const S: usize> Sub<&Tensor<S>> for &Tensor<R> {
    type Output = Result<Tensor<R>>;
    fn sub(self, rhs: &Tensor<S>) -> Self::Output {
        Tensor::sub(self, rhs)
    }
}

impl<const R: usize, const S: usize> Mul<&Tensor<S>> for &Tensor<R> {
    type Output = Result<Tensor<R>>;
    fn mul(self, rhs: &Tensor<S>) -> Self::Output {
        Tensor::mul(self, rhs)
    }
}

impl<const R: usize, const S: usize> Div<&Tensor<S>> for &Tensor<R> {
    type Output = Result<Tensor<R>>;
    fn div(self, rhs: &Tensor<S>) -> Self::Output {
        Tensor::div(self, rhs)
    }
}

impl<const R: usize> Mul<f32> for &Tensor<R> {
    type Output = Tensor<R>;
    fn mul(self, rhs: f32) -> Self::Output {
        self.point(Op::Scale(rhs))
    }
}

impl<const R: usize> Mul<&Tensor<R>> for f32 {
    type Output = Tensor<R>;
    fn mul(self, rhs: &Tensor<R>) -> Self::Output {
        rhs * self
    }
}

impl<const R: usize> Add<f32> for &Tensor<R> {
    type Output = Tensor<R>;
    fn add(self, rhs: f32) -> Self::Output {
        self.scalar(Binary::Add, rhs)
    }
}

impl<const R: usize> Add<&Tensor<R>> for f32 {
    type Output = Tensor<R>;
    fn add(self, rhs: &Tensor<R>) -> Self::Output {
        rhs.scalar(Binary::Add, self)
    }
}

impl<const R: usize> Sub<f32> for &Tensor<R> {
    type Output = Tensor<R>;
    fn sub(self, rhs: f32) -> Self::Output {
        self.scalar(Binary::Sub, rhs)
    }
}

/// `-x + c`, which equals `c - x` except in the sign of a NaN.
impl<const R: usize> Sub<&Tensor<R>> for f32 {
    type Output = Tensor<R>;
    fn sub(self, rhs: &Tensor<R>) -> Self::Output {
        rhs.neg().scalar(Binary::Add, self)
    }
}

impl<const R: usize> Div<f32> for &Tensor<R> {
    type Output = Tensor<R>;
    fn div(self, rhs: f32) -> Self::Output {
        self.scalar(Binary::Div, rhs)
    }
}
