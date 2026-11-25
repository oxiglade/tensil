use super::*;
use std::ops::{Add, Mul};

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
        device.reserve_ranked::<T, R>(self.slot.width)
    }

    pub fn bind<'a>(&self, data: &'a IoBuffer<R, T>) -> RowBinding<'a> {
        self.slot.bind_arg(data)
    }
}

type ViewAxes = (Arc<[Dim]>, Arc<[usize]>);

pub(super) struct Geometry {
    pub out: Arc<[Dim]>,
    pub rows: Arc<[Dim]>,
    pub width: Option<Dim>,
    pub view: Option<ViewAxes>,
}

impl Geometry {
    pub(super) fn flat(dims: &[Dim]) -> Self {
        let out = Arc::<[Dim]>::from(dims);
        Self {
            rows: out.clone(),
            out,
            width: None,
            view: None,
        }
    }

    fn lanes(dims: &[Dim], width: Dim) -> Self {
        Self {
            out: dims.into(),
            rows: dims[..dims.len() - 1].into(),
            width: Some(width),
            view: None,
        }
    }
}

/// A value in a computation graph, with its rank known at compile time.
#[derive(Clone)]
pub struct Tensor<const R: usize, T: Element = f32> {
    pub(super) value: Value,
    pub(super) dims: [Dim; R],
    element: PhantomData<fn() -> T>,
}

impl<const R: usize, T: Element> Tensor<R, T> {
    pub fn input(input: &Input<R, T>) -> Self {
        Self::from_value(Value::input(&input.slot, T::CODE), input.dims)
    }

    /// Copy fixed-shape row-major data into the graph. Each prepared plan reads
    /// the constant on its own backend without a run-time binding.
    pub fn constant(shape: [usize; R], data: &[T]) -> Result<Self> {
        let dims = shape.map(Dim::from);
        let width = max_elements(&dims)?;
        if data.len() != width {
            return Err(Error::Invalid("constant length differs from shape"));
        }
        Ok(Self::from_value(
            Value {
                node: Arc::new(graph::Node::Constant(Arc::new(data.to_vec()))),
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

    fn stage<const N: usize>(&self, stage: Stage, dims: [Dim; N], size: Geometry) -> Tensor<N, T> {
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

    fn view<const N: usize>(&self, dims: [Dim; N], axes: [usize; N]) -> Result<Tensor<N, T>> {
        if R == N && axes.iter().copied().eq(0..R) {
            return Ok(Tensor::from_value(self.value.clone(), dims));
        }
        if N > 16 {
            return Err(Error::Unsupported("tensor views support at most 16 axes"));
        }
        let mut size = Geometry::flat(&dims);
        size.view = Some((Arc::from(self.dims), Arc::from(axes)));
        Ok(self.stage(Stage::View(size_of::<T>()), dims, size))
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

impl<const R: usize> Tensor<R> {
    fn unary(&self, op: Unary) -> Self {
        self.stage(
            Stage::Point(Point {
                op: Op::Unary(op),
                width: 1,
                b: Arg::NONE,
                c: Arg::NONE,
            }),
            self.dims,
            Geometry::flat(&self.dims),
        )
    }

    pub fn exp(&self) -> Self {
        self.unary(Unary::Exp)
    }
    pub fn silu(&self) -> Self {
        self.unary(Unary::Silu)
    }

    fn zip<const S: usize>(&self, op: Binary, rhs: &Tensor<S>) -> Result<Self> {
        let leading = R.checked_sub(S).ok_or(Error::Invalid(
            "broadcast the left operand to the result rank",
        ))?;
        let mut dims = self.dims;
        for (i, &d) in rhs.dims.iter().enumerate() {
            let axis = leading + i;
            if dims[axis] == 1.into() {
                dims[axis] = d;
            } else if d != 1.into() && d != dims[axis] {
                let name = match op {
                    Binary::Add => "add",
                    Binary::Mul => "mul",
                    Binary::Sub => "sub",
                    _ => "div",
                };
                return Err(Error::Shape {
                    op: name,
                    axis,
                    left: dims[axis],
                    right: d,
                });
            }
        }
        let lhs = self.broadcast_to(dims)?;
        let rhs = rhs.broadcast_to(dims)?;
        let mut inputs = lhs.value.inputs;
        rhs.value.merge_inputs(&mut inputs)?;
        let stage = Stage::Point(Point {
            op: Op::Binary(op),
            width: 1,
            b: Arg {
                row: 1,
                ..Arg::NONE
            },
            c: Arg::NONE,
        });
        Ok(Self::from_value(
            Value::shaped(
                stage,
                [Some(lhs.value.node), Some(rhs.value.node), None],
                inputs,
                Geometry::flat(&dims),
            ),
            dims,
        ))
    }

    /// Add values after broadcasting to the rank of `self`.
    pub fn add<const S: usize>(&self, rhs: &Tensor<S>) -> Result<Self> {
        self.zip(Binary::Add, rhs)
    }
    /// Multiply values after broadcasting to the rank of `self`.
    pub fn mul<const S: usize>(&self, rhs: &Tensor<S>) -> Result<Self> {
        self.zip(Binary::Mul, rhs)
    }

    fn along(&self, axis: usize, f: impl FnOnce(&Self, Dim) -> Result<Self>) -> Result<Self> {
        let &width = self
            .dims
            .get(axis)
            .ok_or(Error::Invalid("axis outside tensor rank"))?;
        if axis == R - 1 {
            return f(self, width);
        }
        let mut axes = std::array::from_fn(|i| i);
        axes.swap(axis, R - 1);
        f(&self.permute(axes)?, width)?.permute(axes)
    }

    fn reduce_last(&self, op: crate::Reduce, width: Dim) -> Self {
        let mut dims = self.dims;
        dims[R - 1] = 1.into();
        self.stage(
            Stage::Reduce(width.max(), Reduction::Float(op)),
            dims,
            Geometry::lanes(&dims, width),
        )
    }

    /// Sum along `axis`, keeping that axis with extent one.
    pub fn sum(&self, axis: usize) -> Result<Self> {
        self.along(
            axis,
            |x, width| Ok(x.reduce_last(crate::Reduce::Sum, width)),
        )
    }

    pub fn softmax(&self, axis: usize) -> Result<Self> {
        self.along(axis, |x, width| {
            let e = x
                .zip(Binary::Sub, &x.reduce_last(crate::Reduce::Maximum, width))?
                .exp();
            e.zip(Binary::Div, &e.reduce_last(crate::Reduce::Sum, width))
        })
    }

    /// Normalize by the root mean square along `axis`, without affine weights.
    pub fn rms_norm(&self, axis: usize, eps: f32) -> Result<Self> {
        if !(eps.is_finite() && eps > 0.) {
            return Err(Error::Invalid("epsilon must be finite and positive"));
        }
        self.along(axis, |x, width| {
            Ok(x.stage(
                Stage::Normalize {
                    width: width.max(),
                    group: width.max(),
                    kind: crate::Norm::Rms,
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

impl<const R: usize, const S: usize> Add<&Tensor<S>> for &Tensor<R> {
    type Output = Result<Tensor<R>>;
    fn add(self, rhs: &Tensor<S>) -> Self::Output {
        Tensor::add(self, rhs)
    }
}

impl<const R: usize, const S: usize> Mul<&Tensor<S>> for &Tensor<R> {
    type Output = Result<Tensor<R>>;
    fn mul(self, rhs: &Tensor<S>) -> Self::Output {
        Tensor::mul(self, rhs)
    }
}
