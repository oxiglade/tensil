use crate::pointwise::{Arg, Op, Point};
use crate::{
    Binary, Bitwise, Classify, Comparison, Element, Error, Input, IoBuffer, Layout, Linear,
    Logical, Memory, Queue, Result, Scan, TensorView, Unary, Workspace,
};
use std::marker::PhantomData;
use std::sync::Arc;
mod bank;
mod graph;
mod index;
use crate::reduce::Reduction;
pub(crate) use bank::BankSpec;
use graph::{Step, Value};
pub(crate) use index::IndexSpec;
pub use index::Scatter;

/// A typed row value. Reusing a value shares its producer in the prepared program.
pub struct RowProgram<T: Element = f32, I: Element = f32> {
    value: Value,
    output: PhantomData<fn(I) -> T>,
}

/// A named input or a computed row of the requested element type.
pub struct RowOperand<T: Element>(Value, bool, PhantomData<T>);

impl<T: Element> RowOperand<T> {
    fn bind(&self, inputs: &mut Arc<Vec<(Input, u32)>>) -> Result<u32> {
        let Self(v, shared, _) = self;
        v.merge_inputs(inputs, *shared)?;
        Ok(if *shared { 0 } else { v.width as u32 })
    }
}

impl Value {
    fn merge_inputs(&self, inputs: &mut Arc<Vec<(Input, u32)>>, shared: bool) -> Result<()> {
        if !shared && self.inputs[0].0.rows != inputs[0].0.rows {
            return Err(Error::Invalid(
                "row operand cannot broadcast to stage shape",
            ));
        }
        if !Arc::ptr_eq(inputs, &self.inputs) {
            for (slot, dtype) in self.inputs.iter() {
                if let Some((_, old)) = inputs.iter().find(|(s, _)| s.id == slot.id) {
                    if dtype != old {
                        return Err(Error::Invalid("row operand has conflicting element types"));
                    }
                } else {
                    slot.elements()?;
                    Arc::make_mut(inputs).push((slot.clone(), *dtype));
                }
            }
        }
        Ok(())
    }
}

impl<T: Element> From<&Input> for RowOperand<T> {
    fn from(input: &Input) -> Self {
        Self(
            Value::input(input, T::CODE),
            input.rows == (1..=1),
            PhantomData,
        )
    }
}

impl<T: Element, I: Element> From<&RowProgram<T, I>> for RowOperand<T> {
    fn from(row: &RowProgram<T, I>) -> Self {
        Self(row.value.clone(), false, PhantomData)
    }
}

#[derive(Clone)]
enum Stage {
    Copy(CopyRow),
    Project(Linear),
    Indexed(Arc<[Linear]>, BankSpec),
    Point(Point),
    Scan {
        width: usize,
        op: Scan,
        reverse: bool,
        inclusive: bool,
    },
    Reduce(usize, Reduction),
    Argsort(usize, bool),
    Index(IndexSpec),
    Unique {
        width: usize,
        capacity: u32,
        fill: f32,
        count: bool,
    },
    Normalize {
        width: usize,
        group: usize,
        kind: crate::Norm,
        eps: f32,
    },
}

#[derive(Clone)]
struct CopyRow {
    row: Layout<1>,
    #[cfg(any(tensil_metal, tensil_cuda))]
    from: u32,
    to: u32,
    scalar: fn(Layout<1>, &[u8], &mut [u8]),
}

impl RowProgram<f32> {
    pub fn new(input: &Input) -> Result<Self> {
        Self::typed(input)
    }
}

impl<T: Element> RowProgram<T> {
    pub fn typed(input: &Input) -> Result<RowProgram<T, T>> {
        input.elements()?;
        Ok(RowProgram {
            value: Value::input(input, T::CODE),
            output: PhantomData,
        })
    }
}

impl<I: Element> RowProgram<f32, I> {
    pub fn project(&self, weights: &Linear) -> Result<Self> {
        if self.value.width != weights.widths().0 {
            return Err(Error::Invalid("projection input width differs from row"));
        }
        Ok(self.stage(Stage::Project(weights.clone())))
    }

    pub fn unary(&self, op: Unary) -> Self {
        self.point(Op::Unary(op))
    }

    /// Scan each row across its columns, with the same semantics as `TensorView::scan_axis_into`.
    pub fn scan(&self, op: Scan, reverse: bool, inclusive: bool) -> Self {
        self.stage(Stage::Scan {
            width: self.value.width,
            op,
            reverse,
            inclusive,
        })
    }

    pub fn reduce(&self, op: crate::Reduce) -> Self {
        self.stage(Stage::Reduce(self.value.width, Reduction::Float(op)))
    }

    /// Count nonzero columns, including NaNs and excluding either signed zero.
    pub fn count_nonzero(&self) -> RowProgram<u32, I> {
        self.stage(Stage::Reduce(self.value.width, Reduction::CountNonzero))
    }

    /// Median of each row, averaging the middle pair for even widths. NaNs propagate.
    pub fn median(&self) -> Result<Self> {
        Ok(self
            .sort(false)?
            .stage(Stage::Reduce(self.value.width, Reduction::SortedMedian)))
    }

    /// First differences between adjacent columns. Prepared rows must remain nonempty.
    pub fn diff(&self) -> Result<Self> {
        let width = self.value.width;
        let row = Layout::contiguous([width])?;
        let left = self.copy(row.narrow(0, 0, width - 1)?)?;
        self.copy(row.narrow(0, 1, width - 1)?)?
            .binary(Binary::Sub, &left)
    }

    /// Column of the first minimum, or of the first NaN if present.
    pub fn argmin(&self) -> RowProgram<u32, I> {
        self.stage(Stage::Reduce(self.value.width, Reduction::ArgMin))
    }

    /// Column of the first maximum, or of the first NaN if present.
    pub fn argmax(&self) -> RowProgram<u32, I> {
        self.stage(Stage::Reduce(self.value.width, Reduction::ArgMax))
    }

    pub fn softmax(&self) -> Result<Self> {
        let e = self
            .binary(Binary::Sub, &self.reduce(crate::Reduce::Maximum))?
            .unary(Unary::Exp);
        e.binary(Binary::Div, &e.reduce(crate::Reduce::Sum))
    }

    /// Normalize contiguous, non-overlapping groups of `group_width` columns.
    /// RMS and centered normalization add `eps` before taking the square root;
    /// L2 divides by `max(length, eps)`. Multiply and add afterwards for affine weights.
    pub fn normalize(&self, kind: crate::Norm, group_width: usize, eps: f32) -> Result<Self> {
        if group_width == 0
            || !self.value.width.is_multiple_of(group_width)
            || !(eps.is_finite() && eps > 0.)
        {
            return Err(Error::Invalid(
                "invalid normalization group width or epsilon",
            ));
        }
        Ok(self.stage(Stage::Normalize {
            width: self.value.width,
            group: group_width,
            kind,
            eps,
        }))
    }

    pub fn nan_to_num(&self, nan: f32, posinf: f32, neginf: f32) -> Self {
        self.point(Op::NanToNum([nan, posinf, neginf]))
    }

    pub fn leaky_relu(&self, slope: f32) -> Self {
        self.point(Op::LeakyRelu(slope))
    }

    /// Apply xIELU with learned (pre-softplus) negative and positive coefficients.
    pub fn xielu(&self, alpha_n: f32, alpha_p: f32, beta: f32, eps: f32) -> Self {
        self.point(Op::Xielu([
            beta + Unary::Softplus.apply(alpha_n),
            Unary::Softplus.apply(alpha_p),
            beta,
            eps,
        ]))
    }

    /// Cap the gate above `limit`, clip `up` to ±limit, then compute
    /// `gate * sigmoid(slope * gate) * (up + offset)`.
    pub fn clamped_swiglu(
        &self,
        up: impl Into<RowOperand<f32>>,
        limit: f32,
        slope: f32,
        offset: f32,
    ) -> Result<Self> {
        if !(limit.is_finite() && limit >= 0.) {
            return Err(Error::Invalid("invalid SwiGLU limit"));
        }
        self.with_args(Op::ClampedSwiGlu([limit, slope, offset]), [up.into()])
    }

    pub fn binary(&self, op: Binary, rhs: impl Into<RowOperand<f32>>) -> Result<Self> {
        self.with_args(Op::Binary(op), [rhs.into()])
    }

    pub fn clip(
        &self,
        min: impl Into<RowOperand<f32>>,
        max: impl Into<RowOperand<f32>>,
    ) -> Result<Self> {
        self.with_args(Op::Clip, [min.into(), max.into()])
    }

    pub fn compare(
        &self,
        op: Comparison,
        rhs: impl Into<RowOperand<f32>>,
    ) -> Result<RowProgram<u8, I>> {
        self.with_args(Op::Compare(op), [rhs.into()])
    }

    /// For finite inputs, compare `abs(a - b) <= atol + rtol * abs(b)` with FP32
    /// rounding at each operation, including subnormals. Equal infinities match;
    /// two NaNs match only with `equal_nan`.
    pub fn is_close(
        &self,
        rhs: impl Into<RowOperand<f32>>,
        rtol: f32,
        atol: f32,
        equal_nan: bool,
    ) -> Result<RowProgram<u8, I>> {
        if !(rtol.is_finite() && atol.is_finite() && rtol >= 0. && atol >= 0.) {
            return Err(Error::Invalid("tolerances must be finite and nonnegative"));
        }
        self.with_args(
            Op::Close([rtol, atol, u8::from(equal_nan) as f32]),
            [rhs.into()],
        )
    }

    pub fn classify(&self, op: Classify) -> RowProgram<u8, I> {
        self.point(Op::Classify(op))
    }
}

impl<I: Element> RowProgram<u8, I> {
    pub fn all(&self) -> Self {
        self.stage(Stage::Reduce(self.value.width, Reduction::All))
    }

    pub fn any(&self) -> Self {
        self.stage(Stage::Reduce(self.value.width, Reduction::Any))
    }

    pub fn logical(&self, op: Logical, rhs: impl Into<RowOperand<u8>>) -> Result<Self> {
        self.with_args(Op::Logical(op), [rhs.into()])
    }

    pub fn logical_not(&self) -> Self {
        self.point(Op::Not)
    }

    /// Copy `yes` for a nonzero mask byte or `no` for zero, preserving the selected bits.
    pub fn select<U: Element>(
        &self,
        yes: impl Into<RowOperand<U>>,
        no: impl Into<RowOperand<U>>,
    ) -> Result<RowProgram<U, I>> {
        self.with_args(Op::Select(U::CODE), [yes.into(), no.into()])
    }
}

impl<I: Element> RowProgram<u32, I> {
    pub fn bitwise(&self, op: Bitwise, rhs: impl Into<RowOperand<u32>>) -> Result<Self> {
        self.with_args(Op::Bitwise(op), [rhs.into()])
    }

    pub fn bitwise_not(&self) -> Self {
        self.point(Op::Invert)
    }
}

impl<T: Element, I: Element> RowProgram<T, I> {
    fn with_args<A: Element, U: Element, const N: usize>(
        &self,
        op: Op,
        operands: [RowOperand<A>; N],
    ) -> Result<RowProgram<U, I>> {
        let mut inputs = self.value.inputs.clone();
        let mut refs = [Some(self.value.node.clone()), None, None];
        let mut args = [Arg::NONE; 2];
        for (i, operand) in operands.into_iter().enumerate() {
            if operand.0.width != 1 && operand.0.width != self.value.width {
                return Err(Error::Invalid(
                    "row operand cannot broadcast to stage shape",
                ));
            }
            args[i] = Arg {
                slot: u32::MAX,
                row: operand.bind(&mut inputs)?,
                col: u32::from(operand.0.width != 1),
            };
            refs[i + 1] = Some(operand.0.node);
        }
        let [b, c] = args;
        Ok(RowProgram {
            value: Value::apply(
                Stage::Point(Point {
                    op,
                    width: self.value.width,
                    b,
                    c,
                }),
                refs,
                inputs,
            ),
            output: PhantomData,
        })
    }

    fn point<U: Element>(&self, op: Op) -> RowProgram<U, I> {
        self.stage(Stage::Point(Point {
            op,
            width: self.value.width,
            b: Arg::NONE,
            c: Arg::NONE,
        }))
    }

    fn stage<U: Element>(&self, stage: Stage) -> RowProgram<U, I> {
        RowProgram {
            value: Value::apply(
                stage,
                [Some(self.value.node.clone()), None, None],
                self.value.inputs.clone(),
            ),
            output: PhantomData,
        }
    }

    /// Materialize the same checked view of each input row.
    pub fn copy(&self, row: Layout<1>) -> Result<Self> {
        if row.data != self.value.width || row.numel() == 0 {
            return Err(Error::Invalid(
                "row copy needs a nonempty view of the input width",
            ));
        }
        let mut copy = self.map::<T>(row);
        copy.value.index_bound = self.value.index_bound;
        Ok(copy)
    }

    pub fn cast<U: Element>(&self) -> RowProgram<U, I> {
        let row = Layout::row_major(self.value.width, [self.value.width]);
        self.map::<U>(row)
    }

    fn map<U: Element>(&self, row: Layout<1>) -> RowProgram<U, I> {
        self.stage(Stage::Copy(CopyRow {
            row,
            #[cfg(any(tensil_metal, tensil_cuda))]
            from: T::CODE,
            to: U::CODE,
            scalar: copy_rows::<T, U>,
        }))
    }

    /// Prepare all stages and reserve their intermediate storage before the first run.
    /// `limit` is the maximum scratch size in bytes for this program, excluding I/O and weights.
    pub fn prepare(&self, ws: &mut Workspace, limit: usize) -> Result<RowPlan<T, I>> {
        Ok(RowPlan(
            PreparedRows::new(std::slice::from_ref(&self.value), Arc::new(()), ws, limit)?,
            PhantomData,
        ))
    }
}

/// The computed rows a caller wants from one evaluation. Shared producers run once.
#[derive(Default)]
pub struct RowOutputs {
    values: Vec<Value>,
    id: Arc<()>,
}

impl RowOutputs {
    pub fn new() -> Self {
        Self::default()
    }

    /// Request a result and keep its typed handle for binding destination buffers.
    #[must_use = "keep the handle to bind this output"]
    pub fn add<T: Element, I: Element>(&mut self, row: &RowProgram<T, I>) -> RowOutput<T> {
        let index = self.values.len();
        self.values.push(row.value.clone());
        RowOutput(self.id.clone(), index, PhantomData)
    }

    /// Reserve scratch for distinct computed results with the same row range.
    pub fn prepare(self, ws: &mut Workspace, limit: usize) -> Result<PreparedRows> {
        PreparedRows::new(&self.values, self.id, ws, limit)
    }
}

impl PreparedRows {
    fn new(outputs: &[Value], id: Arc<()>, ws: &mut Workspace, limit: usize) -> Result<Self> {
        let (first, rest) = outputs
            .split_first()
            .ok_or(Error::Invalid("no row outputs"))?;
        let mut inputs = first.inputs.clone();
        for row in rest {
            row.merge_inputs(&mut inputs, false)?;
        }
        let (steps, scratch) = Value::schedule(outputs, &inputs, limit)?;
        #[cfg(any(tensil_cuda, tensil_metal))]
        let checked_index = steps.iter().any(|(s, _, _)| match s {
            Stage::Index(p) => p.op <= 5,
            Stage::Indexed(_, p) => p.checked != 0,
            _ => false,
        });
        #[cfg(any(tensil_cuda, tensil_metal))]
        let max_rows = *inputs[0].0.rows.end();
        let backend = match &ws.0 {
            Queue::Scalar => Batch::Scalar(steps.into()),
            #[cfg(tensil_metal)]
            Queue::Metal(_) => {
                use crate::metal;
                let stages: Result<Vec<_>> = steps
                    .iter()
                    .map(|(s, src, dst)| {
                        Ok((
                            match s {
                                Stage::Copy(c) => {
                                    metal::Stage::Copy(c.native(max_rows)?, c.row.numel() as u32)
                                }
                                Stage::Project(w) => metal::Stage::Projection(metal::Plan::new(
                                    w,
                                    &inputs[0].0.rows,
                                    false,
                                )?),
                                Stage::Indexed(w, s) => {
                                    metal::Stage::Indexed(metal::BankPlan::new(w, *s)?)
                                }
                                Stage::Point(p) => {
                                    metal::Stage::Point(metal::PointPlan::new(p.spec())?)
                                }
                                Stage::Scan {
                                    width,
                                    op,
                                    reverse,
                                    inclusive,
                                } => metal::Stage::Scan(metal::ScanPlan::new(
                                    *width as u32,
                                    *op,
                                    *reverse,
                                    *inclusive,
                                )?),
                                Stage::Reduce(w, op) => metal::Stage::Scan(
                                    metal::ScanPlan::reduce(*w as u32, op.opcode())?,
                                ),
                                Stage::Argsort(w, desc) => {
                                    metal::Stage::Scan(metal::ScanPlan::argsort(*w as u32, *desc)?)
                                }
                                Stage::Index(spec) => {
                                    metal::Stage::Index(metal::IndexPlan::new(*spec)?)
                                }
                                Stage::Unique {
                                    width,
                                    capacity,
                                    fill,
                                    count,
                                } => metal::Stage::Scan(metal::ScanPlan::unique(
                                    *width as u32,
                                    *capacity,
                                    *fill,
                                    *count,
                                )?),
                                Stage::Normalize {
                                    width,
                                    group,
                                    kind,
                                    eps,
                                } => metal::Stage::Scan(metal::ScanPlan::normalize(
                                    *width as u32,
                                    *group as u32,
                                    *kind as u32,
                                    *eps,
                                )?),
                            },
                            *src,
                            *dst,
                        ))
                    })
                    .collect();
                Batch::Metal(metal::Batch::new(stages?))
            }
            #[cfg(tensil_cuda)]
            Queue::Cuda(_) => {
                use crate::cuda;
                let stages: Result<Box<[_]>> = steps
                    .iter()
                    .map(|(s, src, dst)| {
                        Ok((
                            match s {
                                Stage::Copy(c) => {
                                    cuda::BatchStep::Copy(c.native(max_rows)?, c.row.numel() as u32)
                                }
                                Stage::Project(w) => {
                                    cuda::BatchStep::Projection(cuda::Plan::new(w)?)
                                }
                                Stage::Indexed(w, s) => {
                                    cuda::BatchStep::Indexed(cuda::BankPlan::new(w, *s)?)
                                }
                                Stage::Point(p) => {
                                    cuda::BatchStep::Point(cuda::PointPlan::new(p.spec())?)
                                }
                                Stage::Scan {
                                    width,
                                    op,
                                    reverse,
                                    inclusive,
                                } => cuda::BatchStep::Scan(cuda::ScanPlan::new(
                                    *width as u32,
                                    *op,
                                    *reverse,
                                    *inclusive,
                                )?),
                                Stage::Reduce(w, op) => cuda::BatchStep::Scan(
                                    cuda::ScanPlan::reduce(*w as u32, op.opcode())?,
                                ),
                                Stage::Argsort(w, desc) => cuda::BatchStep::Scan(
                                    cuda::ScanPlan::argsort(*w as u32, *desc)?,
                                ),
                                Stage::Index(spec) => {
                                    cuda::BatchStep::Index(cuda::IndexPlan::new(*spec)?)
                                }
                                Stage::Unique {
                                    width,
                                    capacity,
                                    fill,
                                    count,
                                } => cuda::BatchStep::Scan(cuda::ScanPlan::unique(
                                    *width as u32,
                                    *capacity,
                                    *fill,
                                    *count,
                                )?),
                                Stage::Normalize {
                                    width,
                                    group,
                                    kind,
                                    eps,
                                } => cuda::BatchStep::Scan(cuda::ScanPlan::normalize(
                                    *width as u32,
                                    *group as u32,
                                    *kind as u32,
                                    *eps,
                                )?),
                            },
                            *src,
                            *dst,
                        ))
                    })
                    .collect();
                Batch::Cuda(stages?)
            }
        };
        let plan = Self {
            backend,
            inputs,
            id,
            widths: outputs.iter().map(|v| v.width).collect(),
            scratch,
            #[cfg(any(tensil_cuda, tensil_metal))]
            checked_index,
        };
        plan.reserve_workspace(ws)?;
        Ok(plan)
    }
}

#[cfg(tensil_cuda)]
use crate::cuda::CopyPlan;
#[cfg(tensil_metal)]
use crate::metal::CopyPlan;

#[cfg(any(tensil_cuda, tensil_metal))]
impl CopyRow {
    fn native(&self, rows: usize) -> Result<CopyPlan> {
        CopyPlan::new(
            &[rows as u32, self.row.numel() as u32],
            &[self.row.data as i64, self.row.strides[0] as i64],
            self.row.offset as u64,
            self.from,
            self.to,
            u32::from(self.from != self.to),
        )
    }
}

enum Batch {
    Scalar(Box<[Step]>),
    #[cfg(tensil_metal)]
    Metal(crate::metal::Batch),
    #[cfg(tensil_cuda)]
    Cuda(Box<[(crate::cuda::BatchStep, u32, u32)]>),
}

#[derive(Clone, Copy)]
enum BoundMemory<'a> {
    Scalar(&'a [u8]),
    #[cfg(tensil_metal)]
    Metal(std::ptr::NonNull<std::ffi::c_void>),
    #[cfg(tensil_cuda)]
    Cuda(&'a dyn CudaArg),
}

#[cfg(tensil_cuda)]
trait CudaArg {
    fn allocation(&self) -> Result<&crate::cuda::Allocation>;
}

#[cfg(tensil_cuda)]
impl<T: Element> CudaArg for IoBuffer<T> {
    fn allocation(&self) -> Result<&crate::cuda::Allocation> {
        self.cuda_input(self.active)
    }
}

/// A borrowed input slot and its current values. Binding alone does not transfer data.
#[derive(Clone, Copy)]
pub struct RowBinding<'a> {
    id: u64,
    dtype: u32,
    active: usize,
    capacity: usize,
    memory: BoundMemory<'a>,
}

impl Input {
    pub fn bind_arg<'a, T: Element>(&self, data: &'a IoBuffer<T>) -> RowBinding<'a> {
        let memory = match &data.memory {
            Memory::Scalar(x) => {
                let slice = &x[..data.active];
                // Element has no padding; the borrow covers only initialized input bytes.
                BoundMemory::Scalar(unsafe {
                    std::slice::from_raw_parts(slice.as_ptr().cast(), size_of_val(slice))
                })
            }
            #[cfg(tensil_metal)]
            Memory::Metal(x) => BoundMemory::Metal(x.handle()),
            #[cfg(tensil_cuda)]
            Memory::Cuda { .. } => BoundMemory::Cuda(data),
        };
        RowBinding {
            id: self.id,
            dtype: T::CODE,
            active: data.active,
            capacity: data.capacity,
            memory,
        }
    }
}

pub struct RowPlan<T: Element, I: Element = f32>(PreparedRows, PhantomData<fn(I) -> T>);

/// A typed result handle. It does not retain the expression or its weights.
pub struct RowOutput<T: Element>(Arc<()>, usize, PhantomData<fn() -> T>);

impl<T: Element> RowOutput<T> {
    pub fn bind<'a>(&'a self, out: &'a mut IoBuffer<T>) -> RowDestination<'a> {
        RowDestination(&self.0, self.1, out.into())
    }
}

pub struct RowDestination<'a>(&'a Arc<()>, usize, Output<'a>);

/// Bind one destination per requested result in a stack array at the run call site.
pub struct PreparedRows {
    backend: Batch,
    inputs: Arc<Vec<(Input, u32)>>,
    id: Arc<()>,
    widths: Box<[usize]>,
    scratch: Vec<usize>,
    #[cfg(any(tensil_cuda, tensil_metal))]
    checked_index: bool,
}

impl PreparedRows {
    pub fn reserve_workspace(&self, ws: &mut Workspace) -> Result<()> {
        match (&self.backend, &mut ws.0) {
            (Batch::Scalar(_), Queue::Scalar) => ws.1.reserve_scalar(&self.scratch),
            #[cfg(tensil_metal)]
            (Batch::Metal(_), Queue::Metal(queue)) => {
                if self.checked_index {
                    queue.reserve_index_error()?;
                }
                ws.1.reserve_metal(&self.scratch)
            }
            #[cfg(tensil_cuda)]
            (Batch::Cuda(_), Queue::Cuda(queue)) => {
                if self.checked_index {
                    queue.reserve_index_status()?;
                }
                ws.1.reserve_cuda(&self.scratch)
            }
            #[cfg(any(tensil_metal, tensil_cuda))]
            _ => Err(Error::Invalid("row plan and workspace backends differ")),
        }
    }
}

impl<T: Element, I: Element> RowPlan<T, I> {
    /// Reserve this plan's scratch in another workspace on the same backend.
    pub fn reserve_workspace(&self, ws: &mut Workspace) -> Result<()> {
        self.0.reserve_workspace(ws)
    }

    /// Reserve the input at the declared maximum batch and fill only active rows.
    /// The output needs room for the active rows only. Validation preserves its previous
    /// value; a failed device dispatch leaves it empty.
    pub fn run_into(
        &self,
        ws: &mut Workspace,
        input: &IoBuffer<I>,
        out: &mut IoBuffer<T>,
    ) -> Result<()> {
        self.run_bound_into(ws, [self.0.inputs[0].0.bind_arg(input)], out)
    }

    /// Bind each distinct input once, in any order, with capacity for its declared maximum.
    /// A singleton side-input axis broadcasts to the corresponding axis of the current stage.
    pub fn run_bound_into<const N: usize>(
        &self,
        ws: &mut Workspace,
        args: [RowBinding<'_>; N],
        out: &mut IoBuffer<T>,
    ) -> Result<()> {
        self.0.run(ws, args, [out.into()])
    }
}

impl PreparedRows {
    /// Bind every input and output once, in any order. Validation preserves every output;
    /// a failed dispatch leaves all outputs empty.
    pub fn run_bound_into<const N: usize, const O: usize>(
        &self,
        ws: &mut Workspace,
        args: [RowBinding<'_>; N],
        outputs: [RowDestination<'_>; O],
    ) -> Result<()> {
        if O != self.widths.len() {
            return Err(Error::Invalid("wrong row output count"));
        }
        let mut slots: [_; O] = std::array::from_fn(|_| None);
        for RowDestination(owner, i, out) in outputs {
            if !Arc::ptr_eq(owner, &self.id) || slots[i].replace(out).is_some() {
                return Err(Error::Invalid("invalid row output binding"));
            }
        }
        self.run(ws, args, slots.map(Option::unwrap))
    }
}

struct Output<'a> {
    memory: OutputMemory<'a>,
    capacity: usize,
    active: &'a mut usize,
}

enum OutputMemory<'a> {
    Scalar(&'a mut [u8]),
    #[cfg(tensil_metal)]
    Metal(std::ptr::NonNull<std::ffi::c_void>),
    #[cfg(tensil_cuda)]
    Cuda(
        &'a mut crate::cuda::Allocation,
        &'a std::cell::Cell<crate::storage::Current>,
    ),
}

impl<'a, T: Element> From<&'a mut IoBuffer<T>> for Output<'a> {
    fn from(out: &'a mut IoBuffer<T>) -> Self {
        let memory = match &mut out.memory {
            Memory::Scalar(y) => OutputMemory::Scalar(bytes_mut(y)),
            #[cfg(tensil_metal)]
            Memory::Metal(y) => OutputMemory::Metal(y.handle()),
            #[cfg(tensil_cuda)]
            Memory::Cuda {
                allocation,
                current,
                ..
            } => OutputMemory::Cuda(allocation, current),
        };
        Self {
            memory,
            capacity: out.capacity,
            active: &mut out.active,
        }
    }
}

impl PreparedRows {
    fn run<const N: usize, const O: usize>(
        &self,
        ws: &mut Workspace,
        mut args: [RowBinding<'_>; N],
        mut outputs: [Output<'_>; O],
    ) -> Result<()> {
        if N != self.inputs.len() {
            return Err(Error::Invalid("wrong row input count"));
        }
        let mut rows = 0;
        for (i, (slot, dtype)) in self.inputs.iter().enumerate() {
            let j = args[i..]
                .iter()
                .position(|a| a.id == slot.id)
                .ok_or(Error::Invalid("missing row input slot"))?;
            args.swap(i, i + j);
            let a = args[i];
            if a.dtype != *dtype {
                return Err(Error::Invalid("row input element type differs"));
            }
            if !a.active.is_multiple_of(slot.width) {
                return Err(Error::Invalid("partial input row"));
            }
            let n = a.active / slot.width;
            if !slot.rows.contains(&n) {
                return Err(Error::Rows {
                    rows: n,
                    min: *slot.rows.start(),
                    max: *slot.rows.end(),
                });
            }
            if i == 0 {
                rows = n;
            } else if slot.rows != (1..=1) && n != rows {
                return Err(Error::Invalid("active input rows differ"));
            }
            let max = *slot.rows.end() * slot.width;
            if a.capacity < max {
                return Err(Error::Capacity {
                    needed: max,
                    available: a.capacity,
                });
            }
            match (&ws.0, a.memory) {
                (Queue::Scalar, BoundMemory::Scalar(_)) => (),
                #[cfg(tensil_metal)]
                (Queue::Metal(_), BoundMemory::Metal(_)) => (),
                #[cfg(tensil_cuda)]
                (Queue::Cuda(_), BoundMemory::Cuda(_)) => (),
                #[cfg(any(tensil_cuda, tensil_metal))]
                _ => return Err(Error::Invalid("row input and workspace backends differ")),
            }
        }
        let lengths: [_; O] = std::array::from_fn(|i| rows * self.widths[i]);
        for (out, len) in outputs.iter().zip(lengths) {
            if len > out.capacity {
                return Err(Error::Capacity {
                    needed: len,
                    available: out.capacity,
                });
            }
            match (&ws.0, &out.memory) {
                (Queue::Scalar, OutputMemory::Scalar(_)) => (),
                #[cfg(tensil_metal)]
                (Queue::Metal(_), OutputMemory::Metal(_)) => (),
                #[cfg(tensil_cuda)]
                (Queue::Cuda(_), OutputMemory::Cuda(..)) => (),
                #[cfg(any(tensil_cuda, tensil_metal))]
                _ => {
                    return Err(Error::Invalid(
                        "row plan, workspace and I/O backends differ",
                    ))
                }
            }
        }
        match (&self.backend, &mut ws.0) {
            (Batch::Scalar(stages), Queue::Scalar) => {
                let scratch = ws.1.scalar_slots(&self.scratch)?;
                let args = args.map(|a| match a.memory {
                    BoundMemory::Scalar(x) => x,
                    #[cfg(any(tensil_cuda, tensil_metal))]
                    _ => unreachable!(),
                });
                let mut dests = outputs.each_mut().map(|out| {
                    *out.active = 0;
                    match &mut out.memory {
                        OutputMemory::Scalar(y) => &mut **y,
                        #[cfg(any(tensil_cuda, tensil_metal))]
                        _ => unreachable!(),
                    }
                });
                run_scalar(stages, rows, &args, &mut dests, scratch)?;
            }
            #[cfg(tensil_metal)]
            (Batch::Metal(batch), Queue::Metal(queue)) => {
                let scratch = ws.1.metal_handles(&self.scratch)?;
                let parts = queue.batch_parts(self.checked_index)?;
                let args = args.map(|a| match a.memory {
                    BoundMemory::Metal(x) => x,
                    _ => unreachable!(),
                });
                let dests = outputs.each_mut().map(|out| {
                    *out.active = 0;
                    let OutputMemory::Metal(y) = out.memory else {
                        unreachable!()
                    };
                    y
                });
                // Preparation checked every stage at max_rows; scratch and I/O stay borrowed through completion.
                unsafe { batch.run(parts, &dests, scratch, rows as u32, &args) }?;
            }
            #[cfg(tensil_cuda)]
            (Batch::Cuda(batch), Queue::Cuda(queue)) => {
                let scratch = ws.1.cuda_scratch(&self.scratch)?;
                let status = queue.index_status(self.checked_index)?;
                let buffers = args.map(|a| match a.memory {
                    BoundMemory::Cuda(x) => x,
                    _ => unreachable!(),
                });
                let mut args = [buffers[0].allocation()?; N];
                for i in 1..N {
                    args[i] = buffers[i].allocation()?;
                }
                let mut dests = outputs.each_mut().map(|out| {
                    *out.active = 0;
                    let OutputMemory::Cuda(y, current) = &mut out.memory else {
                        unreachable!()
                    };
                    current.set(crate::storage::Current::Device);
                    &mut **y
                });
                crate::cuda::run_batch(
                    queue,
                    batch,
                    scratch,
                    &mut dests,
                    rows as u32,
                    &args,
                    status,
                )?;
            }
            #[cfg(any(tensil_metal, tensil_cuda))]
            _ => {
                return Err(Error::Invalid(
                    "row plan, workspace and I/O backends differ",
                ))
            }
        }
        for (out, len) in outputs.into_iter().zip(lengths) {
            *out.active = len;
        }
        Ok(())
    }
}

fn bytes_mut<T: Element>(values: &mut [T]) -> &mut [u8] {
    // Element has no padding and every bit pattern is valid.
    unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast(), size_of_val(values)) }
}

fn run_scalar(
    stages: &[Step],
    rows: usize,
    args: &[&[u8]],
    outputs: &mut [&mut [u8]],
    scratch: &mut [Vec<f32>],
) -> Result<()> {
    let scratch_start = args.len() + outputs.len();
    for (stage, src, dst) in stages {
        let d = *dst as usize;
        let (a, b, lo, hi, dest) = if d < scratch_start {
            let (a, rest) = outputs.split_at_mut(d - args.len());
            let (y, b) = rest.split_first_mut().unwrap();
            (&a[..], &b[..], &scratch[..], &[][..], &mut **y)
        } else {
            let (lo, rest) = scratch.split_at_mut(d - scratch_start);
            let (y, hi) = rest.split_first_mut().unwrap();
            (&outputs[..], &[][..], &lo[..], &hi[..], bytes_mut(y))
        };
        let read = |slot: u32| {
            let s = slot as usize;
            if s < args.len() {
                return args[s];
            }
            if s < scratch_start {
                let i = s - args.len();
                return if i < a.len() {
                    &*a[i]
                } else {
                    &*b[i - a.len() - 1]
                };
            }
            let i = s - scratch_start;
            let data = if i < lo.len() {
                &lo[i]
            } else {
                &hi[i - lo.len() - 1]
            };
            // All scratch consists of initialized FP32 words, including byte-mask padding.
            unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), data.len() * 4) }
        };
        let (width, size) = stage.output_spec();
        let dest = &mut dest[..rows * width * size];
        stage.scalar(read(*src), dest, read)?;
    }
    Ok(())
}

fn copy_rows<T: Element, U: Element>(layout: Layout<1>, src: &[u8], dst: &mut [u8]) {
    let src = elements::<T>(src);
    let dst = elements_mut::<U>(dst);
    for (row, out) in src
        .chunks_exact(layout.data)
        .zip(dst.chunks_exact_mut(layout.numel()))
    {
        let view = layout.bind(row).unwrap();
        for (col, y) in out.iter_mut().enumerate() {
            let x = view[[col]];
            *y = if T::CODE == U::CODE {
                U::raw(x.bits())
            } else {
                U::cast(x)
            };
        }
    }
}

pub(crate) fn elements<T: Element>(bytes: &[u8]) -> &[T] {
    // Element is sealed to padding-free primitives accepting all bit patterns.
    let (head, data, tail) = unsafe { bytes.align_to::<T>() };
    assert!(head.is_empty() && tail.is_empty());
    data
}

pub(crate) fn elements_mut<T: Element>(bytes: &mut [u8]) -> &mut [T] {
    // All Element bit patterns are valid in either direction.
    let (head, data, tail) = unsafe { bytes.align_to_mut::<T>() };
    assert!(head.is_empty() && tail.is_empty());
    data
}

impl Stage {
    fn output_spec(&self) -> (usize, usize) {
        match self {
            Self::Copy(c) => (c.row.numel(), [4, 4, 4, 2, 1][c.to as usize]),
            Self::Project(layer) => (layer.widths().1, size_of::<f32>()),
            Self::Indexed(_, s) => ((s.routes * s.outputs) as usize, size_of::<f32>()),
            Self::Point(p) => (p.width, p.element_size()),
            Self::Scan { width, .. } => (*width, size_of::<f32>()),
            Self::Argsort(width, _) | Self::Normalize { width, .. } => (*width, 4),
            Self::Index(spec) => (spec.output_width(), spec.size as usize),
            Self::Unique {
                capacity, count, ..
            } => (if *count { 1 } else { *capacity as usize }, 4),
            Self::Reduce(_, op) => (
                1,
                if matches!(op, Reduction::All | Reduction::Any) {
                    1
                } else {
                    4
                },
            ),
        }
    }

    fn scalar<'a>(
        &self,
        input: &[u8],
        out: &mut [u8],
        read: impl Fn(u32) -> &'a [u8],
    ) -> Result<()> {
        match self {
            Self::Copy(c) => (c.scalar)(c.row, input, out),
            Self::Point(p) => p.scalar(input, out, |a| read(a.slot)),
            Self::Indexed(w, s) => {
                s.scalar(w, elements(input), elements(read(s.ids)), elements_mut(out))?
            }
            Self::Reduce(width, op) => op.rows(*width, input, out),
            Self::Argsort(width, desc) => index::argsort(*width, *desc, input, out),
            Self::Index(spec) => spec.scalar(input, out, read)?,
            Self::Unique {
                width,
                capacity,
                fill,
                count,
            } => index::unique(*width, *capacity, *fill, *count, input, out),
            Self::Normalize {
                group, kind, eps, ..
            } => {
                for (x, y) in elements::<f32>(input)
                    .chunks_exact(*group)
                    .zip(elements_mut::<f32>(out).chunks_exact_mut(*group))
                {
                    kind.apply(x, *eps, y);
                }
            }
            Self::Scan {
                width,
                op,
                reverse,
                inclusive,
            } => {
                let x = elements::<f32>(&input[..out.len()]);
                TensorView::row_major(x, [x.len() / width, *width])
                    .scan_axis_into(1, *op, *reverse, *inclusive, elements_mut::<f32>(out))
                    .unwrap();
            }
            Self::Project(layer) => {
                let (k, m) = layer.widths();
                for (x, y) in elements::<f32>(input)
                    .chunks_exact(k)
                    .zip(elements_mut::<f32>(out).chunks_exact_mut(m))
                {
                    layer.project(x, y);
                }
            }
        }
        Ok(())
    }
}
