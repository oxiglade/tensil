use crate::pointwise::{Arg, Op, Point};
use crate::{
    Binary, Bitwise, Classify, Comparison, Element, Error, IoBuffer, Layout, Linear, Logical,
    Memory, Queue, Result, RowInput as Input, Scan, TensorView, Unary, Workspace,
};
use std::marker::PhantomData;
use std::sync::Arc;
mod bank;
mod graph;
mod index;
pub(crate) mod shape;
use crate::reduce::Reduction;
pub(crate) use bank::BankSpec;
use graph::{ConstantData, Extent, Step, Value};
pub(crate) use index::IndexSpec;
pub use index::Scatter;
use shape::{Append, Dim, Geometry, Layouts};

pub(crate) const CHECKED_INDEX_ERROR: Error = Error::Invalid("row index out of bounds");

pub struct RowProgram<T: Element = f32, I: Element = f32> {
    value: Value,
    output: PhantomData<fn(I) -> T>,
}

/// A named input or a computed row of the requested element type.
pub struct RowOperand<T: Element>(Value, bool, PhantomData<T>);

impl<T: Element> RowOperand<T> {
    fn bind(&self, inputs: &mut Arc<Vec<(Input, u32)>>) -> Result<u32> {
        let Self(v, shared, _) = self;
        if !*shared && v.inputs[0].0.rows != inputs[0].0.rows {
            return Err(Error::Invalid(
                "row operand cannot broadcast to stage shape",
            ));
        }
        v.merge_inputs(inputs)?;
        Ok(if *shared { 0 } else { v.width as u32 })
    }
}

impl Value {
    fn merge_inputs(&self, inputs: &mut Arc<Vec<(Input, u32)>>) -> Result<()> {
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
    Append(Append, Arc<()>),
    RelativeBias,
    View(usize),
    Concat(usize, [u32; 2]),
    Matmul(u32),
    Conv2d(crate::conv::ConvSpec, u32),
    Copy(CopyRow),
    Project(Linear),
    Embedding(Linear, bool),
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
        Ok(RowProgram::flat_value(Value::input(input, T::CODE)))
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
        Ok(RowProgram::flat_value(Value::apply(
            Stage::Point(Point {
                op,
                width: self.value.width,
                b,
                c,
            }),
            refs,
            inputs,
        )))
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
        RowProgram::flat_value(Value::apply(
            stage,
            [Some(self.value.node.clone()), None, None],
            self.value.inputs.clone(),
        ))
    }

    fn flat_value(value: Value) -> Self {
        Self {
            value,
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
    /// Here `usize::MAX` means unrestricted planning, unlike an explicit
    /// `Outputs::with_scratch_limit(usize::MAX)` cap.
    pub fn prepare(&self, ws: &mut Workspace, limit: usize) -> Result<RowPlan<T, I>> {
        Ok(RowPlan(
            PreparedRows::new(
                std::slice::from_ref(&self.value),
                Arc::new(()),
                ws,
                (limit != usize::MAX).then_some(limit),
            )?,
            PhantomData,
        ))
    }
}

/// The computed rows a caller wants from one evaluation. Shared producers run once.
#[derive(Default)]
pub struct RowOutputs {
    values: Vec<(Value, usize)>,
    id: Arc<()>,
    scratch_limit: Option<usize>,
}

pub trait Requested<T: Element, const R: usize> {
    #[doc(hidden)]
    fn register(&self, outputs: &mut RowOutputs) -> RowOutput<R, T>;
}

impl<T: Element, I: Element> Requested<T, 1> for RowProgram<T, I> {
    fn register(&self, outputs: &mut RowOutputs) -> RowOutput<1, T> {
        outputs.register(&self.value)
    }
}

impl<T: Element, const R: usize> Requested<T, R> for shape::Tensor<R, T> {
    fn register(&self, outputs: &mut RowOutputs) -> RowOutput<R, T> {
        outputs.register(&self.value)
    }
}

impl RowOutputs {
    pub fn new() -> Self {
        Self::default()
    }

    /// Request a result and keep its typed handle for binding destination buffers.
    #[must_use = "keep the handle to bind this output"]
    pub fn request<T: Element, const R: usize>(
        &mut self,
        value: &impl Requested<T, R>,
    ) -> RowOutput<R, T> {
        value.register(self)
    }

    fn register<T: Element, const R: usize>(&mut self, value: &Value) -> RowOutput<R, T> {
        let index = self.values.len();
        self.values.push((value.clone(), size_of::<T>()));
        let max = value
            .dims
            .as_ref()
            .map(|s| s.iter().map(|d| d.max()).product())
            .or_else(|| value.inputs[0].0.rows.end().checked_mul(value.width));
        RowOutput(self.id.clone(), index, max, PhantomData)
    }

    /// Limit this plan's intermediate storage in bytes, excluding I/O and weights.
    /// Preparation may choose a smaller plan or return `Error::Capacity`. Zero allows
    /// no scratch. Any limit, including `usize::MAX`, excludes CUDA routes whose
    /// scratch the planner cannot account for. Omit the limit for unrestricted planning.
    #[must_use]
    pub fn with_scratch_limit(mut self, bytes: usize) -> Self {
        self.scratch_limit = Some(bytes);
        self
    }

    /// Prepare all requested results with a dedicated execution workspace.
    /// To queue dependent Metal plans without a wait between them, use
    /// `prepare` and run the plans on the same workspace.
    pub fn prepare_in(self, mut ws: Workspace) -> Result<RowExecution> {
        Ok(RowExecution(self.prepare(&mut ws)?, ws))
    }

    /// Reserve scratch for distinct computed results.
    pub fn prepare(self, ws: &mut Workspace) -> Result<PreparedRows> {
        let mut outputs = Vec::with_capacity(self.values.len());
        for (i, (value, bytes)) in self.values.iter().enumerate() {
            let mut copy = matches!(
                *value.node,
                graph::Node::Input(_) | graph::Node::Constant(_)
            );
            for (other, _) in &self.values[..i] {
                let same = match (&*value.node, &*other.node) {
                    (graph::Node::Input(a), graph::Node::Input(b)) => a == b,
                    _ => Arc::ptr_eq(&value.node, &other.node),
                };
                if same && value.dims == other.dims {
                    return Err(Error::Invalid("duplicate row output"));
                }
                copy |= same;
            }
            outputs.push(if let Some(dims) = value.dims.as_ref().filter(|_| copy) {
                Value::shaped(
                    Stage::View(*bytes),
                    [Some(value.node.clone()), None, None],
                    value.inputs.clone(),
                    Geometry::flat(dims),
                )
            } else {
                value.clone()
            });
        }
        PreparedRows::new(&outputs, self.id, ws, self.scratch_limit)
    }
}

impl PreparedRows {
    fn new(
        outputs: &[Value],
        id: Arc<()>,
        ws: &mut Workspace,
        limit: Option<usize>,
    ) -> Result<Self> {
        let (first, rest) = outputs
            .split_first()
            .ok_or(Error::Invalid("no row outputs"))?;
        let mut inputs = first.inputs.clone();
        for row in rest {
            row.merge_inputs(&mut inputs)?;
        }
        #[cfg(tensil_metal)]
        if ws.4 == crate::WorkingPrecision::Bf16Inputs
            && !crate::metal::tensil_metal_bf16_inputs_available()
        {
            return Err(Error::Unsupported(
                "BF16-input kernels are unavailable or failed their load checks",
            ));
        }
        let graph::Schedule {
            #[cfg(tensil_cuda)]
            softmax,
            #[cfg(tensil_cuda)]
            gated,
            constants,
            #[cfg(tensil_metal)]
            prefill,
            #[cfg(tensil_metal)]
            post_bias,
            #[cfg(tensil_metal)]
            rms_gain,
            #[cfg(tensil_metal)]
            residual,
            #[cfg(tensil_metal)]
            gate_up,
            #[cfg(tensil_metal)]
            joined,
            #[cfg(tensil_metal)]
            bf16_residual,
            #[cfg(tensil_metal)]
            bf16_scratch,
            #[cfg(tensil_metal)]
            p512_swiglu,
            geometry,
            steps,
            scratch,
            outputs,
            equal_rows,
        } = Value::schedule(
            outputs,
            &inputs,
            limit,
            &ws.0,
            ws.4 == crate::WorkingPrecision::Bf16Inputs,
        )?;
        #[cfg(tensil_metal)]
        let v_tags = post_bias.iter().any(|&(i, skip)| {
            if skip & !8 != 1 || ws.4 == crate::WorkingPrecision::Bf16Inputs {
                return false;
            }
            let end = i + 1;
            let (Stage::Append(a, _), _, dst) = &steps[end] else {
                return false;
            };
            a.columns == 256
                && [a.chunk, a.prefix]
                    .iter()
                    .all(|d| d.min() <= 512 && d.max() >= 512)
                && prefill
                    .iter()
                    .find(|p| p.first as usize > end)
                    .is_some_and(|p| {
                        p.heads == 2
                            && p.groups == 6
                            && p.v == *dst
                            && steps[end + 1..p.first as usize].iter().all(|s| s.2 != *dst)
                    })
        });
        #[cfg(tensil_metal)]
        let mut scratch = scratch;
        let input_dim = |d: &Dim| {
            !d.is_dynamic()
                || inputs
                    .iter()
                    .any(|(slot, _)| slot.dims.as_ref().is_some_and(|dims| dims.contains(d)))
        };
        let mut appends = Vec::new();
        let first_output = inputs.len() + constants.len();
        for (i, (stage, _, dst)) in steps.iter().enumerate() {
            if let Stage::Append(a, owner) = stage {
                if !Arc::ptr_eq(owner, &id) || !input_dim(&a.chunk) {
                    return Err(Error::Invalid(
                        "append needs its bound destination and input chunk length",
                    ));
                }
                appends.push((i, *dst as usize - first_output, *a));
            }
        }
        let bound = |d: &Dim| input_dim(d) || appends.iter().any(|(_, _, a)| a.prefix == *d);
        for extent in &geometry {
            if matches!(extent, Extent::Shaped(g) if !g.out.iter().chain(&g.width).all(bound)) {
                return Err(Error::Invalid("dynamic dimension has no input binding"));
            }
        }
        #[cfg(any(tensil_cuda, tensil_metal))]
        let checks = steps.iter().enumerate().filter(|(_, (s, _, _))| match s {
            Stage::Index(p) => p.op <= 5,
            Stage::Indexed(_, p) => p.checked != 0,
            Stage::Embedding(_, checked) => *checked,
            _ => false,
        });
        #[cfg(any(tensil_cuda, tensil_metal))]
        let checked_index = checks.clone().next().is_some();
        #[cfg(tensil_metal)]
        let lookup_inputs = checks
            .map(|(i, (s, src, _))| match s {
                Stage::Embedding(w, _) if (*src as usize) < inputs.len() => {
                    Some((i, *src as usize, w.widths().1))
                }
                _ => None,
            })
            .collect();
        #[cfg(any(tensil_cuda, tensil_metal))]
        let payloads = constants.iter().map(|c| c.bytes());
        let backend = match &ws.0 {
            Queue::Scalar => Batch::Scalar(steps.into(), constants.into()),
            #[cfg(tensil_metal)]
            Queue::Metal(_) => {
                use crate::metal;
                let bf16 = ws.4 == crate::WorkingPrecision::Bf16Inputs;
                let mut split = None;
                let direct = match gate_up {
                    Some((first, words)) => {
                        metal::GateUp::new(first, scratch.len())?.map(|plan| (first, words, plan))
                    }
                    None => None,
                };
                let gate_up_plan = if let Some((first, words, plan)) = direct {
                    let (Stage::Project(g), Stage::Project(u)) =
                        (&steps[first].0, &steps[first + 2].0)
                    else {
                        unreachable!()
                    };
                    metal::Plan::gate_up(g, u, &geometry[first].rows(&inputs), bf16)?.map(
                        |[g, u]| {
                            split = Some((first, Some(g), Some(u)));
                            scratch.push(words);
                            plan
                        },
                    )
                } else {
                    None
                };
                // Without the gate/up plan, its BF16 readers and SwiGLU writer fall back to FP32.
                let bf16_scratch = if gate_up.is_some() && gate_up_plan.is_none() {
                    Default::default()
                } else {
                    bf16_scratch
                };
                let joined: Vec<_> = if joined.0.is_empty() {
                    Vec::new()
                } else {
                    scratch.push(joined.1);
                    let scratch = scratch.len() - 1;
                    joined
                        .0
                        .into_iter()
                        .map(|[first, second, third]| metal::Joined {
                            first,
                            second,
                            third,
                            scratch,
                        })
                        .collect()
                };
                let mut p512_swiglu = p512_swiglu;
                let mut available = limit
                    .unwrap_or(usize::MAX)
                    .saturating_sub(scratch.iter().sum::<usize>() * size_of::<f32>());
                // A causal or window mask needs keys >= queries, as an append needs prefix >= chunk.
                let masks = geometry.iter().filter_map(|g| match g {
                    Extent::Shaped(g) => match (g.causal_queries, &*g.width) {
                        (Some(chunk), &[prefix]) => Some(Append {
                            chunk,
                            prefix,
                            columns: 0,
                        }),
                        _ => None,
                    },
                    Extent::InputRows(_) => None,
                });
                let chunks: Vec<_> = appends.iter().map(|&(_, _, a)| a).chain(masks).collect();
                if p512_swiglu.uses_limbs() {
                    let limbs = 3 * 512 * 1536 * size_of::<u16>() + size_of::<u32>();
                    if available < limbs {
                        p512_swiglu.stages.clear();
                    } else if metal::tensil_metal_mlp_missing() {
                        // The limbs run only at exactly 512 rows, so a plan that never binds 512 runs
                        // without them.
                        if p512_swiglu
                            .stages
                            .iter()
                            .any(|s| geometry[s.first].binds(&inputs, &chunks, 512))
                        {
                            return Err(Error::Unsupported(
                                "TENSIL_M5_P512_SWIGLU=1: a limb pipeline did not build",
                            ));
                        }
                        p512_swiglu.stages.clear();
                    } else {
                        available -= limbs;
                    }
                }
                let planes = metal::tensil_metal_fp16x2_bytes();
                let fp16x2 = !bf16 && planes != 0 && planes <= available;
                p512_swiglu.fp16x2 = fp16x2 && !metal::tensil_metal_fp16x2_failed();
                let stages: Result<Vec<_>> = steps
                    .iter()
                    .zip(&geometry)
                    .enumerate()
                    .map(|(i, ((s, src, dst), extent))| {
                        let range = extent.rows(&inputs);
                        Ok((
                            match s {
                                Stage::Append(a, _) => metal::Stage::Append(metal::AppendPlan::new(a.columns)?),
                                Stage::Matmul(rhs) => metal::Stage::Matmul(
                                    metal::MatmulPlan::new(fixed_matmul(extent).as_ref())?,
                                    *rhs,
                                ),
                                Stage::Conv2d(spec, rhs) => {
                                    let batch = match extent {
                                        Extent::Shaped(g) => match &*g.out {
                                            [n, ..] if !n.is_dynamic() => Some(n.max()),
                                            _ => None,
                                        },
                                        Extent::InputRows(_) => None,
                                    };
                                    metal::Stage::conv2d(*spec, *rhs, batch)?
                                }
                                Stage::Embedding(w, _) => metal::Stage::embedding(w)?,
                                Stage::RelativeBias => metal::Stage::RelativeBias,
                                Stage::View(bytes) => {
                                    metal::Stage::View(metal::ViewPlan::new(*bytes as u32)?)
                                }
                                Stage::Concat(bytes, sides) => metal::Stage::concat(
                                    *bytes as u32,
                                    *sides,
                                    fixed_concat(extent, *bytes).is_some(),
                                )?,
                                Stage::Copy(c) => metal::Stage::Copy(
                                    c.native(*range.end())?,
                                    c.row.numel() as u32,
                                ),
                                Stage::Project(w) => {
                                    metal::Stage::Projection(match split.as_mut() {
                                        Some((first, gate, _)) if i == *first => {
                                            gate.take().unwrap()
                                        }
                                        Some((first, _, up)) if i == *first + 2 => {
                                            up.take().unwrap()
                                        }
                                        _ => {
                                            let range = match extent {
                                                Extent::InputRows(_) => range,
                                                Extent::Shaped(g) => g.rows.iter().map(|d| d.min()).product()..=*range.end(),
                                            };
                                            metal::Plan::raw_stage(w, &range, range.contains(&1), bf16)?
                                        }
                                    })
                                }
                                Stage::Indexed(w, s) => {
                                    metal::Stage::Indexed(metal::BankPlan::new(w, *s)?)
                                }
                                Stage::Point(p) => {
                                    let last = match extent {
                                        Extent::Shaped(g) => g.out.last().copied(),
                                        Extent::InputRows(_) => None,
                                    };
                                    let e3 = metal::elementwise_rows()
                                        && matches!(p.op, Op::Binary(Binary::Add | Binary::Mul))
                                        && last.is_some_and(|d| !d.is_dynamic() && [256, 1536, 8960].contains(&d.max()));
                                    let source = if (cfg!(tensil_cubecl) || e3)
                                        && extent.specializes_binary(p)
                                    {
                                        Some(crate::broadcast_binary::source(
                                            p.spec(),
                                            crate::broadcast_binary::Target::Metal,
                                        )?)
                                    } else {
                                        None
                                    };
                                    // Tensor unary stages flatten the grid, so PointSpec.width is 1.
                                    let m2_exp = matches!(p.op, Op::Unary(Unary::Exp))
                                        && last == Some(1536.into());
                                    let e1 = metal::elementwise_rows()
                                        && matches!(
                                            p.op,
                                            Op::Scale(_) | Op::MaskCausal | Op::Unary(Unary::Exp)
                                                | Op::Binary(Binary::Sub | Binary::Div)
                                        )
                                        && last.is_some_and(|d| d.is_dynamic() && d.max() <= 513);
                                    let spec = p.spec();
                                    let residual = source.is_none()
                                        && matches!(p.op, Op::Binary(Binary::Add))
                                        && (spec.width, spec.br, spec.bc) == (1, 1, 0)
                                        && last == Some(1536.into())
                                        && extent.specializes_binary(p)
                                        && extent.binds(&inputs, &chunks, 32 * 1536)
                                        && metal::m5_residual_add()?;
                                    let binary = match last {
                                        Some(d) if source.is_none() && !d.is_dynamic() && extent.specializes_binary(p) => {
                                            metal::measured_binary(spec, d.max(), |n| extent.binds(&inputs, &chunks, n))?
                                        }
                                        _ => None,
                                    };
                                    metal::Stage::Point(metal::PointPlan::new(spec, source, m2_exp, e1, residual, binary)?)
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
                                Stage::Reduce(w, op) => {
                                    let m2_sum = *w == 4096
                                        && matches!(op, Reduction::Float(crate::Reduce::Sum))
                                        && !matches!(extent, Extent::Shaped(g) if g.width.iter().any(|d| d.is_dynamic()));
                                    let keys = matches!(extent, Extent::Shaped(g) if !g.width.is_empty() && g.width.iter().all(|d| d.is_dynamic() && d.max() <= 513));
                                    let e1 = metal::elementwise_rows()
                                        && match op {
                                            Reduction::Float(crate::Reduce::Maximum) => keys || *w == 151936,
                                            Reduction::Float(crate::Reduce::Sum) => keys,
                                            Reduction::ArgMax => *w == 151936,
                                            _ => false,
                                        };
                                    metal::Stage::Scan(metal::ScanPlan::reduce(*w as u32, op.opcode(), m2_sum, e1, keys)?)
                                }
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
                                    extent.binds(&inputs, &chunks, 1),
                                )?),
                            },
                            *src,
                            *dst,
                        ))
                    })
                    .collect();
                let stages = stages?;
                // An fp16x2 site is a projection that can run 32 or 512 rows and whose shape the fp16x2 kernels
                // take: a matched gate/up pair, or any 8960->1536 projection. It needs their pipelines and the
                // expansion pipeline its default path runs.
                let site = |i: usize, k, n| {
                    let (site, ready) = stages[i].0.fp16x2(k, n);
                    let rows = &geometry[i];
                    let binds = |n| rows.binds(&inputs, &chunks, n);
                    (site && (binds(32) || binds(512))).then_some(ready && p512_swiglu.fp16x2)
                };
                let pair = |first: usize| {
                    site(first, 1536, 8960)
                        .zip(site(first + 2, 1536, 8960))
                        .map(|(g, u)| g && u)
                };
                if fp16x2
                    && p512_swiglu
                        .strict_missing
                        .iter()
                        .any(|&f| pair(f).is_some())
                {
                    return Err(Error::Unsupported(
                        "TENSIL_M5_PREFILL_GEMM=fp16x2: strict_swiglu did not build",
                    ));
                }
                let gate_up = !p512_swiglu.uses_limbs()
                    && p512_swiglu
                        .stages
                        .iter()
                        .any(|s| pair(s.first) == Some(false));
                if fp16x2
                    && (gate_up || (0..stages.len()).any(|i| site(i, 8960, 1536) == Some(false)))
                {
                    return Err(Error::Unsupported(
                        "TENSIL_M5_PREFILL_GEMM=fp16x2: its pipelines did not build or failed their check",
                    ));
                }
                // The residual projections' split-K planes, and TENSIL_P32_SPLITK's, come out of the same
                // budget; when they do not fit, every projection stays unsplit.
                let splitk_bytes = bf16_residual
                    .iter()
                    .filter_map(|&p| match &stages[p].0 {
                        metal::Stage::Projection(plan) => {
                            Some(plan.splitk_bytes(*geometry[p].rows(&inputs).end()))
                        }
                        _ => None,
                    })
                    .chain(stages.iter().filter_map(|(s, ..)| match s {
                        metal::Stage::Projection(plan) => Some(plan.p32_bytes()),
                        _ => None,
                    }))
                    .max()
                    .unwrap_or(0);
                let spare = available - if p512_swiglu.fp16x2 { planes } else { 0 };
                let splitk_bytes = if splitk_bytes <= spare {
                    splitk_bytes
                } else {
                    for (s, ..) in &stages {
                        if let metal::Stage::Projection(plan) = s {
                            plan.drop_splitk();
                        }
                    }
                    0
                };
                Batch::Metal(Box::new(metal::Batch::new(
                    stages,
                    payloads,
                    prefill,
                    gate_up_plan,
                    joined,
                    bf16_residual,
                    bf16_scratch,
                    post_bias,
                    rms_gain,
                    residual,
                    p512_swiglu,
                    bf16,
                    v_tags,
                    splitk_bytes,
                )?))
            }
            #[cfg(tensil_cuda)]
            Queue::Cuda(_) => {
                use crate::cuda;
                let stages: Result<Box<[_]>> = steps
                    .iter()
                    .zip(&geometry)
                    .enumerate()
                    .map(|(i, ((s, src, dst), extent))| {
                        if let Some(&first) = gated.iter().find(|&&f| (f..=f + 3).contains(&i)) {
                            if i != first {
                                return Ok((cuda::BatchStep::Skip, *src, *dst));
                            }
                            let (Stage::Project(g), Stage::Project(u)) =
                                (&steps[first].0, &steps[first + 2].0)
                            else {
                                unreachable!()
                            };
                            return Ok((
                                cuda::BatchStep::Gated(Box::new(cuda::Gated::new(g, u)?)),
                                *src,
                                steps[first + 3].2,
                            ));
                        }
                        if let Some(&(first, scale)) = softmax
                            .iter()
                            .find(|&&(first, _)| (first..=first + 6).contains(&i))
                        {
                            return if i == first + 1 {
                                Ok((
                                    cuda::BatchStep::softmax(scale)?,
                                    steps[first].1,
                                    steps[first + 6].2,
                                ))
                            } else {
                                Ok((cuda::BatchStep::Skip, *src, *dst))
                            };
                        }
                        Ok((
                            match s {
                                Stage::Append(..) => cuda::BatchStep::Append,
                                Stage::Matmul(rhs) => cuda::BatchStep::Matmul(
                                    cuda::MatmulPlan::new(limit.is_none())?,
                                    *rhs,
                                ),
                                Stage::Conv2d(spec, rhs) => cuda::BatchStep::conv2d(*spec, *rhs)?,
                                Stage::Embedding(w, _) => cuda::BatchStep::embedding(w)?,
                                Stage::RelativeBias => cuda::BatchStep::relative_bias()?,
                                Stage::Copy(c) => cuda::BatchStep::Copy(
                                    c.native(*extent.rows(&inputs).end())?,
                                    c.row.numel() as u32,
                                ),
                                Stage::View(bytes) => {
                                    cuda::BatchStep::View(cuda::ViewPlan::new(*bytes as u32)?)
                                }
                                Stage::Concat(bytes, sides) => cuda::BatchStep::concat(
                                    *bytes as u32,
                                    *sides,
                                    fixed_concat(extent, *bytes),
                                )?,
                                Stage::Project(w) => {
                                    let one_row = match extent {
                                        Extent::InputRows(i) => {
                                            inputs[*i as usize].0.rows.contains(&1)
                                        }
                                        Extent::Shaped(g) => g.rows.iter().all(|d| d.min() == 1),
                                    };
                                    let mut p = cuda::Plan::new(w, one_row)?;
                                    p.allow_workspace_gemm = limit.is_none();
                                    cuda::BatchStep::Projection(p)
                                }
                                Stage::Indexed(w, s) => {
                                    cuda::BatchStep::Indexed(cuda::BankPlan::new(w, *s)?)
                                }
                                Stage::Point(p) => {
                                    #[cfg(tensil_cubecl)]
                                    let source = extent
                                        .specializes_binary(p)
                                        .then(|| {
                                            crate::broadcast_binary::source(
                                                p.spec(),
                                                crate::broadcast_binary::Target::Cuda,
                                            )
                                        })
                                        .transpose()?;
                                    #[cfg(not(tensil_cubecl))]
                                    let source = None;
                                    cuda::BatchStep::Point(cuda::PointPlan::new(p.spec(), source)?)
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
                                    match extent {
                                        Extent::InputRows(_) => (*width).into(),
                                        Extent::Shaped(g) => g.width[0],
                                    },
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
                Batch::Cuda(cuda::Batch::new(stages?, payloads)?)
            }
        };
        let plan = Self {
            backend,
            appends,
            inputs,
            geometry,
            id,
            outputs,
            equal_rows,
            scratch,
            #[cfg(tensil_metal)]
            v_tags,
            #[cfg(any(tensil_cuda, tensil_metal))]
            checked_index,
            #[cfg(tensil_metal)]
            lookup_inputs,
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
    Scalar(Box<[Step]>, Box<[Arc<dyn ConstantData>]>),
    #[cfg(tensil_metal)]
    Metal(Box<crate::metal::Batch>),
    #[cfg(tensil_cuda)]
    Cuda(crate::cuda::Batch),
}

#[cfg(all(test, tensil_cubecl))]
#[test]
#[cfg_attr(tensil_cuda, ignore = "requires CUDA and a Pascal-capable NVRTC")]
fn prepared_broadcast_add_matches_generic() -> Result<()> {
    use crate::{Device, Input, Outputs, Tensor};
    #[cfg(tensil_cuda)]
    let device = Device::Cuda;
    #[cfg(tensil_metal)]
    let device = Device::Metal;
    let mut ws = device.workspace()?;
    let rows = Dim::dynamic(1..=128)?;
    let mut oracle = Vec::new();
    for (width, generated) in [(Dim::dynamic(1..=19)?, false), (17.into(), true)] {
        let x = Input::new((rows, width))?;
        let b = Input::new([width])?;
        let mut outputs = Outputs::new();
        let y = outputs.request(&Tensor::input(&x).add(&Tensor::input(&b))?);
        let plan = outputs.with_scratch_limit(0).prepare(&mut ws)?;
        let route = match &plan.backend {
            #[cfg(tensil_cuda)]
            Batch::Cuda(batch) => batch.single_point_generated(),
            #[cfg(tensil_metal)]
            Batch::Metal(batch) => batch.single_point_generated(),
            _ => unreachable!(),
        };
        assert_eq!(route, Some(generated));
        let (mut a, mut bias, mut out) =
            (x.reserve(device)?, b.reserve(device)?, y.reserve(device)?);
        // Fill complete blocks first: a padded lane in a later launch must leave its old value.
        let mut expected = [0.; 128 * 17];
        for (pass, rows) in [128, 7, 8, 7].into_iter().enumerate() {
            a.fill([rows, 17], |i| -0.5 * (i + pass) as f32)?;
            bias.fill([17], |col| 2. * col as f32 + 0.25 + pass as f32)?;
            plan.run(&mut ws, [b.bind(&bias), x.bind(&a)], [y.bind(&mut out)])?;
            let values = out.read()?;
            assert_eq!(values.len(), rows * 17);
            for (row, chunk) in expected[..rows * 17]
                .as_chunks_mut::<17>()
                .0
                .iter_mut()
                .enumerate()
            {
                for (col, value) in chunk.iter_mut().enumerate() {
                    *value = 0.25 + 0.5 * pass as f32 - 8.5 * row as f32 + 1.5 * col as f32;
                }
            }
            if generated {
                assert_eq!(values, &oracle[pass]);
            } else {
                oracle.push(values.to_vec());
            }
            match &out.memory {
                #[cfg(tensil_cuda)]
                Memory::Cuda { allocation, .. } => {
                    let mut full = [0f32; 128 * 17];
                    allocation.download(bytes_mut(&mut full))?;
                    assert_eq!(full.as_slice(), expected);
                }
                #[cfg(tensil_metal)]
                Memory::Metal(buffer) => assert_eq!(&buffer.as_slice()[..expected.len()], expected),
                _ => unreachable!(),
            }
        }
    }
    Ok(())
}

// One test arm: stock, or the generated E1 and E3 kernels. Plain `metal` reaches them only through
// `elementwise_rows`, so that arm also turns the base-M2 defaults off.
#[cfg(all(test, tensil_metal))]
fn route_arm<T>(stock: bool, prepare: impl FnOnce() -> T) -> T {
    use crate::metal::{ELEMENTWISE_ROWS, M2_DEFAULTS};
    #[cfg(tensil_cubecl)]
    crate::metal::STOCK_COPY.set(stock);
    ELEMENTWISE_ROWS.set(Some(!stock));
    M2_DEFAULTS.set(Some(false));
    let out = prepare();
    #[cfg(tensil_cubecl)]
    crate::metal::STOCK_COPY.set(false);
    ELEMENTWISE_ROWS.set(None);
    M2_DEFAULTS.set(None);
    out
}

// Whether this thread's last run dispatched `points` point stages and `scans` row reductions, all stock or
// all generated. The witness map counts every thread's dispatches, so tests running alongside would leak
// into it; these test-hook records are per thread. Without TENSIL_METAL_TEST_HOOKS=1 they check nothing.
#[cfg(all(test, tensil_metal))]
fn dispatched(stock: bool, points: u32, scans: u32) -> bool {
    #[cfg(tensil_metal_test_hooks)]
    {
        unsafe extern "C" {
            fn tensil_metal_test_point(stock: bool) -> bool;
            fn tensil_metal_test_softmax(stock: bool, points: u32) -> bool;
        }
        match scans {
            0 => unsafe { points == 1 && tensil_metal_test_point(stock) },
            _ => unsafe { scans == 2 && tensil_metal_test_softmax(stock, points) },
        }
    }
    #[cfg(not(tensil_metal_test_hooks))]
    {
        let _ = (stock, points, scans);
        true
    }
}

// The Qwen2.5-1.5B decode and prefill adds and gain products that stay plain row stages: bias and gain
// broadcast over 256 or 1536 columns, residual adds and the SwiGLU product over whole rows. Stock and
// generated run the same fixed-width plan and must match each other and a host reference bit for bit; a NaN
// only has to stay a NaN. The M2 and M5 flush subnormal FP32 add operands and sums and newer GPUs keep
// them, so the add reference takes either, the same way on every element; both kernels round multiplies
// exactly. Rows sit either side of the 32- and 512-row fused routes.
#[cfg(all(test, tensil_metal))]
#[test]
fn generated_model_adds_match_stock_and_ieee() -> Result<()> {
    use crate::{Device, Input, Outputs, Tensor};
    let _counters = crate::metal::COUNTERS
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let device = Device::Metal;
    let mut ws = device.workspace()?;
    let mut flushes = None;
    #[rustfmt::skip]
    let special = [
        f32::NAN, 0., -0., f32::INFINITY, f32::NEG_INFINITY, 1e-40, -3e-41, f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE, 3e38, -3e38, f32::from_bits(0x001e75a0), f32::from_bits(0x4024c066),
        f32::from_bits(0x3f800001), f32::from_bits(0x33800000), -f32::from_bits(0x33800001),
    ];
    let value = |i: usize, salt: usize| {
        let h = (i ^ salt.wrapping_mul(0x9e37_79b9)).wrapping_mul(0x85eb_ca6b);
        if h.is_multiple_of(7) {
            special[(h >> 8) % special.len()]
        } else {
            ((h >> 8) as u32 % 4_000_000) as f32 / 1_000_000. - 2.
        }
    };
    for (name, width, broadcast) in [
        ("add", 256, true),
        ("add", 1536, true),
        ("add", 1536, false),
        ("multiply", 1536, true),
        ("multiply", 8960, false),
    ] {
        let rows = Dim::dynamic(1..=512)?;
        let x = Input::new((rows, width))?;
        let b = if broadcast {
            Input::new((1, width))?
        } else {
            Input::new((rows, width))?
        };
        let (x_t, b_t) = (Tensor::input(&x), Tensor::input(&b));
        let result = if name == "add" {
            x_t.add(&b_t)?
        } else {
            x_t.mul(&b_t)?
        };
        let mut plans = Vec::new();
        for stock in [true, false] {
            let mut outputs = Outputs::new();
            let y = outputs.request(&result);
            let plan = route_arm(stock, || outputs.with_scratch_limit(0).prepare(&mut ws))?;
            let Batch::Metal(batch) = &plan.backend else {
                unreachable!()
            };
            assert_eq!(
                batch.single_point_generated(),
                Some(!stock),
                "{name} {width}"
            );
            plans.push((plan, y, stock));
        }
        let (mut a, mut rhs) = (x.reserve(device)?, b.reserve(device)?);
        for n in [1, 7, 31, 32, 33, 511, 512] {
            let b_rows = if broadcast { 1 } else { n };
            a.fill([n, width], |i| value(i, n))?;
            rhs.fill([b_rows, width], |i| value(i, n + 1000))?;
            let (xs, bs) = (a.read()?.to_vec(), rhs.read()?.to_vec());
            let mut bits = Vec::new();
            for (plan, y, stock) in &plans {
                let mut out = y.reserve(device)?;
                plan.run(&mut ws, [x.bind(&a), b.bind(&rhs)], [y.bind(&mut out)])?;
                let route = dispatched(*stock, 1, 0);
                assert!(route, "{name} {width} {n} rows: stock {stock} route");
                bits.push(out.read()?.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            }
            assert_eq!(bits[0].len(), n * width);
            let at = bits[0].iter().zip(&bits[1]).position(|(s, g)| s != g);
            assert_eq!(
                at, None,
                "{name} {width} {n} rows: stock and generated differ"
            );
            for (i, (&s, &x)) in bits[0].iter().zip(&xs).enumerate() {
                let r = bs[if broadcast { i % width } else { i }];
                let ftz = |v: f32| {
                    if v.is_subnormal() {
                        0f32.copysign(v)
                    } else {
                        v
                    }
                };
                let (ieee, flushed) = if name == "add" {
                    (x + r, ftz(ftz(x) + ftz(r)))
                } else {
                    (x * r, x * r)
                };
                let want = if ieee.to_bits() == flushed.to_bits()
                    || !*flushes.get_or_insert(s == flushed.to_bits())
                {
                    ieee
                } else {
                    flushed
                };
                let got = f32::from_bits(s);
                assert!(
                    want.to_bits() == s || want.is_nan() && got.is_nan(),
                    "{name} {width} {n} rows, element {i}: {x:e} and {r:e} gave {got:e}, want {want:e}"
                );
            }
        }
    }
    Ok(())
}

// Qwen2.5-1.5B decode attention's softmax over 2×6 heads and dynamic keys, as the model builds it, at the
// 33- and 513-key decode widths and either side of them, and the token head's max and argmax over the
// 151936-word vocabulary. Stock and generated must match bit for bit. Control rows hold a power-of-two
// count of tied maxima among scores whose exponentials underflow to zero, so every run must give exactly
// 1/k and +0. Realistic rows only print how far Metal sits from Scalar. The head must match host extrema
// exactly: max propagates NaN and keeps the last tie, argmax the lowest index.
#[cfg(all(test, tensil_metal))]
#[test]
fn generated_decode_softmax_and_head_match_stock_and_scalar() -> Result<()> {
    use crate::{Device, Input, Outputs, Tensor};
    type Fill = fn(usize) -> f32;
    let _counters = crate::metal::COUNTERS
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    fn value(i: usize, salt: usize) -> f32 {
        let h = (i ^ salt.wrapping_mul(0x9e37_79b9)).wrapping_mul(0x85eb_ca6b);
        match h % 29 {
            0 => -0.,
            1 => 1e-40,
            2 => -87.4,
            3 => 88.7,
            _ => ((h >> 8) as u32 % 4_000_000) as f32 / 250_000. - 8.,
        }
    }
    // Row r ties 2^(r % 4) keys, capped at the largest power of two in n, at 3.5 + r; 7 is prime to every
    // n here, so j * 7 % n spreads them. The rest sit at -4000 or -inf.
    let ties = |r: usize, n: usize| (1usize << (r % 4)).min(1 << n.ilog2());
    let control = |i: usize, n: usize| {
        let (r, j) = (i / n, i % n);
        match (j * 7 % n < ties(r, n), j % 5) {
            (true, _) => 3.5 + r as f32,
            (false, 0) => f32::NEG_INFINITY,
            (false, _) => -4000.,
        }
    };
    let keys = Dim::dynamic(1..=513)?;
    let x = Input::new((2, 6, 1, keys))?;
    let scores = &Tensor::input(&x) * (128f32).sqrt().recip();
    let probabilities = scores.mask_causal()?.softmax(3)?;
    let runs = [
        (Device::Scalar, false),
        (Device::Metal, true),
        (Device::Metal, false),
    ];
    for n in [1, 32, 33, 34, 512, 513] {
        for exact in [false, true] {
            let mut bits = Vec::new();
            for (device, stock) in runs {
                let mut ws = device.workspace()?;
                let mut outputs = Outputs::new();
                let y = outputs.request(&probabilities);
                let plan = if device == Device::Metal {
                    route_arm(stock, || outputs.prepare(&mut ws))?
                } else {
                    outputs.prepare(&mut ws)?
                };
                let mut input = x.reserve(device)?;
                input.fill([2, 6, 1, n], |i| {
                    if exact {
                        control(i, n)
                    } else {
                        value(i, n)
                    }
                })?;
                let mut out = y.reserve(device)?;
                plan.run(&mut ws, [x.bind(&input)], [y.bind(&mut out)])?;
                if device == Device::Metal {
                    let route = dispatched(stock, 5, 2);
                    assert!(route, "softmax over {n} keys: stock {stock} route");
                }
                bits.push(out.read()?.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            }
            assert_eq!(bits[0].len(), 12 * n);
            let at = bits[1].iter().zip(&bits[2]).position(|(a, b)| a != b);
            assert_eq!(at, None, "softmax over {n} keys: stock against generated");
            if exact {
                let want: Vec<u32> = (0..12 * n)
                    .map(|i| {
                        let (r, j) = (i / n, i % n);
                        let p = if j * 7 % n < ties(r, n) {
                            1. / ties(r, n) as f32
                        } else {
                            0.
                        };
                        p.to_bits()
                    })
                    .collect();
                for (run, got) in bits.iter().enumerate() {
                    let at = got.iter().zip(&want).position(|(a, b)| a != b);
                    assert_eq!(at, None, "control softmax over {n} keys, run {run}");
                }
            } else {
                let differ = bits[0].iter().zip(&bits[1]).filter(|(a, b)| a != b).count();
                let ulps = bits[0]
                    .iter()
                    .zip(&bits[1])
                    .map(|(&a, &b)| (a as i64 - b as i64).abs())
                    .max();
                eprintln!(
                    "softmax over {n} keys: {differ} of {} from Scalar, max {ulps:?} ulp",
                    12 * n
                );
            }
        }
    }
    const VOCAB: usize = 151936;
    let logits = Input::new((1, VOCAB))?;
    let t = Tensor::input(&logits);
    let (best, choice) = (t.max(1)?, t.argmax(1)?);
    let cases: [(&str, Fill); 4] = [
        ("spread", |i| value(i, 7)),
        ("late tie", |i| {
            if i == 3 || i == VOCAB - 2 {
                40.
            } else {
                value(i, 8)
            }
        }),
        ("signed zero tie", |i| {
            if i < 9 {
                0f32.copysign(if i % 2 == 0 { -1. } else { 1. })
            } else {
                -1. - i as f32
            }
        }),
        ("NaN", |i| {
            if i == 100_000 || i == 140_001 {
                f32::NAN
            } else {
                value(i, 9)
            }
        }),
    ];
    for (name, fill) in cases {
        let host: Vec<f32> = (0..VOCAB).map(fill).collect();
        let want_max = host.iter().copied().reduce(|a, b| {
            if a.is_nan() || !b.is_nan() && a > b {
                a
            } else {
                b
            }
        });
        let want_arg = host.iter().position(|v| v.is_nan()).unwrap_or_else(|| {
            let top = host.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            host.iter().position(|&v| v == top).unwrap()
        }) as u32;
        let mut got = Vec::new();
        for (device, stock) in runs {
            let mut ws = device.workspace()?;
            let mut outputs = Outputs::new();
            let (m, a) = (outputs.request(&best), outputs.request(&choice));
            let plan = if device == Device::Metal {
                route_arm(stock, || outputs.prepare(&mut ws))?
            } else {
                outputs.prepare(&mut ws)?
            };
            let mut input = logits.reserve(device)?;
            input.fill([1, VOCAB], fill)?;
            let (mut mo, mut ao) = (m.reserve(device)?, a.reserve(device)?);
            plan.run(
                &mut ws,
                [logits.bind(&input)],
                [m.bind(&mut mo), a.bind(&mut ao)],
            )?;
            if device == Device::Metal {
                let route = dispatched(stock, 0, 2);
                assert!(route, "{name}: stock {stock} route");
            }
            got.push((mo.read()?[0].to_bits(), ao.read()?[0]));
        }
        for (run, &(m, a)) in got.iter().enumerate() {
            assert_eq!(a, want_arg, "{name}: argmax, run {run}");
            assert!(
                m == want_max.unwrap().to_bits()
                    || want_max.unwrap().is_nan() && f32::from_bits(m).is_nan(),
                "{name}: max, run {run}"
            );
        }
        assert_eq!(got[1], got[2], "{name}: stock and generated");
    }
    Ok(())
}

// Every pair of these values meets in some row and column: 13 is prime to 17 and 5.
#[cfg(all(test, tensil_cubecl))]
#[test]
#[cfg_attr(tensil_cuda, ignore = "requires CUDA and a Pascal-capable NVRTC")]
fn prepared_binary_ops_match_the_hand_kernel_bits() -> Result<()> {
    use crate::{Device, Input, Outputs, Tensor};
    #[cfg(tensil_cuda)]
    let device = Device::Cuda;
    #[cfg(tensil_metal)]
    let device = Device::Metal;
    let mut ws = device.workspace()?;
    let values = [
        f32::NAN,
        0.,
        -0.,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1e-40,
        -3e-41,
        f32::MIN_POSITIVE,
        1.5,
        -2.25,
        3e38,
        -7e-3,
        f32::from_bits(0xffc00001),
        // A subnormal times a normal whose product rounds from exactly halfway, with bits lost.
        f32::from_bits(0x001e75a0),
        f32::from_bits(0x4024c066),
        f32::from_bits(0x004a595d),
    ];
    let rows = Dim::dynamic(1..=26)?;
    for name in ["sub", "multiply", "div", "maximum", "minimum"] {
        let mut bits = Vec::new();
        for (width, generated) in [(Dim::dynamic(1..=17)?, false), (17.into(), true)] {
            let x = Input::new((rows, width))?;
            let b = Input::new([width])?;
            let mut outputs = Outputs::new();
            let (x_t, b_t) = (Tensor::input(&x), Tensor::input(&b));
            let y = outputs.request(&match name {
                "sub" => x_t.sub(&b_t),
                "multiply" => x_t.mul(&b_t),
                "div" => x_t.div(&b_t),
                "maximum" => x_t.maximum(&b_t),
                _ => x_t.minimum(&b_t),
            }?);
            let plan = outputs.with_scratch_limit(0).prepare(&mut ws)?;
            let route = match &plan.backend {
                #[cfg(tensil_cuda)]
                Batch::Cuda(batch) => batch.single_point_generated(),
                #[cfg(tensil_metal)]
                Batch::Metal(batch) => batch.single_point_generated(),
                _ => unreachable!(),
            };
            assert_eq!(route, Some(generated), "{name}");
            let (mut a, mut rhs, mut out) =
                (x.reserve(device)?, b.reserve(device)?, y.reserve(device)?);
            a.fill([26, 17], |i| values[i % 16])?;
            rhs.fill([17], |col| values[col * 5 % 16])?;
            plan.run(&mut ws, [b.bind(&rhs), x.bind(&a)], [y.bind(&mut out)])?;
            let got: Vec<u32> = out.read()?.iter().map(|v| v.to_bits()).collect();
            if generated {
                assert_eq!(got, bits, "{name}");
            } else {
                bits = got;
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum BoundMemory<'a> {
    Scalar(&'a [u8]),
    #[cfg(tensil_metal)]
    Metal(crate::metal::Binding<'a>),
    #[cfg(tensil_cuda)]
    Cuda(&'a dyn CudaArg),
}

#[cfg(tensil_cuda)]
trait CudaArg {
    fn allocation(&self) -> Result<&crate::cuda::Allocation>;
}

#[cfg(tensil_cuda)]
impl<T: Element, const R: usize> CudaArg for IoBuffer<R, T> {
    fn allocation(&self) -> Result<&crate::cuda::Allocation> {
        self.cuda_input(self.active)
    }
}

/// A borrowed input slot and its current values. Binding alone does not transfer data.
#[derive(Clone, Copy)]
pub struct RowBinding<'a> {
    id: u64,
    axes: &'a [usize],
    dtype: u32,
    active: usize,
    capacity: usize,
    memory: BoundMemory<'a>,
}

impl Input {
    pub fn bind_arg<'a, T: Element, const R: usize>(
        &self,
        data: &'a IoBuffer<R, T>,
    ) -> RowBinding<'a> {
        RowBinding {
            id: self.id,
            ..data.into()
        }
    }
}

impl<'a, T: Element, const R: usize> From<&'a IoBuffer<R, T>> for RowBinding<'a> {
    fn from(data: &'a IoBuffer<R, T>) -> Self {
        let memory = match &data.memory {
            Memory::Scalar(x) => BoundMemory::Scalar(bytes(&x[..data.active])),
            #[cfg(tensil_metal)]
            Memory::Metal(x) => BoundMemory::Metal(x.binding()),
            #[cfg(tensil_cuda)]
            Memory::Cuda { .. } => BoundMemory::Cuda(data),
        };
        RowBinding {
            id: data.input_id,
            axes: data.logical_axes(),
            dtype: T::CODE,
            active: data.active,
            capacity: data.capacity,
            memory,
        }
    }
}

/// Inputs to a prepared run, matched by slot rather than argument position.
/// Pass one buffer by reference, a tuple of up to 12 inputs, or a `RowBinding` array of any length.
pub trait RunInputs<'a, const N: usize> {
    fn bindings(self) -> [RowBinding<'a>; N];
}

impl<'a, const N: usize> RunInputs<'a, N> for [RowBinding<'a>; N] {
    fn bindings(self) -> [RowBinding<'a>; N] {
        self
    }
}

impl<'a, T: Element, const R: usize> RunInputs<'a, 1> for &'a IoBuffer<R, T> {
    fn bindings(self) -> [RowBinding<'a>; 1] {
        [self.into()]
    }
}

macro_rules! tuple_inputs {
    ([$($t:ident:$i:tt,)*] $next:ident:$n:tt $(, $rest:ident:$j:tt)*) => {
        impl<'a, $($t: Into<RowBinding<'a>>,)* $next: Into<RowBinding<'a>>> RunInputs<'a, {1 + $n}> for ($($t,)* $next,) {
            fn bindings(self) -> [RowBinding<'a>; 1 + $n] { [$(self.$i.into(),)* self.$n.into()] }
        }
        tuple_inputs!([$($t:$i,)* $next:$n,] $($rest:$j),*);
    };
    ([$($t:ident:$i:tt,)*]) => {};
}
tuple_inputs!([] A:0, B:1, C:2, D:3, E:4, F:5, G:6, H:7, I:8, J:9, K:10, L:11);

pub struct RowPlan<T: Element, I: Element = f32>(PreparedRows, PhantomData<fn(I) -> T>);

/// A typed result handle. It does not retain the expression or its weights.
pub struct RowOutput<const R: usize = 1, T: Element = f32>(
    Arc<()>,
    usize,
    Option<usize>,
    PhantomData<fn() -> T>,
);

impl<T: Element, const R: usize> RowOutput<R, T> {
    pub fn reserve(&self, device: crate::Device) -> Result<IoBuffer<R, T>> {
        device.reserve_ranked(self.2.ok_or(Error::Invalid("missing output shape"))?)
    }
    pub fn bind<'a>(&'a self, out: &'a mut IoBuffer<R, T>) -> RowDestination<'a> {
        RowDestination(&self.0, self.1, out.into())
    }
}

pub struct RowDestination<'a>(&'a Arc<()>, usize, Output<'a>);

/// A prepared plan paired with its workspace for exclusive use. Use
/// `PreparedRows` to share a plan between workspaces.
pub struct RowExecution(PreparedRows, Workspace);

impl RowExecution {
    /// Queue the run. Metal may report a submission error on a later run, bind or read.
    pub fn run<'a, const N: usize, const O: usize>(
        &mut self,
        args: impl RunInputs<'a, N>,
        outputs: [RowDestination<'_>; O],
    ) -> Result<()> {
        self.0.run(&mut self.1, args, outputs)
    }
}

#[cfg(all(tensil_cuda, tensil_cubecl))]
use cubecl_core::{self as cubecl, CubeType};

#[derive(Default, Clone, Copy)]
#[cfg_attr(all(tensil_cuda, tensil_cubecl), derive(CubeType))]
#[repr(C)]
pub(crate) struct RunSize {
    pub rows: u32,
    pub width: u32,
    pub rank: u32,
    pub shape: [u32; 16],
    pub strides: [u32; 16],
    pub rhs_strides: [u32; 16],
}

// Kernels take only `size`, so its by-value layout stays 204 bytes; backend.mm reads the whole record.
#[derive(Default, Clone, Copy)]
#[repr(C)]
pub(crate) struct StageRun {
    pub size: RunSize,
    pub rhs_offset: u32,
}

/// Bind one destination per requested result in a stack array at the run call site.
pub struct PreparedRows {
    backend: Batch,
    appends: Vec<(usize, usize, Append)>,
    inputs: Arc<Vec<(Input, u32)>>,
    id: Arc<()>,
    outputs: Vec<(usize, Extent<Arc<[Dim]>>)>,
    geometry: Vec<Extent<Arc<Geometry>>>,
    equal_rows: Vec<(u32, u32)>,
    scratch: Vec<usize>,
    #[cfg(tensil_metal)]
    v_tags: bool,
    #[cfg(any(tensil_cuda, tensil_metal))]
    checked_index: bool,
    #[cfg(tensil_metal)]
    lookup_inputs: Option<Box<[(usize, usize, usize)]>>,
}

impl PreparedRows {
    /// The plan keeps the working precision it was prepared with, whatever `ws` uses.
    pub fn reserve_workspace(&self, ws: &mut Workspace) -> Result<()> {
        if ws.2.len() < self.geometry.len() {
            ws.2.resize(self.geometry.len(), StageRun::default());
        }
        match (&self.backend, &mut ws.0) {
            (Batch::Scalar(..), Queue::Scalar) => ws.1.reserve_scalar(&self.scratch),
            #[cfg(tensil_metal)]
            (Batch::Metal(batch), Queue::Metal(queue)) => {
                queue.reserve_outputs(self.outputs.len())?;
                if self.checked_index {
                    queue.reserve_index_error()?;
                }
                ws.1.reserve_metal(&self.scratch)?;
                queue.reserve_fusions(batch, self.v_tags)?;
                Ok(())
            }
            #[cfg(tensil_cuda)]
            (Batch::Cuda(batch), Queue::Cuda(queue)) => {
                batch.reserve(
                    queue,
                    self.geometry.iter().map(|e| *e.rows(&self.inputs).end()),
                )?;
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
        input: &IoBuffer<1, I>,
        out: &mut IoBuffer<1, T>,
    ) -> Result<()> {
        self.run_bound_into(ws, [self.0.inputs[0].0.bind_arg(input)], out)
    }

    /// Bind each distinct input once, in any order, with capacity for its declared maximum.
    /// A singleton side-input axis broadcasts to the corresponding axis of the current stage.
    pub fn run_bound_into<const N: usize>(
        &self,
        ws: &mut Workspace,
        args: [RowBinding<'_>; N],
        out: &mut IoBuffer<1, T>,
    ) -> Result<()> {
        self.0.execute(ws, args, [out.into()], false)
    }
}

impl PreparedRows {
    /// Bind every input and output once, in any order. Validation preserves every output.
    /// On a checked index failure only append destinations retain their prior prefix.
    pub fn run_bound_into<const N: usize, const O: usize>(
        &self,
        ws: &mut Workspace,
        args: [RowBinding<'_>; N],
        outputs: [RowDestination<'_>; O],
    ) -> Result<()> {
        self.run_outputs(ws, args, outputs, false)
    }

    pub fn run<'a, const N: usize, const O: usize>(
        &self,
        ws: &mut Workspace,
        args: impl RunInputs<'a, N>,
        outputs: [RowDestination<'_>; O],
    ) -> Result<()> {
        self.run_outputs(ws, args.bindings(), outputs, true)
    }

    fn run_outputs<const N: usize, const O: usize>(
        &self,
        ws: &mut Workspace,
        args: [RowBinding<'_>; N],
        outputs: [RowDestination<'_>; O],
        submit: bool,
    ) -> Result<()> {
        #[cfg(tensil_metal)]
        let guard = match &ws.0 {
            Queue::Metal(q) => Some(q.run_guard()?),
            _ => None,
        };
        if O != self.outputs.len() {
            return Err(Error::Invalid("wrong row output count"));
        }
        let mut slots: [_; O] = std::array::from_fn(|_| None);
        for RowDestination(owner, i, out) in outputs {
            if !Arc::ptr_eq(owner, &self.id) || slots[i].replace(out).is_some() {
                return Err(Error::Invalid("invalid row output binding"));
            }
        }
        self.execute(ws, args, slots.map(Option::unwrap), submit)?;
        #[cfg(tensil_metal)]
        if let Some(guard) = guard {
            guard.complete();
        }
        Ok(())
    }
}

struct Output<'a> {
    memory: OutputMemory<'a>,
    axes: &'a mut [usize],
    capacity: usize,
    active: &'a mut usize,
    invalidated: &'a mut bool,
}

enum OutputMemory<'a> {
    Scalar(&'a mut [u8]),
    #[cfg(tensil_metal)]
    Metal(crate::metal::Binding<'a>),
    #[cfg(tensil_cuda)]
    Cuda(
        &'a mut crate::cuda::Allocation,
        &'a std::cell::Cell<crate::storage::Current>,
        &'a [u8],
    ),
}

impl<'a, T: Element, const R: usize> From<&'a mut IoBuffer<R, T>> for Output<'a> {
    fn from(out: &'a mut IoBuffer<R, T>) -> Self {
        let memory = match &mut out.memory {
            Memory::Scalar(y) => OutputMemory::Scalar(bytes_mut(y)),
            #[cfg(tensil_metal)]
            Memory::Metal(y) => OutputMemory::Metal(y.binding()),
            #[cfg(tensil_cuda)]
            Memory::Cuda {
                allocation,
                current,
                staging,
            } => OutputMemory::Cuda(allocation, current, bytes(&staging[..out.active])),
        };
        Self {
            memory,
            capacity: out.capacity,
            active: &mut out.active,
            invalidated: &mut out.invalidated,
            axes: &mut out.axes,
        }
    }
}

impl PreparedRows {
    fn execute<const N: usize, const O: usize>(
        &self,
        ws: &mut Workspace,
        mut args: [RowBinding<'_>; N],
        mut outputs: [Output<'_>; O],
        _submit: bool,
    ) -> Result<()> {
        if N != self.inputs.len() {
            return Err(Error::Invalid("wrong row input count"));
        }
        let mut rows = [0u32; N];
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
            if let Some(dims) = &slot.dims {
                if a.active == 0 || dims.len() != a.axes.len() {
                    return Err(Error::Invalid("missing input shape"));
                }
                for (axis, (&d, &actual)) in dims.iter().zip(a.axes).enumerate() {
                    if actual < d.min() || actual > d.max() {
                        return Err(Error::Extent {
                            input: i,
                            axis,
                            actual,
                            min: d.min(),
                            max: d.max(),
                        });
                    }
                }
            } else {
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
                rows[i] = n as u32;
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
        if self
            .equal_rows
            .iter()
            .any(|&(a, b)| rows[a as usize] != rows[b as usize])
        {
            return Err(Error::Invalid("active input rows differ"));
        }
        let input_extent = |dim: Dim| -> Option<usize> {
            if !dim.is_dynamic() {
                return Some(dim.max());
            }
            self.inputs.iter().zip(&args).find_map(|((slot, _), arg)| {
                slot.dims
                    .as_ref()?
                    .iter()
                    .position(|&d| d == dim)
                    .map(|axis| arg.axes[axis])
            })
        };
        let mut ends = [0; O];
        for &(_, slot, a) in &self.appends {
            let out = &outputs[slot];
            if *out.invalidated {
                return Err(Error::Invalid(
                    "clear or refill invalidated append destination",
                ));
            }
            if *out.active != 0 && out.axes[1] != a.columns {
                return Err(Error::Invalid("append changes row width"));
            }
            let end = (*out.active / a.columns)
                .checked_add(input_extent(a.chunk).unwrap())
                .ok_or(Error::Invalid("append length overflow"))?;
            if end < a.prefix.min() || end > a.prefix.max() {
                return Err(Error::Rows {
                    rows: end,
                    min: a.prefix.min(),
                    max: a.prefix.max(),
                });
            }
            ends[slot] = end;
        }
        let resolve = |dim: Dim| -> Result<usize> {
            input_extent(dim)
                .or_else(|| {
                    self.appends
                        .iter()
                        .find(|(_, _, a)| a.prefix == dim)
                        .map(|&(_, slot, _)| ends[slot])
                })
                .ok_or(Error::Invalid("dynamic dimension has no input binding"))
        };
        for &(_, slot, a) in &self.appends {
            if resolve(a.prefix)? != ends[slot] {
                return Err(Error::Invalid("append prefix lengths differ"));
            }
        }
        for (input, ((slot, _), arg)) in self.inputs.iter().zip(&args).enumerate() {
            if let Some(dims) = &slot.dims {
                for (axis, (&d, &actual)) in dims.iter().zip(arg.axes).enumerate() {
                    let want = resolve(d)?;
                    if actual != want {
                        return Err(Error::Extent {
                            input,
                            axis,
                            actual,
                            min: want,
                            max: want,
                        });
                    }
                }
            }
        }
        let count = |dims: &[Dim]| {
            dims.iter()
                .try_fold(1usize, |n, &d| Ok::<_, Error>(n * resolve(d)?))
        };
        let sizes =
            ws.2.get_mut(..self.geometry.len())
                .ok_or(Error::Invalid("workspace has no stage sizes for plan"))?;
        for (extent, run) in self.geometry.iter().zip(&mut *sizes) {
            run.size.width = 0;
            match extent {
                Extent::Shaped(g) => size_shaped(g, &resolve, run)?,
                Extent::InputRows(source) => run.size.rows = rows[*source as usize],
            }
        }
        for &(stage, slot, a) in &self.appends {
            let size = &mut sizes[stage].size;
            size.width = *outputs[slot].active as u32;
            size.rows = (ends[slot] * a.columns) as u32 - size.width;
        }
        let mut lengths = [0; O];
        for ((width, extent), len) in self.outputs.iter().zip(&mut lengths) {
            *len = match extent {
                Extent::Shaped(s) => count(s)?,
                Extent::InputRows(source) => rows[*source as usize] as usize * width,
            };
        }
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
        let result = match (&self.backend, &mut ws.0) {
            (Batch::Scalar(stages, constants), Queue::Scalar) => {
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
                run_scalar(stages, sizes, &args, constants, &mut dests, scratch)
            }
            #[cfg(tensil_metal)]
            (Batch::Metal(batch), Queue::Metal(queue)) => {
                let scratch = ws.1.metal_handles(&self.scratch)?;
                let args = args.map(|a| match a.memory {
                    BoundMemory::Metal(x) => x,
                    _ => unreachable!(),
                });
                let dests = outputs.each_mut().map(|out| {
                    let OutputMemory::Metal(y) = out.memory else {
                        unreachable!()
                    };
                    y
                });
                let appends = std::array::from_fn(|i| self.appends.iter().any(|a| a.1 == i));
                unsafe {
                    batch.run(
                        queue,
                        self.lookup_inputs.as_deref(),
                        _submit,
                        &dests,
                        appends,
                        scratch,
                        sizes,
                        &args,
                    )
                }
            }
            #[cfg(tensil_cuda)]
            (Batch::Cuda(batch), Queue::Cuda(queue)) => {
                let scratch = ws.1.cuda_scratch(&self.scratch)?;
                let status = queue.index_status(self.checked_index)?;
                let mut buffers = [None; N];
                for (buffer, a) in buffers.iter_mut().zip(&args) {
                    let BoundMemory::Cuda(x) = a.memory else {
                        unreachable!()
                    };
                    *buffer = Some(x.allocation()?);
                }
                for &(_, slot, _) in &self.appends {
                    let out = &outputs[slot];
                    if let OutputMemory::Cuda(y, current, host) = &out.memory {
                        if current.get() == crate::storage::Current::Host {
                            y.upload(host)?;
                        }
                    }
                }
                let mut dests = outputs.each_mut().map(|out| {
                    *out.active = 0;
                    let OutputMemory::Cuda(y, current, _) = &mut out.memory else {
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
                    sizes,
                    &buffers.map(Option::unwrap),
                    status,
                )
            }
            #[cfg(any(tensil_metal, tensil_cuda))]
            _ => {
                return Err(Error::Invalid(
                    "row plan, workspace and I/O backends differ",
                ))
            }
        };
        if let Err(error) = result {
            if matches!(error, Error::Submission(_)) {
                return Err(error);
            }
            for out in &mut outputs {
                *out.active = 0;
                *out.invalidated = true;
            }
            // A checked index failure is reported after the backend drained; only append tails were written.
            if error == CHECKED_INDEX_ERROR {
                for &(stage, slot, _) in &self.appends {
                    *outputs[slot].active = sizes[stage].size.width as usize;
                    *outputs[slot].invalidated = false;
                }
            }
            return Err(error);
        }
        for (i, (out, len)) in outputs.into_iter().zip(lengths).enumerate() {
            if let Extent::Shaped(dims) = &self.outputs[i].1 {
                for (n, &d) in out.axes.iter_mut().zip(dims.iter()) {
                    *n = resolve(d)?;
                }
            }
            *out.active = len;
            *out.invalidated = false;
        }
        Ok(())
    }
}

pub(crate) fn bytes<T: Element>(values: &[T]) -> &[u8] {
    // Element is sealed to padding-free primitives.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }
}

fn bytes_mut<T: Element>(values: &mut [T]) -> &mut [u8] {
    // Element has no padding and every bit pattern is valid.
    unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast(), size_of_val(values)) }
}

// Fills a shaped stage's run sizes from its geometry, with every dimension bound by `resolve`.
fn size_shaped(
    g: &Geometry,
    resolve: &impl Fn(Dim) -> Result<usize>,
    StageRun { size, rhs_offset }: &mut StageRun,
) -> Result<()> {
    let count = |dims: &[Dim]| {
        dims.iter()
            .try_fold(1usize, |n, &d| Ok::<_, Error>(n * resolve(d)?))
    };
    size.rows = count(&g.rows)? as u32;
    if !g.width.is_empty() {
        size.width = count(&g.width)? as u32;
    }
    size.rank = 1;
    size.shape[0] = size.rows;
    size.strides[0] = 1;
    if let Some(q) = g.causal_queries {
        let queries = resolve(q)? as u32;
        if size.width < queries {
            return Err(Error::Invalid(
                "causal mask needs at least as many keys as queries",
            ));
        }
        size.rank = 2;
        size.shape[..2].copy_from_slice(&[queries, size.width]);
    } else if let Some(layouts) = &g.layouts {
        size.rank = g.out.len() as u32;
        for (s, &d) in size.shape.iter_mut().zip(g.out.iter()) {
            *s = resolve(d)? as u32;
        }
        let strides = |source: &[Dim], axes: &[usize], dst: &mut [u32]| -> Result<()> {
            for (s, &i) in dst.iter_mut().zip(axes) {
                *s = if i == usize::MAX {
                    0
                } else {
                    count(&source[i + 1..])? as u32
                };
            }
            Ok(())
        };
        let (source, axes) = match layouts {
            Layouts::RelativeBias => {
                let q = resolve(g.out[g.out.len() - 2])? as u32;
                let k = resolve(g.out[g.out.len() - 1])? as u32;
                if k < q {
                    return Err(Error::Invalid(
                        "relative bias needs at least as many keys as queries",
                    ));
                }
                size.shape[..2].copy_from_slice(&[q, k]);
                size.rank = 2;
                return Ok(());
            }
            Layouts::Concat(axis, extents) => {
                let inner = count(&g.out[axis + 1..])? as u32;
                let widths = extents.map(|n| n * inner);
                size.strides[..3].copy_from_slice(&widths);
                size.width = widths.iter().sum();
                return Ok(());
            }
            Layouts::View(a) => a,
            Layouts::Narrow(a, axis, start) => {
                let offset = start.unwrap_or(resolve(a.0[*axis])? - size.shape[*axis] as usize);
                size.width = (offset * count(&a.0[axis + 1..])?) as u32;
                a
            }
            Layouts::Matmul(a, (source, axes), tail) => {
                *rhs_offset = match tail {
                    Some((dims, len)) => ((resolve(dims[0])? - len) * count(&dims[1..])?) as u32,
                    None => 0,
                };
                strides(source, axes, &mut size.rhs_strides)?;
                a
            }
        };
        strides(source, axes, &mut size.strides)?;
    }
    Ok(())
}

#[cfg(all(test, not(any(tensil_metal, tensil_cuda))))]
mod concat_race {
    include!("concat_race.rs");
}

#[cfg(any(tensil_metal, tensil_cuda))]
fn fixed_concat(extent: &Extent<Arc<Geometry>>, bytes: usize) -> Option<[u32; 3]> {
    let Extent::Shaped(g) = extent else {
        return None;
    };
    let [rows, _] = &*g.out else { return None };
    if rows.is_dynamic() || rows.max() != 512 {
        return None;
    }
    match (bytes, &g.layouts) {
        (2, Some(Layouts::Concat(1, w @ [1024, 768, 64])))
        | (1, Some(Layouts::Concat(1, w @ [3001, 7, 1021]))) => Some(*w),
        _ => None,
    }
}

#[cfg(all(test, any(tensil_cuda, tensil_metal)))]
#[test]
fn concat_requires_fixed_ordered_parts() -> Result<()> {
    for (bytes, widths) in [(2, [1024, 768, 64]), (1, [3001, 7, 1021])] {
        let cols = Dim::from(widths.iter().sum::<u32>() as usize);
        let choose = |rows, axis, parts, size| {
            let mut g = Geometry::flat(&[rows, cols]);
            g.layouts = Some(Layouts::Concat(axis, parts));
            fixed_concat(&Extent::Shaped(Arc::new(g)), size)
        };
        let rows = Dim::from(512);
        assert_eq!(choose(rows, 1, widths, bytes), Some(widths));
        assert_eq!(choose(Dim::dynamic(1..=512)?, 1, widths, bytes), None);
        assert_eq!(choose(511.into(), 1, widths, bytes), None);
        assert_eq!(choose(rows, 0, widths, bytes), None);
        assert_eq!(choose(rows, 1, widths, 3 - bytes), None);
        let [a, b, c] = widths;
        assert_eq!(choose(rows, 1, [b, a, c], bytes), None);
        assert_eq!(choose(rows, 1, [a, b + c, 0], bytes), None);
    }
    Ok(())
}

// The sizes of a matmul whose dimensions are all fixed and whose right side has no tail, which every run shares.
#[cfg(tensil_metal)]
fn fixed_matmul(extent: &Extent<Arc<Geometry>>) -> Option<RunSize> {
    let Extent::Shaped(g) = extent else {
        return None;
    };
    if !matches!(g.layouts, Some(Layouts::Matmul(_, _, None))) {
        return None;
    }
    let fixed = |d: Dim| {
        (!d.is_dynamic())
            .then(|| d.max())
            .ok_or(Error::Invalid("dynamic matmul"))
    };
    let mut run = StageRun::default();
    size_shaped(g, &fixed, &mut run).ok().map(|()| run.size)
}

fn run_scalar(
    stages: &[Step],
    sizes: &[StageRun],
    args: &[&[u8]],
    constants: &[Arc<dyn ConstantData>],
    outputs: &mut [&mut [u8]],
    scratch: &mut [Vec<f32>],
) -> Result<()> {
    let output_start = args.len() + constants.len();
    let scratch_start = output_start + outputs.len();
    for ((stage, src, dst), stage_run) in stages.iter().zip(sizes) {
        let run = &stage_run.size;
        let d = *dst as usize;
        let (a, b, lo, hi, dest) = if d < scratch_start {
            let (a, rest) = outputs.split_at_mut(d - output_start);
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
            if s < output_start {
                return constants[s - args.len()].bytes();
            }
            if s < scratch_start {
                let i = s - output_start;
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
            bytes(data)
        };
        let (width, size) = stage.output_spec();
        let width = if run.width != 0
            && matches!(
                stage,
                Stage::Normalize { .. } | Stage::Point(_) | Stage::Scan { .. }
            ) {
            run.width as usize
        } else {
            width
        };
        let start = if matches!(stage, Stage::Append(..)) {
            run.width as usize * size
        } else {
            0
        };
        let dest = &mut dest[start..][..run.rows as usize * width * size];
        stage.scalar(stage_run, read(*src), dest, read)?;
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
            Self::Append(..) | Self::RelativeBias => (1, size_of::<f32>()),
            Self::View(bytes) | Self::Concat(bytes, _) => (1, *bytes),
            Self::Matmul(_) | Self::Conv2d(..) => (1, 4),
            Self::Copy(c) => (c.row.numel(), [4, 4, 4, 2, 1][c.to as usize]),
            Self::Project(layer) => (layer.widths().1, size_of::<f32>()),
            Self::Embedding(layer, _) => (layer.widths().0, size_of::<f32>()),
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
        stage_run: &StageRun,
        input: &[u8],
        out: &mut [u8],
        read: impl Fn(u32) -> &'a [u8],
    ) -> Result<()> {
        let run = &stage_run.size;
        match self {
            Self::Append(..) => out.copy_from_slice(&input[..out.len()]),
            Self::RelativeBias => {
                let (q, k) = (run.shape[0] as usize, run.shape[1] as usize);
                let rows = elements::<f32>(input).chunks_exact(run.width as usize);
                for (i, (src, dst)) in rows
                    .zip(elements_mut::<f32>(out).chunks_exact_mut(k))
                    .enumerate()
                {
                    let last = k - q + i % q;
                    for (j, value) in dst.iter_mut().enumerate() {
                        *value = src.get(last.wrapping_sub(j)).copied().unwrap_or(0.);
                    }
                }
            }
            Self::Concat(bytes, [b, c]) => {
                let sources = [
                    Some(input),
                    Some(read(*b)),
                    (*c != u32::MAX).then(|| read(*c)),
                ];
                let mut offset = 0;
                for (src, &stride) in sources.into_iter().flatten().zip(&run.strides) {
                    let width = stride as usize * bytes;
                    for (row, part) in out
                        .chunks_exact_mut(run.width as usize * bytes)
                        .zip(src.chunks_exact(width))
                    {
                        row[offset..offset + width].copy_from_slice(part);
                    }
                    offset += width;
                }
            }
            Self::Conv2d(s, rhs) => {
                let [c, h, w] = s.input.map(|v| v as usize);
                let [oh, ow] = s.output.map(|v| v as usize);
                let n = run.rows as usize / oh / ow / s.filter[0] as usize;
                crate::conv::correlate(
                    &TensorView::row_major(elements(input), [n, c, h, w]),
                    &TensorView::row_major(elements(read(*rhs)), s.filter.map(|v| v as usize)),
                    crate::Conv2d {
                        stride: s.stride.map(|v| v as usize),
                        padding: s.padding.map(|v| [v as usize, 0]),
                        dilation: s.dilation.map(|v| v as usize),
                        groups: s.groups as usize,
                    },
                    [oh, ow],
                    &mut elements_mut(out)[..run.rows as usize],
                );
            }
            Self::Matmul(rhs) => {
                let (lhs, rhs) = (elements::<f32>(input), elements::<f32>(read(*rhs)));
                let rhs = &rhs[stage_run.rhs_offset as usize..];
                let r = run.rank as usize;
                let (m, n) = (run.shape[r - 2] as usize, run.shape[r - 1] as usize);
                let (a, b) = (&run.strides, &run.rhs_strides);
                for (mut batch, matrix) in
                    elements_mut::<f32>(out).chunks_exact_mut(m * n).enumerate()
                {
                    let (mut l, mut h) = (0, 0);
                    for i in (0..r - 2).rev() {
                        let extent = run.shape[i] as usize;
                        let coord = batch % extent;
                        l += coord * a[i] as usize;
                        h += coord * b[i] as usize;
                        batch /= extent;
                    }
                    for (i, dst) in matrix.iter_mut().enumerate() {
                        let la = l + (i / n) * a[r - 2] as usize;
                        let rb = h + (i % n) * b[r - 1] as usize;
                        let mut sums = [0.; 2];
                        for k in 0..run.width as usize {
                            sums[k % 2] +=
                                lhs[la + k * a[r - 1] as usize] * rhs[rb + k * b[r - 2] as usize];
                        }
                        *dst = sums[0] + sums[1];
                    }
                }
            }
            Self::View(bytes) => {
                for (i, y) in out.chunks_exact_mut(*bytes).enumerate() {
                    let mut linear = i;
                    let mut src = run.width as usize;
                    for axis in (0..run.rank as usize).rev() {
                        let n = run.shape[axis] as usize;
                        src += linear % n * run.strides[axis] as usize;
                        linear /= n;
                    }
                    y.copy_from_slice(&input[src * bytes..][..*bytes]);
                }
            }
            Self::Copy(c) => (c.scalar)(c.row, input, out),
            Self::Point(p) => {
                let mut point = *p;
                if run.width != 0 {
                    point.width = run.width as usize;
                }
                point.scalar(input, out, run.shape[0] as usize, |a| read(a.slot));
            }
            Self::Indexed(w, s) => {
                s.scalar(w, elements(input), elements(read(s.ids)), elements_mut(out))?
            }
            Self::Reduce(width, op) => op.rows(
                if run.width == 0 {
                    *width
                } else {
                    run.width as usize
                },
                input,
                out,
            ),
            Self::Argsort(width, desc) => index::argsort(*width, *desc, input, out),
            Self::Index(spec) => spec.scalar(input, out, run.width, read)?,
            Self::Unique {
                width,
                capacity,
                fill,
                count,
            } => index::unique(*width, *capacity, *fill, *count, input, out),
            Self::Normalize {
                group, kind, eps, ..
            } => {
                let group = if run.width == 0 {
                    *group
                } else {
                    run.width as usize
                };
                for (x, y) in elements::<f32>(input)
                    .chunks_exact(group)
                    .zip(elements_mut::<f32>(out).chunks_exact_mut(group))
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
                let width = if run.width == 0 {
                    *width
                } else {
                    run.width as usize
                };
                let x = elements::<f32>(&input[..out.len()]);
                TensorView::row_major(x, [x.len() / width, width])
                    .scan_axis_into(1, *op, *reverse, *inclusive, elements_mut::<f32>(out))
                    .unwrap();
            }
            Self::Embedding(table, _checked) => {
                let ids = &elements::<u32>(input)[..run.rows as usize];
                table
                    .gather_rows_into(ids, elements_mut(out))
                    .map_err(|_| CHECKED_INDEX_ERROR)?;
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
