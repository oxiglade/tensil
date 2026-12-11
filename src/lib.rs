use std::fmt;
use std::ops::{RangeInclusive, RangeTo};
use std::sync::{Arc, Mutex};

mod attention;
#[cfg(tensil_cubecl)]
mod broadcast_binary;
mod conv;
#[cfg(tensil_cuda)]
mod cuda;
mod fp4;
mod indexed;
#[cfg(tensil_metal)]
mod metal;
// Linux has no Metal bridge, so only its tests build the Metal lowering.
#[cfg(all(test, tensil_cuda, tensil_cubecl))]
#[path = "metal/mx.rs"]
mod metal_mx;
mod packed_int;
mod pointwise;
mod reduce;
#[cfg(any(tensil_metal, all(tensil_cuda, tensil_cubecl)))]
mod relative_bias;
mod row_ops;
mod rows;
mod storage;
mod tensor;
mod unary;
pub use attention::{scaled_dot_product_attention_into, CausalAttention};
pub use conv::{conv2d_into, Conv1d, Conv2d, Interpolation, Pool2d};
pub use fp4::{MxFp4, NvFp4};
pub use indexed::IndexedLinear;
pub use packed_int::PackedInt;
pub use pointwise::{Binary, Bitwise, Classify, Logical};
pub use reduce::Reduce;
pub use row_ops::{
    group_norm_into, layer_norm_into, rms_norm_into, rope_in_place, softmax, topk_into, Norm,
};
pub use rows::shape::{Dim, Input, ScanMode, Tensor, NO_INDEX};
pub use rows::RowOutputs as Outputs;
pub use rows::{
    PreparedRows, RowBinding, RowDestination, RowExecution, RowOperand, RowOutput, RowOutputs,
    RowPlan, RowProgram, RunInputs, Scatter,
};
pub use storage::{Element, IoBuffer, Materialize, Workspace};
use storage::{Memory, Queue};
pub use tensor::{dot, Comparison, Layout, Scan, TensorView};
pub use unary::Unary;
type Result<T> = std::result::Result<T, Error>;

/// A Tensil error that can be returned without allocating.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    Shape {
        op: &'static str,
        axis: usize,
        left: Dim,
        right: Dim,
    },
    Extent {
        input: usize,
        axis: usize,
        actual: usize,
        min: usize,
        max: usize,
    },
    /// The active row count is outside the plan's inclusive range.
    Rows { rows: usize, min: usize, max: usize },
    /// Storage is too short. Counts are rows for buffer views, fills, and
    /// prepared runs, and elements for host tensor operations.
    Capacity { needed: usize, available: usize },
    /// The selected backend does not support the request.
    Unsupported(&'static str),
    /// A device API operation failed.
    Device(&'static str),
    /// A submitted operation on this workspace failed.
    Submission(u64),
    /// The caller supplied invalid input or used the API incorrectly.
    Invalid(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape {
                op,
                axis,
                left,
                right,
            } => write!(f, "{op} axis {axis}: {left} differs from {right}"),
            Self::Extent {
                input,
                axis,
                actual,
                min,
                max,
            } => write!(
                f,
                "input {input} axis {axis}: {actual} outside {min}..={max}"
            ),
            Self::Rows { rows, min, max } => {
                write!(f, "active row count {rows} is outside {min}..={max}")
            }
            Self::Capacity { needed, available } => {
                write!(f, "insufficient capacity: need {needed}, have {available}")
            }
            Self::Unsupported(message) | Self::Device(message) | Self::Invalid(message) => {
                f.write_str(message)
            }
            Self::Submission(sequence) => write!(f, "Metal submission {sequence} failed"),
        }
    }
}

impl std::error::Error for Error {}

/// Selects the working element type when building a model's graph. Buffers,
/// including caches, take their type from the graph's input and output handles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum WorkingPrecision {
    #[default]
    F32,
    /// Metal only. Activations, caches and accumulators stay FP32, but prefill rounds some
    /// operands to BF16, as stock BF16 MLX does, so results fall outside FP32 tolerances
    /// (the Qwen2.5-1.5B harness's 0.002 logit gate; observed max-abs 0.045 to 0.106).
    ///
    /// Only calls with 32 rows or more round. Rounding applies to the inputs of dense
    /// BF16-weight projections whose input count is a multiple of 16 and output count a
    /// multiple of 64, and to Q, K and V inside fused causal prefill attention. Calls with
    /// fewer rows, such as decode, round nothing, so one prepared plan has FP32 inputs at
    /// 31 rows and BF16-rounded inputs at 32. One-row calls run the same FP32 attention
    /// as an `F32` plan. Past 513 keys, that is `decode_vector` under
    /// `TENSIL_DECODE_SPLIT=vector`; the split-key decode kernel under `on` or a key count
    /// from 16 to 128, up to 2048 keys with 12 query heads (192 threadgroups of at most
    /// 128 keys); and otherwise, including `off` or unset, unfused FP32 stages, as for 2
    /// to 31 rows. At any row count, RMSNorm with gain and the
    /// Q/K/V bias, RoPE and cache append run as fused FP32 kernels, so results are not
    /// bit-identical to an `F32` workspace. Preparing a graph fails with
    /// `Error::Unsupported` when these kernels are unavailable or fail their load checks.
    ///
    /// A graph whose scratch exceeds its limit is rescheduled without fused stages: it
    /// keeps the BF16 GEMMs but runs attention, the Q/K/V bias, RoPE and cache append,
    /// and RMSNorm as separate FP32 stages. Precision is fixed when a graph is prepared,
    /// so `reserve_workspace` into a workspace of the other precision still runs the
    /// plan's own precision.
    Bf16Inputs,
}

impl std::str::FromStr for WorkingPrecision {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "fp32" => Ok(Self::F32),
            "bf16-inputs" => Ok(Self::Bf16Inputs),
            "bf16" => Err(Error::Unsupported(
                "BF16 working precision is not implemented",
            )),
            _ => Err(Error::Invalid("unknown working precision")),
        }
    }
}

impl fmt::Display for WorkingPrecision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::F32 => f.write_str("fp32"),
            Self::Bf16Inputs => f.write_str("bf16-inputs"),
        }
    }
}

#[derive(Clone)]
pub struct RowInput {
    id: u64,
    rows: RangeInclusive<usize>,
    width: usize,
    dims: Option<Arc<[Dim]>>,
}

impl RowInput {
    fn new(rows: RangeInclusive<usize>, width: usize) -> Self {
        static LAST_ID: Mutex<u64> = Mutex::new(0);
        let mut last = LAST_ID.lock().unwrap();
        *last = last.checked_add(1).expect("input IDs exhausted");
        Self {
            id: *last,
            rows,
            width,
            dims: None,
        }
    }

    fn elements(&self) -> Result<usize> {
        let len = self
            .rows
            .end()
            .checked_mul(self.width)
            .ok_or(Error::Invalid("buffer too large"))?;
        if self.width == 0
            || self.rows.is_empty()
            || *self.rows.start() == 0
            || len > u32::MAX as usize
            || len > isize::MAX as usize / 4
        {
            return Err(Error::Invalid("unsupported shape"));
        }
        Ok(len)
    }
}

impl RowInput {
    pub fn matrix(rows: RangeInclusive<usize>, width: usize) -> Result<Self> {
        let input = Self::new(rows, width);
        input.elements()?;
        Ok(input)
    }
    pub fn like(p: &Projection) -> Self {
        Self::new(p.1.rows.clone(), p.0.widths().1)
    }
    pub fn bind<'a>(&'a self, rows: &Rows<'a>) -> Binding<'a> {
        Binding {
            slot: self,
            buffer: &rows.buffer.storage,
            width: rows.buffer.width,
            n: rows.n,
        }
    }

    /// Bind the filled prefix as whole rows of this input's width.
    pub fn bind_io<'a>(&'a self, buffer: &'a IoBuffer<1>) -> Result<Binding<'a>> {
        if !buffer.active.is_multiple_of(self.width) {
            return Err(Error::Invalid("partial input row"));
        }
        Ok(Binding {
            slot: self,
            buffer,
            width: self.width,
            n: buffer.active / self.width,
        })
    }
}

#[derive(Clone)]
pub struct Linear(Arc<LinearStorage>);
struct LinearStorage {
    host: Weights,
    #[cfg(any(tensil_cuda, tensil_metal))]
    device: Mutex<std::sync::Weak<DeviceWeights>>,
}
#[cfg(tensil_cuda)]
use cuda::DeviceWeights;
#[cfg(tensil_metal)]
use metal::DeviceWeights;
enum Weights {
    Dense { inputs: usize, data: Vec<f32> },
    DenseBf16 { inputs: usize, data: Vec<u16> },
    Mx(MxFp4),
    Nv(NvFp4),
    Int(PackedInt),
}
impl From<NvFp4> for Linear {
    fn from(w: NvFp4) -> Self {
        Self::new(Weights::Nv(w))
    }
}
impl From<PackedInt> for Linear {
    fn from(w: PackedInt) -> Self {
        Self::new(Weights::Int(w))
    }
}
impl From<MxFp4> for Linear {
    fn from(w: MxFp4) -> Self {
        Self::new(Weights::Mx(w))
    }
}
impl Linear {
    fn new(host: Weights) -> Self {
        Self(Arc::new(LinearStorage {
            host,
            #[cfg(any(tensil_cuda, tensil_metal))]
            device: Mutex::default(),
        }))
    }

    #[cfg(any(tensil_cuda, tensil_metal))]
    fn device_weights(&self) -> Result<Arc<DeviceWeights>> {
        let mut cached = self.0.device.lock().unwrap();
        if let Some(weights) = cached.upgrade() {
            return Ok(weights);
        }
        let weights = Arc::new(DeviceWeights::new(self)?);
        *cached = Arc::downgrade(&weights);
        Ok(weights)
    }

    #[cfg(any(tensil_cuda, tensil_metal))]
    fn encoded_parts(&self) -> (u32, &[u8], &[u8]) {
        use rows::bytes;
        match &self.0.host {
            Weights::Dense { data, .. } => (0, bytes(data), &[]),
            Weights::DenseBf16 { data, .. } => (1, bytes(data), &[]),
            Weights::Int(w) => (u32::from(w.bits), w.parts().0, bytes(w.parts().1)),
            Weights::Mx(w) => (9, &w.0.codes, &w.0.scales),
            Weights::Nv(w) => (10, &w.blocks.codes, &w.blocks.scales),
        }
    }

    /// Weights are row-major, one row per output feature.
    pub fn dense([outputs, inputs]: [usize; 2], data: Vec<f32>) -> Result<Self> {
        if outputs == 0 || inputs == 0 || outputs.checked_mul(inputs) != Some(data.len()) {
            return Err(Error::Invalid("invalid dense weight dimensions"));
        }
        Ok(Self::new(Weights::Dense { inputs, data }))
    }
    /// Row-major BF16 weight bits, one row per output feature. Activations and accumulation are FP32.
    pub fn dense_bf16([outputs, inputs]: [usize; 2], data: Vec<u16>) -> Result<Self> {
        if outputs == 0 || inputs == 0 || outputs.checked_mul(inputs) != Some(data.len()) {
            return Err(Error::Invalid("invalid dense weight dimensions"));
        }
        Ok(Self::new(Weights::DenseBf16 { inputs, data }))
    }
    pub fn from_rows<const K: usize>(rows: Vec<[f32; K]>) -> Result<Self> {
        Self::dense([rows.len(), K], rows.into_flattened())
    }

    /// Decode selected weight rows into a caller-owned FP32 matrix on the CPU.
    /// Indices may repeat. Validate all indices and capacity before writing.
    pub fn gather_rows_into<'a>(
        &self,
        indices: &[u32],
        out: &'a mut [f32],
    ) -> Result<TensorView<'a>> {
        let (width, rows) = self.widths();
        if indices.iter().any(|&i| i as usize >= rows) {
            return Err(Error::Invalid("weight row out of range"));
        }
        let shape = [indices.len(), width];
        let active = tensor::output_prefix(out, &shape)?;
        for (&i, dst) in indices.iter().zip(active.chunks_exact_mut(width)) {
            let row = i as usize;
            match &self.0.host {
                Weights::Dense { data, .. } => dst.copy_from_slice(&data[row * width..][..width]),
                Weights::DenseBf16 { data, .. } => {
                    for (dst, &bits) in dst.iter_mut().zip(&data[row * width..]) {
                        *dst = f32::from_bits(u32::from(bits) << 16);
                    }
                }
                Weights::Mx(w) => w.decode_row(row, dst),
                Weights::Nv(w) => w.decode_row(row, dst),
                Weights::Int(w) => w.decode_row(row, dst),
            }
        }
        Ok(TensorView::row_major(active, shape))
    }

    fn widths(&self) -> (usize, usize) {
        match &self.0.host {
            Weights::Dense { inputs, data } => (*inputs, data.len() / inputs),
            Weights::DenseBf16 { inputs, data } => (*inputs, data.len() / inputs),
            Weights::Mx(w) => w.0.widths(),
            Weights::Nv(w) => w.blocks.widths(),
            Weights::Int(w) => (w.inputs, w.parts().1.len()),
        }
    }
    pub fn input(&self, rows: RangeInclusive<usize>) -> RowInput {
        RowInput::new(rows, self.widths().0)
    }
    pub fn forward(&self, x: &RowInput) -> Projection {
        Projection(self.clone(), x.clone())
    }

    fn project(&self, x: &[f32], y: &mut [f32]) {
        match &self.0.host {
            Weights::Dense { data, .. } => tensor::project_dense(data, x, y, |w| w),
            Weights::DenseBf16 { data, .. } => {
                tensor::project_dense(data, x, y, |w| f32::from_bits(u32::from(w) << 16))
            }
            Weights::Mx(w) => w.project(x, y),
            Weights::Nv(w) => w.project(x, y),
            Weights::Int(w) => w.project(x, y),
        }
    }
}
#[derive(Clone)]
pub struct Projection(Linear, RowInput);
pub struct Sum(Projection, RowInput);
#[derive(Clone)]
pub struct Expression(Projection, Option<RowInput>);
impl Projection {
    pub fn add(&self, r: &RowInput) -> Sum {
        Sum(self.clone(), r.clone())
    }
}
impl Sum {
    pub fn relu(self) -> Expression {
        Expression(self.0, Some(self.1))
    }
}
impl From<&Projection> for Expression {
    fn from(p: &Projection) -> Self {
        Self(p.clone(), None)
    }
}
impl From<&Expression> for Expression {
    fn from(e: &Expression) -> Self {
        e.clone()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    Scalar,
    #[cfg(tensil_metal)]
    Metal,
    #[cfg(tensil_cuda)]
    Cuda,
}
impl Device {
    /// Prepare two projections with gpt-oss's interleaved, clipped SwiGLU and both biases.
    pub fn prepare_gpt_oss_expert(
        self,
        up: &Projection,
        b1: &[f32],
        down: &Linear,
        b2: &[f32],
    ) -> Result<Block> {
        let plan = self.prepare_gpt_oss_expert_plan(up, b1, down, b2)?;
        let mut workspace = self.workspace()?;
        plan.reserve_workspace(&mut workspace)?;
        Ok(Block { workspace, plan })
    }

    /// Prepare an expert for a caller-owned workspace. Reserve its scratch before running.
    pub fn prepare_gpt_oss_expert_plan(
        self,
        up: &Projection,
        b1: &[f32],
        down: &Linear,
        b2: &[f32],
    ) -> Result<ProjectionPlan> {
        let Projection(layer, x) = up;
        let (k, up_width) = layer.widths();
        let (h, width) = down.widths();
        if x.width != k
            || h.checked_mul(2) != Some(up_width)
            || b1.len() != up_width
            || b2.len() != width
        {
            return Err(Error::Invalid("incompatible expert dimensions"));
        }
        x.elements()?;
        RowInput::like(up).elements()?;
        let output = RowInput::new(x.rows.clone(), width);
        output.elements()?;
        let kernel = match self {
            Self::Scalar => Kernel::ScalarExpert(Box::new(ScalarExpert {
                up: layer.clone(),
                down: down.clone(),
                b1: b1.into(),
                b2: b2.into(),
            })),
            #[cfg(tensil_metal)]
            Self::Metal => {
                Kernel::MetalExpert(metal::Expert::new(layer, down, b1, b2, &x.rows)?, up_width)
            }
            #[cfg(tensil_cuda)]
            Self::Cuda => {
                return Err(Error::Unsupported(
                    "prepared gpt-oss experts require Scalar or Metal",
                ))
            }
        };
        Ok(ProjectionPlan {
            device: self,
            x: x.clone(),
            residual: None,
            output,
            kernel,
        })
    }

    pub fn prepare(self, expr: impl Into<Expression>) -> Result<Block> {
        let plan = self.prepare_projection(expr)?;
        let mut workspace = self.workspace()?;
        plan.reserve_workspace(&mut workspace)?;
        Ok(Block { plan, workspace })
    }

    /// Prepare a projection without reserving a queue. Supply a workspace at run time.
    pub fn prepare_projection(self, expr: impl Into<Expression>) -> Result<ProjectionPlan> {
        let Expression(p, r) = expr.into();
        let output = RowInput::like(&p);
        let Projection(layer, x) = p;
        x.elements()?;
        output.elements()?;
        if x.width != layer.widths().0
            || r.as_ref()
                .is_some_and(|r| r.width != output.width || r.rows != output.rows)
        {
            return Err(Error::Invalid("incompatible input specs"));
        }
        let kernel = match self {
            Self::Scalar => Kernel::Scalar(layer),
            #[cfg(tensil_metal)]
            Self::Metal => Kernel::Metal(metal::Plan::new(&layer, &x.rows, r.is_some(), false)?),
            #[cfg(tensil_cuda)]
            Self::Cuda => {
                Kernel::Cuda(cuda::Plan::new(&layer, x.rows.contains(&1) && r.is_none())?)
            }
        };
        Ok(ProjectionPlan {
            device: self,
            x,
            residual: r,
            output,
            kernel,
        })
    }
    pub fn buffer_for(self, spec: &RowInput) -> Result<Buffer> {
        Ok(Buffer {
            storage: self.reserve_io(spec.elements()?)?,
            width: spec.width,
            cap: *spec.rows.end(),
        })
    }
}
pub struct Buffer {
    storage: IoBuffer<1>,
    width: usize,
    cap: usize,
}
impl Buffer {
    fn check_capacity(&self, needed: usize) -> Result<()> {
        if needed > self.cap {
            return Err(Error::Capacity {
                needed,
                available: self.cap,
            });
        }
        Ok(())
    }

    pub fn view(&self, range: RangeTo<usize>) -> Result<Rows<'_>> {
        self.check_capacity(range.end)?;
        Ok(Rows {
            buffer: self,
            n: range.end,
        })
    }
    pub fn fill_rows(
        &mut self,
        range: RangeTo<usize>,
        mut f: impl FnMut(usize, &mut [f32]),
    ) -> Result<Rows<'_>> {
        self.check_capacity(range.end)?;
        let data = self.storage.host_mut();
        for (i, row) in data[..range.end * self.width]
            .chunks_exact_mut(self.width)
            .enumerate()
        {
            f(i, row);
        }
        self.storage.active = range.end * self.width;
        Ok(Rows {
            buffer: self,
            n: range.end,
        })
    }
}
#[derive(Clone, Copy)]
pub struct Rows<'a> {
    buffer: &'a Buffer,
    n: usize,
}
impl<'a> Rows<'a> {
    pub fn len(&self) -> usize {
        self.n
    }
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }
    pub fn as_flat(&self) -> &'a [f32] {
        &self.buffer.storage.host()[..self.n * self.buffer.width]
    }
    /// Borrow the active rows for eager CPU arithmetic, including completed device output.
    pub fn as_tensor(&self) -> TensorView<'a> {
        TensorView::row_major(self.as_flat(), [self.n, self.buffer.width])
    }
    pub fn iter(&self) -> std::slice::ChunksExact<'_, f32> {
        self.as_flat().chunks_exact(self.buffer.width)
    }
}
#[derive(Clone, Copy)]
pub struct Binding<'a> {
    slot: &'a RowInput,
    buffer: &'a IoBuffer<1>,
    width: usize,
    n: usize,
}
impl<'a> From<Binding<'a>> for [Binding<'a>; 1] {
    fn from(b: Binding<'a>) -> Self {
        [b]
    }
}
enum Kernel {
    Scalar(Linear),
    ScalarExpert(Box<ScalarExpert>),
    #[cfg(tensil_metal)]
    Metal(metal::Plan),
    #[cfg(tensil_metal)]
    MetalExpert(metal::Expert, usize),
    #[cfg(tensil_cuda)]
    Cuda(cuda::Plan),
}
struct ScalarExpert {
    up: Linear,
    down: Linear,
    b1: Box<[f32]>,
    b2: Box<[f32]>,
}
impl ScalarExpert {
    fn project(&self, x: &[f32], y: &mut [f32], z: &mut [f32]) {
        self.up.project(x, z);
        let h = z.len() / 2;
        for j in 0..h {
            let g = (z[2 * j] + self.b1[2 * j]).clamp(f32::NEG_INFINITY, 7.);
            let v = (z[2 * j + 1] + self.b1[2 * j + 1]).clamp(-7., 7.);
            z[j] = (g * (1. / (1. + (-1.702 * g).exp()))) * (v + 1.);
        }
        self.down.project(&z[..h], y);
        for (v, bias) in y.iter_mut().zip(&self.b2) {
            *v += bias;
        }
    }
}
pub struct Block {
    workspace: Workspace,
    plan: ProjectionPlan,
}

pub struct ProjectionPlan {
    x: RowInput,
    residual: Option<RowInput>,
    output: RowInput,
    device: Device,
    kernel: Kernel,
}
impl Block {
    pub fn output_buffer(&self) -> Result<Buffer> {
        self.plan.device.buffer_for(&self.plan.output)
    }
    pub fn run_into<'out, 'b, const N: usize>(
        &mut self,
        bindings: impl Into<[Binding<'b>; N]>,
        out: &'out mut Buffer,
    ) -> Result<Rows<'out>> {
        if out.width != self.plan.output.width {
            return Err(Error::Invalid("output width"));
        }
        self.plan
            .run_into(&mut self.workspace, bindings, &mut out.storage)?;
        if let Err(e) = out.storage.read() {
            out.storage.active = 0;
            return Err(e);
        }
        Ok(Rows {
            n: out.storage.active / out.width,
            buffer: out,
        })
    }
}

impl ProjectionPlan {
    /// Grow the workspace to fit this plan's maximum batch. Runs never grow it.
    pub fn reserve_workspace(&self, ws: &mut Workspace) -> Result<()> {
        match (&self.kernel, &mut ws.0, &mut ws.1) {
            (Kernel::ScalarExpert(plan), Queue::Scalar, scratch) => {
                scratch.reserve_scalar(&[plan.b1.len()])?;
            }
            #[cfg(tensil_metal)]
            (Kernel::MetalExpert(_, width), Queue::Metal(_), scratch) => {
                let z = self.x.rows.end() * width;
                scratch.reserve_metal(&[z, z / 2])?;
            }
            (Kernel::Scalar(_), Queue::Scalar, _) => (),
            #[cfg(tensil_metal)]
            (Kernel::Metal(_), Queue::Metal(_), _) => (),
            #[cfg(tensil_cuda)]
            (Kernel::Cuda(p), Queue::Cuda(q), _) => p.reserve(q, *self.x.rows.end())?,
            #[cfg(any(tensil_metal, tensil_cuda))]
            _ => return Err(Error::Invalid("device mismatch")),
        }
        Ok(())
    }

    /// Write whole rows into a resident output; no host read is implied. Capacity
    /// errors count rows. All input and output buffers must match the workspace.
    pub fn run_into<'b, const N: usize>(
        &mut self,
        ws: &mut Workspace,
        bindings: impl Into<[Binding<'b>; N]>,
        out: &mut IoBuffer<1>,
    ) -> Result<()> {
        let mut x = None;
        let mut r = None;
        for rows in bindings.into() {
            let slot = rows.slot;
            let target = if slot.id == self.x.id {
                &mut x
            } else if self.residual.as_ref().is_some_and(|s| slot.id == s.id) {
                &mut r
            } else {
                return Err(Error::Invalid("unexpected input"));
            };
            if target.replace(rows).is_some() {
                return Err(Error::Invalid("duplicate input"));
            }
            if slot.width != rows.width {
                return Err(Error::Invalid("input width"));
            }
        }
        let x = x.ok_or(Error::Invalid("missing input"))?;
        if self
            .residual
            .as_ref()
            .is_some_and(|slot| slot.id == self.x.id)
        {
            r = Some(x);
        }
        let n = x.n;
        if self.residual.is_some() && r.is_none() {
            return Err(Error::Invalid("missing residual"));
        }
        if r.is_some_and(|r| r.n != n) {
            return Err(Error::Invalid("input and residual row counts differ"));
        }
        if !self.x.rows.contains(&n) {
            return Err(Error::Rows {
                rows: n,
                min: *self.x.rows.start(),
                max: *self.x.rows.end(),
            });
        }
        let width = self.output.width;
        let available = out.capacity / width;
        let capacity = if n > available {
            Err(Error::Capacity {
                needed: n,
                available,
            })
        } else {
            Ok(())
        };
        match (
            &mut self.kernel,
            &mut ws.0,
            &x.buffer.memory,
            r.map(|r| &r.buffer.memory),
            &mut out.memory,
        ) {
            (
                Kernel::Scalar(layer),
                Queue::Scalar,
                Memory::Scalar(xs),
                residual,
                Memory::Scalar(dst),
            ) => {
                let rs = match residual {
                    Some(Memory::Scalar(rs)) => Some(rs),
                    None => None,
                    #[cfg(any(tensil_metal, tensil_cuda))]
                    _ => return Err(Error::Invalid("device mismatch")),
                };
                capacity?;
                for (i, (input, y)) in xs
                    .chunks_exact(x.width)
                    .zip(dst.chunks_exact_mut(width))
                    .take(n)
                    .enumerate()
                {
                    layer.project(input, y);
                    if let Some(rs) = rs {
                        for (v, skip) in y.iter_mut().zip(&rs[i * width..]) {
                            *v = (*v + skip).max(0.);
                        }
                    }
                }
            }
            (
                Kernel::ScalarExpert(plan),
                Queue::Scalar,
                Memory::Scalar(xs),
                _,
                Memory::Scalar(dst),
            ) => {
                capacity?;
                let hidden = plan.b1.len();
                let z = &mut ws.1.scalar_slots(&[hidden])?[0][..hidden];
                for (input, y) in xs
                    .chunks_exact(x.width)
                    .zip(dst.chunks_exact_mut(width))
                    .take(n)
                {
                    plan.project(input, y, z);
                }
            }
            #[cfg(tensil_metal)]
            (
                Kernel::MetalExpert(plan, hidden2),
                Queue::Metal(queue),
                Memory::Metal(x),
                None,
                Memory::Metal(dst),
            ) => {
                capacity?;
                let z = n * *hidden2;
                let scratch = ws.1.metal_handles(&[z, z / 2])?;
                if let Err(e) = plan.run(queue, scratch, x, dst, n as u32) {
                    if !matches!(e, Error::Submission(_)) {
                        out.active = 0;
                    }
                    return Err(e);
                }
            }
            #[cfg(tensil_metal)]
            (
                Kernel::Metal(plan),
                Queue::Metal(ws),
                Memory::Metal(x),
                residual,
                Memory::Metal(dst),
            ) => {
                let r = match residual {
                    None => None,
                    Some(Memory::Metal(r)) => Some(r),
                    _ => return Err(Error::Invalid("device mismatch")),
                };
                capacity?;
                if let Err(e) = plan.run(ws, x, r, dst, n as u32) {
                    if !matches!(e, Error::Submission(_)) {
                        out.active = 0;
                    }
                    return Err(e);
                }
            }
            #[cfg(tensil_cuda)]
            (
                Kernel::Cuda(plan),
                Queue::Cuda(ws),
                Memory::Cuda { .. },
                None | Some(Memory::Cuda { .. }),
                Memory::Cuda {
                    allocation,
                    current,
                    ..
                },
            ) => {
                capacity?;
                let x = x.buffer.cuda_input(n * x.width)?;
                let r = r.map(|r| r.buffer.cuda_input(n * r.width)).transpose()?;
                out.active = 0;
                plan.run(ws, x, r, allocation, n)?;
                current.set(storage::Current::Device);
            }
            #[cfg(any(tensil_metal, tensil_cuda))]
            _ => return Err(Error::Invalid("device mismatch")),
        }
        out.active = n * width;
        Ok(())
    }
}
