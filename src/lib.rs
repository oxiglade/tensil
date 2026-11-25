use std::fmt;
use std::ops::{RangeInclusive, RangeTo};
use std::sync::{Arc, Mutex};

mod attention;
mod conv;
#[cfg(tensil_cuda)]
mod cuda;
mod fp4;
mod indexed;
#[cfg(tensil_metal)]
mod metal;
mod packed_int;
mod row_ops;
mod tensor;
mod unary;
pub use attention::{scaled_dot_product_attention_into, CausalAttention};
pub use conv::{conv2d_into, Conv2d};
pub use fp4::{MxFp4, NvFp4};
pub use indexed::IndexedLinear;
pub use packed_int::PackedInt;
pub use row_ops::{
    group_norm_into, layer_norm_into, rms_norm_into, rope_in_place, softmax, topk_into,
};
pub use tensor::{dot, Comparison, Tensor};
pub use unary::Unary;
type Result<T> = std::result::Result<T, Error>;

/// A Tensil error that can be returned without allocating.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The active row count is outside the plan's inclusive range.
    Rows { rows: usize, min: usize, max: usize },
    /// Storage is too short. Counts are rows for buffer views, fills, and
    /// prepared runs, and elements for host tensor operations.
    Capacity { needed: usize, available: usize },
    /// The selected backend does not support the request.
    Unsupported(&'static str),
    /// A device API operation failed.
    Device(&'static str),
    /// The caller supplied invalid input or used the API incorrectly.
    Invalid(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Rows { rows, min, max } => {
                write!(f, "active row count {rows} is outside {min}..={max}")
            }
            Self::Capacity { needed, available } => {
                write!(f, "insufficient capacity: need {needed}, have {available}")
            }
            Self::Unsupported(message) | Self::Device(message) | Self::Invalid(message) => {
                f.write_str(message)
            }
        }
    }
}

impl std::error::Error for Error {}

#[derive(Clone)]
pub struct Input {
    id: u64,
    rows: RangeInclusive<usize>,
    width: usize,
}

impl Input {
    fn new(rows: RangeInclusive<usize>, width: usize) -> Self {
        static LAST_ID: Mutex<u64> = Mutex::new(0);
        let mut last = LAST_ID.lock().unwrap();
        *last = last.checked_add(1).expect("input IDs exhausted");
        Self {
            id: *last,
            rows,
            width,
        }
    }
    pub fn like(p: &Projection) -> Self {
        Self::new(p.1.rows.clone(), p.0.widths().1)
    }
    fn elements(&self) -> Result<usize> {
        let len = self
            .rows
            .end()
            .checked_mul(self.width)
            .ok_or(Error::Invalid("buffer too large"))?;
        if self.rows.is_empty()
            || *self.rows.start() == 0
            || len > u32::MAX as usize
            || len > isize::MAX as usize / 4
        {
            return Err(Error::Invalid("unsupported shape"));
        }
        Ok(len)
    }
    pub fn bind<'a>(&'a self, rows: &Rows<'a>) -> Binding<'a> {
        Binding(self, *rows)
    }
}

#[derive(Clone)]
pub struct Linear(Arc<Weights>);
enum Weights {
    Dense { inputs: usize, data: Vec<f32> },
    DenseBf16 { inputs: usize, data: Vec<u16> },
    Mx(MxFp4),
    Nv(NvFp4),
    Int(PackedInt),
}
impl From<NvFp4> for Linear {
    fn from(w: NvFp4) -> Self {
        Self(Arc::new(Weights::Nv(w)))
    }
}
impl From<PackedInt> for Linear {
    fn from(w: PackedInt) -> Self {
        Self(Arc::new(Weights::Int(w)))
    }
}
impl From<MxFp4> for Linear {
    fn from(w: MxFp4) -> Self {
        Self(Arc::new(Weights::Mx(w)))
    }
}
impl Linear {
    /// Weights are row-major, one row per output feature.
    pub fn dense([outputs, inputs]: [usize; 2], data: Vec<f32>) -> Result<Self> {
        if outputs == 0 || inputs == 0 || outputs.checked_mul(inputs) != Some(data.len()) {
            return Err(Error::Invalid("invalid dense weight dimensions"));
        }
        Ok(Self(Arc::new(Weights::Dense { inputs, data })))
    }
    /// Row-major BF16 weight bits, one row per output feature. Activations and accumulation are FP32.
    pub fn dense_bf16([outputs, inputs]: [usize; 2], data: Vec<u16>) -> Result<Self> {
        if outputs == 0 || inputs == 0 || outputs.checked_mul(inputs) != Some(data.len()) {
            return Err(Error::Invalid("invalid dense weight dimensions"));
        }
        Ok(Self(Arc::new(Weights::DenseBf16 { inputs, data })))
    }
    pub fn from_rows<const K: usize>(rows: Vec<[f32; K]>) -> Result<Self> {
        Self::dense([rows.len(), K], rows.into_flattened())
    }

    /// Decode selected weight rows into a caller-owned FP32 matrix on the CPU.
    /// Indices may repeat. Validate all indices and capacity before writing.
    pub fn gather_rows_into<'a>(&self, indices: &[u32], out: &'a mut [f32]) -> Result<Tensor<'a>> {
        let (width, rows) = self.widths();
        if indices.iter().any(|&i| i as usize >= rows) {
            return Err(Error::Invalid("weight row out of range"));
        }
        let shape = [indices.len(), width];
        let active = tensor::output_prefix(out, &shape)?;
        for (&i, dst) in indices.iter().zip(active.chunks_exact_mut(width)) {
            let row = i as usize;
            match self.0.as_ref() {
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
        Ok(Tensor::row_major(active, shape))
    }

    fn widths(&self) -> (usize, usize) {
        match self.0.as_ref() {
            Weights::Dense { inputs, data } => (*inputs, data.len() / inputs),
            Weights::DenseBf16 { inputs, data } => (*inputs, data.len() / inputs),
            Weights::Mx(w) => w.0.widths(),
            Weights::Nv(w) => w.blocks.widths(),
            Weights::Int(w) => (w.inputs, w.parts().1.len()),
        }
    }
    pub fn input(&self, rows: RangeInclusive<usize>) -> Input {
        Input::new(rows, self.widths().0)
    }
    pub fn forward(&self, x: &Input) -> Projection {
        Projection(self.clone(), x.clone())
    }

    fn project(&self, x: &[f32], y: &mut [f32]) {
        match self.0.as_ref() {
            Weights::Dense { data, .. } => tensor::project_dense(data, x, y),
            Weights::DenseBf16 { data, .. } => {
                for (row, dst) in data.chunks_exact(x.len()).zip(y) {
                    *dst = row.iter().zip(x).fold(0., |sum, (&w, &x)| {
                        sum + f32::from_bits(u32::from(w) << 16) * x
                    });
                }
            }
            Weights::Mx(w) => w.project(x, y),
            Weights::Nv(w) => w.project(x, y),
            Weights::Int(w) => w.project(x, y),
        }
    }
}
#[derive(Clone)]
pub struct Projection(Linear, Input);
pub struct Sum(Projection, Input);
#[derive(Clone)]
pub struct Expression(Projection, Option<Input>);
impl Projection {
    pub fn add(&self, r: &Input) -> Sum {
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
        self.prepare_expert(up, b1, down, b2, true)
    }

    /// Prepare an expert without intermediates. Run it with
    /// [`Block::run_into_with_workspace`] and a compatible [`ExpertWorkspace`].
    pub fn prepare_gpt_oss_expert_shared(
        self,
        up: &Projection,
        b1: &[f32],
        down: &Linear,
        b2: &[f32],
    ) -> Result<Block> {
        self.prepare_expert(up, b1, down, b2, false)
    }

    fn prepare_expert(
        self,
        up: &Projection,
        b1: &[f32],
        down: &Linear,
        b2: &[f32],
        owned: bool,
    ) -> Result<Block> {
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
        Input::like(up).elements()?;
        let output = Input::new(x.rows.clone(), width);
        output.elements()?;
        let plan = match self {
            Self::Scalar => Expert::Scalar(Box::new(ScalarExpert {
                up: layer.clone(),
                down: down.clone(),
                b1: b1.into(),
                b2: b2.into(),
            })),
            #[cfg(tensil_metal)]
            Self::Metal => Expert::Metal(metal::Expert::new(layer, down, b1, b2, &x.rows)?),
            #[cfg(tensil_cuda)]
            Self::Cuda => {
                return Err(Error::Unsupported(
                    "prepared gpt-oss experts require Scalar or Metal",
                ))
            }
        };
        Ok(Block {
            device: self,
            x: x.clone(),
            residual: None,
            output,
            kernel: Kernel::Expert {
                plan,
                up_width,
                workspace: if owned {
                    Some(ExpertWorkspace::new(self, up_width, *x.rows.end())?)
                } else {
                    None
                },
            },
        })
    }

    pub fn prepare(self, expr: impl Into<Expression>) -> Result<Block> {
        let Expression(p, r) = expr.into();
        let output = Input::like(&p);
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
            Self::Metal => Kernel::Metal(metal::Plan::new(&layer, &x.rows, r.is_some())?),
            #[cfg(tensil_cuda)]
            Self::Cuda => Kernel::Cuda(cuda::Plan::new(&layer)?),
        };
        Ok(Block {
            device: self,
            x,
            residual: r,
            output,
            kernel,
        })
    }
    pub fn buffer_for(self, spec: &Input) -> Result<Buffer> {
        let len = spec.elements()?;
        let storage = match self {
            Self::Scalar => Storage::Scalar(vec![0.; len].into_boxed_slice()),
            #[cfg(tensil_metal)]
            Self::Metal => Storage::Metal(metal::Buffer::new(len)?),
            #[cfg(tensil_cuda)]
            Self::Cuda => Storage::Cuda(cuda::Buffer::new(len)?),
        };
        Ok(Buffer {
            storage,
            width: spec.width,
            cap: *spec.rows.end(),
        })
    }
}
enum Storage {
    Scalar(Box<[f32]>),
    #[cfg(tensil_metal)]
    Metal(metal::Buffer),
    #[cfg(tensil_cuda)]
    Cuda(cuda::Buffer),
}
pub struct Buffer {
    storage: Storage,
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
        let data: &mut [f32] = match &mut self.storage {
            Storage::Scalar(s) => s.as_mut(),
            #[cfg(tensil_metal)]
            Storage::Metal(b) => b.as_mut_slice(),
            #[cfg(tensil_cuda)]
            Storage::Cuda(b) => b.as_mut_slice(),
        };
        for (i, row) in data[..range.end * self.width]
            .chunks_exact_mut(self.width)
            .enumerate()
        {
            f(i, row);
        }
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
        let data: &[f32] = match &self.buffer.storage {
            Storage::Scalar(s) => s.as_ref(),
            #[cfg(tensil_metal)]
            Storage::Metal(b) => b.as_slice(),
            #[cfg(tensil_cuda)]
            Storage::Cuda(b) => b.as_slice(),
        };
        &data[..self.n * self.buffer.width]
    }
    /// Borrow the active rows for eager CPU arithmetic, including completed device output.
    pub fn as_tensor(&self) -> Tensor<'a> {
        Tensor::row_major(self.as_flat(), [self.n, self.buffer.width])
    }
    pub fn iter(&self) -> std::slice::ChunksExact<'_, f32> {
        self.as_flat().chunks_exact(self.buffer.width)
    }
}
pub struct Binding<'a>(&'a Input, Rows<'a>);
impl<'a> From<Binding<'a>> for [Binding<'a>; 1] {
    fn from(b: Binding<'a>) -> Self {
        [b]
    }
}
enum Kernel {
    Scalar(Linear),
    Expert {
        plan: Expert,
        up_width: usize,
        workspace: Option<ExpertWorkspace>,
    },
    #[cfg(tensil_metal)]
    Metal(metal::Plan),
    #[cfg(tensil_cuda)]
    Cuda(cuda::Plan),
}
enum Expert {
    Scalar(Box<ScalarExpert>),
    #[cfg(tensil_metal)]
    Metal(metal::Expert),
}

/// Reusable intermediates for synchronous expert runs on one device and hidden width.
pub struct ExpertWorkspace {
    up_width: usize,
    cap: usize,
    storage: ExpertStorage,
}

enum ExpertStorage {
    Scalar(Box<[f32]>),
    #[cfg(tensil_metal)]
    Metal(metal::ExpertWorkspace),
}

impl ExpertWorkspace {
    fn new(device: Device, up_width: usize, cap: usize) -> Result<Self> {
        let storage = match device {
            Device::Scalar => ExpertStorage::Scalar(vec![0.; up_width].into_boxed_slice()),
            #[cfg(tensil_metal)]
            Device::Metal => ExpertStorage::Metal(metal::ExpertWorkspace::new(up_width / 2, cap)?),
            #[cfg(tensil_cuda)]
            Device::Cuda => return Err(Error::Unsupported("CUDA expert workspace")),
        };
        Ok(Self {
            up_width,
            cap,
            storage,
        })
    }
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
    x: Input,
    residual: Option<Input>,
    output: Input,
    device: Device,
    kernel: Kernel,
}
impl Block {
    pub fn output_buffer(&self) -> Result<Buffer> {
        self.device.buffer_for(&self.output)
    }

    /// Allocate scratch for this expert's hidden width and maximum row count.
    pub fn expert_workspace(&self) -> Result<ExpertWorkspace> {
        match &self.kernel {
            Kernel::Expert { up_width, .. } => {
                ExpertWorkspace::new(self.device, *up_width, *self.x.rows.end())
            }
            _ => Err(Error::Invalid("expected an expert block")),
        }
    }

    pub fn run_into<'out, 'b, const N: usize>(
        &mut self,
        bindings: impl Into<[Binding<'b>; N]>,
        out: &'out mut Buffer,
    ) -> Result<Rows<'out>> {
        self.run(bindings.into(), out, None)
    }

    /// Run an expert to completion with caller-owned scratch on the same device
    /// and hidden width, with capacity for the active rows.
    pub fn run_into_with_workspace<'out, 'b, const N: usize>(
        &mut self,
        bindings: impl Into<[Binding<'b>; N]>,
        out: &'out mut Buffer,
        workspace: &mut ExpertWorkspace,
    ) -> Result<Rows<'out>> {
        if !matches!(self.kernel, Kernel::Expert { .. }) {
            return Err(Error::Invalid("expected an expert block"));
        }
        self.run(bindings.into(), out, Some(workspace))
    }

    fn run<'out, const N: usize>(
        &mut self,
        bindings: [Binding<'_>; N],
        out: &'out mut Buffer,
        workspace: Option<&mut ExpertWorkspace>,
    ) -> Result<Rows<'out>> {
        let mut x = None;
        let mut r = None;
        for Binding(slot, rows) in bindings {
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
            if slot.width != rows.buffer.width {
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
        if out.width != self.output.width {
            return Err(Error::Invalid("output width"));
        }
        if !self.x.rows.contains(&n) {
            return Err(Error::Rows {
                rows: n,
                min: *self.x.rows.start(),
                max: *self.x.rows.end(),
            });
        }
        let capacity = out.check_capacity(n);
        match (
            &mut self.kernel,
            &x.buffer.storage,
            r.map(|r| &r.buffer.storage),
            &mut out.storage,
        ) {
            (Kernel::Scalar(layer), Storage::Scalar(xs), residual, Storage::Scalar(dst)) => {
                let rs = match residual {
                    Some(Storage::Scalar(rs)) => Some(rs),
                    None => None,
                    #[cfg(any(tensil_metal, tensil_cuda))]
                    _ => return Err(Error::Invalid("device mismatch")),
                };
                capacity?;
                for (i, (input, y)) in xs
                    .chunks_exact(x.buffer.width)
                    .zip(dst.chunks_exact_mut(out.width))
                    .take(n)
                    .enumerate()
                {
                    layer.project(input, y);
                    if let Some(rs) = rs {
                        for (v, skip) in y.iter_mut().zip(&rs[i * out.width..]) {
                            *v = (*v + skip).max(0.);
                        }
                    }
                }
            }
            (
                Kernel::Expert {
                    plan,
                    up_width,
                    workspace: owned,
                },
                xs,
                _,
                dst,
            ) => {
                capacity?;
                let workspace = workspace
                    .or(owned.as_mut())
                    .ok_or(Error::Invalid("missing expert workspace"))?;
                if workspace.up_width != *up_width {
                    return Err(Error::Invalid("expert workspace width"));
                }
                if n > workspace.cap {
                    return Err(Error::Capacity {
                        needed: n,
                        available: workspace.cap,
                    });
                }
                match (plan, &mut workspace.storage, xs, dst) {
                    (
                        Expert::Scalar(plan),
                        ExpertStorage::Scalar(z),
                        Storage::Scalar(xs),
                        Storage::Scalar(dst),
                    ) => {
                        for (input, y) in xs
                            .chunks_exact(x.buffer.width)
                            .zip(dst.chunks_exact_mut(out.width))
                            .take(n)
                        {
                            plan.project(input, y, z);
                        }
                    }
                    #[cfg(tensil_metal)]
                    (
                        Expert::Metal(plan),
                        ExpertStorage::Metal(scratch),
                        Storage::Metal(x),
                        Storage::Metal(out),
                    ) => {
                        plan.run(x, out, n as u32, scratch)?;
                    }
                    #[cfg(any(tensil_metal, tensil_cuda))]
                    _ => return Err(Error::Invalid("device mismatch")),
                }
            }
            #[cfg(tensil_metal)]
            (Kernel::Metal(plan), Storage::Metal(x), residual, Storage::Metal(out)) => {
                let r = match residual {
                    None => None,
                    Some(Storage::Metal(r)) => Some(r),
                    _ => return Err(Error::Invalid("device mismatch")),
                };
                capacity?;
                plan.run(x, r, out, n as u32)?;
            }
            #[cfg(tensil_cuda)]
            (Kernel::Cuda(plan), Storage::Cuda(x), residual, Storage::Cuda(out)) => {
                let r = match residual {
                    None => None,
                    Some(Storage::Cuda(r)) => Some(r),
                    _ => return Err(Error::Invalid("device mismatch")),
                };
                capacity?;
                plan.run(x, r, out, n)?;
            }
            #[cfg(any(tensil_metal, tensil_cuda))]
            _ => return Err(Error::Invalid("device mismatch")),
        }
        Ok(Rows { buffer: out, n })
    }
}
