use crate::pointwise::{Arg, Op, Point};
use crate::{
    Binary, Bitwise, Classify, Comparison, Element, Error, Input, IoBuffer, Layout, Linear,
    Logical, Memory, Queue, Result, Scan, Tensor, Unary, Workspace,
};
use std::marker::PhantomData;

/// A straight-line program over a variable number of independent rows.
pub struct RowProgram<T: Element = f32, I: Element = f32> {
    inputs: Vec<(Input, u32)>,
    width: usize,
    stages: Vec<Stage>,
    output: PhantomData<fn(I) -> T>,
}

enum Stage {
    Copy(CopyRow),
    Project(Linear),
    Point(Point),
    Scan {
        width: usize,
        op: Scan,
        reverse: bool,
        inclusive: bool,
    },
}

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
            inputs: vec![(input.clone(), T::CODE)],
            width: input.width,
            stages: Vec::new(),
            output: PhantomData,
        })
    }
}

impl<I: Element> RowProgram<f32, I> {
    pub fn project(mut self, weights: &Linear) -> Result<Self> {
        let (inputs, outputs) = weights.widths();
        if self.width != inputs {
            return Err(Error::Invalid("projection input width differs from row"));
        }
        self.width = outputs;
        self.stages.push(Stage::Project(weights.clone()));
        Ok(self)
    }

    pub fn unary(self, op: Unary) -> Self {
        self.point(Op::Unary(op), Arg::NONE, Arg::NONE)
    }

    /// Scan each row across its columns, with the same semantics as `Tensor::scan_axis_into`.
    pub fn scan(mut self, op: Scan, reverse: bool, inclusive: bool) -> Self {
        self.stages.push(Stage::Scan {
            width: self.width,
            op,
            reverse,
            inclusive,
        });
        self
    }

    pub fn nan_to_num(self, nan: f32, posinf: f32, neginf: f32) -> Self {
        self.point(Op::NanToNum([nan, posinf, neginf]), Arg::NONE, Arg::NONE)
    }

    pub fn leaky_relu(self, slope: f32) -> Self {
        self.point(Op::LeakyRelu(slope), Arg::NONE, Arg::NONE)
    }

    /// Apply xIELU with learned (pre-softplus) negative and positive coefficients.
    pub fn xielu(self, alpha_n: f32, alpha_p: f32, beta: f32, eps: f32) -> Self {
        self.point(
            Op::Xielu([
                beta + Unary::Softplus.apply(alpha_n),
                Unary::Softplus.apply(alpha_p),
                beta,
                eps,
            ]),
            Arg::NONE,
            Arg::NONE,
        )
    }

    /// Cap the gate above `limit`, clip `up` to ±limit, then compute
    /// `gate * sigmoid(slope * gate) * (up + offset)`.
    pub fn clamped_swiglu(
        mut self,
        up: &Input,
        limit: f32,
        slope: f32,
        offset: f32,
    ) -> Result<Self> {
        if !(limit.is_finite() && limit >= 0.) {
            return Err(Error::Invalid("invalid SwiGLU limit"));
        }
        let b = self.arg::<f32>(up)?;
        Ok(self.point(Op::ClampedSwiGlu([limit, slope, offset]), b, Arg::NONE))
    }

    pub fn binary(mut self, op: Binary, rhs: &Input) -> Result<Self> {
        let b = self.arg::<f32>(rhs)?;
        Ok(self.point(Op::Binary(op), b, Arg::NONE))
    }

    pub fn clip(mut self, min: &Input, max: &Input) -> Result<Self> {
        let b = self.arg::<f32>(min)?;
        let c = self.arg::<f32>(max)?;
        Ok(self.point(Op::Clip, b, c))
    }

    pub fn compare(mut self, op: Comparison, rhs: &Input) -> Result<RowProgram<u8, I>> {
        let b = self.arg::<f32>(rhs)?;
        Ok(self.point(Op::Compare(op), b, Arg::NONE))
    }

    /// For finite inputs, compare `abs(a - b) <= atol + rtol * abs(b)` with FP32
    /// rounding at each operation, including subnormals. Equal infinities match;
    /// two NaNs match only with `equal_nan`.
    pub fn is_close(
        mut self,
        rhs: &Input,
        rtol: f32,
        atol: f32,
        equal_nan: bool,
    ) -> Result<RowProgram<u8, I>> {
        if !(rtol.is_finite() && atol.is_finite() && rtol >= 0. && atol >= 0.) {
            return Err(Error::Invalid("tolerances must be finite and nonnegative"));
        }
        let b = self.arg::<f32>(rhs)?;
        Ok(self.point(
            Op::Close([rtol, atol, u8::from(equal_nan) as f32]),
            b,
            Arg::NONE,
        ))
    }

    pub fn classify(self, op: Classify) -> RowProgram<u8, I> {
        self.point(Op::Classify(op), Arg::NONE, Arg::NONE)
    }
}

impl<I: Element> RowProgram<u8, I> {
    pub fn logical(mut self, op: Logical, rhs: &Input) -> Result<Self> {
        let b = self.arg::<u8>(rhs)?;
        Ok(self.point(Op::Logical(op), b, Arg::NONE))
    }

    pub fn logical_not(self) -> Self {
        self.point(Op::Not, Arg::NONE, Arg::NONE)
    }

    /// Copy `yes` for a nonzero mask byte or `no` for zero, preserving the selected bits.
    pub fn select<U: Element>(mut self, yes: &Input, no: &Input) -> Result<RowProgram<U, I>> {
        let b = self.arg::<U>(yes)?;
        let c = self.arg::<U>(no)?;
        Ok(self.point(Op::Select(U::CODE), b, c))
    }
}

impl<I: Element> RowProgram<u32, I> {
    pub fn bitwise(mut self, op: Bitwise, rhs: &Input) -> Result<Self> {
        let b = self.arg::<u32>(rhs)?;
        Ok(self.point(Op::Bitwise(op), b, Arg::NONE))
    }

    pub fn bitwise_not(self) -> Self {
        self.point(Op::Invert, Arg::NONE, Arg::NONE)
    }
}

impl<T: Element, I: Element> RowProgram<T, I> {
    fn arg<A: Element>(&mut self, input: &Input) -> Result<Arg> {
        input.elements()?;
        let shared = input.rows == (1..=1);
        if (!shared && input.rows != self.inputs[0].0.rows)
            || (input.width != 1 && input.width != self.width)
        {
            return Err(Error::Invalid(
                "row operand cannot broadcast to stage shape",
            ));
        }
        let slot = if let Some(i) = self.inputs.iter().position(|(s, _)| s.id == input.id) {
            if self.inputs[i].1 != A::CODE {
                return Err(Error::Invalid("row operand has conflicting element types"));
            }
            i
        } else {
            self.inputs.push((input.clone(), A::CODE));
            self.inputs.len() - 1
        };
        Ok(Arg {
            slot: u32::try_from(slot).map_err(|_| Error::Invalid("too many operands"))?,
            row: if shared { 0 } else { input.width as u32 },
            col: u32::from(input.width != 1),
        })
    }

    fn point<U: Element>(mut self, op: Op, b: Arg, c: Arg) -> RowProgram<U, I> {
        self.stages.push(Stage::Point(Point {
            op,
            b,
            c,
            width: self.width,
        }));
        self.retype()
    }

    fn retype<U: Element>(self) -> RowProgram<U, I> {
        RowProgram {
            inputs: self.inputs,
            width: self.width,
            stages: self.stages,
            output: PhantomData,
        }
    }

    /// Materialize the same checked view of each input row.
    pub fn copy(self, row: Layout<1>) -> Result<Self> {
        if row.data != self.width || row.numel() == 0 {
            return Err(Error::Invalid(
                "row copy needs a nonempty view of the input width",
            ));
        }
        Ok(self.map::<T>(row))
    }

    pub fn cast<U: Element>(self) -> RowProgram<U, I> {
        let row = Layout::row_major(self.width, [self.width]);
        self.map::<U>(row)
    }

    fn map<U: Element>(mut self, row: Layout<1>) -> RowProgram<U, I> {
        self.stages.push(Stage::Copy(CopyRow {
            row,
            #[cfg(any(tensil_metal, tensil_cuda))]
            from: T::CODE,
            to: U::CODE,
            scalar: copy_rows::<T, U>,
        }));
        self.width = row.numel();
        self.retype()
    }

    /// Prepare all stages and reserve their intermediate storage before the first run.
    /// `limit` is the maximum scratch size in bytes for this program, excluding I/O and weights.
    pub fn prepare(self, ws: &mut Workspace, limit: usize) -> Result<RowPlan<T, I>> {
        let max_rows = *self.inputs[0].0.rows.end();
        if self.stages.is_empty() {
            return Err(Error::Invalid("empty row program"));
        }
        let mut scratch = [0; 2];
        for (i, stage) in self.stages.iter().enumerate() {
            let (width, size) = stage.output_spec();
            let bytes = max_rows
                .checked_mul(width)
                .filter(|&n| n <= u32::MAX as usize)
                .and_then(|n| n.checked_mul(size))
                .filter(|&n| n <= isize::MAX as usize)
                .ok_or(Error::Invalid("row program exceeds index range"))?;
            if i + 1 != self.stages.len() {
                scratch[i % 2] = scratch[i % 2].max(bytes.div_ceil(4));
            }
        }
        let bytes = scratch[0]
            .checked_add(scratch[1])
            .and_then(|n| n.checked_mul(4))
            .ok_or(Error::Invalid("row scratch too large"))?;
        if bytes > limit {
            return Err(Error::Capacity {
                needed: bytes,
                available: limit,
            });
        }
        let backend = match &ws.0 {
            Queue::Scalar => Batch::Scalar(self.stages.into()),
            #[cfg(tensil_metal)]
            Queue::Metal(_) => {
                use crate::metal;
                let stages: Result<Vec<_>> = self
                    .stages
                    .iter()
                    .map(|s| {
                        Ok(match s {
                            Stage::Copy(c) => {
                                metal::Stage::Copy(c.native(max_rows)?, c.row.numel() as u32)
                            }
                            Stage::Project(w) => metal::Stage::Projection(metal::Plan::new(
                                w,
                                &self.inputs[0].0.rows,
                                false,
                            )?),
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
                        })
                    })
                    .collect();
                Batch::Metal(metal::Batch::new(stages?))
            }
            #[cfg(tensil_cuda)]
            Queue::Cuda(_) => {
                use crate::cuda;
                let stages: Result<Box<[_]>> = self
                    .stages
                    .iter()
                    .map(|s| {
                        Ok(match s {
                            Stage::Copy(c) => {
                                cuda::BatchStep::Copy(c.native(max_rows)?, c.row.numel() as u32)
                            }
                            Stage::Project(w) => cuda::BatchStep::Projection(cuda::Plan::new(w)?),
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
                        })
                    })
                    .collect();
                Batch::Cuda(stages?)
            }
        };
        let plan = RowPlan {
            backend,
            inputs: self.inputs.into_boxed_slice(),
            width: self.width,
            scratch,
            output: PhantomData,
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
    Scalar(Box<[Stage]>),
    #[cfg(tensil_metal)]
    Metal(crate::metal::Batch),
    #[cfg(tensil_cuda)]
    Cuda(Box<[crate::cuda::BatchStep]>),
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

pub struct RowPlan<T: Element, I: Element = f32> {
    backend: Batch,
    inputs: Box<[(Input, u32)]>,
    width: usize,
    scratch: [usize; 2],
    output: PhantomData<fn(I) -> T>,
}

impl<T: Element, I: Element> RowPlan<T, I> {
    /// Reserve this plan's scratch in another workspace on the same backend.
    pub fn reserve_workspace(&self, ws: &mut Workspace) -> Result<()> {
        match (&self.backend, &ws.0) {
            (Batch::Scalar(_), Queue::Scalar) => ws.1.reserve_scalar(self.sizes()),
            #[cfg(tensil_metal)]
            (Batch::Metal(_), Queue::Metal(_)) => {
                ws.1.reserve_metal(self.scratch[0], self.scratch[1])
            }
            #[cfg(tensil_cuda)]
            (Batch::Cuda(_), Queue::Cuda(_)) => ws.1.reserve_cuda(self.scratch),
            #[cfg(any(tensil_metal, tensil_cuda))]
            _ => Err(Error::Invalid("row plan and workspace backends differ")),
        }
    }

    fn sizes(&self) -> &[usize] {
        &self.scratch[..self.scratch.partition_point(|&n| n != 0)]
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
        self.run_bound_into(ws, [self.inputs[0].0.bind_arg(input)], out)
    }

    /// Bind each distinct input once, in any order, with capacity for its declared maximum.
    /// A singleton side-input axis broadcasts to the corresponding axis of the current stage.
    pub fn run_bound_into<const N: usize>(
        &self,
        ws: &mut Workspace,
        mut args: [RowBinding<'_>; N],
        out: &mut IoBuffer<T>,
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
        let len = rows * self.width;
        if len > out.capacity {
            return Err(Error::Capacity {
                needed: len,
                available: out.capacity,
            });
        }
        match (&self.backend, &mut ws.0, &mut out.memory) {
            (Batch::Scalar(stages), Queue::Scalar, Memory::Scalar(y)) => {
                let scratch = ws.1.scalar_slots(self.sizes())?;
                let (a, b): (&mut [f32], &mut [f32]) = match scratch {
                    [] => (&mut [], &mut []),
                    [a] => (a, &mut []),
                    [a, b] => (a, b),
                    _ => unreachable!(),
                };
                let args = args.map(|a| match a.memory {
                    BoundMemory::Scalar(x) => x,
                    #[cfg(any(tensil_cuda, tensil_metal))]
                    _ => unreachable!(),
                });
                let y = bytes_mut(&mut y[..len]);
                run_scalar(stages, rows, &args, y, bytes_mut(a), bytes_mut(b));
            }
            #[cfg(tensil_metal)]
            (Batch::Metal(batch), Queue::Metal(queue), Memory::Metal(y)) => {
                let scratch = ws.1.metal_handles(self.sizes())?;
                let args = args.map(|a| match a.memory {
                    BoundMemory::Metal(x) => x,
                    _ => unreachable!(),
                });
                out.active = 0;
                // Preparation checked every stage at max_rows; scratch and I/O stay borrowed through completion.
                unsafe { batch.run(queue, args[0], y, scratch, rows as u32, &args) }?;
            }
            #[cfg(tensil_cuda)]
            (
                Batch::Cuda(batch),
                Queue::Cuda(queue),
                Memory::Cuda {
                    allocation,
                    current,
                    ..
                },
            ) => {
                let scratch = ws.1.cuda_scratch(self.scratch)?;
                let buffers = args.map(|a| match a.memory {
                    BoundMemory::Cuda(x) => x,
                    _ => unreachable!(),
                });
                let mut args = [buffers[0].allocation()?; N];
                for i in 1..N {
                    args[i] = buffers[i].allocation()?;
                }
                out.active = 0;
                crate::cuda::run_batch(
                    queue,
                    batch,
                    args[0],
                    scratch,
                    allocation,
                    rows as u32,
                    &args,
                )?;
                current.set(crate::storage::Current::Device);
            }
            #[cfg(any(tensil_metal, tensil_cuda))]
            _ => {
                return Err(Error::Invalid(
                    "row plan, workspace and I/O backends differ",
                ))
            }
        }
        out.active = len;
        Ok(())
    }
}

fn bytes_mut<T: Element>(values: &mut [T]) -> &mut [u8] {
    // Element has no padding and every bit pattern is valid.
    unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast(), size_of_val(values)) }
}

fn run_scalar<'a>(
    stages: &[Stage],
    rows: usize,
    args: &[&[u8]],
    y: &mut [u8],
    mut a: &'a mut [u8],
    mut b: &'a mut [u8],
) {
    let mut prev = 0;
    for (i, stage) in stages.iter().enumerate() {
        let src = if i == 0 { args[0] } else { &b[..prev] };
        if i + 1 == stages.len() {
            stage.scalar(src, y, args);
            break;
        }
        let (width, size) = stage.output_spec();
        prev = rows * width * size;
        stage.scalar(src, &mut a[..prev], args);
        std::mem::swap(&mut a, &mut b);
    }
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
            Self::Point(p) => (p.width, p.element_size()),
            Self::Scan { width, .. } => (*width, size_of::<f32>()),
        }
    }

    fn scalar(&self, input: &[u8], out: &mut [u8], args: &[&[u8]]) {
        match self {
            Self::Copy(c) => (c.scalar)(c.row, input, out),
            Self::Point(p) => p.scalar(input, out, args),
            Self::Scan {
                width,
                op,
                reverse,
                inclusive,
            } => {
                let x = elements::<f32>(input);
                Tensor::row_major(x, [x.len() / width, *width])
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
    }
}
