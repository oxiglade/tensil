use crate::{Element, Error, Input, IoBuffer, Layout, Linear, Memory, Queue, Result, Workspace};
use std::marker::PhantomData;

/// A straight-line program over a variable number of independent rows.
pub struct RowProgram<T: Element = f32> {
    input: Input,
    width: usize,
    stages: Vec<Stage>,
    output: PhantomData<fn() -> T>,
}

enum Stage {
    Copy(CopyRow),
    Project(Linear),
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
        input.elements()?;
        Ok(Self {
            input: input.clone(),
            width: input.width,
            stages: Vec::new(),
            output: PhantomData,
        })
    }

    pub fn project(mut self, weights: &Linear) -> Result<Self> {
        let (inputs, outputs) = weights.widths();
        if self.width != inputs {
            return Err(Error::Invalid("projection input width differs from row"));
        }
        self.width = outputs;
        self.stages.push(Stage::Project(weights.clone()));
        Ok(self)
    }
}

impl<T: Element> RowProgram<T> {
    /// Materialize the same checked view of each input row.
    pub fn copy(self, row: Layout<1>) -> Result<Self> {
        if row.data != self.width || row.numel() == 0 {
            return Err(Error::Invalid(
                "row copy needs a nonempty view of the input width",
            ));
        }
        Ok(self.map::<T>(row))
    }

    pub fn cast<U: Element>(self) -> RowProgram<U> {
        let row = Layout::row_major(self.width, [self.width]);
        self.map::<U>(row)
    }

    fn map<U: Element>(mut self, row: Layout<1>) -> RowProgram<U> {
        self.stages.push(Stage::Copy(CopyRow {
            row,
            #[cfg(any(tensil_metal, tensil_cuda))]
            from: T::CODE,
            to: U::CODE,
            scalar: copy_rows::<T, U>,
        }));
        RowProgram {
            input: self.input,
            width: row.numel(),
            stages: self.stages,
            output: PhantomData,
        }
    }

    /// Prepare all stages and reserve their intermediate storage before the first run.
    /// `limit` is the maximum scratch size in bytes for this program, excluding I/O and weights.
    pub fn prepare(self, ws: &mut Workspace, limit: usize) -> Result<RowPlan<T>> {
        let max_rows = *self.input.rows.end();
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
                                &self.input.rows,
                                false,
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
                        })
                    })
                    .collect();
                Batch::Cuda(stages?)
            }
        };
        let plan = RowPlan {
            backend,
            input: self.input,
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

pub struct RowPlan<T: Element> {
    backend: Batch,
    input: Input,
    width: usize,
    scratch: [usize; 2],
    output: PhantomData<fn() -> T>,
}

impl<T: Element> RowPlan<T> {
    /// Reserve this plan's scratch in another workspace on the same backend.
    pub fn reserve_workspace(&self, ws: &mut Workspace) -> Result<()> {
        let [first, second] = self.scratch;
        match (&self.backend, &ws.0) {
            (Batch::Scalar(_), Queue::Scalar) => ws.1.reserve_scalar(first, second),
            #[cfg(tensil_metal)]
            (Batch::Metal(_), Queue::Metal(_)) => ws.1.reserve_metal(first, second),
            #[cfg(tensil_cuda)]
            (Batch::Cuda(_), Queue::Cuda(_)) => ws.1.reserve_cuda(self.scratch),
            #[cfg(any(tensil_metal, tensil_cuda))]
            _ => Err(Error::Invalid("row plan and workspace backends differ")),
        }
    }

    /// Reserve the FP32 input at the declared maximum batch and fill only active rows.
    /// The output needs room for the active rows only. Validation preserves its previous
    /// value; a failed device dispatch leaves it empty.
    pub fn run_into(
        &self,
        ws: &mut Workspace,
        input: &IoBuffer<f32>,
        out: &mut IoBuffer<T>,
    ) -> Result<()> {
        if !input.active.is_multiple_of(self.input.width) {
            return Err(Error::Invalid("partial input row"));
        }
        let rows = input.active / self.input.width;
        if !self.input.rows.contains(&rows) {
            return Err(Error::Rows {
                rows,
                min: *self.input.rows.start(),
                max: *self.input.rows.end(),
            });
        }
        let len = rows * self.width;
        if len > out.capacity {
            return Err(Error::Capacity {
                needed: len,
                available: out.capacity,
            });
        }
        let max = *self.input.rows.end() * self.input.width;
        if input.capacity < max {
            return Err(Error::Capacity {
                needed: max,
                available: input.capacity,
            });
        }
        match (&self.backend, &mut ws.0, &input.memory, &mut out.memory) {
            (Batch::Scalar(stages), Queue::Scalar, Memory::Scalar(x), Memory::Scalar(y)) => {
                let (a, b) = ws.1.scalar_slices(self.scratch[0], self.scratch[1])?;
                let x = unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), input.active * 4) };
                let y = bytes_mut(&mut y[..len]);
                run_scalar(stages, rows, x, y, bytes_mut(a), bytes_mut(b));
            }
            #[cfg(tensil_metal)]
            (Batch::Metal(batch), Queue::Metal(queue), Memory::Metal(x), Memory::Metal(y)) => {
                let slots = self.scratch.partition_point(|&size| size != 0);
                let scratch = ws.1.metal_handles(&self.scratch[..slots])?;
                out.active = 0;
                // Preparation checked every stage at max_rows; scratch and I/O stay borrowed through completion.
                unsafe { batch.run(queue, x, y, scratch, rows as u32) }?;
            }
            #[cfg(tensil_cuda)]
            (
                Batch::Cuda(batch),
                Queue::Cuda(queue),
                Memory::Cuda { .. },
                Memory::Cuda {
                    allocation,
                    current,
                    ..
                },
            ) => {
                let scratch = ws.1.cuda_scratch(self.scratch)?;
                let x = input.cuda_input(input.active)?;
                out.active = 0;
                crate::cuda::run_batch(queue, batch, x, scratch, allocation, rows as u32)?;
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
    x: &[u8],
    y: &mut [u8],
    mut a: &'a mut [u8],
    mut b: &'a mut [u8],
) {
    let mut prev = 0;
    for (i, stage) in stages.iter().enumerate() {
        let src = if i == 0 { x } else { &b[..prev] };
        if i + 1 == stages.len() {
            stage.scalar(src, y);
            break;
        }
        let (width, size) = stage.output_spec();
        prev = rows * width * size;
        stage.scalar(src, &mut a[..prev]);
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

fn elements<T: Element>(bytes: &[u8]) -> &[T] {
    // Element is sealed to padding-free primitives accepting all bit patterns.
    let (head, data, tail) = unsafe { bytes.align_to::<T>() };
    assert!(head.is_empty() && tail.is_empty());
    data
}

fn elements_mut<T: Element>(bytes: &mut [u8]) -> &mut [T] {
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
        }
    }

    fn scalar(&self, input: &[u8], out: &mut [u8]) {
        match self {
            Self::Copy(c) => (c.scalar)(c.row, input, out),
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
