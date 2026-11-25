use super::*;
use crate::rows::IndexSpec;

const INDEX_PTX: &CStr = ptx(concat!(include_str!("index.ptx"), "\0"));
static INDEX_KERNEL: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());

pub(crate) struct IndexPlan {
    kernel: Arc<BatchKernel>,
    spec: IndexSpec,
}

impl IndexPlan {
    pub(crate) fn new(spec: IndexSpec) -> Result<Self> {
        if spec.op > 13 || !matches!(spec.size, 1 | 2 | 4) || (spec.op != 0 && spec.size != 4) {
            return Err(Error::Invalid("invalid CUDA row index operation"));
        }
        Ok(Self {
            kernel: BatchKernel::get(&INDEX_KERNEL, INDEX_PTX, c"row_index")?,
            spec,
        })
    }

    pub(crate) fn checked(&self) -> bool {
        self.spec.op <= 5
    }

    // Requires the workspace context current and a fence before releasing device borrows.
    pub(super) unsafe fn enqueue<'a>(
        &self,
        ws: &Workspace,
        input: &Allocation,
        output: &mut Allocation,
        rows: u32,
        resolve: impl Fn(u32) -> Option<&'a Allocation>,
        status: DevPtr,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let IndexSpec {
            op,
            width,
            count,
            b,
            c,
            br,
            cr,
            size,
            ..
        } = self.spec;
        let fits = |buffer: &Allocation, elements: u64, size: u32| {
            elements <= (buffer.bytes / size as usize) as u64
        };
        let arg = |id, stride, columns, size| {
            let a = resolve(id).ok_or(Error::Invalid("missing CUDA row index argument"))?;
            let elements = if columns == 0 {
                0
            } else {
                u64::from(rows - 1) * u64::from(stride) + u64::from(columns)
            };
            if !fits(a, elements, size) {
                return Err(Error::Invalid("CUDA row index argument exceeds allocation"));
            }
            Ok(a.ptr)
        };
        let out_width = if matches!(op, 0 | 6 | 7) {
            count
        } else {
            width
        };
        if !fits(input, u64::from(rows) * u64::from(width), size)
            || !fits(output, u64::from(rows) * u64::from(out_width), size)
        {
            return Err(Error::Invalid("CUDA row index exceeds allocation"));
        }
        let mut pointers = [
            input.ptr,
            output.ptr,
            match op {
                8 => arg(b, br, width, 1)?,
                0..=7 => arg(b, br, count, 4)?,
                _ => 0,
            },
            if matches!(op, 0 | 6 | 7) {
                0
            } else {
                arg(c, cr, count, 4)?
            },
            status,
        ];
        let mut spec = self.spec;
        let mut rows_arg = rows;
        let [x, y, indices, updates, status] = pointers.each_mut().map(|v| ptr::from_mut(v).cast());
        let mut params = [
            x,
            y,
            indices,
            updates,
            status,
            ptr::from_mut(&mut rows_arg).cast(),
            ptr::from_mut(&mut spec).cast(),
        ];
        check(
            unsafe {
                (ws.context.api.launch)(
                    self.kernel.function,
                    rows.div_ceil(128),
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    ws.stream,
                    params.as_mut_ptr(),
                    null_mut(),
                )
            },
            "cuLaunchKernel index",
        )
    }
}
