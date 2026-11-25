use super::*;
use crate::pointwise::PointSpec;
use std::sync::{Arc, Mutex, Weak};

const POINT_PTX: &CStr = ptx(concat!(include_str!("pointwise.ptx"), "\0"));

static POINT_KERNEL: Mutex<Weak<PointKernel>> = Mutex::new(Weak::new());

struct PointKernel {
    context: Context,
    module: Handle,
    function: Handle,
}

// SAFETY: The immutable module retains device 0's primary context. Launch parameters are local,
// and each batch holds exclusive workspace and output borrows through its terminal fence.
unsafe impl Send for PointKernel {}
unsafe impl Sync for PointKernel {}

impl PointKernel {
    fn load() -> Result<Self> {
        let mut kernel = Self {
            context: Context::retain()?,
            module: null_mut(),
            function: null_mut(),
        };
        let _current = kernel.context.push()?;
        let api = kernel.context.api;
        unsafe {
            check(
                (api.module_load)(&mut kernel.module, POINT_PTX.as_ptr().cast()),
                "cuModuleLoadData pointwise",
            )?;
            check(
                (api.get_function)(&mut kernel.function, kernel.module, c"pointwise".as_ptr()),
                "cuModuleGetFunction pointwise",
            )?;
        }
        Ok(kernel)
    }
}

pub(crate) struct PointPlan {
    kernel: Arc<PointKernel>,
    spec: PointSpec,
}

impl PointPlan {
    pub(crate) fn new(spec: PointSpec) -> Result<Self> {
        let mut cached = POINT_KERNEL.lock().unwrap();
        let kernel = match cached.upgrade() {
            Some(kernel) => kernel,
            None => {
                let kernel = Arc::new(PointKernel::load()?);
                *cached = Arc::downgrade(&kernel);
                kernel
            }
        };
        Ok(Self { kernel, spec })
    }

    // Requires the workspace context current and a fence before releasing device borrows.
    pub(super) unsafe fn enqueue(
        &self,
        ws: &Workspace,
        input: &Allocation,
        output: &mut Allocation,
        rows: u32,
        args: &[&Allocation],
    ) -> Result<()> {
        let PointSpec {
            op,
            width,
            b,
            c,
            br,
            bc,
            cr,
            cc,
            p,
            q,
            r,
            t,
        } = self.spec;
        let count = rows
            .checked_mul(width)
            .ok_or(Error::Invalid("CUDA pointwise count overflow"))?;
        if count == 0 {
            return Ok(());
        }
        let (in_bytes, out_bytes, uses_b, uses_c) = match op {
            0..=42 => (4, 4, false, false),
            64..=76 => (4, 4, true, op == 75),
            80..=91 => (4, 1, op <= 86, false),
            96..=99 => (1, 1, op != 99, false),
            100..=105 => (4, 4, op != 103, false),
            112..=114 => (1, 4, true, true),
            115 => (1, 2, true, true),
            116 => (1, 1, true, true),
            _ => return Err(Error::Invalid("unknown CUDA pointwise opcode")),
        };
        if input.bytes < count as usize * in_bytes || output.bytes < count as usize * out_bytes {
            return Err(Error::Invalid("CUDA pointwise exceeds allocation"));
        }
        let arg = |used: bool, id: u32, row_stride: u32, col_stride: u32| {
            if !used {
                return Ok(0);
            }
            let a = args
                .get(id as usize)
                .ok_or(Error::Invalid("missing CUDA pointwise argument"))?;
            let last = u64::from(rows - 1) * u64::from(row_stride)
                + u64::from(width - 1) * u64::from(col_stride);
            let element_bytes = if op >= 112 { out_bytes } else { in_bytes };
            if last >= (a.bytes / element_bytes) as u64 {
                return Err(Error::Invalid("CUDA pointwise argument exceeds allocation"));
            }
            Ok(a.ptr)
        };
        let mut pointers = [
            input.ptr,
            output.ptr,
            arg(uses_b, b, br, bc)?,
            arg(uses_c, c, cr, cc)?,
        ];
        let mut scalars = [
            count,
            width,
            op,
            br,
            bc,
            cr,
            cc,
            p.to_bits(),
            q.to_bits(),
            r.to_bits(),
            t.to_bits(),
        ];
        let [x, y, b, c] = pointers.each_mut().map(|v| ptr::from_mut(v).cast());
        let [n, w, op, br, bc, cr, cc, p, q, r, t] =
            scalars.each_mut().map(|v| ptr::from_mut(v).cast());
        let mut params = [x, y, b, c, n, w, op, br, bc, cr, cc, p, q, r, t];
        check(
            unsafe {
                (ws.context.api.launch)(
                    self.kernel.function,
                    count.div_ceil(128),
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
            "cuLaunchKernel pointwise",
        )
    }
}

impl Drop for PointKernel {
    fn drop(&mut self) {
        if !self.module.is_null() {
            let _current = self
                .context
                .push()
                .unwrap_or_else(|_| std::process::abort());
            require(
                unsafe { (self.context.api.module_unload)(self.module) },
                "cuModuleUnload pointwise",
            );
        }
    }
}
