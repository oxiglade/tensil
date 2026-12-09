use super::*;
use crate::pointwise::PointSpec;

const POINT_PTX: &CStr = ptx(concat!(include_str!("pointwise.ptx"), "\0"));

static POINT_KERNEL: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());

// The generated kernel bakes its block size into its index.
#[cfg(tensil_cubecl)]
const _: () = assert!(crate::broadcast_binary::THREADS == 128);

pub(crate) struct PointPlan {
    kernel: Arc<BatchKernel>,
    spec: PointSpec,
    pub(super) generated_add: bool,
}

impl PointPlan {
    pub(crate) fn new(spec: PointSpec, source: Option<std::ffi::CString>) -> Result<Self> {
        let (kernel, generated_add) = match &source {
            #[cfg(tensil_cubecl)]
            Some(source) => (nvrtc::load(source, c"broadcast_add")?, true),
            _ => (
                BatchKernel::get(&POINT_KERNEL, POINT_PTX, c"pointwise")?,
                false,
            ),
        };
        Ok(Self {
            kernel,
            spec,
            generated_add,
        })
    }

    // Requires the workspace context current and a fence before releasing device borrows.
    pub(super) unsafe fn enqueue<'a>(
        &self,
        ws: &Workspace,
        input: &Allocation,
        output: &mut Allocation,
        size: &crate::rows::RunSize,
        resolve: impl Fn(u32) -> Option<&'a Allocation>,
    ) -> Result<()> {
        let PointSpec {
            op,
            width,
            queries: _,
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
        let rows = size.rows;
        let width = if size.width == 0 { width } else { size.width };
        let count = rows
            .checked_mul(width)
            .ok_or(Error::Invalid("CUDA pointwise count overflow"))?;
        if count == 0 {
            return Ok(());
        }
        let (in_bytes, out_bytes, uses_b, uses_c) = match op {
            0..=45 => (4, 4, false, false),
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
            let a = resolve(id).ok_or(Error::Invalid("missing CUDA pointwise argument"))?;
            let last = (u64::from(rows - 1) * u64::from(row_stride))
                .checked_add(u64::from(width - 1) * u64::from(col_stride))
                .ok_or(Error::Invalid("CUDA pointwise argument index overflow"))?;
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
            size.shape[0],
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
        let [n, w, queries, op, br, bc, cr, cc, p, q, r, t] =
            scalars.each_mut().map(|v| ptr::from_mut(v).cast());
        let params: &mut [_] = if self.generated_add {
            &mut [x, y, b, n]
        } else {
            &mut [x, y, b, c, n, w, queries, op, br, bc, cr, cc, p, q, r, t]
        };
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
