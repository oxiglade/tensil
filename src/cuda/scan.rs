use super::*;
use crate::Scan;

const SCAN_PTX: &CStr = ptx(concat!(include_str!("scan.ptx"), "\0"));
static SCAN_KERNEL: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());

pub(crate) struct ScanPlan {
    kernel: Arc<BatchKernel>,
    width: u32,
    op: u32,
    reverse: bool,
    inclusive: bool,
}

impl ScanPlan {
    pub(crate) fn new(width: u32, op: Scan, reverse: bool, inclusive: bool) -> Result<Self> {
        Ok(Self {
            kernel: BatchKernel::get(&SCAN_KERNEL, SCAN_PTX, c"row_scan")?,
            width,
            op: op.opcode(),
            reverse,
            inclusive,
        })
    }

    // Requires the workspace context current and a fence before releasing device borrows.
    pub(super) unsafe fn enqueue(
        &self,
        ws: &Workspace,
        input: &Allocation,
        output: &mut Allocation,
        rows: u32,
    ) -> Result<()> {
        let bytes = (rows as usize)
            .checked_mul(self.width as usize)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .ok_or(Error::Invalid("CUDA scan size overflow"))?;
        if input.bytes < bytes || output.bytes < bytes {
            return Err(Error::Invalid("CUDA scan exceeds allocation"));
        }
        if bytes == 0 {
            return Ok(());
        }
        let mut pointers = [input.ptr, output.ptr];
        let mut scalars = [
            rows,
            self.width,
            self.op,
            self.reverse.into(),
            self.inclusive.into(),
        ];
        let [x, y] = pointers.each_mut().map(|v| ptr::from_mut(v).cast());
        let [rows_arg, width, op, reverse, inclusive] =
            scalars.each_mut().map(|v| ptr::from_mut(v).cast());
        let mut params = [x, y, rows_arg, width, op, reverse, inclusive];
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
            "cuLaunchKernel scan",
        )
    }
}
