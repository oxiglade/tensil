use super::*;
use crate::Scan;

const SCAN_PTX: &CStr = ptx(concat!(include_str!("scan.ptx"), "\0"));
static SCAN_KERNEL: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());

pub(crate) struct ScanPlan {
    kernel: Arc<BatchKernel>,
    width: u32,
    op: u32,
    reverse: bool,
    mode: u32,
}

impl ScanPlan {
    pub(crate) fn new(width: u32, op: Scan, reverse: bool, inclusive: bool) -> Result<Self> {
        Ok(Self {
            kernel: BatchKernel::get(&SCAN_KERNEL, SCAN_PTX, c"row_scan")?,
            width,
            op: op.opcode(),
            reverse,
            mode: inclusive.into(),
        })
    }

    pub(crate) fn reduce(width: u32, op: u32) -> Result<Self> {
        if width == 0 || op > 9 {
            return Err(Error::Invalid("invalid CUDA row reduction"));
        }
        Ok(Self {
            kernel: BatchKernel::get(&SCAN_KERNEL, SCAN_PTX, c"row_scan")?,
            width,
            op,
            reverse: false,
            mode: 2,
        })
    }

    pub(crate) fn argsort(width: u32, descending: bool) -> Result<Self> {
        Ok(Self {
            kernel: BatchKernel::get(&SCAN_KERNEL, SCAN_PTX, c"row_scan")?,
            width,
            op: 0,
            reverse: descending,
            mode: 3,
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
        let element_bytes = if self.mode == 2 && self.op >= 8 { 1 } else { 4 };
        let input_bytes = (rows as usize)
            .checked_mul(self.width as usize)
            .and_then(|n| n.checked_mul(element_bytes))
            .ok_or(Error::Invalid("CUDA scan size overflow"))?;
        let output_bytes = if self.mode == 2 {
            rows as usize * element_bytes
        } else {
            input_bytes
        };
        if input.bytes < input_bytes || output.bytes < output_bytes {
            return Err(Error::Invalid("CUDA scan exceeds allocation"));
        }
        if input_bytes == 0 {
            return Ok(());
        }
        let mut pointers = [input.ptr, output.ptr];
        let mut scalars = [rows, self.width, self.op, self.reverse.into(), self.mode];
        let [x, y] = pointers.each_mut().map(|v| ptr::from_mut(v).cast());
        let [rows_arg, width, op, reverse, mode] =
            scalars.each_mut().map(|v| ptr::from_mut(v).cast());
        let mut params = [x, y, rows_arg, width, op, reverse, mode];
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
