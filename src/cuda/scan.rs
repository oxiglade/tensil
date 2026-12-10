use super::*;
use crate::Scan;

const SCAN_PTX: &CStr = ptx(concat!(include_str!("scan.ptx"), "\0"));
static SCAN_KERNEL: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());
static RMS: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());
const RMS_PTX: &CStr = ptx(concat!(include_str!("rms.ptx"), "\0"));

#[cfg(all(test, tensil_cubecl))]
thread_local!(pub(super) static STOCK_RMS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

pub(crate) struct ScanPlan {
    kernel: Arc<BatchKernel>,
    rms: Option<(Arc<BatchKernel>, u32)>,
    width: u32,
    op: u32,
    reverse: bool,
    mode: u32,
    group_width: u32,
    eps: f32,
}

impl ScanPlan {
    pub(crate) fn new(width: u32, op: Scan, reverse: bool, inclusive: bool) -> Result<Self> {
        Ok(Self {
            kernel: BatchKernel::get(&SCAN_KERNEL, SCAN_PTX, c"row_scan")?,
            rms: None,
            width,
            op: op.opcode(),
            reverse,
            mode: inclusive.into(),
            group_width: 0,
            eps: 0.,
        })
    }

    pub(crate) fn reduce(width: u32, op: u32) -> Result<Self> {
        if width == 0 || op > 13 {
            return Err(Error::Invalid("invalid CUDA row reduction"));
        }
        Ok(Self {
            kernel: BatchKernel::get(&SCAN_KERNEL, SCAN_PTX, c"row_scan")?,
            rms: None,
            width,
            op,
            reverse: false,
            mode: 2,
            group_width: 0,
            eps: 0.,
        })
    }

    pub(crate) fn argsort(width: u32, descending: bool) -> Result<Self> {
        Ok(Self {
            kernel: BatchKernel::get(&SCAN_KERNEL, SCAN_PTX, c"row_scan")?,
            rms: None,
            width,
            op: 0,
            reverse: descending,
            mode: 3,
            group_width: 0,
            eps: 0.,
        })
    }

    pub(crate) fn normalize(width: u32, group_width: u32, kind: u32, eps: f32) -> Result<Self> {
        if width == 0
            || group_width == 0
            || !width.is_multiple_of(group_width)
            || kind > 2
            || !eps.is_finite()
            || eps <= 0.
        {
            return Err(Error::Invalid("invalid CUDA row normalization"));
        }
        #[cfg(all(test, tensil_cubecl))]
        let stock = STOCK_RMS.get();
        #[cfg(all(not(test), tensil_cubecl))]
        let stock = false;
        Ok(Self {
            kernel: BatchKernel::get(&SCAN_KERNEL, SCAN_PTX, c"row_scan")?,
            rms: match kind {
                #[cfg(tensil_cubecl)]
                0 if width == super::rms::WIDTH && group_width == width && !stock => {
                    let (source, shared) = super::rms::source(eps)?;
                    Some((super::nvrtc::load(&source, c"treerms")?, shared))
                }
                0 => Some((BatchKernel::get(&RMS, RMS_PTX, c"treerms")?, 0)),
                _ => None,
            },
            width,
            op: kind,
            reverse: false,
            mode: 4,
            group_width,
            eps,
        })
    }

    pub(crate) fn unique(width: u32, capacity: u32, fill: f32, count: bool) -> Result<Self> {
        Ok(Self {
            kernel: BatchKernel::get(&SCAN_KERNEL, SCAN_PTX, c"row_scan")?,
            rms: None,
            width,
            op: 0,
            reverse: false,
            mode: if count { 6 } else { 5 },
            group_width: capacity,
            eps: fill,
        })
    }

    // Requires the workspace context current and a fence before releasing device borrows.
    pub(super) unsafe fn enqueue(
        &self,
        ws: &Workspace,
        input: &Allocation,
        output: &mut Allocation,
        rows: u32,
        live_width: u32,
    ) -> Result<()> {
        let (width, group_width) = match (self.mode, live_width) {
            (0..=2, w) if w != 0 => (w, 0),
            (4, w) if w != 0 => (w, w),
            _ => (self.width, self.group_width),
        };
        let element_bytes = if self.mode == 2 && matches!(self.op, 8 | 9) {
            1
        } else {
            4
        };
        let input_bytes = (rows as usize)
            .checked_mul(width as usize)
            .and_then(|n| n.checked_mul(element_bytes))
            .ok_or(Error::Invalid("CUDA scan size overflow"))?;
        let output_bytes = match self.mode {
            2 | 6 => rows as usize * element_bytes,
            5 => (rows as usize)
                .checked_mul(group_width as usize)
                .and_then(|n| n.checked_mul(element_bytes))
                .ok_or(Error::Invalid("CUDA scan size overflow"))?,
            _ => input_bytes,
        };
        if input.bytes < input_bytes || output.bytes < output_bytes {
            return Err(Error::Invalid("CUDA scan exceeds allocation"));
        }
        if rows == 0 || (input_bytes == 0 && self.mode < 5) {
            return Ok(());
        }
        if self.mode == 4 && self.op == 0 && width == 1536 && group_width == width {
            let (kernel, shared) = self.rms.as_ref().unwrap();
            let mut params = [
                &raw const input.ptr as Handle,
                &raw const output.ptr as Handle,
                &raw const width as Handle,
                &raw const self.eps as Handle,
            ];
            return check(
                unsafe {
                    (ws.context.api.launch)(
                        kernel.function,
                        rows,
                        1,
                        1,
                        256,
                        1,
                        1,
                        *shared,
                        ws.stream,
                        params.as_mut_ptr(),
                        null_mut(),
                    )
                },
                "cuLaunchKernel RMS",
            );
        }
        let mut pointers = [input.ptr, output.ptr];
        let mut scalars = [
            rows,
            width,
            self.op,
            self.reverse.into(),
            self.mode,
            group_width,
            self.eps.to_bits(),
        ];
        let [x, y] = pointers.each_mut().map(|v| ptr::from_mut(v).cast());
        let [rows_arg, width, op, reverse, mode, group_width, eps] =
            scalars.each_mut().map(|v| ptr::from_mut(v).cast());
        let mut params = [x, y, rows_arg, width, op, reverse, mode, group_width, eps];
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
